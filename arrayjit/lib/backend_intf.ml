(** {1 The interface types for backends}

    The shared backend-interface types: the user-facing API ({!Backend}, {!routine}, {!buffer_loc})
    together with the interface pieces the implementation layers assemble from (marked
    implementation-facing where applicable). Implementation-only components live in {!Backend_impl}.
*)

open Base

type buffer_loc = { pool_id : int; offset : int } [@@deriving sexp, compare, equal]
(** A backend-agnostic, deterministic per-device buffer location: a [pool_id] into the device's
    backend-private [pool_id -> 'base] pool table, plus a byte [offset] within that pool. The
    concrete backend pointer ([Metal.Buffer.t] / [CUdeviceptr] / [void*]) lives only in that private
    table -- it never appears in any type of this shared interface -- so [buffer_loc] (pure
    integers) is stable across runs, diffable, and meaningful in logs and [.expected] files. Phase-1
    policy is one pool per tnode at [offset = 0], byte-for-byte equivalent to per-tnode allocation.
    An alias (future work) is the parent's [{ pool_id; offset = offset + delta }]. *)

type ctx_buffers = buffer_loc Map.M(Tnode).t [@@deriving sexp_of]

type upload_tenant = {
  tenant : (Tnode.t[@sexp.opaque]);
  tenant_offset : int;  (** Where the tenant's buffer starts in the arena's pool. *)
  bump : int;  (** The arena's bump pointer just after the tenant's allocation. *)
}
[@@deriving sexp_of]
(** One allocation in an {!upload_arena}. A tenant is a LOCATION, not a node: sibling upload leaves
    can each hold the same node, in different arenas or at different offsets of one, so whether a
    value holds a tenant is decided by {!holds_tenant}, never by the node alone (gh-ocannl-1328). *)

type upload_arena = {
  arena_pool_id : int;
  capacity : int;
  mutable tenants : upload_tenant list;
      (** Newest first. Retirement trims the tail until it reaches a tenant still held by a
          surviving pool owner. *)
}
[@@deriving sexp_of]
(** A working pool that host uploads and device copies of not-yet-allocated nodes are bump-packed
    into (gh-ocannl-1125), so that loading many parameters with [Context.set_values] before any
    routine links them costs a few pools rather than one each -- Metal publishes the per-routine
    limit as {!hardware_limits.max_bound_pools}. *)

(** Whether the buffer map places the tenant's node at the tenant's own location. Holding the node
    elsewhere -- a sibling leaf's upload of the same node -- is not holding the tenant: that value
    is no registered owner of the arena's pool, so extending the arena from it would put its upload
    in a pool another leaf's release frees, and a trim stopping at it would strand the tail. *)
let holds_tenant (ctx_buffers : ctx_buffers) (a : upload_arena) (t : upload_tenant) =
  Option.exists (Map.find ctx_buffers t.tenant)
    ~f:(equal_buffer_loc { pool_id = a.arena_pool_id; offset = t.tenant_offset })

type upload_arenas = {
  mutable arenas : upload_arena list;
  owners_mutex : (Stdlib.Mutex.t[@sexp.opaque]);
  pool_owners : (int, ctx_buffers ref list) Hashtbl.t;
      (** Current maps of upload-lineage leaves owning each pool. References let a linear upload
          update its owner without adding one; forks retain independently. Lifecycle descendants
          have a separate table and retain the existing leaf-release precondition. *)
}
[@@deriving sexp_of]
(** Upload arenas shared by an upload lineage. Sibling leaves share the pool ownership table, while
    each has its own release flag. A compile starts fresh arenas. *)

let fresh_upload_arenas () =
  { arenas = []; owners_mutex = Stdlib.Mutex.create (); pool_owners = Hashtbl.create (module Int) }

type release_hooks = {
  hooks_mutex : (Stdlib.Mutex.t[@sexp.opaque]);
  mutable hooks : (unit -> unit) list; [@sexp.opaque]
}
[@@deriving sexp_of]
(** Serialized release-hook queue shared by an upload lineage (a linear upload chain and its upload
    forks; fresh in {!Device.make_child}). [hooks_mutex] guards both registration and the full
    drain/execute/restore retry cycle in [Backends.finalize] (gh-ocannl-2547), so concurrent
    releases from different domains serialize rather than racing on failed-hook retries or returning
    while a hook is still in flight. Release hooks must not re-enter [Backends.finalize] or
    [add_release_hook] on any context sharing the same release-hook group (including a surviving
    upload fork). *)

let fresh_release_hooks () = { hooks_mutex = Stdlib.Mutex.create (); hooks = [] }

let add_release_hook rh hook =
  Stdlib.Mutex.protect rh.hooks_mutex (fun () -> rh.hooks <- hook :: rh.hooks)

(** gh-ocannl-1462: the ownership invariant of a lineage's upload arenas, as violations (empty when
    it holds). Every tenant a retained arena still lists must be held, at its own location
    ({!holds_tenant}), by a registered owner of the arena's pool; a retained arena with no tenant,
    or with no owner list, is a violation too. Why every tenant and not only the newest: only
    [upload_slot] appends, and only from a value holding the arena's last tenant; [ctx_buffers] maps
    only grow, so a holder of a tenant holds every tenant below it; and retirement trims from the
    newest end down to a tenant a surviving owner holds. The caller holds [owners_mutex] and asks at
    a point of committed ownership (after a release), never with an upload in flight: an arena
    appended by a transfer that has not registered its owner yet is not a violation. *)
let upload_arena_violations (u : upload_arenas) : string list =
  List.concat_map u.arenas ~f:(fun a ->
      match (a.tenants, Hashtbl.find u.pool_owners a.arena_pool_id) with
      | [], _ -> [ Printf.sprintf "arena pool %d retains no tenant" a.arena_pool_id ]
      | _, None -> [ Printf.sprintf "arena pool %d has no registered owner" a.arena_pool_id ]
      | tenants, Some owners ->
          List.filter_map tenants ~f:(fun t ->
              if List.exists owners ~f:(fun owner -> holds_tenant !owner a t) then None
              else
                Some
                  (Stdlib.Format.asprintf
                     "tenant %a at pool %d offset %d is held there by none of the pool's %d \
                      owner(s)"
                     Tnode.Debug_name.pp (Tnode.debug_name t.tenant) a.arena_pool_id t.tenant_offset
                     (List.length owners))))

(** The name of a backend as the autotuner sees it, display-only (gh-ocannl-2665): no equality,
    ordering or [string] projection, so the tuner cannot decide by it. What a backend can do is its
    {!backend_facts}, and whether two contexts share one is the driver's [same_backend]. *)
module Backend_name : sig
  type t [@@deriving sexp_of]

  val of_string : string -> t
  val pp : Stdlib.Format.formatter -> t -> unit
end = struct
  type t = string [@@deriving sexp_of]

  let of_string = Fn.id
  let pp = Stdlib.Format.pp_print_string
end

exception Backend_unavailable of { backend : string; detail : string }
(** Device discovery established that this backend cannot be used on this machine: its library is
    not linked in, or the driver reports no devices. This is deliberately narrow — it is the only
    failure [Context.auto] treats as "try the next backend" (gh-ocannl-536 landing step 5). A driver
    that is present but fails to initialize is {e not} this: that is a real problem with a real
    installation, and silently selecting another backend would hide it. *)

exception Device_wedged of { device : string; detail : string }
(** gh-ocannl-2134: the device's work outlived a bounded wait ([Backend.await_within] answered
    [false]), so the host gave up on it with that work still outstanding. Every later [await] of the
    device raises this at once instead of blocking behind the abandoned work, for the rest of the
    process: there is no recovery (gh-ocannl-2133). [device] is the device's [get_name]. *)

let () =
  Stdlib.Printexc.register_printer (function
    | Backend_unavailable { backend; detail } ->
        Some (Printf.sprintf "Backend %s unavailable: %s" backend detail)
    | Device_wedged { device; detail } ->
        Some
          (Printf.sprintf
             "Device %s refuses work: a bounded wait expired with its work outstanding (%s); the \
              device is unusable for the rest of the process"
             device detail)
    | _ -> None)

(** What a device is, for the compiler. Re-exported here so that a backend, and whatever holds one,
    reads the whole contract from this module. *)

include Device_description

(** The backend slab allocator, replacing the per-tnode [Alloc_buffer] interface. The shared
    allocator seam (see [Context.Backends]) mints deterministic per-device [pool_id]s and calls
    these int-in / int-out primitives; the backend keeps the [pool_id -> 'base] table private. The
    [pool_id -> 'base] resolution (then [base + offset]) stays inside the backend. *)
module type Slab_alloc = sig
  type device

  val alloc_pool : device -> pool_id:int -> size_in_bytes:int -> unit
  (** Allocates the slab for [pool_id] on [device]. The base is aligned by the backend's own
      allocator ([Ops.buffer_alignment] on the CPU backends, the driver's allocation granule on the
      GPU ones), which covers every element precision; every slab of a backend has the same storage
      mode. *)

  val free_pool : (device -> pool_id:int -> unit) option
  (** Frees the slab for [pool_id] and drops its table entry. [None] for backends that rely on GC.
  *)

  val has_pool : device -> pool_id:int -> bool
  (** Whether the backend's private pool table currently holds an entry for [(device, pool_id)]. *)

  val zero_ranges : device -> (buffer_loc * int) list -> unit
  (** Zero-initializes each [(loc, size_in_bytes)]: [size_in_bytes] at
      [base_of loc.pool_id + loc.offset]. When it returns, every range reads as zero to a later host
      write, transfer or kernel on [device]. One call for all of a context delta's ranges
      (gh-ocannl-1675): Metal fills them in one command buffer and waits once, where a call per
      range waited for a GPU round trip each. *)
end

type merge_buffer_use = No | Copy [@@deriving sexp_of]

(** Kernel-parameter sources: the codegen <-> backend contract for a compiled routine's parameters.
    Implementation-facing (consumed by {!C_syntax} and the backends' link steps); it lives in this
    file because the shared {!Backend_impl.Lowered_no_device_backend} signature mentions it. *)
type kparam_source =
  | Log_file_name
  | Merge_buffer
  | Kparam_ptr of Tnode.t
  | Kparam_serial_scratch of int
      (** Bytes of private device storage for a one-thread CUDA kernel. The launch owns the buffer,
          so it is absent from the routine's logical inputs and outputs. *)
  | Kparam_pool_slab of int
      (** gh-ocannl-344: the [i]-th pool base-pointer parameter of a pooled kernel (Metal). A fixed
          number of these is emitted; at link the backend binds slab [i] to the pool assigned index
          [i] (or a duplicate of an in-use pool for the unused tail). Lets a kernel reach hundreds
          of tensor nodes through a handful of bound pools, staying under Metal's ~31 binding limit.
      *)
  | Kparam_pool_slots of Tnode.t list
      (** gh-ocannl-344: the per-routine slot table accompanying {!Kparam_pool_slab}. For the [k]-th
          tnode in this list the backend writes (pool_index, byte_offset); the shader reads it to
          form the typed pointer by casting (pools at pool_index) + byte_offset. Emitted only by
          pooled (Metal) codegen; per-tnode pointer backends (C, CUDA) never produce it. *)
  | Static_idx of Indexing.static_symbol
[@@deriving sexp_of]

(** The link-time impossibility every [`Per_param] backend shares: pooled kparams are emitted only
    by pooled codegen, so a backend whose {!Ir.C_syntax_intf.C_syntax_config.ptr_param_style} is
    [`Per_param] can never be handed one. Named here, once, next to the constructors whose invariant
    it states. *)
let unexpected_pooled_kparam ~backend =
  invalid_arg (backend ^ ".link: unexpected pooled kparam (" ^ backend ^ " uses per-tnode pointers)")

type 'context routine = {
  context : 'context;
  schedule : Task.t;
  bindings : Indexing.lowered_bindings;
  name : string;
  inputs : Set.M(Tnode).t;
      (** The materialized read-only and read-before-write (within the routine) non-constant nodes.
          They are inputs in a broad sense, as they could be recurrent nodes or parameters. *)
  merge_buffer_input : Tnode.t option;
      (** Similar to {!field-inputs}, for the merge buffer. The execution-dependency ledger consumes
          this as a read edge on the transfer that filled the transient slab, but it is not an
          ordinary context input requiring initialization. *)
  outputs : Set.M(Tnode).t;  (** All the materialized nodes written-to by the routine. *)
}
[@@deriving sexp_of]

module type Device_config_common = sig
  type dev [@@deriving sexp_of]
  (** Interface to a device driver. *)

  type runner [@@deriving sexp_of]
  (** Interface to a stream driver. *)

  type event [@@deriving sexp_of]
  (** An event tracks if a device's runner finished computing past a particular point in its
      schedule. These values are used internally for scheduling across devices/queues of the
      backend, and can be used for explicit scheduling. *)

  val name : string
end

(** The key of a device's constant cache (gh-ocannl-1654). A node every routine of a compile only
    reads, and that is not a parameter, lives in a constant pool that outlives the context that
    allocated it, until the last release unit binding it is released ({!device.constant_owners}). A
    host-initialized literal ({!Host_inits}) is [Shared]: one buffer per device, uploaded once,
    which every root on the device binds while any of them holds it. Any other such node -- a data
    input, a zero-valid accumulator -- is [Rooted] under the {!context.constant_root} of the
    independently created context that allocated it, so compile siblings and descendants of one root
    share it while another root gets a buffer of its own: a write in one root can never change what
    another root reads. *)
module Constant_key = struct
  module T = struct
    type t = Shared of Tnode.t | Rooted of int * Tnode.t [@@deriving compare, sexp_of, hash]
  end

  include T
  include Comparator.Make (T)
end

(** The source of {!context.constant_root}: one per {!Device.make_context}. *)
let next_constant_root = Atomic.make 0

type ('dev, 'runner, 'event) device = {
  dev : 'dev;
  ordinal : int;
      (** The number of the represented backend's device, in the range from 0 to the number of the
          backend's devices - 1. *)
  device_id : int;
      (** A unique identifier among all device instances of all backends. Note that multiple
          [device_id] (distinct device instances) might refer to the same physical device. *)
  runner : 'runner;
  merge_buffer : buffer_loc option ref;
      (** The merge buffer's reserved single-tenant pool location, or [None] if not yet allocated.
          The slab can be reused (grown in place) for nodes that fit. *)
  mutable merge_buffer_capacity : int;
      (** Byte capacity of the reserved merge-buffer pool; drives the grow decision. *)
  updating_for : 'event Hashtbl.M(Tnode).t;
      (** The completion event for the most recent updating (writing to) a node via this device,
          while it is not done: each new write drops the done entries first (gh-ocannl-1747), so the
          table does not keep the nodes of graphs nobody holds. *)
  mutable updating_for_merge_buffer : (Tnode.t * 'event option) option;
      (** The tensor node that was most recently scheduled to be in the device's merge buffer. See
          also {!field-updating_for}. *)
  constant_buffer_cache : buffer_loc Hashtbl.M(Constant_key).t;
      (** Per-device cache for read-only/constant buffer allocations: device-wide for host literals,
          per root otherwise ({!Constant_key}). Either kind's pool is freed, and its entries
          dropped, when no live release unit binds it ([constant_owners]); what is left at device
          teardown is freed there. *)
  constant_owners : int Hashtbl.M(Int).t;
      (** For each constant pool (one holds either [Rooted] entries of one root or [Shared] ones,
          never both, and nothing else), how many live release units bind it
          ({!context.held_constant_pools}), across roots for a [Shared] pool; the release taking it
          to 0 frees the pool and drops its cache entries (gh-ocannl-1654 for [Rooted],
          gh-ocannl-1762 for [Shared]: dropping a literal's strong [Tnode.t] key is what lets its
          node, and through {!Host_inits} its host array, be collected). Guarded by
          [constant_mutex]. *)
  constant_mutex : Stdlib.Mutex.t;
      (** The lock of [constant_owners] and of the cache entries a release drops. *)
  mutable next_pool_id : int;
      (** Deterministic per-device pool-id counter, advanced by the shared allocator seam in tnode
          iteration order. Pool id 0 is reserved for the merge buffer; tnode pools start at 1. *)
}
(** A device bundles its single compute [runner] with the associated buffer and event tracking: the
    [merge_buffer], the [updating_for] writer events (used for cross-device coherence by
    {!Backend.device_to_device}), and the deterministic pool-id counter. The design is
    forward-compatible with a future fixed-role prefetch/transfer runner. *)

let sexp_of_device _ _ _ device = [%sexp_of: string * int] ("device_id", device.device_id)
let equal_device d1 d2 = d1.device_id = d2.device_id

(** Pool id 0 on every device is reserved for the (single-tenant) merge buffer. *)
let merge_buffer_pool_id = 0

(** Invalidate every software ownership claim for the reserved merge slab as one transaction.
    [remove_slab_claim] drops the backend-private pool-table entry and must not perform the fallible
    raw free: callers free the previously-found slab only after this function has made it
    unreachable. The writer is recommitted separately, after the replacement copy is scheduled. *)
let invalidate_merge_slab device ~remove_slab_claim =
  remove_slab_claim ();
  device.merge_buffer := None;
  device.merge_buffer_capacity <- 0;
  device.updating_for_merge_buffer <- None

(** Commit a successfully allocated reserved merge slab and its backend-private table entry as one
    transaction. The writer marker stays invalid until the copy into this slab is scheduled. *)
let commit_merge_slab device ~size_in_bytes ~install_slab_claim =
  install_slab_claim ();
  device.merge_buffer := Some { pool_id = merge_buffer_pool_id; offset = 0 };
  device.merge_buffer_capacity <- size_in_bytes

type ('dev, 'runner, 'event) context = {
  device : ('dev, 'runner, 'event) device;
  parent : ('dev, 'runner, 'event) context option;
  ctx_buffers : ctx_buffers;
      (** This map contains the deterministic buffer locations used in this context or an ancestor
          context. *)
  finalized : Utils.atomic_bool;
      (** Monotonic commit flag: transitions [false -> true] only AFTER pool cleanup succeeds in
          [Backends.finalize]. Used by ledger retirement, [release_minted], and release-unit
          identity. *)
  finalizing : Utils.atomic_bool;
      (** [true] while [Backends.finalize] is actively running pool cleanup inside [finalize_mutex],
          cleared in [~finally] after [finalized] commits (or on cleanup failure). Buffer entry
          points ([Context.check_live]) read [finalizing || finalized] so a buffer operation
          checking liveness during pool teardown is refused, while failed cleanup still leaves
          [finalized] false for ledger retirement (gh-ocannl-2547). [check_live] holds no lock
          across the subsequent backend call, so callers must synchronize release with buffer
          operations already past that check. Fresh in {!Device.make_context}, {!Device.make_child},
          and {!evolve_with_buffer} forks. *)
  finalize_mutex : (Stdlib.Mutex.t[@sexp.opaque]);
      (** Per-release-unit lock serializing initial pool cleanup in [Backends.finalize]
          (gh-ocannl-2547): a second domain finalizing the same context waits for cleanup to commit
          or fail before checking [release_hooks], rather than running hooks while pool cleanup is
          still in progress or about to roll back [finalized]. Fresh in {!Device.make_context},
          {!Device.make_child}, and {!evolve_with_buffer} forks. *)
  mutable released_pool_ids : Set.M(Int).t;
      (** Pools this context has already released. Retained across a failed-finalize retry so a
          cleanup that freed some pools before raising never calls the backend free twice. *)
  upload_tip : ctx_buffers ref;
      (** Latest map in this linear upload chain. Uploading from an older map forks its ownership
          into an independent leaf; linear uploads supersede their argument without an extra owner.
      *)
  upload_arenas : upload_arenas;
      (** This upload lineage's arenas and pool reference counts, fresh in {!Device.make_child}. *)
  release_hooks : release_hooks;
      (** What a release does besides freeing pools: drop device resources a routine linked into
          this context retains across runs (the CUDA/HIP graph execs of a graph-captured segment
          batch, gh-ocannl-1445, moved in from each unit's {!field-routine_releases}). Shared by a
          linear upload chain and its upload forks; serialized by {!release_hooks.hooks_mutex}
          across concurrent releases and retries (gh-ocannl-2547). Each hook must be idempotent,
          must leave its routine runnable (rebuilding what it dropped) since a fork can outlive the
          value it came from, and must not re-enter [Backends.finalize] or [add_release_hook] on any
          context sharing the same release-hook group (including a surviving upload fork). Fresh in
          {!Device.make_child}. *)
  routine_releases : ((unit -> unit) list ref[@sexp.opaque]);
      (** This release unit's not yet discharged routine releases (gh-ocannl-2727): the action a
          routine linked into the lineage returns to drop what it retains across runs (the CUDA/HIP
          graph execs of a graph-captured segment batch, gh-ocannl-1445). One per release unit,
          unlike [release_hooks]: every unit that can run the routine can recapture what an earlier
          release dropped, so each unit's first release that reaches the hooks moves its actions
          into [release_hooks] (skipping one a sibling's failed release left queued) and runs them
          there, where a failure stays queued for retry; a repeated release of a released unit
          contributes no routine release of its own and drains the routine releases a failure of any
          unit left queued in [release_hooks], which may drop a surviving fork's captures. Shared by
          a linear upload chain; copied into a fresh ref by an upload fork; fresh in
          {!Device.make_context} and {!Device.make_child}. *)
  optimize_ctx : Low_level.optimize_ctx;
      (** The optimization context threaded through compilation: all OCANNL backends compile through
          the {!Low_level} IR, so this is concretely {!Low_level.type-optimize_ctx} (the abstraction
          for hypothetical assignments-level backends was retired; the [Assignments.comp -> code]
          seam can be reintroduced if such a backend ever materializes). *)
  held_constant_pools : Set.M(Int).t;
      (** The constant pools this release unit binds -- its root's [Rooted] ones and the [Shared]
          host literals it resolved -- each counted once in {!device.constant_owners} when the unit
          was created and released when it is finalized. Shared by every value of the unit (record
          copies keep it). *)
  constant_root : int;
      (** The independently created context this one derives from, as far as constants go: minted by
          {!Device.make_context}, inherited by every derived context. Keys the non-literal entries
          of {!device.constant_buffer_cache} ({!Constant_key}). *)
  merge_buffer_node : Tnode.t option;
      (** The tensor node that a {!Backend.device_to_device} transfer with [into_merge_buffer:Copy]
          placed (or will place) into this context's device's merge buffer. It is a static,
          immutably-chained fact carried producer -> consumer: linking a consumer whose code expects
          a merge-buffer node verifies it against this field at link time. A transfer with
          [into_merge_buffer:No] does not touch the merge buffer and inherits the parent's value. *)
}
[@@deriving sexp_of]

(** Where a fresh constant allocation of [tn] by a context of [root] is cached ({!Constant_key}). *)
let constant_key ~root tn =
  if Host_inits.mem tn then Constant_key.Shared tn else Constant_key.Rooted (root, tn)

(** The cached constant buffer of [tn] a context of [root] resolves to: its root's own, else the
    device-wide literal. *)
let find_constant device ~root tn =
  match Hashtbl.find device.constant_buffer_cache (Constant_key.Rooted (root, tn)) with
  | Some _ as found -> found
  | None -> Hashtbl.find device.constant_buffer_cache (Constant_key.Shared tn)

(** The device-wide (host-literal) constant buffer of [tn], the one kind every root shares. *)
let find_shared_constant device tn =
  Hashtbl.find device.constant_buffer_cache (Constant_key.Shared tn)

(** The constant pools [ctx_buffers] binds, for a context of [root]: its root's [Rooted] ones
    (gh-ocannl-1654) and the device-wide [Shared] literals (gh-ocannl-1762) -- what a release unit
    created over that map holds. A node bound at its cached location, under either key. *)
let constant_pools_of device ~root (ctx_buffers : ctx_buffers) =
  Map.fold ctx_buffers
    ~init:(Set.empty (module Int))
    ~f:(fun ~key ~data:loc pools ->
      match find_constant device ~root key with
      | Some cached when equal_buffer_loc cached loc -> Set.add pools loc.pool_id
      | _ -> pools)

(** Count a new release unit binding [pools]; returns them, for its [held_constant_pools]. *)
let hold_constants device pools =
  Stdlib.Mutex.protect device.constant_mutex (fun () ->
      Set.iter pools ~f:(fun pool_id ->
          Hashtbl.update device.constant_owners pool_id ~f:(fun n -> 1 + Option.value n ~default:0)));
  pools

(** Give back constant [pools] (gh-ocannl-1654, gh-ocannl-1762), under the device's lock, in one of
    three ways; returns the pools the caller must now free, already dropped from the cache so no
    later compile resolves them:
    - [`Release]: a finalized release unit's holds. The pools no live unit binds any more.
    - [`Unhold]: the holds of a unit discarded before anyone could finalize it (a link failing after
      its [make_child]). Nothing: the cache is left as it is, for the delta's discard to reclaim.
    - [`Unheld]: of the pools a discarded delta binds, those no live unit holds. A pool another unit
      holds, such as a cache hit an earlier compile of the root allocated, stays. *)
let reclaim_constants device pools ~mode =
  let unhold () =
    Set.filter pools ~f:(fun pool_id ->
        match Hashtbl.find device.constant_owners pool_id with
        | Some n when n > 1 ->
            Hashtbl.set device.constant_owners ~key:pool_id ~data:(n - 1);
            false
        | Some _ ->
            Hashtbl.remove device.constant_owners pool_id;
            true
        | None -> false)
  in
  let evict unowned =
    if not (Set.is_empty unowned) then
      Hashtbl.filteri_inplace device.constant_buffer_cache ~f:(fun ~key:_ ~data:loc ->
          not (Set.mem unowned loc.pool_id));
    unowned
  in
  Stdlib.Mutex.protect device.constant_mutex (fun () ->
      match mode with
      | `Release -> evict (unhold ())
      | `Unhold ->
          ignore (unhold () : Set.M(Int).t);
          Set.empty (module Int)
      | `Unheld ->
          evict
            (Set.filter pools ~f:(fun pool_id -> not (Hashtbl.mem device.constant_owners pool_id))))

(** Working pools in a context map, excluding compile ancestors and cached constant locations.
    Shared by ownership registration and cleanup so both use the same pool classification. *)
let owned_pool_ids ~device ~root ~owned_elsewhere ctx_buffers =
  Map.fold ctx_buffers
    ~init:(Set.empty (module Int))
    ~f:(fun ~key ~data:loc pools ->
      if
        owned_elsewhere key
        || Option.exists (find_constant device ~root key) ~f:(equal_buffer_loc loc)
      then pools
      else Set.add pools loc.pool_id)

(** Extend the current upload leaf in place, or fork an older value into an independent leaf. Linear
    uploads keep one owner, even if callers retain intermediate persistent values. A fork retains
    only pools present in its result, so releasing either sibling preserves shared data and the last
    sibling frees it. Registration is the final, non-fallible transfer commit. *)
let evolve_with_buffer ctx tn loc =
  let ctx_buffers = Map.add_exn ctx.ctx_buffers ~key:tn ~data:loc in
  let fork = not (phys_equal ctx.ctx_buffers !(ctx.upload_tip)) in
  let upload_tip = if fork then ref ctx_buffers else ctx.upload_tip in
  Stdlib.Mutex.protect ctx.upload_arenas.owners_mutex (fun () ->
      let owners = ctx.upload_arenas.pool_owners in
      if fork then (
        let owned =
          owned_pool_ids ~device:ctx.device ~root:ctx.constant_root ~owned_elsewhere:(fun key ->
              Option.exists ctx.parent ~f:(fun pc -> Map.mem pc.ctx_buffers key))
        in
        Set.iter (owned !(ctx.upload_tip)) ~f:(fun pool_id ->
            Hashtbl.find_or_add owners pool_id ~default:(fun () -> [ ctx.upload_tip ])
            |> (ignore : ctx_buffers ref list -> unit));
        Set.iter (owned ctx_buffers) ~f:(fun pool_id ->
            Hashtbl.update owners pool_id ~f:(function
              | None -> [ upload_tip ]
              | Some tips -> upload_tip :: tips)))
      else (
        Hashtbl.find_or_add owners loc.pool_id ~default:(fun () -> [ upload_tip ])
        |> (ignore : ctx_buffers ref list -> unit);
        upload_tip := ctx_buffers));
  if fork then (
    Alloc_census.count_context_created ();
    {
      ctx with
      ctx_buffers;
      held_constant_pools =
        hold_constants ctx.device (constant_pools_of ctx.device ~root:ctx.constant_root ctx_buffers);
      finalized = Atomic.make false;
      finalizing = Atomic.make false;
      finalize_mutex = Stdlib.Mutex.create ();
      released_pool_ids = Set.empty (module Int);
      upload_tip;
      routine_releases = ref !(ctx.routine_releases);
    })
  else { ctx with ctx_buffers }

module type Device_types = sig
  include Device_config_common

  type nonrec device = (dev, runner, event) device [@@deriving sexp_of]
  type nonrec context = (dev, runner, event) context [@@deriving sexp_of]
end

module type Device = sig
  include Device_types
  include Slab_alloc with type device := device

  (* [pool_id -> base] resolution is intentionally NOT part of this shared signature: the concrete
     backend pointer never appears in a shared type. Resolution lives backend-side (see
     {!Backend_impl.Make_slab} / each backend's private [Slab]). *)

  val make_device : dev -> runner -> ordinal:int -> device

  val make_context :
    ?ctx_buffers:ctx_buffers -> ?optimize_ctx:Low_level.optimize_ctx -> device -> context
  (** Returns a context without a parent. *)

  val make_child :
    ?ctx_buffers:ctx_buffers ->
    ?optimize_ctx:Low_level.optimize_ctx ->
    ?merge_buffer_node:Tnode.t option ->
    context ->
    context
  (** Returns a context with the same {!Ir.Backend_intf.context.device},
      {!Ir.Backend_intf.context.ctx_buffers}, {!Ir.Backend_intf.context.optimize_ctx},
      {!Ir.Backend_intf.context.merge_buffer_node} if omitted, as the given context's, which is also
      the {!Ir.Backend_intf.context.parent}. *)

  val get_name : device -> string
end

(** The device, event and synchronization part of the backend interface, shared by the user-facing
    {!Backend} and the implementation-facing {!Backend_impl.Lowered_backend}. Does not include:
    compilation and linking (they differ between the user-facing and lowered interfaces); copying
    and tensor-node-level synchronization (copying is different for user-facing and
    implementation-facing APIs, synchronization is provided by a component outside of backend
    implementations). *)
module type Backend_device_common = sig
  include Device

  val event_device_id : event -> int option
  (** The device that recorded the event. [None] only for the synchronous CPU backend, whose events
      are already complete and whose waits cannot expire. Used by the shared wedge guard. *)

  val sync : event -> unit
  (** Blocks till the event completes, if it's not done already.

      It is rarely needed to call [sync] explicitly, because it should always be called internally
      when necessary, in particular before extracting values from host. *)

  val is_done : event -> bool
  (** Whether the event completed. *)

  val will_wait_for : context -> event -> unit
  (** Schedules waiting for the given event on the context's device.

      NOTE: it should rarely be needed to call [will_wait_for] explicitly, because it should always
      be called internally when necessary. *)

  val static_properties : unit -> Sexp.t
  (** Returns a sexp description of the properties of all devices, in the shape
      {!Ir.Backend_intf.device_dump} documents and {!Ir.Backend_intf.parse_static_properties} reads:
      [(<backend>_devices (device (key value) ...) (device (key value) ...) ...)] -- a group atom
      naming the dump, then exactly one [Sexp.message]-shaped entry per device, in ordinal order.
      See {!Ir.Backend_intf.parse_static_properties} for the full contract (gh-ocannl-710).

      A function so that computing it (device enumeration) does not run at backend-module
      initialization: singleton backends instantiate eagerly at program startup, where touching a
      driver could fail runs that never use the backend. *)

  val timing_identity : device -> timing_identity option
  (** Concrete device identity, with best available toolchain metadata. Outer [None] means device
      discovery is unavailable and disables persistent schedule AND placement I/O. Missing toolchain
      metadata alone does not disable persistence. Query lazily, never at initialization. *)

  val align_timing_queue : device -> await:(unit -> unit) -> Hip_timing_phase.probe_event option
  (** Prepare the selected runner for a timing call. [await] supplies the caller's bounded wait for
      the probe and any padding. Returns [None] if no probe is needed, [Some (Error reason)] if
      unavailable, or [Some (Ok reading)] after the probe ran. *)

  val hardware_limits : unit -> hardware_limits
  (** Conservative per-workgroup device limits: on multi-device backends the minimum across the
      devices, so code compiled once (compilation is not per-device) is valid wherever it links.
      All-[None] for backends that do not bind hardware axes. A function for the same reason as
      {!static_properties}: computing it (device enumeration) must not run at backend-module
      initialization. *)

  val thread_scratch_limit : device -> int option
  (** Per-work-item private (scratch) memory budget enforced at link time on this [device], in
      bytes, or [None] when no post-link per-device scratch limit is enforced (non-HIP backends, HIP
      with [ocannl_hip_scratch_validation=false], or a device reporting no usable occupancy
      figures). Unlike {!val-hardware_limits}, which is conservative across all devices of a
      backend, this queries [device] itself and returns the exact limit the backend's post-link
      validator enforces (gh-ocannl-2404). *)

  val codegen_capabilities : unit -> codegen_capabilities
  (** Facts from the backend's C-syntax configuration. A function, like {!val-hardware_limits}, so
      policy-dependent fields reflect the current process configuration. *)

  val backend_facts : backend_facts
  (** The backend's capability facts (gh-ocannl-1723): one of {!Ir.Backend_intf.cc_facts},
      {!Ir.Backend_intf.cuda_facts}, {!Ir.Backend_intf.hip_facts}, {!Ir.Backend_intf.metal_facts}. A
      value, not a function: static, it touches no driver. *)

  val classify_failure : Schedule_outcome.phase -> exn -> Schedule_outcome.classified_cause option
  (** Recognizes backend-owned failures at a tagged boundary. Returning [None] leaves the common
      policy to treat the exception as unclassified. *)

  val get_used_memory : device -> int
  (** Returns (an upper bound of) the memory used for arrays, in bytes. *)

  val get_free_and_total_memory : device -> (int * int) option
  (** The driver's free and total bytes of the device's memory, read now; [None] where the backend
      has no such reading (the CPU backends and Metal). Device-global, unlike {!get_used_memory}: it
      counts every allocation on the device, other processes' and the driver's own (contexts, loaded
      code, local memory, instantiated graphs) included, in allocation granules (gh-ocannl-1424). *)

  val get_global_debug_info : unit -> Sexp.t
  (** Global debug information; backend-specific and might evolve independently on the backends. *)

  val await : device -> unit
  (** Blocks till the device becomes idle, i.e. synchronizes the device's runner. *)

  val all_work : device -> event
  (** Returns the event indicating if any currently running or scheduled computations on the device
      have completed. *)

  val is_idle : device -> bool
  (** Whether the device's runner is currently waiting for work. *)

  val get_device : ordinal:int -> device
  val num_devices : unit -> int
end

module type With_buffer_retrieval_and_syncing = sig
  type device
  type context
  type event

  val from_host : context -> Tnode.t -> Ndarray.t -> bool
  (** [from_host ctx tn src] schedules a copy of the explicit host buffer [src] into [tn]'s
      in-context device buffer and returns true, or returns false if the node is not in context.
      After [gh-ocannl-333] the host buffer is supplied by the caller (e.g. [Context.set_values]);
      it is no longer read from the tensor node. *)

  val overwrite_from_host : context -> Tnode.t -> Ndarray.t -> bool
  (** {!from_host} without its refusal of a liveness-aliased buffer, for bytes that hold no value
      anything may read: [debug_fill_fresh_outputs]' fill (gh-ocannl-1966). Writes the node's whole
      range, its co-tenants' bytes included. *)

  val init_from_host : context -> Tnode.t -> Ndarray.t -> context
  (** Schedules a copy from the explicit host buffer to context: a variant of {!from_host} that
      requires the input context to not contain the tensor node, and outputs the context with the
      tensor node. *)

  val to_host : context -> Tnode.t -> Ndarray.t -> bool
  (** [to_host ctx tn dst] schedules a copy of [tn]'s in-context device buffer into the explicit
      host buffer [dst] and returns true, or returns false if the node is not in context. After
      [gh-ocannl-333] the destination buffer is supplied by the caller (e.g. [Context.to_host]); it
      is no longer the tensor node's own array. *)

  val device_to_device :
    Tnode.t ->
    into_merge_buffer:merge_buffer_use ->
    dst:context ->
    src:context ->
    context routine option
  (** [device_to_device tn ~into_merge_buffer ~dst ~src] builds a transfer {e routine} instead of
      scheduling the copy directly. The caller schedules it (e.g. via [Task.run r.schedule]) or
      links a consumer against [r.context]. It returns:
      - [None] if there is nothing to transfer: the node is absent from [src]; or, for
        [into_merge_buffer=No], the node is absent from [dst] or the source and destination buffers
        are physically the same.
      - [Some r] otherwise. Running [r.schedule] waits for writing into the tensor node on [src] to
        finish, then performs the copy and updates the writer event.
      - For [into_merge_buffer=No], the copy goes from [src] to [dst]; [r.context] is a child of
        [dst] inheriting its {!Ir.Backend_intf.context.merge_buffer_node}.
      - For [into_merge_buffer=Copy], the copy goes from [src] to the merge buffer of [dst]'s
        stream; [r.context] is a child of [dst] with [merge_buffer_node = Some tn], so that linking
        a consumer of the merge buffer against [r.context] statically verifies the node. *)

  val init_from_device : Tnode.t -> dst:context -> src:context -> context
  (** Copies from [src] to [dst]: a variant of {!device_to_device} with [into_merge_buffer=No]
      requiring [src] to contain the node and [dst] not to contain it. The destination shares
      [dst]'s upload arenas with host uploads, and the copy completes before the updated context is
      returned, so a stream failure can reclaim the unowned slot. *)
end

type link_delta = {
  ld_working_bytes : int;  (** Bytes of the context-owned working pools. *)
  ld_constant_bytes : int;  (** Bytes of the new per-device constant pools. *)
  ld_pools : int;  (** How many pools, working and constant. *)
  ld_liveness_planned : bool;
      (** Whether the liveness planner ([buffer_aliasing], gh-ocannl-489) found nodes it may
          overlap. The delta then depends on the kernel sequence, not only on the node set: a
          segment is the GPU planner's position, so one kernel overlaps nothing that a fissioned
          schedule of the same lowering can. *)
}
[@@deriving sexp_of]
(** gh-ocannl-1493: the device allocation linking a routine would make on a context — its delta, not
    the routine's whole footprint: nodes the context already holds and constants the device already
    caches are not in it. *)

type link_floor_domain =
  | Every_schedule  (** Includes explicit shared fusion using a scalar tile fallback. *)
  | Seeded_search
      (** Shared fusion is available only at a precision the GPU seeder can tensorize. *)
[@@deriving sexp_of]

type link_floor = {
  lf_working_bytes : int;  (** The floor's working bytes. *)
  lf_constant_bytes : int;  (** The floor's new-constant bytes. *)
  lf_pools : int;  (** How many pools the probe requests: each group's bytes cut at the pool cap. *)
  lf_off_device_bytes : int;
      (** Working bytes left out because some schedule can keep the node off the device
          ([Schedule.may_keep_off_device]: the shared epilogue placement). *)
  lf_replaceable_bytes : int;
      (** New-constant bytes left out because a hoisted [Stage] can replace the node by a packed
          tile ([Schedule.may_replace_by_packed_tile]). *)
  lf_overlap_bytes : int;
      (** Under [buffer_aliasing]: overlap-eligible bytes beyond the heaviest certified clique of
          each storage precision class (at least its largest member). *)
}
[@@deriving sexp_of]
(** gh-ocannl-1554: a floor under the device allocation of every schedule of a lowering a compile
    can ship on a context — what the device must admit for any of them to link. The bytes are raw
    node sizes (no layout padding), over the nodes of the lowering's delta its code touches, less
    what some schedule can keep off the device or replace, and under the liveness planner counting
    dedicated nodes plus a certified clique of eligible nodes per storage precision class. *)

type prior_demand = {
  pd_named : Set.M(Tnode).t;
      (** The nodes the program's code can need a context buffer for, decided from the code alone
          (before placements settle). *)
  pd_embedded : Set.M(Tnode).t;  (** The nodes the program computes itself. *)
  pd_mentioned : Set.M(Tnode).t;  (** Every node the program's code mentions. *)
}
[@@deriving sexp_of]
(** What a program asks of the context its routine is linked on, as node sets taken from the program
    before lowering: the frontend's half of a routine's prior-context demand. The compile narrows
    [pd_named] by the placements codegen settles and by the final schedule's node registry, and adds
    the inputs a spliced computation reads that the program never mentions. *)

type lowering = {
  lw_name : string;  (** Names the routine and its compilation artifacts. *)
  lw_bindings : Indexing.unit_bindings;
      (** The bindings the code was lowered under, and the routine's. *)
  lw_lowered : Low_level.optimized;
      (** The optimized code. Its [optimize_ctx] is the lineage state the routine's context gets at
          link time: the fork a lowering made, or a hand-built record's own. *)
  lw_demand : prior_demand option;
      (** [None]: the routine demands nothing of a prior context -- an empty program, or hand-built
          code whose inputs are supplied through the context after linking. *)
  lw_as_written : bool;
      (** Hand-built code compiled as written (gh-ocannl-562). It bypasses pre-transform zero
          sinking and post-transform covering-zero elision. *)
}
[@@deriving sexp_of]
(** A lowering: the stage between a program and its compiled code. {!Backend.compile_lowered} leaves
    its lineage state and traced records as they were: the placements codegen settles and the
    candidates alias planning finds are in the code it returns, so one lowering can be compiled any
    number of times. *)

type lowered_transform =
  Low_level.optimized -> (Low_level.Scheduled.open_, Schedule_outcome.cause) Result.t
(** A routine's schedule, as a compile applies it to the lowering: the kernel segments, or the
    refusal of a schedule that does not apply. A refusal is returned; an exception is a bug in the
    transform (gh-ocannl-3027). *)

module type Backend = sig
  type code [@@deriving sexp_of]

  val empty_optimize_ctx : unit -> Low_level.optimize_ctx

  val compile_lowered :
    ?lowered_transform:lowered_transform ->
    ?floor_domain:link_floor_domain ->
    lowering ->
    (code, Schedule_outcome.cause) Result.t
  (** Compiles a lowering: schedules it, renders and compiles its kernels, and settles what its
      routine asks of a prior context. No lowering happens here and no program is consulted: a
      backend names no frontend type.

      [lowered_transform] is applied to the optimized lowered code before backend compilation — the
      seam where schedule transforms (and hand-annotating tests) rewrite loops with hardware axis
      types, barriers and shared placements (docs/design/axis-types-for-loops.md). It returns one
      scheduled routine with a common state and registry. Use [Low_level.Scheduled.whole] for one
      kernel. Multiple kernels execute in order on the routine's stream, with a device-side event
      chained at each boundary. A refusal from either the supplied transform or the default schedule
      annotator is returned as [Error] before rendering. The default annotator also runs on
      hand-built code unless the caller passes
      [~lowered_transform:(fun o -> Ok (Low_level.Scheduled.whole o))] to stay exactly as written.

      The lowering's code drives codegen, I/O classification, liveness planning and context-node
      settlement alike, so a hand-built {!Ir.Low_level.optimized} is executable rather than only
      analyzable (gh-ocannl-562). A lowering marked {!Ir.Backend_intf.lowering.lw_as_written}
      bypasses pre-transform zero sinking ([buffer_aliasing], {!Ir.Low_level.sink_zero_outs}) and
      the GPU backends' post-transform zero elision ([gpu_elide_covered_zeros],
      {!Ir.Low_level.elide_covered_zeros}). *)

  include Backend_device_common

  val await_within : device -> seconds:float -> bool
  (** [await_within device ~seconds] is {!await} bounded by [seconds] of host wall time
      (gh-ocannl-2134): [true] once the device is idle (having run [await], whose failures it
      raises), [false] when the bound passes first. Completion and a reported failure are checked
      before expiry at every poll. A [false] leaves the device's work outstanding, possibly still
      writing its buffers, and marks the device: from then on {!await} and [await_within] raise
      {!Ir.Backend_intf.Device_wedged} at once, so a release or cleanup refuses rather than blocking
      behind the abandoned work, and frees nothing. Ordinary {!await} is unchanged on an unmarked
      device.

      Boundary: the CPU backend [cc] runs a routine on the calling thread inside the launch, so its
      device is always idle here, and nothing bounds the launch itself; event-level [sync] and
      blocking copies of the lower layers are not covered by the mark. *)

  val link : context -> code -> context routine
  (** Returns the routine for the code's procedure, in a new context derived from the given context.
  *)

  val link_delta :
    context ->
    ?name:string ->
    ?as_written:bool ->
    probe:bool ->
    Low_level.optimized ->
    Low_level.Scheduled.open_ ->
    link_delta
  (** gh-ocannl-1493: [link_delta context ~probe lowered segments] is what {!link}ing, on [context],
      a {!compile_lowered} whose [lowered_transform] received [lowered] and returned [segments]
      would allocate on the device: the pools of the same allocation plan, planned without codegen
      or link and without effect on [lowered], [segments] or [context]. With [~probe:true] those
      pools are also allocated, in the order the link would allocate them and through the same seam,
      and freed before returning on every path; a device that would refuse the link refuses the
      probe with {!Ir.Schedule_outcome.Device_memory_exhausted}. Raises [Invalid_argument] for a
      probe on a backend that cannot free a pool. [~as_written:true] stands for a lowering marked
      {!Ir.Backend_intf.lowering.lw_as_written}, whose zeros are compiled as written (no
      covering-zero elision). *)

  val link_floor :
    context ->
    ?name:string ->
    ?as_written:bool ->
    ?domain:link_floor_domain ->
    probe:bool ->
    Low_level.optimized ->
    link_floor
  (** gh-ocannl-1554: [link_floor context ~probe lowered] is [type link_floor] for the lowering a
      [lowered_transform] receives, planned without codegen or link and without effect on [lowered]
      or [context]. With [~probe:true] the floor's pools — each group's bytes in one request, cut
      only at the pool cap — are also allocated through {!link}'s seam and freed before returning on
      every path; a refusal is {!Ir.Schedule_outcome.Device_memory_exhausted}. That refusal answers
      for every schedule under a page-granular allocator that admits by the total of page-rounded
      requests (the floor's rounded total is never above a candidate's); a contiguous- block or
      fragmentation limit is outside it. Raises [Invalid_argument] for a probe on a backend that
      cannot free a pool. *)

  include
    With_buffer_retrieval_and_syncing
      with type device := device
       and type context := context
       and type event := event
end
