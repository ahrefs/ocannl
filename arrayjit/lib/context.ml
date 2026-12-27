open Base
module Asgns = Ir.Assignments
module Tn = Ir.Tnode
module Nd = Ir.Ndarray
module Idx = Ir.Indexing
module BI = Ir.Backend_intf
module Backends = Backends
module Cc_backend = Cc_backend

(* gh-ocannl-1038: every backend's host-side probes, in one record. Device-free by construction:
   each arm is a function its backend exposes for exactly this, and none of them opens a driver. *)
let host_capabilities () =
  Cc_backend.host_capabilities ()
  @ Cuda_backend_impl.host_capabilities ()
  @ Hip_backend_impl.host_capabilities ()
  @ Metal_backend_impl.host_capabilities ()

module Buffer_key = struct
  module T = struct
    type t = int * BI.buffer_loc [@@deriving compare, sexp]
  end

  include T
  include Comparator.Make (T)
end

(* The backend context rides in [Backends.wrapped_context] -- a closed disjunction over the backend
   singletons' context types (no existential): [Backends.query]/[Backends.with_backend] dispatch
   generic operations, and [copy] correlates two of them ([Backends.pair_contexts]) to recover type
   equality for same-backend transfers. Nothing here matches the constructors: each dispatcher goes
   through the one match [Backends] keeps per direction. *)

(* A fragment as the lineage records it (gh-ocannl-1724): by its node's uid -- never reused -- and
   side, so a context does not keep the nodes of every fragment it compiled alive for diagnostics
   (the refusals take names from the comp or routine at hand). *)
module Fragment_key = struct
  module T = struct
    type t = int * Asgns.side [@@deriving compare, sexp_of]
  end

  include T
  include Comparator.Make (T)

  let of_fragment ((tn, side) : Asgns.Fragment.t) = (tn.Tn.uid, side)
end

(* A routine's tensor-generated part in one gradient's life cycle (gh-ocannl-1744), as the lineage
   records it: whether it zeroes the gradient, and whether its backprop accumulates into it. *)
type grad_role = { gr_id : int; gr_name : string; gr_zeroes : bool; gr_accumulates : bool }

type compile_frontier = {
  last_writer : int Map.M(Tn).t;
      (** For each tnode, the routine_id of the most recent routine that writes it. *)
  last_readers : Set.M(Int).t Map.M(Tn).t;
      (** For each tnode, the set of routine_ids that read it since the last write. *)
  merge_buffer_writer : (Tn.t * int) option;
      (** The node and synthetic routine id of the most recent merge-buffer transfer in this
          compilation lineage. Unlike [last_writer], this names the transient merge slab write, not
          a write to the node's ordinary context buffer. *)
  owners : (int * string) Map.M(Fragment_key).t;
      (** For each tensor-generated code fragment compiled in this lineage, the routine (id, name)
          that owns it (gh-ocannl-1724). Only a successful link adds to it, and nothing removes from
          it: an external write supersedes a value, not the code that computes it. *)
  lineage_routines : Set.M(Int).t;
      (** The routines compiled in this lineage: this context's compile ancestry. *)
  grad_roles : grad_role list Map.M(Int).t;
      (** For each gradient (by node uid) that a routine of this lineage zeroes or accumulates into
          through tensor-generated code ({!Asgns.field-zeroes}, {!Asgns.field-accumulates}), those
          routines, latest first (gh-ocannl-1744). Like [owners], only a successful link adds to it.
      *)
  fetch_defined : (int * string) Map.M(Int).t;
      (** For each node (by uid) whose forward code a routine of this lineage carries as a [Fetch]
          ([forward_fetched]), that routine (id, name) (gh-ocannl-1876): every run of it
          re-establishes the node. Like [owners], only a successful link adds to it. *)
  overwriters : (int * string) Map.M(Int).t;
      (** For each node (by uid) that a routine of this lineage writes other than by a [Fetch]
          ([overwritten]), the latest such routine (gh-ocannl-1876). Like [owners], only a
          successful link adds to it. *)
}
(** Immutable compile-time frontier for execution dependency tracking. Each context carries its own
    frontier; only the context returned by [compile] receives the updated frontier. The original
    context is unchanged. This ensures that sibling compiles (from the same context) produce
    independent routines. *)

(* gh-ocannl-1762: a lifecycle ancestor a wrapper minted on its caller's behalf and returns only a
   descendant of -- [Train.forward_once]'s initialization context, a memory-budget decision context
   -- which the caller therefore cannot release ({!adopt_ancestor}). [holders] counts the release
   units holding it; [release_ancestor] releases it once none does. *)
type minted_hold = { release_ancestor : unit -> unit; depth : int; holders : int Atomic.t }

(* A release unit's holds, and whether its release gave them back yet (once per unit). *)
type minted_entry = { holds : minted_hold list; mutable given_back : bool }

(* A released writer's values can remain in an ancestor-owned buffer. Keep readiness without
   retaining the dead routine id, until another write or the buffer's retirement replaces it. *)
type buffer_writer = Routine_writer of int | Released_writer

type execution_ledger = {
  mutable next_id : int;
  mutable next_context_id : int;
  release_mutex : Stdlib.Mutex.t;
      (** Serializes release-time ledger retirement and [minted_holds] bookkeeping across concurrent
          {!release} calls on the same context or upload forks (gh-ocannl-2547). Never held across
          {!Backends.finalize} or recursive [release_ancestor] calls. *)
  minted_holds : minted_entry Hashtbl.M(Int).t;
      (** By release unit ([context_id]), the ancestors the unit holds ({!adopt_ancestor},
          gh-ocannl-1762): every value of the unit -- a [run] result, a linear upload, the routine's
          compile context -- reaches them through the id. An upload fork takes holds of its own
          ([derive]); a lifecycle child none, since it is released before its ancestors. An entry
          goes once its unit's release has released what it no longer holds. *)
  routine_units : Set.M(Int).t Hashtbl.M(Int).t;
      (** Routine ancestry held by each live release unit. Descendants and upload forks each hold
          their ancestry; record copies sharing the release flag share this entry. *)
  routine_holders : int Hashtbl.M(Int).t;
      (** Number of live release units whose ancestry contains this routine. The last release
          retires its per-routine records without undoing writes to surviving buffers. *)
  routine_names : string Hashtbl.M(Int).t;
      (** Names of routines held by live release units, plus the current synthetic merge fill.
          Released routines disappear once no descendant or upload fork holds their ancestry. *)
  mutable executed : Set.M(Int).t;
  mutable current_writers : buffer_writer Map.M(Buffer_key).t;
      (** The routine whose execution most recently wrote each concrete ordinary buffer, or
          [Released_writer] once its last release unit gives it up: readiness without a routine id.
          Unlike the immutable compile frontier, this follows re-execution order without conflating
          sibling contexts that allocate distinct buffers for the same tnode. External writes remove
          their buffer. A {!release} retires the entries of the locations it gives up, as it does
          [written_buffers]'s ([retire_written], gh-ocannl-1762), so the table does not grow by one
          entry per freed buffer for the life of the root. Nothing depended on the entry before
          that: only [upload_slot] re-issues a location (a released upload leaf's arena tail, to a
          survivor, gh-ocannl-1328), and both of its callers ([from_host], [copy]) record an
          external write over it, and every routine writer here is executed ([run] adds both,
          [rollback_execution] removes both), so it could only ever report "ready". *)
  merge_buffer_readers : (int * int) list Hashtbl.M(Int).t;
      (** [(consumer routine id, owning context id)] by synthetic merge-transfer id, one entry per
          release unit that keeps the consumer live (an upload fork adds one, see [derive]).
          Ownership lets [release] unregister an abandoned candidate that can no longer execute; a
          consumer stays pending while any of its entries remains. *)
  mutable current_merge_buffer_writer : int option;
      (** The synthetic transfer id whose generation currently occupies this lineage's merge slab.
          Replacing it removes the old id from [executed], invalidating its compiled consumers. *)
  mutable poisoned : (string * exn) option;
      (** Set when a launch or synchronization failed in a way that may have left device buffers of
          this lineage partially written (gh-ocannl-536). [Context.run] marks a routine executed
          before the later [sync] can report an asynchronous failure, so the ledger would otherwise
          claim a routine completed that did not. There is no restore API, so the lineage stays
          unusable: every entrypoint re-raises the stored failure, naming the routine. Scratch
          lineages ([timing_ctx]) are separate, so poisoning one does not condemn the caller's
          context. *)
  mutable written_buffers : Set.M(Buffer_key).t;
      (** Every concrete ordinary buffer of this lineage that something has written: a {!run} (its
          outputs), a host upload or a device copy. Unlike [current_writers] it survives external
          writes, because it answers a different question — not "which routine must this one wait
          for" but "has this buffer ever held a value anyone put there", which is what
          [check_lineage_runnable] asks of a read-before-write input (gh-ocannl-1339). Ledger-wide
          and keyed by the concrete buffer rather than by the node or the immutable context value: a
          caller that discarded the context [run] returned does not lose the fact, and a sibling
          that wrote ITS buffer for the same node does not vouch for this one. Shrinks through
          [rollback_execution], by [fresh_writes], and through {!release}, by the locations it gave
          up ([retire_written], gh-ocannl-1738). *)
  fresh_writes : Buffer_key.t list Hashtbl.M(Int).t;
      (** Per routine id, the [written_buffers] entries the routine's latest {!run} introduced —
          what [rollback_execution] withdraws for a run known not to have written. *)
  mutable observed_tokens : int Map.M(Buffer_key).t;
      (** For each device-wide host-literal buffer this lineage wrote or adopted, the write token it
          left there or adopted ([shared_write_tokens], gh-ocannl-1623). A buffer whose current
          token differs was overwritten by another root since. *)
  token_undo : token_undo list Hashtbl.M(Int).t;
      (** Per routine id, the tokens the routine's latest {!run} minted — what [rollback_execution]
          restores for a run known not to have written. *)
  mutable fragment_registry : (int * string) list Map.M(Fragment_key).t;
      (** Routines (id, name) of this root owning each fragment, sibling lineages included
          (gh-ocannl-1724), retired with the last release unit holding each routine. Diagnostic
          only: it lets a requirement refusal name an owner compiled in a sibling lineage. Ownership
          itself is the frontier's [owners] -- a sibling never satisfies a requirement. *)
  mutable zeroing_registry : (int * string) list Map.M(Int).t;
      (** Every routine (id, name) of this root whose computation zeroes each gradient, by the
          gradient's node uid ({!Asgns.field-zeroes}), sibling lineages included (gh-ocannl-1797).
          Diagnostic only, like [fragment_registry], and retired with the last release unit holding
          each routine: it lets the missing-reset hint of [lacks_node_error] name a zeroing compiled
          outside the lineage. Whether a lineage resets a gradient is its frontier's [grad_roles].
      *)
  grad_buffers : grad_buffers Hashtbl.M(Int).t;
      (** Per routine id, the gradient buffers its computation resets and the ones it accumulates
          into without resetting (gh-ocannl-1781), resolved at link -- buffer keys and names, so the
          ledger keeps no node alive. Absent for a routine with neither. *)
  mutable accumulated : int Map.M(Int).t Map.M(Buffer_key).t;
      (** For each gradient buffer, the runs since its last reset of each routine that accumulates
          into it without zeroing it, by routine id (gh-ocannl-1781). A run of a routine zeroing the
          gradient, and a write from outside a run ([record_external_writes]), reset it. Keyed by
          the concrete buffer, like [written_buffers]: a sibling's buffer for the same node is
          another history. Counted per routine, so two routines contributing once each per reset
          (gh-ocannl-1744's common reset) stay legal. *)
  accumulation_undo : accumulation_undo list Hashtbl.M(Int).t;
      (** Per routine id, the [accumulated] entries the routine's latest {!run} changed — what
          [rollback_execution] restores, unless something changed them since. *)
  persist_roles : persist_roles Hashtbl.M(Int).t;
      (** Per routine id, the buffers its computation writes meaning the value to last
          ({!Asgns.field-persists}) and the ones its forward code re-establishes without reading
          them (gh-ocannl-2027), resolved at link. Absent for a routine with none. *)
  mutable persisted : persist_mark Map.M(Buffer_key).t;
      (** For each buffer whose value a run, or a host write ({!set_values} [~persist:true],
          gh-ocannl-2155), wrote meaning it to last, that write (gh-ocannl-2027), until a
          non-persisting write from outside a run ([record_external_writes]) replaces the value
          deliberately. A run of a routine whose forward code re-establishes it is refused instead,
          and a run of any other routine does not supersede it: whether a write covers the whole
          buffer is not known here. Keeps the stepping routine's name: its value outlives the
          routine's release. *)
  persist_undo : persist_undo list Hashtbl.M(Int).t;
      (** Per routine id, the [persisted] entries the routine's latest {!run} changed, for
          [rollback_execution]. *)
}
(** Shared mutable state for execution tracking, allocated once per root context. Shared by
    reference across all contexts derived from the same root. *)

(* gh-ocannl-1781: a gradient a routine accumulates into without zeroing it, as the ledger records
   it at link: its buffer, its node's uid (for the lineage's [grad_roles]) and name, and the runs
   one reset of it spans ([Asgns.field-accumulation_runs], one by default). *)
and unreset_accumulation = { ua_key : Buffer_key.t; ua_uid : int; ua_name : string; ua_runs : int }
and grad_buffers = { gb_resets : Buffer_key.t list; gb_accumulates : unreset_accumulation list }

and accumulation_undo = {
  au_key : Buffer_key.t;
  au_before : int Map.M(Int).t option;
  au_after : int Map.M(Int).t option;
}

(* gh-ocannl-2027: a buffer and its node's name, as [persist_roles] records it. *)
and persist_buffer = { pb_key : Buffer_key.t; pb_name : string }
and persist_roles = { pr_persists : persist_buffer list; pr_recomputes : persist_buffer list }

(* Who wrote a value to last: a run of a routine, or a host write (gh-ocannl-2155) -- no routine, so
   no routine id. *)
and persist_mark = Run_mark of { pm_routine_id : int; pm_routine : string } | Host_mark of string

and persist_undo = {
  pu_key : Buffer_key.t;
  pu_before : persist_mark option;
  pu_after : persist_mark option;
}

(* gh-ocannl-1623: write tokens for the buffers independently created roots SHARE. A node every
   routine of a compile only reads (and that is not a parameter) is laid out in its device's
   [constant_buffer_cache]. Since gh-ocannl-1654 only a host-initialized literal is cached
   device-wide there, uploaded once and resolved by every root on the device to the same location --
   the same [Buffer_key] -- while each root keeps a ledger of its own; any other constant is cached
   per root, so no write can reach another root through it. Host literals are writable through the
   API all the same, and a write one root makes to one ([set_values], a device copy, a routine whose
   later compile writes the node) changes the bytes another root's routine reads, and that root's
   ledger, which saw its own earlier write, still says "written": a silent wrong value. Every write
   into such a buffer mints a fresh token, kept here and in the writing ledger's [observed_tokens];
   a run whose ledger holds a different token for a buffer it reads is refused
   ([check_lineage_runnable]). Within one root the ledger is shared, so its compile siblings always
   agree and keep sharing as before. Keys are constant-cache locations only, and no other location
   is shared across roots (pool ids are minted per device and never reused); a key goes with its
   pool, which the release of its last binder frees (gh-ocannl-1762, [retire_written]). Ordering
   needs no extra edge: roots on one device share its single FIFO runner. *)
and token_undo = {
  tu_key : Buffer_key.t;
  tu_minted : int;
  tu_prev_device : int option;
  tu_prev_observed : int option;
}

let shared_write_tokens : int Map.M(Buffer_key).t Atomic.t =
  Atomic.make (Map.empty (module Buffer_key))

let next_write_token = Atomic.make 0

let update_shared_write_tokens f =
  let rec loop () =
    let cur = Atomic.get shared_write_tokens in
    if Atomic.compare_and_set shared_write_tokens cur (f cur) then () else loop ()
  in
  loop ()

(* Mint a token for [key] in [ledger]'s name; the record says how to undo it. *)
let mint_write_token ledger key =
  let token = Atomic.fetch_and_add next_write_token 1 in
  let prev_device = ref None in
  update_shared_write_tokens (fun m ->
      prev_device := Map.find m key;
      Map.set m ~key ~data:token);
  let undo =
    {
      tu_key = key;
      tu_minted = token;
      tu_prev_device = !prev_device;
      tu_prev_observed = Map.find ledger.observed_tokens key;
    }
  in
  ledger.observed_tokens <- Map.set ledger.observed_tokens ~key ~data:token;
  undo

(* Undo a mint known not to have written, as far as nothing wrote since. *)
let undo_write_token ledger { tu_key = key; tu_minted; tu_prev_device; tu_prev_observed } =
  let restore m prev =
    match prev with None -> Map.remove m key | Some data -> Map.set m ~key ~data
  in
  update_shared_write_tokens (fun m ->
      if Option.equal Int.equal (Map.find m key) (Some tu_minted) then restore m tu_prev_device
      else m);
  if Option.equal Int.equal (Map.find ledger.observed_tokens key) (Some tu_minted) then
    ledger.observed_tokens <- restore ledger.observed_tokens tu_prev_observed

(* Whether another root wrote [key] since [ledger] last wrote or adopted it. *)
let stale_in ledger key =
  match Map.find (Atomic.get shared_write_tokens) key with
  | None -> false
  | Some token -> not (Option.equal Int.equal (Map.find ledger.observed_tokens key) (Some token))

let empty_frontier =
  {
    last_writer = Map.empty (module Tn);
    last_readers = Map.empty (module Tn);
    merge_buffer_writer = None;
    owners = Map.empty (module Fragment_key);
    lineage_routines = Set.empty (module Int);
    grad_roles = Map.empty (module Int);
    fetch_defined = Map.empty (module Int);
    overwriters = Map.empty (module Int);
  }

let create_ledger () =
  {
    next_id = 0;
    next_context_id = 1;
    release_mutex = Stdlib.Mutex.create ();
    minted_holds = Hashtbl.create (module Int);
    routine_units = Hashtbl.create (module Int);
    routine_holders = Hashtbl.create (module Int);
    routine_names = Hashtbl.create (module Int);
    executed = Set.empty (module Int);
    current_writers = Map.empty (module Buffer_key);
    merge_buffer_readers = Hashtbl.create (module Int);
    current_merge_buffer_writer = None;
    poisoned = None;
    written_buffers = Set.empty (module Buffer_key);
    fresh_writes = Hashtbl.create (module Int);
    observed_tokens = Map.empty (module Buffer_key);
    token_undo = Hashtbl.create (module Int);
    fragment_registry = Map.empty (module Fragment_key);
    zeroing_registry = Map.empty (module Int);
    grad_buffers = Hashtbl.create (module Int);
    accumulated = Map.empty (module Buffer_key);
    accumulation_undo = Hashtbl.create (module Int);
    persist_roles = Hashtbl.create (module Int);
    persisted = Map.empty (module Buffer_key);
    persist_undo = Hashtbl.create (module Int);
  }

type t = {
  wrapped : (Backends.wrapped_context[@sexp.opaque]);
  context_id : int;
      (** Identity of this context's release unit, used only to retire ledger registrations when its
          leaf is released. [run] preserves it; [derive] below, the only constructor of derived
          contexts, preserves it for a value of the same backend lifecycle (a linear upload) and
          mints one for a lifecycle child or an upload fork. *)
  ordinal : int;
      (** The backend's device ordinal this context runs on -- what {!Backends.make_context} was
          given. NOT {!Ir.Backend_intf.device.device_id}, which is a process-global counter across
          all backends. *)
  user_release_hooks : ((unit -> unit) list ref[@sexp.opaque]);
      (** This release unit's {!add_release_hook} registrations not yet run successfully
          (gh-ocannl-2807), newest first. Shared and minted exactly as [context_id] is, so a hook
          belongs to the unit it was registered on: a sibling's release, or an upload fork taken
          later, never runs it. Guarded by the upload lineage's
          {!Ir.Backend_intf.field-release_hooks.hooks_mutex}, which {!Backends.finalize} holds while
          it drains the queue and restores a failed hook to it. *)
  initialized_nodes : Set.M(Tn).t;
  host_authorized : Set.M(Tn).t;
      (** Nodes authorized for host reads and non-merge [Context.copy] in this context via explicit
          host uploads ([from_host]/[set_values]/[set_value]) or an authorized [Context.copy]
          transfer. Preserved by [derive]; kept outside [Tnode.Placements] so uploads and copies
          never perturb compile-time placement decisions or [same_lineage_state]. *)
  frontier : (compile_frontier[@sexp.opaque]);
  ledger : (execution_ledger[@sexp.opaque]);
}
[@@deriving sexp_of]

let backend_name ctx = Backends.backend_name (Backends.wrapped_backend ctx.wrapped)

(* The backend facts that decide a derived context's release unit: its release flag, shared along a
   linear upload chain and fresh for a lifecycle child or an upload fork, and its upload lineage,
   shared by an upload fork and fresh for a lifecycle child. *)
let release_flag wrapped = Backends.query wrapped { q = (fun _ c -> c.BI.finalized) }
let upload_lineage wrapped = Backends.query wrapped { q = (fun _ c -> c.BI.upload_arenas) }

(* gh-ocannl-1329: a released context is a dead handle (see {!release}); every public entry point
   that would touch its buffers -- compile, run, sync, the transfers, the decision recorders --
   refuses it here, by its own release flag, rather than reaching a freed pool or pointer. The flag
   is shared exactly by the values that share pools (a linear upload chain), so a still-live sibling
   (a compile sibling, an upload fork) keeps its own flag and keeps working. One atomic read per
   call, at entry points only: nothing below them re-checks.

   gh-ocannl-1462: a released ANCESTOR is refused too. A descendant has a flag of its own, but it
   inherits its ancestors' buffer locations, so releasing an interior node frees pools the
   descendant still binds. The backend context already records the lifecycle chain
   ([BI.context.parent], set by [make_child]) with each node's flag, so the walk below reads it
   rather than keeping a second registry: one atomic read per lifecycle ancestor. An upload fork
   keeps its source's PARENT, not the source, so a fork outliving the chain it forked from is not
   refused. [release] itself does not check: a descendant must still be able to free its own
   pools. *)
(* Read [finalizing] before [finalized]: [Backends.finalize] sets [finalized = true] before
   clearing [finalizing = false], so this order refuses buffer operations checking liveness during
   pool teardown without flickering false across commit, while keeping [finalized] strictly
   post-commit for ledger retirement and [release_minted] (gh-ocannl-2547). Callers must still
   synchronize release with operations already past [check_live]. *)
let is_finalized_or_finalizing c = Atomic.get c.BI.finalizing || Atomic.get c.BI.finalized

let released_ancestor_depth wrapped =
  Backends.query wrapped
    {
      q =
        (fun _ c ->
          let rec walk depth p =
            match p with
            | None -> None
            | Some p when is_finalized_or_finalizing p -> Some depth
            | Some p -> walk (depth + 1) p.BI.parent
          in
          walk 1 c.BI.parent);
    }

let check_live ~fn ctx =
  if Backends.query ctx.wrapped { q = (fun _ c -> is_finalized_or_finalizing c) } then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.%s: context %d (backend %s, device %d) was released by Context.release and is \
             a dead handle: its device buffers are freed. Use a live context -- e.g. a sibling, or \
             recompile from a live ancestor."
            fn ctx.context_id (backend_name ctx) ctx.ordinal);
  Option.iter (released_ancestor_depth ctx.wrapped) ~f:(fun depth ->
      raise
      @@ Utils.User_error
           (Printf.sprintf
              "Context.%s: context %d (backend %s, device %d) descends from a context released by \
               Context.release (its lifecycle ancestor %d level%s up): the device buffers it \
               inherits from that ancestor are freed. Release leaves before their ancestors, or \
               recompile from a live ancestor."
              fn ctx.context_id (backend_name ctx) ctx.ordinal depth
              (if depth = 1 then "" else "s")))

(* The one constructor for a derived logical context — the result of any operation that makes a
   child (compiling, transfers that touch the wrapped context, decision recording). [context_id]
   names a RELEASE UNIT, and the backend context decides which one the result belongs to
   (gh-ocannl-1203).

   A result sharing its argument's release flag is the same unit: an upload continuing a linear
   chain ([Backend_intf.evolve_with_buffer]), or an upload into an existing buffer, which returns
   the backend context unchanged. Releasing either value frees the same pools and sets the same
   flag, so both must retire the same ledger registrations, and the id is preserved: a fresh one
   would strand every merge-buffer reader compiled before the upload, refusing all later refills.

   Any other result is a new unit with a fresh id, so [release] retires exactly the leaf's own
   registrations: a hand-assembled child that kept its parent's id would retire the parent's
   merge-buffer reads along with its own. An upload FORK (same upload lineage, its own flag) is an
   independent leaf keeping the pools of the value it forked, so the readers compiled into that
   value stay live until every leaf holding them is released: their registrations are extended to
   the fork's id.

   The ancestors a wrapper handed the unit ([minted_holds], gh-ocannl-1762) follow the same split:
   the same unit keeps its holds, by its id; an upload fork keeps the source's lifecycle parent, so
   it binds those ancestors' buffers too and takes a hold of its own on each, the last holder's
   release releasing them; a lifecycle child takes none, since its ancestor is released after it
   (release leaves first).

   Frontier updates ride along when the operation produced one. Operations that evolve the SAME
   logical context without touching the wrapped one ([run], [mark_initialized],
   [record_external_writes]) stay plain record updates. *)
let derive ?frontier ctx wrapped =
  let frontier = Option.value frontier ~default:ctx.frontier in
  if phys_equal (release_flag wrapped) (release_flag ctx.wrapped) then
    { ctx with wrapped; frontier }
  else
    let fork = phys_equal (upload_lineage wrapped) (upload_lineage ctx.wrapped) in
    let context_id =
      Stdlib.Mutex.protect ctx.ledger.release_mutex (fun () ->
          let context_id = ctx.ledger.next_context_id in
          ctx.ledger.next_context_id <- context_id + 1;
          if not (Set.is_empty frontier.lineage_routines) then (
            Hashtbl.set ctx.ledger.routine_units ~key:context_id ~data:frontier.lineage_routines;
            Set.iter frontier.lineage_routines ~f:(fun id ->
                Hashtbl.update ctx.ledger.routine_holders id ~f:(fun count ->
                    1 + Option.value count ~default:0)));
          (if fork then
             let readers = ctx.ledger.merge_buffer_readers in
             Hashtbl.map_inplace readers ~f:(fun registered ->
                 List.filter_map registered ~f:(fun (reader_id, owner) ->
                     Option.some_if (owner = ctx.context_id) (reader_id, context_id))
                 @ registered));
          (if fork then
             match Hashtbl.find ctx.ledger.minted_holds ctx.context_id with
             | Some { holds; given_back = false } ->
                 List.iter holds ~f:(fun h -> Atomic.incr h.holders);
                 Hashtbl.set ctx.ledger.minted_holds ~key:context_id
                   ~data:{ holds; given_back = false }
             | Some { given_back = true; _ } | None -> ());
          context_id)
    in
    { ctx with wrapped; context_id; frontier; user_release_hooks = ref [] }

let buffer_key ctx tn =
  Backends.query ctx.wrapped
    {
      q =
        (fun _ c ->
          Option.map (Map.find c.BI.ctx_buffers tn) ~f:(fun loc -> (c.BI.device.device_id, loc)));
    }

let buffer_location ctx tn =
  Option.map (buffer_key ctx tn) ~f:(fun (_, (loc : BI.buffer_loc)) -> (loc.pool_id, loc.offset))

(* [tn]'s buffer key in [ctx] when that buffer is its device's cached host literal for [tn] -- the
   one kind of buffer independently created roots share (gh-ocannl-1623, [shared_write_tokens]):
   every other constant is cached per root (gh-ocannl-1654, [BI.Constant_key]). *)
let shared_constant_key ctx tn =
  Backends.query ctx.wrapped
    {
      q =
        (fun _ c ->
          match Map.find c.BI.ctx_buffers tn with
          | Some loc
            when Option.exists (BI.find_shared_constant c.BI.device tn) ~f:(BI.equal_buffer_loc loc)
            ->
              Some (c.BI.device.device_id, loc)
          | _ -> None);
    }

(* gh-ocannl-1623: how many [BI.context.parent] links [check_live] walks from [ctx]. *)
let lifecycle_depth ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun _ c ->
          let rec walk depth p =
            match p with None -> depth | Some p -> walk (depth + 1) p.BI.parent
          in
          walk 0 c.BI.parent);
    }

(* The context's backend as a first-class module, for the queries that read nothing FROM the
   context: [classify_failure], [static_properties] and [hardware_limits] are backend-level
   functions, so they need no type-recovering dispatch over the wrapped context. *)
let backend_module ctx : (module BI.Backend) =
  Backends.backend_module (Backends.wrapped_backend ctx.wrapped)

type task_handle = Ir.Task.t

type routine = {
  context : t;
  task : task_handle;
  bindings : Idx.lowered_bindings;
  name : string;
  inputs : Set.M(Tn).t;
  shared_reads : Set.M(Tn).t;
  outputs : Set.M(Tn).t;
  written_first : Set.M(Tn).t;
  read_first_undeclared : Set.M(Tn).t;
  routine_id : int;
  execution_deps : Set.M(Int).t;
  requires : Set.M(Asgns.Fragment).t;
  mma : Ir.C_syntax.mma_summary;
  peel : Ir.C_syntax.peel_summary;
  render : Ir.C_syntax.render_summary;
  volatility : Ir.C_syntax.volatility_summary;
  grid : Ir.C_syntax.grid_summary;
  segments : Ir.Low_level.sealed_routine list;
  compiled_kernels : Ir.Compiled_kernels.record list;
}

let can_run ctx routine = Set.is_subset routine.execution_deps ~of_:ctx.ledger.executed

let create_from_backend ~ordinal backend =
  let ledger = create_ledger () in
  {
    wrapped = Backends.make_context ~ordinal backend;
    context_id = 0;
    user_release_hooks = ref [];
    ordinal;
    initialized_nodes = Set.empty (module Tn);
    host_authorized = Set.empty (module Tn);
    frontier = empty_frontier;
    ledger;
  }

(** Create a context from a backend name *)
let create_from_backend_name ~ordinal ~backend_name =
  create_from_backend ~ordinal (Backends.get_backend ~backend_name ())

let cuda ?ordinal () =
  create_from_backend_name ~ordinal:(Option.value ordinal ~default:0) ~backend_name:"cuda"

let hip ?ordinal () =
  create_from_backend_name ~ordinal:(Option.value ordinal ~default:0) ~backend_name:"hip"

let metal ?ordinal () =
  create_from_backend_name ~ordinal:(Option.value ordinal ~default:0) ~backend_name:"metal"

let cpu ?threads () =
  (* Kernel-level CPU parallelism is automatic on both cc backends (pool-rendered Grid loops, see
     [automatic_cpu_schedule]); [threads] > 1 selects the multidev_cc debugging backend, which
     exposes multiple worker-domain devices. *)
  let backend_name = match threads with None | Some 1 -> "cc" | Some _ -> "multidev_cc" in
  create_from_backend_name ~ordinal:0 ~backend_name

let advances_to_next_backend = Backends.advances_to_next_backend

(* gh-ocannl-2801: [Backends.get_backend] owns both the [backend] setting read and the process-
   cached unset-key probe, so [Context.auto ()] and [Backends.get_backend ()] cannot disagree. *)
let auto () = create_from_backend ~ordinal:0 (Backends.get_backend ())

(* What a backend link hands back, minus the backend-typed context (already rewrapped). *)
type link_payload = {
  lp_task : task_handle;
  lp_bindings : Idx.lowered_bindings;
  lp_name : string;
  lp_inputs : Set.M(Tn).t;
  lp_merge_buffer_input : Tn.t option;
  lp_outputs : Set.M(Tn).t;
}

(* What a compile's codegen collects, before any link: the routine's census less the device
   compiler's per-kernel figures, which a backend may only have at link time. *)
type render_census = {
  rc_mma : Ir.C_syntax.mma_summary;
  rc_peel : Ir.C_syntax.peel_summary;
  rc_render : Ir.C_syntax.render_summary;
  rc_volatility : Ir.C_syntax.volatility_summary;
  rc_grid : Ir.C_syntax.grid_summary;
  rc_segments : Ir.Low_level.sealed_routine list;
}

(* The stage between a program and its compiled code: the backend's lowering together with what the
   lineage needs of the program it came from. *)
type lowering = {
  lw_program : Asgns.comp;
      (** The program: lowered into [lw_stage] by [lower], or the one a hand-built lowering carries
          for its demand and lineage metadata ([Asgns.empty_comp] when it carries none). *)
  lw_admitted : (Ir.Low_level.optimize_ctx * compile_frontier) option;
      (** Where [lower] admitted the program: the lineage state it started from, and the compilation
          frontier the lineage rules were decided against. [compile_lowered] takes the lowering on
          that lineage only, and admits the program again where the frontier is another one (a
          hand-built lowering's link keeps its record's lineage state, so one lineage state can
          stand under several frontiers). [None] for a hand-built lowering, which owns its
          provenance and is admitted where it is compiled. *)
  lw_stage : BI.lowering;
}

(* Compiled code, not yet linked: the closure holds the backend's code and the pre-link backend
   context, typed inside the dispatch that produced them; neither holds working pools, which a link
   allocates (gh-ocannl-1440). *)
type code = {
  cd_ctx : t;
  cd_program : Asgns.comp;
  cd_render : render_census;
  cd_compile_kernels : Ir.Compiled_kernels.record list;
  cd_kernels : Ir.Compiled_kernels.record list option Atomic.t;
      (** The per-kernel figures of the compile and the first link (gh-ocannl-1530), which every
          later link of this code reports too: a backend that compiles at link time does so once per
          code value. *)
  cd_link : unit -> Backends.wrapped_context * link_payload;
  cd_classify : Ir.Schedule_outcome.phase -> exn -> Ir.Schedule_outcome.classified_cause option;
  cd_gate : unit -> unit;
      (** The compile's frontend gate (gh-ocannl-1301), which a later link passes again: the session
          or a node may have been discarded since the code was compiled. *)
}

(* gh-ocannl-1440: [Utils.backend_compiles], counted here for code generation and by a backend for a
   device compile it defers to link time. *)
let backend_compiles = Utils.backend_compiles

(** Whether [tn] has a device buffer allocated in this context. *)
let mem ctx (tn : Tn.t) : bool =
  Backends.query ctx.wrapped { q = (fun _ c -> Map.mem c.BI.ctx_buffers tn) }

let placements ctx =
  Backends.query ctx.wrapped { q = (fun _ c -> c.BI.optimize_ctx.Ir.Low_level.placements) }

let inherits_computation ctx tn =
  Backends.query ctx.wrapped
    { q = (fun _ c -> Map.mem c.BI.optimize_ctx.Ir.Low_level.computations tn) }

(* gh-ocannl-1876: {!Asgns.forward_fetched} over a lineage: [frontier] answers for a parent another
   routine of it fetches. Shapes are settled here, lowering being the next step. *)
let forward_fetched plc frontier comp =
  Asgns.forward_fetched
    ~fetched_elsewhere:(fun tn -> Map.mem frontier.fetch_defined tn.Tn.uid)
    ~view_aliases:(fun ~array ~sliced ->
      Option.exists (Tn.Placements.alias_of_open plc array) ~f:(fun (parent, _) ->
          Tn.equal parent sliced))
    comp

(* The nodes [comp] writes other than by a [Fetch]: [Rev_sides]' buffers, any other [Accum_op]'s and
   [Set_vec_unop]'s [lhs]. The literal guard also counts fetches into ndarray-backed nodes. Their
   forward fragment can be owned by the same comp even though it carries no defining fetch. *)
let overwritten ?(include_ndarray_fetches = false) (comp : Asgns.comp) =
  let add acc = function Asgns.Node tn -> Set.add acc tn | Asgns.Merge_buffer _ -> acc in
  Asgns.fold_leaves comp.asgns
    ~init:(Set.empty (module Tn))
    ~f:(fun acc -> function
      | Asgns.Accum_op { rhs = Rev_sides { lhses; _ }; _ } ->
          Array.fold lhses ~init:acc ~f:(fun acc buf ->
              Option.value_map buf ~default:acc ~f:(add acc))
      | Asgns.Accum_op { lhs; _ } | Asgns.Set_vec_unop { lhs; _ } -> Set.add acc lhs
      | Asgns.Fetch { array; _ } when include_ndarray_fetches && Tn.ndarray_backed array ->
          Set.add acc array
      | Asgns.Fetch _ -> acc)

(* gh-ocannl-2027: the buffer a write to [tn] reaches -- a confirmed slice alias's parent's. *)
let rec persist_storage plc tn =
  match Tn.Placements.alias_of_open plc tn with
  | Some (parent, _) -> persist_storage plc parent
  | None -> tn

(* gh-ocannl-2027: the buffers [comp] writes meaning the value to last, and the ones its forward
   code re-establishes without reading them ({!Asgns.forward_recomputed} over a node whose [Fwd]
   fragment [comp] owns), the recomputation [run] refuses over a persisting write's value. A node
   with no buffer in [ctx] -- virtual, [Local] -- holds nothing across runs. *)
let record_persist_roles ctx id (comp : Asgns.comp) =
  let persist_storage = persist_storage (placements ctx) in
  let buffers nodes =
    Set.to_list (Set.map (module Tn) nodes ~f:persist_storage)
    |> List.filter_map ~f:(fun tn ->
        Option.map (buffer_key ctx tn) ~f:(fun pb_key ->
            { pb_key; pb_name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn) }))
  in
  let pr_persists = buffers comp.Asgns.persists in
  let pr_recomputes =
    buffers
      (Set.filter
         (Set.map (module Tn) (Asgns.forward_recomputed comp) ~f:persist_storage)
         ~f:(fun tn -> Set.mem comp.Asgns.owned (tn, Asgns.Fwd)))
  in
  if not (List.is_empty pr_persists && List.is_empty pr_recomputes) then
    Hashtbl.set ctx.ledger.persist_roles ~key:id ~data:{ pr_persists; pr_recomputes }

let link_dependencies frontier
    {
      lp_inputs = backend_inputs;
      lp_outputs = backend_outputs;
      lp_merge_buffer_input = merge_buffer_input;
      _;
    } =
  (* Use the backend routine's precise access sets for dependency tracking. [backend_inputs] =
     materialized read-only and read-before-write nodes. A merge-buffer input is a separate read of
     the transfer slab: it depends on the synthetic transfer routine recorded by [copy], not on a
     writer of the node's ordinary context buffer. [backend_outputs] = all materialized written-to
     nodes. *)
  let empty_int_set = Set.empty (module Int) in

  (* RAW: for each ordinary input, depend on its last writer. *)
  let deps =
    Set.fold backend_inputs ~init:empty_int_set ~f:(fun deps tn ->
        match Map.find frontier.last_writer tn with
        | Some writer_id -> Set.add deps writer_id
        | None -> deps)
  in

  (* The backend's static merge-node check has already established the same node identity on its
     wrapped context. Mirror that invariant in the execution frontier and attach the consumer to the
     transfer routine that actually filled the slab. *)
  let deps =
    match (merge_buffer_input, frontier.merge_buffer_writer) with
    | None, _ -> deps
    | Some input, Some (transferred, transfer_id) when Tn.equal input transferred ->
        Set.add deps transfer_id
    | Some input, _ ->
        failwith
          (Stdlib.Format.asprintf
             "Context.compile: backend accepted merge-buffer input %a without a matching \
              execution-frontier transfer"
             Tn.Debug_name.pp (Tn.debug_name input))
  in

  (* WAW + WAR: for each backend output, depend on last writer and all last readers *)
  Set.fold backend_outputs ~init:deps ~f:(fun deps tn ->
      let deps =
        match Map.find frontier.last_writer tn with
        | Some writer_id -> Set.add deps writer_id
        | None -> deps
      in
      match Map.find frontier.last_readers tn with
      | Some readers -> Set.union deps readers
      | None -> deps)

let register_fragments_and_advance ~plc ctx comp ~id
    { lp_name = name; lp_inputs = backend_inputs; lp_outputs = backend_outputs; _ } =
  let frontier = ctx.frontier in
  let empty_int_set = Set.empty (module Int) in
  (* Build updated frontier (immutable — only in returned context) *)
  let new_last_writer =
    Set.fold backend_outputs ~init:frontier.last_writer ~f:(fun lw tn ->
        Map.set lw ~key:tn ~data:id)
  in
  let new_last_readers =
    Set.fold backend_outputs ~init:frontier.last_readers ~f:(fun lr tn -> Map.remove lr tn)
  in
  let pure_inputs = Set.diff backend_inputs backend_outputs in
  let new_last_readers =
    Set.fold pure_inputs ~init:new_last_readers ~f:(fun lr tn ->
        let existing = Option.value (Map.find lr tn) ~default:empty_int_set in
        Map.set lr ~key:tn ~data:(Set.add existing id))
  in
  (* gh-ocannl-1724: the fragments this routine owns join the returned lineage only (a sibling
     compiled from [ctx] does not see them), and the root's diagnostic registry. *)
  let owners =
    Set.fold comp.Asgns.owned ~init:frontier.owners ~f:(fun owners fragment ->
        Map.set owners ~key:(Fragment_key.of_fragment fragment) ~data:(id, name))
  in
  ctx.ledger.fragment_registry <-
    Set.fold comp.Asgns.owned ~init:ctx.ledger.fragment_registry ~f:(fun registry fragment ->
        Map.add_multi registry ~key:(Fragment_key.of_fragment fragment) ~data:(id, name));
  ctx.ledger.zeroing_registry <-
    Set.fold comp.Asgns.zeroes ~init:ctx.ledger.zeroing_registry ~f:(fun registry grad ->
        Map.add_multi registry ~key:grad.Tn.uid ~data:(id, name));
  let grad_roles =
    Set.fold (Set.union comp.Asgns.zeroes comp.Asgns.accumulates) ~init:frontier.grad_roles
      ~f:(fun roles grad ->
        Map.add_multi roles ~key:grad.Tn.uid
          ~data:
            {
              gr_id = id;
              gr_name = name;
              gr_zeroes = Set.mem comp.Asgns.zeroes grad;
              gr_accumulates = Set.mem comp.Asgns.accumulates grad;
            })
  in
  (* gh-ocannl-1876: likewise the nodes this routine fetch-defines and the ones it overwrites. *)
  let record nodes map =
    Set.fold nodes ~init:map ~f:(fun map tn -> Map.set map ~key:tn.Tn.uid ~data:(id, name))
  in
  {
    frontier with
    last_writer = new_last_writer;
    last_readers = new_last_readers;
    owners;
    lineage_routines = Set.add frontier.lineage_routines id;
    grad_roles;
    fetch_defined = record (forward_fetched plc frontier comp) frontier.fetch_defined;
    overwriters = record (overwritten comp) frontier.overwriters;
  }

let register_link_buffers updated_ctx comp ~id ~merge_buffer_input =
  (* gh-ocannl-1781: the gradient buffers this routine resets and accumulates into without zeroing
     -- the ones its context holds; a gradient left [Local] or virtual lives within one run. *)
  (let key tn = buffer_key updated_ctx tn in
   let gb_resets = List.filter_map (Set.to_list comp.Asgns.zeroes) ~f:key in
   let gb_accumulates =
     Set.to_list (Set.diff comp.Asgns.accumulates comp.Asgns.zeroes)
     |> List.filter_map ~f:(fun tn ->
         Option.map (key tn) ~f:(fun ua_key ->
             {
               ua_key;
               ua_uid = tn.Tn.uid;
               ua_name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn);
               ua_runs =
                 Option.value (Map.find comp.Asgns.accumulation_runs tn) ~default:1 |> Int.max 1;
             }))
   in
   if not (List.is_empty gb_resets && List.is_empty gb_accumulates) then
     Hashtbl.set updated_ctx.ledger.grad_buffers ~key:id ~data:{ gb_resets; gb_accumulates });
  record_persist_roles updated_ctx id comp;
  Option.iter merge_buffer_input ~f:(fun _ ->
      let _, transfer_id =
        Option.value_exn ~here:[%here] updated_ctx.frontier.merge_buffer_writer
      in
      Hashtbl.update updated_ctx.ledger.merge_buffer_readers transfer_id ~f:(fun readers ->
          (id, updated_ctx.context_id) :: Option.value readers ~default:[]))

(* The ledger, frontier and routine record of a link. *)
let finish_link ctx comp wrapped
    ({
       lp_task = task;
       lp_bindings = lowered_bindings;
       lp_name = name;
       lp_inputs = backend_inputs;
       lp_merge_buffer_input = merge_buffer_input;
       lp_outputs = backend_outputs;
     } as payload)
    {
      rc_mma = mma;
      rc_peel = peel;
      rc_render = render;
      rc_volatility = volatility;
      rc_grid = grid;
      rc_segments = segments;
    } compiled_kernels =
  (* Allocate unique ID from shared ledger *)
  let id = ctx.ledger.next_id in
  ctx.ledger.next_id <- id + 1;

  (* Dependencies read the parent frontier. Only the returned lineage sees this routine as a
     writer. *)
  let deps = link_dependencies ctx.frontier payload in

  let plc = Backends.query wrapped { q = (fun _ c -> c.BI.optimize_ctx.Ir.Low_level.placements) } in
  let new_frontier = register_fragments_and_advance ~plc ctx comp ~id payload in

  (* Register in shared ledger *)
  Hashtbl.set ctx.ledger.routine_names ~key:id ~data:name;
  let updated_ctx = derive ~frontier:new_frontier ctx wrapped in
  register_link_buffers updated_ctx comp ~id ~merge_buffer_input;

  (* Required inputs for the initialization check below: the backend routine's materialized
     read-only / read-before-write nodes, resolved against this compile's placements (the
     context-scoped memory-modes split removed the pre-lowering [context_nodes] settlement). Nodes
     with registered host initialization data (ndarray-backed literals, loaded tensors)
     self-initialize at link time from [Host_inits] (gh-ocannl-333), so they are excluded. *)
  (* Embedding only excuses nodes the routine writes: a read-only embedded node has no
     initialization in this routine (gh-ocannl-2023). It owes the same written-buffer or
     zero-valid evidence as any other input. *)
  let read_inputs = Set.diff backend_inputs (Set.inter comp.Asgns.embedded_nodes backend_outputs) in
  let inputs = Set.filter read_inputs ~f:(fun tn -> not (Ir.Host_inits.mem tn)) in
  (* gh-ocannl-1623: the reads whose buffers are device-wide host literals, which another root may
     overwrite -- [run] refuses a stale one ([shared_write_tokens]). *)
  let shared_reads =
    Set.filter read_inputs ~f:(fun tn -> Option.is_some (shared_constant_key updated_ctx tn))
  in

  (* Outputs are all nodes written by the computation *)
  let outputs = backend_outputs in
  (* Against the backend's raw read set, not [inputs]: an embedded node a routine reads first is
     state it starts from allocation's zero ([Train.sgd_one]'s momentum), left out of [inputs]
     because the routine carries that initialization, not because it is written first. *)
  let written_first =
    Set.filter (Set.diff outputs backend_inputs) ~f:(fun tn -> not (Ir.Host_inits.mem tn))
  in
  (* gh-ocannl-1966: the embedded nodes the raw read set calls read first and nothing declares to
     start from zero. Not refused: the raw read set is conservative, so this holds correct routines
     too (a vectorized write whose cell reads have unknown coverage, a read of a padded margin). An
     accumulation opening with [=+] declares its own start (gh-ocannl-2013). *)
  let read_first_undeclared =
    let from_zero = Asgns.accumulates_from_zero comp in
    Set.filter
      (Set.inter (Set.inter outputs backend_inputs) comp.Asgns.embedded_nodes)
      ~f:(fun tn -> not (Ir.Host_inits.mem tn || Tn.is_zero_valid tn || Set.mem from_zero tn))
  in
  let routine =
    {
      context = updated_ctx;
      task;
      bindings = lowered_bindings;
      name;
      inputs;
      shared_reads;
      outputs;
      written_first;
      read_first_undeclared;
      routine_id = id;
      execution_deps = deps;
      requires = comp.Asgns.requires;
      mma;
      peel;
      render;
      volatility;
      grid;
      segments;
      compiled_kernels;
    }
  in

  (updated_ctx, routine)

let payload_of (r : _ BI.routine) =
  {
    lp_task = r.BI.schedule;
    lp_bindings = r.BI.bindings;
    lp_name = r.BI.name;
    lp_inputs = r.BI.inputs;
    lp_merge_buffer_input = r.BI.merge_buffer_input;
    lp_outputs = r.BI.outputs;
  }

(* The frontend's session gate and stale-node check (gh-ocannl-1301), run by every entry point that
   lowers a program: a tainted inference session lowers nothing, and no program is lowered over a
   node the frontend discarded -- lowering forces the nodes' dims, which for a discarded node would
   fail as an unrelated shape error rather than name the rewind (gh-ocannl-1505). *)
let frontend_gate ?as_written comp =
  Tn.run_session_gate ();
  Option.iter (Tn.get_validity_check ()) ~f:(fun check ->
      let primary, policy_only = Asgns.comp_nodes comp in
      Set.iter primary ~f:check;
      (* A hand-built lowering stands in for the comp's: its nodes are the ones that run. *)
      Option.iter as_written ~f:(fun (p : Ir.Low_level.optimized) ->
          Map.keys p.traced_store
          |> List.sort ~compare:(Ir.Low_level.layout_order p)
          |> List.iter ~f:check);
      (* Preserve the first refusal even when an older node occurs only in metadata. *)
      Set.iter policy_only ~f:check)

(* gh-ocannl-2027: a computation that re-establishes, without reading it, a node it means a write to
   last ({!Asgns.persists_undone}) undoes that write on every run -- its own forward recomputing the
   node it steps, a write sequenced into a forward, a step sequenced before the forward. Unlike a
   separate forward ([run]'s refusal), this one cannot have run once before the steps: it carries
   them. Decided over the whole computation, before lowering. *)
let check_persists_kept ?name (comp : Asgns.comp) =
  let undone = Asgns.persists_undone comp in
  if not (Set.is_empty undone) then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.compile%s: this computation writes nodes meaning the write to last (an \
             optimizer step, gh-ocannl-2027) and also re-establishes them without reading them, so \
             each run undoes the step: %s. A computed node -- its forward code in this computation \
             recomputes it -- does not hold a step; materializing it changes nothing. Step what it \
             is computed from instead, or optimize a data-backed input (Operation.init \
             ~mutable_:true ~grad_spec:Require_grad) or a parameter."
            (match name with None -> "" | Some n -> " (" ^ n ^ ")")
            (String.concat ~sep:", "
               (List.map (Set.to_list undone) ~f:(fun tn ->
                    Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))))

(* The stale-node check alone, for the entry points over one node (host transfers, copies): run
   before anything of [tn] is forced, for the same reason (gh-ocannl-1505). *)
let check_node_valid tn = Tn.check_valid tn

(* gh-ocannl-1876: a routine's forward [Fetch] re-establishes a fetch-defined node on every run, so
   any other write to it in the lineage -- an optimizer step ([Train.sgd_one], which sees no loss to
   check against), a hand-written [%cd] update -- is silently undone the next time that routine
   runs, or at once when the write precedes the fetch. Refused in either compile order, and within
   one routine, before lowering. Siblings are alternatives and never collide. A host write, which no
   routine carries, is {!check_host_write_lasts}'s (gh-ocannl-1959). *)
let check_no_fetch_overwrite ?name ~plc ctx (comp : Asgns.comp) =
  let fetched = forward_fetched plc ctx.frontier comp and written = overwritten comp in
  let routine (id, name) = Printf.sprintf "routine %s (id=%d)" name id in
  let conflicts =
    Set.to_list (Set.union fetched written)
    |> List.filter_map ~f:(fun tn ->
        let uid = tn.Tn.uid in
        match
          ( Set.mem fetched tn,
            Set.mem written tn,
            Map.find ctx.frontier.fetch_defined uid,
            Map.find ctx.frontier.overwriters uid )
        with
        | true, true, _, _ ->
            Some
              (Stdlib.Format.asprintf
                 "%a: this computation carries its forward code, a fetch, and also writes it"
                 Tn.Debug_name.pp (Tn.debug_name tn))
        | false, true, Some owner, _ ->
            Some
              (Stdlib.Format.asprintf
                 "%a: %s carries its forward code, a fetch, and this computation writes it"
                 Tn.Debug_name.pp (Tn.debug_name tn) (routine owner))
        | true, false, _, Some writer ->
            Some
              (Stdlib.Format.asprintf
                 "%a: %s writes it, and this computation carries its forward code, a fetch"
                 Tn.Debug_name.pp (Tn.debug_name tn) (routine writer))
        | _ -> None)
  in
  if not (List.is_empty conflicts) then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.compile%s: this computation and this context's lineage write nodes that a \
             forward fetch re-establishes on every run (gh-ocannl-1876): %s. A fetch-defined node \
             -- a Tensor.term_init or literal with at most limit_constant_fill_size values, a \
             range, an embedded symbol, a slice of one or a slice lowering to a copy -- is code, \
             not data: each run of the routine carrying its forward code fetches its value again, \
             silently undoing the write (an optimizer step on it never accumulates). Build a node \
             that is to be updated data-backed, with Operation.init ~mutable_:true \
             (~grad_spec:Require_grad for an optimized input), or make it a parameter, whose \
             initializer runs once (Train.init_params); write a sliced node through its parent. A \
             sibling, compiled from a context that does not descend from the other routine, is an \
             alternative and is not refused."
            (match name with None -> "" | Some n -> " (" ^ n ^ ")")
            (String.concat ~sep:"; " conflicts))

(* The literal a write to [tn] would land in: [tn] itself or, through its [\@|] slice views, the
   parent it is a view of, when that node's values are declared forever equal to its registered
   host-init data ([Tn.known_host_constant]: a host-constant [TDSL.ndarray] or [Operation.init], or
   a [TDSL.number] with its [Effectively_constant] intent). The one predicate behind the routine
   refusal {!check_no_literal_write} and the host refusal {!check_host_write_lasts}. *)
let rec literal_of tn =
  if Tn.known_host_constant tn then Some tn
  else Option.bind (Tn.slice_of tn) ~f:(fun (parent, _) -> literal_of parent)

(* gh-ocannl-2104: {!check_host_write_lasts}'s gh-ocannl-2021 rule for a routine write. A literal's
   values are declared forever equal to its registered host-init data ([Tn.known_host_constant]),
   and every consumer of that contract reads the registered values, not the buffer a routine wrote:
   a hoisted [Stage] packs them at link time ([Schedule.hoistable_constant]), and a materialized
   small literal self-initializes from them at link time
   ([Low_level.hosted_constant_inits_to_link_time]). So a write other than the literal's own fetch
   -- an [Accum_op], [Set_vec_unop] or [Rev_sides] target, directly or through a slice view of it --
   is refused, at any size, in any lineage, before lowering. An ndarray-backed literal already has
   its data, so a [Fetch] into it is also a write. A small literal whose forward the same
   computation carries was already refused as fetch-defined (gh-ocannl-1876). This check runs first
   so a literal is named as one at every size. *)
let check_no_literal_write ?name (comp : Asgns.comp) =
  let conflicts =
    Set.to_list (overwritten ~include_ndarray_fetches:true comp)
    |> List.filter_map ~f:(fun tn ->
        Option.map (literal_of tn) ~f:(fun lit ->
            Stdlib.Format.asprintf "%a%s" Tn.Debug_name.pp (Tn.debug_name tn)
              (if Tn.equal lit tn then ""
               else Stdlib.Format.asprintf " (a view of %a)" Tn.Debug_name.pp (Tn.debug_name lit))))
  in
  if not (List.is_empty conflicts) then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.compile%s: this computation writes a literal with constant host values \
             (gh-ocannl-2104): %s. A literal's values are declared fixed at construction: a \
             hoisted schedule reads its registered values, so a routine reading it would silently \
             ignore the write, regardless of limit_constant_fill_size. Build a node that is to be \
             updated as mutable data, with Operation.init ~mutable_:true (~grad_spec:Require_grad \
             for an optimized input) or Train.host_scalar, use TDSL.wrap or TDSL.rebatch for \
             ndarray data, or make it a parameter (TDSL.param ~param_init:(TDSL.ndarray ...))."
            (match name with None -> "" | Some n -> " (" ^ n ^ ")")
            (String.concat ~sep:"; " conflicts))

(* gh-ocannl-1724: every tensor-generated fragment is compiled into exactly one routine of a
   lineage. A backprop fragment is a [+=], so a second copy double-counts a gradient; a second
   forward copy is a reuse the caller meant as [Context.run] of the first routine. Siblings
   (compiled from a context that does not descend from the owner) are alternatives and never
   collide. *)
let check_no_duplicate_fragments ?name ctx (comp : Asgns.comp) =
  let duplicates =
    Set.to_list comp.owned
    |> List.filter_map ~f:(fun fragment ->
        Option.map
          (Map.find ctx.frontier.owners (Fragment_key.of_fragment fragment))
          ~f:(fun owner -> (fragment, owner)))
  in
  if not (List.is_empty duplicates) then
    let listed =
      List.map duplicates ~f:(fun (fragment, (id, owner)) ->
          Printf.sprintf "%s (compiled by routine %s, id=%d)"
            (Asgns.Fragment.describe fragment)
            owner id)
      |> String.concat ~sep:"; "
    in
    let guidance =
      if List.for_all duplicates ~f:(fun ((_, side), _) -> Asgns.equal_side side Asgns.Fwd) then
        "A fragment is compiled into one routine of a lineage. Run the earlier routine again with \
         Context.run instead of recompiling it. If the owner is a %cd reader of a forward root, it \
         embeds its whole forward code, including its inputs' fetches: running that routine \
         computes the tensor too. To keep separate forward and reader routines, rebuild the \
         sequence and compile Train.forward on the tensor before constructing the reader so the \
         reader reads the computed value. To compile an alternative version, compile from a \
         context that does not descend from the owning routine (a sibling)."
      else
        "A fragment is compiled into one routine of a lineage -- a second copy of a backprop \
         fragment would double-count a gradient. Run the earlier routine again with Context.run \
         instead of recompiling it; to compile an alternative version, compile from a context that \
         does not descend from that routine (a sibling)."
    in
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.compile%s: this computation carries code fragments already compiled in this \
             context's lineage: %s. %s"
            (match name with None -> "" | Some n -> " (" ^ n ^ ")")
            listed guidance)

(* gh-ocannl-1744: [Tensor.op] carries a shared operand's gradient zeroing in its first-constructed
   consumer only -- together with the operand's backprop -- while every consumer's own gradient code
   accumulates into it. Two routines of a lineage that accumulate into one gradient are therefore
   correct together only under a common reset: a zeroing compiled before both (so it is an execution
   dependency of the first), carried by neither, and with no other zeroing after the first
   accumulation (which would discard it). And a contribution compiled after the routine that
   propagates from the gradient never reaches the gradients below it: the propagation is ordered
   before it, and the next cycle's reset discards it. Both are refused here, before lowering;
   [Context.join] (gh-ocannl-1742) is to lift the first by hoisting the zeroing. Siblings are
   alternatives and never collide. This is compile-time compatibility only: the order of later
   [run]s is the caller's. *)
let check_shared_gradient_reset ?name ctx (comp : Asgns.comp) =
  let this =
    Option.value_or_thunk name ~default:(fun () ->
        Option.value (Asgns.derived_name comp.asgns) ~default:"(unnamed)")
  in
  let routine { gr_id; gr_name; _ } = Printf.sprintf "%s (id=%d)" gr_name gr_id in
  let conflict grad =
    let roles = Map.find_multi ctx.frontier.grad_roles grad.Tn.uid in
    let accumulators = List.filter roles ~f:(fun r -> r.gr_accumulates) in
    let propagation = Map.find ctx.frontier.owners (Fragment_key.of_fragment (grad, Asgns.Bprop)) in
    let shared reason (other : grad_role) =
      Some
        (Stdlib.Format.asprintf "%a, also accumulated into by routine %s: %s" Tn.Debug_name.pp
           (Tn.debug_name grad) (routine other) reason)
    in
    match (propagation, List.last accumulators) with
    | Some (owner_id, owner), _ when not (Set.mem comp.owned (grad, Asgns.Bprop)) ->
        Some
          (Stdlib.Format.asprintf
             "%a: routine %s (id=%d) already propagates from it, so this contribution is compiled \
              after the propagation and never reaches the gradients below it -- compile the \
              contributing routine first and the one carrying that backprop last"
             Tn.Debug_name.pp (Tn.debug_name grad) owner owner_id)
    | _, None -> None
    | _, Some first -> (
        let zeroers = List.filter roles ~f:(fun r -> r.gr_zeroes && not r.gr_accumulates) in
        match
          ( Set.mem comp.zeroes grad,
            List.find accumulators ~f:(fun r -> r.gr_zeroes),
            List.find zeroers ~f:(fun z -> z.gr_id > first.gr_id) )
        with
        | true, _, _ ->
            shared
              "this computation zeroes it itself, discarding the other's contribution whenever it \
               runs after it"
              first
        | false, Some zeroing, _ ->
            shared
              "that routine zeroes it itself, discarding this computation's contribution whenever \
               it runs after it"
              zeroing
        | false, None, Some late ->
            shared
              (Printf.sprintf
                 "routine %s zeroes it after the first accumulation was compiled, discarding that \
                  contribution"
                 (routine late))
              first
        | false, None, None when List.is_empty zeroers ->
            shared "no zeroing of it is compiled in this lineage before both" first
        | false, None, None -> None)
  in
  let conflicts = List.filter_map (Set.to_list comp.accumulates) ~f:conflict in
  if not (List.is_empty conflicts) then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.compile (%s): this computation's backprop accumulates into gradients that \
             another routine of this context's lineage also accumulates into, or already \
             propagates from, without a common zeroing ordered before both (gh-ocannl-1744): %s. A \
             tensor shared by two losses (a Require_grad input, a parameter, a trunk) receives \
             each loss's contribution from that loss's routine, but only its first-constructed \
             consumer zeroes and propagates its gradient. Compute the objectives in one routine \
             (one loss over their sum, one Train.grad_update), or compile a zeroing of the shared \
             gradient first (Train.zero_params_grads ~params) and then routines accumulating into \
             it that do not zero it (Train.grad_update ~accum_steps). A sibling, compiled from a \
             context that does not descend from the other routine, is an alternative and is not \
             refused."
            this
            (String.concat ~sep:"; " conflicts))

(* The frontier deciding which routines count as a routine's lineage at run time: the running
   context's, when it descends from the routine's compile -- same root, and the routine among its
   compile ancestry -- so an owner compiled after the routine counts; otherwise the routine's own
   compile context's, i.e. the routine and its ancestors. A sibling's never counts. *)
let lineage_frontier ctx routine =
  if
    phys_equal ctx.ledger routine.context.ledger
    && Set.mem ctx.frontier.lineage_routines routine.routine_id
  then ctx.frontier
  else routine.context.frontier

let sibling_owners ctx frontier fragment =
  Map.find_multi ctx.ledger.fragment_registry (Fragment_key.of_fragment fragment)
  |> List.filter ~f:(fun (id, _) -> not (Set.mem frontier.lineage_routines id))

let describe_owners owners =
  List.rev owners
  |> List.map ~f:(fun (id, name) -> Printf.sprintf "%s (id=%d)" name id)
  |> String.concat ~sep:", "

(* gh-ocannl-1724: a routine whose gradient writes flow into a backprop fragment it does not carry
   needs that fragment owned in its own lineage -- otherwise nothing ever propagates from that
   gradient, and the drop is silent (the dangling write is dead code). Checked at run, not at
   compile: the owner may legitimately be compiled after the routine. *)
(* A required fragment's description, with any owner the root compiled outside [frontier]. *)
let describe_unmet ctx frontier fragment =
  let described = Asgns.Fragment.describe fragment in
  match sibling_owners ctx frontier fragment with
  | [] -> described ^ " (no routine of this root context compiled it)"
  | owners ->
      Printf.sprintf
        "%s (owned by %s, compiled outside this lineage -- in a sibling, or after the context this \
         runs from -- which does not count: a sibling is an alternative, not a part of this \
         computation)"
        described (describe_owners owners)

let check_requirements ctx routine =
  let frontier = lineage_frontier ctx routine in
  let unmet =
    Set.filter routine.requires ~f:(fun f ->
        not (Map.mem frontier.owners (Fragment_key.of_fragment f)))
  in
  if not (Set.is_empty unmet) then
    let listed =
      Set.to_list unmet |> List.map ~f:(describe_unmet ctx frontier) |> String.concat ~sep:"; "
    in
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.run: routine %s accumulates into gradients whose backprop code no routine of \
             its lineage carries: %s. That backprop was embedded in another tensor's when it was \
             built, or handed out to an earlier Train.grad_update. Compile the routine carrying it \
             in this lineage: compile one of the two routines from the context the other's compile \
             returned, and run from the later context."
            routine.name listed)

(* The public form of a backend's missing-prior-node failure, with what the lineage knows about the
   node. When the computation requires a backprop fragment propagating from it (gh-ocannl-1724), the
   dangling gradient is materialized, so the link fails before [run]'s requirement check could.
   Otherwise, when the computation's own gradient code accumulates into it, the missing node is a
   gradient whose reset this computation does not carry: [Tensor.op] embeds an operand's gradient
   (and carries its zeroing) only while the operand is still a backprop root, and an embedded node
   is allocated by the routine rather than demanded of the context. So no accumulating operation of
   this computation found the operand a root: an earlier-constructed consumer had taken its backprop
   and zeroing (gh-ocannl-1744), and -- as no routine of the lineage zeroes it -- that consumer is
   not compiled here. The lineage cannot tell which consumer, nor whether it was evaluated
   forward-only or compiled elsewhere, so the message names the typical case as typical. A consumer
   reclaimed with its backprop unconsumed gives the reset back (gh-ocannl-1804), so a computation
   built after that lands here only if the GC had not got to it yet: the message says so. *)
let lacks_node_error ctx (comp : Asgns.comp) tn =
  let base =
    Stdlib.Format.asprintf "The linked context lacks node %a" Tn.Debug_name.pp (Tn.debug_name tn)
  in
  let fragment = (tn, Asgns.Bprop) in
  if
    Set.mem comp.requires fragment
    && not (Map.mem ctx.frontier.owners (Fragment_key.of_fragment fragment))
  then
    Utils.User_error
      (Stdlib.Format.asprintf
         "%s: no routine in this lineage propagates from %a -- this computation accumulates into \
          it, but %s. Compile the routine carrying that backprop first, and compile this one from \
          the context its compile returned."
         base Tn.Debug_name.pp (Tn.debug_name tn)
         (describe_unmet ctx ctx.frontier fragment))
  else if
    Set.mem comp.accumulates tn
    && (not (Set.mem comp.zeroes tn))
    && (not (Set.mem comp.embedded_nodes tn))
    && not
         (List.exists (Map.find_multi ctx.frontier.grad_roles tn.Tn.uid) ~f:(fun r -> r.gr_zeroes))
  then
    (* gh-ocannl-1797: the root's routines zeroing it outside this lineage, as [sibling_owners]
       finds a fragment's owners (the lineage's own zero none of it, by the test above). *)
    let outside =
      match
        Map.find_multi ctx.ledger.zeroing_registry tn.Tn.uid
        |> List.filter ~f:(fun (id, _) -> not (Set.mem ctx.frontier.lineage_routines id))
      with
      | [] -> ""
      | zeroers ->
          Printf.sprintf
            " %s %s %s it, compiled outside this lineage -- in a sibling, or after the context \
             this routine is compiled from -- which does not count: a sibling is an alternative, \
             not a part of this computation."
            (match zeroers with [ _ ] -> "Routine" | _ -> "Routines")
            (describe_owners zeroers)
            (match zeroers with [ _ ] -> "zeroes" | _ -> "zero")
    in
    Utils.User_error
      (Printf.sprintf
         "%s: this computation's backprop accumulates into the gradient %s without zeroing it, and \
          no routine of its lineage zeroes it. Its reset is carried by an earlier-constructed \
          consumer of its tensor, beside that consumer's backprop (gh-ocannl-1744), and that \
          consumer is not compiled in this lineage -- typically a parameter's first consumer that \
          was evaluated forward-only (Train.forward_once, Train.forward), or one compiled outside \
          this lineage.%s Compile a zeroing of the gradient first -- Train.zero_params_grads \
          ~params for a parameter's -- then compile this routine from the context that compile \
          returned, and run the zeroing before each step. A consumer dropped with its backprop \
          unconsumed gives the reset back once the GC reclaims it, to tensors constructed after \
          that (gh-ocannl-1804), so until then this outcome depends on GC timing: rebuilding this \
          computation after Gc.full_major () settles it. Losses summed over one reset spell \
          Train.grad_update ~accum_steps:1, which holds whether or not the reset came back."
         base
         (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
         outside)
  else Utils.User_error base

(* {2 The compile stages}

   A compile is three stages -- [lower], [compile_lowered], [link] -- and [compile_outcome] is their
   composition. Each stage has an inner form that assumes the program was admitted and returns or
   raises raw, for the composition to classify once; the public forms admit, classify and gate on
   their own. *)

let lineage_state ctx = Backends.query ctx.wrapped { q = (fun _ c -> c.BI.optimize_ctx) }

(* Every field is named, so that one added to the state cannot be left out: a lowering compiled
   where a field differs would replace the context's value of it with its own. For
   [alias_candidates] that would drop what keeps codegen from calling overlapping buffers
   [restrict]. *)
let same_lineage_state (a : Ir.Low_level.optimize_ctx)
    ({ computations; placements; alias_candidates } : Ir.Low_level.optimize_ctx) =
  (phys_equal a.placements placements || Tn.Placements.equal a.placements placements)
  && phys_equal a.computations computations
  && Set.equal a.alias_candidates alias_candidates

let backend_classifier ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) _ ->
          Backend.classify_failure);
    }

(* What every program passes before it becomes a routine of [ctx]'s lineage: the frontend gate, then
   the lineage-wide rules, after the gate so that a discarded node is reported as such. Raised, not
   returned as an outcome: these are the caller's errors, not a property of any candidate, and no
   search over the program can succeed. Decided over the whole program, before anything is
   lowered. *)
let check_program ?name ?as_written ctx comp =
  frontend_gate ?as_written comp;
  check_no_duplicate_fragments ?name ctx comp;
  check_shared_gradient_reset ?name ctx comp;
  check_no_literal_write ?name comp

(* A view and a separate device buffer for the same slice cannot coexist. A transfer may introduce
   the buffer either before or after the routine that would redirect its users. *)
let check_slice_buffer ~fn plc tn =
  Option.iter (Tn.Placements.alias_of_open plc tn) ~f:(fun (parent, _) ->
      raise
        (Utils.User_error
           (Stdlib.Format.asprintf
              "Context.%s: slice %a cannot have its own buffer and be a view of parent %a. \
               Transfer the parent instead."
              fn Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name parent))))

let check_storage ?name ctx comp plc =
  check_no_fetch_overwrite ?name ~plc ctx comp;
  check_persists_kept ?name comp;
  (* A write-only use may disappear before link. A placement alone produces no value. *)
  let defined =
    Asgns.fold_leaves comp.asgns
      ~init:(Set.empty (module Tn))
      ~f:(fun acc -> function
        | Fetch { array; fetch_op = Slice _; _ } -> Set.add acc array | _ -> acc)
  in
  Set.iter (Asgns.context_candidates comp.asgns) ~f:(fun tn ->
      match Tn.slice_of tn with
      | Some _ when mem ctx tn -> check_slice_buffer ~fn:"compile" plc tn
      | Some (parent, _)
        when not
               (Set.mem defined tn
               || Option.is_some (Tn.Placements.alias_of_open plc tn)
               || Map.mem ctx.frontier.fetch_defined tn.uid
               || inherits_computation ctx tn) ->
          raise
            (Utils.User_error
               (Stdlib.Format.asprintf
                  "Context.compile: slice %a of parent %a has no defining fetch in this lineage. \
                   Compile the slice's forward first and compile this routine from the context it \
                   returned."
                  Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name parent)))
      | _ -> ())

let admit ?name ctx comp =
  check_program ?name ctx comp;
  let resolved = Asgns.resolve_comp (lineage_state ctx) comp in
  check_storage ?name ctx comp (Asgns.resolved_placements resolved);
  resolved

let lower_admitted ?name ctx comp bindings resolved =
  match Backends.unwrap ctx.wrapped with
  | Backends.Unwrapped (impl, bctx) ->
      let module Backend = (val impl.Backends.bi_module) in
      let lineage = bctx.BI.optimize_ctx in
      {
        lw_program = comp;
        lw_admitted = Some (lineage, ctx.frontier);
        lw_stage = Backends.lower_resolved (module Backend) resolved ?name bindings comp;
      }

(* Compile on the backend context, or the transform's refusal; only backend-independent components
   escape the dispatch. Unwrapped rather than through [Backends.with_backend] so that the code's
   link can rewrap the context it links, at any later time (gh-ocannl-1440). *)
let compile_admitted ?lowered_transform ~provenance ctx (lowering : lowering) :
    (code, Ir.Schedule_outcome.cause) Result.t =
  match Backends.unwrap ctx.wrapped with
  | Backends.Unwrapped (impl, bctx) ->
      let module Backend = (val impl.Backends.bi_module) in
      (* A user transform can intentionally extract just one kernel for timing. Its subprogram does
         not owe the whole routine's storage. *)
      let floor_domain =
        match provenance with
        | Ir.Schedule_outcome.Candidate -> Some BI.Seeded_search
        | Cache_replay | Advisory -> Some BI.Every_schedule
        | User_schedule -> Option.some_if (Option.is_none lowered_transform) BI.Every_schedule
      in
      (* The [Tile_mma] rendering census is collected HERE, once, around this routine's codegen
         (gh-ocannl-626): whether a routine tensorized is a property of the compiled routine, not of
         whichever timing harness remembered to bracket the global. Fissioned segments compile
         inside this bracket, so their kernels land in the same summary. And the reduction peel's
         own census (gh-ocannl-733), bracketed the same way and for the same reason: which decision
         produced a kernel is a property of the compiled routine, not of whichever test remembered
         to collect it. Beside it, the per-level rendering census (gh-ocannl-724): which codegen arm
         emitted each loop level and memory store. Likewise the volatility census (gh-ocannl-782):
         which of this routine's serial accumulations the Metal compiler-bug workaround pinned to
         memory, and therefore which of them are not register-resident. And the shipped kernel
         segments themselves (gh-ocannl-1006). And the Grid census (gh-ocannl-1668): which outermost
         [Grid] loops rendered on the CPU pool, and why each other one stayed serial. And the device
         compiler's per-kernel figures (gh-ocannl-1530), where the backend compiles here; a link
         adds the ones it compiles ([link_code]). *)
      let ( ( ( backend_code,
                {
                  Ir.C_syntax.mma = rc_mma;
                  peel = rc_peel;
                  render = rc_render;
                  volatility = rc_volatility;
                  grid = rc_grid;
                } ),
              rc_segments ),
            compile_kernels ) =
        Ir.Compiled_kernels.with_census @@ fun () ->
        Backends.with_segments_census @@ fun () ->
        Ir.C_syntax.with_compile_census (fun () ->
            let code = Backend.compile_lowered ?lowered_transform ?floor_domain lowering.lw_stage in
            if Result.is_ok code then Utils.count_backend_compile ();
            code)
      in
      let ( let+ ) r f = Result.map r ~f in
      let+ backend_code = backend_code in
      let comp = lowering.lw_program in
      let as_written =
        Option.some_if lowering.lw_stage.BI.lw_as_written lowering.lw_stage.BI.lw_lowered
      in
      {
        cd_ctx = ctx;
        cd_program = comp;
        cd_render = { rc_mma; rc_peel; rc_render; rc_volatility; rc_grid; rc_segments };
        cd_compile_kernels = compile_kernels;
        cd_kernels = Atomic.make None;
        cd_link =
          (fun () ->
            let r =
              try Ir.Compile_cost.time_link (fun () -> Backend.link bctx backend_code)
              with Backends.Prior_context_lacks tn ->
                let backtrace = Stdlib.Printexc.get_raw_backtrace () in
                Stdlib.Printexc.raise_with_backtrace (lacks_node_error ctx comp tn) backtrace
            in
            (impl.Backends.bi_wrap r.BI.context, payload_of r));
        cd_classify = Backend.classify_failure;
        cd_gate = (fun () -> frontend_gate ?as_written comp);
      }

let code_segments (code : code) = code.cd_render.rc_segments

(* The backend half of a link: the working pools allocated and the context rewrapped, with the
   per-kernel figures the routine reports. Every link of one code reports the kernels of its
   first. *)
let link_code (code : code) =
  let (wrapped, payload), link_kernels = Ir.Compiled_kernels.with_census code.cd_link in
  let kernels =
    match Atomic.get code.cd_kernels with
    | Some kernels -> kernels
    | None ->
        let kernels = code.cd_compile_kernels @ link_kernels in
        Atomic.set code.cd_kernels (Some kernels);
        kernels
  in
  (wrapped, payload, kernels)

let protect_stage ~classify_backend ~provenance ?candidate phase f =
  Ir.Schedule_outcome.protect ~classify_backend ~provenance ~phase ?candidate f

let protect_compile ~classify_backend ~provenance ?candidate f =
  Ir.Schedule_outcome.(protect_result ~classify_backend ~provenance ~phase:Transform ?candidate f)

(* A plain transform as the stages take one: it refuses only by raising. *)
let returning lowered_transform kernels_transform =
  match (lowered_transform, kernels_transform) with
  | None, None -> None
  | Some _, Some _ ->
      invalid_arg "Context: supply only one of lowered_transform and kernels_transform"
  | None, Some f -> Some (fun o -> Ok (f o))
  | Some f, None ->
      Some
        (fun o ->
          match f o with
          | [ single ] -> Ok (Ir.Low_level.Scheduled.whole single)
          | _ ->
              invalid_arg
                "Context: lowered_transform must return exactly one kernel. Use kernels_transform \
                 for a scheduled routine")

(* The ledger half of a link, outside the classified region: its failures are the lineage's own. *)
let finish_code_link (code : code) = function
  | Error failure -> Error failure
  | Ok (wrapped, payload, kernels) ->
      Ok (finish_link code.cd_ctx code.cd_program wrapped payload code.cd_render kernels)

let compile_outcome ?name ?(requests = []) ?lowered_transform ~provenance ?candidate ctx comp
    bindings =
  (* Raised, not returned as an outcome: a dead handle is the caller's error, not a property of any
     candidate, and no search over it can succeed. *)
  check_live ~fn:"compile" ctx;
  let comp = Asgns.with_requests requests comp in
  let resolved = admit ?name ctx comp in
  let classify_backend = backend_classifier ctx in
  match
    protect_compile ~classify_backend ~provenance ?candidate (fun () ->
        compile_admitted ?lowered_transform ~provenance ctx
          (Ir.Schedule_outcome.tag Ir.Schedule_outcome.Lowering (fun () ->
               lower_admitted ?name ctx comp bindings resolved)))
  with
  | Error failure -> Error failure
  | Ok code ->
      finish_code_link code
        (protect_stage ~classify_backend ~provenance ?candidate Ir.Schedule_outcome.Backend_link
           (fun () -> link_code code))

let link_outcome ~provenance ?candidate (code : code) =
  check_live ~fn:"link" code.cd_ctx;
  code.cd_gate ();
  finish_code_link code
    (protect_stage ~classify_backend:code.cd_classify ~provenance ?candidate
       Ir.Schedule_outcome.Backend_link (fun () -> link_code code))

let raise_failed = function
  | Ok result -> result
  | Error failure -> Ir.Schedule_outcome.raise_failure failure

let compile ?name ?requests ?lowered_transform ?kernels_transform ctx comp bindings =
  raise_failed
    (compile_outcome ?name ?requests
       ?lowered_transform:(returning lowered_transform kernels_transform)
       ~provenance:Ir.Schedule_outcome.User_schedule ctx comp bindings)

let lower_outcome ?name ?(requests = []) ~provenance ?candidate ctx comp bindings =
  check_live ~fn:"lower" ctx;
  let comp = Asgns.with_requests requests comp in
  let resolved = admit ?name ctx comp in
  protect_stage ~classify_backend:(backend_classifier ctx) ~provenance ?candidate
    Ir.Schedule_outcome.Lowering (fun () -> lower_admitted ?name ctx comp bindings resolved)

let lower ?name ?requests ctx comp bindings =
  raise_failed
    (lower_outcome ?name ?requests ~provenance:Ir.Schedule_outcome.User_schedule ctx comp bindings)

let rebase_lowering ~base (lowering : lowering) =
  let optimize_ctx = lowering.lw_stage.BI.lw_lowered.Ir.Low_level.optimize_ctx in
  let lw_lowered = { base with Ir.Low_level.optimize_ctx } in
  { lowering with lw_stage = { lowering.lw_stage with BI.lw_lowered } }

let lowering_as_written ~name ?(program = Asgns.empty_comp) ?(bindings = Idx.Empty) lowered =
  {
    lw_program = program;
    lw_admitted = None;
    lw_stage =
      {
        BI.lw_name = name;
        lw_bindings = bindings;
        lw_lowered = lowered;
        lw_demand = Backends.prior_demand program;
        lw_as_written = true;
      };
  }

let lowered (lowering : lowering) = lowering.lw_stage.BI.lw_lowered

let compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx (lowering : lowering) =
  check_live ~fn:"compile_lowered" ctx;
  let readmit ?as_written () =
    let name = lowering.lw_stage.BI.lw_name in
    check_program ~name ?as_written ctx lowering.lw_program;
    check_storage ~name ctx lowering.lw_program (lowered lowering).optimize_ctx.placements
  in
  (match lowering.lw_admitted with
  | Some (lineage, frontier) ->
      if not (same_lineage_state lineage (lineage_state ctx)) then
        invalid_arg
          "Context.compile_lowered: the lowering was made from another context's compilation \
           lineage (compile it on the context it was lowered on)";
      if phys_equal frontier ctx.frontier then
        (* Admitted by [lower] against this very frontier; the gate again, as a link passes it
           again. *)
        frontend_gate lowering.lw_program
      else
        (* The same lineage state under another frontier: what [lower] decided is not about the
           routines this context's lineage has since linked. *)
        readmit ()
  | None -> readmit ~as_written:(lowered lowering) ());
  protect_compile ~classify_backend:(backend_classifier ctx) ~provenance ?candidate (fun () ->
      compile_admitted ?lowered_transform ~provenance ctx lowering)

let compile_lowered ?lowered_transform ?kernels_transform ctx lowering =
  raise_failed
    (compile_lowered_outcome
       ?lowered_transform:(returning lowered_transform kernels_transform)
       ~provenance:Ir.Schedule_outcome.User_schedule ctx lowering)

let link code = raise_failed (link_outcome ~provenance:Ir.Schedule_outcome.User_schedule code)

(* {2 Failure classification at the launch/sync boundary (gh-ocannl-536)}

   The compile path passes [Backend.classify_failure] into [protect] through the same first-class
   module dispatch as compilation itself. Launch and sync need it too — that is where a driver
   reports a candidate's kernel as unrunnable — but they are not compile-shaped: the public
   [run]/[sync] contracts stay raising APIs, and callers that want typed outcomes (the autotuner)
   wrap them with the classifier this accessor hands out. Without it, a backend's classifier is
   simply never consulted for a launch failure, and every such failure is fatal by phase default. *)
let failure_classifier ctx :
    Ir.Schedule_outcome.phase -> exn -> Ir.Schedule_outcome.classified_cause option =
  let (module Backend) = backend_module ctx in
  Backend.classify_failure

let poisoned_failure ctx =
  Option.map ctx.ledger.poisoned ~f:(fun (name, exn) ->
      Failure
        (Printf.sprintf
           "Context: this execution lineage was poisoned by a failure of routine %s that may have \
            written device buffers; there is no restore API, so it cannot be reused. Original \
            failure: %s"
           name (Exn.to_string exn)))

let check_not_poisoned ctx = Option.iter (poisoned_failure ctx) ~f:raise

(* Asked only of the mark a run left ([pu_after], a [Run_mark]): a host mark set since is never that
   mark, so a rollback leaves it. *)
let equal_persist_mark a b =
  match (a, b) with
  | Run_mark a, Run_mark b -> a.pm_routine_id = b.pm_routine_id
  | Run_mark _, Host_mark _ | Host_mark _, _ -> false

(** Undoes [run]'s optimistic execution marking for a routine whose failure is known not to have
    written device buffers, so the next candidate does not inherit a dependency that never ran. *)
let rollback_execution ctx routine_id =
  ctx.ledger.executed <- Set.remove ctx.ledger.executed routine_id;
  ctx.ledger.current_writers <-
    Map.filter ctx.ledger.current_writers ~f:(function
      | Routine_writer id -> id <> routine_id
      | Released_writer -> true);
  (* Only the write claims this run introduced: a buffer an earlier writer had filled keeps its
     value, so it stays written. *)
  Option.iter (Hashtbl.find_and_remove ctx.ledger.fresh_writes routine_id) ~f:(fun keys ->
      ctx.ledger.written_buffers <- List.fold keys ~init:ctx.ledger.written_buffers ~f:Set.remove);
  Option.iter (Hashtbl.find_and_remove ctx.ledger.token_undo routine_id) ~f:(fun undos ->
      List.iter undos ~f:(undo_write_token ctx.ledger));
  (* gh-ocannl-1781: the accumulation counts and resets this run recorded, each only while its entry
     is still the one the run left -- a later reset or run is not undone with it. *)
  Option.iter (Hashtbl.find_and_remove ctx.ledger.accumulation_undo routine_id) ~f:(fun undos ->
      List.iter undos ~f:(fun { au_key; au_before; au_after } ->
          if Option.equal (Map.equal Int.equal) (Map.find ctx.ledger.accumulated au_key) au_after
          then
            ctx.ledger.accumulated <-
              Map.change ctx.ledger.accumulated au_key ~f:(fun _ -> au_before)));
  Option.iter (Hashtbl.find_and_remove ctx.ledger.persist_undo routine_id) ~f:(fun undos ->
      List.iter undos ~f:(fun { pu_key; pu_before; pu_after } ->
          if Option.equal equal_persist_mark (Map.find ctx.ledger.persisted pu_key) pu_after then
            ctx.ledger.persisted <- Map.change ctx.ledger.persisted pu_key ~f:(fun _ -> pu_before)))

let poison_lineage ctx ~routine_name exn =
  if Option.is_none ctx.ledger.poisoned then ctx.ledger.poisoned <- Some (routine_name, exn)

(* The LINEAGE-WIDE half of [check_runnable]: a poisoned lineage, an uninitialized input, an
   unexecuted dependency. Each is a property of the context and of the computation, identical for
   every candidate a search compiles from it, so a genuine one fails every candidate of every arm at
   once — which is why it must reach the caller rather than being absorbed as a per-candidate
   decline (gh-ocannl-569). Contained, a search whose serial baseline is not dispatched (every GPU
   search, gh-ocannl-532) declines every candidate for this one reason, times nothing, and ships the
   untuned default out of an unusable lineage under a COMPLETED report — the caller never learns
   about the one-line fix. That is the reasoning the poisoned-lineage check was already raised
   outside the [Preflight] region for; these two belong beside it. On the C backends the dispatched
   serial baseline hit this first and took the arm down with it, which is why the divergence was
   CPU-invisible until HIP ran the suite. *)
let check_lineage_runnable ctx routine =
  (* Both handles: [ctx] is the lineage value the caller runs in, [routine.context] holds the buffer
     locations the task actually binds. The second is waived for a live [ctx] of the routine's own
     upload lineage: an upload fork derived from [routine.context] reference-counts the pools it
     holds, so it keeps the routine's buffers alive after the chain it forked from is released (and
     [derive] keeps its merge-buffer consumers registered to it, so refusing them would leave them
     blocking refills forever). Any other [ctx] -- the parent, a compile sibling -- does not hold
     those pools. *)
  check_live ~fn:"run" ctx;
  if not (phys_equal (upload_lineage ctx.wrapped) (upload_lineage routine.context.wrapped)) then
    check_live ~fn:"run (the routine's compile context)" routine.context;
  check_not_poisoned ctx;
  (* Ahead of the initialization and dependency checks: an unpropagated gradient is the more basic
     mistake, and its missing producer can surface below as an unrelated-looking input. *)
  check_requirements ctx routine;
  (* Check that all required inputs are initialized, in two classes.

     A READ-BEFORE-WRITE input (the routine both reads it first and writes it: a counter, a running
     statistic, a recurrent state) must have held a value someone put there: the very buffer the
     routine binds must have been written, in this lineage, by a run, upload or device copy
     ([written_buffers]). Not the run context's node-level [initialized_nodes]: [ctx] need not be
     [routine.context], and a sibling that seeded its own buffer for the same node says nothing
     about this one. Every path that marks a node initialized also records its buffer, so nothing is
     lost by asking the buffer. Its allocation-time zeros do not count (gh-ocannl-1339): an
     uninitialized read of state the routine then overwrites is a user bug the context can see.
     State a routine is meant to start from zero carries that in its own computation -- an embedded
     node, excluded from [inputs] at compile, declared zero-valid so that [debug_fill_fresh_outputs]
     leaves it at zero ([Train.sgd_one]'s momentum is the pattern) -- or is seeded explicitly.

     A READ-ONLY input must have been written the same way, unless allocation-time zero is declared
     a correct value of it ([Tn.is_zero_valid], gh-ocannl-1462): every gradient is marked at
     creation, being an accumulator, and [~zero_valid:true] declares any other. Before, a read-only
     input was accepted once merely allocated, and since [compile] allocates every input the check
     accepted nearly anything, so a forgotten data input read zeros. Neither the running context's
     allocation nor its node-level [initialized_nodes] vouches for the buffer either: a compile
     sibling that seeded its own buffer for the node says nothing about this one. The mark excuses
     only the read-only class of [inputs]: a read-before-write input is state the routine
     overwrites, and its entry value is the caller's to give. *)
  let accepted tn =
    match buffer_key routine.context tn with
    | None -> false
    | Some key ->
        Set.mem ctx.ledger.written_buffers key
        || ((not (Set.mem routine.outputs tn)) && Tn.is_zero_valid tn)
  in
  let missing_inputs = Set.filter routine.inputs ~f:(fun tn -> not (accepted tn)) in
  (if not (Set.is_empty missing_inputs) then
     let missing_names =
       Set.to_list missing_inputs
       |> List.map ~f:(fun tn ->
           Stdlib.Format.asprintf "%a%s" Tn.Debug_name.pp (Tn.debug_name tn)
             (if Set.mem routine.outputs tn then " (read before written)" else ""))
       |> String.concat ~sep:", "
     in
     raise
     @@ Utils.User_error
          (Printf.sprintf
             "Context.run: routine %s: required input nodes not initialized: %s. Seed them (e.g. \
              Context.set_values, or a routine writing them run first) before running; a read-only \
              input whose allocation-time zeros are its correct value can instead be declared so \
              with { x; zero_valid = true } in %%cd or ~zero_valid:true at creation \
              (Tensor.zero_valid_term or Ir.Tnode.create)."
             routine.name missing_names));
  (* gh-ocannl-1623: a host literal this lineage did write or reads as its host init, but whose
     device-wide buffer another root has written since: the bytes are that root's, not this
     lineage's ([shared_write_tokens]). Checked after the class above, so a node this lineage never
     wrote is reported as uninitialized, which is the more basic mistake. *)
  let stale_inputs =
    Set.filter routine.shared_reads ~f:(fun tn ->
        Option.exists (shared_constant_key routine.context tn) ~f:(stale_in ctx.ledger))
  in
  (if not (Set.is_empty stale_inputs) then
     let stale_names =
       String.concat ~sep:", "
         (List.map (Set.to_list stale_inputs) ~f:(fun tn ->
              Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))
     in
     raise
     @@ Utils.User_error
          (Printf.sprintf
             "Context.run: routine %s: input nodes %s are host-initialized literals, whose one \
              device-wide buffer another independently created context wrote after this lineage \
              last wrote or copied it, so they no longer hold this lineage's values. Re-seed them \
              in this lineage (e.g. Context.set_values), copy them from the writer with \
              Context.copy, or give each context its own buffer by making the node a parameter \
              (TDSL.param or Ir.Tnode.create ~kind:Parameter) before compiling."
             routine.name stale_names));

  (* Check execution dependencies *)
  let missing_deps = Set.diff routine.execution_deps ctx.ledger.executed in
  if not (Set.is_empty missing_deps) then
    let dep_names =
      Set.to_list missing_deps
      |> List.map ~f:(fun dep_id ->
          match Hashtbl.find ctx.ledger.routine_names dep_id with
          | Some n -> Printf.sprintf "%s (id=%d)" n dep_id
          | None ->
              (* gh-ocannl-1654: among a live routine's dependencies, only a retired merge-buffer
                 transfer loses its name: the live routine's ancestry holds its routine deps. *)
              Printf.sprintf
                "a merge-buffer fill (id=%d) that a later fill superseded (refill the merge buffer \
                 and compile the consumer against the new fill)"
                dep_id)
      |> String.concat ~sep:", "
    in
    failwith
      (Printf.sprintf "Context.run: routine %s (id=%d) has unexecuted dependencies: %s" routine.name
         routine.routine_id dep_names)

(* The PER-CANDIDATE half: bind-time validation of launch parameters
   (docs/design/signed-index-precision.md) — each one must have been assigned (gh-ocannl-940:
   linking leaves them unassigned, so a forgotten one is refused rather than run at 0), and each
   bound value must be non-negative, within its declared static range, and within the index width.
   Unlike the lineage checks above this reads the bindings the caller just wrote for THIS routine,
   and candidates differ in their static ranges, so one candidate can fail it while its siblings
   time cleanly. That makes it the half a search should contain as a decline (gh-ocannl-564). *)
let check_launch_bindings routine =
  Idx.validate_lowered_bindings ~width64:Utils.settings.large_models routine.bindings

(* The pre-dispatch validation of {!run}, callable on its own (gh-ocannl-550): everything here
   happens BEFORE [Ir.Task.run], so a failure it raises proves the routine was never dispatched and
   the device wrote nothing. Callers that need the two halves apart — the autotuner's timing runs,
   which contain only the per-candidate one — use them directly. *)
let check_runnable ctx routine =
  check_lineage_runnable ctx routine;
  check_launch_bindings routine

(* gh-ocannl-1781: a routine accumulating into a gradient without zeroing it must not run once more
   than its declared span (one, unless [Train.grad_update ~accum_steps:k] states [k]) since the
   gradient's buffer was last reset: each further run adds another step's gradient to the sum of the
   previous ones, the classic silent divergence. Counted per routine, so routines contributing once
   each per reset (gh-ocannl-1744's common reset) stay legal. Read-only: [run] records. *)
let check_accumulation_resets ctx routine gb =
  let runs_since_reset ua =
    Option.bind (Map.find ctx.ledger.accumulated ua.ua_key) ~f:(fun counts ->
        Map.find counts routine.routine_id)
    |> Option.value ~default:0
  in
  let exhausted =
    List.filter_map gb.gb_accumulates ~f:(fun ua ->
        let runs = runs_since_reset ua in
        Option.some_if (runs >= ua.ua_runs) (ua, runs))
  in
  if not (List.is_empty exhausted) then
    let frontier = lineage_frontier ctx routine in
    let describe (ua, runs) =
      let zeroers =
        Map.find_multi frontier.grad_roles ua.ua_uid
        |> List.filter ~f:(fun r -> r.gr_zeroes)
        |> List.rev
        |> List.map ~f:(fun r -> Printf.sprintf "%s (id=%d)" r.gr_name r.gr_id)
      in
      Printf.sprintf "%s (%d run(s) of this routine since its last reset, %d allowed; %s)"
        ua.ua_name runs ua.ua_runs
        (match zeroers with
        | [] ->
            "no routine of this lineage zeroes it -- compile a zeroing of it in this lineage \
             (Train.zero_params_grads ~params for a parameter's or a Require_grad leaf's) and run \
             it before each step, or reset it with Context.set_values"
        | zs ->
            "routine " ^ String.concat ~sep:", " zs
            ^ " of this lineage zeroes it, and has not run since -- run it before each step")
    in
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.run: routine %s (id=%d) accumulates into gradients without zeroing them, and \
             has already done so as many times as it may since their last reset (gh-ocannl-1781): \
             %s. Running it again would add this step's gradient to the sum of the previous ones. \
             A gradient is reset by a run of a routine zeroing it, or by a write from outside a \
             run (Context.set_values, Context.from_host, Context.copy). To accumulate deliberately \
             over k micro-steps per reset, build the update with Train.grad_update ~accum_steps:k, \
             which allows k runs between resets."
            routine.name routine.routine_id
            (String.concat ~sep:"; " (List.map exhausted ~f:describe)))

(* gh-ocannl-2027: a routine whose forward code re-establishes a buffer without reading it must not
   run while the buffer holds a value a run wrote meaning it to last ([persisted]): the run would
   silently undo it -- an optimizer step on a computed node, taken by bare [Train.sgd_one], a
   hand-written step or [Train.sgd_update], undone by the next forward. Decided here and not at
   compile: a forward run once before the steps is legal, and its routine is the same one. A routine
   both recomputing and stepping a node is the same case from its second run. Read-only: [run]
   records. *)
let check_persisted_writes ctx routine roles =
  let undone =
    List.filter_map roles.pr_recomputes ~f:(fun pb ->
        Option.map (Map.find ctx.ledger.persisted pb.pb_key) ~f:(fun mark -> (pb, mark)))
  in
  if not (List.is_empty undone) then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Context.run: routine %s (id=%d) recomputes, from its forward code and without reading \
             them, nodes whose buffers hold a value written to last (gh-ocannl-2027): %s. Running \
             it would silently undo that write -- an optimizer step on a computed node never \
             accumulates, a seed meant to last is lost. Step what the node is computed from \
             instead, or optimize a data-backed input (Operation.init ~mutable_:true \
             ~grad_spec:Require_grad) or a parameter; a forward that is to run once must run \
             before the steps or the seed. To discard the value deliberately, replace it first \
             with a non-persisting write: Context.set_values (without ~persist:true), \
             Context.from_host or Context.copy."
            routine.name routine.routine_id
            (String.concat ~sep:"; "
               (List.map undone ~f:(fun (pb, mark) ->
                    match mark with
                    | Run_mark { pm_routine; pm_routine_id } ->
                        Printf.sprintf "%s (written to last by routine %s (id=%d))" pb.pb_name
                          pm_routine pm_routine_id
                    | Host_mark fn ->
                        Printf.sprintf "%s (written to last by Context.%s ~persist:true)" pb.pb_name
                          fn))))

(* [run]'s record of a routine's persisting writes, with the undo [rollback_execution] applies. *)
let record_persisted ledger routine roles =
  let undo = ref [] in
  let set pu_key pu_after =
    let pu_before = Map.find ledger.persisted pu_key in
    undo := { pu_key; pu_before; pu_after } :: !undo;
    ledger.persisted <- Map.change ledger.persisted pu_key ~f:(fun _ -> pu_after)
  in
  List.iter roles.pr_persists ~f:(fun pb ->
      set pb.pb_key
        (Some (Run_mark { pm_routine_id = routine.routine_id; pm_routine = routine.name })));
  Hashtbl.set ledger.persist_undo ~key:routine.routine_id ~data:!undo

let save_accumulation_history ctx =
  let ledger = ctx.ledger in
  let saved = ledger.accumulated in
  (* gh-ocannl-2027: the persisting writes too, which the restoring uploads clear and the timing
     runs extend. *)
  let saved_persisted = ledger.persisted in
  fun () ->
    ledger.persisted <-
      Map.filter_keys saved_persisted ~f:(fun key -> Set.mem ledger.written_buffers key);
    (* A caller may have released a writer since saving. Restoring its values cannot resurrect that
       routine, nor a freed buffer's accounting. Live writers keep their exact counts. *)
    ledger.accumulated <-
      Map.filter_mapi saved ~f:(fun ~key ~data ->
          Option.some_if
            (Set.mem ledger.written_buffers key)
            (Map.filter_keys data ~f:(Hashtbl.mem ledger.routine_holders)))

(* [run]'s record of a routine's resets and accumulations, with the undo [rollback_execution]
   applies. *)
let record_accumulations ledger routine_id gb =
  let undo = ref [] in
  let set au_key au_after =
    let au_before = Map.find ledger.accumulated au_key in
    undo := { au_key; au_before; au_after } :: !undo;
    ledger.accumulated <- Map.change ledger.accumulated au_key ~f:(fun _ -> au_after)
  in
  List.iter gb.gb_resets ~f:(fun key -> if Map.mem ledger.accumulated key then set key None);
  List.iter gb.gb_accumulates ~f:(fun ua ->
      let counts =
        Option.value (Map.find ledger.accumulated ua.ua_key) ~default:(Map.empty (module Int))
      in
      set ua.ua_key
        (Some (Map.update counts routine_id ~f:(fun n -> 1 + Option.value n ~default:0))));
  Hashtbl.set ledger.accumulation_undo ~key:routine_id ~data:!undo

(* A fresh temporary host buffer matching the node's (padded) device buffer. *)
let host_buffer (tn : Tn.t) =
  Nd.create_array
    ~debug:(Stdlib.Format.asprintf "Context host buffer for %a" Tn.Debug_name.pp (Tn.debug_name tn))
    (Lazy.force tn.Tn.storage_prec) ~dims:(Tn.dims_array tn) ~padding:(Tn.get_padding tn)

let debug_fill_fresh_outputs =
  lazy (Utils.get_global_flag ~default:false ~arg_name:"debug_fill_fresh_outputs")

(* gh-ocannl-1873: the [written_first] nodes of [routine] whose very buffer nothing has written yet
   start from {!Ir.Ops.debug_fill_value} instead of allocation's zero, so a write the routine should
   have done and did not -- a zero a transform dropped, a seed reading the node, a cell no writer
   covers -- shows in its results rather than computing the same values from a fresh zero. So do its
   [read_first_undeclared] nodes (gh-ocannl-1966): an accumulation that lost its init reads its
   target first, and a correct routine there writes over the fill before reading.

   Asks the ledger's [written_buffers], so a repeated run, a seeded node and a node an earlier
   routine wrote all keep their values. Goes through [Backend.overwrite_from_host] rather than
   {!from_host}, because this is no write of a value: the ledger's answer stays [run]'s to give, so
   a run [rollback_execution] withdraws leaves the buffer unwritten, as gh-ocannl-1339's check asks.
   The margins of a padded node keep their padding value, which [host_buffer] gives them: writers
   refill them, and a reader of a margin reads the padding.

   A liveness-aliased buffer is filled over its whole range, which may reach bytes of a node whose
   own buffer is not fresh. That destroys nothing: bytes are shared only among alias-eligible nodes
   ([Backends.alias_eligible]), each written first in the routine that computes it, whose values the
   host and every later routine are refused, and a padded one gets its margins back from its writer.
   Only a range's first occupant reads the fill, though: a later one that lost a zero reads what its
   predecessor left there.

   Left out: a node with no scalar storage. [written_first] and [read_first_undeclared] have already
   left out every node with host initialization data, which is what makes a buffer a device-wide
   literal other roots read ([BI.Constant_key]). *)
let fill_fresh_outputs ctx routine =
  let fresh tn =
    Option.exists (buffer_key routine.context tn) ~f:(fun key ->
        not (Set.mem ctx.ledger.written_buffers key))
  in
  let targets =
    Set.filter (Set.union routine.written_first routine.read_first_undeclared) ~f:fresh
  in
  if not (Set.is_empty targets) then
    Backends.query routine.context.wrapped
      {
        q =
          (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
            (* As {!from_host}: on a host-visible buffer the upload is a direct memcpy. No queued
               kernel writes a buffer the ledger calls unwritten, but one may still be reading it,
               at the allocation zero [Tn.is_zero_valid] declares correct. *)
            Backend.await c.BI.device;
            Set.iter targets ~f:(fun tn ->
                let prec = Lazy.force tn.Tn.storage_prec in
                match Ir.Ops.debug_fill_value prec with
                | Some v ->
                    let nd = host_buffer tn in
                    let padding = Option.map ~f:fst (Tn.get_padding tn) in
                    Nd.set_flat_values ?padding ~cycle:true nd [| v |];
                    ignore (Backend.overwrite_from_host c tn nd : bool)
                | _ -> ());
            Backend.await c.BI.device);
      }

(* After [check_runnable]: the launch and its ledger records, which every run makes, refused or not
   by the run history. *)
let launch_and_record ctx routine =
  let grad_buffers = Hashtbl.find routine.context.ledger.grad_buffers routine.routine_id in
  let persist_roles = Hashtbl.find routine.context.ledger.persist_roles routine.routine_id in
  if Lazy.force debug_fill_fresh_outputs then fill_fresh_outputs ctx routine;

  Ir.Resource_fault_injection.hit ~artifact:(Routine { name = routine.name }) Run_before_launch;

  (* Run the routine's task/schedule *)
  Ir.Task.run routine.task;
  Option.iter grad_buffers ~f:(record_accumulations ctx.ledger routine.routine_id);
  Option.iter persist_roles ~f:(record_persisted ctx.ledger routine);

  (* Mark executed in shared ledger *)
  ctx.ledger.executed <- Set.add ctx.ledger.executed routine.routine_id;
  let fresh =
    Set.fold routine.outputs ~init:[] ~f:(fun fresh tn ->
        match buffer_key routine.context tn with
        | None -> fresh
        | Some key ->
            ctx.ledger.current_writers <-
              Map.set ctx.ledger.current_writers ~key ~data:(Routine_writer routine.routine_id);
            if Set.mem ctx.ledger.written_buffers key then fresh
            else (
              ctx.ledger.written_buffers <- Set.add ctx.ledger.written_buffers key;
              key :: fresh))
  in
  Hashtbl.set ctx.ledger.fresh_writes ~key:routine.routine_id ~data:fresh;
  let minted =
    Set.fold routine.outputs ~init:[] ~f:(fun minted tn ->
        match shared_constant_key routine.context tn with
        | None -> minted
        | Some key -> mint_write_token ctx.ledger key :: minted)
  in
  Hashtbl.set ctx.ledger.token_undo ~key:routine.routine_id ~data:minted;

  (* Mark outputs as initialized and return updated context *)
  let initialized_nodes = Set.union ctx.initialized_nodes routine.outputs in
  { ctx with initialized_nodes }

let dispatch ctx routine =
  check_runnable ctx routine;
  launch_and_record ctx routine

let run ctx routine =
  check_runnable ctx routine;
  Option.iter
    (Hashtbl.find routine.context.ledger.grad_buffers routine.routine_id)
    ~f:(check_accumulation_resets ctx routine);
  Option.iter
    (Hashtbl.find routine.context.ledger.persist_roles routine.routine_id)
    ~f:(check_persisted_writes ctx routine);
  launch_and_record ctx routine

let sync ctx =
  check_live ~fn:"sync" ctx;
  check_not_poisoned ctx;
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.await c.BI.device);
    }

let await_within ctx ~seconds =
  check_live ~fn:"await_within" ctx;
  check_not_poisoned ctx;
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.await_within c.BI.device ~seconds);
    }

let align_timing_queue ctx ~await =
  check_live ~fn:"align_timing_queue" ctx;
  check_not_poisoned ctx;
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.align_timing_queue c.BI.device ~await);
    }

let static_properties ctx =
  let (module Backend) = backend_module ctx in
  Backend.static_properties ()

let hardware_limits ctx =
  let (module Backend) = backend_module ctx in
  Backend.hardware_limits ()

let thread_scratch_limit ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.thread_scratch_limit c.BI.device);
    }

let timing_identity ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.timing_identity c.BI.device);
    }

let codegen_capabilities ctx =
  let (module Backend) = backend_module ctx in
  Backend.codegen_capabilities ()

let backend_facts ctx = Backends.backend_facts (Backends.wrapped_backend ctx.wrapped)

let backend_facts_of_name backend_name =
  Backends.backend_facts (Backends.get_backend ~backend_name ())

let same_backend c1 c2 =
  Backends.equal_backend (Backends.wrapped_backend c1.wrapped) (Backends.wrapped_backend c2.wrapped)

(* Internal helper - not exposed in interface to maintain invariants *)
let mark_initialized ctx nodes =
  { ctx with initialized_nodes = Set.union ctx.initialized_nodes nodes }

(* A completed/enqueued write outside [Context.run] supersedes the compiled access history for its
   destination nodes. Future routines compiled from the returned context must observe the external
   value, not wait for an older writer that the caller deliberately replaced; likewise an older
   unexecuted reader cannot impose a WAR edge on a write that already happened. The merge-buffer
   frontier is separate storage and is deliberately unaffected.

   [~persist:fn] (gh-ocannl-2155): the write means its value to last -- [Context.fn ~persist:true]
   -- so it marks the buffer as a run's persisting write would, instead of only clearing the
   mark. *)
let record_external_writes ?persist ctx nodes =
  Set.iter nodes ~f:(fun tn ->
      Option.iter (buffer_key ctx tn) ~f:(fun key ->
          ctx.ledger.current_writers <- Map.remove ctx.ledger.current_writers key;
          (* gh-ocannl-1781: a deliberate new value -- a reset of a gradient's accumulation, zero or
             not (nothing reads it to check). *)
          ctx.ledger.accumulated <- Map.remove ctx.ledger.accumulated key;
          (* gh-ocannl-2027: and a deliberate replacement of a value written to last. *)
          ctx.ledger.persisted <- Map.remove ctx.ledger.persisted key;
          ctx.ledger.written_buffers <- Set.add ctx.ledger.written_buffers key);
      Option.iter persist ~f:(fun fn ->
          Option.iter
            (buffer_key ctx (persist_storage (placements ctx) tn))
            ~f:(fun key ->
              ctx.ledger.persisted <- Map.set ctx.ledger.persisted ~key ~data:(Host_mark fn)));
      Option.iter (shared_constant_key ctx tn) ~f:(fun key ->
          ignore (mint_write_token ctx.ledger key : token_undo)));
  let frontier =
    Set.fold nodes ~init:ctx.frontier ~f:(fun frontier tn ->
        {
          frontier with
          last_writer = Map.remove frontier.last_writer tn;
          last_readers = Map.remove frontier.last_readers tn;
        })
  in
  mark_initialized { ctx with frontier } nodes

(* {2 On-demand host access (gh-ocannl-333)}

   All CPU-side value access goes through these context-mediated transfers. There is no host copy
   stored on the tensor node, and there is no cache: each call allocates a fresh temporary host
   buffer and performs a device-to-host (or host-to-device) transfer. This is intentionally
   expensive on non-unified-memory backends — callers should batch access rather than poll. *)

let stored_components ctx tn =
  Backends.query ctx.wrapped
    {
      q =
        (fun _ c ->
          Option.value_map ~default:0 ~f:List.length
            (Map.find c.BI.optimize_ctx.Ir.Low_level.computations tn));
    }

let buffer_written ctx tn =
  Option.exists (buffer_key ctx tn) ~f:(Set.mem ctx.ledger.written_buffers)

let ledger_entries ctx =
  let l = ctx.ledger in
  Hashtbl.length l.routine_names + Set.length l.executed
  + Hashtbl.length l.merge_buffer_readers
  + Hashtbl.length l.fresh_writes + Hashtbl.length l.token_undo

let ledger_census ctx =
  let l = ctx.ledger in
  let entry name count value = (name, count, Stdlib.Obj.reachable_words (Stdlib.Obj.repr value)) in
  [
    entry "minted_holds" (Hashtbl.length l.minted_holds) l.minted_holds;
    entry "routine_units" (Hashtbl.length l.routine_units) l.routine_units;
    entry "routine_holders" (Hashtbl.length l.routine_holders) l.routine_holders;
    entry "routine_names" (Hashtbl.length l.routine_names) l.routine_names;
    entry "executed" (Set.length l.executed) l.executed;
    entry "current_writers" (Map.length l.current_writers) l.current_writers;
    entry "merge_buffer_readers" (Hashtbl.length l.merge_buffer_readers) l.merge_buffer_readers;
    entry "written_buffers" (Set.length l.written_buffers) l.written_buffers;
    entry "fresh_writes" (Hashtbl.length l.fresh_writes) l.fresh_writes;
    entry "observed_tokens" (Map.length l.observed_tokens) l.observed_tokens;
    entry "token_undo" (Hashtbl.length l.token_undo) l.token_undo;
    entry "fragment_registry" (Map.length l.fragment_registry) l.fragment_registry;
    entry "zeroing_registry" (Map.length l.zeroing_registry) l.zeroing_registry;
    entry "grad_buffers" (Hashtbl.length l.grad_buffers) l.grad_buffers;
    entry "accumulated" (Map.length l.accumulated) l.accumulated;
    entry "accumulation_undo" (Hashtbl.length l.accumulation_undo) l.accumulation_undo;
    entry "persist_roles" (Hashtbl.length l.persist_roles) l.persist_roles;
    entry "persisted" (Map.length l.persisted) l.persisted;
    entry "persist_undo" (Hashtbl.length l.persist_undo) l.persist_undo;
  ]

let stored_component_total ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun _ c ->
          Map.fold c.BI.optimize_ctx.Ir.Low_level.computations ~init:0 ~f:(fun ~key:_ ~data acc ->
              acc + List.length data));
    }

(* gh-ocannl-599: [Local] is the unobservable placement class -- routine-scoped scratch the backend
   may keep in registers or on the stack, never a context buffer a routine writes back. Host access
   to such a node is meaningless, and nothing about it looks meaningless from the outside:
   [from_host] allocates a context buffer for it (the [init_from_host] fallback), the routine
   computes into its local storage, and [to_host] then hands back exactly the bytes that were
   uploaded -- plausible numbers no kernel wrote. Both directions therefore refuse.

   The check reads the effective placement, so it fires only where a decision (or a declared [Local]
   intent) exists: a node no routine of this lineage has mentioned is undecided and keeps the
   ordinary behavior, including the "not present in context" refusal. *)
let local_placement ctx (tn : Tn.t) : Tn.provenance option =
  match Tn.Placements.get (placements ctx) tn with Some (Tn.Local, prov) -> Some prov | _ -> None

let refuse_local ~fn ~request ctx (tn : Tn.t) prov =
  (* gh-ocannl-609: when the decision began as a heuristic cap, materializing is not the only remedy
     -- raising the cap can leave the node virtual and pay recompute instead of memory. The
     provenance is what distinguishes that situation, so the message names the setting rather than
     advising materialization unconditionally.

     The advice is deliberately hedged. [decide_placements] records only the FIRST cap that fires
     (each is guarded on the placement still being undecided), and the legality rejections of
     [check_and_store_virtual] / [inline_computation] are asked afterwards -- so raising the named
     setting can merely expose the next cap or a rejection the caps preempted. What the tag supports
     is "this cap is why the decision was taken", not "this cap is the only thing in the way". *)
  let alternative =
    match Ir.Low_level.cap_provenance_setting (Tn.leading_provenance prov) with
    | None -> ""
    | Some setting ->
        Printf.sprintf
          " That decision was a heuristic cap, not a legality or observability verdict, so raising \
           %s may instead leave the node virtual (paying recompute rather than memory) -- though \
           another cap or an inlining rejection can still force materialization."
          setting
  in
  raise
  @@ Utils.User_error
       (Stdlib.Format.asprintf
          "Context.%s: node %a is placed Local in this context's lineage (provenance %s): \
           routine-scoped scratch with no context buffer, so host access to it cannot observe (or \
           reach) what the routines compute. Pass %s for this node to the producing compile.%s \
           Backend: %s"
          fn Tn.Debug_name.pp (Tn.debug_name tn) (Tn.provenance_to_string prov)
          (Tn.requests_phrase [ request ]) alternative (backend_name ctx))

(* {2 Observability (gh-ocannl-777)}

   Whether a host read of a node can be served from this context, answered from the lineage's
   metadata alone -- placements, the context's buffers, [Host_inits] and the stored computations --
   without compiling. A [Virtual] node is observable by recomputation exactly when every node one
   replay of its stored computations reads is: materialized and present (which shields whatever
   produced it, a [Local] dependency included), host-initialized, or itself virtual and observable.
   The walk reads what the inliner would replay ({!Ir.Low_level.replay_facts}), not the cost
   collector's approximation. *)
type observability =
  | Stored
  | Host_init
  | Recomputable
  | Needs_context of Tn.t list
  | Unobservable_local of Tn.t list
  | Unobservable_aliased of Tn.t list
  | Unobservable_merge of Tn.t list
  | Launch_bound of Tn.t list * Idx.symbol list
  | Slice_view of Tn.t
  | Not_computed
  | Not_observed

let aliased ctx (tn : Tn.t) =
  Backends.query ctx.wrapped { q = (fun _ c -> Backends.buffer_aliased c.BI.ctx_buffers tn) }

let computations ctx =
  Backends.query ctx.wrapped { q = (fun _ c -> c.BI.optimize_ctx.Ir.Low_level.computations) }

(* The verdict on one virtual node's stored computations, in precedence order: an unobservable
   dependency is reported over a launch dependence, which is reported over absent leaves -- the
   first cannot be fixed by reading from another context, the last can. Paths start at the node the
   verdict is about. *)
type walk_verdict =
  | W_local of Tn.t list
  | W_aliased of Tn.t list
  | W_merge of Tn.t list
  | W_launch of Tn.t list * Idx.symbol list
  | W_missing of Set.M(Tn).t
  | W_ok

let verdict_rank = function
  | W_local _ -> 0
  | W_aliased _ -> 1
  | W_merge _ -> 2
  | W_launch _ -> 3
  | W_missing _ -> 4
  | W_ok -> 5

(* Combines two verdicts: the higher-precedence one wins, the first (program order) on a tie, and
   absent leaves accumulate. *)
let combine_verdicts v1 v2 =
  match (v1, v2) with
  | W_missing a, W_missing b -> W_missing (Set.union a b)
  | _ -> if verdict_rank v2 < verdict_rank v1 then v2 else v1

let observability_internal_error tn what =
  failwith
    (Stdlib.Format.asprintf
       "Context.observability: internal error: %a %s (a compile that stored the computation \
        reading it should have decided it)"
       Tn.Debug_name.pp (Tn.debug_name tn) what)

let has_authoritative_host_init tn = Tn.known_host_constant tn && Ir.Host_inits.mem tn

let walk_virtual ctx (root : Tn.t) : walk_verdict =
  let plc = placements ctx in
  let comps = computations ctx in
  let memo = Hashtbl.create (module Tn) in
  let present tn = mem ctx tn || Ir.Host_inits.mem tn in
  let prefix v = function
    | W_local path -> W_local (v :: path)
    | W_aliased path -> W_aliased (v :: path)
    | W_merge path -> W_merge (v :: path)
    | W_launch (path, syms) -> W_launch (v :: path, syms)
    | (W_missing _ | W_ok) as w -> w
  in
  let rec walk (v : Tn.t) : walk_verdict =
    match Hashtbl.find memo v with
    | Some w -> w
    | None ->
        (* A cycle through virtual nodes cannot be stored (a node's replay excludes itself, and a
           read of a virtual node inlines its already-stored template); the in-progress mark only
           keeps the walk finite. *)
        Hashtbl.set memo ~key:v ~data:W_ok;
        let components =
          match Map.find comps v with
          | Some (_ :: _ as cs) -> cs
          | Some [] | None -> observability_internal_error v "is virtual with no stored computation"
        in
        (* Stored newest first; walked oldest first, so "first" means program order. *)
        let w =
          List.fold (List.rev components) ~init:W_ok ~f:(fun acc (_, body) ->
              let facts = Ir.Low_level.replay_facts ~placements:plc ~self:v body in
              let acc =
                if facts.replay_merge_reads then combine_verdicts acc (W_merge [ v ]) else acc
              in
              let acc =
                if Set.is_empty facts.replay_free_symbols then acc
                else combine_verdicts acc (W_launch ([ v ], Set.to_list facts.replay_free_symbols))
              in
              Set.fold facts.replay_reads ~init:acc ~f:(fun acc r ->
                  combine_verdicts acc (read_verdict v r)))
        in
        Hashtbl.set memo ~key:v ~data:w;
        w
  and read_verdict v r =
    match Tn.Placements.get plc r with
    | Some (Tn.Local, _) -> W_local [ v; r ]
    | Some (Tn.Virtual, _) -> if has_authoritative_host_init r then W_ok else prefix v (walk r)
    | _ when aliased ctx r -> W_aliased [ v; r ]
    | _ when present r -> W_ok
    | Some (Tn.Effectively_constant, _) when Map.mem comps r -> prefix v (walk r)
    | Some (Tn.On_device, _) -> W_missing (Set.singleton (module Tn) r)
    | Some ((Tn.Effectively_constant | Tn.Never_virtual), _) | None ->
        observability_internal_error r
          "is read by a stored computation but has neither an available buffer nor a replayable \
           computation"
  in
  walk root

let slice_alias ctx tn =
  check_live ~fn:"slice_alias" ctx;
  check_node_valid tn;
  Tn.Placements.alias_of_open (placements ctx) tn

let copy_source_authorized src (tn : Tn.t) : bool =
  let intrinsic =
    match Tn.kind tn with
    | Tn.Parameter | Tn.Host_data _ | Tn.Literal_constant _
    | Tn.Minted { role = Tn.Minted_packed_constant; _ } ->
        true
    | Tn.Computed
    | Tn.Minted
        { role = Tn.Minted_virtual | Tn.Minted_local | Tn.Minted_scratch | Tn.Minted_device; _ } ->
        false
  in
  intrinsic || Set.mem src.host_authorized tn
  || Tn.Placements.is_observed_lineage (placements src) tn

let raw_observability ctx (tn : Tn.t) : observability =
  (* A copying slice with a buffer follows the usual storage and liveness checks. *)
  match Tn.slice_of tn with
  | Some (parent, _)
    when Option.is_some (Tn.Placements.alias_of_open (placements ctx) tn) || not (mem ctx tn) ->
      Slice_view parent
  | Some _ | None -> (
      let replay () =
        match walk_virtual ctx tn with
        | W_ok -> Recomputable
        | W_local path -> Unobservable_local path
        | W_aliased path -> Unobservable_aliased path
        | W_merge path -> Unobservable_merge path
        | W_launch (path, syms) -> Launch_bound (path, syms)
        | W_missing leaves -> Needs_context (Set.to_list leaves)
      in
      match Tn.Placements.get (placements ctx) tn with
      | Some (Tn.Local, _) -> Unobservable_local [ tn ]
      | Some (Tn.Virtual, _) when has_authoritative_host_init tn -> Host_init
      | Some (Tn.Virtual, _) ->
          (* A host upload can allocate a buffer that the virtual producer never writes. *)
          if inherits_computation ctx tn then replay () else Not_computed
      | _ when aliased ctx tn -> Unobservable_aliased [ tn ]
      | _ when mem ctx tn -> Stored
      | _ when Ir.Host_inits.mem tn -> Host_init
      | Some (Tn.Effectively_constant, _) when inherits_computation ctx tn -> replay ()
      | Some (Tn.On_device, _) -> Needs_context [ tn ]
      | Some ((Tn.Effectively_constant | Tn.Never_virtual), _) | None -> Not_computed)

let observability ctx (tn : Tn.t) : observability =
  check_live ~fn:"observability" ctx;
  check_node_valid tn;
  match raw_observability ctx tn with
  | (Stored | Recomputable) as obs ->
      if not (copy_source_authorized ctx tn) then Not_observed else obs
  | other -> other

let path_to_string path =
  String.concat ~sep:" -> "
    (List.map path ~f:(fun tn -> Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))

let observability_tag = function
  | Stored | Host_init | Recomputable -> None
  | Needs_context leaves ->
      Some
        ("<not-in-context: needs "
        ^ String.concat ~sep:", "
            (List.map leaves ~f:(fun tn ->
                 Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))
        ^ ">")
  | Unobservable_local [ _ ] -> Some "<unobservable: Local>"
  | Unobservable_local path ->
      Some
        (Stdlib.Format.asprintf "<unobservable: reads Local %a>" Tn.Debug_name.pp
           (Tn.debug_name (List.last_exn path)))
  | Unobservable_aliased path ->
      Some
        (Stdlib.Format.asprintf "<unobservable: buffer of %a aliased>" Tn.Debug_name.pp
           (Tn.debug_name (List.last_exn path)))
  | Unobservable_merge path ->
      Some
        (Stdlib.Format.asprintf "<unobservable: %a reads a merge buffer>" Tn.Debug_name.pp
           (Tn.debug_name (List.last_exn path)))
  | Launch_bound (_, syms) ->
      Some
        ("<unobservable: depends on launch index "
        ^ String.concat ~sep:", " (List.map syms ~f:Idx.symbol_ident)
        ^ ">")
  | Slice_view parent ->
      Some (Stdlib.Format.asprintf "<slice-view: read %a>" Tn.Debug_name.pp (Tn.debug_name parent))
  | Not_computed -> Some "<not-computed>"
  | Not_observed -> Some "<not-observed>"

let explain_observability ctx (tn : Tn.t) (obs : observability) : string option =
  let name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn) in
  match obs with
  | Stored | Host_init | Recomputable -> None
  | Needs_context [ leaf ] when Tn.equal leaf tn ->
      Some
        (Printf.sprintf
           "node %s is materialized (placed On_device) but has no buffer in this context: read it \
            from a context its computing routine ran in"
           name)
  | Needs_context leaves ->
      Some
        (Printf.sprintf
           "node %s is virtual and would be recomputed, but its computation reads %s, materialized \
            in this lineage yet absent from this context: read it from a context holding %s"
           name
           (String.concat ~sep:", "
              (List.map leaves ~f:(fun tn ->
                   Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))))
           (if List.length leaves = 1 then "that node" else "those nodes"))
  | Unobservable_local [ _ ] ->
      (* The root itself is Local: [to_host] reports it through [refuse_local], with its provenance
         and the cap advice. *)
      Some
        (Printf.sprintf
           "node %s is placed Local (routine-scoped scratch). Pass %s to its producing compile."
           name (Tn.requests_phrase [ Observe ]))
  | Unobservable_local path ->
      let local = List.last_exn path in
      let prov =
        match Tn.Placements.get (placements ctx) local with
        | Some (_, prov) -> Tn.provenance_to_string prov
        | None -> "undecided"
      in
      Some
        (Stdlib.Format.asprintf
           "node %s is virtual, and recomputing it reads %a, which this lineage placed Local \
            (provenance %s): routine-scoped scratch, kept by no routine, so %s cannot be observed \
            (dependency path %s). Pass %s for %a and %s for %s to their producing compiles, or \
            pass %s for %s itself."
           name Tn.Debug_name.pp (Tn.debug_name local) prov name (path_to_string path)
           (Tn.requests_phrase [ Materialize ])
           Tn.Debug_name.pp (Tn.debug_name local) (Tn.requests_phrase [ Observe ]) name
           (Tn.requests_phrase [ Materialize; Observe ])
           name)
  | Unobservable_aliased path ->
      let victim = List.last_exn path in
      let victim_name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name victim) in
      Some
        (Printf.sprintf
           "%s: tensor node %s was buffer-aliased by the liveness memory planner (config \
            buffer_aliasing): its buffer is shared with other nodes and its values are not \
            preserved past its last read within the routine that computes it (dependency path %s). \
            Pass %s for %s to the producing compile."
           (if Tn.equal victim tn then "node " ^ name ^ " cannot be read"
            else "node " ^ name ^ " is virtual, and recomputing it reads " ^ victim_name)
           victim_name (path_to_string path) (Tn.requests_phrase [ Observe ])
           (if Tn.equal victim tn then name else victim_name ^ " and for " ^ name))
  | Unobservable_merge path ->
      Some
        (Stdlib.Format.asprintf
           "node %s is virtual, and recomputing it replays a read of a merge buffer (in the stored \
            computation of %a, dependency path %s): merge-buffer contents are transient to the \
            routine receiving the transfer, so %s cannot be observed by recomputation. Pass %s to \
            its producing compile."
           name Tn.Debug_name.pp
           (Tn.debug_name (List.last_exn path))
           (path_to_string path) name
           (Tn.requests_phrase [ Materialize; Observe ]))
  | Launch_bound (path, syms) ->
      Some
        (Printf.sprintf
           "node %s is virtual, and its stored computation (dependency path %s) depends on the \
            launch index %s, whose value is bound only for a launch of the routine that stored it: \
            a host read has no binding to supply, so %s cannot be observed by recomputation. Pass \
            %s to its producing compile."
           name (path_to_string path)
           (String.concat ~sep:", " (List.map syms ~f:Idx.symbol_ident))
           name
           (Tn.requests_phrase [ Materialize; Observe ]))
  | Slice_view parent ->
      Some
        (Stdlib.Format.asprintf "node %s is an @| slice view; read its parent %a instead" name
           Tn.Debug_name.pp (Tn.debug_name parent))
  | Not_computed ->
      Some
        (Printf.sprintf
           "node %s has no buffer in this context, no host initialization data, and no computation \
            stored by any routine of this context's compilation lineage: compile (and run) a \
            routine computing it into this context first"
           name)
  | Not_observed ->
      Some
        (Printf.sprintf
           "node %s was not requested as observable in its producing compile. Pass %s to that \
            compile, or copy from an authorized source."
           name (Tn.requests_phrase [ Observe ]))

(* A deep copy of a host [Ndarray] (same precision, dims, and layout). Used so reads of shared
   initialization buffers hand the caller a private buffer it may mutate. *)
let copy_nd (src : Nd.t) : Nd.t =
  Nd.apply_with_prec
    {
      f =
        (fun prec arr ->
          let dst =
            Bigarray.Genarray.create (Bigarray.Genarray.kind arr) Bigarray.c_layout
              (Bigarray.Genarray.dims arr)
          in
          Bigarray.Genarray.blit arr dst;
          Nd.as_array prec dst);
    }
    src

(* gh-ocannl-1738: the written records of the locations a release gave up. A freed pool's locations
   are never handed out again (pool ids are minted per device and never reused), but a trimmed
   upload-arena tail is, at the same locations, to the next upload of a surviving sibling: an entry
   left behind would vouch for a buffer nobody wrote since. Retired from [fresh_writes] too, so a
   later rollback of a routine that wrote there cannot withdraw a later writer's entry. *)
let retire_written ledger ~device_id retired =
  let gone (d, (loc : BI.buffer_loc)) =
    d = device_id
    && List.exists retired ~f:(function
      | Backends.Pool pool_id -> loc.pool_id = pool_id
      | Backends.Location l -> BI.equal_buffer_loc l loc)
  in
  if not (List.is_empty retired) then (
    ledger.written_buffers <- Set.filter ledger.written_buffers ~f:(fun key -> not (gone key));
    (* gh-ocannl-1762: the writer table and the host-literal write tokens go with the location too
       -- a freed constant pool is a literal's last binder released, and its tokens would otherwise
       stay for the process. *)
    ledger.current_writers <- Map.filter_keys ledger.current_writers ~f:(fun key -> not (gone key));
    ledger.observed_tokens <- Map.filter_keys ledger.observed_tokens ~f:(fun key -> not (gone key));
    update_shared_write_tokens (Map.filter_keys ~f:(fun key -> not (gone key)));
    ledger.accumulated <- Map.filter_keys ledger.accumulated ~f:(fun key -> not (gone key));
    ledger.persisted <- Map.filter_keys ledger.persisted ~f:(fun key -> not (gone key));
    Hashtbl.map_inplace ledger.fresh_writes ~f:(List.filter ~f:(fun key -> not (gone key))))

(* gh-ocannl-1762, gh-ocannl-2547: once [ctx]'s unit is released, its holds on the ancestors a
   wrapper minted for it are given back (once per unit, serialized under [ledger.release_mutex] so
   concurrent releases cannot decrement [holders] twice and release an ancestor a sibling still
   holds), and every ancestor no unit holds any more is released outside [release_mutex], deepest
   first. Releasing an ancestor is idempotent, so the entry stays until every such release
   succeeded: a release that raised part way is resumed by the next [release] of any value of the
   unit. The first failure is re-raised once all were tried. *)
let release_minted ctx =
  let table = ctx.ledger.minted_holds in
  let unheld =
    Stdlib.Mutex.protect ctx.ledger.release_mutex (fun () ->
        match Hashtbl.find table ctx.context_id with
        | Some entry when Atomic.get (release_flag ctx.wrapped) ->
            if not entry.given_back then (
              entry.given_back <- true;
              List.iter entry.holds ~f:(fun h -> Atomic.decr h.holders));
            let unheld =
              List.filter entry.holds ~f:(fun h -> Atomic.get h.holders <= 0)
              |> List.sort ~compare:(fun a b -> Int.compare b.depth a.depth)
            in
            if List.is_empty unheld then Hashtbl.remove table ctx.context_id;
            unheld
        | Some _ | None -> [])
  in
  if not (List.is_empty unheld) then (
    Ir.Backend_impl.attempt_each (List.map unheld ~f:(fun h -> h.release_ancestor));
    Stdlib.Mutex.protect ctx.ledger.release_mutex (fun () -> Hashtbl.remove table ctx.context_id))

(* Retirement is not rollback: a released routine may have written a surviving ancestor's buffer.
   Its values and write tokens remain valid; only records no live routine can use go. *)
let retire_routine_unit ctx =
  let l = ctx.ledger in
  Option.iter (Hashtbl.find_and_remove l.routine_units ctx.context_id) ~f:(fun ids ->
      Set.iter ids ~f:(fun id ->
          match Hashtbl.find l.routine_holders id with
          | Some n when n > 1 -> Hashtbl.set l.routine_holders ~key:id ~data:(n - 1)
          | Some _ ->
              Hashtbl.remove l.routine_holders id;
              Hashtbl.remove l.routine_names id;
              Hashtbl.remove l.fresh_writes id;
              Hashtbl.remove l.token_undo id;
              Hashtbl.remove l.grad_buffers id;
              Hashtbl.remove l.accumulation_undo id;
              Hashtbl.remove l.persist_roles id;
              Hashtbl.remove l.persist_undo id;
              (* Other live routines may roll back a reset of these buffers. Scrub both snapshots as
                 well as the current counts, preserving the equality check that prevents a rollback
                 from undoing a later write. *)
              let without_count counts = Map.remove counts id in
              l.accumulated <- Map.map l.accumulated ~f:without_count;
              Hashtbl.map_inplace l.accumulation_undo
                ~f:
                  (List.map ~f:(fun undo ->
                       {
                         undo with
                         au_before = Option.map undo.au_before ~f:without_count;
                         au_after = Option.map undo.au_after ~f:without_count;
                       }));
              l.executed <- Set.remove l.executed id;
              l.current_writers <-
                Map.map l.current_writers ~f:(function
                  | Routine_writer writer when writer = id -> Released_writer
                  | writer -> writer);
              let without_id records =
                let remaining = List.filter records ~f:(fun (owner, _) -> owner <> id) in
                Option.some_if (not (List.is_empty remaining)) remaining
              in
              l.fragment_registry <- Map.filter_map l.fragment_registry ~f:without_id;
              l.zeroing_registry <- Map.filter_map l.zeroing_registry ~f:without_id
          | None -> ()))

let release ctx =
  let retire_readers () =
    Hashtbl.to_alist ctx.ledger.merge_buffer_readers
    |> List.iter ~f:(fun (transfer_id, readers) ->
        let remaining =
          List.filter readers ~f:(fun (_, context_id) -> context_id <> ctx.context_id)
        in
        if List.is_empty remaining then Hashtbl.remove ctx.ledger.merge_buffer_readers transfer_id
        else Hashtbl.set ctx.ledger.merge_buffer_readers ~key:transfer_id ~data:remaining)
  in
  let retired = ref [] in
  let device_id = Backends.query ctx.wrapped { q = (fun _ c -> c.BI.device.device_id) } in
  let retire_bookkeeping ~committed =
    Stdlib.Mutex.protect ctx.ledger.release_mutex (fun () ->
        retire_written ctx.ledger ~device_id !retired;
        if committed then (
          retire_readers ();
          retire_routine_unit ctx))
  in
  match
    Backends.query ctx.wrapped
      {
        q =
          (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
            Backends.finalize
              (module Backend)
              c ~user_hooks:ctx.user_release_hooks
              ~on_retire:(fun r -> retired := r :: !retired));
      }
  with
  | () ->
      retire_bookkeeping ~committed:true;
      release_minted ctx
  | exception exn ->
      (* gh-ocannl-1445: a release hook (graph execs) that fails runs after the pools were freed and
         leaves the context finalized, so it is a released consumer all the same. A cleanup that
         raised part way reported only what it did give up, so that is retired either way. *)
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      let committed = Backends.query ctx.wrapped { q = (fun _ c -> Atomic.get c.BI.finalized) } in
      retire_bookkeeping ~committed;
      (if committed then try release_minted ctx with _ -> ());
      Stdlib.Printexc.raise_with_backtrace exn backtrace

let same_release_unit a b = phys_equal (release_flag a.wrapped) (release_flag b.wrapped)

(* gh-ocannl-1762: see the interface. The ancestor is found on [ctx]'s lifecycle chain by its
   release flag, the identity of its unit, as [released_ancestor_depth] finds a released one. *)
let is_lifecycle_ancestor ctx ~ancestor =
  let flag = release_flag ancestor.wrapped in
  Backends.query ctx.wrapped
    {
      q =
        (fun _ c ->
          let rec walk p =
            match p with
            | None -> false
            | Some p -> phys_equal p.BI.finalized flag || walk p.BI.parent
          in
          walk c.BI.parent);
    }

let adopt_ancestor ctx ~ancestor =
  check_live ~fn:"adopt_ancestor" ctx;
  if not (is_lifecycle_ancestor ctx ~ancestor) then
    invalid_arg
      (Printf.sprintf
         "Context.adopt_ancestor: context %d is not a lifecycle ancestor of context %d (a context \
          it was compiled or decided from, directly or not)"
         ancestor.context_id ctx.context_id);
  if not (phys_equal ctx.ledger ancestor.ledger) then
    invalid_arg "Context.adopt_ancestor: the ancestor's context value belongs to another root";
  let hold =
    {
      release_ancestor = (fun () -> release ancestor);
      depth = lifecycle_depth ancestor;
      holders = Atomic.make 1;
    }
  in
  Stdlib.Mutex.protect ctx.ledger.release_mutex (fun () ->
      Hashtbl.update ctx.ledger.minted_holds ctx.context_id ~f:(function
        | None -> { holds = [ hold ]; given_back = false }
        | Some entry -> { entry with holds = entry.holds @ [ hold ] }))

let add_release_hook ctx hook =
  Backends.query ctx.wrapped
    {
      q =
        (fun _ c ->
          Stdlib.Mutex.protect c.BI.release_hooks.hooks_mutex (fun () ->
              check_live ~fn:"add_release_hook" ctx;
              ctx.user_release_hooks := hook :: !(ctx.user_release_hooks)));
    }

(* {2 Recompute-on-read (gh-ocannl-777)}

   A [Recomputable] node is read through a throwaway routine [proxy =: tn], compiled from the
   reading context so its lowering inlines [tn]'s stored computation (recompute-at-read, gh-617),
   built as plain assignments: no tensor, so no shape inference and no forward root. [proxy] is a
   fresh materialized node with [tn]'s precision and layout (unpadded dims and padding), so the
   transfer fills a host buffer [get_values] reads with [tn]'s own padding. The child context is
   released whatever happens, and its private ledger records retired, so repeated reads leave the
   parent's buffers, frontier, placements and ledger as they were. *)
let recompute_namespace = "observe"
let recompute_provenance = Tn.Site "777:recompute-on-read"

let recompute_id =
  let c = ref (-1) in
  fun () ->
    Int.incr c;
    !c

let identity_copy ~(lhs : Tn.t) ~(rhs : Tn.t) : Asgns.t =
  let dims = Tn.dims_without_padding rhs in
  let axes =
    Array.map dims ~f:(fun d ->
        if d > 1 then
          let s = Idx.get_symbol () in
          (Idx.Iterator s, Some [ (d, s) ])
        else (Idx.Fixed_idx 0, None))
  in
  let idcs = Array.map axes ~f:fst in
  let projections : Idx.projections =
    {
      components = Array.filter_map axes ~f:snd;
      lhs_dims = dims;
      rhs_dims = [| dims |];
      project_lhs = idcs;
      project_rhs = [| idcs |];
      extent_syms = [];
      debug_info =
        {
          spec = "recompute-on-read";
          derived_for = Tn.Debug_name.sexp_of_t (Tn.debug_name rhs);
          trace = [];
        };
    }
  in
  Asgns.Leaf
    (Accum_op
       {
         initialize_neutral = false;
         accum = Ir.Ops.Arg2;
         lhs;
         rhs = Asgns.Unop { op = Ir.Ops.Identity; rhs = Asgns.Node rhs };
         projections = Lazy.from_val projections;
         projections_debug = "recompute-on-read";
       })

(* Undoes the throwaway routine's ledger records after its context is released: they are private to
   it -- nothing is compiled from the child, and its output is the fresh [proxy]. (The release
   itself already retired the freed proxy buffer's [written_buffers] entry, gh-ocannl-1738.) *)
let retire_recompute_records ctx (routine : routine) =
  rollback_execution ctx routine.routine_id;
  Hashtbl.remove ctx.ledger.routine_names routine.routine_id

(* A throwaway context whose release raised before its pools were freed (the backend keeps a retry
   ledger: [finalize] resumes where it stopped). The caller never held the handle, so ownership
   stays here: each later recompute retries these first, and its records are retired once the
   release commits. A release whose pools were freed but whose release hook then raised is
   committed: its records are retired at once, as [release] retires merge readers in that case. *)
let pending_recompute_releases : (t * t * routine) list ref = ref []
let pending_recompute_mutex = Stdlib.Mutex.create ()

let release_recompute ~parent child (routine : routine) =
  match release child with
  | () -> retire_recompute_records parent routine
  | exception exn ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      if Atomic.get (release_flag child.wrapped) then retire_recompute_records parent routine
      else
        Stdlib.Mutex.protect pending_recompute_mutex (fun () ->
            pending_recompute_releases := (child, parent, routine) :: !pending_recompute_releases);
      Stdlib.Printexc.raise_with_backtrace exn backtrace

let retry_pending_recompute_releases () =
  let pending =
    Stdlib.Mutex.protect pending_recompute_mutex (fun () ->
        let p = !pending_recompute_releases in
        pending_recompute_releases := [];
        p)
  in
  (* Each failure was reported when it happened, and a failed retry is queued again, so a retry's
     own exception is not this read's to raise. *)
  List.iter pending ~f:(fun (child, parent, routine) ->
      try release_recompute ~parent child routine with _ -> ())

(* gh-ocannl-1737: every node of [reads] is recomputed by ONE throwaway routine -- a [proxy_i =:
   tn_i] copy per node, sequenced -- so reading a whole tree compiles once rather than once per
   node. Each copy inlines its node's stored computation against the leaves as they are now, exactly
   as a single-node read does; the copies only share the routine. *)
let recompute_all_to_host ctx (reads : (Tn.t * Nd.t) list) : Nd.t list =
  retry_pending_recompute_releases ();
  let reads =
    List.map reads ~f:(fun (tn, nd) ->
        let proxy =
          Tn.create ~namespace:recompute_namespace
            ~kind:(Minted { role = Minted_device; by = recompute_provenance })
            (Tn.Specified (Lazy.force tn.Tn.storage_prec))
            ~id:(recompute_id ())
            ~label:(Tn.Label.cons "recompute" tn.Tn.label)
            ~unpadded_dims:(lazy (Tn.dims_without_padding tn))
            ~padding:(lazy (Tn.get_padding tn))
            ()
        in
        (tn, proxy, nd))
  in
  let comp =
    Asgns.sequence
      (List.map reads ~f:(fun (tn, proxy, _) ->
           Asgns.comp ~embedded:(Set.singleton (module Tn) proxy) (identity_copy ~lhs:proxy ~rhs:tn)))
  in
  let describe =
    match reads with
    | [ (tn, _, _) ] -> Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)
    | _ ->
        String.concat ~sep:", "
          (List.map reads ~f:(fun (tn, _, _) ->
               Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))
  in
  let name =
    match reads with
    | [ (tn, _, _) ] -> Printf.sprintf "recompute_%d" tn.Tn.uid
    | (tn, _, _) :: _ -> Printf.sprintf "recompute_%d_and_%d_more" tn.Tn.uid (List.length reads - 1)
    | [] -> invalid_arg "Context.recompute_all_to_host: nothing to read"
  in
  let child, routine = compile ~name ctx comp Idx.Empty in
  let child = ref child in
  let read () =
    child := run !child routine;
    List.map reads ~f:(fun (tn, proxy, nd) ->
        let copied =
          Backends.query !child.wrapped
            {
              q =
                (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
                  Backend.await c.BI.device;
                  if Backend.to_host c proxy nd then (
                    Backend.await c.BI.device;
                    true)
                  else false);
            }
        in
        if not copied then
          failwith
            (Stdlib.Format.asprintf
               "Context.to_host: internal error: the recompute of %a left no buffer for it"
               Tn.Debug_name.pp (Tn.debug_name tn));
        (* The fringe of a padded node holds its committed padding value, whatever the scratch
           buffer's fringe held: the interior is moved into a freshly allocated buffer, which
           [host_buffer] fills with that value. *)
        match Tn.get_padding tn with
        | None -> nd
        | Some (padding, _) ->
            let fresh = host_buffer tn in
            Nd.apply2
              {
                f2 =
                  (fun src dst ->
                    let dims = Stdlib.Bigarray.Genarray.dims src in
                    let n = Array.fold dims ~init:1 ~f:( * ) in
                    let src = Stdlib.Bigarray.reshape_1 src n in
                    let dst = Stdlib.Bigarray.reshape_1 dst n in
                    Nd.iter_interior_runs ~padding dims ~f:(fun lo hi ->
                        Stdlib.Bigarray.Array1.blit
                          (Stdlib.Bigarray.Array1.sub src lo (hi - lo))
                          (Stdlib.Bigarray.Array1.sub dst lo (hi - lo))));
              }
              nd fresh;
            fresh)
  in
  match read () with
  | nds ->
      release_recompute ~parent:ctx !child routine;
      nds
  | exception exn ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      (try release_recompute ~parent:ctx !child routine
       with release_exn ->
         Stdio.eprintf
           "Context.to_host: releasing the recompute context of %s also failed (retried at the \
            next recompute): %s\n\
            %!"
           describe (Exn.to_string release_exn));
      Stdlib.Printexc.raise_with_backtrace exn backtrace

let recompute_to_host ctx (tn : Tn.t) (nd : Nd.t) : Nd.t =
  match recompute_all_to_host ctx [ (tn, nd) ] with [ nd ] -> nd | _ -> assert false

let read_device_buffer_to_host ctx tn =
  (* The query awaits the device (so the pending writes feeding the node land), attempts the
     device-to-host copy ([Backend.to_host]), and awaits its completion before the host buffer is
     read. *)
  let nd = host_buffer tn in
  let copied =
    Backends.query ctx.wrapped
      {
        q =
          (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
            Backend.await c.BI.device;
            if Backend.to_host c tn nd then (
              Backend.await c.BI.device;
              true)
            else false);
      }
  in
  if copied then nd
  else
    failwith
      (Stdlib.Format.asprintf
         "Context.to_host: internal error: no transfer for %a, which has a buffer" Tn.Debug_name.pp
         (Tn.debug_name tn))

let to_host_with_obs ~fn ctx (tn : Tn.t) (obs : observability) : Nd.t =
  let refuse reason =
    raise
    @@ Utils.User_error (Printf.sprintf "Context.%s: %s (backend %s)" fn reason (backend_name ctx))
  in
  match obs with
  | Stored -> read_device_buffer_to_host ctx tn
  | Host_init ->
      (* An ndarray-backed literal that is not part of any computation in this context (so it was
         never allocated on the device): its value is its registered host initialization data.
         Return a private copy so a mutating caller (e.g. [set_value]'s read-modify-write) cannot
         corrupt the shared initialization buffer used to initialize other contexts. *)
      copy_nd (Lazy.force (Option.value_exn ~here:[%here] (Ir.Host_inits.find tn)))
  | Recomputable -> recompute_to_host ctx tn (host_buffer tn)
  | Unobservable_local [ _ ] ->
      (* A [Local] node's own buffer, if the context has one at all, holds only what a host write
         put there, and its host-init data predates every run -- neither is what the routines
         computed. *)
      refuse_local ~fn ~request:Observe ctx tn
        (Option.value_exn ~here:[%here] (local_placement ctx tn))
  | Needs_context _ | Not_computed ->
      refuse
        (Stdlib.Format.asprintf "node %a is not present in context: %s" Tn.Debug_name.pp
           (Tn.debug_name tn)
           (Option.value_exn ~here:[%here] (explain_observability ctx tn obs)))
  | Unobservable_local _ | Unobservable_aliased _ | Unobservable_merge _ | Launch_bound _
  | Slice_view _ | Not_observed ->
      refuse (Option.value_exn ~here:[%here] (explain_observability ctx tn obs))

(** Transfers [tn]'s value into a fresh host [Ndarray] and returns it: its device buffer, its
    host-init data, or its recomputation ({!observability}); refuses with the reason otherwise. *)
let to_host ctx (tn : Tn.t) : Nd.t =
  check_live ~fn:"to_host" ctx;
  check_node_valid tn;
  check_not_poisoned ctx;
  to_host_with_obs ~fn:"to_host" ctx tn (observability ctx tn)

let snapshot_for_autotune ctx (tn : Tn.t) : Nd.t =
  check_live ~fn:"snapshot_for_autotune" ctx;
  check_node_valid tn;
  check_not_poisoned ctx;
  to_host_with_obs ~fn:"snapshot_for_autotune" ctx tn (raw_observability ctx tn)

let retrieve_logical_values (tn : Tn.t) (nd : Nd.t) : float array =
  let padding = Option.map ~f:fst (Tn.get_padding tn) in
  Nd.retrieve_flat_values ?padding nd

let read_for_diagnostics ctx (tn : Tn.t) : float array =
  check_live ~fn:"read_for_diagnostics" ctx;
  check_node_valid tn;
  check_not_poisoned ctx;
  retrieve_logical_values tn
    (to_host_with_obs ~fn:"read_for_diagnostics" ctx tn (raw_observability ctx tn))

(** {!to_host} over several nodes, all [Recomputable] ones through one shared throwaway routine
    (gh-ocannl-1737). Every node is classified before anything is read or compiled: the first one
    {!to_host} would refuse, in list order, raises its refusal. *)
let to_host_all ctx (tns : Tn.t list) : Nd.t list =
  check_live ~fn:"to_host_all" ctx;
  List.iter tns ~f:check_node_valid;
  check_not_poisoned ctx;
  let distinct = List.dedup_and_sort tns ~compare:Tn.compare in
  let classified = List.map distinct ~f:(fun tn -> (tn, observability ctx tn)) in
  (* A refused node raises exactly as its own read would, before any other node is read. *)
  List.iter tns ~f:(fun tn ->
      match List.Assoc.find_exn classified ~equal:Tn.equal tn with
      | Stored | Host_init | Recomputable -> ()
      | _ -> ignore (to_host ctx tn : Nd.t));
  let recomputed =
    match List.filter_map classified ~f:(function tn, Recomputable -> Some tn | _, _ -> None) with
    | [] -> []
    | recomputable ->
        List.zip_exn recomputable
          (recompute_all_to_host ctx (List.map recomputable ~f:(fun tn -> (tn, host_buffer tn))))
  in
  let read = Hashtbl.create (module Tn) in
  List.iter recomputed ~f:(fun (tn, nd) -> Hashtbl.set read ~key:tn ~data:nd);
  List.map tns ~f:(fun tn -> Hashtbl.find_or_add read tn ~default:(fun () -> to_host ctx tn))

(* gh-ocannl-1959: {!check_no_fetch_overwrite}'s rule for a host write. Only once the forward is
   compiled: a seed before that is what a routine reading the node runs on until the forward first
   runs ([shared_grad_refusal.ml], [require_grad_leaves.ml]). A materialized literal the routine
   reads has lost its in-kernel fetch (gh-ocannl-633), so a write would stay in its buffer, but the
   literal's values are declared constant: a schedule hoisting it reads the registered ones
   ([Schedule.hoistable_constant]), so the write is refused all the same. {!copy} has its own rule,
   {!check_copy_lasts}: it moves a node's value between contexts, which may be the fetch's own. Runs
   before anything of the write happens, so a refused [set_values] leaves the node's host buffer as
   it was. gh-ocannl-2021: a literal ({!literal_of}, the predicate of the routine refusal too) is
   immutable even without a fetch or a compiled forward: above the fill limit it is Reshape-backed,
   but hoisting still reads its registered values, and a [TDSL.number] a routine inlines. A view of
   a literal is refused as one, naming the literal: writing the parent instead, which {!upload}'s
   refusal of any other view says, is refused too. *)
let check_host_write_lasts ~fn ctx (tn : Tn.t) =
  match (Tn.slice_of tn, Map.find ctx.frontier.fetch_defined tn.Tn.uid) with
  | None, Some (id, name) ->
      raise
      @@ Utils.User_error
           (Stdlib.Format.asprintf
              "Context.%s: node %a is fetch-defined in this lineage: routine %s (id=%d) carries \
               its forward code, a fetch, so this write would be silently lost: a run fetches the \
               node again, or reads a literal's own values, inlined or hoisted (gh-ocannl-1959). A \
               fetch-defined node -- a Tensor.term_init or literal with at most \
               limit_constant_fill_size values, a range, an embedded symbol -- is code, not data. \
               Build a node the host writes data-backed, with Operation.init ~mutable_:true or \
               Train.host_scalar, or make it a parameter. A seed for a routine that reads the node \
               before the forward runs goes in before the forward's routine is compiled."
              fn Tn.Debug_name.pp (Tn.debug_name tn) name id)
  | _ -> (
      match literal_of tn with
      | None -> ()
      | Some lit ->
          raise
          @@ Utils.User_error
               (Stdlib.Format.asprintf
                  "Context.%s: node %a is %s with constant host values (gh-ocannl-2021). A hoisted \
                   schedule reads its registered values, and a routine inlines or fetches them, so \
                   a host write would be silently ignored, regardless of limit_constant_fill_size \
                   or whether a routine is compiled. Build mutable data with Operation.init \
                   ~mutable_:true or Train.host_scalar, use TDSL.wrap or TDSL.rebatch for ndarray \
                   data, or make it a parameter."
                  fn Tn.Debug_name.pp (Tn.debug_name tn)
                  (if Tn.equal lit tn then "a literal"
                   else
                     Stdlib.Format.asprintf "an @| slice view of %a, a literal" Tn.Debug_name.pp
                       (Tn.debug_name lit))))

(* gh-ocannl-2022: {!check_host_write_lasts}'s rule for a {!copy} into an ordinary buffer. A copy
   into a node [dst]'s lineage fetch-defines lasts only until the routine carrying the fetch next
   runs, so it is refused unless it brings the fetch's own value -- then the fetch re-establishes
   what is already there. Provenance, from what the ledger already keeps: a source holding no buffer
   of the node is served by the host round trip, which reads its registered host-init values or
   recomputes it from its own forward, neither of which a host write reaches ([host_buffer] is fresh
   per write); a source holding one must have it last written ([current_writers]) by a run of the
   routine of its own lineage that carries the fetch. A seed, a host write, a copy and a sibling's
   write to the same buffer all drop that entry, and a source compiled with the forward but not run
   still holds what was there before. Accepted regardless: a copy between two contexts binding the
   same buffer moves nothing, and a literal with registered host-init data always holds its
   registered values (gh-ocannl-2021 refuses host writes to it; its link-time upload leaves no
   [current_writers] entry). That is {!literal_of}'s contract, [Tn.known_host_constant], on the node
   itself and only with [Host_inits] data: unlike a write, a copy reads the source's buffer, and
   only the link-time upload puts the registered values in a buffer no run wrote. A view's buffer is
   its slice's fetch, and a [TDSL.number] registers no host-init data, so a source compiled with
   their fetch and not run holds nothing of the literal: those keep the provenance rule. The node's
   own uid is looked up, a view included: a view that is not an alias is fetch-defined itself, by
   its slice, and the device path writes its own buffer. Runs before the copy dispatches, so a
   refused copy allocates, reads and records nothing. *)
let check_copy_lasts ~src ~dst (tn : Tn.t) =
  match Map.find dst.frontier.fetch_defined tn.Tn.uid with
  | None -> ()
  | Some _ when has_authoritative_host_init tn -> ()
  | Some (id, name) -> (
      let src_key = buffer_key src tn in
      let no_op =
        Option.is_some src_key
        && Option.equal (fun a b -> Buffer_key.compare a b = 0) src_key (buffer_key dst tn)
      in
      let src_fetch = Map.find src.frontier.fetch_defined tn.Tn.uid in
      let reason =
        match (src_key, src_fetch) with
        | _ when no_op -> None
        | None, _ -> None
        | Some key, Some (src_id, src_name) -> (
            match Map.find src.ledger.current_writers key with
            | Some (Routine_writer writer) when writer = src_id -> None
            | _ ->
                Some
                  (Printf.sprintf
                     "the source's buffer of it was not last written by a run of %s (id=%d), the \
                      routine of the source's lineage carrying the same fetch: it holds a seed, a \
                      host write or a copy, or the routine has not run since"
                     src_name src_id))
        | Some _, None ->
            Some
              "the source's lineage carries no fetch of it, so the source's buffer holds a value \
               the caller put there"
      in
      match reason with
      | None -> ()
      | Some reason ->
          raise
          @@ Utils.User_error
               (Stdlib.Format.asprintf
                  "Context.copy: node %a is fetch-defined in the destination's lineage: routine %s \
                   (id=%d) carries its forward code, a fetch, so a copy of any other value would \
                   be silently undone by its next run (gh-ocannl-2022, gh-ocannl-1959), and %s. A \
                   copy into it is accepted when it brings the fetch's own value: from a context \
                   holding no buffer of the node, or one whose buffer a run of its own fetching \
                   routine last wrote. A fetch-defined node -- a Tensor.term_init or literal with \
                   at most limit_constant_fill_size values, a range, an embedded symbol -- is \
                   code, not data: build a node whose values move between contexts data-backed, \
                   with Operation.init ~mutable_:true or Train.host_scalar, or make it a \
                   parameter."
                  Tn.Debug_name.pp (Tn.debug_name tn) name id reason))

let grant_host_authorized ~authorized ctx (tn : Tn.t) : t =
  if authorized then { ctx with host_authorized = Set.add ctx.host_authorized tn } else ctx

(** Uploads the host buffer [nd] into [tn]'s device buffer, allocating it if needed, and returns a
    context in which [tn] is marked initialized (so a subsequent {!run} reading [tn] succeeds). *)
let upload ?persist ?(authorize = true) ctx (tn : Tn.t) (nd : Nd.t) : t =
  check_live ~fn:"from_host" ctx;
  check_node_valid tn;
  check_not_poisoned ctx;
  (* Reject direct host writes to an [\@|] slice view (gh-ocannl-293 293a). Critically, [slice_of]
     is set eagerly at construction, so this fires even when the slice has not been lowered yet and
     the lineage has no mapping -- without it the [init_from_host] fallback below would allocate a
     fresh detached buffer for the slice that later alias lowering orphans (the host write would
     update neither the parent nor any buffer the kernels read). Write the parent instead. *)
  (match Tn.slice_of tn with
  | Some (parent, _) ->
      raise
      @@ Utils.User_error
           (Stdlib.Format.asprintf
              "Context.from_host: node %a is an @| slice view; write its parent %a instead"
              Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name parent))
  | None -> ());
  (* gh-ocannl-599: refuse the write too, rather than only reporting on the read. Seeding a [Local]
     node is a no-op from the routine's point of view -- the routine reads its own local storage --
     so the upload is silently lost either way; refusing here is also what keeps the context from
     acquiring a buffer for a node with no observable buffer, which is what made the later read look
     legitimate. *)
  Option.iter (local_placement ctx tn) ~f:(refuse_local ~fn:"from_host" ~request:Materialize ctx tn);
  (* Interval analysis, Phase B: a host write acts as a writer around the bounds-settlement point --
     pre-settlement it proposes the scanned [min, max] into the node's bounds candidate,
     post-settlement it validates against the settled bounds (or raises). See
     [Tnode.bounds_state]. *)
  Tn.propose_bounds_from_host tn nd;
  let wrapped, () =
    Backends.with_backend ctx.wrapped
      {
        f =
          (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
            (* Await pending device work BEFORE the upload, mirroring [to_host]: backends with
               host-visible (Shared) buffers implement [from_host] as a direct CPU memcpy, which
               already-queued kernels writing [tn] (e.g. a just-scheduled parameter initialization)
               would otherwise execute after and overwrite — [set_values] right after
               [Train.init_params] silently lost its writes on Metal. *)
            Backend.await c.BI.device;
            let c = if Backend.from_host c tn nd then c else Backend.init_from_host c tn nd in
            Backend.await c.BI.device;
            (c, ()));
      }
  in
  let ctx = record_external_writes ?persist (derive ctx wrapped) (Set.singleton (module Tn) tn) in
  grant_host_authorized ~authorized:authorize ctx tn

let from_host ctx (tn : Tn.t) (nd : Nd.t) : t =
  check_live ~fn:"from_host" ctx;
  check_host_write_lasts ~fn:"from_host" ctx tn;
  upload ctx tn nd

let restore_for_autotune ctx (tn : Tn.t) (nd : Nd.t) : t =
  check_live ~fn:"restore_for_autotune" ctx;
  check_host_write_lasts ~fn:"restore_for_autotune" ctx tn;
  upload ~authorize:false ctx tn nd

(* A same-backend merge transfer reads the source node immediately. If that source context was
   obtained by compiling a writer but the writer has not run, device synchronization has no event to
   wait for and the transfer would silently copy the old/zero buffer. This is a cross-lineage edge,
   so it cannot live in the destination routine's integer dependency set; enforce it before
   scheduling the transfer. *)
let check_merge_source_ready src tn =
  let current_writer = Option.bind (buffer_key src tn) ~f:(Map.find src.ledger.current_writers) in
  let pending_writer =
    match current_writer with
    | Some Released_writer -> None
    | Some (Routine_writer writer_id) when Set.mem src.ledger.executed writer_id -> None
    | Some (Routine_writer writer_id) -> Some writer_id
    | None when Set.mem src.initialized_nodes tn -> None
    | None -> (
        match Map.find src.frontier.last_writer tn with
        | Some writer_id when not (Set.mem src.ledger.executed writer_id) -> Some writer_id
        | _ -> None)
  in
  match pending_writer with
  | Some writer_id ->
      let writer_name =
        Option.value (Hashtbl.find src.ledger.routine_names writer_id) ~default:"<unknown>"
      in
      failwith
        (Stdlib.Format.asprintf
           "Context.copy: cannot fill the merge buffer from node %a before source writer %s \
            (id=%d) executes"
           Tn.Debug_name.pp (Tn.debug_name tn) writer_name writer_id)
  | _ -> ()

(* The merge buffer is single-tenant. Compiling a consumer registers it against the current transfer
   generation; overwriting before every such reader has executed would leave that consumer runnable
   while changing the bytes it will read. *)
let check_merge_destination_ready dst =
  Option.iter dst.ledger.current_merge_buffer_writer ~f:(fun transfer_id ->
      let readers =
        Option.value (Hashtbl.find dst.ledger.merge_buffer_readers transfer_id) ~default:[]
      in
      let pending =
        List.filter_map readers ~f:(fun (reader_id, _) ->
            if Set.mem dst.ledger.executed reader_id then None else Some reader_id)
        |> Set.of_list (module Int)
      in
      if not (Set.is_empty pending) then
        let pending_names =
          Set.to_list pending
          |> List.map ~f:(fun reader_id ->
              Printf.sprintf "%s (id=%d)"
                (Option.value
                   (Hashtbl.find dst.ledger.routine_names reader_id)
                   ~default:"<unknown>")
                reader_id)
          |> String.concat ~sep:", "
        in
        failwith
          (Printf.sprintf
             "Context.copy: cannot overwrite the merge buffer before pending consumers execute: %s"
             pending_names))

(* [Context.copy] schedules transfers eagerly, so by the time it returns this synthetic routine is
   executed. Keeping its id in the immutable destination frontier still gives a later merge-buffer
   consumer the real read edge; it also preserves sibling-compilation semantics. *)
let record_merge_transfer dst tn ~name =
  (* gh-ocannl-1654: the retired transfer leaves no record behind -- its name included, so a long
     merge loop keeps the ledger bounded. Its id is never reused: a consumer compiled against it
     keeps depending on it, and is refused as depending on a superseded fill (see
     [check_lineage_runnable]), the only kind of id the ledger forgets the name of. *)
  Option.iter dst.ledger.current_merge_buffer_writer ~f:(fun old_transfer_id ->
      dst.ledger.executed <- Set.remove dst.ledger.executed old_transfer_id;
      Hashtbl.remove dst.ledger.merge_buffer_readers old_transfer_id;
      Hashtbl.remove dst.ledger.routine_names old_transfer_id);
  let transfer_id = dst.ledger.next_id in
  dst.ledger.next_id <- transfer_id + 1;
  Hashtbl.set dst.ledger.routine_names ~key:transfer_id ~data:name;
  dst.ledger.executed <- Set.add dst.ledger.executed transfer_id;
  dst.ledger.current_merge_buffer_writer <- Some transfer_id;
  { dst with frontier = { dst.frontier with merge_buffer_writer = Some (tn, transfer_id) } }

(** Copies [tn]'s device buffer from [src] into [dst] (or into [dst]'s stream's merge buffer for
    [~into_merge_buffer:Copy]), returning the updated destination context. When both contexts come
    from the same backend, {!Backends.pair_contexts} recovers type equality and the copy dispatches
    to the backend's [device_to_device] transfer machinery; otherwise it falls back to a host
    round-trip. *)
let copy ?(into_merge_buffer = BI.No) ~src ~dst tn =
  (* Both lineages, and BEFORE dispatch: the same-backend path runs the transfer schedule directly
     rather than through [to_host], so checking only the host round-trip would let a poisoned source
     export a possibly partially written buffer into a clean lineage — exactly what poisoning is for
     (Codex P2 on PR #256). Reading from a condemned lineage and running transfer work on one are
     both refused. *)
  check_live ~fn:"copy (source)" src;
  check_live ~fn:"copy (destination)" dst;
  (* Up front: the same-backend path never reaches [to_host]/[from_host]'s check
     (gh-ocannl-1505). *)
  check_node_valid tn;
  check_not_poisoned src;
  check_not_poisoned dst;
  let authorized = copy_source_authorized src tn in
  (* gh-ocannl-2022: before [pair_contexts] and any transfer construction, which may allocate. A
     merge-buffer fill writes the transient slab, not the node. *)
  (match into_merge_buffer with
  | BI.No ->
      if not authorized then
        raise
        @@ Utils.User_error
             (Stdlib.Format.asprintf
                "Context.copy: source node %a was not authorized for host or cross-context copy. \
                 Pass %s to its producing compile, upload it via Context.from_host/set_values, or \
                 copy from an authorized source (backend %s)"
                Tn.Debug_name.pp (Tn.debug_name tn) (Tn.requests_phrase [ Observe ])
                (backend_name src));
      check_copy_lasts ~src ~dst tn;
      check_slice_buffer ~fn:"copy" (placements dst) tn
  | BI.Copy -> ());
  (* The fallback also serves nodes with no device buffer in [src]: [to_host] reads host-init
     literals and recomputes virtual nodes. A merge buffer cannot be filled host-side, so [Copy]
     raises where the fallback would engage. *)
  let host_roundtrip ?(read = to_host) what =
    match into_merge_buffer with
    | BI.No -> upload ~authorize:authorized dst tn (read src tn)
    | BI.Copy ->
        raise
        @@ Utils.User_error
             (Stdlib.Format.asprintf "Context.copy: cannot fill the merge buffer with node %a: %s"
                Tn.Debug_name.pp (Tn.debug_name tn) what)
  in
  let same (type d r e) (impl : (d, r, e) Backends.backend_impl) (sctx : (d, r, e) BI.context)
      (dctx : (d, r, e) BI.context) =
    let (module Backend) = impl.Backends.bi_module in
    let rewrap = impl.Backends.bi_wrap in
    match Backend.device_to_device tn ~into_merge_buffer ~dst:dctx ~src:sctx with
    | Some r -> (
        (* The transfer routine's schedule is ordered on [dst]'s stream; host reads await the device
           as usual. For [Copy], the rewrapped [r.context] is what carries [merge_buffer_node = Some
           tn] into the next [compile]'s static merge-node check (gh-ocannl-288). *)
        (match into_merge_buffer with
        | BI.No -> ()
        | BI.Copy ->
            check_merge_source_ready src tn;
            check_merge_destination_ready dst);
        Ir.Task.run r.BI.schedule;
        let dst = derive dst (rewrap r.BI.context) in
        match into_merge_buffer with
        | BI.No ->
            let dst = record_external_writes dst (Set.singleton (module Tn) tn) in
            grant_host_authorized ~authorized dst tn
        | BI.Copy -> record_merge_transfer dst tn ~name:r.BI.name)
    | None ->
        if not (Map.mem sctx.BI.ctx_buffers tn) then
          host_roundtrip "the node is absent from the source context"
        else if not (Map.mem dctx.BI.ctx_buffers tn) then
          (* Present in [src], absent in [dst]: allocate in [dst] and schedule the copy. *)
          let dst =
            record_external_writes
              (derive dst (rewrap (Backend.init_from_device tn ~dst:dctx ~src:sctx)))
              (Set.singleton (module Tn) tn)
          in
          grant_host_authorized ~authorized dst tn
        else (
          (* The source and destination buffers are physically the same: nothing to transfer. Two
             independently rooted contexts can share it (a device-wide host literal, gh-ocannl-1654)
             while keeping separate ledgers, so the destination's ledger learns the buffer holds a
             value -- the
             one [check_lineage_runnable] asks of a read-only input (gh-ocannl-1462) -- when the
             source's ledger, or the source context, says it was written. Nothing was written now,
             so the access history stays as it is. *)
          (* gh-ocannl-1623: the destination adopts the buffer's current write token with it, and
             only from a source still holding its own value: a source another root overwrote since
             vouches for nothing, so the destination stays as unwritten (or as stale) as it was. *)
          if
            (Set.mem src.initialized_nodes tn
            || Option.exists (buffer_key src tn) ~f:(Set.mem src.ledger.written_buffers))
            && not (Option.exists (shared_constant_key src tn) ~f:(stale_in src.ledger))
          then
            Option.iter (buffer_key dst tn) ~f:(fun key ->
                dst.ledger.written_buffers <- Set.add dst.ledger.written_buffers key;
                Option.iter
                  (Map.find (Atomic.get shared_write_tokens) key)
                  ~f:(fun token ->
                    dst.ledger.observed_tokens <-
                      Map.set dst.ledger.observed_tokens ~key ~data:token));
          let dst = mark_initialized dst (Set.singleton (module Tn) tn) in
          grant_host_authorized ~authorized dst tn)
  in
  match Backends.pair_contexts src.wrapped dst.wrapped with
  | Backends.Same_backend (impl, s, d) -> same impl s d
  | Backends.Cross_backend ->
      (* The same-backend path transfers the device buffer, including a detached seed. Preserve the
         source bytes when the cross-backend transfer needs host staging. *)
      let read =
        if
          Tn.Placements.known_virtual (placements src) tn
          && mem src tn
          && Option.is_none (Tn.slice_of tn)
          && not (aliased src tn)
        then read_device_buffer_to_host
        else to_host
      in
      host_roundtrip ~read
        (Printf.sprintf "cross-backend transfer (%s to %s)" (backend_name src) (backend_name dst))

let get_values ctx (tn : Tn.t) : float array = retrieve_logical_values tn (to_host ctx tn)

let set_values ?(persist = false) ctx (tn : Tn.t) (values : float array) : t =
  (* Before [host_buffer] forces the node's dims: [from_host] checks only after (gh-ocannl-1505). *)
  check_live ~fn:"set_values" ctx;
  check_node_valid tn;
  check_host_write_lasts ~fn:"set_values" ctx tn;
  let nd = host_buffer tn in
  let padding = Option.map ~f:fst (Tn.get_padding tn) in
  Nd.set_flat_values ?padding nd values;
  upload ?persist:(Option.some_if persist "set_values") ctx tn nd

let get_value ctx (tn : Tn.t) (idx : int array) : float =
  let nd = to_host ctx tn in
  let padding = Option.map ~f:fst (Tn.get_padding tn) in
  let idx =
    if Ir.Indexing.Dims.length (Lazy.force tn.Tn.dims) = 0 && Array.length idx = 1 then
      if idx.(0) = 0 then [||] else invalid_arg "Context.get_value: index out of bounds"
    else idx
  in
  Nd.get_as_float ?padding nd idx

(* Reads the current device buffer, sets one element, and uploads the whole buffer back, so that the
   other elements are preserved. *)
let set_value ctx (tn : Tn.t) (idx : int array) (v : float) : t =
  check_live ~fn:"set_value" ctx;
  check_host_write_lasts ~fn:"set_value" ctx tn;
  let nd = to_host ctx tn in
  let padding = Option.map ~f:fst (Tn.get_padding tn) in
  Nd.set_from_float ?padding nd idx v;
  upload ctx tn nd

let points_1d ?from_axis ~xdim ctx (tn : Tn.t) =
  let nd = to_host ctx tn in
  let padding = Option.map ~f:fst (Tn.get_padding tn) in
  Nd.retrieve_1d_points ?from_axis ?padding ~xdim nd

let points_2d ?from_axis ~xdim ~ydim ctx (tn : Tn.t) =
  let nd = to_host ctx tn in
  let padding = Option.map ~f:fst (Tn.get_padding tn) in
  Nd.retrieve_2d_points ?from_axis ?padding ~xdim ~ydim nd

let is_initialized ctx node = Set.mem ctx.initialized_nodes node
let ordinal ctx = ctx.ordinal

let get_used_memory ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.get_used_memory c.BI.device);
    }

let get_free_and_total_memory ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.get_free_and_total_memory c.BI.device);
    }

type link_delta = Ir.Backend_intf.link_delta = {
  ld_working_bytes : int;
  ld_constant_bytes : int;
  ld_pools : int;
  ld_liveness_planned : bool;
}
[@@deriving sexp_of, equal]

let link_delta_impl ~fn ~probe ?name ?as_written ctx lowered segments =
  check_live ~fn ctx;
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.link_delta c ?name ?as_written ~probe lowered segments);
    }

let link_delta ?name ?as_written ctx lowered segments =
  link_delta_impl ~fn:"link_delta" ~probe:false ?name ?as_written ctx lowered segments

let probe_link_delta ?name ?as_written ctx lowered segments =
  link_delta_impl ~fn:"probe_link_delta" ~probe:true ?name ?as_written ctx lowered segments

type link_floor = Ir.Backend_intf.link_floor = {
  lf_working_bytes : int;
  lf_constant_bytes : int;
  lf_pools : int;
  lf_off_device_bytes : int;
  lf_replaceable_bytes : int;
  lf_overlap_bytes : int;
}
[@@deriving sexp_of, equal]

let link_floor_impl ~fn ~probe ?name ?as_written ?domain ctx lowered =
  check_live ~fn ctx;
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          Backend.link_floor c ?name ?as_written ?domain ~probe lowered);
    }

let link_floor ?name ?as_written ?domain ctx lowered =
  link_floor_impl ~fn:"link_floor" ~probe:false ?name ?as_written ?domain ctx lowered

let probe_link_floor ?name ?as_written ?domain ctx lowered =
  link_floor_impl ~fn:"probe_link_floor" ~probe:true ?name ?as_written ?domain ctx lowered

let global_debug_info ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) _c ->
          Backend.get_global_debug_info ());
    }

type merge_slab_state = { has_slab : bool; has_location : bool; capacity : int; has_writer : bool }
[@@deriving sexp_of, equal]

let merge_slab_state ctx =
  Backends.query ctx.wrapped
    {
      q =
        (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) c ->
          let dev = c.BI.device in
          {
            has_slab = Backend.has_pool dev ~pool_id:BI.merge_buffer_pool_id;
            has_location = Option.is_some !(dev.merge_buffer);
            capacity = dev.merge_buffer_capacity;
            has_writer = Option.is_some dev.updating_for_merge_buffer;
          });
    }

(* A whole searchable decision vector recorded in one lineage state: [Materialize] decisions are
   committed as final for subsequent compiles; [Inline]/[Footprint] record soft preferences. *)
let record_search (optimize_ctx : Ir.Low_level.optimize_ctx)
    (decisions : (Tn.t * Tn.Search_request.t) list) =
  let optimize_ctx = Ir.Low_level.decide_search optimize_ctx decisions in
  { optimize_ctx with placements = Tn.Placements.commit optimize_ctx.placements }

(* gh-560: the analyze-only entry points — lowering and optimization without backend codegen or
   linking. The lineage state is a value: the argument context, its ledger and frontier are
   unaffected. With the analysis cache (gh-560), a context that already compiled this routine (e.g.
   the tuner's arms) pays only the [specialize_proc] replay here. *)
let lowered_for_decisions ?name ?(requests = []) ?(decisions = []) ?facts ?limits ?accum_prec ctx
    comp bindings =
  let comp = Asgns.with_requests requests comp in
  (* Lowering forces dims like a compile does: the same gate first. *)
  frontend_gate comp;
  let optim_ctx = Backends.query ctx.wrapped { q = (fun _ c -> c.BI.optimize_ctx) } in
  (* The decisions [decide_search] records in a child context, for this one lowering. *)
  let optim_ctx =
    if List.is_empty decisions then optim_ctx else record_search optim_ctx decisions
  in
  let _name, (lowered : Ir.Low_level.optimized) =
    Backends.lower_resolved_assignments
      ~facts:(Option.value_or_thunk facts ~default:(fun () -> backend_facts ctx))
      ~limits:(Option.value_or_thunk limits ~default:(fun () -> hardware_limits ctx))
      ~accum_prec:
        (Option.value_or_thunk accum_prec ~default:(fun () -> (codegen_capabilities ctx).accum_prec))
      ?name bindings
      (Asgns.resolve_comp optim_ctx comp)
  in
  lowered

let lowered_transform_input = Backends.maybe_sink_zeros

let decision_surface ?name ctx comp bindings =
  (lowered_for_decisions ?name ctx comp bindings).Ir.Low_level.flip_candidates

(* The child a decision is recorded in: it carries [record]'s result, so the argument context and
   its other descendants are unaffected. *)
let decided ~fn ctx record =
  (* A child of a dead handle would inherit its freed buffer locations under a fresh, unset flag. *)
  check_live ~fn ctx;
  let wrapped, () =
    Backends.with_backend ctx.wrapped
      {
        f =
          (fun (type d r e) ((module Backend) : (d, r, e) Backends.backend_module) bctx ->
            (Backend.make_child ~optimize_ctx:(record bctx.BI.optimize_ctx) bctx, ()));
      }
  in
  derive ctx wrapped

(* gh-ocannl-1859: one child for the whole vector so a wrapper adopting what it minted holds the
   entire decision. *)
let decide_search ?(skip_empty = true) ctx decisions =
  if skip_empty && List.is_empty decisions then ctx
  else decided ~fn:"decide_search" ctx (fun optimize_ctx -> record_search optimize_ctx decisions)

let decide_materialized ctx tns =
  decided ~fn:"decide_materialized" ctx (fun optimize_ctx ->
      record_search optimize_ctx (List.map tns ~f:(fun tn -> (tn, Tn.Search_request.Materialize))))

let decide_inline ctx tns =
  decided ~fn:"decide_inline" ctx (fun optimize_ctx ->
      record_search optimize_ctx (List.map tns ~f:(fun tn -> (tn, Tn.Search_request.Inline))))

let decide_footprint ctx tns =
  decided ~fn:"decide_footprint" ctx (fun optimize_ctx ->
      record_search optimize_ctx (List.map tns ~f:(fun tn -> (tn, Tn.Search_request.Footprint))))
