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

exception Backend_unavailable of { backend : string; detail : string }
(** Device discovery established that this backend cannot be used on this machine: its library is
    not linked in, or the driver reports no devices. This is deliberately narrow — it is the only
    failure {!Context.auto} treats as "try the next backend" (gh-ocannl-536 landing step 5). A
    driver that is present but fails to initialize is {e not} this: that is a real problem with a
    real installation, and silently selecting another backend would hide it. *)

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

(** Element formats tensor-core instructions accept for their multiplicand operands, and (reusing
    the same constructors) for their accumulator. This is deliberately NOT [Ops.prec]: formats like
    tf32 have no byte layout of their own, so they must never appear as a tensor node's storage
    precision. *)
type mma_input_format =
  | Mma_f32  (** Genuine f32 multiply-accumulate (Metal [simdgroup_float8x8]). *)
  | Mma_tf32
      (** f32 storage computed with a 10-bit mantissa (CUDA wmma [precision::tf32], sm_80+). Not a
          storage precision — data lives in memory as ordinary f32; only tensor-core loads truncate.
          Gated by {!Numerics.t.tf32_matmuls}. *)
  | Mma_f16
  | Mma_bf16
  | Mma_fp8_e5m2
      (** OCANNL's single fp8 today ([Ops.Fp8_prec], e5m2). An e4m3 constructor slots in here when
          the precision exists (gh-ocannl-481 item 2); descriptor entries are keyed per operand
          pair, so mixed e5m2×e4m3 combinations need no interface change. *)
[@@deriving sexp_of, equal, enumerate]

let mma_input_format_name = function
  | Mma_f32 -> "f32"
  | Mma_tf32 -> "tf32"
  | Mma_f16 -> "f16"
  | Mma_bf16 -> "bf16"
  | Mma_fp8_e5m2 -> "fp8"

(** Where an advisory per-format MMA peak constant in {!hardware_limits} came from (gh-ocannl-1092).
    Carried on the constant itself so reports name the source alongside the FLOP/s figure rather
    than flattening datasheet peaks and measured figures into one label. *)
type mma_peak_provenance =
  | Datasheet_class of string
      (** Class-level dense matrix-unit peak cited from vendor architecture documentation; the
          string names the architecture class and source. *)
  | Measured_run of string
      (** Peak derived from a measuring run; the string names the hardware and run. *)
[@@deriving sexp_of]

(** Which accumulator widths an advisory {!mma_peak} constant describes (gh-ocannl-1092). On
    consumer GeForce RTX, dense FP16 with FP16 accumulation runs at twice the FP32-accumulate rate,
    so an f32-accumulate datasheet peak must not score a narrow-accumulate arm ([Wmma_f16_f16]). On
    RDNA3 [v_wmma], both accumulator widths share the same 512 FLOP/cycle/CU rate. *)
type mma_peak_accum = F32_accum_only | Any_accum [@@deriving sexp_of]

type mma_peak = {
  mma_peak_flops : float;
      (** Advisory peak dense matrix-unit throughput in FLOP/s (FMA counted as two, matching
          {!Ir.Cost_model}'s [2*m*n*k] op count). Reporting-only: never feeds autotune ranking or
          bound pruning. *)
  mma_peak_provenance : mma_peak_provenance;
  mma_peak_accum : mma_peak_accum;
}
[@@deriving sexp_of]

let mma_peak_provenance_string = function
  | Datasheet_class cite -> Printf.sprintf "datasheet (%s)" cite
  | Measured_run cite -> Printf.sprintf "measured (%s)" cite

(** A physical layout the backend's tensor-core loads can consume for a cooperatively staged operand
    tile, beyond the plain row-major one (gh-ocannl-481 item 3, D3). *)
type mma_staged_layout =
  | Mma_swizzled_b128
      (** {!Low_level.Swizzle_b128}: the CUDA inline-PTX [mma.sync] arms read it with
          [ldmatrix.sync.aligned.m8n8] or swizzle-aware byte gathers where [ldmatrix.b16] cannot
          form the register. Metal banks too but has no [ldmatrix] analogue; a later [simdgroup]-era
          entry would reuse this type. *)
[@@deriving sexp_of, equal]

(** Where a tensor-unit rendering keeps its accumulator. The distinction is observable whenever a
    reduction is split into outer [k] blocks: {!Mma_per_statement} crosses only the intrinsic's own
    [k] extent, while {!Mma_fragment_scope} crosses the enclosing serial reduction. *)
type mma_emission_scope =
  | Mma_per_statement
      (** One {!Low_level.Tile_mma} emitted by the backend's [mma_syntax] hook. In a staged schedule
          this form reloads and stores [d] at every outer [k] block. *)
  | Mma_fragment_scope
      (** A persistent accumulator emitted by [mma_fragment_syntax], loaded before and stored after
          the enclosing serial reduction. *)
[@@deriving sexp, compare, equal, enumerate]

type mma_capability = {
  mma_simd_width : int;
      (** Threads cooperating in one tile-MMA instruction (CUDA warp / Metal simdgroup width). *)
  mma_tile : int * int * int;
      (** The canonical intrinsic tile shape [(m, n, k)] (8×8×8 for Metal [simdgroup_matrix],
          16×16×16 for CUDA wmma), used where schedule construction has no typed operand site; a
          {!Low_level.t.Tile_mma}'s block extents must be multiples of the tile of the format
          actually emitted. Typed matmul/conv sketch seeds use [mma_format_tiles] below. *)
  mma_format_tiles :
    ((mma_input_format * mma_input_format * mma_input_format) * (int * int * int)) list;
      (** Per (a-operand, b-operand, accumulator) format intrinsic tile shapes, for formats whose
          tile diverges from [mma_tile] as well as the ones matching it (e.g. CUDA fp8 16×8×32, tf32
          16×16×8). Typed autotune seeds use the matching entry for divisibility; whether a given
          call ultimately emits is still decided by the backend's [mma_syntax] hook plus the
          {!Numerics} policy.

          The accumulator format is part of the key because it is NOT free to choose: the operand
          pair that a backend supports against an f32 accumulator is generally not the pair it
          supports against a narrow one. CUDA is the case that made this explicit (gh-ocannl-545):
          [nvcuda::wmma] pairs bf16 operands with a [float] accumulator only, so keying on the
          operands alone made the autotuner seed — and time, and rank — 36 candidates per arm on a
          uniformly-bf16 network that every one of them rendered as the lane-0 scalar fallback. *)
  mma_f16_wide_acc_scopes : mma_emission_scope list;
      (** The emission scopes in which the backend's uniform-f16 arm — an f16-storage destination
          with f16 operands — holds the accumulator in f32 and converts once at that scope's [d]
          boundary, as {!Numerics.Fp16_wide} requires (gh-ocannl-680, gh-ocannl-836).

          CUDA sm_80+ advertises both: {!Mma_per_statement} through its inline-PTX
          [mma.sync.m16n8k16] arm, and {!Mma_fragment_scope} since gh-ocannl-925 through
          [nvcuda::wmma] [float] accumulator fragments whose f16 [d] crosses a converted boundary
          addressed by a coordinate table (wmma's element order is unspecified, so no fragment-to-
          fragment copy). HIP advertises both scopes since gh-ocannl-789 (rocWMMA's
          [(f16, f16, f32)] fragments and converted boundary), and Metal advertises both since
          gh-ocannl-837 (mixed-type [simdgroup_multiply_accumulate] plus a converted destination
          boundary, staged through per-simdgroup threadgroup scratch since gh-ocannl-2372).
          Withholding only the unsupported scope preserves legal tensorized schedules without
          letting an outer [k] split introduce extra f16 narrowing boundaries. *)
  mma_f16_auto_wide : bool;
      (** Whether {!Numerics.Fp16_auto} resolves wide on this backend — the backend's own
          [fp16_auto_wide] constant, which its [accum_prec] and mma arm table read through the same
          {!Numerics.fp16_accum_wide} (gh-ocannl-2195). Carried here because the seeding gates
          ([Sketch_families.wide_acc_withholding], {!advertises_mma_format_in_scope}) see the
          descriptor, not the backend: under a wide-resolving auto they must withhold the
          uniform-f16 seeds of any scope missing from {!mma_f16_wide_acc_scopes}, exactly as under
          {!Numerics.Fp16_wide} (CUDA below sm_80 lists none). [true] on CUDA and HIP, [false] on
          Metal. *)
  mma_f16_narrow_floored : bool; [@sexp_drop_default.equal] [@default false]
      (** Whether the backend floors {!Numerics.Fp16_prefer_narrow} (the [performance] and
          [approximate] profiles' request) to its {!Numerics.Fp16_auto} rather than resolving it as
          {!Numerics.Fp16_narrow} — the backend's own [fp16_narrow_floored] constant, read through
          the same {!Numerics.fp16_accum_wide} as its [accum_prec] and arm table, and carried here
          for the same seeding gates as {!mma_f16_auto_wide} (gh-ocannl-2233). [true] on HIP,
          [false] on CUDA and Metal. Rendered only when [true], so the descriptors that do not floor
          keep the schedule-cache key they had (the descriptor is a [Key] field of the limits). *)
  mma_bf16_wide_acc_scopes : mma_emission_scope list;
      (** The bf16 twin of {!mma_f16_wide_acc_scopes}: the emission scopes in which the backend's
          uniform-bf16 arm holds the accumulator in f32 and converts once at that scope's [d]
          boundary, as {!Numerics.Bf16_wide} requires (gh-ocannl-838). HIP advertises both scopes
          (rocWMMA's [(bf16, bf16, f32)] fragments behind the same converted boundary as the wide
          f16 arm); CUDA sm_80+ both (its inline-PTX [m16n8k16] arm, whose accumulate is f32 in
          hardware, per statement, and since gh-ocannl-1063 that arm's per-lane registers held
          across the outer reduction); Metal both (a [simdgroup_float8x8] accumulator over bfloat
          operand fragments behind the wide-f16 arm's converted destination boundary, gh-ocannl-923,
          gh-ocannl-2372). *)
  mma_staged_layouts :
    ((mma_input_format * mma_input_format * mma_input_format) * mma_staged_layout) list;
      (** Format triples whose cooperatively staged operand tiles the backend can read in a
          non-row-major layout, and which layout (gh-ocannl-481 item 3, D3). Autotune's {e staged}
          mma sketches seed a swizzled twin per staged seed exactly for the advertised triples — the
          tuner, not a heuristic, then decides whether the bank-conflict fix beats the plain tile.

          Keyed by format triple for the same reason as [mma_format_tiles], and pre-filtered for the
          same reason (gh-ocannl-479): eligibility is per operand AND per orientation, and the
          orientation the staged sketches mint is each role's own. CUDA's fp8 arm, for instance,
          feeds A from [ldmatrix] in that orientation; B's four bytes per register are strided, so
          its row-major staged tile uses swizzle-aware byte gathers instead (gh-ocannl-1073). Both
          operands tensorize, allowing the advertised swizzled twin. Empty everywhere the question
          does not arise. *)
  mma_pipeline_depths : int list;
      (** Software-pipelining depths beyond the unpipelined 1 that autotune's {e staged} mma/conv
          sketches propose as twins of each staged seed ([Schedule.Stage ~pipeline_depth],
          gh-ocannl-487) — a list, not a flag, so the search has a dimension. The portable
          double-buffered rendering is backend-generic, but a depth is advertised only where the arm
          has been validated on hardware: Metal ([[2]], phase 1, portable form) and CUDA ([[2]] on
          sm_80+, phase 2, the [cp.async] arm); HIP stays empty until its LDS async-copy arm lands.
          Empty on CPU backends (cooperative staging is not renderable there). *)
}
[@@deriving sexp_of, equal]
(** Tensor-core capability descriptor (docs/design/tensorize-mma.md §6). Which operand precisions
    are supported is decided per call by the backend's [mma_syntax] hook (the emission is the source
    of truth); this record carries what schedule construction needs. *)

type timing_identity = { device_signature : string; toolchain_signature : Sexp.t option }
[@@deriving sexp_of, equal]
(** Concrete device capabilities and optional observed toolchain metadata for timing evidence.
    Separate from conservative construction limits. Include model/throughput properties or stable
    physical identity, not just an ordinal. Toolchain metadata is intentionally partial: its absence
    does not disable caching or claim that all driver/runtime/compiler inputs are represented. The
    toolchain signature is structured (a [Sexp.message] on CUDA and HIP, cc's list of observations),
    or an atom where the backend observes one opaque string (Metal's OS build). *)

(** The rendering the schedule cache's device key hashes: the toolchain signature as text -- an
    atom's own string, a list in [Sexp.to_string]'s machine layout -- inside the record's sexp. This
    is the form the field had while it carried printed text (before gh-ocannl-2826), so keys minted
    then stay the keys minted now. *)
let sexp_of_timing_identity_key { device_signature; toolchain_signature } =
  let module Printed = struct
    type t = { device_signature : string; toolchain_signature : string option } [@@deriving sexp_of]
  end in
  let text = function Sexp.Atom s -> s | Sexp.List _ as signature -> Sexp.to_string signature in
  Printed.sexp_of_t
    { device_signature; toolchain_signature = Option.map toolchain_signature ~f:text }

type mp_residency_limits = {
  mp_count : int;
  mp_max_threads : int;
  mp_max_blocks : int option; [@sexp.option]
  mp_warp_size : int option; [@sexp.option]
  mp_workgroup_memory_bytes : int;
  mp_workgroup_memory_reserve_bytes : int;
}
[@@deriving compare, sexp_of]
(** Physical per-multiprocessor (SM / WGP / CU) workgroup-residency geometry (gh-ocannl-2518): the
    multiprocessor count, resident thread slots per multiprocessor, optional hardware
    blocks-per-multiprocessor cap, optional physical warp/wavefront width for rounding resident
    workgroups (falling back to [simdgroup_width] when omitted; transaction pricing reads
    {!hardware_limits.device_wavefronts} independently of residency classification, gh-ocannl-2864),
    shared-memory capacity per multiprocessor in bytes, and per-block driver/hardware shared-memory
    reservation in bytes (CUDA [reserved_shared_memory_per_block], 0 on HIP), all in the same
    hardware unit (SM on CUDA, WGP on RDNA3/4 wave32 HIP, CU on CDNA wave64 HIP). Distinct from the
    [Untimed] cost-model advisories ([multiprocessors], [max_resident_threads],
    [workgroup_bytes_per_multiprocessor]), which may be unset or overridden for ranking calibration
    without altering the seed space. *)

type hip_device_residency_query = {
  hip_gcn_arch_name : string;
  hip_warp_size : int;
  hip_multiprocessor_count : int;
  hip_max_threads_per_multiprocessor : int;
  hip_shared_mem_per_multiprocessor : int;
}
(** Raw HIP device attributes needed to classify one device's physical LDS accounting unit
    independently of MMA support (gh-ocannl-2518). *)

let hip_device_workgroup_residency (q : hip_device_residency_query) : mp_residency_limits option =
  if
    q.hip_multiprocessor_count <= 0
    || q.hip_max_threads_per_multiprocessor <= 0
    || q.hip_shared_mem_per_multiprocessor <= 0
  then None
  else if
    (String.is_prefix q.hip_gcn_arch_name ~prefix:"gfx11"
    || String.is_prefix q.hip_gcn_arch_name ~prefix:"gfx12")
    && q.hip_warp_size = 32
  then
    (* RDNA3/4 wave32: HIP reports WGPs in [multiprocessor_count] and
       [max_threads_per_multiprocessor], with 128 KiB LDS and 32 workgroups per WGP, while
       [shared_mem_per_multiprocessor] reports only the 64 KiB per-CU slice. *)
    Some
      {
        mp_count = q.hip_multiprocessor_count;
        mp_max_threads = q.hip_max_threads_per_multiprocessor;
        mp_max_blocks = Some 32;
        mp_warp_size = Some 32;
        mp_workgroup_memory_bytes = 131072;
        mp_workgroup_memory_reserve_bytes = 0;
      }
  else if String.is_prefix q.hip_gcn_arch_name ~prefix:"gfx9" && q.hip_warp_size = 64 then
    (* CDNA / GCN wave64: HIP reports CUs consistently across count, resident threads and
       [shared_mem_per_multiprocessor]. *)
    Some
      {
        mp_count = q.hip_multiprocessor_count;
        mp_max_threads = q.hip_max_threads_per_multiprocessor;
        mp_max_blocks = None;
        mp_warp_size = Some 64;
        mp_workgroup_memory_bytes = q.hip_shared_mem_per_multiprocessor;
        mp_workgroup_memory_reserve_bytes = 0;
      }
  else
    (* Unverified or unknown LDS accounting unit (including RDNA1/2 [gfx10*], whose WGP vs CU
       attribute reporting is unmeasured here): fail closed to [None] rather than assuming CU. *)
    None

let hip_workgroup_residency_of_devices (devices : hip_device_residency_query list) :
    mp_residency_limits list =
  List.filter_map devices ~f:hip_device_workgroup_residency
  |> List.dedup_and_sort ~compare:compare_mp_residency_limits

(** Normalize raw per-device warp/wavefront widths into the deduplicated list stored in
    {!hardware_limits.device_wavefronts} (gh-ocannl-2864). Non-positive values are preserved as
    [None] rather than dropped so a device missing its width beside a known device still prevents
    assuming a single common wavefront. *)
let device_wavefronts_of_warp_sizes (warp_sizes : int list) : int option list =
  List.map warp_sizes ~f:(fun w -> if w > 0 then Some w else None)
  |> List.dedup_and_sort ~compare:(Option.compare Int.compare)

(** Per-device wavefronts across every queried HIP device, whether or not
    {!hip_device_workgroup_residency} classifies its LDS residency unit (gh-ocannl-2864). *)
let hip_device_wavefronts_of_devices (devices : hip_device_residency_query list) : int option list =
  device_wavefronts_of_warp_sizes (List.map devices ~f:(fun q -> q.hip_warp_size))

(* gh-ocannl-2516 / gh-ocannl-2518: concurrent resident workgroups per multiprocessor under physical
   shared-memory, thread-slot, and block-slot caps. Charges [mp_workgroup_memory_reserve_bytes] per
   resident block (CUDA reserves it per block, not once per SM; 0 on HIP). Shared by
   [Sketch_families]'s nopad residency check and [Autotune]'s saturation occupancy fallback. *)
let resident_blocks_per_mp ?simdgroup_width ~workgroup_bytes ~wg_threads (r : mp_residency_limits) :
    int option =
  if
    r.mp_count <= 0 || r.mp_max_threads <= 0 || r.mp_workgroup_memory_bytes <= 0
    || workgroup_bytes <= 0 || wg_threads <= 0
  then None
  else
    let reserve = Int.max 0 r.mp_workgroup_memory_reserve_bytes in
    let eff_threads =
      match Option.first_some r.mp_warp_size simdgroup_width with
      | Some w when w > 1 -> (wg_threads + w - 1) / w * w
      | _ -> wg_threads
    in
    let by_threads =
      let t = r.mp_max_threads / eff_threads in
      match r.mp_max_blocks with Some b when b > 0 -> Int.min t b | _ -> t
    in
    let charge = workgroup_bytes + reserve in
    if by_threads <= 0 || charge <= 0 then None
    else Some (Int.min by_threads (r.mp_workgroup_memory_bytes / charge))

type hardware_limits = {
  max_bound_pools : int option;
      (** Maximum number of distinct device-memory pools one routine may bind. [None] when the
          backend imposes no pool binding budget. Counts pools, not tensor nodes: host uploads and
          device copies into one context share arenas. Metal enforces this at link time. *)
  max_threads_per_workgroup : int option;
      (** Upper bound on the number of threads in one workgroup (CUDA thread block / Metal
          threadgroup); [None] when the backend imposes no limit (the C backends render annotated
          loops serially). *)
  max_workgroup_memory_bytes : int option;
      (** Capacity in bytes of the workgroup-shared memory (CUDA [__shared__] / Metal
          [threadgroup]); [None] when the backend imposes no limit. *)
  workgroup_residency : mp_residency_limits list; [@sexp.list]
      (** Per-device physical multiprocessor workgroup-residency geometry (gh-ocannl-2518),
          consulted by [Sketch_families] to detect when +16 B bank padding crosses an integer
          workgroups-per-MP residency tier on a saturated launch for any visible device and emit a
          [" nopad"] sibling candidate. Keeping each device's tuple intact prevents cross-device
          minima from hiding a residency drop on a heterogeneous host. [Key]-class because it shapes
          both [Autotune.tune]'s and [Autotune.model_default]'s candidate menus; omitted from the
          sexp when [[]] (Metal, CPU, unknown HIP unit, synthetic limits). *)
  max_thread_private_bytes : int option; [@sexp.option]
      (** The per-work-item budget for one kernel's declared scratch arrays: the largest private
          (stack) frame the backend's compiler accepts, less a reserve for what else lands on the
          frame (gh-ocannl-1313). The kernel's routine-scoped scratch, the function-scope arrays of
          its [Local]-placed nodes ([Schedule.thread_private_bytes]), is checked against it
          pre-driver by [Schedule.check_hardware_limits_classified], as
          [Schedule_outcome.Thread_scratch]. Without the check, a kernel over the limit reaches the
          device compiler, which refuses it untyped after compiling the whole kernel: HIP's hiprtc
          took 52 s to report [stack frame size (360544) exceeds limit (262136)] on the serial base
          form of a GPT-2 training step, whose 89 [Local] arrays declare 360452 bytes, and under
          strict failure classification that ended the search (outcome [pre-search-failure]). HIP:
          LLVM AMDGPU's frame limit of 262136 bytes, on every AMD part seen (gfx1102, gfx1151), less
          a 1 KiB reserve (that kernel's frame held 92 bytes beyond its arrays; spills add more),
          independent of the post-link scratch-budget check that HIP applies to what does compile.
          [None] where unmeasured, which checks nothing, and on the C backends. Omitted from the
          record's sexp when [None], so adding it moved no other backend's schedule-cache key. *)
  max_workgroup_dims : (int * int * int) option;
      (** Per-dimension upper bounds on the launch's workgroup shape — the caps on [.x], [.y] and
          [.z] of {!Low_level.type-launch_dims}' [block], in that order. Beside, not instead of,
          {!field-max_threads_per_workgroup}: that one caps the {e product}, and the two are not the
          same fact. CUDA's [maxThreadsDim] is [(1024, 1024, 64)] — the [.z] component is 16x
          smaller than the product cap — so a workgroup of [2 x 2 x 128] has a perfectly legal
          512-thread product and is still an invalid launch configuration (gh-ocannl-679).
          [Workgroup] slots are capped at 3 and the innermost binds [.x], so the outermost annotated
          loop's extent lands on [.z] directly; no fold is involved.

          Unlike {!field-max_grid_yz} this carries all three bounds rather than one shared one,
          because here the dimensions genuinely differ: on CUDA [.z] is the odd one out, while HIP
          (queried [max_threads_dim]) and Metal ([maxThreadsPerThreadgroup]'s three components)
          report three equal values. [None] on the C backends, which render annotated loops
          serially.

          A tuple rather than an [int array], on two independent grounds. It is the shape
          {!field-mma_tile} already uses for a 3-D quantity here; and it is {e immutable}, which
          this record needs from every field it has. The GPU backends memoize their
          [hardware_limits] behind a [lazy] and [Context.hardware_limits] returns that record
          itself, so one mutable cell anywhere in it would let a caller deriving tighter limits for
          a custom schedule write through into the process-wide singleton — after which compiles
          reject legal kernels or admit illegal ones, with nothing to point at. A tuple also makes
          the arity exactly the three [Workgroup] slots, so no reader has to bounds-check a length
          the type does not promise.

          Enforced pre-driver by [Schedule.check_hardware_limits_classified] (as
          [Schedule_outcome.Workgroup_x_extent] / [_y_] / [_z_extent]); [Schedule.default_gpu] and
          [Schedule.zero_expansion] clamp their block size against the [.x] entry too, and check the
          [.y]/[.z] entries a widened workgroup reaches, so the gate is a backstop rather than the
          first line of defence. *)
  max_grid_yz : int option;
      (** Upper bound on {e each} of the launch's [.y] and [.z] grid dimensions: the row-block count
          ([grid.(1)]) and the folded batch-extent product ([grid.(2)], the dimension [Grid] slots
          [>= 2] fold onto — gh-ocannl-643, [Low_level]'s hardware-axis section comment). One field
          rather than two because it is one hardware fact: CUDA and HIP cap [gridDim.y] and
          [gridDim.z] at the same 65535 while [gridDim.x] is 2^31-scale (on CUDA an architectural
          constant, unlike the queried per-device limits above; HIP queries it, conservatively as
          the smaller of the two components). What a caller does about an excess differs per
          dimension, and that distinction lives in the typed cause instead
          ([Schedule_outcome.Grid_y_extent] vs. [Grid_z_extent]). [None] when the backend imposes no
          such limit (Metal's threadgroups-per-grid dimensions are not 16-bit, and the C backends
          render annotated loops serially). Both dimensions are checked pre-driver by
          [Schedule.check_hardware_limits_classified]; the autotune batch-grid twins also consult
          the [.z] reading at seeding so an over-cap candidate is never proposed. *)
  mma : mma_capability option;
      (** Tile-MMA units ([simdgroup_matrix] / tensor cores); [None] when the backend has none wired
          — [Tile_mma] statements then render their scalar fallback. *)
  simd_vector : Vector_file.t;
      (** The vector register file of the C backends' explicit vector-extension renderings
          ([Vectorized] loops, the register-tiled [Tile_mma] micro-kernel): its width in bytes and
          its register count, one value so that neither can be stated without the other
          (gh-ocannl-1399). {!Vector_file.none} when the backend does no such rendering (GPU
          backends bind hardware axes instead). Carried here so schedule construction (autotune's
          seeding pre-filter, gh-ocannl-479) can statically rule out candidates the renderer must
          decline, e.g. a micro-kernel column extent below one vector's lane count.

          The count is 32 on AArch64 and on AVX-512 targets (at every width, since AVX-512VL gives
          the narrower forms the same 32), 16 on other x86 targets (SSE, AVX2) -- the target the
          kernels are compiled for, probed under their flags. It is not a function of the width: a
          16-byte file is 32 registers on NEON and 16 on SSE, and {!Register_tile.rn_cap} fits the
          register tile's columns to the count (gh-ocannl-1285), so the seeding and the renderer
          must read the same file. *)
  peak_flops : float option;
      (** Advisory peak arithmetic throughput in FLOP/s (single-precision, FMA counted as two), the
          hardware envelope of the analytic cost model (gh-ocannl-491): rough documented constants
          or cheap device queries — the model ranks candidate schedules, it does not predict
          runtimes. Never gates compilation and never overrides a measured timing; [None] when the
          backend offers no estimate. Known single-precision bias (gh-ocannl-575): a pure-fp16
          kernel on a {!native_fp16_arithmetic} target has twice this ceiling, so its roofline flops
          leg over-estimates — harmless for ranking because a site's candidates all share one
          policy-resolved compute precision (footprint widths, by contrast, are exact: they come off
          each node's own storage precision). *)
  peak_memory_bandwidth : float option;
      (** Advisory peak main-memory bandwidth in bytes/s, the other leg of the roofline envelope
          (gh-ocannl-491). Same contract as [peak_flops] — advisory, rough, never load-bearing for
          correctness; [None] when the backend offers no estimate — with one bias requirement
          (gh-ocannl-578): the value must be a {e class ceiling}, at least what any machine of the
          backend's class can sustain. Streaming kernels with exact byte counts are routine now (the
          calibration pass, packed initializations), and each one achieving more than the advisory
          trips the gh-514 agreement warning — while under [autotune_bound_pruning] an understated
          leg over-prunes. Overstatement only loosens an advisory bound; calibrated [model_peak_*]
          overrides beat these wherever fidelity matters. *)
  cache_capacity_bytes : int option; [@sexp.option]
      (** [Untimed] (see {!limits_key}): the cache capacity of the cost model's ranking score
          (gh-ocannl-1253, {!Ir.Cost_model.ranking_seconds_of}) — once a kernel's working set,
          per-block global read bytes times resident blocks, exceeds it, global reads are charged
          per block rather than as distinct cells. A FITTED constant of that proxy, not the device's
          L2 size: the working set sums per-block footprints that resident blocks share, so the
          value that separates cache-resident from DRAM-bound kernels sits well above any physical
          cache. Per-class advisories on CUDA and HIP, and a fitted one on the C backends
          (gh-ocannl-1687, [Schedulers.cpu_mma_limits]), overridable by config
          [model_cache_capacity]; [None] elsewhere: no DRAM tier (see {!field-cache_bandwidth}).
          Read only by the untimed choosers, never by schedule construction, codegen or timing — so
          it is not in the schedule-cache key ({!limits_key}). *)
  max_resident_threads : int option; [@sexp.option]
      (** [Untimed]: how many threads the whole device keeps resident at once (multiprocessors times
          threads per multiprocessor), which divided by a kernel's workgroup size is the ranking
          score's resident-block count. [None] where unknown: every block then counts as resident.
          Same readers and same cache identity as {!field-cache_capacity_bytes}. *)
  cache_bandwidth : float option; [@sexp.option]
      (** [Untimed]: the rate, in bytes/s, at which the cache serves re-reads within capacity — the
          ranking score's second tier (gh-ocannl-1253): cross-block re-reads of a kernel whose
          working set fits {!field-cache_capacity_bytes} are charged at this rate rather than for
          free; it is the requested-rate plateau of the capacity sweep below the capacity
          ([tools/calibrate_cache_capacity.exe]). Overridable by config [model_cache_bandwidth];
          [None] where unmeasured, which leaves re-reads within capacity uncharged. Same readers and
          same cache identity as {!field-cache_capacity_bytes}. *)
  issue_rate : float option; [@sexp.option]
      (** [Untimed]: the effective scalar operation rate, in operations/s ([summary.flops]' units,
          an FMA counting two), of a register-blocktiled kernel, its operand staging included — the
          ranking score's compute leg for scalar work (gh-ocannl-1442,
          {!Ir.Cost_model.ranking_seconds_of}), where {!field-peak_flops} stays the bound's ceiling;
          accepted [Tile_mma] work is priced at {!field-mma_rate}. The slope of
          [tools/calibrate_issue_rate.exe]'s sweep of the seeded weight-gradient sketch — or, where
          {!field-fill_threads} is set, the full-fill rate its launch sweep fits jointly with it
          (gh-ocannl-1479): the two are one calibration, and a pre-fill rate under a fill model
          double-counts the calibration kernel's partial fill. Read as at most {!field-peak_flops}.
          Overridable by config [model_issue_rate]; [None] where unmeasured, which prices scalar
          work at {!field-peak_flops} as before. Same readers and same cache identity as
          {!field-cache_capacity_bytes}. *)
  dram_bandwidth : float option; [@sexp.option]
      (** [Untimed]: the DRAM rate kernels achieve, in bytes/s — the ranking score's DRAM tier and
          distinct-byte charge (gh-ocannl-1442), where {!field-peak_memory_bandwidth} stays the
          bound's class ceiling. The STREAM fit of [tools/calibrate_bandwidth.exe]. Read as at most
          {!field-peak_memory_bandwidth}. Overridable by config [model_dram_bandwidth]; [None] where
          unmeasured, which prices DRAM traffic at {!field-peak_memory_bandwidth} as before. Same
          readers and same cache identity as {!field-cache_capacity_bytes}. *)
  mma_rate : float option; [@sexp.option]
      (** [Untimed]: the effective rate, in operations/s (an FMA counting two), of [Tile_mma] work
          the backend's [mma_accepts] hook accepts — the ranking score's compute leg for work on the
          matrix units (gh-ocannl-1495, {!Ir.Cost_model.ranking_seconds_of}). A FITTED constant of
          the emitted tensorized kernels, operand staging and shared-memory loads included, not the
          units' datasheet peak: the geometric mean of the rates the staged tensorized leaves of a
          site achieve ([benchmarks/gh1442_agreement.py --fit-mma]). Read as at most
          {!field-peak_flops}. Overridable by config [model_mma_rate]; [None] where unmeasured,
          which prices tile-MMA work at {!field-peak_flops} as before. Same readers and same cache
          identity as {!field-cache_capacity_bytes}. *)
  device_gather_rate : float option; [@sexp.option]
      (** [Untimed]: how many per-lane operand gather instructions a lane group issues per second
          from DEVICE memory — the rate of the ranking score's device-gather term (gh-ocannl-1495,
          {!Ir.Cost_model.device_operand_gathers}): a [Tile_mma] operand the arm gathers element by
          element straight from global memory (an unstaged inline-PTX operand) costs its count over
          this rate, at the [Tile_mma] contexts' fill. Its unit is the operand-load count's
          (executions per lane group times instructions per lane). Shared-memory gathers, [ldmatrix]
          and whole-fragment loads are not counted. A FITTED constant: the rate that makes a site's
          unstaged tensorized leaves' excess over {!field-mma_rate} come out as measured
          ([benchmarks/gh1442_agreement.py --fit-mma]). Overridable by config
          [model_device_gather_rate]; [None] where unmeasured, which adds no term. Same readers and
          same cache identity as {!field-cache_capacity_bytes}. *)
  multiprocessors : int option; [@sexp.option]
      (** [Untimed]: the device's multiprocessor (SM / CU / GPU core) count — the [P] of the ranking
          score's launch fill (gh-ocannl-1479, {!Ir.Cost_model.context_fill}). Queried on CUDA and
          HIP; on Metal, which publishes none, read from the IORegistry's [gpu-core-count]
          (gh-ocannl-1638; [None] on a non-AGX GPU); [None] elsewhere. Overridable by config
          [model_multiprocessors]. The launch fill applies only when both this and
          {!field-fill_threads} resolve. Same readers and same cache identity as
          {!field-cache_capacity_bytes}. *)
  fill_threads : int option; [@sexp.option]
      (** [Untimed]: the threads per multiprocessor at which a register-blocktiled kernel's scalar
          issue saturates — the [t] of the launch fill (gh-ocannl-1479). A FITTED constant of the
          launch sweep of [tools/calibrate_issue_rate.exe], jointly with {!field-issue_rate}, which
          it normalizes (the rate is then a full-fill rate); not the physical residency. Per-class
          advisories where measured, overridable by config [model_fill_threads]; [None] elsewhere,
          which leaves the compute leg as before. Same readers and same cache identity as
          {!field-cache_capacity_bytes}. *)
  fill_chains : int option; [@sexp.option]
      (** [Untimed]: the independent accumulation chains a thread must carry to count as a whole
          thread in the launch fill -- the cap [L] of its per-thread ILP credit (gh-ocannl-1639,
          {!Ir.Cost_model.context_fill}'s [fm_chains]): a context whose threads carry [c < L] chains
          ({!Ir.Cost_model.launch_contexts}' census: a register tile's [rm * rn] private
          accumulators) counts [T * c / L] threads. {!field-fill_threads} was fitted on 4x4 register
          tiles (16 chains a thread), so at any [L <= 16] every calibration kernel's fill, and with
          it {!field-fill_threads} and {!field-issue_rate}, is unchanged: the cap needs no refit of
          either, and above 16 they would need one. A FITTED constant, per device class,
          ranking-only (the launch sweep cannot identify it: its threads all carry 16 chains).
          Overridable by config [model_fill_chains]; [None] where unfitted, which is [L = 1], the
          thread-only fill -- every backend today: the rog fit moved no ranking decision
          (cuda_backend.ml has the evidence). Read wherever the fill model is, the [auto] seeding
          gate included. Same cache identity as {!field-cache_capacity_bytes}. *)
  transaction_rate : float option; [@sexp.option]
      (** [Untimed]: how many excess 32-byte memory sectors a device serves per second -- the rate
          of the ranking score's memory-transaction term (gh-ocannl-1600,
          {!Ir.Cost_model.memory_transactions}): per launch block (its lane groups of wavefront
          lanes, gh-ocannl-2567, gh-ocannl-2864, sharing what L1 serves), the sectors a global
          access touches beyond the compact count for the same distinct bytes, at the access's own
          context fill, added to the compute leg. What orders a layout whose lanes read contiguous
          cells against a twin whose lanes stride. A FITTED constant
          ([benchmarks/gh1600_txn_fit.py]), per device class. Overridable by config
          [model_transaction_rate]; [None] where unmeasured, which adds no term and keeps the
          coalesced layouts out of [model_default]'s candidate set. Same readers and same cache
          identity as {!field-cache_capacity_bytes}. *)
  device_wavefronts : int option list; [@sexp.list]
      (** [Untimed] (see {!limits_key}): the deduplicated physical warp/wavefront width of every
          queried device ([Some w] when positive, [None] when a queried device reports no positive
          width), carried independently of whether {!field-workgroup_residency} classifies the
          device's LDS residency unit (gh-ocannl-2864). Read only by [Autotune.pricing_wavefront]
          (through {!val-untimed_limits}) for the ranking score's memory-transaction count and
          [Autotune.model_explain]'s transaction columns: one common positive width across all
          queried devices is used, falling back to {!field-simdgroup_width} when devices disagree,
          any width is missing, or no device width was queried (Metal, CPU, synthetic limits).
          Residency rounding in {!resident_blocks_per_mp} keeps reading
          {!mp_residency_limits.mp_warp_size}. Omitted from the sexp when [[]], so schedule-cache
          keys are unchanged. *)
  workgroup_bytes_per_multiprocessor : int option; [@sexp.option]
      (** [Untimed]: the workgroup-shared memory one multiprocessor (SM / WGP) holds for all its
          resident blocks -- the capacity of the ranking score's occupancy factor (gh-ocannl-1600,
          {!Ir.Cost_model.val-occupancy}): a kernel declaring [W] workgroup bytes in blocks of [T]
          threads keeps [min (capacity / W) (threads per multiprocessor / T)] blocks resident, and
          its compute leg is divided by the fraction of the multiprocessor's thread slots they fill
          (the threads per multiprocessor are {!field-max_resident_threads} over
          {!field-multiprocessors}). Also the second half of [model_default]'s gate on the coalesced
          layouts, beside {!field-transaction_rate}: their deep-K tiles are told apart only by it.
          The physical value where advisory (HIP's RDNA wave32 parts: 128 KiB of LDS per WGP, the
          unit HIP counts as a multiprocessor); [None] where the occupancy does not explain the
          measured order (CUDA, gh-ocannl-1600) or is unmeasured. Overridable by config
          [model_workgroup_bytes_per_multiprocessor]. Same readers and same cache identity as
          {!field-cache_capacity_bytes}. *)
  staged_copy_rate : float option; [@sexp.option]
      (** [Untimed]: how many bytes per second a launch's operand staging copies move into workgroup
          memory -- the rate of the ranking score's staged-copy term (gh-ocannl-1821,
          {!Ir.Cost_model.type-operand_census}'s [oc_staged]): the bytes a scalar blocktile's copies
          write into its staged tiles over every block and k-step
          ([M * N * K * (BM + BN) / (BM * BN)] cells), each context's over its fill, added to the
          compute leg. What orders a site's staged block tiles (64-, 32- and 16-wide) against each
          other, which the flat compute leg tied and the k-block depth does not explain. Where it
          resolves, the launch fill also takes the launch tail ({!Ir.Cost_model.context_fill}'s
          [tail]): the two were fitted together, on top of {!field-issue_rate} -- refit one, refit
          both. The [auto] seeding gate also prices direct global scalar operand reads at this rate
          (gh-ocannl-2279). It is the second half of [model_default]'s gate on the coalesced
          layouts, beside {!field-transaction_rate}, as an alternative to
          {!field-workgroup_bytes_per_multiprocessor}. A FITTED constant
          ([benchmarks/gh1600_txn_fit.py --staged-rate], [benchmarks/gh1821_geometry_fit.py] on
          listings without the kernels' [stg=]), per device class, in bytes of the staged node's
          storage precision (fitted at f32). Overridable by config [model_staged_copy_rate]; [None]
          where unmeasured, which adds no term, leaves the fill continuous and admits nothing. Read
          by [model_default]'s ranking only: the [auto] seeding gate, which weighs a staged sketch
          against an unstaged preset the term was not fitted for, prices neither the term nor the
          tail. Same cache identity as {!field-cache_capacity_bytes}. *)
  staged_idle_rate : float option; [@sexp.option]
      (** [Untimed]: how many refused bytes per second a launch's partition-guarded operand staging
          copies pay for workgroup lanes left idle across the phase barrier (gh-ocannl-2280,
          {!Ir.Cost_model.type-operand_census}'s [oc_idle]): when a [Workgroup] [i < c] guard
          encloses a staged copy (e.g. a 64x64x8/4x4 blocktile whose 16-thread workgroup axis copies
          an 8-deep k-tile), the refused lanes' bytes over their fill are added to the compute leg
          over this rate. A FITTED constant ([benchmarks/gh1600_txn_fit.py --idle-rate]), per device
          class. Overridable by config [model_staged_idle_rate]; [None] where unmeasured, which adds
          no term. Read by the leaf ranking ([model_default], [model_explain]); the [auto] seeding
          gate prices no idle bytes. Same cache identity as {!field-cache_capacity_bytes}. *)
  shared_load_rate : float option; [@sexp.option]
      (** [Untimed]: how many workgroup-memory cells per second a launch's threads load beyond the
          calibration register tile's reuse -- the rate of the ranking score's register-reuse term
          (gh-ocannl-2262, {!Ir.Cost_model.type-operand_census}'s [oc_shared]): per k-step a thread
          of an [rm x rn] register tile reads [rm + rn] staged cells for [rm * rn] multiply-adds,
          and the loads beyond {!Ir.Cost_model.reference_loads_per_op} per scalar operation (the 4x4
          tile {!field-issue_rate} was fitted on, whose loads that rate already carries), each
          context's over its fill, are added to the compute leg. What orders a 2x2 register tile
          against a 4x4 one at one block tile, which every other term ties. A FITTED constant
          ([benchmarks/gh1600_txn_fit.py --shared-rate]), per device class. Overridable by config
          [model_shared_load_rate]; [None] where unmeasured, which adds no term. Read by the leaf
          ranking ([model_default], [model_explain]); the [auto] seeding gate prices no shared
          loads. Same cache identity as {!field-cache_capacity_bytes}. *)
  fill_lane_width : int option; [@sexp.option]
      (** [Untimed]: the lane group a block's threads issue in, as the launch fill counts them
          (gh-ocannl-2262, {!Ir.Cost_model.context_fill}'s [lane_width]): a block of [T] threads
          occupies [W * ceil (T / W)] lanes, and saturated, does [T] lanes' work of them -- a
          16-thread block on 32-lane groups half a full group's. Unsaturated launches, and blocks of
          a multiple of [W] threads (every calibration kernel's), fill as without it. Not fitted:
          the hardware's issue width, stated where the score's evidence supports it, from the
          binding {!field-simdgroup_width} reads. Overridable by config [model_fill_lane_width];
          [None], which is [W = 1], the thread-only fill. Read wherever the fill model is but the
          [auto] seeding gate, which keeps the thread-only fill. Same cache identity as
          {!field-cache_capacity_bytes}. *)
  barrier_rate : float option; [@sexp.option]
      (** [Untimed]: how many explicit workgroup thread-barriers per second the device retires --
          the rate of the ranking score's workgroup-barrier term (gh-ocannl-2516,
          {!Ir.Cost_model.type-operand_census}'s [oc_barriers]): explicit
          {!Low_level.t.Workgroup_barrier} arrivals scaled by launch [block_threads] over their
          launch fill, added to the compute leg before occupancy. Separates deeper K-tiles (fewer
          barriers per output tile) from guard-free shallow K-tiles without confounding block-tile
          area. A FITTED constant ([benchmarks/gh1600_txn_fit.py --barrier-rate]), per measured
          device class. Overridable by config [model_barrier_rate]; [None] where unmeasured, which
          adds no term. Read by the leaf ranking ([model_default], [model_explain], and
          model-ordered [seeded_params]); the [auto] seeding gate's preset comparison prices no
          barriers. Same cache identity as {!field-cache_capacity_bytes}. *)
  mma_peak_f16 : mma_peak option; [@sexp.option]
      (** [Reporting] (see {!limits_key}): advisory dense matrix-unit peak for FP16 operands, in
          FLOP/s (FMA counted as two), with its provenance (gh-ocannl-1092). Reporting-only: used by
          the benchmark report's [kernel %peak] column through {!Autotune.mma_peak_leg} and
          [Bench_json.choose_ceiling]; never consulted by schedule construction, codegen, timing,
          autotune bound pruning, or untimed model ranking ([test/operations/limits_field_classes]
          enforces this). Overridable by config [model_peak_mma_f16]; [None] where no separate
          matrix-unit constant applies (e.g. Metal, where {!field-mma_uses_scalar_peak} maps
          tensorized kernels to the scalar ceiling, and the C backends). *)
  mma_peak_bf16 : mma_peak option; [@sexp.option]
      (** [Reporting]: advisory dense matrix-unit peak for BF16 operands, in FLOP/s, with its
          provenance (gh-ocannl-1092). Overridable by config [model_peak_mma_bf16]. Same contract as
          {!field-mma_peak_f16}. *)
  mma_peak_tf32 : mma_peak option; [@sexp.option]
      (** [Reporting]: advisory dense matrix-unit peak for TF32 operands (f32 storage truncated to
          10-bit mantissa on CUDA sm_80+ tensor cores), in FLOP/s, with its provenance
          (gh-ocannl-1092). Overridable by config [model_peak_mma_tf32]. Same contract as
          {!field-mma_peak_f16}. *)
  mma_peak_fp8 : mma_peak option; [@sexp.option]
      (** [Reporting]: advisory dense matrix-unit peak for FP8 operands (CUDA sm_89+ e5m2), in
          FLOP/s, with its provenance (gh-ocannl-1092). Overridable by config [model_peak_mma_fp8].
          Same contract as {!field-mma_peak_f16}. *)
  mma_uses_scalar_peak : bool; [@sexp_drop_default.equal] [@default false]
      (** [Reporting] (see {!limits_key}): whether GPU [Tile_mma] intrinsics execute on the same
          shader ALUs as scalar f32 arithmetic, so the scalar {!field-peak_flops} ceiling (and any
          [model_peak_flops] override) applies directly to tensorized kernels when no per-format
          [model_peak_mma_*] override is set (gh-ocannl-1092). [true] on Apple Silicon Metal
          ([simdgroup_matrix] runs on the shader ALUs on M1-M4); [false] elsewhere. Never consulted
          by scheduling, codegen, timing, or autotune ranking. *)
  native_fp16_arithmetic : bool;
      (** Whether 16-bit float arithmetic executes natively at twice f32's lane count
          (gh-ocannl-516: ARMv8.2-FP16, AVX512-FP16). [false] covers both "no [_Float16] on this
          target" and the middle case that matters for ranking: the type exists and computes
          correctly, but the compiler implements it by promoting to float, so the lane count does
          {e not} double and candidates must not be seeded as if it did. Whether the type exists at
          all is a separate, purely textual question the emitted C answers for itself
          ([HAS_NATIVE_FLOAT16]); this field is about throughput.

          Always [false] on the GPU backends, whose 16-bit story is their native types and
          tensor-core shapes rather than a CPU vector width. *)
  simdgroup_width : int option;
      (** The SIMD-group (warp) width the backend's warp-shuffle renderings assume -- its [C_syntax]
          configuration's [warp_size]: 32 on Metal, CUDA and HIP (whose shuffles pass an explicit
          width of 32, wave64 CDNA parts included). [None] where kernels render no shuffles (the C
          backends). The default GPU schedule retypes a cooperative lane reduction only at a
          multiple of this width, at most [lane_all_reduce_simdgroups] of them (gh-ocannl-1124,
          gh-ocannl-1168). Not the hardware wavefront: the memory-transaction count
          ({!field-transaction_rate}) groups lanes by {!field-device_wavefronts} where every queried
          device agrees on one positive width, by this width otherwise (disagreement, a missing
          device width, or none queried; gh-ocannl-2567, gh-ocannl-2864,
          [Autotune.pricing_wavefront]), and counts nothing where this is [None]. *)
  lane_scalar_recompute_cheap : bool;
      (** Device economics (gh-ocannl-1124): whether scalar work every lane of a lane geometry
          recomputes redundantly -- the per-pair preamble a lane nest repeats in each of its lanes
          (the fused attention backward's [p], [dp], [ds]) -- is cheap relative to a thread's serial
          walk over the channel loop that the plain plan pays it once for. Measured: true on Metal
          (M4 Max) and CUDA (RTX, rog-nv), whose dK and dQ nests on lanes cut the D1 training step
          by 2-9%; false on HIP (gfx1151), where the same lanes cost 7-20% against the plain dK
          plan. [false] -- today's behaviour, the plain plan -- wherever unmeasured, and on the C
          backends, which run no lane geometry. Read by the default GPU schedule's
          [gpu_lane_preamble_reduction = auto] and its [gpu_serial_lanes = auto] (gh-ocannl-1167):
          where false, the stage-1 lanes of gh-ocannl-1003 are still taken in a kernel that admits
          them (the forward value pass won on gfx1151), but are no reason to cut a kernel (the fused
          backward's dV cut from dK for them lost to the merged plain kernel). *)
  lane_all_reduce_simdgroups : int;
      (** Device economics (gh-ocannl-1168): the most simdgroups a cooperative lane all-reduce is
          worth spanning. At one simdgroup the all-reduce is a register butterfly; across [k > 1] it
          stages each simdgroup's partial in workgroup-shared memory between two barriers per
          (query, key) pair, which may eat the lanes' win -- so a head wider than [simdgroup_width]
          (GPT-2's 64) gets lanes only where that was measured to pay. [1] (one simdgroup, the
          gh-ocannl-1124 rule) wherever unmeasured, and on the C backends, which run no lane
          geometry. Measured: 4 on Metal (M4 Max; the D1 training step at head width 64 0.97x /
          0.92x / 0.82x at seq 128 / 512 / 1024, at width 128 0.69x at seq 512, against the plain
          plan: benchmarks/gh1133_cells.sh [d1ar4] vs [d1ar1]); 4 on CUDA (RTX, rog-nv; at head
          width 64 0.84x / 0.52x / 0.41x at seq 128 / 512 / 1024, at width 128 0.37x at seq 512, the
          same A/B, gh-ocannl-1256). Read by the default GPU schedule's
          [gpu_lane_all_reduce_simdgroups = auto]. *)
  online_softmax_auto_block : int;
      (** Automatic key-block size for [online_softmax_block=auto] (gh-ocannl-1171); 0 selects the
          two-pass rewrite. Metal and CPU keep 16 from the gh-ocannl-1003 block sweep
          ([benchmarks/report-gh1003-block-fold.md]). CUDA's tuned f32 transformer measured 4.49 ms
          at 16 versus 2.44 ms at 0 with tf32 retained (gh-ocannl-1194); CUDA and unmeasured devices
          conservatively select 0. HIP gfx1151 unified measured 7.22 ms at 16 versus 4.72 ms at 0;
          other HIP and unmeasured targets conservatively select 0. Explicit numeric sizes bypass
          this policy. Consumed before lowering analyses, so the resolved choice is in the code
          digest. *)
  worker_pool_tag : string option;
      (** Compact signature of the worker pool timings execute on ([w8P], [w24], ...), filled by the
          CPU backends from the pool-uniformity policy (gh-ocannl-530). Enters the autotune
          disk-cache key the way the numerics tag does: schedules crowned on one pool do not
          transfer to another, so a policy flip or a different external pinning must re-tune rather
          than replay. [None] (GPU backends) leaves the cache key unchanged. *)
  codegen_tag : string option;
      (** Compact signature of this backend's {e codegen} configuration: the settings the backend
          consults when rendering and compiling a kernel, which are therefore invisible to the
          canonical digest of the lowered code (gh-ocannl-572). Same contract as
          {!field-worker_pool_tag} — it enters the autotune disk-cache key, so a knob flip re-tunes
          instead of replaying a winner crowned in another codegen regime, which is the hazard
          gh-ocannl-568 measured at 5.9x. Fill it from resolved values, not raw settings: what
          ["auto"] resolves to is a per-machine fact, and crowns do not transfer across machines
          either. [None] where the backend has no such knobs. *)
}
[@@deriving sexp_of]

(** Equality of the [(a-operand, b-operand, accumulator)] format triple that keys
    {!mma_capability.mma_format_tiles} and {!mma_capability.mma_staged_layouts}. All three
    components are part of the key, for the reason those fields document (gh-ocannl-545): which
    operand pair a backend supports is a function of the accumulator it is paired against. *)
let equal_mma_format_triple (a1, b1, d1) (a2, b2, d2) =
  equal_mma_input_format a1 a2 && equal_mma_input_format b1 b2 && equal_mma_input_format d1 d2

(* Prefer tf32 multiplicands when the policy permits them and the backend advertises that tile. The
   accumulator always has the destination's storage format. *)
let mma_format_triples, mma_format_triple_for_precisions =
  let triples_with ~tf32_matmuls ~a_prec ~b_prec ~d_prec =
    let input_formats (prec : Ops.prec) =
      match prec with
      | Ops.Half_prec _ -> [ Mma_f16 ]
      | Ops.Bfloat16_prec _ -> [ Mma_bf16 ]
      | Ops.Fp8_prec _ -> [ Mma_fp8_e5m2 ]
      | Ops.Single_prec _ -> if tf32_matmuls then [ Mma_tf32; Mma_f32 ] else [ Mma_f32 ]
      | _ -> []
    in
    let accumulator =
      match (d_prec : Ops.prec) with
      | Ops.Half_prec _ -> Some Mma_f16
      | Ops.Bfloat16_prec _ -> Some Mma_bf16
      | Ops.Single_prec _ -> Some Mma_f32
      | _ -> None
    in
    match accumulator with
    | None -> []
    | Some d_format ->
        List.concat_map (input_formats a_prec) ~f:(fun a_format ->
            List.map (input_formats b_prec) ~f:(fun b_format -> (a_format, b_format, d_format)))
  in
  let mma_format_triples ~a_prec ~b_prec ~d_prec =
    triples_with ~tf32_matmuls:(Numerics.get ()).Numerics.tf32_matmuls ~a_prec ~b_prec ~d_prec
  in
  let mma_format_triple_for_precisions ~tf32_matmuls (mma : mma_capability) ~a_prec ~b_prec ~d_prec
      =
    List.find (triples_with ~tf32_matmuls ~a_prec ~b_prec ~d_prec) ~f:(fun key ->
        List.Assoc.mem mma.mma_format_tiles key ~equal:equal_mma_format_triple)
  in
  (mma_format_triples, mma_format_triple_for_precisions)

let mma_tile_for_precisions (mma : mma_capability) ~a_prec ~b_prec ~d_prec =
  List.find_map (mma_format_triples ~a_prec ~b_prec ~d_prec) ~f:(fun key ->
      List.Assoc.find mma.mma_format_tiles key ~equal:equal_mma_format_triple)

(** Whether the backend's tensor-core unit advertises an intrinsic tile for this [(a, b, d)] format
    triple -- [false] when it advertises the triple's operands only against another accumulator, and
    [false] when the backend has no such unit at all ([mma = None]).

    The typed way to interrogate the MMA seam ({!hardware_limits.mma}, gh-ocannl-822): callers ask
    the descriptor rather than re-deriving the [mma_format_tiles] lookup, which is easy to open-code
    with the accumulator dropped from the key. Whether a given call ultimately emits is still
    decided per call by the backend's [mma_syntax] hook plus the {!Ir.Numerics} policy; this answers
    what schedule construction and its tests can know statically. *)
let advertises_mma_format (limits : hardware_limits) ~a ~b ~d =
  match limits.mma with
  | None -> false
  | Some mma -> List.Assoc.mem mma.mma_format_tiles (a, b, d) ~equal:equal_mma_format_triple

(** Whether the advertised triple is available in this accumulator scope under an explicit numerics
    policy. This is a descriptor judgment, not a promise that a particular statement emits:
    geometry, strides, address spaces and logging can still make the backend decline it. [Mma_tf32]
    describes f32 operand storage; it requires [tf32_matmuls]. Uniform narrow triples additionally
    require the matching wide-accumulator scope when that policy is selected — for f16 also when
    {!Numerics.Fp16_auto} resolves wide on the backend ({!mma_capability.mma_f16_auto_wide},
    gh-ocannl-2195). *)
let advertises_mma_format_in_scope (limits : hardware_limits) ~(policy : Numerics.t) ~scope ~a ~b ~d
    =
  advertises_mma_format limits ~a ~b ~d
  && ((not (equal_mma_input_format a Mma_tf32 || equal_mma_input_format b Mma_tf32))
     || policy.tf32_matmuls)
  &&
  match limits.mma with
  | None -> false
  | Some mma -> (
      let has scopes = List.mem scopes scope ~equal:equal_mma_emission_scope in
      match (a, b, d) with
      | Mma_f16, Mma_f16, Mma_f16
        when Numerics.fp16_mode_accum_wide ~auto_wide:mma.mma_f16_auto_wide
               ~narrow_floored:mma.mma_f16_narrow_floored policy.fp16_arithmetic ->
          has mma.mma_f16_wide_acc_scopes
      | Mma_bf16, Mma_bf16, Mma_bf16
        when Numerics.equal_bf16_mode policy.bf16_arithmetic Numerics.Bf16_wide ->
          has mma.mma_bf16_wide_acc_scopes
      | _ -> true)

type mma_arm = {
  arm_name : string;
      (** The arm's own marker, as its rendering comment carries it (e.g. [wmma-tf32], [mma-bf16]):
          which arm, not only what it accumulates at. *)
  arm_accumulator : Ops.prec;  (** The precision the arm's accumulator resides at. *)
  arm_floor : int option;
      (** The device-architecture floor the arm itself checks before emitting, in the backend's own
          numbering (CUDA compute capability). [None] where the backend gates tensor units at the
          device level only ({!hardware_limits.mma}). *)
}
(** The tensor-unit arm a backend's mma emission resolves one storage-precision triple to, in one
    emission scope, under the current numerics policy (gh-ocannl-1153). What [accum_prec] cannot
    say: an arm the policy chooses whose operands are consumed in a format no storage precision
    names — CUDA's tf32 arm reads f32 storage as tf32, and accumulates at exactly the f32 that
    [accum_prec] already reports for f32 with the policy off. *)

type mma_operand_place = [ `Device | `Shared | `Thread ] * [ `Plain | `Swizzled_b128 ]
(** Where a tile-MMA input operand lives and how it is laid out, as the emission hooks see it: the
    address space the renderer classifies the node into (workgroup-shared, device-resident, or a
    per-thread array) and its physical layout ([`Swizzled_b128] for a [Low_level.Swizzle_b128]
    staged tile). What {!codegen_capabilities.mma_operand_loads} decides the load path by. *)

type mma_fragments = {
  mf_tile : int * int * int;
      (** The intrinsic tile [(tm, tn, tk)] the arm emits: an [a] fragment is [tm x tk], a [b]
          fragment [tk x tn]. *)
  mf_reloads : bool;
      (** [true]: both fragments are loaded inside the [m/tm x n/tn x k/tk] tile loops, so each is
          reloaded for every tile of the other operand's free axis (CUDA's inline-PTX arms);
          [false]: each fragment loads once per reduction step and is reused across that axis
          (CUDA's wmma arms). *)
  mf_fragment_loads : bool;
      (** [true]: each fragment not loaded through [ldmatrix] comes in whole, by one cooperative
          matrix load (CUDA's wmma [load_matrix_sync]); [false]: by per-lane element gathers (the
          inline-PTX arms). *)
}
(** An mma arm's fragment structure, as its emission loops load operands (gh-ocannl-1254). *)

type legality_facts = {
  binds_grid : bool;
      (** Whether the backend binds [Grid] loops to hardware indices
          ([Option.is_some (C_syntax_config.hardware_index ~kind:`Grid ~slot:0)]). *)
  binds_workgroup : bool;
      (** Whether the backend binds [Workgroup] / [Workgroup_reduce] loops to hardware indices
          ([Option.is_some (C_syntax_config.hardware_index ~kind:`Workgroup ~slot:0)]). *)
  fork_join_default : bool;
      (** Default [Low_level.parallel_violation ~fork_join] mode ([not binds_grid]): true on
          host-pool CPU backends when no workgroup-shared staging is present. *)
  warp_size : int;
      (** Hardware warp/simdgroup shuffle width ([0] on CPU; [32] on CUDA, Metal, and HIP —
          [builtins_hip.ml] passes an explicit width of [32] to [__shfl_xor] even on wave64
          devices). *)
  has_workgroup_staging : bool;
      (** Whether the backend provides hardware workgroup-shared declarations and barriers
          ([Option.is_some shared_decl_prefix && Option.is_some barrier_syntax]). *)
  accum_prec : Ops.prec -> Ops.prec;
      (** Resolved accumulator residency for a storage precision, from [C_syntax_config.accum_prec],
          read dynamically under the current numerics policy. *)
}
(** Stable per-backend legality facts derived once from {!Ir.C_syntax.C_syntax_config}
    (gh-ocannl-1463 §3), separated from per-program resolved bindings. *)

type codegen_capabilities = {
  supports_f64 : bool;
      (** Whether the backend dialect can represent f64 tensor storage. This is explicit rather than
          an exception probe against [typ_of_prec]. *)
  compute_prec : Ops.prec -> Ops.prec;
      (** The resolved compute precision for a storage precision, from the same
          [C_syntax_config.compute_prec] function code generation uses. *)
  accum_prec : Ops.prec -> Ops.prec;
      (** The resolved accumulator precision for a storage precision, from the same
          [C_syntax_config.accum_prec] function code generation uses. *)
  asynchronous_staging_copy : bool;
      (** Whether eligible pipelined staging copies use a dialect-specific asynchronous copy arm. A
          portable synchronous depth-2 pipeline is not this capability. *)
  compiler_contraction_off : unit -> bool;
      (** Whether the backend's kernel compile pins contraction off, from the same
          [C_syntax_config.compiler_contraction_off] code generation reads (gh-ocannl-1457): then a
          [Tile_mma] fallback, and the register tile, keep the serial loop's two roundings. Read per
          call, since the settings behind it are mutable within a process. *)
  mma_arm :
    a_prec:Ops.prec ->
    b_prec:Ops.prec ->
    d_prec:Ops.prec ->
    scope:mma_emission_scope ->
    mma_arm option;
      (** The arm the backend's [mma_syntax] (for {!Mma_per_statement}) or [mma_fragment_syntax]
          (for {!Mma_fragment_scope}) selects for these storage precisions, derived from the same
          combination table those hooks consult; [None] where the table has no arm for them. Only
          the precision- and policy-level choice: extents, strides, address spaces, layouts and the
          device can still make a call decline. *)
  mma_operand_loads :
    a_prec:Ops.prec ->
    b_prec:Ops.prec ->
    d_prec:Ops.prec ->
    scope:mma_emission_scope ->
    ta:bool ->
    tb:bool ->
    a:mma_operand_place ->
    b:mma_operand_place ->
    bool * bool;
      (** Which of the [a] and [b] operands the backend's mma arm for these storage precisions, in
          this emission scope, loads with a warp-cooperative matrix load ([ldmatrix] on CUDA) rather
          than per-lane gathers, given each operand's place and whether it is stored transposed
          (gh-ocannl-1254). The very rule the emission and its rendering census apply (CUDA:
          [Cuda_mma.operand_loads] over [Cuda_mma.arm_ldmatrix_operands]), so a cost model reading
          it reads the decision the kernel makes. Like {!field-mma_arm}, only the arm- and
          operand-level choice: a call the hook declines on extents or the device renders the scalar
          fallback whatever this says. [(false, false)] on a backend without such a load. *)
  mma_accepts :
    d_prec:Ops.prec ->
    a_prec:Ops.prec ->
    b_prec:Ops.prec ->
    ta:bool ->
    tb:bool ->
    m:int ->
    n:int ->
    k:int ->
    fragment_target:(int * mma_operand_place) option ->
    d:int * mma_operand_place ->
    a:int * mma_operand_place ->
    b:int * mma_operand_place ->
    bool;
      (** Whether the backend's mma hook accepts a statement with these storage precisions,
          orientations, extents and, per operand, leading dimension and place — asked of the hook
          itself (a C backend's [C_syntax_config.mma_syntax], which decides acceptance without the
          operand addresses), so it holds every condition the emission checks: layouts, spaces,
          strides, extents, the device's floor (gh-ocannl-1254). With [fragment_target] — the
          backing target of a persistent accumulator, its leading dimension and place — the question
          is the fragment-scope rendering, in the renderer's order: the enclosing
          [mma_fragment_syntax] hook accepting that target and the operands, then the update-only
          statement ([d]'s own leading dimension) against the fragment array. [false] on a backend
          without the hook. *)
  mma_operand_fragments :
    a_prec:Ops.prec ->
    b_prec:Ops.prec ->
    d_prec:Ops.prec ->
    scope:mma_emission_scope ->
    mma_fragments option;
      (** How the backend's mma arm for these storage precisions, in this emission scope, brings its
          operands into registers: its intrinsic tile and whether it reloads each operand fragment
          for every tile of the other's free axis (gh-ocannl-1254). The arm's own description, read
          by the cost model's operand-load count, which has no count where this is [None]: no arm,
          or a backend that does not describe its emission (the default). *)
  mma_kernel_workgroup_bytes :
    workgroup_threads:int -> triples:(Ops.prec * Ops.prec * Ops.prec) list -> int;
      (** Static workgroup-shared bytes a kernel declares beyond the staged tiles for its tile-MMA
          emission scopes, given the launch's workgroup thread count and the scopes' [(d, a, b)]
          storage triples: the backend's [C_syntax_config.mma_kernel_workgroup_bytes], which it
          derives from the same predicate as the kernel-scope declaration
          ([C_syntax_config.mma_kernel_prologue]). A per-KERNEL term, not a per-scope one, scaling
          with the number of hardware simdgroups in the workgroup: non-zero only for Metal's
          converted destination boundary, whose per-simdgroup 64-float staging scratch is declared
          once per kernel however many scopes reuse it (gh-ocannl-1205, gh-ocannl-1255,
          gh-ocannl-2372). [Schedule.check_hardware_limits_classified] adds it once to the staged
          tiles. *)
  workgroup_allocation_alignment : int;
      (** The granule the device's allocator rounds each workgroup-shared array up to, in bytes: the
          backend's [C_syntax_config.workgroup_allocation_alignment]. Metal rounds every
          [threadgroup] array to 4 bytes (measured on an M4 Max: two odd-length [half] tiles whose
          exact bytes total the limit are refused, the driver requesting 4 bytes more,
          gh-ocannl-1226), so [Schedule.workgroup_memory_bytes] rounds each allocation it counts up
          to this before laying out the arrays (gh-ocannl-1330); [1] where array sizes stay exact.
      *)
  workgroup_start_alignment : int;
      (** Upper bound on the start alignment of a workgroup-shared array, in bytes. HIP's LLVM
          AMDGPU compiler can align an array to 16 bytes (gh-ocannl-2465). This can add padding
          between arrays. The size of the last array is charged at {!workgroup_allocation_alignment}
          alone. [1] adds no padding between allocations. *)
  workgroup_reporting_granule : int;
      (** The granule, in bytes, the driver rounds a compiled kernel's reported static
          workgroup-shared total ({!Compiled_kernels.record.static_workgroup_bytes}) up to
          (gh-ocannl-2426): the backend's [C_syntax_config.workgroup_reporting_granule]. Metal's
          [staticThreadgroupMemoryLength] rounds the kernel's 4 B-rounded total up to 16 B, while
          CUDA's [CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] and HIP's
          [HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] report to 1 B. Distinct from
          {!workgroup_allocation_alignment} and {!workgroup_start_alignment}, which the schedule
          gate uses to charge the arrays. *)
  lane_all_reduce_workgroup_bytes : extent:int -> prec:Ops.prec -> int;
      (** Static workgroup-shared bytes one lane all-reduce site declares for its per-simdgroup
          partials (gh-ocannl-1168): a reduction of [extent] lanes into a scope local residing at
          [prec], rendered across more than one simdgroup. The renderer
          ([C_syntax.try_lane_all_reduce]) decides by this same field, so the two cannot drift; 0
          where the site renders within one simdgroup, serially, or on a backend without shuffles,
          barriers or shared declarations. Only the backend-level half: whether a site may stage
          partials at all is [Low_level.lane_all_reduce_sites]' structural predicate, which
          [Schedule.workgroup_memory_bytes] reads beside it. *)
  warp_reduce_workgroup_bytes : extent:int -> prec:Ops.prec -> int;
      (** Static workgroup-shared bytes one warp-shuffle reduction into a cell declares for its
          per-warp partials (gh-ocannl-1452): a [Workgroup_reduce] accumulation of [extent] lanes
          whose shuffles stage at the accumulator residency [prec], rendered across more than one
          warp ([C_syntax.try_warp_reduce]'s [wred_partials_] array, one slot per warp). The
          renderer checks its declaration against this same field, so the two cannot drift; 0 where
          the reduction fits one warp, or where the multi-warp form cannot render (no shuffles,
          barriers or shared declarations, an extent not a power-of-two count of at most warp-size
          whole warps, a narrow residency) — the renderer refuses those loudly, so no kernel
          declares them. Only the backend-level half: which statements are such reductions is
          [Low_level.warp_reduce_cell_sites]' structural predicate, which
          [Schedule.workgroup_memory_bytes] reads beside it. *)
  select_blend : Ops.prec -> [ `Blend_truth | `Blend_over_locals ] option;
      (** Whether and how the backend's [C_syntax_config.select_blend_syntax] blends a value select
          at this compute precision (gh-ocannl-2386), derived from that hook rather than restated
          per backend: [Some `Blend_truth] for a truth-separated blend (cc),
          [Some `Blend_over_locals] for a blend binding arms to locals before the dialect's ternary
          (CUDA, HIP), and [None] where the dialect short-circuits. Read per call, so it reflects
          any {!with_select_blend} override in effect on the calling domain. *)
  legality_facts : legality_facts option;
      (** Stable schedule-legality facts derived from the backend's {!Ir.C_syntax.C_syntax_config}
          (gh-ocannl-1463). [None] on {!no_codegen_capabilities} (missing-toolkit placeholders and
          mocks without a dialect), so callers without a real dialect retain backend-free behaviour.
      *)
}
(** Stable code-generation facts callers need before compiling. Actual rendering decisions stay on
    the compiled routine's censuses. *)

(** Conservative implementation-facing defaults for missing and mock backends. A real C-family
    backend derives this record from its {!Ir.C_syntax.C_syntax_config}. *)
let no_codegen_capabilities =
  {
    supports_f64 = false;
    compute_prec = Fn.id;
    accum_prec = Fn.id;
    asynchronous_staging_copy = false;
    compiler_contraction_off = (fun () -> false);
    mma_arm = (fun ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ -> None);
    mma_operand_loads =
      (fun ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ ~ta:_ ~tb:_ ~a:_ ~b:_ -> (false, false));
    mma_accepts =
      (fun ~d_prec:_
        ~a_prec:_
        ~b_prec:_
        ~ta:_
        ~tb:_
        ~m:_
        ~n:_
        ~k:_
        ~fragment_target:_
        ~d:_
        ~a:_
        ~b:_
      -> false);
    mma_operand_fragments = (fun ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ -> None);
    mma_kernel_workgroup_bytes = (fun ~workgroup_threads:_ ~triples:_ -> 0);
    workgroup_allocation_alignment = 1;
    workgroup_start_alignment = 1;
    workgroup_reporting_granule = 1;
    lane_all_reduce_workgroup_bytes = (fun ~extent:_ ~prec:_ -> 0);
    warp_reduce_workgroup_bytes = (fun ~extent:_ ~prec:_ -> 0);
    select_blend = (fun _ -> None);
    legality_facts = None;
  }

(** A stable, exhaustive rendering of a capability record under the CURRENT numerics policy: its
    flags, each precision-resolution function tabulated over every precision ({!Ops.all_precs}), and
    its mma arm table over every storage triple and emission scope (gh-ocannl-1153). It is what a
    numerics mode resolves to on this backend (gh-ocannl-1117) — the mode itself is fingerprinted by
    [Schedule_cache.numerics_tag], but what [Bf16_auto] means on HIP changed in gh-ocannl-1051 (and
    on Metal in gh-ocannl-2029), and what [Fp16_auto] means on CUDA and HIP in gh-ocannl-2195, with
    the mode unchanged, and a winner tuned under the old resolution would have replayed. Tabulating
    the function codegen calls, rather than naming the predicate behind it, makes the cache identity
    move exactly when the resolution does, on every backend, with nothing to add by hand. The record
    pattern names every field, so a field added to {!codegen_capabilities} is a compile error here
    until it is rendered (warning 9).

    [mma_operand_loads], [mma_accepts] and [mma_operand_fragments] are not rendered either
    (gh-ocannl-1254): which operands load through [ldmatrix], and how often, is a fixed function of
    the arm, which the [mma] row below already renders, and of each operand's transposition, space
    and layout, which are the schedule's own content and so already in its canonical digest.
    Rendering them would add no discrimination, only re-tunes.

    The fields deliberately not rendered are [mma_kernel_workgroup_bytes],
    [workgroup_allocation_alignment], [workgroup_start_alignment], [workgroup_reporting_granule],
    [lane_all_reduce_workgroup_bytes] and [warp_reduce_workgroup_bytes]: they decide whether a
    schedule FITS or how the driver reports its allocation, never what a kernel computes, and they
    are functions of the storage triples, the numerics policy and the backend, which the key already
    carries ([Schedule_cache.numerics_tag] and the backend identity), so rendering them would add no
    discrimination. An emitter change that grows the scratch is caught without it: a replayed winner
    passes the same [Schedule.check_hardware_limits_classified] gate as a fresh candidate, so one
    that no longer fits is refused there as a typed cause, which autotune answers by re-searching
    (gh-ocannl-572: over-keying is a defect too). *)
let codegen_capabilities_fingerprint
    {
      supports_f64;
      compute_prec;
      accum_prec;
      asynchronous_staging_copy;
      (* Keyed by each backend's own [codegen_tag] (its [mma-fallback-unfused] component,
         gh-ocannl-1457), only in the pinned regime, so default keys stay as they were. *)
      compiler_contraction_off = _;
      mma_arm;
      mma_operand_loads = _;
      mma_accepts = _;
      mma_operand_fragments = _;
      mma_kernel_workgroup_bytes = _;
      workgroup_allocation_alignment = _;
      workgroup_start_alignment = _;
      workgroup_reporting_granule = _;
      lane_all_reduce_workgroup_bytes = _;
      warp_reduce_workgroup_bytes = _;
      (* Fixed per backend (already in the schedule cache key), and {!with_select_blend} is
         deliberately outside the schedule cache's identity (gh-ocannl-2326, gh-ocannl-2386). *)
      select_blend = _;
      (* Derived from dialect-fixed hardware/staging hooks (already in the backend identity of the
         schedule cache key) plus [accum_prec] (already tabulated above). *)
      legality_facts = _;
    } =
  let p = Ops.prec_string in
  let resolution f =
    String.concat ~sep:"," (List.map Ops.all_precs ~f:(fun prec -> p prec ^ ">" ^ p (f prec)))
  in
  (* gh-ocannl-1153: the arm table, over every storage triple and scope, listing only the triples
     that have an arm. A policy-chosen arm [accum_prec] does not describe (CUDA's tf32 gate) moves
     the identity through this row — and so does a code change to which arm a mode selects, what it
     accumulates at, or the floor it checks, with the mode unchanged. *)
  let arms =
    List.concat_map all_of_mma_emission_scope ~f:(fun scope ->
        List.concat_map Ops.all_precs ~f:(fun a_prec ->
            List.concat_map Ops.all_precs ~f:(fun b_prec ->
                List.filter_map Ops.all_precs ~f:(fun d_prec ->
                    Option.map (mma_arm ~a_prec ~b_prec ~d_prec ~scope)
                      ~f:(fun { arm_name; arm_accumulator; arm_floor } ->
                        String.concat ~sep:" "
                          [
                            Sexp.to_string (sexp_of_mma_emission_scope scope);
                            p a_prec ^ "*" ^ p b_prec ^ ">" ^ p d_prec;
                            arm_name;
                            "acc=" ^ p arm_accumulator;
                            (match arm_floor with
                            | None -> "no-floor"
                            | Some floor -> "floor=" ^ Int.to_string floor);
                          ])))))
  in
  (* Only a backend with arms carries the row, so the keys of cc and multidev_cc (and of any backend
     without tensor units) are the ones they had before it existed. *)
  let mma_row = if List.is_empty arms then [] else [ "mma:" ^ String.concat ~sep:"," arms ] in
  String.concat ~sep:";"
    ([
       (if supports_f64 then "f64" else "no-f64");
       "compute:" ^ resolution compute_prec;
       "accum:" ^ resolution accum_prec;
       (if asynchronous_staging_copy then "async-staging" else "no-async-staging");
     ]
    @ mma_row)

let no_hardware_limits =
  {
    max_bound_pools = None;
    max_threads_per_workgroup = None;
    max_workgroup_memory_bytes = None;
    workgroup_residency = [];
    max_thread_private_bytes = None;
    max_workgroup_dims = None;
    max_grid_yz = None;
    mma = None;
    simd_vector = Vector_file.none;
    peak_flops = None;
    peak_memory_bandwidth = None;
    cache_capacity_bytes = None;
    max_resident_threads = None;
    cache_bandwidth = None;
    issue_rate = None;
    dram_bandwidth = None;
    mma_rate = None;
    device_gather_rate = None;
    multiprocessors = None;
    fill_threads = None;
    fill_chains = None;
    transaction_rate = None;
    device_wavefronts = [];
    workgroup_bytes_per_multiprocessor = None;
    staged_copy_rate = None;
    staged_idle_rate = None;
    shared_load_rate = None;
    fill_lane_width = None;
    barrier_rate = None;
    mma_peak_f16 = None;
    mma_peak_bf16 = None;
    mma_peak_tf32 = None;
    mma_peak_fp8 = None;
    mma_uses_scalar_peak = false;
    native_fp16_arithmetic = false;
    simdgroup_width = None;
    lane_scalar_recompute_cheap = false;
    lane_all_reduce_simdgroups = 1;
    online_softmax_auto_block = 0;
    worker_pool_tag = None;
    codegen_tag = None;
  }

(** {2 Backend capability facts (gh-ocannl-1723)}

    What the scheduler, the autotuner, the schedule cache and codegen ask about a backend, stated by
    the backend rather than read off its name. Static: answering touches no driver, unlike
    {!hardware_limits} (per device, queried from the driver) and {!codegen_capabilities} (per
    configuration). Every backend binds one of the record literals below as its
    {!Backend_device_common.backend_facts} -- the installed implementation and the missing-toolkit
    placeholder ([Lowered_backend_missing]) alike, which is why the literals live here, in the layer
    both link: a test on a cc box models Metal or CUDA scheduling through the placeholder's facts.
    No literal is a [{ x with ... }] update, so a new fact is a compile error until every backend
    states it. *)

(** Where a routine's [Grid] loops execute. Exactly one of the two by construction: a caller phrased
    [if binds_hardware_grid ... else ...] cannot take the CPU branch for a backend that is neither
    (gh-ocannl-706). *)
type grid_execution =
  | Hardware_grid
      (** [Grid] loops bind the device's hardware indices (workgroups and threads): the GPU default
          presets and sketch family, zero segments as their own kernels, and code binding no
          hardware dimension running the whole routine on one thread (gh-ocannl-532). *)
  | Host_pool
      (** [Grid] loops render as fork-join dispatches over the host CPU worker pool: the CPU default
          preset, zero segments as [memset], the register-tiled matmul rendering. *)
[@@deriving equal, sexp_of]

(** The queued timing objective's policy ([Autotune]'s queued batches, and the cache key's [timing]
    component). *)
type queued_timing =
  | Queued_legacy
      (** Batches capped at the historical depth 200; the key spells the objective bare ([queued]).
      *)
  | Queued_deep
      (** Batches capped at depth 2048, so a sub-microsecond device kernel still amortizes the host
          round trip; the policy is versioned, and the key spells its generation ([queued-v<N>],
          [Schedule_cache.queued_objective_version]). *)
[@@deriving equal, sexp_of]

type select_blend_policy = No_blend | Blend_load_free | Blend_serial_loop | Blend_speculable
[@@deriving equal, sexp_of]

type backend_facts = {
  grid_execution : grid_execution;
  workgroup_shared_placement : bool;
      (** A node can be placed in hardware workgroup-shared memory (the shared epilogue placement of
          [Schedule]'s [Fuse_epilogue]): the premise of [Schedule.may_keep_off_device]. CPU backends
          keep this [false] (their serial barrier-fission lowering of [workgroup_shared] is for
          emulation/parity, not production shared placement). *)
  seeds_untuned_default : bool;
      (** The untuned compile seeds contraction sketches ([Autotune.seeded_default],
          gh-ocannl-1183). Also scopes the seeded plan's numerics gate in
          [Schedule_cache.codegen_tag] (gh-ocannl-1405) and gates ordered row-owned embedding
          scatter packets in [Schedule.scatter_packets_enabled] (gh-ocannl-2443, gh-ocannl-2494). *)
  sinks_untuned_reductions : bool;
      (** The untuned compile can interchange plain-cell reductions before GPU mapping
          ([Autotune.reduction_sink], gh-ocannl-1348 and gh-ocannl-2507). *)
  splits_untuned_reductions : bool;
      (** The untuned compile splits long, narrow reductions before fissioning
          ([Autotune.seeded_split_sites], gh-ocannl-1325, gh-ocannl-1412, gh-ocannl-2506). *)
  queued_timing : queued_timing;
  retries_contended_window : bool;
      (** A queued timing window refused as contended is retried once: the device scheduler's
          transient bursts (Metal). *)
  host_load_attributable : bool;
      (** A dispersed timing window is attributed through the host-load signal rather than refused
          outright (gh-ocannl-1558): the device's co-tenants are host processes, which host CPU
          accounting sees. *)
  node_ident_prefix : string;
      (** The dialect's tensor-node identifier prefix ([C_syntax_config.node_ident_prefix],
          gh-ocannl-1338): ["t_"] where the vendor headers declare global names outside the reserved
          namespace. *)
  source_extension : string;
      (** The extension, dot included, of the routine source a backend writes as its [build_files/]
          artifact: what each backend's artifact writer appends, and what
          [test/config/config_reads.ml]'s [code_extension] -- linked by tests that link no backend
          -- is held equal to by [test/operations/marker_backend_vocabulary]. *)
  select_blend_policy : select_blend_policy;
      (** Which speculable value selects the renderer may blend at supported precisions. cc
          speculates loaded arms too (gh-ocannl-1622). HIP speculates only load-free arms
          (gh-ocannl-2427). CUDA emits short-circuiting selects by default. Metal blends speculable
          selects inside single-threaded serial-loop kernels and keeps parallel kernels
          short-circuiting (gh-ocannl-2400). *)
  renders_lane_bounds_check : bool;
      (** The dialect renders [debug_check_lane_bounds]'s run-time bound check of a packed-uniform
          lane extract's lane operand (gh-ocannl-1867): cc's [OCANNL_CHECKED_LANE], which aborts
          past the block. A GPU kernel has no abort to raise, so the GPU dialects render none, and a
          compile on them under the key says so, once per process, on stderr
          ([Backends.warn_unchecked_lane_bounds], gh-ocannl-1990). *)
  disables_barrier_loop_unroll : bool;
      (** Whether the dialect prefixes multi-iteration guarded barrier-carrying serial loops
          ({!Low_level.contains_barrier} and {!Low_level.contains_if}) with a no-unroll pragma
          ({!C_syntax.C_syntax_config.barrier_loop_nounroll_pragma}, gh-ocannl-2535). On HIP/RDNA3,
          hiprtc otherwise unrolls short outer reduction loops across guarded staging copies and
          [__syncthreads()], exploding live ranges and spilling VGPRs, whereas branchless barrier
          loops fold offsets under unroll with lower VGPR pressure and stay unannotated. [true] on
          HIP; [false] on CUDA, Metal and CPU backends. *)
}
[@@deriving equal, sexp_of]

(* A load-free blend adds no arm loads, and a serial-loop-only blend leaves parallel GPU kernels
   short-circuiting, so the wider-arm charge suffices for both. Only an eager blend of loaded arms
   across all kernels needs their union (gh-ocannl-1775). *)
let charges_select_arm_union facts =
  equal_select_blend_policy facts.select_blend_policy Blend_speculable

(** Whether a single-threaded serial-loop kernel blends speculable loaded-arm value selects under
    [facts]. *)
let blends_serial_loop_selects facts =
  match facts.select_blend_policy with
  | Blend_speculable | Blend_serial_loop -> true
  | No_blend | Blend_load_free -> false

(* The select-blend override (and optional source capture) in effect on this domain: the facts
   record it targets, the select policy it states for them, and any source accumulator. *)
let select_blend_override :
    (backend_facts * select_blend_policy * string list ref option) option Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () -> None)

(** gh-ocannl-2326, a measurement and test seam: within [f], on the calling domain, the backend
    whose facts are physically [facts] (one of the records below) lowers and renders value selects
    under [Blend_speculable] when [blend] is true and [No_blend] otherwise. The fan-in guard
    ([Backends.lower_assignments], through {!effective_facts}) and the renderers that have a blend
    (cc, CUDA, HIP, Metal) read the same policy. Not part of the schedule cache's identity, nor of a
    lowering's: a timing run under it compiles with the cache bypassed, and compiles under different
    overrides lower separately. *)
let with_select_blend ~facts ~blend f =
  let saved = Stdlib.Domain.DLS.get select_blend_override in
  let policy = if blend then Blend_speculable else No_blend in
  Stdlib.Domain.DLS.set select_blend_override (Some (facts, policy, None));
  Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set select_blend_override saved)

(** Record [source] emitted by the backend whose facts are physically [facts], if a matching
    {!with_select_rendering_policy} capture is active on the calling domain. *)
let record_select_source ~facts source =
  match Stdlib.Domain.DLS.get select_blend_override with
  | Some (target, _, Some sources) when phys_equal target facts -> sources := source :: !sources
  | _ -> ()

(** Run [f] with [facts]'s select policy set to [policy] and return all sources recorded via
    {!record_select_source} for [facts], in emission order (gh-ocannl-2400). *)
let with_select_rendering_policy ~facts ~policy f =
  let saved = Stdlib.Domain.DLS.get select_blend_override in
  let sources = ref [] in
  Stdlib.Domain.DLS.set select_blend_override (Some (facts, policy, Some sources));
  let result =
    Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set select_blend_override saved)
  in
  (result, List.rev !sources)

(** Shorthand for {!with_select_rendering_policy} with [Blend_speculable] when [blend] is true and
    [No_blend] otherwise. *)
let with_select_rendering ~facts ~blend f =
  with_select_rendering_policy ~facts ~policy:(if blend then Blend_speculable else No_blend) f

(** [facts] under the {!with_select_blend} in effect for them, if any. *)
let effective_facts facts =
  match Stdlib.Domain.DLS.get select_blend_override with
  | Some (target, select_blend_policy, _) when phys_equal target facts ->
      { facts with select_blend_policy }
  | _ -> facts

let binds_hardware_grid facts = equal_grid_execution facts.grid_execution Hardware_grid
let renders_on_host_pool facts = equal_grid_execution facts.grid_execution Host_pool

(** The relations between facts no backend may break, as the violations found ([[]] when
    consistent): workgroup-shared placement, untuned sketch seeding and reduction sinking, the deep
    queued policy and the contended-window retry (device-dispatch timing) all presuppose a hardware
    grid, and a dialect prefixes its node identifiers exactly when its vendor headers are a GPU
    toolchain's. *)
let facts_inconsistencies facts =
  let grid = binds_hardware_grid facts in
  List.filter_map
    [
      ( facts.workgroup_shared_placement && not grid,
        "workgroup_shared_placement without a hardware grid" );
      (facts.seeds_untuned_default && not grid, "seeds_untuned_default without a hardware grid");
      ( facts.sinks_untuned_reductions && not grid,
        "sinks_untuned_reductions without a hardware grid" );
      ( facts.splits_untuned_reductions && not grid,
        "splits_untuned_reductions without a hardware grid" );
      ( equal_queued_timing facts.queued_timing Queued_deep && not grid,
        "Queued_deep without a hardware grid" );
      ( facts.retries_contended_window && not grid,
        "retries_contended_window without a hardware grid" );
      ( Bool.( <> ) (not (String.is_empty facts.node_ident_prefix)) grid,
        "node_ident_prefix non-empty exactly when not on a hardware grid" );
      ( facts.disables_barrier_loop_unroll && not grid,
        "disables_barrier_loop_unroll without a hardware grid" );
    ]
    ~f:(fun (violated, what) -> Option.some_if violated what)

(** The C backends, [cc] and [multidev_cc] alike: both render on the host worker pool. *)
let cc_facts =
  {
    grid_execution = Host_pool;
    workgroup_shared_placement = false;
    seeds_untuned_default = false;
    sinks_untuned_reductions = false;
    splits_untuned_reductions = false;
    queued_timing = Queued_legacy;
    retries_contended_window = false;
    host_load_attributable = true;
    node_ident_prefix = "";
    source_extension = ".c";
    select_blend_policy = Blend_speculable;
    renders_lane_bounds_check = true;
    disables_barrier_loop_unroll = false;
  }

let cuda_facts =
  {
    grid_execution = Hardware_grid;
    workgroup_shared_placement = true;
    seeds_untuned_default = true;
    sinks_untuned_reductions = true;
    splits_untuned_reductions = true;
    queued_timing = Queued_deep;
    retries_contended_window = false;
    host_load_attributable = false;
    node_ident_prefix = "t_";
    source_extension = ".cu";
    select_blend_policy = No_blend;
    renders_lane_bounds_check = false;
    disables_barrier_loop_unroll = false;
  }

let hip_facts =
  {
    grid_execution = Hardware_grid;
    workgroup_shared_placement = true;
    seeds_untuned_default = true;
    sinks_untuned_reductions = true;
    splits_untuned_reductions = true;
    queued_timing = Queued_deep;
    retries_contended_window = false;
    host_load_attributable = false;
    node_ident_prefix = "t_";
    source_extension = ".hip";
    select_blend_policy = Blend_load_free;
    renders_lane_bounds_check = false;
    disables_barrier_loop_unroll = true;
  }

let metal_facts =
  {
    grid_execution = Hardware_grid;
    workgroup_shared_placement = true;
    seeds_untuned_default = false;
    sinks_untuned_reductions = true;
    splits_untuned_reductions = true;
    queued_timing = Queued_legacy;
    retries_contended_window = true;
    host_load_attributable = false;
    node_ident_prefix = "t_";
    source_extension = ".metal";
    select_blend_policy = Blend_serial_loop;
    renders_lane_bounds_check = false;
    disables_barrier_loop_unroll = false;
  }

(** {2 Cache identity of the device description (gh-ocannl-1253)}

    The schedule cache hashes the device description into its key ([Schedule_cache.codegen_tag]), so
    that two devices of one backend that construct, render or time candidates differently never
    share a winner. Not every field is such a fact: the ranking score's capacity and residency steer
    only the untimed choosers, and a stored winner is a measured schedule whose compilation and
    speed they do not change — keying on them would only force re-searches (gh-ocannl-572:
    over-keying is a defect too). So every field has a class, the way configuration keys have
    [Utils.config_key_classification]:

    - [Key]: consulted by schedule construction, codegen or timing; it enters the cache key.
    - [Untimed]: read only by the untimed choosers ([Autotune.model_default], the seeding gate,
      {!Ir.Cost_model.ranking_seconds_of}); never by anything [Autotune.tune] reaches, and never by
      a codegen-stage module. It enters neither the key nor the trajectory identity.
    - [Reporting]: advisory reporting-only constants (per-format MMA peaks and the scalar-ALU rule
      for the benchmark report's [kernel %peak] column, gh-ocannl-1092). Never read by schedule
      construction, codegen, timing, [Autotune.tune], [Autotune.model_default], or
      [Autotune.seeded_default]. Enters neither the key nor any ranking score.

    The classification IS {!limits_key}: it destructures the whole record with no [; _], so a new
    field is a compile error (warning 9) until it is classified — projected into {!Limits_key.t} or
    discarded as [Untimed] / [Reporting]. [test/operations/limits_field_classes] holds the rest:
    toggling an [Untimed] or [Reporting] field leaves the key unchanged and toggling a [Key] field
    changes it, the projection renders byte-identically to the full record with its non-[Key] fields
    absent (so no stored key moved when they were added), and no [Untimed] or [Reporting] field is
    read outside its readers. *)

module Limits_key = struct
  type t = {
    max_bound_pools : int option;
    max_threads_per_workgroup : int option;
    max_workgroup_memory_bytes : int option;
    workgroup_residency : mp_residency_limits list; [@sexp.list]
    max_thread_private_bytes : int option; [@sexp.option]
    max_workgroup_dims : (int * int * int) option;
    max_grid_yz : int option;
    mma : mma_capability option;
    simd_vector : Vector_file.t;
    peak_flops : float option;
    peak_memory_bandwidth : float option;
    native_fp16_arithmetic : bool;
    simdgroup_width : int option;
    lane_scalar_recompute_cheap : bool;
    lane_all_reduce_simdgroups : int;
    online_softmax_auto_block : int;
    worker_pool_tag : string option;
    codegen_tag : string option;
  }
  [@@deriving sexp_of]
  (** The [Key]-class projection of {!hardware_limits}: the same fields, in the same order, with the
      same sexp attributes, so its sexp is the full record's with the [Untimed] fields (all
      [[@sexp.option]]) absent. *)
end

(** The projection the schedule cache keys on, and the classification itself: every [Key] field is
    copied, every [Untimed] field is bound to [_]. *)
let limits_key
    ({
       max_bound_pools;
       max_threads_per_workgroup;
       max_workgroup_memory_bytes;
       workgroup_residency;
       max_thread_private_bytes;
       max_workgroup_dims;
       max_grid_yz;
       mma;
       simd_vector;
       peak_flops;
       peak_memory_bandwidth;
       cache_capacity_bytes = _;
       max_resident_threads = _;
       cache_bandwidth = _;
       issue_rate = _;
       dram_bandwidth = _;
       mma_rate = _;
       device_gather_rate = _;
       multiprocessors = _;
       fill_threads = _;
       fill_chains = _;
       transaction_rate = _;
       device_wavefronts = _;
       workgroup_bytes_per_multiprocessor = _;
       staged_copy_rate = _;
       staged_idle_rate = _;
       shared_load_rate = _;
       fill_lane_width = _;
       barrier_rate = _;
       mma_peak_f16 = _;
       mma_peak_bf16 = _;
       mma_peak_tf32 = _;
       mma_peak_fp8 = _;
       mma_uses_scalar_peak = _;
       native_fp16_arithmetic;
       simdgroup_width;
       lane_scalar_recompute_cheap;
       lane_all_reduce_simdgroups;
       online_softmax_auto_block;
       worker_pool_tag;
       codegen_tag;
     } :
      hardware_limits) : Limits_key.t =
  {
    Limits_key.max_bound_pools;
    max_threads_per_workgroup;
    max_workgroup_memory_bytes;
    workgroup_residency;
    max_thread_private_bytes;
    max_workgroup_dims;
    max_grid_yz;
    mma;
    simd_vector;
    peak_flops;
    peak_memory_bandwidth;
    native_fp16_arithmetic;
    simdgroup_width;
    lane_scalar_recompute_cheap;
    lane_all_reduce_simdgroups;
    online_softmax_auto_block;
    worker_pool_tag;
    codegen_tag;
  }

type untimed_limits = {
  cache_capacity : int option;
  resident_threads : int option;
  cache_rate : float option;
  scalar_rate : float option;  (** {!hardware_limits.issue_rate}. *)
  dram_rate : float option;  (** {!hardware_limits.dram_bandwidth}. *)
  matrix_rate : float option;  (** {!hardware_limits.mma_rate}. *)
  gather_rate : float option;  (** {!hardware_limits.device_gather_rate}. *)
  core_count : int option;  (** {!hardware_limits.multiprocessors}. *)
  saturation_threads : int option;  (** {!hardware_limits.fill_threads}. *)
  chain_cap : int option;  (** {!hardware_limits.fill_chains}. *)
  sector_rate : float option;  (** {!hardware_limits.transaction_rate}. *)
  wavefronts : int option list;  (** {!hardware_limits.device_wavefronts}. *)
  workgroup_capacity : int option;  (** {!hardware_limits.workgroup_bytes_per_multiprocessor}. *)
  copy_rate : float option;  (** {!hardware_limits.staged_copy_rate}. *)
  idle_rate : float option;  (** {!hardware_limits.staged_idle_rate}. *)
  shared_rate : float option;  (** {!hardware_limits.shared_load_rate}. *)
  lane_width : int option;  (** {!hardware_limits.fill_lane_width}. *)
  sync_rate : float option;  (** {!hardware_limits.barrier_rate}. *)
}
(** The [Untimed] fields' readings, the one accessor their readers go through
    ([test/operations/limits_field_classes] refuses a direct read elsewhere). *)

let untimed_limits (l : hardware_limits) : untimed_limits =
  {
    cache_capacity = l.cache_capacity_bytes;
    resident_threads = l.max_resident_threads;
    cache_rate = l.cache_bandwidth;
    scalar_rate = l.issue_rate;
    dram_rate = l.dram_bandwidth;
    matrix_rate = l.mma_rate;
    gather_rate = l.device_gather_rate;
    core_count = l.multiprocessors;
    saturation_threads = l.fill_threads;
    chain_cap = l.fill_chains;
    sector_rate = l.transaction_rate;
    wavefronts = l.device_wavefronts;
    workgroup_capacity = l.workgroup_bytes_per_multiprocessor;
    copy_rate = l.staged_copy_rate;
    idle_rate = l.staged_idle_rate;
    shared_rate = l.shared_load_rate;
    lane_width = l.fill_lane_width;
    sync_rate = l.barrier_rate;
  }

type reporting_limits = {
  rep_mma_peak_f16 : mma_peak option;  (** {!hardware_limits.mma_peak_f16}. *)
  rep_mma_peak_bf16 : mma_peak option;  (** {!hardware_limits.mma_peak_bf16}. *)
  rep_mma_peak_tf32 : mma_peak option;  (** {!hardware_limits.mma_peak_tf32}. *)
  rep_mma_peak_fp8 : mma_peak option;  (** {!hardware_limits.mma_peak_fp8}. *)
  rep_mma_uses_scalar_peak : bool;  (** {!hardware_limits.mma_uses_scalar_peak}. *)
}
(** The [Reporting] fields' readings, the one accessor their readers go through
    ([test/operations/limits_field_classes] refuses a direct read elsewhere and proves neither
    [Autotune.tune] nor [Autotune.model_default] / [Autotune.seeded_default] reaches it). *)

let reporting_limits (l : hardware_limits) : reporting_limits =
  {
    rep_mma_peak_f16 = l.mma_peak_f16;
    rep_mma_peak_bf16 = l.mma_peak_bf16;
    rep_mma_peak_tf32 = l.mma_peak_tf32;
    rep_mma_peak_fp8 = l.mma_peak_fp8;
    rep_mma_uses_scalar_peak = l.mma_uses_scalar_peak;
  }

(** A base for [{ minimal_mma_capability with ... }] literals, so adding a field to
    {!mma_capability} touches one record instead of every mock and CPU descriptor: a 32-wide
    simdgroup with the 16×16×16 canonical tile, and no format tiles, wide-accumulator scopes, staged
    layouts or pipelining depths advertised. *)
let minimal_mma_capability =
  {
    mma_simd_width = 32;
    mma_tile = (16, 16, 16);
    mma_format_tiles = [];
    mma_f16_wide_acc_scopes = [];
    mma_f16_auto_wide = false;
    mma_f16_narrow_floored = false;
    mma_bf16_wide_acc_scopes = [];
    mma_staged_layouts = [];
    mma_pipeline_depths = [];
  }

type device_dump = {
  group : string;  (** The group atom naming the dump, e.g. ["cuda_devices"]. *)
  devices : (string * Sexp.t) list list;
      (** One [(key, value)] assoc per device, in ordinal order. *)
}
[@@deriving sexp_of]
(** A parsed {!Backend_device_common.static_properties} dump: see {!parse_static_properties}. *)

(** Reads a {!Backend_device_common.static_properties} dump per its contract (gh-ocannl-710), or
    answers [None] when the sexp is not a device dump at all.

    The contract, which every backend that enumerates devices honors and this function is the single
    reader of:

    - The dump is [(<group> <entry> ...)]: an atom naming the group, then the entries. [<group>]
      ends in ["_devices"] -- and is [<backend name>_devices] -- exactly when the dump enumerates
      devices, so a dump that describes something else (an unlinked backend's
      [(<backend>_missing (error ...))], see [Lowered_backend_missing]) is distinguishable without
      guessing.
    - Every entry of a [_devices] dump is a device, and is [Sexp.message]-shaped: the atom [device]
      followed by [(key value)] pairs, ONE nesting level -- no list-of-pairs wrapper around the
      pairs. There is one entry per device, in ordinal order.
    - Every device carries at least [device_name] and [device_ordinal], and all the devices of one
      dump carry the same keys, so an entry indexes uniformly and two machines' dumps diff line by
      line.
    - The device COUNT is not a child of its own: it is the number of entries. Neither is any other
      backend-level fact -- a child that is not a device is what made a generic reader reproduce the
      backend's [num_devices] as a second, fictitious device (gh-ocannl-710).

    A dump violating the shape answers [None] rather than a partial reading: a reader that invents
    structure is worse than one that says it does not recognize the shape. Uniform keys and the
    ordinal sequence are contract too, but are not enforced here -- they are what
    [test/operations/static_properties_contract.ml] checks against each backend's real dump. *)
let parse_static_properties (props : Sexp.t) : device_dump option =
  let entry = function
    | Sexp.List (Sexp.Atom "device" :: (_ :: _ as fields)) ->
        List.map fields ~f:(function
          | Sexp.List [ Sexp.Atom key; value ] -> Some (key, value)
          | _ -> None)
        |> Option.all
    | _ -> None
  in
  match props with
  | Sexp.List (Sexp.Atom group :: entries) when String.is_suffix group ~suffix:"_devices" ->
      Option.map (Option.all (List.map entries ~f:entry)) ~f:(fun devices -> { group; devices })
  | _ -> None

let simd_lane_ladder = Register_tile.simd_lane_ladder

(** The lane count an explicit-SIMD rendering should use for a loop of [extent] iterations over
    [elt_bytes]-wide elements on a [vector_bytes]-wide register file: the width of
    {!simd_lane_ladder} that minimizes loop trips, [None] where even the narrowest exceeds the
    extent. (The register-tiled micro-kernel searches the ladder itself: its remainder is a narrower
    register tile with less operand reuse, and {!Register_tile.default} prices that.)

    A single width would make a wider machine emit {e less} vector code than a narrower one — the
    renderings decline outright below one full vector, so widening the auto [cc_vector_bytes] from
    32 to 64 on an AVX-512 target (gh-ocannl-621 follow-up) would drop every f32 loop of extent
    8..15 to the serial fallback, and an accumulating loop loses reassociation with it, which is the
    whole point of the [Vectorized] retype. Nor is "the widest that fits" enough: at extent 40 a
    16-lane vector covers 32 columns and leaves 8 to scalar code, where 8 lanes divide the extent
    evenly — a wider register file made to run slower. Hence a ladder and a choice, not a number.

    The floor is [min vector_bytes 32] — never narrower than the width the machine used before any
    widening. Degrading past it would newly vectorize loops that used to render serially, and a
    vector accumulation reassociates, so that is a numerics change rather than a scheduling one and
    does not belong in a width default.

    Shared by the renderer ({!C_syntax}) and autotune's seeding pre-filter ([Sketch_families]) so
    the two agree on which extents are vectorizable: a stricter seeding rule would withhold
    candidates the renderer would in fact tile. *)
let simd_lanes_for ~vector_bytes ~elt_bytes ~extent =
  simd_lane_ladder ~vector_bytes ~elt_bytes
  |> List.filter ~f:(fun lanes -> extent >= lanes)
  (* Loop trips: [extent / lanes] vector steps plus [extent mod lanes] scalar remainder iterations.
     Both issue one instruction per body operation, so the sum is comparable across widths with no
     fitted constant -- and it is what makes the choice extent-shaped rather than width-shaped: it
     takes the full width on a long loop (517 at 16 lanes is 32 + 5 trips against 8 lanes' 64 + 5),
     and steps down where the wider vector would leave a remainder the narrower one divides away (40
     is 2 + 8 against 5 + 0). *)
  |> List.min_elt ~compare:(fun a b ->
      let trips lanes = (extent / lanes) + (extent % lanes) in
      match compare_int (trips a) (trips b) with
      | 0 -> compare_int b a (* equal trips: the wider vector *)
      | c -> c)

let simd_reduce_chains ~lanes ~extent =
  if 4 * lanes <= extent then 4 else if 2 * lanes <= extent then 2 else 1

(** The lane count for an ACCUMULATING [Vectorized] loop, which {!simd_lanes_for} would get wrong at
    short extents: that rendering ends in a horizontal fold whose length is the lane count itself,
    so a wider vector buys fewer updates and pays a longer dependent tail. At an f32 extent of 64,
    16 lanes save four vector updates over 8 and add eight operations to the fold — the wider width
    losing on a loop the elementwise metric would hand it. The cost mirrors the emission term for
    term, so the two cannot drift: chains and step as {!C_syntax} computes them, the serial
    leftover, and the epilogue's vector combines and scalar fold. *)
let simd_reduce_lanes_for ~vector_bytes ~elt_bytes ~extent =
  let cost lanes =
    let chains = simd_reduce_chains ~lanes ~extent in
    let step = chains * lanes in
    let steps = extent / step in
    (* One vector update per chain per step (the first step is the chains' initialization), the
       leftover iterations serially, then the epilogue: [chains - 1] whole-vector combines and the
       [lanes - 1] scalar operations of the horizontal fold. *)
    (steps * chains) + (extent - (steps * step)) + (chains - 1) + (lanes - 1)
  in
  simd_lane_ladder ~vector_bytes ~elt_bytes
  |> List.filter ~f:(fun lanes -> extent >= lanes)
  |> List.min_elt ~compare:(fun a b ->
      match compare_int (cost a) (cost b) with
      | 0 -> compare_int b a (* equal cost: the wider vector *)
      | c -> c)

(** The backend slab allocator, replacing the per-tnode [Alloc_buffer] interface. The shared
    allocator seam (see {!Context.Backends}) mints deterministic per-device [pool_id]s and calls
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
    reads, and that is not [context_owned], lives in a constant pool that outlives the context that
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
      the probe and any padding. Returns [Some probe] when preparation submitted work and decoded a
      phase probe, or [None] when no phase probe is active on this runner. *)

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
      After [gh-ocannl-333] the host buffer is supplied by the caller (e.g. {!Context.set_values});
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
      [gh-ocannl-333] the destination buffer is supplied by the caller (e.g. {!Context.to_host}); it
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
      (** Hand-built code compiled as written (gh-ocannl-562): exempt from the covering-zero elision
          every other compile's kernel list goes through. *)
}
[@@deriving sexp_of]
(** A lowering: the stage between a program and its compiled code. {!Backend.compile_lowered}
    consumes it -- codegen settles placements and alias planning writes into its lineage state,
    while the persistent [traced_store] is shared in O(1) -- so a caller compiling one lowering more
    than once hands each compile a private lineage fork ({!Low_level.hermetic_copy} /
    {!Low_level.copy_optimize_ctx}). *)

type lowered_transform =
  Low_level.optimized -> (Low_level.optimized list, Schedule_outcome.cause) Result.t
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
      types, barriers and shared placements (docs/design/axis-types-for-loops.md). It returns the
      routine's KERNEL SEGMENTS: a whole-routine transform returns a singleton
      ([fun o -> Ok [ f o ]]), while a transform that splits the routine into several kernels
      (fission, {!Ir.Schedule.fission_scheduled}) returns one element per segment. The segments
      compile as one fissioned routine and run back-to-back on the routine's stream with a
      device-side event chained at each boundary, exactly as {!Ir.Schedule.maybe_default_schedules}'
      segments do. It must return a non-empty list. Its [Error] is the compile's, returned before
      anything is rendered; the only [Error] there is, so a call without a transform has none.
      Without one the default schedule annotator runs — also on hand-built code, which passes
      [~lowered_transform:(fun o -> Ok [ o ])] to stay exactly as written.

      The lowering's code drives codegen, I/O classification, liveness planning and context-node
      settlement alike, so a hand-built {!Ir.Low_level.optimized} is executable rather than only
      analyzable (gh-ocannl-562). A lowering marked {!Ir.Backend_intf.lowering.lw_as_written} keeps
      its zeros: it is exempt from the GPU backends' post-transform zero elision
      ([gpu_elide_covered_zeros], {!Ir.Low_level.elide_covered_zeros}), which every other compile's
      kernel list goes through. *)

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
    Low_level.optimized list ->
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
  (** gh-ocannl-1554: [link_floor context ~probe lowered] is {!type-link_floor} for the lowering a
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
