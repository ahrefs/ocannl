(** CUDA's tensor-core tables as pure functions of storage precisions, the numerics policy and the
    compute capability: the one arm variant the backend's [mma_syntax] and [mma_fragment_syntax]
    hooks dispatch on, its arch floors, markers and tiles, the capability descriptor
    ({!Device_description.mma_capability}) autotune seeds from, and the nvrtc arch-target policy
    that reads the floors back out of rendered source.

    They live here, outside the [cudajit]-gated [Cuda_backend], so they are tested wherever OCANNL
    builds, with no toolkit and no device ([test/operations/cuda_mma_cutoffs], gh-ocannl-1214;
    [test/operations/cuda_mma_arms] and [arrayjit/test/test_cuda_arch_flags], gh-ocannl-1232).

    {b One resolution} (gh-ocannl-1232). Every CUDA mma cutoff is written once, in {!arm_floor}.
    {!resolve_arm} is the single table from a storage triple, the policy and the emission scope to
    an arm; the hooks match on its result (so they have no dispatch order to restate), {!mma_arm}
    projects it into {!Device_description.codegen_capabilities}, {!val-capability} names each
    descriptor entry by the arm it seeds, and {!gpu_arch_options} maps each arm's rendering marker
    to that arm's floor. Compute capabilities are [major * 10 + minor] throughout. *)

(** {1 The arm variant} *)

type m16n8k16_kind =
  | M16n8k16_bf16  (** Uniform bf16 (gh-ocannl-545): the combination wmma cannot express. *)
  | M16n8k16_f16
      (** Uniform f16 under the wide resolution ({!fp16_accum_wide}: [Fp16_wide], and since
          gh-ocannl-2195 [Fp16_auto]), per statement (gh-ocannl-680). *)
[@@deriving equal, sexp_of, enumerate]

(** The inline-PTX arms. All accumulate in the architected m16n8 f32 per-lane register layout, which
    is what lets their persistent-fragment scope hold registers across an outer reduction
    (gh-ocannl-1063). *)
type inline_ptx =
  | Fp8_m16n8k32  (** [mma.sync.aligned.m16n8k32] over e5m2 x e5m2 -> f32. *)
  | M16n8k16 of m16n8k16_kind
      (** [mma.sync.aligned.m16n8k16] with 16-bit operands; one body over both element types, the
          PTX fragment layouts being shared by .f16 and .bf16. *)
  | M16n8k8_f16
      (** [mma.sync.aligned.m16n8k8] over f16 x f16 -> f32 (gh-ocannl-2284): Turing's (sm_75)
          per-statement arm for uniform f16 under the wide resolution, where the device is below
          m16n8k16's floor. Its fragments are m16n8k16's first [k] half, so it renders through the
          same body at half the depth, with the same converted f16 [d] boundary; it gathers plain
          operands only, declining swizzled ones. *)
[@@deriving equal, sexp_of, enumerate]

(** The [nvcuda::wmma] C++-API arms (tensorize-mma T3). *)
type wmma_kind =
  | Wmma_f16_f32
  | Wmma_f16_f16
      (** Gated off under the wide resolution ({!fp16_accum_wide}): [Fp16_narrow] only. *)
  | Wmma_f16_wide
      (** f16 x f16 -> f32 fragments over an f16 destination converted at the [d] boundary
          (gh-ocannl-925): only a fragment scope renders it. *)
  | Wmma_bf16
  | Wmma_tf32  (** Uniform f32 read as tf32, only when [Numerics.t.tf32_matmuls] opts in. *)
[@@deriving equal, sexp_of, enumerate]

(** Every tensor-core rendering the CUDA hooks can emit. [all_of_arm] enumerates them, so a table
    over arms (the arch-target markers, the floors' minimum) covers a new arm automatically. *)
type arm = Inline_ptx of inline_ptx | Wmma of wmma_kind [@@deriving equal, sexp_of, enumerate]

val fp16_auto_wide : bool
(** Whether [Numerics.Fp16_auto] resolves wide on this backend: [true] since gh-ocannl-2195 — the
    f16-accumulate tensor unit (sm_120 narrows per 16-deep block, gh-ocannl-2151) and the
    storage-width serial loop (per step) narrow at different points, so only the wide resolution is
    schedule-uniform. The value of the descriptor's [mma_f16_auto_wide]. *)

val fp16_narrow_floored : bool
(** Whether [Numerics.Fp16_prefer_narrow] (the profiles' request) resolves as this backend's auto
    rather than as [Fp16_narrow]: [false] (gh-ocannl-2233) — sm_120's narrow tile is merely inexact.
    The value of the descriptor's [mma_f16_narrow_floored]. *)

val fp16_accum_wide : unit -> bool
(** [Numerics.fp16_accum_wide ~auto_wide:fp16_auto_wide ~narrow_floored:fp16_narrow_floored ()]:
    whether f16 reduction accumulators reside in f32 here under the current policy — the predicate
    behind [accum_prec] and the arm table. *)

val resolve_arm :
  cc:int ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  arm option
(** The arm the hooks render a storage triple with in an emission scope on a device of compute
    capability [cc], under the current numerics policy; [None]: no tensor-core form, the scalar
    fallback renders. Only the precision- and policy-level choice: the hooks still decline on
    extents, strides, address spaces, layouts and {!arm_floor}, and a decline is final -- no hook
    falls through to another arm. An update-only statement against a fragment array is resolved at
    [Mma_fragment_scope], the scope that declared the array. The one scope-dependent triple is
    uniform f16 under [Numerics.Fp16_wide] (and the wide-resolving [Fp16_auto]): inline-PTX m16n8k16
    per statement where [cc] meets its floor, [M16n8k8_f16] below it (gh-ocannl-2284), and
    [Wmma_f16_wide] in a fragment scope; a per-statement arm never has a converted destination. [cc]
    only picks among arms, as a function of their floors: a triple has an arm at every capability or
    at none. Inside a {!with_resolution_ceiling} extent [cc] is capped at the ceiling. *)

val with_resolution_ceiling : cc:int -> (unit -> 'a) -> 'a
(** [with_resolution_ceiling ~cc f] runs [f] with {!resolve_arm} resolving as a device of compute
    capability at most [cc] would (the innermost of nested extents being the lowest), and restores
    the previous resolution afterwards. A test seam (gh-ocannl-2284): it renders the arm an older
    device gets on the attached newer one -- [test/operations/cuda_mma_k8_parity] runs the m16n8k8
    arm on sm_120 against m16n8k16 and the scalar fallback. It moves only the resolution: the hooks'
    acceptance floors, the descriptor ({!val-capability}) and the nvrtc target keep the attached
    device's capability, so whatever arm it selects is still declined on a device below that arm's
    own floor. It cannot reach production dispatch: no configuration key enters an extent and no
    library module calls it, and outside every extent the resolution is the device's own.
    Process-wide, not domain-local. *)

val arm_floor : arm -> int
(** The arm's arch floor, the minimum compute capability whose PTX contains its instructions: the
    only place CUDA's mma cutoffs are written. *)

val arm_marker : arm -> string
(** The marker the arm's rendering comment carries in parentheses (e.g. [wmma-tf32], [mma-bf16]),
    published as [Device_description.mma_arm.arm_name]; {!gpu_arch_options} reads it back. *)

val arm_tile : arm -> int * int * int
(** The intrinsic tile [(m, n, k)]: 16x8x32 for fp8, 16x8x16 for m16n8k16, 16x8x8 for m16n8k8,
    16x16x8 for tf32 and 16x16x16 for the other wmma arms. *)

val arm_ldmatrix_operands : arm -> ta:bool -> tb:bool -> a:bool -> b:bool -> bool * bool
(** Which operands the arm loads with the warp-cooperative [ldmatrix], given whether each is
    eligible at all (shared memory in the swizzled 16-byte-unit layout) and stored transposed. fp8
    registers are contiguous only in A's row-major and B's transposed orientations; the m16n8k16
    arms use [ldmatrix] in both; m16n8k8 and wmma never. Shared by emission and its census, and the
    per-arm place an operand-load description for the cost model hangs (gh-ocannl-1254). *)

val ldmatrix_eligible : Device_description.mma_operand_place -> bool
(** Whether an operand can be loaded with [ldmatrix] at all (gh-ocannl-481 item 3): the swizzled
    16-byte-unit layout in shared memory, the only combination whose per-lane row addresses
    [ldmatrix] can both reach and de-conflict. The emission's eligibility test. *)

val operand_loads :
  cc:int ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  ta:bool ->
  tb:bool ->
  a:Device_description.mma_operand_place ->
  b:Device_description.mma_operand_place ->
  Device_description.mma_operand_load * Device_description.mma_operand_load
(** How an accepted call loads each operand: whole fragments under a wmma arm; under an inline-PTX
    arm, [ldmatrix] where {!arm_ldmatrix_operands} of the scope's arm ({!resolve_arm}) over each
    operand's {!ldmatrix_eligible} says so, else per-lane gathers. The backend's
    [C_syntax_config.mma_operand_loads], so the rendering census and
    {!Device_description.codegen_capabilities.mma_operand_loads} — what the cost model's load
    tie-break reads (gh-ocannl-1254) — both answer with the emission's own rule. A triple with no
    arm answers {!Device_description.gathered_operands}. *)

val operand_fragments :
  cc:int ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  Device_description.mma_fragments option
(** The scope's arm ({!resolve_arm}) as its emission loads operands: {!arm_tile} — the arm's own
    tile, not the descriptor's (uniform f16 under [Fp16_wide] emits m16n8k16, or below its floor
    m16n8k8, per statement under an advertised 16x16x16) — and whether it reloads each operand's
    fragment for every tile of the other operand's free axis (the inline-PTX bodies load both
    fragments inside their [m x n x k] tile loops; wmma loads each fragment once per reduction step
    and reuses it); [None] with no arm. The backend's [C_syntax_config.mma_operand_fragments],
    published as {!Device_description.codegen_capabilities.mma_operand_fragments} for the cost
    model's operand-load count (gh-ocannl-1254). *)

(** {1 Per-arm rendering data} *)

type wmma_info = {
  wc_ab_typ : string;
      (** The [matrix_a]/[matrix_b] fragment element type: a C++ type for the 16-bit combinations,
          the tag type [nvcuda::wmma::precision::tf32] for tf32 (whose storage stays [float]). *)
  wc_acc_prec : Ops.prec;  (** The accumulator fragment's precision. *)
  wc_ab_ld_mult : int;  (** wmma stride constraint: a/b leading-dim multiple, in elements. *)
  wc_d_ld_mult : int;  (** wmma stride constraint: d leading-dim multiple, in elements. *)
  wc_cvt_tf32 : bool;
      (** Convert loaded a/b fragment elements with [__float_to_tf32] (the intrinsic requires
          already-converted inputs). *)
  wc_d_cvt : (string * string) option;
      (** The [(widen, narrow)] conversions of a destination whose storage type is not the
          accumulator fragment's ([Wmma_f16_wide]): [d] then crosses the fragment boundary element
          by element. *)
}

val wmma_info : wmma_kind -> wmma_info
(** A wmma arm's fragment types and stride constraints; its tile is {!arm_tile}. *)

val wmma_accepts :
  wmma_kind ->
  cc:int ->
  m:int ->
  n:int ->
  k:int ->
  d:
    [ `Resident of [ `Plain | `Swizzled_b128 ]
    | `Addressed of int * Device_description.mma_operand_place ] ->
  a:int * Device_description.mma_operand_place ->
  b:int * Device_description.mma_operand_place ->
  bool
(** Whether a wmma arm renders a statement on a device of compute capability [cc]: every layout
    plain, {!arm_tile} dividing the extents, the leading dimensions meeting {!type-wmma_info}'s
    stride multiples, every addressed operand in device or shared memory, and [cc] at the arm's
    {!arm_floor}. [d] is [`Resident] for an update-only statement against the fragment array a scope
    declared (its accumulator is not addressed), and [`Addressed (ldd, place)] for a self-contained
    statement's destination or a fragment scope's backing target. The one predicate both of
    [Cuda_backend]'s wmma sites decide by (gh-ocannl-1456); a self-contained statement additionally
    never has a converted destination ([wc_d_cvt]). *)

val wmma_frag_typ : wmma_kind -> string -> string -> string option -> string
(** [wmma_frag_typ kind role elt layout]: the [nvcuda::wmma::fragment] type of [role] ([matrix_a],
    [matrix_b], [accumulator]) over the arm's {!arm_tile} blocks of [elt], with [layout] for an
    operand. *)

val wmma_k_loop_lines :
  wmma_kind ->
  acc:string ->
  ta:bool ->
  tb:bool ->
  lda:int ->
  ldb:int ->
  m:int ->
  n:int ->
  k:int ->
  string list
(** The reduction loop of an accepted [m x n x k] wmma statement, as both of [Cuda_backend]'s hooks
    render it: [load_matrix_sync]s of the [a] and [b] fragments from [__mma_ap] / [__mma_bp]
    ([col_major] for transposed storage, [ta] / [tb]; tf32 then converts each element) and
    [mma_sync] into the [mt x nt] accumulator array [acc]. {!operand_fragments} describes its loads,
    which [test/operations/mma_format_arm_tables] counts. *)

val wmma_statement_lines :
  wmma_kind ->
  typ_of_prec:(Ops.prec -> string) ->
  resident:string option ->
  ta:bool ->
  tb:bool ->
  lda:int ->
  ldb:int ->
  ldd:int ->
  m:int ->
  n:int ->
  k:int ->
  string * string list
(** An accepted [m x n x k] wmma statement as [Cuda_backend]'s [mma_syntax] renders it: its
    block-comment title and the lines after the pointer declarations, {!wmma_k_loop_lines} against
    [resident] (the accumulator-fragment array of the enclosing {!fragment_scope_lines}: an
    update-only call) or, at [None], against an array the statement declares, loads from [__mma_dp]
    (leading dimension [ldd]) and stores back. *)

val inline_ptx_d_storage : inline_ptx -> string * (string * string) option
(** An inline-PTX arm's destination element type and its [(widen, narrow)] boundary conversions
    ([None] for fp8's f32 destination, moved directly). *)

val inline_ptx_accepts :
  inline_ptx ->
  cc:int ->
  m:int ->
  n:int ->
  k:int ->
  a:Device_description.mma_operand_place ->
  b:Device_description.mma_operand_place ->
  bool
(** Whether an inline-PTX arm renders a statement's operands on a device of compute capability [cc]:
    {!arm_tile} dividing the extents, every operand plain or {!ldmatrix_eligible} (the latter not
    for [M16n8k8_f16], which reads no swizzled operand), in device or shared memory, and [cc] at the
    arm's {!arm_floor}. The one operand predicate both of [Cuda_backend]'s inline-PTX sites decide
    by (gh-ocannl-1511); the destination's conditions stay with them. *)

val inline_ptx_statement_lines :
  inline_ptx ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  resident:string option ->
  ta:bool ->
  tb:bool ->
  lda:int ->
  ldb:int ->
  ldd:int ->
  a_swz:bool ->
  b_swz:bool ->
  m:int ->
  n:int ->
  k:int ->
  string * string list
(** An accepted [m x n x k] inline-PTX statement as [Cuda_backend]'s [mma_syntax] renders it
    (gh-ocannl-1511): its block-comment title and the lines after the [__mma_dp] / [__mma_ap] /
    [__mma_bp] pointer declarations -- the [__mi x __ni x __ki] loops, each step gathering (or
    [ldmatrix]-loading) an [a] and a [b] fragment and issuing one [mma.sync]. [resident] names the
    register fragment array an update-only call accumulates into ([None]: a self-contained statement
    that loads and stores [d] at its storage type, {!inline_ptx_d_storage}). [a_swz] / [b_swz]: the
    operand is {!ldmatrix_eligible}; the arm's {!arm_ldmatrix_operands} decides which of them load
    through [ldmatrix], and the others gather per lane through the swizzled address map.
    {!operand_fragments} and {!operand_loads} describe its loads, which
    [test/operations/mma_format_arm_tables] counts. *)

val inline_ptx_d_boundary_lines :
  inline_ptx -> dir:[ `Load | `Store ] -> frag:string -> ldd:int -> mt:int -> nt:int -> string list
(** The [d] boundary of an inline-PTX register fragment scope (gh-ocannl-1063): [frag] is
    [float frag[mt][nt][4]], one m16n8 f32 accumulator tile per [(__mi, __ni)], filled from
    ([`Load]) or written back to ([`Store]) the storage at [__mma_dp] (leading dimension [ldd]),
    converted per {!inline_ptx_d_storage}. *)

type fragment_scope = { title : string; lines_before : string list; lines_after : string list }

val fragment_scope_lines :
  arm ->
  typ_of_prec:(Ops.prec -> string) ->
  fragment:string ->
  ldd:int ->
  m:int ->
  n:int ->
  fragment_scope
(** The scope holding an [m x n] accumulator across a serial reduction (gh-ocannl-480), as
    [Cuda_backend]'s [mma_fragment_syntax] renders it: the block-comment title, the lines between
    the [__mma_dp] declaration and the reduction body (the array [fragment], loaded from [__mma_dp])
    and those after it (stored back). A wmma arm holds an array of its accumulator fragments, moved
    whole or, with a converted destination ([wc_d_cvt]), element by element; an inline-PTX one its
    registers ({!inline_ptx_d_boundary_lines}). *)

(** {1 Capability} *)

val mma_arm :
  cc:int ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  Device_description.mma_arm option
(** {!resolve_arm} projected to its marker, accumulator and floor (gh-ocannl-1153): the backend's
    [C_syntax.C_syntax_config.mma_arm], at the attached devices' minimum compute capability. *)

val async_copy_floor : int
(** The [cp.async] staging arm's arch floor (gh-ocannl-487 phase 2): the backend renders it, and
    {!val-capability} proposes software-pipelined depths, exactly at and above it. *)

val capability : cc:int -> Device_description.mma_capability option
(** The tile-MMA descriptor of a device of compute capability [cc]; [None] below every arm's floor.
    Each entry is named by the arm it seeds and takes that arm's floor and tile. *)

type mma_peaks = {
  f16 : Device_description.mma_peak option;
  bf16 : Device_description.mma_peak option;
  tf32 : Device_description.mma_peak option;
  fp8 : Device_description.mma_peak option;
}
(** Per-format advisory dense tensor-core peaks (gh-ocannl-1092), reporting-only. *)

val mma_peaks : cc:int -> mma_peaks
(** Per-format advisory dense tensor-core peaks for a CUDA device of compute capability [cc],
    anchored to [Cuda_backend]'s mid-range GeForce RTX class baseline ([1.5e13] fp32 FLOP/s) for
    Ampere/Ada/Blackwell ([sm_80+] for f16/bf16/tf32, [sm_89+] for fp8) and gated on each format's
    {!arm_floor}. Pre-Ampere architectures (Volta/Turing) return [None] rather than carrying an
    inapplicable GeForce ratio. *)

(** {1 nvrtc architecture targets} *)

type ptx_target =
  | Floor  (** The shipping target described below. *)
  | Native
      (** The device's own arch, [compute_<cc>] for every source, marked or not (gh-ocannl-1674).
          Not a shipping target: it exists so that a test can compile the same kernels at both
          targets and compare what they compute. A miscompile or a data race that only nvrtc's code
          for one target exposes then shows as a difference, with no reference of its own needed
          (lukstafi/ocannl-staging#1430's lane-0 transfer was wrong at compute_80 to compute_90 and
          right at compute_120). [cuda_ptx_target=native] selects it for a whole process, so a suite
          reruns at it against the same goldens (gh-ocannl-1705). *)
[@@deriving equal, sexp_of]

val gpu_arch_options : ?target:ptx_target -> device_cc:int -> string -> string list
(** The [--gpu-architecture] options one nvrtc compile of the given CUDA source gets, given the
    minimum compute capability across the attached devices: a pure function of the source's arch
    markers. A FLOOR target (forward-JIT-compiled on every later GPU) is the max of the triggered
    floors -- each arm's [(<arm_marker>)] at its {!arm_floor}, [nvcuda::wmma] at the lowest wmma
    floor, [cp.async.] at {!async_copy_floor}, half/bf16 arithmetic at theirs -- raised to
    compute_75 where every device can load that (CUDA 13 dropped offline compilation below it). The
    [(mma-mxfp8)] marker instead selects a [compute_<cc>a] FAMILY target, only on a device of that
    family (gh-ocannl-481 item 3, D4). A source with no marker gets no option: nvrtc's own default
    arch. [~target:Native] (default [Floor]) gives every source the device's [compute_<cc>] instead,
    the family marker its [compute_<cc>a]. *)

type ptx_compile = {
  device_cc : int;  (** The minimum compute capability across the attached devices. *)
  target : string option;
      (** The PTX's own [.target] directive ([sm_80], [sm_120a], ...): what nvrtc compiled for, read
          from the emitted program; [None] if it has none. *)
}
[@@deriving sexp_of]
(** One nvrtc program a backend compiled. *)

val with_ptx_target : ptx_target -> (unit -> 'a) -> 'a * ptx_compile list
(** [with_ptx_target target f] runs [f] with every CUDA compile in its extent targeting [target]
    ({!current_ptx_target}), restoring the previous target afterwards, and returns [f]'s result with
    the programs the backend compiled in the extent, oldest first: empty on a backend that compiles
    no PTX, so a test gates its target claims on a compile having been recorded, never on a backend
    name. Process-wide, not domain-local: for a test comparing the two targets in one process. The
    CUDA kernel code cache keys on the complete option list, so a kernel compiled at one target is
    never reused at the other (a cache hit compiles nothing, so records nothing). *)

val current_ptx_target : unit -> ptx_target
(** The innermost {!with_ptx_target}'s target; outside every extent, the [cuda_ptx_target] setting:
    [floor] (the default) or [native] (gh-ocannl-1705), which reruns every compile of a process -- a
    whole suite -- at the native target. Raises [Invalid_argument] on any other value. *)

val ptx_target_directive : string -> string option
(** The arch of a PTX module's [.target] directive, without its [, debug] suffix. *)

val record_ptx_compile : device_cc:int -> (unit -> string) -> unit
(** Called by the CUDA backend for every program, with its PTX text as nvrtc produced it. Kept only
    inside a {!with_ptx_target} extent; outside every extent the text is not asked for, since a
    whole routine's PTX is large and every compile comes through here. *)
