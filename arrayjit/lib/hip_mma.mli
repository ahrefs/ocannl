(** HIP's rocWMMA tables as pure functions of storage precisions and the numerics policy: the
    bf16-residency predicate, the one combination table both [Hip_backend] mma hooks consult, the
    arm table it publishes ({!Device_description.codegen_capabilities.mma_arm}), and the capability
    descriptor ({!Device_description.mma_capability}) autotune seeds from.

    They live here, outside the [hipjit]-gated [Hip_backend], so they are tested wherever OCANNL
    builds, with no toolkit and no device ([test/operations/mma_format_arm_tables], gh-ocannl-1246).
    The backend still gates the descriptor at the device level (gfx11/gfx12 wave32 with discoverable
    rocWMMA headers), which is why no arm names a floor. *)

val fp16_auto_wide : bool
(** Whether [Numerics.Fp16_auto] resolves wide on this backend: [true] since gh-ocannl-2195 — the
    f16-accumulate tensor unit (gfx1151 narrows per ordered pair, gh-ocannl-2151) and the
    storage-width serial loop (per step) narrow at different points, so only the wide resolution is
    schedule-uniform. The value of the descriptor's [mma_f16_auto_wide]. *)

val fp16_narrow_floored : bool
(** Whether [Numerics.Fp16_prefer_narrow] (the [performance] and [approximate] profiles' request)
    resolves as this backend's auto (wide) rather than as [Fp16_narrow]: [true] (gh-ocannl-2233) —
    gfx11's f16-accumulate WMMA misses whole-output checksums by 7-82% and is slower than the wide
    arm. An explicit [Fp16_narrow] still selects it. The value of the descriptor's
    [mma_f16_narrow_floored]. *)

val fp16_accum_wide : unit -> bool
(** [Numerics.fp16_accum_wide ~auto_wide:fp16_auto_wide ~narrow_floored:fp16_narrow_floored ()]:
    whether f16 reduction accumulators reside in f32 here under the current policy — the predicate
    behind [accum_prec] and the arm table. *)

val bf16_accum_wide : unit -> bool
(** Whether bf16 reduction accumulators reside in f32 on this backend: under [Numerics.Bf16_wide],
    and since gh-ocannl-1051 under [Bf16_auto] too -- only [Bf16_narrow] keeps gfx11's
    bf16-accumulate WMMA and storage-width serial accumulators. The one predicate behind the
    backend's [accum_prec] and {!mma_accumulator}, so emission and residency cannot disagree. *)

val tile : int
(** rocWMMA's square fragment extent: every arm's intrinsic tile is [tile x tile x tile]. *)

val mma_accumulator :
  a_prec:Ops.prec -> b_prec:Ops.prec -> d_prec:Ops.prec -> (Ops.prec * int * int) option
(** Per storage triple, under the current numerics policy: the precision the accumulator fragment
    resides at, and the wmma leading-dimension multiples for a/b and for d; [None]: no rocWMMA form,
    the scalar fallback renders. The accumulator and the destination storage coincide on every arm
    but the wide-f16 and wide-bf16 ones, where the [d] boundary converts. *)

val mma_arm :
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  Device_description.mma_arm option
(** {!mma_accumulator} projected to an arm, the same in both emission scopes (gh-ocannl-1153): the
    backend's [C_syntax.C_syntax_config.mma_arm]. *)

val capability : Device_description.mma_capability
(** The tile-MMA descriptor of a device set that qualifies for rocWMMA. Its [mma_format_tiles] lists
    the STORAGE triples {!mma_accumulator} has an arm for; [test/operations/mma_format_arm_tables]
    checks the correspondence both ways under every numerics policy. *)

(** {1 Acceptance and operand loads (gh-ocannl-1456)} *)

val accepts :
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  m:int ->
  n:int ->
  k:int ->
  d:
    [ `Resident of [ `Plain | `Swizzled_b128 ]
    | `Addressed of int * Device_description.mma_operand_place ] ->
  a:int * Device_description.mma_operand_place ->
  b:int * Device_description.mma_operand_place ->
  bool
(** Whether a rocWMMA rendering takes a statement, short of the device gate ([Hip_backend]'s
    [mma_supported]): the triple has an arm ({!mma_accumulator}), every layout is plain, {!tile}
    divides the extents, the leading dimensions meet the arm's multiples, and every operand the
    rendering addresses lives in device or shared memory. [d] is [`Resident] for an update-only
    statement against the fragment array a scope declared (its accumulator is not addressed), and
    [`Addressed (ldd, place)] for a self-contained statement's destination or a fragment scope's
    backing target. The one predicate all three of the backend's rocWMMA sites decide by. *)

val frag_typ : string -> string -> string option -> string
(** [frag_typ kind elt layout]: the [rocwmma::fragment] type of role [kind] ([matrix_a], [matrix_b],
    [accumulator]) over {!tile}-cubed blocks of [elt], with [layout] for an operand. *)

val k_loop_lines :
  ab_typ:string ->
  acc:string ->
  ta:bool ->
  tb:bool ->
  lda:int ->
  ldb:int ->
  m:int ->
  n:int ->
  k:int ->
  string list
(** The reduction loop of an accepted [m x n x k] [Tile_mma] statement, as both of the backend's
    hooks render it: [load_matrix_sync]s of the [a] and [b] fragments of element type [ab_typ] from
    [__mma_ap] / [__mma_bp] ([col_major] for transposed storage, [ta] / [tb]) and [mma_sync] into
    the [mt x nt] accumulator array [acc]. *)

type element_types = {
  et_ab : string;  (** The [a] and [b] fragments' element type. *)
  et_acc : string;  (** The accumulator fragment's. *)
  et_d : string;  (** The destination's storage type. *)
}
(** rocWMMA's names for the element types of a storage triple's arm. *)

val element_types : a_prec:Ops.prec -> b_prec:Ops.prec -> d_prec:Ops.prec -> element_types option
(** Those of {!mma_accumulator}'s arm; [None] with no arm. *)

val statement_lines :
  element_types ->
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
(** An accepted [m x n x k] [Tile_mma] statement as the backend's [mma_syntax] renders it: its
    block-comment title and the lines after the pointer declarations, {!k_loop_lines} against
    [resident] (the accumulator-fragment array of the enclosing {!fragment_scope_lines}: an
    update-only call) or, at [None], against an array the statement declares, loads from [__mma_dp]
    (leading dimension [ldd]) and stores back. *)

type fragment_scope = { title : string; lines_before : string list; lines_after : string list }

val fragment_scope_lines :
  element_types -> fragment:string -> ldd:int -> m:int -> n:int -> fragment_scope
(** The scope holding an [m x n] accumulator across a serial reduction (gh-ocannl-480), as the
    backend's [mma_fragment_syntax] renders it: the block-comment title, the lines between the
    [__mma_dp] declaration and the reduction body (the array [fragment], loaded from [__mma_dp]) and
    those after it (stored back). Blocks move whole, or element by element where the accumulator's
    type is not the destination's. *)

val operand_fragments :
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  Device_description.mma_fragments option
(** How {!k_loop_lines} brings the operands of a triple with an arm into registers: the {!tile}
    cube, each fragment once per reduction step, whole. The backend's
    [C_syntax_config.mma_operand_fragments]; [test/operations/mma_format_arm_tables] counts the
    loads {!k_loop_lines} renders against it. *)

val operand_loads :
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  ta:bool ->
  tb:bool ->
  a:Device_description.mma_operand_place ->
  b:Device_description.mma_operand_place ->
  Device_description.mma_operand_load * Device_description.mma_operand_load
(** [(Fragment_load, Fragment_load)]: no [ldmatrix] analogue — {!accepts} declines a swizzled
    operand, and every load {!k_loop_lines} emits is a whole-fragment [load_matrix_sync]. The answer
    describes accepted calls, and is the same for precisions with no arm. The backend's
    [C_syntax_config.mma_operand_loads]. *)

val mma_peak_f16 : Device_description.mma_peak
(** Advisory dense RDNA3 WMMA peak for FP16 operands (gh-ocannl-1092), reporting-only. *)

val mma_peak_bf16 : Device_description.mma_peak
(** Advisory dense RDNA3 WMMA peak for BF16 operands (gh-ocannl-1092), reporting-only. *)
