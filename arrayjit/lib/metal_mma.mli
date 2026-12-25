(** Metal's [simdgroup_matrix] tables and text as pure functions of storage precisions and the
    numerics policy: the one combination resolver both mma hooks consult, the arm table
    [Metal_backend] publishes ({!Device_description.codegen_capabilities.mma_arm}), the capability
    descriptor ({!Device_description.mma_capability}) autotune seeds from, and the MSL the hooks
    render.

    They live here, outside the [metal]-gated [Metal_backend], so they are tested wherever OCANNL
    builds, with no device ([test/operations/mma_format_arm_tables], gh-ocannl-1246). The backend
    still gates the descriptor at the device level (Apple7 and later), which is why no arm names a
    floor. *)

val fp16_auto_wide : bool
(** Whether [Numerics.Fp16_auto] resolves wide on this backend: [false] (gh-ocannl-2195) — the
    storage-width half tile and serial loop are both per-step half FMAs (gh-ocannl-2151), so the
    narrow auto is schedule-uniform here. The value of the descriptor's [mma_f16_auto_wide]. *)

val fp16_narrow_floored : bool
(** Whether [Numerics.Fp16_prefer_narrow] (the profiles' request) resolves as this backend's auto
    rather than as [Fp16_narrow]: [false] (gh-ocannl-2233). The value of the descriptor's
    [mma_f16_narrow_floored]. *)

val fp16_accum_wide : unit -> bool
(** [Numerics.fp16_accum_wide ~auto_wide:fp16_auto_wide ~narrow_floored:fp16_narrow_floored ()]: the
    predicate behind [accum_prec] and {!mma_accumulator}. *)

val bf16_accum_wide : unit -> bool
(** Whether bf16 reduction accumulators reside in f32 on this backend: under [Numerics.Bf16_wide],
    and since gh-ocannl-2029 under [Bf16_auto] too -- only [Bf16_narrow] keeps the
    [simdgroup_bfloat8x8] accumulator (whose intrinsic narrows once per 8-deep k block, unlike the
    per-step serial loop) and storage-width serial accumulators. The one predicate behind the
    backend's [accum_prec] and {!mma_accumulator}, so emission and residency cannot disagree. *)

val mma_accumulator : d_prec:Ops.prec -> a_prec:Ops.prec -> b_prec:Ops.prec -> Ops.prec option
(** The precision a storage triple's accumulator fragment resides at, under the current numerics
    policy; [None]: no [simdgroup_matrix] form, the scalar fallback renders. Every fragment type
    follows from this precision, and the destination boundary converts exactly where it differs from
    the destination's storage precision. *)

val mma_arm :
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  Device_description.mma_arm option
(** {!mma_accumulator} projected to an arm, the same in both emission scopes (gh-ocannl-1153): the
    backend's [C_syntax.C_syntax_config.mma_arm]. *)

val capability : Device_description.mma_capability
(** The tile-MMA descriptor of an Apple7+ device. Its [mma_format_tiles] lists the STORAGE triples
    {!mma_accumulator} has an arm for; [test/operations/mma_format_arm_tables] checks the
    correspondence both ways under every numerics policy. *)

(** {1 Operand loads (gh-ocannl-1456)} *)

val tile : int
(** [simdgroup_matrix]'s square extent: every arm's intrinsic tile is [tile x tile x tile]. *)

val k_loop_lines :
  a_frag:string ->
  b_frag:string ->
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
    hooks render it: [simdgroup_load]s of the [a] and [b] tiles from [__mma_ap] / [__mma_bp] (with
    [transpose_matrix] for transposed storage, [ta] / [tb]) and [simdgroup_multiply_accumulate] into
    the [mt x nt] accumulator array [acc]. [a_frag] / [b_frag] are the operand fragment types. *)

val operand_fragments :
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  scope:Device_description.mma_emission_scope ->
  Device_description.mma_fragments option
(** How {!k_loop_lines} brings the operands of a triple with an arm ({!mma_accumulator}) into
    registers: the {!tile} cube, each fragment once per reduction step, whole. The backend's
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
(** [(Fragment_load, Fragment_load)]: Metal has no [ldmatrix] analogue — the hooks decline a
    swizzled operand, and every load {!k_loop_lines} emits is a whole-fragment [simdgroup_load]. The
    answer describes accepted calls, and is the same for precisions with no arm. The backend's
    [C_syntax_config.mma_operand_loads]. *)

(** {1 The hooks' text}

    [Metal_backend.C_syntax_config]'s members of the same names, given what only the backend knows:
    [typ_of_prec], its type spelling, and [mma_available], whether the devices have
    [simdgroup_matrix]. The latter is a function because answering it opens the devices: it is asked
    only once the precisions, extents, layouts and the [a] and [b] spaces are accepted; the
    destination's space is judged after it. *)

val mma_kernel_prologue :
  typ_of_prec:(Ops.prec -> string) ->
  workgroup_threads:int ->
  triples:(Ops.prec * Ops.prec * Ops.prec) list ->
  string list
(** The [threadgroup] scratch the converted destination boundary stages through (gh-ocannl-2372),
    where some [(d, a, b)] triple converts. *)

val mma_kernel_workgroup_bytes :
  workgroup_threads:int -> triples:(Ops.prec * Ops.prec * Ops.prec) list -> int
(** The bytes {!mma_kernel_prologue} declares. *)

val mma_syntax :
  typ_of_prec:(Ops.prec -> string) ->
  mma_available:(unit -> bool) ->
  d_prec:Ops.prec ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  ta:bool ->
  tb:bool ->
  m:int ->
  n:int ->
  k:int ->
  d:C_syntax_intf.mma_operand ->
  a:C_syntax_intf.mma_source ->
  b:C_syntax_intf.mma_source ->
  C_syntax_intf.mma_emission option
(** One [Tile_mma] statement: self-contained, or update-only into a resident [`Fragment]. *)

val mma_fragment_syntax :
  typ_of_prec:(Ops.prec -> string) ->
  mma_available:(unit -> bool) ->
  d_prec:Ops.prec ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  m:int ->
  n:int ->
  k:int ->
  fragment:string ->
  target:C_syntax_intf.mma_operand ->
  a:C_syntax_intf.mma_source ->
  b:C_syntax_intf.mma_source ->
  body:(unit -> PPrint.document) ->
  PPrint.document option
(** The fragment array resident across the reduction [body] renders (gh-ocannl-480). *)
