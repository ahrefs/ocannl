(** Tile-MMA operand loads (gh-ocannl-1254), and the tile-MMA work a backend accepts.

    Not a priced term and not part of any score (only its device-gather part is,
    {!device_operand_gathers}): a count the untimed choosers break {e exact} ranking ties with
    ([Autotune.model_default]'s family search, through {!Schedule_space.search}'s [tie_break]).
    Twins that differ only in a staged tile's physical layout — the plain and [Swizzle_b128] staged
    fp8 twins of gh-ocannl-1190 — touch the same cells with the same operations, so
    {!Cost_model.analyze} and the ranking score tie them; what differs is how a lane brings each
    operand tile into registers, which the backend's load rule decides
    ({!Device_description.codegen_capabilities.mma_operand_loads}, the rule its emission applies).

    Each [Tile_mma] operand is classified, in the statement's emission scope, from its place —
    workgroup-shared, per-thread ([Local]) or device, and its [optimized.swizzled] layout — by that
    rule. The count, per execution of the statement (the enclosing loop extents over its lane
    extent), is per lane: an [ldmatrix] operand costs one instruction per [lane_bytes] it delivers
    to each lane — 16 for [a], CUDA's emitted [.x4] form, and 8 for [b], its [.x2] form — a fragment
    the arm loads whole (wmma's and rocWMMA's [load_matrix_sync], Metal's [simdgroup_load]) one
    load, a gathered one one load per element (fp8 gathers bytes, the 16-bit arms 16-bit halves, f32
    32-bit words) — counted per intrinsic fragment of the arm's own tile, with the reloads its loop
    nest repeats ({!Device_description.mma_fragments}), since ties fall between geometries too. Only
    a backend that describes its arms counts at all (CUDA, Metal and HIP; gh-ocannl-1456). A
    statement whose accumulator the schedule marked in [optimized.simdgroup_fragments] is counted in
    the fragment scope where the backend's hook accepts it there as an update-only call, and every
    other statement per statement where the hook accepts it with its destination's own place
    ([mma_accepts], the hook itself); a statement the hook declines both ways has no count. *)

open Base

val node_space : Low_level.optimized -> Tnode.t -> [ `Device | `Shared | `Thread ]
(** Where a node lives once scheduled: workgroup-shared when the schedule placed it there,
    per-thread when its placement is [Local], device otherwise. *)

val tile_mma_ops : m:int -> n:int -> k:int -> int
(** A [Tile_mma]'s operations per execution, before its lane group shares them: [2*m*n*k], a
    multiply-add being two. *)

type operand_load =
  | Ldmatrix of { lane_bytes : int }
      (** A warp-cooperative matrix load ([ldmatrix] on CUDA) delivering [lane_bytes] to each lane
          per instruction. *)
  | Fragment_load
      (** A whole fragment loaded by one cooperative call (CUDA's wmma [load_matrix_sync]). *)
  | Gather of { elt_bytes : int }  (** Per-lane gathers of [elt_bytes]-wide elements. *)
[@@deriving sexp_of, equal]

val statement_operand_loads :
  Device_description.mma_fragments ->
  ldmatrix:bool * bool ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  lanes:int ->
  m:int ->
  n:int ->
  k:int ->
  (int * int) option
(** The per-lane load instructions ONE execution of an accepted [m x n x k] statement issues for its
    [a] and [b] operands, under an arm's fragment structure and its [ldmatrix] answer for each
    operand ({!Device_description.codegen_capabilities.mma_operand_loads}) — the per-statement term
    {!operand_load_count} sums over executions. [None] where the arm's tile does not divide the
    extents. Exposed so a backend's description can be checked against the loop nest its hook
    renders ([test/operations/mma_format_arm_tables], gh-ocannl-1456). Test-only export: no library
    code outside this module calls it. *)

type load_count =
  | No_tile_mma
      (** The code has no [Tile_mma]: not zero loads — it loads its operands by paths this count
          does not see — but nothing to count. *)
  | Undescribed
      (** Some statement the backend does not describe, or whose extents its arm's tile does not
          divide: a partial count would order candidates by the part it sees. *)
  | Loads of int
[@@deriving sexp_of, equal]

val combine_load_counts : load_count list -> load_count
(** Several kernels' counts as one candidate's: [Undescribed] if any is, else the sum of the [Loads]
    ([No_tile_mma] when there are none). *)

val accepted_tile_mma_flops :
  capabilities:Device_description.codegen_capabilities -> Low_level.optimized -> int
(** The [Tile_mma] work that runs on the matrix units (gh-ocannl-1442): [2*m*n*k] per execution of
    each statement whose emission the renderer's layouts and the backend's hook
    ({!Device_description.codegen_capabilities.mma_accepts}) accept, in either scope, exactly as
    {!operand_load_count} decides it — the same walk, counted per lane group like
    {!Cost_model.analyze}. A declined statement renders its scalar fallback and counts zero here,
    and so does a [Tile_mma] the statement walk does not reach (one in a [Local_scope] body), whose
    work {!Cost_model.analyze} still counts: the ranking score prices both as scalar work. *)

val operand_load_count :
  capabilities:Device_description.codegen_capabilities -> Low_level.optimized -> load_count
(** The per-lane load instructions of every [Tile_mma] operand, summed over the statements'
    executions (see the section contract), under a backend's load rule ([mma_operand_loads]) and
    fragment structure ([mma_operand_fragments]), for the statements its hook accepts
    ([mma_accepts]: a declined statement is [Undescribed]); {!load_count} says when there is
    nothing, or nothing complete, to count. *)

val device_operand_gathers :
  capabilities:Device_description.codegen_capabilities -> Low_level.optimized -> int
(** The part of {!operand_load_count} the ranking score prices (gh-ocannl-1495): the per-lane load
    instructions of the operands an accepted statement GATHERS element by element ([Gather], never
    [Ldmatrix] or [Fragment_load]) from a [`Device] place, summed over executions in the same unit.
    A declined statement, or one whose arm is undescribed, adds nothing (the score then prices it as
    before); so does a staged operand (workgroup-shared or per-thread). Zero for code with no
    [Tile_mma]. *)
