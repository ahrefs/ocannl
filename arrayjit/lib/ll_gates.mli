open Ll_ir

val validate_scan_loops : is_virtual:(Tnode.t -> bool) -> t -> unit
(** gh-ocannl-696: the well-formedness contract of {!Ll_ir.t.Scan_loop} -- one state node DECLARED
    virtual per carried pair, ids pairwise distinct across the list, inits free of carried state and
    of the scan's own index, each [next] written exactly once as a top-level body statement and read
    only by later statements, no write of a [prev], no binder or reference of a carried id beyond
    its scan, no opaque callback inside, and a non-empty range. Raises [Invalid_argument] naming the
    scan and the clause. Like {!Ll_scope.validate_scope_bodies} it runs at both ends of the
    pipeline: {!Low_level.optimize} on the way in, backend codegen on the way out. *)

val slice_alias_violation :
  alias_of:(Tnode.t -> (Tnode.t * Indexing.static_symbol) option) -> t -> string option
(** gh-ocannl-1485: the predicate form of {!validate_no_slice_aliases} — [None] when no storage
    access in the code names a slice-alias view ({!Tnode.Placements.alias_of}), else a description
    of the first one, naming the construct, the view and its parent. *)

val validate_no_slice_aliases :
  alias_of:(Tnode.t -> (Tnode.t * Indexing.static_symbol) option) -> ?site:string -> t -> unit
(** gh-ocannl-1485: a slice-alias view owns no buffer, so every access of one must be rewritten to
    its parent ([Projection_nests.resolve_alias]); a path that forgets the rewrite reads or writes
    nothing, silently (gh-ocannl-1475). Raises [Invalid_argument], prefixed with [site], when any
    construct that addresses a node's buffer names a view: [Zero_out], [Set], [Set_dynamic],
    [Set_from_vec], [Get], [Get_dynamic], [Get_merge_buffer] (a view has no buffer to transfer) or
    any of a [Tile_mma]'s three nodes, at any depth. Scope ids name registers and are not checked.
    Applied at three points: per assignment in [Assignments.to_low_level] (naming the assignment
    whose lowering produced the access), by {!Low_level.optimize} on the way in (covering the
    rewrite tier and hand-built IR), and in [C_syntax.compile_proc] on the way out (covering
    schedule transforms and an as-written routine that skipped {!Low_level.optimize}). *)

val operand_precision_violation : t -> string option
(** gh-ocannl-1709: the predicate form of {!validate_operand_precisions} — [None] when every
    homogeneous operand slot's annotation is descriptive, else a description of the first one that
    is not. *)

val validate_operand_precisions : ?site:string -> t -> unit
(** gh-ocannl-1709: a homogeneous operator (every binop but [Uint4x32_to_prec_uniform_lane], every
    unop but [Uint4x32_to_prec_uniform1], [FMA], [Mul3], and [Where]'s two arms) evaluates its
    operands at its result precision — the destination node's for a [Set], the local's for a
    [Set_local], a [Where] condition's or a guard's own annotation inside one — so the precision a
    {!Ll_ir.scalar_arg} carries there is never semantics. It may still describe: the evaluation
    precision itself, or the operand's own precision ({!Ll_ir.scalar_precision}), which is what
    {!Ll_ir.apply_op} and the assignments lowering write (an [f32] sum of [bf16] loads annotates its
    operands [bf16]). Any other annotation reads as a request to compute at that precision which the
    renderer would silently drop, so this raises [Invalid_argument], prefixed with [site], naming
    the destination node, the annotation, the evaluation and the operand's own precision, and the
    remedy (to compute at the annotated precision, store to a node or local of that precision).
    Heterogeneous slots (a [Where] condition, a guard, a [Get_dynamic] index, a [Set_from_vec]
    argument, the heterogeneous operators' operands) keep their annotation and are not checked
    against anything. Applied at two points: by {!Low_level.optimize} on the way in (covering the
    assignments lowering, the rewrite tier and hand-built IR routed through {!Low_level.optimize}),
    and in [C_syntax.compile_proc] on the way out (gh-ocannl-1739: covering the optimizer's own
    output, schedule transforms and an as-written routine that skipped {!Low_level.optimize}). *)

val describe_operand_precisions : t -> t
(** gh-ocannl-1739: rewrites each homogeneous-slot annotation {!validate_operand_precisions} would
    refuse to the slot's evaluation precision, operands before the operators over them (an
    operator's own precision is read off its first operand's annotation); every other annotation is
    left as it is. The renderer never reads such an annotation, so this changes no emitted value.
    Sound only over code whose builder's annotations already passed the check, so that nothing it
    rewrites is a request: the optimizer applies it to its output (its input passed the entry gate),
    and [Schedule.apply] to a schedule's result when the program the schedule started from passes
    the check -- an as-written routine carrying a request is left for the exit gate to refuse. *)

val lane_bounds_violation : ?comp_prec:(Ops.prec -> Ops.prec) -> t -> string option
(** gh-ocannl-2412: the predicate form of {!validate_lane_bounds} — [None] when no
    [Uint4x32_to_prec_uniform_lane] carries a statically out-of-range fixed modulus, else a
    description of the first one with the same diagnostic as {!validate_lane_bounds} before the site
    prefix is added. *)

val validate_lane_bounds : ?site:string -> ?comp_prec:(Ops.prec -> Ops.prec) -> t -> unit
(** gh-ocannl-2412: static twin of [debug_check_lane_bounds]. Refuses any
    [Uint4x32_to_prec_uniform_lane] whose lane operand (after peeling transparent [Identity] /
    [Arg1] / [Arg2] wrappers) has the form [Mod (_, K)] where [K] is a fixed integer
    ([Embed_index (Fixed_idx K)], an integral finite [Constant] representable at the lane operand's
    evaluation precision, or [Constant_bits]) whose value after conversion to the lane operand's
    evaluation precision is strictly greater than {!Ops.vec_unop_lanes} of the precision the call
    renders at. [comp_prec] is the backend's [compute_prec] (used for heterogeneous guard and
    [Where]-condition slots; store and scope-local slots carrying an RNG conversion always render at
    storage precision).

    Boundary: this check judges only a fixed-modulus [Mod] operand. Dynamic lane operands (such as
    buffer reads, variable moduli, non-[Mod] expressions, or negative lanes) are left to the cc-only
    run-time [debug_check_lane_bounds] check. Void and [Uint4x32] target precisions are skipped here
    and left to [C_syntax.rng_binop_syntax].

    Raises [Utils.User_error], prefixed with [site], naming the node, modulus, rendered precision,
    lane count and first invalid lane. A virtualized packed [uniform] draw used as a [Where]
    condition can reach this check when the backend widens the condition even though the draw and
    destination have the same storage precision. Applied at the shared [Raise_backend.compile] site
    before rendering, on every backend and with no config key. *)

module For_low_level : sig
  val materialize_remedy : string
  val validate_loop_binders : Indexing.static_symbol list -> t -> unit
end
