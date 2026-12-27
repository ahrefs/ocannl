open Ll_ir

val sink_zero_outs : t -> t
(** gh-ocannl-489 follow-up: sinks each top-level [Zero_out] to just before the first later
    top-level statement that accesses the zeroed node's buffer (or stops sinking as a barrier).
    [Train.grad_update] emits the surviving [Zero_out]s from [loss.zero_grads] in one up-front block
    (every gradient in the non-accumulating path; under [~accum_steps], trained leaves' zeroings are
    filtered out beforehand), which otherwise starts those gradients' live spans at that block,
    nesting the backprop chain's intervals so {!Ll_queries.buffer_access_spans} finds nothing for
    the arena planner to overlay; after sinking, each sunk gradient's span starts at its first
    accumulation.

    Reordering soundness: a [Zero_out] commutes with any top-level statement that does not access
    the zeroed node's buffer (using the same structural buffer-access walk as
    {!Ll_queries.buffer_access_spans}). Sinking stops before any access of the node, any statement
    containing [Staged_compilation] (opaque accesses), or any statement containing a
    [Workgroup_barrier] or [Tile_mma] ({!Ll_queries.contains_barrier}: workgroup-scoped
    synchronization or cooperative matrix operations, top-level or nested in a loop, guard, scan or
    scope); multiple [Zero_out]s sunk to the same statement keep their original order, including one
    already adjacent. Repeated zeros of one node move together when the later zero sinks, making the
    pass idempotent. A [Zero_out] with no later access of the node and no later barrier (e.g. an
    export initializing the node for later routines) stays in place; if a barrier follows with no
    access, it sinks to just before that barrier. Apply to whole-routine code BEFORE
    scheduling/fission, so segment cuts and cross-nest merges see the sunk order. *)

val zero_initializer_target : t -> Tnode.t option
(** A whole-node zero, or its unconditional covering positive-zero [Expand_zero] loop nest. *)

val zero_seed_candidate :
  ?allow_workgroup_barriers:bool ->
  Tnode.t ->
  t ->
  (Tnode.t Affine.access * Indexing.symbol list) option
(** The zero-forwarding proof shared by code generation and [Schedule.Privatize]: one unconditional
    same-cell RMW pair covering the whole node. Returns its write access and every loop that repeats
    a cell; the accepting accumulator scope must contain all those loops. [allow_workgroup_barriers]
    is for [Privatize], which retains the barriers while replacing the target accesses with
    private-tile accesses. Opaque effects and [Tile_mma] are always refused. *)

val zero_fill_target : t -> Tnode.t option
(** {!zero_initializer_target}, also admitting the launch-extent guards of a hardware-mapped zero
    nest: a guard bounding an enclosing loop's own symbol trims that loop's range before the
    covering query (gh-ocannl-1257). *)

val seed_first_write : tn:Tnode.t -> t -> t option
(** [seed_first_write ~tn stmt]: [stmt], the first statement to touch [tn] after a covering zero of
    it, rewritten so that its accumulation into [tn] opens from zero itself (gh-ocannl-1257) —
    value-identical, given that zero, down to the accumulator's residency. A constant zero where no
    loop repeats a cell; the localized scope form where code generation would localize, opening at
    zero or at the cell guarded by the first iteration of the repeating loops outside the scope;
    otherwise the opening read guarded by the first iteration of the repeating ([Serial]/[Unrolled])
    loops. A guard is placed only where the loops it ranges over iterate no more times than the node
    has cells: it costs an evaluation per iteration per cell to save one pass over the cells. [None]
    when {!zero_seed_candidate} refuses [stmt], when where code generation localizes depends on
    which hardware levels it serializes, when a needed guard does not pay, or when no form applies.
*)

val elide_covered_zeros : t list -> t option list
(** [elide_covered_zeros segments], over a routine's kernel bodies in launch order: drops every
    covering zero ({!zero_fill_target}) whose node's next access is a statement {!seed_first_write}
    accepts, rewriting that statement (gh-ocannl-1257). Nothing opaque may lie between the two.
    [None] marks a segment left with no statement. Post-schedule: the rewritten accumulations are no
    longer in the shapes schedule transforms and sketch detection expect. *)

module For_low_level : sig
  val strip_zero_init_for_local : scope_id -> t -> t option
end
