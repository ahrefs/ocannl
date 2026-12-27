open Ll_ir

val optimize_integer_pow : bool ref

(** The licences of the rounding-changing algebra over the reals (gh-ocannl-998), one field per
    licence, each true when that family of rewrites may run:
    - [contract]: fusing a floating [a * b + c] into one [FMA] (one rounding instead of two);
    - [reassociate]: constant reassociation through [Add]/[Mul], re-parenthesized subtraction
      chains, the multiplication/division interchanges, and unrolling known integer powers into
      multiplications;
    - [finite_math]: the zero identities [x + 0 = x], [0 - x = -x] and [0 * x = 0], which hold only
      for finite operands and ignoring the sign of zero.

    Integer precisions take every licence but the floating-only arms (the interchanges and
    contraction): reassociation is exact in wrapping arithmetic, and the index canonicalizer relies
    on it. *)
module Fp_licence : sig
  type t = { contract : bool; reassociate : bool; finite_math : bool }
  [@@deriving sexp, equal, compare]

  val exact : t
  (** No licence: only exact rewrites. *)

  val all : t

  val of_config : unit -> t
  (** The configured licences: the keys [fp_contract], [fp_reassociate] and [fp_finite_math]. *)

  val fields : t -> (string * bool) list
  (** Each licence under its config key, for reports. *)
end

val fp_algebra_step :
  ?eval:Ops.prec ->
  ?preserve_c_type:bool ->
  Fp_licence.t ->
  scalar_t * Ops.prec ->
  (scalar_t * Ops.prec) option
(** One step of the licensed algebra at the root of the expression: the first licensed rewrite that
    matches (first-match order matters), not yet re-simplified, or [None]. A [ToPowOf] is expected
    with its operands already simplified. [eval] is the precision the slot evaluates the expression
    at, by default its annotation: at an integer one, a rewrite that would mint a constant no leaf
    can hold does not match. When [preserve_c_type] is true, rewrites that would alter C arithmetic
    promotion width ([c_int_typed] or narrower rendering at [eval]) are declined; RNG conversions
    and integer-slot [float_valued] promotion are always preserved. *)

val rounded_read_prec : t -> Tnode.t -> Ops.prec option
(** The precision the code rounds some read of the node to ([Round_read]), if it does:
    (gh-ocannl-1975). What a schedule has to know about an operand a recognizer sees through. *)

val rendered_store_prec :
  comp_prec:(Ops.prec -> Ops.prec) -> store_prec:Ops.prec -> scalar_t -> Ops.prec
(** The precision at which a [Set] or [Set_dynamic] renders its value. An RNG conversion pins
    storage precision. A leaf, an explicit round, or a transparent wrapper around either also uses
    storage precision so a copy stays a copy. Other expressions use the backend's [comp_prec] to
    keep arithmetic intermediates wide. *)

val narrowing_read : scope_prec:Ops.prec -> scalar_t -> bool
(** Whether a scope of precision [scope_prec] holding this value is a cast that rounds: a narrow
    float scope over a read -- of a tensor node or of another scope -- at a precision that does not
    widen exactly into it (gh-ocannl-1866). This is what a virtual cast twin lowers to, an identity
    of its master. {!simplify_llc} turns such a scope over a plain load, or over another rounding,
    into a [Round_read] in the expression (gh-ocannl-1975, gh-ocannl-2871), where the schedule's
    recognizers and the vectorizer see it, and keeps any other as a scope; code generation gives
    that its node's storage precision, so that the read rounds as the materialized node's store
    does, wherever compute is wider than storage. A [uint4x32] source is not a cast: a conversion
    from it is keyed by where it renders. Narrow arithmetic is not covered: it computes at the
    compute precision on purpose (gh-ocannl-517). *)

val simplify_llc : Indexing.static_symbol list -> t -> t
(** Top-down algebraic simplification with interval-driven comparison folding (in particular, it
    erases [If] guards whose conditions the loop extents prove). The interval environment is
    narrowed by every enclosing [If] condition that is a conjunction of integer-affine index
    comparisons (gh-ocannl-566), so a guard the statement guard proves folds too — what is
    simplified under a condition is valid only where that condition holds. Called internally by
    [optimize]; exposed for [Schedule.apply], whose transforms construct guards after the pipeline's
    simplify already ran (docs/design/schedule-ir-optops.md §2), and for testing. Pure and
    idempotent.

    Exact: every rewrite preserves IEEE results (the [x * 1] and [x - (+0)] identities, constant
    folding, guard folds); integer arithmetic is reassociated as {!fp_algebra_step} does with no
    licence. At an integer evaluation precision a constant is folded only where a leaf holds the
    result unchanged ({!Ops.integer_leaf_holds}); otherwise the operator stays, and computes what
    the renderer does. A single-assignment [Local_scope] is collapsed into its reader only where its
    rounding to its own precision is not part of the value (gh-ocannl-1788): the slot evaluates at
    the scope's precision, or the value is a load whose storage precision the scope's widens exactly
    ([Ops.widens_exactly]). An integer scope collapses only where the value provably stays the same
    (gh-ocannl-1884): such a load, the same unpromoted type with no truth in it, or machine values
    that agree at the scope's precision and at the slot's, so a sum C's integer promotion would
    carry past its storage width stays a scope. A leaf it does not rewrite keeps its annotation, so
    an as-written routine's request on a load still reaches {!Low_level.validate_operand_precisions}
    at codegen. The licensed floating-point algebra runs once, on the raw lowering, in the rewrite
    tier member [Fp_algebra] (gh-ocannl-998), so neither this pass nor the schedule transforms that
    rerun it can contract or reassociate across an inlining boundary.

    It also refuses, on every call and whatever [check_half_prec_constants_cutoff] says, a
    [Constant] whose rendering precision is a scalar integer one but whose value converts there with
    no defined meaning ({!Ops.integer_constant_converts}), raising
    {!Unrepresentable_integer_constant}. The rendering precision is the slot's, as [C_syntax]
    renders it: a statement's value at its destination's storage precision, a homogeneous operand
    and a [Where] arm at the enclosing slot's, a [Where] condition, a heterogeneous operand, a
    [Round_read] operand, an [If] condition and a dynamic index at their own target or annotation --
    the discipline [simplify_llc] evaluates under, which the fp16 check shares (gh-ocannl-2112,
    gh-ocannl-2085). *)

exception
  Unrepresentable_integer_constant of {
    tn : Tnode.t option;
        (** The node the constant's value feeds: the destination of the statement it sits in,
            through any inlined computations, the node a user acts on; [None] in an [If] condition,
            which feeds no node. *)
    scope : Tnode.t option;
        (** The innermost inlined computation ([Local_scope]) the constant sits in, if any: an
            inlined literal is one at byte and uint16, whose scopes stay. *)
    prec : Ops.prec;  (** The scalar integer precision the constant would render at. *)
    value : float;
  }
(** A floating constant at an integer slot that is not finite, or whose truncation toward zero is
    outside the precision's range: C's conversion is undefined there, and the backends drop the
    store or produce garbage (gh-ocannl-2085). Raised by {!simplify_llc}, hence at lowering, before
    any code is generated; a printer is registered. *)

module For_low_level : sig
  val substitute_local_id_proc : from:scope_id -> to_:scope_id -> t -> t
  val strip_projections : scalar_t -> scalar_t
  val stored_read_prec : scalar_t -> Ops.prec option
  val narrows_into : to_:Ops.prec -> from:Ops.prec -> bool
  val fold_read_roundings : t -> init:'a -> f:('a -> Tnode.t -> Ops.prec -> 'a) -> 'a
  val interval_fits_exact_in : Ops.prec -> Interval.t -> bool
end
