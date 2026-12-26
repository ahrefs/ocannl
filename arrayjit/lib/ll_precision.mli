(** Evaluation precisions, float/C-type classification and precision-aware operand walks. *)

open Ll_ir

val operand_eval_precisions : eval:Ops.prec -> Ops.op -> Ops.prec array -> Ops.prec array
(** Evaluation precisions of the direct operands, in operand order. [eval] is the enclosing slot's
    precision, not the operator's annotation. Homogeneous operands inherit it; heterogeneous
    operands keep their annotations, except [Where]'s value arms, which inherit [eval]. Backend
    compute widening belongs to the renderer. Raises [Invalid_argument] if the array has the wrong
    arity. *)

val float_valued : scalar_t -> bool
(** gh-ocannl-1785: whether the expression, evaluated at an INTEGER compute precision, is
    float-valued -- the one reading of {!Ops.unop_integer_valuation} and its siblings over an
    expression tree. A real-valued operator is; an operator that follows its operands is when one of
    its value operands is; a projection is its selected operand; everything else (a leaf, a
    [Local_scope] read, a truth value, [Mod], the heterogeneous and refused operators) is not.
    [C_syntax] renders by it -- computing a float-valued subexpression in float and converting it
    once, at the store or scope holding it or at a [Mod] operand -- and the simplifier keeps the
    scope boundaries and folds that conversion depends on. Meaningless at a float precision, where
    every value is a float. *)

val mentions_rng_conversion : scalar_t -> bool
(** Whether an RNG conversion occurs in the expression, stopping at scopes and dynamic indices. Such
    a conversion picks its result type and the random bits it consumes from the precision it renders
    at, so the expression renders at its target's storage precision and an accumulation carrying it
    keeps a storage-width accumulator. *)

val typed_at : prec:Ops.prec -> scalar_t -> bool
(** Whether the expression, rendered at the float precision [prec], has that precision's C type --
    the one owner of the question (gh-ocannl-1958). Rendered at a precision is not typed at it, and
    a local's declaration is a conversion the expression alone does not make, so a scope over a
    value rendered wider is not collapsed, by {!Low_level.simplify_llc} (whatever the numerics) or
    by the renderer. [Recip], [Recip_sqrt], [Not] and the gates use their arithmetic precision's
    numeric type on every dialect. Narrow arithmetic is typed either way: at storage width its text
    rounds the result; under wide compute the local and expression agree on single. On cc,
    [Tanh_approx] uses [tanhf], which is a float at double, and the Threefry operators return packed
    integers rather than a float. A truth is C [int] (Metal [bool]) at every precision: the
    renderer, which sees no slot, leaves it, and {!Low_level.simplify_llc} keeps it only under a
    [Div], where two would divide integers, since its conversion to float is exact. The operators
    are a list, not a default. [op_table_compile] checks the claim against every backend's compiler,
    through [C_syntax.Result_type_probes] (gh-ocannl-2117). *)

module For_low_level : sig
  val gate_shut :
    decided:(scalar_arg -> bool option) -> prec:Ops.prec -> Ops.binop -> scalar_arg -> bool

  val eval_prec_candidates : Ops.prec -> Ops.prec list
  val literal_truth : prec:Ops.prec -> Ops.binop -> float -> float -> bool option
  val literal_gate_open : prec:Ops.prec -> Ops.binop -> float -> bool option

  val gate_open :
    decided:(scalar_arg -> bool option) -> prec:Ops.prec -> Ops.binop -> scalar_arg -> bool

  val renders_no_wider : prec:Ops.prec -> scalar_t -> bool
  val int_typed : scalar_t -> bool
  val c_int_typed : strict:bool -> prec:Ops.prec -> scalar_t -> bool
  val renders_no_wider_at_slot : prec:Ops.prec -> scalar_t -> bool
  val typed_at_slot : prec:Ops.prec -> scalar_t -> bool

  val preserves_elision_types :
    prec:Ops.prec ->
    ?extra_rng:bool ->
    ?where_arm:bool ->
    ?gate_op:Ops.binop ->
    scalar_arg ->
    scalar_arg ->
    bool

  val walk_scalar_operands :
    ?walk_conditional:(prec:Ops.prec -> scalar_t -> scalar_t) ->
    decided:(scalar_arg -> bool option) ->
    prec:Ops.prec ->
    walk:(prec:Ops.prec -> scalar_t -> scalar_t) ->
    scalar_t ->
    scalar_t

  val elide_operands_walk :
    ?drop_dead_loops:bool ->
    ?strip_projections:bool ->
    ?only_local_stmts:bool ->
    extend:('env -> Indexing.symbol -> from_:int -> to_:int -> 'env) ->
    decided:('env -> scalar_arg -> bool option) ->
    init:'env ->
    t ->
    t
end
