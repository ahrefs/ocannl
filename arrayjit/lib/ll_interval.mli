(** Interval analysis, index totality, concrete index evaluation and precision-aware operand
    elision. *)

open Base
open Ll_ir

val is_pure_index_conjunction : scalar_t -> bool
(** Recognizes [And] or eager [Mul] of two signed-index comparisons (or folded 0/1 constants). This
    identifies the Boolean product used by range guards for narrowing and partitioning; arbitrary
    numeric multiplication is opaque. It does not prove that index arithmetic is total: the
    simplifier separately checks the active domains before replacing [And] with [Mul]. *)

val without_node_bounds : (unit -> 'a) -> 'a
(** Runs the thunk with interval folding ({!Low_level.simplify_llc} and the transforms' trailing
    simplification) blind to tensor nodes' bounds candidates, on the calling domain: a fold then
    rests on precisions, loop ranges and static indices alone, so the result is a function of the
    code (gh-ocannl-1480). A bounds candidate is process state that grows as routines link, and the
    autotuner's replay of a saved schedule must rebuild the very code it was saved against. Less
    folding is always sound: a guard left in place is only checked at run time. *)

val interval_of_loop_range : from_:int -> to_:int -> Interval.t
(** The integer interval of a loop with bounds [[from_, to_]]. A dead loop ([from_ > to_]) yields
    the singleton [Interval.of_int from_] -- the body never executes, so any interval is sound. *)

val static_intervals : Indexing.static_symbol list -> Interval.t Map.M(Indexing.Symbol).t
(** The values each static symbol can take, as bind-time validation admits them
    (docs/design/signed-index-precision.md): a symbol [used_as_extent] with [range >= 0] is a size,
    ranging over [[0, range]] (including singleton [[0, 0]] at [range = 0]); any other static with
    [range > 0] is an index, ranging over [[0, range - 1]]; an unbounded one (or an empty declared
    range: [range < 0], or [range <= 0] when not [used_as_extent]) is [Interval.top]. Single owner
    of the static-symbol range rule: interval folding, the inclusive integer-pair bounds used by
    [Affine] overlap/coverage queries, and [Schedule.Privatize]'s transfer-bounds totality all read
    it. *)

val interval_safe_at : Ops.prec -> Interval.t -> bool
(** Whether [iv] is an exact interval whose values survive {!Interval.at_prec} at [prec] unchanged
    (and, for non-exact integer upper bounds such as int64/uint64, strictly below the rounded-out
    endpoint). *)

val axis_index_total :
  prec:Ops.prec -> sym_interval:(Indexing.symbol -> Interval.t) -> Indexing.axis_index -> bool
(** Whether evaluating [idx] in {!Indexing.Doc_helpers.pp_axis_index} order is overflow-free at
    [prec]: checks each symbol interval, each [coeff * sym] product, every left-associated partial
    sum and the final offset (including [-offset] for negative offsets, matching [pp_axis_index]'s
    unary negation rendering). [Sub_axis] and [Concat] return [false]. Single owner shared by
    [index_comparisons_total] and [Schedule.Privatize]. *)

val eval_axis_index :
  prec:Ops.prec -> env:(Indexing.symbol * int64) list -> Indexing.axis_index -> int64 option
(** The concrete-value twin of {!axis_index_total}: the value of [idx] with each symbol at its value
    in [env], computed in {!Indexing.Doc_helpers.pp_axis_index} order with every symbol value,
    coefficient, product, left-associated partial sum and offset (and [-offset] for a negative one)
    checked to fit the signed [prec]. [None] when one does not, when a symbol is unbound, when
    [prec] is not [Int32]/[Int64], or for [Sub_axis] and [Concat].

    Parity, the one statement of it: on singleton symbol intervals, at an [Int32]/[Int64] [prec],
    and while every checked operand and intermediate -- each symbol value, coefficient, product and
    partial sum, the offset and its negation, and the result -- stays below
    {!Interval.exact_int_cutoff} in magnitude, it is [Some] exactly when {!axis_index_total} holds.
    Past that cutoff the interval analysis declines what this checked integer arithmetic still
    evaluates, even where the result itself is small (an offset of [2^53] cancelled by a negative
    symbol value). *)

val eval_index_condition :
  prec:Ops.prec -> env:(Indexing.symbol * int64) list -> scalar_t -> bool option
(** The value of an index condition at the signed integer [prec] (comparisons of index expressions
    and integral constants under [And]/[Or], with [Neg], [Add], [Sub] and [Mul] arithmetic), each
    embedded index evaluated by {!eval_axis_index} at [Ops.index_prec ()] and then checked to fit
    [prec]. [None] when any step overflows, a constant is not an exact integer, [prec] is not
    [Int32]/[Int64], or the expression has another form; an [And] with a false conjunct, or an [Or]
    with a true disjunct, is decided regardless of the other. *)

module For_low_level : sig
  val sym_int_bounds : Interval.t Map.M(Indexing.Symbol).t -> Indexing.symbol -> (int * int) option
  val static_bounds : Indexing.static_symbol list -> Indexing.symbol -> (int * int) option

  type interval_result = { ival : Interval.t; srcs : Set.M(Tnode).t }

  module Phys_memo : Stdlib.Hashtbl.S with type key = scalar_t

  type ienv = {
    sym_env : Interval.t Map.M(Indexing.Symbol).t;
    memo : (Ops.prec * interval_result) list Phys_memo.t;
    node_bounds : bool;
  }

  val interval_of_symbol : ienv -> Indexing.symbol -> Interval.t
  val ienv_of_static_indices : ?node_bounds:bool -> Indexing.static_symbol list -> ienv
  val ienv_extend : ienv -> Indexing.symbol -> from_:int -> to_:int -> ienv
  val affine_terms_of_scalar : scalar_t -> ((int * Indexing.symbol) list * int) option
  val fdiv_int : int -> int -> int
  val cdiv_int : int -> int -> int
  val ienv_narrow_from_cond : ienv -> cprec:Ops.prec -> scalar_t -> ienv
  val interval_of_index : ienv -> Indexing.axis_index -> Interval.t
  val index_comparisons_total : ienv:ienv -> prec:Ops.prec -> scalar_t -> bool
  val interval_of : ienv:ienv -> prec:Ops.prec -> scalar_t -> interval_result
  val settle_srcs : interval_result -> unit

  val strip_or_pin_projection :
    op:Ops.binop -> kept_arg:scalar_arg -> discarded:scalar_t -> scalar_t

  val preserves_scalar_replacement :
    eval:Ops.prec -> preserve_c_type:bool -> orig:scalar_t -> replacement:scalar_t -> bool

  val unanimous_truth : ienv:ienv -> prec:Ops.prec -> scalar_t -> interval_result option

  val try_interval_fold :
    ienv:ienv -> prec:Ops.prec -> ?preserve_c_type:bool -> scalar_t -> scalar_t option

  val where_condition_decided :
    Indexing.static_symbol list ->
    loops:(Indexing.symbol * (int * int)) list ->
    scalar_arg ->
    bool option

  val live_view : Indexing.static_symbol list -> t -> t

  val elide_unevaluated_operands :
    Indexing.static_symbol list -> opaque:(Indexing.symbol -> bool) -> t -> t
end
