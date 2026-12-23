(** Projection inference: from a step's constraints and the environment the solver left, the index
    of every axis in the step's product space. It reads a {!Row.environment}, which is abstract
    here, and returns none. *)

open Base
open Row

type proj [@@deriving compare, equal, sexp]

type committed_padding = {
  padding : axis_padding;
  operand : string;  (** The operand's id and name, for the refusal. *)
  at_creation : bool;
      (** The operand keeps an array it was given, so its layout committed at creation rather than
          at its first compilation or host access ([Ir.Tnode.layout_at_creation]). *)
}
[@@deriving sexp_of]
(** The padding of an operand axis whose buffer layout is already committed (gh-ocannl-2041). *)

type proj_env [@@deriving sexp_of]

val sexp_of_error_trace : error_trace -> Sexp.t
(** {!Row.sexp_of_error_trace}, and the projections a refusal of this module names. *)

type proj_equation =
  | Proj_eq of proj * proj
      (** Two projections are the same, e.g. two axes share the same iterator. *)
  | Iterated of proj
      (** The projection needs to be an iterator even if an axis is not matched with another axis,
          e.g. for broadcasted-to axes of a tensor assigned a constant. *)
[@@deriving compare, equal, sexp]

val unsized_kernel_error : ?spec:string -> use_padding:bool -> dim_var -> dim -> exn
(** The refusal of a window kernel nothing sized: what construction raises for one the spec and
    captures already condemn (gh-ocannl-1983), and projection derivation for the rest. [spec] names
    the einsum spec in the message. *)

val get_proj_equations :
  ?spec:string ->
  Minted.t list ->
  Ir.Indexing.axis_index dim_map ->
  environment ->
  proj_equation list
(** [spec] is the step's einsum spec, for the refusal of a window kernel nothing sized. *)

val solve_proj_equations :
  ?clamp_padded:bool ->
  proj_equation list ->
  resolved_padding:(proj_id, committed_padding) List.Assoc.t ->
  proj_env
(** [resolved_padding] is used for verification only: a padded window demanding more margins than a
    committed entry has is refused, naming that entry's operand.

    [clamp_padded] (default [false], gh-504): the operation's accumulation identity is non-finite
    (max/tropical family), so its padded ([=]-mode) window projections register no margin demand
    (and skip the exceeds-resolved check): they lower with clamped window bounds — the assignments
    lowering guards the accumulation to the operand's valid range, an out-of-range position
    contributing the accumulation identity, which is the same as not visiting it. *)

val get_proj_index : proj_env -> proj -> Ir.Indexing.axis_index
val get_dim_index : proj_env -> dim -> Ir.Indexing.axis_index

val get_product_proj : proj_env -> dim -> (proj_id * int * Ir.Indexing.symbol) option
(** [get_product_proj proj_env dim] is [Some (repr, d, iterator)] when [dim] is iterated over the
    product space: its projection class's representative, its extent and its iterator. Note that
    symbols go through substitution when lowering, so these iterators are not the same as the ones
    in the generated code. *)

val get_dim_padding : proj_env -> dim -> axis_padding option
(** [resolved_padding] from [proj_env] is ignored (it is meant for verification only). *)

val product_dim_iterators : proj_env -> (proj_id * int * Ir.Indexing.symbol) list
(** Iterated projections, including concat components with dim 1. *)

module For_testing : sig
  val zero_pinned : proj_equation list -> proj_id list
  (** The projections the equations equate directly to [Fixed_idx 0]. *)
end
