(** Syntactic tensor evidence, scheme marks and wrappers for [%op] functions. *)

open Ppxlib

val no_scheme_attr : string
val scheme_attr : string
val drop_attr_named : string -> attributes -> attributes
val opted_out : expression -> bool
val opt_out : expression -> expression
val opt_out_binding : rec_flag -> value_binding -> value_binding
val tensor_operand_op_names : string list

val own_or_param : own:(string -> bool) -> function_param list -> string -> bool
(** [own] in the body of a function: whether the definition binds the name around the function, or a
    parameter does. *)

val tensor_operand_evidence : own:(string -> bool) -> string -> expression -> bool
(** Whether the expression uses the name directly as an operand of a tensor operation. [own] tells
    what the definition binds around the expression. *)

val unlabelled_non_tensor :
  own:(string -> bool) -> function_param list -> expression -> expression option
(** The refusal for the first unlabelled variable used as a non-tensor, if any. *)

type param_kind = Required | Option_valued

val annotated_kind : core_type -> param_kind option

val tensor_params :
  own:(string -> bool) ->
  function_param list ->
  expression ->
  (arg_label * string * param_kind) list option
(** [None] when any parameter lacks tensor evidence. *)

val schemed_name : expression -> expression option
val mark_tail : name:expression -> expression -> expression
val function_body : expression -> function_body -> expression

val tail_function :
  own:(string -> bool) -> expression -> (function_param list * expression * (string -> bool)) option
(** The function that the expression returns: its parameters, its body, and {!own_or_param} in that
    body, given [own] around the expression. *)

val wrap_schemed :
  loc:location ->
  at_unit:bool ->
  name:expression ->
  params:(arg_label * string * param_kind) list ->
  expression ->
  expression
(** Trace the translated function at the unit stage or defer tracing to the first application. *)

val at_site : loc:location -> expression -> expression
val strip_at_site : expression -> expression
val default_scheme_name : loc:location -> ?name:string -> unit -> expression
