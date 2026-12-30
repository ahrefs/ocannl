(** Syntactic tensor evidence, scheme marks and wrappers for [%op] functions. *)

open Ppxlib

val no_scheme_attr : string
val scheme_attr : string
val drop_attr_named : string -> attributes -> attributes
val opted_out : expression -> bool
val opt_out : expression -> expression
val opt_out_binding : rec_flag -> value_binding -> value_binding
val tensor_operand_op_names : string list
val tensor_operand_evidence : string -> expression -> bool

val unlabelled_non_tensor :
  own:(string -> bool) -> function_param list -> expression -> expression option
(** The refusal for the first unlabelled variable used as a non-tensor, if any. *)

type param_kind = Required | Option_valued

val annotated_kind : core_type -> param_kind option

val tensor_params :
  function_param list -> expression -> (arg_label * string * param_kind) list option
(** [None] when any parameter lacks tensor evidence. *)

val schemed_name : expression -> expression option
val mark_tail : name:expression -> expression -> expression
val function_body : expression -> function_body -> expression
val tail_function : expression -> (function_param list * expression) option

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
