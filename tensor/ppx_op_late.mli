(** Binding scopes for inline declarations lifted by [%op]. *)

open Ppxlib

val rebinds : string -> expression -> bool
(** Whether any pattern in the expression binds the name. *)

type late_kind = Before_unit | No_unit | Under_function | Body_binder of string

val params_idents : function_param list -> string list

(** Visits an expression with [bound], the names that the binders of that expression put in scope
    where the visitor is. An [open] binds nothing here. *)
class scoped_iter : object
  inherit Ast_traverse.iter
  val bound : Base.Set.M(Base.String).t
end

val guard_late : late:(string * late_kind) list -> decl:string -> expression -> expression
(** Reject a declaration field that refers freely to a name bound after the lift point. The
    innermost binding comes first in [late]. A [Before_unit] name is bound in time. *)

val refuse_shadowed_head :
  late:(string * late_kind) list ->
  decl:string ->
  source:expression ->
  loc:location ->
  string ->
  expression option
(** The error for an initializer [source] whose function is the given name, if [late] lists it: the
    initializer would call the DSL's function of that name. *)

val late_binder : late:(string * late_kind) list -> string -> pattern -> (string * late_kind) list
