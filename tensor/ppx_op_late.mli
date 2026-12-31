(** Binding scopes for inline declarations lifted by [%op]. *)

open Ppxlib

val rebinds : string -> expression -> bool
(** Whether any pattern in the expression binds the name. *)

type late_kind =
  | Before_unit
  | No_unit
  | Under_function
  | Body_binder of string
  | Dsl_open of longident  (** No binding: the DSL's [O] has the name again. *)

val is_own : late:(string * late_kind) list -> string -> bool
(** Whether the name is bound by the definition where [late] is taken, and not the DSL's. *)

val late_under_open :
  late:(string * late_kind) list -> open_declaration -> (string * late_kind) list
(** [late] in the body of an [open]: under one of a DSL's [O], the names that [O] binds are no
    longer {!is_own}. *)

val params_idents : function_param list -> string list

(** Visits an expression with [bound], the names that the binders of that expression put in scope
    where the visitor is. An [open] binds nothing here, but one of a DSL's [O] takes the names that
    [O] binds out of [bound], and [is_reopened] holds of them until they are bound again. *)
class scoped_iter : object
  inherit Ast_traverse.iter
  val bound : Base.Set.M(Base.String).t
  val under_dsl_o : bool
  method private is_reopened : string -> bool

  method private is_own_here : own:(string -> bool) -> string -> bool
  (** Whether the definition binds the name where the visitor is: around the visited expression,
      which [own] tells, or in it. *)
end

val guard_late : late:(string * late_kind) list -> decl:string -> expression -> expression
(** Reject a declaration field that refers freely to a name bound after the lift point. The
    innermost binding comes first in [late]. A [Before_unit] name is bound in time. *)

val guard_dsl_open : late:(string * late_kind) list -> decl:string -> expression -> expression
(** Reject a declaration field that refers freely to a name of a DSL's [O] which, lifted out of the
    [open] of that [O], would be a parameter before the [()]. An initializer is to be qualified
    first. *)

val refuse_shadowed_head :
  late:(string * late_kind) list ->
  decl:string ->
  source:expression ->
  loc:location ->
  string ->
  expression option
(** The error for an initializer [source] whose function is the given name, if it {!is_own}: the
    initializer would call the DSL's function of that name. *)

val late_binder : late:(string * late_kind) list -> string -> pattern -> (string * late_kind) list
