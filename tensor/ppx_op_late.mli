(** Binding scopes for inline declarations lifted by [%op]. *)

open Ppxlib

val rebinds : string -> expression -> bool
(** Whether any pattern in the expression binds the name. *)

type late_kind = Before_unit | No_unit | Under_function | Body_binder of string

val params_idents : function_param list -> string list

val guard_late : late:(string * late_kind) list -> decl:string -> expression -> expression
(** Reject a declaration field that refers freely to a name bound after the lift point. The
    innermost binding comes first in [late]. A [Before_unit] name is bound in time. *)

val late_binder : late:(string * late_kind) list -> string -> pattern -> (string * late_kind) list
