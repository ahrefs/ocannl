(** The [%cd] syntax extension: translates assignment code over tensors into [Ir.Assignments.comp]
    values. [docs/syntax_extensions.md] is the reference for the syntax; {!Ppx_ocannl} registers
    these expanders. *)

open Ppxlib

val expr_expander : loc:location -> path:string -> expression -> expression
(** The [[%cd ...]] expression expander. *)

val str_expander : loc:location -> path:string -> structure -> structure_item
(** The [[%%cd ...]] structure-item expander. *)

val lookup_unary_op : loc:location -> string -> expression * expression
(** Looks up a [%cd] unary operator, emitting an error node listing the table keys if absent. *)

val lookup_vec_unary_op : loc:location -> string -> expression * expression
(** Looks up a [%cd] vector unary operator, emitting an error node listing the table keys if absent.
*)
