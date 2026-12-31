(** The ppx library's entry module: registers the [%cd], [%op] and [%%extend_dsls] expanders with
    ppxlib as the [ppx_ocannl] transformation. *)

val schemed_definitions : Ppxlib.structure -> (string * bool) list
(** {!Ppx_op.schemed_definitions}, exposed for tests pinning which definitions get a scheme. *)

(** Live PPX operator tables and [%cd] expander, exposed for tests pinning them against
    [Operation.Make_DSL.O] and [Ir.Ops]. *)
module For_testing : sig
  val operators : unit -> (string * string) list

  val binary_ops :
    unit -> (string * (Ppxlib.location -> Ppxlib.expression * Ppxlib.expression)) list

  val unary_ops : unit -> (string * (Ppxlib.location -> Ppxlib.expression * Ppxlib.expression)) list

  val vec_unary_ops :
    unit -> (string * (Ppxlib.location -> Ppxlib.expression * Ppxlib.expression)) list

  val ternary_ops :
    unit -> (string * (Ppxlib.location -> Ppxlib.expression * Ppxlib.expression)) list

  val assignment_ops : unit -> (string * (Ppxlib.location -> bool * Ppxlib.expression)) list
  val unmapped_operators : string list
  val ocaml_operators : string list
  val dsl_function_names : string list
  val is_operator : string -> bool
  val is_operator_in_ocaml : string -> bool

  val late_entries_after_reopening : name:string -> times:int -> int
  (** The scope entries that [%op] keeps under [times] nested [let]s of [name], each with an [open]
      of [NTDSL.O] in its body. *)

  val is_primitive_op : string -> bool
  val op_primitive_names : string list
  val is_op_primitive : string -> bool
  val tensor_operand_op_names : string list

  val cd_expr_expander :
    loc:Ppxlib.location -> path:string -> Ppxlib.expression -> Ppxlib.expression

  val op_expr_expander :
    loc:Ppxlib.location -> path:string -> Ppxlib.expression -> Ppxlib.expression

  val cd_lookup_unary_op : loc:Ppxlib.location -> string -> Ppxlib.expression * Ppxlib.expression

  val cd_lookup_vec_unary_op :
    loc:Ppxlib.location -> string -> Ppxlib.expression * Ppxlib.expression
end
