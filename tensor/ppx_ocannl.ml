open Base
open Ppxlib

let rules =
  [
    Ppxlib.Context_free.Rule.extension
    @@ Extension.declare "cd" Extension.Context.expression Ast_pattern.(single_expr_payload __)
    @@ Ppx_cd.expr_expander;
    Ppxlib.Context_free.Rule.extension
    @@ Extension.declare "cd" Extension.Context.structure_item
         Ast_pattern.(pstr __)
         Ppx_cd.str_expander;
    Ppxlib.Context_free.Rule.extension
    @@ Extension.declare "op" Extension.Context.expression
         Ast_pattern.(single_expr_payload __)
         Ppx_op.expr_expander;
    Ppxlib.Context_free.Rule.extension
    @@ Extension.declare "op" Extension.Context.structure_item
         Ast_pattern.(pstr __)
         Ppx_op.str_expander;
    Ppxlib.Context_free.Rule.extension
    @@ Extension.declare "extend_dsls" Extension.Context.structure_item
         Ast_pattern.(pstr __)
         Ppx_extend_dsls.str_expander;
  ]

let () = Driver.register_transformation ~rules "ppx_ocannl"

(* For tests that pin a list of definitions to what the [%op] expansion schemes (gh-ocannl-1751). *)
let schemed_definitions = Ppx_op.schemed_definitions

(* For tests that pin the PPX operator tables against [Operation.Make_DSL.O] and [Ir.Ops]. *)
module For_testing = struct
  let operators () = Hashtbl.to_alist Ppx_shared.operators
  let binary_ops () = Hashtbl.to_alist Ppx_shared.binary_ops
  let unary_ops () = Hashtbl.to_alist Ppx_shared.unary_ops
  let vec_unary_ops () = Hashtbl.to_alist Ppx_shared.vec_unary_ops
  let ternary_ops () = Hashtbl.to_alist Ppx_shared.ternary_ops
  let assignment_ops () = Hashtbl.to_alist Ppx_shared.assignment_ops
  let unmapped_operators = Ppx_shared.unmapped_operators
  let ocaml_operators = Ppx_shared.ocaml_operators
  let dsl_function_names = Ppx_shared.dsl_function_names
  let is_operator = Ppx_shared.is_operator
  let is_operator_in_ocaml = Ppx_shared.is_operator_in_ocaml

  let late_entries_after_reopening ~name ~times =
    let loc = Location.none in
    let decl =
      Ast_builder.Default.(
        open_infos ~loc ~override:Override
          ~expr:(pmod_ident ~loc { txt = Ldot (Lident "NTDSL", "O"); loc }))
    in
    let reopen late =
      let pat = Ast_builder.Default.pvar ~loc name in
      Ppx_op_late.(late_under_open ~late:(late_binder ~late "let" pat) decl)
    in
    List.length (Fn.apply_n_times ~n:times reopen [])

  let is_primitive_op = Ppx_shared.is_primitive_op
  let op_primitive_names = Ppx_shared.op_primitive_names
  let is_op_primitive = Ppx_shared.is_op_primitive
  let tensor_operand_op_names = Ppx_op.tensor_operand_op_names
  let cd_expr_expander = Ppx_cd.expr_expander
  let op_expr_expander = Ppx_op.expr_expander
  let cd_lookup_unary_op = Ppx_cd.lookup_unary_op
  let cd_lookup_vec_unary_op = Ppx_cd.lookup_vec_unary_op
end
