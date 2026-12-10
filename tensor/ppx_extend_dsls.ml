open Base
open Ppxlib
open Ppx_shared

(* Helper to transform a structure item by opening the DSL operators *)
let transform_dsl_binding ~loc ~dsl_name binding =
  let transform_expr expr =
    let vbs, result =
      Ppx_op.translate ~dsl_name ~bind_vbs_under_open:false
      @@ add_module_qualifier_to_applied_function ~module_name:dsl_name ~before_translation:true
           expr
    in
    if List.is_empty vbs then result
    else
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "%%extend_dsls functions with inline definitions must take a unit parameter"
  in
  let params, pvb_expr =
    match binding.pvb_expr with
    | { pexp_desc = Pexp_function (params, _, _); _ } as expr -> (params, transform_expr expr)
    | _ -> ([], transform_expr binding.pvb_expr)
  in
  (params, { binding with pvb_expr })

(* The parameters a binding's own function declares, seen through the type constraints around it:
   [((fun ?label x -> ...) : _)] declares [?label] as much as [fun ?label x -> ...] does. A function
   the body returns is not looked into: its parameters are the returned operation's own. *)
let rec declared_params expr =
  match expr.pexp_desc with
  | Pexp_function (params, _, _) -> params
  | Pexp_constraint (expr, _) | Pexp_coerce (expr, _, _) -> declared_params expr
  | _ -> []

(* Module-level expansion: create module bindings for TDSL and NTDSL. *)
let str_expander ~loc:pstr_loc ~path:_ str_items =
  let transform_op_binding ~declared params binding =
    let loc = binding.pvb_loc in
    let label_p =
      { pparam_loc = loc; pparam_desc = Pparam_val (Optional "label", None, [%pat? label]) }
    in
    (* A locally abstract type [(type a)] binds no value: the wrapper re-binds it among its own
       parameters, which [params] are, and passes no argument for it (gh-ocannl-2653). A defaulted
       optional [?(k = d)] binds the unwrapped value in the wrapper, so it forwards as [Labelled]
       ([~k]) rather than [Optional] ([?k]), which expects an option (gh-ocannl-2713). The forwarded
       value drops its pattern's type annotations: the wrapper's parameter already carries them, and
       repeated in the body a name in one could mean a later [(type a)] instead of the type it named
       at the parameter. *)
    let strip_constraints =
      object (self)
        inherit Ast_traverse.map as super

        method! pattern p =
          match p.ppat_desc with Ppat_constraint (p', _) -> self#pattern p' | _ -> super#pattern p
      end
    in
    let f = function
      | { pparam_desc = Pparam_val (label, default, pat); _ } ->
          let arg_label =
            match (label, default) with Optional name, Some _ -> Labelled name | _ -> label
          in
          Some (arg_label, pat2expr (strip_constraints#pattern pat))
      | { pparam_desc = Pparam_newtype _; _ } -> None
    in
    (* The wrapper's [?label] is the tensor label every [O] operation takes. A binding's own
       parameter labelled [label] would be a second one that shadows it: a caller's [~label] fills
       the wrapper's and is dropped, or the forwarded call fails to type-check on the wrapper rather
       than on the user's code (gh-ocannl-2755). Adopting the binding's parameter instead would
       force the wrapper's [string list option] onto whatever type the binding gave it. *)
    let label_clash =
      List.find declared ~f:(function
        | { pparam_desc = Pparam_val ((Labelled "label" | Optional "label"), _, _); _ } -> true
        | _ -> false)
    in
    match label_clash with
    | Some { pparam_loc = loc; _ } ->
        let pvb_expr =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "%%%%extend_dsls: %s declares a parameter labelled label, which its O wrapper adds \
                itself as ?label (the tensor label); rename the parameter"
               (Stdlib.Format.asprintf "%a" Pprintast.pattern binding.pvb_pat)
        in
        { binding with pvb_expr }
    | None ->
        let args = List.filter_map params ~f in
        let body =
          Ast_helper.Exp.apply ~loc (pat2expr binding.pvb_pat)
            (args @ [ (Optional "label", [%expr label]); (Nolabel, [%expr ()]) ])
        in
        let pvb_expr =
          {
            binding.pvb_expr with
            pexp_desc = Pexp_function (label_p :: params, None, Pfunction_body body);
          }
        in
        { binding with pvb_expr }
  in
  let items_for_dsl dsl_name =
    let item_bindings, op_item_bindings =
      List.unzip
      @@ List.concat_map str_items ~f:(function
        | { pstr_desc = Pstr_value (Nonrecursive, bindings); pstr_loc = loc; _ } ->
            List.map bindings ~f:(fun binding ->
                let declared = declared_params binding.pvb_expr in
                let params, binding = transform_dsl_binding ~loc ~dsl_name binding in
                let op_binding = transform_op_binding ~declared params binding in
                (binding, op_binding))
        | { pstr_loc = loc; _ } ->
            let pat = Ast_helper.Pat.var ~loc { txt = "syntax_error"; loc } in
            let v =
              Ast_builder.Default.pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "ppx_extend_dsls: currently only non-recursive value bindings are supported"
            in
            [ (Ast_helper.Vb.mk ~loc pat v, Ast_helper.Vb.mk ~loc pat v) ])
    in
    let item = { pstr_desc = Pstr_value (Nonrecursive, item_bindings); pstr_loc } in
    let op_item = { pstr_desc = Pstr_value (Nonrecursive, op_item_bindings); pstr_loc } in
    (item, op_item)
  in
  let loc = pstr_loc in
  let item_TDSL, op_item_TDSL = items_for_dsl "TDSL" in
  let item_NTDSL, op_item_NTDSL = items_for_dsl "NTDSL" in
  [%stri
    module DSL_modules = struct
      module Ir = Ir
      module Shape = Shape
      module Tensor = Tensor

      module TDSL = struct
        include TDSL

        [%%i item_TDSL]

        module O = struct
          include TDSL.O

          [%%i op_item_TDSL]
        end
      end

      module NTDSL = struct
        include NTDSL

        [%%i item_NTDSL]

        module O = struct
          include NTDSL.O

          [%%i op_item_NTDSL]
        end
      end
    end]
