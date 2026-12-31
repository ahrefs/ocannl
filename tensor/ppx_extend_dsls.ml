open Base
open Ppxlib
open Ppx_shared

(* Helper to transform a structure item by opening the DSL operators *)
let transform_dsl_binding ~loc ~dsl_name binding =
  let transform_expr expr =
    let vbs, result =
      Ppx_op.translate ~dsl_name ~bind_vbs_under_open:false
      @@ add_module_qualifier_to_applied_function ~target:(`Extension dsl_name)
           ~is_primitive:is_op_primitive
      @@ mark_own_names expr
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

let fresh_ident ~avoid base =
  if not (Hash_set.mem avoid base) then (
    Hash_set.add avoid base;
    base)
  else
    let rec loop n =
      let cand = Printf.sprintf "%s_%d" base n in
      if Hash_set.mem avoid cand then loop (n + 1)
      else (
        Hash_set.add avoid cand;
        cand)
    in
    loop 0

(* Module-level expansion: create module bindings for TDSL and NTDSL. *)
let str_expander ~loc:pstr_loc ~path:_ str_items =
  let find_reserved_label_clash declared =
    List.find_map declared ~f:(function
      | { pparam_desc = Pparam_val ((Labelled "label" | Optional "label"), _, _); pparam_loc; _ } ->
          Some ("label", pparam_loc)
      | {
          pparam_desc = Pparam_val ((Labelled "node_label" | Optional "node_label"), _, _);
          pparam_loc;
          _;
        } ->
          Some ("node_label", pparam_loc)
      | _ -> None)
  in
  let transform_op_binding ~declared ~callees_mod_name ~alias_name params binding =
    let loc = binding.pvb_loc in
    (* Collect every identifier bound or referenced in [params] (including [as] aliases and default
       expressions) so generated [?label]/[?node_label] binders never capture user names. *)
    let local_avoid = Hash_set.create (module String) in
    List.iter params ~f:(collect_idents_visitor local_avoid)#function_param;
    let label_var = fresh_ident ~avoid:local_avoid "label" in
    let node_label_var = fresh_ident ~avoid:local_avoid "node_label" in
    let label_p =
      {
        pparam_loc = loc;
        pparam_desc = Pparam_val (Optional "label", None, Ast_builder.Default.pvar ~loc label_var);
      }
    in
    let node_label_p =
      {
        pparam_loc = loc;
        pparam_desc =
          Pparam_val (Optional "node_label", None, Ast_builder.Default.pvar ~loc node_label_var);
      }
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
    (* The wrapper's [?label] and [?node_label] are the tensor labels every [O] operation takes. A
       binding's own parameter with either name would be a second one that shadows it: a caller's
       argument fills the wrapper's and is dropped, or the forwarded call fails to type-check on the
       wrapper rather than on the user's code (gh-ocannl-2755, gh-ocannl-2846). *)
    match find_reserved_label_clash declared with
    | Some ("label", loc) ->
        let pvb_expr =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "%%%%extend_dsls: %s declares a parameter labelled label, which its O wrapper adds \
                itself as ?label (the tensor label); rename the parameter"
               (Stdlib.Format.asprintf "%a" Pprintast.pattern binding.pvb_pat)
        in
        (None, { binding with pvb_expr })
    | Some ("node_label", loc) ->
        let pvb_expr =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "%%%%extend_dsls: %s declares a parameter labelled node_label, which its O wrapper \
                adds itself as ?node_label (the inherited tensor label); rename the parameter"
               (Stdlib.Format.asprintf "%a" Pprintast.pattern binding.pvb_pat)
        in
        (None, { binding with pvb_expr })
    | Some _ | None ->
        let args = List.filter_map params ~f in
        let forwarded_args =
          args
          @ [
              (Optional "label", Ast_builder.Default.evar ~loc label_var);
              (Optional "node_label", Ast_builder.Default.evar ~loc node_label_var);
              (Nolabel, [%expr ()]);
            ]
        in
        (* Bind the outer DSL function in a private qualified module ahead of [include
           TDSL.O]/[include NTDSL.O] so overriding a recognized primitive such as [relu] calls the
           new outer binding, and inherited value bindings from chained [%%extend_dsls] or user
           parameter names cannot shadow the callee. *)
        let alias_vb =
          Ast_helper.Vb.mk ~loc
            (Ast_builder.Default.pvar ~loc alias_name)
            (pat2expr binding.pvb_pat)
        in
        let body =
          Ast_helper.Exp.apply ~loc
            (Ast_builder.Default.pexp_ident ~loc
               { txt = Ldot (Lident callees_mod_name, alias_name); loc })
            forwarded_args
        in
        let pvb_expr =
          {
            binding.pvb_expr with
            pexp_desc = Pexp_function (label_p :: node_label_p :: params, None, Pfunction_body body);
          }
        in
        (Some alias_vb, { binding with pvb_expr })
  in
  let items_for_dsl dsl_name =
    let alias_avoid = Hash_set.create (module String) in
    (collect_idents_visitor alias_avoid)#structure str_items;
    let callees_mod_name = fresh_ident ~avoid:alias_avoid "Ocannl_ext_callees" in
    let next_alias = ref 0 in
    let results =
      List.concat_map str_items ~f:(function
        | { pstr_desc = Pstr_value (Nonrecursive, bindings); pstr_loc = loc; _ } ->
            List.map bindings ~f:(fun binding ->
                let declared = declared_params binding.pvb_expr in
                let params, binding = transform_dsl_binding ~loc ~dsl_name binding in
                let idx = !next_alias in
                Int.incr next_alias;
                let alias_name = Printf.sprintf "ext_%d" idx in
                let alias_vb, op_binding =
                  transform_op_binding ~declared ~callees_mod_name ~alias_name params binding
                in
                (binding, alias_vb, op_binding))
        | { pstr_loc = loc; _ } ->
            let pat = Ast_helper.Pat.var ~loc { txt = "syntax_error"; loc } in
            let v =
              Ast_builder.Default.pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "ppx_extend_dsls: currently only non-recursive value bindings are supported"
            in
            [ (Ast_helper.Vb.mk ~loc pat v, None, Ast_helper.Vb.mk ~loc pat v) ])
    in
    let item_bindings = List.map results ~f:(fun (b, _, _) -> b) in
    let alias_bindings = List.filter_map results ~f:(fun (_, a, _) -> a) in
    let op_item_bindings = List.map results ~f:(fun (_, _, o) -> o) in
    let item = { pstr_desc = Pstr_value (Nonrecursive, item_bindings); pstr_loc } in
    let op_item = { pstr_desc = Pstr_value (Nonrecursive, op_item_bindings); pstr_loc } in
    let o_items =
      let loc = pstr_loc in
      let include_o =
        Ast_helper.Str.include_ ~loc
          (Ast_helper.Incl.mk ~loc
             (Ast_helper.Mod.ident ~loc { txt = Ldot (Lident dsl_name, "O"); loc }))
      in
      let alias_open =
        match alias_bindings with
        | [] -> []
        | vbs ->
            let alias_item = { pstr_desc = Pstr_value (Nonrecursive, vbs); pstr_loc } in
            let callees_mb =
              Ast_helper.Mb.mk ~loc
                { txt = Some callees_mod_name; loc }
                (Ast_helper.Mod.structure ~loc [ alias_item ])
            in
            [
              Ast_helper.Str.open_ ~loc
                (Ast_helper.Opn.mk ~loc
                   (Ast_helper.Mod.structure ~loc [ Ast_helper.Str.module_ ~loc callees_mb ]));
            ]
      in
      alias_open @ [ include_o; op_item ]
    in
    (item, o_items)
  in
  let loc = pstr_loc in
  let item_TDSL, o_items_TDSL = items_for_dsl "TDSL" in
  let item_NTDSL, o_items_NTDSL = items_for_dsl "NTDSL" in
  let o_mod items = Ast_helper.Mod.structure ~loc items in
  (* The definitions are not recursive, so [TDSL] is the module from before the extension in both
     copies of them (gh-ocannl-3272): the extended one takes that name after [NTDSL]. *)
  let avoid = Hash_set.create (module String) in
  (collect_idents_visitor avoid)#structure str_items;
  let extended = fresh_ident ~avoid "Ocannl_extended_tdsl" in
  let private_tdsl =
    [%str
      include TDSL

      [%%i item_TDSL]

      module O = [%m o_mod o_items_TDSL]]
    |> Ast_helper.Mod.structure ~loc
    |> Ast_helper.Mb.mk ~loc { txt = Some extended; loc }
    |> Ast_helper.Str.module_ ~loc
  in
  let extended_tdsl = Ast_helper.Mod.ident ~loc { txt = Lident extended; loc } in
  [%stri
    module DSL_modules = struct
      module Ir = Ir
      module Shape = Shape
      module Tensor = Tensor

      open struct
        [%%i private_tdsl]
      end

      module NTDSL = struct
        include NTDSL

        [%%i item_NTDSL]

        module O = [%m o_mod o_items_NTDSL]
      end

      module TDSL = [%m extended_tdsl]
    end]
