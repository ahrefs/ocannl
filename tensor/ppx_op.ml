open Base
open Ppxlib
open Ppx_shared
open Ppx_op_late
open Ppx_op_scheme

let dsl_path dsl_name field = Ldot (Lident dsl_name, field)

let dsl_fn ~loc dsl_name field =
  Ast_builder.Default.pexp_ident ~loc { txt = dsl_path dsl_name field; loc }

let dsl_open_o ~loc dsl_name expr =
  let popen_expr = Ast_helper.Mod.ident ~loc { txt = dsl_path dsl_name "O"; loc } in
  Ast_helper.Exp.open_ ~loc
    (Ast_builder.Default.open_infos ~loc ~expr:popen_expr ~override:Override)
    expr

(* The value of an inline declaration whose initializer is a constant: a float or integer literal,
   or the float or integer a [!.] or [!..] embeds. The declaration is then [param]'s constant fill,
   whose shape is inferred: [<dsl>.O.( !. )] would be a [Tensor.t] of its own shape, not the
   [Tensor.op_fun] an initializer must be. An embedding that the definition binds itself ([own]) is
   not the DSL's. *)
let constant_param_value ~own = function
  | { pexp_desc = Pexp_constant (Pconst_float _); _ } as value -> Some value
  | { pexp_desc = Pexp_constant (Pconst_integer (_, None)); _ } as int_val ->
      let loc = int_val.pexp_loc in
      Some [%expr Stdlib.Float.of_int [%e int_val]]
  | [%expr !.[%e? value]] when not (own "!.") -> Some value
  | [%expr !..[%e? int_val]] when not (own "!..") ->
      let loc = int_val.pexp_loc in
      Some [%expr Stdlib.Float.of_int [%e int_val]]
  | _ -> None

(* Refuses each [!% e] that an initializer returns: [bits] is a [Tensor.t], never the
   [Tensor.op_fun] an initializer must be, and [param] has no constant fill of raw bits as it has of
   a float. An operand of the result ([source + !% e]) is a tensor, and stays. The body of a
   function is no result: one of [Tensor.op_fun]'s type may return the bits. A constrained result is
   left to OCaml, which reports it against the user's own type. *)
let rec refuse_bits_initializer ~decl e =
  let refuse = refuse_bits_initializer ~decl in
  let refuse_cases = List.map ~f:(fun case -> { case with pc_rhs = refuse case.pc_rhs }) in
  let desc =
    match e.pexp_desc with
    | Pexp_apply ([%expr ( !% )], [ (Nolabel, _) ]) ->
        (Ast_builder.Default.pexp_extension ~loc:e.pexp_loc
        @@ Location.error_extensionf ~loc:e.pexp_loc
             "ppx_ocannl %%op: !%% embeds raw bits as a tensor and cannot initialize the inline \
              declaration { %s }. Embed a number with !. (a float) or !.. (an integer)"
             decl)
          .pexp_desc
    | Pexp_let (recflag, bindings, body) -> Pexp_let (recflag, bindings, refuse body)
    | Pexp_letmodule (name, module_expr, body) -> Pexp_letmodule (name, module_expr, refuse body)
    | Pexp_letexception (constructor, body) -> Pexp_letexception (constructor, refuse body)
    | Pexp_open (decl, body) -> Pexp_open (decl, refuse body)
    | Pexp_sequence (first, body) -> Pexp_sequence (first, refuse body)
    | Pexp_ifthenelse (cond, then_, else_) ->
        Pexp_ifthenelse (cond, refuse then_, Option.map else_ ~f:refuse)
    | Pexp_match (scrutinee, cases) -> Pexp_match (scrutinee, refuse_cases cases)
    | Pexp_try (body, cases) -> Pexp_try (refuse body, refuse_cases cases)
    | desc -> desc
  in
  { e with pexp_desc = desc }

let make_p ~dsl_name ~opt_label ~late ~loc ?is_primitive ?value ?values ?param_init ~extra_args name
    =
  let guard = guard_late ~late ~decl:name.txt in
  let param_init = Option.map param_init ~f:guard in
  let extra_args = List.map extra_args ~f:(fun (label, value) -> (label, guard value)) in
  let more_label = match opt_label with Some more_label -> more_label | None -> [%expr None] in
  let value = match value with Some c -> [%expr Some [%e guard c]] | None -> [%expr None] in
  let values = match values with Some c -> [%expr Some [%e c]] | None -> [%expr None] in
  let param_init =
    match param_init with
    | Some c ->
        [%expr
          Some
            [%e
              add_module_qualifier_to_applied_function ~module_name:"NTDSL" ?is_primitive
                ~shadows_dsl:(List.Assoc.mem late ~equal:String.equal)
                c]]
    | None -> [%expr None]
  in
  let extra_args =
    List.map extra_args ~f:(fun (label, value) ->
        match label.txt with
        | Lident "o" -> (Labelled "output_dims", value)
        | Lident "i" -> (Labelled "input_dims", value)
        | Lident "b" -> (Labelled "batch_dims", value)
        | Lident arg_name -> (Labelled arg_name, value)
        | _ ->
            ( Labelled "syntax_error",
              Ast_builder.Default.pexp_extension ~loc:label.loc
              @@ Location.error_extensionf ~loc:label.loc
                   "inline-definition fields must be simple identifiers" ))
  in
  let name = Ast_helper.Exp.constant ~loc (Ast_helper.Const.string ~loc:name.loc name.txt) in
  let param_op = dsl_fn ~loc dsl_name "param" in
  let base_expr =
    [%expr
      [%e param_op] ?more_label:[%e more_label] ?value:[%e value] ?values:[%e values]
        ?param_init:[%e param_init] [%e name]]
  in
  let with_extra_args =
    if List.is_empty extra_args then base_expr else Ast_helper.Exp.apply ~loc base_expr extra_args
  in
  [%expr [%e with_extra_args] ()]

let make_vb ~dsl_name ~opt_label ~late ?is_primitive ?value ?param_init ~extra_args ~loc name =
  let pat = Ast_helper.Pat.var ~loc:name.loc name in
  let v =
    make_p ~dsl_name ~opt_label ~late ~loc ?is_primitive ?value ?param_init ~extra_args name
  in
  let vb = Ast_helper.Vb.mk ~loc pat v in
  (pat, vb)

let make_vb_nd ~dsl_name ~opt_label ~late ~init_nd ~extra_args ~loc name =
  let pat = Ast_helper.Pat.var ~loc:name.loc name in
  let values, batch_dims, output_dims, input_dims = ndarray_constant init_nd in
  let v =
    if not @@ List.is_empty batch_dims then
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl param cannot have batch dims: define a constant or remove the array syntax."
    else
      (* Threads tensor-literal axis labels through to <kind>_axes when present. *)
      let input_name, input_expr = axes_or_dims_named ~loc ~kind:"input" input_dims in
      let output_name, output_expr = axes_or_dims_named ~loc ~kind:"output" output_dims in
      let extra_args =
        ({ txt = Lident input_name; loc }, input_expr)
        :: ({ txt = Lident output_name; loc }, output_expr)
        :: extra_args
      in
      make_p ~dsl_name ~opt_label ~late ~loc ~values ~extra_args name
  in
  let vb = Ast_helper.Vb.mk ~loc pat v in
  (pat, vb)

(* First-leaf heuristic for disambiguating numeric tensor literals (ndarray constants) from block
   tensor literals (stacking): if the first leaf reached by descending through tuples, lists, and
   arrays is a numeric constant, the whole literal is an ndarray constant; otherwise it is a block
   tensor whose components are tensor expressions. *)
let rec is_ndarray_constant_expr expr =
  match expr with
  | [%expr [%e? _] :: [%e? _]] -> (
      match collect_list [] expr with e :: _ -> is_ndarray_constant_expr e | [] -> true)
  | [%expr []] | [%expr [||]] -> true
  | _ -> (
      match expr.pexp_desc with
      | Pexp_constant (Pconst_float _) | Pexp_constant (Pconst_integer _) -> true
      (* Descend through axis-basis annotations, e.g. [((1., 2., 3.) : features)], so numeric
         literals carrying a dimension-basis tag stay on the ndarray path rather than being read as
         a stack. *)
      | Pexp_constraint (e, _) -> is_ndarray_constant_expr e
      | Pexp_tuple (e :: _) | Pexp_array (e :: _) -> is_ndarray_constant_expr e
      | _ -> false)

(* The components of a block tensor, and the operands of a concat, are let-bound to this prefix and
   their position where they can have an effect, so that their tensors are created in source order
   ([in_source_order], gh-ocannl-1869), which lengthens the prefix where a component already
   mentions such a name -- a nested literal's bindings, or a variable of the user's. *)
let component_prefix = "__op_component"

(* Desugars a block tensor literal into a call to the named [stack] operation (which composes
   [einsum1] unsqueeze + [concat] along a fresh leading axis). [axis_kind] selects the axis the new
   dimension is inserted into: list -> output, array -> batch, top-level tuple -> input. *)
type label_expr = String_list of expression | Node_label of expression

let label_opt_arg ~loc = function
  | None -> (Optional "label", [%expr None])
  | Some (String_list e) -> (Optional "label", [%expr Some [%e e]])
  | Some (Node_label e) -> (Optional "node_label", [%expr Some [%e e]])

let apply_label_arg ~loc fn label =
  Ast_builder.Default.pexp_apply ~loc fn [ label_opt_arg ~loc label ]

let apply_label_args ~loc fn label args =
  Ast_builder.Default.pexp_apply ~loc fn (label_opt_arg ~loc label :: args)

let ndarray_op_with_label ?label ~ndarray_fn expr =
  match label with
  | None -> ndarray_op ~ndarray_fn expr
  | Some (String_list label) -> ndarray_op ~label ~ndarray_fn expr
  | Some (Node_label node_label) -> ndarray_op ~node_label ~ndarray_fn expr

let translate_block_tensor ~loc ~dsl_name ~loop ~label axis_kind elems =
  match elems with
  | [] ->
      ( no_vbs,
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc
             "ppx_ocannl %%op: block tensor requires at least one component" )
  | _ ->
      let vbss, translated = List.unzip (List.map elems ~f:loop) in
      let axis_expr =
        match axis_kind with
        | `Output -> [%expr `Output]
        | `Input -> [%expr `Input]
        | `Batch -> [%expr `Batch]
      in
      let stack_call = apply_label_arg ~loc (dsl_o_op ~loc ~dsl_name "stack") label in
      ( reduce_vbss vbss,
        in_source_order ~loc ~prefix:component_prefix translated ~f:(fun components ->
            [%expr
              [%e stack_call] [%e axis_expr] [%e Ast_builder.Default.pexp_array ~loc components]])
      )

let tensor_operand_op_names = Ppx_op_scheme.tensor_operand_op_names

(* The shared primitive tables also serve [%cd]. Restrict their [%op] entries to names [Make_DSL.O]
   binds; the other alphabetic names remain ordinary OCaml functions. Pinned against [Make_DSL.O]
   and the shared primitive tables by [test/operations/ppx_dsl_operators.ml]. *)
let op_primitive_names =
  [
    "+";
    "-";
    "*";
    "<";
    "<=";
    "=";
    "<>";
    "add";
    "sub";
    "mul";
    "div";
    "lt";
    "le";
    "eq";
    "ne";
    "relu";
    "sat01";
    "exp";
    "log";
    "exp2";
    "log2";
    "sin";
    "cos";
    "sqrt";
    "recip";
    "recip_sqrt";
    "neg";
    "tanh";
    "not";
    "uint4x32_to_prec_uniform1";
    "where";
    "fma";
  ]

let op_primitives = Hash_set.of_list (module String) op_primitive_names
let is_op_primitive name = is_primitive_op name && Hash_set.mem op_primitives name

(* Whether the [O] of a DSL binds [name]. *)
let bound_by_dsl_o name =
  Hashtbl.mem operators name || is_op_primitive name
  || List.mem (unmapped_operators @ dsl_function_names) name ~equal:String.equal

(* A pipeline can supply the last argument to a partial application. Both application arms classify
   the same source head, before translation adds labels or site wrappers. *)
let rec is_dsl_application_head fn =
  is_named_spec_function fn
  ||
  match fn.pexp_desc with
  | Pexp_ident { txt = Lident op_ident; _ } -> is_op_primitive op_ident || is_operator op_ident
  | Pexp_apply (head, _) | Pexp_constraint (head, _) -> is_dsl_application_head head
  | _ -> false

(* Uncurried syntax accepts the same constrained identifier heads as curried calls. Keep the
   original expression in the expansion so its annotations still type-check. *)
let rec is_uncurried_op table fn =
  match fn.pexp_desc with
  | Pexp_ident { txt = Lident name; _ } -> is_op_primitive name && Hashtbl.mem table name
  | Pexp_constraint (inner, _) -> is_uncurried_op table inner
  | _ -> false

let concat_fn ~loc ~dsl_name = dsl_o_op ~loc ~dsl_name (snd Einsum_parser.concat_operator_function)

(* Positional arguments are counted independently of labels, for calls and pipelines alike. *)
let concat_rhses_position fn args =
  match fn.pexp_desc with
  | Pexp_ident { txt = Lident name; _ }
    when List.mem Einsum_parser.concat_spec_functions name ~equal:String.equal ->
      List.filter_mapi args ~f:(fun i (label, _) ->
          match label with Nolabel -> Some i | _ -> None)
      |> fun positions -> List.nth positions 1
  | _ -> None

let rec translate ~dsl_name ~is_toplevel ?(in_block = false) ?scheme_name ~opt_label ~late ?label
    expr =
  let loc = expr.pexp_loc in
  let loop = translate ~dsl_name ~is_toplevel:false ~opt_label ~late in
  (* Payloads and application arguments keep OCaml tuple grouping, including nested tuples. *)
  let rec loop_grouping ?label expr =
    match expr.pexp_desc with
    | Pexp_constraint (inner, typ) when Option.is_some (tuple_arity inner) ->
        let vbs, inner = loop_grouping ?label inner in
        (vbs, { expr with pexp_desc = Pexp_constraint (inner, typ) })
    | Pexp_tuple elems ->
        let vbss, elems = List.unzip (List.map elems ~f:(loop_grouping ?label)) in
        (reduce_vbss vbss, { expr with pexp_desc = Pexp_tuple elems })
    | _ -> loop ?label expr
  in
  let preserve_ocaml expr =
    let preserve =
      object
        inherit Ast_traverse.map as super

        method! expression expr =
          match expr.pexp_desc with
          | Pexp_extension ({ txt = "oc"; _ }, _) -> snd (loop expr)
          (* An explicit nested quotation owns its contents and escapes. *)
          | Pexp_extension _ -> expr
          | _ -> super#expression expr
      end
    in
    (no_vbs, preserve#expression expr)
  in
  let loop_rhses expr =
    match expr.pexp_desc with
    | Pexp_array elems ->
        let vbss, elems = List.unzip (List.map elems ~f:loop_grouping) in
        ( reduce_vbss vbss,
          in_source_order ~loc:expr.pexp_loc ~prefix:component_prefix elems ~f:(fun elems ->
              { expr with pexp_desc = Pexp_array elems }) )
    | _ -> preserve_ocaml expr
  in
  (* [loop] below a binder of the body: [construct] binds the names of [pat] there. *)
  let loop_under construct pat =
    translate ~dsl_name ~is_toplevel:false ~opt_label ~late:(late_binder ~late construct pat)
  in
  (* Block-element loop: like [loop] but flags that the immediate sub-expression sits in
     block-tensor element position, so a bare tuple there denotes an input-axis stack (not OCaml
     tuple grouping). Used only for the operands of a block-tensor stack. *)
  let block_loop = translate ~dsl_name ~is_toplevel:false ~in_block:true ~opt_label ~late in
  let dsl_fn = dsl_fn ~loc dsl_name in
  (* Whether the definition binds [name] around this expression. *)
  let own name = List.Assoc.mem late ~equal:String.equal name in
  (* A named einsum form that the definition binds is a function like any other: its string is no
     spec (gh-ocannl-3218). *)
  let rec mark_own_form fn =
    match fn.pexp_desc with
    | Pexp_ident { txt = Lident name; _ } when is_named_spec_function fn && own name ->
        mark_own_name fn
    | Pexp_apply (head, args) -> { fn with pexp_desc = Pexp_apply (mark_own_form head, args) }
    | Pexp_constraint (head, typ) ->
        { fn with pexp_desc = Pexp_constraint (mark_own_form head, typ) }
    | _ -> fn
  in
  match expr with
  (* %oc anti-quotation: preserve the expression without transformation *)
  | [%expr [%oc [%e? oc_expr]]] -> (no_vbs, oc_expr)
  | { pexp_desc = Pexp_extension ({ txt = "oc"; _ }, _); _ } ->
      ( no_vbs,
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc "%%oc expects a single expression" )
  (* The arms below replace these operators by the DSL's: one that the definition binds is called as
     written instead, like a function of any other name (gh-ocannl-3223). *)
  | { pexp_desc = Pexp_apply (op, args); _ } when Option.exists (replaced_operator expr) ~f:own ->
      loop ?label { expr with pexp_desc = Pexp_apply (mark_own_name op, args) }
  (* A numeric literal; a type annotation [(2.0 : rgb)] (a bare type constructor name) sets the
     output dimension basis (semantic tag) of its size-1 axis. A bare integer or bits literal passes
     no [?label]. *)
  | _ when Option.is_some (recognize_numeric_literal expr) ->
      let kind, value, axis_basis = Option.value_exn (recognize_numeric_literal expr) in
      let fn, value =
        match kind with
        | Float_literal -> (dsl_fn "number", value)
        | Bits_literal -> (dsl_fn "bits", value)
        | Int_literal -> (dsl_fn "number", [%expr Stdlib.Float.of_int [%e value]])
      in
      let label_arg =
        match (kind, axis_basis) with
        | (Bits_literal | Int_literal), None -> []
        | _ -> [ label_opt_arg ~loc label ]
      in
      let axis_basis =
        Option.value_map axis_basis ~default:[] ~f:(fun axis -> [ (Labelled "axis_basis", axis) ])
      in
      ( no_vbs,
        Ast_builder.Default.pexp_apply ~loc fn (label_arg @ axis_basis @ [ (Nolabel, value) ]) )
  | _ when Option.is_some (recognize_einsum expr) -> (
      let form = Option.value_exn (recognize_einsum expr) in
      let capture_vbs, capture_dims = einsum_captures ~loc form in
      let labelled = [ label_opt_arg ~loc label ] in
      match form.operands with
      | Einsum_binary (expr1, expr2) ->
          let vbs1, e1 = loop expr1 in
          let vbs2, e2 = loop expr2 in
          ( reduce_vbss [ vbs1; vbs2; capture_vbs ],
            einsum_application ~loc ~dsl_name ~labelled ~capture_dims form [ e1; e2 ] )
      | Einsum_unary expr1 ->
          let vbs1, e1 = loop expr1 in
          ( reduce_vbss [ vbs1; capture_vbs ],
            einsum_application ~loc ~dsl_name ~labelled ~capture_dims form [ e1 ] ))
  | _ when Option.is_some (recognize_concat expr) ->
      let form = Option.value_exn (recognize_concat expr) in
      let capture_vbs, capture_dims =
        match form.concat_captures with
        | None -> (no_vbs, [])
        | Some (head, rest) ->
            let vbs, dims = collect_capture_labels ~loc ~spec:form.concat_spec head rest in
            (vbs, [ (Labelled "capture_dims", dims) ])
      in
      let vbss, rhses = List.unzip (List.map form.concat_rhses ~f:loop) in
      let spec = substitute_identifiers_in_einsum_spec ~loc:form.concat_spec_loc form.concat_spec in
      ( reduce_vbss (vbss @ [ capture_vbs ]),
        in_source_order ~loc ~prefix:component_prefix rhses ~f:(fun rhses ->
            with_spec_source ~spec_str:form.concat_spec ~spec
              (Ast_helper.Exp.apply ~loc
                 (apply_label_arg ~loc (concat_fn ~loc ~dsl_name) label)
                 (capture_dims
                 @ [ (Nolabel, spec); (Nolabel, Ast_builder.Default.pexp_array ~loc rhses) ]))) )
  | { pexp_desc = Pexp_record ([], _); _ } ->
      (* Empty record - not a tensor definition *)
      (no_vbs, expr)
  | { pexp_desc = Pexp_record ((first_label, first_value) :: extra_args, None); _ }
    when Option.is_some (constant_param_value ~own first_value) -> (
      match first_label.txt with
      | Lident tensor_name ->
          let value = Option.value_exn (constant_param_value ~own first_value) in
          let name = { loc = first_label.loc; txt = tensor_name } in
          let pat, vb = make_vb ~dsl_name ~opt_label ~late ~value ~extra_args ~loc name in
          ([ vb ], pat2expr pat)
      | _ ->
          ( no_vbs,
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%op: record field label must be a simple identifier" ))
  | {
   pexp_desc =
     Pexp_record
       ( (first_label, (({ pexp_desc = Pexp_array _; _ } | [%expr [%e? _] :: [%e? _]]) as init_nd))
         :: extra_args,
         None );
   _;
  } -> (
      (* Record syntax with array/list initialization *)
      match first_label.txt with
      | Lident tensor_name ->
          let name = { loc = first_label.loc; txt = tensor_name } in
          let pat, vb = make_vb_nd ~dsl_name ~opt_label ~late ~init_nd ~extra_args ~loc name in
          (* Note: expect a type error if batch_dims exist or extra_args modify the shape *)
          ([ vb ], pat2expr pat)
      | _ ->
          ( no_vbs,
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%op: record field label must be a simple identifier" ))
  | { pexp_desc = Pexp_record ((first_label, first_value) :: extra_args, None); _ } -> (
      (* Record syntax for tensor definitions *)
      match first_label.txt with
      | Lident tensor_name ->
          (* Process the initialization expression *)
          let init_vbs, param_init =
            match first_value with
            | { pexp_desc = Pexp_ident { txt = Lident val_ident; _ }; _ }
              when String.equal val_ident tensor_name ->
                (no_vbs, None)
            | { pexp_desc = Pexp_extension ({ txt = "oc"; _ }, _); _ } -> (no_vbs, Some first_value)
            | _ ->
                (* An initializer is no schemed application, and [make_p] reads its applied function
                   to qualify it: not wrapped. *)
                let first_value =
                  refuse_bits_initializer ~decl:tensor_name
                    (mark_own_names
                       ~refuse_shadowed:(fun ~applied ~loc name ->
                         (* The last arm but one of this function applies these to a label. *)
                         if applied || is_op_primitive name || is_operator name then
                           refuse_shadowed_head ~late ~decl:tensor_name ~source:first_value ~loc
                             name
                         else None)
                       ~bound_by_dsl_o first_value)
                in
                let source =
                  qualify_primitive_application ~target:`Initializer ~is_primitive:is_op_primitive
                    first_value
                  |> Option.value ~default:first_value
                in
                let vbs, e = loop source in
                (vbs, Some (strip_at_site e))
          in
          let name = { loc = first_label.loc; txt = tensor_name } in
          let pat, vb =
            make_vb ~dsl_name ~opt_label ~late ~is_primitive:is_op_primitive ?param_init ~extra_args
              ~loc name
          in
          (* Combine with any bindings from the initialization *)
          let all_vbs = reduce_vbss [ init_vbs; [ vb ] ] in
          (all_vbs, pat2expr pat)
      | _ ->
          ( no_vbs,
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%op: record field label must be a simple identifier" ))
  (* List [a; b]: numeric first leaf -> ndarray constant; otherwise block tensor stacking along a
     new output axis. *)
  | [%expr [%e? _] :: [%e? _]] as list_expr ->
      if is_ndarray_constant_expr list_expr then
        (no_vbs, ndarray_op_with_label ?label ~ndarray_fn:(dsl_fn "ndarray") list_expr)
      else
        translate_block_tensor ~loc ~dsl_name ~loop:block_loop ~label `Output
          (collect_list [] list_expr)
  (* Array [|a; b|]: numeric first leaf -> ndarray constant; otherwise block tensor stacking along a
     new batch axis. *)
  | { pexp_desc = Pexp_array elems; _ } as arr_expr ->
      if is_ndarray_constant_expr arr_expr then
        (no_vbs, ndarray_op_with_label ?label ~ndarray_fn:(dsl_fn "ndarray") arr_expr)
      else translate_block_tensor ~loc ~dsl_name ~loop:block_loop ~label `Batch elems
  (* A tensor literal whose outermost axis container carries an axis-label annotation, e.g. [([ 1.;
     2.; 3. ] : rgb)] or [([| … |] : batch)]. *)
  | {
   pexp_desc = Pexp_constraint (({ pexp_desc = Pexp_array _; _ } | [%expr [%e? _] :: [%e? _]]), _);
   _;
  } ->
      (no_vbs, ndarray_op_with_label ?label ~ndarray_fn:(dsl_fn "ndarray") expr)
  | { pexp_desc = Pexp_constraint (inner, typ); _ } ->
      let inner = if opted_out expr then opt_out inner else inner in
      let vbs, inner =
        translate ~dsl_name ~is_toplevel ~in_block ?scheme_name ~opt_label ~late ?label inner
      in
      (vbs, { expr with pexp_desc = Pexp_constraint (inner, typ) })
  | [%expr !.[%e? expr1]] ->
      (* Hardcoding the patterns for (!.), (!..), and ( **. ) to avoid treating the constants as
         already tensors. *)
      (no_vbs, [%expr [%e dsl_o_op ~loc ~dsl_name "!."] [%e expr1]])
  | [%expr !..[%e? expr1]] -> (no_vbs, [%expr [%e dsl_o_op ~loc ~dsl_name "!.."] [%e expr1]])
  | { pexp_desc = Pexp_apply (([%expr ( !% )] as op), [ (Nolabel, bits) ]); _ } ->
      (* The operand is an [int64], not a tensor: translated, its [+] would take a [?label]
         (gh-ocannl-3172). *)
      let vbs, bits = preserve_ocaml bits in
      (vbs, Ast_builder.Default.pexp_apply ~loc (apply_label_arg ~loc op label) [ (Nolabel, bits) ])
  | [%expr [%e? base] **. [%e? exponent]] ->
      let vbs, base = loop base in
      let exponent =
        match exponent.pexp_desc with
        | Pexp_constant (Pconst_integer _) -> [%expr Stdlib.Float.of_int [%e exponent]]
        | Pexp_extension ({ txt = "oc"; _ }, _) -> snd (loop exponent)
        | _ -> exponent
      in
      ( vbs,
        apply_label_args ~loc (power_head ~loc ~dsl_name) label
          [ (Nolabel, base); (Nolabel, exponent) ] )
  (* 2+ tuple (a, b): numeric first leaf -> ndarray constant; otherwise block tensor stacking along
     a new input axis. Recognized at the top level, or in block-tensor element position (so that a
     tuple nested inside a list/array/tuple introduces an input axis, e.g. [(a, b); (c, d)]). Tuples
     used as operator argument grouping or function arguments are handled by the [Pexp_apply] arm
     below (which keeps their OCaml-tuple meaning), so they are unaffected. *)
  | { pexp_desc = Pexp_tuple elems; _ } when (is_toplevel || in_block) && List.length elems >= 2 ->
      if is_ndarray_constant_expr expr then
        (no_vbs, ndarray_op_with_label ?label ~ndarray_fn:(dsl_fn "ndarray") expr)
      else translate_block_tensor ~loc ~dsl_name ~loop:block_loop ~label `Input elems
  (* A constrained tuple is still an uncurried call. Keep the type check on the translated tuple,
     evaluating it once before passing its components to the curried DSL operation. The head
     (including its result-label expression) also stays outside the generated binders' scope. *)
  | [%expr [%e? op] [%e? { pexp_desc = Pexp_constraint _; _ } as arg]]
    when (is_uncurried_op binary_ops op && Option.equal Int.equal (tuple_arity arg) (Some 2))
         || (is_uncurried_op ternary_ops op && Option.equal Int.equal (tuple_arity arg) (Some 3)) ->
      let vbs, arg = loop_grouping arg in
      let head = apply_label_arg ~loc op label in
      let result =
        match tuple_arity arg with
        | Some 2 ->
            [%expr
              let __fn, (__a, __b) = ([%e head], [%e arg]) in
              __fn __a __b]
        | Some 3 ->
            [%expr
              let __fn, (__a, __b, __c) = ([%e head], [%e arg]) in
              __fn __a __b __c]
        | _ -> assert false
      in
      (vbs, result)
  (* The uncurried forms [op (a, b)] and [op (a, b, c)]: the call head is the operator alone, as in
     the curried form (gh-ocannl-1986). *)
  | [%expr [%e? op] ([%e? expr2], [%e? expr3])] when is_uncurried_op binary_ops op ->
      let e1 = apply_label_arg ~loc op label in
      let vbs2, e2 = loop expr2 in
      let vbs3, e3 = loop expr3 in
      (reduce_vbss [ vbs2; vbs3 ], [%expr [%e e1] [%e e2] [%e e3]])
  | [%expr [%e? op] ([%e? expr2], [%e? expr3], [%e? expr4])] when is_uncurried_op ternary_ops op ->
      let e1 = apply_label_arg ~loc op label in
      let vbs2, e2 = loop expr2 in
      let vbs3, e3 = loop expr3 in
      let vbs4, e4 = loop expr4 in
      (reduce_vbss [ vbs2; vbs3; vbs4 ], [%expr [%e e1] [%e e2] [%e e3] [%e e4]])
  | [%expr [%e? arg] |> [%e? fn]] ->
      (* TODO: this is a workaround for optional arguments spoiling type inference. We should
         consider removing ?label arguments from Make_DSL.O -- not sure what benefit we get from
         them. Then consider removing this case, but maybe not... *)
      (* The pipeline's function may already have arguments ([einsum1 "ab=>a"], [( + ) y]).
         Classify its source head before translation adds labels or site wrappers. *)
      let fn = mark_own_form fn in
      let operator = is_dsl_application_head fn in
      let vbs1, arg =
        match fn.pexp_desc with
        | Pexp_apply (head, args)
          when Option.equal Int.equal
                 (concat_rhses_position head (args @ [ (Nolabel, arg) ]))
                 (Some (List.length args)) ->
            loop_rhses arg
        | _ -> loop arg
      in
      let vbs2, fn = loop fn in
      let vbs = reduce_vbss [ vbs1; vbs2 ] in
      let x_var = make_fresh_ident fn "__x" in
      let app = [%expr [%e fn] [%e Ast_builder.Default.evar ~loc x_var]] in
      ( vbs,
        [%expr
          let [%p Ast_builder.Default.pvar ~loc x_var] = [%e arg] in
          [%e if operator then app else at_site ~loc app]] )
  | { pexp_desc = Pexp_apply (fn_expr, args); _ } ->
      let fn_expr = mark_own_form fn_expr in
      (* Smart application handling with unit-parameter heuristic: If there's a unit () argument,
         don't transform args before it *)
      let unit_position =
        List.find_mapi args ~f:(fun i (_, arg_expr) ->
            match arg_expr with [%expr ()] -> Some i | _ -> None)
      in
      let named_form = is_named_spec_function fn_expr in
      let rhses_position = concat_rhses_position fn_expr args in
      let vbs_fn, e_fn = loop ?label fn_expr in
      let vbs_args, processed_args =
        List.unzip
        @@ List.mapi args ~f:(fun i (arg_label, arg_expr) ->
            let capture_argument =
              named_form
              &&
              match arg_label with
              | Labelled "capture_dims" | Optional "capture_dims" -> true
              | _ -> false
            in
            match unit_position with
            | _ when capture_argument || Option.equal Int.equal rhses_position (Some i) ->
                let vbs, e =
                  if capture_argument then preserve_ocaml arg_expr else loop_rhses arg_expr
                in
                (vbs, (arg_label, e))
            | Some unit_pos when i < unit_pos ->
                (* Before unit: preserve as OCaml expression *)
                let vbs, e = preserve_ocaml arg_expr in
                (vbs, (arg_label, e))
            | _ ->
                let vbs, e = loop_grouping arg_expr in
                (vbs, (arg_label, e)))
      in
      let all_vbs = reduce_vbss (vbs_fn :: vbs_args) in
      (* A named einsum form's literal spec, which the translation leaves as written, reads
         identifiers as an operator's does (gh-ocannl-2060). *)
      let app =
        substitute_named_form_spec (Ast_builder.Default.pexp_apply ~loc e_fn processed_args)
      in
      (* A named einsum form is the DSL's operation spelled by name ([einsum1 "ab=>a" x] is [x ++
         "ab=>a"]): no scheme's application, and its own body applies none, so it is not wrapped
         either -- both spellings expand alike. *)
      let operator = is_dsl_application_head fn_expr in
      (all_vbs, if operator then app else at_site ~loc app)
  | { pexp_desc = Pexp_function (args, constr, body); _ } when is_toplevel -> (
      (* Check if there's a unit parameter or a labeled parameter with label "label" *)
      let rec find_unit acc = function
        | [] -> None
        | ({ pparam_desc = Pparam_val (Nolabel, _, [%pat? ()]); _ } as unit_param) :: rest ->
            Some (List.rev acc, unit_param, rest)
        | hd :: rest -> find_unit (hd :: acc) rest
      in
      let orig_body = function_body expr body in
      let labelled_tensor_evidence ?(body = orig_body) name =
        tensor_operand_evidence name body && not (rebinds name body)
      in
      (* The parameter labelled [label] is the [string list] that enriches the result's label,
         unless it is a tensor by the evidence above (gh-ocannl-1885, gh-ocannl-1987). Without [()],
         inline declarations cannot take it: they are created when the function is defined. *)
      let is_label_list ?(shadowed = []) ?body pat =
        match pat.ppat_desc with
        | Ppat_var { txt; _ } ->
            List.mem shadowed txt ~equal:String.equal || not (labelled_tensor_evidence ?body txt)
        | Ppat_constraint ({ ppat_desc = Ppat_var _; _ }, t) -> Option.is_none (annotated_kind t)
        | _ -> false
      in
      (* One result-label contribution, in either function stage. Strip an optional parameter's
         option annotation before reconstructing its value; report a wrong payload type at the
         parameter, as the no-unit arm has always done. *)
      let result_label_param ?(shadowed = []) = function
        | {
            pparam_desc = Pparam_val (((Labelled "label" | Optional "label") as l), default, pat);
            _;
          }
          when is_label_list ~shadowed pat ->
            let loc = pat.ppat_loc in
            let v =
              match pat.ppat_desc with
              | Ppat_constraint (pat, _) -> pat2expr pat
              | _ -> pat2expr pat
            in
            Some
              (match (l, default) with
              | Optional _, None ->
                  [%expr match [%e v] with Some label -> (label : string list) | None -> []]
              | _ -> [%expr ([%e v] : string list)])
        | _ -> None
      in
      (* Inline declarations retain their [string list option] form: required and defaulted
         parameters bind the list, an un-defaulted [?label] the option (gh-ocannl-1885). *)
      let rec find_label_param = function
        | [] -> None
        | { pparam_desc = Pparam_val (Optional "label", None, pat); _ } :: _ -> Some (pat2expr pat)
        | { pparam_desc = Pparam_val ((Labelled "label" | Optional "label"), _, pat); _ } :: _ ->
            let loc = pat.ppat_loc in
            Some [%expr Some [%e pat2expr pat]]
        | _ :: rest -> find_label_param rest
      in
      (* A [~binding_label] parameter stands for the binding's name in the result's label: a private
         core shared by several [%op] functions labels its result as the calling function would
         (gh-ocannl-2802). Inline declarations never take the binding's name, so they are
         unaffected. *)
      (* A tensor named [binding_label], by the evidence [is_label_list] reads, stays a tensor. A
         body operand is no evidence for a name a later parameter (or one in [shadowed]) binds
         again: the operand may read that one. *)
      let binding_label_param ?(shadowed = []) ?body params =
        List.find_mapi params ~f:(fun i -> function
          | { pparam_desc = Pparam_val (Labelled "binding_label", None, pat); _ }
            when is_label_list ?body
                   ~shadowed:(shadowed @ params_idents (List.drop params (i + 1)))
                   pat -> (
              let loc = pat.ppat_loc in
              match pat.ppat_desc with
              | Ppat_var { txt; _ } -> Some (i, txt, [%expr ([%e pat2expr pat] : string list)])
              | Ppat_constraint (({ ppat_desc = Ppat_var { txt; _ }; _ } as var), _) ->
                  Some (i, txt, [%expr ([%e pat2expr var] : string list)])
              | _ -> None)
          | _ -> None)
      in
      (* The label is read once the parameters up to its capture point are bound, so a later one of
         them rebinding its name would silently supply the label instead: refused. *)
      let rebinding_refusal params ~upto (i, name, _) =
        if
          List.mem
            (params_idents (List.sub params ~pos:(i + 1) ~len:(upto - i - 1)))
            name ~equal:String.equal
        then
          Some
            ( no_vbs,
              Ast_builder.Default.pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "ppx_ocannl %%op: a parameter after ~binding_label rebinds %s, which the \
                    result's label reads; rename one of them"
                   name )
        else None
      in
      (* A name absent from the source (including string tokens that einsum spec reconstruction can
         turn into identifiers), for a value captured before the body can shadow it. *)
      let fresh_name = make_fresh_ident expr in
      let refusal =
        match find_unit [] args with
        | Some (before_unit, _, after_unit) -> (
            match
              Option.bind
                (binding_label_param ~shadowed:(params_idents after_unit) before_unit)
                ~f:(rebinding_refusal before_unit ~upto:(List.length before_unit))
            with
            | Some _ as refusal -> refusal
            | None
              when Option.is_some (binding_label_param after_unit)
                   ||
                   match (after_unit, body) with
                   | [], Pfunction_body body ->
                       (* Evidence for a parameter of the returned function is read in its own body,
                          where its uses are not rebindings. *)
                       Option.exists (tail_function body) ~f:(fun (params, body) ->
                           Option.is_some (binding_label_param ~body params))
                   | _ -> false ->
                Some
                  ( no_vbs,
                    Ast_builder.Default.pexp_extension ~loc
                    @@ Location.error_extensionf ~loc
                         "ppx_ocannl %%op: a ~binding_label parameter must come before the unit \
                          parameter (), where the result's label is fixed" )
            | None -> None)
        | None ->
            Option.bind (binding_label_param args)
              ~f:(rebinding_refusal args ~upto:(List.length args))
      in
      match (refusal, find_unit [] args) with
      | Some refusal, _ -> refusal
      | None, Some (before_unit, unit_param, after_unit) ->
          (* With a unit parameter, always bind the collected inline definitions. Captures directly
             in this body are bound here too, since the unit function is their innermost function;
             those under the parameters after the unit are already bound per call. *)
          let opt_label = find_label_param before_unit in
          let binding_label =
            Option.map
              ~f:(fun (_, _, e) -> e)
              (binding_label_param ~shadowed:(params_idents after_unit) before_unit)
          in
          (* Capture the application label (and a [~binding_label]) at [()], before a body binder
             (or a parameter after [()]) can shadow it. Tensor-valued and ignored [label] parameters
             are not sources. *)
          let result_vbs, label =
            match
              ( List.find_map before_unit
                  ~f:(result_label_param ~shadowed:(params_idents after_unit)),
                binding_label )
            with
            | None, None -> ([], label)
            | application_label, _ -> (
                let application_label = Option.value application_label ~default:[%expr []] in
                let name = fresh_name "__ocannl_result_label" in
                match (binding_label, label) with
                | Some bl, _ ->
                    let value = [%expr Stdlib.List.append [%e bl] [%e application_label]] in
                    let vb = Ast_helper.Vb.mk ~loc (Ast_builder.Default.pvar ~loc name) value in
                    ([ vb ], Some (String_list (Ast_builder.Default.evar ~loc name)))
                | None, Some (Node_label nl) ->
                    let value =
                      [%expr
                        Ir.Tnode.Label.append [%e nl]
                          (Ir.Tnode.Label.of_list [%e application_label])]
                    in
                    let vb = Ast_helper.Vb.mk ~loc (Ast_builder.Default.pvar ~loc name) value in
                    ([ vb ], Some (Node_label (Ast_builder.Default.evar ~loc name)))
                | None, (None | Some (String_list _)) ->
                    let bl =
                      match label with
                      | Some (String_list e) -> e
                      | None | Some (Node_label _) -> [%expr []]
                    in
                    let value = [%expr Stdlib.List.append [%e bl] [%e application_label]] in
                    let vb = Ast_helper.Vb.mk ~loc (Ast_builder.Default.pvar ~loc name) value in
                    ([ vb ], Some (String_list (Ast_builder.Default.evar ~loc name))))
          in
          let vbs, inner_body =
            let body =
              match (after_unit, body) with
              | [], Pfunction_body body -> body
              | _ ->
                  {
                    expr with
                    pexp_desc = Pexp_function (after_unit, constr, body);
                    pexp_attributes = drop_attr_named no_scheme_attr expr.pexp_attributes;
                  }
            in
            let late = List.map (params_idents before_unit) ~f:(fun n -> (n, Before_unit)) @ late in
            (* The function the closure returns gets its scheme, traced when the closure is
               built. *)
            let body =
              if opted_out expr || not (String.equal dsl_name "TDSL") then body
              else mark_tail ~name:(default_scheme_name ~loc ?name:scheme_name ()) body
            in
            translate ~dsl_name ~is_toplevel:false ~opt_label ~late ?label body
          in
          let inner_body = let_opt ~loc (result_vbs @ vbs) inner_body in
          ( no_vbs,
            {
              expr with
              pexp_desc =
                Pexp_function (before_unit @ [ unit_param ], constr, Pfunction_body inner_body);
              pexp_attributes = drop_attr_named no_scheme_attr expr.pexp_attributes;
            } )
      | None, None -> (
          (* No unit parameter, everything is "after_unit": each tensor parameter is a label source.
             An optional one is not (gh-ocannl-1787): [?x] is an option in the body, never a tensor,
             and a defaulted one is configuration ([?(stride = 2)]). A labelled one is by the
             evidence [tensor_params] asks for -- a [Tensor.t] annotation, or a direct operand use
             (gh-ocannl-1885): read as a tensor, [~hid_dim] failed to type-check at the parameter
             ("not a record type"), with nothing naming the missing [()]. *)
          let late = List.map (params_idents args) ~f:(fun n -> (n, No_unit)) @ late in
          let loop = translate ~dsl_name ~is_toplevel:false ~opt_label ~late in
          (* The result's label is read where the result is built, inside the body, so a
             [~binding_label] is captured under a fresh name on entry, before a body binder can
             shadow it. *)
          let binding_label_capture =
            Option.map (binding_label_param args) ~f:(fun (_, _, value) ->
                let name = fresh_name "__ocannl_binding_label" in
                ( Ast_helper.Vb.mk ~loc (Ast_builder.Default.pvar ~loc name) value,
                  Ast_builder.Default.evar ~loc name ))
          in
          let labels =
            Option.to_list
              (Option.first_some
                 (Option.map binding_label_capture ~f:(fun (_, e) -> String_list e))
                 label)
            @ List.filter_map args ~f:(fun arg ->
                match result_label_param arg with
                | Some e -> Some (String_list e)
                | None -> (
                    match arg with
                    | { pparam_desc = Pparam_val (Optional _, _, _); _ } -> None
                    (* An annotation other than [Tensor.t]: an option-valued tensor, which may be
                       absent, or a non-tensor (gh-ocannl-1792) -- not a label source. *)
                    | {
                     pparam_desc = Pparam_val (_, _, { ppat_desc = Ppat_constraint (_, t); _ });
                     _;
                    }
                      when match annotated_kind t with Some Required -> false | _ -> true ->
                        None
                    | {
                     pparam_desc = Pparam_val (Labelled _, _, { ppat_desc = Ppat_var { txt; _ }; _ });
                     _;
                    }
                      when not (labelled_tensor_evidence txt) ->
                        None
                    | { pparam_desc = Pparam_val (_, _, pat); _ } ->
                        let loc = pat.ppat_loc in
                        Some (Node_label [%expr [%e pat2expr pat].Tensor.value.Ir.Tnode.label])
                    | _ -> None))
          in
          let label_locs =
            List.map labels ~f:(function String_list l | Node_label l -> l.pexp_loc)
          in
          let label_starts = List.map label_locs ~f:(fun l -> l.loc_start) in
          let label_ends = List.map label_locs ~f:(fun l -> l.loc_end) in
          let label_loc =
            if List.is_empty labels then loc
            else
              Location.
                {
                  loc_start = List.reduce_exn label_starts ~f:min_pos;
                  loc_end = List.reduce_exn label_ends ~f:max_pos;
                  loc_ghost = false;
                }
          in
          let has_node_label =
            List.exists labels ~f:(function Node_label _ -> true | String_list _ -> false)
          in
          let label =
            let loc = label_loc in
            if has_node_label then
              let elems =
                List.map labels ~f:(function
                  | Node_label e -> e
                  | String_list e ->
                      let loc = e.pexp_loc in
                      [%expr Ir.Tnode.Label.of_list [%e e]])
              in
              Node_label [%expr Ir.Tnode.Label.concat [%e Ast_builder.Default.elist ~loc elems]]
            else
              let elems = List.map labels ~f:(function String_list e | Node_label e -> e) in
              String_list [%expr Stdlib.List.concat [%e Ast_builder.Default.elist ~loc elems]]
          in
          let vbs, body =
            match body with
            | Pfunction_body body ->
                let vbs, body = loop ~label body in
                let vbs, body = bind_captures ~loc vbs body in
                (vbs, Pfunction_body body)
            | Pfunction_cases (cases, loc, attrs) ->
                let vbs, cases =
                  List.unzip
                  @@ List.map cases ~f:(fun ({ pc_lhs; pc_rhs; _ } as c) ->
                      (* Not [loop_under]: [late] here holds the parameters too. *)
                      let loop =
                        translate ~dsl_name ~is_toplevel:false ~opt_label
                          ~late:(late_binder ~late "function case" pc_lhs)
                      in
                      let vbs, pc_rhs = loop ~label pc_rhs in
                      let vbs, pc_rhs = bind_captures ~loc vbs pc_rhs in
                      (vbs, { c with pc_rhs }))
                in
                (List.concat vbs, Pfunction_cases (cases, loc, attrs))
          in
          let body =
            match (binding_label_capture, body) with
            | None, _ -> body
            | Some (vb, _), Pfunction_body body ->
                Pfunction_body (Ast_helper.Exp.let_ ~loc Nonrecursive [ vb ] body)
            | Some (vb, _), (Pfunction_cases _ as cases) ->
                Pfunction_body
                  (Ast_helper.Exp.let_ ~loc Nonrecursive [ vb ]
                     (Ast_builder.Default.pexp_function ~loc [] None cases))
          in
          let fn = { expr with pexp_desc = Pexp_function (args, constr, body) } in
          match unlabelled_non_tensor ~own args orig_body with
          | Some error -> (no_vbs, error)
          | None ->
              let fn =
                match (expr.pexp_desc, String.equal dsl_name "TDSL" && not (opted_out expr)) with
                | Pexp_function (_ :: _, _, Pfunction_body orig_body), true -> (
                    match tensor_params args orig_body with
                    | Some params ->
                        wrap_schemed ~loc ~at_unit:false
                          ~name:(default_scheme_name ~loc ?name:scheme_name ())
                          ~params
                          {
                            fn with
                            pexp_attributes = drop_attr_named no_scheme_attr fn.pexp_attributes;
                          }
                    | None -> fn)
                | _ ->
                    { fn with pexp_attributes = drop_attr_named no_scheme_attr fn.pexp_attributes }
              in
              (vbs, fn)))
  | { pexp_desc = Pexp_function (args, constr, body); _ } -> (
      let orig_body = body in
      let scheme =
        match (schemed_name expr, body) with
        | Some name, Pfunction_body orig_body ->
            Option.map (tensor_params args orig_body) ~f:(fun params -> (name, params))
        | _ -> None
      in
      let late = List.map (params_idents args) ~f:(fun n -> (n, Under_function)) @ late in
      let loop = translate ~dsl_name ~is_toplevel:false ~opt_label ~late in
      let vbs, body =
        match body with
        | Pfunction_body body ->
            let vbs, body = loop ?label body in
            let vbs, body = bind_captures ~loc vbs body in
            (vbs, Pfunction_body body)
        | Pfunction_cases (cases, loc, attrs) ->
            let vbs, cases =
              List.unzip
              @@ List.map cases ~f:(fun ({ pc_lhs; pc_rhs; _ } as c) ->
                  let loop =
                    translate ~dsl_name ~is_toplevel:false ~opt_label
                      ~late:(late_binder ~late "function case" pc_lhs)
                  in
                  let vbs, pc_rhs = loop ?label pc_rhs in
                  let vbs, pc_rhs = bind_captures ~loc vbs pc_rhs in
                  (vbs, { c with pc_rhs }))
            in
            (List.concat vbs, Pfunction_cases (cases, loc, attrs))
      in
      let fn =
        {
          expr with
          pexp_desc = Pexp_function (args, constr, body);
          pexp_attributes =
            drop_attr_named no_scheme_attr (drop_attr_named scheme_attr expr.pexp_attributes);
        }
      in
      ( vbs,
        match (scheme, orig_body) with
        | Some (name, params), Pfunction_body orig_body -> (
            match unlabelled_non_tensor ~own args orig_body with
            | Some error -> error
            | None -> wrap_schemed ~loc ~at_unit:true ~name ~params fn)
        | _ -> fn ))
  | [%expr
      while [%e? test_expr] do
        [%e? body_expr]
      done] ->
      let vbs, body = loop ?label body_expr in
      ( vbs,
        [%expr
          while [%e test_expr] do
            [%e body]
          done] )
  | [%expr
      for [%p? pat] = [%e? init] to [%e? final] do
        [%e? body_expr]
      done] ->
      let vbs, body = loop_under "for loop" pat ?label body_expr in
      ( vbs,
        [%expr
          for [%p pat] = [%e init] to [%e final] do
            [%e body]
          done] )
  | [%expr
      for [%p? pat] = [%e? init] downto [%e? final] do
        [%e? body_expr]
      done] ->
      let vbs, body = loop_under "for loop" pat ?label body_expr in
      ( vbs,
        [%expr
          for [%p pat] = [%e init] downto [%e final] do
            [%e body]
          done] )
  | [%expr
      [%e? expr1];
      [%e? expr2]] ->
      let vbs1, e1 = loop expr1 in
      let vbs2, e2 = loop ?label expr2 in
      ( reduce_vbss [ vbs1; vbs2 ],
        [%expr
          [%e e1];
          [%e e2]] )
  | [%expr if [%e? expr1] then [%e? expr2] else [%e? expr3]] ->
      let vbs2, e2 = loop ?label expr2 in
      let vbs3, e3 = loop ?label expr3 in
      (reduce_vbss [ vbs2; vbs3 ], [%expr if [%e expr1] then [%e e2] else [%e e3]])
  | [%expr if [%e? expr1] then [%e? expr2]] ->
      let vbs2, e2 = loop ?label expr2 in
      (vbs2, [%expr if [%e expr1] then [%e e2]])
  | { pexp_desc = Pexp_match (expr1, cases); _ } ->
      let vbss, cases =
        List.unzip
        @@ List.map cases ~f:(fun ({ pc_lhs; pc_rhs; _ } as c) ->
            let vbs, pc_rhs = loop_under "match case" pc_lhs ?label pc_rhs in
            (vbs, { c with pc_rhs }))
      in
      (reduce_vbss vbss, { expr with pexp_desc = Pexp_match (expr1, cases) })
  | { pexp_desc = Pexp_try (body, cases); _ } ->
      let vbs, body = loop ?label body in
      let vbss, cases =
        List.unzip
        @@ List.map cases ~f:(fun ({ pc_lhs; pc_rhs; _ } as c) ->
            let vbs, pc_rhs = loop_under "try case" pc_lhs ?label pc_rhs in
            (vbs, { c with pc_rhs }))
      in
      (reduce_vbss (vbs :: vbss), { expr with pexp_desc = Pexp_try (body, cases) })
  | { pexp_desc = Pexp_lazy body; _ } ->
      let vbs, body = loop ?label body in
      (vbs, { expr with pexp_desc = Pexp_lazy body })
  | { pexp_desc = Pexp_construct (name, Some arg); _ } ->
      let vbs, arg = loop_grouping ?label arg in
      (vbs, { expr with pexp_desc = Pexp_construct (name, Some arg) })
  | { pexp_desc = Pexp_variant (name, Some arg); _ } ->
      let vbs, arg = loop_grouping ?label arg in
      (vbs, { expr with pexp_desc = Pexp_variant (name, Some arg) })
  | { pexp_desc = Pexp_letop { let_; ands; body }; _ } ->
      (* Binding expressions see the outer scope; all patterns bind only in the body. *)
      let bindings = let_ :: ands in
      let vbss, bindings =
        List.unzip
        @@ List.map bindings ~f:(fun binding ->
            let vbs, pbop_exp =
              loop
                ~label:(String_list [%expr [ [%e pat2string binding.pbop_pat] ]])
                binding.pbop_exp
            in
            (vbs, { binding with pbop_exp }))
      in
      let bound_late =
        List.fold bindings ~init:late ~f:(fun late binding ->
            late_binder ~late "let operator" binding.pbop_pat)
      in
      let vbs, body =
        translate ~dsl_name ~is_toplevel:false ~opt_label ~late:bound_late ?label body
      in
      (* The body is a callback, so captures must be fresh each time the operator invokes it. *)
      let vbs, body = bind_captures ~loc vbs body in
      ( reduce_vbss (vbss @ [ vbs ]),
        {
          expr with
          pexp_desc = Pexp_letop { let_ = List.hd_exn bindings; ands = List.tl_exn bindings; body };
        } )
  | { pexp_desc = Pexp_let (recflag, bindings, body); _ } ->
      (* The names the bindings bind: in scope in the body, and in the right-hand sides of a [let
         rec]. *)
      let bound_late =
        List.fold bindings ~init:late ~f:(fun late vb -> late_binder ~late "let" vb.pvb_pat)
      in
      let loop_bound = translate ~dsl_name ~is_toplevel:false ~opt_label ~late:bound_late in
      let loop_rhs = match recflag with Recursive -> loop_bound | Nonrecursive -> loop in
      let vbss1, bindings =
        List.unzip
        @@ List.map bindings ~f:(fun binding ->
            let vbs, pvb_expr =
              loop_rhs
                ~label:(String_list [%expr [ [%e pat2string binding.pvb_pat] ]])
                binding.pvb_expr
            in
            (vbs, { binding with pvb_expr }))
      in
      let vbs2, body = loop_bound ?label body in
      (reduce_vbss (vbss1 @ [ vbs2 ]), { expr with pexp_desc = Pexp_let (recflag, bindings, body) })
  | { pexp_desc = Pexp_open (decl, body); _ } ->
      (* Under [NTDSL.O], a name that [O] binds is the DSL's again. What another module binds is
         unknown here. *)
      let late =
        if Option.is_some (opened_dsl_o decl) then
          List.filter late ~f:(fun (name, _) -> not (bound_by_dsl_o name))
        else late
      in
      let vbs, body = translate ~dsl_name ~is_toplevel:false ~opt_label ~late ?label body in
      (vbs, retarget_opened_dsl expr decl body)
  | { pexp_desc = Pexp_letmodule (name, module_expr, body); _ } ->
      let vbs, body = loop ?label body in
      (vbs, { expr with pexp_desc = Pexp_letmodule (name, module_expr, body) })
  | { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }
    when is_op_primitive op_ident || is_operator op_ident ->
      (* FIXME: this heuristic is hacky... Note: a hand-written shadow of an operator inside a
         no-[()] function must also accept [?node_label:Ir.Tnode.Label.t]. *)
      (no_vbs, apply_label_arg ~loc expr label)
  | expr -> (no_vbs, expr)

let translate ?(dsl_name = "TDSL") ?ident_label ?(bind_vbs_under_open = true) expr =
  let scheme_name =
    match ident_label with Some { ppat_desc = Ppat_var { txt; _ }; _ } -> Some txt | _ -> None
  in
  let vbs, expr =
    translate ~dsl_name ~is_toplevel:true ?scheme_name ~opt_label:None ~late:[]
      ~label:(String_list (opt_pat2string_list ~loc:expr.pexp_loc ident_label))
      expr
  in
  let vbs = List.map vbs ~f:unmark_own_names#value_binding in
  let expr = unmark_own_names#expression expr in
  let loc = expr.pexp_loc in
  let wrap_in_dsl_open expr =
    match ident_label with
    | Some [%pat? _] ->
        [%expr Tensor.with_unchanged_roots ~f:(fun () -> [%e dsl_open_o ~loc dsl_name expr])]
    | _ -> dsl_open_o ~loc dsl_name expr
  in
  if bind_vbs_under_open then (no_vbs, wrap_in_dsl_open (let_opt ~loc vbs expr))
  else (vbs, wrap_in_dsl_open expr)

let translate_tdsl ?ident_label expr = translate ?ident_label expr

let expr_expander ~loc ~path:_ payload =
  match payload with
  | { pexp_desc = Pexp_let (recflag, bindings, body); _ } ->
      (* Bind captures and inline declarations around the whole let so they remain visible to its
         body, but keep their initializer expressions within the DSL operator scope. *)
      let vbss, bindings =
        List.unzip
        @@ List.map bindings ~f:(fun vb ->
            let vb = opt_out_binding recflag vb in
            let vbs, v =
              translate ~bind_vbs_under_open:false ?ident_label:(Some vb.pvb_pat) vb.pvb_expr
            in
            (vbs, { vb with pvb_expr = v }))
      in
      let expr = { payload with pexp_desc = Pexp_let (recflag, bindings, body) } in
      let vbs =
        List.map (reduce_vbss vbss) ~f:(fun vb ->
            { vb with pvb_expr = dsl_open_o ~loc:vb.pvb_loc "TDSL" vb.pvb_expr })
      in
      let_opt ~loc vbs expr
  | expr ->
      let vbs, expr = translate_tdsl ?ident_label:None expr in
      let_opt ~loc vbs expr

let str_expander ~loc ~path payload =
  let payload =
    List.map payload ~f:(fun item ->
        match item.pstr_desc with
        | Pstr_value (recflag, bindings) ->
            {
              item with
              pstr_desc = Pstr_value (recflag, List.map bindings ~f:(opt_out_binding recflag));
            }
        | _ -> item)
  in
  str_expander_with_punning translate_tdsl ~loc ~path payload

(* The [%op] functions a structure's [let%op] items get a scheme for, as the expansion gives them:
   each scheme's name, and whether it is traced at its [()] stage ([true]) or at its first
   application. Lets a test hold a list of definitions to what the expansion schemes, rather than to
   a copy of it. *)
let schemed_definitions (str : structure) =
  let found = ref [] in
  let visitor =
    object
      inherit Ast_traverse.iter as super

      method! expression e =
        (match e.pexp_desc with
        | Pexp_apply
            ( {
                pexp_desc =
                  Pexp_ident
                    { txt = Ldot (Ldot (Ldot (Lident "Tensor", "Scheme"), "For_ppx"), kind); _ };
                _;
              },
              args )
          when List.mem
                 [ "closure"; "deferred"; "closure_variants"; "deferred_variants" ]
                 kind ~equal:String.equal ->
            List.iter args ~f:(function
              | Labelled "name", { pexp_desc = Pexp_constant (Pconst_string (name, _, _)); _ } ->
                  found := (name, String.is_prefix kind ~prefix:"closure") :: !found
              | _ -> ())
        | _ -> ());
        super#expression e
    end
  in
  List.iter str ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_extension (({ txt = "op"; _ }, PStr payload), _) ->
          visitor#structure_item (str_expander ~loc:item.pstr_loc ~path:"" payload)
      | _ -> ());
  List.rev !found
