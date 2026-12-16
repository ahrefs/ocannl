open Base
open Ppxlib
open Ppx_shared

let dsl_path dsl_name field = Ldot (Lident dsl_name, field)

let dsl_fn ~loc dsl_name field =
  Ast_builder.Default.pexp_ident ~loc { txt = dsl_path dsl_name field; loc }

let dsl_open_o ~loc dsl_name expr =
  let popen_expr = Ast_helper.Mod.ident ~loc { txt = dsl_path dsl_name "O"; loc } in
  Ast_helper.Exp.open_ ~loc
    (Ast_builder.Default.open_infos ~loc ~expr:popen_expr ~override:Override)
    expr

(* Whether a pattern in [body] binds [name]. *)
let rebinds name body =
  let found = ref false in
  let visitor =
    object
      inherit Ast_traverse.iter as super

      method! pattern p =
        (match p.ppat_desc with
        | (Ppat_var { txt; _ } | Ppat_alias (_, { txt; _ })) when String.equal txt name ->
            found := true
        | _ -> ());
        super#pattern p
    end
  in
  visitor#expression body;
  !found

(* Where a name that is bound too late for the inline declarations was written: as a parameter of
   the function directly under [%op] when it has no [()], or of a function below -- after the [()],
   or nested; or by a binder of the body below the lift point, named by the construct ([let], a
   [match] or [function] case, a [for] loop; gh-ocannl-2058). *)
type late_kind = No_unit | Under_function | Body_binder of string

let params_idents params =
  List.concat_map params ~f:(fun param ->
      match param.pparam_desc with
      | Pparam_val (_, _, pat) -> Set.to_list (collect_pat_idents pat)
      | Pparam_newtype _ -> [])

(* An inline declaration is lifted: bound where the enclosing [()] is applied, or without one where
   the function is defined. A field of it that names a parameter bound later than that would be
   OCaml's "Unbound value" at the parameter's use, or a silent capture of an outer value of the same
   name (gh-ocannl-1987); and so would a name bound in the body (gh-ocannl-2058). [late]: those
   names, innermost first. *)
let guard_late ~late ~decl (e : expression) =
  let found = ref None in
  let bind_pattern bound pat = Set.union bound (collect_pat_idents pat) in
  let visitor =
    object (self)
      inherit Ast_traverse.iter as super
      val bound = Set.empty (module String)

      method private visit_bindings bound rec_flag bindings =
        let body_bound =
          List.fold bindings ~init:bound ~f:(fun bound vb -> bind_pattern bound vb.pvb_pat)
        in
        let rhs_bound = match rec_flag with Recursive -> body_bound | Nonrecursive -> bound in
        let rhs_scope = {<bound = rhs_bound>} in
        List.iter bindings ~f:rhs_scope#value_binding;
        body_bound

      method! expression_desc desc =
        if Option.is_none !found then
          match desc with
          | Pexp_ident { txt = Lident n; loc } when not (Set.mem bound n) ->
              found :=
                Option.map (List.Assoc.find late ~equal:String.equal n) ~f:(fun kind ->
                    (n, kind, loc))
          | Pexp_let (rec_flag, bindings, body) ->
              let bound = self#visit_bindings bound rec_flag bindings in
              {<bound>}#expression body
          | Pexp_function (params, constraint_, body) ->
              let bound =
                List.fold params ~init:bound ~f:(fun bound param ->
                    {<bound>}#function_param param;
                    match param.pparam_desc with
                    | Pparam_val (_, _, pat) -> bind_pattern bound pat
                    | Pparam_newtype _ -> bound)
              in
              let body_scope = {<bound>} in
              Option.iter constraint_ ~f:body_scope#type_constraint;
              body_scope#function_body body
          | Pexp_for (pat, lo, hi, _, body) ->
              self#pattern pat;
              self#expression lo;
              self#expression hi;
              {<bound = bind_pattern bound pat>}#expression body
          | _ ->
              (* An open can import names that are unknown to the PPX. Only syntactic value binders
                 establish a scope here. A local module name binds in its own namespace. *)
              super#expression_desc desc

      method! case { pc_lhs; pc_guard; pc_rhs } =
        self#pattern pc_lhs;
        let scope = {<bound = bind_pattern bound pc_lhs>} in
        Option.iter pc_guard ~f:scope#expression;
        scope#expression pc_rhs

      method! letop { let_; ands; body } =
        let bindings = let_ :: ands in
        List.iter bindings ~f:self#binding_op;
        let bound =
          List.fold bindings ~init:bound ~f:(fun bound binding ->
              bind_pattern bound binding.pbop_pat)
        in
        {<bound>}#expression body

      method! class_expr_desc =
        function
        | Pcl_fun (_, default, pat, body) ->
            Option.iter default ~f:self#expression;
            self#pattern pat;
            {<bound = bind_pattern bound pat>}#class_expr body
        | Pcl_let (rec_flag, bindings, body) ->
            let bound = self#visit_bindings bound rec_flag bindings in
            {<bound>}#class_expr body
        | desc -> super#class_expr_desc desc

      method! class_structure { pcstr_self; pcstr_fields } =
        self#pattern pcstr_self;
        (* Methods and initializer clauses see self, preceding instance variables and explicit
           ancestor aliases. Inherited variables depend on the parent class. *)
        ignore
          (List.fold pcstr_fields ~init:(bind_pattern bound pcstr_self)
             ~f:(fun object_bound field ->
               match field.pcf_desc with
               | Pcf_method _ | Pcf_initializer _ ->
                   {<bound = object_bound>}#class_field field;
                   object_bound
               | Pcf_val ({ txt = name; _ }, _, _) | Pcf_inherit (_, _, Some { txt = name; _ }) ->
                   self#class_field field;
                   Set.add object_bound name
               | _ ->
                   self#class_field field;
                   object_bound))

      method! module_expr_desc =
        function
        | Pmod_structure items ->
            ignore
              (List.fold items ~init:bound ~f:(fun bound item ->
                   match item.pstr_desc with
                   | Pstr_value (rec_flag, bindings) -> self#visit_bindings bound rec_flag bindings
                   | Pstr_primitive decl ->
                       {<bound>}#structure_item item;
                       Set.add bound decl.pval_name.txt
                   | _ ->
                       {<bound>}#structure_item item;
                       bound))
        | desc -> super#module_expr_desc desc
    end
  in
  if not (List.is_empty late) then visitor#expression e;
  match !found with
  | None -> e
  | Some (n, No_unit, loc) ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%op: the inline declaration { %s } is created once, when the function is \
            defined, where the parameter %s is not bound. Give the function a unit parameter with \
            %s before it -- fun ~%s () ... -- so that the declaration is created at each () \
            application"
           decl n n n
  | Some (n, Under_function, loc) ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%op: the inline declaration { %s } is created where the enclosing () is \
            applied (without a unit parameter: when the function is defined), where the parameter \
            %s is not bound yet. Bind %s before the unit parameter: fun ~%s () ..."
           decl n n n
  | Some (n, Body_binder construct, loc) ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%op: the inline declaration { %s } is created where the enclosing () is \
            applied (without a unit parameter: when the function is defined), outside the %s that \
            binds %s. Bind %s before the unit parameter -- fun ~%s () ... -- or outside %%op"
           decl construct n n n

(* [late] extended with the names [pat] binds, by the body's [construct]. *)
let late_binder ~late construct pat =
  List.map (Set.to_list (collect_pat_idents pat)) ~f:(fun n -> (n, Body_binder construct)) @ late

(* The value of an inline declaration whose initializer is a constant: a float or integer literal,
   or the float or integer a [!.] or [!..] embeds. The declaration is then [param]'s constant fill,
   whose shape is inferred: [<dsl>.O.( !. )] would be a [Tensor.t] of its own shape, not the
   [Tensor.op_fun] an initializer must be. *)
let constant_param_value = function
  | { pexp_desc = Pexp_constant (Pconst_float _); _ } as value -> Some value
  | { pexp_desc = Pexp_constant (Pconst_integer (_, None)); _ } as int_val ->
      let loc = int_val.pexp_loc in
      Some [%expr Float.of_int [%e int_val]]
  | [%expr !.[%e? value]] -> Some value
  | [%expr !..[%e? int_val]] ->
      let loc = int_val.pexp_loc in
      Some [%expr Float.of_int [%e int_val]]
  | _ -> None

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
          Some [%e add_module_qualifier_to_applied_function ~module_name:"NTDSL" ?is_primitive c]]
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

let translate_block_tensor ~loc ~loop ~label axis_kind elems =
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
      let stack_call = apply_label_arg ~loc [%expr stack] label in
      ( reduce_vbss vbss,
        in_source_order ~loc ~prefix:component_prefix translated ~f:(fun components ->
            [%expr
              [%e stack_call] [%e axis_expr] [%e Ast_builder.Default.pexp_array ~loc components]])
      )

(* {2 Automatic shape schemes (gh-ocannl-1751)}

   A [%op] function whose returned function takes only tensors gets a shape scheme: the closure
   built at its [()] application traces it (a function without a [()] stage: its first application),
   and each application checks it before the body runs. The ppx has no types, so which parameters
   are tensors is decided syntactically: - an unlabelled variable parameter is a tensor: the
   convention [docs/syntax_extensions.md] states for the parameters to the right of [()] and of a
   function directly under [%op]; - a parameter annotated [(x : Tensor.t)] is a tensor, and one
   annotated [(x : Tensor.t option)] -- labelled, optional ([?(x : Tensor.t option)]) or not -- an
   option-valued tensor (gh-ocannl-1792), whose presence patterns get one scheme each; - an
   unannotated labelled [~x] (no default) is a tensor only with evidence: it occurs directly as an
   operand of a tensor operation below, and its name is never rebound in the body; - other optional
   and defaulted parameters, and any other pattern, are not. A function with any other parameter
   stays unschemed, its expansion unchanged. A wrong classification -- an unlabelled non-tensor
   parameter, a shadowed operator -- is a compile error, which [[@@ocannl.no_scheme]] escapes; an
   unlabelled parameter with [non_tensor_evidence] is refused with the fix named (gh-ocannl-1987).
   The result needs no classification: the trace ignores it. *)

let no_scheme_attr = "ocannl.no_scheme"
let scheme_attr = "ocannl.scheme"
let has_attr_named name attrs = List.exists attrs ~f:(fun a -> String.equal a.attr_name.txt name)

let drop_attr_named name attrs =
  List.filter attrs ~f:(fun a -> not (String.equal a.attr_name.txt name))

let opted_out (e : expression) = has_attr_named no_scheme_attr e.pexp_attributes

let opt_out (e : expression) =
  if opted_out e then e
  else
    let loc = e.pexp_loc in
    {
      e with
      pexp_attributes =
        Ast_helper.Attr.mk ~loc { txt = no_scheme_attr; loc } (PStr []) :: e.pexp_attributes;
    }

(* Operators and functions whose every positional operand is a tensor in [TDSL.O] and [NTDSL.O].
   Pinned against [Operation.Make_DSL.O] by [test/operations/ppx_dsl_operators.ml]. *)
let tensor_operand_op_names =
  [
    "+";
    "-";
    "*";
    "*.";
    "/.";
    "@^";
    "@-";
    "add";
    "sub";
    "mul";
    "div";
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
    "where";
    "fma";
    "mul3";
  ]

let tensor_operand_ops = Hash_set.of_list (module String) tensor_operand_op_names

(* Operators whose first positional operand is a tensor: the einsum and concat operators (their
   second is a spec or an operand applied to one), and the pointwise power. *)
let first_operand_ops =
  Hash_set.of_list
    (module String)
    ("**." :: Einsum_parser.concat_operator_with_generated_specs
    :: (Einsum_parser.binary_operators_with_generated_specs
      @ Einsum_parser.unary_operators_with_generated_specs))

let is_ident name (e : expression) =
  match e.pexp_desc with Pexp_ident { txt = Lident n; _ } -> String.equal n name | _ -> false

(* Whether [name] occurs in [body] directly as a tensor operand (outside [%oc]). *)
let tensor_operand_evidence name body =
  let found = ref false in
  let visitor =
    object
      inherit Ast_traverse.iter as super

      method! expression e =
        match e.pexp_desc with
        | Pexp_extension ({ txt = "oc"; _ }, _) -> ()
        | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }, args) ->
            let positional =
              List.filter_map args ~f:(function Nolabel, a -> Some a | _ -> None)
            in
            let operands =
              if Hash_set.mem tensor_operand_ops op then positional
              else if Hash_set.mem first_operand_ops op then List.take positional 1
              else []
            in
            let operands =
              List.concat_map operands ~f:(fun a ->
                  match a.pexp_desc with
                  (* A concat's operand tuple. *)
                  | Pexp_tuple elems
                    when String.equal op Einsum_parser.concat_operator_with_generated_specs ->
                      elems
                  | _ -> [ a ])
            in
            if List.exists operands ~f:(is_ident name) then found := true;
            super#expression e
        | _ -> super#expression e
    end
  in
  visitor#expression body;
  !found

(* The integer-to-float conversions, spelled exactly: their argument is an integer. *)
let int_to_float_conversions = [ "Float.of_int"; "float_of_int"; "Int.to_float" ]

(* Why [name] cannot be a tensor, when [body] uses it directly as an integer or a float (outside
   [%oc]): a stride or dilation of a literal einsum spec, of an operator (gh-ocannl-1987) or of a
   named form (gh-ocannl-2060), the operand of a number embedding or the exponent of the pointwise
   power (gh-ocannl-1987), or the argument of an integer-to-float conversion (gh-ocannl-2060). *)
let non_tensor_evidence name body =
  let found = ref None in
  let note why = if Option.is_none !found then found := Some why in
  let positional args = List.filter_map args ~f:(function Nolabel, a -> Some a | _ -> None) in
  let check_spec spec =
    if List.mem (einsum_spec_identifiers spec) name ~equal:String.equal then
      note (Printf.sprintf "the einsum spec %S reads it as an integer" spec)
  in
  let visitor =
    object
      inherit Ast_traverse.iter as super

      method! expression e =
        match e.pexp_desc with
        | Pexp_extension ({ txt = "oc"; _ }, _) -> ()
        | Pexp_apply ({ pexp_desc = Pexp_ident { txt = fn; _ }; _ }, args) ->
            (match (fn, positional args) with
            | Lident "!.", a :: _ when is_ident name a -> note "it is the float that !. embeds"
            | Lident "!..", a :: _ when is_ident name a -> note "it is the integer that !.. embeds"
            | Lident "**.", [ _; a ] when is_ident name a -> note "it is the float exponent of **."
            | Lident op, operands
              when List.mem Einsum_parser.operators_with_generated_specs op ~equal:String.equal ->
                List.iter operands ~f:(fun a ->
                    match a.pexp_desc with
                    | Pexp_constant (Pconst_string (spec, _, _))
                    | Pexp_apply ({ pexp_desc = Pexp_constant (Pconst_string (spec, _, _)); _ }, _)
                      ->
                        check_spec spec
                    | _ -> ())
            | _, a :: _
              when is_ident name a
                   && List.mem int_to_float_conversions (Longident.name fn) ~equal:String.equal ->
                note (Printf.sprintf "it is the integer that %s converts" (Longident.name fn))
            | _ -> (
                match named_form_spec e with
                | Some { pexp_desc = Pexp_constant (Pconst_string (spec, _, _)); _ } ->
                    check_spec spec
                | _ -> ()));
            super#expression e
        | _ -> super#expression e
    end
  in
  visitor#expression body;
  if rebinds name body then None else !found

(* The first unlabelled, unannotated parameter with [non_tensor_evidence], as the error naming the
   fix. Such a parameter is read as a tensor -- a label source without [()], a scheme's argument
   after it -- which used to be a type error at its use, naming neither. *)
let unlabelled_non_tensor params body =
  List.find_map params ~f:(fun param ->
      match param.pparam_desc with
      | Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt; loc }; _ }) ->
          Option.map (non_tensor_evidence txt body) ~f:(fun why ->
              Ast_builder.Default.pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "ppx_ocannl %%op: the unlabelled parameter %s is taken for a tensor, but %s. \
                    Label it (~%s), or bind it before a unit parameter: fun %s () ..."
                   txt why txt txt)
      | _ -> None)

(* A tensor parameter's kind: a tensor, or an option-valued tensor (gh-ocannl-1792), whose presence
   patterns get one scheme each. *)
type param_kind = Required | Option_valued

(* Syntactically [Tensor.t] (any qualification ending in [Tensor.t]). *)
let is_tensor_type (t : core_type) =
  match t.ptyp_desc with
  | Ptyp_constr ({ txt = Ldot ((Lident "Tensor" | Ldot (_, "Tensor")), "t"); _ }, []) -> true
  | _ -> false

(* The kind an annotation [(p : T)] states, if [T] is [Tensor.t] or [Tensor.t option]. *)
let annotated_kind (t : core_type) =
  match t.ptyp_desc with
  | _ when is_tensor_type t -> Some Required
  | Ptyp_constr ({ txt = Lident "option"; _ }, [ arg ]) when is_tensor_type arg ->
      Some Option_valued
  | _ -> None

(* The tensor parameters of a function, or [None] when one parameter is not a tensor. *)
let tensor_params params body =
  Option.all
  @@ List.map params ~f:(fun param ->
      match param.pparam_desc with
      | Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt; _ }; _ }) ->
          Some (Nolabel, txt, Required)
      (* An annotation is type-checked evidence: by OCaml at the parameter, and again by the
         expansion's argument list. *)
      | Pparam_val
          ( ((Nolabel | Labelled _) as l),
            None,
            { ppat_desc = Ppat_constraint ({ ppat_desc = Ppat_var { txt; _ }; _ }, t); _ } ) ->
          Option.map (annotated_kind t) ~f:(fun kind -> (l, txt, kind))
      (* An un-defaulted [?p] binds the option itself: only [Tensor.t option] type-checks. *)
      | Pparam_val
          ( (Optional _ as l),
            None,
            { ppat_desc = Ppat_constraint ({ ppat_desc = Ppat_var { txt; _ }; _ }, t); _ } ) -> (
          match annotated_kind t with
          | Some Option_valued -> Some (l, txt, Option_valued)
          | _ -> None)
      | Pparam_val (Labelled l, None, { ppat_desc = Ppat_var { txt; _ }; _ })
        when tensor_operand_evidence txt body && not (rebinds txt body) ->
          Some (Labelled l, txt, Required)
      | _ -> None)

(* Marks a function eligible for a scheme, carrying its name expression. *)
let mark_schemed ~name (e : expression) =
  let loc = e.pexp_loc in
  {
    e with
    pexp_attributes =
      Ast_helper.Attr.mk ~loc { txt = scheme_attr; loc } (PStr [ Ast_helper.Str.eval ~loc name ])
      :: e.pexp_attributes;
  }

let schemed_name (e : expression) =
  List.find_map e.pexp_attributes ~f:(fun a ->
      if String.equal a.attr_name.txt scheme_attr then
        match a.attr_payload with
        | PStr [ { pstr_desc = Pstr_eval (name, _); _ } ] -> Some name
        | _ -> None
      else None)

let eligible_function (e : expression) =
  match e.pexp_desc with
  | Pexp_function ((_ :: _ as params), _, Pfunction_body body) when not (opted_out e) ->
      Option.is_some (tensor_params params body)
  | _ -> false

(* Marks [e]'s tail function -- through constraints, [let], [;], [let open] and [let module] -- when
   eligible. *)
let rec mark_tail ~name (e : expression) =
  match e.pexp_desc with
  | Pexp_function _ -> if eligible_function e then mark_schemed ~name e else e
  | Pexp_constraint (body, typ) when not (opted_out e) ->
      { e with pexp_desc = Pexp_constraint (mark_tail ~name body, typ) }
  | Pexp_let (rf, vbs, body) -> { e with pexp_desc = Pexp_let (rf, vbs, mark_tail ~name body) }
  | Pexp_sequence (e1, e2) -> { e with pexp_desc = Pexp_sequence (e1, mark_tail ~name e2) }
  | Pexp_open (d, body) -> { e with pexp_desc = Pexp_open (d, mark_tail ~name body) }
  | Pexp_letmodule (n, m, body) ->
      { e with pexp_desc = Pexp_letmodule (n, m, mark_tail ~name body) }
  | _ -> e

(* A function's body without its parameters: its cases, as a parameterless [function]. *)
let function_body (e : expression) = function
  | Pfunction_body body -> body
  | Pfunction_cases _ as cases -> { e with pexp_desc = Pexp_function ([], None, cases) }

(* The function [mark_tail] reaches, as its parameters and its body: the stage a unit body returns,
   when it returns one directly or behind [let]s, sequences, constraints and opens. *)
let rec tail_function (e : expression) =
  match e.pexp_desc with
  | Pexp_function (params, _, body) -> Some (params, function_body e body)
  | Pexp_constraint (body, _)
  | Pexp_let (_, _, body)
  | Pexp_sequence (_, body)
  | Pexp_open (_, body)
  | Pexp_letmodule (_, _, body) ->
      tail_function body
  | _ -> None

(* The schemed form of a translated function [fn] with tensor parameters [params]: [let
   __ocannl_body = fn in let __ocannl_scheme = make ~name ~arity trace in fun params -> apply
   __ocannl_scheme [args] (fun () -> __ocannl_body params)]. With an option-valued parameter, the
   [_variants] entry points, over [Tensor.t option] lists: a required tensor [x] is passed as [Some
   x], an option-valued one as it is. [at_unit]: traced at the [()] stage ([closure]), otherwise at
   the first application ([deferred]). *)
let wrap_schemed ~loc ~at_unit ~name ~params ?node_label_binder (fn : expression) =
  let open Ast_builder.Default in
  let fn = { fn with pexp_attributes = drop_attr_named scheme_attr fn.pexp_attributes } in
  let node_label_param =
    Option.map node_label_binder ~f:(fun binder ->
        {
          pparam_desc = Pparam_val (Optional "node_label", None, pvar ~loc binder);
          pparam_loc = loc;
        })
  in
  let fn =
    match (node_label_param, fn.pexp_desc) with
    | Some p, Pexp_function (fparams, fconstr, fbody) ->
        { fn with pexp_desc = Pexp_function (p :: fparams, fconstr, fbody) }
    | _ -> fn
  in
  let variants =
    List.exists params ~f:(fun (_, _, kind) -> match kind with Option_valued -> true | _ -> false)
  in
  let vars = List.map params ~f:(fun (_, v, _) -> evar ~loc v) in
  let call_with nl_arg =
    let nl =
      Option.to_list
      @@ Option.map node_label_binder ~f:(fun binder -> (Optional "node_label", nl_arg binder))
    in
    pexp_apply ~loc (evar ~loc "__ocannl_body")
      (nl @ List.map2_exn params vars ~f:(fun (l, _, _) v -> (l, v)))
  in
  let trace_call = call_with (fun _ -> [%expr None]) in
  let body_call = call_with (fun binder -> evar ~loc binder) in
  let arg_exprs, arg_pats =
    if not variants then (vars, List.map params ~f:(fun (_, v, _) -> pvar ~loc v))
    else
      List.unzip
      @@ List.map params ~f:(fun (_, v, kind) ->
          match kind with
          | Required -> ([%expr Some [%e evar ~loc v]], [%pat? Some [%p pvar ~loc v]])
          | Option_valued -> (evar ~loc v, pvar ~loc v))
  in
  let tensors = elist ~loc arg_exprs in
  let tracer_pat = plist ~loc arg_pats in
  let make, apply =
    match (at_unit, variants) with
    | true, false -> ([%expr Tensor.Scheme.For_ppx.closure], [%expr Tensor.Scheme.For_ppx.apply])
    | false, false -> ([%expr Tensor.Scheme.For_ppx.deferred], [%expr Tensor.Scheme.For_ppx.apply])
    | true, true ->
        ( [%expr Tensor.Scheme.For_ppx.closure_variants],
          [%expr Tensor.Scheme.For_ppx.apply_variants] )
    | false, true ->
        ( [%expr Tensor.Scheme.For_ppx.deferred_variants],
          [%expr Tensor.Scheme.For_ppx.apply_variants] )
  in
  let shape_arg =
    if not variants then (Labelled "arity", eint ~loc (List.length params))
    else
      ( Labelled "optional",
        elist ~loc
          (List.map params ~f:(fun (l, v, kind) ->
               match kind with
               | Required -> [%expr None]
               | Option_valued ->
                   let n = match l with Nolabel -> v | Labelled n | Optional n -> n in
                   [%expr Some [%e estring ~loc n]])) )
  in
  (* The body's value is returned, for the runtime to keep alive while it reads the tensors the body
     made as the scheme's results (gh-ocannl-1801). *)
  let tracer = [%expr function [%p tracer_pat] -> [%e trace_call] | _ -> assert false] in
  let make_call = pexp_apply ~loc make [ (Labelled "name", name); shape_arg; (Nolabel, tracer) ] in
  let returned =
    pexp_function ~loc
      (Option.to_list node_label_param
      @ List.map params ~f:(fun (l, v, _) ->
          { pparam_desc = Pparam_val (l, None, pvar ~loc v); pparam_loc = loc }))
      None
      (Pfunction_body [%expr [%e apply] __ocannl_scheme [%e tensors] (fun () -> [%e body_call])])
  in
  [%expr
    let __ocannl_body = [%e fn] in
    let __ocannl_scheme = [%e make_call] in
    [%e returned]]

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

(* A function application in [%op] code, run with its source site recorded (gh-ocannl-2007): the
   shape-scheme check of an application inside it names the line. The DSL's operators, and the named
   einsum forms that spell them, are not wrapped; any other application may be (or reach) a schemed
   [%op] function, which the ppx cannot tell without types. The site is [__POS__] at the
   application's location, which the compiler fills in: the expansion itself spells no line. *)
let at_site ~loc app = [%expr Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> [%e app])]

(* [at_site]'s inverse, everywhere in an expression whose applications are no scheme's: an
   initializer, where [add_module_qualifier_to_applied_function] reads the applied functions -- of
   the root, and of a conditional's branches, a [let]'s or a sequence's body, and so on. *)
let strip_at_site =
  let mapper =
    object
      inherit Ast_traverse.map as super

      method! expression e =
        match super#expression e with
        | [%expr Tensor.Scheme.For_ppx.at_site [%e? _] (fun () -> [%e? app])] -> app
        | e -> e
    end
  in
  mapper#expression

let default_scheme_name ~loc ?name () =
  match name with
  | Some name -> Ast_builder.Default.estring ~loc name
  | None ->
      Ast_builder.Default.estring ~loc
        (Printf.sprintf "%%op function at %s:%d" loc.loc_start.pos_fname loc.loc_start.pos_lnum)

let concat_fn ~loc = Ast_builder.Default.evar ~loc (snd Einsum_parser.concat_operator_function)

(* Positional arguments are counted independently of labels, for calls and pipelines alike. *)
let concat_rhses_position fn args =
  match fn.pexp_desc with
  | Pexp_ident { txt = Lident name; _ }
    when List.mem Einsum_parser.concat_spec_functions name ~equal:String.equal ->
      List.filter_mapi args ~f:(fun i (label, _) ->
          match label with Nolabel -> Some i | _ -> None)
      |> fun positions -> List.nth positions 1
  | _ -> None

(* Only tuple grouping looks through these constraints. Numeric and array/list annotations still
   belong to [translate]'s axis-annotation arms, before its general constraint arm. *)
let rec tuple_arity expr =
  match expr.pexp_desc with
  | Pexp_constraint (inner, _) -> tuple_arity inner
  | Pexp_tuple elems -> Some (List.length elems)
  | _ -> None

let rec translate ~dsl_name ~is_toplevel ?(in_block = false) ?scheme_name ?node_label_binder
    ~opt_label ~late ?label expr =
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
  match expr with
  (* %oc anti-quotation: preserve the expression without transformation *)
  | [%expr [%oc [%e? oc_expr]]] -> (no_vbs, oc_expr)
  | { pexp_desc = Pexp_extension ({ txt = "oc"; _ }, _); _ } ->
      ( no_vbs,
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc "%%oc expects a single expression" )
  (* A numeric literal; a type annotation [(2.0 : rgb)] (a bare type constructor name) sets the
     output dimension basis (semantic tag) of its size-1 axis. A bare integer or bits literal passes
     no [?label]. *)
  | _ when Option.is_some (recognize_numeric_literal expr) ->
      let kind, value, axis_basis = Option.value_exn (recognize_numeric_literal expr) in
      let fn, value =
        match kind with
        | Float_literal -> (dsl_fn "number", value)
        | Bits_literal -> (dsl_fn "bits", value)
        | Int_literal -> (dsl_fn "number", [%expr Float.of_int [%e value]])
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
            einsum_application ~loc ~labelled ~capture_dims form [ e1; e2 ] )
      | Einsum_unary expr1 ->
          let vbs1, e1 = loop expr1 in
          ( reduce_vbss [ vbs1; capture_vbs ],
            einsum_application ~loc ~labelled ~capture_dims form [ e1 ] ))
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        [%e? { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]]
    when String.contains spec_str '>'
         && String.equal op_ident Einsum_parser.concat_operator_with_generated_specs ->
      let vbs1, rhses =
        match expr1.pexp_desc with
        | Pexp_tuple elems ->
            let vbss, elems = List.unzip (List.map elems ~f:loop) in
            (reduce_vbss vbss, elems)
        | _ ->
            let vbs, e = loop expr1 in
            (vbs, [ e ])
      in
      let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
      ( vbs1,
        in_source_order ~loc ~prefix:component_prefix rhses ~f:(fun rhses ->
            with_spec_source ~spec_str ~spec
              [%expr
                [%e apply_label_arg ~loc (concat_fn ~loc) label]
                  [%e spec]
                  [%e Ast_builder.Default.pexp_array ~loc rhses]]) )
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        ([%e?
           { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
           ([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as head] :: [%e? rest]))]
    when String.contains spec_str '>'
         && String.equal op_ident Einsum_parser.concat_operator_with_generated_specs ->
      let capture_vbs, capture_dims_expr = collect_capture_labels ~loc ~spec:spec_str head rest in
      let vbs1, rhses =
        match expr1.pexp_desc with
        | Pexp_tuple elems ->
            let vbss, elems = List.unzip (List.map elems ~f:loop) in
            (reduce_vbss vbss, elems)
        | _ ->
            let vbs, e = loop expr1 in
            (vbs, [ e ])
      in
      let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
      let combined_vbs = reduce_vbss [ vbs1; capture_vbs ] in
      ( combined_vbs,
        in_source_order ~loc ~prefix:component_prefix rhses ~f:(fun rhses ->
            with_spec_source ~spec_str ~spec
              [%expr
                [%e apply_label_arg ~loc (concat_fn ~loc) label]
                  ~capture_dims:[%e capture_dims_expr] [%e spec]
                  [%e Ast_builder.Default.pexp_array ~loc rhses]]) )
  | { pexp_desc = Pexp_record ([], _); _ } ->
      (* Empty record - not a tensor definition *)
      (no_vbs, expr)
  | { pexp_desc = Pexp_record ((first_label, first_value) :: extra_args, None); _ }
    when Option.is_some (constant_param_value first_value) -> (
      match first_label.txt with
      | Lident tensor_name ->
          let value = Option.value_exn (constant_param_value first_value) in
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
                let vbs, e = loop first_value in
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
      else translate_block_tensor ~loc ~loop:block_loop ~label `Output (collect_list [] list_expr)
  (* Array [|a; b|]: numeric first leaf -> ndarray constant; otherwise block tensor stacking along a
     new batch axis. *)
  | { pexp_desc = Pexp_array elems; _ } as arr_expr ->
      if is_ndarray_constant_expr arr_expr then
        (no_vbs, ndarray_op_with_label ?label ~ndarray_fn:(dsl_fn "ndarray") arr_expr)
      else translate_block_tensor ~loc ~loop:block_loop ~label `Batch elems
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
  | [%expr [%e? base] **. [%e? exponent]] ->
      let vbs, base = loop base in
      let exponent =
        match exponent.pexp_desc with
        | Pexp_constant (Pconst_integer _) -> [%expr Float.of_int [%e exponent]]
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
      else translate_block_tensor ~loc ~loop:block_loop ~label `Input elems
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
      let app = [%expr [%e fn] __x] in
      ( vbs,
        [%expr
          let __x = [%e arg] in
          [%e if operator then app else at_site ~loc app]] )
  | { pexp_desc = Pexp_apply (fn_expr, args); _ } ->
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
                (no_vbs, (arg_label, arg_expr))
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
      (* A name absent from the source, for a value captured before the body can shadow it. The
         source is walked only when a capture asks for a name. *)
      let fresh_name =
        let used =
          lazy
            (let used = Hash_set.create (module String) in
             let visitor =
               object
                 inherit Ast_traverse.iter as super

                 method! longident_loc lid =
                   (match lid.txt with Lident name -> Hash_set.add used name | _ -> ());
                   super#longident_loc lid

                 method! pattern p =
                   (match p.ppat_desc with
                   | Ppat_var { txt; _ } | Ppat_alias (_, { txt; _ }) -> Hash_set.add used txt
                   | _ -> ());
                   super#pattern p
               end
             in
             visitor#expression expr;
             used)
        in
        let rec fresh name =
          if Hash_set.mem (Lazy.force used) name then fresh (name ^ "_") else name
        in
        fresh
      in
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
                    let value = [%expr [%e bl] @ [%e application_label]] in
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
                    let value = [%expr [%e bl] @ [%e application_label]] in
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
            (* The function the closure returns gets its scheme, traced when the closure is
               built. *)
            let body =
              if opted_out expr || not (String.equal dsl_name "TDSL") then body
              else mark_tail ~name:(default_scheme_name ~loc ?name:scheme_name ()) body
            in
            translate ~dsl_name ~is_toplevel:false ~opt_label ~late ?label body
          in
          let node_label_param =
            Option.to_list
            @@ Option.map node_label_binder ~f:(fun binder ->
                {
                  pparam_loc = loc;
                  pparam_desc =
                    Pparam_val (Optional "node_label", None, Ast_builder.Default.pvar ~loc binder);
                })
          in
          let inner_body = let_opt ~loc (result_vbs @ vbs) inner_body in
          ( no_vbs,
            {
              expr with
              pexp_desc =
                Pexp_function
                  ( node_label_param @ before_unit @ [ unit_param ],
                    constr,
                    Pfunction_body inner_body );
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
              String_list [%expr List.concat [%e Ast_builder.Default.elist ~loc elems]]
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
          let with_node_label_param fn =
            match (node_label_binder, fn.pexp_desc) with
            | Some binder, Pexp_function (fargs, fconstr, fbody) ->
                let p =
                  {
                    pparam_loc = loc;
                    pparam_desc =
                      Pparam_val (Optional "node_label", None, Ast_builder.Default.pvar ~loc binder);
                  }
                in
                { fn with pexp_desc = Pexp_function (p :: fargs, fconstr, fbody) }
            | _ -> fn
          in
          match unlabelled_non_tensor args orig_body with
          | Some error -> (no_vbs, error)
          | None ->
              let fn =
                match (expr.pexp_desc, String.equal dsl_name "TDSL" && not (opted_out expr)) with
                | Pexp_function (_ :: _, _, Pfunction_body orig_body), true -> (
                    match tensor_params args orig_body with
                    | Some params ->
                        wrap_schemed ~loc ~at_unit:false
                          ~name:(default_scheme_name ~loc ?name:scheme_name ())
                          ~params ?node_label_binder
                          {
                            fn with
                            pexp_attributes = drop_attr_named no_scheme_attr fn.pexp_attributes;
                          }
                    | None -> with_node_label_param fn)
                | _ ->
                    with_node_label_param
                      {
                        fn with
                        pexp_attributes = drop_attr_named no_scheme_attr fn.pexp_attributes;
                      }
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
            match unlabelled_non_tensor args orig_body with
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
      let vbs, body = loop ?label body in
      (vbs, { expr with pexp_desc = Pexp_open (decl, body) })
  | { pexp_desc = Pexp_letmodule (name, module_expr, body); _ } ->
      let vbs, body = loop ?label body in
      (vbs, { expr with pexp_desc = Pexp_letmodule (name, module_expr, body) })
  | { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }
    when is_op_primitive op_ident || is_operator op_ident ->
      (* FIXME: this heuristic is hacky... Note: a hand-written shadow of an operator inside a
         no-[()] function must also accept [?node_label:Ir.Tnode.Label.t]. *)
      (no_vbs, apply_label_arg ~loc expr label)
  | expr -> (no_vbs, expr)

let translate ?(dsl_name = "TDSL") ?ident_label ?(bind_vbs_under_open = true) ?node_label_binder
    expr =
  let scheme_name =
    match ident_label with Some { ppat_desc = Ppat_var { txt; _ }; _ } -> Some txt | _ -> None
  in
  let vbs, expr =
    translate ~dsl_name ~is_toplevel:true ?scheme_name ?node_label_binder ~opt_label:None ~late:[]
      ~label:(String_list (opt_pat2string_list ~loc:expr.pexp_loc ident_label))
      expr
  in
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

(* [[@@ocannl.no_scheme]] on a binding, and [let rec] (whose right-hand side must stay a syntactic
   function), opt the bound function out of its scheme. *)
let opt_out_binding recflag vb =
  let attr = has_attr_named no_scheme_attr vb.pvb_attributes in
  match recflag with
  | Recursive ->
      {
        vb with
        pvb_expr = opt_out vb.pvb_expr;
        pvb_attributes = drop_attr_named no_scheme_attr vb.pvb_attributes;
      }
  | Nonrecursive when attr ->
      {
        vb with
        pvb_expr = opt_out vb.pvb_expr;
        pvb_attributes = drop_attr_named no_scheme_attr vb.pvb_attributes;
      }
  | Nonrecursive -> vb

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
