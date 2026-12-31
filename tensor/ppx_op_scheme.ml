open Base
open Ppxlib
open Ppx_shared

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
   operand of a tensor operation below, and its name is never rebound in the body. Uses inside [!.],
   [!..], [!%], a [**.] exponent or an [int_to_float_conversions] argument supply no evidence, nor
   does arithmetic shadowed by an [Int] or [Float] open (see [scalar_under_open]); - other optional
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

(* The integer-to-float conversions, spelled exactly: their argument is an integer. *)
let int_to_float_conversions = [ "Float.of_int"; "float_of_int"; "Int.to_float" ]

(* Read bare [Int] and [Float] as Base's numeric opens, as in [Int.(n + 1)]. The PPX cannot resolve
   modules. Discounting Stdlib-only names too would hide DSL calls such as [mul y x] under [open
   Base] and [let open Int]. Other opens can supply tensor operators themselves. *)
let scalar_under_open opened op =
  match (opened, op) with
  | Some (Lident ("Int" | "Float")), ("+" | "-" | "*" | "neg")
  | Some (Lident "Float"), ("add" | "sub" | "exp" | "log" | "log2" | "sin" | "cos" | "sqrt" | "tanh")
    ->
      true
  | _ -> false

let own_or_param ~own params =
  let bound = Ppx_op_late.params_idents params in
  fun name -> own name || List.mem bound name ~equal:String.equal

(* Evidence is local to an occurrence. Skipping a scalar argument must leave other uses of the same
   parameter visible. An operator that the definition binds ([own], or in [body]) takes a tensor
   expression, whatever its name, so it is no number embedding. *)
let tensor_operand_evidence ~own name body =
  let found = ref false in
  let visitor =
    object (self)
      inherit Ppx_op_late.scoped_iter as super
      val opened = None
      method under_open e = super#expression e

      method! expression e =
        match e.pexp_desc with
        | Pexp_extension ({ txt = "oc"; _ }, _) -> ()
        | Pexp_open ({ popen_expr = { pmod_desc = Pmod_ident path; _ }; _ }, _) ->
            {<opened = Some path.txt>}#under_open e
        | _ when Option.is_some (recognize_number_embedding ~own:(self#is_own_here ~own) e) -> ()
        | Pexp_apply ({ pexp_desc = Pexp_ident { txt = fn; _ }; _ }, args) ->
            let op = match fn with Lident op -> op | _ -> Longident.name fn in
            let positional, labelled =
              List.partition_map args ~f:(function Nolabel, a -> First a | _, a -> Second a)
            in
            let operands =
              if Hash_set.mem tensor_operand_ops op && not (scalar_under_open opened op) then
                positional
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
            let nested =
              match (op, positional) with
              | "**.", base :: _ :: rest -> base :: rest
              | _, _ :: rest when List.mem int_to_float_conversions op ~equal:String.equal -> rest
              | _ -> positional
            in
            List.iter nested ~f:self#expression;
            List.iter labelled ~f:self#expression
        | _ -> super#expression e
    end
  in
  visitor#expression body;
  !found

(* Why [name] cannot be a tensor, when [body] uses it directly as an integer or a float (outside
   [%oc]): a stride or dilation of a literal einsum spec, of an operator (gh-ocannl-1987) or of a
   named form (gh-ocannl-2060), the operand of a number embedding or the exponent of the pointwise
   power (gh-ocannl-1987), or the argument of an integer-to-float conversion (gh-ocannl-2060). An
   operator or function that the definition binds, around [body] ([own]) or in it, is none of these
   and says nothing of its operands (gh-ocannl-3223, gh-ocannl-3218), unless an [open] of a DSL's
   [O] in [body] makes the name the DSL's again. *)
let non_tensor_evidence ~own name body =
  let found = ref None in
  let note why = if Option.is_none !found then found := Some why in
  let positional args = List.filter_map args ~f:(function Nolabel, a -> Some a | _ -> None) in
  let check_spec spec =
    if List.mem (einsum_spec_identifiers spec) name ~equal:String.equal then
      note (Printf.sprintf "the einsum spec %S reads it as an integer" spec)
  in
  let visitor =
    object (self)
      inherit Ppx_op_late.scoped_iter as super

      method! expression e =
        match e.pexp_desc with
        | Pexp_extension ({ txt = "oc"; _ }, _) -> ()
        | _ when Option.is_some (recognize_number_embedding ~own:(self#is_own_here ~own) e) ->
            let form =
              Option.value_exn (recognize_number_embedding ~own:(self#is_own_here ~own) e)
            in
            (if is_ident name form.embedded then
               let number =
                 match form.embedding with "!." -> "float" | "!.." -> "integer" | _ -> "int64"
               in
               note (Printf.sprintf "it is the %s that %s embeds" number form.embedding));
            super#expression e
        | Pexp_apply ({ pexp_desc = Pexp_ident { txt = fn; _ }; _ }, args) ->
            (match (fn, positional args) with
            | Lident name, _ when self#is_own_here ~own name -> ()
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
  if Ppx_op_late.rebinds name body then None else !found

(* The first unlabelled, unannotated parameter with [non_tensor_evidence], as the error naming the
   fix. Such a parameter is read as a tensor -- a label source without [()], a scheme's argument
   after it -- which used to be a type error at its use, naming neither. *)
let unlabelled_non_tensor ~own params body =
  let own = own_or_param ~own params in
  List.find_map params ~f:(fun param ->
      match param.pparam_desc with
      | Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt; loc }; _ }) ->
          Option.map (non_tensor_evidence ~own txt body) ~f:(fun why ->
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
let tensor_params ~own params body =
  let own = own_or_param ~own params in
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
        when tensor_operand_evidence ~own txt body && not (Ppx_op_late.rebinds txt body) ->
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

(* The scope around [e] is not known here. A name taken for the definition's own can only add
   evidence, and the translation of a marked function asks [tensor_params] again, with the scope. *)
let eligible_function (e : expression) =
  match e.pexp_desc with
  | Pexp_function ((_ :: _ as params), _, Pfunction_body body) when not (opted_out e) ->
      Option.is_some (tensor_params ~own:(fun _ -> true) params body)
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

(* The function [mark_tail] reaches, as its parameters, its body and [own] there: the stage a unit
   body returns, when it returns one directly or behind [let]s, sequences, constraints and opens. *)
let rec tail_function ~own (e : expression) =
  match e.pexp_desc with
  | Pexp_function (params, _, body) -> Some (params, function_body e body, own_or_param ~own params)
  | Pexp_let (_, bindings, body) ->
      let binds name =
        List.exists bindings ~f:(fun vb -> Set.mem (collect_pat_idents vb.pvb_pat) name)
      in
      tail_function ~own:(fun name -> binds name || own name) body
  | Pexp_open (decl, body) when Option.is_some (opened_dsl_o decl) ->
      tail_function ~own:(fun name -> own name && not (bound_by_dsl_o name)) body
  | Pexp_constraint (body, _)
  | Pexp_sequence (_, body)
  | Pexp_open (_, body)
  | Pexp_letmodule (_, _, body) ->
      tail_function ~own body
  | _ -> None

(* The schemed form of a translated function [fn] with tensor parameters [params]: [let
   __ocannl_body = fn in let __ocannl_scheme = make ~name ~arity trace in fun params -> apply
   __ocannl_scheme [args] (fun () -> __ocannl_body params)]. With an option-valued parameter, the
   [_variants] entry points, over [Tensor.t option] lists: a required tensor [x] is passed as [Some
   x], an option-valued one as it is. [at_unit]: traced at the [()] stage ([closure]), otherwise at
   the first application ([deferred]). *)
let wrap_schemed ~loc ~at_unit ~name ~params (fn : expression) =
  let open Ast_builder.Default in
  let fn = { fn with pexp_attributes = drop_attr_named scheme_attr fn.pexp_attributes } in
  let variants =
    List.exists params ~f:(fun (_, _, kind) -> match kind with Option_valued -> true | _ -> false)
  in
  let param_names = Hash_set.of_list (module String) (List.map params ~f:(fun (_, v, _) -> v)) in
  let body_var = fresh_in_set param_names "__ocannl_body" in
  let scheme_var = fresh_in_set param_names "__ocannl_scheme" in
  let vars = List.map params ~f:(fun (_, v, _) -> evar ~loc v) in
  let call =
    pexp_apply ~loc (evar ~loc body_var) (List.map2_exn params vars ~f:(fun (l, _, _) v -> (l, v)))
  in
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
  let tracer = [%expr function [%p tracer_pat] -> [%e call] | _ -> assert false] in
  let make_call = pexp_apply ~loc make [ (Labelled "name", name); shape_arg; (Nolabel, tracer) ] in
  let returned =
    pexp_function ~loc
      (List.map params ~f:(fun (l, v, _) ->
           { pparam_desc = Pparam_val (l, None, pvar ~loc v); pparam_loc = loc }))
      None
      (Pfunction_body
         [%expr [%e apply] [%e evar ~loc scheme_var] [%e tensors] (fun () -> [%e call])])
  in
  [%expr
    let [%p pvar ~loc body_var] = [%e fn] in
    let [%p pvar ~loc scheme_var] = [%e make_call] in
    [%e returned]]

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
