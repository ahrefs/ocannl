open Base
open Ppxlib
open Ppx_shared
module A = Ppxlib_ast.Ast_helper

type tensor_ref = Ident of expression | Expr of expression

type expr_type =
  | Code of { is_commented : bool }
  | Array
  | Value_of_tensor of tensor_ref
  | Grad_of_tensor of tensor_ref
  | Tensor
  | Unknown
  | Merge_value of tensor_ref
  | Merge_grad of tensor_ref
  | No_grad_tensor_intro of {
      name : string;
      name_expr : expression;
      extra_args : (string * expression) list;
    }
  | Function
  | Error

let tensor_ref_of_expr expr =
  match expr.pexp_desc with Pexp_ident _ -> Ident expr | _ -> Expr expr

let tensor_ref_expr = function Ident e | Expr e -> e
let wrap_tensor_ref ~wrap tref = Expr (wrap (tensor_ref_expr tref))

let wrap_expr_type ~wrap = function
  | Value_of_tensor t -> Value_of_tensor (wrap_tensor_ref ~wrap t)
  | Grad_of_tensor t -> Grad_of_tensor (wrap_tensor_ref ~wrap t)
  | Merge_value t -> Merge_value (wrap_tensor_ref ~wrap t)
  | Merge_grad t -> Merge_grad (wrap_tensor_ref ~wrap t)
  | (Code _ | Array | Tensor | Unknown | No_grad_tensor_intro _ | Function | Error) as typ -> typ

let expr_type_kind_name = function
  | Code _ -> "code"
  | Array -> "array"
  | Value_of_tensor _ -> "tensor `.value`"
  | Grad_of_tensor _ -> "tensor `.grad`"
  | Merge_value _ -> "tensor `.merge`"
  | Merge_grad _ -> "tensor `.grad.merge`"
  | Tensor | No_grad_tensor_intro _ -> "tensor"
  | Unknown -> "untagged expression"
  | Function -> "function"
  | Error -> "error"

let shortcut_logic_arities = function
  | "." -> Some [ 1; 2; 3 ]
  | "T" -> Some [ 1 ]
  | "@" -> Some [ 2; 3 ]
  | _ -> None

let is_shortcut_logic spec = Option.is_some (shortcut_logic_arities spec)

let check_logic_arity ~loc ~arity ~spec logic =
  match shortcut_logic_arities spec with
  | Some arities when not (List.mem arities arity ~equal:Int.equal) ->
      let names = List.map arities ~f:(function 1 -> "unary" | 2 -> "binary" | _ -> "ternary") in
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: ~logic:%S is a shortcut valid only for %s assignments" spec
           (String.concat ~sep:" and " names)
  | _ -> logic

(* The capture list belongs to the literal logic argument, just as it belongs to the literal spec of
   an einsum operator. Keep recognition separate from collecting bindings so guards do not mint
   capture references. *)
let logic_spec expr =
  match expr with
  | { pexp_desc = Pexp_constant (Pconst_string (spec, s_loc, _)); _ } ->
      Some (spec, s_loc, expr, None)
  | [%expr [%e? { pexp_desc = Pexp_constant (Pconst_string (spec, s_loc, _)); _ } as literal] []] ->
      Some (spec, s_loc, literal, None)
  | [%expr
      [%e? { pexp_desc = Pexp_constant (Pconst_string (spec, s_loc, _)); _ } as literal]
        ([%e? head] :: [%e? rest])] ->
      if String.contains spec '>' || is_shortcut_logic spec then
        Some (spec, s_loc, literal, Some (head, rest))
      else None
  | _ -> None

let is_unknown = function Unknown -> true | _ -> false

type projections_slot =
  | LHS
  | RHS1
  | RHS2
  | RHS3
  | Prod
  | Scalar
  | Nonslot
  | Undet
  | Unknown_argument
  | Labelled_spec
  | Partial_einsum of {
      spec : einsum_spec;
      supplied : projections_slot list;
      labelled : projections_slot list;
    }
  | Reindexed
  | Conflicting_slots of projections_slot list

let rec equal_projections_slot a b =
  match (a, b) with
  | LHS, LHS
  | RHS1, RHS1
  | RHS2, RHS2
  | RHS3, RHS3
  | Prod, Prod
  | Scalar, Scalar
  | Nonslot, Nonslot
  | (Reindexed | Partial_einsum _), (Reindexed | Partial_einsum _)
  | (Undet | Unknown_argument | Labelled_spec), (Undet | Unknown_argument | Labelled_spec) ->
      true
  | Conflicting_slots a, Conflicting_slots b -> List.equal equal_projections_slot a b
  | _ -> false

let rec slot_to_string = function
  | LHS -> "lhs"
  | RHS1 -> "rhs1"
  | RHS2 -> "rhs2"
  | RHS3 -> "rhs3"
  | Prod -> "pspace"
  | Scalar -> "scalar"
  | Nonslot -> "nonslot"
  | Reindexed | Partial_einsum _ -> "einsum"
  | Undet | Unknown_argument | Labelled_spec -> "?"
  | Conflicting_slots slots -> String.concat ~sep:"/" (List.map slots ~f:slot_to_string)

(** Generate a slot permutation suffix for projections_debug when slots are permuted. Returns empty
    string for canonical assignment (lhs←lhs, rhs1←rhs1, etc.), otherwise returns something like "
    [lhs←rhs1, rhs1←lhs]". *)
let slot_permutation_suffix ~lhs_slot ~rhs_slots =
  let canonical_rhs = [| RHS1; RHS2; RHS3 |] in
  let is_canonical =
    equal_projections_slot lhs_slot LHS
    && Array.for_alli rhs_slots ~f:(fun i slot ->
        i >= Array.length canonical_rhs || equal_projections_slot slot canonical_rhs.(i))
  in
  if is_canonical then ""
  else
    let parts =
      ("lhs", lhs_slot)
      :: Array.to_list
           (Array.mapi rhs_slots ~f:(fun i slot -> ("rhs" ^ Int.to_string (i + 1), slot)))
    in
    let mappings =
      List.filter_map parts ~f:(fun (target, source) ->
          let canonical_source =
            if String.equal target "lhs" then LHS
            else if String.equal target "rhs1" then RHS1
            else if String.equal target "rhs2" then RHS2
            else RHS3
          in
          if equal_projections_slot source canonical_source then None
          else Some (target ^ "←" ^ slot_to_string source))
    in
    if List.is_empty mappings then "" else " [" ^ String.concat ~sep:", " mappings ^ "]"

type result = {
  vbs : value_binding list;
      (** [vbs] are the bindings introduced by inline tensor declarations (aka. punning). These
          bindings are discharged with the whole [%cd] extension scope in scope, preserving
          definition order. *)
  typ : expr_type;
  slot : projections_slot;
  expr : expression;
      (** Depending on {!field-typ}, of type:
          - if [Code]: [Assignments.comp];
          - if [Array | Merge_value | Value_of_tensor]: [Tnode.t];
          - if [Merge_grad | Grad_of_tensor]: [Tnode.t option];
          - if [Tensor | Unknown | No_grad_tensor_intro]: [Tensor.t]. *)
}

type array_setup = {
  vb : value_binding option;
      (** This binding is generated for a non-identifier tensor expression or a wrapped
          [.value]/[.grad]/[.merge] expression, so the expression is evaluated once. It is
          discharged when an assignment is built. *)
  vb_is_new_tensor : bool;
      (** True when [vb] binds a non-identifier [Tensor | Unknown] expression (which may construct a
          fresh tensor and is therefore refused in assigned-to position). False when [vb] binds a
          wrapped existing-tensor reference ([Value_of_tensor], [Grad_of_tensor], etc.). *)
  slot : projections_slot;
  filler_typ : expr_type;
  fwd_code_or_noop : expression option;  (** Of type: [Assignments.comp]. *)
  array_opt : expression;  (** Of type: if [slot = LHS] then [Tnode.t] else [Assignments.buffer]. *)
  tensor : expression option;  (** Of type: [Tensor.t]. *)
  pun_hint_tnode : (expression * bool) option;
      (** Of type: [Ir.Tnode.Label.t]. The tnode, if any, whose label the relevant punned
          no-gradient tensor should incorporate in its label. The bool denotes whether this is a
          preferred (high quality) guess. *)
}

let make_vb ~loc ~name ~name_expr ~hint_label ~extra_args =
  let pat = A.Pat.var ~loc { loc = name_expr.pexp_loc; txt = name } in
  let label_arg =
    match hint_label with
    | None -> (Labelled "label", [%expr [ [%e name_expr] ]])
    | Some hint_label ->
        (Labelled "node_label", [%expr Ir.Tnode.Label.cons [%e name_expr] [%e hint_label]])
  in
  (* Not a [term] argument: it declares the node, and [term]'s optional arguments are fixed by
     partial applications all over. *)
  let zero_valid, extra_args =
    List.partition_tf extra_args ~f:(fun (label, _) -> String.equal label "zero_valid")
  in
  let term, args =
    match zero_valid with
    | [] -> ([%expr NTDSL.term], [ (Optional "fetch_op", [%expr None]) ])
    | (_, flag) :: _ -> ([%expr Tensor.zero_valid_term], [ (Labelled "zero_valid", flag) ])
  in
  let term_args =
    label_arg :: (args @ List.map extra_args ~f:(fun (label, arg) -> (Labelled label, arg)))
  in
  let term_call = A.Exp.apply ~loc term term_args in
  let v = [%expr [%e term_call] ()] in
  let vb = A.Vb.mk ~loc pat v in
  vb

(** [source_ordered_list ~loc ~prefix exprs] is the list expression of [exprs], evaluated in source
    order (gh-ocannl-1770). Members of a [%cd] sequence have effects whose order decides values: the
    first member naming a forward-root tensor embeds its forward code ([Tensor.embed_forward_code]),
    and the members run in list order. Evaluated right to left, as a list literal is, an earlier
    member would read a root a later one computes. *)
let source_ordered_list ~loc ~prefix exprs =
  in_source_order ~loc ~prefix exprs ~f:(Ast_builder.Default.elist ~loc)

(** Whether [expr] names the unqualified identifier [name]. A declared tensor is never its own label
    hint (gh-ocannl-2056): the declaration is a non-recursive [let name = NTDSL.term ~label ()], so
    a hint reading [name] -- [{ x } =: x + 1], [{ x } =: x.value + y] -- is unbound in it, or, where
    an outer [name] is in scope, labels the new tensor after a tensor the assignment does not read.
*)
let mentions_ident name expr =
  let found = ref false in
  let finder =
    object
      inherit Ast_traverse.iter as super

      method! expression e =
        (match e.pexp_desc with
        | Pexp_ident { txt = Lident n; _ } when String.equal n name -> found := true
        | _ -> ());
        super#expression e
    end
  in
  finder#expression expr;
  !found

(** The expression argument is of type: [Assignments.t]. *)
let assignment ~punned ~lhs ~rhses ?(lhs_var = "lhs") ?body_for_lhs ?raw_body () =
  let setups = lhs :: rhses in
  let body, is_for_lhs =
    match (body_for_lhs, raw_body) with
    | Some body_for_lhs, None ->
        let loc = body_for_lhs.pexp_loc in
        ( [%expr
            Stdlib.Option.fold ~none:Ir.Assignments.Noop
              ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
              [%e body_for_lhs]],
          true )
    | None, Some raw_body -> (raw_body, false)
    | _ -> assert false
  in
  let loc = body.pexp_loc in
  let forward_args =
    if lhs.vb_is_new_tensor then []
    else List.filter_map setups ~f:(fun { fwd_code_or_noop; _ } -> fwd_code_or_noop)
  in
  let rhses_hints = List.filter_map rhses ~f:(fun sup -> sup.pun_hint_tnode) in
  let vbs, body =
    match lhs.filler_typ with
    | No_grad_tensor_intro { name; name_expr; extra_args } -> (
        let good_hints, bad_hints =
          List.partition_tf ~f:snd
          @@ List.filter rhses_hints ~f:(fun (hint, _) -> not (mentions_ident name hint))
        in
        let hint_data = Option.first_some (List.hd good_hints) (List.hd bad_hints) in
        let hint_label = Option.map ~f:fst hint_data in
        let vbs = [ make_vb ~loc ~name ~name_expr ~hint_label ~extra_args ] in
        match hint_data with
        | None -> (vbs, body)
        | Some data -> (
            match Hashtbl.add punned ~key:name ~data with
            | `Ok -> (vbs, body)
            | `Duplicate ->
                ( no_vbs,
                  Ast_builder.Default.pexp_extension ~loc
                  @@ Location.error_extensionf ~loc
                       "ppx_ocannl %%cd: duplicate inline declaration of no-gradient tensor %s" name
                )))
    | _ -> (no_vbs, body)
  in
  let body =
    (* Note: this is not a binding from an inline declaration, it's a temporary binding. *)
    if lhs.vb_is_new_tensor then
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: the assigned-to position cannot be an expression building a new tensor"
    else body
  in
  let tensor_vbs = List.filter_map rhses ~f:(fun rhs -> rhs.vb) in
  let body =
    (* A hand-written body's own assignments own no tensor fragment (gh-ocannl-1724). *)
    [%expr Ir.Assignments.to_comp [%e body]]
  in
  (* The operands' forward code, then the assignment, evaluated in that order: an operand can embed
     a root that a later operand names. *)
  let comps = source_ordered_list ~loc ~prefix:"__cd_fwd" (forward_args @ [ body ]) in
  let body = [%expr Ir.Assignments.sequence [%e comps]] in
  let body =
    if List.is_empty tensor_vbs then body else A.Exp.let_ ~loc Nonrecursive tensor_vbs body
  in
  let expr =
    if is_for_lhs then
      let lhs_pat = Ast_builder.Default.pvar ~loc lhs_var in
      [%expr
        Stdlib.Option.value
          (Stdlib.Option.map (fun [%p lhs_pat] -> [%e body]) [%e lhs.array_opt])
          ~default:Ir.Assignments.empty_comp]
    else body
  in
  let expr =
    match lhs.vb with
    | Some vb when not lhs.vb_is_new_tensor -> A.Exp.let_ ~loc Nonrecursive [ vb ] expr
    | _ -> expr
  in
  { vbs; typ = Code { is_commented = false }; slot = Nonslot; expr }

(* The [Prod] (product-space) slot needs the filler's tensor to read its dimensions — the
   product-space tensor's axes interleave the product components with non-iterated (dimension-1)
   axes of its (proxy-inferred) shape, so the identity projection is derived per-tensor by
   [Ir.Indexing.prod_project_for]. *)
let prod_slot_tensor_dims debug loc (setup : array_setup) =
  match setup.tensor with
  | Some t -> [%expr Ir.Tnode.dims_array [%e t].Tensor.value]
  | None ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: the product-space (_pspace) slot at %s requires a tensor filler" debug

let conflicting_slots_error ~loc debug slots =
  Ast_builder.Default.pexp_extension ~loc
  @@ Location.error_extensionf ~loc
       "ppx_ocannl %%cd: operand at %s needs one projection but has conflicting slots (%s). \
        Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands \
        separate (e.g. mul3), or pass ~projections explicitly."
       debug
       (String.concat ~sep:", " (List.map slots ~f:slot_to_string))

let reindexed_error ~loc debug =
  Ast_builder.Default.pexp_extension ~loc
  @@ Location.error_extensionf ~loc
       "ppx_ocannl %%cd: cannot verify that the einsum at %s preserves operand axes in order. Use \
        a slot-named intermediate or pass ~projections explicitly."
       debug

let project_p_slot debug loc (setup : array_setup) =
  match setup.slot with
  | LHS -> [%expr p.project_lhs]
  | RHS1 -> [%expr p.project_rhs.(0)]
  | RHS2 -> [%expr p.project_rhs.(1)]
  | RHS3 -> [%expr p.project_rhs.(2)]
  | Prod -> [%expr Ir.Indexing.prod_project_for p ~dims:[%e prod_slot_tensor_dims debug loc setup]]
  | Scalar -> [%expr [| Ir.Indexing.Fixed_idx 0 |]]
  | Nonslot ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: not a valid accumulation/assignment slot filler at %s" debug
  | Undet | Unknown_argument | Labelled_spec ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: insufficient slot filler information at %s %s" debug
           "(incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed \
            tensor)"
  | Reindexed | Partial_einsum _ -> reindexed_error ~loc debug
  | Conflicting_slots slots -> conflicting_slots_error ~loc debug slots

let project_p_dims debug loc (setup : array_setup) =
  match setup.slot with
  | LHS -> [%expr p.lhs_dims]
  | RHS1 -> [%expr p.rhs_dims.(0)]
  | RHS2 -> [%expr p.rhs_dims.(1)]
  | RHS3 -> [%expr p.rhs_dims.(2)]
  | Prod -> prod_slot_tensor_dims debug loc setup
  | Scalar -> [%expr [| 1 |]]
  | Nonslot ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: not a valid accumulation/assignment slot filler at %s" debug
  | Undet | Unknown_argument | Labelled_spec ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: insufficient slot filler information at %s %s" debug
           "(incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed \
            tensor)"
  | Reindexed | Partial_einsum _ -> reindexed_error ~loc debug
  | Conflicting_slots slots -> conflicting_slots_error ~loc debug slots

let guess_pun_hint ~no_filler_label ~punned ~bad_pun_hints filler_typ filler =
  let loc = filler.pexp_loc in
  let hint = [%expr [%e filler].Ir.Tnode.label] in
  match (filler_typ, filler, no_filler_label) with
  | (Code _ | Function | Error), _, _ -> None
  | _, { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }, _ when Set.mem bad_pun_hints name ->
      None
  | Array, _, false -> Some (hint, false)
  | (Tensor | Unknown), { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }, _
    when Hashtbl.mem punned name ->
      Hashtbl.find punned name
  | (Tensor | Unknown), { pexp_desc = Pexp_ident _; _ }, _ ->
      Some ([%expr [%e filler].Tensor.value.Ir.Tnode.label], true)
  | (Tensor | Unknown), _, false -> Some ([%expr [%e filler].Tensor.value.Ir.Tnode.label], false)
  | ( ( Value_of_tensor (Ident { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ })
      | Grad_of_tensor (Ident { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ })
      | Merge_value (Ident { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ })
      | Merge_grad (Ident { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }) ),
      _,
      _ )
    when Set.mem bad_pun_hints name ->
      None
  | ( ( Value_of_tensor (Ident { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ })
      | Grad_of_tensor (Ident { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ })
      | Merge_value (Ident { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ })
      | Merge_grad (Ident { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }) ),
      _,
      _ )
    when Hashtbl.mem punned name ->
      Hashtbl.find punned name
  | ( ( Value_of_tensor (Ident t)
      | Grad_of_tensor (Ident t)
      | Merge_value (Ident t)
      | Merge_grad (Ident t) ),
      _,
      false ) ->
      Some ([%expr [%e t].Tensor.value.Ir.Tnode.label], true)
  | ( ( Value_of_tensor (Expr _)
      | Grad_of_tensor (Expr _)
      | Merge_value (Expr _)
      | Merge_grad (Expr _) ),
      _,
      _ ) ->
      None
  | No_grad_tensor_intro { name; _ }, _, _ -> Hashtbl.find punned name
  | _, _, true -> None

let empty_comp ~loc = [%expr Ir.Assignments.empty_comp]

(* Collect identifier-shaped string tokens inside unexpanded nested quotations (e.g. nested [%cd] or
   [%op] einsum specs that ppxlib expands after the enclosing [%cd]), skipping [%ocaml.error]
   diagnostic payloads and plain non-extension strings such as [slot_permutation_suffix]. *)
let nested_extension_string_tokens_visitor used =
  let tok_visitor = string_tokens_visitor used in
  object
    inherit Ast_traverse.iter as super

    method! extension ((name, payload) as ext) =
      if not (String.equal name.txt "ocaml.error") then tok_visitor#payload payload;
      super#extension ext
  end

let setup_array ~fresh_ident ~punned ~bad_pun_hints ~for_slot
    { typ = filler_typ; slot; expr = filler; vbs } =
  let loc = filler.pexp_loc in
  let is_lhs = match for_slot with LHS -> true | _ -> false in
  let opt_buffer tn =
    if is_lhs then [%expr Some [%e tn]] else [%expr Some (Ir.Assignments.Node [%e tn])]
  in
  let buffer opt_tn =
    if is_lhs then opt_tn
    else [%expr Stdlib.Option.map (fun tn -> Ir.Assignments.Node tn) [%e opt_tn]]
  in
  let pun_hint_tnode no_filler_label =
    guess_pun_hint ~no_filler_label ~punned ~bad_pun_hints filler_typ filler
  in
  let default_setup no_filler_label =
    {
      vb = None;
      vb_is_new_tensor = false;
      fwd_code_or_noop = None;
      filler_typ;
      slot;
      array_opt = opt_buffer [%expr [%e filler].Tensor.value];
      tensor = None;
      pun_hint_tnode = pun_hint_tnode no_filler_label;
    }
  in
  let fwd_code_of t =
    Some
      [%expr
        if Tensor.is_fwd_root [%e t] then Tensor.embed_forward_code [%e t] else [%e empty_comp ~loc]]
  in
  let bind_temp expr =
    let base =
      match for_slot with
      | LHS -> "__cd_lhs"
      | RHS1 -> "__cd_rhs1"
      | RHS2 -> "__cd_rhs2"
      | RHS3 -> "__cd_rhs3"
      | Prod | Scalar | Nonslot | Undet | Unknown_argument | Labelled_spec | Reindexed
      | Partial_einsum _ | Conflicting_slots _ ->
          "__cd_tensor"
    in
    let name = fresh_ident base in
    let pat = Ast_builder.Default.pvar ~loc name in
    let t = Ast_builder.Default.evar ~loc name in
    (Some (A.Vb.mk ~loc pat expr), t)
  in
  match (List.is_empty vbs, filler_typ) with
  | _, Error -> { (default_setup true) with array_opt = filler; tensor = Some filler }
  | (false, _ | _, No_grad_tensor_intro _) when not is_lhs ->
      {
        (default_setup false) with
        array_opt =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "ppx_ocannl %%cd: inline tensor declarations are not allowed in assignment \
                right-hand side, to prevent over-use in locations with less label information";
      }
  | _, (Tensor | Unknown)
    when match filler with { pexp_desc = Pexp_ident _; _ } -> true | _ -> false ->
      let t = filler in
      { (default_setup false) with fwd_code_or_noop = fwd_code_of t; tensor = Some t }
  | _, Value_of_tensor (Ident t) ->
      {
        (default_setup false) with
        fwd_code_or_noop = fwd_code_of t;
        array_opt = opt_buffer [%expr [%e t].Tensor.value];
        tensor = Some t;
      }
  | _, Value_of_tensor (Expr t_expr) ->
      let vb, t = bind_temp t_expr in
      {
        (default_setup true) with
        vb;
        fwd_code_or_noop = fwd_code_of t;
        array_opt = opt_buffer [%expr [%e t].Tensor.value];
        tensor = Some t;
      }
  | _, (Tensor | Unknown) ->
      (* Need to bind the expression computing the tensor so we don't recompute it. *)
      let vb, t = bind_temp filler in
      {
        (default_setup true) with
        vb;
        vb_is_new_tensor = true;
        fwd_code_or_noop = fwd_code_of t;
        array_opt = opt_buffer [%expr [%e t].Tensor.value];
        tensor = Some t;
      }
  | _, No_grad_tensor_intro _ ->
      (* Inline tensors are not allowed to have forward code, but they are embedded. *)
      let fwd_code_or_noop = Some [%expr Ir.Assignments.embed_node [%e filler].Tensor.value] in
      { (default_setup false) with fwd_code_or_noop; tensor = Some filler }
  | _, Function ->
      {
        (default_setup false) with
        fwd_code_or_noop = Some filler;
        array_opt =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "ppx_ocannl %%cd: a syntactic function in place of an array is not supported";
      }
  | _, Code _ ->
      {
        (default_setup false) with
        fwd_code_or_noop = Some filler;
        array_opt =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "ppx_ocannl %%cd: code cannot be used as an assignment operand; assign to the \
                target in an earlier statement, then reference that target";
      }
  | _, Array -> { (default_setup false) with array_opt = opt_buffer filler }
  | _, Grad_of_tensor (Ident t) ->
      { (default_setup false) with array_opt = buffer filler; tensor = Some t }
  | _, Grad_of_tensor (Expr t_expr) ->
      let vb, t = bind_temp t_expr in
      {
        (default_setup true) with
        vb;
        array_opt = buffer [%expr Stdlib.Option.map (fun d -> d.Tensor.grad) [%e t].Tensor.diff];
        tensor = Some t;
      }
  | _, (Merge_value _ | Merge_grad _) when is_lhs ->
      let err =
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: merge buffers cannot be assigned to"
      in
      { (default_setup true) with array_opt = err; tensor = Some err }
  | _, Merge_value (Expr t_expr) ->
      let vb, t = bind_temp t_expr in
      {
        (default_setup true) with
        vb;
        array_opt = [%expr Some (Ir.Assignments.Merge_buffer [%e t].Tensor.value)];
        tensor = Some t;
      }
  | _, Merge_value (Ident t) ->
      {
        (default_setup false) with
        array_opt = [%expr Some (Merge_buffer [%e filler])];
        tensor = Some t;
      }
  | _, Merge_grad (Expr t_expr) ->
      let vb, t = bind_temp t_expr in
      {
        (default_setup true) with
        vb;
        array_opt =
          [%expr
            Stdlib.Option.map
              (fun tn -> Ir.Assignments.Merge_buffer tn)
              (Stdlib.Option.map (fun d -> d.Tensor.grad) [%e t].Tensor.diff)];
        tensor = Some t;
      }
  | _, Merge_grad (Ident t) ->
      {
        (default_setup false) with
        array_opt = [%expr Stdlib.Option.map (fun tn -> Ir.Assignments.Merge_buffer tn) [%e filler]];
        tensor = Some t;
      }

let args_for ~loc = function
  | { filler_typ = Merge_grad _; tensor = Some t; _ } -> (t, [%expr true], [%expr true])
  | { filler_typ = Grad_of_tensor _; tensor = Some t; _ } -> (t, [%expr true], [%expr false])
  | { filler_typ = Merge_value _; tensor = Some t; _ } -> (t, [%expr false], [%expr true])
  | { filler_typ = _; tensor = Some t; _ } -> (t, [%expr false], [%expr false])
  | { filler_typ = Code _; array_opt; _ } -> (array_opt, [%expr false], [%expr false])
  | _ ->
      ( Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc
             "ppx_ocannl %%cd: cannot use `~logic` (infer shapes) for arrays, use tensors or \
              `.value` or `.grad` notation",
        [%expr false],
        [%expr false] )

let agreed_slot slots =
  let flat = List.concat_map slots ~f:(function Conflicting_slots ss -> ss | s -> [ s ]) in
  let distinct =
    List.fold_left flat ~init:[] ~f:(fun acc s ->
        if List.mem acc s ~equal:equal_projections_slot then acc else s :: acc)
    |> List.rev
  in
  match distinct with
  | _ when List.mem distinct Reindexed ~equal:equal_projections_slot -> Reindexed
  | [ (Undet | Unknown_argument) ]
    when List.exists flat ~f:(function Labelled_spec -> true | _ -> false) ->
      Labelled_spec
  | [ Undet ] when List.exists flat ~f:(function Unknown_argument -> true | _ -> false) ->
      Unknown_argument
  | [ single ] -> single
  | [] -> Undet
  | multiple -> Conflicting_slots multiple

(* Inspect only the forms [transl] visits, constraints and calls (all arities and labels). In
   untouched OCaml arguments, literals, constructors, lists and arrays are data, not tensor
   expressions. Other forms, including [%oc], stay unknown. An unknown head may be an operator or
   helper. An unknown argument needs a named part to vouch for the result's projection. Filter
   before flattening so an inner branch conflict survives. A visible change of axes cannot be
   justified by a sibling's slot either. *)
let application_slot ~head args =
  let slots = head :: args in
  let named =
    List.filter slots ~f:(function
      | LHS | RHS1 | RHS2 | RHS3 | Prod | Conflicting_slots _ | Reindexed | Partial_einsum _ -> true
      | Scalar | Nonslot | Undet | Unknown_argument | Labelled_spec -> false)
  in
  match (head, named) with
  (* A labelled spec has no known mapping from arguments to axes. Until an operand names a slot, it
     is an unknown result that may still be applied, as in [(cast ~spec) t1 ()]. *)
  | Labelled_spec, [] -> Labelled_spec
  | Labelled_spec, _ -> Reindexed
  | _, [] ->
      (* [(f x) y] has the same arguments as [f x y]. Only the helper itself can be ignored when a
         partial application becomes the next call's head. *)
      let unknown =
        match head with
        | Unknown_argument -> true
        | _ -> List.mem args Undet ~equal:equal_projections_slot
      in
      if unknown then Unknown_argument
      else if List.mem slots Scalar ~equal:equal_projections_slot then Scalar
      else Undet
  | _, named -> agreed_slot named

(* AxisKey includes kind, position and anchoring end. The map omits the row variables at the splits.
   Placeholders and computed indices do not establish a shared axis identity. *)
let same_axes (a : Einsum_parser.parsed_axis_labels) (b : Einsum_parser.parsed_axis_labels) =
  let same_label x y =
    match (x, y) with
    | Einsum_parser.Label x, Einsum_parser.Label y -> (not (String.equal x "_")) && String.equal x y
    | _ -> false
  in
  Option.equal String.equal a.bcast_batch b.bcast_batch
  && Option.equal String.equal a.bcast_input b.bcast_input
  && Option.equal String.equal a.bcast_output b.bcast_output
  && Map.equal same_label a.labels b.labels

let einsum_slot ?(partial = Reindexed) spec slots =
  match application_slot ~head:Nonslot slots with
  | (Conflicting_slots _ | Reindexed) as error -> error
  | slot -> (
      match spec with
      | Spec_ident _ -> Reindexed
      | Spec_literal { spec_str; _ } -> (
          match Einsum_parser.einsum_of_spec spec_str with
          | exception Einsum_parser.Parse_error _ -> Reindexed
          | operands, result -> (
              match List.zip operands slots with
              | Unequal_lengths when List.length slots < List.length operands -> partial
              | Ok pairs
                when List.for_all pairs ~f:(function
                       | _, (Undet | Unknown_argument | Labelled_spec | Nonslot) -> true
                       | _, Scalar when not (equal_projections_slot slot Scalar) -> true
                       | axes, _ -> same_axes axes result) ->
                  slot
              | _ -> Reindexed)))

let is_spec_argument = function (Labelled "spec" | Optional "spec"), _ -> true | _ -> false

(* Slot selection also sees qualified calls. Spec substitution remains restricted to the unqualified
   functions recognized by [named_form_spec]. *)
let rec call_name ~own fn =
  match fn.pexp_desc with
  (* An own [|>] or [@@] takes two arguments. Neither is the head of a call. *)
  | Pexp_ident { txt = Lident name; _ } when Set.mem own name && is_operator name -> None
  | Pexp_ident { txt = Lident name | Ldot (_, name); _ } -> Some name
  | Pexp_constraint (fn, _) | Pexp_open (_, fn) -> call_name ~own fn
  (* In [(einsum1 ~label) spec t1] the first positional argument still supplies the spec. *)
  | Pexp_apply (fn, args)
    when List.for_all args ~f:(function Nolabel, _ -> false | arg -> not (is_spec_argument arg)) ->
      call_name ~own fn
  | _ -> None

(* A positional spec can precede its operands across several calls. Only a direct application
   (including [@@] and [|>]) can complete it. In any other context it still cannot justify a
   slot. *)
let named_einsum_slot spec supplied labelled =
  let partial = Partial_einsum { spec; supplied; labelled } in
  match einsum_slot ~partial spec supplied with
  | Partial_einsum _ -> partial
  | result -> application_slot ~head:Nonslot (result :: labelled)

let apply_slot ~head operands labelled =
  match head with
  | Partial_einsum prev ->
      named_einsum_slot prev.spec (prev.supplied @ operands) (prev.labelled @ labelled)
  | _ -> application_slot ~head (operands @ labelled)

let call_slot ~own expr ~head slots =
  match expr.pexp_desc with
  | Pexp_apply (fn, args) -> (
      let parts () =
        List.partition_map (List.zip_exn args slots) ~f:(function
          | (Nolabel, arg), slot -> First (arg, slot)
          | _, slot -> Second slot)
      in
      (* Outside [O] the final unit runs the operation and has no spec side. *)
      let operands args =
        match List.rev args with
        | ([%expr ()], _) :: rest -> List.rev_map rest ~f:snd
        | _ -> List.map args ~f:snd
      in
      match (call_name ~own fn, slots) with
      | Some "@@", [ f; x ] | Some "|>", [ x; f ] -> apply_slot ~head:f [ x ] []
      | Some name, _
        when List.mem Einsum_parser.named_spec_functions name ~equal:String.equal
             && not (List.mem Einsum_parser.concat_spec_functions name ~equal:String.equal) -> (
          let positional, labelled = parts () in
          match positional with
          | [] -> application_slot ~head labelled
          | (spec, _) :: args ->
              let spec =
                match spec.pexp_desc with
                | Pexp_constant (Pconst_string (spec_str, _, _)) ->
                    Spec_literal { spec_str; spec_loc = spec.pexp_loc; captures = None }
                | _ -> Spec_ident spec
              in
              (* Earlier labelled arguments still contribute their slots. *)
              let labelled = match head with Undet -> labelled | _ -> head :: labelled in
              named_einsum_slot spec (operands args) labelled)
      | _ -> (
          match head with
          | Partial_einsum _ ->
              let positional, labelled = parts () in
              apply_slot ~head (operands positional) labelled
          | _ -> application_slot ~head slots))
  | _ -> assert false

(* Under [NTDSL.O], a name that [O] binds is the DSL's again. What another module binds is unknown
   here. *)
let own_under_open own decl =
  if Option.is_some (opened_dsl_o decl) then Set.filter own ~f:(Fn.non bound_by_dsl_o) else own

(* Do not translate held-back arguments, even speculatively: translation can register bindings and
   would give plain OCaml numbers and lists tensor semantics. *)
let rec as_written_slot ~identifier ~own ~bound expr =
  let read = as_written_slot ~identifier ~own ~bound in
  (* Only inner bindings hide slot names like [t1]. Both inner and enclosing bindings can supply an
     operator that OCaml will call instead of the DSL's (gh-ocannl-3266). *)
  let bind (own, bound) pat =
    let names = collect_pat_idents pat in
    (Set.union own names, Set.union bound names)
  in
  let cases scope cs =
    agreed_slot
      (List.map cs ~f:(fun c ->
           let own, bound = bind scope c.pc_lhs in
           as_written_slot ~identifier ~own ~bound c.pc_rhs))
  in
  let call fn args =
    let specs, args = List.partition_tf args ~f:is_spec_argument in
    let slots = List.map args ~f:(fun (_, a) -> read a) in
    if List.is_empty specs then call_slot ~own expr ~head:(read fn) slots
    else application_slot ~head:Labelled_spec (read fn :: slots)
  in
  match expr with
  | { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ } ->
      if Set.mem bound name then Undet else identifier expr
  | { pexp_desc = Pexp_apply (fn, args); _ }
    when Option.exists (replaced_operator expr) ~f:(Set.mem own) ->
      call fn args
  | [%expr !.[%e? _]] | [%expr !..[%e? _]] -> Scalar
  | [%expr [%e? x] **. [%e? _]]
  | [%expr [%e? x].value]
  | [%expr [%e? x].grad]
  | [%expr [%e? x].merge] ->
      read x
  | _ when Option.is_some (recognize_einsum expr) ->
      let form = Option.value_exn (recognize_einsum expr) in
      einsum_slot form.spec
        (match form.operands with
        | Einsum_unary x -> [ read x ]
        | Einsum_binary (x, y) -> [ read x; read y ])
  | _ -> (
      match expr.pexp_desc with
      | Pexp_apply (fn, args) -> call fn args
      | Pexp_constraint (x, _) | Pexp_letmodule (_, _, x) -> read x
      | Pexp_open (decl, x) -> as_written_slot ~identifier ~own:(own_under_open own decl) ~bound x
      | Pexp_function (params, _, body) -> (
          let own, bound =
            List.fold params ~init:(own, bound) ~f:(fun scope p ->
                match p.pparam_desc with
                | Pparam_val (_, _, pat) -> bind scope pat
                | Pparam_newtype _ -> scope)
          in
          match body with
          | Pfunction_body x -> as_written_slot ~identifier ~own ~bound x
          | Pfunction_cases (cs, _, _) -> cases (own, bound) cs)
      | Pexp_ifthenelse (_, a, Some b) -> agreed_slot [ read a; read b ]
      | Pexp_match (_, cs) -> cases (own, bound) cs
      | Pexp_constant _ | Pexp_construct _ | Pexp_variant _ | Pexp_array _ -> Nonslot
      | _ -> Undet)

let combine_branch_slot ~typ slots =
  match typ with
  | Code _ -> Nonslot
  | Function | Error -> Undet
  | Array | Value_of_tensor _ | Grad_of_tensor _ | Merge_value _ | Merge_grad _ | Tensor | Unknown
  | No_grad_tensor_intro _ ->
      agreed_slot slots

(* Combines the translated branch tags of [if ... then ... else ...] and [match ... with ...]
   wrappers (gh-ocannl-2918). Scope boundary: covers the four wrapper forms in [transl]
   ([Pexp_ifthenelse], [Pexp_match], [Pexp_open], [Pexp_letmodule]) over [Value_of_tensor],
   [Grad_of_tensor], [Merge_value] and [Merge_grad], plus branch-kind checking across all
   [expr_type] constructors. Deliberately does not cover [%op] operands, wrappers around plain
   [Tensor]/[Unknown] expressions on LHS (still refused by [vb_is_new_tensor]), or other OCaml
   expression wrappers ([try], [let exception], type constraints around [.value]). *)
let combine_branch_types ~rebuild typs =
  if List.exists typs ~f:(function Error -> true | _ -> false) then Ok Error
  else
    let all_tensor_refs extract wrap_ctor =
      match Option.all (List.map typs ~f:extract) with
      | None -> None
      | Some trefs ->
          let rebuilt = rebuild (List.map trefs ~f:tensor_ref_expr) in
          Some (Ok (wrap_ctor (Expr rebuilt)))
    in
    let first_match =
      List.find_map
        [
          all_tensor_refs
            (function Value_of_tensor r -> Some r | _ -> None)
            (fun r -> Value_of_tensor r);
          all_tensor_refs
            (function Grad_of_tensor r -> Some r | _ -> None)
            (fun r -> Grad_of_tensor r);
          all_tensor_refs (function Merge_value r -> Some r | _ -> None) (fun r -> Merge_value r);
          all_tensor_refs (function Merge_grad r -> Some r | _ -> None) (fun r -> Merge_grad r);
        ]
        ~f:Fn.id
    in
    match first_match with
    | Some res -> res
    | None ->
        if List.for_all typs ~f:(function Array -> true | _ -> false) then Ok Array
        else if List.for_all typs ~f:is_unknown then Ok Unknown
        else if
          List.for_all typs ~f:(function Code _ | Unknown -> true | _ -> false)
          && List.exists typs ~f:(function Code _ -> true | _ -> false)
        then
          let is_commented =
            List.for_all typs ~f:(function Code { is_commented = true } -> true | _ -> false)
          in
          Ok (Code { is_commented })
        else if
          List.for_all typs ~f:(function Function | Unknown -> true | _ -> false)
          && List.exists typs ~f:(function Function -> true | _ -> false)
        then Ok Function
        else if
          List.for_all typs ~f:(function
            | Tensor | No_grad_tensor_intro _ | Unknown -> true
            | _ -> false)
        then Ok Tensor
        else
          let seen = Hash_set.create (module String) in
          let kinds =
            List.filter_map typs ~f:(fun typ ->
                let name = expr_type_kind_name typ in
                if Hash_set.mem seen name then None
                else (
                  Hash_set.add seen name;
                  Some name))
          in
          Error (String.concat ~sep:", " kinds)

let combine_branches ~loc ~form ~rebuild results =
  let vbs = reduce_vbss (List.map results ~f:(fun r -> r.vbs)) in
  let expr = rebuild (List.map results ~f:(fun r -> r.expr)) in
  match combine_branch_types ~rebuild (List.map results ~f:(fun r -> r.typ)) with
  | Ok typ ->
      let slot = combine_branch_slot ~typ (List.map results ~f:(fun r -> r.slot)) in
      { vbs; typ; slot; expr }
  | Error kinds ->
      {
        vbs;
        typ = Error;
        slot = Undet;
        expr =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "ppx_ocannl %%cd: %s branches have incompatible kinds (%s)" form kinds;
      }

(** Helper function to translate cases (for Pexp_match and Pfunction_cases). *)
let translate_cases ~bad_pun_hints ~own ~proj_in_scope transl cases =
  List.unzip
  @@ List.map cases ~f:(fun ({ pc_lhs; pc_rhs; _ } as c) ->
      let own = Set.union own (collect_pat_idents pc_lhs) in
      let res = transl ~bad_pun_hints ~own ~proj_in_scope pc_rhs in
      (res, { c with pc_rhs = res.expr }))

let table_keys tbl =
  Hashtbl.keys tbl |> List.sort ~compare:String.compare |> String.concat ~sep:", "

let lookup_assignment_op ~loc accu_op =
  loc
  |> Option.value_or_thunk (Hashtbl.find assignment_ops accu_op) ~default:(fun () _loc ->
      ( false,
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc
             "ppx_ocannl %%cd: expected an assignment operator, one of: %s (`=:`-prefixed forms \
              initialize the target to the neutral element first)"
             (table_keys assignment_ops) ))

let lookup_unary_op ~loc un_op =
  loc
  |> Option.value_or_thunk (Hashtbl.find unary_ops un_op) ~default:(fun () loc ->
      ( [%expr Shape.Pointwise_un],
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: expected a unary operator, one of: %s"
             (table_keys unary_ops) ))

let lookup_vec_unary_op ~loc vec_un_op =
  loc
  |> Option.value_or_thunk (Hashtbl.find vec_unary_ops vec_un_op) ~default:(fun () loc ->
      ( [%expr Shape.Uint4x32_to_prec],
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc
             "ppx_ocannl %%cd: expected a vector unary operator, one of: %s; found: %s"
             (table_keys vec_unary_ops) vec_un_op ))

let lookup_binary_op ~loc bin_op =
  loc
  |> Option.value_or_thunk (Hashtbl.find binary_ops bin_op) ~default:(fun () _loc ->
      ( [%expr Shape.Pointwise_bin],
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: expected a binary operator, one of: %s"
             (table_keys binary_ops) ))

let lookup_ternary_op ~loc tern_op =
  loc
  |> Option.value_or_thunk (Hashtbl.find ternary_ops tern_op) ~default:(fun () _loc ->
      ( [%expr Shape.Pointwise_tern],
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: expected a ternary operator, one of: %s"
             (table_keys ternary_ops) ))

let shape_infer loc (lhs : result) =
  match (lhs.slot, lhs.typ) with
  | LHS, No_grad_tensor_intro _ ->
      [%expr Shape.infer_equal [%e lhs.expr].Tensor.shape t.Tensor.shape]
  | RHS1, No_grad_tensor_intro _ ->
      [%expr Shape.infer_equal [%e lhs.expr].Tensor.shape t1.Tensor.shape]
  | RHS2, No_grad_tensor_intro _ ->
      [%expr Shape.infer_equal [%e lhs.expr].Tensor.shape t2.Tensor.shape]
  | RHS3, No_grad_tensor_intro _ ->
      [%expr Shape.infer_equal [%e lhs.expr].Tensor.shape t3.Tensor.shape]
  | Prod, No_grad_tensor_intro _ ->
      (* Product-space intermediate (gh-512): its shape is the operation's product-space proxy —
         result axes then contracted axes; see [Shape.product_space_shape]. *)
      [%expr
        Shape.infer_equal [%e lhs.expr].Tensor.shape
          (Stdlib.Lazy.force projections.Tensor.product_shape)]
  | _ -> [%expr ()]

(* An assignment's operation over its right-hand-side operands, with the operator ['op] as written
   ([string]) or as translated ([expression]). *)
type 'op operation =
  | Unary of { op : 'op; rhs : expression }
  | Binary of { op : 'op; rhs1 : expression; rhs2 : expression }
  | Ternary of { op : 'op; rhs1 : expression; rhs2 : expression; rhs3 : expression }

let operands = function
  | Unary { rhs; _ } -> [ rhs ]
  | Binary { rhs1; rhs2; _ } -> [ rhs1; rhs2 ]
  | Ternary { rhs1; rhs2; rhs3; _ } -> [ rhs1; rhs2; rhs3 ]

(* What an assignment with explicit projections writes into its left-hand side. *)
type assign_kind =
  | Accum_op of { initialize_neutral : bool; accum : expression; operation : expression operation }
  | Set_vec_unop of { op : expression; rhs : expression }
      (** Vector unary operations do not accumulate: they set the values directly. *)

(* An assignment whose projections are [projections] if given, else the enclosing definition's
   [projections] re-slotted by the operands' slots; [trace] is the string the projections' debug
   trace records for it. *)
let process_assign ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~kind ~trace ~lhs ?projections
    ~proj_in_scope () =
  let lhs_result = loop ~proj_in_scope:true lhs in
  let setup_l = setup_array ~fresh_ident ~punned ~bad_pun_hints ~for_slot:LHS lhs_result in
  let rhses =
    match kind with
    | Accum_op { operation; _ } -> operands operation
    | Set_vec_unop { rhs; _ } -> [ rhs ]
  in
  let rhses =
    List.zip_exn
      (List.take [ (RHS1, "RHS1"); (RHS2, "RHS2"); (RHS3, "RHS3") ] (List.length rhses))
      rhses
  in
  let setup_rs =
    List.map rhses ~f:(fun ((slot, _), rhs) ->
        setup_array ~fresh_ident ~punned ~bad_pun_hints ~for_slot:slot @@ loop ~proj_in_scope rhs)
  in
  let prjs_binding, projections_lazy, projections_debug =
    match projections with
    | Some ({ pexp_desc = Pexp_ident _; _ } as prjs) ->
        (None, [%expr [%e prjs].Tensor.projections], [%expr [%e prjs].Tensor.projections_debug])
    | Some prjs ->
        (* Bind non-identifier [~projections] expressions once so side effects and tensor
           construction are not duplicated across [.projections] and [.projections_debug]
           (gh-ocannl-2956). *)
        let prjs_var = fresh_ident "__cd_projections" in
        let prjs_expr = Ast_builder.Default.evar ~loc:prjs.pexp_loc prjs_var in
        ( Some (prjs_var, prjs),
          [%expr [%e prjs_expr].Tensor.projections],
          [%expr [%e prjs_expr].Tensor.projections_debug] )
    | None ->
        let lhs_dims = project_p_dims "LHS" lhs.pexp_loc setup_l in
        let rhs_dims =
          List.map2_exn rhses setup_rs ~f:(fun ((_, debug), rhs) setup ->
              project_p_dims debug rhs.pexp_loc setup)
        in
        let project_lhs = project_p_slot "LHS" lhs.pexp_loc setup_l in
        let project_rhs =
          List.map2_exn rhses setup_rs ~f:(fun ((_, debug), rhs) setup ->
              project_p_slot debug rhs.pexp_loc setup)
        in
        let proj_lazy =
          [%expr
            lazy
              (let p = Stdlib.Lazy.force projections.Tensor.projections in
               Ir.Indexing.
                 {
                   components = p.components;
                   extent_syms = p.extent_syms;
                   lhs_dims = [%e lhs_dims];
                   rhs_dims = [%e Ast_builder.Default.pexp_array ~loc rhs_dims];
                   project_lhs = [%e project_lhs];
                   project_rhs = [%e Ast_builder.Default.pexp_array ~loc project_rhs];
                   debug_info =
                     {
                       p.debug_info with
                       trace = ([%e trace], Ir.Indexing.unique_debug_id ()) :: p.debug_info.trace;
                     };
                 })]
        in
        let proj_debug =
          match kind with
          | Set_vec_unop _ -> [%expr projections.Tensor.projections_debug]
          | Accum_op _ ->
              let slot_suffix =
                slot_permutation_suffix ~lhs_slot:setup_l.slot
                  ~rhs_slots:
                    (Array.of_list_map setup_rs ~f:(fun (setup : array_setup) -> setup.slot))
              in
              if String.is_empty slot_suffix then [%expr projections.Tensor.projections_debug]
              else
                let suffix_expr = Ast_builder.Default.estring ~loc slot_suffix in
                [%expr Stdlib.( ^ ) projections.Tensor.projections_debug [%e suffix_expr]]
        in
        (None, proj_lazy, proj_debug)
  in
  let shape_infer_expr = shape_infer loc lhs_result in
  (* Freshen callback binders ([lhs], [rhs]/[rhs1..3]) directly against the translated scope sets,
     including string tokens inside unexpanded nested quotations (which ppxlib expands after this
     assignment), so neither user identifiers nor einsum stride/dilation coefficients can be
     captured while non-colliding expansions stay byte-identical. *)
  let collect_scope used =
    let idents = collect_idents_visitor used in
    let ext_tokens = nested_extension_string_tokens_visitor used in
    let visit e =
      idents#expression e;
      ext_tokens#expression e
    in
    let visit_vb vb =
      idents#value_binding vb;
      ext_tokens#value_binding vb
    in
    (visit, visit_vb)
  in
  let visit_kind visit =
    match kind with
    | Accum_op { accum; operation; _ } -> (
        visit accum;
        match operation with Unary { op; _ } | Binary { op; _ } | Ternary { op; _ } -> visit op)
    | Set_vec_unop { op; _ } -> visit op
  in
  let lhs_scope_used =
    let used = Hash_set.create (module String) in
    let visit, visit_vb = collect_scope used in
    List.iter setup_rs ~f:(fun r ->
        Option.iter r.vb ~f:visit_vb;
        visit r.array_opt);
    List.iter (setup_l :: setup_rs) ~f:(fun s -> Option.iter s.fwd_code_or_noop ~f:visit);
    visit shape_infer_expr;
    visit_kind visit;
    Option.iter prjs_binding ~f:(fun (_, prjs) -> visit prjs);
    visit projections_lazy;
    visit projections_debug;
    used
  in
  let lhs_var = fresh_in_set lhs_scope_used "lhs" in
  let rhs_scope_used =
    let used = Hash_set.create (module String) in
    let visit, _ = collect_scope used in
    visit_kind visit;
    Option.iter prjs_binding ~f:(fun (_, prjs) -> visit prjs);
    visit projections_lazy;
    visit projections_debug;
    Hash_set.add used lhs_var;
    used
  in
  let pick_rhs_var base =
    let name = fresh_in_set rhs_scope_used base in
    Hash_set.add rhs_scope_used name;
    name
  in
  let rhs_vars =
    match setup_rs with
    | [ _ ] -> [ pick_rhs_var "rhs" ]
    | [ _; _ ] -> [ pick_rhs_var "rhs1"; pick_rhs_var "rhs2" ]
    | [ _; _; _ ] -> [ pick_rhs_var "rhs1"; pick_rhs_var "rhs2"; pick_rhs_var "rhs3" ]
    | _ -> assert false
  in
  let evar_or_pun name = Ast_builder.Default.evar ~loc name in
  let write =
    match (kind, rhs_vars) with
    | Accum_op { initialize_neutral; accum; operation }, _ ->
        let initialize_neutral = if initialize_neutral then [%expr true] else [%expr false] in
        let rhs =
          match (operation, rhs_vars) with
          | Unary { op; _ }, [ "rhs" ] -> [%expr Unop { op = [%e op]; rhs }]
          | Unary { op; _ }, [ r ] -> [%expr Unop { op = [%e op]; rhs = [%e evar_or_pun r] }]
          | Binary { op; _ }, [ "rhs1"; "rhs2" ] -> [%expr Binop { op = [%e op]; rhs1; rhs2 }]
          | Binary { op; _ }, [ r1; r2 ] ->
              [%expr Binop { op = [%e op]; rhs1 = [%e evar_or_pun r1]; rhs2 = [%e evar_or_pun r2] }]
          | Ternary { op; _ }, [ "rhs1"; "rhs2"; "rhs3" ] ->
              [%expr Ternop { op = [%e op]; rhs1; rhs2; rhs3 }]
          | Ternary { op; _ }, [ r1; r2; r3 ] ->
              [%expr
                Ternop
                  {
                    op = [%e op];
                    rhs1 = [%e evar_or_pun r1];
                    rhs2 = [%e evar_or_pun r2];
                    rhs3 = [%e evar_or_pun r3];
                  }]
          | _ -> assert false
        in
        if String.equal lhs_var "lhs" then
          [%expr
            Ir.Assignments.Accum_op
              {
                initialize_neutral = [%e initialize_neutral];
                accum = [%e accum];
                lhs;
                rhs = [%e rhs];
                projections = [%e projections_lazy];
                projections_debug = [%e projections_debug];
              }]
        else
          [%expr
            Ir.Assignments.Accum_op
              {
                initialize_neutral = [%e initialize_neutral];
                accum = [%e accum];
                lhs = [%e evar_or_pun lhs_var];
                rhs = [%e rhs];
                projections = [%e projections_lazy];
                projections_debug = [%e projections_debug];
              }]
    | Set_vec_unop { op; _ }, [ r ] ->
        if String.equal lhs_var "lhs" && String.equal r "rhs" then
          [%expr
            Ir.Assignments.Set_vec_unop
              {
                lhs;
                op = [%e op];
                rhs;
                projections = [%e projections_lazy];
                projections_debug = [%e projections_debug];
              }]
        else
          [%expr
            Ir.Assignments.Set_vec_unop
              {
                lhs = [%e evar_or_pun lhs_var];
                op = [%e op];
                rhs = [%e evar_or_pun r];
                projections = [%e projections_lazy];
                projections_debug = [%e projections_debug];
              }]
    | Set_vec_unop _, _ -> assert false
  in
  let write =
    match prjs_binding with
    | None -> write
    | Some (prjs_var, prjs) ->
        let loc = prjs.pexp_loc in
        [%expr
          let [%p Ast_builder.Default.pvar ~loc prjs_var] = [%e prjs] in
          [%e write]]
  in
  (* FIXME: might be better to treat missing operands as zeros or errors rather than eliding the
     code, only lhs should decide whether to elide the code. *)
  let write_if_present =
    let open Ast_builder.Default in
    match (setup_rs, rhs_vars) with
    | [ r ], [ v ] ->
        [%expr Stdlib.Option.map (fun [%p pvar ~loc v] -> [%e write]) [%e r.array_opt]]
    | (_ :: _ :: _ as operands), vars ->
        let bindings =
          List.mapi operands ~f:(fun i operand ->
              (fresh_ident ("__cd_operand" ^ Int.to_string (i + 1)), operand.array_opt))
        in
        let options = pexp_tuple ~loc (List.map bindings ~f:(fun (name, _) -> evar ~loc name)) in
        let present = ppat_tuple ~loc (List.map vars ~f:(fun v -> [%pat? Some [%p pvar ~loc v]])) in
        let body = [%expr match [%e options] with [%p present] -> Some [%e write] | _ -> None] in
        (* [Option.map2] and [Option.map3] evaluated all arguments right to left. Put the rightmost
           operand's binding outermost, since matching a tuple can use a different order. *)
        List.fold_left bindings ~init:body ~f:(fun body (name, operand) ->
            [%expr
              let [%p pvar ~loc name] = [%e operand] in
              [%e body]])
    | _ -> assert false (* An assignment always has at least one operand. *)
  in
  let body_for_lhs =
    [%expr
      [%e shape_infer_expr];
      [%e write_if_present]]
  in
  assignment ~punned ~lhs:setup_l ~rhses:setup_rs ~lhs_var ~body_for_lhs ()

(* [accu_op] accumulating [operation] with explicit projections (see [process_assign]). The
   projections' trace names a unary operation's operators as written, the others' as translated. *)
let process_accum_op ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~accu_op ~lhs ~operation
    ?projections ~proj_in_scope () =
  let initialize_neutral, accum = lookup_assignment_op ~loc accu_op in
  let operation, trace =
    match operation with
    | Unary { op = un_op; rhs } ->
        let _, op = lookup_unary_op ~loc un_op in
        ( Unary { op; rhs },
          [%expr
            Stdlib.String.concat " "
              [ "ppx_cd"; [%e string_expr ~loc accu_op]; [%e string_expr ~loc un_op] ]] )
    | Binary { op = bin_op; rhs1; rhs2 } ->
        let _, op = lookup_binary_op ~loc bin_op in
        ( Binary { op; rhs1; rhs2 },
          [%expr
            Stdlib.String.concat " "
              [ "ppx_cd"; [%e expr2string_or_empty accum]; [%e expr2string_or_empty op] ]] )
    | Ternary { op = tern_op; rhs1; rhs2; rhs3 } ->
        let _, op = lookup_ternary_op ~loc tern_op in
        ( Ternary { op; rhs1; rhs2; rhs3 },
          [%expr
            Stdlib.String.concat " "
              [ "ppx_cd"; [%e expr2string_or_empty accum]; [%e expr2string_or_empty op] ]] )
  in
  process_assign ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc
    ~kind:(Accum_op { initialize_neutral; accum; operation })
    ~trace ~lhs ?projections ~proj_in_scope ()

let process_vec_unop ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~lhs ~vec_un_op ~rhs
    ?projections ~proj_in_scope () =
  let _, op = lookup_vec_unary_op ~loc vec_un_op in
  process_assign ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc
    ~kind:(Set_vec_unop { op; rhs })
    ~trace:[%expr Stdlib.( ^ ) "ppx_cd vec " [%e string_expr ~loc vec_un_op]]
    ~lhs ?projections ~proj_in_scope ()

let unop_of_buffers ~loc op = function
  | [ rhs ] -> [%expr Ir.Assignments.Unop { op = [%e op]; rhs = [%e rhs] }]
  | _ -> assert false

let binop_of_buffers ~loc op = function
  | [ rhs1; rhs2 ] ->
      [%expr Ir.Assignments.Binop { op = [%e op]; rhs1 = [%e rhs1]; rhs2 = [%e rhs2] }]
  | _ -> assert false

let ternop_of_buffers ~loc op = function
  | [ rhs1; rhs2; rhs3 ] ->
      [%expr
        Ir.Assignments.Ternop { op = [%e op]; rhs1 = [%e rhs1]; rhs2 = [%e rhs2]; rhs3 = [%e rhs3] }]
  | _ -> assert false

let transpose_of_tensors ~loc logic = function
  | [ t1 ] -> [%expr Shape.Transpose ([%e logic], [%e t1].Tensor.shape)]
  | _ -> assert false

let broadcast_of_tensors ~loc logic = function
  | [ t1; t2 ] -> [%expr Shape.Broadcast ([%e logic], [%e t1].Tensor.shape, [%e t2].Tensor.shape)]
  | _ -> assert false

let broadcast_tern_of_tensors ~loc logic = function
  | [ t1; t2; t3 ] ->
      [%expr
        Shape.Broadcast_tern
          ([%e logic], [%e t1].Tensor.shape, [%e t2].Tensor.shape, [%e t3].Tensor.shape)]
  | _ -> assert false

let collect_logic_captures ~loc ~spec = function
  | None -> ([], [%expr []])
  | Some (head, _) when is_shortcut_logic spec ->
      let loc = head.pexp_loc in
      let error =
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc
             "ppx_ocannl %%cd: captures apply to einsum specs only; ~logic:%S has no einsum labels"
             spec
      in
      (* Shortcut logic ignores capture_dims, so keep the diagnostic in a binding. *)
      ([ Ast_builder.Default.value_binding ~loc ~pat:[%pat? _] ~expr:error ], [%expr []])
  | Some (head, rest) -> collect_capture_labels ~loc ~spec head rest

let process_raw_accum ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~proj_in_scope ~accu_op ~lhs
    ~rhses ~rhs_of_buffers ~logic =
  let initialize_neutral, accu_op = lookup_assignment_op ~loc accu_op in
  let setup_l =
    setup_array ~fresh_ident ~punned ~bad_pun_hints ~for_slot:LHS @@ loop ~proj_in_scope lhs
  in
  let setup_rs =
    List.map rhses ~f:(fun (slot, rhs) ->
        setup_array ~fresh_ident ~punned ~bad_pun_hints ~for_slot:slot @@ loop ~proj_in_scope rhs)
  in
  let initialize_neutral = if initialize_neutral then [%expr true] else [%expr false] in
  let t_expr, lhs_is_grad, _ = args_for ~loc setup_l in
  let rhs_tensors, rhs_buffers =
    List.unzip
    @@ List.map setup_rs ~f:(fun setup ->
        let t, is_grad, is_merge = args_for ~loc setup in
        (t, [%expr Tensor.buffer_of ~is_grad:[%e is_grad] ~is_merge:[%e is_merge] [%e t]]))
  in
  let raw_body =
    [%expr
      Tensor.raw_accum ~initialize_neutral:[%e initialize_neutral] ~accum:[%e accu_op]
        ~t:[%e t_expr] ~lhs_is_grad:[%e lhs_is_grad] ~shape_logic:[%e logic rhs_tensors]
        ~rhs:[%e rhs_of_buffers rhs_buffers]]
  in
  assignment ~punned ~lhs:setup_l ~rhses:setup_rs ~raw_body ()

(* [accu_op] accumulating [operation] through [Tensor.raw_accum], with the shape logic of
   [logic_annot] (a [~logic] annotation read by [logic_spec]) or else of the operator. *)
let process_logic_accum ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~proj_in_scope ~accu_op ~lhs
    ~operation logic_annot =
  let capture_vbs, spec_logic =
    match logic_annot with
    | None -> (no_vbs, None)
    | Some (spec, s_loc, logic, captures) ->
        let capture_vbs, capture_dims = collect_logic_captures ~loc ~spec captures in
        (capture_vbs, Some (spec, s_loc, logic, capture_dims))
  in
  let with_spec_logic ~arity ~default spec_logic_of =
    match spec_logic with
    | None -> default
    | Some (spec, s_loc, logic, capture_dims) ->
        check_logic_arity ~loc:s_loc ~arity ~spec
          (spec_logic_of ~loc:s_loc ~spec ~logic ~capture_dims)
  in
  let rhses, rhs_of_buffers, logic =
    match operation with
    | Unary { op = un_op; rhs } ->
        let default, op = lookup_unary_op ~loc un_op in
        let logic =
          with_spec_logic ~arity:1 ~default (fun ~loc ~spec ~logic ~capture_dims ->
              if String.equal spec "." then [%expr Shape.Pointwise_un]
              else if String.equal spec "T" then [%expr Shape.Transpose]
              else [%expr Shape.Permute (Shape.einsum_spec [%e logic], [%e capture_dims])])
        in
        ([ (RHS1, rhs) ], unop_of_buffers ~loc op, transpose_of_tensors ~loc logic)
    | Binary { op = bin_op; rhs1; rhs2 } ->
        let default, op = lookup_binary_op ~loc bin_op in
        let logic =
          with_spec_logic ~arity:2 ~default (fun ~loc ~spec ~logic ~capture_dims ->
              if String.equal spec "." then [%expr Shape.Pointwise_bin]
              else if String.equal spec "@" then
                match bin_op with
                | "/" | "div" | "**" | "pow" ->
                    Ast_builder.Default.pexp_extension ~loc
                    @@ Location.error_extensionf ~loc
                         "ppx_ocannl %%cd: `~logic:\"@\"` (Compose) with `%s` looks like matrix \
                          inverse/power but computes neither; use `~logic:\".\"` for pointwise \
                          `%s`, or einsum notation for a custom contraction"
                         bin_op bin_op
                | _ -> [%expr Shape.Compose]
              else [%expr Shape.Einsum (Shape.einsum_spec [%e logic], [%e capture_dims])])
        in
        ([ (RHS1, rhs1); (RHS2, rhs2) ], binop_of_buffers ~loc op, broadcast_of_tensors ~loc logic)
    | Ternary { op = tern_op; rhs1; rhs2; rhs3 } ->
        let default, op = lookup_ternary_op ~loc tern_op in
        let logic =
          with_spec_logic ~arity:3 ~default (fun ~loc ~spec ~logic ~capture_dims ->
              if String.equal spec "." then [%expr Shape.Pointwise_tern]
              else if String.equal spec "@" then [%expr Shape.Compose_accumulate]
              else if String.equal tern_op "fma" then
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: fma with einsum spec <%s> is not supported -- FMA \
                      accumulation semantics (the +c term is re-added on every reduction \
                      iteration) are ambiguous under contraction; use '.' or '@' for fma"
                     spec
              else [%expr Shape.Einsum_tern (Shape.einsum_spec [%e logic], [%e capture_dims])])
        in
        ( [ (RHS1, rhs1); (RHS2, rhs2); (RHS3, rhs3) ],
          ternop_of_buffers ~loc op,
          broadcast_tern_of_tensors ~loc logic )
  in
  let res =
    process_raw_accum ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~proj_in_scope ~accu_op ~lhs
      ~rhses ~rhs_of_buffers ~logic
  in
  { res with vbs = reduce_vbss [ res.vbs; capture_vbs ] }

(* How an assignment states its projections. *)
type annotation =
  | Projections of expression option
      (** [~projections:p], or with [None] the enclosing definition's [projections]. *)
  | Logic of (string * location * expression * (expression * expression) option)
      (** [~logic:spec], read by {!logic_spec}. *)
  | Derived  (** Neither: [Tensor.raw_accum] derives them from the shape logic of the operator. *)

type assignment_form =
  | Accum of {
      accu_op : string;
      lhs : expression;
      operation : string operation;
      operator : string option;
          (** The operator of [operation], or [None] where the source spells none: the right-hand
              side is then copied, by the operation [id]. *)
      annotation : annotation;
    }
  | Set_vec of { lhs : expression; op : string; rhs : expression; projections : expression option }

(* The assignment surface forms in priority order: an earlier form wins over a later one matching
   the same expression. Recognition has no effects, so a guard can call it. *)
let recognize_assignment ~proj_in_scope expr =
  match expr with
  | [%expr [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }] [%e? lhs] [%e? rhs]] -> (
      let accum operation annotation =
        let operator =
          match operation with Unary { op; _ } | Binary { op; _ } | Ternary { op; _ } -> Some op
        in
        Some (Accum { accu_op; lhs; operation; operator; annotation })
      in
      let copy annotation rhs =
        Some
          (Accum { accu_op; lhs; operation = Unary { op = "id"; rhs }; operator = None; annotation })
      in
      let is_assignment = is_assignment accu_op in
      let is_vec_assignment op = String.equal accu_op "=:" && Hashtbl.mem vec_unary_ops op in
      let logic_annotation logic = Logic (Option.value_exn (logic_spec logic)) in
      let unannotated = if proj_in_scope then Projections None else Derived in
      match rhs with
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            ([%e? rhs1], [%e? rhs2])
            ~projections:[%e? projections]]
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs1]
            [%e? rhs2]
            ~projections:[%e? projections]]
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs1]
            ([%e? rhs2] ~projections:[%e? projections])] ->
          accum (Binary { op; rhs1; rhs2 }) (Projections (Some projections))
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            ([%e? rhs1], [%e? rhs2], [%e? rhs3])
            ~projections:[%e? projections]]
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs1]
            [%e? rhs2]
            [%e? rhs3]
            ~projections:[%e? projections]] ->
          accum (Ternary { op; rhs1; rhs2; rhs3 }) (Projections (Some projections))
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs]
            ~projections:[%e? projections]]
      | [%expr
          (* FIXME: this was never needed as prefix operators bind tighter? *)
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            ([%e? rhs] ~projections:[%e? projections])]
        when Hashtbl.mem unary_ops op ->
          accum (Unary { op; rhs }) (Projections (Some projections))
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs]
            ~projections:[%e? projections]]
        when is_vec_assignment op ->
          Some (Set_vec { lhs; op; rhs; projections = Some projections })
      | [%expr [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }] [%e? rhs]]
        when is_vec_assignment op && proj_in_scope ->
          Some (Set_vec { lhs; op; rhs; projections = None })
      | [%expr [%e? rhs] ~projections:[%e? projections]] ->
          copy (Projections (Some projections)) rhs
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            ([%e? rhs1], [%e? rhs2])
            ~logic:[%e? logic]]
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs1]
            [%e? rhs2]
            ~logic:[%e? logic]]
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs1]
            ([%e? rhs2] ~logic:[%e? logic])]
        when Option.is_some (logic_spec logic) ->
          accum (Binary { op; rhs1; rhs2 }) (logic_annotation logic)
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            ([%e? rhs1], [%e? rhs2], [%e? rhs3])
            ~logic:[%e? logic]]
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs1]
            [%e? rhs2]
            [%e? rhs3]
            ~logic:[%e? logic]]
        when Option.is_some (logic_spec logic) ->
          accum (Ternary { op; rhs1; rhs2; rhs3 }) (logic_annotation logic)
      (* Both priority levels of a unary operator: application binding tighter and less tight. *)
      | [%expr
          ([%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }] [%e? rhs]) ~logic:[%e? logic]]
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }] [%e? rhs] ~logic:[%e? logic]]
      | [%expr
          (* FIXME: this was never needed as prefix operators bind tighter? *)
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }] ([%e? rhs] ~logic:[%e? logic])]
        when Hashtbl.mem unary_ops op && Option.is_some (logic_spec logic) ->
          accum (Unary { op; rhs }) (logic_annotation logic)
      (* Unannotated: the enclosing definition's projections when it binds [projections], else the
         ones [Tensor.raw_accum] derives. *)
      | [%expr [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }] ([%e? rhs1], [%e? rhs2])]
      | [%expr [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }] [%e? rhs1] [%e? rhs2]]
        when is_assignment && Hashtbl.mem binary_ops op ->
          accum (Binary { op; rhs1; rhs2 }) unannotated
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            ([%e? rhs1], [%e? rhs2], [%e? rhs3])]
      | [%expr
          [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }]
            [%e? rhs1]
            [%e? rhs2]
            [%e? rhs3]]
        when is_assignment && Hashtbl.mem ternary_ops op ->
          accum (Ternary { op; rhs1; rhs2; rhs3 }) unannotated
      | [%expr [%e? { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }] [%e? rhs]]
        when is_assignment && Hashtbl.mem unary_ops op ->
          accum (Unary { op; rhs }) unannotated
      | _ when is_assignment -> copy unannotated rhs
      | _ -> None)
  | _ -> None

(* The operators that [%cd] replaces by its own, whatever their names are bound to: those of an
   assignment form, and those of an application that [translate] rewrites. Every other operator or
   primitive keeps its name, which OCaml resolves. *)
let replaced_in_assignment = function
  | Set_vec { op; _ } -> [ "=:"; op ]
  | Accum { accu_op; operator; _ } ->
      List.filter [ accu_op ] ~f:(Hashtbl.mem assignment_ops)
      @ List.filter (Option.to_list operator) ~f:is_primitive_op

let replaced_in_application = function
  | [%expr
      ~~([%e? { pexp_desc = Pexp_constant (Pconst_string _) | Pexp_apply _; _ }];
         [%e? _])] ->
      Some "~~"
  | expr -> (
      match replaced_operator expr with
      | Some name
        when String.equal name "|>"
             || String.equal name Einsum_parser.concat_operator_with_generated_specs ->
          None
      | name -> name)

exception Own_operator of expression

(* Replacing [name] would ignore the definition's own binding of it without a word (gh-ocannl-3227).
   Most of these operators are no calls in [%cd]: they select the operation of an assignment, whose
   operands are tensor nodes. So none is called, and one rule covers all. The error takes the place
   of the whole definition: what surrounds the operator would add errors about the projections of an
   operand that has none, in front of this one. *)
let refuse_own_operator ~loc name =
  let name = if is_operator name then Printf.sprintf "( %s )" name else name in
  raise
    (Own_operator
       (Ast_builder.Default.pexp_extension ~loc
       @@ Location.error_extensionf ~loc
            "ppx_ocannl %%cd: %s stands for the operation of %%cd here, and not for the %s that \
             the definition binds. Rename your own: under a name that %%cd does not have, it is \
             called"
            name name))

let process_assignment ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~proj_in_scope = function
  | Set_vec { lhs; op; rhs; projections } ->
      process_vec_unop ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~lhs ~vec_un_op:op ~rhs
        ?projections ~proj_in_scope:true ()
  | Accum { accu_op; lhs; operation; operator = _; annotation = Projections projections } ->
      process_accum_op ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~accu_op ~lhs ~operation
        ?projections ~proj_in_scope:true ()
  | Accum { accu_op; lhs; operation; operator = _; annotation = Logic logic } ->
      process_logic_accum ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~proj_in_scope ~accu_op
        ~lhs ~operation (Some logic)
  | Accum { accu_op; lhs; operation; operator = _; annotation = Derived } ->
      process_logic_accum ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~proj_in_scope ~accu_op
        ~lhs ~operation None

(* OCaml parses the trailing list as a positional argument of the RHS application, rather than an
   argument of the labelled spec. Move it onto the literal for [recognize_assignment]'s logic forms.
   Only inspect the application spine those forms use. *)
let attach_logic_captures rhs =
  let attach rhs =
    match rhs.pexp_desc with
    | Pexp_apply (fn, args) -> (
        match List.last args with
        | Some (Nolabel, (([%expr [%e? _] :: [%e? _]] | [%expr []]) as captures))
          when List.exists args ~f:(function
                 | Labelled "logic", { pexp_desc = Pexp_constant (Pconst_string _); _ } -> true
                 | _ -> false) ->
            let args = List.drop_last_exn args in
            Some
              {
                rhs with
                pexp_desc =
                  Pexp_apply
                    ( fn,
                      List.map args ~f:(function
                        | Labelled "logic", literal ->
                            ( Labelled "logic",
                              A.Exp.apply ~loc:literal.pexp_loc literal [ (Nolabel, captures) ] )
                        | arg -> arg) );
              }
        | _ -> None)
    | _ -> None
  in
  match rhs.pexp_desc with
  | Pexp_apply (({ pexp_desc = Pexp_ident { txt = Lident op; _ }; _ } as fn), args)
  | Pexp_apply
      ( ({ pexp_desc = Pexp_apply ({ pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }, _); _ } as
         fn),
        args )
    when Hashtbl.mem unary_ops op || Hashtbl.mem binary_ops op || Hashtbl.mem ternary_ops op -> (
      match attach rhs with
      | Some _ as result -> result
      | None -> (
          (* Infix precedence can put ~logic on the final operand. *)
          match List.last args with
          | None -> None
          | Some (label, arg) ->
              Option.map (attach arg) ~f:(fun arg ->
                  {
                    rhs with
                    pexp_desc = Pexp_apply (fn, List.drop_last_exn args @ [ (label, arg) ]);
                  })))
  | _ -> None

let translate ?ident_label (expr : expression) : result =
  let punned = Hashtbl.create (module String) in
  let fresh_ident = make_fresh_ident expr in
  (* [own]: the names that the enclosing parameters and patterns bind. [bad_pun_hints] holds those
     of the parameters only, as a pattern's variable may label a tensor. *)
  let rec transl ~bad_pun_hints ~own ~proj_in_scope (expr : expression) : result =
    let loc = expr.pexp_loc in
    let default_result = { vbs = no_vbs; typ = Tensor; slot = Undet; expr } in
    let loop = transl ~bad_pun_hints ~own in
    let process_assignment =
      process_assignment ~fresh_ident ~punned ~bad_pun_hints ~loop ~loc ~proj_in_scope
    in
    match expr with
    | {
     pexp_desc =
       Pexp_apply
         ( ({ pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ } as op),
           [ (Nolabel, lhs); (Nolabel, rhs) ] );
     _;
    }
      when is_assignment accu_op && Option.is_some (attach_logic_captures rhs) ->
        let rhs = Option.value_exn (attach_logic_captures rhs) in
        loop ~proj_in_scope
          { expr with pexp_desc = Pexp_apply (op, [ (Nolabel, lhs); (Nolabel, rhs) ]) }
    (* %oc anti-quotation: preserve the expression without transformation. Its type is unknown to
       the PPX (it may evaluate to code, a tensor, etc.), so it carries [Unknown]. *)
    | [%expr [%oc [%e? oc_expr]]] -> { default_result with typ = Unknown; expr = oc_expr }
    | { pexp_desc = Pexp_extension ({ txt = "oc"; _ }, _); _ } ->
        {
          default_result with
          typ = Error;
          expr =
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc "%%oc expects a single expression";
        }
    | _ when Option.exists (replaced_in_application expr) ~f:(Set.mem own) ->
        refuse_own_operator ~loc (Option.value_exn (replaced_in_application expr))
    (* A numeric literal; a type annotation [(2.0 : rgb)] (a bare type constructor name) sets the
       output dimension basis of its size-1 axis. *)
    | _ when Option.is_some (recognize_numeric_literal expr) ->
        let kind, value, axis_basis = Option.value_exn (recognize_numeric_literal expr) in
        let fn, value =
          match kind with
          | Float_literal -> ([%expr NTDSL.number], value)
          | Bits_literal -> ([%expr NTDSL.bits], value)
          | Int_literal -> ([%expr NTDSL.number], [%expr Stdlib.Float.of_int [%e value]])
        in
        let axis_basis =
          Option.value_map axis_basis ~default:[] ~f:(fun axis -> [ (Labelled "axis_basis", axis) ])
        in
        {
          default_result with
          expr = Ast_builder.Default.pexp_apply ~loc fn (axis_basis @ [ (Nolabel, value) ]);
          slot = Scalar;
        }
    | { pexp_desc = Pexp_record ((first_label, first_value) :: extra_args, None); _ } -> (
        (* Record syntax for tensor definitions *)
        match (first_label.txt, first_value.pexp_desc) with
        | Lident tensor_name, Pexp_ident { txt = Lident name_expr; _ }
          when String.equal name_expr tensor_name ->
            (* Simple case: just tensor initialization, similar to original string syntax *)
            let name_expr = Ast_builder.Default.estring ~loc:first_label.loc tensor_name in
            let extra_args =
              List.map extra_args ~f:(function
                | { txt = Lident "o"; _ }, value -> ("output_dims", value)
                | { txt = Lident "i"; _ }, value -> ("input_dims", value)
                | { txt = Lident "b"; _ }, value -> ("batch_dims", value)
                | { txt = Lident label; _ }, value -> (label, value)
                | { loc; _ }, _ ->
                    ( "syntax_error",
                      Ast_builder.Default.pexp_extension ~loc
                      @@ Location.error_extensionf ~loc
                           "inline-definition fields must be function argument labels" ))
            in
            (* NOTE: this binding is not used in assignments therefore is very unlikely to be used.
               But it's needed for code expressions or standalone non-diff tensor expressions. *)
            let vbs =
              [
                make_vb ~loc ~name:tensor_name ~name_expr
                  ~hint_label:
                    (Option.map ~f:(fun s -> [%expr Ir.Tnode.Label.of_string [%e s]]) ident_label)
                  ~extra_args;
              ]
            in
            let slot =
              (* Detect projection slot from tensor name prefix/suffix patterns *)
              let has_prefix p = String.is_prefix tensor_name ~prefix:p in
              let has_suffix s = String.is_suffix tensor_name ~suffix:s in
              if has_prefix "lhs_" || has_suffix "_lhs" then LHS
              else if has_prefix "rhs1_" || has_suffix "_rhs1" then RHS1
              else if has_prefix "rhs2_" || has_suffix "_rhs2" then RHS2
              else if has_prefix "rhs3_" || has_suffix "_rhs3" then RHS3
              else if has_prefix "rhs_" || has_suffix "_rhs" then RHS1
              else if has_prefix "pspace_" || has_suffix "_pspace" then Prod
              else Undet
            in
            {
              vbs;
              typ = No_grad_tensor_intro { name = tensor_name; name_expr; extra_args };
              expr =
                A.Exp.ident ~loc:first_label.loc { txt = Lident tensor_name; loc = first_label.loc };
              slot;
            }
        | Lident _tensor_name, _ ->
            {
              default_result with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: tensors inline-defined in code cannot have initializers, \
                      but you can use an init_data field";
            }
        | _ ->
            {
              default_result with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: for inline-defined tensors, record field label must be a \
                      simple identifier";
            })
    | { pexp_desc = Pexp_array _; _ }
    | [%expr [%e? _] :: [%e? _]]
    (* Tensor literal whose outermost axis container carries an axis-label annotation. *)
    | {
        pexp_desc =
          Pexp_constraint (({ pexp_desc = Pexp_array _; _ } | [%expr [%e? _] :: [%e? _]]), _);
        _;
      } ->
        { default_result with expr = ndarray_op ~ndarray_fn:[%expr NTDSL.ndarray] expr }
    | [%expr lhs] -> { default_result with typ = Array; slot = LHS }
    | [%expr v] -> { default_result with typ = Array; slot = LHS; expr = [%expr t.Tensor.value] }
    | [%expr g] -> { default_result with typ = Array; slot = LHS }
    | [%expr rhs1] -> { default_result with typ = Array; slot = RHS1 }
    | [%expr t] -> { default_result with slot = LHS }
    | [%expr t1] -> { default_result with slot = RHS1 }
    | [%expr v1] -> { default_result with typ = Array; slot = RHS1; expr = [%expr t1.Tensor.value] }
    | [%expr g1] ->
        {
          default_result with
          typ = Grad_of_tensor (Ident [%expr t1]);
          slot = RHS1;
          expr = [%expr Stdlib.Option.map (fun d -> d.Tensor.grad) t1.Tensor.diff];
        }
    | [%expr rhs2] -> { default_result with typ = Array; slot = RHS2 }
    | [%expr t2] -> { default_result with typ = Tensor; slot = RHS2 }
    | [%expr v2] -> { default_result with typ = Array; slot = RHS2; expr = [%expr t2.Tensor.value] }
    | [%expr g2] ->
        {
          default_result with
          typ = Grad_of_tensor (Ident [%expr t2]);
          slot = RHS2;
          expr = [%expr Stdlib.Option.map (fun d -> d.Tensor.grad) t2.Tensor.diff];
        }
    | [%expr rhs3] -> { default_result with typ = Array; slot = RHS3 }
    | [%expr t3] -> { default_result with typ = Tensor; slot = RHS3 }
    | [%expr v3] -> { default_result with typ = Array; slot = RHS3; expr = [%expr t3.Tensor.value] }
    | [%expr g3] ->
        {
          default_result with
          typ = Grad_of_tensor (Ident [%expr t3]);
          slot = RHS3;
          expr = [%expr Stdlib.Option.map (fun d -> d.Tensor.grad) t3.Tensor.diff];
        }
    | { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ } when is_primitive_op op_ident ->
        default_result
    | { pexp_desc = Pexp_ident { txt = Lident ident_name; _ }; _ } ->
        (* Detect projection slot from identifier name prefix/suffix patterns *)
        let has_prefix p = String.is_prefix ident_name ~prefix:p in
        let has_suffix s = String.is_suffix ident_name ~suffix:s in
        let slot =
          if has_prefix "lhs_" || has_suffix "_lhs" then LHS
          else if has_prefix "rhs1_" || has_suffix "_rhs1" then RHS1
          else if has_prefix "rhs2_" || has_suffix "_rhs2" then RHS2
          else if has_prefix "rhs3_" || has_suffix "_rhs3" then RHS3
          else if has_prefix "rhs_" || has_suffix "_rhs" then RHS1
          else if has_prefix "pspace_" || has_suffix "_pspace" then Prod
          else Undet
        in
        {
          default_result with
          typ = (if equal_projections_slot slot Undet then Unknown else Tensor);
          slot;
        }
    | [%expr !.[%e? expr1]] ->
        (* Hardcoding these two patterns (!. and !..) to improve projection derivation expressivity
           and avoid treating the constants as already tensors. *)
        { typ = Tensor; slot = Scalar; expr = [%expr NTDSL.O.( !. ) [%e expr1]]; vbs = no_vbs }
    | [%expr !..[%e? expr1]] ->
        { typ = Tensor; slot = Scalar; expr = [%expr NTDSL.O.( !.. ) [%e expr1]]; vbs = no_vbs }
    | [%expr [%e? expr1] **. [%e? { pexp_desc = Pexp_constant (Pconst_integer _); _ } as i]] ->
        (* We need to hardcode these two patterns (for **. ) to prevent the numbers from being
           converted to tensors. *)
        let res1 = loop ~proj_in_scope expr1 in
        {
          res1 with
          typ = Tensor;
          expr =
            [%expr
              [%e power_head ~loc ~dsl_name:"NTDSL"] [%e res1.expr] (Stdlib.Float.of_int [%e i])];
        }
    | [%expr [%e? expr1] **. [%e? expr2]] ->
        let res1 = loop ~proj_in_scope expr1 in
        {
          res1 with
          typ = Tensor;
          expr = [%expr [%e power_head ~loc ~dsl_name:"NTDSL"] [%e res1.expr] [%e expr2]];
        }
    | _ when Option.is_some (recognize_einsum expr) -> (
        let form = Option.value_exn (recognize_einsum expr) in
        let capture_vbs, capture_dims = einsum_captures ~loc form in
        match form.operands with
        | Einsum_binary (expr1, expr2) ->
            let res1 = loop ~proj_in_scope expr1 in
            let res2 = loop ~proj_in_scope expr2 in
            let slot = einsum_slot form.spec [ res1.slot; res2.slot ] in
            {
              vbs = reduce_vbss [ res1.vbs; res2.vbs; capture_vbs ];
              typ = Tensor;
              slot;
              expr =
                einsum_application ~loc ~dsl_name:"NTDSL" ~capture_dims form
                  [ res1.expr; res2.expr ];
            }
        | Einsum_unary expr1 ->
            let res1 = loop ~proj_in_scope expr1 in
            {
              vbs = reduce_vbss [ res1.vbs; capture_vbs ];
              typ = Tensor;
              slot = einsum_slot form.spec [ res1.slot ];
              expr = einsum_application ~loc ~dsl_name:"NTDSL" ~capture_dims form [ res1.expr ];
            })
    | [%expr [%e? expr1].grad] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Error -> res1
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Grad_of_tensor (tensor_ref_of_expr res1.expr);
              expr = [%expr Stdlib.Option.map (fun d -> d.Tensor.grad) [%e res1.expr].Tensor.diff];
              (* It's never a good idea to embed backprop code outside of a proper backprop pass. *)
            }
        | Merge_value _ ->
            {
              res1 with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: write .grad.merge instead of .merge.grad";
            }
        | Function | Code _ | Array | Value_of_tensor _ | Grad_of_tensor _ | Merge_grad _ ->
            {
              res1 with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: only tensors have a gradient";
            })
    | [%expr [%e? expr1].value] -> (
        let res1 = loop ~proj_in_scope expr1 in
        (* TODO: maybe this is too permissive? E.g. [t1.grad.value] is accepted. *)
        match res1.typ with
        | Error -> res1
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Value_of_tensor (tensor_ref_of_expr res1.expr);
              expr = [%expr [%e res1.expr].Tensor.value];
            }
        | Function | Code _ ->
            {
              res1 with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: <code>.value notation not supported when <code> is not a \
                      tensor";
            }
        | Array | Value_of_tensor _ | Grad_of_tensor _ | Merge_value _ | Merge_grad _ -> res1)
    | [%expr [%e? expr1].merge] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Error -> res1
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Merge_value (tensor_ref_of_expr res1.expr);
              expr = [%expr [%e res1.expr].Tensor.value];
            }
        | Value_of_tensor t -> { res1 with typ = Merge_value t }
        | Function | Array | Code _ ->
            {
              res1 with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: only tensor nodes (e.g. `.value` or `.grad`) can be merged";
            }
        | Grad_of_tensor t -> { res1 with typ = Merge_grad t }
        | Merge_value _ | Merge_grad _ ->
            {
              res1 with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: repeated .merge not allowed";
            })
    | [%expr [%e? expr1].forward] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Error -> res1
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Code { is_commented = false };
              expr = [%expr Tensor.consume_forward_code [%e res1.expr]];
            }
        | _ ->
            {
              res1 with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: .forward can only be applied to tensors";
            })
    | [%expr [%e? expr1].backprop] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Error -> res1
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Code { is_commented = false };
              expr = [%expr Tensor.consume_backprop_code [%e res1.expr]];
            }
        | _ ->
            {
              res1 with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: .backprop can only be applied to tensors";
            })
    | [%expr [%e? expr1].zero_grads] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Error -> res1
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Code { is_commented = false };
              expr =
                [%expr
                  match [%e res1.expr].diff with
                  | None ->
                      Stdlib.raise
                        (Stdlib.Invalid_argument
                           "ppx_ocannl %cd: .zero_grads requires a differentiable tensor")
                  | Some diff -> diff.zero_grads];
            }
        | _ ->
            {
              res1 with
              typ = Error;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: .zero_grads can only be applied to tensors";
            })
    | [%expr
        ~~([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as comment];
           [%e? expr2])] ->
        let res2 = loop ~proj_in_scope expr2 in
        let typ, block =
          match res2.typ with
          | (Code _ | Error) as typ -> (typ, res2.expr)
          | _ ->
              ( Error,
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: only code can be commented, e.g. assignments or t.forward, \
                      t.backprop, t.zero_grads" )
        in
        {
          res2 with
          typ;
          expr =
            [%expr
              let __comment_block = [%e block] in
              {
                __comment_block with
                Ir.Assignments.asgns =
                  Ir.Assignments.Block_comment ([%e comment], __comment_block.Ir.Assignments.asgns);
              }];
        }
    | [%expr
        ~~([%e? { pexp_desc = Pexp_apply (expr, exprs); pexp_loc; _ }];
           [%e? expr2])] ->
        let elements =
          expr :: List.map ~f:snd exprs
          |> List.map ~f:(function
            | { pexp_desc = Pexp_constant (Pconst_string _); _ } as s -> s
            | [%expr [%e? t].value] ->
                [%expr Stdlib.Format.asprintf "%a" Ir.Tnode.pp_label_name [%e t].value]
            | [%expr [%e? t].grad] ->
                [%expr Stdlib.Format.asprintf "%a.grad" Ir.Tnode.pp_label_name [%e t].value]
            | t -> [%expr Stdlib.Format.asprintf "%a" Ir.Tnode.pp_label_name [%e t].value])
        in
        let res2 = loop ~proj_in_scope expr2 in
        let typ, block =
          match res2.typ with
          | (Code _ | Error) as typ -> (typ, res2.expr)
          | _ ->
              ( Error,
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: only code can be commented, e.g. assignments or t.forward, \
                      t.backprop, t.zero_grads" )
        in
        let comment_var = fresh_ident "__comment_block" in
        let comment_pat = Ast_builder.Default.pvar ~loc comment_var in
        let comment_expr = Ast_builder.Default.evar ~loc comment_var in
        {
          res2 with
          typ;
          expr =
            [%expr
              let [%p comment_pat] = [%e block] in
              {
                ([%e comment_expr]) with
                Ir.Assignments.asgns =
                  Ir.Assignments.Block_comment
                    ( Stdlib.String.concat " " [%e Ast_builder.Default.elist ~loc:pexp_loc elements],
                      [%e comment_expr].Ir.Assignments.asgns );
              }];
        }
    | _ when Option.is_some (recognize_assignment ~proj_in_scope expr) -> (
        let form = Option.value_exn (recognize_assignment ~proj_in_scope expr) in
        match List.find (replaced_in_assignment form) ~f:(Set.mem own) with
        | Some name -> refuse_own_operator ~loc name
        | None -> process_assignment form)
    | [%expr [%e? expr1] [%e? expr2] [%e? expr3]] ->
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let res3 = loop ~proj_in_scope expr3 in
        let slot = call_slot ~own expr ~head:res1.slot [ res2.slot; res3.slot ] in
        let typ =
          match (res1.typ, res2.typ, res3.typ) with
          | Error, _, _ | _, Error, _ | _, _, Error -> Error
          | Tensor, _, _ -> Tensor
          | _ -> Unknown
        in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs; res3.vbs ];
          typ;
          slot;
          expr = substitute_named_form_spec [%expr [%e res1.expr] [%e res2.expr] [%e res3.expr]];
        }
    | [%expr [%e? expr1] [%e? expr2]] ->
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let slot = call_slot ~own expr ~head:res1.slot [ res2.slot ] in
        let typ =
          match (res1.typ, res2.typ) with
          | Error, _ | _, Error -> Error
          | Tensor, _ -> Tensor
          | _ -> Unknown
        in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs ];
          typ;
          slot;
          expr = substitute_named_form_spec [%expr [%e res1.expr] [%e res2.expr]];
        }
    | { pexp_desc = Pexp_function (args, constr, body); _ } as expr ->
        let proj_in_scope =
          proj_in_scope
          || List.exists args ~f:(function
            | { pparam_desc = Pparam_val ((Labelled s | Optional s), _, _); _ }
              when String.equal s "projections" ->
                true
            | _ -> false)
        in
        let params =
          Set.union_list (module String)
          @@ List.map args ~f:(fun arg ->
              match arg.pparam_desc with
              | Pparam_val (_, _, pat) -> collect_pat_idents pat
              | _ -> Set.empty (module String))
        in
        let bad_pun_hints = Set.union bad_pun_hints params in
        let own = Set.union own params in
        (* Dimension captures are bound per call, at the top of the body (gh-ocannl-1507). *)
        let transl_bind_captures ~bad_pun_hints ~own ~proj_in_scope body =
          let res = transl ~bad_pun_hints ~own ~proj_in_scope body in
          let vbs, expr = bind_captures ~loc res.vbs res.expr in
          { res with vbs; expr }
        in
        let result =
          match body with
          | Pfunction_body body ->
              let res = transl_bind_captures ~bad_pun_hints ~own ~proj_in_scope body in
              {
                res with
                typ = Function;
                expr =
                  { expr with pexp_desc = Pexp_function (args, constr, Pfunction_body res.expr) };
              }
          | Pfunction_cases (cases, loc, attrs) ->
              let results, transformed_cases =
                translate_cases ~bad_pun_hints ~own ~proj_in_scope transl_bind_captures cases
              in
              let vbs = reduce_vbss (List.map results ~f:(fun r -> r.vbs)) in
              let slot = agreed_slot (List.map results ~f:(fun r -> r.slot)) in
              {
                vbs;
                typ = Function;
                slot;
                expr =
                  {
                    expr with
                    pexp_desc =
                      Pexp_function (args, constr, Pfunction_cases (transformed_cases, loc, attrs));
                  };
              }
        in
        result
    | [%expr
        while [%e? _test_expr] do
          [%e? _body]
        done] ->
        {
          default_result with
          typ = Code { is_commented = false };
          slot = Nonslot;
          expr =
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%cd: while: low-level code embeddings not supported yet";
        }
    | [%expr
        for [%p? _pat] = [%e? _init] to [%e? _final] do
          [%e? _body_expr]
        done] ->
        {
          default_result with
          typ = Code { is_commented = false };
          slot = Nonslot;
          expr =
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%cd: for-to: low-level code embeddings not supported yet";
        }
    | [%expr
        for [%p? _pat] = [%e? _init] downto [%e? _final] do
          [%e? _body_expr]
        done] ->
        {
          default_result with
          typ = Code { is_commented = false };
          slot = Nonslot;
          expr =
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%cd: for-downto: low-level code embeddings not supported yet";
        }
    | [%expr
        [%e? expr1];
        [%e? expr2]] ->
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs ];
          typ = Code { is_commented = false };
          slot = Nonslot;
          expr =
            [%expr
              Ir.Assignments.sequence
                [%e source_ordered_list ~loc ~prefix:"__cd_stmt" [ res1.expr; res2.expr ]]];
        }
    | [%expr if [%e? expr1] then [%e? expr2] else [%e? expr3]] ->
        let res2 = loop ~proj_in_scope expr2 in
        let res3 = loop ~proj_in_scope expr3 in
        let rebuild = function
          | [ e2; e3 ] -> [%expr if [%e expr1] then [%e e2] else [%e e3]]
          | _ -> assert false
        in
        combine_branches ~loc ~form:"if-then-else" ~rebuild [ res2; res3 ]
    | [%expr if [%e? expr1] then [%e? expr2]] ->
        let res2 = loop ~proj_in_scope expr2 in
        {
          vbs = res2.vbs;
          typ = Code { is_commented = false };
          slot = Nonslot;
          expr = [%expr if [%e expr1] then [%e res2.expr] else Ir.Assignments.empty_comp];
        }
    | { pexp_desc = Pexp_match (expr1, cases); _ } ->
        let results, _ = translate_cases ~bad_pun_hints ~own ~proj_in_scope transl cases in
        let rebuild rhses =
          let cases = List.map2_exn cases rhses ~f:(fun c pc_rhs -> { c with pc_rhs }) in
          { expr with pexp_desc = Pexp_match (expr1, cases) }
        in
        combine_branches ~loc ~form:"match" ~rebuild results
    | { pexp_desc = Pexp_let (_recflag, _bindings, _body); _ } ->
        {
          default_result with
          typ = Error;
          expr =
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%cd: let-in: local let-bindings are not supported; use an inline \
                  declaration { ident } or bind outside the %%cd payload";
        }
    | { pexp_desc = Pexp_open (decl, expr1); _ } ->
        let own = own_under_open own decl in
        let res1 = transl ~bad_pun_hints ~own ~proj_in_scope expr1 in
        let wrap = retarget_opened_dsl expr decl in
        { res1 with typ = wrap_expr_type ~wrap res1.typ; expr = wrap res1.expr }
    | { pexp_desc = Pexp_letmodule (name, module_expr, expr1); _ } ->
        let res1 = loop ~proj_in_scope expr1 in
        let wrap inner = { expr with pexp_desc = Pexp_letmodule (name, module_expr, inner) } in
        { res1 with typ = wrap_expr_type ~wrap res1.typ; expr = wrap res1.expr }
    | _ ->
        (* A named einsum form's literal spec reads identifiers as an operator's does, here and in
           the application arms above (gh-ocannl-2060). *)
        let slot =
          as_written_slot ~own expr
            ~bound:(Set.empty (module String))
            ~identifier:(fun id -> (loop ~proj_in_scope id).slot)
        in
        { default_result with typ = Unknown; slot; expr = substitute_named_form_spec expr }
  in
  let no_names = Set.empty (module String) in
  let res =
    try transl ~proj_in_scope:false ~bad_pun_hints:no_names ~own:no_names expr
    with Own_operator error -> { vbs = no_vbs; typ = Error; slot = Undet; expr = error }
  in
  match (res.typ, ident_label) with
  | Code { is_commented = false }, Some string_expr ->
      let loc = res.expr.pexp_loc in
      {
        res with
        expr =
          [%expr
            let uncommented_comp = [%e res.expr] in
            {
              uncommented_comp with
              Ir.Assignments.asgns =
                Ir.Assignments.Block_comment
                  ([%e string_expr], uncommented_comp.Ir.Assignments.asgns);
            }];
        typ = Code { is_commented = true };
      }
  | _ -> res

let translate ?ident_label expr =
  let ident_label, is_ignore =
    match ident_label with
    | Some [%pat? _] -> (None, true)
    | Some label -> (Some (pat2string label), false)
    | None -> (None, false)
  in
  let res = translate ?ident_label expr in
  let loc = res.expr.pexp_loc in
  let expr = res.expr in
  ( res.vbs,
    if is_ignore then
      [%expr
        Tensor.with_unchanged_roots ~f:(fun () ->
            let open! NTDSL.O in
            [%e expr])]
    else
      [%expr
        let open! NTDSL.O in
        [%e expr]] )

let expr_expander ~loc ~path = expr_expander_with_punning translate ~loc ~path
let str_expander ~loc ~path = str_expander_with_punning translate ~loc ~path
