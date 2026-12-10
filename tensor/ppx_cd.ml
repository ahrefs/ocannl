open Base
open Ppxlib
open Ppx_shared
module A = Ppxlib_ast.Ast_helper

type expr_type =
  | Code of { is_commented : bool }
  | Array
  | Value_of_tensor of expression
  | Grad_of_tensor of expression
  | Tensor
  | Unknown
  | Merge_value of expression
  | Merge_grad of expression
  | No_grad_tensor_intro of {
      name : string;
      name_expr : expression;
      extra_args : (string * expression) list;
    }
  | Function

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

type projections_slot = LHS | RHS1 | RHS2 | RHS3 | Prod | Scalar | Nonslot | Undet

let equal_projections_slot a b =
  match (a, b) with
  | LHS, LHS
  | RHS1, RHS1
  | RHS2, RHS2
  | RHS3, RHS3
  | Prod, Prod
  | Scalar, Scalar
  | Nonslot, Nonslot
  | Undet, Undet ->
      true
  | _ -> false

let slot_to_string = function
  | LHS -> "lhs"
  | RHS1 -> "rhs1"
  | RHS2 -> "rhs2"
  | RHS3 -> "rhs3"
  | Prod -> "pspace"
  | Scalar -> "scalar"
  | Nonslot -> "nonslot"
  | Undet -> "?"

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
  array_opt_of_code : expression option;
      (** Of type: [Tnode.t]. It keeps track of which tensor node to use when [typ] is [Code] but
          the result is used in an array context. *)
}

type array_setup = {
  vb : value_binding option;
      (** This binding is only generated for a tensor expression that is not an identifier, since
          recomputing the expression (when copied) would generate a fresh tensor. It is discharged
          when an assignment is built. *)
  slot : projections_slot;
  filler_typ : expr_type;
  fwd_code_or_noop : expression option;  (** Of type: [Assignments.comp]. *)
  array_opt : expression;  (** Of type: if [slot = LHS] then [Tnode.t] else [Assignments.buffer]. *)
  tensor : expression option;  (** Of type: [Tensor.t]. *)
  pun_hint_tnode : (expression * bool) option;
      (** Of type: [string list]. The tnode, if any, whose label the relevant punned no-gradient
          tensor should incorporate in its label. The bool denotes whether this is a preferred (high
          quality) guess. *)
}

let make_vb ~loc ~name ~name_expr ~hint_label ~extra_args =
  let pat = A.Pat.var ~loc { loc = name_expr.pexp_loc; txt = name } in
  let label_arg =
    match hint_label with
    | None -> (Labelled "label", [%expr [ [%e name_expr] ]])
    | Some hint_label -> (Labelled "label", [%expr [%e name_expr] :: [%e hint_label]])
  in
  (* Not a [term] argument: it declares the node, and [term]'s optional arguments are fixed by
     partial applications all over. *)
  let zero_valid, extra_args =
    List.partition_tf extra_args ~f:(fun (label, _) -> String.equal label "zero_valid")
  in
  let term_args =
    label_arg
    :: (Optional "fetch_op", [%expr None])
    :: List.map extra_args ~f:(fun (label, arg) -> (Labelled label, arg))
  in
  let term_call = A.Exp.apply ~loc [%expr NTDSL.term] term_args in
  let v = [%expr [%e term_call] ()] in
  let v =
    match zero_valid with
    | [] -> v
    | (_, flag) :: _ ->
        [%expr
          let __cd_declared = [%e v] in
          if [%e flag] then Ir.Tnode.mark_zero_valid __cd_declared.Tensor.value;
          __cd_declared]
  in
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
let assignment ~punned ~lhs ~rhses ?body_for_lhs ?raw_body () =
  let setups = lhs :: rhses in
  let body, is_for_lhs =
    match (body_for_lhs, raw_body) with
    | Some body_for_lhs, None ->
        let loc = body_for_lhs.pexp_loc in
        ( [%expr
            Option.value_map ~default:Ir.Assignments.Noop
              ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
              [%e body_for_lhs]],
          true )
    | None, Some raw_body -> (raw_body, false)
    | _ -> assert false
  in
  let loc = body.pexp_loc in
  let forward_args = List.filter_map setups ~f:(fun { fwd_code_or_noop; _ } -> fwd_code_or_noop) in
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
    if Option.is_some lhs.vb then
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
  (* The operands' forward code, then the assignment, evaluated in that order: an operand given as
     code can embed a root that a later operand names. *)
  let comps = source_ordered_list ~loc ~prefix:"__cd_fwd" (forward_args @ [ body ]) in
  let body = [%expr Ir.Assignments.sequence [%e comps]] in
  let body =
    if List.is_empty tensor_vbs then body else A.Exp.let_ ~loc Nonrecursive tensor_vbs body
  in
  let expr =
    if is_for_lhs then
      [%expr
        Option.value ~default:Ir.Assignments.empty_comp
        @@ Option.map [%e lhs.array_opt] ~f:(fun lhs -> [%e body])]
    else body
  in
  {
    vbs;
    typ = Code { is_commented = false };
    slot = Nonslot;
    expr;
    array_opt_of_code = Some lhs.array_opt;
  }

(* The [Prod] (product-space) slot needs the filler's tensor to read its dimensions — the
   product-space tensor's axes interleave the product components with non-iterated (dimension-1)
   axes of its (proxy-inferred) shape, so the identity projection is derived per-tensor by
   [Ir.Indexing.prod_project_for]. *)
let prod_slot_tensor_dims debug loc (setup : array_setup) =
  match setup.tensor with
  | Some t -> [%expr Lazy.force [%e t].Tensor.value.Ir.Tnode.dims]
  | None ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: the product-space (_pspace) slot at %s requires a tensor filler" debug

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
  | Undet ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: insufficient slot filler information at %s %s" debug
           "(incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed \
            tensor)"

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
  | Undet ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%cd: insufficient slot filler information at %s %s" debug
           "(incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed \
            tensor)"

let guess_pun_hint ~no_filler_label ~punned ~bad_pun_hints filler_typ filler =
  let loc = filler.pexp_loc in
  let hint = [%expr [%e filler].Ir.Tnode.label] in
  match (filler_typ, filler, no_filler_label) with
  | (Code _ | Function), _, _ -> None
  | _, { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }, _ when Set.mem bad_pun_hints name ->
      None
  | Array, _, false -> Some (hint, false)
  | (Tensor | Unknown), { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }, _
    when Hashtbl.mem punned name ->
      Hashtbl.find punned name
  | (Tensor | Unknown), { pexp_desc = Pexp_ident _; _ }, _ ->
      Some ([%expr [%e filler].Tensor.value.Ir.Tnode.label], true)
  | (Tensor | Unknown), _, false -> Some ([%expr [%e filler].Tensor.value.Ir.Tnode.label], false)
  | ( ( Value_of_tensor { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }
      | Grad_of_tensor { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }
      | Merge_value { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }
      | Merge_grad { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ } ),
      _,
      _ )
    when Set.mem bad_pun_hints name ->
      None
  | ( ( Value_of_tensor { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }
      | Grad_of_tensor { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }
      | Merge_value { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }
      | Merge_grad { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ } ),
      _,
      _ )
    when Hashtbl.mem punned name ->
      Hashtbl.find punned name
  | (Value_of_tensor t | Grad_of_tensor t | Merge_value t | Merge_grad t), _, false -> (
      let hint = [%expr [%e t].Tensor.value.Ir.Tnode.label] in
      match t with { pexp_desc = Pexp_ident _; _ } -> Some (hint, true) | _ -> Some (hint, false))
  | No_grad_tensor_intro { name; _ }, _, _ -> Hashtbl.find punned name
  | _, _, true -> None

let empty_comp ~loc = [%expr Ir.Assignments.empty_comp]

let setup_array ~punned ~bad_pun_hints ~for_slot
    { typ = filler_typ; slot; expr = filler; vbs; array_opt_of_code } =
  let loc = filler.pexp_loc in
  let is_lhs = match for_slot with LHS -> true | _ -> false in
  let opt_buffer tn =
    if is_lhs then [%expr Some [%e tn]] else [%expr Some (Ir.Assignments.Node [%e tn])]
  in
  let buffer opt_tn =
    if is_lhs then opt_tn else [%expr Option.map [%e opt_tn] ~f:(fun tn -> Ir.Assignments.Node tn)]
  in
  let pun_hint_tnode no_filler_label =
    guess_pun_hint ~no_filler_label ~punned ~bad_pun_hints filler_typ filler
  in
  let default_setup no_filler_label =
    {
      vb = None;
      fwd_code_or_noop = None;
      filler_typ;
      slot;
      array_opt = opt_buffer [%expr [%e filler].Tensor.value];
      tensor = None;
      pun_hint_tnode = pun_hint_tnode no_filler_label;
    }
  in
  match (List.is_empty vbs, filler_typ) with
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
      let fwd_code_or_noop =
        Some
          [%expr
            if Tensor.is_fwd_root [%e t] then Tensor.embed_forward_code [%e t]
            else [%e empty_comp ~loc]]
      in
      { (default_setup false) with fwd_code_or_noop; tensor = Some t }
  | _, Value_of_tensor ({ pexp_desc = Pexp_ident _; _ } as t) ->
      let fwd_code_or_noop =
        Some
          [%expr
            if Tensor.is_fwd_root [%e t] then Tensor.embed_forward_code [%e t]
            else [%e empty_comp ~loc]]
      in
      {
        (default_setup false) with
        fwd_code_or_noop;
        array_opt = opt_buffer [%expr [%e t].Tensor.value];
        tensor = Some t;
      }
  | _, Value_of_tensor t ->
      {
        (default_setup false) with
        array_opt =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "ppx_ocannl %%cd: the <tensor>.value notation is only supported when <tensor> is an \
                identifier";
        tensor = Some t;
      }
  | _, (Tensor | Unknown) ->
      (* Need to bind the expression computing the tensor so we don't recompute it. *)
      let v =
        (* We must use for_slot rather than slot, because the latter might not be unique. *)
        match for_slot with
        | LHS -> [%pat? nondiff__for_lhs]
        | RHS1 -> [%pat? nondiff__for_rhs1]
        | RHS2 -> [%pat? nondiff__for_rhs2]
        | RHS3 -> [%pat? nondiff__for_rhs3]
        | Prod | Scalar | Nonslot | Undet -> [%pat? nondiff__tensor]
      in
      let t = pat2expr v in
      let vb = Some (A.Vb.mk ~loc v filler) in
      let fwd_code_or_noop =
        Some
          [%expr
            if Tensor.is_fwd_root [%e t] then Tensor.embed_forward_code [%e t]
            else [%e empty_comp ~loc]]
      in
      {
        (default_setup true) with
        vb;
        fwd_code_or_noop;
        array_opt = opt_buffer [%expr [%e t].Tensor.value];
        tensor = Some t;
      }
  | _, No_grad_tensor_intro _ ->
      (* Inline tensors are not allowed to have forward code, but they are embedded. *)
      let fwd_code_or_noop =
        Some
          [%expr
            Ir.Assignments.comp
              ~embedded:(Base.Set.singleton (module Ir.Tnode) [%e filler].Tensor.value)
              Ir.Assignments.Noop]
      in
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
  | _, Code _ when Option.is_none array_opt_of_code ->
      {
        (default_setup false) with
        fwd_code_or_noop = Some filler;
        array_opt =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "ppx_ocannl %%cd: could not determine a lead array of provided code";
      }
  | _, Code _ ->
      {
        (default_setup false) with
        fwd_code_or_noop = Some filler;
        array_opt = buffer (Option.value_exn array_opt_of_code);
      }
  | _, Array -> { (default_setup false) with array_opt = opt_buffer filler }
  | _, Grad_of_tensor ({ pexp_desc = Pexp_ident _; _ } as t) ->
      { (default_setup false) with array_opt = buffer filler; tensor = Some t }
  | _, Grad_of_tensor t ->
      {
        (default_setup false) with
        array_opt =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc
               "ppx_ocannl %%cd: the <tensor>.grad notation is only supported when <tensor> is an \
                identifier";
        tensor = Some t;
      }
  | _, (Merge_value _ | Merge_grad _) when is_lhs ->
      {
        (default_setup false) with
        array_opt =
          Ast_builder.Default.pexp_extension ~loc
          @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: merge buffers cannot be assigned to";
      }
  | _, Merge_value t ->
      {
        (default_setup false) with
        array_opt = [%expr Some (Merge_buffer [%e filler])];
        tensor = Some t;
      }
  | _, Merge_grad t ->
      {
        (default_setup false) with
        array_opt = [%expr Option.map [%e filler] ~f:(fun tn -> Ir.Assignments.Merge_buffer tn)];
        tensor = Some t;
      }

let args_for ~loc = function
  | { filler_typ = Merge_grad _; tensor = Some t; _ } -> (t, [%expr true], [%expr true])
  | { filler_typ = Grad_of_tensor _; tensor = Some t; _ } -> (t, [%expr true], [%expr false])
  | { filler_typ = Merge_value _; tensor = Some t; _ } -> (t, [%expr false], [%expr true])
  | { filler_typ = _; tensor = Some t; _ } -> (t, [%expr false], [%expr false])
  | _ ->
      ( Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc
             "ppx_ocannl %%cd: cannot use `~logic` (infer shapes) for arrays, use tensors or \
              `.value` or `.grad` notation",
        [%expr false],
        [%expr false] )

let compare_slots a b =
  match (a, b) with
  | Nonslot, _ -> 1
  | _, Nonslot -> -1
  | Undet, _ -> 1
  | _, Undet -> -1
  | Scalar, _ -> 1
  | _, Scalar -> -1
  | _ -> 0

(** Helper function to handle cases (for Pexp_match, Pexp_function with cases, etc.) *)
let handle_cases ~bad_pun_hints ~proj_in_scope transl cases =
  let fields, transformed_cases =
    List.unzip
    @@ List.map cases ~f:(fun ({ pc_rhs; _ } as c) ->
        let res = transl ~bad_pun_hints ~proj_in_scope pc_rhs in
        ((res.vbs, res.typ, res.slot), { c with pc_rhs = res.expr }))
  in
  let vbss, typs, slots = List.unzip3 fields in
  (* TODO: make the inference of typ and slot more strict by detecting mismatches. *)
  let typ = Option.value ~default:Unknown @@ List.find typs ~f:(Fn.non is_unknown) in
  let slot = List.hd_exn @@ List.sort slots ~compare:compare_slots in
  let loc = (List.hd_exn cases).pc_lhs.ppat_loc in
  ( transformed_cases,
    {
      vbs = reduce_vbss vbss;
      typ;
      slot;
      expr = [%expr ()];
      (* This will be replaced by the caller *)
      array_opt_of_code = None;
    } )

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

let translate ?ident_label (expr : expression) : result =
  let punned = Hashtbl.create (module String) in
  let rec transl ~bad_pun_hints ~proj_in_scope (expr : expression) : result =
    let loc = expr.pexp_loc in
    let default_result =
      { vbs = no_vbs; typ = Tensor; slot = Undet; expr; array_opt_of_code = None }
    in
    let loop = transl ~bad_pun_hints in
    let assignment_op accu_op = lookup_assignment_op ~loc accu_op in
    let unary_op un_op = lookup_unary_op ~loc un_op in
    let vec_unary_op vec_un_op = lookup_vec_unary_op ~loc vec_un_op in
    let binary_op bin_op = lookup_binary_op ~loc bin_op in
    let ternary_op tern_op = lookup_ternary_op ~loc tern_op in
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
              (Lazy.force projections.Tensor.product_shape)]
      | _ -> [%expr ()]
    in
    (* TODO: collapse these (code reuse) *)
    let process_assign_ternop ~accu_op ~lhs ~tern_op ~rhs1 ~rhs2 ~rhs3 ?projections ~proj_in_scope
        () =
      let initialize_neutral, accu_op = assignment_op accu_op in
      let lhs_result = loop ~proj_in_scope:true lhs in
      let setup_l = setup_array ~punned ~bad_pun_hints ~for_slot:LHS lhs_result in
      let _, tern_op = ternary_op tern_op in
      let setup_r1 =
        setup_array ~punned ~bad_pun_hints ~for_slot:RHS1 @@ loop ~proj_in_scope rhs1
      in
      let setup_r2 =
        setup_array ~punned ~bad_pun_hints ~for_slot:RHS2 @@ loop ~proj_in_scope rhs2
      in
      let setup_r3 =
        setup_array ~punned ~bad_pun_hints ~for_slot:RHS3 @@ loop ~proj_in_scope rhs3
      in
      let initialize_neutral = if initialize_neutral then [%expr true] else [%expr false] in
      let projections_lazy, projections_debug =
        match projections with
        | Some prjs ->
            ([%expr [%e prjs].Tensor.projections], [%expr [%e prjs].Tensor.projections_debug])
        | None ->
            let lhs_dims = project_p_dims "LHS" lhs.pexp_loc setup_l in
            let rhs1_dims = project_p_dims "RHS1" lhs.pexp_loc setup_r1 in
            let rhs2_dims = project_p_dims "RHS2" lhs.pexp_loc setup_r2 in
            let rhs3_dims = project_p_dims "RHS3" lhs.pexp_loc setup_r3 in
            let project_lhs = project_p_slot "LHS" lhs.pexp_loc setup_l in
            let project_rhs1 = project_p_slot "RHS1" rhs1.pexp_loc setup_r1 in
            let project_rhs2 = project_p_slot "RHS2" rhs2.pexp_loc setup_r2 in
            let project_rhs3 = project_p_slot "RHS3" rhs3.pexp_loc setup_r3 in
            let proj_lazy =
              [%expr
                lazy
                  (let p = Lazy.force projections.Tensor.projections in
                   Ir.Indexing.
                     {
                       components = p.components;
                       extent_syms = p.extent_syms;
                       lhs_dims = [%e lhs_dims];
                       rhs_dims = [| [%e rhs1_dims]; [%e rhs2_dims]; [%e rhs3_dims] |];
                       project_lhs = [%e project_lhs];
                       project_rhs = [| [%e project_rhs1]; [%e project_rhs2]; [%e project_rhs3] |];
                       debug_info =
                         {
                           p.debug_info with
                           trace =
                             ( "ppx_cd " ^ [%e expr2string_or_empty accu_op] ^ " "
                               ^ [%e expr2string_or_empty tern_op],
                               Ir.Indexing.unique_debug_id () )
                             :: p.debug_info.trace;
                         };
                     })]
            in
            let slot_suffix =
              slot_permutation_suffix ~lhs_slot:setup_l.slot
                ~rhs_slots:[| setup_r1.slot; setup_r2.slot; setup_r3.slot |]
            in
            let proj_debug =
              if String.is_empty slot_suffix then [%expr projections.Tensor.projections_debug]
              else
                let suffix_expr = Ast_builder.Default.estring ~loc slot_suffix in
                [%expr projections.Tensor.projections_debug ^ [%e suffix_expr]]
            in
            (proj_lazy, proj_debug)
      in
      (* FIXME: might be better to treat missing [rhs1, rhs2, rhs3] as zeros or errors rather than
         eliding the code, only lhs should decide whether to elide the code. *)
      let body_for_lhs =
        [%expr
          [%e shape_infer loc lhs_result];
          Option.map3 [%e setup_r1.array_opt] [%e setup_r2.array_opt] [%e setup_r3.array_opt]
            ~f:(fun rhs1 rhs2 rhs3 ->
              Ir.Assignments.Accum_op
                {
                  initialize_neutral = [%e initialize_neutral];
                  accum = [%e accu_op];
                  lhs;
                  rhs = Ternop { op = [%e tern_op]; rhs1; rhs2; rhs3 };
                  projections = [%e projections_lazy];
                  projections_debug = [%e projections_debug];
                })]
      in
      assignment ~punned ~lhs:setup_l ~rhses:[ setup_r1; setup_r2; setup_r3 ] ~body_for_lhs ()
    in
    let process_assign_binop ~accu_op ~lhs ~bin_op ~rhs1 ~rhs2 ?projections ~proj_in_scope () =
      let initialize_neutral, accu_op = assignment_op accu_op in
      let lhs_result = loop ~proj_in_scope:true lhs in
      let setup_l = setup_array ~punned ~bad_pun_hints ~for_slot:LHS lhs_result in
      let _, bin_op = binary_op bin_op in
      let setup_r1 =
        setup_array ~punned ~bad_pun_hints ~for_slot:RHS1 @@ loop ~proj_in_scope rhs1
      in
      let setup_r2 =
        setup_array ~punned ~bad_pun_hints ~for_slot:RHS2 @@ loop ~proj_in_scope rhs2
      in
      let initialize_neutral = if initialize_neutral then [%expr true] else [%expr false] in
      let projections_lazy, projections_debug =
        match projections with
        | Some prjs ->
            ([%expr [%e prjs].Tensor.projections], [%expr [%e prjs].Tensor.projections_debug])
        | None ->
            let lhs_dims = project_p_dims "LHS" lhs.pexp_loc setup_l in
            let rhs1_dims = project_p_dims "RHS1" lhs.pexp_loc setup_r1 in
            let rhs2_dims = project_p_dims "RHS2" lhs.pexp_loc setup_r2 in
            let project_lhs = project_p_slot "LHS" lhs.pexp_loc setup_l in
            let project_rhs1 = project_p_slot "RHS1" rhs1.pexp_loc setup_r1 in
            let project_rhs2 = project_p_slot "RHS2" rhs2.pexp_loc setup_r2 in
            let proj_lazy =
              [%expr
                lazy
                  (let p = Lazy.force projections.Tensor.projections in
                   Ir.Indexing.
                     {
                       components = p.components;
                       extent_syms = p.extent_syms;
                       lhs_dims = [%e lhs_dims];
                       rhs_dims = [| [%e rhs1_dims]; [%e rhs2_dims] |];
                       project_lhs = [%e project_lhs];
                       project_rhs = [| [%e project_rhs1]; [%e project_rhs2] |];
                       debug_info =
                         {
                           p.debug_info with
                           trace =
                             ( "ppx_cd " ^ [%e expr2string_or_empty accu_op] ^ " "
                               ^ [%e expr2string_or_empty bin_op],
                               Ir.Indexing.unique_debug_id () )
                             :: p.debug_info.trace;
                         };
                     })]
            in
            let slot_suffix =
              slot_permutation_suffix ~lhs_slot:setup_l.slot
                ~rhs_slots:[| setup_r1.slot; setup_r2.slot |]
            in
            let proj_debug =
              if String.is_empty slot_suffix then [%expr projections.Tensor.projections_debug]
              else
                let suffix_expr = Ast_builder.Default.estring ~loc slot_suffix in
                [%expr projections.Tensor.projections_debug ^ [%e suffix_expr]]
            in
            (proj_lazy, proj_debug)
      in
      (* FIXME: might be better to treat missing [rhs1, rhs2] as zeros or errors rather than eliding
         the code, only lhs should decide whether to elide the code. *)
      let body_for_lhs =
        [%expr
          [%e shape_infer loc lhs_result];
          Option.map2 [%e setup_r1.array_opt] [%e setup_r2.array_opt] ~f:(fun rhs1 rhs2 ->
              Ir.Assignments.Accum_op
                {
                  initialize_neutral = [%e initialize_neutral];
                  accum = [%e accu_op];
                  lhs;
                  rhs = Binop { op = [%e bin_op]; rhs1; rhs2 };
                  projections = [%e projections_lazy];
                  projections_debug = [%e projections_debug];
                })]
      in
      assignment ~punned ~lhs:setup_l ~rhses:[ setup_r1; setup_r2 ] ~body_for_lhs ()
    in
    let process_assign_unop ~accu_op ~lhs ~un_op ~rhs ?projections ~proj_in_scope () =
      let initialize_neutral, accum = assignment_op accu_op in
      let _, op = unary_op un_op in
      (* FIXME: I think this ignores the slot information here! Just assuming [projections] is
         as-should-be, but that's not consistent with omitting the projections arg (assuming it
         comes from the context). *)
      let lhs_result = loop ~proj_in_scope:true lhs in
      let setup_l = setup_array ~punned ~bad_pun_hints ~for_slot:LHS lhs_result in
      let setup_r = setup_array ~punned ~bad_pun_hints ~for_slot:RHS1 @@ loop ~proj_in_scope rhs in
      let initialize_neutral = if initialize_neutral then [%expr true] else [%expr false] in
      let projections_lazy, projections_debug =
        match projections with
        | Some prjs ->
            ([%expr [%e prjs].Tensor.projections], [%expr [%e prjs].Tensor.projections_debug])
        | None ->
            let lhs_dims = project_p_dims "LHS" lhs.pexp_loc setup_l in
            let rhs1_dims = project_p_dims "RHS1" lhs.pexp_loc setup_r in
            let project_lhs = project_p_slot "LHS" lhs.pexp_loc setup_l in
            let project_rhs1 = project_p_slot "RHS1" rhs.pexp_loc setup_r in
            let proj_lazy =
              [%expr
                lazy
                  (let p = Lazy.force projections.Tensor.projections in
                   Ir.Indexing.
                     {
                       components = p.components;
                       extent_syms = p.extent_syms;
                       lhs_dims = [%e lhs_dims];
                       rhs_dims = [| [%e rhs1_dims] |];
                       project_lhs = [%e project_lhs];
                       project_rhs = [| [%e project_rhs1] |];
                       debug_info =
                         {
                           p.debug_info with
                           trace =
                             ( "ppx_cd " ^ [%e string_expr ~loc accu_op] ^ " "
                               ^ [%e string_expr ~loc un_op],
                               Ir.Indexing.unique_debug_id () )
                             :: p.debug_info.trace;
                         };
                     })]
            in
            let slot_suffix =
              slot_permutation_suffix ~lhs_slot:setup_l.slot ~rhs_slots:[| setup_r.slot |]
            in
            let proj_debug =
              if String.is_empty slot_suffix then [%expr projections.Tensor.projections_debug]
              else
                let suffix_expr = Ast_builder.Default.estring ~loc slot_suffix in
                [%expr projections.Tensor.projections_debug ^ [%e suffix_expr]]
            in
            (proj_lazy, proj_debug)
      in
      (* FIXME: might be better to treat missing [rhs] as zeros or errors rather than eliding the
         code, only lhs should decide whether to elide the code. *)
      let body_for_lhs =
        [%expr
          [%e shape_infer loc lhs_result];
          Option.map [%e setup_r.array_opt] ~f:(fun rhs ->
              Ir.Assignments.Accum_op
                {
                  initialize_neutral = [%e initialize_neutral];
                  accum = [%e accum];
                  lhs;
                  rhs = Unop { op = [%e op]; rhs };
                  projections = [%e projections_lazy];
                  projections_debug = [%e projections_debug];
                })]
      in
      assignment ~punned ~lhs:setup_l ~rhses:[ setup_r ] ~body_for_lhs ()
    in
    let process_vec_unop ~lhs ~vec_un_op ~rhs ?projections ~proj_in_scope () =
      (* Vector unary operations do not have accumulation, they directly set values *)
      let _, op = vec_unary_op vec_un_op in
      let lhs_result = loop ~proj_in_scope:true lhs in
      let setup_l = setup_array ~punned ~bad_pun_hints ~for_slot:LHS lhs_result in
      let setup_r = setup_array ~punned ~bad_pun_hints ~for_slot:RHS1 @@ loop ~proj_in_scope rhs in
      let projections_lazy, projections_debug =
        match projections with
        | Some prjs ->
            ([%expr [%e prjs].Tensor.projections], [%expr [%e prjs].Tensor.projections_debug])
        | None ->
            let lhs_dims = project_p_dims "LHS" lhs.pexp_loc setup_l in
            let rhs1_dims = project_p_dims "RHS1" lhs.pexp_loc setup_r in
            let project_lhs = project_p_slot "LHS" lhs.pexp_loc setup_l in
            let project_rhs1 = project_p_slot "RHS1" rhs.pexp_loc setup_r in
            let proj_lazy =
              [%expr
                lazy
                  (let p = Lazy.force projections.Tensor.projections in
                   Ir.Indexing.
                     {
                       components = p.components;
                       extent_syms = p.extent_syms;
                       lhs_dims = [%e lhs_dims];
                       rhs_dims = [| [%e rhs1_dims] |];
                       project_lhs = [%e project_lhs];
                       project_rhs = [| [%e project_rhs1] |];
                       debug_info =
                         {
                           p.debug_info with
                           trace =
                             ( "ppx_cd vec " ^ [%e string_expr ~loc vec_un_op],
                               Ir.Indexing.unique_debug_id () )
                             :: p.debug_info.trace;
                         };
                     })]
            in
            (proj_lazy, [%expr projections.Tensor.projections_debug])
      in
      let body_for_lhs =
        [%expr
          [%e shape_infer loc lhs_result];
          Option.map [%e setup_r.array_opt] ~f:(fun rhs ->
              Ir.Assignments.Set_vec_unop
                {
                  lhs;
                  op = [%e op];
                  rhs;
                  projections = [%e projections_lazy];
                  projections_debug = [%e projections_debug];
                })]
      in
      assignment ~punned ~lhs:setup_l ~rhses:[ setup_r ] ~body_for_lhs ()
    in
    let unop_of_buffers op = function
      | [ rhs ] -> [%expr Ir.Assignments.Unop { op = [%e op]; rhs = [%e rhs] }]
      | _ -> assert false
    in
    let binop_of_buffers op = function
      | [ rhs1; rhs2 ] ->
          [%expr Ir.Assignments.Binop { op = [%e op]; rhs1 = [%e rhs1]; rhs2 = [%e rhs2] }]
      | _ -> assert false
    in
    let ternop_of_buffers op = function
      | [ rhs1; rhs2; rhs3 ] ->
          [%expr
            Ir.Assignments.Ternop
              { op = [%e op]; rhs1 = [%e rhs1]; rhs2 = [%e rhs2]; rhs3 = [%e rhs3] }]
      | _ -> assert false
    in
    let transpose_of_tensors logic = function
      | [ t1 ] -> [%expr Shape.Transpose ([%e logic], [%e t1].Tensor.shape)]
      | _ -> assert false
    in
    let broadcast_of_tensors logic = function
      | [ t1; t2 ] ->
          [%expr Shape.Broadcast ([%e logic], [%e t1].Tensor.shape, [%e t2].Tensor.shape)]
      | _ -> assert false
    in
    let broadcast_tern_of_tensors logic = function
      | [ t1; t2; t3 ] ->
          [%expr
            Shape.Broadcast_tern
              ([%e logic], [%e t1].Tensor.shape, [%e t2].Tensor.shape, [%e t3].Tensor.shape)]
      | _ -> assert false
    in
    let collect_logic_captures ~loc ~spec = function
      | None -> ([], [%expr []])
      | Some (head, _) when is_shortcut_logic spec ->
          let loc = head.pexp_loc in
          let error =
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%cd: captures apply to einsum specs only; ~logic:%S has no einsum \
                  labels"
                 spec
          in
          (* Shortcut logic ignores capture_dims, so keep the diagnostic in a binding. *)
          ([ Ast_builder.Default.value_binding ~loc ~pat:[%pat? _] ~expr:error ], [%expr []])
      | Some (head, rest) -> collect_capture_labels ~loc ~spec head rest
    in
    let process_raw_accum ~accu_op ~lhs ~rhses ~rhs_of_buffers ~logic =
      let initialize_neutral, accu_op = assignment_op accu_op in
      let setup_l = setup_array ~punned ~bad_pun_hints ~for_slot:LHS @@ loop ~proj_in_scope lhs in
      let setup_rs =
        List.map rhses ~f:(fun (slot, rhs) ->
            setup_array ~punned ~bad_pun_hints ~for_slot:slot @@ loop ~proj_in_scope rhs)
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
    in
    (* OCaml parses the trailing list as a positional argument of the RHS application, rather than
       an argument of the labelled spec. Move it onto the literal for the logic arms below. Only
       inspect the application spine used by those arms. *)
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
                                  A.Exp.apply ~loc:literal.pexp_loc literal [ (Nolabel, captures) ]
                                )
                            | arg -> arg) );
                  }
            | _ -> None)
        | _ -> None
      in
      match rhs.pexp_desc with
      | Pexp_apply (({ pexp_desc = Pexp_ident { txt = Lident op; _ }; _ } as fn), args)
      | Pexp_apply
          ( ({ pexp_desc = Pexp_apply ({ pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }, _); _ }
             as fn),
            args )
        when Hashtbl.mem unary_ops op || Hashtbl.mem binary_ops op || Hashtbl.mem ternary_ops op
        -> (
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
    (* %oc anti-quotation: preserve the expression without transformation *)
    | [%expr [%oc [%e? oc_expr]]] -> { default_result with expr = oc_expr }
    | { pexp_desc = Pexp_extension ({ txt = "oc"; _ }, _); _ } ->
        {
          default_result with
          expr =
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc "%%oc expects a single expression";
        }
    | { pexp_desc = Pexp_constant (Pconst_float _); _ } ->
        { default_result with expr = [%expr NTDSL.number [%e expr]]; slot = Scalar }
    | { pexp_desc = Pexp_constant (Pconst_integer (_, Some ('L' | 'l'))); _ } ->
        { default_result with expr = [%expr NTDSL.bits [%e expr]]; slot = Scalar }
    | { pexp_desc = Pexp_constant (Pconst_integer _); _ } ->
        { default_result with expr = [%expr NTDSL.number (Float.of_int [%e expr])]; slot = Scalar }
    (* Axis-labelled constant literals (see ppx_op.ml): a type-annotation on a numeric literal sets
       the output dimension basis of its size-1 axis, e.g. [(2.0 : rgb)]. Replaces the old
       char-literal form (['q' 2.0]). Only a bare type constructor name is accepted as the basis. *)
    | {
     pexp_desc =
       Pexp_constraint
         ( ({ pexp_desc = Pexp_constant (Pconst_float _); _ } as f),
           { ptyp_desc = Ptyp_constr ({ txt = Lident basis; _ }, []); ptyp_loc; _ } );
     _;
    } ->
        let axis = Ast_builder.Default.estring ~loc:ptyp_loc basis in
        {
          default_result with
          expr = [%expr NTDSL.number ~axis_basis:[%e axis] [%e f]];
          slot = Scalar;
        }
    | {
     pexp_desc =
       Pexp_constraint
         ( ({ pexp_desc = Pexp_constant (Pconst_integer (_, Some ('L' | 'l'))); _ } as i),
           { ptyp_desc = Ptyp_constr ({ txt = Lident basis; _ }, []); ptyp_loc; _ } );
     _;
    } ->
        let axis = Ast_builder.Default.estring ~loc:ptyp_loc basis in
        {
          default_result with
          expr = [%expr NTDSL.bits ~axis_basis:[%e axis] [%e i]];
          slot = Scalar;
        }
    | {
     pexp_desc =
       Pexp_constraint
         ( ({ pexp_desc = Pexp_constant (Pconst_integer _); _ } as i),
           { ptyp_desc = Ptyp_constr ({ txt = Lident basis; _ }, []); ptyp_loc; _ } );
     _;
    } ->
        let axis = Ast_builder.Default.estring ~loc:ptyp_loc basis in
        {
          default_result with
          expr = [%expr NTDSL.number ~axis_basis:[%e axis] (Float.of_int [%e i])];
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
                  ~hint_label:(Option.map ~f:(fun s -> [%expr [ [%e s] ]]) ident_label)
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
              array_opt_of_code = None;
              slot;
            }
        | Lident _tensor_name, _ ->
            {
              default_result with
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: tensors inline-defined in code cannot have initializers, \
                      but you can use an init_data field";
            }
        | _ ->
            {
              default_result with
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
          typ = Grad_of_tensor [%expr t1];
          slot = RHS1;
          expr = [%expr Option.map t1.Tensor.diff ~f:(fun d -> d.Tensor.grad)];
        }
    | [%expr rhs2] -> { default_result with typ = Array; slot = RHS2 }
    | [%expr t2] -> { default_result with typ = Tensor; slot = RHS2 }
    | [%expr v2] -> { default_result with typ = Array; slot = RHS2; expr = [%expr t2.Tensor.value] }
    | [%expr g2] ->
        {
          default_result with
          typ = Grad_of_tensor [%expr t2];
          slot = RHS2;
          expr = [%expr Option.map t2.Tensor.diff ~f:(fun d -> d.Tensor.grad)];
        }
    | [%expr rhs3] -> { default_result with typ = Array; slot = RHS3 }
    | [%expr t3] -> { default_result with typ = Tensor; slot = RHS3 }
    | [%expr v3] -> { default_result with typ = Array; slot = RHS3; expr = [%expr t3.Tensor.value] }
    | [%expr g3] ->
        {
          default_result with
          typ = Grad_of_tensor [%expr t3];
          slot = RHS3;
          expr = [%expr Option.map t3.Tensor.diff ~f:(fun d -> d.Tensor.grad)];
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
        {
          typ = Tensor;
          slot = Scalar;
          expr = [%expr NTDSL.O.( !. ) [%e expr1]];
          array_opt_of_code = None;
          vbs = no_vbs;
        }
    | [%expr !..[%e? expr1]] ->
        {
          typ = Tensor;
          slot = Scalar;
          expr = [%expr NTDSL.O.( !.. ) [%e expr1]];
          array_opt_of_code = None;
          vbs = no_vbs;
        }
    | [%expr [%e? expr1] **. [%e? { pexp_desc = Pexp_constant (Pconst_integer _); _ } as i]] ->
        (* We need to hardcode these two patterns (for **. ) to prevent the numbers from being
           converted to tensors. *)
        let res1 = loop ~proj_in_scope expr1 in
        {
          res1 with
          typ = Tensor;
          expr = [%expr NTDSL.O.( **. ) [%e res1.expr] (Float.of_int [%e i])];
        }
    | [%expr [%e? expr1] **. [%e? expr2]] ->
        let res1 = loop ~proj_in_scope expr1 in
        { res1 with typ = Tensor; expr = [%expr NTDSL.O.( **. ) [%e res1.expr] [%e expr2]] }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
          [%e? expr1]
          ([%e? { pexp_desc = Pexp_ident _; _ } as spec] [%e? expr2])]
      when Hashtbl.mem einsum_binary_ops op_ident ->
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let slot = List.hd_exn @@ List.sort [ res1.slot; res2.slot ] ~compare:compare_slots in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs ];
          typ = Tensor;
          slot;
          expr =
            [%expr
              [%e Hashtbl.find_exn einsum_binary_ops op_ident loc]
                [%e spec] [%e res1.expr] [%e res2.expr]];
          array_opt_of_code = None;
        }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
          [%e? expr1]
          ([%e?
             { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
             [%e? expr2])]
      when String.contains spec_str '>' && Hashtbl.mem einsum_binary_ops op_ident ->
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
        let slot = List.hd_exn @@ List.sort [ res1.slot; res2.slot ] ~compare:compare_slots in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs ];
          typ = Tensor;
          slot;
          expr =
            with_spec_source ~spec_str ~spec
              [%expr
                [%e Hashtbl.find_exn einsum_binary_ops op_ident loc]
                  [%e spec] [%e res1.expr] [%e res2.expr]];
          array_opt_of_code = None;
        }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
          [%e? expr1]
          ([%e? expr2]
             [%e?
               {
                 pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _));
                 pexp_loc = spec_loc;
                 _;
               }])]
      when String.contains spec_str '>' && Hashtbl.mem einsum_binary_ops op_ident ->
        (* Need duplication because of pattern matching restriction. *)
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
        let slot = List.hd_exn @@ List.sort [ res1.slot; res2.slot ] ~compare:compare_slots in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs ];
          typ = Tensor;
          slot;
          expr =
            with_spec_source ~spec_str ~spec
              [%expr
                [%e Hashtbl.find_exn einsum_binary_ops op_ident loc]
                  [%e spec] [%e res1.expr] [%e res2.expr]];
          array_opt_of_code = None;
        }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
          [%e? expr1]
          ([%e?
             { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
             ([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as head] :: [%e? rest])
             [%e? expr2])]
      when String.contains spec_str '>' && Hashtbl.mem einsum_binary_ops op_ident ->
        let capture_vbs, capture_dims_expr = collect_capture_labels ~loc ~spec:spec_str head rest in
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
        let slot = List.hd_exn @@ List.sort [ res1.slot; res2.slot ] ~compare:compare_slots in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs; capture_vbs ];
          typ = Tensor;
          slot;
          expr =
            with_spec_source ~spec_str ~spec
              [%expr
                [%e Hashtbl.find_exn einsum_binary_ops op_ident loc]
                  ~capture_dims:[%e capture_dims_expr] [%e spec] [%e res1.expr] [%e res2.expr]];
          array_opt_of_code = None;
        }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
          [%e? expr1]
          ([%e? expr2]
             [%e?
               {
                 pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _));
                 pexp_loc = spec_loc;
                 _;
               }]
             ([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as head] :: [%e? rest]))]
      when String.contains spec_str '>' && Hashtbl.mem einsum_binary_ops op_ident ->
        let capture_vbs, capture_dims_expr = collect_capture_labels ~loc ~spec:spec_str head rest in
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
        let slot = List.hd_exn @@ List.sort [ res1.slot; res2.slot ] ~compare:compare_slots in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs; capture_vbs ];
          typ = Tensor;
          slot;
          expr =
            with_spec_source ~spec_str ~spec
              [%expr
                [%e Hashtbl.find_exn einsum_binary_ops op_ident loc]
                  ~capture_dims:[%e capture_dims_expr] [%e spec] [%e res1.expr] [%e res2.expr]];
          array_opt_of_code = None;
        }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
          [%e? expr1]
          [%e? { pexp_desc = Pexp_ident _; _ } as spec]]
      when Hashtbl.mem einsum_unary_ops op_ident ->
        let res1 = loop ~proj_in_scope expr1 in
        {
          res1 with
          typ = Tensor;
          expr =
            [%expr [%e Hashtbl.find_exn einsum_unary_ops op_ident loc] [%e spec] [%e res1.expr]];
        }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
          [%e? expr1]
          [%e?
            { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]]
      when String.contains spec_str '>' && Hashtbl.mem einsum_unary_ops op_ident ->
        let res1 = loop ~proj_in_scope expr1 in
        let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
        {
          res1 with
          typ = Tensor;
          expr =
            with_spec_source ~spec_str ~spec
              [%expr [%e Hashtbl.find_exn einsum_unary_ops op_ident loc] [%e spec] [%e res1.expr]];
        }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
          [%e? expr1]
          ([%e?
             { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
             ([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as head] :: [%e? rest]))]
      when String.contains spec_str '>' && Hashtbl.mem einsum_unary_ops op_ident ->
        let capture_vbs, capture_dims_expr = collect_capture_labels ~loc ~spec:spec_str head rest in
        let res1 = loop ~proj_in_scope expr1 in
        let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
        {
          vbs = reduce_vbss [ res1.vbs; capture_vbs ];
          typ = Tensor;
          slot = res1.slot;
          expr =
            with_spec_source ~spec_str ~spec
              [%expr
                [%e Hashtbl.find_exn einsum_unary_ops op_ident loc]
                  ~capture_dims:[%e capture_dims_expr] [%e spec] [%e res1.expr]];
          array_opt_of_code = None;
        }
    | [%expr [%e? expr1].grad] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Grad_of_tensor expr1;
              expr = [%expr Option.map [%e res1.expr].Tensor.diff ~f:(fun d -> d.Tensor.grad)];
              (* It's never a good idea to embed backprop code outside of a proper backprop pass. *)
            }
        | Merge_value _ ->
            {
              res1 with
              typ = Merge_grad expr1;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: write .grad.merge instead of .merge.grad";
            }
        | Function | Code _ | Array | Value_of_tensor _ | Grad_of_tensor _ | Merge_grad _ ->
            {
              res1 with
              typ = Array;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: only tensors have a gradient";
            })
    | [%expr [%e? expr1].value] -> (
        let res1 = loop ~proj_in_scope expr1 in
        (* TODO: maybe this is too permissive? E.g. [t1.grad.value] is accepted. *)
        match res1.typ with
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Value_of_tensor res1.expr;
              expr = [%expr [%e res1.expr].Tensor.value];
            }
        | Function | Code _ ->
            {
              res1 with
              typ = Array;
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
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            { res1 with typ = Merge_value res1.expr; expr = [%expr [%e res1.expr].Tensor.value] }
        | Value_of_tensor t ->
            { res1 with typ = Merge_value t; expr = [%expr [%e res1.expr].Tensor.value] }
        | Function | Array | Code _ ->
            {
              res1 with
              typ = Array;
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: only tensor nodes (e.g. `.value` or `.grad`) can be merged";
            }
        | Grad_of_tensor t -> { res1 with typ = Merge_grad t }
        | Merge_value _ | Merge_grad _ ->
            {
              res1 with
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc "ppx_ocannl %%cd: repeated .merge not allowed";
            })
    | [%expr [%e? expr1].forward] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Code { is_commented = false };
              expr = [%expr Tensor.consume_forward_code [%e res1.expr]];
            }
        | _ ->
            {
              res1 with
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: .forward can only be applied to tensors";
            })
    | [%expr [%e? expr1].backprop] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Code { is_commented = false };
              expr = [%expr Tensor.consume_backprop_code [%e res1.expr]];
            }
        | _ ->
            {
              res1 with
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: .backprop can only be applied to tensors";
            })
    | [%expr [%e? expr1].zero_grads] -> (
        let res1 = loop ~proj_in_scope expr1 in
        match res1.typ with
        | Unknown | Tensor | No_grad_tensor_intro _ ->
            {
              res1 with
              typ = Code { is_commented = false };
              expr =
                [%expr
                  match [%e res1.expr].diff with
                  | None ->
                      raise
                        (Invalid_argument
                           "ppx_ocannl %cd: .zero_grads requires a differentiable tensor")
                  | Some diff -> diff.zero_grads];
            }
        | _ ->
            {
              res1 with
              expr =
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: .zero_grads can only be applied to tensors";
            })
    | [%expr
        ~~([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as comment];
           [%e? expr2])] ->
        let res2 = loop ~proj_in_scope expr2 in
        let block =
          match res2.typ with
          | Code _ -> res2.expr
          | _ ->
              Ast_builder.Default.pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "ppx_ocannl %%cd: only code can be commented, e.g. assignments or t.forward, \
                    t.backprop, t.zero_grads"
        in
        {
          res2 with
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
            | [%expr [%e? t].value] -> [%expr Ir.Tnode.label_name [%e t].value]
            | [%expr [%e? t].grad] -> [%expr Ir.Tnode.label_name [%e t].value ^ ".grad"]
            | t -> [%expr Ir.Tnode.label_name [%e t].value])
        in
        let res2 = loop ~proj_in_scope expr2 in
        let block =
          match res2.typ with
          | Code _ -> res2.expr
          | _ ->
              Ast_builder.Default.pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "ppx_ocannl %%cd: only code can be commented, e.g. assignments or t.forward, \
                    t.backprop, t.zero_grads"
        in
        {
          res2 with
          expr =
            [%expr
              let __comment_block = [%e block] in
              {
                __comment_block with
                Ir.Assignments.asgns =
                  Ir.Assignments.Block_comment
                    ( String.concat_array ~sep:" " [%e Ast_helper.Exp.array ~loc:pexp_loc elements],
                      __comment_block.Ir.Assignments.asgns );
              }];
        }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }]
             ([%e? rhs1], [%e? rhs2])
             ~projections:[%e? projections])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }]
             [%e? rhs1]
             [%e? rhs2]
             ~projections:[%e? projections])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }]
             [%e? rhs1]
             ([%e? rhs2] ~projections:[%e? projections]))] ->
        (* TODO: when clause not needed here and below, it's an error if bin_op is not a primitive
           binary op. But this is error-prone with regard to ordering of the clauses. *)
        process_assign_binop ~accu_op ~lhs ~bin_op ~rhs1 ~rhs2 ~projections ~proj_in_scope:true ()
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident tern_op; _ }; _ }]
             ([%e? rhs1], [%e? rhs2], [%e? rhs3])
             ~projections:[%e? projections])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident tern_op; _ }; _ }]
             [%e? rhs1]
             [%e? rhs2]
             [%e? rhs3]
             ~projections:[%e? projections])] ->
        process_assign_ternop ~accu_op ~lhs ~tern_op ~rhs1 ~rhs2 ~rhs3 ~projections
          ~proj_in_scope:true ()
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident un_op; _ }; _ }]
             [%e? rhs]
             ~projections:[%e? projections])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          (* FIXME: this was never needed as prefix operators bind tighter? *)
          ([%e? { pexp_desc = Pexp_ident { txt = Lident un_op; _ }; _ }]
             ([%e? rhs] ~projections:[%e? projections]))]
      when Hashtbl.mem unary_ops un_op ->
        process_assign_unop ~accu_op ~lhs ~un_op ~rhs ~projections ~proj_in_scope:true ()
    | [%expr
        [%e? lhs]
        =: [%e? { pexp_desc = Pexp_ident { txt = Lident vec_un_op; _ }; _ }]
             [%e? rhs]
             ~projections:[%e? projections]]
      when Hashtbl.mem vec_unary_ops vec_un_op ->
        process_vec_unop ~lhs ~vec_un_op ~rhs ~projections ~proj_in_scope:true ()
    | [%expr
        [%e? lhs] =: [%e? { pexp_desc = Pexp_ident { txt = Lident vec_un_op; _ }; _ }] [%e? rhs]]
      when Hashtbl.mem vec_unary_ops vec_un_op && proj_in_scope ->
        process_vec_unop ~lhs ~vec_un_op ~rhs ~proj_in_scope ()
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? rhs] ~projections:[%e? projections])] ->
        process_assign_unop ~accu_op ~lhs ~un_op:"id" ~rhs ~projections ~proj_in_scope:true ()
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }]
             ([%e? rhs1], [%e? rhs2])
             ~logic:[%e? logic])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }]
             [%e? rhs1]
             [%e? rhs2]
             ~logic:[%e? logic])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }]
             [%e? rhs1]
             ([%e? rhs2] ~logic:[%e? logic]))]
      when Option.is_some (logic_spec logic) ->
        let spec, s_loc, logic, captures = Option.value_exn (logic_spec logic) in
        let capture_vbs, capture_dims = collect_logic_captures ~loc ~spec captures in
        let logic =
          let loc = s_loc in
          if String.equal spec "." then [%expr Shape.Pointwise_bin]
          else if String.equal spec "@" then
            match bin_op with
            | "/" | "div" | "**" | "pow" ->
                Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl %%cd: `~logic:\"@\"` (Compose) with `%s` looks like matrix \
                      inverse/power but computes neither; use `~logic:\".\"` for pointwise `%s`, \
                      or einsum notation for a custom contraction"
                     bin_op bin_op
            | _ -> [%expr Shape.Compose]
          else [%expr Shape.Einsum (Shape.einsum_spec [%e logic], [%e capture_dims])]
        in
        let logic = check_logic_arity ~loc:s_loc ~arity:2 ~spec logic in
        let _, bin_op = binary_op bin_op in
        let res =
          process_raw_accum ~accu_op ~lhs
            ~rhses:[ (RHS1, rhs1); (RHS2, rhs2) ]
            ~rhs_of_buffers:(binop_of_buffers bin_op) ~logic:(broadcast_of_tensors logic)
        in
        { res with vbs = reduce_vbss [ res.vbs; capture_vbs ] }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident tern_op; _ }; _ }]
             ([%e? rhs1], [%e? rhs2], [%e? rhs3])
             ~logic:[%e? logic])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident tern_op; _ }; _ }]
             [%e? rhs1]
             [%e? rhs2]
             [%e? rhs3]
             ~logic:[%e? logic])]
      when Option.is_some (logic_spec logic) ->
        let spec, s_loc, logic, captures = Option.value_exn (logic_spec logic) in
        let capture_vbs, capture_dims = collect_logic_captures ~loc ~spec captures in
        let logic =
          let loc = s_loc in
          if String.equal spec "." then [%expr Shape.Pointwise_tern]
          else if String.equal spec "@" then [%expr Shape.Compose_accumulate]
          else if String.equal tern_op "fma" then
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%cd: fma with einsum spec <%s> is not supported -- FMA accumulation \
                  semantics (the +c term is re-added on every reduction iteration) are ambiguous \
                  under contraction; use '.' or '@' for fma"
                 spec
          else [%expr Shape.Einsum_tern (Shape.einsum_spec [%e logic], [%e capture_dims])]
        in
        let logic = check_logic_arity ~loc:s_loc ~arity:3 ~spec logic in
        let _, tern_op = ternary_op tern_op in
        let res =
          process_raw_accum ~accu_op ~lhs
            ~rhses:[ (RHS1, rhs1); (RHS2, rhs2); (RHS3, rhs3) ]
            ~rhs_of_buffers:(ternop_of_buffers tern_op) ~logic:(broadcast_tern_of_tensors logic)
        in
        { res with vbs = reduce_vbss [ res.vbs; capture_vbs ] }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          (([%e? { pexp_desc = Pexp_ident { txt = Lident unop_ident; _ }; _ }] [%e? rhs])
             ~logic:[%e? logic])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident unop_ident; _ }; _ }]
             [%e? rhs]
             ~logic:[%e? logic])]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          (* FIXME: this was never needed as prefix operators bind tighter? *)
          ([%e? { pexp_desc = Pexp_ident { txt = Lident unop_ident; _ }; _ }]
             ([%e? rhs] ~logic:[%e? logic]))]
      when Hashtbl.mem unary_ops unop_ident && Option.is_some (logic_spec logic) ->
        let spec, s_loc, logic, captures = Option.value_exn (logic_spec logic) in
        let capture_vbs, capture_dims = collect_logic_captures ~loc ~spec captures in
        (* Handle both un_op priority levels -- where application binds tighter and less tight. *)
        let logic =
          let loc = s_loc in
          if String.equal spec "." then [%expr Shape.Pointwise_un]
          else if String.equal spec "T" then [%expr Shape.Transpose]
          else [%expr Shape.Permute (Shape.einsum_spec [%e logic], [%e capture_dims])]
        in
        let logic = check_logic_arity ~loc:s_loc ~arity:1 ~spec logic in
        let _, un_op = Hashtbl.find_exn unary_ops unop_ident loc in
        let res =
          process_raw_accum ~accu_op ~lhs
            ~rhses:[ (RHS1, rhs) ]
            ~rhs_of_buffers:(unop_of_buffers un_op) ~logic:(transpose_of_tensors logic)
        in
        { res with vbs = reduce_vbss [ res.vbs; capture_vbs ] }
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }] ([%e? rhs1], [%e? rhs2]))]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }] [%e? rhs1] [%e? rhs2])]
      when is_assignment accu_op && Hashtbl.mem binary_ops bin_op && proj_in_scope ->
        process_assign_binop ~accu_op ~lhs ~bin_op ~rhs1 ~rhs2 ~proj_in_scope ()
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident tern_op; _ }; _ }]
             ([%e? rhs1], [%e? rhs2], [%e? rhs3]))]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident tern_op; _ }; _ }]
             [%e? rhs1]
             [%e? rhs2]
             [%e? rhs3])]
      when is_assignment accu_op && Hashtbl.mem ternary_ops tern_op && proj_in_scope ->
        process_assign_ternop ~accu_op ~lhs ~tern_op ~rhs1 ~rhs2 ~rhs3 ~proj_in_scope ()
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident un_op; _ }; _ }] [%e? rhs])]
      when is_assignment accu_op && Hashtbl.mem unary_ops un_op && proj_in_scope ->
        process_assign_unop ~accu_op ~lhs ~un_op ~rhs ~proj_in_scope ()
    | [%expr [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }] [%e? lhs] [%e? rhs]]
      when is_assignment accu_op && proj_in_scope ->
        process_assign_unop ~accu_op ~lhs ~un_op:"id" ~rhs ~proj_in_scope ()
    | [%expr
        [%e? lhs] =: [%e? { pexp_desc = Pexp_ident { txt = Lident vec_un_op; _ }; _ }] [%e? rhs]]
      when Hashtbl.mem vec_unary_ops vec_un_op && proj_in_scope ->
        process_vec_unop ~lhs ~vec_un_op ~rhs ~proj_in_scope ()
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }] ([%e? rhs1], [%e? rhs2]))]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident bin_op; _ }; _ }] [%e? rhs1] [%e? rhs2])]
      when is_assignment accu_op && Hashtbl.mem binary_ops bin_op ->
        let logic, bin_op = binary_op bin_op in
        process_raw_accum ~accu_op ~lhs
          ~rhses:[ (RHS1, rhs1); (RHS2, rhs2) ]
          ~rhs_of_buffers:(binop_of_buffers bin_op) ~logic:(broadcast_of_tensors logic)
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident tern_op; _ }; _ }]
             ([%e? rhs1], [%e? rhs2], [%e? rhs3]))]
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident tern_op; _ }; _ }]
             [%e? rhs1]
             [%e? rhs2]
             [%e? rhs3])]
      when is_assignment accu_op && Hashtbl.mem ternary_ops tern_op ->
        let logic, tern_op = ternary_op tern_op in
        process_raw_accum ~accu_op ~lhs
          ~rhses:[ (RHS1, rhs1); (RHS2, rhs2); (RHS3, rhs3) ]
          ~rhs_of_buffers:(ternop_of_buffers tern_op) ~logic:(broadcast_tern_of_tensors logic)
    | [%expr
        [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }]
          [%e? lhs]
          ([%e? { pexp_desc = Pexp_ident { txt = Lident un_op; _ }; _ }] [%e? rhs])]
      when is_assignment accu_op && Hashtbl.mem unary_ops un_op ->
        let logic, un_op = Hashtbl.find_exn unary_ops un_op loc in
        process_raw_accum ~accu_op ~lhs
          ~rhses:[ (RHS1, rhs) ]
          ~rhs_of_buffers:(unop_of_buffers un_op) ~logic:(transpose_of_tensors logic)
    | [%expr [%e? { pexp_desc = Pexp_ident { txt = Lident accu_op; _ }; _ }] [%e? lhs] [%e? rhs]]
      when is_assignment accu_op ->
        process_raw_accum ~accu_op ~lhs
          ~rhses:[ (RHS1, rhs) ]
          ~rhs_of_buffers:(unop_of_buffers [%expr Ir.Ops.Identity])
          ~logic:(transpose_of_tensors [%expr Shape.Pointwise_un])
    | [%expr [%e? expr1] [%e? expr2] [%e? expr3]] ->
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let res3 = loop ~proj_in_scope expr3 in
        let slot =
          List.hd_exn @@ List.sort [ res1.slot; res2.slot; res3.slot ] ~compare:compare_slots
        in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs; res3.vbs ];
          typ = res1.typ;
          slot;
          expr = substitute_named_form_spec [%expr [%e res1.expr] [%e res2.expr] [%e res3.expr]];
          array_opt_of_code = None;
        }
    | [%expr [%e? expr1] [%e? expr2]] ->
        let res1 = loop ~proj_in_scope expr1 in
        let res2 = loop ~proj_in_scope expr2 in
        let slot = List.hd_exn @@ List.sort [ res1.slot; res2.slot ] ~compare:compare_slots in
        {
          vbs = reduce_vbss [ res1.vbs; res2.vbs ];
          typ = res1.typ;
          slot;
          expr = substitute_named_form_spec [%expr [%e res1.expr] [%e res2.expr]];
          array_opt_of_code = None;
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
        let bad_pun_hints =
          Set.union_list (module String)
          @@ bad_pun_hints
             :: List.map args ~f:(fun arg ->
                 match arg.pparam_desc with
                 | Pparam_val (_, _, pat) -> collect_pat_idents pat
                 | _ -> Set.empty (module String))
        in
        (* Dimension captures are bound per call, at the top of the body (gh-ocannl-1507). *)
        let transl_bind_captures ~bad_pun_hints ~proj_in_scope body =
          let res = transl ~bad_pun_hints ~proj_in_scope body in
          let vbs, expr = bind_captures ~loc res.vbs res.expr in
          { res with vbs; expr }
        in
        let result =
          match body with
          | Pfunction_body body ->
              let res = transl_bind_captures ~bad_pun_hints ~proj_in_scope body in
              {
                res with
                typ = Function;
                expr =
                  { expr with pexp_desc = Pexp_function (args, constr, Pfunction_body res.expr) };
              }
          | Pfunction_cases (cases, loc, attrs) ->
              let transformed_cases, cases_result =
                handle_cases ~bad_pun_hints ~proj_in_scope transl_bind_captures cases
              in
              {
                cases_result with
                typ = Function;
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
          array_opt_of_code = res2.array_opt_of_code;
        }
    | [%expr if [%e? expr1] then [%e? expr2] else [%e? expr3]] ->
        let res2 = loop ~proj_in_scope expr2 in
        let res3 = loop ~proj_in_scope expr3 in
        let typ = if is_unknown res2.typ then res3.typ else res2.typ in
        let slot = List.hd_exn @@ List.sort [ res2.slot; res3.slot ] ~compare:compare_slots in
        {
          vbs = reduce_vbss [ res2.vbs; res3.vbs ];
          typ;
          slot;
          expr = [%expr if [%e expr1] then [%e res2.expr] else [%e res3.expr]];
          array_opt_of_code = None;
        }
    | [%expr if [%e? expr1] then [%e? expr2]] ->
        let res2 = loop ~proj_in_scope expr2 in
        {
          vbs = res2.vbs;
          typ = Code { is_commented = false };
          slot = Nonslot;
          expr = [%expr if [%e expr1] then [%e res2.expr] else Ir.Assignments.empty_comp];
          array_opt_of_code = res2.array_opt_of_code;
        }
    | { pexp_desc = Pexp_match (expr1, cases); _ } ->
        let transformed_cases, cases_result =
          handle_cases ~bad_pun_hints ~proj_in_scope transl cases
        in
        { cases_result with expr = { expr with pexp_desc = Pexp_match (expr1, transformed_cases) } }
    | { pexp_desc = Pexp_let (_recflag, _bindings, _body); _ } ->
        {
          default_result with
          typ = Unknown;
          expr =
            Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "ppx_ocannl %%cd: let-in: local let-bindings are not supported; use an inline \
                  declaration { ident } or bind outside the %%cd payload";
        }
    | { pexp_desc = Pexp_open (decl, expr1); _ } ->
        let res1 = loop ~proj_in_scope expr1 in
        { res1 with expr = { expr with pexp_desc = Pexp_open (decl, res1.expr) } }
    | { pexp_desc = Pexp_letmodule (name, module_expr, expr1); _ } ->
        let res1 = loop ~proj_in_scope expr1 in
        { res1 with expr = { expr with pexp_desc = Pexp_letmodule (name, module_expr, res1.expr) } }
    | _ ->
        (* A named einsum form's literal spec reads identifiers as an operator's does, here and in
           the application arms above (gh-ocannl-2060). *)
        { default_result with typ = Unknown; expr = substitute_named_form_spec expr }
  in
  let res = transl ~proj_in_scope:false ~bad_pun_hints:(Set.empty (module String)) expr in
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
