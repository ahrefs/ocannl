(** Compiled-interface reader for [ocannl_tensor__Operation.cmi], via [compiler-libs.common].

    Kept in its own compilation unit so [compiler-libs]'s top-level [Parsetree], [Longident],
    [Asttypes] and [Location] modules never collide with [ppxlib] in [ppx_dsl_operators.ml].

    RECOGNISED FORMS (closed).
    - Module lookup: follows nested [Types.Sig_module] items through [Types.Mty_signature] and
      [Types.Mty_functor (_, body)] along an explicit module path. Any other module-type form (an
      unresolved [Mty_ident] or [Mty_alias]) or missing path segment returns [Error].
    - Value entries: direct [Types.Sig_value] items of the located signature.
    - Type classification: unwinds [Types.Tlink], [Types.Tsubst] and [Types.Tpoly] on the outer
      [Types.Tarrow] spine; classifies [Tensor.t] by a path ending in [Tensor.t] or [*__Tensor.t],
      [string] by a path ending in [string], [String.t] or [*__String.t], [unit] by a path ending in
      [unit], and other 0-ary type constructors by their last path component (keeping
      parameter-order checks independent of wrapper prefixes). Optional parameter payload types
      unwrap the outer [option] that [Types.Tarrow (Asttypes.Optional _, ...)] carries and check
      [string] for [?spec_source], [string list] for [?label], and [Tnode.Label.t] (including
      [Tn.Label.t] or [*__Tnode.Label.t]) for [?node_label]. Does not expand arbitrary type aliases
      outside those paths. *)

open Base

type param_kind = Tensor | String | Unit | Other of string

let equal_param_kind a b =
  match (a, b) with
  | Tensor, Tensor | String, String | Unit, Unit -> true
  | Other x, Other y -> String.equal x y
  | _ -> false

type value_info = {
  name : string;
  positional_params : param_kind list;
  has_optional_label_string_list : bool;
  has_optional_node_label : bool;
  has_optional_spec_source_string : bool;
}

let path_components path = String.split (Path.name path) ~on:'.'

let rec unwind ty =
  match Types.get_desc ty with
  | Types.Tlink t | Types.Tsubst (t, _) | Types.Tpoly (t, _) -> unwind t
  | _ -> ty

let is_tensor_path path =
  match List.rev (path_components path) with
  | "t" :: mod_name :: _ ->
      String.equal mod_name "Tensor" || String.is_suffix mod_name ~suffix:"__Tensor"
  | _ -> false

let is_string_path path =
  match List.rev (path_components path) with
  | "string" :: _ -> true
  | "t" :: mod_name :: _ ->
      String.equal mod_name "String" || String.is_suffix mod_name ~suffix:"__String"
  | _ -> false

let is_unit_path path =
  match List.rev (path_components path) with "unit" :: _ -> true | _ -> false

let is_option_path path =
  match List.rev (path_components path) with
  | "option" :: _ -> true
  | "t" :: mod_name :: _ ->
      String.equal mod_name "Option" || String.is_suffix mod_name ~suffix:"__Option"
  | _ -> false

let is_list_path path =
  match List.rev (path_components path) with
  | "list" :: _ -> true
  | "t" :: mod_name :: _ ->
      String.equal mod_name "List" || String.is_suffix mod_name ~suffix:"__List"
  | _ -> false

let is_tnode_label_path path =
  match List.rev (path_components path) with
  | "t" :: "Label" :: mod_name :: _ ->
      String.equal mod_name "Tnode" || String.equal mod_name "Tn"
      || String.is_suffix mod_name ~suffix:"__Tnode"
  | _ -> false

let is_string_type ty =
  match Types.get_desc (unwind ty) with
  | Types.Tconstr (path, [], _) -> is_string_path path
  | _ -> false

let is_string_list_type ty =
  match Types.get_desc (unwind ty) with
  | Types.Tconstr (path, [ elem ], _) -> is_list_path path && is_string_type elem
  | _ -> false

let is_tnode_label_type ty =
  match Types.get_desc (unwind ty) with
  | Types.Tconstr (path, [], _) -> is_tnode_label_path path
  | _ -> false

(* In OCaml's [Types.Tarrow (Asttypes.Optional _, dom, _, _)], [dom] is already wrapped in [option].
   Unwrap that outer [option] to inspect the payload type a caller supplies. *)
let optional_payload ty =
  match Types.get_desc (unwind ty) with
  | Types.Tconstr (path, [ inner ], _) when is_option_path path -> Some inner
  | _ -> None

let classify_type ty =
  match Types.get_desc (unwind ty) with
  | Types.Tconstr (path, [], _) when is_tensor_path path -> Tensor
  | Types.Tconstr (path, [], _) when is_string_path path -> String
  | Types.Tconstr (path, [], _) when is_unit_path path -> Unit
  | Types.Tconstr (path, [], _) ->
      let suffix = Option.value (List.last (path_components path)) ~default:(Path.name path) in
      Other suffix
  | Types.Tconstr (path, args, _) ->
      let suffix = Option.value (List.last (path_components path)) ~default:(Path.name path) in
      Other (Printf.sprintf "%s/%d" suffix (List.length args))
  | _ -> Other "<non-constr>"

let rec arrow_spine ty =
  match Types.get_desc (unwind ty) with
  | Types.Tarrow (label, dom, cod, _) ->
      let rest = arrow_spine cod in
      (label, dom) :: rest
  | _ -> []

let value_info_of_val name val_type =
  let params = arrow_spine val_type in
  let positional_params =
    List.filter_map params ~f:(function
      | Asttypes.Nolabel, dom -> Some (classify_type dom)
      | (Asttypes.Labelled _ | Asttypes.Optional _), _ -> None)
  in
  let has_optional ~param_name ~check_payload =
    List.exists params ~f:(function
      | Asttypes.Optional l, dom when String.equal l param_name ->
          Option.value_map (optional_payload dom) ~default:false ~f:check_payload
      | _ -> false)
  in
  {
    name;
    positional_params;
    has_optional_label_string_list =
      has_optional ~param_name:"label" ~check_payload:is_string_list_type;
    has_optional_node_label =
      has_optional ~param_name:"node_label" ~check_payload:is_tnode_label_type;
    has_optional_spec_source_string =
      has_optional ~param_name:"spec_source" ~check_payload:is_string_type;
  }

let rec signature_of_mty = function
  | Types.Mty_signature items -> Ok items
  | Types.Mty_functor (_, body) -> signature_of_mty body
  | _ -> Error "unsupported module type constructor (expected signature or functor)"

let rec find_submodule items = function
  | [] -> Ok items
  | seg :: rest -> (
      match
        List.find_map items ~f:(function
          | Types.Sig_module (id, _, md, _, _) when String.equal (Ident.name id) seg ->
              Some md.Types.md_type
          | _ -> None)
      with
      | None -> Error (Printf.sprintf "module segment %S not found" seg)
      | Some mty -> Result.bind (signature_of_mty mty) ~f:(fun sub -> find_submodule sub rest))

let direct_values items =
  List.filter_map items ~f:(function
    | Types.Sig_value (id, vd, _) -> Some (value_info_of_val (Ident.name id) vd.Types.val_type)
    | _ -> None)

type operation_dsl = {
  tdsl : value_info list;
  tdsl_o : value_info list;
  ntdsl : value_info list;
  ntdsl_o : value_info list;
}

let read_operation_cmi path =
  let cmi = Cmi_format.read_cmi path in
  let items = cmi.Cmi_format.cmi_sign in
  let read_at segs =
    Result.map (find_submodule items segs) ~f:direct_values
    |> Result.map_error ~f:(fun msg ->
        Printf.sprintf "%s (%s): %s" path (String.concat ~sep:"." segs) msg)
  in
  Result.bind
    (read_at [ "DSL_modules"; "TDSL" ])
    ~f:(fun tdsl ->
      Result.bind
        (read_at [ "DSL_modules"; "TDSL"; "O" ])
        ~f:(fun tdsl_o ->
          Result.bind
            (read_at [ "DSL_modules"; "NTDSL" ])
            ~f:(fun ntdsl ->
              Result.map
                (read_at [ "DSL_modules"; "NTDSL"; "O" ])
                ~f:(fun ntdsl_o -> { tdsl; tdsl_o; ntdsl; ntdsl_o }))))

(* The values of the standard library whose result, after all arguments, has any type. *)
let stdlib_names_of_any_result () =
  let cmi = Cmi_format.read_cmi (Stdlib.Filename.concat Config.standard_library "stdlib.cmi") in
  let rec result ty =
    match Types.get_desc (unwind ty) with Types.Tarrow (_, _, cod, _) -> result cod | desc -> desc
  in
  List.filter_map cmi.Cmi_format.cmi_sign ~f:(function
    | Types.Sig_value (id, vd, _) -> (
        match result vd.Types.val_type with Types.Tvar _ -> Some (Ident.name id) | _ -> None)
    | _ -> None)

let stdlib_value_names () =
  let cmi = Cmi_format.read_cmi (Stdlib.Filename.concat Config.standard_library "stdlib.cmi") in
  List.filter_map cmi.Cmi_format.cmi_sign ~f:(function
    | Types.Sig_value (id, _, _) -> Some (Ident.name id)
    | _ -> None)

(* How OCaml reads [name], by its lexer: a lower-case identifier is an ordinary value name. Of the
   rest, those that its parser takes for one between parentheses are operators. *)
let value_name_class name =
  let tokens text =
    let lexbuf = Lexing.from_string text in
    let rec all acc =
      match Lexer.token lexbuf with Parser.EOF -> List.rev acc | token -> all (token :: acc)
    in
    all []
  in
  match tokens name with
  | [ Parser.LIDENT _ ] -> `Ordinary
  | _ | (exception _) -> (
      match Parse.val_ident (Lexing.from_string ("( " ^ name ^ " )")) with
      | Longident.Lident parsed when String.equal parsed name -> `Operator
      | _ | (exception _) -> `No_value_name)

let is_all_tensor_op (v : value_info) =
  (not (List.is_empty v.positional_params))
  && List.for_all v.positional_params ~f:(function
    | Tensor -> true
    | String | Unit | Other _ -> false)

let first_positional_is_string (v : value_info) =
  match v.positional_params with String :: _ -> true | _ -> false

(* Strip one trailing [unit] parameter that [Make_DSL]'s [Tensor.op_fun] carries and [Make_DSL.O]
   applies away. *)
let strip_trailing_unit params =
  match List.rev params with Unit :: rest -> List.rev rest | _ -> params
