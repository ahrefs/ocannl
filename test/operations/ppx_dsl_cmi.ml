(** Compiled-interface reader for [ocannl_tensor__Operation.cmi], via [compiler-libs.common].

    Kept in its own compilation unit so [compiler-libs]'s top-level [Parsetree], [Longident],
    [Asttypes] and [Location] modules never collide with [ppxlib] in [ppx_dsl_operators.ml].

    RECOGNISED FORMS (closed).
    - Module lookup: follows nested [Types.Sig_module] items through [Types.Mty_signature] and
      [Types.Mty_functor (_, body)] along an explicit module path. Any other module-type form (an
      unresolved [Mty_ident] or [Mty_alias]) or missing path segment returns [Error].
    - Value entries: direct [Types.Sig_value] items of the located signature.
    - Parameter classification: unwinds [Types.Tlink], [Types.Tsubst] and [Types.Tpoly] on the outer
      [Types.Tarrow] spine; classifies [Tensor.t] by a path ending in [Tensor.t] or [*__Tensor.t],
      and [string] by a path ending in [string], [String.t] or [*__String.t]. Does not expand
      arbitrary type aliases outside those paths. *)

open Base

type param_kind = Tensor | String | Other

type value_info = {
  name : string;
  positional_params : param_kind list;
  has_optional_label : bool;
  has_optional_spec_source : bool;
}

let path_components path = String.split (Path.name path) ~on:'.'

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

let rec classify_type ty =
  match Types.get_desc ty with
  | Types.Tlink t | Types.Tsubst (t, _) | Types.Tpoly (t, _) -> classify_type t
  | Types.Tconstr (path, [], _) when is_tensor_path path -> Tensor
  | Types.Tconstr (path, [], _) when is_string_path path -> String
  | _ -> Other

let rec arrow_spine ty =
  match Types.get_desc ty with
  | Types.Tarrow (label, dom, cod, _) ->
      let rest = arrow_spine cod in
      (label, dom) :: rest
  | Types.Tlink t | Types.Tsubst (t, _) | Types.Tpoly (t, _) -> arrow_spine t
  | _ -> []

let value_info_of_val name val_type =
  let params = arrow_spine val_type in
  let positional_params =
    List.filter_map params ~f:(function
      | Asttypes.Nolabel, dom -> Some (classify_type dom)
      | (Asttypes.Labelled _ | Asttypes.Optional _), _ -> None)
  in
  let has_optional param_name =
    List.exists params ~f:(function
      | Asttypes.Optional l, _ -> String.equal l param_name
      | _ -> false)
  in
  {
    name;
    positional_params;
    has_optional_label = has_optional "label";
    has_optional_spec_source = has_optional "spec_source";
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

let is_all_tensor_op (v : value_info) =
  (not (List.is_empty v.positional_params))
  && List.for_all v.positional_params ~f:(function Tensor -> true | String | Other -> false)

let first_positional_is_string (v : value_info) =
  match v.positional_params with String :: _ -> true | _ -> false
