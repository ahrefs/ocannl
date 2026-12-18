open Base

type t = {
  explicit : string Map.M(String).t;
  lib_dirs : string list Map.M(String).t;
  cache : (string, (Types.signature, string) Result.t) Hashtbl.t;
}

type unresolved = { role : string; entry : string list; canonical : string list; reason : string }

let unit_name_of_cmi path =
  String.capitalize (Stdlib.Filename.remove_extension (Stdlib.Filename.basename path))

let library_of_unit unit_name =
  match String.substr_index unit_name ~pattern:"__" with
  | Some idx -> String.prefix unit_name idx
  | None -> unit_name

let library_of_cmi path = library_of_unit (unit_name_of_cmi path)

let load cmi_paths =
  let explicit =
    List.map cmi_paths ~f:(fun path -> (unit_name_of_cmi path, path))
    |> Map.of_alist_reduce (module String) ~f:(fun first _ -> first)
  in
  let lib_dirs =
    List.fold cmi_paths
      ~init:(Map.empty (module String))
      ~f:(fun acc path ->
        let lib = library_of_cmi path in
        let dir = Stdlib.Filename.dirname path in
        Map.update acc lib ~f:(function
          | None -> [ dir ]
          | Some dirs -> if List.mem dirs dir ~equal:String.equal then dirs else dirs @ [ dir ]))
  in
  { explicit; lib_dirs; cache = Hashtbl.create (module String) }

let find_unit_cmi t unit_name =
  match Map.find t.explicit unit_name with
  | Some path -> Some path
  | None ->
      let lib = library_of_unit unit_name in
      let filename = String.uncapitalize unit_name ^ ".cmi" in
      Option.bind (Map.find t.lib_dirs lib) ~f:(fun dirs ->
          List.find_map dirs ~f:(fun dir ->
              let public_path = Stdlib.Filename.concat dir filename in
              if Stdlib.Sys.file_exists public_path then Some public_path
              else
                let private_path =
                  Stdlib.Filename.concat (Stdlib.Filename.concat dir ".private") filename
                in
                Option.some_if (Stdlib.Sys.file_exists private_path) private_path))

let load_unit t unit_name =
  Hashtbl.find_or_add t.cache unit_name ~default:(fun () ->
      match find_unit_cmi t unit_name with
      | None -> Error (Printf.sprintf "compiled interface %s.cmi is not loaded" unit_name)
      | Some path -> (
          try Ok (Cmi_format.read_cmi path).Cmi_format.cmi_sign with
          | Cmi_format.Error err ->
              let msg = Stdlib.Format.asprintf "%a" Cmi_format.report_error err in
              Error (Printf.sprintf "unreadable compiled interface %s: %s" path msg)
          | Sys_error msg -> Error (Printf.sprintf "cannot read %s: %s" path msg)))

type scope_frame = Sig_frame of Types.signature | Param_frame of Ident.t * Types.module_type

let rec split_path = function
  | Path.Pident id -> Ok (id, [])
  | Path.Pdot (parent, name) ->
      Result.map (split_path parent) ~f:(fun (root, segs) -> (root, segs @ [ name ]))
  | (Path.Papply _ | Path.Pextra_ty _) as path ->
      Error (Printf.sprintf "unsupported path form %s" (Path.name path))

let visit_key ~kind root_id segs =
  let head = if Ident.persistent root_id then Ident.name root_id else Ident.unique_name root_id in
  kind ^ ":" ^ String.concat ~sep:"." (head :: segs)

let find_exported_module_in_sig items name =
  List.find_map items ~f:(function
    | Types.Sig_module (id, _, md, _, Types.Exported) when String.equal (Ident.name id) name ->
        Some md
    | _ -> None)

let find_exported_modtype_in_sig items name =
  List.find_map items ~f:(function
    | Types.Sig_modtype (id, mtd, Types.Exported) when String.equal (Ident.name id) name -> Some mtd
    | _ -> None)

let has_exported_value_in_sig items name =
  List.exists items ~f:(function
    | Types.Sig_value (id, _, Types.Exported) when String.equal (Ident.name id) name -> true
    | _ -> false)

let rec find_local_module_in_scope scope target_id =
  match scope with
  | [] -> None
  | Param_frame (id, mty) :: rest ->
      if Ident.same id target_id then Some (mty, rest)
      else find_local_module_in_scope rest target_id
  | (Sig_frame items as frame) :: rest -> (
      match
        List.find_map items ~f:(function
          | Types.Sig_module (id, _, md, _, _) when Ident.same id target_id -> Some md.Types.md_type
          | _ -> None)
      with
      | Some mty -> Some (mty, frame :: rest)
      | None -> find_local_module_in_scope rest target_id)

let rec find_local_modtype_in_scope scope target_id =
  match scope with
  | [] -> None
  | Param_frame _ :: rest -> find_local_modtype_in_scope rest target_id
  | (Sig_frame items as frame) :: rest -> (
      match
        List.find_map items ~f:(function
          | Types.Sig_modtype (id, mtd, _) when Ident.same id target_id -> Some mtd.Types.mtd_type
          | _ -> None)
      with
      | Some mty_opt -> Some (mty_opt, frame :: rest)
      | None -> find_local_modtype_in_scope rest target_id)

let rec resolve_root_module t ~visiting ~scope root_id =
  if Ident.persistent root_id then
    Result.map (load_unit t (Ident.name root_id)) ~f:(fun items -> (items, [ Sig_frame items ]))
  else
    match find_local_module_in_scope scope root_id with
    | None -> Error (Printf.sprintf "unresolved local module %s" (Ident.name root_id))
    | Some (mty, mod_scope) -> resolve_mty_to_sig t ~visiting ~scope:mod_scope mty

and step_modules t ~visiting ~sig_ ~scope = function
  | [] -> Ok (sig_, scope)
  | seg :: rest -> (
      match find_exported_module_in_sig sig_ seg with
      | None -> Error (Printf.sprintf "no exported module %S" seg)
      | Some md ->
          Result.bind (resolve_mty_to_sig t ~visiting ~scope md.Types.md_type)
            ~f:(fun (next_sig, next_scope) ->
              step_modules t ~visiting ~sig_:next_sig ~scope:next_scope rest))

and resolve_mty_to_sig t ~visiting ~scope = function
  | Types.Mty_signature items -> Ok (items, Sig_frame items :: scope)
  | Types.Mty_functor (param, body) ->
      let next_scope =
        match param with
        | Types.Named (Some id, param_mty) -> Param_frame (id, param_mty) :: scope
        | Types.Named (None, _) | Types.Unit -> scope
      in
      resolve_mty_to_sig t ~visiting ~scope:next_scope body
  | Types.Mty_alias path ->
      Result.bind (split_path path) ~f:(fun (root_id, segs) ->
          let key = visit_key ~kind:"alias" root_id segs in
          if Set.mem visiting key then
            Error (Printf.sprintf "cyclic module alias %s" (Path.name path))
          else
            let visiting = Set.add visiting key in
            Result.bind (resolve_root_module t ~visiting ~scope root_id)
              ~f:(fun (root_sig, root_scope) ->
                step_modules t ~visiting ~sig_:root_sig ~scope:root_scope segs))
  | Types.Mty_ident path ->
      Result.bind (split_path path) ~f:(fun (root_id, segs) ->
          let key = visit_key ~kind:"modtype" root_id segs in
          if Set.mem visiting key then
            Error (Printf.sprintf "cyclic module type %s" (Path.name path))
          else
            let visiting = Set.add visiting key in
            match segs with
            | [] -> (
                if Ident.persistent root_id then
                  Error (Printf.sprintf "unexpected top-level module type %s" (Path.name path))
                else
                  match find_local_modtype_in_scope scope root_id with
                  | None ->
                      Error (Printf.sprintf "unresolved local module type %s" (Path.name path))
                  | Some (None, _) ->
                      Error (Printf.sprintf "abstract module type %s" (Path.name path))
                  | Some (Some target_mty, mtd_scope) ->
                      resolve_mty_to_sig t ~visiting ~scope:mtd_scope target_mty)
            | _ ->
                let mod_segs = List.drop_last_exn segs in
                let last_modtype = List.last_exn segs in
                Result.bind (resolve_root_module t ~visiting ~scope root_id)
                  ~f:(fun (root_sig, root_scope) ->
                    Result.bind (step_modules t ~visiting ~sig_:root_sig ~scope:root_scope mod_segs)
                      ~f:(fun (parent_sig, parent_scope) ->
                        match find_exported_modtype_in_sig parent_sig last_modtype with
                        | None ->
                            Error
                              (Printf.sprintf "no exported module type %S in %s" last_modtype
                                 (Path.name path))
                        | Some { Types.mtd_type = None; _ } ->
                            Error (Printf.sprintf "abstract module type %s" (Path.name path))
                        | Some { Types.mtd_type = Some target_mty; _ } ->
                            resolve_mty_to_sig t ~visiting ~scope:parent_scope target_mty)))

let check_public_root root =
  if String.is_substring root ~substring:"__" then
    Error (Printf.sprintf "root module %S is a Dune-internal mangled unit name" root)
  else Ok ()

let resolve_value t = function
  | [] | [ _ ] -> Error "expected a module-qualified value path (at least two segments)"
  | root :: rest ->
      Result.bind (check_public_root root) ~f:(fun () ->
          let mod_segs = List.drop_last_exn rest in
          let val_name = List.last_exn rest in
          Result.bind (load_unit t root) ~f:(fun root_sig ->
              Result.bind
                (step_modules t
                   ~visiting:(Set.empty (module String))
                   ~sig_:root_sig ~scope:[ Sig_frame root_sig ] mod_segs)
                ~f:(fun (final_sig, _) ->
                  if has_exported_value_in_sig final_sig val_name then Ok ()
                  else
                    Error
                      (Printf.sprintf "no exported value %S in %s" val_name
                         (String.concat ~sep:"." (root :: mod_segs))))))

let resolve_module t = function
  | [] | [ _ ] -> Error "expected a module-qualified module path (at least two segments)"
  | root :: mod_segs ->
      Result.bind (check_public_root root) ~f:(fun () ->
          Result.bind (load_unit t root) ~f:(fun root_sig ->
              Result.map
                (step_modules t
                   ~visiting:(Set.empty (module String))
                   ~sig_:root_sig ~scope:[ Sig_frame root_sig ] mod_segs)
                ~f:(fun _ -> ())))

let expand_root ~root_aliases = function
  | [] -> []
  | head :: tail -> (
      match List.Assoc.find root_aliases head ~equal:String.equal with
      | Some prefix -> prefix @ tail
      | None -> head :: tail)

let check_values t ~root_aliases ~role entries =
  List.filter_map entries ~f:(fun entry ->
      let canonical = expand_root ~root_aliases entry in
      match resolve_value t canonical with
      | Ok () -> None
      | Error reason -> Some { role; entry; canonical; reason })

let check_modules t ~root_aliases ~optional_roots ~role exports =
  List.concat_map exports ~f:(fun (parent, subs) ->
      if List.mem optional_roots parent ~equal:String.equal then []
      else if List.is_empty subs then
        let entry = [ parent ] in
        let canonical = expand_root ~root_aliases entry in
        [ { role; entry; canonical; reason = "empty exported submodule list" } ]
      else
        List.filter_map subs ~f:(fun sub ->
            let entry = [ parent; sub ] in
            let canonical = expand_root ~root_aliases entry in
            match resolve_module t canonical with
            | Ok () -> None
            | Error reason -> Some { role; entry; canonical; reason }))
