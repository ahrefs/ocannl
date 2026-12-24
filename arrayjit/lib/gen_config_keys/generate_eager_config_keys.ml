(* The census reads literal ~arg_name arguments of fully applied getters, unqualified or qualified
   by Config, in the parsed implementations of the utils library. Dune supplies one .ml per explicit
   module in its (modules ...) field except the generated output. Only a flat list in a single
   (library (name utils) ...) in this dune file is supported. No includes or ordered set
   expressions. The eager walk starts with value initializers and evaluation items. It enters
   ordinary module structures through module bindings, local modules, opens, includes and packs. The
   shared parser inlines a locally defined functor included exactly once at the top level. The walk
   stops at other module applications and at signatures, function, functor, lazy, object, attribute
   and extension bodies. A getter site outside the walk keeps its key out of the startup-only set
   even when the other read is in a different file. The generator requires at least one recognized
   eager read before that exclusion. The census operates on direct calls in these files, without
   following aliases or callbacks or expanding PPX. Typed getter names come from the literal arms of
   registered_getter_of_kind. The settings-field census separately covers restore_settings and
   requires a read for every field. Bootstrap keys are owned by profile_ineligible_keys. *)

open Base
open Ppxlib.Parsetree

let settings_fields structure =
  let declarations =
    List.concat_map structure ~f:(fun item ->
        match item.pstr_desc with
        | Pstr_type (_, declarations) ->
            List.filter declarations ~f:(fun decl -> String.equal decl.ptype_name.txt "settings")
        | _ -> [])
  in
  match declarations with
  | [ { ptype_kind = Ptype_record fields; _ } ] ->
      List.map fields ~f:(fun field -> field.pld_name.txt)
  | _ -> failwith "expected a single top-level Utils.settings record type"

let registered_getters structure =
  let registry =
    List.concat_map structure ~f:(fun item ->
        match item.pstr_desc with
        | Pstr_value (_, bindings) ->
            List.filter bindings ~f:(fun binding ->
                match Config_key_reader.pattern_name binding.pvb_pat with
                | Some "registered_getter_of_kind" -> true
                | _ -> false)
        | _ -> [])
  in
  match registry with
  | [ { pvb_expr = { pexp_desc = Pexp_function ([], _, Pfunction_cases (cases, _, _)); _ }; _ } ] ->
      List.map cases ~f:(fun case ->
          match Config_key_reader.string_literal case.pc_rhs with
          | Some getter -> getter
          | None -> failwith "expected a literal getter name in Utils.registered_getter_of_kind")
      |> Set.of_list (module String)
  | _ -> failwith "expected a single top-level Utils.registered_getter_of_kind function"

(* An offset only identifies an expression within its own compilation unit. *)
let partition_reads registered_getters (source, structure) =
  let eager_offsets = Hash_set.create (module Int) in
  let walk =
    object
      inherit Ppxlib.Ast_traverse.iter as super
      method! attribute _ = ()
      method! module_type _ = ()

      method! structure_item item =
        match item.pstr_desc with
        | Pstr_value _ | Pstr_eval _ | Pstr_module _ | Pstr_recmodule _ | Pstr_open _
        | Pstr_include _ ->
            super#structure_item item
        | _ -> ()

      method! module_expr expr =
        match expr.pmod_desc with
        | Pmod_structure _ | Pmod_constraint _ -> super#module_expr expr
        | _ -> ()

      method! expression expr =
        match expr.pexp_desc with
        | Pexp_function _ | Pexp_lazy _ | Pexp_object _ | Pexp_extension _ -> ()
        | _ ->
            Hash_set.add eager_offsets expr.pexp_loc.loc_start.pos_cnum;
            super#expression expr
    end
  in
  walk#structure structure;
  let reads =
    Config_key_reader.keyed_reads source
    |> List.filter ~f:(fun read ->
        match read.Config_key_reader.reader with
        | Some ([ getter ] | [ "Config"; getter ]) -> (
            match getter with
            | "get_global_arg" | "get_global_arg_with_source" | "get_global_flag" -> read.defaulted
            | _ -> (not read.defaulted) && Set.mem registered_getters getter)
        | _ -> false)
  in
  List.partition_tf reads ~f:(fun read -> Hash_set.mem eager_offsets read.at)

let startup_only_keys registered_getters sources =
  let eager, other = List.unzip (List.map sources ~f:(partition_reads registered_getters)) in
  let eager = List.concat eager and other = List.concat other in
  if List.is_empty eager then failwith "no recognized eager configuration read in Utils";
  let keys reads =
    List.map reads ~f:(fun read -> read.Config_key_reader.read_key) |> Set.of_list (module String)
  in
  Set.to_list (Set.diff (keys eager) (keys other))

(* Catch a module omitted from the rule even when it has no settings declaration and its eager reads
   would otherwise silently become statable. *)
let check_sources dune files =
  let content = Stdio.In_channel.read_all dune in
  if String.is_substring content ~substring:"#|" || String.is_substring content ~substring:"#;" then
    failwith "unsupported sexplib comment syntax in dune";
  let field name fields =
    List.find_map fields ~f:(function
      | Sexp.List (Sexp.Atom key :: args) when String.equal key name -> Some args
      | _ -> None)
  in
  let modules =
    Sexplib.Sexp.of_string_many content
    |> List.filter_map ~f:(function
      | Sexp.List (Sexp.Atom "library" :: fields)
        when Option.equal (List.equal Sexp.equal) (field "name" fields) (Some [ Sexp.Atom "utils" ])
        ->
          field "modules" fields
      | _ -> None)
  in
  let expected =
    match modules with
    | [ names ] ->
        List.filter_map names ~f:(function
          | Sexp.Atom "eager_config_keys" -> None
          | Sexp.Atom name -> Some (String.uncapitalize name ^ ".ml")
          | _ -> failwith "expected plain module names in utils")
    | _ -> failwith "expected one utils library with explicit modules"
  in
  let files =
    List.map files ~f:(fun file ->
        if not (String.equal (Stdlib.Filename.dirname file) (Stdlib.Filename.dirname dune)) then
          failwith ("expected a utils source beside dune: " ^ file);
        Stdlib.Filename.basename file)
  in
  let sorted = List.sort ~compare:String.compare in
  if not (List.equal String.equal (sorted expected) (sorted files)) then
    failwith
      (Printf.sprintf "eager_config_keys: expected [%s], received [%s]"
         (String.concat ~sep:", " expected)
         (String.concat ~sep:", " files))

let () =
  let files = List.drop (Array.to_list Stdlib.Sys.argv) 2 in
  check_sources Stdlib.Sys.argv.(1) files;
  let sources =
    List.map files ~f:(fun file ->
        let source = Stdio.In_channel.read_all file in
        (source, Config_key_reader.structure_of source))
  in
  let structure = List.concat_map sources ~f:snd in
  let initializers =
    List.concat_map sources ~f:(fun (source, _) ->
        Config_key_reader.settings_field_initializers source)
    |> Map.of_alist_multi (module String)
  in
  let keys =
    List.concat_map (settings_fields structure) ~f:(fun field ->
        match List.concat (Map.find_multi initializers field) with
        | [] -> failwith ("no eager key initializes Utils.settings." ^ field)
        | keys -> keys)
    @ startup_only_keys (registered_getters structure) sources
  in
  Stdio.printf "let keys = [\n";
  List.iter (List.dedup_and_sort keys ~compare:String.compare) ~f:(Stdio.printf "  %S;\n");
  Stdio.printf "]\n"
