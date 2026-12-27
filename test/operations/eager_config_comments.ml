(* gh-ocannl-3061: affected can ignore a comment on a generator input only while the generator
   itself does. Read the argument order from the single top-level eager-key rule, accepting only the
   dune manifest followed by direct sibling .ml dependencies. Other shapes need review.
   Test_utils.with_tree writes only new files under a fresh directory. *)

open Base
open Stdio
open Verdict.Claims
module Dune = Test_scan.Dune_stanza_scan

let source_name = function
  | Sexp.Atom arg -> (
      match
        String.chop_prefix arg ~prefix:"%{dep:" |> Option.bind ~f:(String.chop_suffix ~suffix:"}")
      with
      | Some name
        when String.is_suffix name ~suffix:".ml"
             && String.equal name (Stdlib.Filename.basename name) ->
          name
      | _ -> failwith ("unexpected eager-key input " ^ arg))
  | _ -> failwith "expected a direct eager-key input"

let sources dune =
  Dune.stanzas (In_channel.read_all dune)
  |> List.filter_map ~f:(fun stanza ->
      match (Dune.head stanza, Dune.field stanza "target") with
      | Some "rule", Some [ Atom "eager_config_keys.ml" ] -> Dune.field stanza "action"
      | _ -> None)
  |> function
  | [
      [
        List
          [
            Atom "with-stdout-to";
            Atom "%{target}";
            List
              (Atom "run"
              :: Atom "%{exe:gen_config_keys/generate_eager_config_keys.exe}"
              :: Atom "%{dep:dune}"
              :: (_ :: _ as args));
          ];
      ];
    ] ->
      List.map args ~f:(fun arg ->
          let name = source_name arg in
          (name, In_channel.read_all (Stdlib.Filename.concat (Stdlib.Filename.dirname dune) name)))
  | _ -> failwith "expected one direct eager-key generator rule with source arguments"

let add_module text library =
  let added = ref false in
  let edit = function
    | Sexp.List (Atom "modules" :: names) ->
        added := true;
        Sexp.List (Atom "modules" :: Atom "extra_probe" :: names)
    | field -> field
  in
  let edited =
    Dune.stanzas text
    |> List.map ~f:(fun stanza ->
        match (stanza, Dune.field stanza "name") with
        | List (Atom "library" :: fields), Some [ Atom name ] when String.equal name library ->
            Sexp.List (Atom "library" :: List.map fields ~f:edit)
        | _ -> stanza)
    |> List.map ~f:Sexp.to_string_hum |> String.concat ~sep:"\n"
  in
  if not !added then failwith ("no module list for " ^ library);
  edited

let () =
  Test_utils.set_binary_stdout ();
  let exe = Stdlib.Sys.argv.(1) in
  let dune = Stdlib.Sys.argv.(2) in
  let inputs = sources dune in
  let original = In_channel.read_all Stdlib.Sys.argv.(3) in
  let key name = "comment_probe_" ^ Stdlib.Filename.remove_extension name in
  let manifest = In_channel.read_all dune in
  let run manifest ~commented ~omit =
    let files =
      List.map inputs ~f:(fun (name, text) ->
          let qualifier = if String.equal name "artifacts.ml" then "Config." else "" in
          let read =
            Printf.sprintf "let _ = %sget_global_flag ~arg_name:%S ~default:true" qualifier
              (key name)
          in
          let prefix = if commented then "(** " ^ read ^ " *)" else read in
          (name, prefix ^ "\n" ^ text))
    in
    Test_utils.with_tree (("dune", manifest) :: files) (fun cwd ->
        let names = List.map files ~f:fst in
        Fresh_process.run ~exe ~cwd ("dune" :: (if omit then List.tl_exn names else names)))
  in
  let generate manifest ~commented =
    match run manifest ~commented ~omit:false with
    | Unix.WEXITED 0, output, _ -> output
    | status, _, err -> failwith (Fresh_process.describe_status status ^ ": " ^ err)
  in
  p "a doc comment leaves the generated eager keys byte-identical"
    (String.equal original (generate manifest ~commented:true));
  p "adding an ir module leaves the generated eager keys byte-identical"
    (String.equal original (generate (add_module manifest "ir") ~commented:true));
  let probes = List.map inputs ~f:(fun (name, _) -> Printf.sprintf "  %S;" (key name)) in
  let sorted = List.sort ~compare:String.compare in
  p "live reads add exactly one distinct key per generator input"
    (List.equal String.equal
       (sorted (String.split_lines (generate manifest ~commented:false)))
       (sorted (probes @ String.split_lines original)));
  let refused manifest ~omit =
    match run manifest ~commented:false ~omit with
    | Unix.WEXITED n, _, err when n <> 0 ->
        String.is_substring err ~substring:"eager_config_keys: expected"
    | _ -> false
  in
  p "omitting a source argument is refused by the module census" (refused manifest ~omit:true);
  p "adding a utils module without its source is refused by the module census"
    (refused (add_module manifest "utils") ~omit:false)
