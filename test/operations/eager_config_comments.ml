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

let () =
  Test_utils.set_binary_stdout ();
  let exe = Stdlib.Sys.argv.(1) in
  let dune = Stdlib.Sys.argv.(2) in
  let inputs = sources dune in
  let original = In_channel.read_all Stdlib.Sys.argv.(3) in
  let generate prefix =
    let files = List.map inputs ~f:(fun (name, text) -> (name, prefix ^ "\n" ^ text)) in
    let files = ("dune", In_channel.read_all dune) :: files in
    Test_utils.with_tree files (fun cwd ->
        match Fresh_process.run ~exe ~cwd (List.map files ~f:fst) with
        | Unix.WEXITED 0, output, _ -> output
        | status, _, err -> failwith (Fresh_process.describe_status status ^ ": " ^ err))
  in
  let read = {|let _ = get_global_flag ~arg_name:"comment_probe" ~default:true|} in
  let commented = generate ("(** " ^ read ^ " *)") in
  let live = generate read in
  p "a doc comment leaves the generated eager keys byte-identical" (String.equal original commented);
  p "the same read as code adds the probe key"
    ((not (String.is_substring original ~substring:"comment_probe"))
    && String.is_substring live ~substring:"comment_probe")
