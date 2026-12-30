(** Every placement-provenance tag a library source mints, and a refusal of whatever cites one that
    does not exist (gh-ocannl-1015, gh-ocannl-1081): a retired [N:reason] left in prose reads
    exactly like a live one. {!Test_scan.Provenance_tag_scan}'s header states what a tag, a mint and
    a citation are, and what is not read. The golden lists the tags, so a new one can take a free
    number. *)

open Base
open Stdio
module Scan = Test_scan.Provenance_tag_scan
module Inventory = Test_scan.Source_inventory

(* The number collisions that predate the inventory (gh-ocannl-1081), pinned rather than renumbered:
   a renumbering would churn every golden and page citing the tags. *)
let pinned =
  [
    ( [ "178:fission-live-range-crossing"; "178:mma-fragment" ],
      "a fission promotion and a tensor-core fragment placement that were one integer before \
       gh-ocannl-609" );
  ]

(* Not read: text that describes the code as it stood on a date, and that a later change does not
   revise. *)
let records =
  [
    ("docs/design/", "design records, each describing the code as it stood when written");
    ("archive/", "proposals from before work moved to GitHub issues, frozen as written");
  ]

let () =
  match Array.to_list (Sys.get_argv ()) with
  | _ :: root :: generated ->
      let files = Inventory.files (Inventory.of_dune_sandbox ~workspace_root:root ~generated) in
      let under prefix (file : Inventory.file) = String.is_prefix file.path ~prefix in
      let tags, refused =
        List.filter files ~f:(fun file ->
            not (List.exists records ~f:(fun (prefix, _) -> under prefix file)))
        |> List.map ~f:(fun (file : Inventory.file) ->
            (file.path, In_channel.read_all file.on_disk))
        |> List.filter ~f:(fun (_, content) -> not (String.mem content '\000'))
        |> Scan.check
             ~rejections:(List.map Ir.Tnode.all_of_rejection ~f:Ir.Tnode.rejection_to_string)
             ~pinned:(List.map pinned ~f:fst)
      in
      List.iter refused ~f:Verdict.fail;
      List.iter records ~f:(fun (prefix, _) ->
          if not (List.exists files ~f:(under prefix)) then
            Verdict.fail (prefix ^ ": no file lives under this excluded prefix"));
      printf "Library tags:\n";
      List.iter tags ~f:(printf "  %s\n");
      printf "Numbers minted under more than one tag -- pinned; a new one is refused:\n";
      List.iter pinned ~f:(fun (tags, reason) ->
          printf "  %s -- %s\n" (String.concat ~sep:" " tags) reason);
      printf "Not read:\n";
      List.iter records ~f:(fun (prefix, reason) -> printf "  %s -- %s\n" prefix reason)
  | _ -> Stdlib.exit 2
