(* gh-ocannl-1579, narrowed by gh-ocannl-2846: every value arrayjit/lib/tnode.mli exports that
   creates a tensor node carries the frontend_unrecorded alert, which the frontend library compiles
   as an error, so the frontend creates nodes only through Tensor's recording constructor and a
   rewind discards them all (gh-ocannl-1505). The reader and what it deliberately does not read are
   in test/support/open_node_scan.ml's header. The creators are derived from arrayjit/lib/tnode.ml,
   never listed here.

   Live: [open_node_scan.exe <root> <generated>...] reads a dune sandbox holding arrayjit/lib's
   source tree, of which it selects tnode.ml and tnode.mli. Control: [open_node_scan.exe --fixture
   <root>] reads the same layout under a fixture tree, each file with a [.fixture] suffix so that no
   other scan or build reads it as a source, and ends as a negative control: its golden is the
   findings, and it must exit 1. Refusal control: [open_node_scan.exe --refusal-control] routes each
   of this file's own refusals through a synthetic input and claims exactly that refusal fired
   (gh-ocannl-800). *)
open Base
open Stdio
open Verdict.Claims
module Scan = Test_scan.Open_node_scan
module Inventory = Test_scan.Source_inventory

let tnode_path = "arrayjit/lib/tnode.ml"
let tnode_mli_path = "arrayjit/lib/tnode.mli"

(* One reading, its failures told apart (gh-ocannl-1292): a source that does not parse is the
   source's to fix, and any other exception is the reader's own defect. [read] is a thunk so the
   refusal control can plant the defect. *)
let reading_or_refusal ~fail ~what read =
  Test_scan.Scan_attempt.or_none read
    ~on_unparsed:(fun why ->
      fail
        (Printf.sprintf "%s does not parse as OCaml (%s), so its creators went unchecked" what why))
    ~on_raised:(fun exn ->
      fail
        (Printf.sprintf
           "the open-node reader raised %s on %s, which parses -- a defect in the scanner rather \
            than in the source"
           exn what))

(* [sources] maps each relative path to its content: tnode.ml derives the creators, tnode.mli
   declares the exported ones. *)
let run ~fail sources =
  let source path =
    let found = List.Assoc.find sources path ~equal:String.equal in
    if Option.is_none found then
      fail (Printf.sprintf "%s is not among the sources read, so the creators went unchecked" path);
    found
  in
  match (source tnode_path, source tnode_mli_path) with
  | Some tnode, Some tnode_mli -> (
      match
        reading_or_refusal ~fail ~what:tnode_path (fun () ->
            Scan.derive_creators ~file:tnode_path tnode)
      with
      | None -> None
      | Some creators -> (
          List.iter creators.derivation_findings ~f:fail;
          match
            reading_or_refusal ~fail ~what:tnode_mli_path (fun () ->
                Scan.check_exports ~file:tnode_mli_path ~creators tnode_mli)
          with
          | None -> None
          | Some exports ->
              List.iter exports.findings ~f:fail;
              Some (creators, exports)))
  | _ -> None

let read_fixture root =
  let rec walk relative =
    let full = Stdlib.Filename.concat root relative in
    if Stdlib.Sys.is_directory full then
      Stdlib.Sys.readdir full |> Array.to_list |> List.sort ~compare:String.compare
      |> List.concat_map ~f:(fun entry ->
          walk (if String.is_empty relative then entry else relative ^ "/" ^ entry))
    else
      match String.chop_suffix relative ~suffix:".fixture" with
      | Some path -> [ (path, In_channel.read_all full) ]
      | None -> []
  in
  walk ""

(* Each refusal of this file, reached through a synthetic input: the observation is recorded only
   when exactly the one message the format names fired. *)
let refusal_control () =
  let source = "test/operations/open_node_scan.ml" in
  let routed_case label ~format ~fragment run =
    let messages = ref [] in
    run (fun message -> messages := message :: !messages);
    let routed =
      match !messages with [ m ] -> String.is_substring m ~substring:fragment | _ -> false
    in
    if routed then Test_scan.Refusal_control_manifest.observe_failure ~source ~format;
    p label routed
  in
  let tnode = "let fresh_uid () = 0\nlet create () = fresh_uid ()\n" in
  let tnode_mli = "val create : unit -> int [@@alert frontend_unrecorded \"x\"]\n" in
  routed_case "an invalid OCaml source reaches the parse refusal"
    ~format:"%s does not parse as OCaml (%s), so its creators went unchecked"
    ~fragment:"arrayjit/lib/tnode.mli does not parse as OCaml" (fun fail ->
      ignore (run ~fail [ (tnode_path, tnode); (tnode_mli_path, "val =") ] : _ option));
  routed_case
    "a reader exception on a source that parses reaches the scanner-defect refusal, not the parse \
     one"
    ~format:
      "the open-node reader raised %s on %s, which parses -- a defect in the scanner rather than \
       in the source" ~fragment:"raised Invalid_argument(\"planted\") on good.ml, which parses"
    (fun fail ->
      ignore
        (reading_or_refusal ~fail ~what:"good.ml" (fun () -> invalid_arg "planted") : unit option));
  routed_case "a run without tnode.ml reaches the missing-source refusal"
    ~format:"%s is not among the sources read, so the creators went unchecked"
    ~fragment:"arrayjit/lib/tnode.ml is not among the sources read" (fun fail ->
      ignore (run ~fail [ (tnode_mli_path, tnode_mli) ] : _ option));
  Test_scan.Refusal_control_manifest.print source

let () =
  match Array.to_list Stdlib.Sys.argv with
  | [ _; "--refusal-control" ] -> refusal_control ()
  | [ _; "--fixture"; root ] ->
      ignore (run ~fail:Verdict.fail (read_fixture root) : _ option);
      Verdict.exit_negative_control ()
  | _ :: root :: generated ->
      let inventory = Inventory.of_dune_sandbox ~workspace_root:root ~generated in
      let sources =
        Inventory.select inventory ~f:(fun path ->
            String.equal path tnode_path || String.equal path tnode_mli_path)
        |> List.map ~f:(fun (file : Inventory.file) ->
            (file.path, In_channel.read_all file.on_disk))
      in
      (match run ~fail:Verdict.fail sources with
      | None -> ()
      | Some (creators, exports) ->
          List.iter exports.exported ~f:(fun { Scan.creator; alerted } ->
              printf "creator: Tnode.%s, exported, %s\n" creator
                (if alerted then "alerted" else "NOT alerted"));
          List.iter exports.internal ~f:(fun creator ->
              printf "creator: Tnode.%s, internal to tnode.ml\n" creator);
          (* Canaries: a scan gone blind and an intact tree print the same nothing. The creator the
             frontend calls must be derived, and its alert read from the interface. *)
          p_exists "the scan derives Tnode.create as a creator" creators.names ~f:(fun name ->
              String.equal name "create");
          p_exists "the scan reads Tnode.create's alert in tnode.mli" exports.exported
            ~f:(fun { Scan.creator; alerted } -> String.equal creator "create" && alerted));
      Test_scan.Refusal_control_manifest.print "open_node_scan.ml"
  | _ -> Stdlib.exit 2
