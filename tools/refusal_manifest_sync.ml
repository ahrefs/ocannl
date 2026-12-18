(* tools/refusal-manifest-sync.sh's engine (gh-ocannl-1429): rewrites the stale rows, keys and
   labels of test/support/refusal_control_manifest.ml from the scanners' current diagnostics, and
   names the goldens to re-run. Run from the repository root; the wrapper does that, reformats the
   manifest and runs the goldens. Usage: refusal_manifest_sync.exe [--dry-run] [--base REV]
   [--accept-offer KEY=CLAIM ...] [SOURCE.ml ...], or refusal_manifest_sync.exe --offers LOG... to
   print the evidence entries the golden runs logged in LOG... offer (gh-ocannl-1571). Each
   --accept-offer writes one of them, as an offer line names it: the [raw_direct_evidence] entry for
   KEY naming CLAIM, its source's goldens then re-run like any other (gh-ocannl-1840). *)

open Base
open Stdio
module Sync = Test_scan.Refusal_manifest_sync
module Scan = Test_scan.Refusal_control_scan
module Stanza = Test_scan.Dune_stanza_scan
module Manifest = Test_scan.Refusal_control_manifest

let manifest_path = "test/support/refusal_control_manifest.ml"
let operations = "test/operations"

let git_run args =
  let channel = Unix.open_process_args_in "git" (Array.of_list ("git" :: args)) in
  let output = In_channel.input_all channel in
  match Unix.close_process_in channel with Unix.WEXITED 0 -> Ok output | status -> Error status

let git args = match git_run args with Ok output -> Some output | Error _ -> None

let describe_status = function
  | Unix.WEXITED n -> Printf.sprintf "exited %d" n
  | Unix.WSIGNALED n -> Printf.sprintf "killed by signal %d" n
  | Unix.WSTOPPED n -> Printf.sprintf "stopped by signal %d" n

let diagnostics_of source =
  let path = Stdlib.Filename.concat operations source in
  (* Read only when present: a row whose source is gone is the plan's UNRESOLVED item, not a
     crash. *)
  if Stdlib.Sys.file_exists path then Some (Scan.diagnostics (In_channel.read_all path)) else None

let refuse fmt =
  Printf.ksprintf (fun message -> Usage_refusal.refuse ("refusal-manifest-sync: " ^ message)) fmt

let fail_engine fmt =
  Printf.ksprintf
    (fun message ->
      eprintf "refusal-manifest-sync: %s\n%!" message;
      Stdlib.exit 2)
    fmt

(* The control claims reworded since [base] in the test sources the working tree changed, and the
   old ones nothing replaced one for one. Validate [base] as a tree first so both commits and tree
   revisions (e.g. [HEAD^{tree}], [git write-tree]) stay accepted while an unresolvable revision is
   a usage refusal (exit 64), and a git failure against a valid tree (a corrupt index, a signaled
   git child, or running outside a repository) stays an engine failure (exit 2). A source new since
   [base] has no old claims; one renamed since [base] (git's rename detection, [-M]) is read under
   its old path there; one deleted since [base] leaves every old claim unpaired; one that does not
   parse on either side contributes nothing (the scans report it). *)
let resolve_base base =
  match git_run [ "rev-parse"; "--verify"; "--quiet"; "--end-of-options"; base ^ "^{tree}" ] with
  | Ok oid -> String.strip oid
  | Error (Unix.WEXITED 1) -> refuse "--base %s does not resolve to a tree" base
  | Error status ->
      fail_engine "git rev-parse failed for --base %s (%s)" base (describe_status status)

let claim_changes ~base ~resolved =
  let changed =
    match
      git_run [ "diff"; "--name-status"; "-M"; resolved; "--"; "test/operations"; "test/support" ]
    with
    | Error status ->
        fail_engine "git diff against --base %s failed (%s)" base (describe_status status)
    | Ok listing ->
        String.split_lines listing
        |> List.filter_map ~f:(fun line ->
            (* [<status>\t<path>], or [R<score>\t<old path>\t<new path>] for a rename. *)
            match String.split line ~on:'\t' with
            | [ status; path ] -> Some (String.is_prefix status ~prefix:"A", path, path)
            | [ _; old_path; path ] -> Some (false, old_path, path)
            | _ -> None)
        (* An .ml on either side: a source renamed out of .ml is, for its claims, a deletion. *)
        |> List.filter ~f:(fun (_, old_path, path) ->
            String.is_suffix old_path ~suffix:".ml" || String.is_suffix path ~suffix:".ml")
  in
  let ml_source path =
    if String.is_suffix path ~suffix:".ml" && Stdlib.Sys.file_exists path then
      In_channel.read_all path
    else ""
  in
  let renamed, unpaired =
    List.map changed ~f:(fun (added, old_path, path) ->
        match
          (* A source added since [base], or renamed into .ml, had no claims there. *)
          if (not added) && String.is_suffix old_path ~suffix:".ml" then
            git [ "show"; resolved ^ ":" ^ old_path ]
          else Some ""
        with
        | None -> ([], [])
        | Some before -> (
            (* A source deleted since [base] claims nothing now: every old claim is unpaired. *)
            let after = ml_source path in
            try Sync.claim_renames ~before ~after with _ -> ([], [])))
    |> List.unzip
  in
  (List.concat renamed, List.concat unpaired)

(* Each catalogued source's goldens: the refusal_control_scan_cases stanza's argument pairs. *)
let operations_stanzas () =
  Stanza.stanzas (In_channel.read_all (Stdlib.Filename.concat operations "dune"))

let catalogue stanzas =
  let audit =
    List.find stanzas ~f:(fun stanza ->
        List.mem (Stanza.names_of stanza) "refusal_control_scan_cases" ~equal:String.equal)
  in
  let arguments =
    Option.bind audit ~f:(fun stanza -> Stanza.field stanza "action")
    |> Option.value ~default:[] |> List.concat_map ~f:Stanza.atoms
    |> List.drop_while ~f:(Fn.non (String.equal "%{test}"))
    |> Fn.flip List.drop 1
  in
  let rec pairs = function
    | source :: goldens :: rest -> (source, String.split goldens ~on:',') :: pairs rest
    | _ -> []
  in
  pairs arguments

(* The entries the direct failures the audit would refuse need, with the claims the runs logged in
   [logs] offer for them ({!Sync.needing_entries}, {!Sync.render_offers}): read after the runs and
   their promotions, from the goldens as they now stand. *)
let offers logs =
  let offered =
    List.concat_map logs ~f:(fun log ->
        if not (Stdlib.Sys.file_exists log) then refuse "no run log %s" log;
        In_channel.read_lines log |> List.filter_map ~f:Manifest.parse_offer)
  in
  let catalogue = catalogue (operations_stanzas ()) in
  let goldens_of source =
    Option.value (List.Assoc.find catalogue source ~equal:String.equal) ~default:[]
    |> List.filter_map ~f:(fun golden ->
        let path = Stdlib.Filename.concat operations golden in
        Option.some_if (Stdlib.Sys.file_exists path) (In_channel.read_all path))
  in
  let needing =
    Sync.needing_entries ~text:(In_channel.read_all manifest_path) ~diagnostics_of ~goldens_of
  in
  print_string (Sync.render_offers ~manifest_path ~needing offered)

let () =
  (match List.tl_exn (Array.to_list (Sys.get_argv ())) with
  | "--offers" :: logs ->
      offers logs;
      Stdlib.exit 0
  | _ -> ());
  let dry_run = ref false and base = ref "HEAD" and named = ref [] and accepted = ref [] in
  let rec parse = function
    | "--dry-run" :: rest ->
        dry_run := true;
        parse rest
    | "--base" :: rev :: rest ->
        base := rev;
        parse rest
    | "--accept-offer" :: offer :: rest -> (
        (* A key is [<source>:<md5>], so its first [=] ends it; a claim may hold more. *)
        match String.lsplit2 offer ~on:'=' with
        | Some (key, claim) ->
            accepted := (key, claim) :: !accepted;
            parse rest
        | None -> refuse "--accept-offer %s is no KEY=CLAIM" offer)
    | [ "--accept-offer" ] -> refuse "--accept-offer needs KEY=CLAIM, as an offer line names them"
    | source :: rest when not (String.is_prefix source ~prefix:"-") ->
        named := Stdlib.Filename.basename source :: !named;
        parse rest
    | [] -> ()
    | argument :: _ -> refuse "unknown argument %s" argument
  in
  parse (List.tl_exn (Array.to_list (Sys.get_argv ())));
  (* Every argument is checked before anything is written: a refusal leaves the tree as it was. *)
  let stanzas = operations_stanzas () in
  let catalogue = catalogue stanzas in
  List.iter !named ~f:(fun source ->
      if not (List.Assoc.mem catalogue source ~equal:String.equal) then
        refuse "%s is no source the refusal_control_scan_cases stanza catalogues" source);
  let resolved_base = resolve_base !base in
  let renamed_claims, unpaired_claims = claim_changes ~base:!base ~resolved:resolved_base in
  let accepted = List.rev !accepted in
  (* The accepted entries go in first, and the plan reads the text they are in: its edits are spans
     of that text, and its sources then include theirs. *)
  let text =
    let text = In_channel.read_all manifest_path in
    if List.is_empty accepted then text
    else
      match Sync.accept_offers ~text ~diagnostics_of accepted with
      | Ok edit -> Sync.apply text [ edit ]
      | Error refusals -> refuse "--accept-offer: %s" (String.concat ~sep:"; " refusals)
  in
  let plan = Sync.plan ~text ~diagnostics_of ~renamed_claims ~unpaired_claims () in
  List.iter accepted ~f:(fun (key, claim) ->
      printf "accepted into raw_direct_evidence: %s answered by: %s\n" key claim);
  List.iter plan.changes ~f:(function
    | Sync.Row { source; added; removed } ->
        printf "row %s: %d marker(s) added, %d removed\n" source (List.length added)
          (List.length removed);
        List.iter removed ~f:(printf "  - %s\n");
        List.iter added ~f:(printf "  + %s\n")
    | Sync.Rekeyed { table; old_key; new_key } ->
        printf "re-keyed in %s: %s -> %s\n" table old_key new_key
    | Sync.Relabeled { key; old_label; new_label } ->
        printf "relabeled %s:\n  - %s\n  + %s\n" key old_label new_label);
  List.iter plan.unresolved ~f:(printf "UNRESOLVED: %s\n");
  (* Anything unresolved writes nothing at all: a partial sync would leave the settled part's
     sources looking unchanged to the next run, whose goldens it would then never re-run. *)
  let write = (not !dry_run) && List.is_empty plan.unresolved in
  if write && not (List.is_empty plan.edits && List.is_empty accepted) then
    Out_channel.write_all manifest_path ~data:(Sync.apply text plan.edits);
  (* The scanner sources whose manifest entries differ from [base]'s: a hand edit settling an
     UNRESOLVED item is one, and the next run must still re-run its goldens and the audit. *)
  let since_base =
    match git [ "show"; resolved_base ^ ":" ^ manifest_path ] with
    | None -> []
    | Some base_text -> (
        match Sync.read_tables base_text with
        | exception _ -> []
        | base_tables ->
            let now = Sync.read_tables text in
            let source_of key = Option.value_map (String.lsplit2 key ~on:':') ~default:key ~f:fst in
            let entries tables =
              List.map (tables.Sync.direct_evidence @ tables.Sync.catalogue_only) ~f:(fun e ->
                  (e.Sync.key.value, e.Sync.value.value))
            in
            let rows tables = List.map tables.Sync.rows ~f:(fun r -> (r.Sync.source, r.markers)) in
            let differ xs ys =
              let absent from = List.filter ~f:(fun x -> not (List.mem from x ~equal:Poly.equal)) in
              absent ys xs @ absent xs ys
            in
            List.map (differ (rows now) (rows base_tables)) ~f:fst
            @ List.map
                (differ (entries now) (entries base_tables))
                ~f:(fun (key, _) -> source_of key))
  in
  let sources =
    List.dedup_and_sort
      (Sync.touched_sources plan @ !named @ since_base
      @ List.map accepted ~f:(fun (key, _) -> fst (String.rsplit2_exn key ~on:':')))
      ~compare:String.compare
    |> List.filter ~f:(fun source -> List.Assoc.mem catalogue source ~equal:String.equal)
  in
  (* Each source's catalogued goldens plus any sibling goldens fed by the same producer stanza, so
     reworded claim rows in sibling goldens (such as test_config_consistency_drifted.expected) are
     rewritten alongside the primary golden. *)
  let expanded_catalogue =
    List.map catalogue ~f:(fun (source, goldens) ->
        (source, Sync.producer_sibling_goldens ~stanzas goldens))
  in
  (* The goldens the rewording's text reaches, rewritten in place unless this is a dry run. *)
  let rewritten =
    Stdlib.Sys.readdir operations |> Array.to_list |> List.sort ~compare:String.compare
    |> List.filter ~f:(fun file ->
        String.is_suffix file ~suffix:".expected"
        &&
        let path = Stdlib.Filename.concat operations file in
        let golden = In_channel.read_all path in
        let sources =
          List.filter_map expanded_catalogue ~f:(fun (source, goldens) ->
              Option.some_if (List.mem goldens file ~equal:String.equal) source)
        in
        let updated = Sync.rewrite_golden ~sources plan golden in
        (not (String.equal golden updated))
        &&
        (if write then Out_channel.write_all path ~data:updated;
         printf "golden %s: %s its replaced markers and reworded claim rows\n" file
           (if write then "rewrote" else "would rewrite");
         true))
  in
  let goldens =
    List.concat_map sources ~f:(fun source ->
        Option.value (List.Assoc.find catalogue source ~equal:String.equal) ~default:[])
    @ rewritten
    @
    if List.is_empty sources && List.is_empty rewritten then []
    else [ "refusal_control_scan_cases.expected" ]
  in
  List.iter (Sync.rerun_targets ~stanzas goldens) ~f:(fun (alias, golden) ->
      match String.chop_suffix golden ~suffix:".expected" with
      | Some stem when String.equal alias ("runtest-" ^ stem) ->
          printf "rerun: @%s/%s\n" operations alias
      | _ -> printf "rerun: @%s/%s %s/%s\n" operations alias operations golden);
  if List.is_empty plan.changes && List.is_empty sources then printf "nothing to sync\n";
  if not (List.is_empty plan.unresolved) then Stdlib.exit 1
