open Base
open Stdio
module Surface = Test_scan.Api_drift

let git_raw args =
  let channel = Unix.open_process_args_in "git" (Array.of_list ("git" :: args)) in
  let output = In_channel.input_all channel in
  match Unix.close_process_in channel with
  | Unix.WEXITED 0 -> output
  | _ -> failwith ("git failed: " ^ String.concat ~sep:" " args)

let git args = String.strip (git_raw args)
let lines text = if String.is_empty text then [] else String.split_lines text
let paths rev = git [ "ls-tree"; "-r"; "--name-only"; rev ] |> lines
let resolve rev = git [ "rev-parse"; "--verify"; "--end-of-options"; rev ^ "^{commit}" ]

(* A refusal that names its file and commit already. *)
exception Refused of string

let refuse format = Printf.ksprintf (fun message -> raise (Refused message)) format

(* [f ()], which reads [source] at [rev], its failure naming both (gh-ocannl-1264): the parse error
   of a file in old history used to reach the user as a bare ("Syntaxerr.Error(_)"), with no way to
   tell which file at which commit. History before 0.6.0 is where that happens; it is not read
   further, because this aid serves editorial passes over recent windows. A {!Refused} passes
   unchanged: it is about a file that [source] includes. *)
let at_commit rev source f =
  match
    Test_scan.Scan_attempt.run (fun () ->
        match f () with result -> Ok result | exception Refused message -> Error message)
  with
  | Scanned (Ok result) -> result
  | Scanned (Error message) -> raise (Refused message)
  | Unparsed where ->
      refuse
        "%s at commit %s does not parse (%s), so its declarations cannot be read -- start the \
         window after that commit"
        source rev where
  | Raised exn -> refuse "reading %s at commit %s: %s" source rev exn

let read rev source =
  let inventory = if String.equal (Stdlib.Filename.basename source) "dune" then paths rev else [] in
  let contents = git_raw [ "show"; rev ^ ":" ^ source ] in
  at_commit rev source (fun () -> Surface.declarations ~paths:inventory ~source contents)

(* A file a Dune stanza includes. Git gives a symbolic link's path for its contents, and an edit of
   its target leaves it unchanged, so anything but a regular file is refused. *)
let read_included rev source =
  if String.is_prefix (git [ "ls-tree"; rev; "--"; source ]) ~prefix:"100" then read rev source
  else
    refuse
      "%s at commit %s is included by a Dune file and is not a regular file (a symbolic link, \
       say), so its contents cannot be read (gh-ocannl-3183)"
      source rev

let source_paths rev =
  let paths = paths rev in
  let dune_sources =
    List.filter paths ~f:(fun p ->
        String.equal (Stdlib.Filename.basename p) "dune"
        && Test_scan.Dead_export_scan.in_scan_root p)
    |> List.concat_map ~f:(fun p ->
        let contents = git_raw [ "show"; rev ^ ":" ^ p ] in
        at_commit rev p (fun () ->
            Surface.dune_sources ~read:(read_included rev) ~paths (p, contents)))
  in
  Surface.sources paths @ dune_sources

let run ?context since until =
  let since = resolve since and until = resolve until in
  let history = git [ "rev-list"; "--first-parent"; until ] |> lines in
  if not (List.mem history since ~equal:String.equal) then
    failwith "since-rev must be a commit on until-rev's first-parent history";
  let commits = git [ "rev-list"; "--first-parent"; "--reverse"; since ^ ".." ^ until ] |> lines in
  printf "Public source declarations: %s..%s\n" since until;
  printf
    "Editorial aid; .ml bodies flag possible inferred-type drift. PPX exports and inferred types \
     need manual review. Generator input entries require review of the generated interface. Dune \
     configuration entries retain literal inputs; availability and declaration effects require \
     manual review. Ordinary library dependencies are excluded.\n";
  Option.iter context ~f:(fun context ->
      printf
        "Compact rendering: an entry changed on both sides prints its changed lines (-/+) with %d \
         unchanged lines of context (two-space indent) and counts the rest on ~ lines. Full \
         declaration text: tools/api-drift.sh %s %s\n"
        context since until);
  let parent = ref since and total = ref 0 in
  List.iter commits ~f:(fun commit ->
      let before = source_paths !parent |> Set.of_list (module String) in
      let after = source_paths commit |> Set.of_list (module String) in
      let changed =
        git [ "diff"; "--name-only"; !parent; commit; "--" ] |> lines |> Set.of_list (module String)
      in
      let membership_changes = Set.union (Set.diff before after) (Set.diff after before) in
      let candidates = Set.union changed membership_changes in
      let reported = ref false in
      Set.iter candidates ~f:(fun source ->
          if Set.mem before source || Set.mem after source then
            let old = if Set.mem before source then read !parent source else [] in
            let fresh = if Set.mem after source then read commit source else [] in
            let changes = Surface.changes old fresh in
            if not (List.is_empty changes) then (
              if not !reported then (
                printf "\ncommit %s %s\n" commit (git [ "show"; "-s"; "--format=%s"; commit ]);
                reported := true);
              printf "\n%s\n" source;
              List.iter changes ~f:(fun change ->
                  Int.incr total;
                  List.iter (Surface.render ?context change) ~f:print_endline)));
      parent := commit);
  printf "\n%d declaration changes across %d first-parent commits.\n" !total (List.length commits)

let usage = "Usage: tools/api-drift.sh [--context N] <since-rev> [until-rev]"

let () =
  let fail = Usage_refusal.refuse in
  match List.tl_exn (Array.to_list Stdlib.Sys.argv) with
  | [ ("--help" | "-h") ] ->
      printf
        "%s\n\
         Reads committed first-parent history (until defaults to HEAD); does not judge \
         compatibility. --context N prints only the changed lines of an entry changed on both \
         sides, with N unchanged lines around each; without it, both sides print in full.\n"
        usage
  | args -> (
      let context, positional =
        match args with
        | [ "--context" ] -> fail ("api-drift: --context needs a non-negative line count\n" ^ usage)
        | "--context" :: count :: rest -> (
            match Int.of_string_opt count with
            | Some n when n >= 0 -> (Some n, rest)
            | _ -> fail ("api-drift: --context needs a non-negative line count\n" ^ usage))
        | rest -> (None, rest)
      in
      let since, until =
        match positional with
        | [ since ] -> (since, "HEAD")
        | [ since; until ] -> (since, until)
        | _ -> fail usage
      in
      try run ?context since until with
      | Failure message | Refused message ->
          eprintf "api-drift: %s\n" message;
          Stdlib.exit 1
      | exn ->
          eprintf "api-drift: %s\n" (Stdlib.Printexc.to_string exn);
          Stdlib.exit 1)
