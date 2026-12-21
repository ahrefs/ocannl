(* gh-ocannl-2972: every scripted tuner test declared in [test/operations/dune] whose every
   search/tune call silences both tuner streams ([~log:false ~progress:false]) must be listed in
   [expected_noise_reason] in [tools/tuner-trace-parity.sh].

   Trap encoded: a newly added scripted test passing [~log:false ~progress:false] on every search
   emits no [autotune-progress:] or [autotune-crown:] line, causing [tools/tuner-trace-parity.sh] on
   master to fail with exit 2 ([empty tuner trace]) until the next tuner PR notices and adds it to
   [expected_noise_reason] (as [helper_context_census] did in staging#2893). Running this scan under
   [@test/operations/scans] catches the omission on the test's own PR.

   Closed list of recognised forms (stanzas resolved through [Test_scan.Dune_stanza_scan], OCaml
   sources parsed via [Ppxlib] through [Test_scan.Ocaml_source.parse] and [Test_scan.Scan_attempt],
   and expected-noise stems read directly from [expected_noise_reason] in
   [tools/tuner-trace-parity.sh]): - Executable identity and backing sources (mirrors
   [tools/tuner-trace-parity.sh]): every [(test)], [(tests)], [(executable)], and [(executables)]
   stanza in [test/operations/dune] contributes each executable stem from [(name ...)] / [(names
   ...)], resolved to its primary backing [.ml] source(s) via [Dune_stanza_scan.select_arms], [(rule
   ... (action ... (copy|copy# SRC DST)))], [Dune_stanza_scan.copy_sources], or
   [test/operations/<stem>.ml]. Every verdict and [expected_noise_reason] lookup keys on the
   executable stem, not the backing filename. - Scripted-test triggers (mirrors
   [tools/tuner-trace-parity.sh]): qualified [Scripted_search.scripted], [Scripted_search.search],
   or [Autotune.Seam.{with_value,set} Autotune.on_batch_wall]. - Direct search/tune calls: unfolded
   [Pexp_apply] (including [@@] and [|>] and curried applications) whose head is
   [Scripted_search.search] or a qualified [<ModulePath>.{tune,tune_deferred,tune_placements}]. -
   Silenced call: a direct search/tune call carrying both labelled literal [~log:false] and labelled
   literal [~progress:false] in its own [Pexp_apply] argument list. - Wrapper containment: every
   [Scripted_search.scripted] call (1 unlabelled body argument) and every [Autotune.Seam.with_value
   Autotune.on_batch_wall] call (3rd unlabelled body argument) must directly enclose at least one
   silenced search/tune call in its body AST subtree. - Deliberately NOT covered (treated as
   unsilenced / fail-closed into parity comparison): [open Scripted_search], [open Autotune], local
   opens, module aliases, secondary modules in multi-module stanzas, boolean variables/puns ([~log
   ~progress]), optional forwarding ([?log ?progress]), computed booleans ([~log:(not true)]),
   indirect helper calls inside [Scripted_search.scripted], unapplied/higher-order tune references
   ([run Scripted_search.search ~log:false ~progress:false], [~tune:Mod.tune]), and imperative
   [Autotune.Seam.set Autotune.on_batch_wall]. *)

open Base
open Ppxlib
module Dune_scan = Test_scan.Dune_stanza_scan
module Ocaml_source = Test_scan.Ocaml_source
module Scan_attempt = Test_scan.Scan_attempt
module Inventory = Test_scan.Source_inventory
module Manifest = Test_scan.Refusal_control_manifest

let parity_script_path = "tools/tuner-trace-parity.sh"
let ops_dune_path = "test/operations/dune"
let is_stem_char c = Char.is_alphanum c || Char.equal c '_'
let is_stem s = (not (String.is_empty s)) && String.for_all s ~f:is_stem_char

(* Parse the single-owner [expected_noise_reason()] case arms from [tools/tuner-trace-parity.sh]. *)
let parse_expected_noise_reason content =
  let rec find_fn = function
    | [] -> Error "expected_noise_reason() not found in tools/tuner-trace-parity.sh"
    | line :: rest ->
        if String.is_prefix (String.strip line) ~prefix:"expected_noise_reason()" then
          read_case rest []
        else find_fn rest
  and read_case lines acc =
    match lines with
    | [] -> Error "unterminated expected_noise_reason() in tools/tuner-trace-parity.sh"
    | line :: rest ->
        let trimmed = String.strip line in
        if String.equal trimmed "esac" then
          if List.is_empty acc then
            Error "expected_noise_reason() listed no test stems in tools/tuner-trace-parity.sh"
          else Ok (Set.of_list (module String) acc)
        else if String.is_prefix trimmed ~prefix:"*)" then read_case rest acc
        else if String.is_suffix trimmed ~suffix:")" && not (String.is_prefix trimmed ~prefix:"#")
        then
          let pat = String.drop_suffix trimmed 1 in
          let arms = String.split pat ~on:'|' |> List.map ~f:String.strip in
          if List.for_all arms ~f:is_stem then read_case rest (arms @ acc) else read_case rest acc
        else read_case rest acc
  in
  find_fn (String.split_lines content)

let has_glob_or_pform s =
  String.exists s ~f:(fun c -> List.mem [ '*'; '?'; '['; '{' ] c ~equal:Char.equal)
  || String.is_substring s ~substring:"%{"

(* Normalize a path relative to [test/operations/] into a repo-relative path, rejecting absolute
   paths, globs, Dune pforms, and traversals escaping above the repository root. *)
let resolve_ops_path rel =
  if String.is_empty rel || Char.equal rel.[0] '/' || has_glob_or_pform rel then None
  else
    let parts = "test" :: "operations" :: String.split rel ~on:'/' in
    let rec norm acc = function
      | [] -> Some (List.rev acc)
      | ("" | ".") :: rest -> norm acc rest
      | ".." :: rest -> ( match acc with [] -> None | _ :: tl -> norm tl rest)
      | p :: rest -> norm (p :: acc) rest
    in
    match norm [] parts with
    | Some (_ :: _ as xs) -> Some (String.concat ~sep:"/" xs)
    | Some [] | None -> None

let collect_copy_rules stanzas =
  let table = Hashtbl.create (module String) in
  let rec walk_action = function
    | Sexp.List [ Sexp.Atom ("copy" | "copy#"); Sexp.Atom from_path; Sexp.Atom to_path ] -> (
        match String.chop_suffix to_path ~suffix:".ml" with
        | Some stem when is_stem stem -> (
            match resolve_ops_path from_path with
            | Some resolved -> Hashtbl.set table ~key:to_path ~data:resolved
            | None -> ())
        | _ -> ())
    | Sexp.List (_ :: children) -> List.iter children ~f:walk_action
    | Sexp.Atom _ | Sexp.List [] -> ()
  in
  List.iter stanzas ~f:(fun stanza ->
      match Dune_scan.head stanza with
      | Some "rule" -> (
          match Dune_scan.field stanza "action" with
          | Some [ action ] -> walk_action action
          | _ -> ())
      | _ -> ());
  table

let resolve_copy_files_target ~dune_content ~target =
  Dune_scan.copy_sources dune_content ~name:target
  |> List.filter_map ~f:(fun (subdir, atom) ->
      if not (String.is_empty subdir) then None
      else
        match resolve_ops_path atom with
        | Some _ as resolved -> resolved
        | None ->
            let dir = Stdlib.Filename.dirname atom in
            if has_glob_or_pform dir then None
            else resolve_ops_path (Stdlib.Filename.concat dir target))
  |> List.dedup_and_sort ~compare:String.compare

type source_entry = { stem : string; path : string; source : string }

(* Resolve every executable/test stanza in [test/operations/dune] to its [(stem, path, source)]
   entries, matching [tools/tuner-trace-parity.sh]'s candidate pool and backing-source
   resolution. *)
let resolve_dune_entries ~dune_content ~read_source =
  match try Ok (Dune_scan.stanzas dune_content) with exn -> Error (Exn.to_string exn) with
  | Error msg -> ([], [ Printf.sprintf "%s failed to parse (%s)" ops_dune_path msg ])
  | Ok stanzas ->
      let copy_rules = collect_copy_rules stanzas in
      let entries = ref [] in
      let errors = ref [] in
      List.iter stanzas ~f:(fun stanza ->
          match Dune_scan.head stanza with
          | Some head when List.mem Dune_scan.program_heads head ~equal:String.equal ->
              let select_arms = Dune_scan.select_arms stanza in
              List.iter (Dune_scan.names_of stanza) ~f:(fun stem ->
                  if is_stem stem then
                    let target = stem ^ ".ml" in
                    let default_path = "test/operations/" ^ target in
                    let select_paths =
                      List.filter_map select_arms ~f:(fun (t, arm) ->
                          if String.equal t target then resolve_ops_path arm else None)
                      |> List.dedup_and_sort ~compare:String.compare
                    in
                    let backing_paths =
                      if not (List.is_empty select_paths) then select_paths
                      else
                        match Hashtbl.find copy_rules target with
                        | Some p -> [ p ]
                        | None -> (
                            match read_source default_path with
                            | Some _ -> [ default_path ]
                            | None -> (
                                match resolve_copy_files_target ~dune_content ~target with
                                | _ :: _ as copied -> copied
                                | [] -> [ default_path ]))
                    in
                    List.iter backing_paths ~f:(fun path ->
                        match read_source path with
                        | Some source -> entries := { stem; path; source } :: !entries
                        | None ->
                            errors :=
                              Printf.sprintf "%s (executable %s): backing source not found" path
                                stem
                              :: !errors))
          | _ -> ());
      (List.rev !entries, List.rev !errors)

let components_of expr =
  match (Ocaml_source.peel expr).pexp_desc with
  | Pexp_ident { txt; _ } -> Ocaml_source.components_opt txt
  | _ -> None

(* Unfold nested [Pexp_apply], right-application [@@], and pipe [|>] into [(head, args)]. *)
let rec unfold_apply expr =
  let expr = Ocaml_source.peel expr in
  match expr.pexp_desc with
  | Pexp_apply (fn, args) -> (
      match (Ocaml_source.peel fn).pexp_desc with
      | Pexp_ident { txt = Lident "@@"; _ } -> (
          match args with
          | [ (Nolabel, f); (Nolabel, x) ] ->
              let head, f_args = unfold_apply f in
              (head, f_args @ [ (Nolabel, x) ])
          | _ -> (Ocaml_source.peel fn, args))
      | Pexp_ident { txt = Lident "|>"; _ } -> (
          match args with
          | [ (Nolabel, x); (Nolabel, f) ] ->
              let head, f_args = unfold_apply f in
              (head, f_args @ [ (Nolabel, x) ])
          | _ -> (Ocaml_source.peel fn, args))
      | _ ->
          let head, fn_args = unfold_apply fn in
          (head, fn_args @ args))
  | _ -> (expr, [])

let is_false_literal expr =
  match (Ocaml_source.peel expr).pexp_desc with
  | Pexp_construct ({ txt = Lident "false"; _ }, None) -> true
  | _ -> false

let has_silenced_labels args =
  let has_label name =
    List.exists args ~f:(function
      | Labelled lbl, arg when String.equal lbl name -> is_false_literal arg
      | _ -> false)
  in
  has_label "log" && has_label "progress"

let is_tune_callee = function
  | [ "Scripted_search"; "search" ] -> true
  | comps when List.length comps >= 2 -> (
      match List.last_exn comps with
      | "tune" | "tune_deferred" | "tune_placements" -> true
      | _ -> false)
  | _ -> false

let unlabelled_args args =
  List.filter_map args ~f:(function Nolabel, e -> Some e | Labelled _, _ | Optional _, _ -> None)

(* Check whether an expression subtree directly contains at least one silenced search/tune call. *)
let contains_silenced_call root =
  let found = ref false in
  let walker =
    object (self)
      inherit Ast_traverse.iter as super

      method! expression e =
        if not !found then
          match (Ocaml_source.peel e).pexp_desc with
          | Pexp_apply _ ->
              let head, args = unfold_apply e in
              (match components_of head with
              | Some comps when is_tune_callee comps && has_silenced_labels args -> found := true
              | _ -> ());
              if not !found then (
                (match head.pexp_desc with Pexp_ident _ -> () | _ -> self#expression head);
                List.iter args ~f:(fun (_, arg) -> self#expression arg))
          | _ -> super#expression e
    end
  in
  walker#expression root;
  !found

let is_silenced_structure (str : structure) =
  let is_scripted = ref false in
  let has_imperative_set = ref false in
  let has_uncovered_wrapper = ref false in
  let silenced_calls = ref 0 in
  let has_unsilenced = ref false in
  let walker =
    object (self)
      inherit Ast_traverse.iter as super

      method! expression e =
        match (Ocaml_source.peel e).pexp_desc with
        | Pexp_apply _ ->
            let head, args = unfold_apply e in
            let () =
              match components_of head with
              | Some [ "Scripted_search"; "search" ] ->
                  is_scripted := true;
                  if has_silenced_labels args then Int.incr silenced_calls
                  else has_unsilenced := true
              | Some [ "Scripted_search"; "scripted" ] -> (
                  is_scripted := true;
                  match unlabelled_args args with
                  | [ body ] ->
                      if not (contains_silenced_call body) then has_uncovered_wrapper := true
                  | _ -> has_uncovered_wrapper := true)
              | Some [ "Autotune"; "Seam"; "with_value" ] -> (
                  match unlabelled_args args with
                  | seam :: _clock :: rest
                    when Option.equal (List.equal String.equal) (components_of seam)
                           (Some [ "Autotune"; "on_batch_wall" ]) -> (
                      is_scripted := true;
                      match rest with
                      | [ body ] ->
                          if not (contains_silenced_call body) then has_uncovered_wrapper := true
                      | _ -> has_uncovered_wrapper := true)
                  | _ -> ())
              | Some [ "Autotune"; "Seam"; "set" ] -> (
                  match unlabelled_args args with
                  | seam :: _
                    when Option.equal (List.equal String.equal) (components_of seam)
                           (Some [ "Autotune"; "on_batch_wall" ]) ->
                      is_scripted := true;
                      has_imperative_set := true
                  | _ -> ())
              | Some comps when is_tune_callee comps ->
                  if has_silenced_labels args then Int.incr silenced_calls
                  else has_unsilenced := true
              | _ -> ()
            in
            (match head.pexp_desc with Pexp_ident _ -> () | _ -> self#expression head);
            List.iter args ~f:(fun (_, arg) -> self#expression arg)
        | Pexp_ident { txt; _ } -> (
            (* Bare unapplied/higher-order reference (e.g. [run Scripted_search.search ~log:false
               ~progress:false] or [~tune:Observing.tune]): fail closed into unsilenced. *)
            match Ocaml_source.components_opt txt with
            | Some [ "Scripted_search"; ("search" | "scripted") ] ->
                is_scripted := true;
                has_unsilenced := true
            | Some comps when is_tune_callee comps -> has_unsilenced := true
            | _ -> ())
        | _ -> super#expression e
    end
  in
  walker#structure str;
  !is_scripted && (not !has_imperative_set) && (not !has_uncovered_wrapper) && !silenced_calls > 0
  && not !has_unsilenced

type check_result = { silenced : string list; findings : string list }

let check_sources ~expected_noise (entries : source_entry list) =
  let silenced = ref [] in
  let findings = ref [] in
  List.iter entries ~f:(fun { stem; path; source } ->
      if
        String.is_substring source ~substring:"Scripted_search"
        || String.is_substring source ~substring:"on_batch_wall"
      then
        Scan_attempt.dispatch
          (fun () -> Ocaml_source.parse ~file:path source |> is_silenced_structure)
          ~ok:(fun is_sil ->
            if is_sil then (
              silenced := stem :: !silenced;
              if not (Set.mem expected_noise stem) then
                findings :=
                  Printf.sprintf
                    "%s (executable %s): every scripted search silences both tuner streams \
                     (~log:false ~progress:false), which breaks %s with exit 2; keep at least one \
                     stream enabled on one search or add %s to expected_noise_reason in %s"
                    path stem parity_script_path stem parity_script_path
                  :: !findings))
          ~on_unparsed:(fun why ->
            findings := Printf.sprintf "%s does not parse as OCaml (%s)" path why :: !findings)
          ~on_raised:(fun exn ->
            findings :=
              Printf.sprintf "tuner_silenced_stream_scan raised %s on %s, which parses" exn path
              :: !findings));
  {
    silenced = List.dedup_and_sort !silenced ~compare:String.compare;
    findings = List.rev !findings;
  }

let check_dune_sources ~expected_noise ~dune_content ~read_source =
  let entries, resolution_errors = resolve_dune_entries ~dune_content ~read_source in
  let result = check_sources ~expected_noise entries in
  { result with findings = resolution_errors @ result.findings }

(* Synthetic negative and boundary controls; every [{ocaml|...|ocaml}] snippet is type-checked by
   [tools/typecheck-scan-cases.sh] against
   [test/operations/scan_case_stubs/tuner_silenced_stream_scan.mli]. *)
let planted_at_at_silenced =
  ( "planted_at_at_silenced",
    {ocaml|
let run flag debug =
  Scripted_search.scripted ~measure:(fun _ -> 1.) @@ fun () ->
  match flag with
  | true -> if debug then ()
  | false ->
      ignore
        (Autotune.tune ~keep_fraction:1e-3 ~log:false ~progress:false (Context.cpu ()) comp
           Ir.Indexing.Empty)
|ocaml}
  )

let planted_search_silenced =
  ( "planted_search_silenced",
    {ocaml|
let () =
  ignore (Scripted_search.search ~beam_width:1 ~log:false ~progress:false ~tag:"t" ~measure comp)
|ocaml}
  )

let planted_on_batch_wall_silenced =
  ( "planted_on_batch_wall_silenced",
    {ocaml|
let () =
  ignore
    (Autotune.Seam.with_value Autotune.on_batch_wall (fun () -> 1.) @@ fun () ->
     Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty)
|ocaml}
  )

let planted_stub_noop = ("planted_stub_noop", {ocaml|
let () = ()
|ocaml})

let unsilenced_cases =
  [
    ( "mixed",
      {ocaml|
let () =
  ignore (Scripted_search.search ~log:false ~progress:false ~tag:"a" ~measure comp);
  ignore (Scripted_search.search ~tag:"b" ~measure comp)
|ocaml}
    );
    ( "one_stream",
      {ocaml|
let () =
  ignore (Scripted_search.search ~log:false ~tag:"a" ~measure comp)
|ocaml}
    );
    ( "nested_in_measure",
      {ocaml|
let () =
  ignore
    (Scripted_search.search
       ~measure:(fun _ ->
         ignore (helper ~log:false ~progress:false);
         1.)
       ~tag:"a" comp)
|ocaml}
    );
    ( "infix_dollar",
      {ocaml|
let ( $ ) x f = f x
let () = Scripted_search.search ~tag:"a" ~measure comp $ report ~log:false ~progress:false
|ocaml}
    );
    ("positional_ho", {ocaml|
let () = run Scripted_search.search ~log:false ~progress:false
|ocaml});
    ( "enclosing_let_in",
      {ocaml|
let () =
  let _ = Scripted_search.scripted ~measure @@ fun () -> live_helper () in
  ignore (Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty)
|ocaml}
    );
    ( "enclosing_and",
      {ocaml|
let () =
  let _ = Scripted_search.scripted ~measure @@ fun () -> live_helper ()
  and _ = Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty in
  ()
|ocaml}
    );
    ( "enclosing_match",
      {ocaml|
let run flag =
  match flag with
  | true -> Scripted_search.scripted ~measure @@ fun () -> live_helper ()
  | false ->
      ignore (Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty);
      dummy_scripted_result
|ocaml}
    );
    ( "following_decl_after_string",
      {ocaml|
let _ =
  Scripted_search.scripted ~measure @@ fun () ->
  prerr_endline "autotune-crown: routine=\"live\" outcome=searched"
let () = ignore (Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty)
|ocaml}
    );
    ( "open_if_before_module",
      {ocaml|
let _ = Scripted_search.scripted ~measure @@ fun () -> if flag then live_helper ()
module M = struct
  let () =
    ignore (Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty)
end
|ocaml}
    );
    ( "comment_decoy",
      {ocaml|
(* Scripted_search.search ~log:false ~progress:false *)
let () = ()
|ocaml} );
  ]

let run_controls () =
  let empty_noise = Set.empty (module String) in
  let listed_noise =
    Set.of_list
      (module String)
      [
        "planted_silenced";
        "planted_search";
        "planted_wall";
        "selected_clock";
        "renamed_clock";
        "copied_plain";
      ]
  in
  let check_single ~expected_noise stem src =
    check_sources ~expected_noise
      [ { stem; path = "test/operations/" ^ stem ^ ".ml"; source = src } ]
  in
  let at_at_refused =
    check_single ~expected_noise:empty_noise "planted_silenced" (snd planted_at_at_silenced)
  in
  let at_at_accepted =
    check_single ~expected_noise:listed_noise "planted_silenced" (snd planted_at_at_silenced)
  in
  Verdict.p "unlisted @@ fun silenced test is refused with test name and remedy"
    (match at_at_refused.findings with
    | [ msg ] ->
        String.is_substring msg ~substring:"planted_silenced"
        && String.is_substring msg ~substring:"expected_noise_reason in tools/tuner-trace-parity.sh"
    | _ -> false);
  Verdict.p_empty "same @@ fun silenced test listed in expected_noise_reason is accepted"
    ~over:at_at_accepted.silenced at_at_accepted.findings;
  let search_refused =
    check_single ~expected_noise:empty_noise "planted_search" (snd planted_search_silenced)
  in
  let search_accepted =
    check_single ~expected_noise:listed_noise "planted_search" (snd planted_search_silenced)
  in
  Verdict.p "unlisted direct Scripted_search.search silenced test is refused"
    (List.length search_refused.findings = 1);
  Verdict.p_empty "listed direct Scripted_search.search silenced test is accepted"
    ~over:search_accepted.silenced search_accepted.findings;
  let wall_refused =
    check_single ~expected_noise:empty_noise "planted_wall" (snd planted_on_batch_wall_silenced)
  in
  let wall_accepted =
    check_single ~expected_noise:listed_noise "planted_wall" (snd planted_on_batch_wall_silenced)
  in
  Verdict.p "unlisted Autotune.on_batch_wall silenced test is refused"
    (List.length wall_refused.findings = 1);
  Verdict.p_empty "listed Autotune.on_batch_wall silenced test is accepted"
    ~over:wall_accepted.silenced wall_accepted.findings;
  (* Stanza-identity controls: (select ...), (copy# ...), and (copy_files ...) outside
     [test/operations/]. *)
  let select_dune =
    {|
(test
 (name selected_clock)
 (libraries
  (select
   selected_clock.ml
   from
   (autotune -> selected_clock.real.ml)
   (-> selected_clock.missing.ml))))
|}
  in
  let select_files =
    Map.of_alist_exn
      (module String)
      [
        ("test/operations/selected_clock.real.ml", snd planted_search_silenced);
        ("test/operations/selected_clock.missing.ml", snd planted_stub_noop);
      ]
  in
  let select_refused =
    check_dune_sources ~expected_noise:empty_noise ~dune_content:select_dune
      ~read_source:(Map.find select_files)
  in
  let select_accepted =
    check_dune_sources ~expected_noise:listed_noise ~dune_content:select_dune
      ~read_source:(Map.find select_files)
  in
  Verdict.p "unlisted (select ...) silenced test is refused under its executable stem"
    (List.equal String.equal select_refused.silenced [ "selected_clock" ]
    &&
    match select_refused.findings with
    | [ msg ] ->
        String.is_substring msg ~substring:"executable selected_clock"
        && String.is_substring msg
             ~substring:"add selected_clock to expected_noise_reason in tools/tuner-trace-parity.sh"
        && not (String.is_substring msg ~substring:"add selected_clock.real")
    | _ -> false);
  Verdict.p_empty "listed (select ...) silenced test is accepted under its executable stem"
    ~over:select_accepted.silenced select_accepted.findings;
  let copy_rule_dune =
    {|
(rule
 (action
  (copy# renamed_clock.missing.ml renamed_clock.ml)))

(test
 (name renamed_clock)
 (libraries scripted_search))
|}
  in
  let copy_rule_files =
    Map.of_alist_exn
      (module String)
      [ ("test/operations/renamed_clock.missing.ml", snd planted_search_silenced) ]
  in
  let copy_rule_refused =
    check_dune_sources ~expected_noise:empty_noise ~dune_content:copy_rule_dune
      ~read_source:(Map.find copy_rule_files)
  in
  let copy_rule_accepted =
    check_dune_sources ~expected_noise:listed_noise ~dune_content:copy_rule_dune
      ~read_source:(Map.find copy_rule_files)
  in
  Verdict.p "unlisted (copy# ...) silenced test is refused under its executable stem"
    (List.equal String.equal copy_rule_refused.silenced [ "renamed_clock" ]
    &&
    match copy_rule_refused.findings with
    | [ msg ] ->
        String.is_substring msg ~substring:"executable renamed_clock"
        && String.is_substring msg
             ~substring:"add renamed_clock to expected_noise_reason in tools/tuner-trace-parity.sh"
    | _ -> false);
  Verdict.p_empty "listed (copy# ...) silenced test is accepted under its executable stem"
    ~over:copy_rule_accepted.silenced copy_rule_accepted.findings;
  let copy_files_dune =
    {|
(copy_files
 (files ../config/copied_plain.ml))

(test
 (name copied_plain)
 (libraries scripted_search))
|}
  in
  let copy_files_map =
    Map.of_alist_exn
      (module String)
      [ ("test/config/copied_plain.ml", snd planted_search_silenced) ]
  in
  let copy_files_refused =
    check_dune_sources ~expected_noise:empty_noise ~dune_content:copy_files_dune
      ~read_source:(Map.find copy_files_map)
  in
  let copy_files_accepted =
    check_dune_sources ~expected_noise:listed_noise ~dune_content:copy_files_dune
      ~read_source:(Map.find copy_files_map)
  in
  Verdict.p
    "unlisted (copy_files ...) silenced test outside test/operations is refused under its stem"
    (List.equal String.equal copy_files_refused.silenced [ "copied_plain" ]
    &&
    match copy_files_refused.findings with
    | [ msg ] ->
        String.is_substring msg ~substring:"test/config/copied_plain.ml"
        && String.is_substring msg ~substring:"executable copied_plain"
        && String.is_substring msg
             ~substring:"add copied_plain to expected_noise_reason in tools/tuner-trace-parity.sh"
    | _ -> false);
  Verdict.p_empty "listed (copy_files ...) silenced test outside test/operations is accepted"
    ~over:copy_files_accepted.silenced copy_files_accepted.findings;
  let missing_dune = {|(test (name missing_backing_test))|} in
  let missing_res =
    check_dune_sources ~expected_noise:empty_noise ~dune_content:missing_dune ~read_source:(fun _ ->
        None)
  in
  Verdict.p "missing backing source in dune stanza triggers a resolution refusal"
    (match missing_res.findings with
    | [ msg ] ->
        String.is_substring msg ~substring:"missing_backing_test"
        && String.is_substring msg ~substring:"backing source not found"
    | _ -> false);
  Verdict.p_all "unsilenced and boundary-adjacent cases are not flagged as silenced"
    unsilenced_cases ~f:(fun (name, src) ->
      let r = check_single ~expected_noise:empty_noise name src in
      List.is_empty r.silenced && List.is_empty r.findings);
  let bad_parse =
    check_single ~expected_noise:empty_noise "bad_syntax" "let = Scripted_search.search"
  in
  Verdict.p "unparsable scripted test source triggers a parse refusal"
    (match bad_parse.findings with
    | [ msg ] -> String.is_substring msg ~substring:"does not parse as OCaml"
    | _ -> false);
  let synthetic_script =
    "expected_noise_reason() {\n\
    \  case $1 in\n\
    \    foo_test)\n\
    \      echo \"reason\" ;;\n\
    \    *) return 1 ;;\n\
    \  esac\n\
     }\n"
  in
  Verdict.p "expected_noise_reason parser extracts case arms and refuses missing function"
    ((match parse_expected_noise_reason synthetic_script with
       | Ok set -> Set.equal set (Set.singleton (module String) "foo_test")
       | Error _ -> false)
    && Result.is_error (parse_expected_noise_reason "# no function here\n"))

let () =
  let root, generated =
    match Array.to_list Stdlib.Sys.argv with
    | _ :: root :: generated -> (root, generated)
    | [] | [ _ ] -> invalid_arg "expected a workspace root"
  in
  run_controls ();
  let inventory = Inventory.of_dune_sandbox ~workspace_root:root ~generated in
  let on_disk_by_path =
    List.fold (Inventory.files inventory)
      ~init:(Map.empty (module String))
      ~f:(fun acc (f : Inventory.file) -> Map.set acc ~key:f.path ~data:f.on_disk)
  in
  let read_source path = Map.find on_disk_by_path path |> Option.map ~f:Stdio.In_channel.read_all in
  let expected_noise =
    match
      Option.bind (read_source parity_script_path) ~f:(fun c ->
          Result.ok (parse_expected_noise_reason c))
    with
    | Some set -> set
    | None ->
        Stdio.eprintf "cannot parse expected_noise_reason from %s\n" parity_script_path;
        Set.empty (module String)
  in
  Verdict.p "expected_noise_reason parsed from tools/tuner-trace-parity.sh"
    (not (Set.is_empty expected_noise));
  let dune_content = read_source ops_dune_path in
  Verdict.p "test/operations/dune read from workspace" (Option.is_some dune_content);
  let result =
    match dune_content with
    | Some dune_content -> check_dune_sources ~expected_noise ~dune_content ~read_source
    | None -> { silenced = []; findings = [ ops_dune_path ^ " not found in workspace" ] }
  in
  List.iter result.findings ~f:(Stdio.eprintf "%s\n");
  let known_silenced =
    [
      "autotune_replay_fallback";
      "autotune_round_expansion";
      "autotune_sketch_placements";
      "helper_context_census";
    ]
  in
  Verdict.p_all "canary: known silenced scripted tests in test/operations are detected"
    known_silenced ~f:(fun name -> List.mem result.silenced name ~equal:String.equal);
  Verdict.p_empty
    "every silenced scripted test in test/operations is listed in expected_noise_reason"
    ~over:result.silenced result.findings;
  Manifest.print "tuner_silenced_stream_scan.ml"
