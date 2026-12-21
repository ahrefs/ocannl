(* gh-ocannl-2972: every scripted tuner test in [test/operations/] whose every search/tune call
   silences both tuner streams ([~log:false ~progress:false]) must be listed in
   [expected_noise_reason] in [tools/tuner-trace-parity.sh].

   Trap encoded: a newly added scripted test passing [~log:false ~progress:false] on every search
   emits no [autotune-progress:] or [autotune-crown:] line, causing [tools/tuner-trace-parity.sh] on
   master to fail with exit 2 ([empty tuner trace]) until the next tuner PR notices and adds it to
   [expected_noise_reason] (as [helper_context_census] did in staging#2893). Running this scan under
   [@test/operations/scans] catches the omission on the test's own PR.

   Closed list of recognised forms (parsed via [Ppxlib] through [Test_scan.Ocaml_source.parse] and
   [Test_scan.Scan_attempt]; expected-noise stems read directly from [expected_noise_reason] in
   [tools/tuner-trace-parity.sh]): - Scripted-test triggers (mirrors [tools/tuner-trace-parity.sh]):
   qualified [Scripted_search.scripted], [Scripted_search.search], or
   [Autotune.Seam.{with_value,set} Autotune.on_batch_wall]. - Direct search/tune calls: unfolded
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
module Ocaml_source = Test_scan.Ocaml_source
module Scan_attempt = Test_scan.Scan_attempt
module Inventory = Test_scan.Source_inventory
module Manifest = Test_scan.Refusal_control_manifest

let parity_script_path = "tools/tuner-trace-parity.sh"

(* Parse the single-owner [expected_noise_reason()] case arms from [tools/tuner-trace-parity.sh]. *)
let parse_expected_noise_reason content =
  let is_stem_char c = Char.is_alphanum c || Char.equal c '_' in
  let is_stem s = (not (String.is_empty s)) && String.for_all s ~f:is_stem_char in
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

let stem_of_path path =
  let base = Stdlib.Filename.basename path in
  Option.value (String.chop_suffix base ~suffix:".ml") ~default:base

type check_result = { silenced : string list; findings : string list }

let check_sources ~expected_noise sources =
  let silenced = ref [] in
  let findings = ref [] in
  List.iter sources ~f:(fun (path, source) ->
      if
        String.is_substring source ~substring:"Scripted_search"
        || String.is_substring source ~substring:"on_batch_wall"
      then
        Scan_attempt.dispatch
          (fun () -> Ocaml_source.parse ~file:path source |> is_silenced_structure)
          ~ok:(fun is_sil ->
            if is_sil then (
              let stem = stem_of_path path in
              silenced := stem :: !silenced;
              if not (Set.mem expected_noise stem) then
                findings :=
                  Printf.sprintf
                    "%s: every scripted search silences both tuner streams (~log:false \
                     ~progress:false), which breaks %s with exit 2; keep at least one stream \
                     enabled on one search or add %s to expected_noise_reason in %s"
                    path parity_script_path stem parity_script_path
                  :: !findings))
          ~on_unparsed:(fun why ->
            findings := Printf.sprintf "%s does not parse as OCaml (%s)" path why :: !findings)
          ~on_raised:(fun exn ->
            findings :=
              Printf.sprintf "tuner_silenced_stream_scan raised %s on %s, which parses" exn path
              :: !findings));
  { silenced = List.sort !silenced ~compare:String.compare; findings = List.rev !findings }

(* Synthetic negative and boundary controls. *)
let planted_at_at_silenced =
  {ocaml|
let run flag debug =
  Scripted_search.scripted ~measure:(fun _ -> 1.) @@ fun () ->
  match flag with
  | true -> if debug then ()
  | false ->
      Autotune.tune ~keep_fraction:1e-3 ~log:false ~progress:false (Context.cpu ()) comp
        Ir.Indexing.Empty
|ocaml}

let planted_search_silenced =
  {ocaml|
let () =
  ignore (Scripted_search.search ~beam_width:1 ~log:false ~progress:false ~tag:"t" ~measure comp)
|ocaml}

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
  Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty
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
  | false -> Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty
|ocaml}
    );
    ( "following_decl_after_string",
      {ocaml|
let () =
  Scripted_search.scripted ~measure @@ fun () ->
  prerr_endline "autotune-crown: routine=\"live\" outcome=searched"
let () = Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty
|ocaml}
    );
    ( "open_if_before_module",
      {ocaml|
let () = Scripted_search.scripted ~measure @@ fun () -> if flag then live_helper ()
module M = struct
  let () = Autotune.tune ~log:false ~progress:false (Context.cpu ()) comp Ir.Indexing.Empty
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
  let listed_noise = Set.of_list (module String) [ "planted_silenced"; "planted_search" ] in
  let at_at_refused =
    check_sources ~expected_noise:empty_noise
      [ ("test/operations/planted_silenced.ml", planted_at_at_silenced) ]
  in
  let at_at_accepted =
    check_sources ~expected_noise:listed_noise
      [ ("test/operations/planted_silenced.ml", planted_at_at_silenced) ]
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
    check_sources ~expected_noise:empty_noise
      [ ("test/operations/planted_search.ml", planted_search_silenced) ]
  in
  let search_accepted =
    check_sources ~expected_noise:listed_noise
      [ ("test/operations/planted_search.ml", planted_search_silenced) ]
  in
  Verdict.p "unlisted direct Scripted_search.search silenced test is refused"
    (List.length search_refused.findings = 1);
  Verdict.p_empty "listed direct Scripted_search.search silenced test is accepted"
    ~over:search_accepted.silenced search_accepted.findings;
  Verdict.p_all "unsilenced and boundary-adjacent cases are not flagged as silenced"
    unsilenced_cases ~f:(fun (name, src) ->
      let r =
        check_sources ~expected_noise:empty_noise [ ("test/operations/" ^ name ^ ".ml", src) ]
      in
      List.is_empty r.silenced && List.is_empty r.findings);
  let bad_parse =
    check_sources ~expected_noise:empty_noise
      [ ("test/operations/bad_syntax.ml", "let = Scripted_search.search") ]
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
  let parity_content =
    Inventory.select inventory ~f:(String.equal parity_script_path)
    |> List.hd
    |> Option.map ~f:(fun (f : Inventory.file) -> Stdio.In_channel.read_all f.on_disk)
  in
  let expected_noise =
    match Option.bind parity_content ~f:(fun c -> Result.ok (parse_expected_noise_reason c)) with
    | Some set -> set
    | None ->
        Stdio.eprintf "cannot parse expected_noise_reason from %s\n" parity_script_path;
        Set.empty (module String)
  in
  Verdict.p "expected_noise_reason parsed from tools/tuner-trace-parity.sh"
    (not (Set.is_empty expected_noise));
  let ops_sources =
    Inventory.select inventory ~f:(fun path ->
        String.is_prefix path ~prefix:"test/operations/"
        && String.is_suffix path ~suffix:".ml"
        && not
             (String.mem
                (Option.value_exn (String.chop_prefix path ~prefix:"test/operations/"))
                '/'))
    |> List.map ~f:(fun (f : Inventory.file) -> (f.path, Stdio.In_channel.read_all f.on_disk))
  in
  let result = check_sources ~expected_noise ops_sources in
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
    "every scripted test silencing both tuner streams is listed in expected_noise_reason"
    ~over:ops_sources result.findings;
  Manifest.print "tuner_silenced_stream_scan.ml"
