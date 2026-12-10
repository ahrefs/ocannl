(** The source reader and relationship behind gh-ocannl-800, on diagnostics and goldens the
    repository does not have to contain. *)

open Base
open Stdio
module Scan = Test_scan.Refusal_control_scan
module Manifest = Test_scan.Refusal_control_manifest
module Heads = Test_scan.Refusal_section_heads

let minus = Manifest.minus

let audit_wrappers sources =
  let wrappers =
    List.concat_map sources ~f:(fun (source, content) ->
        List.map (Scan.unrecognized_wrappers content) ~f:(fun wrapper -> (source, wrapper)))
  in
  List.iter wrappers ~f:(fun (source, { Scan.name; binding_line }) ->
      eprintf "%s:%d: refusal wrapper `%s` hides diagnostics; call fail or failwith directly\n"
        source binding_line name);
  Verdict.p_empty "catalogued scanners keep direct refusals on recognized bindings" ~over:sources
    wrappers

let wrapper_source =
  {ocaml|let fail = Verdict.fail
let refuse msg = fail msg
let check name = refuse (Printf.sprintf "missing key %s" name)
|ocaml}

let direct_source =
  {ocaml|let fail = Verdict.fail
let check name = fail (Printf.sprintf "missing key %s" name)
|ocaml}

let () =
  match Array.to_list Stdlib.Sys.argv with
  | [ _; "--wrapper-audit-control"; control ] ->
      let source =
        match control with
        | "wrapped" -> wrapper_source
        | "direct" -> direct_source
        | _ -> invalid_arg control
      in
      audit_wrappers [ ("fixture.ml", source) ];
      Verdict.exit_negative_control ()
  | _ -> ()

let () =
  let check_child control ~exit ~contains =
    let child = Fresh_process.run [ "--wrapper-audit-control"; control ] in
    let ok = Fresh_process.matches ~stream:`Stderr ~exit ~contains child in
    if not ok then Fresh_process.report ~label:control child;
    ok
  in
  Verdict.p "a refusal forwarded through refuse is flagged at its binding"
    (check_child "wrapped" ~exit:1 ~contains:[ "fixture.ml:2: refusal wrapper `refuse`" ]);
  Verdict.p "a formatted refusal on fail passes the wrapper audit"
    (check_child "direct" ~exit:0 ~contains:[]);
  Verdict.p "the same formatted refusal on fail is extracted"
    (match Scan.diagnostics direct_source with
    | [ { kind = Scan.Fail; format = "missing key %s"; _ } ] -> true
    | _ -> false);
  let aliases =
    {ocaml|let stop = Verdict.fail
let check name =
  let refuse = fun (msg : string) -> failwith @@ msg in
  refuse name
let print msg = Stdio.eprintf "%s" msg
let computed msg = Verdict.fail (String.strip msg)
let formatted fmt = Printf.ksprintf Verdict.fail fmt
let applied fmt = Printf.ksprintf Verdict.fail @@ fmt
let partial = Printf.ksprintf @@ Verdict.fail
let printf fmt = Printf.ksprintf Stdio.print_endline fmt
let fail fmt = Printf.ksprintf Verdict.fail fmt
|ocaml}
  in
  Verdict.p "the check reads direct aliases, typed forwarding parameters, and ksprintf wrappers"
    (match Scan.unrecognized_wrappers aliases with
    | [
     { name = "stop"; binding_line = 1 };
     { name = "refuse"; binding_line = 3 };
     { name = "formatted"; binding_line = 7 };
     { name = "applied"; binding_line = 8 };
     { name = "partial"; binding_line = 9 };
    ] ->
        true
    | _ -> false)

(* gh-ocannl-1088: the stanza's argument list decides which goldens answer for a source, but
   [Manifest.sources] owns which sources there are. The catalogue is compared as a sorted multiset
   against the manifest's distinct sources, so a source the argument list lacks, one it adds, and
   one it names twice are each a mismatch -- and a manifest row repeated is one of its own, which a
   catalogue repeating it too would otherwise match. The lists: the manifest's uncatalogued sources,
   the catalogue's sources outside the manifest or beyond its first, and the manifest's repeats. *)
let catalogue_mismatch ~manifest ~catalogued =
  let distinct = List.dedup_and_sort manifest ~compare:String.compare
  and catalogued = List.sort catalogued ~compare:String.compare in
  ( minus distinct catalogued,
    minus catalogued distinct,
    minus (List.sort manifest ~compare:String.compare) distinct )

let () =
  let source =
    {ocaml|
let fail = Verdict.fail

let direct () =
  Verdict.fail "a direct scanner refusal has a permanent diagnostic"

let formatted name =
  fail
    (Printf.sprintf
       "%s: the formatted refusal names the `formatted_relationship` its control exercises"
       name)

let applied name =
  fail @@ Printf.sprintf "%s is stale -- drop it from the exemption list" name

let quantified xs =
  Verdict.p_all "every refusal control remains related to its diagnostic" xs ~f:Fn.id

let formatted_claim name ok = Verdict.pf "%s refusal stays live" name ok

let paired got want = Verdict.p_all2 "paired" got want ~f:Int.equal

let concise ok = Verdict.p "valid" ok
let concise_fail () = Verdict.fail "bad key"
let exception_fail () = failwith "stopped"

let prose = "Verdict.fail \"quoted code is not an application\""
let dynamic reason = Verdict.fail reason
|ocaml}
  in
  let diagnostics = Scan.diagnostics source in
  Verdict.p_all ~min:9 "the marker grammar reads every real diagnostic identity" diagnostics
    ~f:(fun d ->
      Option.equal String.equal (Heads.marker_identity (Scan.marker d)) (Some d.Scan.identity));
  let fragments = List.map diagnostics ~f:(fun diagnostic -> diagnostic.Scan.fragment) in
  Verdict.p_all ~min:9
    "direct, `failwith`, formatted, `@@`, quantified, `p_all2`, `pf`, and short refusal formats \
     are extracted"
    diagnostics ~f:(fun diagnostic -> not (String.is_empty diagnostic.Scan.fragment));
  Verdict.p "comments, quoted code, and a dynamic value contribute no diagnostic string constant"
    (List.length diagnostics = 9);
  Verdict.p "Printf substitutions are holes and a stable literal fragment becomes the fragment"
    (List.mem fragments "formatted_relationship" ~equal:String.equal);
  let one = List.hd_exn diagnostics in
  Verdict.p "an absent fragment is an orphan"
    (List.length (Scan.orphans ~control_text:"" [ one ]) = 1);
  Verdict.p_empty "the diagnostic's unique marker in a control golden covers it" ~over:[ one ]
    (Scan.orphans ~control_text:(Scan.marker one) [ one ]);
  let colliding_fragment =
    { one with Scan.format = one.format ^ " elsewhere"; identity = "other" }
  in
  Verdict.p "two diagnostics sharing a display fragment still require distinct controls"
    (List.length (Scan.orphans ~control_text:(Scan.marker one) [ one; colliding_fragment ]) = 1);
  Verdict.p "one control marker occurrence covers only one identical diagnostic"
    (List.length (Scan.orphans ~control_text:(Scan.marker one) [ one; one ]) = 1);
  let valid =
    List.find_exn diagnostics ~f:(fun diagnostic -> String.equal diagnostic.Scan.format "valid")
  in
  Verdict.p "one observed claim execution is consumed by only one matching diagnostic"
    (Option.value_map (Manifest.claim_exercises [ "valid" ] valid) ~default:false ~f:List.is_empty);
  Verdict.p "a second identical diagnostic cannot reuse the consumed claim execution"
    (Option.is_none
       (Option.bind (Manifest.claim_exercises [ "valid" ] valid) ~f:(fun remaining ->
            Manifest.claim_exercises remaining valid)));
  (* The stale-row report a scan's own [Manifest.print] writes on stderr: the difference it names
     and the direct failures it asks evidence for, over a row the synthetic source has outgrown. *)
  let extracted = List.map diagnostics ~f:Scan.marker in
  let first = List.hd_exn extracted and second = List.nth_exn extracted 1 in
  let reworded =
    Heads.marker
      ~identity:(String.make (Int.of_string Heads.marker_hex_length) '0')
      ~fragment:"reworded"
  in
  Verdict.p "a row holding the extraction in order has no difference"
    (Option.is_none (Manifest.row_difference ~registered:extracted ~extracted));
  Verdict.p "a reworded format is one marker added and one removed, with no order to report"
    (match Manifest.row_difference ~registered:(reworded :: List.tl_exn extracted) ~extracted with
    | Some { absent; no_longer; first_misplaced } ->
        List.equal String.equal absent [ first ]
        && List.equal String.equal no_longer [ reworded ]
        && Option.is_none first_misplaced
    | None -> false);
  Verdict.p "a row holding the same markers in another order names the first misplaced entry"
    (match
       Manifest.row_difference ~registered:(second :: first :: List.drop extracted 2) ~extracted
     with
    | Some { absent = []; no_longer = []; first_misplaced = Some (1, e, r) } ->
        String.equal e first && String.equal r second
    | _ -> false);
  let synthetic = "test/operations/synthetic_scan.ml" in
  let is_kind kind diagnostic = Poly.equal diagnostic.Scan.kind kind in
  let new_fail = List.find_exn diagnostics ~f:(is_kind Scan.Fail)
  and new_claim = List.find_exn diagnostics ~f:(is_kind Scan.Claim) in
  let outgrown =
    List.filter diagnostics ~f:(fun diagnostic ->
        not (phys_equal diagnostic new_fail || phys_equal diagnostic new_claim))
    |> List.map ~f:Scan.marker
  in
  Verdict.p
    "a direct failure new to the row, observed by nothing, is named for a direct-evidence entry; a \
     new claim is not"
    (List.equal String.equal
       (Manifest.unevidenced_failures ~source:synthetic ~registered:outgrown diagnostics)
       [ "synthetic_scan.ml:" ^ new_fail.Scan.identity ]);
  Verdict.p "a second occurrence of a listed direct failure is new to the row, and is named"
    (List.equal String.equal
       (Manifest.unevidenced_failures ~source:synthetic ~registered:extracted
          (diagnostics @ [ new_fail ]))
       [ "synthetic_scan.ml:" ^ new_fail.Scan.identity ]);
  Verdict.p_empty "a direct failure the row already lists asks for no new evidence"
    ~over:(List.filter diagnostics ~f:(is_kind Scan.Fail))
    (Manifest.unevidenced_failures ~source:synthetic ~registered:extracted diagnostics);
  (* gh-ocannl-1207: what counts as executing a direct failure. A control claim mapped to the
     refusal counts only together with the refusal's own line from a refused child run; either alone
     -- an accepted fixture that passed, or a refusal nothing asserted on -- does not, and neither
     does any printed line, which [Manifest.standing] does not even take. *)
  let key = "synthetic_scan.ml:" ^ new_fail.Scan.identity in
  let control = "the malformed fixture is refused" in
  let refusing_line =
    String.substr_replace_all new_fail.Scan.format ~pattern:"%s" ~with_:"fixture.ml"
  in
  (* The runs each claim made (gh-ocannl-1233): by default the control's runs are every refused run,
     as when one claim asserts on one child. *)
  let standing ?(diagnostic = new_fail) ?(direct_evidence = [ (key, control ^ ": true") ])
      ?(catalogue_only = []) ?(observed = false) ?(refused = [ refusing_line ]) ?claim_runs
      ?(rivals = [ new_fail.Scan.format ]) ?(passed_labels = [ control ]) () =
    let claim_runs = Option.value claim_runs ~default:[ (control, refused) ] in
    let claim_lines label =
      Option.value (List.Assoc.find claim_runs label ~equal:String.equal) ~default:[]
    in
    Manifest.standing ~direct_evidence ~catalogue_only ~observed ~refused ~claim_lines ~rivals
      ~passed_labels ~key diagnostic
  in
  Verdict.p "a passed control claim and the refusal's line from a refused run exercise it"
    (Poly.equal (standing ()) Manifest.Exercised);
  Verdict.p "a passed control claim alone, with no refused run printing the refusal, does not"
    (Poly.equal (standing ~refused:[] ()) Manifest.Unexercised);
  Verdict.p "a refused run printing a different refusal does not either"
    (Poly.equal (standing ~refused:[ "an unrelated refusal" ] ()) Manifest.Unexercised);
  Verdict.p "the refusal's line alone, with the mapped claim not passed, does not"
    (Poly.equal (standing ~passed_labels:[] ()) Manifest.Unexercised);
  Verdict.p
    "the refusal's line from a run ANOTHER passed claim made does not, beside the mapped claim's \
     runs"
    (Poly.equal
       (standing ~passed_labels:[ control; "a sibling claim" ]
          ~claim_runs:
            [ (control, [ "an unrelated refusal" ]); ("a sibling claim", [ refusing_line ]) ]
          ())
       Manifest.Unexercised);
  Verdict.p "while the same line from the mapped claim's own run does"
    (Poly.equal
       (standing ~passed_labels:[ control; "a sibling claim" ]
          ~claim_runs:
            [ (control, [ refusing_line ]); ("a sibling claim", [ "an unrelated refusal" ]) ]
          ())
       Manifest.Exercised);
  (* gh-ocannl-1572: a key may carry several entries, and each is consulted -- a first entry whose
     claim does not answer leaves the decision to the later ones. *)
  Verdict.p
    "a later entry under the key whose claim answers exercises it past a first that does not"
    (Poly.equal
       (standing
          ~direct_evidence:[ (key, "a sibling claim: true"); (key, control ^ ": true") ]
          ~passed_labels:[ control; "a sibling claim" ]
          ~claim_runs:
            [ (control, [ refusing_line ]); ("a sibling claim", [ "an unrelated refusal" ]) ]
          ())
       Manifest.Exercised);
  Verdict.p "while neither of two entries whose claims do not answer does"
    (Poly.equal
       (standing
          ~direct_evidence:[ (key, "a sibling claim: true"); (key, control ^ ": true") ]
          ~passed_labels:[ control; "a sibling claim" ]
          ~claim_runs:
            [
              (control, [ "an unrelated refusal" ]); ("a sibling claim", [ "an unrelated refusal" ]);
            ]
          ())
       Manifest.Unexercised);
  Verdict.p "an observation from the caught branch exercises it with no mapping"
    (Poly.equal (standing ~direct_evidence:[] ~refused:[] ~observed:true ()) Manifest.Exercised);
  (* A line belongs to the most specific format that matches it: a general refusal does not live on
     the output of a sibling whose format fixes more of the same text. *)
  let general = { new_fail with Scan.format = "keys missing from %s: %s"; identity = "general" }
  and specific =
    { new_fail with Scan.format = "keys missing from the registry: %s"; identity = "specific" }
  in
  let rivals = [ general.Scan.format; specific.Scan.format ] in
  Verdict.p "a line a more specific sibling format also matches does not exercise the general one"
    (Poly.equal
       (standing ~diagnostic:general ~rivals ~refused:[ "keys missing from the registry: k" ] ())
       Manifest.Unexercised);
  Verdict.p "the general refusal's own line still exercises it beside the specific sibling"
    (Poly.equal
       (standing ~diagnostic:general ~rivals ~refused:[ "keys missing from reference: k" ] ())
       Manifest.Exercised);
  Verdict.p "and the specific sibling owns the line both formats match"
    (Poly.equal
       (standing ~diagnostic:specific ~rivals ~refused:[ "keys missing from the registry: k" ] ())
       Manifest.Exercised);
  (* A catalogue-only key never has a mapping -- the audit below refuses that -- so whether it ran
     is read from the lines and the caught branch alone. *)
  let catalogue_only = [ (key, "unreachable") ] in
  Verdict.p "a catalogue-only refusal nothing executes stays catalogue-only"
    (Poly.equal
       (standing ~direct_evidence:[] ~catalogue_only ~refused:[] ())
       Manifest.Catalogue_only);
  Verdict.p "a catalogue-only refusal a refused child run prints is reported as executed"
    (Poly.equal
       (standing ~direct_evidence:[] ~catalogue_only ())
       Manifest.Executed_yet_catalogue_only);
  Verdict.p "and so is one its caught branch observes"
    (Poly.equal
       (standing ~direct_evidence:[] ~catalogue_only ~refused:[] ~observed:true ())
       Manifest.Executed_yet_catalogue_only);
  (* gh-ocannl-1571: the claims a new direct failure's entry can name are the ones [standing] would
     accept under it -- passed, with a run of their own printing the refusal's own line. *)
  let answering ?(passed_labels = [ control; "a sibling claim" ]) claim_runs =
    Manifest.answering_claims ~passed_labels
      ~claim_lines:(fun label ->
        Option.value (List.Assoc.find claim_runs label ~equal:String.equal) ~default:[])
      ~rivals:[ new_fail.Scan.format ] new_fail
  in
  Verdict.p "the passed claim whose own run printed the refusal answers for it, and no sibling"
    (List.equal String.equal
       (answering [ (control, [ refusing_line ]); ("a sibling claim", [ "an unrelated refusal" ]) ])
       [ control ]);
  Verdict.p_empty "a claim that printed the refusal but did not pass does not answer for it"
    ~over:[ control ]
    (answering ~passed_labels:[ "a sibling claim" ] [ (control, [ refusing_line ]) ]);
  Verdict.p
    "two passed claims that both printed it both answer, each once, in the order they passed"
    (List.equal String.equal
       (answering
          ~passed_labels:[ "a sibling claim"; control; "a sibling claim" ]
          [ (control, [ refusing_line ]); ("a sibling claim", [ refusing_line ]) ])
       [ "a sibling claim"; control ]);
  Verdict.p_all ~min:2 "and each claim it offers is one [standing] counts under an entry naming it"
    (answering [ (control, [ refusing_line ]); ("a sibling claim", [ refusing_line ]) ])
    ~f:(fun label ->
      Poly.equal
        (standing
           ~direct_evidence:[ (key, label ^ ": true") ]
           ~passed_labels:[ control; "a sibling claim" ]
           ~claim_runs:[ (control, [ refusing_line ]); ("a sibling claim", [ refusing_line ]) ]
           ())
        Manifest.Exercised);
  (* gh-ocannl-1499: the failed claim behind a marker that did not print, or none -- its claim or
     refusal did not run. A claim's marker stands for the claim its format matches, a direct
     failure's for the control claim mapped to it; one its caught branch records has none. *)
  let answer ?(diagnostic = new_fail) ?(direct_evidence = [ (key, control ^ ": true") ]) failed =
    Manifest.why_not_printed ~direct_evidence ~failed ~key diagnostic
  in
  let why ?diagnostic ?direct_evidence failed =
    Option.map (answer ?diagnostic ?direct_evidence failed) ~f:fst
  in
  let claim_label = new_claim.Scan.format in
  Verdict.p "a claim's marker whose claim failed names that claim"
    (Option.equal String.equal
       (why ~diagnostic:new_claim [ "a sibling claim"; claim_label ])
       (Some (Printf.sprintf "its claim failed: \"%s\"" claim_label)));
  Verdict.p "a claim's marker whose claim is not among the failed checks names none"
    (Option.is_none (why ~diagnostic:new_claim [ "a sibling claim"; control ]));
  Verdict.p "a direct failure's marker whose control claim failed names that claim"
    (Option.equal String.equal
       (why [ "a sibling claim"; control ])
       (Some (Printf.sprintf "the claim answering for it failed: \"%s\"" control)));
  Verdict.p
    "a direct failure's marker whose control claim did not fail, or with no control claim, names \
     none"
    (Option.is_none (why [ "a sibling claim"; claim_label ])
    && Option.is_none (why ~direct_evidence:[] [ control; claim_label ]));
  Verdict.p "a direct failure's marker names a later entry's failed claim past a first that passed"
    (Option.equal String.equal
       (why
          ~direct_evidence:[ (key, "a sibling claim: true"); (key, control ^ ": true") ]
          [ control ])
       (Some (Printf.sprintf "the claim answering for it failed: \"%s\"" control)));
  Verdict.p "and names every entry's failed claim, in table order"
    (Option.equal String.equal
       (why
          ~direct_evidence:[ (key, "a sibling claim: true"); (key, control ^ ": true") ]
          [ control; "a sibling claim" ])
       (Some
          (Printf.sprintf "the claims answering for it failed: \"a sibling claim\", \"%s\"" control)));
  (* Consumed as a multiset, as passing executions are: one failure stands behind one claim marker
     of two identical formats, while a control claim's failure stands behind every refusal it
     answers for. *)
  Verdict.p
    "a claim's marker consumes the failure it names, so a second identical claim's marker names \
     none"
    (match answer ~diagnostic:new_claim [ claim_label; "a sibling claim" ] with
    | Some (_, remaining) ->
        List.equal String.equal remaining [ "a sibling claim" ]
        && Option.is_none (why ~diagnostic:new_claim remaining)
    | None -> false);
  Verdict.p "while two identical claims' markers both name a failure when both claims failed"
    (match answer ~diagnostic:new_claim [ claim_label; claim_label ] with
    | Some (_, remaining) -> Option.is_some (why ~diagnostic:new_claim remaining)
    | None -> false);
  Verdict.p "a direct failure's marker leaves its control claim's failure for the next refusal"
    (match answer [ control ] with
    | Some (_, remaining) -> List.equal String.equal remaining [ control ]
    | None -> false);
  (* gh-ocannl-1840: several entries under one key are meaningful (gh-ocannl-1572); the same key and
     claim twice is a slip, named once however often it repeats. *)
  let sibling = "a sibling claim: true" and own = control ^ ": true" in
  Verdict.p_empty "entries under one key naming different claims repeat no pair"
    ~over:[ (key, own); (key, sibling) ]
    (Manifest.repeated_pairs [ (key, own); (key, sibling) ]);
  Verdict.p "an exact pair written twice is named, once, however often it repeats"
    (Poly.equal
       (Manifest.repeated_pairs [ (key, own); (key, sibling); (key, own); (key, own) ])
       [ (key, own) ]);
  Verdict.p "catalogue-only entries with different reasons still repeat their key once"
    (Poly.equal (Manifest.repeated_catalogue_keys [ (key, own); (key, sibling) ]) [ key ]);
  let manifest = [ "b.ml"; "a.ml"; "c.ml" ] in
  Verdict.p "a manifest source missing from the argument list is named as uncatalogued"
    (Poly.equal (catalogue_mismatch ~manifest ~catalogued:[ "c.ml"; "a.ml" ]) ([ "b.ml" ], [], []));
  Verdict.p "an argument-list source outside the manifest is named as extra"
    (Poly.equal
       (catalogue_mismatch ~manifest ~catalogued:[ "a.ml"; "d.ml"; "b.ml"; "c.ml" ])
       ([], [ "d.ml" ], []));
  Verdict.p "a source catalogued twice is a mismatch, not a match"
    (Poly.equal
       (catalogue_mismatch ~manifest ~catalogued:[ "a.ml"; "b.ml"; "c.ml"; "a.ml" ])
       ([], [ "a.ml" ], []));
  Verdict.p "a manifest row repeated is a mismatch even where the argument list repeats it too"
    (Poly.equal
       (catalogue_mismatch ~manifest:("a.ml" :: manifest)
          ~catalogued:[ "a.ml"; "b.ml"; "c.ml"; "a.ml" ])
       ([], [ "a.ml" ], [ "a.ml" ]));
  Verdict.p "the same sources in another order match"
    (Poly.equal (catalogue_mismatch ~manifest ~catalogued:[ "c.ml"; "a.ml"; "b.ml" ]) ([], [], []));
  let arguments = Array.to_list (Array.subo Stdlib.Sys.argv ~pos:1) in
  let rec pairs = function
    | source :: control :: rest -> (source, control) :: pairs rest
    | [] -> []
    | [ dangling ] ->
        Verdict.fail (Printf.sprintf "scanner source %s has no assigned control golden" dangling);
        []
  in
  let pairs = pairs arguments in
  let uncatalogued, extra, repeated =
    catalogue_mismatch ~manifest:Manifest.sources
      ~catalogued:(List.map pairs ~f:(fun (source, _) -> "test/operations/" ^ source))
  in
  List.iter uncatalogued ~f:(fun source ->
      eprintf
        "%s: in Refusal_control_manifest.sources but not catalogued -- add it and its control \
         goldens to the refusal_control_scan_cases stanza in test/operations/dune (not part of the \
         golden)\n"
        source);
  List.iter extra ~f:(fun source ->
      eprintf
        "%s: catalogued by the refusal_control_scan_cases stanza %s (not part of the golden)\n"
        source
        (if List.mem Manifest.sources source ~equal:String.equal then "more than once"
         else "but absent from Refusal_control_manifest.sources"));
  List.iter repeated ~f:(fun source ->
      eprintf
        "%s: has more than one row in `raw_entries` in test/support/refusal_control_manifest.ml \
         (not part of the golden)\n"
        source);
  Verdict.p_empty
    "the stanza's scanner sources are exactly Refusal_control_manifest.sources, each once"
    ~over:Manifest.sources
    (uncatalogued @ extra @ repeated);
  let sources =
    List.map pairs ~f:(fun (source, control) -> (source, control, In_channel.read_all source))
  in
  audit_wrappers (List.map sources ~f:(fun (source, _, content) -> (source, content)));
  printf "\nScanner refusal formats and the permanent control suite assigned to their source:\n";
  let catalogued = Hashtbl.create (module String) in
  sources
  |> List.iter ~f:(fun (source, control, content) ->
      let controls = String.split control ~on:',' in
      let control_text = controls |> List.map ~f:In_channel.read_all |> String.concat ~sep:"\n" in
      let diagnostics = Scan.diagnostics content in
      let extracted = List.map diagnostics ~f:Scan.marker in
      let source_key = "test/operations/" ^ source in
      let coverage = Scan.coverage ~control_text diagnostics in
      Hashtbl.set catalogued ~key:source_key ~data:diagnostics;
      let registered = Manifest.markers source_key in
      let row_holds = List.equal String.equal extracted registered in
      Verdict.p
        (Printf.sprintf "%s has exactly the explicitly assigned refusal controls" source)
        row_holds;
      (* A reworded format changes its marker: name both sides of the difference and the row to
         paste, so the author never has to recover a digest from another failure line. *)
      Option.iter
        (Manifest.row_difference ~registered ~extracted)
        ~f:(Manifest.eprint_row_difference ~source diagnostics);
      List.iter2_exn diagnostics coverage ~f:(fun diagnostic covered ->
          Verdict.p
            (Printf.sprintf "%s: %s (%s) is catalogued beside %s" source (Scan.marker diagnostic)
               (match diagnostic.Scan.kind with
               | Scan.Fail -> "direct failure"
               | Scan.Claim -> "claim")
               (String.concat ~sep:", " controls))
            covered));
  let stale = Manifest.stale_classifications ~diagnostics_of:(Hashtbl.find catalogued) in
  List.iter stale ~f:(fun key ->
      eprintf
        "%s: `raw_direct_evidence` or `raw_catalogue_only` key answers to no current \
         direct-failure diagnostic of its source; re-key it from the row difference above \
         (tools/refusal-manifest-sync.sh does where the rewording pairs it) or drop it (not part \
         of the golden)\n"
        (Option.value (String.chop_prefix key ~prefix:"test/operations/") ~default:key));
  Verdict.p_empty
    "every `raw_direct_evidence` and `raw_catalogue_only` key names a current direct failure of a \
     catalogued scanner source"
    ~over:(Manifest.direct_evidence @ Manifest.catalogue_only)
    stale;
  List.iter Manifest.doubly_classified
    ~f:
      (eprintf
         "%s: in both `raw_direct_evidence` and `raw_catalogue_only` (not part of the golden)\n");
  Verdict.p_empty
    "no direct failure is both answered by a control and catalogued as answered by none"
    ~over:Manifest.direct_evidence Manifest.doubly_classified;
  List.iter Manifest.repeated_evidence ~f:(fun (key, claim) ->
      eprintf
        "%s: its `raw_direct_evidence` entry naming %S is written more than once; drop the copy \
         (not part of the golden)\n"
        (Option.value (String.chop_prefix key ~prefix:"test/operations/") ~default:key)
        claim);
  Verdict.p_empty "no `raw_direct_evidence` entry repeats another's key and claim"
    ~over:Manifest.direct_evidence Manifest.repeated_evidence;
  let repeated = Manifest.repeated_catalogue_keys Manifest.catalogue_only in
  List.iter repeated ~f:(fun key ->
      eprintf
        "%s: its `raw_catalogue_only` key is written more than once; drop the copy (not part of \
         the golden)\n"
        (Option.value (String.chop_prefix key ~prefix:"test/operations/") ~default:key));
  Verdict.p_empty "no `raw_catalogue_only` entry repeats another's key"
    ~over:Manifest.catalogue_only repeated

(* Which callees refuse is judged against the claim forms [Verdict.Claims] declares, read from its
   source, so the judgment cannot lag the module. The mutations below edit that same source: a
   combinator added to [Claims] that the lists do not judge, and a judged one [Claims] dropped, each
   turn the comparison red. *)
let () =
  let verdict_source = In_channel.read_all "../support/verdict.ml" in
  let mismatch source =
    Option.map (Test_scan.Verdict_callee.claims_members source) ~f:(fun members ->
        Scan.claims_mismatch ~members)
  in
  let members = Option.value_exn (Test_scan.Verdict_callee.claims_members verdict_source) in
  let live = Scan.claims_mismatch ~members in
  List.iter live.unjudged ~f:(fun name ->
      eprintf
        "Verdict.Claims.%s: judged by neither `refusing_claims` nor `non_refusing_claims` in \
         test/support/refusal_control_scan.ml (not part of the golden)\n"
        name);
  List.iter live.not_members ~f:(fun name ->
      eprintf
        "%s: judged in test/support/refusal_control_scan.ml but not a member of Verdict.Claims, or \
         judged twice (not part of the golden)\n"
        name);
  Verdict.p_empty
    "every Verdict.Claims member is judged refusing or not, once, and every judged name is a member"
    ~over:members
    (live.unjudged @ live.not_members);
  Verdict.p_all ~min:3
    "the paired, formatted-paired and pairwise-distinct claims refuse through their label"
    [ "pf_all2"; "pass_fail_all2"; "p_pairwise_distinct" ]
    ~f:(List.mem Scan.refusal_callees ~equal:String.equal);
  let edit ~pattern ~with_ =
    let edited = String.substr_replace_first verdict_source ~pattern ~with_ in
    Option.some_if (not (String.equal edited verdict_source)) edited
  in
  let member_line = "  let pf_all2 = pf_all2\n" in
  Verdict.p "a combinator Verdict.Claims gains that neither list judges is named as unjudged"
    (match
       Option.bind
         (edit ~pattern:member_line ~with_:(member_line ^ "  let p_new = p\n"))
         ~f:mismatch
     with
    | Some { unjudged = [ "p_new" ]; not_members = [] } -> true
    | _ -> false);
  Verdict.p "a judged combinator Verdict.Claims no longer binds is named as not a member"
    (match Option.bind (edit ~pattern:member_line ~with_:"") ~f:mismatch with
    | Some { unjudged = []; not_members = [ "pf_all2" ] } -> true
    | _ -> false);
  Verdict.p "a Claims item other than a plain binding is unreadable, never assumed judged"
    (match
       Option.bind
         (edit ~pattern:member_line ~with_:(member_line ^ "  include struct end\n"))
         ~f:mismatch
     with
    | Some { unjudged = [ unreadable ]; not_members = [] } ->
        String.is_prefix unreadable ~prefix:"<unreadable item"
    | _ -> false);
  Verdict.p "a Verdict source declaring no Claims structure is refused, not read as empty"
    (Option.is_none
       (Option.bind
          (edit ~pattern:"module Claims = struct" ~with_:"module Other = struct")
          ~f:mismatch))

(* gh-ocannl-1840: tools/mutation-run.sh reads the section printer's fixed text from
   [Refusal_section_heads]'s source, one line [let <name> = "<text>"] per value with no double quote
   or backslash in the text. Each compiled value is held to that line, so a binding the formatter
   wraps, an escape, or a second binding of a name refuses here, not only at the runner's
   startup. *)
let () =
  let module Heads = Test_scan.Refusal_section_heads in
  let source = In_channel.read_all "../support/refusal_section_heads.ml" in
  let values =
    [
      ("marker_indent", Heads.marker_indent);
      ("marker_prefix", Heads.marker_prefix);
      ("marker_hex_chars", Heads.marker_hex_chars);
      ("marker_hex_length", Heads.marker_hex_length);
      ("marker_separator", Heads.marker_separator);
      ("closing_row", Heads.closing_row);
      ("not_printed_head", Heads.not_printed_head);
      ("offer_head", Heads.offer_head);
      ("offer_answered_by", Heads.offer_answered_by);
    ]
  in
  let one_line source (name, value) =
    let binds line = String.is_prefix (String.lstrip line) ~prefix:("let " ^ name ^ " ") in
    (not (String.exists value ~f:(fun c -> Char.equal c '"' || Char.equal c '\\')))
    && List.equal String.equal
         (List.filter (String.split_lines source) ~f:binds)
         [ Printf.sprintf "let %s = \"%s\"" name value ]
  in
  Verdict.p_all ~min:4
    "each section head is bound once, on one line holding its compiled value verbatim, with no \
     quote or backslash in it"
    values ~f:(one_line source);
  let closing = ("closing_row", Heads.closing_row) in
  let line = Printf.sprintf "let closing_row = \"%s\"" Heads.closing_row in
  Verdict.p_none ~min:3 "a head wrapped onto two lines, bound twice, or holding an escape is not"
    [
      (source, ("closing_row", "a \\ b"));
      ( String.substr_replace_first source ~pattern:line
          ~with_:(Printf.sprintf "let closing_row =\n  \"%s\"" Heads.closing_row),
        closing );
      (source ^ line ^ "\n", closing);
    ]
    ~f:(fun (source, value) -> one_line source value)

(* gh-ocannl-1540: each diagnostic's site -- its module and value binding path, each binding's
   ordinal among same-named siblings, and the call's ordinal among same-kind calls in that scope --
   survives rewording and computed reasons, and tells identical text at distinct sites apart. *)
let () =
  let open Verdict.Claims in
  (* The Extra control in gh-ocannl-2357 changed its claim while keeping its binding and call. *)
  let sites source = List.map (Scan.diagnostics source) ~f:(fun d -> d.Scan.site) in
  let claim label = Printf.sprintf "let control () = Verdict.p %S ok" label in
  let extra = "the module map reads each module's agreement gate, negated or not" in
  p "rewording the Extra control preserves its one diagnostic site"
    (match
       (sites (claim (extra ^ ", and no alias stands for any library")), sites (claim extra))
     with
    | [ old_site ], [ new_site ] -> Poly.equal old_site new_site
    | _ -> false);
  let check argument =
    Printf.sprintf "let unify_dim c = fail (%s); fail \"later failure\"" argument
  in
  let reason = {|if c then "different bases" else "different sizes"|} in
  p "a computed reason still occupies its call position before the next failure"
    (match (sites (check {|"different bases"|}), sites (check reason)) with
    | [ first; later ], [ surviving ] ->
        (not (Poly.equal first later)) && Poly.equal later surviving
    | _ -> false);
  p "a literal format taking either conditional reason retains the original refusal site"
    (match
       ( sites (check {|"different bases"|}),
         sites (check ("Printf.sprintf \"axis: %s\" (" ^ reason ^ ")")) )
     with
    | [ first; later ], [ formatted; following ] ->
        Poly.equal first formatted && Poly.equal later following
    | _ -> false);
  let scoped =
    {ocaml|module A = struct
  let check () = let inner () = fail "same" in fail "same"; fail "same"
  let () = fail "same"
  let () = fail "same"
end
module B = struct let check () = fail "same" end|ocaml}
  in
  p "identical refusal text at six nested, repeated, and anonymous sites has six addresses"
    (let addresses = sites scoped in
     List.length addresses = 6 && not (List.contains_dup addresses ~compare:Poly.compare));
  (* Uniqueness alone would pass if the two [let () =] bindings shared an ordinal and only the call
     ordinal told them apart: pin every address, so each anonymous binding has its own ordinal and
     each holds its scope's first call. *)
  p "the six addresses are each binding's own ordinal and call ordinal"
    (let module_ name = (Scan.Module (Some name), 1) in
     let value name ordinal = (Scan.Value name, ordinal) in
     let at bindings occurrence = { Scan.bindings; call_kind = Scan.Fail; occurrence } in
     let check = value (Some "check") 1 in
     Poly.equal (sites scoped)
       [
         at [ module_ "A"; check; value (Some "inner") 1 ] 1;
         at [ module_ "A"; check ] 1;
         at [ module_ "A"; check ] 2;
         at [ module_ "A"; value None 1 ] 1;
         at [ module_ "A"; value None 2 ] 1;
         at [ module_ "B"; check ] 1;
       ]);
  let operands =
    {|let control () =
  let* costs = fail "operand failure" and* plan = fail "second operand failure" in
  fail "continuation failure"|}
  in
  p "a binding operator's operands are their patterns' bindings and its continuation is not"
    (let control = (Scan.Value (Some "control"), 1) in
     match sites operands with
     | [ costs; plan; continuation ] ->
         Poly.equal costs.bindings [ control; (Scan.Value (Some "costs"), 1) ]
         && Poly.equal plan.bindings [ control; (Scan.Value (Some "plan"), 1) ]
         && Poly.equal continuation.bindings [ control ]
         && continuation.occurrence = 1
     | _ -> false);
  let functor_source =
    {|let before () = fail "before the functor"
module Make (X : sig end) = struct let check () = fail "functor failure" end
let after () = fail "after the functor"
|}
  in
  let included = functor_source ^ "include Make (struct end)\n" in
  let formats source = List.map (Scan.diagnostics source) ~f:(fun d -> d.Scan.format) in
  let site_of source format =
    List.find_map (Scan.diagnostics source) ~f:(fun d ->
        Option.some_if (String.equal d.Scan.format format) d.Scan.site)
  in
  p "a functor inlined at its include keeps its own site and its extraction order"
    (Poly.equal (formats included) [ "before the functor"; "after the functor"; "functor failure" ]
    && Poly.equal (site_of included "functor failure") (site_of functor_source "functor failure")
    && Option.value_map (site_of included "functor failure") ~default:false ~f:(fun site ->
        Poly.equal site.bindings [ (Scan.Module (Some "Make"), 1); (Scan.Value (Some "check"), 1) ])
    );
  let nested =
    {|let control () =
  let inner () = fail "nested failure" in
  let module Local = struct let check () = fail "local module failure" end in
  Verdict.p "positive" ok|}
  in
  let unrelated = "let unrelated () = fail \"earlier failure\"\n" in
  p "an unrelated earlier binding leaves every site in a nested control unchanged"
    (match sites (unrelated ^ nested) with
    | _ :: later -> List.length later = 3 && Poly.equal later (sites nested)
    | [] -> false);
  p "only the local module's definition belongs to its scope"
    (match sites nested with
    | [ inner; local; body ] ->
        let control = (Scan.Value (Some "control"), 1) in
        Poly.equal inner.bindings [ control; (Scan.Value (Some "inner"), 1) ]
        && Poly.equal local.bindings
             [ control; (Scan.Module (Some "Local"), 1); (Scan.Value (Some "check"), 1) ]
        && Poly.equal body.bindings [ control ]
    | _ -> false);
  p "a preceding failure leaves a claim at its own distinct site"
    (match
       ( sites (claim extra),
         sites ("let control () = fail \"stop\"; Verdict.p " ^ Printf.sprintf "%S" extra ^ " ok") )
     with
    | [ original ], [ failure; following ] ->
        (not (Poly.equal failure original)) && Poly.equal following original
    | _ -> false)
