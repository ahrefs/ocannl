(* tools/refusal-manifest-sync.sh's engine (gh-ocannl-1429) on a manifest and scanners the
   repository does not have to contain: what a rewording determines is rewritten, what it does not
   is left unresolved, and the text reader agrees with the compiled tables of the real manifest. *)

open Base
open Stdio
open Verdict.Claims
module Sync = Test_scan.Refusal_manifest_sync
module Scan = Test_scan.Refusal_control_scan
module Manifest = Test_scan.Refusal_control_manifest

let markers source = List.map (Scan.diagnostics source) ~f:Scan.marker

(* A synthetic scanner before and after a rewording of its second direct failure and of the control
   claim the evidence entry names; the first failure and the last claim keep their wording. *)
let before =
  {ocaml|
let check name ok =
  if not ok then Verdict.fail (Printf.sprintf "%s keeps the first refusal" name);
  Verdict.fail "the second refusal reads the old way";
  Verdict.p "the malformed tree is refused" ok;
  Verdict.p "the last claim keeps its words" ok
|ocaml}

let after =
  {ocaml|
let check name ok =
  if not ok then Verdict.fail (Printf.sprintf "%s keeps the first refusal" name);
  Verdict.fail "the second refusal reads a new way";
  Verdict.p "a malformed tree is refused" ok;
  Verdict.p "the last claim keeps its words" ok
|ocaml}

let identity_of source format =
  List.find_map_exn (Scan.diagnostics source) ~f:(fun d ->
      Option.some_if (String.equal d.Scan.format format) d.Scan.identity)

let quote = Sync.quote

(* A manifest text in the real one's layout, with [rows], [evidence] and [catalogue] entries. *)
let manifest ~rows ~evidence ~catalogue =
  let entries entries =
    String.concat
      (List.map entries ~f:(fun (key, value) ->
           Printf.sprintf "    ( %s,\n      %s );\n" (quote key) (quote value)))
  in
  String.concat
    [
      "open Base\n\nlet raw_entries =\n  [\n";
      String.concat
        (List.map rows ~f:(fun (source, markers) ->
             Printf.sprintf "    ( %s,\n      [\n%s      ] );\n" (quote source)
               (String.concat
                  (List.map markers ~f:(fun m -> Printf.sprintf "        %s;\n" (quote m))))));
      "  ]\n\nlet raw_direct_evidence =\n  [\n";
      entries evidence;
      "  ]\n\nlet raw_catalogue_only : (string * string) list =\n  [\n";
      entries catalogue;
      "  ]\n";
    ]

let () =
  (* [align]: kept elements anchor the comparison; equal-length runs between them pair in order,
     unequal ones pair nothing. *)
  let align before after = Sync.align ~equal:String.equal ~before ~after in
  p "a list aligned with itself pairs, drops and inserts nothing"
    (Poly.equal (align [ "a"; "b"; "c" ] [ "a"; "b"; "c" ]) ([], [], []));
  p "an element replaced between two kept ones pairs with its replacement"
    (Poly.equal (align [ "a"; "b"; "c" ] [ "a"; "B"; "c" ]) ([ ("b", "B") ], [], []));
  p "two adjacent replacements pair in order"
    (Poly.equal
       (align [ "a"; "b"; "c"; "d" ] [ "a"; "B"; "C"; "d" ])
       ([ ("b", "B"); ("c", "C") ], [], []));
  p "a replacement beside an insertion pairs nothing: which replaced which is not determined"
    (Poly.equal (align [ "a"; "b"; "c" ] [ "a"; "B"; "x"; "c" ]) ([], [ "b" ], [ "B"; "x" ]));
  p "a replacement at either end still pairs"
    (Poly.equal (align [ "a"; "b"; "c" ] [ "A"; "b"; "C" ]) ([ ("a", "A"); ("c", "C") ], [], []));
  (* An old marker outside the owner's grammar cannot provide a key or golden swap. Neither a
     one-for-one replacement nor a deletion may quietly lose that identity. *)
  let malformed = "a malformed old marker" in
  let malformed_manifest =
    manifest ~rows:[ ("synthetic_scan.ml", [ malformed ]) ] ~evidence:[] ~catalogue:[]
  in
  p_all ~min:2 "a paired or dropped malformed marker is reported as an unresolved hand edit"
    [ {ocaml|Verdict.fail "a new refusal"|ocaml}; "" ] ~f:(fun source ->
      let diagnostics = Scan.diagnostics source in
      let plan =
        Sync.plan ~text:malformed_manifest ~renamed_claims:[]
          ~diagnostics_of:(fun _ -> Some diagnostics)
          ()
      in
      (not (List.is_empty plan.edits))
      && List.is_empty plan.markers
      && List.exists plan.unresolved ~f:(fun message ->
          String.is_substring message ~substring:malformed
          && String.is_substring message ~substring:"not a marker of the current grammar"));
  (* [plan] over a synthetic manifest whose row is [before]'s extraction. *)
  let second_before = identity_of before "the second refusal reads the old way"
  and second_after = identity_of after "the second refusal reads a new way"
  and first = identity_of before "%s keeps the first refusal" in
  let text =
    manifest
      ~rows:[ ("synthetic_scan.ml", markers before) ]
      ~evidence:
        [
          ("synthetic_scan.ml:" ^ second_before, "the malformed tree is refused: true");
          ("synthetic_scan.ml:" ^ first, "the last claim keeps its words: true");
        ]
      ~catalogue:[]
  in
  let diagnostics_of source =
    Option.some_if (String.equal source "synthetic_scan.ml") (Scan.diagnostics after)
  in
  let plan = Sync.plan ~text ~diagnostics_of ~renamed_claims:[] () in
  p_empty "a rewording the row pairs one for one leaves nothing unresolved" ~over:plan.changes
    plan.unresolved;
  let synced = Sync.read_tables (Sync.apply text plan.edits) in
  p "the rewritten row is the new extraction, in order"
    (match synced.rows with
    | [ { source = "synthetic_scan.ml"; markers = row; _ } ] ->
        List.equal String.equal row (markers after)
    | _ -> false);
  p "the reworded direct failure's evidence key follows it, its unchanged sibling's stays"
    (List.equal String.equal
       (List.map synced.direct_evidence ~f:(fun e -> e.key.value))
       [ "synthetic_scan.ml:" ^ second_after; "synthetic_scan.ml:" ^ first ]);
  p "the reworded control claim's label follows it, an unchanged claim's stays"
    (List.equal String.equal
       (List.map synced.direct_evidence ~f:(fun e -> e.value.value))
       [ "a malformed tree is refused: true"; "the last claim keeps its words: true" ]);
  p_empty "a synced manifest plans nothing more" ~over:plan.edits
    (Sync.plan ~text:(Sync.apply text plan.edits) ~diagnostics_of ~renamed_claims:[] ()).edits;
  p "the plan names the row, the re-key and the relabel"
    (match plan.changes with
    | [ Row { source = "synthetic_scan.ml"; added; removed }; Rekeyed _; Relabeled _ ] ->
        List.length added = 2 && List.length removed = 2
    | _ -> false);
  (* The goldens: each replaced marker swapped, each reworded claim's row relabeled, nothing
     else. *)
  let golden_before =
    String.concat ~sep:"\n"
      ([ "the malformed tree is refused: true"; "the malformed tree is refused but not here: true" ]
      @ List.map (markers before) ~f:(fun m -> "  " ^ m)
      @ [ Test_scan.Refusal_section_heads.closing_row; "" ])
  in
  let golden_after =
    String.concat ~sep:"\n"
      ([ "a malformed tree is refused: true"; "the malformed tree is refused but not here: true" ]
      @ List.map (markers after) ~f:(fun m -> "  " ^ m)
      @ [ Test_scan.Refusal_section_heads.closing_row; "" ])
  in
  p "a golden's replaced markers and reworded claim rows are rewritten, and nothing else"
    (String.equal (Sync.rewrite_golden plan golden_before) golden_after);
  p "a golden holding none of them is unchanged"
    (String.equal (Sync.rewrite_golden plan "unrelated: true\n") "unrelated: true\n");
  (* What a rewording does not determine stays a hand edit. *)
  let unresolved ~after ?(evidence = []) ?(catalogue = []) () =
    let diagnostics_of source =
      Option.some_if (String.equal source "synthetic_scan.ml") (Scan.diagnostics after)
    in
    let text = manifest ~rows:[ ("synthetic_scan.ml", markers before) ] ~evidence ~catalogue in
    (Sync.plan ~text ~diagnostics_of ~renamed_claims:[] ()).unresolved
  in
  let inserted =
    String.substr_replace_first after ~pattern:"  Verdict.p \"a malformed"
      ~with_:"  Verdict.fail \"an inserted refusal\";\n  Verdict.p \"a malformed"
  in
  p "a key whose failure was reworded beside an insertion is unresolved, not guessed"
    (List.length
       (unresolved ~after:inserted
          ~catalogue:[ ("synthetic_scan.ml:" ^ second_before, "reason") ]
          ())
    = 1);
  let into_claim =
    String.substr_replace_first after ~pattern:"Verdict.fail \"the second refusal reads a new way\""
      ~with_:"Verdict.p \"the second refusal reads a new way\" ok"
  in
  p "a direct failure reworded into a claim leaves its key unresolved"
    (List.length
       (unresolved ~after:into_claim
          ~evidence:[ ("synthetic_scan.ml:" ^ second_before, "x: true") ]
          ())
    = 1);
  let same_words =
    String.substr_replace_first before
      ~pattern:"Verdict.fail \"the second refusal reads the old way\""
      ~with_:"Verdict.p \"the second refusal reads the old way\" ok"
  in
  p "a direct failure turned into a claim of the same words leaves its key unresolved"
    (List.length
       (unresolved ~after:same_words
          ~evidence:[ ("synthetic_scan.ml:" ^ second_before, "x: true") ]
          ())
    = 1);
  let formatted =
    String.substr_replace_first after ~pattern:"Verdict.p \"a malformed tree is refused\" ok"
      ~with_:"Verdict.pf \"a malformed %s is refused\" name ok"
  in
  p "a control claim reworded into a format with substitutions leaves its label unresolved"
    (List.length
       (unresolved ~after:formatted
          ~evidence:[ ("synthetic_scan.ml:" ^ first, "the malformed tree is refused: true") ]
          ())
    = 1);
  p "a key that answers to no current failure and no rewording is unresolved"
    (List.length
       (unresolved ~after:before
          ~evidence:[ ("synthetic_scan.ml:00000000000000000000000000000000", "x: true") ]
          ())
    = 1);
  (* A control claim outside the rows, reworded in its own file: [claim_renames] pairs it. *)
  let renamed_claims, unpaired_claims = Sync.claim_renames ~before ~after in
  p "a control file's reworded claim is paired old to new, its unchanged one is not"
    (Poly.equal renamed_claims [ ("the malformed tree is refused", "a malformed tree is refused") ]);
  p_empty "and a one-for-one rewording leaves no old claim unpaired" ~over:renamed_claims
    unpaired_claims;
  let outside =
    manifest
      ~rows:[ ("synthetic_scan.ml", markers after) ]
      ~evidence:[ ("synthetic_scan.ml:" ^ first, "the malformed tree is refused: true") ]
      ~catalogue:[]
  in
  let outside_plan = Sync.plan ~text:outside ~diagnostics_of ~renamed_claims () in
  (* Not followed by text: the same label may back another scanner's evidence from another file. *)
  p
    "an evidence label naming a claim reworded outside the scanner sources is unresolved, with the \
     new text as its hint"
    (match outside_plan.unresolved with
    | [ message ] -> String.is_substring message ~substring:"a malformed tree is refused"
    | _ -> false);
  let outside_evidence = (Sync.read_tables outside).direct_evidence in
  p_empty "and is not relabeled" ~over:outside_evidence outside_plan.edits;
  (* The same control file with a claim inserted beside the rewording: nothing pairs the old claim,
     so the label naming it is unresolved rather than left stale behind "nothing to sync". *)
  let beside =
    String.substr_replace_first after ~pattern:"  Verdict.p \"a malformed"
      ~with_:"  Verdict.p \"an inserted claim\" ok;\n  Verdict.p \"a malformed"
  in
  let renamed_claims, unpaired_claims = Sync.claim_renames ~before ~after:beside in
  let beside_plan = Sync.plan ~text:outside ~diagnostics_of ~renamed_claims ~unpaired_claims () in
  p "a control file's claim reworded beside an insertion leaves the label naming it unresolved"
    (List.length beside_plan.unresolved = 1);
  p_empty "and relabels nothing" ~over:outside_evidence beside_plan.edits;
  (* One format at two sites, its occurrences reworded differently: no single successor. *)
  let twice =
    {ocaml|
let check () =
  Verdict.fail "a refusal at two sites";
  Verdict.fail "a refusal at two sites"
|ocaml}
  in
  let twice_after =
    {ocaml|
let check () =
  Verdict.fail "a refusal at the first site";
  Verdict.fail "a refusal at the second site"
|ocaml}
  in
  let twice_key = "synthetic_scan.ml:" ^ identity_of twice "a refusal at two sites" in
  let twice_text =
    manifest
      ~rows:[ ("synthetic_scan.ml", markers twice) ]
      ~evidence:[ (twice_key, "x: true") ]
      ~catalogue:[]
  in
  let twice_plan =
    Sync.plan ~text:twice_text
      ~diagnostics_of:(fun _ -> Some (Scan.diagnostics twice_after))
      ~renamed_claims:[] ()
  in
  p "a key whose format's two sites were reworded differently is unresolved, as is its marker"
    (List.length twice_plan.unresolved = 2);
  p_none ~min:1 "and no entry is re-keyed to either successor (the row is still rewritten)"
    twice_plan.changes ~f:(function
    | Sync.Rekeyed _ -> true
    | Row _ | Relabeled _ -> false);
  p "and no golden swaps its marker for either successor"
    (let golden = String.concat (List.map (markers twice) ~f:(fun m -> m ^ "\n")) in
     String.equal (Sync.rewrite_golden twice_plan golden) golden);
  (* One site of a claim reworded while the same claim survives at another: the label still names
     the surviving site, so nothing is relabeled or swapped, and the row's reading is unresolved. *)
  let two_sites =
    {ocaml|
let check ok =
  Verdict.fail "a refusal that stays";
  Verdict.p "the malformed tree is refused" ok;
  Verdict.p "the malformed tree is refused" ok
|ocaml}
  in
  let one_site_reworded =
    String.substr_replace_first two_sites ~pattern:"the malformed tree is refused\" ok;"
      ~with_:"a malformed tree is refused\" ok;"
  in
  let survivor_text =
    manifest
      ~rows:[ ("synthetic_scan.ml", markers two_sites) ]
      ~evidence:
        [
          ( "synthetic_scan.ml:" ^ identity_of two_sites "a refusal that stays",
            "the malformed tree is refused: true" );
        ]
      ~catalogue:[]
  in
  let survivor_plan =
    Sync.plan ~text:survivor_text
      ~diagnostics_of:(fun _ -> Some (Scan.diagnostics one_site_reworded))
      ~renamed_claims:[] ()
  in
  p "a claim reworded at one site while it survives at another is unresolved"
    (List.length survivor_plan.unresolved = 1);
  p_none ~min:1 "and no evidence label follows it (the row is still rewritten)"
    survivor_plan.changes ~f:(function
    | Sync.Relabeled _ -> true
    | Row _ | Rekeyed _ -> false);
  p_empty "nor does a control file's rename of it: the label names the surviving site"
    ~over:(Scan.diagnostics two_sites)
    (fst (Sync.claim_renames ~before:two_sites ~after:one_site_reworded));
  p_all ~min:2 "a control file deleted since the base leaves every old claim unpaired"
    (List.filter (Scan.diagnostics before) ~f:(fun d -> Poly.equal d.Scan.kind Scan.Claim))
    ~f:(fun d ->
      List.mem (snd (Sync.claim_renames ~before ~after:"")) d.Scan.format ~equal:String.equal);
  (* A formatted control claim reworded: the evidence label is what it RENDERED, no format's
     identity, so it is matched against the retired format and left a hand edit. *)
  let formatted_before =
    {ocaml|
let check name ok = Verdict.pf "the %s tree is refused" name ok
|ocaml}
  in
  let formatted_after =
    {ocaml|
let check name ok = Verdict.pf "a %s tree is refused" name ok
|ocaml}
  in
  let renamed_claims, unpaired_claims =
    Sync.claim_renames ~before:formatted_before ~after:formatted_after
  in
  let rendered_plan = Sync.plan ~text:outside ~diagnostics_of ~renamed_claims ~unpaired_claims () in
  p "an evidence label a reworded formatted claim rendered is unresolved, not left stale"
    (List.length rendered_plan.unresolved = 1);
  p_empty "and is not rewritten" ~over:outside_evidence rendered_plan.edits;
  (* A claim the row leaves unpaired -- reworded beside an inserted failure -- is not renamed by the
     claims-only pairing of the same source, which never sees the failure. *)
  let beside_failure =
    String.substr_replace_first after ~pattern:"  Verdict.p \"a malformed"
      ~with_:"  Verdict.fail \"an inserted refusal\";\n  Verdict.p \"a malformed"
  in
  let renamed_claims, unpaired_claims = Sync.claim_renames ~before ~after:beside_failure in
  p "the claims-only pairing alone does pair the reworded claim" (List.length renamed_claims = 1);
  let row_text =
    manifest
      ~rows:[ ("synthetic_scan.ml", markers before) ]
      ~evidence:[ ("synthetic_scan.ml:" ^ first, "the malformed tree is refused: true") ]
      ~catalogue:[]
  in
  let row_plan =
    Sync.plan ~text:row_text
      ~diagnostics_of:(fun _ -> Some (Scan.diagnostics beside_failure))
      ~renamed_claims ~unpaired_claims ()
  in
  p_none ~min:1 "but the row's alignment outranks it: the evidence label is not relabeled"
    row_plan.changes ~f:(function
    | Sync.Relabeled _ -> true
    | Row _ | Rekeyed _ -> false);
  p "and the label naming it is unresolved"
    (List.exists row_plan.unresolved ~f:(String.is_substring ~substring:"nothing pairs it"));
  (* Two claims that only swap places: the one the alignment drops still occurs, so nothing is
     unpaired. *)
  let swapped =
    {ocaml|
let check ok =
  Verdict.p "the last claim keeps its words" ok;
  Verdict.p "the malformed tree is refused" ok
|ocaml}
  and in_order =
    {ocaml|
let check ok =
  Verdict.p "the malformed tree is refused" ok;
  Verdict.p "the last claim keeps its words" ok
|ocaml}
  in
  p_empty "two claims that only swap places leave nothing unpaired"
    ~over:(Scan.diagnostics in_order)
    (snd (Sync.claim_renames ~before:in_order ~after:swapped));
  (* A claim two scanner sources share, reworded in one: a relabel or golden swap by text would move
     the other's too. *)
  let other_scan = {ocaml|
let check ok = Verdict.p "the malformed tree is refused" ok
|ocaml} in
  let shared_text =
    manifest
      ~rows:[ ("synthetic_scan.ml", markers before); ("other_scan.ml", markers other_scan) ]
      ~evidence:[ ("synthetic_scan.ml:" ^ second_before, "the malformed tree is refused: true") ]
      ~catalogue:[]
  in
  let shared_plan =
    Sync.plan ~text:shared_text
      ~diagnostics_of:(fun source ->
        Some (Scan.diagnostics (if String.equal source "other_scan.ml" then other_scan else after)))
      ~renamed_claims:[] ()
  in
  p "a claim another scanner source still makes, reworded in one, is unresolved"
    (List.exists shared_plan.unresolved ~f:(String.is_substring ~substring:"also another scanner"));
  p_none ~min:1 "and no evidence label follows it (the row is still rewritten)" shared_plan.changes
    ~f:(function
    | Sync.Relabeled _ -> true
    | Row _ | Rekeyed _ -> false);
  (* Another scanner's evidence naming the same label, backed by its own control: a claim reworded
     in this scanner's source does not relabel it, and that scanner's golden rows keep it. *)
  let third_scan = {ocaml|
let check () = Verdict.fail "another scanner's refusal"
|ocaml} in
  let foreign_text =
    manifest
      ~rows:[ ("synthetic_scan.ml", markers before); ("third_scan.ml", markers third_scan) ]
      ~evidence:
        [
          ( "third_scan.ml:" ^ identity_of third_scan "another scanner's refusal",
            "the malformed tree is refused: true" );
        ]
      ~catalogue:[]
  in
  let foreign_plan =
    Sync.plan ~text:foreign_text
      ~diagnostics_of:(fun source ->
        Some (Scan.diagnostics (if String.equal source "third_scan.ml" then third_scan else after)))
      ~renamed_claims:[] ()
  in
  p "another scanner's evidence naming the reworded label is unresolved, not relabeled"
    (List.exists foreign_plan.unresolved
       ~f:(String.is_substring ~substring:"another scanner's source"));
  p_none ~min:1 "and nothing relabels it" foreign_plan.changes ~f:(function
    | Sync.Relabeled _ -> true
    | Row _ | Rekeyed _ -> false);
  p "a golden row of the same label in another source's golden is not rewritten"
    (String.equal
       (Sync.rewrite_golden ~sources:[ "third_scan.ml" ] foreign_plan
          "the malformed tree is refused: true\n")
       "the malformed tree is refused: true\n");
  p "while the reworded claim's own source's golden row is"
    (String.equal
       (Sync.rewrite_golden ~sources:[ "synthetic_scan.ml" ] foreign_plan
          "the malformed tree is refused: true\n")
       "a malformed tree is refused: true\n");
  (* A failure reworded into a sibling's words: its key would land on a key another entry holds. *)
  let converged =
    String.substr_replace_first before ~pattern:"the second refusal reads the old way"
      ~with_:"%s keeps the first refusal"
  in
  let converged_text =
    manifest
      ~rows:[ ("synthetic_scan.ml", markers before) ]
      ~evidence:[ ("synthetic_scan.ml:" ^ second_before, "the last claim keeps its words: true") ]
      ~catalogue:[ ("synthetic_scan.ml:" ^ first, "reason") ]
  in
  let converged_plan =
    Sync.plan ~text:converged_text
      ~diagnostics_of:(fun _ -> Some (Scan.diagnostics converged))
      ~renamed_claims:[] ()
  in
  p "a re-key onto a key another entry holds is unresolved"
    (List.exists converged_plan.unresolved
       ~f:(String.is_substring ~substring:"another entry holds"));
  p_none ~min:1 "and is not made" converged_plan.changes ~f:(function
    | Sync.Rekeyed _ -> true
    | Row _ | Relabeled _ -> false);
  (* The text reader against the real manifest's compiled tables: every row, key and label it would
     rewrite is the one the tests read. *)
  let live_text = In_channel.read_all "../support/refusal_control_manifest.ml" in
  let live = Sync.read_tables live_text in
  p "the text reader reads the real manifest's rows as compiled"
    (Poly.equal (List.map live.rows ~f:(fun r -> (r.source, r.markers))) Manifest.raw_entries);
  let pairs entries = List.map entries ~f:(fun (e : Sync.entry) -> (e.key.value, e.value.value)) in
  p "and its direct-evidence entries"
    (Poly.equal (pairs live.direct_evidence) Manifest.raw_direct_evidence);
  p "and its catalogue-only entries"
    (Poly.equal (pairs live.catalogue_only) Manifest.raw_catalogue_only);
  p_all ~min:20 "every row's marker list spans a bracketed list of the manifest text" live.rows
    ~f:(fun r ->
      Char.equal live_text.[r.list_start] '[' && Char.equal live_text.[r.list_stop - 1] ']')

(* gh-ocannl-1571: which direct failures need an entry -- listed by their row, classified by no
   table, printed by none of their goldens -- and the entries offered for them, from the claims the
   runs logged, rendered ready to paste; nothing for a synced manifest. *)
let () =
  let first = identity_of before "%s keeps the first refusal"
  and second = identity_of before "the second refusal reads the old way" in
  let key identity = "synthetic_scan.ml:" ^ identity in
  let marker identity =
    List.find_map_exn (Scan.diagnostics before) ~f:(fun d ->
        Option.some_if (String.equal d.Scan.identity identity) (Scan.marker d))
  in
  let text ?(rows = markers before)
      ?(evidence = [ (key first, "the malformed tree is refused: true") ]) ?(catalogue = []) () =
    manifest ~rows:[ ("synthetic_scan.ml", rows) ] ~evidence ~catalogue
  in
  let needing ?(goldens = [ "Synthetic controls:\n" ]) text =
    Sync.needing_entries ~text
      ~diagnostics_of:(fun _ -> Some (Scan.diagnostics before))
      ~goldens_of:(fun _ -> goldens)
  in
  p "a listed direct failure no table classifies and no golden prints needs an entry, alone"
    (List.equal String.equal (needing (text ())) [ key second ]);
  p_empty "one a golden of its source prints -- a control observing it elsewhere -- needs none"
    ~over:[ key second ]
    (needing ~goldens:[ "Synthetic controls:\n  " ^ marker second ^ "\n" ] (text ()));
  p_empty "nor does one an evidence or a catalogue-only entry classifies: a synced manifest"
    ~over:[ key second ]
    (needing (text ~evidence:[ (key first, "c: true"); (key second, "c: true") ] ())
    @ needing (text ~catalogue:[ (key second, "unreachable") ] ()));
  p_empty "nor one its row does not list yet: that is the row's sync, not an entry's"
    ~over:[ key second ]
    (needing
       (text ~rows:(List.filter (markers before) ~f:(Fn.non (String.equal (marker second)))) ()));
  let control = "the malformed tree is refused" and sibling = "the last claim keeps its words" in
  let logged = Manifest.offer_lines ~key:(key second) [ control ] @ [ "unrelated stderr" ] in
  let read lines = List.filter_map lines ~f:Manifest.parse_offer in
  p "an offer line is read back as it was written, and no other line is"
    (Poly.equal (read logged) [ { Manifest.key = key second; claim = control } ]);
  p_none ~min:1
    "a line carrying an offer only after other text is no offer: offers start their line"
    (List.map logged ~f:(fun line -> "noise " ^ line))
    ~f:(fun line -> Option.is_some (Manifest.parse_offer line));
  p_empty "a label spanning lines is never offered on a line" ~over:[ "two\nlines" ]
    (Manifest.offer_lines ~key:(key second) [ "two\nlines" ]);
  let render ?(needing = [ key second ]) offered =
    Sync.render_offers ~manifest_path:"manifest.ml" ~needing offered
  in
  let one = render (read logged) in
  p
    "a failure one claim answers for is offered as the entry naming that claim, under one heading, \
     with the argument accepting it"
    (List.equal String.equal
       (String.split_lines one |> List.tl_exn)
       [
         Printf.sprintf "    ( %s, %s );" (quote (key second)) (quote (control ^ ": true"));
         Printf.sprintf "  or: tools/refusal-manifest-sync.sh --accept-offer '%s=%s'" (key second)
           control;
       ]);
  let several =
    render
      (read
         (Manifest.offer_lines ~key:(key second) [ control; sibling ]
         @ Manifest.offer_lines ~key:(key second) [ control ]))
  in
  p "several claims, from one run or several, are offered once each, as alternatives"
    (List.length (String.split_lines several) = 5
    && String.is_substring several ~substring:"answered by 2 passed claims");
  p "a failure no run's claim answers for is named with what settles it, with no entry"
    (let none = render [] in
     String.is_substring none ~substring:"answered by no passed claim"
     && not (String.is_substring none ~substring:"    ( "));
  p "an offer for a key needing no entry renders nothing: a synced manifest is quiet"
    (String.is_empty (render ~needing:[] (read logged)));
  (* gh-ocannl-1840: --accept-offer writes the entry an offer names, through [quote], after the
     table's last entry -- and refuses what the text decides cannot be one. *)
  let diagnostics_of source =
    Option.some_if (String.equal source "synthetic_scan.ml") (Scan.diagnostics before)
  in
  let accept ?(text = text ()) offers = Sync.accept_offers ~text ~diagnostics_of offers in
  let entries text =
    List.map (Sync.read_tables text).direct_evidence ~f:(fun e -> (e.key.value, e.value.value))
  in
  let tricky = "a claim with \"quotes\", a \\ and an = sign" in
  p "an accepted offer is the table's last entry, its claim's text verbatim, the rest unchanged"
    (match accept [ (key second, tricky) ] with
    | Ok edit ->
        let accepted = Sync.apply (text ()) [ edit ] in
        Poly.equal (entries accepted) (entries (text ()) @ [ (key second, tricky ^ ": true") ])
        && Poly.equal (Sync.read_tables accepted).rows (Sync.read_tables (text ())).rows
    | Error _ -> false);
  p "two accepted at once land in the order given, into an empty table too"
    (let empty = text ~evidence:[] () in
     match accept ~text:empty [ (key second, control); (key second, sibling) ] with
     | Ok edit ->
         Poly.equal
           (entries (Sync.apply empty [ edit ]))
           [ (key second, control ^ ": true"); (key second, sibling ^ ": true") ]
     | Error _ -> false);
  let refused ?text offers =
    match accept ?text offers with Ok _ -> None | Error reasons -> Some reasons
  in
  p_all ~min:6
    "an offer for no row's source, for no current direct failure, for a catalogue-only key, an \
     entry already held or given twice, or an empty claim, is refused, naming why"
    [
      (refused [ ("other_scan.ml:" ^ second, control) ], "no `<source>:<md5>` key");
      ( refused [ (key (identity_of before "the malformed tree is refused"), control) ],
        "no current direct failure" );
      ( refused ~text:(text ~catalogue:[ (key second, "unreachable") ] ()) [ (key second, control) ],
        "`raw_catalogue_only`" );
      (refused [ (key first, "the malformed tree is refused") ], "already an entry");
      (refused [ (key second, control); (key second, control) ], "already an entry");
      (refused [ (key second, "") ], "empty or spans lines");
    ]
    ~f:(fun (reasons, why) ->
      match reasons with
      | Some reasons -> List.exists reasons ~f:(String.is_substring ~substring:why)
      | None -> false);
  p_all ~min:2
    "an offer whose claim already ends in `: true` is refused rather than doubling the suffix"
    [ (key second, control ^ ": true"); (key second, ": true") ]
    ~f:(fun offer ->
      match refused [ offer ] with
      | Some reasons -> List.exists reasons ~f:(String.is_substring ~substring:"already ends in")
      | None -> false)

(* Producer-rule sibling diff discovery: when a scanner's producer rule feeds two diff rules, every
   diff alias fed by that producer rule is returned, and unrelated producers stay out. *)
let () =
  let synthetic_dune =
    {|
(rule
 (targets scanner.actual scanner.filelist scanner_drifted.actual)
 (action (progn (echo x))))

(rule
 (alias runtest-scanner)
 (action (diff scanner.expected scanner.actual)))

(rule
 (alias runtest-scanner_drifted)
 (action (diff scanner_drifted.expected scanner_drifted.actual)))

(rule
 (target alt.actual)
 (action (echo y)))

(rule
 (aliases runtest runtest-alt-custom)
 (action (diff? alt_golden.expected alt.actual)))

(rule
 (targets unrelated.actual)
 (action (echo z)))

(rule
 (alias runtest-unrelated)
 (action (diff unrelated.expected unrelated.actual)))
|}
  in
  let stanzas = Test_scan.Dune_stanza_scan.stanzas synthetic_dune in
  p "a producer stanza feeding two diff rules returns both diff aliases, and no unrelated rule"
    (Poly.equal
       (Sync.rerun_targets ~stanzas [ "scanner.expected" ])
       [
         ("runtest-scanner", "scanner.expected");
         ("runtest-scanner_drifted", "scanner_drifted.expected");
       ]);
  p "producer_sibling_goldens expands a golden to its producer's sibling goldens"
    (List.equal String.equal
       (Sync.producer_sibling_goldens ~stanzas [ "scanner.expected" ])
       [ "scanner.expected"; "scanner_drifted.expected" ]);
  p "a diff? rule with (aliases runtest <specific>) uses the specific alias and its exact golden"
    (Poly.equal
       (Sync.rerun_targets ~stanzas [ "alt_golden.expected" ])
       [ ("runtest-alt-custom", "alt_golden.expected") ]);
  p "a golden with no diff rule (a test stanza) falls back to runtest-<stem>"
    (Poly.equal
       (Sync.rerun_targets ~stanzas [ "plain_test.expected" ])
       [ ("runtest-plain_test", "plain_test.expected") ]);
  let live_stanzas = Test_scan.Dune_stanza_scan.stanzas (In_channel.read_all "dune") in
  p
    "on the real test/operations/dune, test_config_consistency reaches both its primary and \
     drifted diff aliases"
    (Poly.equal
       (Sync.rerun_targets ~stanzas:live_stanzas [ "test_config_consistency.expected" ])
       [
         ("runtest-test_config_consistency", "test_config_consistency.expected");
         ("runtest-test_config_consistency_drifted", "test_config_consistency_drifted.expected");
       ]);
  p
    "on the real test/operations/dune, shell_scripts_parse reaches its sibling \
     harness_real_dune_legs diff alias"
    (Poly.equal
       (Sync.rerun_targets ~stanzas:live_stanzas [ "shell_scripts_parse.expected" ])
       [
         ("runtest-harness_real_dune_legs", "harness_real_dune_legs.expected");
         ("runtest-shell_scripts_parse", "shell_scripts_parse.expected");
       ]);
  (* Real engine CLI usage refusals exit 64 (EX_USAGE, tools/usage_refusal.ml), distinct from
     OCaml's exit 2 for an uncaught exception. *)
  let sync_exe =
    match Sys.get_argv () with
    | [| _; exe |] -> exe
    | _ -> failwith "refusal_manifest_sync_cases: expected path to tools/refusal_manifest_sync.exe"
  in
  p_all ~min:4
    "refusal_manifest_sync.exe refuses malformed CLI arguments with exit 64 and stderr reason"
    [
      ([ "--bogus" ], "unknown argument --bogus");
      ([ "--accept-offer"; "not-a-pair" ], "is no KEY=CLAIM");
      ([ "--accept-offer" ], "needs KEY=CLAIM");
      ([ "--offers"; "/nonexistent-ocannl-refusal-sync-log" ], "no run log");
    ]
    ~f:(fun (args, contains) ->
      let res = Fresh_process.run ~exe:sync_exe args in
      let ok = Fresh_process.matches ~stream:`Stderr ~exit:64 ~contains:[ contains ] res in
      if not ok then Fresh_process.report ~label:"refusal_manifest_sync usage" res;
      ok);
  (* Distinguish an invalid --base revision (exit 64) from a git failure against a valid commit
     (corrupt .git/index, exit 2) or outside a git repository (exit 2). *)
  let scratch = Stdlib.Filename.temp_dir "ocannl-refusal-sync-" "" in
  let rec rm_rf path =
    let st = Unix.lstat path in
    match st.Unix.st_kind with
    | Unix.S_DIR ->
        Unix.chmod path 0o700;
        Array.iter (Stdlib.Sys.readdir path) ~f:(fun child ->
            rm_rf (Stdlib.Filename.concat path child));
        Unix.rmdir path
    | _ ->
        (try Unix.chmod path 0o600 with Unix.Unix_error _ -> ());
        Unix.unlink path
  in
  let ( / ) = Stdlib.Filename.concat in
  let mkdir_p dir =
    let rec go d =
      if not (Stdlib.Sys.file_exists d) then (
        go (Stdlib.Filename.dirname d);
        Unix.mkdir d 0o700)
    in
    go dir
  in
  Exn.protect
    ~finally:(fun () -> rm_rf scratch)
    ~f:(fun () ->
      let repo = scratch / "repo" in
      let non_repo = scratch / "non_repo" in
      let seed_tree root =
        mkdir_p (root / "test" / "operations");
        mkdir_p (root / "test" / "support");
        Out_channel.write_all
          (root / "test" / "operations" / "dune")
          ~data:"(test (name refusal_control_scan_cases) (action (run %{test})))\n";
        Out_channel.write_all
          (root / "test" / "support" / "refusal_control_manifest.ml")
          ~data:"let raw_entries = []\nlet raw_direct_evidence = []\nlet raw_catalogue_only = []\n"
      in
      seed_tree repo;
      seed_tree non_repo;
      let clean_git_env =
        let stripped =
          Fresh_process.strip_env_vars
            ~names:
              [
                "GIT_DIR";
                "GIT_WORK_TREE";
                "GIT_INDEX_FILE";
                "GIT_OBJECT_DIRECTORY";
                "GIT_ALTERNATE_OBJECT_DIRECTORIES";
                "GIT_COMMON_DIR";
                "GIT_CEILING_DIRECTORIES";
                "GIT_CONFIG_GLOBAL";
                "GIT_CONFIG_NOSYSTEM";
              ]
            (Unix.environment ())
        in
        Array.append stripped
          [|
            "GIT_CONFIG_NOSYSTEM=1";
            "GIT_CONFIG_GLOBAL=" ^ Stdlib.Filename.null;
            "GIT_CEILING_DIRECTORIES=" ^ scratch;
            "GIT_AUTHOR_NAME=Fixture";
            "GIT_AUTHOR_EMAIL=fixture@example.invalid";
            "GIT_COMMITTER_NAME=Fixture";
            "GIT_COMMITTER_EMAIL=fixture@example.invalid";
          |]
      in
      let run_git_out ~cwd args =
        let here = Stdlib.Sys.getcwd () in
        let out_file = Stdlib.Filename.temp_file "ocannl-git-out-" "" in
        let devnull = Unix.openfile Stdlib.Filename.null [ Unix.O_WRONLY ] 0 in
        let out_fd = Unix.openfile out_file [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
        let status =
          Exn.protect
            ~finally:(fun () ->
              Unix.chdir here;
              Unix.close devnull;
              Unix.close out_fd)
            ~f:(fun () ->
              Unix.chdir cwd;
              let pid =
                Unix.create_process_env "git"
                  (Array.of_list ("git" :: args))
                  clean_git_env Unix.stdin out_fd devnull
              in
              let rec wait () =
                match Unix.waitpid [] pid with
                | _, st -> st
                | exception Unix.Unix_error (Unix.EINTR, _, _) -> wait ()
              in
              wait ())
        in
        let output =
          Exn.protect
            ~finally:(fun () -> Unix.unlink out_file)
            ~f:(fun () -> String.strip (In_channel.read_all out_file))
        in
        if not (Poly.equal status (Unix.WEXITED 0)) then
          failwith
            (Printf.sprintf "refusal_manifest_sync_cases: fixture git %s failed"
               (String.concat ~sep:" " args));
        output
      in
      let run_git ~cwd args = ignore (run_git_out ~cwd args : string) in
      run_git ~cwd:repo [ "init"; "-q" ];
      run_git ~cwd:repo [ "add"; "-A" ];
      run_git ~cwd:repo [ "commit"; "-q"; "-m"; "init" ];
      let tree_oid = run_git_out ~cwd:repo [ "rev-parse"; "HEAD^{tree}" ] in
      let tree_base =
        Fresh_process.run ~exe:sync_exe ~cwd:repo ~env:clean_git_env
          [ "--dry-run"; "--base"; tree_oid ]
      in
      let tree_base_ok =
        Fresh_process.matches ~stream:`Stdout ~exit:0 ~contains:[ "nothing to sync" ] tree_base
      in
      if not tree_base_ok then
        Fresh_process.report ~label:"refusal_manifest_sync tree base" tree_base;
      p "refusal_manifest_sync.exe accepts a git tree object as --base" tree_base_ok;
      let bad_base =
        Fresh_process.run ~exe:sync_exe ~cwd:repo ~env:clean_git_env
          [ "--dry-run"; "--base"; "no-such-revision-2837" ]
      in
      let bad_base_ok =
        Fresh_process.matches ~stream:`Stderr ~exit:64
          ~contains:[ "--base no-such-revision-2837 does not resolve to a tree" ]
          bad_base
      in
      if not bad_base_ok then Fresh_process.report ~label:"refusal_manifest_sync bad base" bad_base;
      p "refusal_manifest_sync.exe refuses an unresolvable --base revision with exit 64" bad_base_ok;
      (* Corrupt the git index so rev-parse HEAD still succeeds while git diff fails (exit 128). *)
      Out_channel.write_all (repo / ".git" / "index") ~data:"corrupt index\n";
      let diff_fail =
        Fresh_process.run ~exe:sync_exe ~cwd:repo ~env:clean_git_env
          [ "--dry-run"; "--base"; "HEAD" ]
      in
      let diff_fail_ok =
        Fresh_process.matches ~stream:`Stderr ~exit:2
          ~contains:[ "git diff against --base HEAD failed" ]
          diff_fail
      in
      if not diff_fail_ok then
        Fresh_process.report ~label:"refusal_manifest_sync diff fail" diff_fail;
      p "refusal_manifest_sync.exe keeps exit 2 when git diff fails against a valid --base"
        diff_fail_ok;
      let non_repo_fail =
        Fresh_process.run ~exe:sync_exe ~cwd:non_repo ~env:clean_git_env
          [ "--dry-run"; "--base"; "HEAD" ]
      in
      let non_repo_ok =
        Fresh_process.matches ~stream:`Stderr ~exit:2
          ~contains:[ "git rev-parse failed for --base HEAD" ]
          non_repo_fail
      in
      if not non_repo_ok then
        Fresh_process.report ~label:"refusal_manifest_sync non-repo" non_repo_fail;
      p "refusal_manifest_sync.exe keeps exit 2 when git rev-parse fails fatally" non_repo_ok)
