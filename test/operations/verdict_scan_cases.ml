(** How the claim-shape reader behind [verdict_ratchet] reads a format and a source, exercised on
    input built to break it rather than on whatever the test directories happen to contain today.

    [Verdict_scan] decides what counts as a self-decided claim, and both of its mistakes are quiet.
    A shape it stops recognising leaves an empty offender list, which reads exactly like a clean
    tree -- the failure mode gh-ocannl-668 exists to close, arriving in the check meant to close it.
    A shape it recognises too eagerly turns a descriptive print into a demand for an exemption, and
    an exemption list long enough stops being read.

    So the two halves are pinned separately: which formats are the claim shape, and which literals
    of a source the walk reaches. *)

open Base
module Scan = Test_scan.Verdict_scan
module Attempt = Test_scan.Scan_attempt

let printf = Stdio.printf

(* Failures go through [Verdict], so that a regression exits nonzero instead of being `dune
   promote`d into the golden as the expected output (gh-ocannl-601) -- the rule this whole check is
   about, and not one to be exempt from. *)
let fail fmt = Printf.ksprintf Verdict.fail fmt

(* Planted for [verdict_ratchet], which names both in its canary list and fails if its scan of the
   test directories does not find them here.

   They are ordinary fixture inputs -- the two spellings below feed the shape cases -- and they are
   also the only thing standing between a walk that went blind and an empty offender list read as a
   clean tree. The second is written over a line continuation on purpose: its decoded value is the
   claim shape while no single line of this file contains it, so a reader that matched text would
   find the first and miss this one. *)
let planted_plain = "planted canary: %b\n"
let planted_continued = "planted canary over a continuation: %b\n"

(* Formats that ARE the claim shape, with the label and kind each yields. *)
let claim_cases =
  [
    ("the plain form", "fused: %b\n", "fused");
    (* The separator vocabulary. Reading only a colon left the whole `= %b` population outside a
       check written for it (gh-ocannl-624). *)
    ("an equals separator", "round-trip identity = %b\n", "round-trip identity");
    ("an equals with no space", "batch-free=%b\n", "batch-free");
    ("an arrow separator", "hoisted -> %b\n", "hoisted");
    ("no trailing newline", "fused: %b", "fused");
    ("a blank line either side", "\nfused: %b\n\n", "fused");
    ("a flush directive consumes no argument", "fused: %b\n%!", "fused");
    ("nor does a separator", "fused: %b\n%,", "fused");
    ("a per cent sign in the label", "100%% covered: %b\n", "100% covered");
    ("a colon inside the label", "kernel k: fused: %b\n", "kernel k: fused");
    ("no space after the colon", "fused:%b\n", "fused");
    ("a tab before the boolean", "fused:\t%b\n", "fused");
    (* The two literals the ratchet looks for, which are fixture inputs first. The continuation is
       what says the reader works on decoded values: its source line ends mid-label. *)
    ("the planted canary", planted_plain, "planted canary");
    ( "the planted canary over a continuation",
      planted_continued,
      "planted canary over a continuation" );
  ]

(* Formats whose label is COMPUTED: the claim shape too, since gh-ocannl-624 gave them an entry
   point ([Verdict.pf] / [Verdict.claimf]). The label is what survives rendering a head this reader
   cannot fill in, which is why an exemption for one of these is keyed by the whole format. *)
let computed_cases =
  [
    ("a leading string argument", "%s fused: %b\n", "fused");
    ( "an interpolated measurement",
      "Epoch %d, loss below threshold=%b\n",
      "Epoch , loss below threshold" );
    ("arguments on both sides of the label", "%s %s parallelizable: %b\n", "parallelizable");
    (* The wrapper the pre-`Verdict` tests defined for themselves, and the exact shape this ratchet
       exists to keep from regrowing: the whole label is the argument, so the rendered residual is
       empty and the verbatim head has to speak for it. Reading that empty residual as "no label"
       would have let the one form that matters straight back in (Codex P2, round 1). *)
    ("a label built entirely from arguments", "%s: %b\n", "%s");
    ("the same with a width", "%-22s: %b\n", "%-22s");
    ("a numeric label", "%d: %b\n", "%d");
    (* A census row of several booleans is this shape too, and that is the intent: it is the row
       shape that needs an exemption, precisely because a reader cannot tell it from a verdict. *)
    ("a second boolean before the last", "fused: %b %b\n", "fused");
  ]

(* Formats that are NOT, each for its own reason. What they have in common is that the line does not
   END on a bare boolean behind a separator, which is what a verdict looks like; a print that
   describes rather than decides almost always fails one of these. *)
let non_claim_cases =
  [
    ("an interpolated value after the boolean", "fused: %b (%d blocks)\n");
    ("an annotation after the boolean", "fused: %b (expect false)\n");
    ("a width means the print is laying out a column", "fused: %6b\n");
    ("so does a left-justifying flag", "fused: %-6b\n");
    ("no colon, so no label", "fused? %b\n");
    (* Empty residual AND nothing to build one from: a literal label has to be non-empty, which is
       what keeps this out while `"%s: %b\n"` is in. *)
    ("no label before the colon, and no argument to make one", ": %b\n");
    ("a bare boolean", "%b\n");
    ("nothing before it but a blank line", "\n%b\n");
    ("not a boolean at all", "fused: %d\n");
    ("a boolean that is not the last conversion", "fused: %b, blocks: %d\n");
    ("prose after the boolean", "fused: %b -- and the reason\n");
    (* A per cent with nothing after it is not a directive, and must not run the scan off the end of
       the format either. *)
    ("a trailing per cent neither crashes the scan nor vanishes", "fused: %b\n%");
    (* Nested formats are counted as consuming, which takes them out of the shape rather than into
       it: erring that way costs a report that was never made, never a false one. *)
    ("a nested format is not read as a bare boolean", "fused: %b %{%d%}\n");
  ]

(* Whole sources, with the labels the walk must report and where it says each one sits. A source
   case exists where the answer depends on the SOURCE and not on the format: where the literal sits,
   how it is spelled, whether it is prose. *)
let source_cases =
  [
    ( "a claim applied to a printing function names it",
      {ocaml|let () = Stdio.printf "fused: %b\n" true|ocaml},
      [ ("fused", Some "Stdio.printf") ] );
    ( "the receiver is reported as written",
      {ocaml|open Stdio
let () = eprintf "fused: %b\n" true|ocaml},
      [ ("fused", Some "eprintf") ] );
    ( "tagged formats passed directly to stderr printers",
      {ocaml|let () = Stdio.eprintf "run %d (not part of the golden): replayed=%b\n%!" 2 true
let () = Printf.eprintf "(not part of the golden) replayed= %b\n" true
let () = Stdlib.Printf.eprintf "(not part of the golden) replayed=%b\n" true|ocaml},
      [] );
    ( "the tag does not exempt stdout or an unresolved printer",
      {ocaml|module Other = struct let eprintf = Stdio.printf end
let () = Stdio.printf "(not part of the golden) replayed=%b\n%!" true
let () = Other.eprintf "(not part of the golden) replayed=%b\n" true|ocaml},
      [
        ("(not part of the golden) replayed", Some "Stdio.printf");
        ("(not part of the golden) replayed", Some "Other.eprintf");
      ] );
    ( "stderr exemption is confined to tagged equals formats",
      {ocaml|let () = Stdio.eprintf "replayed=%b\n" true
let () = Stdio.eprintf "(not part of the golden) replayed: %b\n" true
let () = Stdio.eprintf "%s" "(not part of the golden) replayed=%b\n"|ocaml},
      [
        ("replayed", Some "Stdio.eprintf");
        ("(not part of the golden) replayed", Some "Stdio.eprintf");
        ("(not part of the golden) replayed", Some "Stdio.eprintf");
      ] );
    (* The wrapper is why the check is about the literal and not about the call: a `let p name b =
       printf "%s: %b\n" name b` helper is what these sites looked like before Verdict existed, and
       pointing the scan at printing functions alone would miss every claim routed through one. *)
    ( "a claim handed to a wrapper is still a claim",
      {ocaml|let () = report "fused: %b\n" true|ocaml},
      [ ("fused", Some "report") ] );
    ( "a claim bound to a name, applied to nothing",
      {ocaml|let message = "fused: %b\n"|ocaml},
      [ ("fused", None) ] );
    ( "a claim inside a list is reached",
      {ocaml|let messages = [ "fused: %b\n"; "tiled: %b\n" ]|ocaml},
      [ ("fused", None); ("tiled", None) ] );
    (* Delimiters and escapes are the parser's business, not the scan's: what is compared is the
       decoded value. *)
    ( "a quoted-string literal decodes the same way",
      {ocaml|let () = printf {xx|fused: %b|xx} true|ocaml},
      [ ("fused", Some "printf") ] );
    ( "a line continuation joins the label",
      "let () = printf \"fused over a \\\n   continuation: %b\\n\" true",
      [ ("fused over a continuation", Some "printf") ] );
    (* Prose is not a print. An ordinary comment the parser discards outright; a documentation
       comment survives as an attribute holding a string, which is why attribute payloads are
       skipped rather than merely hoped about. *)
    ("an ordinary comment quoting the shape", {ocaml|(* fused: %b *) let x = 1|ocaml}, []);
    ("a documentation comment quoting the shape", {ocaml|(** fused: %b *) let x = 1|ocaml}, []);
    ( "an attached documentation comment quoting the shape",
      {ocaml|let x = 1 (** fused: %b *)|ocaml},
      [] );
    (* An extension payload is code, or the golden text of some, so it is NOT skipped. *)
    ( "a claim inside an extension payload is reached",
      {ocaml|let () = [%probe let () = printf "fused: %b\n" true]|ocaml},
      [ ("fused", Some "printf") ] );
    ( "a claim quoted inside a string is not a claim",
      {ocaml|let doc = "write printf \"fused: %b\\n\" here"|ocaml},
      [] );
  ]

(* gh-ocannl-1207: verdict_ratchet's own refusals, executed rather than vouched for by the cases
   below, which exercise the reader it rests on in process. The ratchet runs as a child over a
   corpus built to trip them -- a source printing a claim it decided itself and a success trailer,
   and one that does not parse -- in which every exemption, exempted fixture source and canary is
   missing too, and once over no source at all. What each child refused is what
   `raw_direct_evidence` attributes to the two claims. *)
let refusal_corpus =
  [
    ( "test/self_decided.ml",
      {ocaml|let () = Stdio.printf "(not part of the golden) replayed=%b\n%!" true
let () = print_endline "OK: planted trailer"
|ocaml}
    );
    ("test/unparsable.ml", "let =\n");
  ]

let scanner_refusal_controls exe =
  let source = "test/operations/verdict_ratchet.ml" in
  let refuses = Test_scan.Refusal_control_manifest.refuses ~source ~exe in
  Test_scan.Refusal_control_manifest.with_tree refusal_corpus (fun root ->
      Verdict.p "verdict_ratchet refuses a corpus built to trip its refusals, exiting 1"
        (refuses ~claim:"verdict_ratchet refuses a corpus built to trip its refusals, exiting 1"
           (root :: List.map refusal_corpus ~f:(fun (path, _) -> Stdlib.Filename.concat root path)));
      Verdict.p "verdict_ratchet refuses a run handed no source, exiting 1"
        (refuses ~claim:"verdict_ratchet refuses a run handed no source, exiting 1" [ root ]))

let show_printer = Option.value ~default:"<unapplied>"

let () =
  let check_kind ~what ~expected (name, format, label) =
    match Scan.claim_of format with
    | Some (found, kind) when String.equal found label ->
        if Poly.equal kind expected then printf "ok: %s -- %s\n" what name
        else fail "%s -- %s: read the right label with the wrong kind" what name
    | Some (found, _) -> fail "%s -- %s: expected label %S, found %S" what name label found
    | None -> fail "%s -- %s: expected label %S, found no claim" what name label
  in
  List.iter claim_cases ~f:(check_kind ~what:"claim shape" ~expected:Scan.Literal_label);
  List.iter computed_cases
    ~f:(check_kind ~what:"computed claim shape" ~expected:Scan.Computed_label);
  (* The head is what an exemption is keyed by, so it has to be the format VERBATIM up to the
     boolean -- conversions unrendered, and stopping before the `%b` so that writing one out is not
     itself a claim. *)
  List.iter
    [
      ("conversions are left unrendered", "%s fused: %b\n", "%s fused: ");
      ("a width is kept", "%-22s option: %b\n", "%-22s option: ");
      ("an earlier boolean is kept", "fused: %b tiled: %b\n", "fused: %b tiled: ");
      ("a wholly computed label keeps its conversion", "%s: %b\n", "%s: ");
    ]
    ~f:(fun (name, format, expected) ->
      match Scan.claim_site format with
      | Some (_, _, head) when String.equal head expected -> printf "ok: claim head -- %s\n" name
      | Some (_, _, head) -> fail "claim head -- %s: expected %S, found %S" name expected head
      | None -> fail "claim head -- %s: expected %S, found no claim" name expected);
  List.iter non_claim_cases ~f:(fun (name, format) ->
      match Scan.claim_label format with
      | None -> printf "ok: not a claim -- %s\n" name
      | Some found -> fail "not a claim -- %s: read it as the claim %S" name found);
  List.iter source_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"source" ~name ~default:[] (fun () ->
            List.map (Scan.scan source).Scan.sites ~f:(fun site ->
                (site.Scan.label, site.Scan.printer)))
      in
      let render sites =
        List.map sites ~f:(fun (label, printer) -> label ^ " (" ^ show_printer printer ^ ")")
        |> String.concat ~sep:"; "
      in
      if
        List.equal
          (fun (a, b) (c, d) -> String.equal a c && Option.equal String.equal b d)
          found expected
      then printf "ok: source -- %s\n" name
      else fail "source -- %s: expected [%s], found [%s]" name (render expected) (render found));
  List.iter
    [
      ( "a parameter does not borrow an outer label",
        {ocaml|let label = "same"
let f label = pass_fail label ok
let () = skipped "same"|ocaml},
        0 );
      ( "same-named local literals pair with their own text",
        {ocaml|let f () = let label = "first" in pass_fail label ok
let g () = let label = "second" in skipped label
let () = skipped "first"|ocaml},
        1 );
      ( "a later literal does not resolve an earlier use",
        {ocaml|let f () = pass_fail label ok
let label = "later"
let () = skipped "later"|ocaml},
        0 );
      ( "a case binder shadows a literal",
        {ocaml|let label = "outer"
let f x = match x with label -> pass_fail label ok
let () = skipped "outer"|ocaml},
        0 );
      ( "same-named parameters in one item remain separate",
        {ocaml|let pair = ((fun label -> pass_fail label ok), (fun label -> skipped label))|ocaml},
        0 );
      ( "computed labels preserve their binding identity",
        {ocaml|let pair = ((fun label -> pass_fail (label ^ " holds") ok), (fun label -> skipped (label ^ " holds")))|ocaml},
        0 );
      ( "computed labels pair when shadowing inputs resolve to the same literal",
        {ocaml|let f () = let suffix = "same" in pass_fail ("x" ^ suffix) ok;
let suffix = "same" in skipped ("x" ^ suffix)|ocaml},
        1 );
      ( "computed labels do not pair when literal inputs differ",
        {ocaml|let f () = let suffix = "first" in pass_fail ("x" ^ suffix) ok;
let suffix = "second" in skipped ("x" ^ suffix)|ocaml},
        0 );
      ( "bindings inside a computed expression hide outer names",
        {ocaml|let f label =
pass_fail (let label = "same" in label) ok;
let label = other in skipped (let label = "same" in label)|ocaml},
        1 );
      ( "the same literal still pairs across scopes",
        {ocaml|let label = "same"
let f () = pass_fail label ok
let () = skipped "same"|ocaml},
        1 );
    ]
    ~f:(fun (name, source, expected) ->
      let found = List.length (Scan.dialect_census source).Scan.pairings in
      if found = expected then printf "ok: dialect scope -- %s\n" name
      else fail "dialect scope -- %s: expected %d pairings, found %d" name expected found);
  (* gh-ocannl-1794: a hand-written skip list -- a skip handed to an iteration, a callback or loop
     that only skips, a branch running two skips -- is found; the leg form and a gated claim in a
     loop are not. Each finding prints as its kind and its first skip's label. *)
  List.iter
    [
      ( "an iteration handed a skip",
        {ocaml|let () = if on_gpu then check () else List.iter labels ~f:skipped|ocaml},
        [ "iterated skipped" ] );
      ( "an iteration handed a partially applied Verdict skip",
        {ocaml|let () = List.iter labels ~f:(Verdict.skipped ~backend:backend_name)|ocaml},
        [ "iterated Verdict.skipped ~backend:backend_name" ] );
      ( "a callback that only skips",
        {ocaml|let () = Array.iter names ~f:(fun l -> skipped (tag ^ l))|ocaml},
        [ "iterated tag ^ l" ] );
      ( "a loop body that only skips",
        {ocaml|let () = for i = 0 to 2 do Verdict.skipped ~backend:"cc" names.(i) done|ocaml},
        [ "iterated names.(i)" ] );
      ( "a branch running two literal skips",
        {ocaml|let () =
  if on_cpu then (p "a" x; p "b" y) else (skipped "a"; skipped "b")|ocaml},
        [ "run 2 a" ] );
      ( "a match case running two skips through a per-test partial skip",
        {ocaml|let skipped = Verdict.skipped ~backend:backend_name
let () = match cap with `Withheld -> skipped first; skipped second | `Advertised -> run ()|ocaml},
        [ "run 2 first" ] );
      ( "claims written once in a leg",
        {ocaml|let () =
  let leg = Verdict.leg ~when_:on_cpu ~on:backend_name () in
  in_leg ~leg "a" (fun label -> p label x);
  in_leg ~leg "b" (fun label -> p label y)|ocaml},
        [] );
      ( "a loop whose callback evaluates on one side of its gate and skips on the other",
        {ocaml|let () =
  List.iter cases ~f:(fun c -> if on_gpu then p (case_label c) (passes c) else skipped (case_label c))|ocaml},
        [] );
      ("one skip per branch", {ocaml|let () = if on_gpu then p "a" x else skipped "a"|ocaml}, []);
      ( "a local function that only shares the name",
        {ocaml|let () =
  let skipped s = s > 2 in
  if a then (ignore (skipped 1); ignore (skipped 2)) else ();
  List.iter xs ~f:(fun x -> ignore (skipped x))|ocaml},
        [] );
      ( "a parameter that only shares the name",
        {ocaml|let () = ignore (List.filter_map skips ~f:(fun skipped -> pair skipped))|ocaml},
        [] );
      ( "a nested branch, judged on its own",
        {ocaml|let () = if a then (skipped "x"; if b then skipped "y" else p "y" ok) else p "x" ok|ocaml},
        [] );
      ( "another module's skipped",
        {ocaml|module Other = struct let skipped x = ignore x end
let () = List.iter xs ~f:Other.skipped|ocaml},
        [] );
      ( "a skip alias a local open shadows with another skipped",
        {ocaml|module Local = struct let skipped _ = () end
let skipped = Verdict.skipped ~backend:"cc"
let () = let open Local in List.iter labels ~f:skipped|ocaml},
        [] );
      ( "a skip alias past an open of a standard library",
        {ocaml|let skipped = Verdict.skipped ~backend:"cc"
let () = let open Stdio in List.iter labels ~f:skipped|ocaml},
        [ "iterated skipped" ] );
      ( "a skip callback a collection stores rather than calls",
        {ocaml|let checks = List.singleton (fun () -> Verdict.skipped ~backend:"cc" "one")|ocaml},
        [] );
      ( "an iteration through a module alias of a collection",
        {ocaml|module L = List
let () = L.iter labels ~f:(Verdict.skipped ~backend:backend_name)|ocaml},
        [ "iterated Verdict.skipped ~backend:backend_name" ] );
      ( "a source's own List module, which only stores its callback",
        {ocaml|module List = struct let iter xs ~f = ignore (xs, f) end
let () = List.iter labels ~f:skipped|ocaml},
        [] );
      ( "a function value a loop body only builds",
        {ocaml|let () = for _i = 1 to 2 do ignore (fun () -> Verdict.skipped ~backend:"cc" "one") done|ocaml},
        [] );
      ( "a partial iteration, which stores its skip callback",
        {ocaml|let skip_labels = List.iter ~f:(Verdict.skipped ~backend:"cc")|ocaml},
        [] );
      ( "an iteration written as a pipeline",
        {ocaml|let () = labels |> List.iter ~f:(Verdict.skipped ~backend:backend_name)|ocaml},
        [ "iterated Verdict.skipped ~backend:backend_name" ] );
      ( "a lazy a loop body only builds",
        {ocaml|let () = for _i = 1 to 2 do ignore (lazy (Verdict.skipped ~backend:"cc" "one")) done|ocaml},
        [] );
      ( "a lazy sequence a map only builds",
        {ocaml|let deferred = Stdlib.Seq.map (Verdict.skipped ~backend:"cc") (Stdlib.List.to_seq labels)|ocaml},
        [] );
      ( "a partial skip a loop body only builds",
        {ocaml|let () = for _i = 1 to 2 do let _emit = Verdict.skipped ~backend:"cc" in () done|ocaml},
        [] );
      ( "a lazy a branch only builds",
        {ocaml|let () =
  if on_gpu then ignore (lazy (Verdict.skipped ~backend:"cc" "a"; Verdict.skipped ~backend:"cc" "b"))|ocaml},
        [] );
      ( "an Option iteration, which runs at most once",
        {ocaml|let () = Option.iter maybe_label ~f:skipped|ocaml},
        [] );
      (* gh-ocannl-1893: deferred skip values -- a skip bound to another name, a skip wrapper run by
         its application, a partial iteration completed where its name is applied, a lazy run where
         it is forced, a lazy sequence's callbacks run where it is consumed -- each beside the inert
         value it must not be confused with. *)
      ( "a skip alias of another name handed to an iteration",
        {ocaml|let skip = Verdict.skipped ~backend:backend_name
let () = List.iter labels ~f:skip|ocaml},
        [ "iterated skip" ] );
      ( "a parameter that shares a skip alias's name",
        {ocaml|let run ~skip = List.iter labels ~f:skip|ocaml},
        [] );
      ( "a wrapper of two skips run in a branch",
        {ocaml|let skip_both () = skipped "a"; skipped "b"
let () = if on_gpu then (p "a" x; p "b" y) else skip_both ()|ocaml},
        [ "run 2 a" ] );
      ( "a wrapper of a wrapper run in a branch",
        {ocaml|let skip_a () = skipped "a"
let skip_both () = skip_a (); skipped "b"
let () = if on_gpu then run () else skip_both ()|ocaml},
        [ "run 2 a" ] );
      ( "a one-skip wrapper applied twice in a branch",
        {ocaml|let skip l = Verdict.skipped ~backend:backend_name l
let () = if on_gpu then check () else (skip "a"; skip "b")|ocaml},
        [ "run 2 l" ] );
      ( "a one-skip wrapper handed to an iteration",
        {ocaml|let skip l = Verdict.skipped ~backend:backend_name l
let () = List.iter labels ~f:skip|ocaml},
        [ "iterated l" ] );
      ( "a function-case wrapper handed to an iteration",
        {ocaml|let skip = function label -> skipped label
let () = Stdlib.List.iter skip [ "a"; "b" ]|ocaml},
        [ "iterated label" ] );
      ( "a wrapper whose omitted optional default skips",
        {ocaml|let skip ?(before = skipped "a") () = ignore before; skipped "b"
let () = if on_gpu then run () else skip ()|ocaml},
        [ "run 2 a" ] );
      ( "a wrapper whose skipping optional default an application supplies",
        {ocaml|let skip ?(before = skipped "a") () = ignore before; skipped "b"
let () = if on_gpu then run () else skip ~before:() ()|ocaml},
        [] );
      ( "a callback whose skipping optional default the stored arguments supply",
        {ocaml|let skip ?(before = skipped "a") () = ignore before
let () = Stdlib.List.iter (skip ~before:()) [ (); () ]|ocaml},
        [] );
      ( "a callback whose skipping optional default the call omits",
        {ocaml|let skip ?(before = skipped "a") () = ignore before
let () = Stdlib.List.iter skip [ (); () ]|ocaml},
        [ "iterated a" ] );
      ( "a wrapper whose evaluating default the stored arguments supply",
        {ocaml|let skip ?(before = p "setup" true) label = ignore before; skipped label
let () = Stdlib.List.iter (skip ~before:()) [ "a"; "b" ]|ocaml},
        [ "iterated label" ] );
      ( "a wrapper whose evaluating default the call omits",
        {ocaml|let skip ?(before = p "setup" true) label = ignore before; skipped label
let () = Stdlib.List.iter skip [ "a"; "b" ]|ocaml},
        [] );
      ( "a wrapper whose skipping default a literal None leaves to run",
        {ocaml|let skip ?(before = skipped "a") () = ignore before; skipped "b"
let () = if on_gpu then run () else skip ?before:None ()|ocaml},
        [ "run 2 a" ] );
      ( "a doubling chain of wrappers, read up to the skip cap",
        {ocaml|let f0 () = skipped "a"
let f1 () = f0 (); f0 ()
let f2 () = f1 (); f1 ()
let f3 () = f2 (); f2 ()
let f4 () = f3 (); f3 ()
let f5 () = f4 (); f4 ()
let f6 () = f5 (); f5 ()
let f7 () = f6 (); f6 ()
let () = if on_gpu then run () else f7 ()|ocaml},
        [ "run 64 a" ] );
      ( "a wrapper that also evaluates a claim",
        {ocaml|let both () = p "a" x; skipped "b"
let () = if on_gpu then run () else (both (); skipped "c")|ocaml},
        [] );
      ( "a two-parameter wrapper an indexed iteration saturates",
        {ocaml|let skip_pair _ l = skipped l
let () = List.iteri labels ~f:skip_pair|ocaml},
        [ "iterated l" ] );
      ( "a two-parameter wrapper a map only applies in part",
        {ocaml|let skip_two a b = skipped a; skipped b
let () = ignore (List.map labels ~f:skip_two)|ocaml},
        [] );
      ("a wrapper never applied", {ocaml|let skip_both () = skipped "a"; skipped "b"|ocaml}, []);
      ( "a wrapper applied in part",
        {ocaml|let skip_two a b = skipped a; skipped b
let () = if on_gpu then run () else ignore (skip_two "a")|ocaml},
        [] );
      ( "a wrapper a local binding shadows",
        {ocaml|let skip_both () = skipped "a"; skipped "b"
let () = let skip_both () = () in if on_gpu then run () else skip_both ()|ocaml},
        [] );
      ( "a partial iteration stored and applied later",
        {ocaml|let skip_labels = List.iter ~f:(Verdict.skipped ~backend:backend_name)
let () = if on_gpu then run () else skip_labels labels|ocaml},
        [ "iterated Verdict.skipped ~backend:backend_name" ] );
      ( "a stored Stdlib iteration completed later",
        {ocaml|let skip_all = Stdlib.List.iter (Verdict.skipped ~backend:backend_name)
let () = skip_all [ "a"; "b" ]|ocaml},
        [ "iterated Verdict.skipped ~backend:backend_name" ] );
      ( "a stored partial iteration applied through a pipeline",
        {ocaml|let skip_labels = List.iter ~f:(Verdict.skipped ~backend:backend_name)
let () = labels |> skip_labels|ocaml},
        [ "iterated Verdict.skipped ~backend:backend_name" ] );
      ( "a lazy of two skips forced in a branch",
        {ocaml|let skips = lazy (skipped "a"; skipped "b")
let () = if on_gpu then run () else Lazy.force skips|ocaml},
        [ "run 2 a" ] );
      ( "a lazy forced twice in a branch, which runs once",
        {ocaml|let skip_a = lazy (skipped "a")
let () = if on_gpu then run () else (Lazy.force skip_a; Lazy.force skip_a)|ocaml},
        [] );
      ( "a lazy of two skips a wrapper forces in a branch",
        {ocaml|let skips = lazy (skipped "a"; skipped "b")
let force_skips () = Lazy.force skips
let () = if on_gpu then run () else force_skips ()|ocaml},
        [ "run 2 a" ] );
      ( "a lazy forced twice through a wrapper, which runs once",
        {ocaml|let skip_a = lazy (skipped "a")
let force_a () = Lazy.force skip_a
let () = if on_gpu then run () else (force_a (); force_a ())|ocaml},
        [] );
      ( "a wrapper allocating its own lazy, applied twice in a branch",
        {ocaml|let skip () = let once = lazy (skipped "a") in Lazy.force once
let () = if on_gpu then run () else (skip (); skip ())|ocaml},
        [ "run 2 a" ] );
      ( "a parameter named force, which is not the lazy force",
        {ocaml|let deferred = lazy (skipped "a"; skipped "b")
let run_with force = if on_gpu then () else force deferred|ocaml},
        [] );
      ( "a source's own Lazy, whose force is no lazy force",
        {ocaml|module Lazy = struct let force = ignore end
let deferred = lazy (skipped "a"; skipped "b")
let () = if on_gpu then run () else Lazy.force deferred|ocaml},
        [] );
      ( "a lazy of skips nobody forces",
        {ocaml|let skips = lazy (skipped "a"; skipped "b")
let () = if on_gpu then run () else ignore skips|ocaml},
        [] );
      ( "a lazy that also evaluates a claim",
        {ocaml|let checks = lazy (p "a" x; skipped "b")
let () = if on_gpu then run () else (Lazy.force checks; skipped "c")|ocaml},
        [] );
      ( "a lazy sequence of skips a consumer runs",
        {ocaml|let deferred = Stdlib.Seq.map (Verdict.skipped ~backend:backend_name) (Stdlib.List.to_seq labels)
let () = Stdlib.Seq.iter ignore deferred|ocaml},
        [ "iterated Verdict.skipped ~backend:backend_name" ] );
      ( "a lazy sequence of skips materialised",
        {ocaml|let () =
  ignore (Stdlib.List.of_seq (Stdlib.Seq.map (Verdict.skipped ~backend:backend_name) (Stdlib.List.to_seq labels)))|ocaml},
        [ "iterated Verdict.skipped ~backend:backend_name" ] );
      ( "a lazy sequence a fold only carries as its accumulator",
        {ocaml|let deferred = Stdlib.Seq.map (Verdict.skipped ~backend:backend_name) (Stdlib.List.to_seq labels)
let () = ignore (Stdlib.List.fold_left (fun acc _ -> acc) deferred [ 1; 2 ])|ocaml},
        [] );
      ( "a lazy sequence stored as another sequence's element",
        {ocaml|let pending = Stdlib.Seq.map (Verdict.skipped ~backend:backend_name) (Stdlib.List.to_seq labels)
let () = ignore (Stdlib.Seq.length (Stdlib.Seq.return pending))|ocaml},
        [] );
      ( "a comparator wrapper a sort runs",
        {ocaml|let cmp a b = skipped "comparison"; Int.compare a b
let () = ignore (Stdlib.List.sort cmp [ 2; 1 ])|ocaml},
        [ "iterated comparison" ] );
      ( "a sequence consumer the table marks consuming",
        {ocaml|let () = ignore (Sequence.count labels ~f:(fun l -> skipped l; true))|ocaml},
        [ "iterated l" ] );
      ( "a sequence transformation that only builds",
        {ocaml|let () = ignore (Sequence.filter labels ~f:(fun l -> skipped l; true))|ocaml},
        [] );
    ]
    ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"skip-list source" ~name ~default:[ "<raised>" ] (fun () ->
            List.map (Scan.skip_list_census source).Scan.skip_lists ~f:(fun site ->
                (match site.Scan.skip_kind with
                  | Scan.Iterated -> "iterated "
                  | Scan.Skip_run n -> Printf.sprintf "run %d " n)
                ^ site.Scan.first_label))
      in
      if List.equal String.equal found expected then printf "ok: skip list -- %s\n" name
      else
        fail "skip list -- %s: expected [%s], found [%s]" name
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found));
  (* A literal floor below one (post-1-task-4 of staging#1578): each finding as
     [<line>:<callee>:<value>], then how many literal floors the reader read, so a reader that
     stopped parsing literals (and found nothing) cannot pass an accepting case. *)
  List.iter
    [
      ( "a floor of zero on an opened p_all",
        {ocaml|open Verdict.Claims
let () = p_all ~min:0 "every row holds" rows ~f:holds|ocaml},
        [ "2:p_all:0"; "1 read" ] );
      ( "a floor of zero on gated_all2",
        {ocaml|open Verdict.Claims
let () = gated_all2 ~min:0 ~when_ ~on "every cell matches" got want ~f:Float.equal|ocaml},
        [ "2:gated_all2:0"; "1 read" ] );
      ( "a negative floor, which the parser folds into one constant",
        {ocaml|let () = Verdict.p_alli ~min:(-1) "every row exceeds its index" rows ~f:above|ocaml},
        [ "1:Verdict.p_alli:-1"; "1 read" ] );
      ( "a zero written in hexadecimal, with underscores, and under a type constraint",
        {ocaml|let () =
  Verdict.p_exists ~min:0x0 "some row holds" rows ~f:holds;
  Verdict.gated_all ~min:0_0 ~when_ ~on "every row holds" rows ~f:holds;
  Verdict.pf_all2 ~min:(0 : int) "%s matches" leg got want ~f:Float.equal|ocaml},
        [ "2:Verdict.p_exists:0"; "3:Verdict.gated_all:0"; "4:Verdict.pf_all2:0"; "3 read" ] );
      ( "a hexadecimal floor above one, and a floor of one",
        {ocaml|let () =
  Verdict.p_all ~min:0x10000 "every row holds" rows ~f:holds;
  Verdict.p_none ~min:1 "no row fails" rows ~f:fails|ocaml},
        [ "2 read" ] );
      ( "a computed floor, which the runtime refusal judges",
        {ocaml|let () = Verdict.p_all ~min:(List.length xs) "every row holds" rows ~f:holds|ocaml},
        [ "0 read" ] );
      ( "a p_all the source binds itself",
        {ocaml|let p_all ~min _ _ ~f = ignore (min, f)
let () = p_all ~min:0 "every row holds" rows ~f:holds|ocaml},
        [ "0 read" ] );
    ]
    ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"floor source" ~name ~default:[ "<raised>" ] (fun () ->
            let census = Scan.floor_census source in
            List.map census.Scan.below_one ~f:(fun site ->
                Printf.sprintf "%d:%s:%d" site.Scan.floor_site.line site.Scan.floor_site.callee
                  site.Scan.floor)
            @ [ Printf.sprintf "%d read" census.Scan.literal_floors ])
      in
      if List.equal String.equal found expected then printf "ok: floor -- %s\n" name
      else
        fail "floor -- %s: expected [%s], found [%s]" name
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found));
  (* gh-ocannl-2973: gated_all2 gate census (both arrays, arity-aware partial completion), tolerance
     census, declared_gated_forms from verdict.mli, and ?detail on p/pf in provenance and
     refusal-control readers. *)
  List.iter
    [
      ( "gated_all2 gate reading first array is refused",
        {ocaml|let () =
  let ok = Array.length got > 0 in
  Verdict.gated_all2 ~when_:ok ~on:"cc" "cells match" got want ~f:Float.equal|ocaml},
        [ "read:got" ] );
      ( "gated_all2 gate reading second array is refused",
        {ocaml|let () =
  let ok = Array.length want > 0 in
  Verdict.gated_all2 ~when_:ok ~on:"cc" "cells match" got want ~f:Float.equal|ocaml},
        [ "read:want" ] );
      ( "gated_all2 independent gate passes",
        {ocaml|let () =
  Verdict.gated_all2 ~when_:on_cpu ~on:"cc" "cells match" got want ~f:Float.equal|ocaml},
        [ "1 gated" ] );
      ( "gated_all2 unbound partial with two positionals is unread",
        {ocaml|let () = ignore (Verdict.gated_all2 ~when_:on_cpu ~on:"cc" "cells match" got)|ocaml},
        [ "unread:Verdict.gated_all2" ] );
      ( "gated_all2 let-bound partial completed on second array catches a gate reading it",
        {ocaml|let () =
  let ok = Array.length want > 0 in
  let check = Verdict.gated_all2 ~when_:ok ~on:"cc" "cells match" got in
  check want ~f:Float.equal|ocaml},
        [ "read:want" ] );
    ]
    ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"gated_all2 source" ~name ~default:[ "<raised>" ] (fun () ->
            let census = Scan.gate_census source in
            let reads =
              List.concat_map census.Scan.readings ~f:(fun r ->
                  List.map r.Scan.reads ~f:(fun id -> "read:" ^ id))
            in
            let unread = List.map census.Scan.unread ~f:(fun (callee, _) -> "unread:" ^ callee) in
            if not (List.is_empty reads && List.is_empty unread) then reads @ unread
            else [ Printf.sprintf "%d gated" census.Scan.gated_sites ])
      in
      if List.equal String.equal found expected then printf "ok: gated_all2 -- %s\n" name
      else
        fail "gated_all2 -- %s: expected [%s], found [%s]" name
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found));
  let tol_census =
    Scan.tolerance_census
      {ocaml|let () =
  Verdict.gated_all2 ~when_:on_cpu ~on:"cc" "cells close" got want ~f:(fun a b ->
      Float.(abs (a - b) < 1e-3))|ocaml}
  in
  Verdict.p "tolerance reader flags a hand-rolled float tolerance on gated_all2"
    (match tol_census.Scan.hand_rolled with
    | [ { Scan.tolerance_callee = "Verdict.gated_all2"; _ } ] -> true
    | _ -> false);
  let detail_prov_ok =
    let has_quantifier source =
      let ast = Test_scan.Ocaml_source.parse source in
      List.exists (Test_scan.Verdict_provenance.claims ast) ~f:(fun claim ->
          List.exists claim.value.sources ~f:(fun s ->
              match s.origin with
              | Test_scan.Verdict_provenance.Quantifier _ -> true
              | Parameter _ | Steering _ -> false))
    in
    has_quantifier
      {ocaml|let () = Verdict.p ~detail:(fun () -> "why") "all ok" (List.for_all xs ~f:holds)|ocaml}
    && has_quantifier
         {ocaml|let () = Verdict.pf ~detail:(fun () -> "why") "%s ok" tag (List.for_all xs ~f:holds)|ocaml}
  in
  Verdict.p "provenance reader follows unguarded quantifiers through `p ~detail` and `pf ~detail`"
    detail_prov_ok;
  let detail_diag_ok =
    let formats source =
      List.map (Test_scan.Refusal_control_scan.diagnostics source) ~f:(fun d -> d.format)
    in
    List.equal String.equal
      (formats
         {ocaml|let () =
  Verdict.p ~detail:(fun () -> "why") "p detail label" ok;
  Verdict.pf ~detail:(fun () -> "why") "%s pf detail label" tag ok;
  Verdict.gated_all2 ~when_:on_cpu ~on:"cc" "gated_all2 label" got want ~f:Float.equal|ocaml})
      [ "p detail label"; "%s pf detail label"; "gated_all2 label" ]
  in
  Verdict.p "refusal-control reader extracts labels from `p ~detail`, `pf ~detail` and `gated_all2`"
    detail_diag_ok;
  let mli_base =
    String.concat ~sep:"\n"
      [
        "type leg";
        "module Claims : sig";
        "  val p : ?detail:(unit -> string) -> string -> bool -> unit";
        "  val gated : when_:bool -> on:string -> string -> bool -> unit";
        "  val gated_all2 : when_:bool -> on:string -> string -> 'a array -> 'b array -> f:('a -> \
         'b -> bool) -> unit";
        "end";
        "include module type of Claims";
        "val leg : when_:bool -> on:string -> unit -> leg";
      ]
  in
  let declared_gated_ok =
    List.equal String.equal
      (Test_scan.Verdict_callee.declared_gated_forms mli_base)
      [ "gated"; "gated_all2" ]
    && List.exists
         (Test_scan.Verdict_callee.declared_gated_forms
            (String.substr_replace_first mli_base ~pattern:"module Claims : sig"
               ~with_:"module Claims : sig\n  include Other"))
         ~f:(String.is_prefix ~prefix:"<unreadable")
    && List.exists
         (Test_scan.Verdict_callee.declared_gated_forms
            (String.substr_replace_first mli_base ~pattern:"module Claims : sig"
               ~with_:
                 "module Claims : sig\n\
                 \  val nested : ('a, unit, string, when_:bool -> unit) format4 -> 'a"))
         ~f:(String.is_prefix ~prefix:"<unreadable")
    && List.exists
         (Test_scan.Verdict_callee.declared_gated_forms "type leg\nval p : string -> bool -> unit\n")
         ~f:(String.is_prefix ~prefix:"<no Claims signature")
  in
  Verdict.p
    "declared_gated_forms reads when_-taking Claims vals from verdict.mli and fails closed on \
     unreadable items"
    declared_gated_ok;
  (* The census the ratchet leans on to tell "nothing to report" from "nothing read": on a source
     with literals it must count them, and it must place the ones an application receives. *)
  let counted = Scan.scan {ocaml|let unapplied = "c"
let () = printf "a" "b"|ocaml} in
  Verdict.p "the walk counts every string literal it passes" (counted.Scan.literals = 3);
  Verdict.p "and places the ones a named function receives" (counted.Scan.applied_literals = 2);
  (match Stdlib.Sys.argv with
  | [| _; exe |] -> scanner_refusal_controls exe
  | _ -> Verdict.fail "usage: verdict_scan_cases <verdict_ratchet.exe>");
  Test_scan.Refusal_control_manifest.print "verdict_ratchet.ml"
