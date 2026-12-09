open Base
open Verdict.Claims
module Lib = Constructor_probe_lib

let is_error_with substr = function
  | Ok _ -> false
  | Error msg -> String.is_substring msg ~substring:substr

let () =
  (* 1. Short-style and contextual-style Warning 8 logs, including consecutive warnings without
     blank lines, multi-line counterexamples, and ignored non-8 warnings. *)
  let mixed_log =
    String.concat ~sep:"\n"
      [
        "File \"a.ml\", line 5, characters 2-10:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe_stmt _";
        "File \"a.ml\", lines 12-18, characters 4-20:";
        "12 | ....match x with";
        "13 |     | A -> 1";
        "...";
        "18 |     | B -> 2";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched:";
        "    Probe_stmt _";
        "    (However, some guarded clause may match this value.)";
        "";
        "File \"a.ml\", line 30, characters 4-8:";
        "Warning 32 [unused-value-declaration]: unused value dead.";
        "";
        "File \"b.ml\", line 9:";
        "Warning 8: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: M.Probe_stmt";
      ]
  in
  p "short, contextual, consecutive, and no-char warning-8 diagnostics parse cleanly"
    (match Lib.parse_log mixed_log with
    | Error _ -> false
    | Ok { raw_count; sites } ->
        raw_count = 3
        && List.length sites = 3
        && List.equal String.equal (List.map sites ~f:(fun s -> s.file)) [ "a.ml"; "a.ml"; "b.ml" ]
        && List.equal Int.equal (List.map sites ~f:(fun s -> s.start_line)) [ 5; 12; 9 ]);

  (* OCaml 5.3 prints Warning 8 counterexamples at column 0 (no leading two-space indent). *)
  let ocaml53_log =
    String.concat ~sep:"\n"
      [
        "File \"a.ml\", line 5, characters 2-10:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "Here is an example of a case that is not matched:";
        "Probe_stmt _";
        "File \"a.ml\", line 12, characters 2-10:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "Here is an example of a case that is not matched: Probe_stmt _";
        "";
        "File \"a.ml\", line 20, characters 2-10:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "Here is an example of a case that is not matched:";
        "Other_ctor";
      ]
  in
  p "unindented OCaml 5.3 counterexamples parse and survive constructor filtering"
    (match Lib.parse_log ocaml53_log with
    | Error _ -> false
    | Ok { raw_count; sites } -> (
        raw_count = 3
        &&
        match Lib.filter_by_ctor ~ctor:"Probe_stmt" sites with
        | Ok (kept, dropped) ->
            dropped = 1 && List.equal Int.equal (List.map kept ~f:(fun s -> s.start_line)) [ 5; 12 ]
        | Error _ -> false));

  (* 2. Bytecode + native duplicate emissions collapse while preserving raw_count. *)
  let dup_log =
    String.concat ~sep:"\n"
      [
        "File \"lib.ml\", lines 10-15, characters 2-9:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe_stmt _";
        "File \"lib.ml\", lines 10-15, characters 2-9:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe_stmt _";
        "File \"lib.ml\", line 20, characters 2-9:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe_stmt _";
      ]
  in
  p "duplicate bytecode and native warning-8 emissions collapse to unique sites"
    (match Lib.parse_log dup_log with
    | Error _ -> false
    | Ok { raw_count; sites } -> raw_count = 3 && List.length sites = 2);

  (* 3. Fail-closed refusals on Dune truncation, ANSI escapes, compiler errors, nonzero exits, and
     orphan Warning 8 lines. *)
  let refusal_cases =
    [
      ( "truncation marker",
        "File \"a.ml\", line 1, characters 0-1:\n\
         Warning 8 [partial-match]: this pattern-matching is not exhaustive.\n\
        \  Here is an example of a case that is not matched: Probe_stmt _\n\
         ...TRUNCATED BY DUNE...\n",
        "TRUNCATED BY DUNE" );
      ("ANSI escape", "\027[1mFile \"a.ml\", line 1, characters 0-1:\027[0m\n", "ANSI escape");
      ( "plain Error:",
        "File \"a.ml\", line 1, characters 0-1:\nError: Unbound value x\n",
        "compiler error" );
      ( "fatal warning Error (",
        "File \"a.ml\", line 1, characters 0-1:\n\
         Error (warning 8 [partial-match]): this pattern-matching is not exhaustive.\n",
        "compiler error" );
      ("nonzero command exit", "Command exited with code 2.\n", "build command failed");
      ("nonzero test-run footer", "exit: 65\n", "build command failed");
      ("command killed by signal", "Command got signal SIGKILL.\n", "build command failed");
      ( "orphan Warning 8 with no header",
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.\n",
        "without a preceding" );
      ( "orphan Warning 8 after intervening non-excerpt line",
        "File \"a.ml\", line 1, characters 0-1:\n\
         some unrelated dune chatter\n\
         Warning 8 [partial-match]: this pattern-matching is not exhaustive.\n",
        "without a preceding" );
    ]
  in
  p_all "fatal log conditions fail closed with actionable diagnostics" refusal_cases
    ~f:(fun (_label, log_text, expected_substr) ->
      is_error_with expected_substr (Lib.parse_log log_text));

  p "Command exited with code 0 and test-run exit: 0 are accepted without bleeding into examples"
    (let tr_log =
       String.concat ~sep:"\n"
         [
           "Command exited with code 0";
           "File \"a.ml\", line 5, characters 2-10:";
           "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
           "  Here is an example of a case that is not matched: Probe_stmt _";
           "test-run: batch: its backends are unread";
           "EXECUTION SLOT mac-studio: inside slot 2 of 6";
           "(cd _build/default && /usr/bin/ocamlc.opt ...)";
           "File \"a.ml\", line 5, characters 2-10:";
           "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
           "  Here is an example of a case that is not matched: Probe_stmt _";
           "exit: 0";
         ]
     in
     match Lib.parse_log tr_log with
     | Ok { raw_count = 2; sites = [ s ] } ->
         (not (String.is_substring s.example ~substring:"test-run:"))
         && (not (String.is_substring s.example ~substring:"EXECUTION "))
         && (not (String.is_substring s.example ~substring:"(cd "))
         && not (String.is_substring s.example ~substring:"exit: 0")
     | _ -> false);

  (* 4. Constructor name validation and whole-identifier filtering. *)
  p_all "invalid constructor names are refused" [ ""; "probe_stmt"; "Probe-stmt"; "1Probe" ]
    ~f:(fun bad -> Result.is_error (Lib.validate_ctor_name bad));

  let mk_site line example : Lib.site =
    {
      file = "m.ml";
      start_line = line;
      end_line = line;
      start_char = None;
      end_char = None;
      example;
    }
  in
  let filter_sites =
    [
      mk_site 1 "  Here is an example of a case that is not matched: Probe_stmt _";
      mk_site 2 "  Here is an example of a case that is not matched: Low_level.Probe_stmt _";
      mk_site 3 "  Here is an example of a case that is not matched: (Probe_stmt _, _)";
      mk_site 4 "  Here is an example of a case that is not matched: Probe_stmt2 _";
      mk_site 5 "  Here is an example of a case that is not matched: Other_Probe_stmt _";
    ]
  in
  p "constructor filter matches whole identifiers (qualified or nested) and counts dropped sites"
    (match Lib.filter_by_ctor ~ctor:"Probe_stmt" filter_sites with
    | Error _ -> false
    | Ok (kept, dropped) ->
        dropped = 2 && List.equal Int.equal (List.map kept ~f:(fun s -> s.start_line)) [ 1; 2; 3 ]);

  (* 5. AST enclosing-definition attribution via ppxlib. *)
  let sample_ml =
    String.concat ~sep:"\n"
      [
        "(* line 1 *)";
        "let top_fn x =";
        "  let ok = match x with 0 -> true in";
        "  let rec loop y =";
        "    match y with";
        "    | 0 -> ok";
        "  in";
        "  loop x";
        "";
        "and sibling_fn z =";
        "  match z with";
        "  | 0 -> false";
        "";
        "module Inner = struct";
        "  let%diagn2_sexp tagged w =";
        "    match w with";
        "    | 0 -> ()";
        "end";
        "";
        "module Make (X : sig end) = struct";
        "  let f v =";
        "    let helper = fun u ->";
        "      match u with 0 -> 1";
        "    in";
        "    helper v";
        "end";
        "";
        "let%expect_test \"probe case\" =";
        "  match 0 with";
        "  | 0 -> ()";
        "";
        "let () =";
        "  match 0 with";
        "  | 0 -> ()";
      ]
  in
  let expected_defs =
    [
      (3, None, "top_fn");
      (5, None, "top_fn.loop");
      (11, None, "sibling_fn");
      (16, None, "Inner.tagged");
      (23, None, "Make.f.helper");
      (29, None, "probe case");
      (33, None, "()");
    ]
  in
  p "AST attribution resolves top-level, mutual, nested function, module, functor, and ppx bindings"
    (match
       Lib.enclosing_defs_of_source ~filename:"sample.ml" ~source:sample_ml
         ~positions:(List.map expected_defs ~f:(fun (l, c, _) -> (l, c)))
     with
    | Error _ -> false
    | Ok actual ->
        List.equal
          (fun (l1, c1, d1) (l2, c2, d2) ->
            l1 = l2 && Option.equal Int.equal c1 c2 && String.equal d1 d2)
          actual expected_defs);

  let same_line_ml = "let f x = let g = function 0 -> 0 in match x with 0 -> 1\n" in
  let same_line_log =
    String.concat ~sep:"\n"
      [
        "File \"one.ml\", line 1, characters 18-33:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
        "File \"one.ml\", line 1, characters 37-56:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
      ]
  in
  p "diagnostic character columns distinguish same-line enclosing definitions"
    (match
       Lib.build_report ~ctor:"Probe"
         ~read_file:(function "one.ml" -> Ok same_line_ml | p -> Error ("missing " ^ p))
         same_line_log
     with
    | Error _ -> false
    | Ok rep -> (
        match Lib.render_tsv rep with
        | Ok s -> String.equal s "one.ml\tf\t1\none.ml\tf.g\t1\n"
        | Error _ -> false));

  p "unparsable OCaml source fails closed"
    (is_error_with "failed to parse"
       (Lib.enclosing_defs_of_source ~filename:"broken.ml" ~source:"let x = ("
          ~positions:[ (1, None) ]));

  (* 6. End-to-end build_report, TSV roundtrip, malformed TSV refusals, and diff. *)
  let read_file = function "sample.ml" -> Ok sample_ml | path -> Error ("missing " ^ path) in
  let base_log =
    String.concat ~sep:"\n"
      [
        "File \"sample.ml\", line 3, characters 11-35:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
        "File \"sample.ml\", line 5, characters 4-16:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
        "File \"sample.ml\", line 11, characters 2-14:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
        "File \"sample.ml\", line 11, characters 2-14:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
        "File \"sample.ml\", line 16, characters 4-16:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Other _";
      ]
  in
  let head_log =
    String.concat ~sep:"\n"
      [
        "File \"sample.ml\", line 3, characters 11-35:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
        "File \"sample.ml\", line 3, characters 12-35:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
        "File \"sample.ml\", line 23, characters 6-25:";
        "Warning 8 [partial-match]: this pattern-matching is not exhaustive.";
        "  Here is an example of a case that is not matched: Probe _";
      ]
  in
  p "render_tsv fails closed when --ctor filters out sites unless allow_filtered is set"
    (match Lib.build_report ~ctor:"Probe" ~read_file base_log with
    | Error _ -> false
    | Ok base_rep ->
        is_error_with "refusing TSV output" (Lib.render_tsv base_rep)
        && Result.is_ok (Lib.render_tsv ~allow_filtered:true base_rep));

  p "build_report, TSV roundtrip, and base-vs-head diff classify removed, added, and changed defs"
    (match
       ( Lib.build_report ~ctor:"Probe" ~read_file base_log,
         Lib.build_report ~ctor:"Probe" ~read_file head_log )
     with
    | Ok base_rep, Ok head_rep -> (
        base_rep.raw_count = 5 && base_rep.unique_count = 3 && base_rep.filtered_out = 1
        && head_rep.unique_count = 3
        &&
        match
          ( Result.bind (Lib.render_tsv ~allow_filtered:true base_rep) ~f:Lib.parse_tsv,
            Result.bind (Lib.render_tsv head_rep) ~f:Lib.parse_tsv )
        with
        | Ok base_tsv, Ok head_tsv ->
            let d = Lib.diff_tsv ~base:base_tsv ~head:head_tsv in
            let rendered = Lib.render_diff d in
            d.base_total = 3 && d.head_total = 3
            && List.equal Lib.equal_tsv_row d.removed
                 [
                   { file = "sample.ml"; enclosing_def = "sibling_fn"; count = 1 };
                   { file = "sample.ml"; enclosing_def = "top_fn.loop"; count = 1 };
                 ]
            && List.equal Lib.equal_tsv_row d.added
                 [ { file = "sample.ml"; enclosing_def = "Make.f.helper"; count = 1 } ]
            && List.equal
                 (fun (f1, d1, b1, h1) (f2, d2, b2, h2) ->
                   String.equal f1 f2 && String.equal d1 d2 && b1 = b2 && h1 = h2)
                 d.changed
                 [ ("sample.ml", "top_fn", 1, 2) ]
            && d.unchanged_defs = 0 && d.unchanged_sites = 0
            && String.is_substring rendered ~substring:"Base: 3 sites, Head: 3 sites (delta: 0)"
        | _ -> false)
    | _ -> false);

  let bad_tsv_cases =
    [
      ("wrong column count", "a.ml\tfn\n", "3 tab-separated");
      ("non-positive count", "a.ml\tfn\t0\n", "positive integer");
      ("non-integer count", "a.ml\tfn\tx\n", "positive integer");
      ("duplicate key", "a.ml\tfn\t1\na.ml\tfn\t2\n", "duplicate entry");
    ]
  in
  p_all "malformed TSV inputs fail closed" bad_tsv_cases ~f:(fun (_label, text, substr) ->
      is_error_with substr (Lib.parse_tsv text));

  p "missing source file fails closed during report generation"
    (is_error_with "cannot read source file"
       (Lib.build_report ~read_file
          "File \"no_such.ml\", line 1, characters 0-1:\n\
           Warning 8 [partial-match]: this pattern-matching is not exhaustive.\n\
          \  Here is an example of a case that is not matched: Probe _\n"))
