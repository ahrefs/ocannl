(* gh-ocannl-1110: the flip chain abandons a hopeless flip early, at EQUAL search depth.

   On gh-719's approximate CUDA gpt2_mini cell, [Train.tune_placements]' two inline flips took 4747
   s of a 9145 s search and both ended 9-15x behind the arm they refined. The rule that cuts them
   compares a flip's best after its first [beam_width] timed candidates with the INCUMBENT'S best
   after the incumbent's own first as many ([report.best_steps]), against [tune_flip_profit_margin]
   squared. Against the incumbent's final best instead it would abandon every flip: that cell's arm
   A sat at 80.6 ms for 207 of its 209 timed candidates and finished at 6.862 ms.

   Three layers, all on cc with the timings supplied by a synthetic clock
   ([Autotune.with_uncontended_test_windows] admits physical contention and
   [Autotune.on_candidate_measured] scripts the reading, indexed by its admission ordinal). Each
   search runs one beam round: this computation's seeds dedup to two timed candidates on cc, too few
   to show what an abandonment cuts off: - the verdict itself, on gh-719's recorded steps and on its
   margin boundary; - [Autotune.tune ?abandon] executed: a hopeless search stops after exactly
   [beam_width] timed candidates and reports the abandonment; the negative controls (a flip within
   the ratio that then wins, and one far behind the incumbent's FINAL best but not at equal depth)
   run to completion; and the record survives a schedule-cache replay; - [Train.tune_placements] end
   to end, with [autotune_progress] on: a hopeless flip is abandoned and reported in the progress
   record, and the A/B winner ships; a flip that becomes profitable is searched in full and ships;
   and a warm chain replays its abandonment even with every placement-level key stated
   (gh-ocannl-1192), every key of the untuned regime's model pick (gh-ocannl-1241), or keys the
   search reads stated at their defaults in other spellings (gh-ocannl-1272), or every key a cc
   search never reads stated off its default (gh-ocannl-1331), while a key the search reads, stated
   off its default, still loses the abandonment record. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let approx_tol _ = 1e-4
let n = 8
let k = 2
let ratio = Autotune.flip_abandon_ratio ~margin:1.25 ()
let rule incumbent_steps = { Autotune.incumbent_steps; trailing_ratio = ratio }
let abandons incumbent steps = Option.is_some (Autotune.abandon_verdict (rule incumbent) ~k ~steps)

(* gh-719's search trajectories (autotune-progress lines of the approximate cuda cell), as the best
   after each admitted timing where it changed. *)
let arm_a = [ (1, 80.6267); (208, 23.0120); (209, 6.8624) ]
let arm_b = [ (1, 86.6251); (264, 26.6355); (265, 9.1411) ]
let flip_max_logits = [ (1, 161.4671); (207, 103.2327); (208, 101.5021) ]
let flip_n242_k = [ (1, 136.6943); (4, 136.5825); (208, 81.9251); (209, 61.6913) ]

let verdicts () =
  p "the default trailing ratio is the default margin squared"
    (Float.equal ratio 1.5625 && Float.equal (Autotune.flip_abandon_ratio ()) 1.5625);
  p "gh-719's flips trail arm A at equal depth by more than the ratio, and are abandoned"
    (abandons arm_a flip_max_logits && abandons arm_a flip_n242_k);
  p "arm B, the other direction a flip can take, does not trail arm A by the ratio"
    (not (abandons arm_a arm_b));
  p "against arm A's FINAL best, arm A itself would have looked hopeless at that depth"
    Float.(Autotune.best_after arm_a k > ratio *. Autotune.best_after arm_a 209);
  let inc = [ (1, 4.0) ] in
  p "trailing by exactly the ratio keeps searching" (not (abandons inc [ (1, 6.25) ]));
  p "trailing by one ulp more is abandoned" (abandons inc [ (1, Float.one_ulp `Up 6.25) ]);
  p "the verdict reads the best after k timings, not the first one"
    (not (abandons inc [ (1, 7.0); (2, 6.0) ]));
  p "an incumbent that timed fewer than k compares at its final best"
    (Float.equal (Autotune.best_after [ (1, 4.0) ] k) 4.0);
  p "an incumbent with no timed record abandons nothing" (not (abandons [] [ (1, 1e9) ]))

(* One measurement script: the [i]-th admitted window (1-based) measures [script i]. Counts the
   admitted windows through [on_candidate_timed], the tuner's own count. *)
let with_clock script f =
  let timed = ref 0 in
  let r, _ =
    Scripted_search.scripted
      ~measure:(fun w -> script w.Scripted_search.ordinal)
      (fun () ->
        Autotune.Seam.with_value Autotune.on_candidate_timed
          (fun _ ~timed_so_far:_ -> Int.incr timed)
          f)
  in
  (r, !timed)

(* Opposing controls use the production dispersion rule to manufacture a refused physical window.
   They are deterministic even on a quiet host, and exercise the same admission function every
   executed search uses. *)
exception Script_failure

let window_admission_controls () =
  let window =
    Autotune.window_result
      (List.map [ 1.; 3.; 3. ] ~f:(fun ms -> { Autotune.per_launch_ms = ms; contention_ms = ms }))
  in
  let measured = ref 0 in
  let old = Autotune.Seam.get Autotune.on_candidate_measured in
  let apply window = Autotune.apply_measurement_seam ~label:"control" ~digest:"control" window in
  let refused window = Option.is_none (Autotune.admitted_timing_ms (apply window)) in
  Exn.protect
    ~finally:(fun () -> Autotune.Seam.set Autotune.on_candidate_measured old)
    ~f:(fun () ->
      ( Autotune.Seam.set Autotune.on_candidate_measured @@ fun ~label:_ ~digest:_ _ ->
        Int.incr measured;
        7. );
      p "production contention refuses a window before its measurement script"
        (window.Autotune.contended && refused window && !measured = 0);
      Autotune.with_uncontended_test_windows (fun () ->
          let scripted = apply window in
          p "the explicit scripted scope admits contention and preserves the physical sample count"
            (Option.equal Float.equal (Autotune.admitted_timing_ms scripted) (Some 7.)
            && scripted.samples = window.samples && !measured = 1);
          p_all "the scripted scope still refuses invalid physical readings"
            [ 0.; -1.; Float.nan; Float.infinity ] ~f:(fun ms -> refused { window with ms });
          p "the scripted scope admits an unbatched window at the script's reading"
            (Option.equal Float.equal
               (Autotune.admitted_timing_ms (apply { window with unbatched = true }))
               (Some 7.)
            && !measured = 2);
          p_all "the scripted scope still refuses invalid scripted readings"
            [ 0.; -1.; Float.nan; Float.infinity ] ~f:(fun ms ->
              (Autotune.Seam.set Autotune.on_candidate_measured @@ fun ~label:_ ~digest:_ _ -> ms);
              refused window);
          ( Autotune.Seam.set Autotune.on_candidate_measured @@ fun ~label:_ ~digest:_ _ ->
            raise Script_failure );
          (try Autotune.with_uncontended_test_windows (fun () -> ignore (apply window))
           with Script_failure -> ());
          (Autotune.Seam.set Autotune.on_candidate_measured @@ fun ~label:_ ~digest:_ _ -> 7.);
          p "an injected failure restores the enclosing scripted scope" (not (refused window)));
      p "leaving the scripted scope restores production contention refusal" (refused window);
      (try Autotune.with_uncontended_test_windows (fun () -> raise Script_failure)
       with Script_failure -> ());
      p "an escaping failure also restores production contention refusal" (refused window))

type run = Completed of Autotune.report | Abandoned of Autotune.report * Autotune.abandonment

let run_tune ?(cache_dir = "") ?(beam_width = k) ?(repeats = 1) ?(trailing_ratio = ratio)
    ?(with_rule = true) comp ~incumbent script =
  let abandon =
    if with_rule then Some { Autotune.incumbent_steps = incumbent; trailing_ratio } else None
  in
  let report = ref None in
  let outcome, timed =
    with_clock script (fun () ->
        match
          Autotune.tune ~search:true ~beam_width ~rounds:1 ~repeats ~timing:Autotune.Isolated
            ~cache_dir ?abandon
            ~report:(fun r -> report := Some r)
            (Context.auto ()) comp Ir.Indexing.Empty
        with
        | _ -> `Completed
        | exception Autotune.Search_abandoned ab -> `Abandoned ab)
  in
  let r = Option.value_exn !report in
  ((match outcome with `Completed -> Completed r | `Abandoned ab -> Abandoned (r, ab)), timed)

let executed_tune comp =
  (* Hopeless: every window 100 ms against an incumbent at 4 ms. *)
  let hopeless, hopeless_timed = run_tune comp ~incumbent:[ (1, 4.0) ] (fun _ -> 100.0) in
  (match hopeless with
  | Abandoned (r, ab) ->
      p "a hopeless search is abandoned after exactly beam_width timed candidates"
        (ab.Autotune.ab_timed = k && r.Autotune.candidates_timed = k && hopeless_timed = k);
      p "its report is the abandonment, carrying the verdict's numbers"
        (match r.Autotune.outcome with
        | Autotune.Abandoned ab' ->
            Poly.equal ab ab'
            && Float.equal ab.Autotune.ab_best_ms 100.0
            && Float.equal ab.Autotune.ab_incumbent_ms 4.0
            && Float.equal ab.Autotune.ab_ratio ratio
        | _ -> false);
      p "an abandonment is not a terminal failure" (Option.is_none (Autotune.terminal_failure r))
  | Completed _ -> fail "a hopeless search was not abandoned");
  (* Negative control: within the ratio at depth k, then faster than the incumbent. *)
  let winning, winning_timed =
    run_tune comp ~incumbent:[ (1, 4.0) ] (fun i -> if i <= k then 6.0 else 1.0)
  in
  (match winning with
  | Completed r ->
      p "a flip within the ratio at depth k is searched in full and finds its better time"
        (Poly.equal r.Autotune.outcome Autotune.Searched
        && Float.equal r.Autotune.best_ms 1.0
        && winning_timed > k);
      p "the search the hopeless one was cut from had more to time"
        (r.Autotune.candidates_timed > hopeless_timed);
      p "the completed search records its steps"
        (List.equal
           (fun (a, x) (b, y) -> a = b && Float.equal x y)
           r.Autotune.best_steps
           [ (1, 6.0); (k + 1, 1.0) ])
  | Abandoned _ -> fail "a flip within the ratio was abandoned");
  (* Negative control, gh-719's shape: 16.7x behind the incumbent's final best, yet within the ratio
     of where the incumbent stood at the same depth. *)
  let late, _ =
    run_tune comp ~incumbent:[ (1, 80.0); (9, 6.0) ] (fun i -> if i <= k then 100.0 else 5.0)
  in
  p "a flip far behind the incumbent's final best but not at equal depth is not abandoned"
    (match late with Completed r -> Float.equal r.Autotune.best_ms 5.0 | Abandoned _ -> false)

let clean_cache = Scripted_search.clear_cache_dir

(* The keys come from inside the entries: a filename is a digest of its key (gh-ocannl-1228). *)
let abandonment_entry ~cache_dir =
  Ir.Schedule_cache.entry_keys ~dir:cache_dir
  |> List.find_map ~f:(fun stored ->
      Option.bind (String.chop_prefix stored ~prefix:"abandonment-") ~f:(fun key ->
          Option.map (Ir.Schedule_cache.lookup_abandonment ~dir:cache_dir ~key:(Some key))
            ~f:(fun entry -> (key, entry))))

(* gh-ocannl-1136: the first run really searches and stops at k; replay may compile its baseline to
   derive the digest, but must attempt no search candidates or timings. *)
let report_of_run = function Completed r | Abandoned (r, _) -> r
let is_abandoned r = match r.Autotune.outcome with Autotune.Abandoned _ -> true | _ -> false

let is_abandonment_replay r =
  match r.Autotune.outcome with Autotune.Abandonment_replay _ -> true | _ -> false

let abandonment_replay comp =
  let cache_dir = "autotune_cache_abandonment_replay" in
  let cold () = run_tune ~cache_dir comp ~incumbent:[ (1, 4.0) ] (fun _ -> 100.0) in
  clean_cache cache_dir;
  let first, timed = cold () in
  p "the cached abandonment starts with a search of exactly beam_width timings"
    (match first with Abandoned (r, _) -> is_abandoned r && timed = k | Completed _ -> false);
  let attempts = ref 0 and baselines = ref 0 in
  let old_attempt = Autotune.Seam.get Autotune.on_candidate_attempt in
  let replay, replay_timed =
    Exn.protect
      ~finally:(fun () -> Autotune.Seam.set Autotune.on_candidate_attempt old_attempt)
      ~f:(fun () ->
        ( Autotune.Seam.set Autotune.on_candidate_attempt @@ fun label ->
          if String.equal label "baseline" then Int.incr baselines else Int.incr attempts );
        cold ())
  in
  p "the cold abandonment has no refused windows"
    ((report_of_run first).Autotune.timings_contended = 0);
  p "an abandoned flip is not searched on replay"
    (match replay with
    | Abandoned (r, ab) ->
        !baselines = 1 && !attempts = 0 && replay_timed = 0 && r.Autotune.candidates_timed = 0
        && is_abandonment_replay r && ab.Autotune.ab_timed = k && Float.equal ab.ab_best_ms 100.0
    | Completed _ -> false);
  let provenance = Bench_harness.tune_arms () in
  (match first with Abandoned (r, _) -> Bench_harness.collect_search provenance r | _ -> ());
  p "the harness counts the cold abandonment as a search" (provenance.searches = 1);
  let provenance = Bench_harness.tune_arms () in
  (match replay with Abandoned (r, _) -> Bench_harness.collect_search provenance r | _ -> ());
  p "the harness counts the abandoned prefix replay as a replay with no search"
    (provenance.searches = 0 && provenance.replays = 1 && provenance.no_searches = 0);
  (* Each control starts from the same abandoned search; a stale verdict must never stop a search
     whose shape or incumbent no longer justifies it. *)
  let control ?beam_width ?repeats ?trailing_ratio ?with_rule incumbent =
    clean_cache cache_dir;
    let prefix, _ = cold () in
    p "the invalidation control starts from a cached abandonment"
      (match prefix with
      | Abandoned (r, _) ->
          r.Autotune.timings_contended = 0 && is_abandoned r
          && Option.is_some (abandonment_entry ~cache_dir)
      | Completed _ -> false);
    let result =
      run_tune ~cache_dir ?beam_width ?repeats ?trailing_ratio ?with_rule comp ~incumbent (fun _ ->
          100.0)
    in
    result
  in
  let other_beam, bt = control ~beam_width:(k + 1) [ (1, 4.0) ] in
  p "another beam width searches before abandoning at its own depth"
    (match other_beam with Abandoned (_, ab) -> bt = k + 1 && ab.ab_timed = k + 1 | _ -> false);
  let other_repeats, rt = control ~repeats:2 [ (1, 4.0) ] in
  p "another sampling shape searches before abandoning"
    (rt = k && match other_repeats with Abandoned _ -> true | _ -> false);
  let weaker, wt = control [ (1, 80.0) ] in
  p "a weaker incumbent invalidates the cached abandonment and the full search runs"
    (match weaker with
    | Completed r -> Poly.equal r.outcome Autotune.Searched && wt > k
    | _ -> false);
  let winner, winner_timed = cold () in
  p "the completed invalidation search has no refused windows"
    ((report_of_run weaker).Autotune.timings_contended = 0);
  p "a completed winner takes precedence over the older abandonment record"
    (match winner with
    | Completed r -> Poly.equal r.outcome Autotune.Cache_replay && winner_timed = 0
    | _ -> false);
  let looser, lt = control ~trailing_ratio:30.0 [ (1, 4.0) ] in
  p "a looser margin invalidates the cached abandonment"
    (match looser with
    | Completed r -> Poly.equal r.outcome Autotune.Searched && lt > k
    | _ -> false);
  let no_rule, nt = control ~with_rule:false [ (1, 4.0) ] in
  p "a call without an abandonment rule searches normally"
    (match no_rule with
    | Completed r -> Poly.equal r.outcome Autotune.Searched && nt > k
    | _ -> false);
  let absent, at = control [] in
  p "an incumbent with no record invalidates the cached abandonment"
    (match absent with
    | Completed r -> Poly.equal r.outcome Autotune.Searched && at > k
    | _ -> false);
  clean_cache cache_dir;
  let prefix, _ = cold () in
  let entry = abandonment_entry ~cache_dir in
  Option.iter entry ~f:(fun (key, entry) ->
      Ir.Schedule_cache.store_abandonment ~dir:cache_dir ~key:(Some key)
        { entry with source_digest = "wrong-digest" });
  let mismatched, mt = cold () in
  p "the digest control starts from an abandonment without refused windows"
    ((report_of_run prefix).Autotune.timings_contended = 0);
  p "a mismatched abandonment digest is rejected before the flip searches again"
    (Option.is_some entry
    && match mismatched with Abandoned (r, _) -> is_abandoned r && mt = k | _ -> false);
  (* A refused window invalidates a prefix even if k later timings were admitted. The measurement
     seam deliberately refuses the first window; a retry must search again. *)
  clean_cache cache_dir;
  let refused, _ =
    run_tune ~cache_dir comp ~incumbent:[ (1, 4.0) ] (fun i -> if i = 1 then Float.nan else 100.0)
  in
  let retry, retry_timed = cold () in
  p "an abandonment with a refused window is not cached"
    ((report_of_run refused).Autotune.timings_contended > 0
    && match retry with Abandoned (r, _) -> is_abandoned r && retry_timed = k | _ -> false);
  clean_cache cache_dir

(* The warm path: an incumbent whose search replays from the schedule cache still carries the timed
   record a flip is abandoned against. The scripted scope guarantees cacheable physical windows; the
   separate refusal control above checks that a deliberately invalid reading is not cached. *)
let cache_replay comp =
  let tune_once ?(beam_width = k) ?(repeats = 1) () =
    let report = ref None in
    let _ =
      with_clock
        (fun i -> if i <= 1 then 3.0 else 2.0)
        (fun () ->
          Autotune.tune ~search:true ~beam_width ~rounds:0 ~repeats ~timing:Autotune.Isolated
            ~cache_dir:"autotune_cache_flip_abandonment"
            ~report:(fun r -> report := Some r)
            (Context.auto ()) comp Ir.Indexing.Empty)
    in
    Option.value_exn !report
  in
  (* The dune rule sets, on the command line, [cpu_schedule_min_work] off its default and
     [autotune_keep_fraction] at it (["1"] against the read site's ["1."]), both Search_shaping, and
     [autotune_progress] (Execution_neutral). Only a value off its default is identity
     (gh-ocannl-1272). *)
  let shape = Utils.config_class_fingerprint Utils.Search_shaping in
  p
    "the trajectory's identity carries the Search_shaping key set off its default, not the one set \
     at it, and no other class's"
    (String.is_substring shape ~substring:"cpu_schedule_min_work=32768;"
    && (not (String.is_substring shape ~substring:"autotune_keep_fraction"))
    && not (String.is_substring shape ~substring:"autotune_progress"));
  clean_cache "autotune_cache_flip_abandonment";
  let first = tune_once () in
  let second = tune_once () in
  (* The cache key carries neither the beam width nor the repeats, so these replay the same entry;
     its trajectory was timed in another candidate order, or under another sampling, so it must not
     stand as an equal-depth record. *)
  let other_beam = tune_once ~beam_width:(k + 1) () in
  let other_repeats = tune_once ~repeats:2 () in
  clean_cache "autotune_cache_flip_abandonment";
  p "a replayed incumbent carries the storing search's timed record"
    (Poly.equal second.Autotune.outcome Autotune.Cache_replay
    && (not (List.is_empty first.Autotune.best_steps))
    && List.equal
         (fun (a, x) (b, y) -> a = b && Float.equal x y)
         second.Autotune.best_steps first.Autotune.best_steps);
  let replays_no_record (r : Autotune.report) =
    Poly.equal r.Autotune.outcome Autotune.Cache_replay
    && abandons second.Autotune.best_steps [ (1, 1e9) ]
    && not (abandons r.Autotune.best_steps [ (1, 1e9) ])
  in
  p "a replay under another beam width abandons nothing, where the same shape's replay would"
    (replays_no_record other_beam);
  p "a replay under other repeats abandons nothing, where the same shape's replay would"
    (replays_no_record other_repeats)

let field = Stderr_capture.Progress.field

(* Runs [f] with stderr captured (and echoed back), answering its result with the progress lines it
   wrote. *)
let with_stderr_captured f =
  let result, lines = Stderr_capture.lines f in
  (result, Stderr_capture.Progress.of_lines lines)

(* [Train.tune_placements] with one flip: arm A's windows measure 4 ms, arm B's 50 ms, and the
   flip's per [flip_script] (1-based within the flip's search). The searches are told apart by how
   many reports have been delivered when a window is admitted: A's search delivers the first, B's
   the second. *)
exception Arm_a_dies

let executed_chain ?fail_arm_a_at ?(cache_dir = "") comp t2 expected ~flip_script =
  let arm_reports = ref [] and flip_reports = ref [] and shipped = ref [] in
  let delivered () = List.length !arm_reports + List.length !flip_reports in
  (* [fail_arm_a_at]: arm A's search dies as its attempt of that ordinal starts, through the
     containment tests' fault-injection seam — after it has timed something, so its report carries a
     partial record. *)
  let arm_a_attempts = ref 0 in
  let old_attempt = Autotune.Seam.get Autotune.on_candidate_attempt in
  ( Autotune.Seam.set Autotune.on_candidate_attempt @@ fun _ ->
    if delivered () = 0 then (
      Int.incr arm_a_attempts;
      if Option.exists fail_arm_a_at ~f:(fun n -> !arm_a_attempts = n) then raise Arm_a_dies) );
  let flip_window = ref 0 in
  let script _ =
    match delivered () with
    | 0 -> 4.0
    | 1 -> 50.0
    | _ ->
        Int.incr flip_window;
        flip_script !flip_window
  in
  let (got, _), lines =
    with_stderr_captured (fun () ->
        Exn.protect
          ~finally:(fun () -> Autotune.Seam.set Autotune.on_candidate_attempt old_attempt)
          ~f:(fun () ->
            with_clock script (fun () ->
                let ctx, routine =
                  Train.tune_placements ~beam_width:k ~rounds:1 ~repeats:1 ~cache_dir
                    ~placement_store:false
                    ~report:(fun r -> arm_reports := r :: !arm_reports)
                    ~flip_report:(fun r -> flip_reports := r :: !flip_reports)
                    ~on_ship:(fun s -> shipped := s.Train.ship_arm :: !shipped)
                    ~inline_flips:1 (Context.auto ()) t2 comp Ir.Indexing.Empty
                in
                let ctx = Context.run ctx routine in
                Context.get_values ctx t2.Tensor.value)))
  in
  p_close "the shipped routine computes the plain compile's values" got expected ~tol:approx_tol;
  let events name =
    List.filter lines ~f:(fun f -> Option.equal String.equal (field f "event") (Some name))
  in
  (List.rev !arm_reports, List.rev !flip_reports, !shipped, events)

(* The failed-arm-A claim (gh-ocannl-1127). The abandonment verdict is taken as an attempt STARTS
   with [k] timings admitted, so a flip that was not abandoned and timed at most [k] candidates may
   never have been judged — on a loaded box every window of it can be refused as contended. That
   case is undecided; outside it the claim is the count-bearing one. These helpers now pin the
   explicit refusal controls, while the ordinary scripted runs assert their outcomes without skips.
   An abandonment always leaves the claim decidable. *)
let searched_in_full (r : Autotune.report) =
  Poly.equal r.Autotune.outcome Autotune.Searched && r.Autotune.candidates_timed > k

let decidable (r : Autotune.report) =
  r.Autotune.timings_contended = 0 || r.Autotune.candidates_timed > k
  || match r.Autotune.outcome with Autotune.Abandoned _ -> true | _ -> false

let () =
  verdicts ();
  window_admission_controls ();
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ "mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  (* A pointwise product feeding a relu: its product is a policy-virtual intermediate, so the chain
     has a [Materialize] flip to try (inline_flip_tune's computation, for the same reason). *)
  let%op mc = ma *. mb in
  let%op t2 = relu mc in
  ignore mc;
  let comp = Train.forward t2 in
  let ctx_ref, routine_ref = Context.compile (Context.auto ()) comp Ir.Indexing.Empty in
  let ctx_ref = Context.run ctx_ref routine_ref in
  let expected = Context.get_values ctx_ref t2.Tensor.value in
  executed_tune comp;
  cache_replay comp;
  abandonment_replay comp;
  p "autotune_progress is on for this run" (Autotune.progress_enabled ());
  (* A hopeless flip: abandoned, reported, and the A/B winner ships. *)
  let _, flips, shipped, events = executed_chain comp t2 expected ~flip_script:(fun _ -> 100.0) in
  p "the hopeless flip's report is an abandonment after beam_width timed candidates"
    (match flips with
    | [ r ] -> (
        match r.Autotune.outcome with
        | Autotune.Abandoned ab -> ab.Autotune.ab_timed = k && r.Autotune.candidates_timed = k
        | _ -> false)
    | _ -> false);
  p "the A/B winner ships" (List.equal String.equal shipped [ "A" ]);
  p "the progress record closes the flip's search as abandoned"
    (List.exists (events "search_done") ~f:(fun f ->
         Option.equal String.equal (field f "outcome") (Some "abandoned")));
  p "the flip's arm_done says abandoned, after beam_width timings, against the incumbent's 4 ms"
    (match List.filter (events "arm_done") ~f:(fun f -> Option.is_some (field f "flip")) with
    | [ f ] ->
        Option.equal String.equal (field f "result") (Some "abandoned")
        && Option.equal String.equal (field f "after") (Some (Int.to_string k))
        && Option.equal String.equal (field f "incumbent_ms") (Some "4.0000")
    | _ -> false);
  p "flips_done counts the abandonment among the measured flips"
    (match events "flips_done" with
    | [ f ] ->
        Option.equal String.equal (field f "measured") (Some "1")
        && Option.equal String.equal (field f "abandoned") (Some "1")
        && Option.equal String.equal (field f "improved") (Some "false")
    | _ -> false);
  (* Two intermediates: a single materialization flip must differ from arm B, which materializes
     both. With only one intermediate the cold flip would replay B's winner. *)
  let%op chain_mc = ma *. mb in
  let%op chain_md = chain_mc *. ma in
  let%op chain_t = relu chain_md in
  let chain_comp = Train.forward chain_t in
  let chain_ctx, chain_routine = Context.compile (Context.auto ()) chain_comp Ir.Indexing.Empty in
  let chain_ctx = Context.run chain_ctx chain_routine in
  let chain_expected = Context.get_values chain_ctx chain_t.Tensor.value in
  let chain_cache_dir = "autotune_cache_abandoned_chain" in
  clean_cache chain_cache_dir;
  let cold_arms, cold_flips, cold_shipped, _ =
    executed_chain ~cache_dir:chain_cache_dir chain_comp chain_t chain_expected
      ~flip_script:(fun _ -> 100.0)
  in
  p "the cold cached flip chain really searches and abandons a distinct flip"
    (match cold_flips with
    | [ r ] -> (
        match r.Autotune.outcome with Autotune.Abandoned _ -> r.candidates_timed = k | _ -> false)
    | _ -> false);
  let clean_chain =
    match (cold_arms, cold_flips) with
    | [ a; b ], [ f ] ->
        a.Autotune.timings_contended = 0 && b.timings_contended = 0 && f.timings_contended = 0
    | _ -> false
  in
  let arms, flips, shipped, _ =
    executed_chain ~cache_dir:chain_cache_dir chain_comp chain_t chain_expected
      ~flip_script:(fun _ -> 100.0)
  in
  p "the cold placement arms and flip have no refused windows" clean_chain;
  p_all ~min:2 "the warm flip chain replays both placement arms" arms ~f:(fun r ->
      Poly.equal r.Autotune.outcome Autotune.Cache_replay);
  p "the warm flip chain replays the abandonment and ships the same winner"
    ((not (List.is_empty cold_shipped))
    && List.equal String.equal shipped cold_shipped
    && match flips with [ r ] -> is_abandonment_replay r && r.candidates_timed = 0 | _ -> false);
  (* gh-ocannl-1192: the keys that steer the placement level above any single search, stated in
     configuration with values that change nothing here (the arguments outrank them, the rest are
     their defaults). On rog's CUDA gpt2_mini cell a warm chain run under
     [tune_placement_store=false] -- the documented way to compare the arms afresh -- searched every
     abandoned flip in full: the key had entered the trajectory identity, so the replayed incumbent
     carried no timed record and no abandonment record matched. The list is checked against the
     class, so a key classified into it later must be stated here too. *)
  let placement_keys =
    [
      ("tune_inline_flips", "7");
      (* A call budget no search here comes near: stated, it reaches every search as a share. *)
      ("tune_call_budget_seconds", "100000");
      ("tune_flip_ordering", "profitable");
      ("tune_flip_profit_margin", "1.25");
      ("tune_ship_arm", "auto");
      ("tune_placement_store", "false");
    ]
  in
  let class_keys cls =
    List.sort ~compare:String.compare
      (List.concat_map Utils.config_key_classification ~f:(fun (c, _, keys) ->
           if Poly.equal c cls then keys else []))
  in
  let same_keys stated cls =
    List.equal String.equal
      (List.sort ~compare:String.compare (List.map stated ~f:fst))
      (class_keys cls)
  in
  (* Runs the warm chain with [keys] stated in the configuration file, returning whether each took
     effect, whether the search-trajectory identity stayed what it was, and the chain's outcome. *)
  (* The search-trajectory identity's configuration part, as [Autotune.tune] computes it for this
     chain's backend and device. *)
  let identity () =
    Autotune.search_shaping_identity ~facts:(Context.backend_facts chain_ctx)
      ~limits:(Context.hardware_limits chain_ctx)
  in
  let warm_chain_with_stated keys =
    let shape_before = identity () in
    List.iter keys ~f:(fun (key, data) -> Utils.state_config ~key ~data);
    Exn.protect
      ~finally:(fun () -> List.iter keys ~f:(fun (key, _) -> Utils.unstate_config key))
      ~f:(fun () ->
        let stated =
          List.for_all keys ~f:(fun (key, data) ->
              Option.equal String.equal
                (Option.map (Utils.profile_key_source key) ~f:fst)
                (Some data))
        in
        ( stated,
          String.equal shape_before (identity ()),
          executed_chain ~cache_dir:chain_cache_dir chain_comp chain_t chain_expected
            ~flip_script:(fun _ -> 100.0) ))
  in
  let replays_abandonment (arms, flips, shipped, _) =
    List.length arms = 2
    && List.for_all arms ~f:(fun r -> Poly.equal r.Autotune.outcome Autotune.Cache_replay)
    && List.equal String.equal shipped cold_shipped
    && match flips with [ r ] -> is_abandonment_replay r && r.candidates_timed = 0 | _ -> false
  in
  p "they are exactly the Placement_shaping class"
    (same_keys placement_keys Utils.Placement_shaping);
  (* This control states a generous call budget. Its remaining share in the trace must be
     independent of how long the warm lookups took. *)
  let stated, shape_unchanged, ((arms, _, _, _) as chain) =
    Autotune.Seam.with_value Autotune.call_budget_elapsed (fun _ -> 0.) @@ fun () ->
    warm_chain_with_stated placement_keys
  in
  p "the placement-level keys are stated for the warm chain" stated;
  p "stating them leaves the search-trajectory identity unchanged" shape_unchanged;
  p_all ~min:2 "under them the warm flip chain still replays both placement arms" arms ~f:(fun r ->
      Poly.equal r.Autotune.outcome Autotune.Cache_replay);
  p "under them the warm flip chain still replays the abandonment and ships the same winner"
    (replays_abandonment chain);
  (* gh-ocannl-1241: the keys of the untuned regime's untimed pick, stated at their defaults. Only
     [Autotune.model_default] reads them -- it times nothing and never touches the schedule cache --
     yet while they were [Search_shaping], stating [model_default_placements=0] changed the identity
     and the warm chain searched its abandoned flip in full. (The seeded plan's keys,
     [gpu_default_*], left this class in gh-ocannl-1388: the search seeds that plan first.) *)
  let model_keys =
    [
      ("model_default_schedule", "false");
      ("model_default_placements", "0");
      ("model_default_geometry_lattice", "false");
      (* gh-ocannl-1253: the ranking score's capacity and cache bandwidth, at their defaults (the
         backend's advisories). *)
      ("model_cache_capacity", "");
      ("model_cache_bandwidth", "");
      (* gh-ocannl-1442: its scalar issue rate and DRAM rate, likewise. *)
      ("model_issue_rate", "");
      ("model_dram_bandwidth", "");
      (* gh-ocannl-1495: its tile-MMA and device-gather rates, likewise. *)
      ("model_mma_rate", "");
      ("model_device_gather_rate", "");
      (* gh-ocannl-1479: its launch fill's two constants, likewise. *)
      ("model_multiprocessors", "");
      ("model_fill_threads", "");
      (* gh-ocannl-1639: its ILP cap, likewise. *)
      ("model_fill_chains", "");
      (* gh-ocannl-1600: its memory-transaction rate, likewise. *)
      ("model_transaction_rate", "");
      ("model_workgroup_bytes_per_multiprocessor", "");
      (* gh-ocannl-1821: its staged-copy rate, likewise. *)
      ("model_staged_copy_rate", "");
      (* gh-ocannl-2280: its staged-idle rate, likewise. *)
      ("model_staged_idle_rate", "");
      (* gh-ocannl-2262: its shared-load rate and its fill's lane group, likewise. *)
      ("model_shared_load_rate", "");
      ("model_fill_lane_width", "");
      (* gh-ocannl-2516: its workgroup-barrier rate, likewise. *)
      ("model_barrier_rate", "");
    ]
  in
  p "they are exactly the Untimed_model class" (same_keys model_keys Utils.Untimed_model);
  let stated, shape_unchanged, chain = warm_chain_with_stated model_keys in
  p "the untimed-model keys are stated for the warm chain" stated;
  p "stating them leaves the search-trajectory identity unchanged" shape_unchanged;
  p
    "under them the warm flip chain still replays both arms and the abandonment, and ships the \
     same winner"
    (replays_abandonment chain);
  (* gh-ocannl-1272: keys [Autotune.tune] does read, stated at their defaults in spellings their
     read sites do not use. The identity compares values against the built-in default, so they key
     nothing; while it rendered every key some source sets, each of them cost the warm chain its
     records, which is what the control below still shows for a value off the default. *)
  let read_key = "autotune_split_reduce_max_sites" in
  let default_keys =
    [
      (read_key, "08"); ("autotune_bound_pruning", "0"); ("autotune_register_tile_rm_twin", "False");
    ]
  in
  p_all ~min:3
    "they are search-shaping keys, stated at their registered defaults but not in those defaults' \
     spelling"
    default_keys ~f:(fun (key, data) ->
      List.mem (class_keys Utils.Search_shaping) key ~equal:String.equal
      &&
      match Utils.registered_config_default key with
      | Some (kind, default) ->
          (not (String.equal data default))
          && Option.equal String.equal
               (Utils.canonical_config_value kind data)
               (Utils.canonical_config_value kind default)
      | None -> false);
  let stated, shape_unchanged, chain = warm_chain_with_stated default_keys in
  p "the search-shaping keys are stated at their defaults for the warm chain" stated;
  p "stating them at their defaults leaves the search-trajectory identity unchanged" shape_unchanged;
  p
    "under them the warm flip chain still replays both arms and the abandonment, and ships the \
     same winner"
    (replays_abandonment chain);
  (* gh-ocannl-1331: the search-shaping keys a cc search never reads -- the GPU presets, lane modes
     and fission mapping, and the seeded plan's [gpu_default_*] -- stated OFF their defaults. They
     used to change the cc identity, so stating one cost a warm chain its records; now the identity
     leaves them out ([Autotune.search_shaping_key_read]). Valid values: the claim is about the
     identity, which a valid statement is the case for; that the placement level above the search
     reads none of the lane keys on cc either is [placement_surface]'s claim (gh-ocannl-1430). A
     keyword's off-default mode is named below, its modes being its read site's. *)
  let backend = Context.backend_name chain_ctx in
  let search_keys = class_keys Utils.Search_shaping in
  let unread =
    List.filter search_keys ~f:(fun key ->
        not (Autotune.search_shaping_key_read ~facts:(Context.backend_facts_of_name backend) key))
  in
  p_all ~min:8 "every gpu_ search-shaping key is one a cc search does not read"
    (List.filter search_keys ~f:(String.is_prefix ~prefix:"gpu_"))
    ~f:(List.mem unread ~equal:String.equal);
  let keyword_modes =
    [
      ("gpu_lane_preamble_reduction", "duplicated");
      ("gpu_lane_all_reduce_simdgroups", "2");
      ("gpu_serial_lanes", "admitted");
      ("gpu_default_sketch_min_reduction", "64");
    ]
  in
  let off_default key =
    match Utils.registered_config_default key with
    | Some (Utils.Flag, default) ->
        Some (if String.equal (String.lowercase default) "true" then "false" else "true")
    | Some (Utils.Integer, default) -> Some (Int.to_string (Int.of_string default + 1))
    | Some (Utils.Keyword, default) ->
        Option.filter (List.Assoc.find keyword_modes key ~equal:String.equal) ~f:(fun mode ->
            not (String.equal mode default))
    | _ -> None
  in
  let off = List.map unread ~f:(fun key -> (key, off_default key)) in
  p_all ~min:8 "each key a cc search does not read has an off-default value to state" off
    ~f:(fun (_, value) -> Option.is_some value);
  let stated, shape_unchanged, chain =
    warm_chain_with_stated
      (List.filter_map off ~f:(fun (key, v) -> Option.map v ~f:(fun v -> (key, v))))
  in
  p "the keys a cc search does not read are stated off their defaults for the warm chain" stated;
  p "stating them leaves the cc search-trajectory identity unchanged" shape_unchanged;
  p
    "under them the warm flip chain still replays both arms and the abandonment, and ships the \
     same winner"
    (replays_abandonment chain);
  (* The control: the same key [Autotune.tune] reads, stated OFF its default, changes the identity,
     and the same warm chain then has no record to abandon against -- so the claims above are ones
     the chain can fail. Here that means a full search of the flip (no crown was ever cached for it,
     only its abandonment), which caches a crown; hence this leg comes last. The value changes no
     candidate here (the computation has no reduction to split), only the identity. *)
  let stated, shape_unchanged, (arms, flips, _, _) = warm_chain_with_stated [ (read_key, "7") ] in
  p "the control key is stated off its default for the warm chain" stated;
  p "stating a key the search reads off its default changes the search-trajectory identity"
    (not shape_unchanged);
  p_all ~min:2 "under it the warm chain still replays both placement arms" arms ~f:(fun r ->
      Poly.equal r.Autotune.outcome Autotune.Cache_replay);
  p "but no longer replays the flip's abandonment: nothing was recorded under this identity"
    (match flips with [ r ] -> not (is_abandonment_replay r) | _ -> false);
  clean_cache chain_cache_dir;
  (* The negative control: within the ratio at depth k, then faster than arm A — searched in full,
     and it ships. *)
  let _, flips, shipped, events =
    executed_chain comp t2 expected ~flip_script:(fun i -> if i <= k then 5.0 else 1.0)
  in
  p "a flip that becomes profitable is searched in full"
    (match flips with
    | [ r ] -> Poly.equal r.Autotune.outcome Autotune.Searched && r.Autotune.candidates_timed > k
    | _ -> false);
  p "and the refined placement ships" (List.equal String.equal shipped [ "flip" ]);
  p "flips_done reports no abandonment and an improvement"
    (match events "flips_done" with
    | [ f ] ->
        Option.equal String.equal (field f "abandoned") (Some "0")
        && Option.equal String.equal (field f "improved") (Some "true")
    | _ -> false);
  (* A failed arm A abandons nothing: its partial record is no incumbent, and a flip from its
     context may be what ships. The same hopeless flip is searched in full. *)
  let arms, flips, shipped, _ =
    executed_chain ~fail_arm_a_at:3 comp t2 expected ~flip_script:(fun _ -> 100.0)
  in
  p "arm A died after timing something"
    (match arms with
    | a :: _ ->
        Option.is_some (Autotune.terminal_failure a)
        && a.Autotune.candidates_timed = k && a.Autotune.timings_contended = 0
        && not (List.is_empty a.Autotune.best_steps)
    | [] -> false);
  p "against a failed arm A the hopeless flip is searched in full"
    (match flips with [ r ] -> searched_in_full r | _ -> false);
  p "and arm B, the only better shippable result, ships" (List.equal String.equal shipped [ "B" ]);
  (* The negative control of the decidability rule: the same flip report, had it been abandoned
     after [k] timings with its other windows contended, opens the gate and fails the claim. *)
  p "a contended flip abandoned against a failed arm A would still fail the claim"
    (match flips with
    | [ r ] ->
        let ab =
          { Autotune.ab_timed = k; ab_best_ms = 100.0; ab_incumbent_ms = 4.0; ab_ratio = ratio }
        in
        let wrong =
          {
            r with
            Autotune.outcome = Autotune.Abandoned ab;
            candidates_timed = k;
            timings_contended = 5;
          }
        in
        decidable wrong && not (searched_in_full wrong)
    | _ -> false);
  (* The issue's regime, reproduced through the synthetic clock: every flip window reads NaN, which
     the admission gate refuses exactly as a contended window. Nothing was timed, so nothing can
     have been judged. This deliberately refused control remains undecided. *)
  let _, flips, _, _ =
    executed_chain ~fail_arm_a_at:3 comp t2 expected ~flip_script:(fun _ -> Float.nan)
  in
  p "a flip whose every window is refused is left undecided, not failed"
    (match flips with
    | [ r ] ->
        r.Autotune.candidates_timed = 0 && r.Autotune.timings_contended > 0 && not (decidable r)
    | _ -> false)
