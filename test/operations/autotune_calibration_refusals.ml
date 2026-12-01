(* gh-ocannl-2523: Autotune's calibration TSV records refused candidates with their admission and
   settle status (14 columns, empty measured_ms cell) alongside admitted rows, so offline readers
   can distinguish a refused candidate from one that was never timed without disturbing [Cal.fit].

   Pins: - Every [Autotune.batch_admission] and [Autotune.batch_settle] constructor round-trips
   through [Ir.Cost_model.Calibration.to_line] / [of_line] in the 14-column schema. - End-to-end
   [Autotune.tune] on [Context.cpu ()] emits 14-column rows for admitted searches as well as
   searches whose windows are refused for host contention ([refused_contended]) or a degenerate
   clock reading ([refused_unreadable]), baseline included, matching each search's report counts and
   settle exits. - [Cal.fit] over the mixed admitted+refused TSV matches [Cal.fit] over the admitted
   rows alone. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Cal = Ir.Cost_model.Calibration
open Verdict.Claims

let all_admissions =
  let check_exhaust (a : Autotune.batch_admission) =
    match a with Admitted | Refused_unbatched | Refused_contended | Refused_unreadable -> a
  in
  List.map
    [ Autotune.Admitted; Refused_unbatched; Refused_contended; Refused_unreadable ]
    ~f:check_exhaust

let all_settles =
  let check_exhaust (s : Autotune.batch_settle) =
    match s with
    | Isolated_objective | Single_estimate | Singles_reach_target | Singles_far_over_target
    | Prior_depth | Measured_batch | Affine_projection | Wall_scaled | Cap_measured | Cap_unresolved
    | Budget_exhausted ->
        s
  in
  List.map
    [
      Autotune.Isolated_objective;
      Single_estimate;
      Singles_reach_target;
      Singles_far_over_target;
      Prior_depth;
      Measured_batch;
      Affine_projection;
      Wall_scaled;
      Cap_measured;
      Cap_unresolved;
      Budget_exhausted;
    ]
    ~f:check_exhaust

let rows_dim = 8
let cols_dim = 16

let av =
  Array.init (rows_dim * cols_dim)
    ~f:(Ll_test.cycle_flat ~dims:[| rows_dim; cols_dim |] ~modulus:11 ~offset:(-2.5) ~stride:0.5)

let run_search ~tag ~scope ~script =
  let a = TDSL.ndarray av ~label:[ tag ^ "_a" ] ~output_dims:[ rows_dim; cols_dim ] () in
  let%op y = a ++ "ij => i" in
  Train.set_materialized y.Tensor.value;
  let comp = Train.forward y in
  let ctx = Context.cpu () in
  let report = ref None in
  let observed = ref [] in
  let recording_script ~label ~digest ms =
    observed := (label, Autotune.digest_tag digest) :: !observed;
    script ~label ~digest ms
  in
  let _ctx, _routine =
    scope (fun () ->
        Autotune.Seam.with_value Autotune.on_candidate_measured recording_script (fun () ->
            Autotune.tune ~name:tag ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
              ~report:(fun r -> report := Some r)
              ctx comp Ir.Indexing.Empty))
  in
  (Option.value_exn ~here:[%here] !report, List.rev !observed)

let sort_identities xs =
  List.sort xs ~compare:(fun (l1, d1) (l2, d2) ->
      match String.compare l1 l2 with 0 -> String.compare d1 d2 | c -> c)

let equal_identities a b =
  List.equal
    (fun (l1, d1) (l2, d2) -> String.equal l1 l2 && String.equal d1 d2)
    (sort_identities a) (sort_identities b)

let row_identities rows = List.map rows ~f:(fun r -> (r.Cal.label, r.Cal.digest))

let settle_multiset_of_report (r : Autotune.report) =
  List.concat_map r.Autotune.timing_decisions ~f:(fun (settle, _adm, count) ->
      List.init count ~f:(fun _ -> Autotune.batch_settle_name settle))
  |> List.sort ~compare:String.compare

let () =
  (* 1. Schema vocabulary round-trip pin: every admission x settle combination Autotune can emit. *)
  let combos =
    List.concat_map all_admissions ~f:(fun adm ->
        List.map all_settles ~f:(fun settle -> (adm, settle)))
  in
  p_all "every Autotune admission x settle pair round-trips in 14 columns" combos
    ~f:(fun (adm, settle) ->
      let admitted = Poly.equal adm Autotune.Admitted in
      let row =
        {
          Cal.backend = "cc";
          digest = "11111111/22222222";
          routine = "vocab_pin";
          label = "cand";
          measured_ms = (if admitted then Some 1.25 else None);
          model_ms = None;
          kernels = 1;
          flops = 8;
          bytes = 16;
          flops_approx = false;
          bytes_approx = false;
          opaque = false;
          admission = Autotune.batch_admission_name adm;
          settle = Autotune.batch_settle_name settle;
        }
      in
      let line = Cal.to_line row in
      let cols = String.split line ~on:'\t' in
      let col4_ok =
        match List.nth cols 4 with
        | Some s -> if admitted then not (String.is_empty s) else String.is_empty s
        | None -> false
      in
      Int.equal (List.length cols) 14
      && col4_ok
      &&
      match Cal.of_line line with
      | Some parsed ->
          Bool.equal (Cal.is_admitted parsed) admitted
          && String.equal parsed.admission row.admission
          && String.equal parsed.settle row.settle
          && String.equal (Cal.to_line parsed) line
      | None -> false);

  (* 2. End-to-end searches appending to a fresh calibration TSV. *)
  let file = Utils.registered_text ~arg_name:"autotune_calibration_file" in
  assert (not (String.is_empty file));
  if Stdlib.Sys.file_exists file then Stdlib.Sys.remove file;

  let rep_admitted, adm_observed =
    run_search ~tag:"gh2523_admitted" ~scope:Autotune.with_uncontended_test_windows
      ~script:(fun ~label:_ ~digest:_ _ -> 2.5)
  in
  let rep_contended, _ =
    run_search ~tag:"gh2523_contended" ~scope:Autotune.with_contended_test_windows
      ~script:(fun ~label:_ ~digest:_ ms -> ms)
  in
  let rep_unreadable, unread_observed =
    run_search ~tag:"gh2523_unreadable" ~scope:Autotune.with_uncontended_test_windows
      ~script:(fun ~label:_ ~digest:_ _ -> Float.nan)
  in

  let raw_lines = if Stdlib.Sys.file_exists file then Stdio.In_channel.read_lines file else [] in
  p "calibration TSV received rows from the searches" (not (List.is_empty raw_lines));
  p_all "every emitted TSV line has 14 tab-separated columns" raw_lines ~f:(fun l ->
      Int.equal (List.length (String.split l ~on:'\t')) 14);
  let parsed_opt = List.map raw_lines ~f:Cal.of_line in
  p_all "every emitted TSV line parses cleanly via Cost_model.Calibration.of_line" parsed_opt
    ~f:Option.is_some;
  let rows = List.filter_opt parsed_opt in
  let of_routine name = List.filter rows ~f:(fun r -> String.equal r.Cal.routine name) in

  let adm_rows = of_routine "gh2523_admitted" in
  p "admitted search emitted one row per timed candidate and zero refused timings"
    (rep_admitted.Autotune.candidates_timed > 0
    && rep_admitted.Autotune.timings_contended = 0
    && List.length adm_rows = rep_admitted.Autotune.candidates_timed);
  p_exists "admitted search timed at least one non-baseline candidate" adm_observed
    ~f:(fun (label, _) -> not (String.equal label "baseline"));
  p "admitted search TSV (label, digest) multiset matches observed candidates"
    (equal_identities (row_identities adm_rows) adm_observed);
  p_all "every row from the admitted search is admitted with a settle exit" adm_rows ~f:(fun r ->
      Cal.is_admitted r
      && String.equal r.Cal.admission "admitted"
      && not (String.is_empty r.Cal.settle));
  p "admitted search TSV settle multiset matches report.timing_decisions"
    (List.equal String.equal
       (List.sort (List.map adm_rows ~f:(fun r -> r.Cal.settle)) ~compare:String.compare)
       (settle_multiset_of_report rep_admitted));

  let cont_rows = of_routine "gh2523_contended" in
  p "contended search emitted one row per refused timing and zero admitted timings"
    (rep_contended.Autotune.candidates_timed = 0
    && rep_contended.Autotune.timings_contended > 0
    && Option.is_some rep_contended.Autotune.baseline_refusal
    && List.length cont_rows = rep_contended.Autotune.timings_contended);
  p_exists "contended search recorded a refused baseline row" cont_rows ~f:(fun r ->
      String.equal r.Cal.label "baseline");
  p_exists "contended search recorded at least one refused non-baseline candidate" cont_rows
    ~f:(fun r -> not (String.equal r.Cal.label "baseline"));
  p_all "every row from the contended search is refused_contended with empty measured_ms" cont_rows
    ~f:(fun r ->
      (not (Cal.is_admitted r))
      && Option.is_none r.Cal.measured_ms
      && String.equal r.Cal.admission "refused_contended"
      && not (String.is_empty r.Cal.settle));
  p "contended search TSV settle multiset matches report.timing_decisions"
    (List.equal String.equal
       (List.sort (List.map cont_rows ~f:(fun r -> r.Cal.settle)) ~compare:String.compare)
       (settle_multiset_of_report rep_contended));

  let unread_rows = of_routine "gh2523_unreadable" in
  p "unreadable search emitted one row per refused timing and zero admitted timings"
    (rep_unreadable.Autotune.candidates_timed = 0
    && rep_unreadable.Autotune.timings_unreadable > 0
    && rep_unreadable.Autotune.timings_contended = rep_unreadable.Autotune.timings_unreadable
    && Option.is_some rep_unreadable.Autotune.baseline_refusal
    && List.length unread_rows = rep_unreadable.Autotune.timings_contended);
  p_exists "unreadable search recorded a refused baseline row" unread_rows ~f:(fun r ->
      String.equal r.Cal.label "baseline");
  p_exists "unreadable search observed at least one non-baseline candidate" unread_observed
    ~f:(fun (label, _) -> not (String.equal label "baseline"));
  p "unreadable search TSV (label, digest) multiset matches observed candidates"
    (equal_identities (row_identities unread_rows) unread_observed);
  p "contended search TSV (label, digest) multiset matches unreadable search's candidates"
    (equal_identities (row_identities cont_rows) unread_observed);
  p_all "every row from the unreadable search is refused_unreadable with empty measured_ms"
    unread_rows ~f:(fun r ->
      (not (Cal.is_admitted r))
      && Option.is_none r.Cal.measured_ms
      && String.equal r.Cal.admission "refused_unreadable"
      && not (String.is_empty r.Cal.settle));
  p "unreadable search TSV settle multiset matches report.timing_decisions"
    (List.equal String.equal
       (List.sort (List.map unread_rows ~f:(fun r -> r.Cal.settle)) ~compare:String.compare)
       (settle_multiset_of_report rep_unreadable));

  (* 3. Cal.fit over the mixed TSV matches Cal.fit over admitted rows alone. *)
  let fit_all = List.map (Cal.fit rows) ~f:Cal.report in
  let fit_admitted = List.map (Cal.fit adm_rows) ~f:Cal.report in
  p "Cal.fit over mixed admitted and refused rows equals Cal.fit over admitted rows alone"
    (List.equal String.equal fit_all fit_admitted && not (List.is_empty fit_all))
