(* gh-ocannl-755: [Autotune.time_routine] times a candidate against one of two objectives, and they
   do not crown the same candidate. [Isolated] is one launch plus one host synchronization -- the
   latency of a lone dispatch. [Queued] dispatches a calibrated batch back to back, synchronizes
   once and divides, so what is left is what the kernel sustains inside a stream that already has
   work in it, which is what a training step presents to every kernel of a layer.

   What is pinned here is the MECHANISM, not the ranking (the ranking is a device measurement; the
   tables are in the issue and the harness that produced them is [bin/projection_shape_bench.ml]).
   Two failures would silently undo the change while every timing still looked plausible: a batch
   depth that collapses to 1, which turns a queued search back into an isolated one, and a reading
   that is per BATCH rather than per launch, which inflates every candidate by the same factor and
   so leaves the ranking -- and only the ranking -- looking right.

   The dispatch counts are read off the computation itself: the routine is [n[0] += 1] on a
   materialized node, so after a timing call [n[0]] IS the number of launches that call made. That
   is an exact count of the thing under test, not a proxy for it. *)

open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Idx = Ir.Indexing
module SC = Ir.Schedule_cache

let timing_identity =
  Some
    {
      Ir.Backend_intf.device_signature = "synthetic-device";
      toolchain_signature = Some (Sexp.Atom "synthetic-compiler");
    }

open Verdict.Claims

let backend () = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

(* {1 The scope child (gh-ocannl-996's bypass path)}

   A child mode of this executable, run by the section after the instrument's below and by nothing
   else: under the test scope its argument names, it times a one-element counter routine of its own
   through [Autotune.time_routine] and makes ONE hatched claim over the reading that call returned.
   It runs before every other section and exits, so the child makes that claim and no other. Its
   records go to the directory the parent names: the sweep's own collection never sees them, since
   Verdict empties [OCANNL_TOOL_VERDICT_RECORDS] for every descendant.

   The PHYSICAL window is scripted to the opposite of the scope's verdict, on any host and backend,
   so the scope alone can account for the record (local Codex review): under the forced scope a flat
   clock ([Autotune.on_batch_wall], every batch 1 ms per launch) on a quiet host
   ([Autotune.host_load_reading]) is an admitted window; under the cleared scope a clock with three
   batches in four at 4 ms over a 1 ms floor is a dispersed one, refused for contention on a GPU
   backend outright and on a CPU backend by the scripted co-tenant. The child prints the admission
   its [on_call] record holds, which stays physical, beside the claim. *)
let scope_child_mode = "contention-scope-child"
let scope_child_claim = "scope child: isolated timing returns a positive finite per-launch time"

let () =
  match Sys.get_argv () with
  | [| _; mode; scope |] when String.equal mode scope_child_mode ->
      let scoped f =
        match scope with
        | "forced" -> Autotune.with_contended_test_windows f
        | "cleared" -> Autotune.with_uncontended_test_windows f
        | other -> failwith ("unknown test-window scope " ^ other)
      in
      let node = Ll_test.node_factory ~first_id:9950 ~dims:[| 1 |] () "gh996_scope_counter" in
      let idx = Ll_test.fixed 0 in
      let bump =
        Ll_test.set_at node idx (Ll_test.add (Ll_test.get node [| idx |]) (Ll_test.c 1.))
      in
      let o =
        Ll_test.optimize ~requests:(Ll_test.stored node) ~materialized:[ node ]
          ~name:"gh996_scope_counter" bump
      in
      let ctx, routine = Ll_test.link ~name:"gh996_scope_counter" o in
      let ctx = Context.set_values ctx node [| 0. |] in
      let stalled = String.equal scope "cleared" in
      let clock ~depth ~ordinal _wall =
        (if stalled && ordinal % 4 <> 0 then 4. else 1.) *. Float.of_int depth
      in
      let host =
        let k = ref 0 and foreign = if stalled then 3. else 0. in
        fun () ->
          let t = Float.of_int !k in
          Int.incr k;
          Some { Utils.Host_load.wall_s = t; busy_s = (8. +. foreign) *. t; own_s = 8. *. t }
      in
      let record = ref None in
      let r =
        Autotune.Seam.with_value Autotune.host_load_reading host (fun () ->
            Autotune.Seam.with_value Autotune.on_batch_wall clock (fun () ->
                scoped (fun () ->
                    Autotune.time_routine
                      ~on_call:(fun c -> record := Some c)
                      ~repeats:3 ~timing:Autotune.Isolated ctx routine)))
      in
      Stdio.printf "scope child: physical admission %s\n"
        (Option.value_map !record ~default:"none" ~f:(fun (c : Autotune.timing_call) ->
             Autotune.batch_admission_name c.window_verdict.admission));
      p_unless
        ~unless:
          [ ("isolated window contended", r.contended); ("isolated window unbatched", r.unbatched) ]
        scope_child_claim
        (Float.is_finite r.ms && Float.is_positive r.ms);
      Stdlib.exit 0
  | _ -> ()

(* {1 Sampling policy, with an injected clock} *)

let sample_from_samples values fallback =
  let rest = ref values and calls = ref 0 in
  let sample () =
    Int.incr calls;
    match !rest with
    | x :: xs ->
        rest := xs;
        x
    | [] -> fallback
  in
  (sample, calls)

let same_sample ms : Autotune.timing_sample = { per_launch_ms = ms; contention_ms = ms }

let sample_from values fallback =
  sample_from_samples (List.map values ~f:same_sample) (same_sample fallback)

let () =
  Stdio.printf "== contention-robust sample budgeting ==\n";
  let sample, calls = sample_from [] 0.08 in
  let fast = Autotune_fixtures.sample_min ~repeats:3 ~sample in
  p "a fast routine reaches the 64-sample cap"
    (!calls = 64 && fast.samples = 64 && Float.equal fast.ms 0.08 && not fast.contended);
  (* The first 15 samples model the 16-28 ms host stalls from gh-ocannl-855 and the sixteenth the
     routine's ~0.08 ms idle cost. A wall budget would stop after two samples; the minimum-sample
     floor must reach the clean one, and the population must say that the minimum came from a
     contended window rather than silently presenting it as ordinary calibration. *)
  let sample, calls = sample_from (List.init 15 ~f:(fun _ -> 20.)) 0.08 in
  let burst = Autotune_fixtures.sample_min ~repeats:3 ~sample in
  p "a stall burst cannot spend the budget before the 16-sample floor"
    (!calls = 16 && burst.samples = 16 && Float.equal burst.ms 0.08);
  p "a mostly stalled sample window reports contention" burst.contended;
  (* The mirror error a depth-1 mode can make -- a window reported as its sum, or its mean, instead
     of its minimum -- pinned where it needs no device. The executed leg below cannot refuse it
     without comparing two separately sampled windows, and a uniformly delayed window is not
     [contended] (dispersion is measured WITHIN it), so such a comparison fails valid readings on an
     oversubscribed host (Codex P2, round 4 on PR #735). Its own window, rather than a second
     assertion on the burst above: one clean sample among fifteen slower ones, none of them stalled
     enough to be called contention, so the three statistics are 2, 2.9375 and 47 and one equality
     separates all three. *)
  let sample, _ = sample_from [ 2. ] 3. in
  let spread = Autotune_fixtures.sample_min ~repeats:3 ~sample in
  p "a window's reading is its minimum, not its sum or its mean"
    (Float.equal spread.ms 2. && spread.samples = 16 && not spread.contended);
  p "a refused positive timing cannot enter ranking or calibration"
    (Option.is_none
       (Autotune.admitted_timing_ms
          {
            ms = 0.0002;
            contended = true;
            unbatched = false;
            samples = 16;
            dispersed = true;
            spread = 3.;
          }));
  (* gh-ocannl-888: the contention verdict judged single dispatches, whose dispersion on a GPU is
     the round trip's own tail. Refusing a depth on it starved every search on both GPU backends,
     and a deeper batch is the remedy for that dispersion rather than a casualty of it. Pinned both
     as the depth this estimate is owed and as the invariant that the verdict never enters it. *)
  p "a contended calibration still gets the depth its estimate is owed"
    (Autotune_fixtures.queued_batch_depth burst = 125
    && Autotune_fixtures.queued_batch_depth burst
       = Autotune_fixtures.queued_batch_depth { burst with contended = false });
  let sample, _ = sample_from [] 0. in
  let unresolved = Autotune_fixtures.sample_min ~repeats:3 ~sample in
  (* The separation itself: a clock that resolved nothing is refused by the admission gate on its
     own number, and is NOT reported as host contention. *)
  p "an unresolved zero clock window is refused by ranking without being called contention"
    ((not unresolved.contended) && Option.is_none (Autotune.admitted_timing_ms unresolved));
  let stalled : Autotune.timing_sample = { per_launch_ms = 0.05; contention_ms = 30. } in
  let clean : Autotune.timing_sample = { per_launch_ms = 0.05; contention_ms = 10. } in
  let sample, _ = sample_from_samples (List.init 63 ~f:(fun _ -> stalled)) clean in
  let queued_burst = Autotune_fixtures.sample_min ~repeats:3 ~sample in
  p "queued contention is detected on raw batch wall before per-launch division"
    queued_burst.contended;
  let sample, _ = sample_from [] 20. in
  let slow = Autotune_fixtures.sample_min ~repeats:3 ~sample in
  p "a consistently slow routine is not mistaken for host contention"
    ((not slow.contended) && Autotune_fixtures.queued_batch_depth slow = 1);
  let sample, calls = sample_from [] 0.5 in
  let budgeted = Autotune_fixtures.sample_min ~repeats:3 ~sample in
  p "the top-up budget accumulates per-sample time"
    (!calls = 50 && budgeted.samples = 50 && Float.equal budgeted.ms 0.5 && not budgeted.contended);
  p "a complete measurement set with a winner is cacheable"
    (Autotune.search_measurements_cacheable ~nothing_timed:false ~timings_contended:0);
  p "a contention-refused window prevents caching an incomplete winner"
    (not (Autotune.search_measurements_cacheable ~nothing_timed:false ~timings_contended:1));
  p "a search with no measured winner remains uncacheable"
    (not (Autotune.search_measurements_cacheable ~nothing_timed:true ~timings_contended:0))

(* {1 The calibration policy, without a device} *)

(* [queued_batch_depth] is what decides whether queued timing queues anything at all, and its two
   boundaries are the ones a regression crosses silently. Written as the estimate a caller could
   plausibly measure, paired with the depth the policy owes it -- a routine at or above the batch
   target must batch at 1 (there is nothing to amortize, and the two modes then agree by
   construction), a microsecond routine must be capped, and everything between must scale. *)
let depth_cases =
  [
    ("a routine far slower than the batch target", 100., 1);
    ("a routine at the batch target", 10., 1);
    ("a routine at half the batch target", 5., 2);
    ("a 0.1 ms routine", 0.1, 100);
    ("a 0.0048828125 ms routine, exactly at the cap", 0.0048828125, 2048);
    ("a 1 us routine, past the cap", 0.001, 2048);
    (* Saturates rather than raising: the ratio here is past the integer range, so a cap applied
       after the float-to-int conversion would raise instead of capping. *)
    ("a subnormal estimate", Float.min_positive_subnormal_value, 2048);
  ]

(* The estimates ranking refuses. The depth policy still owes each of them one -- batching is what a
   sub-resolution reading CALLS for (gh-ocannl-888), and an unboundedly slow routine is the far end
   of the scale the policy is for, not a reading it failed to take. *)
let degenerate_depth_cases =
  [
    ("an infinitely slow routine", Float.infinity, 1);
    ("a clock that resolved nothing (zero)", 0., 2048);
    ("a clock that resolved nothing (nan)", Float.nan, 2048);
  ]

let refinement_cases =
  [
    (* A 6 ms fixed synchronization around a 1 ms launch. Dividing the depth-2 probe by two would
       select depth 3; separating the fixed term selects the depth-4, 10 ms batch. *)
    ("a shallow probe with dominant fixed synchronization", 7., 2, 8., 4, Some 10.);
    (* An unresolved marginal observation retries deeper rather than relabeling a shallow wall as
       the cap wall. A second batch point can then separate genuine work from an inflated single. *)
    ("a probe with unresolved marginal cost", 6., 2, 6., 4, None);
    ("a clean probe after an inflated single", 6., 2, 0.25, 4, None);
    ("a probe already at the target", 1., 10, 10., 10, Some 10.);
  ]

let confirmation_cases =
  [
    (* The depth-2 probe used for an initially depth-1 calibration confirms a genuinely slow routine
       without changing its timed depth. *)
    ("a genuinely slow depth-one routine", 1, 10., 2, 20., 1, Some 10.);
    (* Metal-like steady work: the provisional batch is already target-sized, and a 25% deeper batch
       grows proportionally. Retaining the base preserves the historical Metal depth. *)
    ("a target-sized batch with confirmed marginal work", 59, 10., 73, 12.5, 59, Some 10.);
    (* A stalled base followed by a clean deeper batch has negative apparent marginal cost. It must
       retry deeper, never accept the stalled base solely because its wall crossed the target. *)
    ("an inflated target-sized batch", 2, 12., 3, 0.4, 6, None);
    (* Two nearby depths inside one shared stall still have a positive slope, but its marginal work
       is nowhere near the target. Target a full batch wall of marginal work rather than accepting
       the shallow stalled base or jumping to the cap. Dyadic inputs keep the expected wall
       exact. *)
    ("two target-sized batches dominated by a shared stall", 2, 12.25, 3, 12.5, 40, Some 21.75);
    (* A clean fit whose real fixed synchronization already exceeds the whole-wall target cannot
       make a 10 ms batch. Its marginal slope says one launch is sufficient; it must not jump to the
       cap and turn a slow candidate into seconds of uninterruptible timing. *)
    ("a batch whose fixed synchronization exceeds the target", 1, 21., 2, 31., 1, Some 21.);
    (* A deeper stalled window can manufacture a steep positive slope and an impossible negative
       fixed component. Beyond the bounded noise tolerance, that fit is unresolved too. *)
    ("a confirmation with impossible negative fixed overhead", 2, 12.2, 3, 20.3, 6, None);
    (* Legitimate fixed synchronization is part of batch wall. A stable affine pair with a small
       fixed component retains its already-target-sized base. *)
    ("a target-sized batch with fixed synchronization", 199, 10.01, 248, 12.46, 199, Some 10.01);
    (* A resolved overshoot brackets the target. Interpolation should reduce it rather than
       preserving a batch substantially longer than the contention rule's stated scale. *)
    ("a batch probe that overshoots the target", 512, 8., 1024, 16., 640, Some 10.);
    (* gh-ocannl-1098: the tolerance is a quarter of the base batch's wall, not of the target. A
       slow candidate 3% superlinear at depth 2 reads a -4 ms fixed term -- under 7% of its 61 ms
       base, over the old absolute 2.5 ms, which sent its calibration doubling. *)
    ("a slow pair superlinear by under a quarter of its base", 1, 61., 2, 126., 1, Some 61.);
    (* A resolved pair between two over-target batches: the base is not the model's first target
       crossing, and keeping it would time 256 ms batches. The crossing is one launch. *)
    ("an over-target base that is not the first crossing", 4, 256., 8, 512., 1, Some 64.);
    ("an over-target superlinear pair", 4, 260., 8, 528., 1, Some 59.);
  ]

let () =
  Stdio.printf "== queued batch depth ==\n";
  Verdict.p_all "CUDA and HIP use the raised queue-depth cap" [ "cuda"; "hip" ] ~f:(fun backend ->
      Autotune.queue_depth_cap_for_backend (Context.backend_facts_of_name backend) = 2048);
  Verdict.p_all "cc and Metal retain the historical queue-depth cap"
    [ "cc"; "multidev_cc"; "metal" ] ~f:(fun backend ->
      Autotune.queue_depth_cap_for_backend (Context.backend_facts_of_name backend) = 200);
  Verdict.p_all "every calibration estimate gets the depth the policy owes it" depth_cases
    ~f:(fun (what, est_ms, want) ->
      let got =
        Autotune_fixtures.queued_batch_depth
          {
            ms = est_ms;
            contended = false;
            unbatched = false;
            samples = 0;
            dispersed = false;
            spread = 1.;
          }
      in
      if got <> want then
        Stdio.eprintf "  %s: est %g ms -> depth %d, expected %d\n%!" what est_ms got want;
      got = want);
  Verdict.p_all "every degenerate calibration estimate is refused by ranking but still batched"
    degenerate_depth_cases ~f:(fun (what, est_ms, want) ->
      let result : Autotune.timing_result =
        {
          ms = est_ms;
          contended = false;
          unbatched = false;
          samples = 16;
          dispersed = false;
          spread = 1.;
        }
      in
      let admitted = Autotune.admitted_timing_ms result in
      let depth = Autotune_fixtures.queued_batch_depth result in
      if Option.is_some admitted || depth <> want then
        Stdio.eprintf "  %s: est %g ms admitted=%b, depth %d, expected depth %d\n%!" what est_ms
          (Option.is_some admitted) depth want;
      Option.is_none admitted && depth = want);
  (* The floor and the cap are the two claims a scaling-only implementation would still pass, so
     they are also asserted as the properties they are, over the same population. *)
  let all_depth_cases = depth_cases @ degenerate_depth_cases in
  Verdict.p_all "no calibration estimate ever yields a depth below 1" all_depth_cases
    ~f:(fun (_, est_ms, _) ->
      Autotune_fixtures.queued_batch_depth
        {
          ms = est_ms;
          contended = false;
          unbatched = false;
          samples = 0;
          dispersed = false;
          spread = 1.;
        }
      >= 1);
  Verdict.p_all "no calibration estimate ever yields a depth above the cap" all_depth_cases
    ~f:(fun (_, est_ms, _) ->
      Autotune_fixtures.queued_batch_depth
        {
          ms = est_ms;
          contended = false;
          unbatched = false;
          samples = 0;
          dispersed = false;
          spread = 1.;
        }
      <= 2048);
  Verdict.p_all "depth refinement removes fixed synchronization cost from launch scaling"
    refinement_cases ~f:(fun (what, single_ms, probe_depth, probe_ms, want_depth, want_wall) ->
      let depth, wall =
        Autotune_fixtures.refine_queued_batch_depth ~single_ms ~probe_depth ~probe_ms
      in
      let wall_matches =
        match want_wall with None -> Float.is_nan wall | Some want -> Float.equal wall want
      in
      if depth <> want_depth || not wall_matches then
        Stdio.eprintf "  %s: depth %d, wall %g ms; expected depth %d, wall %s\n%!" what depth wall
          want_depth
          (Option.value_map want_wall ~default:"unresolved" ~f:Float.to_string);
      depth = want_depth && wall_matches);
  Verdict.p_all "over-target calibration requires a depth-separated marginal confirmation"
    confirmation_cases
    ~f:(fun (what, base_depth, base_ms, probe_depth, probe_ms, want_depth, want_wall) ->
      let depth, wall =
        Autotune_fixtures.refine_queued_batch_depth_between ~base_depth ~base_ms ~probe_depth
          ~probe_ms
      in
      let wall_matches =
        match want_wall with None -> Float.is_nan wall | Some want -> Float.equal wall want
      in
      if depth <> want_depth || not wall_matches then
        Stdio.eprintf "  %s: depth %d, wall %g ms; expected depth %d, wall %s\n%!" what depth wall
          want_depth
          (Option.value_map want_wall ~default:"unresolved" ~f:Float.to_string);
      depth = want_depth && wall_matches)

(* {1 A depth-1 settle reuses its calibration (gh-ocannl-1074)} *)

(* The timed window is [sample_window] resumed from the calibration's singles, so the resumption
   itself is pinned first, as the relationship it has to keep: over any sample sequence, a window
   resumed after ANY prefix of an uninterrupted one is that uninterrupted window -- no sample more,
   none fewer. A resumption that restarted the floor, or re-counted the budget from zero, differs
   from it at some split. *)
let () =
  Stdio.printf "\n== a depth-1 settle reuses its calibration ==\n";
  let per_launch (w : Autotune.timing_sample list) = List.map w ~f:(fun s -> s.per_launch_ms) in
  let sequences =
    [
      ("slow", 3, List.init 80 ~f:(fun i -> 20. +. Float.of_int (i % 3)));
      ("fast", 3, List.init 80 ~f:(fun i -> 0.5 +. Float.of_int (i % 5)));
      ("slow, repeats above the floor", 20, List.init 80 ~f:(fun _ -> 20.));
      ("stalled start", 3, List.init 80 ~f:(fun i -> if i < 12 then 30. else 0.25));
    ]
  in
  let splits =
    List.concat_map sequences ~f:(fun (what, repeats, seq) ->
        let sample, _ = sample_from seq 1. in
        let full = Autotune.sample_window ~repeats ~sample () in
        List.init (List.length full + 1) ~f:(fun k -> (what, repeats, seq, full, k)))
  in
  Verdict.p_all "a window resumed after any prefix is the uninterrupted window" splits
    ~f:(fun (what, repeats, seq, full, k) ->
      let prior = List.take full k in
      let sample, _ = sample_from (List.drop seq k) 1. in
      let resumed = Autotune.sample_window ~prior ~repeats ~sample () in
      let same = List.equal Float.equal (per_launch resumed) (per_launch full) in
      if not same then
        Stdio.eprintf "  %s, resumed after %d: %d samples, uninterrupted %d\n%!" what k
          (List.length resumed) (List.length full);
      same)

(* The whole timing policy on a synthetic device: [batch d] dispatches [d] launches of [launch_ms]
   behind [fixed_ms] of synchronization and logs them, so every launch a call makes is counted
   exactly, and the call's one [Autotune.timing_call] record (gh-ocannl-1263) is held against that
   log rather than trusted: its calibration singles and probes must be the log's leading batches,
   batch for batch, and the launches after them are the ones the timed loop dispatched itself.
   Dyadic costs keep the arithmetic exact. *)
type synthetic_call = {
  settled_depth : int;
  calibration_launches : int;
  window_batches : int;
  reused_batches : int;
  retry_windows : (int * int) list;
      (** A discarded contention window's [(samples, reused)], when the call retried. *)
  retries_started : int;
  window_reports : int;  (** How many records the call delivered. *)
  loop_batches : (int * float) list;
      (** The batches the log holds after the calibration's, as the record delimits them: the timed
          loop's own. *)
  fresh_launches : int;  (** Their launches. *)
  all_launches : int;
  probes : Autotune.calibration_probe list;
      (** The calibration's batch probes in dispatch order, as the record lists them
          (gh-ocannl-1119). *)
  probe_batches : (int * float) list list;
      (** For each reported probe, the [(depth, wall)] batches of the log it accounts for -- the
          first probe's segment starting at the call's first batch, with the singles. *)
  unreported_batches : (int * float) list;
      (** The singles, when no probe follows them to carry them in its segment. *)
  reading : Autotune.timing_result;
  decisions : Autotune.batch_decision list;  (** The decision of each record the call delivered. *)
  admissions : Autotune.batch_admission list;  (** Each record's admission verdict. *)
  batch_walls : (int * float) list;  (** Every batch the device dispatched, in order. *)
  cap : int;
  repeats : int;
}

(* Every synthetic call this file describes, as [(what, call)], for the dispatch bound checked over
   all of them at the end of the budget section. *)
let synthetic_calls : (string * synthetic_call) list ref = ref []

(* The device alone: [batch] and the log it appends to, oldest first once reversed. *)
let synthetic_device ?walls ~fixed_ms ~launch_ms () =
  let batches = ref 0 and batch_walls = ref [] in
  let batch d =
    Int.incr batches;
    let wall =
      match walls with Some f -> f !batches d | None -> fixed_ms +. (launch_ms *. Float.of_int d)
    in
    batch_walls := (d, wall) :: !batch_walls;
    wall
  in
  (batch, fun () -> List.rev !batch_walls)

(* The same device with no observer at all: what an unobserved call dispatches and reads. *)
let unobserved_call ?(repeats = 3) ?walls ~timing ~cap ~fixed_ms ~launch_ms () =
  let batch, log = synthetic_device ?walls ~fixed_ms ~launch_ms () in
  let reading =
    Autotune_fixtures.calibrate_and_time ~retry_contended:false ~timing ~repeats
      ~queue_depth_cap:cap ~batch
  in
  (reading, log ())

let synthetic_call ?(repeats = 3) ?(retry_contended = false) ?prior_depth ?walls ~timing ~cap
    ~fixed_ms ~launch_ms () =
  let batch, log = synthetic_device ?walls ~fixed_ms ~launch_ms () in
  let records = ref [] and retries_started = ref 0 in
  let record c = records := c :: !records in
  let reading =
    if retry_contended || Option.is_some prior_depth then
      Autotune.calibrate_and_time_with_retry_observer ~hopeless_against:None ~prior_depth
        ~on_retry:(fun () -> Int.incr retries_started)
        ~on_call:record ~phase:None ~retry_contended ~dispersion:Autotune.Refuse_dispersed ~timing
        ~repeats ~queue_depth_cap:cap ~batch
    else
      (* The original public helper, observed the way a trace observes a search: through the
         domain's observer rather than a per-call one. *)
      Autotune.with_timing_call_observer record (fun () ->
          Autotune_fixtures.calibrate_and_time ~retry_contended ~timing ~repeats
            ~queue_depth_cap:cap ~batch)
  in
  let batch_walls = log () in
  let c = match !records with [ c ] -> c | _ -> List.hd_exn !records in
  (* The record's calibration, batch for batch: its singles, then each probe's [runs]. *)
  let singles, rest = List.split_n batch_walls c.calibration_singles in
  let probe_batches, rest =
    List.fold_map c.calibration_probes ~init:rest ~f:(fun rest (pr : Autotune.calibration_probe) ->
        let own, rest = List.split_n rest pr.runs in
        (rest, own))
    |> fun (rest, segments) -> (segments, rest)
  in
  let probe_batches, unreported_batches =
    match probe_batches with
    | first :: others -> ((singles @ first) :: others, [])
    | [] -> ([], singles)
  in
  let launches l = List.sum (module Int) l ~f:fst in
  {
    settled_depth = c.decision.depth;
    calibration_launches = c.calibration_launches;
    window_batches = c.window.samples;
    reused_batches = c.window.reused;
    retry_windows =
      Option.to_list c.discarded_window
      |> List.map ~f:(fun (w : Autotune.timed_window) -> (w.samples, w.reused));
    retries_started = !retries_started;
    window_reports = List.length !records;
    loop_batches = rest;
    fresh_launches = launches rest;
    all_launches = launches batch_walls;
    probes = c.calibration_probes;
    probe_batches;
    unreported_batches;
    reading;
    decisions = List.rev_map !records ~f:(fun c -> c.Autotune.decision);
    admissions = List.rev_map !records ~f:(fun c -> c.Autotune.window_verdict.admission);
    batch_walls;
    cap;
    repeats;
  }

(* The call delivered one record, and its verdict on the window is [reason]. *)
let admission_is reason c = Poly.equal c.admissions [ reason ]

let describe what c =
  synthetic_calls := (what, c) :: !synthetic_calls;
  Stdio.eprintf
    "  (not part of the golden) %s: depth %d, %d calibration launches, window %d batches (%d \
     reused), %d fresh launches, %d in all, reading %g ms%s\n\
     %!"
    what c.settled_depth c.calibration_launches c.window_batches c.reused_batches c.fresh_launches
    c.all_launches c.reading.ms
    (String.concat
       [
         Printf.sprintf ", %d probes of %d batches in %g ms" (List.length c.probes)
           (List.sum (module Int) c.probes ~f:(fun pr -> pr.runs))
           (List.sum (module Float) c.probes ~f:(fun pr -> pr.wall_ms));
         (if c.reading.contended then " (contended)" else "");
         (if c.reading.unbatched then " (unbatched)" else "");
       ])

(* gh-ocannl-1184: gfx1102's refused candidates had resolved depth-2/depth-3 slopes below the
   target, but their fixed term put the fitted depth-1 wall just above it. Singles below the target
   still owe a batch. Dyadic nearby costs isolate that boundary from device jitter. *)
let () =
  Stdio.printf "\n== a fitted single crossing keeps supported queued work ==\n";
  let cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.hip_facts in
  let walls ~single ~fixed ~marginal _nth depth =
    if depth = 1 then single else fixed +. (marginal *. Float.of_int depth)
  in
  let call what ~single ~fixed ~marginal =
    let c =
      synthetic_call ~timing:Autotune.Queued ~cap ~fixed_ms:fixed ~launch_ms:marginal
        ~walls:(walls ~single ~fixed ~marginal) ()
    in
    describe what c;
    c
  in
  let cases =
    [
      ("near the target", 1.25, 9.);
      ("a larger fixed term", 7., 4.);
      ("marginal work exactly at the target", 0.5, Autotune.queued_batch_ms);
    ]
    |> List.map ~f:(fun (what, fixed, marginal) ->
        (what, fixed, marginal, call what ~single:9.75 ~fixed ~marginal))
  in
  p_all "a supported batched slope keeps depth 2 despite a fitted single above the target" cases
    ~f:(fun (_, fixed, marginal, c) ->
      Float.(fixed +. marginal > Autotune.queued_batch_ms)
      && c.settled_depth = 2 && (not c.reading.unbatched)
      && Option.is_some (Autotune.admitted_timing_ms c.reading));
  p_all "the boundary reading is the queued batch's per-launch cost, with no reused singles" cases
    ~f:(fun (_, fixed, marginal, c) ->
      Float.equal c.reading.ms (marginal +. (fixed /. 2.))
      && c.reused_batches = 0
      && c.fresh_launches = c.window_batches * c.settled_depth);
  p_all "the retained boundary depth is supported by two distinct batched probes" cases
    ~f:(fun (_, _, _, c) ->
      List.equal Int.equal (List.map c.probes ~f:(fun pr -> pr.depth)) [ 2; 3 ]);
  let above = call "marginal work above the target" ~single:9.75 ~fixed:0. ~marginal:10.5 in
  let unresolved = call "every batch unresolved" ~single:9.75 ~fixed:40. ~marginal:0. in
  let fixed_dominated =
    call "fixed-dominated marginal at the target" ~single:9.75 ~fixed:200.
      ~marginal:Autotune.queued_batch_ms
  in
  p "a fixed-dominated fit retains its refusal without the boundary floor"
    (fixed_dominated.reading.unbatched
    && Option.is_none (Autotune.admitted_timing_ms fixed_dominated.reading));
  let refused = [ ("above-target marginal", above); ("unresolved", unresolved) ] in
  p_all "over-target or unresolved batched work remains unbatched and unranked" refused
    ~f:(fun (_, c) -> c.reading.unbatched && Option.is_none (Autotune.admitted_timing_ms c.reading));
  (* gh-ocannl-1199: the decision trace states what the calibration decided, from its own metadata.
     The retained boundary and the opposing refusal of marginal work over the target leave through
     the same shallower-crossing branch of the same depth-2/depth-3 pair; only the gh-ocannl-1184
     floor, withheld from the latter, tells them apart. *)
  let decision c = match c.decisions with [ d ] -> Some d | _ -> None in
  let fit_is verdict ~fixed ~marginal (d : Autotune.batch_decision) =
    match d.fit with
    | Some f ->
        Poly.equal f.verdict verdict && f.base_depth = 2 && f.probe_depth = 3
        && Float.equal f.fixed_ms fixed
        && Float.equal f.marginal_ms marginal
    | None -> false
  in
  (* Every call of this section with its parameters, the singles being 9.75 ms throughout. *)
  let all_calls =
    cases
    @ [
        ("marginal work above the target", 0., 10.5, above);
        ("every batch unresolved", 40., 0., unresolved);
        ("fixed-dominated marginal at the target", 200., Autotune.queued_batch_ms, fixed_dominated);
      ]
  in
  p_all "each call reports exactly one decision, at the depth its window ran" all_calls
    ~f:(fun (_, _, _, c) ->
      match decision c with Some d -> d.depth = c.settled_depth | None -> false);
  p_all "a retained boundary's decision is the floor on its measured depth-2 fit, admitted" cases
    ~f:(fun (_, fixed, marginal, c) ->
      match decision c with
      | Some d ->
          d.depth = 2
          && Poly.equal d.settle Autotune.Measured_batch
          && fit_is Autotune.Fit_boundary_floor ~fixed ~marginal d
          && Option.equal Float.equal d.estimated_wall_ms (Some (fixed +. (2. *. marginal)))
          && admission_is Autotune.Admitted c
      | None -> false);
  p "the opposing refusal is the same crossing without the floor, refused unbatched"
    (match decision above with
    | Some d ->
        d.depth = 1
        && fit_is Autotune.Fit_shallower_crossing ~fixed:0. ~marginal:10.5 d
        && Option.is_none d.rescue
        && admission_is Autotune.Refused_unbatched above
    | None -> false);
  p "a fixed-dominated refusal's decision names the fixed-dominated fit"
    (match decision fixed_dominated with
    | Some d ->
        d.depth = 1
        && (match d.fit with
          | Some f -> Poly.equal f.verdict Autotune.Fit_fixed_dominated
          | None -> false)
        && admission_is Autotune.Refused_unbatched fixed_dominated
    | None -> false);
  p "an unresolved refusal's decision says its depth fell back to the singles"
    (match decision unresolved with
    | Some d ->
        d.depth = 1 && Option.is_some d.fallback_from
        && admission_is Autotune.Refused_unbatched unresolved
    | None -> false);
  (* Observing the decision changes nothing: the same device, with the seam left at its default,
     dispatches the same batches and returns the same reading. *)
  p_all "every call dispatches and reads the same with the decision seam unobserved" all_calls
    ~f:(fun (_, fixed, marginal, c) ->
      let reading, batch_walls =
        unobserved_call ~timing:Autotune.Queued ~cap ~fixed_ms:fixed ~launch_ms:marginal
          ~walls:(walls ~single:9.75 ~fixed ~marginal)
          ()
      in
      Poly.equal reading c.reading && List.equal Poly.equal batch_walls c.batch_walls);
  let cacheable calls =
    let admitted c = Option.is_some (Autotune.admitted_timing_ms c.reading) in
    Autotune.search_measurements_cacheable
      ~nothing_timed:(not (List.exists calls ~f:admitted))
      ~timings_contended:(List.count calls ~f:(fun c -> c.reading.contended || c.reading.unbatched))
  in
  let supported = List.map cases ~f:(fun (_, _, _, c) -> c) in
  p "a comparison of supported boundary candidates can cache" (cacheable supported);
  p_all "one genuinely refused candidate still vetoes the whole comparison's cache" refused
    ~f:(fun (_, c) -> not (cacheable (c :: supported)));
  p "a fixed-dominated refusal still vetoes the comparison's cache"
    (not (cacheable (fixed_dominated :: supported)));
  (* gh-ocannl-2696: [keep_depth2_base] is the single bit of caller context ([provisional_depth >
     1]) that the two-point fit lacks. Pin the fit seam directly, and pin the [provisional_depth =
     1] calibration paths that reach a depth-2 base with [fixed < 10] and [marginal <= 10] yet must
     still confirm depth 1 and reuse their over-target singles. *)
  let boundary_pairs =
    [
      ("near the target", 1.25, 9.);
      ("a larger fixed term", 7., 4.);
      ("marginal work exactly at the target", 0.5, Autotune.queued_batch_ms);
    ]
  in
  p_all "keep_depth2_base controls depth-2 retention on the qualifying boundary" boundary_pairs
    ~f:(fun (_, fixed, marginal) ->
      let base_ms = fixed +. (2. *. marginal) and probe_ms = fixed +. (3. *. marginal) in
      let d_keep, w_keep, fit_keep =
        Autotune.fit_queued_batch_depth_between_with_cap ~keep_depth2_base:true ~max_depth:cap
          ~base_depth:2 ~base_ms ~probe_depth:3 ~probe_ms
      and d_drop, w_drop, fit_drop =
        Autotune.fit_queued_batch_depth_between_with_cap ~keep_depth2_base:false ~max_depth:cap
          ~base_depth:2 ~base_ms ~probe_depth:3 ~probe_ms
      in
      d_keep = 2 && Float.equal w_keep base_ms
      && Poly.equal fit_keep.verdict Autotune.Fit_boundary_floor
      && d_drop = 1
      && Float.equal w_drop (fixed +. marginal)
      && Poly.equal fit_drop.verdict Autotune.Fit_shallower_crossing);
  let non_boundary_pairs =
    [
      ("depth-4 shallower crossing", 4, 256., 8, 512., Autotune.Fit_shallower_crossing);
      ("depth-2 over-target marginal", 2, 21., 3, 31.5, Autotune.Fit_shallower_crossing);
      ("depth-2 fixed-dominated", 2, 220., 3, 230., Autotune.Fit_fixed_dominated);
    ]
  in
  p_all "keep_depth2_base leaves non-qualifying depth-1 fits at depth 1" non_boundary_pairs
    ~f:(fun (_, base_depth, base_ms, probe_depth, probe_ms, want_verdict) ->
      let d_keep, w_keep, fit_keep =
        Autotune.fit_queued_batch_depth_between_with_cap ~keep_depth2_base:true ~max_depth:cap
          ~base_depth ~base_ms ~probe_depth ~probe_ms
      and d_drop, w_drop, fit_drop =
        Autotune.fit_queued_batch_depth_between_with_cap ~keep_depth2_base:false ~max_depth:cap
          ~base_depth ~base_ms ~probe_depth ~probe_ms
      in
      d_keep = 1 && d_drop = 1 && Float.equal w_keep w_drop
      && Poly.equal fit_keep.verdict want_verdict
      && Poly.equal fit_drop.verdict want_verdict);
  let over_target_singles =
    [
      ("provisional fixed-dominated then depth-3 confirmation", 15., 2., 9., [ 2; 3 ]);
      ("provisional nonpositive marginal then depth-4 validation", 19.5, 1., 9., [ 2; 4 ]);
    ]
    |> List.map ~f:(fun (what, single, fixed, marginal, probe_depths) ->
        (what, single, fixed, marginal, probe_depths, call what ~single ~fixed ~marginal))
  in
  p_all "over-target singles reaching a depth-2 boundary still settle at depth 1 and reuse singles"
    over_target_singles ~f:(fun (_, single, fixed, marginal, probe_depths, c) ->
      let probed = List.map c.probes ~f:(fun pr -> pr.depth) in
      let last_probe = List.last_exn probe_depths in
      List.equal Int.equal probed probe_depths
      && c.settled_depth = 1 && c.reused_batches = 16 && c.fresh_launches = 0
      && (not c.reading.unbatched) && Float.equal c.reading.ms single
      && Option.is_some (Autotune.admitted_timing_ms c.reading)
      &&
      match decision c with
      | Some d -> (
          d.depth = 1
          && Poly.equal d.settle Autotune.Measured_batch
          && admission_is Autotune.Admitted c
          &&
          match d.fit with
          | Some f ->
              Poly.equal f.verdict Autotune.Fit_shallower_crossing
              && f.base_depth = 2 && f.probe_depth = last_probe && Float.equal f.fixed_ms fixed
              && Float.equal f.marginal_ms marginal
          | None -> false)
      | None -> false)

let () =
  let gpu_cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.hip_facts
  and cc_cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.cc_facts in
  (* 16 ms a launch: over the 10 ms batch target, so there is nothing to amortize. *)
  let slow ?repeats ?walls timing cap =
    synthetic_call ?repeats ?walls ~timing ~cap ~fixed_ms:0. ~launch_ms:16. ()
  in
  let slow_calls =
    [
      ("CUDA/HIP calibration", slow Autotune.Queued gpu_cap);
      ("cc/Metal calibration", slow Autotune.Queued cc_cap);
    ]
  in
  List.iter slow_calls ~f:(fun (what, c) -> describe ("slow, " ^ what) c);
  p_all "a slow candidate settles at depth 1 under either calibration" slow_calls ~f:(fun (_, c) ->
      c.settled_depth = 1);
  p_all "a depth-1 settle times no fresh window: its window is the calibration's singles" slow_calls
    ~f:(fun (_, c) ->
      c.fresh_launches = 0 && c.reused_batches = 16 && c.window_batches = 16
      && c.all_launches = c.calibration_launches);
  p_all "a reused window's reading is the per-launch time" slow_calls ~f:(fun (_, c) ->
      Float.equal c.reading.ms 16. && c.reading.samples = 16 && not c.reading.contended);
  (* The negative control, on the same synthetic routine: [Isolated] has no calibration to reuse, so
     the same instrument must count its whole 16-launch window after the depth decision. A counter
     that never counted would pass the claim above and fail here. *)
  let iso = slow Autotune.Isolated gpu_cap in
  describe "slow, isolated" iso;
  p "the instrument counts a fresh window where one is timed: isolated dispatches its 16"
    (iso.settled_depth = 1 && iso.calibration_launches = 0 && iso.reused_batches = 0
   && iso.fresh_launches = 16 && iso.window_batches = 16 && iso.all_launches = 16);
  p_all "at depth 1 the queued reading is the isolated one" slow_calls ~f:(fun (_, c) ->
      Float.equal c.reading.ms iso.reading.ms);
  (* Topping up: a caller floor above the calibration's sixteen singles is met by fresh launches,
     exactly as many as it asks beyond them. *)
  let topped = slow ~repeats:20 Autotune.Queued gpu_cap in
  describe "slow, repeats 20" topped;
  p "a caller floor above the calibration's is topped up with exactly the missing launches"
    (topped.settled_depth = 1 && topped.reused_batches = 16 && topped.window_batches = 20
   && topped.fresh_launches = 4
    && topped.all_launches = topped.calibration_launches + 4);
  (* The reused window is judged for contention whole, as a fresh window would be: a majority of
     stalled singles (9 of the 16 at 2.5x) refuses the reading rather than being dropped from the
     verdict because calibration took them. The probe and every later batch are clean. *)
  let stalled =
    slow Autotune.Queued gpu_cap ~walls:(fun nth d ->
        if nth <= 9 then 40. *. Float.of_int d else 16. *. Float.of_int d)
  in
  describe "slow, stalled singles" stalled;
  p "a reused window is judged for contention whole"
    (stalled.settled_depth = 1 && stalled.reused_batches = 16 && stalled.reading.contended);
  (* Depth > 1 is unchanged: the singles are a different quantity from the batch and are left out,
     so every one of the window's batches is dispatched by the loop at the settled depth. *)
  let fast timing cap = synthetic_call ~timing ~cap ~fixed_ms:0.0625 ~launch_ms:0.0078125 () in
  let fast_calls =
    [
      ("CUDA/HIP calibration", fast Autotune.Queued gpu_cap);
      ("cc/Metal calibration", fast Autotune.Queued cc_cap);
    ]
  in
  List.iter fast_calls ~f:(fun (what, c) -> describe ("fast, " ^ what) c);
  p_all "a batching depth reuses nothing and dispatches its whole window" fast_calls
    ~f:(fun (_, c) ->
      c.settled_depth > 1 && c.reused_batches = 0
      && c.fresh_launches = c.window_batches * c.settled_depth
      && c.all_launches = c.calibration_launches + c.fresh_launches)

(* {1 Singles far over the target take no depth-2 probe (gh-ocannl-1627)}

   A CUDA/HIP candidate whose synchronized singles read at least [slow_singles_ratio] times the
   batch target settles at depth 1 on them, with no provisional depth-2 probe: past that ratio the
   probe could move the depth only on a fixed synchronization term of at least the target. On
   gfx1151 the probe was ~0.8 s of a ~3 s gpt2_mini_train per-segment single. The boundary is read
   off the policy's own ratio and target, a linear device just under it still probes, and the stated
   boundary -- a fixed term of the target's size past the ratio, timed at depth 1 rather than
   batched -- is pinned beside the same fixed-dominated device just under the ratio, which the probe
   still batches. *)
let () =
  Stdio.printf "\n== singles far over the target take no depth-2 probe ==\n";
  let gpu_cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.hip_facts in
  let at_ratio = Autotune.slow_singles_ratio *. Autotune.queued_batch_ms in
  let settle c =
    match c.decisions with [ (d : Autotune.batch_decision) ] -> Some d.settle | _ -> None
  in
  let linear what launch_ms =
    let c = synthetic_call ~timing:Autotune.Queued ~cap:gpu_cap ~fixed_ms:0. ~launch_ms () in
    describe what c;
    c
  in
  let at = linear "linear, singles at the ratio" at_ratio in
  let far = linear "linear, singles at 130 ms" 130. in
  let under = linear "linear, singles just under the ratio" (at_ratio -. 0.5) in
  p_all "singles at or past the ratio settle at depth 1 on themselves, with no probe" [ at; far ]
    ~f:(fun c ->
      c.settled_depth = 1
      && c.calibration_launches = c.reading.samples
      && c.fresh_launches = 0
      && Poly.equal (settle c) (Some Autotune.Singles_far_over_target));
  p "singles just under the ratio still take the depth-2 confirmation"
    (under.settled_depth = 1
    && List.equal Int.equal (List.map under.probes ~f:(fun pr -> pr.depth)) [ 2 ]
    && Poly.equal (settle under) (Some Autotune.Singles_reach_target));
  p_all "a skipped probe leaves the reading the singles' minimum, as the confirmed settle's"
    [ (at, at_ratio); (far, 130.); (under, at_ratio -. 0.5) ]
    ~f:(fun (c, launch_ms) ->
      Float.equal c.reading.ms launch_ms && Option.is_some (Autotune.admitted_timing_ms c.reading));
  (* The stated boundary: 1 ms of launch work behind a fixed term the size of the target. Under the
     ratio its depth-2 probe exposes the fixed term and batches it; past the ratio nothing probes,
     so it is timed at depth 1 on its singles -- what a ~10 ms synchronization, over a hundred times
     the round trip batching amortizes, would cost. *)
  let fixed_dominated what fixed_ms =
    let c = synthetic_call ~timing:Autotune.Queued ~cap:gpu_cap ~fixed_ms ~launch_ms:1. () in
    describe what c;
    c
  in
  let probed = fixed_dominated "fixed-dominated, singles under the ratio" (at_ratio -. 8.) in
  let skipped = fixed_dominated "fixed-dominated, singles past the ratio" at_ratio in
  p "under the ratio a fixed-dominated device's probe still batches it"
    (* Only a probe can settle deeper than the singles. *)
    (probed.settled_depth > 1);
  p "past the ratio a fixed term of the target's size is timed at depth 1 (the stated boundary)"
    (skipped.settled_depth = 1
    && skipped.calibration_launches = skipped.reading.samples
    && Float.equal skipped.reading.ms (at_ratio +. 1.))

(* {1 A prior depth the singles agree with is kept without probes (gh-ocannl-1697)}

   A seeded single passes its seeded plan's settled depth: singles that agree with it settle there
   with no batch probe, and singles that do not calibrate as without it. Each agreeing call is
   paired with the same device without the prior, which probes. The stated boundary is pinned on the
   fixed-dominated device a probe batches: with a prior of 1, its singles alone keep depth 1. *)
let () =
  Stdio.printf "\n== a prior depth the singles agree with is kept without probes ==\n";
  let gpu_cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.hip_facts in
  let settle c =
    match c.decisions with [ (d : Autotune.batch_decision) ] -> Some d.settle | _ -> None
  in
  let call ?prior_depth what ~fixed_ms ~launch_ms =
    let c =
      synthetic_call ?prior_depth ~timing:Autotune.Queued ~cap:gpu_cap ~fixed_ms ~launch_ms ()
    in
    describe what c;
    c
  in
  let kept c = Poly.equal (settle c) (Some Autotune.Prior_depth) && List.is_empty c.probes in
  (* Singles over the target and under [slow_singles_ratio] times it: the band whose depth-2 probe
     the prior skips. *)
  let slow_ms = 1.5 *. Autotune.queued_batch_ms in
  let slow_prior = call ~prior_depth:1 "slow singles, prior 1" ~fixed_ms:0. ~launch_ms:slow_ms in
  let slow_own = call "slow singles, no prior" ~fixed_ms:0. ~launch_ms:slow_ms in
  p "singles at the target with a prior of 1 settle at depth 1 on themselves, with no probe"
    (kept slow_prior && slow_prior.settled_depth = 1
    && slow_prior.calibration_launches = slow_prior.reading.samples
    && slow_prior.fresh_launches = 0);
  p "without the prior the same singles take the depth-2 probe and settle at depth 1"
    (slow_own.settled_depth = 1
    && List.equal Int.equal (List.map slow_own.probes ~f:(fun pr -> pr.depth)) [ 2 ]);
  p "the prior leaves the reading the probed call's: the singles' minimum"
    (Float.equal slow_prior.reading.ms slow_own.reading.ms
    && Float.equal slow_prior.reading.ms slow_ms
    && Option.is_some (Autotune.admitted_timing_ms slow_prior.reading));
  (* A fast device, whose singles want a deep batch: 64 us of round trip over 7.8 us launches. *)
  let fast ?prior_depth what = call ?prior_depth what ~fixed_ms:0.0625 ~launch_ms:0.0078125 in
  let fast_own = fast "fast, no prior" in
  let fast_prior = fast ~prior_depth:256 "fast, prior 256" in
  p "a deep prior at or past the singles' provisional depth is kept, with no probe"
    (kept fast_prior && fast_prior.settled_depth = 256
    && fast_prior.calibration_launches < fast_own.calibration_launches);
  p_all "its window's batches are all at that depth" fast_prior.loop_batches ~f:(fun (d, _) ->
      d = 256);
  p "a prior-depth window reads the batch's per-launch wall at that depth"
    (Float.equal fast_prior.reading.ms ((0.0625 +. (256. *. 0.0078125)) /. 256.)
    && Option.is_some (Autotune.admitted_timing_ms fast_prior.reading));
  p "without the prior the same device probes"
    (not
       (List.is_empty fast_own.probes || Poly.equal (settle fast_own) (Some Autotune.Prior_depth)));
  (* Disagreeing singles: the prior is ignored and the calibration is the prior-less one, batch for
     batch. *)
  let disagree what ~prior_depth ~fixed_ms ~launch_ms =
    let with_prior = call ~prior_depth what ~fixed_ms ~launch_ms
    and without = call (what ^ ", no prior") ~fixed_ms ~launch_ms in
    (with_prior, without)
  in
  p_all "singles that disagree with the prior calibrate exactly as without it"
    [
      (* Singles under the target against a prior of 1. *)
      disagree "sub-target singles, prior 1" ~prior_depth:1 ~fixed_ms:0. ~launch_ms:5.;
      (* Singles at the target against a deep prior. *)
      disagree "slow singles, prior 8" ~prior_depth:8 ~fixed_ms:0. ~launch_ms:slow_ms;
      (* A deep prior shallower than the singles' provisional depth (143). *)
      disagree "fast, prior 64" ~prior_depth:64 ~fixed_ms:0.0625 ~launch_ms:0.0078125;
    ]
    ~f:(fun (with_prior, without) ->
      (not (Poly.equal (settle with_prior) (Some Autotune.Prior_depth)))
      && List.equal Poly.equal with_prior.batch_walls without.batch_walls
      && Poly.equal (settle with_prior) (settle without));
  (* The stated boundary: 1 ms of launch work behind a fixed term just over the target, singles
     under [slow_singles_ratio] times it, so without a prior the depth-2 probe exposes the fixed
     term and batches it; a prior of 1 keeps depth 1. *)
  let boundary_fixed = Autotune.queued_batch_ms +. 2. in
  let boundary_own = call "fixed-dominated, no prior" ~fixed_ms:boundary_fixed ~launch_ms:1. in
  let boundary_prior =
    call ~prior_depth:1 "fixed-dominated, prior 1" ~fixed_ms:boundary_fixed ~launch_ms:1.
  in
  p "without a prior a fixed-dominated device's probe batches it" (boundary_own.settled_depth > 1);
  p "with a prior of 1 the same device is timed at depth 1 (the stated boundary)"
    (kept boundary_prior && boundary_prior.settled_depth = 1
    && Float.equal boundary_prior.reading.ms (boundary_fixed +. 1.))

(* {1 One fresh retry for Metal queued contention (gh-ocannl-1060)} *)

let () =
  Stdio.printf "\n== Metal queued contention retry ==\n";
  let call ~backend ~timing ~persistent =
    let timed_batches = ref 0 in
    synthetic_call ~timing
      ~cap:(Autotune.queue_depth_cap_for_backend (Context.backend_facts_of_name backend))
      ~retry_contended:
        (Autotune.retry_contended_window_for_backend (Context.backend_facts_of_name backend))
      ~fixed_ms:0. ~launch_ms:1.
      ~walls:(fun _ d ->
        if d = 1 && Poly.equal timing Autotune.Queued then 1.
        else (
          Int.incr timed_batches;
          Float.of_int d
          *. if (persistent || !timed_batches <= 16) && !timed_batches % 4 <> 0 then 3. else 1.))
      ()
  in
  let recovered = call ~backend:"metal" ~timing:Autotune.Queued ~persistent:false in
  let refused = call ~backend:"metal" ~timing:Autotune.Queued ~persistent:true in
  p "a transiently contended Metal window retries once and admits the fresh window"
    (List.equal Poly.equal recovered.retry_windows [ (16, 0) ]
    && Option.is_some (Autotune.admitted_timing_ms recovered.reading)
    && recovered.window_batches = 25
    && Float.equal recovered.reading.ms 1.);
  p "persistent Metal contention retries once and remains refused"
    (List.equal Poly.equal refused.retry_windows [ (16, 0) ]
    && Option.is_none (Autotune.admitted_timing_ms refused.reading)
    && refused.reading.contended && refused.window_batches = 16);
  p_all "recovered and refused retries each count one discarded first window" [ recovered; refused ]
    ~f:(fun c -> c.retries_started = 1);
  p_all "the returned window excludes the discarded samples and accounts for every launch"
    [ recovered; refused ] ~f:(fun c ->
      c.reading.samples = c.window_batches
      && c.window_reports = 1 && c.reused_batches = 0
      && c.all_launches = c.calibration_launches + (c.settled_depth * (16 + c.window_batches)));
  p_all "cc queued contention gets no extra dispatches" [ "cc"; "multidev_cc" ] ~f:(fun backend ->
      let c = call ~backend ~timing:Autotune.Queued ~persistent:false in
      c.retries_started = 0 && List.is_empty c.retry_windows && c.reading.contended
      && c.all_launches = c.calibration_launches + (c.settled_depth * c.window_batches));
  p_all "contended isolated timing never retries and dispatches exactly its 16 samples"
    [ "metal"; "cc"; "multidev_cc"; "cuda"; "hip" ] ~f:(fun backend ->
      let c = call ~backend ~timing:Autotune.Isolated ~persistent:false in
      c.retries_started = 0 && List.is_empty c.retry_windows && c.reading.contended
      && c.window_reports = 1 && c.all_launches = 16 && c.reading.samples = 16);
  p_all "contended CUDA and HIP queued timing calibrates but takes no retry" [ "cuda"; "hip" ]
    ~f:(fun backend ->
      let c = call ~backend ~timing:Autotune.Queued ~persistent:true in
      c.retries_started = 0 && List.is_empty c.retry_windows && c.reading.contended
      && (not (List.is_empty c.probes))
      && c.all_launches = c.calibration_launches + (c.settled_depth * c.window_batches));
  (* A depth-one call initially reuses the singles. Its retry must take new singles, rather than
     resume the very window it just refused. *)
  let slow =
    synthetic_call ~timing:Autotune.Queued
      ~cap:(Autotune.queue_depth_cap_for_backend Ir.Backend_intf.metal_facts)
      ~retry_contended:true ~fixed_ms:0. ~launch_ms:16.
      ~walls:(fun nth _ -> if nth <= 16 && nth % 4 <> 0 then 48. else 16.)
      ()
  in
  p "a refused reused depth-one window retries with fresh singles"
    (List.equal Poly.equal slow.retry_windows [ (16, 16) ]
    && slow.retries_started = 1 && slow.settled_depth = 1 && slow.reused_batches = 0
    && slow.fresh_launches = 16 && slow.window_batches = 16
    && Option.is_some (Autotune.admitted_timing_ms slow.reading));
  let quiet =
    synthetic_call ~timing:Autotune.Queued
      ~cap:(Autotune.queue_depth_cap_for_backend Ir.Backend_intf.metal_facts)
      ~retry_contended:true ~fixed_ms:0. ~launch_ms:1. ()
  in
  p_all "an admitted Metal window gets no retry or extra dispatches" [ quiet ] ~f:(fun c ->
      c.retries_started = 0 && List.is_empty c.retry_windows
      && Option.is_some (Autotune.admitted_timing_ms c.reading)
      && c.all_launches = c.calibration_launches + (c.settled_depth * c.window_batches));
  let unresolved_clock =
    synthetic_call ~timing:Autotune.Queued
      ~cap:(Autotune.queue_depth_cap_for_backend Ir.Backend_intf.metal_facts)
      ~retry_contended:true ~fixed_ms:0. ~launch_ms:1.
      ~walls:(fun nth d -> if d > 1 && nth % 4 = 0 then 0. else Float.of_int d)
      ()
  in
  p_all "a degenerate clock is refused without a contention retry" [ unresolved_clock ] ~f:(fun c ->
      c.retries_started = 0 && List.is_empty c.retry_windows
      && Option.is_none (Autotune.admitted_timing_ms c.reading))

(* gh-ocannl-2579: LeNet's shared-box probe reached 10.543 ms at depth 3, then both confirmations
   stalled. The trace did not record the single minimum. Use a single that selects the same probe,
   and vary only the depth-2 wall around the rescue threshold. *)
let () =
  Stdio.printf "\n== CUDA depth-2 rescue and admission ==\n";
  let cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.cuda_facts in
  let call single walls =
    synthetic_call ~timing:Autotune.Queued ~cap ~fixed_ms:0. ~launch_ms:single
      ~walls:(fun nth d -> if d = 1 then single else walls nth d)
      ()
  in
  let rescue pair = call 4. (fun nth -> function 2 -> pair nth | 3 -> 10.543 | _ -> 24.6622) in
  let refused reason c =
    admission_is reason c && Option.is_none (Autotune.admitted_timing_ms c.reading)
  in
  let miss = rescue (fun _ -> 10.01243) and hit = rescue (fun _ -> 10.) in
  p "a depth-2 rescue 12 microseconds over target still refuses the isolated fallback"
    (match List.last miss.probes with
    | Some { role = Rescue_probe; depth = 2; _ } ->
        miss.settled_depth = 1 && refused Autotune.Refused_unbatched miss
    | _ -> false);
  p "at the target the same rescue admits the queued per-launch reading"
    (hit.settled_depth = 2
    && Option.equal Float.equal (Autotune.admitted_timing_ms hit.reading) (Some 5.));
  let stalled = rescue (fun nth -> if nth % 4 = 0 then 10. else 30.) in
  p "a successful rescue cannot admit a contended queued window"
    (stalled.settled_depth = 2 && refused Autotune.Refused_contended stalled);
  p_all "unresolved 15 to 26 ms depth-2 probes leave no shallower batch to rescue" [ 15.; 26. ]
    ~f:(fun pair ->
      let c = call 6. (fun _ _ -> pair) in
      match (c.probes, c.decisions) with
      | { role = Provisional_probe; depth = 2; _ } :: _, [ { rescue = None; _ } ] ->
          c.settled_depth = 1 && refused Autotune.Refused_unbatched c
      | _ -> false)

(* {1 The no-verdict fallback is wall-bounded (gh-ocannl-1096)} *)

(* When the CUDA/HIP calibration's affine fits never resolve, it falls back to a depth the fits did
   not choose. That fallback used to be the 2048 cap unconditionally: a bet that the per-launch cost
   is negligible, which the cap bounds in launches but not in wall. On gfx1151 a ~61 ms gpt2_mini
   candidate lost that bet: 126 s batches, 33,529 launches and 2016 s on one timing call. The
   synthetic devices below reproduce the ways to lose it, and the claim is the wall bound itself,
   read off each device's own clean cost model rather than off the policy: the launch work of the
   settled batch fits the 10 ms target, or the batch is a single launch.

   The slow device is 16 ms a launch whose batches grow slightly faster than linearly (1.5% at depth
   4, 12.5% at depth 32), and whose depth-2 probe reads non-monotone -- that gfx1151 candidate
   scaled down by four, into the band where a depth-2 probe still runs: singles at twice the target
   or more settle at depth 1 with no probe at all since gh-ocannl-1627. Drift proportional to the
   wall is all it takes: the fit's 2.5 ms noise tolerance is under 1% of a slow candidate's batch,
   so every depth-separated pair reads as an impossible negative fixed term, and each unresolved
   pair doubles the depth until the validation loop runs out.

   The two threshold devices are the cases a bound extrapolated through a per-launch cost gets wrong
   (Codex P1, rounds 1 and 2 on PR #846). Each is cheap at shallow depth and then grows
   quadratically from depth 80. The first reaches the threshold at its provisional depth (400 ms
   there), so its cheapest [wall / depth] is the single launch's and would put the fallback right
   back at 80. The second has a 0.1 ms fixed term, so its clean provisional probe (depth 50, 5.1 ms)
   projects a target depth one rounding step above where such a bound would land, and that
   validation reads ~600 ms.

   The fast device is the negative control: a ~8 us launch behind a 62.5 us round trip whose
   validation and confirmation batches, the ones deeper than its provisional probe, are stalled to a
   flat 40 ms, which also leaves the fits unresolved. A stall and a queue threshold read the same,
   so its fallback cannot go past what it measured within the target either -- but it must still
   batch: a fix that returned depth 1 on every unresolved calibration would turn its queued reading
   back into an isolated one.

   Where no batch at all was measured within the target for a candidate whose single launch owed it
   one -- a 0.1 ms kernel whose every batched probe is stalled to 40 ms (Codex P1, round 3 on PR
   #846) -- the depth-1 reading left would be the isolated objective. Such a call is refused, not
   ranked, exactly as a stalled window is. A slow candidate, owed depth 1 by its own single launch,
   is not. The first threshold device used to be refused the same way, on every search; since
   gh-ocannl-1098 a rescue probe below its shallowest over-target batch times it (below). *)
let () =
  Stdio.printf "\n== the no-verdict fallback is wall-bounded ==\n";
  let gpu_cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.hip_facts in
  let unresolved what ?(fixed_ms = 0.) ~launch_ms clean =
    let c =
      synthetic_call ~timing:Autotune.Queued ~cap:gpu_cap ~fixed_ms ~launch_ms
        ~walls:(fun _nth d -> clean d)
        ()
    in
    describe (what ^ ", unresolved fits") c;
    c
  in
  let slow_clean d = (16. *. Float.of_int d) +. (Float.of_int (d * d) /. 16.) in
  let slow = unresolved "slow" ~launch_ms:16. (fun d -> if d = 2 then 15. else slow_clean d) in
  let threshold_clean d =
    if d < 80 then 0.125 *. Float.of_int d else 0.0625 *. Float.of_int (d * d)
  in
  let threshold = unresolved "queue threshold" ~launch_ms:0.125 threshold_clean in
  let offset_launch_work d =
    if d < 80 then 0.1 *. Float.of_int d else 0.0625 *. Float.of_int (d * d)
  in
  let offset =
    unresolved "queue threshold above a fixed term" ~fixed_ms:0.1 ~launch_ms:0.1 (fun d ->
        if d < 80 then 0.1 +. offset_launch_work d else offset_launch_work d)
  in
  let fast_fixed_ms = 0.0625 and fast_launch_ms = 0.0078125 in
  let fast_launch_work d = fast_launch_ms *. Float.of_int d in
  let fast =
    unresolved "fast, stalled validation" ~fixed_ms:fast_fixed_ms ~launch_ms:fast_launch_ms
      (fun d -> if d >= 1272 then 40. else fast_fixed_ms +. fast_launch_work d)
  in
  let stalled_clean d = if d = 1 then 0.1 else 40. in
  let stalled = unresolved "every batch stalled" ~launch_ms:0.1 stalled_clean in
  let cases =
    [
      ("slow", slow, slow_clean);
      ("every batch stalled", stalled, stalled_clean);
      ("queue threshold", threshold, threshold_clean);
      ("queue threshold above a fixed term", offset, offset_launch_work);
      ("fast", fast, fast_launch_work);
    ]
  in
  Verdict.p_all
    "an unresolved calibration never settles on a batch whose launch work exceeds the target" cases
    ~f:(fun (what, c, launch_work) ->
      let ok =
        c.settled_depth = 1 || Float.(launch_work c.settled_depth <= Autotune.queued_batch_ms)
      in
      if not ok then
        Stdio.eprintf "  %s: depth %d carries %g ms of launch work\n%!" what c.settled_depth
          (launch_work c.settled_depth);
      ok);
  p "a slow candidate whose fits never resolve is timed at depth 1, as isolated times it"
    (slow.settled_depth = 1
    && Option.equal Float.equal (Autotune.admitted_timing_ms slow.reading) (Some (slow_clean 1)));
  if Option.is_some (Autotune.admitted_timing_ms stalled.reading) then
    Stdio.eprintf "  every batch stalled: depth %d reading %g ms was admitted\n%!"
      stalled.settled_depth stalled.reading.ms;
  p "a candidate owed a batch that measured none within the target is refused, not timed isolated"
    (Option.is_none (Autotune.admitted_timing_ms stalled.reading));
  Verdict.p_all "a fallback that kept a batch measured within the target is admitted"
    [ ("queue threshold above a fixed term", offset); ("fast", fast) ]
    ~f:(fun (what, c) ->
      let admitted =
        c.settled_depth > 1 && Option.is_some (Autotune.admitted_timing_ms c.reading)
      in
      if not admitted then
        Stdio.eprintf "  %s: depth %d reading %g ms%s\n%!" what c.settled_depth c.reading.ms
          (if c.reading.contended then " (refused)" else "");
      admitted);
  (* The cost the issue is about, in launches: sixteen singles, twelve probes at each of depths 2
     through 32, and a timed window that reuses the singles. The cap fallback spent 16 x 2048
     more. *)
  p "a slow candidate's unresolved calibration costs no more than its probes"
    (slow.fresh_launches = 0
    && slow.all_launches = slow.calibration_launches
    && slow.all_launches <= 16 + (12 * (2 + 4 + 8 + 16 + 32)));
  (* {2 The probes themselves are wall-budgeted (gh-ocannl-1098)}

     The fallback above bounds the depth a call settles on, not what the calibration spends getting
     there. Its probes were budgeted in probes and launches only, and a launch can cost anything:
     the slow device above spent 760 launches (~49 s) doubling before the fallback, and the first
     threshold device ~1600 s doubling toward the cap. Four fixes, each pinned by a claim that
     failed before it:

     - the probes' summed wall has a budget, after which only the rescue probe may start, and each
     probe stops at three minima once its own wall passes two target-sized probes' -- the same
     threshold devices a per-launch bound was defeated by are the fixtures here, since a wall budget
     makes no per-launch extrapolation for them to defeat; - the fit's noise tolerance is a quarter
     of the base batch's wall rather than a quarter of the target, so a slow candidate's slightly
     superlinear first pair fits at once; - a resolved fit whose base is over the target but not its
     first crossing projects to the crossing, rather than keeping a batch of any length; - before
     refusing a candidate that measured no batch within the target, one rescue probe below its
     shallowest over-target batch, and a refusal that stands carries a reason of its own.

     The first threshold device, and the three below, are the fixtures. A 64 ms linear candidate is
     the depth-1 settle every slow gpt2_mini step takes (gh-ocannl-834); since gh-ocannl-1627 its
     singles alone settle it, with no probe. A 19 ms one whose depth-2 batch is 8% superlinear is
     the kind of pair the absolute 2.5 ms tolerance refused (the 61 ms, 3% one it was found on now
     takes no probe; [fit_queued_batch_depth_between] still pins that pair above). A 16 ms one whose
     depth-2 probe reads low sends its calibration doubling from an unresolved pair to a resolved
     one between two over-target batches, depths 4 and 8. The clean fast kernel is the negative
     control: a converging calibration's probes are target-sized, and the budget must not touch
     them. *)
  Stdio.printf "\n== calibration probes are wall-budgeted ==\n";
  let device what ?(fixed_ms = 0.) ~launch_ms clean =
    let c =
      synthetic_call ~timing:Autotune.Queued ~cap:gpu_cap ~fixed_ms ~launch_ms
        ~walls:(fun _nth d -> clean d)
        ()
    in
    describe what c;
    c
  in
  let linear_clean d = 64. *. Float.of_int d in
  let linear = device "64 ms a launch" ~launch_ms:64. linear_clean in
  let superlinear_clean d = (17. *. Float.of_int d) +. (2. *. Float.of_int (d * d)) in
  let superlinear =
    device "19 ms a launch, 8% superlinear at depth 2" ~launch_ms:19. superlinear_clean
  in
  let dip_clean d = 16. *. Float.of_int d in
  let dip =
    device "16 ms a launch, its depth-2 probe reading low" ~launch_ms:16. (fun d ->
        if d = 2 then 15. else dip_clean d)
  in
  (* Codex P1, round 2 on PR #847: a crossing sampled below two over-target batches is refitted
     against the upper one, and a fixed-dominated refit projects a batch of marginal work far past
     both. Singles at 12 ms, a low depth-2 probe (11 ms) and a pair (4, 40) / (8, 48) whose fixed
     term fills the target: the crossing samples depth 5 at 47 ms, and the refit (5, 47) / (8, 48)
     wants depth 30 -- past which this device's queue cost jumps. *)
  let jump_clean d =
    match d with
    | 1 -> 12.
    | 2 -> 11.
    | 4 -> 40.
    | 5 -> 47.
    | d when d <= 8 -> 48.
    | d -> 400. *. Float.of_int d
  in
  let jump =
    device "fixed-dominated, its queue cost jumping past depth 8" ~launch_ms:12. jump_clean
  in
  (* gh-ocannl-1100: two more exits settle on a depth no probe measured. The first is the last
     validation's affine projection. Singles at 2.5 ms and a concave curve walk the four validations
     through depths 6, 8, 10 and 14 (the longest path's), each reading under the target, and the
     last pair (10, 9.5) / (14, 9.5625) is nearly flat: its fit wants depth 42, three times the
     deepest probe, past which this device's queue cost jumps. *)
  let projected_clean d =
    match d with
    | 1 -> 2.5
    | 4 -> 7.
    | 6 -> 8.5
    | 8 -> 9.25
    | 10 -> 9.5
    | 14 -> 9.5625
    | d -> 400. *. Float.of_int d
  in
  let projected =
    device "the last validation's projection, its queue cost jumping past depth 14" ~launch_ms:2.5
      projected_clean
  in
  (* The second is a confirmation that reads below the target, which the confirmation branch scales
     from linearly. Singles at 2.5 ms, a provisional probe at depth 4 reading exactly the target,
     and a confirmation at depth 5 reading a quarter of that -- a clock ramping up between the two
     -- scale to depth 20, four times the deepest probe, past which the queue cost jumps. *)
  let scaled_clean d =
    match d with 1 -> 2.5 | 4 -> 10. | 5 -> 2.5 | d -> 400. *. Float.of_int d
  in
  let scaled =
    device "a confirmation scaled past depth 5, where its queue cost jumps" ~launch_ms:2.5
      scaled_clean
  in
  let converging =
    device "fast, clean" ~fixed_ms:fast_fixed_ms ~launch_ms:fast_launch_ms (fun d ->
        fast_fixed_ms +. fast_launch_work d)
  in
  (* gh-ocannl-1144: a sub-5 us launch reaches the target exactly at the GPU cap. The synchronized
     single includes a larger round trip, so its provisional batch is short. One fixture projects to
     the cap immediately; the other first validates a shallower projection, whose measured slope
     then wants the cap. Neither may settle before spending its remaining validations on measured
     doublings. Dyadic costs keep the target at the cap exact. *)
  let micro_launch_ms = Autotune.queued_batch_ms /. Float.of_int gpu_cap in
  let micro_clean d = micro_launch_ms *. Float.of_int d in
  let micro what single_ms =
    device what ~launch_ms:single_ms (fun d -> if d = 1 then single_ms else micro_clean d)
  in
  let micro_initial = micro "microsecond, its provisional fit wants the cap" 0.03125 in
  let micro_later =
    device "microsecond, its validation fit wants the cap" ~launch_ms:0.0625 (fun d ->
        if d = 1 then 0.0625 else if d = 160 then 1.25 else micro_clean d)
  in
  let micro_exhausted = micro "microsecond, its validation probes run out" 0.25 in
  let micro_wall_stopped =
    device "microsecond, its cap-directed validation spends the wall budget" ~launch_ms:0.03125
      (fun d -> if d = 1 then 0.03125 else if d > 320 then 320. else micro_clean d)
  in
  p_all "a cap projection uses remaining validation probes to reach the fast kernel's target"
    [ micro_initial; micro_later ] ~f:(fun c ->
      c.settled_depth = gpu_cap
      && Float.equal (micro_clean c.settled_depth) Autotune.queued_batch_ms
      && Option.is_some (Autotune.admitted_timing_ms c.reading));
  p_all "the fast kernel's cap is measured within the validation probe budget"
    [ micro_initial; micro_later ] ~f:(fun c ->
      List.exists c.probes ~f:(fun pr ->
          pr.depth = gpu_cap && Float.equal pr.min_ms Autotune.queued_batch_ms)
      && List.count c.probes ~f:(fun pr -> Poly.equal pr.role Autotune.Validation_probe)
         <= Autotune.max_depth_validation_probes);
  p_all "cap-directed validations advance by at most one measured doubling"
    [ (micro_initial, 0); (micro_later, 1) ]
    ~f:(fun (c, projected_validations) ->
      let validations = ref 0 in
      List.fold c.probes ~init:(1, true) ~f:(fun (deepest, ok) pr ->
          if Poly.equal pr.role Autotune.Validation_probe then Int.incr validations;
          ( Int.max deepest pr.depth,
            ok
            && ((not (Poly.equal pr.role Autotune.Validation_probe))
               || !validations <= projected_validations
               || pr.depth <= Autotune.queue_depth_projection_factor * deepest) ))
      |> snd);
  p "a cap-directed calibration stops when its validation probes run out"
    (List.count micro_exhausted.probes ~f:(fun pr -> Poly.equal pr.role Autotune.Validation_probe)
     = Autotune.max_depth_validation_probes
    && micro_exhausted.settled_depth < gpu_cap
    && List.fold micro_exhausted.probes ~init:1 ~f:(fun deepest pr -> Int.max deepest pr.depth)
       < gpu_cap);
  p "a cap-directed validation is charged to the wall budget and starts no further probe"
    (List.count micro_wall_stopped.probes ~f:(fun pr ->
         Poly.equal pr.role Autotune.Validation_probe)
     = 1
    && Float.(
         List.sum (module Float) micro_wall_stopped.probes ~f:(fun pr -> pr.wall_ms)
         >= Autotune.queue_calibration_wall_ms)
    && micro_wall_stopped.settled_depth = 320);
  (* The longest path [queue_calibration_max_probes] counts, walked by one device: the provisional
     probe, four validations, a confirmation, its stall retry, a sampled shallower crossing, and the
     rescue. Singles at 2.5 ms give provisional depth 4. Its probe (7 ms) and three validations read
     under the target on a concave curve, so each fit projects one step deeper (6, 8, 10, 14). Past
     depth 10 the cost jumps to a flat ~10.1 ms, so the fourth validation brackets the target at its
     own depth and hands 14 to [confirm_or_scale]. The confirmation at 17 lands in a twelve-batch
     stall over twice that base, so it is retried. The clean retry's fit puts the crossing at 12,
     which is sampled there. Against 14 that sample fits a fixed term just under the target, a
     crossing of one launch, and a settle at depth 1 the singles contradict. The rescue below the
     shallowest over-target batch (12) tries depth 9, which reads 144 ms from the default branch.
     The probe at depth 10 already read 9.5 ms and remains usable. Before rescue, every batch is
     under two target-sized batches, so every probe takes all twelve minima, and the seven probes
     before the sampled crossing spend ~898 ms: the wall budget ends nothing early. *)
  let longest_clean d =
    match d with
    | 1 -> 2.5
    | 4 -> 7.
    | 6 -> 8.5
    | 8 -> 9.25
    | 10 -> 9.5
    | 11 -> 9.75
    | 12 -> 10.0859375
    | 14 -> 10.1015625
    | 17 -> 10.2421875
    | d -> 16. *. Float.of_int d
  in
  let longest =
    let stalled_batches = ref Autotune.queue_batch_probe_runs in
    device "the longest calibration path" ~launch_ms:2.5 (fun d ->
        if d = 17 && !stalled_batches > 0 then (
          Int.decr stalled_batches;
          20.25)
        else longest_clean d)
  in
  (* A confirmation that reads as a stall over twice its target-sized base is retried once at the
     same depth -- unless the stall itself spent the wall budget. Singles at 2.5 ms give provisional
     depth 4, whose probe reads exactly the target, so the confirmation at 5 is the second probe.
     Its batches are stalled to 320 ms, so it stops at three minima, and with the provisional
     probe's twelve target-sized batches the two have charged 1080 ms, past the 960 ms budget: the
     retry must not start. Before gh-ocannl-1119 the test grouped a retry with the confirmation it
     repeats, so no device's retry was ever held against the budget. *)
  let stall_at_budget =
    device "a confirmation stall that spends the budget" ~launch_ms:2.5 (fun d ->
        match d with 1 -> 2.5 | 4 -> 10. | 5 -> 320. | d -> 2.5 *. Float.of_int d)
  in
  (* The depth-32 confirmation stalls twice, leaving depth 26 at 10.3 ms as the shallowest
     over-target probe. A rescue near that crossing still reads over target under shared-device
     noise (10.15 ms at depth 25), though depth 20 has ample headroom. The control has genuinely
     over-target work at every batched depth. *)
  let rescue_device what shallower_wall =
    device what ~launch_ms:0.392 (function
      | 1 -> 0.392
      | 26 -> 10.3
      | d when d < 26 -> shallower_wall d
      | _ -> 24.)
  in
  let noisy_rescue =
    rescue_device "mild overshoot on a shared device" (fun d -> 0.15 +. (0.4 *. Float.of_int d))
  and over_target_rescue = rescue_device "every batched depth over target" (fun _ -> 10.125) in
  let rescued_at (c : synthetic_call) =
    match List.last c.probes with
    | Some { role = Rescue_probe; depth; min_ms; _ } ->
        Stdio.eprintf "  (not part of the golden) rescue at depth %d read %g ms\n%!" depth min_ms;
        Some depth
    | _ -> None
  in
  p "a mildly overshot probe leaves enough headroom for the rescue to time queued work"
    (Option.equal Int.equal (rescued_at noisy_rescue) (Some 20)
    && noisy_rescue.settled_depth = 20
    && Option.is_some (Autotune.admitted_timing_ms noisy_rescue.reading));
  p "a rescue that measures genuinely over-target work still refuses the candidate"
    (Option.is_some (rescued_at over_target_rescue)
    && over_target_rescue.reading.unbatched
    && Option.is_none (Autotune.admitted_timing_ms over_target_rescue.reading));
  let every_device =
    [
      ("slow, unresolved fits", slow);
      ("every batch stalled", stalled);
      ("queue threshold", threshold);
      ("queue threshold above a fixed term", offset);
      ("fast, stalled validation", fast);
      ("64 ms a launch", linear);
      ("19 ms a launch, superlinear", superlinear);
      ("16 ms a launch, low depth-2 probe", dip);
      ("fixed-dominated, jumping past depth 8", jump);
      ("the last validation's projection", projected);
      ("a confirmation scaled from below the target", scaled);
      ("fast, clean", converging);
      ("microsecond, initial cap projection", micro_initial);
      ("microsecond, later cap projection", micro_later);
      ("microsecond, exhausted validation probes", micro_exhausted);
      ("microsecond, exhausted wall budget", micro_wall_stopped);
      ("the longest calibration path", longest);
      ("a confirmation stall that spends the budget", stall_at_budget);
      ("mild overshoot on a shared device", noisy_rescue);
      ("every batched depth over target", over_target_rescue);
    ]
  in
  let is_rescue (pr : Autotune.calibration_probe) =
    match pr.role with Rescue_probe -> true | _ -> false
  in
  (* The calibration reserves its last probe for the rescue, even after the wall budget is spent. *)
  Verdict.p_all
    "no calibration probe but the rescue starts once the probes' wall has reached the budget"
    every_device ~f:(fun (what, c) ->
      let late =
        List.fold c.probes ~init:(0., 0) ~f:(fun (spent, late) (pr : Autotune.calibration_probe) ->
            ( spent +. pr.wall_ms,
              if Float.(spent >= Autotune.queue_calibration_wall_ms) && not (is_rescue pr) then
                late + 1
              else late ))
        |> snd
      in
      if late > 0 then Stdio.eprintf "  %s: %d probes started past the budget\n%!" what late;
      late = 0);
  Verdict.p_all "a rescue probe is the calibration's last" every_device ~f:(fun (_, c) ->
      not (List.exists (Option.value ~default:[] (List.drop_last c.probes)) ~f:is_rescue));
  p "a stall retry is not started once the stalled confirmation has spent the budget"
    (List.equal Poly.equal
       (List.map stall_at_budget.probes ~f:(fun pr -> pr.role))
       [ Provisional_probe; Confirmation_probe ]);
  Verdict.p_all
    "a converging calibration is untouched by the budgets: every probe takes all twelve minima"
    converging.probes ~f:(fun pr ->
      if pr.runs <> Autotune.queue_batch_probe_runs then
        Stdio.eprintf "  fast, clean: depth %d took %d minima\n%!" pr.depth pr.runs;
      pr.runs = Autotune.queue_batch_probe_runs);
  p "a converging calibration still reaches its affine target depth"
    (converging.settled_depth = 1272);
  (* gh-ocannl-834's depth-1 settle. Its depth-2 confirmation used to stop at three minima, its 128
     ms batches passing the per-probe budget at the second; since gh-ocannl-1627 singles this far
     over the target take no confirmation at all: sixteen launches, the window itself. *)
  p "a 64 ms candidate settles at depth 1 on its sixteen singles, with no probe"
    (linear.settled_depth = 1 && linear.fresh_launches = 0 && linear.calibration_launches = 16);
  (* The per-probe budget itself, on the probes that still run: the low-dip device's depth-8 probe
     reads 128 ms batches and stops at three minima rather than twelve. *)
  p "an over-target probe stops at three minima once its wall passes two target-sized probes'"
    (List.exists dip.probes ~f:(fun (pr : Autotune.calibration_probe) ->
         pr.depth = 8 && pr.runs = 3));
  p "a slow candidate's superlinear first pair fits within the wall-relative tolerance"
    (superlinear.settled_depth = 1
    && List.equal Int.equal (List.map superlinear.probes ~f:(fun pr -> pr.depth)) [ 2 ]);
  Verdict.p_all
    "a resolved calibration never settles on a batch whose launch work exceeds the target"
    [
      ("64 ms a launch", linear, linear_clean);
      ("19 ms a launch, superlinear", superlinear, superlinear_clean);
      ("16 ms a launch, low depth-2 probe", dip, dip_clean);
      ("fast, clean", converging, fast_launch_work);
    ]
    ~f:(fun (what, c, launch_work) ->
      let ok =
        c.settled_depth = 1 || Float.(launch_work c.settled_depth <= Autotune.queued_batch_ms)
      in
      if not ok then
        Stdio.eprintf "  %s: depth %d carries %g ms of launch work\n%!" what c.settled_depth
          (launch_work c.settled_depth);
      ok);
  (* The escaped depth is unmeasured and beyond every depth the calibration measured: neither the
     wall budget nor the fallback would ever check it. *)
  p "a refitted crossing never settles past the batches it was checked against"
    (let deepest = List.fold jump.probes ~init:1 ~f:(fun m pr -> Int.max m pr.depth) in
     if jump.settled_depth > deepest then
       Stdio.eprintf "  fixed-dominated: settled %d past the deepest probe %d\n%!"
         jump.settled_depth deepest;
     jump.settled_depth <= deepest && jump.settled_depth > 1);
  (* The bound over the probe record (gh-ocannl-1100), on every CUDA/HIP device in this section.
     Each of the two fixtures above walks its own exit -- read off its probes' roles -- and settles
     exactly at the bound, where its projection wanted deeper. *)
  let deepest_probe (c : synthetic_call) =
    List.fold c.probes ~init:1 ~f:(fun m (pr : Autotune.calibration_probe) -> Int.max m pr.depth)
  in
  let within_bound what c =
    let ok = c.settled_depth <= Autotune.queue_depth_projection_factor * deepest_probe c in
    if not ok then
      Stdio.eprintf "  %s: settled %d, past %d times the deepest probe %d\n%!" what c.settled_depth
        Autotune.queue_depth_projection_factor (deepest_probe c);
    ok
  in
  Verdict.p_all
    "no calibration settles deeper than queue_depth_projection_factor times the deepest batch it \
     probed"
    every_device ~f:(fun (what, c) -> within_bound what c);
  let roles (c : synthetic_call) = List.map c.probes ~f:(fun pr -> pr.role) in
  p "the last validation's projection past its deepest probe is capped at the bound"
    (List.equal Poly.equal (roles projected)
       [ Provisional_probe; Validation_probe; Validation_probe; Validation_probe; Validation_probe ]
    && projected.settled_depth = Autotune.queue_depth_projection_factor * deepest_probe projected);
  p "a confirmation scaled from below the target is capped at the bound"
    (List.equal Poly.equal (roles scaled) [ Provisional_probe; Confirmation_probe ]
    && scaled.settled_depth = Autotune.queue_depth_projection_factor * deepest_probe scaled);
  p
    "a kernel with a queue threshold below its provisional depth is rescued, timed within the \
     target"
    (threshold.settled_depth > 1
    && Float.(threshold_clean threshold.settled_depth <= Autotune.queued_batch_ms)
    && Option.is_some (Autotune.admitted_timing_ms threshold.reading));
  p "a refusal no rescue could lift carries its own reason, apart from the contention verdict"
    (stalled.reading.unbatched && not stalled.reading.contended);
  (* The bound is reached, not exceeded: the control flow's longest path is exactly
     [queue_calibration_max_probes] long, so enforcing the count cuts no path short. The path is the
     one the comment above [longest_clean] walks, branch by branch. *)
  let longest_roles = List.map longest.probes ~f:(fun pr -> pr.role) in
  if List.length longest.probes <> Autotune.queue_calibration_max_probes then
    Stdio.eprintf "  the longest calibration path: %d probes at depths %s\n%!"
      (List.length longest.probes)
      (String.concat ~sep:", " (List.map longest.probes ~f:(fun pr -> Int.to_string pr.depth)));
  p "the longest calibration path dispatches queue_calibration_max_probes probes"
    (List.length longest.probes = Autotune.queue_calibration_max_probes);
  p
    "the longest calibration path is the provisional probe, four validations, a confirmation, its \
     stall retry, a sampled crossing and the rescue"
    (List.equal Poly.equal longest_roles
       [
         Provisional_probe;
         Validation_probe;
         Validation_probe;
         Validation_probe;
         Validation_probe;
         Confirmation_probe;
         Stall_retry_probe;
         Crossing_probe;
         Rescue_probe;
       ]);
  p "when the last rescue probe misses, the deepest in-target batch already measured is timed"
    (match List.split_n longest.probes (List.length longest.probes - 1) with
    | earlier, [ ({ role = Rescue_probe; _ } as rescue) ] ->
        Option.equal Int.equal
          (Autotune.rescue_depth ~observed:(List.map earlier ~f:(fun pr -> (pr.depth, pr.min_ms))))
          (Some rescue.depth)
        && Float.(rescue.min_ms > Autotune.queued_batch_ms)
        && longest.settled_depth = 10
        && Option.is_some (Autotune.admitted_timing_ms longest.reading)
    | _ -> false);
  (* [time_routine]'s documented queued maximum, over every synthetic device in this file: a warmup
     and at most 64 synchronized singles, at most [queue_calibration_max_probes] probes of at most
     [queue_batch_probe_runs] batches, and a timed window of at most [max 64 repeats] batches, every
     batch at most the cap deep. [calibrate_and_time] dispatches no warmup, so the 65 is slack of
     one. *)
  let max_probe_batches = Autotune.queue_calibration_max_probes * Autotune.queue_batch_probe_runs in
  Verdict.p_all "every synthetic device's dispatches stay within time_routine's documented maximum"
    !synthetic_calls ~f:(fun (what, c) ->
      let bound = 65 + (c.cap * (max_probe_batches + Int.max 64 c.repeats)) in
      if c.all_launches > bound then
        Stdio.eprintf "  %s: %d launches past the documented %d\n%!" what c.all_launches bound;
      c.all_launches <= bound);
  (* The record against the device's own batch log, so a probe that dispatched without reporting, or
     misreported what it measured, fails here rather than thinning every claim above: the log opens
     with the record's synchronized singles, then each reported probe's batches in turn, at its
     depth, with their minimum and their finite positive sum -- and what follows is the timed
     loop's, at the settled depth, exactly as many batches as its windows dispatched. *)
  let singles = List.for_all ~f:(fun (d, _) -> d = 1) in
  Verdict.p_all "every reported probe is exactly the batches the device dispatched for it"
    !synthetic_calls ~f:(fun (what, c) ->
      let matches nth (pr : Autotune.calibration_probe) segment =
        let before, own = List.split_n segment (List.length segment - pr.runs) in
        pr.runs >= 1
        && List.length own = pr.runs
        && List.for_all own ~f:(fun (d, _) -> d = pr.depth)
        && Float.equal pr.min_ms
             (List.fold own ~init:Float.infinity ~f:(fun m (_, w) -> Float.min m w))
        && Float.equal pr.wall_ms
             (List.sum
                (module Float)
                own
                ~f:(fun (_, w) -> if Float.is_finite w && Float.is_positive w then w else 0.))
        && if nth = 0 then singles before else List.is_empty before
      in
      let ok =
        List.for_alli (List.zip_exn c.probes c.probe_batches) ~f:(fun nth (pr, segment) ->
            matches nth pr segment)
        &&
        if List.is_empty c.probes then singles c.unreported_batches
        else List.is_empty c.unreported_batches
      in
      if not ok then
        Stdio.eprintf "  %s: the reported probes disagree with the dispatched batches\n%!" what;
      ok);
  Verdict.p_all "every batch after the calibration is the timed loop's, at the settled depth"
    !synthetic_calls ~f:(fun (what, c) ->
      let dispatched (samples, reused) = samples - reused in
      let loop_ok =
        List.for_all c.loop_batches ~f:(fun (d, _) -> d = c.settled_depth)
        && List.length c.loop_batches
           = dispatched (c.window_batches, c.reused_batches)
             + List.sum (module Int) c.retry_windows ~f:dispatched
      and launches_ok = c.all_launches = c.calibration_launches + c.fresh_launches in
      if not loop_ok then
        Stdio.eprintf "  %s: the batches after the calibration are not the timed loop's\n%!" what;
      if not launches_ok then
        Stdio.eprintf "  %s: calibration_launches %d + fresh_launches %d <> all_launches %d\n%!"
          what c.calibration_launches c.fresh_launches c.all_launches;
      loop_ok && launches_ok);
  Stdio.eprintf
    "  (not part of the golden) most dispatches of any synthetic device: %d, probes %d\n%!"
    (List.fold !synthetic_calls ~init:0 ~f:(fun m (_, c) -> Int.max m c.all_launches))
    (List.fold !synthetic_calls ~init:0 ~f:(fun m (_, c) -> Int.max m (List.length c.probes)))

(* {1 Bounded superlinear confirmation under boost-clock settle (gh-ocannl-2376)}

   A +25% confirmation step amplifies a 4-15% per-launch boost-clock drop by 5-6x into a negative
   fitted intercept ([Fit_negative_fixed]). Before gh-ocannl-2376, [confirm_or_scale] treated that
   as [Cap_unresolved], collapsing a directly measured target-sized batch to depth 1 and refusing
   the call as [refused_unbatched] whenever the rescue probe also read over 10 ms. *)
let () =
  Stdio.printf "\n== bounded superlinear confirmation ==\n";
  let gpu_cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.hip_facts in
  let device what ~launch_ms clean =
    let c =
      synthetic_call ~timing:Autotune.Queued ~cap:gpu_cap ~fixed_ms:0. ~launch_ms
        ~walls:(fun _nth d -> clean d)
        ()
    in
    describe what c;
    c
  in
  let decision c = match c.decisions with [ d ] -> Some d | _ -> None in
  let roles c = List.map c.probes ~f:(fun (pr : Autotune.calibration_probe) -> pr.role) in
  (* Provisional depth 20 reads 10.125 ms (resolved); +25% confirmation at 25 reads 13.75 ms (+8.6%
     per launch -> fixed = -4.375 ms, Fit_negative_fixed, within 2x of 10.125). Rescue at 19 reads
     10.5 ms (> 10.0), so the unfixed calibration refused it as [refused_unbatched]. *)
  let clock_settle =
    device "boost-clock settle at provisional confirmation" ~launch_ms:0.5 (function
      | 1 -> 0.5
      | 20 -> 10.125
      | 25 -> 13.75
      | 19 -> 10.5
      | d -> 0.55 *. Float.of_int d)
  in
  (* Validation narrows 23 -> 22 (resolved at 10.4375 ms), then +25% confirmation at 27 reads 13.5
     ms (+5.4% per launch -> fixed = -3.0375 ms, Fit_negative_fixed). *)
  let clock_settle_after_val =
    device "boost-clock settle after validation narrowing" ~launch_ms:0.4375 (function
      | 1 -> 0.4375
      | 23 -> 10.75
      | 22 -> 10.4375
      | 27 -> 13.5
      | 21 -> 12.25
      | d -> 0.5 *. Float.of_int d)
  in
  (* Crossing interpolation with mild superlinear step: (16, 10.25) -> (20, 10.375) projects
     crossing 8, which reads 3.5 ms; refit (8, 3.5)/(16, 10.25) has fixed = -3.25 ms
     (Fit_negative_fixed) with per-launch ratio 1.464 <= 2.0, keeping the measured depth-16 target
     batch instead of falling back to depth 8 under [Cap_unresolved]. *)
  let crossing_clock_settle =
    device "crossing interpolation with mild superlinear step" ~launch_ms:0.625 (function
      | 1 -> 0.625
      | 16 -> 10.25
      | 20 -> 10.375
      | 8 -> 3.5
      | d -> 0.625 *. Float.of_int d)
  in
  (* Negative control 1: persistent >2x stall on confirmation must still retry once. The shallower
     depths also read over target, so this device ends at [Cap_unresolved] ->
     [refused_unbatched]. *)
  let persistent_confirm_stall =
    device "persistent >2x stall on confirmation" ~launch_ms:0.5 (function
      | 1 -> 0.5
      | 20 -> 10.125
      | 25 -> 25.0
      | d when d < 20 -> 10.0625
      | d -> 0.5 *. Float.of_int d)
  in
  (* Negative control 2: stalled upper batch in crossing interpolation (per-launch ratio 5.125 >
     2.0) must not settle at depth 16; it stays [Cap_unresolved] and falls back to depth 8. *)
  let stalled_upper_crossing =
    device "stalled upper batch in crossing interpolation" ~launch_ms:0.625 (function
      | 1 -> 0.625
      | 16 -> 10.25
      | 20 -> 10.375
      | 8 -> 1.0
      | d -> 0.1 *. Float.of_int d)
  in
  (* Negative control 3: fixed-dominated base already over 2x target (26 ms at depth 2) with
     Fit_negative_fixed at depth 3 (45 ms <= 2*26) must stay [Cap_unresolved], not accept depth
     2. *)
  let over_target_fixed_base =
    device "over-target fixed-dominated base with negative-fixed confirmation" ~launch_ms:19.
      (function
      | 1 -> 19.
      | 2 -> 26.
      | 3 -> 45.
      | d -> 19. *. Float.of_int d)
  in
  (* Negative control 4: validation jumps across the target via an unresolved [Fit_negative_fixed]
     pair ((8, 6.5) -> (13, 16.0), [base_resolved = false]), and confirmation at 16 reads 26.0 ms
     (<= 2*16, [Fit_negative_fixed]). Every other guard in [confirm_or_scale] holds (16 < 20, 26 <=
     32, Fit_negative_fixed), so only [base_resolved] keeps this [Cap_unresolved] and falls back to
     the resolved depth-8 batch rather than settling at depth 13. *)
  let unresolved_base_confirm =
    device "unresolved validation base with bounded negative-fixed confirmation" ~launch_ms:1.25
      (function
      | 1 -> 1.25
      | 8 -> 6.5
      | 13 -> 16.0
      | 16 -> 26.0
      | d -> 1.25 *. Float.of_int d)
  in
  p "a boost-clock settle during confirmation keeps the resolved target-sized base batch"
    (clock_settle.settled_depth = 20
    && Option.is_some (Autotune.admitted_timing_ms clock_settle.reading)
    && List.equal Poly.equal (roles clock_settle) [ Provisional_probe; Confirmation_probe ]
    &&
    match decision clock_settle with
    | Some d -> (
        Poly.equal d.settle Autotune.Measured_batch
        && admission_is Autotune.Admitted clock_settle
        && Option.is_none d.rescue
        &&
        match d.fit with
        | Some f -> Poly.equal f.verdict Autotune.Fit_negative_fixed
        | None -> false)
    | None -> false);
  p "a boost-clock settle after validation narrowing keeps the validated target-sized batch"
    (clock_settle_after_val.settled_depth = 22
    && Option.is_some (Autotune.admitted_timing_ms clock_settle_after_val.reading)
    && List.equal Poly.equal (roles clock_settle_after_val)
         [ Provisional_probe; Validation_probe; Confirmation_probe ]
    &&
    match decision clock_settle_after_val with
    | Some d -> (
        Poly.equal d.settle Autotune.Measured_batch
        && admission_is Autotune.Admitted clock_settle_after_val
        &&
        match d.fit with
        | Some f -> Poly.equal f.verdict Autotune.Fit_negative_fixed
        | None -> false)
    | None -> false);
  p "a mild superlinear crossing refit keeps the measured target-sized upper batch"
    (crossing_clock_settle.settled_depth = 16
    && Option.is_some (Autotune.admitted_timing_ms crossing_clock_settle.reading)
    &&
    match decision crossing_clock_settle with
    | Some d -> (
        Poly.equal d.settle Autotune.Measured_batch
        && admission_is Autotune.Admitted crossing_clock_settle
        &&
        match d.fit with
        | Some f -> Poly.equal f.verdict Autotune.Fit_negative_fixed
        | None -> false)
    | None -> false);
  p "a persistent >2x confirmation stall still retries once and refuses unbatched"
    (persistent_confirm_stall.settled_depth = 1
    && persistent_confirm_stall.reading.unbatched
    && Option.is_none (Autotune.admitted_timing_ms persistent_confirm_stall.reading)
    && List.equal Poly.equal (roles persistent_confirm_stall)
         [ Provisional_probe; Confirmation_probe; Stall_retry_probe; Rescue_probe ]
    &&
    match decision persistent_confirm_stall with
    | Some d ->
        Poly.equal d.settle Autotune.Cap_unresolved
        && admission_is Autotune.Refused_unbatched persistent_confirm_stall
    | None -> false);
  p "a stalled upper batch (>2x per-launch) in crossing interpolation still falls back to crossing"
    (stalled_upper_crossing.settled_depth = 8
    && Option.is_some (Autotune.admitted_timing_ms stalled_upper_crossing.reading)
    &&
    match decision stalled_upper_crossing with
    | Some d -> Poly.equal d.settle Autotune.Cap_unresolved
    | None -> false);
  p "an over-2x-target base with Fit_negative_fixed confirmation stays Cap_unresolved"
    (over_target_fixed_base.settled_depth = 1
    &&
    match decision over_target_fixed_base with
    | Some d -> Poly.equal d.settle Autotune.Cap_unresolved
    | None -> false);
  p "an unresolved validation base with Fit_negative_fixed confirmation stays Cap_unresolved"
    (unresolved_base_confirm.settled_depth = 8
    && List.equal Poly.equal (roles unresolved_base_confirm)
         [ Provisional_probe; Validation_probe; Confirmation_probe ]
    &&
    match decision unresolved_base_confirm with
    | Some d -> (
        Poly.equal d.settle Autotune.Cap_unresolved
        &&
        match d.fit with
        | Some f -> Poly.equal f.verdict Autotune.Fit_negative_fixed
        | None -> false)
    | None -> false)

(* {1 The setting's spelling} *)

let () =
  Stdio.printf "\n== autotune_timing spelling ==\n";
  let reads s want =
    match Autotune.timing_of_setting s with got -> Poly.equal got want | exception _ -> false
  in
  p "\"queued\" selects the queued objective" (reads "queued" Autotune.Queued);
  p "\"isolated\" selects the isolated objective" (reads "isolated" Autotune.Isolated);
  p "the spelling is case- and space-insensitive" (reads " ISOLATED\n" Autotune.Isolated);
  (* The negative control: a misspelling must be refused rather than falling back to a mode the
     caller did not ask for -- silently timing under the other objective is the failure this whole
     issue is about. *)
  p "a misspelling is refused rather than defaulted"
    (match Autotune.timing_of_setting "batched" with
    | _ -> false
    | exception Utils.Invalid_config_value { key; expected; _ } ->
        String.equal key "autotune_timing"
        && String.is_substring expected ~substring:"isolated"
        && String.is_substring expected ~substring:"queued"
    | exception _ -> false)

(* {1 The instrument, on a routine that counts its own launches} *)

(* [n[0] += 1] over a one-element materialized node: every dispatch adds exactly one, and f32 counts
   integers exactly far past any dispatch count these loops can reach. Deliberately trivial, so that
   the same source is a scalar kernel on a GPU backend too -- this test runs on whichever backend is
   configured, and a nest heavy enough to be interesting would run as a single work item there. *)
let counter_node = Ll_test.node_factory ~first_id:9900 ~dims:[| 1 |] () "gh755_counter"

let counter_routine ?(name = "gh755_counter") () =
  let idx = Ll_test.fixed 0 in
  let bump =
    Ll_test.set_at counter_node idx
      (Ll_test.add (Ll_test.get counter_node [| idx |]) (Ll_test.c 1.))
  in
  let o =
    Ll_test.optimize ~requests:(Ll_test.stored counter_node) ~materialized:[ counter_node ] ~name
      bump
  in
  let ctx, routine = Ll_test.link ~name o in
  (o, ctx, routine)

type reading = {
  ms : float;
  contended : bool;
  unbatched : bool;
      (** Queued calibration found no supported batch: a refusal of its own, apart from [contended],
          which the claims below bypass as they bypass contention but name apart (gh-ocannl-996). *)
  dispersed : bool;
      (** The window met the 2x-majority rule (gh-ocannl-1558). On cc it can be admitted anyway, as
          the routine's own variance on a quiet host; the claims whose derivation rests on
          [median <= 2 * minimum] bypass it as they bypass a contended one. *)
  samples : int;
  wall_ms : float;
  dispatches : int;
  depth : int;
  calibration_dispatches : int;
  retry_dispatches : int;
  timed_wall_ms : float;
  timed_median_ms : float;
  timed_batches : int;
  reused : int;
}

(* Held so the cache-key section below asks about the SAME lowering the instrument measured, rather
   than minting a second one whose canonical form it would have to argue is equivalent. *)
let measured : (LL.optimized * Context.t) option ref = ref None

let () =
  Stdio.printf "\n== the instrument's two modes ==\n";
  let opt, ctx, routine = counter_routine () in
  let ctx = Context.set_values ctx counter_node [| 0. |] in
  measured := Some (opt, ctx);
  let count () = Int.of_float (Context.get_values ctx counter_node).(0) in
  (* Each call's own record (gh-ocannl-1263), through [time_routine]'s per-call [on_call]. The depth
     it settled on: the queued call calibrates independently, so nothing derived from a reading
     taken outside it (gh-ocannl-851, Codex round 2 on PR #521) stands in for what it actually used.
     And the window the returned minimum was taken over (gh-ocannl-994): the batches the timed loop
     ran and their summed and median wall. The per-launch envelope below is written against THIS
     window rather than against the call the test wraps a clock around, whose wall also holds the
     warmup and the calibration's synchronized singles. *)
  let measure timing =
    let record = ref None in
    let before = count () in
    let c0 = Mtime_clock.counter () in
    let result =
      Autotune.time_routine ~on_call:(fun c -> record := Some c) ~repeats:3 ~timing ctx routine
    in
    let wall_ms = Mtime.Span.to_float_ns (Mtime_clock.count c0) /. 1e6 in
    let c = Option.value_exn !record in
    let depth = c.decision.depth in
    {
      ms = result.ms;
      contended = result.contended;
      unbatched = result.unbatched;
      dispersed = result.dispersed;
      samples = result.samples;
      wall_ms;
      dispatches = count () - before;
      depth;
      calibration_dispatches = c.calibration_launches;
      retry_dispatches =
        Option.value_map c.discarded_window ~default:0 ~f:(fun (w : Autotune.timed_window) ->
            (w.samples - w.reused) * depth);
      timed_wall_ms = c.window.wall_ms;
      timed_median_ms = c.window.median_wall_ms;
      timed_batches = c.window.samples;
      reused = c.window.reused;
    }
  in
  (* The anchor the low side of the per-launch envelope below is written against: one launch plus
     one host synchronization, hand-rolled off the same two primitives the instrument uses and
     minimized over [ref_launch_samples]. This is the quantity [Isolated] is DEFINED as, so it is
     what a reading of it owes agreement with -- and, being a minimum, it is not the call's wall
     mean, which is where contention lands. Taken three times, on either side of each reading, so
     the anchor is a minimum over the whole window the two readings were taken in rather than a
     snapshot of whatever the host was doing before them. *)
  let ref_launch_samples = 16 in
  let ref_ctx = ref ctx in
  let ref_round_trip () =
    let best = ref Float.infinity in
    for _ = 1 to ref_launch_samples do
      let c0 = Mtime_clock.counter () in
      ref_ctx := Context.run !ref_ctx routine;
      Context.sync !ref_ctx;
      let dt = Mtime.Span.to_float_ns (Mtime_clock.count c0) /. 1e6 in
      if Float.(dt < !best) then best := dt
    done;
    !best
  in
  let before = ref_round_trip () in
  let iso = measure Autotune.Isolated in
  let que = measure Autotune.Queued in
  let between = ref_round_trip () in
  let que2 = measure Autotune.Queued in
  let iso2 = measure Autotune.Isolated in
  let after = ref_round_trip () in
  (* The low side of the [Isolated] claim below, as a predicate on the anchor so the anchor can be
     resampled against it. A contended reading needs no resampling: the claim bypasses it. *)
  let iso_within floor_ms = Float.(iso.ms >= floor_ms / 3.) in
  (* The anchor is a minimum, so it is contended exactly when EVERY one of its samples is: GPU
     time-slicing against a sibling CUDA process in a -j 8 suite holds a launch-plus-sync at 2-5 ms
     for a whole 16-sample window, while the isolated window between them still caught a majority of
     its batches at the idle 6 us (the 2026-10-22 rog-nv cuda sweep: anchors 3.23/1.88/4.77 ms
     around an isolated reading of 0.006 ms, against 0.0056 ms for all three anchors on the same
     commit alone). When the reading falls under the anchor, the anchor is resampled, under a bound,
     before the claim is judged. Sound in one direction only, which is the one the claim needs: a
     minimum over more samples can only move DOWN toward the true round trip and never below it, so
     a reading the claim would refuse against an uncontended anchor is still refused. *)
  let anchor_resample_windows = 32 and anchor_resample_wall_ms = 2000. in
  let floor_ms, resampled =
    let c0 = Mtime_clock.counter () in
    let rec resample floor_ms n =
      if
        iso.contended || iso.unbatched || iso_within floor_ms || n >= anchor_resample_windows
        || Float.(Mtime.Span.to_float_ns (Mtime_clock.count c0) / 1e6 >= anchor_resample_wall_ms)
      then (floor_ms, n)
      else resample (Float.min floor_ms (ref_round_trip ())) (n + 1)
    in
    resample (Float.min before (Float.min between after)) 0
  in
  (* [contended] is reported here because it is the escape hatch every executed claim below is
     written around: a reading that took it is outside the envelope those claims calibrate, so a
     calibration run has to be able to tell the two apart. The claims take it as their own argument
     ([p_unless], [gated ~unless]), so a reading that took it leaves a BYPASS record naming the
     claim and the hatch rather than a pass (gh-ocannl-996). *)
  let refused name r =
    [ (name ^ " window contended", r.contended); (name ^ " window unbatched", r.unbatched) ]
  in
  let dispersed name r = (name ^ " window dispersed", r.dispersed) in
  let timed_mean r = r.timed_wall_ms /. Float.of_int (max 1 (r.timed_batches * r.depth)) in
  let median_per_launch r = r.timed_median_ms /. Float.of_int (max 1 r.depth) in
  (* The instrument's own numbers as machine records beside the human line below (gh-ocannl-996):
     every reading the claims judge, and the anchor, so a threshold question is a query over the
     sweep's collected records rather than a campaign parsing this stderr. *)
  let num x = Printf.sprintf "%.9g" x in
  List.iter
    [ ("isolated", 1, iso); ("queued", 1, que); ("queued", 2, que2); ("isolated", 2, iso2) ]
    ~f:(fun (mode, round, r) ->
      Verdict.measure "timing reading"
        [
          ("backend", backend ());
          ("mode", mode);
          ("round", Int.to_string round);
          ("ms", num r.ms);
          ("contended", Bool.to_string r.contended);
          ("unbatched", Bool.to_string r.unbatched);
          ("dispersed", Bool.to_string r.dispersed);
          ("depth", Int.to_string r.depth);
          ("samples", Int.to_string r.samples);
          ("dispatches", Int.to_string r.dispatches);
          ("calibration_dispatches", Int.to_string r.calibration_dispatches);
          ("retry_dispatches", Int.to_string r.retry_dispatches);
          ("reused", Int.to_string r.reused);
          ("timed_batches", Int.to_string r.timed_batches);
          ("timed_wall_ms", num r.timed_wall_ms);
          ("timed_mean_ms", num (timed_mean r));
          ("timed_median_batch_ms", num r.timed_median_ms);
          ("median_per_launch_ms", num (median_per_launch r));
          ("call_wall_ms", num r.wall_ms);
        ]);
  Verdict.measure "round trip anchor"
    [
      ("backend", backend ());
      ("floor_ms", num floor_ms);
      ("before_ms", num before);
      ("between_ms", num between);
      ("after_ms", num after);
      ("resampled_windows", Int.to_string resampled);
      ("queued_over_round_trip", num (que.ms /. floor_ms));
    ];
  let contention r =
    if r.contended then " (contended)"
    else if r.unbatched then " (unbatched)"
    else if r.dispersed then " (dispersed, admitted)"
    else ""
  in
  Stdio.eprintf
    "  (not part of the golden) isolated %.6f ms%s over %d dispatches in %.1f ms wall; queued %.6f \
     ms%s over %d dispatches (batch depth %d) in %.1f ms wall; second round isolated %.6f ms%s, \
     queued %.6f ms%s (batch depth %d); round trip %.6f ms (%.6f/%.6f/%.6f, %d more windows); \
     queued/round-trip %.4f\n\
     %!"
    iso.ms (contention iso) iso.dispatches iso.wall_ms que.ms (contention que) que.dispatches
    que.depth que.wall_ms iso2.ms (contention iso2) que2.ms (contention que2) que2.depth floor_ms
    before between after resampled (que.ms /. floor_ms);
  let finite r = Float.is_finite r.ms && Float.is_positive r.ms in
  p_unless ~unless:(refused "isolated" iso)
    "isolated timing returns a positive finite per-launch time" (finite iso);
  p_unless ~unless:(refused "queued" que) "queued timing returns a positive finite per-launch time"
    (finite que);
  (* One launch per timed run, at least [repeats] runs and at most the 64-run top-up cap, plus the
     warmup. Two-sided: the upper bound would also admit a loop that stopped at the warmup. *)
  p_unless ~unless:(refused "isolated" iso) "isolated timing dispatches one launch per timed run"
    (iso.samples >= 16 && iso.samples <= 64 && iso.dispatches = 1 + iso.samples);
  p "isolated timing reports batch depth 1" (iso.depth = 1);
  (* The seam's report is not taken on faith: past the warmup (1) and the calibration dispatches,
     the dispatch counter must decompose into whole batches of the reported depth, between the 16
     guaranteed timed samples and the 64-run top-up cap. A loop batching at some depth other than
     the one it reported fails this on any count the reported depth does not divide. The batches a
     depth-1 settle reused from the calibration (gh-ocannl-1074) are already in its count, and only
     a depth-1 settle may reuse any. *)
  p_unless ~unless:(refused "queued" que)
    "queued timing dispatches whole batches at the reported depth"
    (que.depth >= 1 && que.calibration_dispatches >= 16 && que.samples >= 16 && que.samples <= 64
    && (que.reused = 0 || que.depth = 1)
    && que.dispatches
       = 1 + que.calibration_dispatches + que.retry_dispatches
         + ((que.samples - que.reused) * que.depth));
  p "isolated timing reuses no calibration" (iso.reused = 0);
  (* Depth > 1 is what queued mode IS. Gated on the depth the queued call itself reported: on a
     machine where one dispatch already costs a whole batch target the claim is vacuously true, and
     a vacuous [true] must not read like a verified one. The gate is judged before the hatch, as
     [gated ~unless] does everywhere: a contended pair at depth 1 is the skip a quiet one is, and a
     contended pair that batched is a bypass. *)
  let batches_here = que.depth > 1 in
  gated ~aggregation:`Environment ~on:(backend ()) ~when_:batches_here
    ~unless:(refused "queued" que @ refused "isolated" iso)
    ~detail:(fun () ->
      Printf.sprintf "queued %d dispatches at depth %d vs isolated %d" que.dispatches que.depth
        iso.dispatches)
    "queued timing dispatches more launches than isolated" (que.dispatches > iso.dispatches);
  (* Per launch, not per batch. The two sides refuse mirror errors: a reading that forgot to divide
     by the depth is about [depth] times the cost of a launch in that call, and a reading divided by
     the depth TWICE is that cost's [1/depth]. Both errors are claims about the same quantity the
     reading is -- the cost of one launch inside THIS call -- so both sides are written against the
     window the reading is a MINIMUM over, and against that window's MEDIAN batch, per launch. The
     call's [Autotune.timing_call] record reports the window: the batches the timed loop ran, their
     summed wall, and their median. A minimum cannot exceed the median of the same samples, so a
     correct reading satisfies the upper side by construction and a reading left per-batch
     overshoots it by [depth / 2]; the low side is below, and the depth from which either
     discriminates is derived further down from the same contention rule.

     The window, rather than the whole call the test clocks around: that wall also holds the warmup
     and the calibration's synchronized singles, and on a backend whose host round trip is two
     orders of magnitude above an amortized launch those few dozen singles are about 40% of the call
     -- so a whole-call mean is diluted by construction, and a host stall landing in the untimed
     part moves the anchor without moving the reading (Codex P2, round 1 on PR #735).

     The median, rather than that window's mean: [contended] declares the reading bypassed when a
     MAJORITY of the window's batches exceed twice its floor, so the regime these claims must
     survive is exactly the one a median is unmoved over, while one arbitrarily long batch among 64
     moves a mean without limit (Codex P2, round 2 on PR #735). The mean is still printed on stderr,
     since the dilution argument above is about it, and because the two together say how stalled a
     window was.

     And neither, rather than [floor_ms], where the low side used to be anchored at a fixed fraction
     (1/16) on the argument that both are minima and so face the same noise. They are -- but they
     are minima of DIFFERENT quantities: [floor_ms] is a launch plus the host synchronization that
     queueing exists to amortize away, and a queued reading is a launch without it. Their ratio is
     the backend's sync cost over its launch cost, which no fraction calibrated on one family of
     machines describes on another; three widenings of that divisor (gh-ocannl-839, -841, -851) were
     measuring it one machine at a time. gh-ocannl-994 measured it on purpose -- 534 runs of this
     instrument over five hosts, four backends and loads from idle to 6x oversubscription -- and
     found it spanning 0.0077 (idle multidev_cc on a 32-core Linux box: a 57 us worker-domain round
     trip against a 0.44 us amortized launch) to 1.2 (cc on the same boxes, where the round trip IS
     about one launch). That 160x spread is wider than the factor of [depth] the check has to
     resolve (200 on the cc, multidev_cc and Metal cap), so no constant fraction of [floor_ms] both
     admits every legitimate reading and refuses a twice-divided one -- the window is empty, not
     mis-centred. The 1/16 in force refused 23% of that sweep's non-contended readings, all of them
     multidev_cc under Linux (30 of 30 on one box), where the claim had been surviving on its
     contention hatch rather than on its envelope.

     [Isolated] is the one reading still compared to that round trip, and only on its low side: it
     IS that quantity by definition, so the two are one quantity's two implementations, and the
     factor of 3 stood at 1.8x clear of the worst measured ratio (0.61) across the same sweep. *)
  (* The seam's window is the one the reading summarizes: the loop counts its own batches, so an
     anchor taken from a window other than the one [samples] describes fails here rather than
     silently rescaling both sides of the envelope. *)
  p "both readings are anchored on the timed window they reported"
    (iso.timed_batches = iso.samples && que.timed_batches = que.samples);
  (* [Isolated] is compared to the round trip, which is measured independently and by hand off the
     same two primitives, so this is one quantity's two implementations against each other. One side
     only, and deliberately: at depth 1 a batch IS a launch, so a window-anchored upper side would
     be [min <= median] of the same samples -- a theorem, not a check -- while an upper side against
     the round trip compares two SEPARATELY sampled windows, and a uniformly delayed window is not
     [contended], so it fails valid readings on an oversubscribed host (Codex P2, round 4 on PR
     #735). The error such an upper side would refuse, a window summed or averaged instead of
     minimized, is refused on the injected clock above, where it needs no device and no second
     window. *)
  p_unless ~unless:(refused "isolated" iso) "isolated reading is a per-launch time"
    (iso_within floor_ms) ~detail:(fun () ->
      Printf.sprintf "%.6f ms vs round trip %.6f ms (median batch %.6f ms)" iso.ms floor_ms
        (median_per_launch iso));
  (* The depth from which either side of the queued envelope discriminates, derived rather than
     measured -- and it is a statement about the DEPTH, never about the reading. Round 2 gated the
     upper side on the error formed from the reading in hand, which decides whether to check using
     the very number in question: at depth 2 or 3 that ran the claim on exactly the per-batch
     reading it cannot refuse (Codex P2, round 3 on PR #735).

     The derivation is [Autotune.window_result]'s own contention rule, which is the condition under
     which these claims are made at all. It declares [contended] when at least half the window's
     batches exceed twice its minimum, so in a window these claims judge, FEWER than half do -- and
     the median, which sits at or below the middle of that majority at either parity, is therefore
     at most TWICE the minimum. Both sides follow from that bound. A per-batch reading IS the
     window's minimum, so the upper side refuses it when [minimum > 2 * median / depth], which
     [median <= 2 * minimum] turns into [depth > 4]. The low side admits a correct reading when
     [minimum >= max(1 / 64, 2 / depth) * median], which the same bound turns into [depth >= 4]. So
     each side takes the threshold its own arithmetic gives -- 5 and 4, not one shared 5, since a
     host settling on exactly depth 4 would otherwise skip a control provably safe and
     discriminating there (Codex P2, round 6 on PR #735) -- and both are structural on every window
     that is not already bypassed -- no constant from a sweep stands between a regression and this
     leg. Fleet-derived constants stood here for one round and were 32, which would have left depths
     5 through 31 unchecked on slower backend/host pairs (Codex P2, round 4 on PR #735).

     The sweep below then reads as corroboration rather than as justification, and its own tail
     reads back: every window it measured at below half its median WAS a contended one, because the
     invariant leaves no other possibility. *)
  let upper_discriminating_depth = 5 and low_discriminating_depth = 4 in
  gated ~aggregation:`Environment ~on:(backend ())
    ~when_:(que.depth >= upper_discriminating_depth)
    ~unless:(refused "queued" que)
    ~detail:(fun () ->
      Printf.sprintf "%.6f ms vs twice the median per launch %.6f ms at depth %d" que.ms
        (2. *. median_per_launch que)
        que.depth)
    "queued reading is a per-launch time rather than a per-batch one"
    Float.(que.ms <= 2. * median_per_launch que);
  (* The low side, as the larger of two terms that refuse on different grounds. [2 / depth] is
     structural: the reading is a minimum over the batches this median is a middle of, so it cannot
     exceed that median, a twice-divided one cannot exceed [median / depth], and a bound at twice
     that refuses it at EVERY depth with nothing measured. The 64 of the other term is not a round
     number: it is [Autotune.max_timing_runs], the top-up cap the sample-count claims above pin, so
     at that cap -- where the budget lands for any routine fast enough to batch at all -- the same
     structural argument refuses a reading divided by the RUN count on top of the launch count --
     but only as far as the window's own spread reaches, since such a reading sits at the minimum
     over 64 and the bound at the median over 64. That spread was 1.35x at the sweep's median and as
     little as 1.01x, so THAT refusal is opportunistic where the batch-depth one is guaranteed, and
     the anchor is not traded back for it: a statistic with a longer tail above the minimum would
     refuse a run-count division more often and false-fail on the stalls this bound exists to
     survive. The term's own job is to keep the bound from going slack where [2 / depth] falls far
     below any real reading, at CUDA's depth 2048, and to refuse any reading below a 64th of its
     window's middle. What the constants have to clear is the spread between a window's minimum and
     that middle, which the contention rule caps at 2 for every window these claims judge: over 342
     runs of the load ladder that produced the numbers above, re-read against the median, the
     minimum stayed at 0.19 of its window's median at worst -- a window the invariant says was
     contended, and so bypassed -- and every reading cleared the bound -- contended ones included,
     since the sweep did not sort them out -- the tightest by 7.4x, Metal at 6x oversubscription on
     a 16-core host where a depth of 39 makes [2 / depth] the binding term. The same runs put the
     minimum at 0.064 of their window's MEAN, which is the tail the median is here to cut. *)
  let queued_low_bound =
    Float.max
      (median_per_launch que /. 64.)
      (2. *. median_per_launch que /. Float.of_int (max 1 que.depth))
  in
  Stdio.eprintf
    "  (not part of the golden) timed windows: isolated %d batches in %.3f ms wall (mean %.6f ms, \
     median batch %.6f ms); queued %d batches of %d in %.3f ms wall (mean %.6f ms, median batch \
     %.6f ms, min/mean %.4f, min/median %.4f); queued low bound %.6f ms\n\
     %!"
    iso.timed_batches iso.timed_wall_ms (timed_mean iso) iso.timed_median_ms que.timed_batches
    que.depth que.timed_wall_ms (timed_mean que) que.timed_median_ms
    (que.ms /. timed_mean que)
    (que.ms /. median_per_launch que)
    queued_low_bound;
  (* The gated claims report through [gated] rather than [Verdict.pass_fail]: a skip prints
     [<claim>: true], so only [p]'s dialect keeps a legitimate skip's stdout identical to an
     evaluated pass and the golden intact (Codex P2, round 1 on PR #735; gh-ocannl-997 made
     [Verdict.gated] pick that dialect itself). The numbers a calibration run wants are on the
     stderr line above, on a passing run too; a failure also names its own in the claim's detail.

     The low side's own threshold, one shallower than the upper side's: at depth 4 the bound is half
     the window's median, which [median <= 2 * minimum] puts at or below a correct reading, while a
     twice-divided one -- a quarter of the minimum -- falls under it. Below that, a double division
     stops being separable from the window's ordinary spread and the leg says so rather than passing
     vacuously. *)
  gated ~aggregation:`Environment ~on:(backend ())
    ~when_:(que.depth >= low_discriminating_depth)
      (* A dispersed window is outside the [median <= 2 * minimum] bound this side rests on, whether
         or not its host-load attribution admitted it (gh-ocannl-1558). *)
    ~unless:(refused "queued" que @ [ dispersed "queued" que ])
    ~detail:(fun () ->
      Printf.sprintf "%.6f ms vs low bound %.6f ms at depth %d" que.ms queued_low_bound que.depth)
    "queued reading is not that per-launch time divided by the batch depth as well"
    Float.(que.ms >= queued_low_bound);
  (* Amortizing a round trip can only remove time, so a queued reading above the isolated one is the
     instrument reporting the wrong quantity, not a slow machine. The factor absorbs the noise a
     min-of-N leaves; the point of the claim is the direction.

     Both sides are minima, and a minimum only means what it says if one of the samples under it was
     taken while the host was not stalling. One reading each cannot promise that: the two calls
     occupy DISJOINT windows, so a burst landing in the queued one inverts the direction with
     neither reading wrong -- 6 of 28 runs at 3-4x oversubscription. Normalizing each reading by the
     round trip measured beside it does not repair it (the worst inversions survive at 99x, 3.5x and
     2.7x), because the stall is inside the batch rather than in the anchor. What does repair it is
     giving each mode more than one window: each is read twice and the claim is made on the min of
     its two, with the four calls ordered as a palindrome -- isolated, queued, queued, isolated --
     so that the two modes have the SAME mean sample time and no ordering bias is left for the
     direction to inherit. The other claims stay on the first round: they are about one call's own
     decomposition, not about a quantity two calls can be minimized over. *)
  let iso_min = Float.min iso.ms iso2.ms and que_min = Float.min que.ms que2.ms in
  p_unless
  (* A dispersed window admitted as a cc routine's own variance (gh-ocannl-1558) is bypassed as a
     contended one is: the direction needs one unstalled sample under each minimum. *)
    ~unless:
      (refused "first isolated" iso @ refused "second isolated" iso2 @ refused "first queued" que
     @ refused "second queued" que2
      @ [
          dispersed "first isolated" iso;
          dispersed "second isolated" iso2;
          dispersed "first queued" que;
          dispersed "second queued" que2;
        ])
    "queued timing does not read above isolated timing"
    Float.(que_min <= iso_min * 2.)
    ~detail:(fun () ->
      Printf.sprintf "queued %.6f ms (%.6f, %.6f) vs isolated %.6f ms (%.6f, %.6f)" que_min que.ms
        que2.ms iso_min iso.ms iso2.ms);
  (* The old wall-budget claim is intentionally gone: accumulating per-launch samples means a fast
     queued routine can run all 64 batches. The pure injected-clock claims above pin the budget;
     this executed leg pins only the absolute timed-batch dispatch cap, after the separately
     accounted calibration work. *)
  p_unless ~unless:(refused "queued" que) "queued timing stays within the 64-batch dispatch cap"
    (que.dispatches <= 1 + que.calibration_dispatches + que.retry_dispatches + (64 * que.depth))

(* {1 The test scopes reach the instrument's own reading}

   gh-ocannl-996 made every hatched claim above leave a BYPASS record when its window took the
   hatch, and a CHECKED one when it did not. On cc the bypass side was reachable only by load that
   never came (no cc window contended under 32 spinners), so it ran only on Metal and on a loaded
   multidev_cc. The test scopes now set the flags of the reading [time_routine] returns, not only of
   what a search admits, so a scope child drives one such claim through each side on any backend, cc
   included, and the parent reads the child's own record file. Two-sided, and each side against the
   physical verdict: the forced scope must bypass a window the child's script made admitted, and the
   cleared scope must check the SAME claim over a window the script made contended, so a scope that
   left [time_routine]'s reading physical fails both, on any host. The physical admission is read
   off the child's [on_call] record, which says the script did what the scope is judged against. *)
let () =
  Stdio.printf "\n== the test scopes reach time_routine's own reading ==\n";
  let exe = Stdlib.Filename.basename (Fresh_process.executable ()) in
  let records_var = "OCANNL_TOOL_VERDICT_RECORDS" in
  let run_scope_child scope =
    let dir = Stdlib.Filename.temp_dir "gh996_scope_child" "" in
    let env =
      Array.append
        (Fresh_process.strip_env_vars ~names:[ records_var ] (Unix.environment ()))
        [| records_var ^ "=" ^ dir |]
    in
    Exn.protect
      ~f:(fun () ->
        let child = Fresh_process.run ~env [ scope_child_mode; scope ] in
        let records =
          Stdlib.Sys.readdir dir |> Array.to_list
          |> List.concat_map ~f:(fun file ->
              Stdio.In_channel.read_lines (Stdlib.Filename.concat dir file))
        in
        (child, records))
      ~finally:(fun () ->
        Array.iter (Stdlib.Sys.readdir dir) ~f:(fun file ->
            Stdlib.Sys.remove (Stdlib.Filename.concat dir file));
        Stdlib.Sys.rmdir dir)
  in
  let hatched_records records =
    List.filter records ~f:(fun line ->
        List.exists [ "BYPASS"; "CHECKED" ] ~f:(fun kind ->
            String.is_prefix line ~prefix:("OCANNL_TOOL_VERDICT_" ^ kind ^ "\t")))
  in
  let record kind hatches =
    String.concat ~sep:"\t" [ "OCANNL_TOOL_VERDICT_" ^ kind; hatches; exe; scope_child_claim ]
  in
  let judge ~scope ~physical ~expected label =
    let ((status, out, _) as child), records = run_scope_child scope in
    let ran =
      Poly.equal status (Unix.WEXITED 0)
      && String.is_substring out ~substring:(scope_child_claim ^ ": true")
      && List.mem (String.split_lines out)
           ("scope child: physical admission " ^ physical)
           ~equal:String.equal
    in
    let recorded = List.equal String.equal (hatched_records records) [ expected ] in
    if not (ran && recorded) then (
      Fresh_process.report ~label:(scope ^ "-scope child") child;
      List.iter records ~f:(fun line ->
          Stdio.eprintf "  %s-scope child record: %s\n%!" scope (Fresh_process.prefixed line)));
    p
      (Printf.sprintf
         "%s scope: the child exits clean with the claim's passing row, its window physically %s"
         scope physical)
      ran;
    p label recorded
  in
  judge ~scope:"forced"
    ~physical:(Autotune.batch_admission_name Autotune.Admitted)
    ~expected:(record "BYPASS" "isolated window contended")
    "forced scope: time_routine's reading of an admitted window takes the contention hatch, so the \
     claim's one hatched record is a BYPASS naming it";
  judge ~scope:"cleared"
    ~physical:(Autotune.batch_admission_name Autotune.Refused_contended)
    ~expected:(record "CHECKED" "isolated window contended, isolated window unbatched")
    "cleared scope: over a contended window the same claim's one hatched record is a CHECKED \
     naming both hatches"

(* {1 The objective is part of the cache identity} *)

(* gh-ocannl-755, Codex P1 on PR #512: the two objectives crown different candidates, so an entry
   stored under one is not the answer to a search asking the other -- and its stored times are
   readings of a different quantity that a replay would copy into the reading process's report under
   that process's label. Keying on the objective is what keeps the regimes apart, and it is also
   what stops a warm cache from replaying isolated-crowned winners forever and defeating the new
   default outright. Pinned at the key rather than by driving a search: the key is the mechanism --
   a mismatched entry lives in a different file and is never looked up at all. *)
let () =
  Stdio.printf "\n== the objective in the cache key ==\n";
  let opt, ctx = Option.value_exn !measured in
  let canon = SC.canonicalize ~static_indices:[] opt in
  let limits = Context.hardware_limits ctx and backend = Context.backend_name ctx in
  let capabilities = Context.codegen_capabilities ctx in
  let key_for ?objective backend =
    let regime =
      SC.resolve_regime ?objective
        ~facts:(Context.backend_facts_of_name backend)
        ~limits ~capabilities ~backend ()
    in
    SC.cache_key ~timing_identity ~regime canon
  in
  let key objective = Option.value_exn (key_for ~objective backend) in
  p "the cache key is stable within one objective" (String.equal (key "queued") (key "queued"));
  p "the cache key separates the two timing objectives"
    (not (String.equal (key "isolated") (key "queued")));
  Verdict.p_all "CUDA and HIP queued keys carry the new timing-policy generation" [ "cuda"; "hip" ]
    ~f:(fun backend ->
      String.is_suffix
        (Option.value_exn (key_for ~objective:"queued" backend))
        ~suffix:"-tqueued-v3");
  p_all "CUDA and HIP queued keys cannot replay the prior timing-policy generation"
    [ "cuda"; "hip" ] ~f:(fun backend ->
      not
        (Option.equal String.equal
           (key_for ~objective:"queued" backend)
           (key_for ~objective:"queued-v2" backend)));
  p_all "isolated keys retain their unchanged timing generation" [ "cuda"; "hip"; "cc"; "metal" ]
    ~f:(fun backend ->
      String.is_suffix
        (Option.value_exn (key_for ~objective:"isolated" backend))
        ~suffix:"-tisolated");
  Verdict.p_all "cc and Metal queued keys retain their unchanged timing generation"
    [ "cc"; "multidev_cc"; "metal" ] ~f:(fun backend ->
      String.is_suffix (Option.value_exn (key_for ~objective:"queued" backend)) ~suffix:"-tqueued");
  (* Derived, not restated: a caller that resolved no mode of its own must key exactly as one that
     resolved the configured mode, or a test's hand-built entry would sit under a key no search
     looks up. *)
  p "an omitted objective keys as the configured one"
    (String.equal (Option.value_exn (key_for backend)) (key (SC.objective_tag ())));
  (* The tag a key carries is the mode's own spelling, so a report's objective and the entry that
     stored its times name the same thing. *)
  Verdict.p_all "the key's objective spelling round-trips through the mode"
    [ Autotune.Isolated; Autotune.Queued ] ~f:(fun m ->
      Poly.equal (Autotune.timing_of_setting (Autotune.timing_string m)) m)

let () =
  let _, ctx, routine = counter_routine ~name:"gh2509_alignment_counter" () in
  let ctx = Context.set_values ctx counter_node [| 0. |] in
  let events = ref [] in
  let record event = events := event :: !events in
  let sample_probe =
    let ids = [||] in
    Ok { Ir.Hip_timing_phase.ids; padding = Some 16 }
  in
  let module Driver : module type of Autotune.Context_driver = struct
    include Autotune.Context_driver

    let align_timing_queue _ctx ~await =
      record `Align;
      await ();
      Some sample_probe

    let dispatch ctx routine =
      record `Run;
      Context.dispatch ctx routine

    let await_within ctx ~seconds =
      record `Await;
      Context.await_within ctx ~seconds
  end
  in
  let module Timing = Autotune.Make (Driver) in
  let clock ~depth ~ordinal:_ _ = Float.of_int depth in
  let observed_call = ref None in
  Autotune.Seam.with_value Autotune.on_batch_wall clock (fun () ->
      Autotune.with_timing_call_observer
        (fun (c : Autotune.timing_call) ->
          record `Observe;
          observed_call := Some c)
        (fun () ->
          ignore
            (Timing.time_routine ~repeats:1 ~timing:Autotune.Isolated ctx routine
              : Autotune.timing_result)));
  let call = Option.value_exn !observed_call in
  let trace = List.rev !events in
  p "time_routine aligns the timing queue once and drains it before warmup"
    (Poly.equal (List.take trace 3) [ `Align; `Await; `Run ]
    && List.count trace ~f:(Poly.equal `Align) = 1);
  p "time_routine publishes timing_phase at call return after warmup and timed batches"
    (Option.equal
       (Result.equal
          (fun a b -> Option.equal Int.equal a.Ir.Hip_timing_phase.padding b.padding)
          String.equal)
       call.timing_phase (Some sample_probe)
    && Poly.equal (List.last trace) (Some `Observe));

  p "the unstaged probe carries the routine name when the caller supplied no label"
    (Option.equal String.equal call.call_label (Some (Driver.routine_name routine))
    && Option.is_none call.decision.phase);

  (* When a tagged call raises after alignment completes, timing_call_raised carries the probe. *)
  let observed_raised = ref None in
  let align_done = ref false in
  let module Stop_driver : module type of Autotune.Context_driver = struct
    include Driver

    let align_timing_queue ctx ~await =
      let res = Driver.align_timing_queue ctx ~await in
      align_done := true;
      res
  end
  in
  let module Stop_timing = Autotune.Make (Stop_driver) in
  let stopped = ref false in
  (try
     Autotune.with_timing_call_raised_observer
       (fun (r : Autotune.timing_call_raised) -> observed_raised := Some r)
       (fun () ->
         ignore
           (Stop_timing.time_routine ~tag_failures:true ~label:"gh2533_stopped" ~phase:"finals"
              ~stop:(fun () -> !align_done)
              ~repeats:1 ~timing:Autotune.Isolated ctx routine
             : Autotune.timing_result))
   with Autotune.Timing_stopped -> stopped := true);
  let raised = Option.value_exn !observed_raised in
  p "time_routine carries completed timing_phase on timing_call_raised when a tagged call raises"
    (!stopped
    && Option.equal
         (Result.equal
            (fun a b -> Option.equal Int.equal a.Ir.Hip_timing_phase.padding b.padding)
            String.equal)
         raised.raised_timing_phase (Some sample_probe));
  p "a stopped probe retains the candidate and search stage without a failure tag"
    (String.equal raised.raised_label "gh2533_stopped"
    && Option.equal String.equal raised.raised_search_phase (Some "finals")
    && Option.is_none raised.raised_phase);

  (* gh-ocannl-2600: a call that raises in its timed window reports the calibration it had finished,
     the same one a returned call of the same clock records; one that raises before its calibration
     settled reports none. The clock is the gh-ocannl-1184 boundary's, under the CUDA/HIP policy on
     any backend: two probes, settling at depth 2. *)
  let module Deep_driver : module type of Autotune.Context_driver = struct
    include Autotune.Context_driver

    let backend_facts _ctx = Ir.Backend_intf.hip_facts
    let align_timing_queue _ctx ~await:_ = None
  end
  in
  let module Deep_timing = Autotune.Make (Deep_driver) in
  let batches = ref 0 in
  let observed ?hopeless_against ?(stop_at = Int.max_value) ?(fail_at = Int.max_value) () =
    let returned = ref None and raised = ref None in
    batches := 0;
    let wall ~depth ~ordinal _ =
      if ordinal = fail_at then failwith "injected window failure";
      Int.incr batches;
      if depth = 1 then 9.75 else 1.25 +. (9. *. Float.of_int depth)
    in
    (try
       Autotune.Seam.with_value Autotune.on_batch_wall wall (fun () ->
           Autotune.with_timing_call_raised_observer
             (fun r -> raised := Some r)
             (fun () ->
               ignore
                 (Deep_timing.time_routine ~tag_failures:true ~label:"gh2600" ~phase:"seeds"
                    ~on_call:(fun c -> returned := Some c)
                    ~stop:(fun () -> !batches >= stop_at)
                    ?hopeless_against ~repeats:3 ~timing:Autotune.Queued ctx routine
                   : Autotune.timing_result)))
     with Autotune.Timing_stopped | Autotune.Timing_hopeless _ | Failure _ -> ());
    (!returned, !raised)
  in
  let whole =
    match observed () with
    | Some c, None -> c
    | _ -> failwith "the undisturbed call returns its record and raises nothing"
  in
  let calibration_batches =
    whole.calibration_singles
    + List.sum
        (module Int)
        whole.calibration_probes
        ~f:(fun (pr : Autotune.calibration_probe) -> pr.runs)
  in
  let calibration_of = function
    | None, Some (r : Autotune.timing_call_raised) -> `Raised r.raised_calibration
    | _ -> `Returned
  in
  p "the undisturbed call calibrates with two probes and settles at depth 2"
    (List.length whole.calibration_probes = 2 && whole.decision.depth = 2);
  p_all "a call that raises in its timed window reports the calibration it had finished"
    [
      ("stopped before the window's first batch", observed ~stop_at:calibration_batches ());
      ("stopped inside the window", observed ~stop_at:(calibration_batches + 2) ());
      ("cut as hopeless", observed ~hopeless_against:0.5 ());
      ("failed", observed ~fail_at:calibration_batches ());
    ]
    ~f:(fun (what, outcome) ->
      let ok =
        match calibration_of outcome with
        | `Raised (Some c) ->
            Poly.equal c.completed_decision whole.decision
            && Poly.equal c.completed_probes whole.calibration_probes
        | `Raised None | `Returned -> false
      in
      if not ok then Stdio.eprintf "  %s: not the finished calibration\n%!" what;
      ok);
  p_all "a call that raises before its calibration settled reports none"
    [ 0; 1; whole.calibration_singles; calibration_batches - 1 ]
    ~f:(fun stop_at ->
      match calibration_of (observed ~stop_at ()) with
      | `Raised None -> true
      | `Raised (Some _) | `Returned -> false);

  (* Both timing-call and raised-call observers contain ordinary failures and preserve Sys.Break. *)
  let call_fail_contained =
    let completed = ref false in
    Autotune.Seam.with_value Autotune.on_batch_wall clock (fun () ->
        Autotune.with_timing_call_observer
          (fun _ -> failwith "ordinary timing observer failure")
          (fun () ->
            ignore
              (Timing.time_routine ~repeats:1 ~timing:Autotune.Isolated ctx routine
                : Autotune.timing_result);
            completed := true));
    !completed
  in
  let call_break_escaped =
    try
      Autotune.Seam.with_value Autotune.on_batch_wall clock (fun () ->
          Autotune.with_timing_call_observer
            (fun _ -> raise Stdlib.Sys.Break)
            (fun () ->
              ignore
                (Timing.time_routine ~repeats:1 ~timing:Autotune.Isolated ctx routine
                  : Autotune.timing_result)));
      false
    with Stdlib.Sys.Break -> true
  in
  let raised_fail_contained =
    align_done := false;
    try
      Autotune.with_timing_call_raised_observer
        (fun _ -> failwith "ordinary raised observer failure")
        (fun () ->
          ignore
            (Stop_timing.time_routine ~tag_failures:true ~label:"gh2533_fail_contained"
               ~stop:(fun () -> !align_done)
               ~repeats:1 ~timing:Autotune.Isolated ctx routine
              : Autotune.timing_result));
      false
    with Autotune.Timing_stopped -> true
  in
  let raised_break_escaped =
    align_done := false;
    try
      Autotune.with_timing_call_raised_observer
        (fun _ -> raise Stdlib.Sys.Break)
        (fun () ->
          ignore
            (Stop_timing.time_routine ~tag_failures:true ~label:"gh2533_break_escaped"
               ~stop:(fun () -> !align_done)
               ~repeats:1 ~timing:Autotune.Isolated ctx routine
              : Autotune.timing_result));
      false
    with Stdlib.Sys.Break -> true
  in
  p "timing-call and raised-call observers contain ordinary failures and let Sys.Break escape"
    (call_fail_contained && call_break_escaped && raised_fail_contained && raised_break_escaped);
  Context.release ctx
