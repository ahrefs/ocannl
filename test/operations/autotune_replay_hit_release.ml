(* Cache-hit replay cleanup ownership when building [hit_report] in
   [Autotune.Make.replay_cache_entry] raises after the replay has already compiled.

   Pinned across four legs on [cc]: - Leg 1 (uninjected control): a cold search stores an entry with
   [best_steps] in [autotune_cache_replay_hit_release], and a warm replay links via
   [Outcome.Cache_replay], computes the reference values, and returns working pools and unreleased
   contexts to baseline when the shipped context is released. - Leg 2 (fault injected via
   [Autotune.on_seeded_plan] only after [D.link_outcome ~provenance:Outcome.Cache_replay] succeeds):
   the injected exception propagates unwrapped, [c.cctx]'s working pools and context are released
   (zero leaked pools/contexts; pool frees increased). - Leg 3 (double failure with a non-fatal
   [Finalize_before_free] error armed only after [on_seeded_plan] fires): [release_quietly] absorbs
   the cleanup error and propagates the [on_seeded_plan] exception unwrapped. - Leg 4 (double
   failure with process-fatal [Stdlib.Sys.Break] during [Finalize_before_free] armed only after
   [on_seeded_plan] fires): [Stdlib.Sys.Break] propagates unwrapped rather than wrapped in
   [Base.Exn.Finally].

   Cache-dependent claims are gated on the run's own timing identity and recorded cache I/O
   ([Test_utils.Cache_plant.unless_unkeyed_or_refused]) and shared via [Verdict.leg], beside an
   unwaived [Cache_plant.not_every_store_refused] check over the two seeding stores. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module FI = Ir.Resource_fault_injection
module SC = Ir.Schedule_cache
module Cache_plant = Test_utils.Cache_plant
open Verdict.Claims

exception Injected_seeded_plan

let approx_tol _ = 1e-4
let n = 8

let () =
  let cache_dir = "autotune_cache_replay_hit_release" in
  Scripted_search.clear_cache_dir cache_dir;
  let av =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let bv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let a = TDSL.ndarray av ~label:[ "arhr_a" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let b = TDSL.ndarray bv ~label:[ "arhr_b" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op c = a + b in
  let comp = Train.forward c in

  let ref_root = Context.cpu () in
  let ref_ctx, ref_routine = Context.compile ref_root comp Ir.Indexing.Empty in
  let ref_ctx = Context.run ref_ctx ref_routine in
  let expected = Context.get_values ref_ctx c.Tensor.value in
  Context.release ref_ctx;
  Context.release ref_root;

  let replay_links = ref 0 in
  let module Replay_driver : module type of Autotune.Context_driver = struct
    include Scripted_search.Driver

    let link_outcome ~provenance ?candidate code =
      let res = Autotune.Context_driver.link_outcome ~provenance ?candidate code in
      (match (provenance, res) with
      | Ir.Schedule_outcome.Cache_replay, Ok _ -> Int.incr replay_links
      | _ -> ());
      res
  end
  in
  let module Wrapped = Autotune.Make (Replay_driver) in
  (* Populate the schedule cache deterministically so the stored entry carries [best_steps]. *)
  let seed_cache ~parent () =
    let seed_report = ref None in
    let (seed_id, seed_ios), _record =
      Scripted_search.scripted
        ~measure:(fun _ -> 1.0)
        (fun () ->
          let ((seed_ctx, _seed_routine), observed), seed_ios =
            SC.recording_cache_io (fun () ->
                Scripted_search.with_observed_identity (fun () ->
                    Wrapped.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                      ~report:(fun r -> seed_report := Some r)
                      parent comp Ir.Indexing.Empty))
          in
          Context.release seed_ctx;
          (Option.value_exn ~here:[%here] observed, seed_ios))
    in
    let searched_ok =
      match !seed_report with
      | Some { Autotune.outcome = Autotune.Searched; _ } -> true
      | _ -> false
    in
    (searched_ok, seed_id, seed_ios)
  in

  let seed1_parent = Context.cpu () in
  let seed1_ok, seed1_id, seed1_ios =
    Exn.protect
      ~finally:(fun () -> Context.release seed1_parent)
      ~f:(fun () -> seed_cache ~parent:seed1_parent ())
  in
  p "setup: cold search completed and populated cache" seed1_ok;

  (* --- Leg 1: uninjected cache-hit control --- *)
  replay_links := 0;
  let parent_ctrl = Context.cpu () in
  let before_ctrl = Ir.Alloc_census.snapshot () in
  let report_ctrl = ref None in
  let ((ctx_ctrl, routine_ctrl), ctrl_observed), ctrl_ios =
    SC.recording_cache_io (fun () ->
        Scripted_search.with_observed_identity (fun () ->
            Wrapped.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
              ~report:(fun r -> report_ctrl := Some r)
              parent_ctrl comp Ir.Indexing.Empty))
  in
  let ctrl_id = Option.value_exn ~here:[%here] ctrl_observed in
  let ctrl_replayed =
    !replay_links = 1
    &&
    match !report_ctrl with
    | Some { Autotune.outcome = Autotune.Cache_replay; _ } -> true
    | _ -> false
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(seed1_id && ctrl_id) (seed1_ios @ ctrl_ios)
    "control: warm call hit the cache" ctrl_replayed;
  let ctx_ctrl = Context.run ctx_ctrl routine_ctrl in
  p_close "control: replayed routine computes the reference values"
    (Context.get_values ctx_ctrl c.Tensor.value)
    expected ~tol:approx_tol;
  Context.release ctx_ctrl;
  let after_ctrl = Ir.Alloc_census.snapshot () in
  Context.release parent_ctrl;
  p "control: releasing the replayed winner returns live working pools to baseline"
    (after_ctrl.Ir.Alloc_census.live_working_pools - before_ctrl.Ir.Alloc_census.live_working_pools
    = 0);
  p "control: releasing the replayed winner returns unreleased contexts to baseline"
    (Ir.Alloc_census.unreleased_contexts after_ctrl
     - Ir.Alloc_census.unreleased_contexts before_ctrl
    = 0);

  (* Second seeding store in the same directory gives [not_every_store_refused] two attempts. *)
  Scripted_search.clear_cache_dir cache_dir;
  let seed2_parent = Context.cpu () in
  let seed2_ok, seed2_id, seed2_ios =
    Exn.protect
      ~finally:(fun () -> Context.release seed2_parent)
      ~f:(fun () -> seed_cache ~parent:seed2_parent ())
  in
  p "setup: second cold search populated cache for fault legs" seed2_ok;
  Cache_plant.not_every_store_refused ~expected:(seed1_id && seed2_id)
    "setup: not every schedule-cache store was refused" (seed1_ios @ seed2_ios);

  (* Gate fault legs without [Verdict.leg ~when_:seed2_id]: [seed2_id] is observed from
     [Wrapped.tune] (outside [Verdict_scan.leg_gate_allowed_paths]), so [run_fault_leg] evaluates
     its thunk lazily only when [seed2_id] holds and always emits exactly one claim under
     [label]. *)
  let run_fault_leg label f =
    if not seed2_id then Cache_plant.unless_unkeyed ~identity:false label false
    else
      let id, ios, ok = f () in
      Cache_plant.unless_unkeyed_or_refused ~identity:(seed2_id && id) (seed2_ios @ ios) label ok
  in

  (* --- Leg 2: fault via on_seeded_plan while building hit_report releases c.cctx --- *)
  let leg2 =
    lazy
      (replay_links := 0;
       let parent_fail = Context.cpu () in
       Exn.protect
         ~finally:(fun () -> Context.release parent_fail)
         ~f:(fun () ->
           let before_fail = Ir.Alloc_census.snapshot () in
           let seam_hits = ref 0 in
           let (raised_injected, fail_observed), fail_ios =
             SC.recording_cache_io (fun () ->
                 Scripted_search.with_observed_identity (fun () ->
                     Autotune.Seam.with_value Autotune.on_seeded_plan
                       (fun plan ->
                         if !replay_links > 0 then (
                           Int.incr seam_hits;
                           raise Injected_seeded_plan)
                         else plan)
                       (fun () ->
                         match
                           Wrapped.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir parent_fail
                             comp Ir.Indexing.Empty
                         with
                         | ctx, _ ->
                             Context.release ctx;
                             false
                         | exception Injected_seeded_plan -> true
                         | exception _ -> false)))
           in
           let fail_id = Option.value_exn ~here:[%here] fail_observed in
           let after_fail = Ir.Alloc_census.snapshot () in
           (fail_id, fail_ios, !replay_links, !seam_hits, raised_injected, before_fail, after_fail)))
  in
  run_fault_leg "hit-report fault: Cache_replay link succeeded and on_seeded_plan fired once"
    (fun () ->
      let id, ios, links, hits, _, _, _ = Lazy.force leg2 in
      (id, ios, links = 1 && hits = 1));
  run_fault_leg "hit-report fault: injected exception propagates unwrapped" (fun () ->
      let id, ios, _, _, raised_injected, _, _ = Lazy.force leg2 in
      (id, ios, raised_injected));
  run_fault_leg "hit-report fault: replayed context was allocated before the fault" (fun () ->
      let id, ios, _, _, _, before_fail, after_fail = Lazy.force leg2 in
      ( id,
        ios,
        after_fail.Ir.Alloc_census.contexts_created > before_fail.Ir.Alloc_census.contexts_created
      ));
  run_fault_leg "hit-report fault: replayed working pools are freed" (fun () ->
      let id, ios, _, _, _, before_fail, after_fail = Lazy.force leg2 in
      ( id,
        ios,
        after_fail.Ir.Alloc_census.live_working_pools
        - before_fail.Ir.Alloc_census.live_working_pools
        = 0 ));
  run_fault_leg "hit-report fault: replayed context is released" (fun () ->
      let id, ios, _, _, _, before_fail, after_fail = Lazy.force leg2 in
      ( id,
        ios,
        Ir.Alloc_census.unreleased_contexts after_fail
        - Ir.Alloc_census.unreleased_contexts before_fail
        = 0 ));
  run_fault_leg "hit-report fault: pool free ran for the released replay" (fun () ->
      let id, ios, _, _, _, before_fail, after_fail = Lazy.force leg2 in
      (id, ios, after_fail.Ir.Alloc_census.pools_freed > before_fail.Ir.Alloc_census.pools_freed));

  (* --- Leg 3: double failure with non-fatal release error keeps original exception --- *)
  let leg3 =
    lazy
      (replay_links := 0;
       let parent_nf = Context.cpu () in
       let seam_hits_nf = ref 0 and free_hits_nf = ref 0 in
       let (kept_original, nf_observed), nf_ios =
         Exn.protect
           ~finally:(fun () -> Context.release parent_nf)
           ~f:(fun () ->
             SC.recording_cache_io (fun () ->
                 Scripted_search.with_observed_identity (fun () ->
                     Autotune.Seam.with_value Autotune.on_seeded_plan
                       (fun plan ->
                         if !replay_links > 0 then (
                           Int.incr seam_hits_nf;
                           raise Injected_seeded_plan)
                         else plan)
                       (fun () ->
                         FI.with_callback
                           (function
                             | FI.Finalize_before_free when !seam_hits_nf = 1 && !free_hits_nf = 0
                               ->
                                 Int.incr free_hits_nf;
                                 failwith "injected non-fatal cache-replay release failure"
                             | _ -> ())
                           ~f:(fun () ->
                             match
                               Wrapped.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir parent_nf
                                 comp Ir.Indexing.Empty
                             with
                             | ctx, _ ->
                                 Context.release ctx;
                                 false
                             | exception Injected_seeded_plan -> true
                             | exception _ -> false)))))
       in
       let nf_id = Option.value_exn ~here:[%here] nf_observed in
       (nf_id, nf_ios, !replay_links, !seam_hits_nf, !free_hits_nf, kept_original))
  in
  run_fault_leg
    "non-fatal double failure: Cache_replay link and on_seeded_plan preceded replay cleanup"
    (fun () ->
      let id, ios, links, seam_hits, free_hits, _ = Lazy.force leg3 in
      (id, ios, links = 1 && seam_hits = 1 && free_hits = 1));
  run_fault_leg
    "non-fatal double failure: release_quietly absorbs cleanup error and propagates injected exn"
    (fun () ->
      let id, ios, _, _, _, kept_original = Lazy.force leg3 in
      (id, ios, kept_original));

  (* --- Leg 4: double failure with process-fatal Sys.Break propagates unwrapped --- *)
  let leg4 =
    lazy
      (replay_links := 0;
       let parent_fatal = Context.cpu () in
       let seam_hits_fatal = ref 0 and free_hits_fatal = ref 0 in
       let (propagated_break, fatal_observed), fatal_ios =
         Exn.protect
           ~finally:(fun () -> Context.release parent_fatal)
           ~f:(fun () ->
             SC.recording_cache_io (fun () ->
                 Scripted_search.with_observed_identity (fun () ->
                     Autotune.Seam.with_value Autotune.on_seeded_plan
                       (fun plan ->
                         if !replay_links > 0 then (
                           Int.incr seam_hits_fatal;
                           raise Injected_seeded_plan)
                         else plan)
                       (fun () ->
                         FI.with_callback
                           (function
                             | FI.Finalize_before_free
                               when !seam_hits_fatal = 1 && !free_hits_fatal = 0 ->
                                 Int.incr free_hits_fatal;
                                 raise Stdlib.Sys.Break
                             | _ -> ())
                           ~f:(fun () ->
                             match
                               Wrapped.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                                 parent_fatal comp Ir.Indexing.Empty
                             with
                             | ctx, _ ->
                                 Context.release ctx;
                                 false
                             | exception Stdlib.Sys.Break -> true
                             | exception exn ->
                                 Stdio.eprintf
                                   "unexpected exception (not part of the golden): %s\n%!"
                                   (Exn.to_string exn);
                                 false)))))
       in
       let fatal_id = Option.value_exn ~here:[%here] fatal_observed in
       (fatal_id, fatal_ios, !replay_links, !seam_hits_fatal, !free_hits_fatal, propagated_break))
  in
  run_fault_leg "fatal double failure: Cache_replay link and on_seeded_plan preceded replay cleanup"
    (fun () ->
      let id, ios, links, seam_hits, free_hits, _ = Lazy.force leg4 in
      (id, ios, links = 1 && seam_hits = 1 && free_hits = 1));
  run_fault_leg "fatal double failure: Sys.Break propagates unwrapped (not Exn.Finally)" (fun () ->
      let id, ios, _, _, _, propagated_break = Lazy.force leg4 in
      (id, ios, propagated_break))
