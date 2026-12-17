(* Cache-hit replay cleanup ownership when building [hit_report] in
   [Autotune.Make.replay_cache_entry] raises after the replay has already compiled.

   Pinned across four legs on [cc]: - Leg 1 (uninjected control): a cold search stores an entry with
   [best_steps] in [autotune_cache_replay_hit_release], and a warm replay hits it, computes the
   reference values, and returns working pools and unreleased contexts to baseline when the shipped
   context is released. - Leg 2 (fault injected via [Autotune.on_seeded_plan] when [hit_report]
   forces [base.search_shape]): the injected exception propagates unwrapped, [c.cctx]'s working
   pools and context are released (zero leaked pools/contexts; pool frees increased). - Leg 3
   (double failure with a non-fatal [Finalize_before_free] error): [release_quietly] absorbs the
   cleanup error and propagates the [on_seeded_plan] exception unwrapped. - Leg 4 (double failure
   with process-fatal [Stdlib.Sys.Break] during [Finalize_before_free]): [Stdlib.Sys.Break]
   propagates unwrapped rather than wrapped in [Base.Exn.Finally].

   Cache-dependent claims are gated on the run's own timing identity and recorded cache I/O
   ([Test_utils.Cache_plant.unless_unkeyed_or_refused]), beside an unwaived
   [Cache_plant.not_every_store_refused] check over the two seeding stores. *)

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

let clean_cache dir =
  if Stdlib.Sys.file_exists dir && Stdlib.Sys.is_directory dir then
    Array.iter (Stdlib.Sys.readdir dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat dir f))

let () =
  let cache_dir = "autotune_cache_replay_hit_release" in
  clean_cache cache_dir;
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

  (* Populate the schedule cache deterministically so the stored entry carries [best_steps]. *)
  let seed_cache () =
    let seed_parent = Context.cpu () in
    let seed_id = Option.is_some (Context.timing_identity seed_parent) in
    let seed_report = ref None in
    let (seed_ctx, _seed_routine), seed_ios =
      SC.recording_cache_io (fun () ->
          Autotune.with_uncontended_test_windows (fun () ->
              Autotune.Seam.with_value Autotune.on_candidate_measured
                (fun ~label:_ ~digest:_ _ -> 1.0)
                (fun () ->
                  Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                    ~report:(fun r -> seed_report := Some r)
                    seed_parent comp Ir.Indexing.Empty)))
    in
    Context.release seed_ctx;
    Context.release seed_parent;
    let searched_ok =
      match !seed_report with
      | Some { Autotune.outcome = Autotune.Searched; _ } -> true
      | _ -> false
    in
    (searched_ok, seed_id, seed_ios)
  in

  let seed1_ok, seed1_id, seed1_ios = seed_cache () in
  p "setup: cold search completed and populated cache" seed1_ok;

  (* --- Leg 1: uninjected cache-hit control --- *)
  let parent_ctrl = Context.cpu () in
  let ctrl_id = Option.is_some (Context.timing_identity parent_ctrl) in
  let before_ctrl = Ir.Alloc_census.snapshot () in
  let report_ctrl = ref None in
  let (ctx_ctrl, routine_ctrl), ctrl_ios =
    SC.recording_cache_io (fun () ->
        Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
          ~report:(fun r -> report_ctrl := Some r)
          parent_ctrl comp Ir.Indexing.Empty)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(seed1_id && ctrl_id) (seed1_ios @ ctrl_ios)
    "control: warm call hit the cache"
    (match !report_ctrl with
    | Some { Autotune.outcome = Autotune.Cache_replay; _ } -> true
    | _ -> false);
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
  clean_cache cache_dir;
  let seed2_ok, seed2_id, seed2_ios = seed_cache () in
  p "setup: second cold search populated cache for fault legs" seed2_ok;
  Cache_plant.not_every_store_refused ~expected:(seed1_id && seed2_id)
    "setup: not every schedule-cache store was refused" (seed1_ios @ seed2_ios);

  let fault_cache_ready = seed2_id && not (List.exists seed2_ios ~f:Cache_plant.refused) in

  (* --- Leg 2: fault via on_seeded_plan while building hit_report releases c.cctx --- *)
  (if not fault_cache_ready then (
     let skip label =
       Cache_plant.unless_unkeyed_or_refused ~identity:seed2_id seed2_ios label false
     in
     skip "hit-report fault: on_seeded_plan fired once during cache replay";
     skip "hit-report fault: injected exception propagates unwrapped";
     skip "hit-report fault: replayed context was allocated before the fault";
     skip "hit-report fault: replayed working pools are freed";
     skip "hit-report fault: replayed context is released";
     skip "hit-report fault: pool free ran for the released replay")
   else
     let parent_fail = Context.cpu () in
     let fail_id = Option.is_some (Context.timing_identity parent_fail) in
     let before_fail = Ir.Alloc_census.snapshot () in
     let seam_hits = ref 0 in
     let raised_injected, fail_ios =
       SC.recording_cache_io (fun () ->
           Autotune.Seam.with_value Autotune.on_seeded_plan
             (fun _plan ->
               Int.incr seam_hits;
               raise Injected_seeded_plan)
             (fun () ->
               match
                 Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir parent_fail comp
                   Ir.Indexing.Empty
               with
               | ctx, _ ->
                   Context.release ctx;
                   false
               | exception Injected_seeded_plan -> true
               | exception _ -> false))
     in
     let after_fail = Ir.Alloc_census.snapshot () in
     Context.release parent_fail;
     let claim =
       Cache_plant.unless_unkeyed_or_refused ~identity:(seed2_id && fail_id) (seed2_ios @ fail_ios)
     in
     claim "hit-report fault: on_seeded_plan fired once during cache replay" (!seam_hits = 1);
     claim "hit-report fault: injected exception propagates unwrapped" raised_injected;
     claim "hit-report fault: replayed context was allocated before the fault"
       (after_fail.Ir.Alloc_census.contexts_created > before_fail.Ir.Alloc_census.contexts_created);
     claim "hit-report fault: replayed working pools are freed"
       (after_fail.Ir.Alloc_census.live_working_pools
        - before_fail.Ir.Alloc_census.live_working_pools
       = 0);
     claim "hit-report fault: replayed context is released"
       (Ir.Alloc_census.unreleased_contexts after_fail
        - Ir.Alloc_census.unreleased_contexts before_fail
       = 0);
     claim "hit-report fault: pool free ran for the released replay"
       (after_fail.Ir.Alloc_census.pools_freed > before_fail.Ir.Alloc_census.pools_freed));

  (* --- Leg 3: double failure with non-fatal release error keeps original exception --- *)
  (if not fault_cache_ready then (
     let skip label =
       Cache_plant.unless_unkeyed_or_refused ~identity:seed2_id seed2_ios label false
     in
     skip "non-fatal double failure: Finalize_before_free fired during replay cleanup";
     skip
       "non-fatal double failure: release_quietly absorbs cleanup error and propagates injected exn")
   else
     let parent_nf = Context.cpu () in
     let nf_id = Option.is_some (Context.timing_identity parent_nf) in
     let seam_hits_nf = ref 0 and free_hits_nf = ref 0 in
     let kept_original, nf_ios =
       SC.recording_cache_io (fun () ->
           Autotune.Seam.with_value Autotune.on_seeded_plan
             (fun _plan ->
               Int.incr seam_hits_nf;
               raise Injected_seeded_plan)
             (fun () ->
               FI.with_callback
                 (function
                   | FI.Finalize_before_free when !free_hits_nf = 0 ->
                       Int.incr free_hits_nf;
                       failwith "injected non-fatal cache-replay release failure"
                   | _ -> ())
                 ~f:(fun () ->
                   match
                     Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir parent_nf comp
                       Ir.Indexing.Empty
                   with
                   | ctx, _ ->
                       Context.release ctx;
                       false
                   | exception Injected_seeded_plan -> true
                   | exception _ -> false)))
     in
     Context.release parent_nf;
     let claim =
       Cache_plant.unless_unkeyed_or_refused ~identity:(seed2_id && nf_id) (seed2_ios @ nf_ios)
     in
     claim "non-fatal double failure: Finalize_before_free fired during replay cleanup"
       (!free_hits_nf = 1);
     claim
       "non-fatal double failure: release_quietly absorbs cleanup error and propagates injected exn"
       kept_original);

  (* --- Leg 4: double failure with process-fatal Sys.Break propagates unwrapped --- *)
  if not fault_cache_ready then (
    let skip label =
      Cache_plant.unless_unkeyed_or_refused ~identity:seed2_id seed2_ios label false
    in
    skip "fatal double failure: Finalize_before_free fired during replay cleanup";
    skip "fatal double failure: Sys.Break propagates unwrapped (not Exn.Finally)")
  else
    let parent_fatal = Context.cpu () in
    let fatal_id = Option.is_some (Context.timing_identity parent_fatal) in
    let seam_hits_fatal = ref 0 and free_hits_fatal = ref 0 in
    let propagated_break, fatal_ios =
      SC.recording_cache_io (fun () ->
          Autotune.Seam.with_value Autotune.on_seeded_plan
            (fun _plan ->
              Int.incr seam_hits_fatal;
              raise Injected_seeded_plan)
            (fun () ->
              FI.with_callback
                (function
                  | FI.Finalize_before_free when !free_hits_fatal = 0 ->
                      Int.incr free_hits_fatal;
                      raise Stdlib.Sys.Break
                  | _ -> ())
                ~f:(fun () ->
                  match
                    Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir parent_fatal comp
                      Ir.Indexing.Empty
                  with
                  | ctx, _ ->
                      Context.release ctx;
                      false
                  | exception Stdlib.Sys.Break -> true
                  | exception exn ->
                      Stdio.eprintf "unexpected exception (not part of the golden): %s\n%!"
                        (Exn.to_string exn);
                      false)))
    in
    Context.release parent_fatal;
    let claim =
      Cache_plant.unless_unkeyed_or_refused ~identity:(seed2_id && fatal_id) (seed2_ios @ fatal_ios)
    in
    claim "fatal double failure: Finalize_before_free fired during replay cleanup"
      (!free_hits_fatal = 1);
    claim "fatal double failure: Sys.Break propagates unwrapped (not Exn.Finally)" propagated_break
