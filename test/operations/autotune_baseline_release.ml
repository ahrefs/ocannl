(* Baseline cleanup ownership and unwrapped process-fatal propagation around [Autotune.Make.tune]'s
   search-branch baseline timing.

   Pinned across four legs on [cc], where the serial baseline is compiled and dispatched. The first
   leg is an uninjected control: the baseline releases its working pool and context before candidate
   attempts begin, and the search ships a routine computing the reference values. The second leg
   injects a baseline preflight failure and checks that [Autotune.tune] propagates it unwrapped,
   reports [Pre_search_failure], and releases the baseline's working pool and context. The third leg
   adds a non-fatal error during [Finalize_before_free], checking that [release_quietly] absorbs it
   so the original preflight exception still propagates unwrapped. The fourth leg raises
   [Stdlib.Sys.Break] during [Finalize_before_free] after a baseline preflight failure, checking
   that the process-fatal interrupt escapes unwrapped rather than as [Base.Exn.Finally] so callers
   such as [Train.tune_placements] still recognize it as fatal. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module FI = Ir.Resource_fault_injection
module SO = Ir.Schedule_outcome
open Verdict.Claims

exception Injected_preflight

let approx_tol _ = 1e-4
let n = 8

let () =
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "abr_ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ "abr_mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op mc = ma * mb in
  let comp = Train.forward mc in

  let ref_ctx, ref_routine = Context.compile (Context.cpu ()) comp Ir.Indexing.Empty in
  let ref_ctx = Context.run ref_ctx ref_routine in
  let expected = Context.get_values ref_ctx mc.Tensor.value in
  Context.release ref_ctx;

  (* --- Leg 1: uninjected control --- *)
  let parent_control = Context.cpu () in
  let before = Ir.Alloc_census.snapshot () in
  let first_candidate_snapshot = ref None in
  let ctx_t, routine_t =
    Autotune.Seam.with_value Autotune.on_candidate_attempt
      (fun label ->
        if (not (String.equal label "baseline")) && Option.is_none !first_candidate_snapshot then
          first_candidate_snapshot := Some (Ir.Alloc_census.snapshot ()))
      (fun () ->
        Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:"" parent_control comp
          Ir.Indexing.Empty)
  in
  let at_first_candidate = Option.value_exn ~here:[%here] !first_candidate_snapshot in
  p "control: baseline released its working pools before the first candidate compiled"
    (at_first_candidate.Ir.Alloc_census.live_working_pools
     - before.Ir.Alloc_census.live_working_pools
    = 0);
  p "control: baseline released its context before the first candidate compiled"
    (Ir.Alloc_census.unreleased_contexts at_first_candidate
     - Ir.Alloc_census.unreleased_contexts before
    = 0);
  p "control: baseline pools were freed rather than dropped"
    (at_first_candidate.Ir.Alloc_census.pools_freed > before.Ir.Alloc_census.pools_freed);
  let ctx_t = Context.run ctx_t routine_t in
  p_close "control: winner ships and computes the reference values"
    (Context.get_values ctx_t mc.Tensor.value)
    expected ~tol:approx_tol;
  Context.release ctx_t;
  let after_control = Ir.Alloc_census.snapshot () in
  p "control: releasing the shipped winner returns live working pools to baseline"
    (after_control.Ir.Alloc_census.live_working_pools - before.Ir.Alloc_census.live_working_pools
    = 0);
  p "control: releasing the shipped winner returns unreleased contexts to baseline"
    (Ir.Alloc_census.unreleased_contexts after_control - Ir.Alloc_census.unreleased_contexts before
    = 0);
  Context.release parent_control;

  (* --- Leg 2: fault-injected baseline preflight failure releases baseline cleanly --- *)
  let parent_fail = Context.cpu () in
  let before_fail = Ir.Alloc_census.snapshot () in
  let preflights = ref 0 in
  let report_fail = ref None in
  let raised_preflight =
    Autotune.Seam.with_value Autotune.on_candidate_preflight
      (fun _routine_name ->
        Int.incr preflights;
        if !preflights = 1 then raise Injected_preflight)
      (fun () ->
        match
          Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
            ~report:(fun r -> report_fail := Some r)
            parent_fail comp Ir.Indexing.Empty
        with
        | _ -> false
        | exception Injected_preflight -> true
        | exception _ -> false)
  in
  let after_fail = Ir.Alloc_census.snapshot () in
  Context.release parent_fail;
  p "preflight failure: injection fired on the baseline" (!preflights = 1);
  p "preflight failure: original preflight exception propagates unwrapped" raised_preflight;
  p "preflight failure: report records Pre_search_failure at Preflight for baseline"
    (match !report_fail with
    | Some
        {
          Autotune.outcome =
            Autotune.Pre_search_failure { phase = SO.Preflight; candidate = Some "baseline"; _ };
          _;
        } ->
        true
    | _ -> false);
  p "preflight failure: baseline working pools are freed"
    (after_fail.Ir.Alloc_census.live_working_pools - before_fail.Ir.Alloc_census.live_working_pools
    = 0);
  p "preflight failure: baseline context is released"
    (Ir.Alloc_census.unreleased_contexts after_fail
     - Ir.Alloc_census.unreleased_contexts before_fail
    = 0);
  p "preflight failure: baseline pool free ran"
    (after_fail.Ir.Alloc_census.pools_freed > before_fail.Ir.Alloc_census.pools_freed);

  (* --- Leg 3: double failure with non-fatal release error keeps original exception --- *)
  let parent_nf = Context.cpu () in
  let preflights_nf = ref 0 and free_hits_nf = ref 0 in
  let kept_original =
    Autotune.Seam.with_value Autotune.on_candidate_preflight
      (fun _routine_name ->
        Int.incr preflights_nf;
        if !preflights_nf = 1 then raise Injected_preflight)
      (fun () ->
        FI.with_callback
          (function
            | FI.Finalize_before_free when !free_hits_nf = 0 ->
                Int.incr free_hits_nf;
                failwith "injected non-fatal baseline release failure"
            | _ -> ())
          ~f:(fun () ->
            match
              Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:"" parent_nf comp
                Ir.Indexing.Empty
            with
            | _ -> false
            | exception Injected_preflight -> true
            | exception _ -> false))
  in
  Context.release parent_nf;
  p "non-fatal double failure: Finalize_before_free fired during baseline cleanup"
    (!free_hits_nf = 1);
  p "non-fatal double failure: release_quietly absorbs cleanup error and propagates preflight"
    kept_original;

  (* --- Leg 4: double failure with process-fatal Sys.Break propagates Sys.Break unwrapped --- *)
  let parent_fatal = Context.cpu () in
  let preflights_fatal = ref 0 and free_hits_fatal = ref 0 in
  let propagated_break =
    Autotune.Seam.with_value Autotune.on_candidate_preflight
      (fun _routine_name ->
        Int.incr preflights_fatal;
        if !preflights_fatal = 1 then raise Injected_preflight)
      (fun () ->
        FI.with_callback
          (function
            | FI.Finalize_before_free when !free_hits_fatal = 0 ->
                Int.incr free_hits_fatal;
                raise Stdlib.Sys.Break
            | _ -> ())
          ~f:(fun () ->
            match
              Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:"" parent_fatal comp
                Ir.Indexing.Empty
            with
            | _ -> false
            | exception Stdlib.Sys.Break -> true
            | exception exn ->
                Stdio.eprintf "unexpected exception (not part of the golden): %s\n%!"
                  (Exn.to_string exn);
                false))
  in
  Context.release parent_fatal;
  p "fatal double failure: Finalize_before_free fired during baseline cleanup" (!free_hits_fatal = 1);
  p "fatal double failure: Sys.Break propagates unwrapped (not Exn.Finally)" propagated_break
