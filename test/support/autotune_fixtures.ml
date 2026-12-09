(* Test-only conveniences over the autotuner's policy seams (audit AT-27, row B8 of
   ahrefs/ocannl#2666): each is a fixed instantiation of an exported library function, kept here so
   the library ships only what it runs. *)

open Base

(* The queue-memory cap of a [Queued_deep] backend (CUDA/HIP), which the depth policies below were
   written against. *)
let deep_queue_cap = Autotune.queue_depth_cap_for_backend Ir.Backend_intf.cuda_facts

(* One whole sampling window's reading: [Autotune.sample_window]'s stopping rule, read by
   [Autotune.window_result]. *)
let sample_min ~repeats ~sample =
  Autotune.window_result (Autotune.sample_window ~repeats ~sample ())

(* [Autotune.queued_batch_depth_with_cap] at the CUDA/HIP cap. *)
let queued_batch_depth = Autotune.queued_batch_depth_with_cap ~max_depth:deep_queue_cap

(* The affine refinement between two batch observations, at the CUDA/HIP cap, without its fit. *)
let refine_queued_batch_depth_between ~base_depth ~base_ms ~probe_depth ~probe_ms =
  let depth, wall_ms, (_ : Autotune.affine_fit) =
    Autotune.fit_queued_batch_depth_between_with_cap ~keep_depth2_base:false
      ~max_depth:deep_queue_cap ~base_depth ~base_ms ~probe_depth ~probe_ms
  in
  (depth, wall_ms)

(* The refinement from the synchronized single-launch minimum (depth 1) and one batch at
   [probe_depth]; a probe no deeper than the singles keeps depth 1 and its own wall. *)
let refine_queued_batch_depth ~single_ms ~probe_depth ~probe_ms =
  if probe_depth <= 1 then (1, probe_ms)
  else refine_queued_batch_depth_between ~base_depth:1 ~base_ms:single_ms ~probe_depth ~probe_ms

(* [Autotune.calibrate_and_time_with_retry_observer] with no observers, no phase, no hopeless
   reference, no prior depth, and the dispersion policy that refuses a dispersed window. *)
let calibrate_and_time ~retry_contended ~timing ~repeats ~queue_depth_cap ~batch =
  Autotune.calibrate_and_time_with_retry_observer ~hopeless_against:None ~prior_depth:None
    ~on_retry:(fun () -> ())
    ~on_call:(fun _ -> ())
    ~phase:None ~retry_contended ~dispersion:Refuse_dispersed ~timing ~repeats ~queue_depth_cap
    ~batch

(* The privatized preset extension alone, without the proposals it dropped. *)
let extend_with_privatize ~accum_prec ~static_indices sched seg =
  fst (Autotune.privatize_extension ~accum_prec ~static_indices sched seg)
