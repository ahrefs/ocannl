(* gh-ocannl-1446 / gh-ocannl-2561: HIP device-init deadline claims, spelled once for both
   alternatives of the hipjit [select] (gh-ocannl-1703). [test_hip_driver_init_deadline.real.ml]
   runs them in a leg open on the hip backend; [test_hip_driver_init_deadline.missing.ml] runs them
   in a leg closed for an environment reason. Only an open leg on a SIGALRM-capable platform calls
   the evidence functions. *)

open Verdict.Claims

let run ~leg ~hip_to_code_dies_by_deadline ~concurrent_metadata_single_read
    ~inline_test_init_interrupt ~mapped_memory_release_interrupt =
  let metadata = lazy (concurrent_metadata_single_read ()) in
  let supported = Utils.device_init_deadline_supported () in
  let on = "a platform without SIGALRM" in
  in_leg ~leg
    "a stuck HIP driver initialization that a direct Impl.hip_to_code call forces dies by the \
     device-init deadline, with the diagnostic naming hip" (fun label ->
      gated ~when_:supported ~on ~aggregation:`Environment label
        (supported && hip_to_code_dies_by_deadline ()));
  in_leg ~leg
    "concurrent cold HIP timing-identity and timing-queue-alignment discovery completes under the \
     device-init deadline with one driver property read" (fun label ->
      gated ~when_:supported ~on ~aggregation:`Environment label
        (supported && fst (Lazy.force metadata)));
  in_leg ~leg
    "HIP on a device needing alignment reads the queue phase and reaches phase zero without global \
     symbol promotion" (fun label ->
      let result = if supported then snd (Lazy.force metadata) else None in
      gated ~when_:(Option.is_some result) ~on:"no HIP phase probe required or deadline unsupported"
        ~aggregation:`Environment label
        (Option.value result ~default:false));
  in_leg ~leg
    "HIP inline-test driver startup absorbs ordinary driver failures and lets Sys.Break escape"
    (fun label -> p label (inline_test_init_interrupt ()));
  in_leg ~leg
    "HIP mapped-memory cleanup runs hipHostFree on failure and lets Sys.Break during release escape"
    (fun label -> p label (mapped_memory_release_interrupt ()))
