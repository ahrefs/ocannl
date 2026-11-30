(* gh-ocannl-1446 / gh-ocannl-2561: HIP device-init deadline claims, spelled once for both
   alternatives of the hipjit [select] (gh-ocannl-1703). [test_hip_driver_init_deadline.real.ml]
   runs them in a leg open on the hip backend; [test_hip_driver_init_deadline.missing.ml] runs them
   in a leg closed for an environment reason. Only an open leg on a SIGALRM-capable platform calls
   the evidence functions. *)

open Verdict.Claims

let run ~leg ~hip_to_code_dies_by_deadline ~concurrent_metadata_single_read =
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
        (supported && concurrent_metadata_single_read ()))
