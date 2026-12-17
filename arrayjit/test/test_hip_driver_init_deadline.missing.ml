(* Selected where hipjit is unavailable. The test's subject is then absent for an environment
   reason, not a verdict about whichever runtime backend was requested. *)

let unreachable () = failwith "hip_driver_init_deadline: the hipjit-unavailable leg is closed"

let () =
  Hip_driver_init_deadline_claims.run
    ~leg:(Verdict.leg ~aggregation:`Environment ~when_:false ~on:"hipjit unavailable" ())
    ~hip_to_code_dies_by_deadline:unreachable ~concurrent_metadata_single_read:unreachable
    ~inline_test_init_interrupt:unreachable ~mapped_memory_release_interrupt:unreachable
