(* Selected where hipjit is unavailable. The test's subject is then absent for an environment
   reason, not a verdict about whichever runtime backend was requested. *)

let () =
  Hip_rocwmma_include_dir_claims.run
    ~leg:(Verdict.leg ~aggregation:`Environment ~when_:false ~on:"hipjit unavailable" ())
    ~resolve:(fun
        ~realpath:_
        ~hip_sdk_include_dir:_
        ~latched_rocm_path:_
        ~latched_hip_path:_
        ~extra_options:_
        ~rocwmma_path:_
        ~localappdata:_
        ~rocm_path:_
        ~hip_path:_
        ~file_exists:_
        ()
      -> failwith "hip_rocwmma_include_dir: the hipjit-unavailable leg is closed")
