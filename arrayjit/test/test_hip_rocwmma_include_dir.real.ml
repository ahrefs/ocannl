(* gh-ocannl-2866: pure claims on [Hip_backend.resolve_rocwmma_include_dir]. Reads no environment
   and opens no device, so the leg is open wherever hipjit is installed, whichever runtime backend
   the run selects. *)

let () =
  Hip_rocwmma_include_dir_claims.run ~leg:(Verdict.leg ~when_:true ~on:"hipjit installed" ())
    ~resolve:(fun
        ~realpath
        ~hip_sdk_include_dir
        ~latched_rocm_path
        ~latched_hip_path
        ~extra_options
        ~rocwmma_path
        ~localappdata
        ~rocm_path
        ~hip_path
        ~file_exists
        ()
      ->
      Hip_backend.resolve_rocwmma_include_dir ~realpath ?hip_sdk_include_dir ?latched_rocm_path
        ?latched_hip_path ~extra_options ~rocwmma_path ~localappdata ~rocm_path ~hip_path
        ~file_exists ())
