(* ahrefs/ocannl#2638: the source artifact of a real cc batch whose kernel names share no prefix.
   The frontend names a batch's kernels after its routine, so only a direct [compile_batch] gets
   here. [arrayjit/test/test_backend_compile_driver] has the name itself, which is every
   backend's. *)
open Base
open Verdict.Claims
module Generated = Test_utils.Generated

let kernel name =
  Ll_builders.sealed (Ll_test.optimize ~name (Ir.Low_level.Comment (name ^ " text")))

let () =
  Generated.init ~backend_name:"cc";
  Utils.settings.output_debug_files_in_build_directory <- true;
  let names = [| "alpha"; "beta" |] in
  ignore
    (Context.Cc_backend.compile_batch ~names Ir.Indexing.Empty (Array.map names ~f:kernel)
      : Context.Cc_backend.procedure array);
  let source = Generated.read "batch" in
  p_all "the batch's source artifact is named batch and holds every kernel" (Array.to_list names)
    ~f:(fun name -> String.is_substring source ~substring:("void " ^ name ^ "("));
  p "and none has an empty name" (not (Stdlib.Sys.file_exists (Generated.path "")))
