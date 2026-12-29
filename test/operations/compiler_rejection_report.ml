(* The report of a kernel the backend's compiler rejected, in each backend's form
   (ahrefs/ocannl#2666, row H1).

   One builder, [Ir.C_syntax.compiler_rejection], serves cc, CUDA, HIP and Metal. The expected texts
   are spelled out here, independently of it: they reach users and the blocker census, and a
   device-free host can check all four. [compile_failure_declines] holds the running backend to
   raising its own. *)

open Base
open Verdict.Claims
module Outcome = Ir.Schedule_outcome

let output = "k:3:5: error: use of undeclared identifier 'x'\n1 error generated."

let forms =
  [
    ( "cc",
      Ir.C_syntax.compiler_rejection ~backend:"cc" ~status:"exit code 1"
        ~artifact:"the generated .c file at k.c" ~invocation:"Compilation command: cc k.c -o k.so"
        ~compiler:"Compiler" output,
      "OCANNL cc backend: generated code failed to compile (exit code 1).\n\
       This is a bug in OCANNL. Please file an issue with the generated .c file at k.c\n\
       Compilation command: cc k.c -o k.so\n\
       Compiler output:\n" );
    ( "metal",
      Ir.C_syntax.compiler_rejection ~backend:"metal" ~kernel:"k"
        ~artifact:"the generated .metal file at k.metal"
        ~invocation:"metal options: fast_math_enabled=false" ~compiler:"Compiler" output,
      "OCANNL metal backend: generated code for k failed to compile.\n\
       This is a bug in OCANNL. Please file an issue with the generated .metal file at k.metal\n\
       metal options: fast_math_enabled=false\n\
       Compiler output:\n" );
    ( "cuda",
      Ir.C_syntax.compiler_rejection ~backend:"cuda" ~status:"NVRTC_ERROR_COMPILATION"
        ~artifact:"the generated .cu file." ~compiler:"nvrtc" output,
      "OCANNL cuda backend: generated code failed to compile (NVRTC_ERROR_COMPILATION).\n\
       This is a bug in OCANNL. Please file an issue with the generated .cu file.\n\
       nvrtc output:\n" );
    ( "hip",
      Ir.C_syntax.compiler_rejection ~backend:"hip" ~status:"HIPRTC_ERROR_COMPILATION"
        ~artifact:"the generated .hip file" ~compiler:"hiprtc" output,
      "OCANNL hip backend: generated code failed to compile (HIPRTC_ERROR_COMPILATION).\n\
       This is a bug in OCANNL. Please file an issue with the generated .hip file\n\
       hiprtc output:\n" );
  ]

let () =
  p_all ~min:4 "each backend's rejection is a compiler bug at the compiler stage, under its name"
    forms ~f:(fun (backend, cause, _) ->
      Outcome.equal_rejection_key (Outcome.key_of_cause cause)
        (Outcome.Backend_rejected_key (backend, "compiler", Outcome.Compiler_bug)));
  p_all ~min:4 "each backend's report ends in its compiler's output, after its own opening lines"
    forms ~f:(fun (_, cause, opening) ->
      String.equal (Outcome.detail_of_cause cause) (opening ^ output));
  p "the cc backend raises the cc form"
    (List.exists forms ~f:(fun (_, cause, _) ->
         Outcome.equal_cause cause
           (Context.Cc_backend.compile_rejection ~exit_code:1
              ~source_note:"the generated .c file at k.c" ~command:"cc k.c -o k.so"
              ~compiler_output:output)))
