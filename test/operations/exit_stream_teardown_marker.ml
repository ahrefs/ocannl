(* What [exit_stream_teardown_child]'s stand-in prints when its teardown runs, and what
   [exit_stream_teardown] looks for: spelled once, in the module both executables link. *)
let teardown = "STAND-IN-TEARDOWN-RAN"

(* The backends whose exit teardown destroys their device streams (gh-ocannl-1036 hip,
   gh-ocannl-1048 cuda): where the child queues busy work, and where the driver evaluates the stream
   claims. *)
let stream_teardown_backends = [ "hip"; "cuda" ]
