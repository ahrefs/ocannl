(* gh-ocannl-3041: both real frames share the same allocation. A third, stale name must fail
   coverage even when every interrupt still escapes. *)
open Base
open Verdict.Claims
module Sweep = Interrupt_sweep

let[@inline never] inner () = Stdlib.Sys.opaque_identity (ref 1)
let[@inline never] outer () = ignore (!(inner ()) : int)
let[@inline never] cleanup () = ignore (Stdlib.Sys.opaque_identity (ref 2) : int ref)
let case = "shared-stack"

let () =
  Sweep.maybe_run_child [ (case, fun () -> Sweep.fresh_case ~uninterrupted:Result.is_ok outer) ]

let () =
  let name = Stdlib.__MODULE__ in
  let live = [ name ^ ".outer"; name ^ ".inner" ] in
  let stale = name ^ ".absent" in
  let functions = Sweep.Exact (stale :: live) in
  let points, _ = Sweep.count ~within:(Sweep.in_function (name ^ ".inner")) outer in
  let ok = Sweep.run ~functions:(Exact live) outer in
  let bad = Sweep.run ~functions outer in
  p "a shared stack credits both functions at one point" (ok.points = points && Sweep.escapes ok);
  p "an absent function fails an otherwise successful sweep"
    (bad.points = ok.points && bad.swallowed = 0
    && List.equal String.equal bad.missing [ stale ]
    && not (Sweep.escapes bad));
  let fresh = Sweep.run_fresh ~case ~functions () in
  p "the parent rejects a missing function reported by the count child"
    (fresh.branch_ok && fresh.points = ok.points && fresh.swallowed = 0
    && List.equal String.equal fresh.missing [ stale ]
    && not (Sweep.fresh_escapes fresh));
  let cleanup_name = name ^ ".cleanup" in
  let cleaned = ref false in
  let fixed =
    Sweep.run ~points:1
      ~functions:(Exact (cleanup_name :: live))
      (fun () ->
        try outer ()
        with Stdlib.Sys.Break ->
          cleanup ();
          cleaned := true;
          raise Stdlib.Sys.Break)
  in
  p "cleanup after a Break earns no coverage in a fixed-length sweep"
    (!cleaned && fixed.swallowed = 0
    && List.equal String.equal fixed.missing [ cleanup_name ]
    && not (Sweep.escapes fixed));
  let malformed =
    [
      "points=1 branch_ok=1";
      "points=1 branch_ok=1 seen=1";
      "points=1 branch_ok=1 seen=1x";
      "points=1 branch_ok=1 seen=11 extra=1";
      "points=1 branch_ok=1 seen=11 seen=11";
      "points=1 branch_ok=1 seen=11\nSWEEP_COUNT points=1 branch_ok=1 seen=11";
    ]
  in
  p_all "the count protocol rejects missing, malformed and extra fields" malformed ~f:(fun line ->
      Option.is_none (Sweep.parse_count live (Unix.WEXITED 0, "SWEEP_COUNT " ^ line, "")))
