(* gh-ocannl-3041: both real frames share the same allocation. A third, stale name must fail
   coverage even when every interrupt still escapes.

   gh-ocannl-3297: a finaliser that drops every exception, run by a collection inside the swept
   call, is not the call's; the same drop made by the call itself is. *)
open Base
open Verdict.Claims
module Sweep = Interrupt_sweep

let[@inline never] inner () = Stdlib.Sys.opaque_identity (ref 1)
let[@inline never] outer () = ignore (!(inner ()) : int)
let[@inline never] cleanup () = ignore (Stdlib.Sys.opaque_identity (ref 2) : int ref)
let[@inline never] drop () = try ignore (!(inner ()) : int) with _ -> ()

(* Runs [f] as the finaliser of a value that is dead at once. *)
let[@inline never] collect_with f =
  let[@inline never] plant () =
    Stdlib.Gc.finalise (fun _ -> f ()) (Stdlib.Sys.opaque_identity (ref 0))
  in
  plant ();
  Gc_witness.settle ()

let finalised = ref 0

let[@inline never] collecting () =
  outer ();
  collect_with (fun () ->
      drop ();
      Int.incr finalised);
  outer ()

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
  let dropped = Sweep.run ~functions:(Exact [ name ^ ".drop" ]) drop in
  p "an interrupt the swept call itself drops is swallowed"
    (dropped.points > 0 && dropped.swallowed = dropped.points && not (Sweep.escapes dropped));
  let collected = Sweep.run ~functions:(Exact [ name ^ ".collecting" ]) collecting in
  Sweep.report "collecting" collected;
  p "an interrupt is not delivered inside a finaliser that runs during the swept call"
    (!finalised > 0 && Sweep.escapes collected);
  (* [~within] names no required function, so only the sweep's emptiness can refuse it. *)
  let only_finaliser = Sweep.run ~within:(Sweep.in_function (name ^ ".drop")) collecting in
  p "a sweep that selects only a finaliser's allocations is refused"
    (only_finaliser.points = 0 && not (Sweep.escapes only_finaliser));
  let inside = ref None in
  collect_with (fun () -> inside := Some (Sweep.run ~functions:(Exact live) outer));
  p "a sweep started inside a finaliser still sweeps its call"
    (match !inside with Some r -> r.points = points && Sweep.escapes r | None -> false);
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
