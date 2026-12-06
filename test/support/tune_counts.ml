(* Count claims over a physical search's report, gated on what moves the counts (gh-ocannl-1632).

   A search drops a candidate's digest from its dedup set when that digest's window is refused (for
   any cause), cut as hopeless (gh-ocannl-1527) or stopped by the budget, so an equivalent later
   seed is timed afresh instead of deduplicated (gh-ocannl-1484: on a loaded host a refused
   whole-routine window let its per-segment twin be timed). A claim pinning how many candidates a
   search timed or deduplicated is therefore exact only on a report where nothing moved, and which
   departures move it depends on what the count counts:

   - [`Reached]: a count of windows REACHED, refused ones included -- the family counters
   ([fiss_sketch_timed], [split_reduce_timed], [mma_timed]) -- or of dedups. Refusals and hopeless
   cuts do not move it; a re-timed departed digest ([timings_retimed]) adds a window, and a budget
   cut ends the seeding early. - [`Admitted]: a count of ADMITTED windows ([candidates_timed], what
   ranks). Every departure moves it: a refused, hopeless or budget-stopped window is not admitted,
   and a re-timed digest may be.

   The gate reads only those departure fields, never the count under test, so a regression that
   changes the count on a quiet host still fails the claim. Where the gate is closed the claim is an
   [`Environment] skip ({!Verdict.gated}): announced on stderr with the departures, recorded for the
   sweep, and never evaluated, so a closed gate cannot pass a claim silently. The skip names the
   host's measurement, not a backend: the search ran, its counts just do not say what the claim
   asks. *)

open Base

type count = [ `Reached | `Admitted ]

(* The departures a report records that can move a [count] claim, rendered for stderr; empty when
   none did. *)
let departures (count : count) (r : Autotune.report) =
  List.filter_opt
    [
      (match count with
      | `Admitted when r.timings_contended > 0 ->
          Some
            (Printf.sprintf "refused=%d (unbatched=%d unreadable=%d)" r.timings_contended
               r.timings_unbatched r.timings_unreadable)
      | `Admitted | `Reached -> None);
      (match count with
      | `Admitted when r.timings_hopeless > 0 ->
          Some (Printf.sprintf "hopeless=%d" r.timings_hopeless)
      | `Admitted | `Reached -> None);
      (if r.timings_retimed > 0 then Some (Printf.sprintf "retimed=%d" r.timings_retimed) else None);
      (if r.budget_cut then Some "budget_cut" else None);
    ]

(* What a skip is announced on: the condition, since the backend did run the search. *)
let skipped_on = "a search whose timing windows left its dedup set"

(** [claim ~count ~tag reports label ok] is [Verdict.p label ok] when none of [reports] records a
    departure that moves a [count] claim, and an [`Environment] skip of [label] otherwise, with each
    report's departures on stderr under [tag] (not part of the golden). A claim comparing two
    searches passes both reports. *)
let claim ~(count : count) ~tag reports label ok =
  let moved = List.map reports ~f:(departures count) |> List.filter ~f:(Fn.non List.is_empty) in
  List.iter moved ~f:(fun ds ->
      Stdio.eprintf "%s: the count claim is skipped, its search's windows departed: %s\n%!" tag
        (String.concat ~sep:" " ds));
  Verdict.gated ~aggregation:`Environment ~when_:(List.is_empty moved) ~on:skipped_on label ok

(* --- The untimed-search hatch (gh-ocannl-2586) ---

   A physical search whose every timing window was refused completes [Searched_untimed]
   (gh-ocannl-2310): it ran, compiled its candidates and returns the baseline, but ranked nothing.
   On a loaded host (minix/multidev_cc's worker domains, a sweep's neighbours) that is the
   instrument's report about THIS run, not the scenario's outcome, so a claim that the search ran --
   the outcome is [Searched], it timed a candidate -- takes it as a hatch, recorded as a bypass
   (gh-ocannl-996), never as a gate: load is no capability of the box. Contention alone opens it: an
   unbatched or unreadable window is the clock's or the calibration's departure, not the host's
   load, and an untimed search with no contention refusal (every candidate declined) still fails.
   The claims the scenario makes beside it -- replay, values, refusals the test injected -- stay
   plain. *)

(** The hatch's name, as [p_unless] records it. *)
let untimed_hatch = "the search timed nothing, its windows refused for host contention"

(** Whether [r] is a search left untimed by host contention: [Searched_untimed] with no admitted
    window and at least one window refused for contention ({!Autotune.contention_refusals}). *)
let untimed_by_contention (r : Autotune.report) =
  (match r.outcome with
    | Searched_untimed -> true
    | Searched | Searched_budget_fallback | Searched_replay_fallback | Search_died _ | Cache_replay
    | Abandonment_replay _ | Search_disabled | Pre_search_failure _ | Abandoned _
    | Lineage_refused _ ->
        false)
  && r.candidates_timed = 0
  && Autotune.contention_refusals r > 0

(** The [~unless] argument of a claim that [r]'s search ran and timed: the one hatch
    {!untimed_hatch}, taken where {!untimed_by_contention}. A claim with no report to read (the call
    raised) declares the hatch untaken. *)
let unless_untimed (r : Autotune.report option) =
  [ (untimed_hatch, Option.exists r ~f:untimed_by_contention) ]

(** [searched label r] claims that [r]'s outcome is [Searched], bypassed where host contention left
    the search untimed ({!unless_untimed}). *)
let searched label (r : Autotune.report) =
  Verdict.p_unless ~unless:(unless_untimed (Some r)) label
    (match r.outcome with Searched -> true | _ -> false)
