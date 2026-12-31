open Base
open Sketch_families
open Autotune_types
open Autotune_timing

open struct
  module LL = Ir.Low_level
  module Outcome = Ir.Schedule_outcome
  module SC = Ir.Schedule_cache
end

let finals_outcome_name = function
  | Finals_not_run -> "not run"
  | Finals_kept -> "kept"
  | Finals_swapped -> "swapped"
  | Finals_inconclusive -> "inconclusive"

(* Structural, like [saved_is_tensorized] in [tune]: what the schedule asked, not what its label
   promises. See the interface. *)
let schedule_asks_grid (saved : SC.saved_schedule) =
  List.exists saved ~f:(function
    | SC.Split { outer = LL.Grid; _ }
    | SC.Split { inner = LL.Grid; _ }
    | SC.Retype { ty = LL.Grid; _ } ->
        true
    | _ -> false)

let grid_rendered_serially (g : Ir.C_syntax.grid_summary) = g.pool && g.serial > 0

let grid_timing_note (grid : Ir.C_syntax.grid_summary) =
  if log_enabled () && grid.pool && not (List.is_empty grid.loops) then
    let note = if grid_rendered_serially grid then "NOTE grid-serial, " else "" in
    " " ^ note ^ Ir.C_syntax.grid_summary_string grid
  else ""

(* The refused windows the report puts down to host contention alone: what [timings_contended]
   counts minus its two named subsets (gh-ocannl-1517). See the interface. *)
let contention_refusals r = r.timings_contended - r.timings_unbatched - r.timings_unreadable

(* gh-ocannl-1635: whether the beam finals crowned [r]'s winner over a contender that read
   [search_ms] in the search -- the one way [best_ms] can exceed the search reading of an entry the
   beam ranked. See the interface. *)
let finals_outranked r ~search_ms =
  match r.finals_outcome with
  | Finals_swapped -> (
      match List.filter_map r.finals ~f:(fun c -> c.contender_finals_ms) with
      | [] -> false
      | readings ->
          let crown_ms = Option.value_exn (List.min_elt readings ~compare:Float.compare) in
          let holds_crown c = Option.exists c.contender_finals_ms ~f:(Float.equal crown_ms) in
          (* gh-ocannl-1741: the fastest finals reading is the reported winner's -- the crown's
             search reading is [best_ms] -- or the report explains nothing. *)
          List.exists r.finals ~f:(fun c ->
              holds_crown c && Float.equal c.contender_search_ms r.best_ms)
          && (List.exists r.finals ~f:(fun c ->
                  Float.equal c.contender_search_ms search_ms
                  && Option.exists c.contender_finals_ms ~f:(fun f -> Float.(f >= crown_ms)))
             (* An extra winner can also trail an evicted entry in the search. Every ranked
                contender had to read at least as fast as that entry and lose strictly in the
                finals, since the last contender loses ties. *)
             || r.finals_playoff_extra
                && Float.(search_ms < r.best_ms)
                &&
                match List.rev r.finals with
                | extra :: (_ :: _ as ranked) ->
                    holds_crown extra
                    && Float.equal extra.contender_search_ms r.best_ms
                    && List.for_all ranked ~f:(fun c ->
                        Float.(c.contender_search_ms <= search_ms)
                        && Option.exists c.contender_finals_ms ~f:(fun f -> Float.(f > crown_ms)))
                | _ -> false))
  | Finals_not_run | Finals_kept | Finals_inconclusive -> false

(** The report of a [tune] call that never searched (config [autotune_search=false], gh-ocannl-559):
    every counter zero and every time [infinity], like a search whose candidates all failed. The
    caller gets the untuned default compile; [outcome] says why. Also the base that the [census]
    below and the pre-search failure reports build on — the census keeps [Search_disabled] (it
    describes exactly that call), a pre-search failure replaces it.

    A function of the objective rather than a constant (gh-ocannl-755 follow-up): [timing] describes
    what every millisecond of a report was measured under, and a report that never resolved one is
    not a state [tune] can be in — a call resolves its objective before it can emit anything. Made a
    constant, this would have to carry [None] and make the field an option for the sake of a
    template, so every consumer of a real report would handle an absence no report has. *)
let no_search_report ~timing =
  {
    outcome = Search_disabled;
    candidates_timed = 0;
    timings_contended = 0;
    timings_retried = 0;
    timings_unbatched = 0;
    timings_unreadable = 0;
    timings_dispersed = 0;
    timings_hopeless = 0;
    timings_retimed = 0;
    timing_decisions = [];
    candidates_contended = 0;
    default_refused = false;
    candidates_failed = 0;
    baseline_declined = false;
    baseline_refusal = None;
    declines = [];
    privatize_drops = [];
    cache_replay_refusal = None;
    rounds_run = 0;
    round_moves = [];
    finals = [];
    finals_playoff_extra = false;
    finals_timed = 0;
    finals_admitted = 0;
    finals_outcome = Finals_not_run;
    budget_cut = false;
    budget_s = None;
    call_budget_s = None;
    call_share_s = None;
    compiles = 0;
    replay_compiles = 0;
    beam_width = 0;
    sketch_candidates = 0;
    epilogue_sketch_candidates = 0;
    fiss_sketch_candidates = 0;
    fiss_sketch_timed = 0;
    fiss_sketch_composite = `Ineligible;
    fiss_sketch_playoff_timed = 0;
    fiss_sketch_playoff_swaps = 0;
    fiss_sketch_playoff_finals = 0;
    fiss_sketch_playoff_finals_timed = 0;
    fiss_sketch_playoff_finals_admitted = 0;
    fiss_sketch_staffed_timed = 0;
    fiss_sketch_backdrop_fallbacks = 0;
    staffed_finals = 0;
    staffed_finals_timed = 0;
    staffed_finals_admitted = 0;
    seeded_single_candidates = 0;
    seeded_single_timed = 0;
    seeded_single_joins = 0;
    seeded_split_candidates = 0;
    seeded_split_timed = 0;
    seeded_split_joins = 0;
    seeded_hopeless = 0;
    split_reduce_candidates = 0;
    split_reduce_timed = 0;
    split_reduce_composite_eligible = false;
    split_reduce_composite_timed = false;
    mma_candidates = 0;
    fiss_mma_candidates = 0;
    mma_timed = 0;
    model_scored = 0;
    model_pruned = 0;
    bound_pruned = 0;
    fissioned = false;
    baseline_ms = Float.infinity;
    default_ms = None;
    seeded_ms = None;
    best_ms = Float.infinity;
    timing;
    (* Nothing was timed, so there is no winner to name — and since gh-ocannl-677 the state is in
       [outcome] rather than smuggled through this string. Keeps [best_label]'s contract exact:
       empty exactly when [best_ms] is [infinity]. *)
    best_label = "";
    best_tensorized = false;
    best_tensorization = None;
    best_mma_statements = 0;
    best_mma_scalar_fallbacks = 0;
    mma_best_ms = Float.infinity;
    best_spread = None;
    best_grid = None;
    grid_serial_timed = [];
    best_schedule = [];
    (* No base lowering reached yet: [tune] fills this in once its base compile has captured one,
       and every report from then on carries it. *)
    source_digest = "";
    timing_identity = None;
    best_steps = [];
    compile_cost = Ir.Compile_cost.empty;
  }

(* The crown taken off a report whose routine is not what its search measured -- the untuned default
   shipped unmeasured in its place -- with the search's census kept (gh-ocannl-2365,
   gh-ocannl-2416). *)
let clear_crown (r : report) outcome =
  {
    r with
    outcome;
    best_ms = Float.infinity;
    best_spread = None;
    best_label = "";
    best_tensorized = false;
    best_tensorization = None;
    best_mma_statements = 0;
    best_mma_scalar_fallbacks = 0;
    best_grid = None;
    best_schedule = [];
    fissioned = false;
    best_steps = [];
  }

(* Where a search is: its seed pass, the seeded and staffed sweeps, the recombination composites,
   the composite playoff (gh-ocannl-1166), one beam round, or the beam finals. Named on the
   [autotune_progress] stream (gh-ocannl-1061) and in each timing call's trace (gh-ocannl-1199). *)
type search_phase = Seeds | Seeded | Staffed | Recombine | Playoff | Round of int | Finals

let search_phase_name = function
  | Seeds -> "seeds"
  | Seeded -> "seeded"
  | Staffed -> "staffed"
  | Recombine -> "recombine"
  | Playoff -> "playoff"
  | Round n -> Printf.sprintf "round%d" n
  | Finals -> "finals"

(** The stable one-word name of an outcome state, for logs, JSON records and test goldens. *)
let outcome_name = function
  | Searched -> "searched"
  | Searched_untimed -> "searched-untimed"
  | Searched_budget_fallback -> "searched-budget-fallback"
  | Searched_replay_fallback -> "searched-replay-fallback"
  | Search_died _ -> "search-died"
  | Cache_replay -> "cache-replay"
  | Search_disabled -> "search-disabled"
  | Pre_search_failure _ -> "pre-search-failure"
  | Abandoned _ -> "abandoned"
  | Abandonment_replay _ -> "abandonment-replay"
  | Lineage_refused _ -> "lineage-refused"

(** The fatal failure that ended the call, from whichever of the two failing states it was. A
    projection over the outcome, not a re-derivation of it: "did this call fail" is a question that
    spans two states, and every caller that ranks or attributes arms asks exactly that. *)
let terminal_failure (r : report) =
  match r.outcome with
  | Search_died tf | Pre_search_failure tf -> Some tf
  | Searched | Searched_untimed | Searched_budget_fallback | Searched_replay_fallback | Cache_replay
  | Abandonment_replay _ | Search_disabled | Abandoned _ | Lineage_refused _ ->
      None

(* gh-ocannl-1718: what a call crowned and how the beam finals decided it, as one line of fields.
   One renderer, so the [autotune_log=crown] line, a test's stderr line and a bench's line spell the
   same report the same way. *)
let finals_fields (r : report) =
  Printf.sprintf "finals=%s finals_contenders=%d"
    (String.substr_replace_all ~pattern:" " ~with_:"_" (finals_outcome_name r.finals_outcome))
    (List.length r.finals)

let crown_fields (r : report) =
  Printf.sprintf "outcome=%s crowned=%S best_ms=%.4f %s" (outcome_name r.outcome) r.best_label
    r.best_ms (finals_fields r)

open struct
  let log_crown ~routine (r : report) =
    if crown_enabled () then
      Stdio.eprintf "autotune-crown: routine=%S %s\n%!" routine (crown_fields r)

  let format_progress_costs ~attempts ~compile_s ~timing_s =
    Printf.sprintf "attempts=%d compile_s=%.1f timing_s=%.1f" attempts compile_s timing_s

  let format_compiled_progress (r : compile_record) =
    let cost = r.compile_cost in
    let device = Option.value_map cost.device_s ~default:"none" ~f:(Printf.sprintf "%.3f") in
    Printf.sprintf
      "stage=%s attempt=%S verdict=%s took_s=%.3f lower_s=%.3f floor_s=%.6f transform_s=%.3f \
       codegen_s=%.3f device_s=%s link_s=%.3f kernels=%d kernels_compiled=%d kernels_reused=%d"
      r.compile_stage r.compile_attempt r.compile_verdict r.compile_wall_s cost.lower_s cost.floor_s
      cost.transform_s (Ir.Compile_cost.codegen_s cost) device cost.link_s cost.kernels
      cost.kernels_compiled cost.kernels_reused

  let format_compiled_log (r : compile_record) =
    let cost = r.compile_cost in
    let device = Option.value_map cost.device_s ~default:"none" ~f:(Printf.sprintf "%.3f") in
    Printf.sprintf
      "%s: compile %s in %.3f s (lower %.3f, floor %.6f, transform %.3f, codegen %.3f, device %s, \
       link %.3f; %d of %d kernels compiled, %d reused)"
      r.compile_attempt r.compile_verdict r.compile_wall_s cost.lower_s cost.floor_s
      cost.transform_s (Ir.Compile_cost.codegen_s cost) device cost.link_s cost.kernels_compiled
      cost.kernels cost.kernels_reused

  let format_search_done_progress ~costs (r : report) =
    Printf.sprintf
      "outcome=%s timed=%d contended=%d timings_retried=%d unbatched=%d unreadable=%d dispersed=%d \
       hopeless=%d retimed=%d failed=%d rounds=%d budget_cut=%b baseline_refused=%b \
       privatize_dropped=%d %s best_ms=%s best=%S"
      (outcome_name r.outcome) r.candidates_timed r.timings_contended r.timings_retried
      r.timings_unbatched r.timings_unreadable r.timings_dispersed r.timings_hopeless
      r.timings_retimed r.candidates_failed r.rounds_run r.budget_cut
      (Option.is_some r.baseline_refusal)
      (List.sum (module Int) r.privatize_drops ~f:(fun d -> d.count))
      costs (progress_ms r.best_ms) r.best_label
end

let format_link_floor_log ~probe (f : Ir.Backend_intf.link_floor) =
  Printf.sprintf
    "%s: %s: %d working + %d constant bytes in %d pool(s); left out: %d bytes some schedule keeps \
     off the device, %d a packed tile can replace, %d the liveness planner may overlap. It \
     promises nothing about any candidate"
    probe
    (if f.lf_pools = 0 then "empty floor, nothing to ask" else "the floor fits")
    f.lf_working_bytes f.lf_constant_bytes f.lf_pools f.lf_off_device_bytes f.lf_replaceable_bytes
    f.lf_overlap_bytes

(* gh-ocannl-1110: the flip chain's early abandonment. *)
exception Search_abandoned of abandonment

(* Keep the name recorded by timing-trace before this exception moved out of Autotune. *)
let () =
  Stdlib.Printexc.register_printer (function
    | Search_abandoned _ -> Some "Autotune_core__Autotune.Search_abandoned(_)"
    | _ -> None)

let best_after steps k =
  List.fold steps ~init:Float.infinity ~f:(fun acc (n, ms) ->
      if n <= k then Float.min acc ms else acc)

let abandon_verdict rule ~k ~steps =
  let incumbent_ms = best_after rule.incumbent_steps k in
  let best_ms = best_after steps k in
  (* Strict, so a flip trailing by exactly the ratio keeps searching; and nothing to compare against
     when the incumbent timed nothing (a cache replay of an entry older than the field). *)
  if Float.is_finite incumbent_ms && Float.(best_ms > rule.trailing_ratio *. incumbent_ms) then
    Some
      {
        ab_timed = k;
        ab_best_ms = best_ms;
        ab_incumbent_ms = incumbent_ms;
        ab_ratio = rule.trailing_ratio;
      }
  else None

(* Best-effort reporting must stay best-effort for ordinary callback errors and NOT for these: an
   interrupt or a runtime-fatal condition raised inside a [report] callback is about the process,
   and swallowing it (on a path that is already failing) would, for a caller that CONTAINS the
   failure per arm, let a long search carry on through a Ctrl-C (gh-ocannl-550). Same set
   {!Ir.Schedule_outcome.classify_raw} refuses to classify. *)
let process_fatal_exn = Outcome.is_process_fatal

type decline_acc = { mutable da_count : int; mutable da_details : string list }

(* Where the candidate died, for the per-candidate log line. Compile-side phases are already
   apparent from the message; the launch/sync split is not, and it is the difference between "this
   schedule could never run" and "it ran and the device complained". *)
let phase_label (phase : Outcome.phase) = Sexp.to_string (Outcome.sexp_of_phase phase)

let record_decline ?(warn = true) declines (classified : Outcome.classified_cause) =
  let key = Outcome.key_of_cause classified.cause in
  let detail = Outcome.detail_of_cause classified.cause in
  let first_for_key = not (Hashtbl.mem declines key) in
  Hashtbl.update declines key ~f:(function
    | None -> { da_count = 1; da_details = [ detail ] }
    | Some acc ->
        acc.da_count <- acc.da_count + 1;
        if
          List.length acc.da_details < 3 && not (List.mem acc.da_details detail ~equal:String.equal)
        then acc.da_details <- acc.da_details @ [ detail ];
        acc);
  if warn && first_for_key then
    match classified.cause with
    (* Unclassified by construction, and contained under strict classification too (gh-ocannl-564),
       so the warning below — about a compile-side failure only permissiveness absorbed — would be
       saying something false about it. *)
    | Outcome.Unclassified { phase = Outcome.Preflight; _ } -> ()
    | Outcome.Unclassified _ ->
        Stdio.eprintf
          "autotune: WARNING: permissive failure classification contained an unclassified compiler \
           failure (%s); strict_failure_classification=true would stop the search\n\
           %!"
          detail
    | _ -> ()

let decline_summaries declines =
  Hashtbl.to_alist declines
  |> List.sort ~compare:(fun (a, _) (b, _) -> Outcome.compare_rejection_key a b)
  |> List.map ~f:(fun (key, acc) -> { key; count = acc.da_count; sample_details = acc.da_details })

let failed_count declines =
  Hashtbl.fold declines ~init:0 ~f:(fun ~key:_ ~data:acc count -> count + acc.da_count)

(* A candidate round-improvement below this fraction of the incumbent ends the search (exported:
   claims about the crown's band read it, gh-ocannl-1716). *)
let min_progress = 0.01

(* Which units of each beam entry a round expands (gh-ocannl-1229; config
   [autotune_round_expansion]). The beam is there to give a round more than one starting point. On a
   fissioned routine a starting point is new only on the units where it differs from the head: on a
   unit both hold alike, the entry's move is the head's same move over a backdrop already measured
   slower, because the routine's time is the sum of its segments' and the entry trails the head.
   After the composite playoff (gh-ocannl-1166) every runner-up is the head with one to four of
   122-150 segments swapped, so expanding each one in full re-timed the head's menu once per entry:
   #1137's probe paid 635 candidates for a 157-move menu. [Expand_differing] (the default) expands
   the head in full and every other entry only on the units where it differs from the head; an entry
   that segments differently, or a whole-routine one, has no shared units and is expanded in full.
   [Expand_full] is the previous rule; [Expand_head], expanding the head alone, is the single-entry
   control. *)
type round_expansion = Expand_differing | Expand_full | Expand_head

let round_expansion_name = function
  | Expand_differing -> "differing"
  | Expand_full -> "full"
  | Expand_head -> "head"

(* The beam finals (gh-ocannl-1635). Every candidate is timed in a window of its own, and the beam
   ranks entries by those readings, so the head is the entry whose window read fastest -- and a
   window's reading carries the window's own offset: drift, or contention that only ever slows a
   window down, which the 2x-majority rule admits when it is uniform. The crown was therefore often
   the luckiest window rather than the fastest schedule, the winner's curse [Bench_select] fixed for
   [projection_shape_bench] (gh-ocannl-1531). Re-timing the head alone does not repair that: it
   sharpens the number of the wrong pick. The finals re-time the near-tie contenders TOGETHER, in
   adjacent windows, and crown by those readings alone.

   [finals_contenders]: the entries [pool] offers (the search passes the final beam, the beams
   accepted rounds displaced and the round a rejected round discarded, deduplicated), by first
   reading, ties in [pool] order, keeping those with a finite reading within [margin] of the
   fastest, at most [width]; none when fewer than two qualify, or [margin <= 0] (the off setting).
   [finals_order]: the windows' order, the contenders and then the same in reverse, so each
   contender is timed twice and a drift across the finals reaches every contender alike.
   [finals_crown]: a contender's finals reading is the least of its admitted ones, and the crown the
   contender with the least, ties to the earlier; [None] when some contender has no admitted
   reading, since a contender with none cannot be compared in the shared round (the crown then stays
   the first readings' head). *)
let finals_contenders ~margin ~width pool =
  let ranked =
    List.filter pool ~f:(fun (_, ms) -> Float.is_finite ms)
    |> List.stable_sort ~compare:(fun (_, a) (_, b) -> Float.compare a b)
  in
  match ranked with
  | [] -> []
  | (_, best_ms) :: _ ->
      let within =
        List.filter ranked ~f:(fun (_, ms) -> Float.(ms <= best_ms *. (1. +. margin)))
        |> Fn.flip List.take width
      in
      if Float.(margin <= 0.) || List.length within < 2 then [] else within

let finals_order contenders = contenders @ List.rev contenders

let finals_crown readings =
  if List.exists readings ~f:(fun (_, rs) -> List.is_empty rs) then None
  else
    List.fold readings ~init:None ~f:(fun acc (c, rs) ->
        let ms = Option.value_exn (List.min_elt rs ~compare:Float.compare) in
        match acc with Some (_, best) when Float.(best <= ms) -> acc | _ -> Some (c, ms))

(* The composite playoff (gh-ocannl-1166). A per-segment single is timed as the WHOLE routine with
   every other segment on its untuned preset, so its time carries that backdrop: on gpt2_mini/CUDA
   tf32 the q/k/v singles measure about 23.2 ms where the composite they staff runs at 2.4 ms, and
   two replicate searches put the same single 0.02-0.03 ms apart, which is as large as the whole gap
   between the site's top four geometries. The per-key crown among them was a lottery (one replicate
   crowned [mma 32x32x0 bgrid], the other [mma 16x32x0 bgrid-in]). The playoff re-ranks those
   near-ties where the backdrop is small: inside the composite. A single within the playoff margin
   of its key's best single is close enough that the backdrop's noise could have inverted the order:
   config [autotune_composite_playoff_margin], a fraction of that best, default 0.005; a box whose
   backdrop is noisier inverts wider gaps, which only a wider margin reaches. At most
   [playoff_width] of them per key go to the playoff, nearest first: config
   [autotune_composite_playoff_width], default 2, and 0 turns the playoff off (gh-ocannl-1259). Both
   defaults are their keys' [Utils.config_key_defaults] rows (gh-ocannl-1332). Changing either
   default changes the default search menu, so bump [Schedule_cache.entry_version]; a stated margin
   or width is [Search_shaping], like the beam width, so a crown found under one setting replays
   under another. *)

(* gh-ocannl-1138, config [autotune_staffed_singles]: whether the per-segment singles are timed
   against the running composite (see [tune]'s staffed sweep) rather than against every other
   segment's preset. The default is the key's [Utils.config_key_defaults] row; changing it bumps
   [Schedule_cache.entry_version]: the search then times candidates the other one never did. *)
let staffed_singles_setting () = Utils.registered_flag ~arg_name:"autotune_staffed_singles"

(* gh-ocannl-1409: the wall-clock budget of one search, in seconds, or [None] for none. Read per
   call, like the other search settings, so a test can state it for one search. Only a positive
   number sets it ([Utils.Positive_float_or_unset], which is how the trajectory identity spells it):
   empty, zero and negative mean no budget, and text that is no number is refused
   (gh-ocannl-1332). *)
let budget_setting () = Utils.registered_positive_float_or_unset ~arg_name:"autotune_budget_seconds"

(* gh-ocannl-1409: whether a search its budget cut must ship the untuned default rather than its
   crown. A cut search crowns nothing slower than the untuned default because it measured that
   default: the floors (the seeded plan, the default seed) are exempt from the budget. Where neither
   was measured -- no candidate reproduces the default (automatic scheduling with
   [schedule_fission=false] and no seeded plan, where [default_seed_label] is [None]), or the
   floor's windows were refused, the dispatched serial baseline's included when it is the default
   (automatic scheduling off) -- the cut crown has no such reference, and the serial baseline can be
   all it timed. Such a search ships the untuned default and stores nothing. It reports
   [Searched_budget_fallback] if it admitted a timing. The rule exempts the undispatched serial
   default (a GPU with automatic scheduling off, gh-ocannl-532), which no timed candidate can be
   slower than. A policy seam like {!search_measurements_cacheable}, so the cases are pinned without
   manufacturing each regime. *)
let budget_floor_unmeasured ~budget_cut ~auto_sched ~baseline_dispatched ~floor_measured =
  budget_cut && (auto_sched || baseline_dispatched) && not floor_measured

(* The beam holds no compiled candidate exactly when nothing was timed, which every consumer of the
   winner tests first ([nothing_timed]). *)
let timed_winner_exists = "Autotune.tune: a finite best time without a compiled candidate"

(* gh-ocannl-550: the containment properties of the search — a failed candidate costs that
   candidate, a failed search costs that search and not its sibling arm — are only testable with a
   candidate that fails, and the reproduction that motivated them needs a 12 GB GPU and a half-hour
   search. This seam manufactures the failure instead. It is called with the candidate's label
   before each candidate compile; raising from it emulates the shape the device OOM had, a failure
   that is NOT contained as a candidate decline (there it escaped after the search had concluded,
   when the exhausted device defeated both the winner replay and its untuned fallback). Not a
   production seam: default no-op, and no config key selects it. Called for the baseline compile too
   — it is a candidate (gh-ocannl-533) — which is what makes a failure BEFORE the search has
   reported anything injectable, the case the positional-arm-slot handling in
   [Train.tune_placements] exists for. *)
let on_candidate_attempt : (string -> unit) Seam.t = Seam.make (fun _label -> ())

(* gh-ocannl-1409: the elapsed seconds a budget check reads, given the call's real elapsed seconds.
   A wall clock cannot place a cut at a chosen candidate, and a test of what a cut search attempts,
   crowns and stores needs exactly that: it substitutes a virtual clock (the attempts so far, say).
   Not a production seam: default the identity, and no config key selects it. *)
let budget_elapsed : (float -> float) Seam.t = Seam.make Fn.id

(* gh-ocannl-1440: the elapsed seconds a call budget's split reads, given the call's real elapsed
   seconds -- [budget_elapsed]'s counterpart one level up, read by [Train.tune_placements]. Not a
   production seam: default the identity, and no config key selects it. *)
let call_budget_elapsed : (float -> float) Seam.t = Seam.make Fn.id

(* Parsed by [autotune_budget_seconds]' grammar, but not through its typed getter: the typed getters
   serve the keys an identity renders ([Utils.config_key_defaults]), and this one is
   [Placement_shaping], which no identity renders. *)
let call_budget_setting () =
  let value = Utils.get_global_arg ~arg_name:"tune_call_budget_seconds" ~default:"" in
  match Utils.canonical_config_value Utils.Positive_float_or_unset value with
  | Some "" -> None
  | Some positive -> Some (Float.of_string positive)
  | None ->
      raise
        (Utils.Invalid_config_value
           {
             key = "tune_call_budget_seconds";
             value;
             expected = "a number, or nothing to leave it unset";
           })

(* gh-ocannl-1138: the running composite a staffed sweep starts from. Called once per search that
   sweeps, with the coarse keys and their seeded parameters, and the starting composite derived from
   the seeded untuned plan; its result is where the sweep starts. On cc no seeded plan exists, so
   the composite starts empty there, and only this seam can give a key a choice before its own sweep
   -- the case where a slower replacement must leave the composite as it was. Not a production seam:
   default the identity, and no config key selects it. *)
let on_staffed_start :
    (menu:(seg_key * sketch_params list) list ->
    (seg_key * sketch_params) list ->
    (seg_key * sketch_params) list)
    Seam.t =
  Seam.make (fun ~menu:_ start -> start)

(* gh-ocannl-1441: the seeded untuned plan [tune] derived on its base lowering (forced lazily, at
   most once per call), which the search then seeds first, falls back to and names in its trajectory
   identity ([|seed=<digest>]). A test substitutes another plan -- [None] included -- to run two
   seeds against one trajectory: no setting moves the plan alone, since the keys that steer it are
   [Search_shaping] and render in the trajectory's settings themselves, and the [Untimed] device
   readings its [auto] gate consults are fixed per process. Not a production seam: default the
   identity, and no config key selects it. *)
let on_seeded_plan : (seeded_plan option -> seeded_plan option) Seam.t = Seam.make Fn.id

(* gh-ocannl-2953: test seam around {!Driver.timing_identity} so tests can inject transient
   [Some]/[None] flips between reads and verify single-read threading across [Train.tune_placements]
   and direct [Autotune.tune] calls. *)
let on_timing_identity :
    (Ir.Backend_intf.timing_identity option -> Ir.Backend_intf.timing_identity option) Seam.t =
  Seam.make Fn.id

(* gh-ocannl-1697: whether a seeded single's window is cut as hopeless ({!seeded_hopeless_ratio}).
   Off: on gpt2_mini_train/HIP the cut bought 7-12% more seeded singles per budget, but its arm's
   tuned step p50 lost to the base in 5 of 6 pairs while the split sweep alone lost in none, and the
   1.05 ratio is the suspect. A seam, not a key, until a measured ratio earns a default. *)
let seeded_hopeless_cut : bool Seam.t = Seam.make false
let search_setting () = Utils.registered_flag ~arg_name:"autotune_search"

(* The schedule cache directory a tuning call uses, or [""] for none. Whether the directory was
   CHOSEN, as opposed to being the built-in default -- passed by the caller, or set at some config
   source (a profile payload included) -- is only relevant with the search off, where it is the
   difference between replaying a cache someone committed and replaying whatever an earlier local
   search happened to leave in ./autotune_cache (gh-ocannl-559; Codex P2 on PR #291): the latter
   would make two reproducible runs differ on local state, which is the leak that turning the search
   off exists to close. Shared with [Train.tune_placements], whose placement-decision store lives in
   the same directory (gh-ocannl-786) and must open or not open it by the same rule.

   The key is read ONCE, under its one default, and "chosen" is that read's source (gh-ocannl-1766):
   two reads under two defaults resolved one defaulted key two ways, which the
   resolved-configuration stream records as two records and [benchmarks/config_records.py] refuses.
   It is read even when the caller passes [cache_dir], so the stream reports the key whichever way
   the call went.

   gh-ocannl-2797: a pin directory ([pin_dir_setting]) takes precedence over both, passed or
   configured, search or no search: it is where every crown of the process is kept and replayed
   from, so a caller's own directory -- which a test empties before its search -- must not stand
   between a call and its pin. The placement-decision store follows, by the same resolver. *)
let pin_dir_setting () = Utils.get_global_arg ~default:"" ~arg_name:"autotune_pin_dir"

let resolve_cache_dir ?cache_dir ~search () =
  let configured, source =
    Utils.get_global_arg_with_source ~arg_name:"autotune_cache_dir" ~default:"autotune_cache"
  in
  let cache_dir_chosen =
    Option.is_some cache_dir || match source with Utils.From_default -> false | _ -> true
  in
  let cache_dir = Option.value cache_dir ~default:configured in
  match pin_dir_setting () with
  | "" ->
      (* A search-less [tune] replays only a cache someone asked for. *)
      if search || cache_dir_chosen then cache_dir else ""
  | pin_dir -> pin_dir

type search_settings = {
  search : bool;
  beam_width : int;
  rounds : int;
  repeats : int;
  timing : timing_mode;
  budget_s : float option;
  budget : float option;
  call_budget_s : float option;
  call_share_s : float option;
  max_split_reduce_sites : int;
  staffed_singles : bool;
  playoff_width : int;
  playoff_margin : float;
  finals_margin : float;
  round_expansion : round_expansion;
  seed_block_sizes : int list;
  cache_dir : string;
  pinning : bool;
  keep_fraction : float;
  seeded_singles : bool;
}

(* Resolves the settings in their original order: everything through [seed_block_sizes] runs first,
   returning a continuation awaiting the caller's scan-tracked [cache_dir] (resolved via
   {!resolve_cache_dir} at its original point after [round_expansion]) and backend [facts], so
   configuration-refusal and first-read records stay identical to the pre-refactor prologue. *)
let resolve_search_settings ~seeded_default_backend ~search ?beam_width ?rounds ?repeats ?timing
    ?seed_block_sizes ?keep_fraction ?max_split_reduce_sites ?call_budget () =
  let round_expansion_of_setting = function
    | "differing" -> Some Expand_differing
    | "full" -> Some Expand_full
    | "head" -> Some Expand_head
    | _ -> None
  in
  (* gh-ocannl-1664, config [autotune_seeded_singles]: whether a search seeding a seeded plan with a
     segmentation of its own times its per-segment singles inside that plan (see [tune]'s seeded
     sweep) rather than over its own segmentation around presets. The default is the key's
     [Utils.config_key_defaults] row; changing it bumps [Schedule_cache.entry_version]. *)
  let seeded_singles_setting () = Utils.registered_flag ~arg_name:"autotune_seeded_singles" in
  let beam_width =
    max 1
      (Option.value_or_thunk beam_width ~default:(fun () ->
           Utils.registered_int ~arg_name:"autotune_beam_width"))
  in
  let rounds =
    Option.value_or_thunk rounds ~default:(fun () ->
        Utils.registered_int ~arg_name:"autotune_rounds")
  in
  let repeats =
    Option.value_or_thunk repeats ~default:(fun () ->
        Utils.registered_int ~arg_name:"autotune_repeats")
  in
  (* Not [Option.value ~default:…] (Codex P2 on PR #512): that evaluates the default eagerly, so an
     unparsable ambient [autotune_timing] would be rejected even for a caller that passed its own
     mode — and for a [~search:false] call, which times nothing at all. The settings above read in
     [Option.value_or_thunk] for the same reason: each refuses a value that does not parse
     (gh-ocannl-1332), so the read has to be in the branch that needs it. *)
  let timing = match timing with Some t -> t | None -> Autotune_timing.configured_timing () in
  (* [budget_s] reports the per-search setting, a fact about the call that a shrinking share must
     not replace; [budget] is what the search is cut at: the tighter of the setting and the share of
     an enclosing call's budget (gh-ocannl-1440). *)
  let budget_s = budget_setting () in
  let budget =
    match (budget_s, call_budget) with
    | b, None -> b
    | None, Some cb -> Some (Float.max 0. cb.cb_share_s)
    | Some b, Some cb -> Some (Float.min b (Float.max 0. cb.cb_share_s))
  in
  let call_budget_s = Option.map call_budget ~f:(fun cb -> cb.cb_total_s) in
  let call_share_s = Option.map call_budget ~f:(fun cb -> cb.cb_share_s) in
  let max_split_reduce_sites =
    max 0
      (Option.value_or_thunk max_split_reduce_sites ~default:(fun () ->
           Utils.registered_int ~arg_name:"autotune_split_reduce_max_sites"))
  in
  let staffed_singles = staffed_singles_setting () in
  let playoff_width = max 0 (Utils.registered_int ~arg_name:"autotune_composite_playoff_width") in
  (* A negative margin admits no single and so means what width 0 says; it is floored at 0 (exact
     ties only) rather than given a second spelling of off. A malformed value, NaN included, is
     refused (gh-ocannl-1332). *)
  let playoff_margin =
    Float.max 0. (Utils.registered_float ~arg_name:"autotune_composite_playoff_margin")
  in
  (* gh-ocannl-1635: the beam finals' margin ([finals_contenders]), and gh-ocannl-1665 the composite
     playoff's near-tie margin; 0 or less turns both off. A malformed value, NaN included, is
     refused. *)
  let finals_margin = Utils.registered_float ~arg_name:"autotune_finals_margin" in
  (* Read only where a round can run, so a malformed value refuses the searches it would shape and
     no other call (like [autotune_timing] above). *)
  let round_expansion =
    if search && rounds > 0 then
      Utils.registered_keyword ~arg_name:"autotune_round_expansion"
        ~expected:"differing, full or head" ~parse:round_expansion_of_setting
    else Expand_differing
  in
  let seed_block_sizes = Option.value seed_block_sizes ~default:[ 64; 128; 256; 512 ] in
  fun ~cache_dir ~facts : search_settings ->
    (* gh-ocannl-2797: [cache_dir] is the pin directory. Its entries are the crowns this process and
       earlier ones pinned: one is replayed strictly, and a search keeps its crown there even when
       some of its windows were refused. *)
    let pinning = not (String.is_empty (pin_dir_setting ())) in
    let keep_fraction =
      Option.value_or_thunk keep_fraction ~default:(fun () ->
          Utils.registered_float ~arg_name:"autotune_keep_fraction")
    in
    (* A sink-only plan did not refine its segmentation through sketch seeding, so its floor must
       not replace the ordinary coarse and fine singles. *)
    let seeded_singles = seeded_default_backend facts && seeded_singles_setting () in
    {
      search;
      beam_width;
      rounds;
      repeats;
      timing;
      budget_s;
      budget;
      call_budget_s;
      call_share_s;
      max_split_reduce_sites;
      staffed_singles;
      playoff_width;
      playoff_margin;
      finals_margin;
      round_expansion;
      seed_block_sizes;
      cache_dir;
      pinning;
      keep_fraction;
      seeded_singles;
    }

(* Every report a call emits starts here, so the objective its times were taken under travels with
   them (gh-ocannl-755): a consumer comparing a [best_ms] across processes, or storing one in a
   benchmark artifact, otherwise has to guess it from ambient configuration that a [?timing]
   override may not match. *)
let base_report_of_settings (s : search_settings) : report =
  {
    (no_search_report ~timing:s.timing) with
    beam_width = s.beam_width;
    budget_s = s.budget_s;
    call_budget_s = s.call_budget_s;
    call_share_s = s.call_share_s;
  }

let format_search_start_progress ~backend ~device (s : search_settings) =
  let opt = Option.value_map ~default:"none" ~f:(Printf.sprintf "%g") in
  Stdlib.Format.asprintf
    "backend=%a device=%d search=%b beam=%d rounds=%d budget_s=%s call_budget_s=%s call_share_s=%s"
    Ir.Backend_intf.Backend_name.pp backend device s.search s.beam_width s.rounds (opt s.budget_s)
    (opt s.call_budget_s) (opt s.call_share_s)

(* Whether a stored winner answers this call, for the base whose digest is [digest]. The numerics
   and codegen checks are belt-and-braces: the key already carries both tags (gh-ocannl-568,
   gh-ocannl-572), so a regime-mismatched entry normally lives in a different file and is never
   looked up. They catch a hand-moved or hand-written entry, which is the shape of the misdirection
   this guards against — a tf32-vs-default A/B whose cache directories got crossed. Driver-free, so
   it lives above [Make]. *)
let entry_replayable ~regime ~(cfg : search_settings) ~digest (entry : SC.entry) =
  SC.entry_matches_regime regime ~digest entry
  (* gh-ocannl-1409: a budget-cut crown answers only a call that has a budget too -- unless it is
     pinned (gh-ocannl-2797): a pin is the crown, however its search was cut. *)
  && (Option.is_some cfg.budget || cfg.pinning || not entry.SC.budget_cut)

(* gh-ocannl-1061, gh-ocannl-1263, gh-ocannl-1314, gh-ocannl-1408, gh-ocannl-1604: per-call
   instrumentation and report sink for one [tune_in_stream_scope] invocation (which outlives the
   search in {!tune_deferred}'s shipping compile). Driver-free: parameterized by [backend_compiles]
   so the entire record and its operations live above [Make]. *)
type call_instrumentation = {
  routine_name : string Lazy.t;
  budget : float option;
  report_cb : (report -> unit) option;
  default_base_report : report;
  backend_compiles : unit -> int;
  compiles_at_start : int;
  mutable replay_compiles : int;
  progress_clock : Mtime_clock.counter;
  mutable compile_before_reuse_s : float;
  mutable compile_since_reuse_s : float option;
  mutable progress_compile_s : float;
  mutable progress_timing_s : float;
  mutable progress_attempts : int;
  mutable current_stage : string;
  mutable compile_cost_total : Ir.Compile_cost.t;
  mutable sealed : bool;
  mutable n_timings_retried : int;
  decision_counts : (batch_settle * batch_admission, int) Hashtbl.Poly.t;
}

let make_instrumentation ~routine_name ~budget ~report_cb ~default_base_report ~backend_compiles ()
    : call_instrumentation =
  {
    routine_name;
    budget;
    report_cb;
    default_base_report;
    backend_compiles;
    compiles_at_start = backend_compiles ();
    replay_compiles = 0;
    progress_clock = Mtime_clock.counter ();
    compile_before_reuse_s = 0.;
    compile_since_reuse_s = None;
    progress_compile_s = 0.;
    progress_timing_s = 0.;
    progress_attempts = 0;
    current_stage = "base_compile";
    compile_cost_total = Ir.Compile_cost.empty;
    sealed = false;
    n_timings_retried = 0;
    decision_counts = Hashtbl.Poly.create ();
  }

(* gh-ocannl-1409: the clock every budget check reads, from the start of the call -- so the base
   compile, the cache replay and the baseline's timing window are charged to the budget. *)
let budget_clock (inst : call_instrumentation) =
  Seam.get budget_elapsed (seconds_since inst.progress_clock)

(* gh-ocannl-1604, gh-ocannl-1667: the budget's compile projection -- what the next compile is
   expected to cost on [budget_clock] -- from the compiles this call has made: the costliest so far,
   except that the compiles made before the first one that reused a kernel an earlier compile
   published ([Ir.Compile_cost.kernels_reused]: a kernel code cache hit) stop counting once there is
   one. Those are the cold compiles that filled the cache (the base compile's lowering and, on CPU,
   the serial baseline's; on GPU the first candidate's, which compiles every kernel); every compile
   from the first reusing one on counts in full, a later one that compiles every kernel afresh
   included. A backend without the cache, or with it disabled, never reuses one, so there the
   projection is the costliest compile of all, as it was before. *)
let record_compile_evidence (inst : call_instrumentation) ~span_s (cost : Ir.Compile_cost.t) =
  match inst.compile_since_reuse_s with
  | Some s -> inst.compile_since_reuse_s <- Some (Float.max s span_s)
  | None when cost.kernels_reused > 0 -> inst.compile_since_reuse_s <- Some span_s
  | None -> inst.compile_before_reuse_s <- Float.max inst.compile_before_reuse_s span_s

let projected_compile_s (inst : call_instrumentation) =
  Option.value inst.compile_since_reuse_s ~default:inst.compile_before_reuse_s

(* A compile's span on [budget_clock] and its census, as the projection's evidence; nothing without
   a budget. A compile that raises is evidence too, as one that reused nothing. *)
let budget_compile (inst : call_instrumentation) f =
  match inst.budget with
  | None -> f ()
  | Some _ ->
      let c0 = budget_clock inst in
      let cost = ref Ir.Compile_cost.empty in
      Exn.protect
        ~f:(fun () ->
          let r, c = Ir.Compile_cost.with_census f in
          cost := c;
          r)
        ~finally:(fun () ->
          record_compile_evidence inst ~span_s:(Float.max 0. (budget_clock inst -. c0)) !cost)

let progress_line (inst : call_instrumentation) event fields =
  if progress_enabled () then
    let elapsed = seconds_since inst.progress_clock in
    progressf "event=%s routine=%S elapsed_s=%.1f %s" event (Lazy.force inst.routine_name) elapsed
      fields

let progress_costs (inst : call_instrumentation) =
  format_progress_costs ~attempts:inst.progress_attempts ~compile_s:inst.progress_compile_s
    ~timing_s:inst.progress_timing_s

(* A line BEFORE every step outside the candidates that can block for long -- the base compile, a
   cache replay, the baseline's timing window, the seed enumeration's lowerings, the winner's
   recompile, an untuned fallback -- for the same reason a candidate's line precedes it: a search
   killed inside the step is inside the one its last line names. *)
let progress_stage (inst : call_instrumentation) stage =
  inst.current_stage <- stage;
  progress_line inst "stage" (Printf.sprintf "stage=%s %s" stage (progress_costs inst))

open struct
  let timed_add ~add f =
    let c = Mtime_clock.counter () in
    Exn.protect ~f ~finally:(fun () -> add (seconds_since c))
end

let timed_compile (inst : call_instrumentation) f =
  timed_add ~add:(fun dt -> inst.progress_compile_s <- inst.progress_compile_s +. dt) f

let timed_timing (inst : call_instrumentation) f =
  timed_add ~add:(fun dt -> inst.progress_timing_s <- inst.progress_timing_s +. dt) f

let incr_attempts (inst : call_instrumentation) =
  inst.progress_attempts <- inst.progress_attempts + 1

(* gh-ocannl-1314: every compile this call makes, by phase, for [report.compile_cost]; and each
   one's record as it returns: a [compiled] progress event, an [autotune_log] line and the domain's
   compile observers. An exception is recorded as [failed] and re-raised unchanged. *)
let costed (inst : call_instrumentation) ?stage ~attempt ~verdict_of f =
  let stage = Option.value stage ~default:inst.current_stage in
  let c = Mtime_clock.counter () in
  let result, cost =
    Ir.Compile_cost.with_census (fun () ->
        match f () with
        | r -> Ok r
        | exception exn -> Error (exn, Stdlib.Printexc.get_raw_backtrace ()))
  in
  let wall_s = seconds_since c in
  let verdict = match result with Ok r -> verdict_of r | Error _ -> "failed" in
  inst.compile_cost_total <- Ir.Compile_cost.add inst.compile_cost_total cost;
  let record =
    {
      compile_routine = Lazy.force inst.routine_name;
      compile_stage = stage;
      compile_attempt = attempt;
      compile_verdict = verdict;
      compile_wall_s = wall_s;
      compile_cost = cost;
    }
  in
  if progress_enabled () then progress_line inst "compiled" (format_compiled_progress record);
  if log_enabled () then logf "%s" (format_compiled_log record);
  (* Trace-only: each observer is contained where it is installed ([install_compile_observer]), so
     an observer that raises cannot fail a compiled candidate nor strand its context. *)
  Observer.notify compile_observer record;
  match result with
  | Ok r -> r
  | Error (exn, backtrace) -> Stdlib.Printexc.raise_with_backtrace exn backtrace

let record_replay_compiles (inst : call_instrumentation) f =
  let before = inst.backend_compiles () in
  let r = f () in
  inst.replay_compiles <- inst.replay_compiles + (inst.backend_compiles () - before);
  r

let on_retry (inst : call_instrumentation) () = inst.n_timings_retried <- inst.n_timings_retried + 1

(* gh-ocannl-1263: how the search's timing calls settled and were admitted, from each call's own
   record through the per-call [on_call] -- the baseline's and every candidate's, never the
   diagnostic untuned control's -- so the counts belong to this call whatever else observes, and
   whatever runs in another domain. *)
let on_call (inst : call_instrumentation) (c : timing_call) =
  Hashtbl.incr inst.decision_counts (c.decision.settle, c.window_verdict.admission)

let timing_decisions (inst : call_instrumentation) =
  Hashtbl.to_alist inst.decision_counts
  |> List.sort ~compare:(fun (a, _) (b, _) -> Poly.compare a b)
  |> List.map ~f:(fun ((settle, admission), calls) -> (settle, admission, calls))

(* Every report goes through here, exactly once per call on every path (gh-ocannl-550), so this is
   where a search's closing progress line is written: before the callback, which may raise. *)
let emit_report (inst : call_instrumentation) (r : report) =
  let r =
    {
      r with
      compiles = inst.backend_compiles () - inst.compiles_at_start;
      replay_compiles = inst.replay_compiles;
      compile_cost = inst.compile_cost_total;
    }
  in
  if not inst.sealed then (
    if progress_enabled () then
      progress_line inst "search_done" (format_search_done_progress ~costs:(progress_costs inst) r);
    log_crown ~routine:(Lazy.force inst.routine_name) r;
    Option.iter inst.report_cb ~f:(fun f -> f r))

(* [tune] reports exactly once per call, on every path (gh-ocannl-550). The failures that happen
   before (or instead of) the search proper — the base compile failing before its lowering is
   captured, a fatal baseline link, a fatal cache replay, a baseline timing failure, and either
   untuned fallback compile of a search-less call — used to raise with no report at all, which
   leaves a caller that attributes arms by arrival order (the positional [?report] of
   [Train.tune_placements]) with no slot for this search. The phase reported is the one the failure
   itself carries, so the diagnostic names where it actually died — at codegen, at link, at launch,
   at sync — instead of guessing. Reporting is best-effort here, as on the search's own fatal path:
   it must not replace the compiler failure. [base] carries whatever the call did learn before
   failing (e.g. a decline census). *)
let emit_pre_search_failure (inst : call_instrumentation) ?base ~phase ~candidate ~detail () =
  let base = Option.value base ~default:inst.default_base_report in
  let r =
    {
      base with
      outcome = Pre_search_failure { phase; candidate; detail };
      timings_retried = inst.n_timings_retried;
      timing_decisions = timing_decisions inst;
    }
  in
  try emit_report inst r
  with report_exn when not (process_fatal_exn report_exn) ->
    Stdio.eprintf "autotune: pre-search failure report callback failed: %s\n%!"
      (Exn.to_string report_exn)

(* gh-ocannl-2919: check the operation's settings guard on pre-search paths, emitting one
   [Pre_search_failure] report before propagating [Utils.Settings_changed]. *)
let check_settings_pre_search ~inst ?base settings_guard =
  try SC.check_settings_guard settings_guard
  with Utils.Settings_changed _ as exn ->
    let backtrace = Stdlib.Printexc.get_raw_backtrace () in
    emit_pre_search_failure inst ?base ~phase:Outcome.Transform ~candidate:None
      ~detail:(Exn.to_string exn) ();
    Stdlib.Printexc.raise_with_backtrace exn backtrace

(* gh-ocannl-1408: seals the report sink once the call's report is delivered. A {!tune_deferred}
   compile runs after that, and its failure paths ([raise_pre_search], [emit_partial_and_raise])
   would otherwise report a second time. *)
let deliver_report (inst : call_instrumentation) (r : report) =
  emit_report inst r;
  inst.sealed <- true

let raise_pre_search (inst : call_instrumentation) ?base (failure : Outcome.failure) =
  (match failure with
  | Outcome.Classified c ->
      emit_pre_search_failure inst ?base ~phase:c.Outcome.phase ~candidate:None
        ~detail:(Outcome.detail_of_cause c.Outcome.cause)
        ()
  | Outcome.Fatal f ->
      emit_pre_search_failure inst ?base ~phase:f.Outcome.phase ~candidate:f.Outcome.candidate
        ~detail:(Exn.to_string f.Outcome.exn) ());
  Outcome.raise_failure failure
