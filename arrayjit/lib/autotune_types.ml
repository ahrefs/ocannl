(** The concrete types of {!Autotune_core}'s interface and the {!Driver} signature, stated once
    (gh-ocannl-2666, audit AT-24): [autotune.ml] includes this module and [autotune.mli] includes
    its signature, so each type has one declaration and one set of docs. Besides types it holds only
    the [sexp_of] converters derived beside two of them. It has no [.mli]: its implementation is its
    interface. *)

open Base
open Sketch_families

(** {1 Seeding the candidate space} *)

type seg_key = { key_units : int list; key_digest : string }
(** Which segments of a recorded fission segmentation a per-segment sketch is for (gh-ocannl-1243):
    each one's first unit ({!Ir.Schedule.segmentation}'s units) and their common structural
    pre-schedule digest. The digest leaves placements out, so it cannot name a segment on its own:
    segments of one structure share a key only when their placement-aware digests agree too.
    Segments that share a key share one sketch: one code, one sketch, as for a model's repeated
    layers. *)

type segment_seeds = seg_key * Ir.Low_level.optimized * sketch_params list
(** A keyed segment of the search's segmentation, its pre-schedule slice, and the seeds it admits.
*)

type search_seeding = {
  ss_whole : sketch_params list;  (** The whole-routine seeds. *)
  ss_coarse_plan : Ir.Schedule.segmentation;
  ss_coarse : segment_seeds list;  (** The coarse segmentation's seeded segments. *)
  ss_fine_plan : Ir.Schedule.segmentation;
  ss_fine : segment_seeds list;
      (** The finer ([arity_cuts]) segmentation's seeded segments (gh-ocannl-574): empty off GPU,
          and when the finer cuts key no segment the coarse ones do not. *)
  ss_fine_new : segment_seeds list;
      (** Those of [ss_fine] whose keys the coarse segmentation lacks: the ones
          {!Autotune_core.Make.tune} proposes singles for. *)
}

type privatize_drop = {
  pd_target : Ir.Tnode.t;  (** The accumulator the proposal would privatize. *)
  pd_over : Ir.Indexing.symbol;  (** The serial loop it would privatize over. *)
  pd_cause : Ir.Schedule_outcome.cause;  (** The refusal that dropped it. *)
}
(** A {!Autotune_core.privatize_extension} proposal the op refused. *)

type sr_site = {
  sr_axis : Ir.Indexing.symbol;  (** The reduction loop to split. *)
  sr_target : Ir.Tnode.t;  (** The accumulated node. *)
  sr_red : int;  (** The reduction loop's extent. *)
  sr_out : int;  (** The target's cell count — the site's whole output parallelism. *)
  sr_cost : int;
      (** Estimated segment cost: the accumulation statement's trip count (the product of every
          enclosing loop extent) — the serial work a split could recover. The ranking key
          (gh-ocannl-541). *)
  sr_dynamic : bool;  (** The gh-466 scatter form ([Set_dynamic]). *)
  sr_swaps : (Ir.Indexing.symbol * Ir.Indexing.symbol) list;
      (** The gh-ocannl-537 enabling interchange: [(outer, inner)] [Swap]s applied {e in order}
          before the [Split_reduce], each hoisting an accumulation-cell loop outside [sr_axis].
          Empty when the site is splittable as lowered. *)
  sr_coalesce : (Ir.Indexing.symbol * Ir.Indexing.symbol) option;
      (** gh-ocannl-1414: the reduction pair [(outer, inner)] that a {!Ir.Schedule.optop.Coalesce},
          applied after [sr_swaps] and before the split, merges into the loop [sr_axis] names (see
          [Sketch_families.coalesce_reduction_pair]); [None] when [sr_axis] is a loop of the
          lowering. *)
  sr_block_hoist : Ir.Indexing.symbol list;
      (** gh-ocannl-1412: the accumulation-cell loops enclosing [sr_axis] once [sr_swaps] and
          [sr_coalesce] are applied, outermost first. The prelude interchanges the split's block
          loop above them, so the first pass runs [for block: for cells: ..] and the GPU presets
          give its lanes the cell axes, contiguous in memory, rather than the blocks, [chunk] rows
          apart. Empty for a scatter site and where that interchange is not [Op_legal]. *)
}
[@@deriving sexp_of]
(** A reduction-dominated accumulation site eligible for {!Ir.Schedule.optop.Split_reduce} seeding
    (gh-ocannl-484 task 3). Exposed for tests. *)

(** {1 What a search did: the report} *)

type decline_summary = {
  key : Ir.Schedule_outcome.rejection_key;
  count : int;
  sample_details : string list;
}
(** Aggregate of candidate declines sharing one stable key. Details retain at most the first three
    distinct diagnostics and are never part of the key. *)

type terminal_failure = {
  phase : Ir.Schedule_outcome.phase;
  candidate : string option;
  detail : string;
}

type abandonment = {
  ab_timed : int;
      (** How many admitted timings the verdict was taken after: the search's beam width, the depth
          at which its first beam is full. *)
  ab_best_ms : float;  (** This search's best after its first [ab_timed] admitted timings. *)
  ab_incumbent_ms : float;
      (** The incumbent's best after {e its} first [ab_timed] — the same depth, not its final best.
      *)
  ab_ratio : float;  (** The trailing ratio [ab_best_ms] exceeded, against [ab_incumbent_ms]. *)
}
(** Why a search was abandoned by its caller's [?abandon] rule (gh-ocannl-1110). *)

(** What the call did about searching (gh-ocannl-677). The states are mutually exclusive and each
    carries exactly its own data, so a consumer matches instead of re-deriving: "it searched" is
    [Searched | Searched_untimed | Searched_budget_fallback | Searched_replay_fallback | Search_died
     _ | Abandoned _]. Deriving it as [not cache_hit] costs a benchmark harness every tuned cell
    under the reproducible profile, where a call reports having neither searched nor replayed.
    Spelled as four independent booleans until gh-ocannl-677, where two consumers mis-derived the
    state in one PR. *)

type outcome =
  | Searched
      (** A search completed with a timed crown. This includes a cut search that kept its crown. *)
  | Searched_untimed
      (** A search ran and completed, but timed nothing (gh-ocannl-2310): every candidate, the
          serial baseline included, was refused or declined, or every timing window was refused.
          Nothing is crowned ([best_label] is [""], [best_ms] [infinity], [candidates_timed] 0),
          nothing is cached, and the caller gets the untuned default compile, as under
          {!Search_disabled} — never the refused serial incumbent. That routine was never measured,
          so no consumer may rank it as a winner; on a GPU backend it can be the very form the
          search refused to dispatch: a single-output reduction gives the seeds no hardware
          dimension to bind (every refusal a [Not_dispatched_key] in [declines]), and the untuned
          compile of it runs in one work-item. Running it is a wait no bound covers, as running any
          routine {!Autotune_core.Make.tune} returns is. *)
  | Searched_budget_fallback
      (** A search admitted a timing, then returned the untuned default because its budget ran out
          before it measured the untuned floor (gh-ocannl-2365). The census records the work done.
          There is no crown, so [best_label] is [""], [best_ms] is [infinity], and nothing is
          cached. *)
  | Searched_replay_fallback
      (** A search crowned a timed winner, then its replay compile failed classified or degenerated
          and the untuned default shipped unmeasured in its place (gh-ocannl-2416). Reported to
          direct {!Autotune_core.Make.tune} callers, whose shipping compile runs before the report;
          the census records the search work done while the crown fields are cleared ([best_label]
          is [""], [best_ms] is [infinity]) so no caller credits the default with the discarded
          crown. Unlike {!Searched_budget_fallback}, when caching is enabled the timed crown has
          already been stored before the winner replay runs (a transient link refusal need not
          discard a sound schedule); a later call's cache lookup re-validates the entry by replaying
          it and re-searches if that replay fails. A deferred search
          ({!Autotune_core.Make.tune_deferred}) reports before
          {!Autotune_core.Make.compile_deferred} runs and exposes a later replay substitution
          through {!Autotune_core.Make.shipped_substitute}. *)
  | Search_died of terminal_failure
      (** A search ran and terminated on the carried fatal failure. The counters hold the work it
          had reached, and [best_ms] is a mid-search measurement of the {e search} context: no
          routine was compiled from the caller's context for it, so it is never shippable
          (gh-ocannl-550). *)
  | Cache_replay
      (** A cached winner replayed. On a prologue cache hit no search ran in this process and the
          census is empty except for a baseline the base compile declined (the base compile only
          lowers, gh-ocannl-1666, so a prologue replay compiles no baseline). On a post-search
          pin-race replay (gh-ocannl-2874), this process searched before another process committed
          the kept pin first, so [timing_decisions], [declines], [compiles] and [compile_cost]
          reflect what this call ran while search counters stay zero and all crown/evidence fields
          come from the kept entry. *)
  | Abandonment_replay of abandonment
      (** Cached timings under this call's search shape still satisfy its current [?abandon] rule.
          No search ran, the counters describe only the base compile, and {!Autotune_core.Make.tune}
          raises {!Autotune_core.Search_abandoned} without returning a routine. *)
  | Search_disabled
      (** Nothing was searched and there was nothing to replay: config [autotune_search=false] (the
          reproducible profile, gh-ocannl-559) with no chosen cache, or a chosen cache that missed.
          The caller gets the untuned default compile (see {!Autotune_core.Make.tune}'s untuned
          fallback: the seeded plan on CUDA and HIP, the code [Context.compile] would have produced
          elsewhere). Every counter is zero and every time [infinity]; a declined baseline can still
          populate [declines]. *)
  | Pre_search_failure of terminal_failure
      (** The call failed before (or instead of) the search proper — a base compile that failed
          before its lowering was captured, a fatal baseline link, a fatal cache replay, a baseline
          timing failure, or an untuned fallback compile of a search-less call — and raised. It
          still reports (gh-ocannl-550), carrying whatever census the call had reached, so a caller
          attributing arms by arrival order (the positional [?report] of [Train.tune_placements])
          gets a slot for it. *)
  | Abandoned of abandonment
      (** The caller's [?abandon] rule stopped the search once its first timed candidates trailed
          the incumbent's at the same depth by more than the rule's ratio (gh-ocannl-1110), and
          {!Autotune_core.Make.tune} raised {!Autotune_core.Search_abandoned}. Not a failure: the
          counters hold the work it reached, [best_ms] is a measurement of the search context,
          nothing was compiled for the caller and clean measured prefixes are cached for a later
          {!Abandonment_replay}. *)
  | Lineage_refused of { caller_digest : string; timing_digest : string }
      (** gh-ocannl-1421: the [timing_ctx] lowers this routine to another program than the caller's
          context does -- the [lineage_identity] digests of the two lowerings, taken together and
          carried here, differ, as when the timing lineage materializes a node the caller's leaves
          virtual. Every candidate derives from the timing lineage's base lowering, so no schedule
          tuned or cached there can be compiled into the caller: nothing is searched or replayed,
          and the caller gets the untuned default compile, as under {!Search_disabled}. Every time
          is [infinity], so a caller ranking searches ([Train.tune_placements]) ranks it last; it is
          no failure. Decided before the cache is consulted, from an analysis-only lowering of the
          caller's context ([Context.lowered_for_decisions]). *)

(** What a candidate's timing is a measurement of (gh-ocannl-755), selected by config
    [autotune_timing].

    The two are different objectives and they do not crown the same candidate. On gfx1151 the
    submit/sync round trip is ~50-60 us while the fastest candidates at the gpt2_mini out-projection
    shape run in 60-70 us, so {!Isolated} reads about 2x the steady-state cost there — and the
    offset varies from candidate to candidate with the block count and the per-launch queue work
    (39-86 us over that site's ten seeded geometries, and up to 45 us of spread within a single
    run), which is what lets two candidates 5-8 us apart in steady state swap places — measured, in
    2 of 8 runs. Re-measured on the same device at the same site (gh-ocannl-833, 2026-09-27) the
    offset had shrunk to 0-6 us ({!Isolated} at most 1.08x {!Queued}), and the crown still moved in
    3 of 4 site-runs, {!Queued} keeping the batched-throughput winner in all 4: the offset's
    candidate-to-candidate variation, not its size, is what reorders a close pair. The same
    site-runs moved the isolated crown in 3 of 4 on M4 Max Metal (offset 42-143 us) and in 0 of 4 on
    CUDA sm_120 (a uniform 3.8-5.6 us against a 10-18% gap between the top two), and {!Queued}
    crowned the batched winner in every site-run on all three backends. Consequently a [best_ms]
    measured under {!Isolated} is not a throughput number and must not be compared with a batched
    per-kernel figure; under {!Queued} it is, up to the batch's residual ~1% of round trip. *)

type timing_mode =
  | Isolated
      (** One launch followed by a host synchronization: the number is the latency of a lone
          dispatch, kernel plus one submit/sync round trip. What every schedule crowned before
          gh-ocannl-755 was ranked by, and the right objective for a workload that really does
          dispatch one kernel and wait for it. *)
  | Queued
      (** A calibrated number of launches dispatched back to back with one synchronization, divided
          by the count: the round trip is amortized and the number is what the kernel sustains
          inside a stream that already has work in it. The default, because that is what a training
          step presents — it queues every kernel of a layer and synchronizes at the end, so no
          kernel in it pays a round trip of its own. *)

type timing_sample = {
  per_launch_ms : float;  (** The quantity the sampling budget accumulates and the minimum ranks. *)
  contention_ms : float;
      (** Raw wall time used only for contention detection. Under {!Queued} this is the whole batch
          before division by its depth, so a fixed host stall is not divided out of the signal. *)
}

type timing_result = {
  ms : float;
      (** The minimum per-launch sample. Callers admit it through
          {!Autotune_core.admitted_timing_ms}. *)
  contended : bool;
      (** The window was refused as host contention. At least half the sample window was more than
          2x slower than its minimum ({!field-dispersed}) -- and, on a CPU backend, the host-load
          signal over the window showed a co-tenant ({!Autotune_core.attribute_dispersion},
          gh-ocannl-1558). This is a refusal signal: the window mostly measured host stalls, so the
          autotuner does not rank or cache the number (gh-ocannl-855). Dispersion only — a window
          whose minimum is non-positive or non-finite is a clock that resolved nothing, a separate
          fact that {!Autotune_core.admitted_timing_ms} refuses on the number itself
          (gh-ocannl-888). Not set for {!field-unbatched}'s refusal, which has its own reason
          (gh-ocannl-1098).

          Because they are separate, [not contended] is HALF a proof of usability: a consumer
          deciding whether to keep a number asks {!Autotune_core.admitted_timing_ms}, never this
          field. Reading it directly is for saying something about contention itself — a diagnostic,
          a test that excuses a claim under host load. *)
  unbatched : bool;
      (** A CUDA/HIP queued calibration measured no batch within its target for a candidate whose
          single launch owed it one (gh-ocannl-1096), even at the rescue probe below its shallowest
          over-target batch (gh-ocannl-1098): only an isolated depth-1 reading was left, and the
          readings cannot tell a stall from a queue threshold, so the reading is refused exactly as
          a contended one is. The flag names what calibration MEASURED, not a diagnosis: host load
          stalling every batched probe reads the same. It is kept apart from [contended] because the
          two call for different follow-ups -- a no-batch refusal that persists across idle reruns
          is a threshold's signature, which a count mixed into the contention verdict hides. A
          refusal like [contended]: {!Autotune_core.admitted_timing_ms} admits neither. *)
  dispersed : bool;
      (** The 2x-majority rule fired on the window (gh-ocannl-1558): at least half its raw
          [contention_ms] samples exceed twice its minimum. A fact about the window, not a verdict:
          {!Autotune_core.window_result} makes it [contended] too, and a CPU backend's timing call
          then clears [contended] when the host-load signal shows no co-tenant. A bound derived from
          "fewer than half the window exceed twice its floor" holds on a window that is not
          [dispersed], not on every admitted one. *)
  spread : float;
      (** The window's median raw [contention_ms] over its minimum: the statistic the 2x rule reads,
          recorded so a reader can see how noisy an admitted reading was (gh-ocannl-1558). [nan] for
          a calibration probe's reading, which keeps no window, and non-finite for a clock that
          resolved nothing. *)
  samples : int;
      (** The number of samples behind [ms] and [contended], for diagnostics and exact dispatch
          accounting. *)
}

(** Which exit of the calibration chose the depth, before the post-calibration bounds
    ({!batch_decision}'s [bounded_from], [fallback_from], [rescue]) adjusted it. *)

type batch_settle = Ir.Calibration.settle =
  | Isolated_objective  (** {!Isolated}: no calibration, depth 1. *)
  | Single_estimate  (** The cc/Metal policy: the synchronized singles' estimate alone. *)
  | Singles_reach_target
      (** The singles reached the target and the provisional depth-2 pair confirmed depth 1. *)
  | Singles_far_over_target
      (** The singles read at least {!Autotune_core.slow_singles_ratio} times the target, so depth 1
          was kept without the depth-2 probe (gh-ocannl-1627). *)
  | Prior_depth
      (** The caller's prior depth, which the singles agreed with, kept without the probes
          (gh-ocannl-1697): a seeded single calibrates at its seeded plan's settled depth. *)
  | Measured_batch
      (** A resolved fit (or a bounded superlinear confirmation ruling out fixed-overhead dominance
          on a target-sized base, gh-ocannl-2376) confirmed a depth a probe (or the singles)
          measured. *)
  | Affine_projection  (** A resolved fit's projection to a depth no probe measured. *)
  | Wall_scaled  (** A linear scale from the deepest measured batch, the fit being unresolved. *)
  | Cap_measured  (** The cap, measured by a probe. *)
  | Cap_unresolved  (** The cap, wanted by an unresolved monotone pair, unmeasured. *)
  | Budget_exhausted
      (** The probe wall or count budget ended the calibration unresolved, at the depth in hand. *)

(** The call's admission verdict, in {!Autotune_core.admitted_timing_ms}'s terms; a refusal names
    the first of [unbatched], an unreadable reading, [contended] that holds
    ({!Autotune_core.timing_admission}). *)

type batch_admission = Ir.Calibration.admission =
  | Admitted
  | Refused_unbatched
  | Refused_contended
  | Refused_unreadable

type round_unit_moves = {
  unit_segment : int option;
      (** [Some i]: the entry's [i]th fission segment, the [i] a round candidate's label names as
          [+seg<i>]; [None]: a whole-routine entry's one unit. A fissioned entry's zero-fill and
          solo segments are not units: no move extends them, and they are not listed. *)
  unit_expanded : bool;
      (** Whether the rule offered this unit to the action menu. An unexpanded unit cost no legality
          check and has [unit_moves = 0]; an expanded one with [unit_moves = 0] is a unit whose menu
          had nothing to propose -- a tensorized or fully register-tiled geometry, say. *)
  unit_moves : int;
      (** The round candidates this unit's moves became, each of which the round attempts (one
          {!Autotune_core.on_candidate_attempt} call apiece, whose label names the entry as
          [from <tag>] and, on a fissioned entry, the unit as [+seg<i>]) unless the search stops
          first. An attempt can still end before a timing window: bound-pruned, declined,
          deduplicated by digest. *)
}
(** One unit of a beam entry in a beam-expansion round (gh-ocannl-1360): what the round's expansion
    rule (config [autotune_round_expansion]) did with it. *)

type round_entry_moves = {
  entry_digest_tag : string;
      (** {!Autotune_core.digest_tag} of the entry's digest: the tag its round candidates' labels
          name as their parent ([from <tag>]), and the tag of the digest
          {!Autotune_core.on_candidate_measured} saw when the entry was timed. *)
  entry_segments_differing : int list option;
      (** The entry's segments whose schedule differs from the round's head (the first entry), in
          [unit_segment]'s indexing: [Some []] for the head itself and for an entry identical to it
          segment by segment; [None] when the two do not segment alike or are whole-routine
          programs. *)
  entry_units : round_unit_moves list;  (** Every unit of the entry, in segment order. *)
}
(** One beam entry as a round found it. *)

type round_moves = {
  round_index : int;  (** 1 for the first round, as in [rounds_run]. *)
  round_expansion_rule : string;  (** [differing], [full] or [head]. *)
  round_entries : round_entry_moves list;  (** The beam, fastest first: the head, then the rest. *)
}
(** One beam-expansion round (gh-ocannl-1360): the per-entry, per-unit move counts the round's
    [autotune_log] line [round N: ...] summarizes, recorded before the round attempts any of them. A
    test reads them to choose a beam entry with the moves it needs instead of discovering their
    absence by failing a claim. *)

(** How the beam finals decided the crown (gh-ocannl-1635; see {!Autotune_core.finals_contenders}).
    [Finals_not_run]: fewer than two entries read within config [autotune_finals_margin] of the
    fastest, the margin is [0] or less (off), the budget was spent, or no search ran. [Finals_kept]:
    the finals crowned the entry the search's own readings put first. [Finals_swapped]: they crowned
    another. [Finals_inconclusive]: some contender has no admitted finals reading (a refused, failed
    or budget-stopped window), so the crown is the search's readings' head, as without finals. *)

type finals_outcome = Ir.Schedule_cache.finals_outcome =
  | Finals_not_run
  | Finals_kept
  | Finals_swapped
  | Finals_inconclusive

type finals_contender = Ir.Schedule_cache.finals_contender = {
  contender_label : string;  (** The label the contender was timed under in the search. *)
  contender_search_ms : float;  (** Its reading in the search, the one the beam ranked it by. *)
  contender_finals_ms : float option;
      (** The least of its admitted finals readings; [None] when none was admitted. *)
}
(** One beam-finals contender (gh-ocannl-1635). The ranked contenders follow
    {!Autotune_core.finals_contenders}' order, followed by any extra playoff contender. *)

type grid_serial_candidate = {
  grid_label : string;  (** The label the candidate was timed and ranked under. *)
  grid_ms : float;  (** Its admitted reading, the one the search ranked it by. *)
  grid_record : Ir.C_syntax.grid_summary;
      (** Its compiled routine's Grid census ([Context.routine.grid]): which outermost [Grid] loops
          rendered on the CPU pool, and the rule that kept each of the others serial. *)
}
(** A ranked candidate whose schedule asks for a [Grid] loop ({!Autotune_core.schedule_asks_grid})
    while its routine rendered at least one outermost [Grid] loop serially on a pool-backed backend
    ({!Autotune_core.grid_rendered_serially}), gh-ocannl-1702. *)

type report = {
  outcome : outcome;
      (** What this call did about searching. The counters below say how much work that state got
          through; they never identify it — several are zero in more than one state. *)
  candidates_timed : int;
      (** Including the serial baseline where it was dispatched — on GPU backends it is not
          (gh-ocannl-532), and neither is any other candidate that binds no hardware dimension. So
          this count is not comparable across a CPU and a GPU backend: every serial-form candidate
          the CPU backends legitimately time is refused on GPU, and the refusals are counted in
          [declines] under [Not_dispatched_key] instead (gh-ocannl-543). *)
  timings_contended : int;
      (** Baseline and candidate timing windows refused because host contention dominated their
          samples or the clock result was non-positive/non-finite (gh-ocannl-855). Zero on
          search-disabled calls, which time nothing in this process; on a cache replay, the storing
          search's count (gh-ocannl-2797), which is zero for every ordinary entry and nonzero only
          for a crown a pin directory ([autotune_pin_dir]) kept despite refused windows -- so the
          replay's evidence reads as the recording's did; [timings_unbatched] and
          [timings_unreadable] replay the same way, so the attribution by cause does too. Lets a
          completed search distinguish transient measurement refusal from structural candidate
          declines and retry when appropriate. Counts WINDOWS: a refused digest is dropped from the
          dedup set so an equivalent seed can retry it ([timings_retimed] counts those retries), so
          one candidate refused twice contributes two. Sound evidence for "was this search's
          measurement set complete?", and for nothing narrower — see [candidates_contended] and
          [default_refused] for the per-candidate facts. Despite the name, it counts refusals for
          EVERY cause: it includes the [timings_unbatched] and [timings_unreadable] windows, and
          {!Autotune_core.contention_refusals} is the part left to contention alone. *)
  timings_retried : int;
      (** Baseline and candidate timing calls that started a fresh contention retry (Metal queued
          timing only). Counts each discarded first window once, whether its retry was admitted,
          refused or failed. Independent of [timings_contended], which counts final refusals only.
          Zero on cache replay and search-disabled calls. Excludes diagnostic control timing. *)
  timings_unbatched : int;
      (** Of [timings_contended], the windows refused because queued calibration measured no batch
          within its target ({!field-unbatched}, gh-ocannl-1098) rather than for dispersion or a
          degenerate clock. Not a diagnosis -- a stall on every batched probe reads the same as a
          queue threshold the rescue probe could not get under -- but a count that persists across
          idle reruns is the threshold's signature, which the contention count alone hides. Every
          refusal still makes the measurement set incomplete. *)
  timings_unreadable : int;
      (** Of [timings_contended], the windows refused for a degenerate clock reading: a minimum that
          is not finite and positive, a clock that resolved nothing (gh-ocannl-888), whether the
          device's or one a test scripted through {!Autotune_core.on_candidate_measured}
          (gh-ocannl-1517). Kept apart from contention because the two call for different
          follow-ups: a skip or a retry excused by a loaded host is not excused by a clock that
          cannot resolve the kernel, and a count mixed into the contention verdict hid which one a
          run met. Disjoint from [timings_unbatched] ({!Autotune_core.timing_admission} names one
          cause per window). Zero wherever [timings_contended] is. *)
  timings_dispersed : int;
      (** Admitted windows that were dispersed (gh-ocannl-1558): the 2x-majority rule fired on them,
          and on a CPU backend the host-load signal over them showed no co-tenant
          ({!Autotune_core.attribute_dispersion}), so they were the routine's own variance rather
          than host contention. Not a refusal and not a subset of [timings_contended]: a search
          whose every refusal is gone this way stays cacheable. Under
          {!Autotune_core.with_uncontended_test_windows} a dispersed window whose flag the scope
          cleared counts here too. Zero on a cache hit. *)
  timings_hopeless : int;
      (** Candidate windows cut as hopeless (gh-ocannl-1527): {!Autotune_core.hopeless_window} found
          them over {!Autotune_core.hopeless_ratio} times what their reading would have been ranked
          against, so the candidate was released unranked after a few samples. Not a refusal (the
          search stays cacheable), not an admitted timing ([candidates_timed], [best_steps] and the
          calibration rows do not count it), and not a failure. Only a whole-routine seed (a preset
          or a whole-routine sketch, never a floor) is cut, against the beam -- its head when the
          search runs no rounds, its slowest entry once full when it does -- and a round candidate
          against its round's slowest entry once that is full; a per-segment single, a composite and
          a floor are timed in full, since what they are ranked against is not the search's best.
          Nothing is cut while {!Autotune_core.on_candidate_measured} scripts the readings: the
          physical window says nothing about how a scripted candidate ranks. A cut tensorized
          candidate counts in [mma_timed] and sets no [mma_best_ms]. Zero on a cache hit. *)
  timings_retimed : int;
      (** Candidate timing attempts on a digest an earlier window of this search let leave its dedup
          set (gh-ocannl-1632): a window refused for any cause (the baseline's included), cut as
          hopeless, or stopped by the budget drops its digest so an equivalent later seed is timed
          afresh rather than deduplicated, and each such later attempt counts once, whatever its own
          window yields. This is the departure a claim about how many candidates were timed or
          deduplicated reads: a window-counting family counter ([fiss_sketch_timed],
          [split_reduce_timed], [mma_timed]) or a dedup moves off its quiet-host value only through
          it or a [budget_cut], and a departure nothing re-proposes leaves it zero. Not the
          Metal-only [timings_retried], which counts fresh retries inside one timing call. Zero
          where no window departed, on cache replay and on search-disabled calls. *)
  timing_decisions : (batch_settle * batch_admission * int) list;
      (** How this call's baseline and candidate timing calls settled their depth and were admitted
          (gh-ocannl-1263): one [(settle, admission, calls)] per pair that occurred, in constructor
          order, from each call's own {!timing_call} record — the settle-by-admission matrix that
          lets a sweep compare calibration behaviour across boxes without scraping a trace. Counted
          per call through {!Autotune_core.Make.time_routine}'s [on_call], so neither another
          observer nor a search in another domain moves it. Empty on a prologue cache replay and on
          search-disabled calls, which time nothing (nonzero on a post-search pin-race replay,
          gh-ocannl-2874, where it keeps recording this call's timing calls); excludes diagnostic
          control timing, like [timings_retried]. Its admissions are the physical readings', so
          under a test scope or a scripted measurement they can differ from the refusal counts above
          ({!Autotune_core.with_contended_test_windows}). *)
  candidates_contended : int;
      (** Distinct candidate digests whose timing window was refused and which no later equivalent
          seed managed to time — the population [timings_contended] over-counts (Codex P2 on PR
          #608). This is the count that composes with [candidates_timed] and the
          [Not_dispatched_key] declines into "how many distinct candidates did this search reach",
          which a sum over refused windows cannot answer. *)
  default_refused : bool;
      (** The untuned-default seed's own digest had a refused timing window. Separates the two
          reasons [default_ms] can be [None] on a completed search: the load refused the reference's
          measurement, or the default seed was never proposed or never attributed — the
          gh-ocannl-552 regression, which a report-wide refusal count cannot distinguish from the
          first. False on cache replay and search-disabled calls. *)
  candidates_failed : int;
      (** Candidates rejected by op preconditions, hardware limits, or backend compilation — the
          serial baseline included (gh-ocannl-533) — plus detected seed sites declined before
          proposal (split-reduce sites evicted by [max_split_reduce_sites], gh-ocannl-541) and
          candidates refused as unparallelized on a GPU backend (gh-ocannl-532), which the decline
          census records so a previously-proposed site — or a candidate space the backend's
          execution model empties — never stops being proposed silently. Typed candidate run
          failures also count, as do all classified finals recompile and run failures, including
          contained failures. Finals count failed attempts: a contender can count more than once,
          alongside its admitted search reading in [candidates_timed]. Refused finals timing windows
          ([NOT TIMED]) are not declines. *)
  baseline_declined : bool;
      (** The serial baseline's own compile was rejected with a typed cause and the search ran on
          the scheduled candidates alone (gh-ocannl-533): [baseline_ms] is then [infinity] and the
          rejection is in [declines] like any candidate's. The HIP scratch validator declining the
          unscheduled serial form of a large softmax/cross-entropy head at [Backend_link] is the
          case this exists for — before it was contained, that one rejection ended the search. Since
          gh-ocannl-1340 a GPU backend's baseline never reaches codegen (it binds no hardware
          dimension, so it is refused in the transform and counted under [Not_dispatched_key]), so
          this is [false] there and the flag describes CPU backends -- save where the link-free
          probe of its footprint, which stands for its link (gh-ocannl-1493), is refused for device
          memory: that refusal is its one account, as a refused base link's is. *)
  baseline_refusal : batch_admission option;
      (** [Some cause] when the dispatched serial baseline ran its timing window and the window was
          refused (gh-ocannl-1423), naming the cause as {!Autotune_core.timing_admission} does
          (gh-ocannl-1517): [Refused_contended], [Refused_unbatched] (a queued calibration that
          measured no batch within its target) or [Refused_unreadable] (a degenerate clock reading);
          never [Some Admitted]. [baseline_ms] is then [infinity] although the baseline ran, and the
          window counts in [timings_contended] and in its cause's subset. This is the baseline's own
          record, where [timings_contended] counts every refused window: a claim about the
          baseline's measurement gates on it, so a loaded host reads as a skip that names its cause,
          and every other [infinity] (a baseline never compiled, never dispatched, declined) still
          fails the claim. An identical seed may time the same code later, which [default_ms]
          attributes by digest; [baseline_ms] stays the baseline's own reading. [None] on cache
          replay and search-disabled calls, which time nothing, and on a declined or undispatched
          baseline. *)
  declines : decline_summary list;
      (** Candidate rejections (including typed run failures and all classified finals recompile and
          run failures) aggregated by stable cause key, once per failed attempt, so a finals
          contender can count more than once. Their counts sum to [candidates_failed]. Refused
          finals timing windows ([NOT TIMED]) are excluded. Cache-entry replay failures are
          excluded: they are [cache_replay_refusal]; so are the privatized presets' dropped
          proposals, which are [privatize_drops]. *)
  privatize_drops : decline_summary list;
      (** The [Privatize] proposals the privatized preset candidates ([F_preset[... priv]]) dropped
          because the op refused them ({!Autotune_core.privatize_extension}'s drops,
          gh-ocannl-1438), aggregated by cause key as [declines] is: one count per proposal per
          candidate compile that made it, so a refusal every privatized preset meets counts once per
          such preset. A drop is not a declined candidate -- the candidate compiles without that
          [Privatize] -- so these counts are outside [candidates_failed]. Empty on cache replay and
          search-disabled calls, which compile no preset. Before gh-ocannl-1438 the search discarded
          them, so a census of [Privatize]'s refusals ([test/operations/privatize_census]) could not
          read them from a report. *)
  cache_replay_refusal : Ir.Schedule_outcome.classified_cause option;
      (** Why the cache entry stored under this call's key did not replay, when its replay was
          refused with a typed cause (gh-ocannl-1242): a stale or corrupt entry — a reference its
          saved schedule makes that this lowering's canonical form cannot resolve
          ([check = "Schedule_cache.of_saved"] or ["Schedule_cache.tn_of_ref"]), a fission segment
          that drifted from the one its schedule was saved against ([Autotune.fission_replay]), a
          transform precondition the replayed schedule violates ([Schedule.apply]). The call then
          proceeds as on a miss — it searches, and the search's store overwrites the entry, or
          compiles the untuned default under [autotune_search=false] — and every report it emits
          carries the cause. [None] when no entry was found or matched its key's self-description,
          when the found one replayed. A replay that binds no hardware dimension on a GPU backend
          (gh-ocannl-532) is refused too, typed: [Not_dispatched { origin = "cache_replay"; _ }], at
          phase [Transform] when the replayed schedule's forms were refused before codegen, and at
          [Backend_codegen] when only the kernels codegen shipped bind none (gh-ocannl-1340). An
          untyped failure of the replay is not a refusal: it ends the call as a [Pre_search_failure]
          under strict failure classification. *)
  rounds_run : int;  (** Beam-expansion rounds actually executed (0 = seeds only). *)
  round_moves : round_moves list;
      (** Every round this call's search started, in order (gh-ocannl-1360): one record per round
          counted in [rounds_run], including a round a fatal failure or an abandonment interrupted,
          whose report carries the record of the round in flight. Empty on cache replay and
          search-disabled calls, and for [~rounds:0]. *)
  finals : finals_contender list;
      (** The entries the beam finals re-timed together, with their readings (gh-ocannl-1635,
          {!Autotune_core.finals_contenders}): empty when they did not run. On a {!Cache_replay}
          they are the storing search's, replayed from its entry ([finals] of
          {!Ir.Schedule_cache.entry}, gh-ocannl-1725) beside [best_ms]: like the times, a fact about
          the crown, so a replayed report explains its own times ({!Autotune_core.finals_outranked})
          as the searched one did. *)
  finals_playoff_extra : bool;
      (** The last contender in [finals] earned an extra place in the playoff (gh-ocannl-1698).
          Replayed with the storing search's contenders, independently of this call's beam width. *)
  finals_timed : int;
      (** The finals' windows that ran, admitted or not: twice the contenders unless a recompile
          failed or the budget stopped one. Counted here and NOT in [candidates_timed], nor among
          the refusals of [timings_contended]: a finals window re-times a candidate already ranked,
          and a refused one leaves the search's own measurement set as complete as it was. *)
  finals_admitted : int;  (** Of [finals_timed], the admitted windows. *)
  finals_outcome : finals_outcome;
      (** Whether the finals ran, and whether their crown is the search readings' head. [best_ms],
          [best_label] and [best_spread] describe the crown either way, [best_ms] being the crown's
          reading in the search, not in the finals (the [autotune_log] line [finals: ...] has both).
          On a {!Cache_replay}, the storing search's, as [finals] is, while [finals_timed] and
          [finals_admitted] count this call's windows (none); [Finals_not_run] for an entry that
          carries no finals record. *)
  budget_cut : bool;
      (** The search stopped proposing candidates when its wall-clock budget ran out (config
          [autotune_budget_seconds], gh-ocannl-1409, or its [call_share_s] of an enclosing call's
          budget, gh-ocannl-1440). This describes the current search or, on a {!Cache_replay}, the
          search that stored the entry. A cut search with a timed crown reports {!Searched}. A cut
          search that returns the unmeasured untuned default reports {!Searched_budget_fallback} if
          it admitted a timing and {!Searched_untimed} if it admitted none. *)
  budget_s : float option;
      (** The wall-clock budget this call resolved (config [autotune_budget_seconds],
          gh-ocannl-1409), [None] for none: what [budget_cut] was measured against, with
          [call_share_s] where an enclosing call split its own budget, on every report the call
          emits, a cache replay's and a search-less call's included (a fact about this call, like
          [beam_width], where [budget_cut] on a replay is the stored crown's). The budget is also
          the replay rule's input: only a call with a budget -- its own, or a call share -- replays
          a cut crown. Recorded here rather than in a benchmark result's [regime_knobs], whose keys
          are numerics settings the orchestrator's regime gate holds to the cell's regime
          (gh-ocannl-1438). *)
  call_budget_s : float option;
      (** The wall-clock budget of the [Train.tune_placements] call this search ran in (config
          [tune_call_budget_seconds], gh-ocannl-1440), [None] outside one or without one: the
          sibling of [budget_s] one level up, a fact about the call. *)
  call_share_s : float option;
      (** This search's share of [call_budget_s] ({!call_budget}'s [cb_share_s]): what was left of
          the call's budget when the search started, divided among the searches still planned. The
          search is cut at the tighter of this and [budget_s]; zero or less means the call's budget
          was spent, so a search attempted only its untuned floors (a schedule-cache hit still
          replays: the budget gates search attempts, as [autotune_budget_seconds] does, and the
          replay's compile is the one that ships). [None] with [call_budget_s]. *)
  compiles : int;
      (** Backend compiles ([Context.backend_compiles]) this call completed before it reported --
          for {!Autotune_core.Make.tune} all of them, the shipped routine's included; for
          {!Autotune_core.Make.tune_deferred} all but what {!Autotune_core.Make.compile_deferred}
          then does (gh-ocannl-1440). Counted on the calling domain. *)
  replay_compiles : int;
      (** Of [compiles], those of a cache entry's replay (gh-ocannl-1440): one compile's count on a
          {!Cache_replay} (1, or 2 on Metal, whose device compile is counted at link), and on a call
          whose replay was rejected after compiling -- at its link, or by the gh-ocannl-532
          post-codegen check; 0 otherwise. A deferred hit's shipped routine is this compile's code
          linked again, so the cached schedule compiles once. *)
  beam_width : int;
      (** The beam width the search resolved ([?beam_width], else config [autotune_beam_width]): how
          many of the fastest candidates each round expands, and the admitted-timing depth an
          [?abandon] rule decides at. 0 in {!Autotune_core.no_search_report}'s template, which
          {!Autotune_core.Make.tune} fills. With [rounds_run], what a configured [autotune_rounds] /
          [autotune_beam_width] actually reached — a caller passing [~rounds:0], as the benchmark
          runners do, runs no round whatever the configuration says (gh-ocannl-1137). *)
  sketch_candidates : int;
      (** Whole-routine matmul-sketch instantiations seeded (0 when no matmul micro-kernel was
          detected or no tile sizes divide the extents), after the model pre-filter when one is
          active ([keep_fraction < 1]). Deterministic given the computation, backend, and
          configuration. *)
  epilogue_sketch_candidates : int;
      (** Of [sketch_candidates], the fused-epilogue twins (gh-ocannl-486): seeded when the site's
          output feeds an eligible elementwise tail ([Schedule.can_fuse_epilogue]) — each sketch is
          then proposed both unfused and with [Schedule.Fuse_epilogue] appended, so the tuner
          measures the one-kernel fused form against the fissioned two-kernel form. *)
  fiss_sketch_candidates : int;
      (** Per-fission-segment sketch candidates seeded (0 when segmentation neither splits the
          computation nor exposes a changed lowering, or no segment contains a compatible site). GPU
          zero expansion can expose a sketchable singleton with a per-cell zero companion. Includes
          the finer-segmentation ([arity_cuts], gh-ocannl-574) singles on GPU backends.
          Deterministic given the computation and backend. *)
  fiss_sketch_timed : int;
      (** Of the seeded per-fission-segment sketch candidates, those that compiled and were actually
          timed (not rejected by op preconditions or hardware limits, not deduplicated by digest).
          Includes completed timing windows refused as unusable; [timings_contended] identifies
          those verdicts. Includes coarse and fine recombination windows, so it can exceed
          [fiss_sketch_candidates]. *)
  fiss_sketch_composite : [ `Ineligible | `Singles_refused | `Proposed | `Refused | `Timed ];
      (** Coarse recombination's own outcome (excluding the finer-fission composite): [`Ineligible]
          means no search, a decision not yet reached, or fewer than two usable coarse singles.
          [`Singles_refused] refines that absence when every missing segment key has a refused
          window and no admitted single. [`Proposed] means at least two usable singles staffed a
          proposal, but it did not complete a timing window; [`Refused] and [`Timed] record that
          proposal's refused or admitted window. Window outcomes are published before post-admission
          callbacks can raise, including in partial reports. With staffed singles (config
          [autotune_staffed_singles], gh-ocannl-1138) the coarse composite is the running composite,
          which its last accepted staffed window already timed: [`Timed] then records that window,
          and only a composite no window timed is proposed and timed apart. *)
  fiss_sketch_playoff_timed : int;
      (** The composite playoff's windows (gh-ocannl-1166), counted here and NOT in
          [fiss_sketch_timed]. A per-segment single is timed against every other segment's untuned
          preset, a backdrop several times the composite's time, so near-tie singles are re-ranked
          inside the faster timed composite: per keyed segment, up to config
          [autotune_composite_playoff_width] (2) singles within config
          [autotune_composite_playoff_margin] (0.005, a fraction) of the segment's best single take
          its place; width [0] turns the playoff off, and this count stays [0] (gh-ocannl-1259).
          Changing the default margin or the default width bumps [Schedule_cache.entry_version].
          Includes refused windows, like [fiss_sketch_timed]. *)
  fiss_sketch_playoff_swaps : int;
      (** Of [fiss_sketch_playoff_timed], the alternates that beat the incumbent composite and
          replaced it, so later segments' alternates build on them. An alternate whose reading is
          within config [autotune_finals_margin] of the incumbent's beats it in a finals of the two
          (gh-ocannl-1665: {!Autotune_core.finals_order}, {!Autotune_core.finals_crown}), since
          their search readings come from different windows; any other by reading faster, as does
          one whose finals could not decide. *)
  fiss_sketch_playoff_finals : int;
      (** Of [fiss_sketch_playoff_timed], the alternates whose near tie with the incumbent a finals
          of the two decided, or tried to (gh-ocannl-1665). [0] with config [autotune_finals_margin]
          [0] or less. *)
  fiss_sketch_playoff_finals_timed : int;
      (** Those finals' windows that ran, admitted or not: four per finals unless a recompile failed
          or the budget stopped one. Counted here and NOT in [fiss_sketch_playoff_timed],
          [candidates_timed], [timings_contended] or [finals_timed], as the beam finals' windows are
          counted apart. *)
  fiss_sketch_playoff_finals_admitted : int;
      (** Of [fiss_sketch_playoff_finals_timed], the admitted windows. *)
  fiss_sketch_staffed_timed : int;
      (** Of [fiss_sketch_timed], the staffed singles' windows (gh-ocannl-1138, config
          [autotune_staffed_singles]): singles timed with the other keyed segments on the running
          composite's choices rather than on their presets. [0] with the setting off. *)
  fiss_sketch_backdrop_fallbacks : int;
      (** Staffed singles that were refused (a compile or run decline, not a contended window) and
          retried once without their staff (gh-ocannl-1138), so one invalid choice in the running
          composite cannot mask another segment's seeds. Every staffed refusal of a key is retried
          until a staffed single of that key is admitted (or the composite's own choice for it is
          reused), which shows the staff compatible: later refusals are the seeds' own and are not
          retried. *)
  staffed_finals : int;
      (** The staffed sweeps' joins (gh-ocannl-1698: the coarse, fine and split-reduce sweeps of
          config [autotune_staffed_singles], not the seeded sweep) whose near tie a finals of the
          two decided, or tried to. A key's fastest single and its incumbent -- the running
          composite, or the composite's own choice for the key -- were read in different windows, so
          a pair within config [autotune_finals_margin] of each other is re-timed in adjacent
          windows ({!Autotune_core.finals_order}) and the join decided by
          {!Autotune_core.finals_crown}, the incumbent keeping ties; outside the margin, with the
          margin [0] or less, under a spent budget or after an inconclusive finals, the challenger
          joins by reading faster. Either way the composite keeps the winner's search reading. *)
  staffed_finals_timed : int;
      (** Those finals' windows that ran, admitted or not: four per finals unless a recompile failed
          or the budget stopped one. Counted here and NOT in [fiss_sketch_timed],
          [fiss_sketch_staffed_timed], [candidates_timed], [timings_contended] or [finals_timed]. *)
  staffed_finals_admitted : int;  (** Of [staffed_finals_timed], the admitted windows. *)
  seeded_single_candidates : int;
      (** The seeded singles proposed (gh-ocannl-1664, config [autotune_seeded_singles], default
          on): where the search seeds a seeded plan ({!type-seeded_plan}) with a segmentation of its
          own, its per-segment singles are timed inside that plan instead of over the search's own
          segmentation around presets: for each keyed segment of the plan's segmentation -- the
          running plan the seeded split sweep leaves ([seeded_split_candidates], gh-ocannl-1697) --
          ({!Autotune_core.seeded_single_seeds}), each seed the model pre-filter keeps, as the plan
          with that segment code's choice swapped for the seed ({!Autotune_core.seeded_swap},
          labelled [F_swap[...]]). The keys are swept one at a time, heaviest first; a key's single
          joins the running seeded composite only by reading faster than it, and later singles carry
          the changed choices as their staff. [fiss_sketch_candidates] is then [0]: the coarse and
          fine singles are not seeded. [0] where no such plan is seeded (cc, Metal, the setting
          off). *)
  seeded_single_timed : int;
      (** Of the seeded singles, those that reached a timing window (refused windows included, as
          for [fiss_sketch_timed], and those cut as hopeless, [seeded_hopeless]). The running
          composite's own choice for a key is never re-timed: it is the plan's window, or the window
          that last changed it. *)
  seeded_single_joins : int;
      (** Keys whose choice the seeded sweep changed: each a single that read faster than the
          running seeded composite and became it. *)
  seeded_split_candidates : int;
      (** The seeded split singles proposed (gh-ocannl-1697): where the seeded singles run, each
          {!Autotune_core.split_reduce_sites} site within [max_split_reduce_sites] at each other
          choice of the split menu's -- a block count of [split_reduce_candidates]' menu, or unsplit
          -- as the running seeded plan re-derived over that split ({!Autotune_core.seeded_resplit},
          labelled [F_resplit[...]]), swept site by site, heaviest first, before the segment
          singles; a site's fastest joins the running plan only by reading faster than it. A choice
          whose derivation fails or reproduces the running plan is not counted.
          [split_reduce_candidates] is then [0]: no split single is timed around presets. *)
  seeded_split_timed : int;
      (** Of the seeded split singles, those that reached a timing window (refused and hopeless
          windows included, as for [seeded_single_timed]). *)
  seeded_split_joins : int;
      (** Sites whose choice the seeded split sweep changed: each a split single that read faster
          than the running seeded plan and became it. *)
  seeded_hopeless : int;
      (** Of [seeded_single_timed] and [seeded_split_timed], the windows cut as hopeless
          (gh-ocannl-1697, also in [timings_hopeless]): {!Autotune_core.hopeless_window} at
          {!Autotune_core.seeded_hopeless_ratio} against what the reading had to undercut to matter
          -- the running seeded composite, or the beam's bar where that is higher (with rounds to
          run, a full beam's slowest entry; with none, the head over [autotune_finals_margin], or
          the full beam's slowest entry where lower). [0] unless
          {!Autotune_core.seeded_hopeless_cut} is on, which by default it is not. *)
  split_reduce_candidates : int;
      (** Split-reduce seeds (gh-ocannl-484 task 3): one candidate per
          {!Autotune_core.split_reduce_sites} site within the [max_split_reduce_sites] cap and
          eligible [num_blocks] value — the two-pass deterministic split reduction applied
          whole-routine before fission, each resulting segment getting the default preset.
          Deterministic given the computation and backend; [0] when no reduction-dominated site is
          detected. Sites the cap evicts appear in [declines] under
          [Seed_evicted_key "split_reduce"]. *)
  split_reduce_timed : int;
      (** Of the split-reduce candidates (the per-site singles and the recombined multi-site
          composite), those that compiled and were actually timed. Includes completed timing windows
          refused as unusable. *)
  split_reduce_composite_eligible : bool;
      (** Whether at least two split-reduce sites supplied usable best-timed singles, making the
          multi-site composite eligible for proposal. False on cache replay and search-disabled
          calls. *)
  split_reduce_composite_timed : bool;
      (** Whether the eligible multi-site split-reduce composite compiled and reached a timing
          window. A completed window refused as unusable still counts: the field pins candidate
          reachability, independently of whether its timing verdict was usable. False when the
          composite was ineligible, on cache replay, and on search-disabled calls. With staffed
          singles (gh-ocannl-1138) the composite is the running split composite, and its window the
          last accepted staffed split single's. *)
  mma_candidates : int;
      (** Candidates whose label promises a tensorized ([Schedule.Tensorize]) pipeline that the
          search put through candidate compile: whole-routine and per-fission-segment sketch seeds,
          the cross-segment recombination composite, composite-playoff alternates, and
          beam-expansion candidates. Counted at the same point as [mma_timed], so the two always
          describe the same population. *)
  fiss_mma_candidates : int;
      (** Of [mma_candidates], candidates built from per-fission-segment MMA sketches (including
          their recombination composites and composite-playoff alternates). This is counted at
          candidate compile, not enumeration, so it detects a fission MMA family that disappeared or
          never reached compilation without borrowing evidence from a whole-routine candidate. *)
  mma_timed : int;
      (** Of [mma_candidates], those that compiled and were actually timed (dedup'd duplicates
          excluded — an identical candidate was already timed). Includes completed timing windows
          refused as unusable; [timings_contended] identifies those verdicts. [mma_candidates > 0]
          with [mma_timed = 0] means the search never reached a timing window for a tensorized
          pipeline at all, the state gh-ocannl-521 recorded for every GPU backend: candidates are
          cheap to enumerate and were being rejected in bulk at candidate compile. *)
  model_scored : int;
      (** Sketch candidates the analytic cost model scored during the seed pre-filter
          (gh-ocannl-491); [0] when the pre-filter is off ([keep_fraction >= 1]) or nothing was
          scoreable (e.g. no envelope constants). *)
  model_pruned : int;
      (** Of [model_scored], the candidates dropped before compilation and timing. Candidates
          without model coverage are never counted here — they are always kept. *)
  bound_pruned : int;
      (** Candidates the measured-incumbent bound pruning skipped before compile (gh-ocannl-514
          phase 4b, config [autotune_bound_pruning]): their schedule-invariant roofline floor met
          the best measured time so far — an admissible fathom, so no pruned candidate could have
          won. Counted apart from [model_pruned] (the keep-fraction pre-filter). *)
  fissioned : bool;
      (** The winning candidate compiles as multiple fissioned kernels; [false] when nothing was
          timed. *)
  baseline_ms : float;
      (** The unscheduled serial baseline's measured time, or [infinity] when it was not dispatched:
          on a GPU backend an unparallelized candidate is never run (gh-ocannl-532 — the whole
          routine in one work-item, unbounded in cost and uninterruptible), so it has no measurement
          and cannot win. Also [infinity] when [baseline_declined] or [baseline_refusal] is
          [Some _]. *)
  default_ms : float option;
      (** The untuned default pipeline's measured time (gh-ocannl-552): the [config_thresholds]
          fissioned-preset seed reproduces {!Ir.Schedule.maybe_default_schedules} exactly, so this
          is the schedule the user gets without tuning — the reference [baseline_ms] cannot provide
          on GPU backends, where it is [infinity]. Attributed by digest, so it is present even when
          the seed deduplicated against an identical earlier candidate (the timed serial baseline
          included, on CPU backends whose config thresholds leave the code unparallelized). On a
          completed search with [default_ms = Some d], [best_ms <= d] by construction — the seed is
          in the pool — and the margin between them is the value tuning added (the question
          gh-ocannl-491 asks). The attribution honors the scheduling gates: with automatic
          scheduling inactive ({!Ir.Schedule.automatic_schedule_active}) the untuned default is the
          unscheduled serial form and this field reports the baseline's measurement (so [None] on
          GPU, where that form is never dispatched); with config [schedule_fission=false] no
          candidate reproduces the whole-routine config-thresholds default and this is [None]. Also
          [None] when the seed failed to compile, was refused as unparallelized on GPU
          (gh-ocannl-532), or on a cache hit whose entry predates this field or was written under a
          config that shaped a different default pipeline
          ({!Ir.Schedule.default_schedule_fingerprint} mismatch). On CUDA and HIP the recipes'
          untuned compile ships the seeded plan instead ({!Autotune_core.Make.seeded_default}),
          whose time is [seeded_ms]. *)
  seeded_ms : float option;
      (** The seeded untuned plan's measured time (gh-ocannl-1388): the step
          {!Autotune_core.Make.seeded_default} ships on CUDA and HIP, which the search seeds FIRST,
          so on a completed search with [seeded_ms = Some s], [best_ms <= s] by construction, and a
          search that timed only its first candidate crowned it. Attributed by digest, like
          [default_ms]. [None] where no plan was seeded (another backend, or a plan that is the
          default pipeline, whose time is [default_ms]), when its seed failed to compile or both its
          window and its one retry were refused, and on a cache hit (not stored). *)
  best_ms : float;
      (** The winner's measured time. In {!Searched_untimed}, {!Searched_budget_fallback} and
          {!Searched_replay_fallback}, this is [infinity] because the untuned default was returned
          unmeasured.

          It is a reading of {!timing_mode}, and which one is not recorded anywhere in the report or
          the cache entry, so a number carried across processes is only comparable to another taken
          under the same setting. Under the default [Queued] it is a per-launch steady-state time
          and can be compared with a batched per-kernel figure (up to the batch's residual ~1% of
          round trip). Under [Isolated] it is a lone dispatch's latency, kernel plus one submit/sync
          round trip: on gfx1151 that is a 26-105% inflation over the same candidate's steady-state
          cost at the gpt2_mini projection shapes, varying per candidate, and the number must NOT be
          read as a throughput figure (gh-ocannl-755). The same caution applies to [baseline_ms],
          [default_ms] and [mma_best_ms], which are the same instrument's readings; ratios between
          them are safe, since all four were taken under one setting within one search. *)
  best_spread : float option;
      (** The winning window's [spread] (gh-ocannl-1558): how noisy the measurement behind [best_ms]
          was. On a {!Cache_replay} report it is the storing search's, replayed from the entry as
          [best_ms] is. [None] for {!Searched_untimed}, {!Searched_budget_fallback},
          {!Searched_replay_fallback}, and a hit whose entry predates the field. *)
  timing : timing_mode;
      (** The {!timing_mode} every time in this report was measured under (gh-ocannl-755), including
          the times a [Cache_replay] carries: the objective is a cache-key component, so an entry
          this call could look up was measured under this call's objective. Never absent:
          {!Autotune_core.Make.tune} resolves the objective before it constructs any report, and
          {!Autotune_core.no_search_report} takes it as an argument for the same reason.

          It is here because nothing else records it. A consumer storing a [best_ms] in an artifact,
          or comparing one across processes, otherwise has to reconstruct the objective from ambient
          configuration — which a caller's explicit [?timing] need not match, and which a later
          reader of the artifact does not have at all. *)
  best_label : string;
      (** The crowned candidate's spec label — the same string the [autotune_log] lines carry (e.g.
          ["F_sketch[mma-gpu 16x32x32 simd32 ep @1a2b3c4d/5e6f7a8b]"]). ["baseline"] when no
          candidate beat the serial baseline, and [""] exactly when nothing was timed — including
          the states that time nothing by construction, which say so in [outcome] rather than
          through this string. Which candidate won is otherwise recoverable only by matching
          [best_ms] against the log's per-candidate times (gh-ocannl-546). *)
  best_tensorized : bool;
      (** The crowned schedule contains a [Schedule.Tensorize] — read off [best_schedule], so this
          is what the winner {e is}, not what its label promised. This is the fact a caller needs to
          state that a search's shipping artifact uses tensor cores; per-search [mma_timed] answers
          only whether one was measured.

          It says what the schedule {e asked for}. What the emission {e delivered} is
          [best_tensorization]; the two disagreeing is exactly the false "tensorized" timing. *)
  best_tensorization : Ir.C_syntax.tensorization option;
      (** How the crowned candidate's [Tile_mma] statements actually rendered (gh-ocannl-626), read
          off its compiled routine's [Context.routine.mma] rather than re-derived by bracketing the
          census global: [Tensorized] when at least one tensor-core / SIMD-register-tile emission
          happened, [Scalar_fallback] when every emitted [Tile_mma] declined to the lane-0 scalar
          path, [Not_requested] when codegen emitted no [Tile_mma] at all.

          [None] exactly when there is no crowned candidate to consult (nothing was timed, or the
          call never searched) — a report that consulted no census must not read as tensorized, so
          the absence is a distinct value and not a default of [Not_requested].

          Against [best_tensorized] this closes the reporting contract of gh-ocannl-545: a schedule
          that asked and got scalar code is [best_tensorized = true] with [Scalar_fallback], one
          that asked and emitted nothing is [best_tensorized = true] with [Not_requested], and a
          genuinely tensorized artifact is [best_tensorized = true] with [Tensorized]. *)
  best_mma_statements : int;
      (** [Tile_mma] statements the crowned candidate emitted, and of those, how many rendered as
          the lane-0 scalar fallback ([best_mma_scalar_fallbacks]). The pair keeps the reporting
          contract's distinction (gh-ocannl-545): [best_tensorized] with
          [best_mma_scalar_fallbacks > 0] is a schedule that carries a [Tensorize] and executes
          scalar code, and [best_tensorized] with [best_mma_statements = 0] is one that emitted no
          tensorized statement at all. A genuinely tensorized artifact is [best_tensorized] with
          [best_mma_statements > 0] and [best_mma_scalar_fallbacks = 0]. *)
  best_mma_scalar_fallbacks : int;
  mma_best_ms : float;
      (** The best {e timed} tensorized candidate's time, [infinity] when none was timed
          (gh-ocannl-546). Against [best_ms] this is the margin by which tensorization won or lost
          this search, which is the difference between "the tensorized pipeline is uncompetitive
          here" and "it lost inside measurement noise". Where this field carries a measurement at
          all — [Float.is_finite mma_best_ms], the only state in which comparing it to [best_ms] is
          meaningful — [best_tensorized] implies [mma_best_ms <= best_ms], the winner being a member
          of the population it minimizes over. An infinite [mma_best_ms] is the absence of a
          measurement and stands under any [best_tensorized]: a replay of an entry written before
          the field existed (see the cache paragraph below) reports a tensorized winner with a
          finite [best_ms] and no family time at all, and asserting the implication unconditionally
          would call that legacy replay inconsistent.

          It does {e not} imply equality, and neither does [not best_tensorized] imply
          [mma_best_ms >= best_ms] (gh-ocannl-716). A beam round is accepted only when it improves
          on the incumbent by at least [min_progress] (1%); a round that improves by less is
          rejected with the incumbent still crowned, yet its candidates were timed, so a tensorized
          one among them can have lowered [mma_best_ms] below [best_ms] by up to that band. And when
          the beam finals swapped the crown, a tensorized contender they ranked behind it can sit
          below [best_ms] by up to the finals' margin, [best_ms] being the crown's SEARCH reading
          ({!Autotune_core.finals_outranked}, gh-ocannl-1716). A winner admitted by
          [finals_playoff_extra] can exceed that gap and can also trail entries outside the ranked
          places in the search. Callers reading the margin as a profitability ratio
          ({!Autotune_core.family_profit_of_reports}) are unaffected — a ratio just under 1.0 means
          the family tied the winner inside the beam's own tolerance — but a caller asserting the
          strict inequality is asserting a coin toss, which is how it reached a CI failure.

          Its population is {e structural} — timed candidates whose schedule contains a
          [Schedule.Tensorize] — and therefore differs from [mma_timed]'s label-promised one, in
          both directions. A beam move can append a [Tensorize] to a saved or preset incumbent,
          producing a candidate that is tensorized while its label promises nothing (so it counts
          here and not in [mma_timed]); conversely a labeled candidate whose applied schedule
          carries no [Tensorize] counts in [mma_timed] and not here. Same choice as
          [best_tensorized], for the same reason: what shipped is a property of the schedule.

          On a cache hit it is the STORING search's measurement, exactly as [best_ms] and
          [baseline_ms] there are (gh-ocannl-579): this process timed nothing, but the counters are
          what describe this call, while the times describe the program — under a key regime that
          already makes those two replayable. Without that the flip chain's profitability term would
          rank the decision surface one way on the cold run that measured the family and the other
          way on every warm-cache run after it. [infinity] when the storing search timed no
          tensorized candidate, and for entries written before the field existed. *)
  best_grid : Ir.C_syntax.grid_summary option;
      (** The crowned candidate's Grid census (gh-ocannl-1702), read off its compiled routine's
          [Context.routine.grid] as [best_tensorization] is off [Context.routine.mma]: which of its
          outermost [Grid] loops rendered on the CPU pool, and for each of the others the rule that
          kept it serial (the per-chunk privatization cap [cc_grid_private_bytes_cap], the launch
          floor [cc_grid_min_updates], or a sharing rule). [None] exactly when there is no crowned
          candidate to consult. The pair to read is {!Autotune_core.schedule_asks_grid} of
          [best_schedule] (what the schedule asked) against {!Autotune_core.grid_rendered_serially}
          of this (what the renderer did): a crowned schedule asking for a [Grid] loop whose census
          records a serial one was timed with at least one serial Grid loop. On a cache hit it is
          the replay compile's census, which describes the routine this call returns. *)
  grid_serial_timed : grid_serial_candidate list;
      (** Every candidate this search ranked whose schedule asks for a [Grid] loop while its routine
          rendered one serially ({!grid_serial_candidate}), in timing order (gh-ocannl-1702). The
          serial loop computes the same values, so a decline is invisible in the readings; this is
          the per-candidate record. The [autotune_log] timing line shows
          {!Ir.C_syntax.grid_summary_string} from the same census and flags a serial Grid loop with
          [NOTE grid-serial], including loops introduced by presets or companions. A counter-like
          field: it describes this call, so a cache replay carries [[]]. Candidates whose window was
          refused, or that the budget or a hopeless reading cut, are not ranked and are not listed.
      *)
  best_schedule : Ir.Schedule_cache.saved_schedule;
      (** The winner's schedule; for a fissioned winner, the concatenation of the per-segment
          schedules (informational). Empty when nothing was timed. *)
  source_digest : string;
      (** The digest of the base lowering this call tuned (gh-ocannl-1022):
          {!Ir.Schedule_cache.digest} of the placement-aware canonical form the base compile
          captured inside its [lowered_transform], in the search's lineage ([timing_ctx] when one
          was given). It is the digest the call's schedule entry is stored and looked up under, and
          what [Train.tune_placements] records as a placement decision's [outcome_digest] — what the
          shipped search actually tuned, rather than what a re-lowering says it would have.

          Carried by every report the call emits once the capture has happened: completed searches,
          cache replays, dead searches, a search-less call's cache miss, and the pre-search failures
          that follow the base compile. [""] exactly when the call never reached a base lowering: a
          search-less call with no cache directory (which skips the base compile), and a failure
          before the base compile's transform ran (a failure after it, at codegen or link, carries
          the digest of the lowering it had captured). *)
  timing_identity : Ir.Backend_intf.timing_identity option;
      (** The concrete timing identity this call keyed its schedule cache under (gh-ocannl-2953):
          either read once from the backend in this search ({!Driver.timing_identity}), or threaded
          in by a caller such as [Train.tune_placements] that shares one read across its placement
          store and every arm, flip and replay search. [None] when the backend returned no concrete
          identity (e.g. a transient OS error in [Cc_backend.timing_identity]) or the call never
          reached cache identity resolution (a search-less call with no cache directory, or a
          pre-search failure before the base lowering completed). *)
  best_steps : (int * float) list;
      (** The best-so-far as a step function of the admitted timings (gh-ocannl-1110): [(n, ms)]
          says the search's best became [ms] at its [n]-th admitted timing (the dispatched baseline
          is the first), ascending in [n] and descending in [ms], so {!Autotune_core.best_after}
          reads the best at any depth. What [Train.tune_placements]' flip chain abandons a hopeless
          flip against. A {!Cache_replay} carries the storing search's steps, like its times, when
          that search had this call's shape ({!Ir.Schedule_cache.type-trajectory}); empty when
          nothing was timed, for an entry older than the field, and for one stored under another
          shape. *)
  compile_cost : Ir.Compile_cost.t;
      (** The compiles this call made before delivering this report -- the baseline's, each
          candidate attempt's, a cache replay's, the winner's and any untuned fallback's -- summed
          by phase (gh-ocannl-1314), each as one {!compile_record} reports it. A deferred call's
          ({!Autotune_core.Make.tune_deferred}) shipping compile runs after the report and is in its
          own {!compile_record} only. Unlike the times above, it describes this call even on a
          {!Cache_replay}. [kernels_compiled < kernels] when the backend reused compiled kernels
          ([hip_kernel_cache_mib]). *)
}

(** {1 The untuned defaults: placement, the model and the seeded plan} *)

(** Provenance of an advisory per-format MMA peak resolved by {!Autotune_core.mma_peak_leg}
    (gh-ocannl-1092). *)
type mma_peak_source =
  | Mma_peak_config of string  (** Per-format config override key (e.g. ["model_peak_mma_f16"]). *)
  | Mma_peak_backend of Ir.Backend_intf.mma_peak_provenance
      (** Backend advisory class constant with its {!Ir.Backend_intf.type-mma_peak_provenance}. *)
  | Mma_peak_scalar_alu of [ `Config | `Backend ]
      (** Stated shader-ALU rule ({!Ir.Backend_intf.reporting_limits.mma_uses_scalar_peak}, Apple
          Silicon Metal): tensorized kernels map to the scalar [peak_flops] ceiling, carrying
          whether that scalar ceiling came from [`Config] or [`Backend]. *)
[@@deriving sexp_of]

(** Outcome of resolving an advisory per-format MMA peak in {!Autotune_core.mma_peak_leg}
    (gh-ocannl-1092). Config parse/finiteness errors and accumulator mismatches return
    {!Mma_peak_unavailable} rather than raising, so reporting never discards a completed benchmark
    measurement. *)
type mma_peak_result = Mma_peak_found of float * mma_peak_source | Mma_peak_unavailable of string
[@@deriving sexp_of]

type family_profit =
  | Unmeasured
      (** No completed search timed a tensorized candidate ([mma_best_ms] infinite), so nothing is
          known about the family's speed here — including the gh-ocannl-521 state (many seeded, none
          surviving candidate compile), which is a fact about candidate compilation, not about the
          family. Read from [mma_best_ms] rather than [mma_timed]: the latter counts LABEL-promised
          candidates, and a beam-appended [Tensorize] on a saved incumbent measures the family
          without promising it in a label. *)
  | Pays of float
      (** The best timed tensorized candidate ([mma_best_ms], structural rather than label-keyed)
          was within the profit margin of the search's best, at this ratio of it ([<= 1.] when the
          family won outright). *)
  | Loses of float
      (** It lost by more than the margin, at this ratio of the search's best. On gh-514's metal/f16
          [mlp_wide] cell the ratio is ~12 (mma_best 79-92 ms against 7.5 ms). *)

type abandon_rule = {
  incumbent_steps : (int * float) list;  (** The incumbent search's {!report.best_steps}. *)
  trailing_ratio : float;  (** See {!Autotune_core.flip_abandon_ratio}. *)
}

type placement_surface = {
  ps_candidates : Ir.Low_level.flip_candidate list;
      (** Deduplicated, ranked per {!Autotune_core.rank_flip_candidates} under config
          [tune_flip_ordering]: one candidate per node, its alternatives in rank order, none of them
          refused. *)
  ps_ordering : [ `Cost | `Enablement ];
      (** The ordering [ps_candidates] actually came out in — with [tune_flip_ordering=profitable]
          (the default) this is where the measured evidence landed, so a log line or a test can say
          which prior ranked the surface rather than which one was configured. *)
  ps_profit : family_profit option;
      (** The evidence that decided [ps_ordering], and [None] when the configured ordering is
          unconditional ([cost] or [enablement]) and no evidence was consulted — which is also why
          such a run never reads [tune_flip_profit_margin] and cannot fail on a malformed one. *)
  ps_enablement : Set.M(Ir.Tnode).t;
  ps_disablement : Set.M(Ir.Tnode).t;
  ps_floor_ms : materialized:Ir.Tnode.t list -> float option;
      (** The roofline floor (ms) of a partial placement vector: every completion in which
          [materialized] holds costs at least this much — {!Ir.Cost_model.completion_floor} on the
          all-materialized specialization with the other candidates' placements open, under the same
          envelope constants as {!Autotune_core.model_score}. Monotone in [materialized]
          (commitments only narrow [open_placement]), so it is a sound branch-and-bound fathom: in
          the tuned regime, a flip whose floor meets the best {e measured} time cannot win and is
          skipped without spending budget (the admissible direction — the bound already exceeds the
          incumbent's measurement). [None] when no envelope constant is present, or when
          {!Autotune_core.placement_floor_withheld}. *)
  ps_twin_identity :
    node_tag:(Ir.Tnode.t -> string option) ->
    chain:(Ir.Tnode.t -> Ir.Tnode.Search_request.t option) ->
    Ir.Low_level.flip_candidate ->
    Ir.Low_level.flip_alternative ->
    string option;
      (** gh-ocannl-1274: the structural-twin identity of one alternative of a candidate on this
          surface, given the readings the flip chain has committed so far ([chain], [None] for an
          undecided node). [Train.tune_placements] skips an alternative whose identity matches one
          already measured and lost in the same chain, without a budget slot.

          What equal identities claim is a stated list, not "everything the flip's outcome depends
          on", which no local reading can be. The neighbourhood is every top-level statement of the
          raw program that sets or reads the flipped node, closed over the statement-level locals it
          reads (a top-level statement defining one joins it), rendered with fresh-name
          normalization ({!Ir.Schedule_cache.canonicalize_code}): per node its dims, precision and
          constancy, the placement the lineage brought, the placement the specialization decided,
          the chain's reading of it, the caller's [node_tag] (the flip chain tags its timing
          lineage, since the flips are measured there; [None] from it refuses, as for an inherited
          computation in that lineage), observability (an observable buffer is never aliased), the
          surface's enablement classes and the compile-time bounds candidate; then the flipped
          node's mark, its default and target readings, recompute cost and whether it is modeled.

          [None] — never a twin — where the rendering cannot be the flip's whole local reading: an
          incomplete rendering; a raw program holding an opaque construct anywhere (a
          [Staged_compilation] touches no node the neighbourhood filter can see); a flipped node no
          statement here assigns; a rendered node with a computation an earlier routine of the
          lineage stored ([Context.inherits_computation]), whose replayed prefix the source does not
          show; a local read that no statement defines. Out by design: whole-routine context (where
          the neighbourhood sits, hence live ranges — per-layer twins differ in exactly that), and
          anything a farther node contributes except through the recompute cost. A false twin costs
          one unmeasured flip, never a wrong value. *)
}
(** The placement decision surface prepared for search (gh-ocannl-514): the per-node
    inline/materialize levels of the joint placement x sketch x fission space. *)

type model_choice = {
  mc_label : string;
      (** ["default"], ["seeded"] (the seeded untuned plan, on CUDA and HIP), or the winning
          candidate's spec label (matching the [autotune_log] labels). *)
  mc_model_ms : float option;
      (** The applied winner's roofline lower bound in ms ({!Ir.Cost_model.analyze}'s counts) — not
          a runtime prediction; [None] when selection did not run. *)
  mc_rank_ms : float option;
      (** The winner's ranking score in ms ({!Ir.Cost_model.ranking_seconds_of}, gh-ocannl-1253),
          the quantity the pick minimizes; at least [mc_model_ms], and [None] exactly when it is. *)
  mc_scored : int;
      (** Model evaluations that produced a score (the default pipeline included; the fissioned flow
          also scores per segment). *)
  mc_skipped : int;  (** Model evaluations without coverage, excluded from the ranking. *)
  mc_rejected : int;
      (** Candidates excluded from the ranking because their scheduled form fails
          {!Ir.Low_level.validate_parallel}: the model cannot see that a schedule will not compile,
          and rates the tensorized families best, so on a backend where those are unbuildable it
          used to crown one and then degrade to the default (gh-ocannl-522). *)
  mc_excluded : int;
      (** Sketch candidates kept out of the ranking where the model starts from the seeded plan
          (CUDA and HIP, seeding on) and the admission policy excludes their schedule form
          (gh-ocannl-1253, gh-ocannl-1663), or refused by the caller's [admit] on any backend
          (gh-ocannl-3209). A leaf excluded here is never scored. *)
  mc_placement_rank_ms : float option;
      (** The ranking score in ms the placement pre-search (config [model_default_placements]) gave
          the leaf it won with -- the picked placements', or the default placements' where no flip
          beat them -- [None] where it ran no search or scored none, and where
          {!Autotune_core.Make.model_default}'s compile abandoned the pick. Where the compile's own
          selection ran on that leaf it is [mc_rank_ms]: the search ranks the lowering the compile
          prepares (gh-ocannl-1878). *)
}

type model_target = {
  mt_facts : Ir.Backend_intf.backend_facts;
      (** Whether the target binds a hardware grid, runs a host pool, seeds its untuned default,
          blends selects: what {!Autotune_core.model_seeding}, the default annotator and the
          lowering read. *)
  mt_limits : Ir.Backend_intf.hardware_limits;
      (** The rated ceilings the envelope and the ranking price at, the matrix unit, the workgroup
          limits. *)
  mt_capabilities : Ir.Backend_intf.codegen_capabilities;
      (** The accumulator residency and the codegen facts scoring reads. *)
}
(** The target {!Autotune_core.Make.model_explain} and {!Autotune_core.Make.model_pick} judge for,
    in place of the context's (gh-ocannl-1780): what a host without the device reads of another
    backend's model decision, the premise of a GPU-gated claim checked on cc. A record threaded
    through [?target], not driver members, because only the decision-only entry points may take it:
    a driver overriding these would also redirect every compile of its instance, and a GPU-scheduled
    pick would be compiled by the context's own backend. The lowering takes the target's facts and
    limits ([Context.lowered_for_decisions]); the optimize context and placements stay the
    context's. *)

type seeded_choice = {
  sd_seeded : (int * sketch_params) list;
      (** Per seeded segment, in order: its first unit and the parameters seeded into it. Empty when
          nothing was seeded. *)
  sd_sunk : (int * int) list;
      (** Per unseeded segment whose accumulations' reduction loops were sunk below their write
          loops ({!Autotune_core.reduction_sink}, gh-ocannl-1348), in order: its first unit and the
          number of [Swap]s. *)
  sd_refined : int;
      (** Default segments replaced by finer [arity_cuts] segments
          ({!Autotune_core.refine_segments}, gh-ocannl-1413): every default segment of each block
          whose finer segments seed more than its default ones -- an unseeded segment one of whose
          pieces seeds, a seeded one whose other product sites seed once cut apart, or a run of
          segments whose finer cuts move a boundary. *)
  sd_split : (Ir.Tnode.t * int) list;
      (** The reductions split before segmentation (gh-ocannl-1325), in detection order: each
          accumulated node and its block count. Empty when nothing was split. *)
  sd_fell_back : bool;
      (** The seeded pipeline failed to compile with a classified rejection and the routine was
          recompiled on the default pipeline. *)
}
(** What {!Autotune_core.Make.seeded_default} did to one compile. *)

(** Which segments {!Autotune_core.Make.seeded_default} seeds (gh-ocannl-1253). *)

type seed_gate =
  | Min_reduction of int
      (** gh-ocannl-1324's threshold: a site whose reduction extent (see
          {!Autotune_core.seeded_params}) is at least this; [0] disables the seeding. *)
  | Ranked of Ir.Cost_model.preset_rates
      (** The [auto] gate: a segment whose {!Autotune_core.seeded_params} sketch the ranking score
          ({!Ir.Cost_model.ranking_seconds_of}) puts strictly below the default preset of the same
          segment, scored alone under these {!Ir.Cost_model.preset_rates} (with
          {!Ir.Cost_model.preset_rates.copy_rate} pricing both staged copies and direct global
          operand reads on either schedule, gh-ocannl-2279; [None] omits that term and uses
          continuous launch fill). The rates that only order candidates ({!Ir.Cost_model.rates}'
          [idle_rate], [shared_rate], [sync_rate]) are not the gate's: preset admission prices none
          of them, and delivery-mode candidate ordering reads them from [limits] and config. The
          geometry and the numerics-preserving candidate set are {!Autotune_core.seeded_params}'
          either way. *)

(** What the seeded plan does with one segment (gh-ocannl-1388). *)

type seeded_segment =
  | Seeded_preset  (** The default preset, as the default pipeline schedules the segment. *)
  | Seeded_sketch of { digest : string; params : sketch_params }
      (** The scalar blocktile sketch [params] ({!Autotune_core.seeded_params}), for the segment
          whose structural digest ([Schedule_cache.canonicalize ~with_placements:false]) is
          [digest]. *)
  | Seeded_sunk of { digest : string; swaps : int }
      (** {!Autotune_core.reduction_sink}'s [swaps] interchanges, then the default preset, likewise
          matched. *)

type seeded_memo = Seeded_memo.t
(** The per-segment decisions several derivations of one search share (gh-ocannl-1697): each
    distinct segment code's seed and sink, as one derivation decides them. Sound across derivations
    under one gate, limits and settings: a decision is a function of the segment's code. *)

type seeded_start = {
  decide : Ir.Low_level.optimized -> sketch_params option;
      (** The plan's per-segment decision: the sketch its gate admits on a segment, probed and
          validated there, or [None] for the preset. *)
  gate_tag : string;  (** The gate it reads, rendered for the search shape. *)
  rederive : seeded_memo -> (sr_site * int) list -> Ir.Low_level.optimized -> seeded_plan option;
      (** The plan's whole derivation over another split (gh-ocannl-1697):
          {!Autotune_core.seeded_resplit}. *)
}
(** The seeded plan's decision rule, for {!Autotune_core.Make.tune}'s staffed start (gh-ocannl-1138,
    config [autotune_staffed_singles]), which applies it to the search's own segments: the plan's
    recorded decisions are taken on the split routine under the untuned segmentation and match no
    search key. Carried in the plan so that the device readings the gate rests on reach
    {!Autotune_core.Make.tune} only through {!val-seeded_plan}. *)

and seeded_plan = {
  sp_split : (sr_site * int) list;
      (** The reductions split whole-routine before segmenting
          ({!Autotune_core.seeded_split_sites}). *)
  sp_segments : (Ir.Schedule.segmentation * seeded_segment list) option;
      (** The segmentation of the split routine and one decision per segment, by position; [None]:
          the default pipeline's own segments. *)
  sp_refined : int;
      (** Default segments replaced by their finer [arity_cuts] pieces
          ({!Autotune_core.refine_segments}: a block takes its pieces where more of them seed). *)
  sp_start : seeded_start option;
      (** The plan's decision rule, as {!val-seeded_plan} derives it; [None] in the plans the
          untuned compile builds for itself. *)
}
(** The seeded untuned plan as a replayable value (gh-ocannl-1388): what
    {!Autotune_core.Make.seeded_default} decides for one lowering. {!Autotune_core.Make.tune}
    derives it on its base lowering and seeds it as its FIRST candidate, replayed the way the
    untuned compile replays it, so the step the recipes ship untuned is the search's floor by
    construction (where {!Autotune_core.Make.untuned_compile} is
    {!Autotune_core.Make.seeded_default}, i.e. without [model_default_schedule=true]);
    gh-ocannl-1138 extends it from there. *)

(** {1 What the model sees: explanations} *)

type explain_kernel = {
  ek_compute_ms : float option;
  ek_memory_ms : float option;
      (** The kernel's two legs, as {!Ir.Cost_model.ranking_legs_of} prices them under the
          configuration in force: its ranking score is the larger. *)
  ek_transactions : float;
  ek_transactions_uncovered : int;
      (** gh-ocannl-1600: the kernel's excess memory transactions (32-byte sectors) as the compute
          leg divides them by the transaction rate ({!Ir.Cost_model.filled} over its [tx_excess]:
          over each context's fill), counted whether or not a rate prices them (0 without a lane
          width), and how many global accesses were estimated rather than counted. *)
  ek_transactions_by_sector : (int * float) list;
      (** The same at 64- and 128-byte sectors: whether the counting unit changes an ordering. *)
  ek_workgroup_bytes : int;
  ek_block_threads : int;
      (** The kernel's static workgroup-shared bytes and its launch block's threads. *)
  ek_occupancy : float;
      (** Its occupancy as the compute leg divides by it ({!Ir.Cost_model.val-occupancy}; 1 where
          the score reads none). *)
  ek_staged_bytes : float;
      (** gh-ocannl-1821: its operand staging copies' bytes as the compute leg divides them by the
          staged-copy rate ({!Ir.Cost_model.filled}: over each context's fill), 0 where no rate
          prices them. The leg adds them over the rate before the occupancy divides it, so a listing
          scored at rate [L] re-scores at [R] by adding [stg * (1/R - 1/L) / occ] to [c] (the launch
          tail stays on at both). *)
  ek_idle_bytes : float;
      (** gh-ocannl-2280: its partition-guarded workgroup idle bytes
          ({!Ir.Cost_model.type-operand_census}'s [oc_idle]) as the compute leg divides them by the
          staged-idle rate ({!Ir.Cost_model.filled}), counted whether or not a rate prices them. A
          listing scored at rate [L] (none: [1/L = 0]) re-scores at [R] by adding
          [idl * (1/R - 1/L) / occ] to [c]. *)
  ek_shared_loads : float;
      (** gh-ocannl-2262: its shared loads beyond the calibration tile's reuse
          ({!Ir.Cost_model.excess_shared_loads}) as the compute leg divides them by the shared-load
          rate ({!Ir.Cost_model.filled}), counted whether or not a rate prices them. A listing
          scored at rate [L] (none: [1/L = 0]) re-scores at [R] by adding [shl * (1/R - 1/L) / occ]
          to [c]. *)
  ek_barriers : float;
      (** gh-ocannl-2516: its explicit workgroup thread-barriers
          ({!Ir.Cost_model.type-operand_census}'s [oc_barriers]) as the compute leg divides them by
          the barrier rate ({!Ir.Cost_model.filled}), counted whether or not a rate prices them. A
          listing scored at rate [L] (none: [1/L = 0]) re-scores at [R] by adding
          [bar * (1/R - 1/L) / occ] to [c]. *)
}
(** One kernel of an explained candidate: what [benchmarks/gh1442_agreement.py --fit-txn] re-scores
    offline, the candidate's score being the sum over its kernels of the larger leg. *)

type explain = {
  ex_floor_ms : float option;
      (** The candidate's roofline lower bound ({!Ir.Cost_model.analyze}'s counts), as
          [mc_model_ms]. *)
  ex_rank_ms : float option;
      (** Its ranking score ({!Ir.Cost_model.ranking_seconds_of}), the quantity
          {!Autotune_core.Make.model_default} minimizes: per kernel the larger of the two legs
          below, summed. *)
  ex_compute_ms : float option;  (** The compute leg, summed over the kernels. *)
  ex_memory_ms : float option;
      (** The two-tier memory leg ({!Ir.Cost_model.ranking_legs_of}), summed over the kernels. *)
  ex_spilled : bool option;
      (** Some kernel's working set exceeds the cache capacity; [None] where the ranking score was
          not computed (no envelope constants, or an opaque kernel). *)
  ex_fills : float list option;
      (** Per kernel, in launch order, its scalar launch fill ({!Ir.Cost_model.launch_fill}; 1.
          without a fill model, gh-ocannl-1479): a diagnostic of the compute leg, which sums per
          parallel context rather than dividing by it. [None] where [ex_spilled] is. *)
  ex_mma_work : float list option;
  ex_device_gathers : float list option;
      (** gh-ocannl-1495: per kernel, the accepted tile-MMA work (operations) and the per-lane
          device gathers as the compute leg divides them by the tile-MMA and device-gather rates
          ({!Ir.Cost_model.ranking_mma_terms}: over the [Tile_mma] contexts' fill). What
          [benchmarks/gh1442_agreement.py --fit-mma] fits the two rates from. [None] where
          [ex_spilled] is. *)
  ex_kernels : explain_kernel list option;
      (** Per kernel, in launch order (gh-ocannl-1600). [None] where [ex_spilled] is. *)
  ex_operand_loads : Ir.Cost_model.load_count;
      (** Tile-MMA operand load instructions under the backend's load rule
          ({!Autotune_core.model_operand_loads}), over all the candidate's kernels
          ({!Ir.Cost_model.combine_load_counts}: [Undescribed] if any kernel is): not a price, the
          count {!Autotune_core.Make.model_default}'s family search breaks exact score ties with
          (gh-ocannl-1254). *)
  ex_admitted : bool;
      (** Whether the candidate passes {!Autotune_core.Make.model_default}'s admission policy,
          assuming the branch is ranked. The incumbent always passes. *)
  ex_anchor : bool;
      (** Whether this sketch leaf is the one {!Autotune_core.Make.model_default} anchors the walk
          at (gh-ocannl-1477): the best-ranked of the seeded plan's own sketches on the program --
          the parameters the plan applied ([sd_seeded]) to the units the program covers, applied to
          it as leaves are. A leaf must rank strictly below it, as below the incumbent, to be
          picked. At most one per walk, and only where the model starts from a seeded plan that
          seeds there; listed after the walk's leaves when they do not include it. *)
}
(** All times in ms; the score fields are [None] without envelope constants or model coverage. *)

type segment_explain = {
  xs_segment : string;
      (** The segment's key tag ([<digest prefix>:u<first units>]), as {!Autotune_core.Make.tune}'s
          per-segment sketch labels ([F_sketch[...]]) and {!Autotune_core.Make.model_default}'s pick
          name it. *)
  xs_candidates : (string * explain) list;
      (** ["preset"] first -- the segment under the search's preset ({!Autotune_core.segment_preset}
          at [`Search], gh-ocannl-1512), one of the two prices its sketches must strictly beat (see
          {!field-xs_configured}), as must they the segment's [ex_anchor] leaf where there is one --
          then every sketch leaf {!Autotune_core.Make.model_default}'s family search visits on the
          segment, in visiting order, each labeled [<sketch parameters> @<key tag>] as an [F_sketch]
          label renders its entries ({!Autotune_core.sketch_params_label}). *)
  xs_configured : explain option;
      (** The segment under the CONFIGURED preset ({!Autotune_core.segment_preset} at [`Config],
          gh-ocannl-1633): what {!Autotune_core.Make.model_default}'s substitution ships on a
          segment it leaves unsketched. The other price (gh-ocannl-1687): a sketch enters a
          substitution only by strictly beating the lower of ["preset"]'s and this row's ranking
          scores (and the segment's anchor, where lower) -- one that beats only the search's preset
          would make the shipped pipeline worse than leaving the segment out. [None] where the
          preset fails to apply; then, as where this row has no score, the segment forms no strict
          entry (its anchor may still stand). *)
}

type explanation = {
  x_routine : (string * explain) list;
      (** The whole-routine candidates: the incumbent first -- ["seeded"] where
          {!Autotune_core.Make.model_default} starts from the seeded plan (CUDA and HIP under the
          seeded settings), else ["default"], the untuned default pipeline -- then every
          whole-routine sketch leaf of the program it searches (the seeded plan's split prelude
          included), labeled as {!Autotune_core.Make.tune}'s [autotune_log] labels them
          ([W_sketch[...]]), in the family search's visiting order. *)
  x_segments : segment_explain list;
      (** One entry per keyed segment of the per-segment substitution
          {!Autotune_core.Make.model_default} ranks beside the whole-routine candidates
          (gh-ocannl-1438), in segment order: the search's fold-zeros fission segmentation of the
          searched program ({!Autotune_core.sketch_segmentation} at [`Search], gh-ocannl-1512),
          keyed as {!Autotune_core.Make.tune}'s per-segment candidates key it. Empty where
          {!Autotune_core.Make.model_default} makes no per-segment substitution: fission splits
          nothing and exposes no changed lowering, or the segmentation declines. *)
}

(** {1 The timing instrument} *)

type hopeless = {
  hopeless_ms : float;  (** The cut window's minimum [per_launch_ms]. *)
  hopeless_threshold_ms : float;
      (** {!Autotune_core.hopeless_ratio} times the reference it was cut against. *)
  hopeless_samples : int;  (** How many samples the window had taken when it was cut. *)
}
(** A timing window cut as hopeless (gh-ocannl-1527), see {!Autotune_core.hopeless_window}. *)

(** How a timing call turns a dispersed window into a verdict (gh-ocannl-1558). [Refuse_dispersed]
    is the dispersion-only rule. [Attribute_dispersion] refuses a dispersed window only when the
    host-load signal ({!Autotune_core.host_load_reading}) over it shows a co-tenant. *)

type dispersion_policy = Refuse_dispersed | Attribute_dispersion

(** The branch of a CUDA/HIP {!Queued} calibration that started a batch probe. The longest path
    {!Autotune_core.queue_calibration_max_probes} counts is one provisional probe, four validations,
    a confirmation, its stall retry, a sampled shallower crossing and the rescue. *)

type calibration_probe_role =
  | Provisional_probe  (** At the depth the synchronized singles' estimate provisionally picks. *)
  | Validation_probe  (** At a depth an affine fit projected, checked against its base. *)
  | Confirmation_probe
      (** One step deeper than a target-sized batch, the depth-separated confirmation. *)
  | Stall_retry_probe
      (** The confirmation repeated once at the same depth, after it read as a stall. *)
  | Crossing_probe  (** At a fit's target crossing, below a measured over-target batch. *)
  | Rescue_probe
      (** At {!Autotune_core.rescue_depth}, to try a shallower batch when calibration settles at
          depth 1 and the singles owed batching. Charged to no budget. *)

type calibration_probe = {
  role : calibration_probe_role;
  depth : int;
  runs : int;
      (** The minima taken: {!Autotune_core.queue_batch_probe_runs}, or as few as three over-target.
      *)
  wall_ms : float;
      (** The probe's summed wall over its finite positive batches: what it charged to
          {!Autotune_core.queue_calibration_wall_ms}. *)
  min_ms : float;  (** The minimum batch wall, the probe's reading. *)
}
(** One batch probe of a calibration, as it ended. *)

(** What one affine fit of a CUDA/HIP {!Queued} calibration concluded about its pair of batch
    minima: which branch of the refinement produced the depth it returned. *)

type fit_verdict =
  | Fit_unordered  (** The probe was not deeper than the base: no slope, a doubled retry. *)
  | Fit_unreadable  (** A reading was not finite and positive: a doubled retry. *)
  | Fit_nonpositive_marginal  (** The slope was not positive: unresolved, a doubled retry. *)
  | Fit_negative_fixed
      (** The fixed term was more negative than the noise tolerance allows: unresolved. *)
  | Fit_fixed_dominated
      (** The fixed term alone fills the target: a depth carrying one target of marginal work. *)
  | Fit_base_crossing  (** The base is the fit's first target crossing and is kept. *)
  | Fit_boundary_floor
      (** The crossing is shallower than the measured depth-2 base, which is kept anyway: singles
          owed a batch, the fixed term is below the target and the marginal work fits it
          (gh-ocannl-1184). *)
  | Fit_shallower_crossing  (** The crossing, shallower than an over-target base. *)
  | Fit_deeper_crossing
      (** The crossing, deeper than an under-target base (an unmeasured depth). *)

type affine_fit = {
  base_depth : int;
  probe_depth : int;
  fixed_ms : float;  (** The fitted synchronization term; [nan] when no slope was resolved. *)
  marginal_ms : float;  (** The fitted per-launch term; [nan] when the readings gave no slope. *)
  verdict : fit_verdict;
}
(** One affine fit of a calibration, as the refinement computed it. *)

type batch_decision = {
  phase : string option;
      (** The caller's [phase]: for a {!Autotune_core.Make.tune} candidate, the search phase as its
          [autotune_progress] lines name it ([seeds], [recombine], [playoff] for the composite
          playoff of gh-ocannl-1166, or [round<k>]), or [finals] for a beam-finals re-timing
          (gh-ocannl-1635); [None] for the baseline, the untuned control and any other caller.
          Carried by the call, not read from shared state, so concurrent searches never label each
          other's decisions. *)
  timing : timing_mode;
  depth : int;  (** The depth the call settled on and its timed window ran at. *)
  cap : int;  (** The call's [queue_depth_cap]. *)
  target_ms : float;  (** {!Autotune_core.queued_batch_ms}. *)
  estimated_wall_ms : float option;
      (** The CUDA/HIP calibration's whole-batch wall estimate at [depth], [nan] when unresolved;
          [None] under {!Isolated} and the cc/Metal policy. *)
  settle : batch_settle;
  fit : affine_fit option;  (** The calibration's latest affine fit, if it made one. *)
  cap_directed_probes : int;
      (** Validation probes whose depth a fit wanting the unmeasured cap directed: measured
          doublings toward the cap (gh-ocannl-1144), as against ordinary affine projections. *)
  bounded_from : int option;
      (** The depth the exit chose, when {!Autotune_core.queue_depth_projection_factor} times the
          deepest probe bounded it (gh-ocannl-1100). *)
  fallback_from : int option;
      (** The depth before the wall-bounded fallback shortened an unresolved outcome
          (gh-ocannl-1096). *)
  rescue : (int * float) option;
      (** The rescue probe's depth and minimum, when one ran (gh-ocannl-1098). If its reading fits
          the target, calibration settles at that depth. *)
  probes : int;  (** Batch probes started, against {!Autotune_core.queue_calibration_max_probes}. *)
  probe_wall_ms : float;
      (** Their summed wall, against {!Autotune_core.queue_calibration_wall_ms}. *)
  budget_spent : bool;  (** Whether that budget was spent when the calibration ended. *)
}
(** One timing call's depth decision, from the policy's own metadata: complete when the calibration
    ends, before the timed window has a verdict ({!type-window_verdict}). *)

type window_verdict = {
  admission : batch_admission;
  retried : bool;  (** Whether a contended first window was discarded for one fresh retry. *)
  host_load : Utils.Host_load.verdict option;
      (** The host-load verdict over the returned window under {!Attribute_dispersion}
          (gh-ocannl-1558), [None] under {!Refuse_dispersed}. Its span covers exactly the window's
          samples: it opens before the calibration's first single for a depth-1 window resuming
          those singles, and just before the first batch of a fresh window (any other depth,
          {!Isolated}, a retry), so calibration time never dilutes it. For a dispersed window
          shorter than {!Utils.Host_load.min_span_s} the closing reading waits out the remainder. *)
}
(** What one timing call concluded about the window it returned. *)

type timed_window = {
  samples : int;
      (** The window's batches, counted by the timed loop itself rather than restated from its
          result, so a test can hold the two against each other. *)
  reused : int;
      (** How many of [samples] the loop did not dispatch itself: a {!Queued} call that settles at
          depth 1 resumes the calibration's synchronized singles as its window (gh-ocannl-1074), and
          those launches are already counted in [calibration_launches], so the loop's own launches
          are [depth * (samples - reused)]. 0 at every other depth and under {!Isolated}. *)
  wall_ms : float;  (** The window's summed batch wall. *)
  median_wall_ms : float;
      (** The median of the same batch walls. A bound that must hold whenever the contention claim
          is not bypassed belongs on it rather than on the mean: {!Autotune_core.window_result}
          declares [contended] on a majority of the window exceeding twice its floor, and a median
          is unmoved by a stalled minority while one long batch moves a mean without limit. *)
  spread : float;  (** The window's {!timing_result.spread}, from the same samples. *)
}
(** A window of {!Autotune_core.Make.time_routine}'s timed loop (gh-ocannl-994): the window a
    reading is a minimum over, and so the one a bound on that reading belongs against. The whole
    call's wall also holds the warmup and the calibration's synchronized singles, which on a backend
    whose host round trip is two orders of magnitude above an amortized launch are a comparable
    share of the call to every timed dispatch put together, so a whole-call mean is diluted by
    construction. *)

type timing_call = {
  call_label : string option;
      (** The candidate label, [baseline], or the routine name when no label was supplied. [None]
          for a synthetic calibration without a routine. *)
  decision : batch_decision;  (** The calibration's depth decision. *)
  window_verdict : window_verdict;  (** The admission verdict on [window]. *)
  tagged : bool;
      (** Whether the call ran with [~tag_failures:true] — a search's baseline or candidate, whose
          pre-dispatch validation fired {!Autotune_core.on_candidate_preflight}. The diagnostic
          untuned control is untagged. *)
  calibration_singles : int;
      (** The calibration's synchronized single launches (each its own depth-1 batch); 0 under
          {!Isolated}. *)
  calibration_launches : int;
      (** Every launch the calibration dispatched: the singles plus [runs * depth] per probe. *)
  calibration_probes : calibration_probe list;
      (** The CUDA/HIP calibration's batch probes in dispatch order (gh-ocannl-1119); empty for the
          cc/Metal policy and {!Isolated}. *)
  discarded_window : timed_window option;
      (** A contention-refused first window discarded for one fresh retry (Metal queued timing,
          gh-ocannl-1060): its batches were dispatched at [decision.depth], but it is not a
          candidate refusal and the reading is [window]'s alone. *)
  window : timed_window;  (** The window the returned reading was taken over. *)
  setup_ms : float;
      (** Wall from the call's start to the depth decision: for {!Autotune_core.Make.time_routine},
          the pre-dispatch validation, the warmup and the calibration. *)
  timed_ms : float;
      (** Wall from the depth decision to the record: the timed loop, a discarded window included.
      *)
  timing_phase : Ir.Hip_timing_phase.probe_event option;
      (** The pre-warmup HIP queue reading or the reason preparation was unavailable. [None] when no
          probe is needed. Published at call return so observers stay outside [setup_ms] and the
          aligned queue window. *)
  finals : bool;
      (** Whether the window re-timed a finals contender -- the beam finals', the composite
          playoff's or a staffed join's. The search phase says so only for the beam's, and the label
          need not repeat the one the contender was first timed under. *)
}
(** Everything one timing call did, reported once as it returns (gh-ocannl-1263): replaces the
    separate seams that fired at the depth decision, at each probe, at a retry and at the window,
    which consumers had to stitch together by arrival order. The launches the call dispatched are
    [1 + calibration_launches + depth * (samples - reused)] summed over [window] and
    [discarded_window] (the 1 is {!Autotune_core.Make.time_routine}'s warmup;
    {!Autotune_core.calibrate_and_time_with_retry_observer} has none). *)

type compile_record = {
  compile_routine : string;
  compile_stage : string;
      (** [candidate] for a search attempt; otherwise the progress stage the compile ran in:
          [base_compile], [cache_replay], [baseline_compile], [untuned_default_compile],
          [untuned_control], [winner_compile]. *)
  compile_attempt : string;  (** The candidate's label; [baseline] for the base stage. *)
  compile_verdict : string;
      (** [compiled] (it reached link), [lowered] (the base stage, which only lowers), [dedup] (a
          candidate the search already compiled, answered before codegen), [refused] (the typed
          [Not_dispatched] refusal before codegen), [failed] (any other failure, or an exception).
      *)
  compile_wall_s : float;  (** The whole compile's host wall, link included. *)
  compile_cost : Ir.Compile_cost.t;  (** Its phases, which sum to at most [compile_wall_s]. *)
}
(** One compile a {!Autotune_core.Make.tune} call made, and what it cost (gh-ocannl-1314): written
    to the progress stream as a [compiled] event, onto [autotune_log], into {!report.compile_cost},
    and to the observers of {!Autotune_core.install_compile_observer}. A host wall-clock reading,
    not a timing claim; it is never part of a candidate's measured time. *)

type completed_calibration = {
  completed_decision : batch_decision;  (** As {!timing_call}'s [decision]. *)
  completed_probes : calibration_probe list;  (** As {!timing_call}'s [calibration_probes]. *)
}
(** A timing call's calibration, once it has settled on a depth. *)

type timing_call_raised = {
  raised_label : string;
      (** {!Autotune_core.Make.time_routine}'s [label]: the candidate's label in a search,
          [baseline] for its baseline. *)
  raised_search_phase : string option;
      (** The search stage, as in {!batch_decision}'s [phase], independent of the failure tag. *)
  raised_phase : Ir.Schedule_outcome.phase option;
      (** The phase tag the exception left under ({!Ir.Schedule_outcome.tag}'s): [Launch] for a
          dispatch, [Sync] for a wait, [Preflight] for the validation; [None] for one raised outside
          every tag ({!Autotune_core.Timing_stopped}, {!Autotune_core.Timing_hopeless}, a test
          seam's). *)
  raised_exn : exn;
      (** The exception, unwrapped from {!Ir.Schedule_outcome.Raised_at}: what the search's failure
          boundary goes on to classify (or, for {!Autotune_core.Timing_stopped} and
          {!Autotune_core.Timing_hopeless}, to read as an unranked window). *)
  raised_timing_phase : Ir.Hip_timing_phase.probe_event option;
      (** The same outcome as [timing_phase] if preparation returned before the call raised. [None]
          when no probe was needed or preparation never returned. *)
  raised_calibration : completed_calibration option;
      (** The calibration, if it settled on a depth before the call raised (gh-ocannl-2600): a raise
          out of the timed window. [None] when the call raised earlier, in its validation, its
          warmup or the calibration itself, whose partial history is not reported. Under {!Isolated}
          there is nothing to calibrate, so it is [Some] with no probes from the warmup's end on. *)
  raised_finals : bool;  (** As {!timing_call}'s [finals]. *)
}
(** A tagged {!Autotune_core.Make.time_routine} call that raised after its pre-dispatch validation
    began (gh-ocannl-2246): exactly the calls whose validation fired
    {!Autotune_core.on_candidate_preflight} and that returned no {!timing_call} record. *)

type call_budget = { cb_total_s : float; cb_share_s : float }
(** A search's share of an enclosing call's wall-clock budget (gh-ocannl-1440): [cb_total_s] the
    call's budget, [cb_share_s] what the search may spend, which may be zero or less once the call's
    budget is spent. *)

(** {1 The context driver} *)

(** What {!Autotune_core.Make} needs of an execution context (gh-ocannl-1754);
    [Autotune.Context_driver] is the instance over [Context]. *)
module type Driver = sig
  type ctx
  (** An execution context: a device stream with its compilation lineage ([Context.t]). *)

  type routine
  (** A linked routine of a [ctx] ([Context.routine]). *)

  type program
  (** What a compile compiles ([Assignments.comp]). The autotuner never inspects one: it hands it to
      the compiles and asks the two questions below. *)

  type lowering
  (** A program lowered for a [ctx], not yet compiled ([Context.lowering]). A search lowers its
      program once and holds the result; every candidate compiles it, put on the search base's code
      by {!rebase_lowering}. *)

  type code
  (** Compiled code, not yet linked ([Context.code]). It holds no device memory; a link allocates
      the routine's. *)

  val routine_name : routine -> string
  val routine_id : routine -> int

  val routine_bindings : routine -> Ir.Indexing.lowered_bindings
  (** The routine's live launch-parameter cells, not copies: timing assigns and restores them. *)

  val routine_grid : routine -> Ir.C_syntax.grid_summary
  val routine_segments : routine -> Ir.Low_level.sealed_routine list

  val routine_mma : routine -> Ir.C_syntax.mma_summary
  (** The routine accessors: the [name], [routine_id], [bindings], [grid], [segments] and [mma]
      fields of [Context.routine]. *)

  val program_name : program -> string option
  (** The name a compile given no [?name] derives for the program's routine, or [None] where that
      derivation fails (the compile then refuses the program itself). Read lazily, as a diagnostic
      label only. *)

  val program_nodes : program -> Set.M(Ir.Tnode).t
  (** Every node the program reads or writes; gates the bounds-blind cache rebase (gh-ocannl-1614),
      so it is cache-replay behaviour, not a diagnostic. *)

  val compile :
    ?name:string ->
    ?lowered_transform:(Ir.Low_level.optimized -> Ir.Low_level.optimized list) ->
    ?kernels_transform:(Ir.Low_level.optimized -> Ir.Low_level.Scheduled.open_) ->
    ctx ->
    program ->
    Ir.Indexing.unit_bindings ->
    ctx * routine

  val compile_outcome :
    ?name:string ->
    ?lowered_transform:Ir.Backend_intf.lowered_transform ->
    provenance:Ir.Schedule_outcome.provenance ->
    ?candidate:string ->
    ctx ->
    program ->
    Ir.Indexing.unit_bindings ->
    (ctx * routine) Ir.Schedule_outcome.outcome
  (** The three stages below composed: [Context.compile] and [Context.compile_outcome]. *)

  val lower_outcome :
    ?name:string ->
    provenance:Ir.Schedule_outcome.provenance ->
    ?candidate:string ->
    ctx ->
    program ->
    Ir.Indexing.unit_bindings ->
    lowering Ir.Schedule_outcome.outcome

  val rebase_lowering : base:Ir.Low_level.optimized -> lowering -> lowering

  val lowered : lowering -> Ir.Low_level.optimized
  (** The lowering's code, which a search derives its base from. *)

  val compile_lowered_outcome :
    ?lowered_transform:Ir.Backend_intf.lowered_transform ->
    provenance:Ir.Schedule_outcome.provenance ->
    ?candidate:string ->
    ctx ->
    lowering ->
    code Ir.Schedule_outcome.outcome

  val code_segments : code -> Ir.Low_level.sealed_routine list

  val link_outcome :
    provenance:Ir.Schedule_outcome.provenance ->
    ?candidate:string ->
    code ->
    (ctx * routine) Ir.Schedule_outcome.outcome
  (** The compile stages, with [Context]'s own signatures: [Context.lower_outcome],
      [Context.rebase_lowering], [Context.lowered], [Context.compile_lowered_outcome],
      [Context.code_segments] and [Context.link_outcome]. *)

  val backend_compiles : unit -> int

  val lowered_for_decisions :
    ?name:string ->
    ?requests:(Ir.Tnode.t * Ir.Tnode.request) list ->
    ?decisions:(Ir.Tnode.t * Ir.Tnode.Search_request.t) list ->
    ?facts:Ir.Backend_intf.backend_facts ->
    ?limits:Ir.Backend_intf.hardware_limits ->
    ?accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
    ctx ->
    program ->
    Ir.Indexing.unit_bindings ->
    Ir.Low_level.optimized

  val lowered_transform_input : Ir.Low_level.optimized -> Ir.Low_level.optimized

  val probe_link_floor :
    ?name:string ->
    ?as_written:bool ->
    ?domain:Ir.Backend_intf.link_floor_domain ->
    ctx ->
    Ir.Low_level.optimized ->
    Ir.Backend_intf.link_floor

  val dispatch : ctx -> routine -> ctx
  val await_within : ctx -> seconds:float -> bool
  val align_timing_queue : ctx -> await:(unit -> unit) -> Ir.Hip_timing_phase.probe_event option
  val release : ctx -> unit
  val adopt_ancestor : ctx -> ancestor:ctx -> unit
  val check_lineage_runnable : ctx -> routine -> unit
  val check_launch_bindings : routine -> unit

  val failure_classifier :
    ctx -> Ir.Schedule_outcome.phase -> exn -> Ir.Schedule_outcome.classified_cause option

  val rollback_execution : ctx -> int -> unit
  val poison_lineage : ctx -> routine_name:string -> exn -> unit
  val poisoned_failure : ctx -> exn option
  val save_accumulation_history : ctx -> unit -> unit
  val timing_identity : ctx -> Ir.Backend_intf.timing_identity option
  val hardware_limits : ctx -> Ir.Backend_intf.hardware_limits
  val codegen_capabilities : ctx -> Ir.Backend_intf.codegen_capabilities
  val backend_facts : ctx -> Ir.Backend_intf.backend_facts
  val same_backend : ctx -> ctx -> bool
  val backend_name : ctx -> Ir.Backend_intf.Backend_name.t
  val ordinal : ctx -> int
  val get_used_memory : ctx -> int
  val placements : ctx -> Ir.Tnode.Placements.open_
  val inherits_computation : ctx -> Ir.Tnode.t -> bool

  val decide_search :
    ?skip_empty:bool -> ctx -> (Ir.Tnode.t * Ir.Tnode.Search_request.t) list -> ctx

  val mem : ctx -> Ir.Tnode.t -> bool
  val to_host : ctx -> Ir.Tnode.t -> Ir.Ndarray.t

  val from_host : ctx -> Ir.Tnode.t -> Ir.Ndarray.t -> ctx
  (** The remaining members are [Context]'s same-named functions, with the same contracts. *)
end
