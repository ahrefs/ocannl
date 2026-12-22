(** Placement autotuning: searching over which tensor nodes a computation materializes, inlines or
    footprint-scopes, one {!Autotune.tune} per placement compared. Programs call it through
    {!Train}, which re-exports everything here but {!release_on_raise}. *)

open Ocannl_tensor

(** Which placement arm {!tune_placements} ships (gh-ocannl-638).

    [Measured_winner] is the default and the only setting a normal run should use: both arms are
    timed and the faster one ships. The two forcing settings are {e measurement-only}. They ship a
    chosen arm whatever the timings said, which is how a measurement gets {e executed} values out of
    the artifact it profiles rather than out of whichever artifact happened to win — the gap
    benchmarks/report-gh612-hip.md had to state in its verdict, where three of four cells shipped
    arm B while every ratio was computed on arm A's never-executed routines.

    Forcing changes what ships, not what is measured: both arms are still searched, so the A-vs-B
    comparison a report quotes stays available and the positional [?report] contract is untouched. A
    forced arm that {e failed} has no fallback — its failure propagates rather than the other arm
    shipping in its place, since the caller asked for that artifact and there is none. *)
type placement_arm = Measured_winner | Force_arm_a | Force_arm_b

val placement_arm_of_string : source:string -> string -> placement_arm
(** Parses the [tune_ship_arm] spelling of a {!placement_arm}. [source] names what is being parsed,
    for the error message. *)

type shipped = {
  ship_arm : string;
      (** ["A"] (the default placements), ["B"] (materialize-all) or ["flip"] (a flip-refined
          placement vector); on a placement-store replay, the recorded decision's
          ({!Ir.Schedule_cache.shipped_label}). *)
  ship_replayed : bool;
      (** The placement is the placement-decision store's recorded decision, replayed: the call ran
          one search, from the decision's context, instead of the arms. Whether that search's
          SCHEDULE was itself replayed is its report's [outcome] ({!Autotune.Cache_replay}). *)
  ship_routine : string;
      (** The returned routine's own name ([Context.routine]'s [name]), read off the routine
          delivered. *)
  ship_report : Autotune.report option;
      (** The report of the search whose compile shipped -- the same value [report] or [flip_report]
          received: its [source_digest] is the base lowering that search tuned and the digest its
          schedule-cache entry is stored under, its [best_label] the crown it compiled. On a
          fallback (the winner did not compile, or compiled the untuned default in its place) it is
          the fallback's. [None] only for the last resort, the caller's own untuned compile shipping
          as arm A after every completed result failed to compile. One case ships other code than
          the report's crown under it: a compile that substituted the untuned default
          ({!Autotune.shipped_substitute}) with nothing left to fall back to (a forced arm, or the
          last completed result). *)
  ship_compiles : int;
      (** The backend compiles ({!Context.backend_compiles}) the call performed outside its
          searches, whose own each search's report counts ([Autotune.report.compiles]) -- that is,
          compiling what it returned, a shipping compile that failed or was substituted before it
          included (gh-ocannl-1440). 0 when the shipped schedule was a schedule-cache hit: the
          routine is the code the search's validating replay compiled, linked again
          ({!Context.link_outcome}). One compile's count for a searched winner, recompiled from its
          saved form in the caller's lineage (1, or 2 on Metal, whose device compile is counted at
          link). *)
  ship_substituted : bool;
      (** No measured schedule shipped: the shipping compile substituted the untuned default for the
          crown [ship_report] names ({!Autotune.shipped_substitute}) with nothing left to fall back
          to, or the last resort shipped the caller's own untuned compile (gh-ocannl-1480). [false]
          whenever the routine is the compile of a schedule some search measured. *)
}
(** What {!tune_placements} shipped, as its [on_ship] callback receives it (gh-ocannl-1438): the
    identity of the returned artifact, which the arm reports alone do not determine (see
    {!tune_placements}). *)

val tune_placements :
  ?name:string ->
  ?beam_width:int ->
  ?rounds:int ->
  ?repeats:int ->
  ?cache_dir:string ->
  ?timing_ctx:Context.t ->
  ?report:(Autotune.report -> unit) ->
  ?flip_report:(Autotune.report -> unit) ->
  ?inline_flips:int ->
  ?ship_arm:placement_arm ->
  ?placement_store:bool ->
  ?call_budget:float ->
  ?log:bool ->
  ?progress:bool ->
  ?on_ship:(shipped -> unit) ->
  Context.t ->
  Tensor.t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Context.t * Context.routine
(** Placement A/B autotuning: {!Autotune.tune} on [comp] under the graph's current (default)
    placements — virtual intermediates plus the compiler's promotions — and again with every
    embedded node of [loss] materialized, keeping the measured winner (the arms' [best_ms] are
    min-of-N timings on the same device, so directly comparable). Under the default
    [ship_arm = Measured_winner] the result is by construction at least as fast as the better of the
    default and materialize-all placements, whichever the search would find; this generalizes the
    old "materialize everything before tuning" recipe instead of replacing one fixed placement
    policy with another. {b That guarantee is exactly what the other [ship_arm] settings give up}
    (gh-ocannl-638): a forced arm ships whether or not it was the faster one, which is the point —
    they exist so a measurement can execute the artifact it profiles — so every "keeps the winner"
    and "at least as fast" statement here is about [Measured_winner] alone. Respecting the two-level
    memory-mode split (docs/design/context-scoped-memory-modes.md) — tnode-level [memory_mode] is
    declared, semantics-bearing intent, while placement {e decisions} are context-level and
    functional — the B arm does not touch intent: it tunes from {!Context.decide_materialized}
    siblings of [ctx] (and of [timing_ctx]), so the arms are hermetic and [tune_placements] leaves
    no trace on the graph or on the caller's contexts beyond the returned winner. See
    test/operations/materialize_after_compile.ml. [report], when given, observes both arms' reports
    in order — arm A first, then arm B — so a consumer holding both reports can attribute every
    per-arm fact to the arm that produced it. What the reports do {e not} determine is which arm
    SHIPPED: read [on_ship] for that. The two came apart in stages — a winning flip refinement ships
    a placement vector that is neither arm (gh-ocannl-555), and [ship_arm] (gh-ocannl-638) overrides
    the time comparison outright — so "the smaller [best_ms] shipped" is no longer a rule a consumer
    can apply, and applying it is exactly the misattribution [on_ship] exists to prevent. The
    reports are measurements of two searches; [on_ship] is the identity of the returned artifact.

    That separation is what makes "a [Schedule.Tensorize] was crowned in an arm that did not ship"
    reportable (gh-ocannl-546): [best_tensorized] on the other arm's report, with [mma_best_ms]
    against [best_ms] for the margin. The same conclusion is logged here under config
    [autotune_log].

    The guarantee is about time, not values. Where a backend computes a narrow float wider than it
    stores it, the arms need not compute the same values, since a materialized node rounds where a
    virtual one does not, so the timing also picks what the model computes (gh-ocannl-1965;
    docs/precision_inference.md). With [autotune_search=false] neither arm is timed, and arm A ships
    unless the schedule cache replays an entry for arm B alone.

    [log] and [progress] override configs [autotune_log] and [autotune_progress] for the whole call
    -- its own arm lines and every search it runs -- as {!Autotune.tune}'s do for one search. Other
    arguments are forwarded to {!Autotune.tune}; the same caveats apply (notably [timing_ctx] and
    non-idempotent routines — both arms share [timing_ctx]'s device for their searches, and its
    buffers: each search restores the training state it found when it ends, gh-ocannl-1621, so every
    arm and flip is timed from the caller's values). [name] included (gh-ocannl-669): it names both
    arms' compiles and the flip refinement's decision-surface lowerings, and is what lets a comp
    carrying no {!Ir.Assignments.Block_comment} — one {!Context.compile} would name at the call site
    — be tuned here at all. The whole call is one search ({!Autotune.exclusive_search},
    gh-ocannl-1352): made while another domain searches, it raises {!Autotune.Concurrent_search}
    before doing anything. It reads {!Context.timing_identity} at most once (through
    {!Autotune.read_timing_identity}, gh-ocannl-2953) and threads that single value to its placement
    store and every arm, flip and replay search, surfacing it on each delivered
    {!Autotune.report.timing_identity} whose search reached cache identity resolution (reports
    emitted before the base lowering completes, such as a pre-search baseline failure, or on a
    search-less call with no cache directory, carry [None]).

    [call_budget] (config [tune_call_budget_seconds], gh-ocannl-1440; zero or less means none) is a
    wall-clock budget for the whole call, on one clock from its start, the placement-store replay
    included. Each search the call starts gets a share ({!Autotune.call_budget}): what is left of
    the budget divided among the searches still planned -- the arms not yet searched plus the flip
    slots still planned ([inline_flips], or the decision surface's alternatives if fewer) -- and is
    cut at the tighter of its share and [autotune_budget_seconds] by that key's rule. Both arms are
    always searched: they are the call's floor, a spent budget leaving arm B only its untuned
    floors, and the positional [report] contract holds. The flip refinement stops before any further
    alternative once the budget is spent. The budget is cooperative: compiles and timing windows
    cannot be cancelled, so the call can overrun it by each search's own overrun, by arm B's floors
    when arm A spent everything, and by the shipped routine's compile. Every report carries the
    call's budget and the search's share ([call_budget_s], [call_share_s]); a decision reached over
    a cut search is not recorded in an ordinary placement store (under [autotune_pin_dir], any
    measured decision is recorded keep-first, stamped with [call_budget_stopped_flips]).

    An arm that fails is a {e losing} arm, not a failed run (gh-ocannl-550): a search that
    terminates on a fatal failure ranks at [infinity], the other arm's completed winner ships and
    stays cached, and the failed arm's own report — [Autotune.Search_died], carrying the failure —
    still reaches [report] in position, so the failure is recorded rather than downgraded to "that
    arm merely lost". A failed arm's [best_ms] is deliberately {e not} shippable and not compared:
    its search raised, so there is no routine to compile from [ctx] for it. Only when every arm
    fails does [tune_placements] propagate, with the first failure's original backtrace — with three
    exceptions that are not the arm's to absorb and propagate at once: process-level failures
    ([Out_of_memory], [Sys.Break]), compiler invariant violations ([Assert_failure],
    [Stack_overflow]), the same classes {!Ir.Schedule_outcome.classify_raw} refuses to classify, and
    a malformed registered setting ([Utils.Invalid_config_value], typed and naming the key, from an
    arm, a flip or the decision surface alike: contained, it would ship whichever placement happened
    not to read the key), and a mid-operation mutation of a tracked regime-affecting setting
    ([Utils.Settings_changed], gh-ocannl-2919: changing {!Ir.Numerics.set_policy} or a
    [Code_borne]/[Keyed] {!Utils.state_config} key, including changing it back, during lowering,
    placement lookup/replay, arms, flips, compilation, or a [report]/[flip_report] callback on
    either cold or replay paths). The [on_ship] callback runs {e after} compilation and its
    settings-generation check have completed, so a post-compilation mutation inside [on_ship] does
    not abort the already-shipped routine and the placement store still records the frozen initial
    regime. A [report] callback's own exception likewise propagates rather than counting as an arm
    failure, and so does a failure that poisoned the lineage the arms share
    ({!Context.poisoned_failure}): every timing run in the sibling would then refuse to execute, so
    the second arm can only burn a search proving it. Consumers attributing arms by arrival order
    should read {!Autotune.terminal_failure} — or match the report's [outcome] — before [best_ms],
    as benchmarks/runners/ocannl/bench_harness.ml does.

    A host-side wait expiry leaves the device marked for the rest of the process (gh-ocannl-2192).
    The arm's failure still propagates with its original cause. A caller's later {!Context.release}
    independently raises {!Ir.Backend_intf.Device_wedged}; this function does not catch that later
    call or replace the arm's report with its cleanup failure. The device's still-live pools are
    deliberately retained rather than freed under outstanding writes.

    The in-position guarantee is {!Autotune.tune}'s reporting contract, and inherits its one
    carve-out: an argument-precondition violation (an incompatible [timing_ctx]) is detected before
    the call reaches any phase, so it reports nothing and propagates. Both arms are given the same
    contexts, so both raise it; there is no surviving arm to misattribute.

    gh-ocannl-1408: every arm and flip searches through {!Autotune.tune_deferred}, so a search
    leaves nothing it compiled on the device, and only the placement that ships is compiled from
    [ctx] -- once, after every search. Arm A's routine is therefore not resident while arm B
    searches: on a step over half the device it used to be, and arm B was refused at its base
    compile, making every such A/B single-arm. A shipping compile that fails, or that ships the
    untuned default in place of the reported schedule ({!Autotune.shipped_substitute}), falls back
    to the next completed result -- the other arm, or after a flip refinement the A/B winner and
    then the other arm -- which ships unrecorded; under a forced arm a failure propagates and a
    substitute ships unrecorded. The replayed decision's one search compiles at once, so a replay
    that does not compile is a failed replay like any other.

    The arms differ in which candidates {e exist}, not only in how they rank: a tensorized candidate
    is seeded only when the matmul site's operand and destination storage precisions resolve to a
    tile the backend advertises ({!Autotune.tensorized_capability_refutation}), and placement
    decides which nodes the site reads. Under the mixed-precision recipe on a uniform-format backend
    (Metal's simdgroup matrices) that makes arm A tensorization-free: the reduced-precision cast
    twins are virtual there, so the site reads f32 masters into a reduced-precision destination — a
    mixed triple no tile matches — while materialize-all turns the twins into real reduced-precision
    nodes and the seeds fire. Materializing just the twins ([Mixed_prec.Twin_materialized]) reaches
    the same seeds at arm A's cost; see benchmarks/report-gh546-metal.md.

    gh-555: the A/B is the coarse level of the hierarchical inlining search — inlining decided
    first, tiling/scheduling within each arm by the nested {!Autotune.tune}. [inline_flips] (config
    [tune_inline_flips], default 0) adds a greedy per-node refinement level: the default-policy
    arm's compile reports its searchable decision dimensions
    ({!Ir.Low_level.field-flip_candidates}), and the candidates are tried one at a time from arm A's
    context — [Materialize] via {!Context.decide_materialized} (walking toward arm B one node at a
    time), [Inline] via {!Context.decide_inline} — each accepted flip becoming the base for the
    next, and the refined result shipping only if it beats the A/B winner. Every measured flip costs
    a full search like an arm, so the budget is explicit and defaults to zero. Flip searches report
    through [flip_report], not [report]: the positional arm-A-then-arm-B contract of [report] is
    preserved regardless of the budget.

    gh-514, the tuned placement-space search: the chain walks the surface in
    {!Autotune.placement_surface}'s ranking — family-unlocking (enablement) [Materialize] flips
    before cost, per the gh-558 lesson; config [tune_flip_ordering=cost] restores the legacy
    recompute-cost order as the evaluation baseline — weighed, under the default
    [tune_flip_ordering=profitable] (gh-ocannl-579), against what the two arms just MEASURED about
    the family that prior points at ({!Autotune.family_profit_of_reports} over both arm reports: arm
    B is the all-materialized specialization the enablement set is derived from, so its best
    tensorized time against its best time prices the promotion for free). A family measured to lose
    here by more than [tune_flip_profit_margin] voids the prior and the surface ranks by cost — the
    prior models expressibility, and on gh-514's metal/f16 cell promoting a hopeless family took
    budget slots 1-2 and pushed the winning cheap flip out of a budget-5 chain. And, under config
    [autotune_bound_pruning], fathoms a [Materialize] flip pre-search when the roofline floor of the
    chain's partial placement vector extended by it already meets the best measured time
    (admissible: the floor lower-bounds every completion, so the flip cannot win). Fathomed flips do
    not consume the budget, which counts measured flips.

    gh-ocannl-1110: a flip whose best after its first [beam_width] timed candidates trails the
    incumbent's best after the incumbent's own first as many by more than
    {!Autotune.flip_abandon_ratio} is abandoned there ({!Autotune.tune}'s [?abandon]): its report
    reaches [flip_report] as {!Autotune.Abandoned} or, on a cache replay,
    {!Autotune.Abandonment_replay}; it loses, and it counts toward the flip budget. The incumbent's
    record is its report's [best_steps], so an arm whose report has none (a cache entry older than
    the field, or stored under another search shape) leaves the flips to run in full, as does an
    incumbent that failed: its partial record is no shippable routine's.

    gh-ocannl-1274: a flip whose local reading is canonically identical
    ({!Autotune.placement_surface}'s [ps_twin_identity]) to one already measured and lost in this
    chain — abandoned, or searched and not faster than its incumbent — is skipped as [twin-of] that
    flip without a budget slot, logged beside the abandonments and recorded as an [event=flip_twin]
    progress line ([flips_done] counts them as [twinned]). It is rejected like the loss it repeats.
    A failed search and an accepted flip anchor nothing. The rule is a function of what the chain
    measured, so a warm chain whose anchors replay skips the same twins.

    gh-ocannl-638, [ship_arm] (config [tune_ship_arm], default [Measured_winner]): ship a chosen
    {!placement_arm} instead of the measured winner. It exists for measurement — a profile of arm
    A's kernels is evidence about arm A's routine, and until that routine is the one that ships,
    nothing ever executes it against a reference, so a value-changing regression inside it leaves
    every structural and timing figure plausible. Deliberately loud: a non-default setting announces
    itself on stderr regardless of [autotune_log], both when it is resolved and at the decision it
    changes, because it is the optimizer's shipping path. Forcing also skips the flip refinement
    (which walks away from the chosen arm one node at a time, so its result is neither arm), and a
    forced arm that failed propagates its failure rather than falling back to the other arm.

    [on_ship] is called exactly once with the {!shipped} record -- its [ship_arm] ["A"], ["B"] or
    ["flip"] -- on the path that returns a routine, and not at all when nothing ships. It is what a
    consumer should attribute the returned artifact by: deriving the shipped arm from the reports'
    [best_ms] is only valid while nothing can override the comparison, which [ship_arm] now can, and
    it never described a flip-refined result at all.

    gh-ocannl-786, the placement-decision store: what shipped -- the arm, or the flips the
    refinement accepted -- is recorded beside the schedule entries in [cache_dir]
    ({!Ir.Schedule_cache.store_placements}), keyed by the decision problem's structural identity
    ({!Ir.Schedule_cache.canonicalize_source}: the raw program and what the lineage already decided,
    with the decision itself outside the key) under the schedule cache's own key regime, and guarded
    by the digest of the lowering the decision produces. A later process whose problem hits replays
    the decision through {!Context.decide_materialized} / {!Context.decide_inline} /
    {!Context.decide_footprint} and runs ONE search from the resulting context -- normally itself a
    schedule-cache replay -- instead of enumerating candidates and searching both arms and every
    flip. On that path [report] observes exactly one report, the shipped placement's, so the
    positional two-arm contract above holds for cold runs and [on_ship] remains the identity of the
    artifact either way; [flip_report] observes nothing. Under an ordinary cache, a replayed search
    that fails without poisoning the lineage is a losing arm one level up: it is not reported, the
    recorded decision is treated as stale, and the two arms are searched and reported in position.
    Under a pin directory ([autotune_pin_dir], gh-ocannl-2874), a valid recorded placement whose
    replayed search or compile fails (or substitutes) fails the call strictly instead of falling
    back to the arms. An entry is recorded only from clean evidence in an ordinary cache (every
    observed search completed, none with contention-refused windows or cut by its budget, the
    shipped one having timed something, and the flip chain not stopped by a call budget), whereas a
    pin directory records any decision whose observed searches all completed and measured a finite
    time (recording [call_budget_stopped_flips] and publishing keep-first via
    {!Ir.Schedule_cache.publish_placements}, while an ordinary cache ignores entries with
    [call_budget_stopped_flips] set). Never recorded under a forced [ship_arm] -- which also never
    consults the store: the override keeps precedence over a recorded decision exactly as over a
    measured one -- and ignored, and overwritten by the cold run that follows, when its decision no
    longer reproduces the program it was measured on. The directory is resolved as {!Autotune.tune}
    resolves it ({!Autotune.resolve_cache_dir}), [cache_dir = ""] disabling both stores.

    gh-ocannl-1020, [placement_store] (config [tune_placement_store], default [true]): [false]
    bypasses the placement-decision store alone -- neither consulted nor recorded, the posture a
    forced [ship_arm] takes, without forcing an arm -- while the schedule cache keeps replaying. On
    a warm schedule cache that is the placement A/B with both arms' schedules replaying: both arms
    report in position and the measured winner ships, which is the comparison a store hit
    short-circuits into one search. *)

val embedded_nodes : Tensor.t -> Ir.Tnode.t list
(** The embedded nodes of [loss]: what {!tune_placements}' materialize-all arm decides
    {!Context.decide_materialized} on. *)

val placement_problem :
  ?name:string ->
  ?timing_ctx:Context.t ->
  Context.t ->
  Tensor.t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Ir.Schedule_cache.canonical
(** The identity of the placement decision problem {!tune_placements} answers for [comp] from [ctx]
    (gh-ocannl-786): {!Ir.Schedule_cache.canonicalize_source} over the routine's raw lowering — the
    program, what the lineage already decided about each of its nodes — plus, per node, whether it
    is in [loss]'s embedded set, the set arm B materializes (the same computation tuned against two
    losses poses two problems, since their materialize-all arms differ), and, with a [timing_ctx],
    what THAT lineage brings to the node ({!Ir.Schedule_cache.lineage_tag}): the arms are measured
    in the timing lineage and only the winner is compiled from [ctx], so a timing context inheriting
    other decisions or preferences measures other programs. What the placement-decision store keys
    on; exposed so a test can reason about the key. *)

val placement_outcome_digest :
  ?name:string ->
  ?timing_ctx:Context.t ->
  Context.t ->
  Tensor.t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Ir.Schedule_cache.placement_decision ->
  string
(** The replay guard of {!tune_placements}' placement store for [decision], from scratch: the
    decision problem ({!placement_problem}), the decision's lists against it, and the
    placement-aware digest ({!Ir.Schedule_cache.canonicalize}) of the lowering those lists produce
    in the lineage the arms are searched in -- [timing_ctx] when given, else [ctx]. Exposed so a
    test can assert the recomputation agrees with the digest the shipped search tuned
    (gh-ocannl-1022). *)

val placement_evidence_clean : Autotune.report -> bool
(** Whether a search {!tune_placements} observed is evidence a recorded placement decision may rest
    on (gh-ocannl-786's rule): it completed, with no contention-refused window, uncut by its budget
    (gh-ocannl-1409), and measured something. A {!Autotune.Lineage_refused} search measured nothing
    but spoils nothing either (gh-ocannl-1421): its placement can never ship into the caller under
    this decision problem, whose key carries how both lineages' lowerings access each node
    ({!placement_problem}), so the decision does not skip a competitor a later process could measure
    -- up to lineage pairs that differ only in inherited arithmetic, which share a key. The
    recorder's own predicate, exposed so a test judges evidence exactly as the recorder does. *)

(** {2 Releasing what a failing call minted} *)

val release_on_raise :
  ?log:(string -> unit) ->
  caller:Context.t ->
  what:string ->
  (unit -> Context.t) ->
  (unit -> 'a) ->
  'a
(** [release_on_raise ~caller ~what held f] is [f ()]; if it raises, the context [held ()] then
    reads is released, unless it is [caller]'s own release unit, which the caller holds
    ({!Context.same_release_unit}). [f]'s exception propagates with its backtrace: a failing release
    is only reported, as ["<what> failed: <exn>"], to [log] when given and on stderr otherwise. Only
    a process-level failure of the release ({!Ir.Schedule_outcome.must_propagate}) replaces it. *)
