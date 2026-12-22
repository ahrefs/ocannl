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
(** Placement A/B autotuning: {!Autotune.tune} on [comp] under the default placements (arm A:
    virtual intermediates plus the compiler's promotions) and again with every embedded node of
    [loss] materialized (arm B), then optionally a refinement of the decision one node at a time;
    the placement measured fastest is compiled from [ctx] and ships. Inlining is thus decided first,
    and scheduling within each placement by the nested {!Autotune.tune} (gh-ocannl-555).

    {b What ships.} Under the default [ship_arm = Measured_winner] the completed searches are ranked
    by [best_ms], min-of-N timings on the same device, and the fastest is compiled. When that
    compile delivers the schedule its search measured, the result is as fast, as measured, as the
    better of the default and materialize-all placements; a fallback (below) or a forced arm (see
    {e Forcing}) may be slower. The ranking is about time, not values: where a backend computes a
    narrow float wider than it stores it, a materialized node rounds where a virtual one does not,
    so the timing also picks what the model computes (gh-ocannl-1965; docs/precision_inference.md).
    With [autotune_search=false] neither arm is timed, and arm A ships unless the schedule cache
    replays an entry for arm B alone.

    Placement {e decisions} are context-level, while a node's [memory_mode] is declared intent
    (docs/design/context-scoped-memory-modes.md): arm B tunes from {!Context.decide_materialized}
    siblings of [ctx] and [timing_ctx], so nothing is left on the graph or on the caller's contexts
    beyond the returned winner. See test/operations/materialize_after_compile.ml.

    Every arm and flip searches through {!Autotune.tune_deferred}, so a search leaves nothing it
    compiled on the device, and no routine is compiled from [ctx] for a result that lost the ranking
    (gh-ocannl-1408). When the winner's compile fails, or substitutes the untuned default for the
    reported schedule ({!Autotune.shipped_substitute}), the next completed result is compiled
    instead -- after a flip refinement the A/B winner, then the other arm -- and ships unrecorded.
    With no result left, a substitute ships as it is, and when the last compile fails after an
    earlier one was passed over as a substitute, the caller's own untuned compile ships as arm A;
    the record's [ship_substituted] marks both. Otherwise the last compile's failure propagates.

    The arms differ in which candidates {e exist}, not only in how they rank: a tensorized candidate
    is seeded only when the matmul site's operand and destination storage precisions resolve to a
    tile the backend advertises ({!Autotune.tensorized_capability_refutation}), and placement
    decides which nodes the site reads. Under the mixed-precision recipe on a uniform-format backend
    (Metal's simdgroup matrices) that makes arm A tensorization-free: the reduced-precision cast
    twins are virtual there, so the site reads f32 masters into a reduced-precision destination, a
    mixed triple no tile matches, while materialize-all turns the twins into real reduced-precision
    nodes. Materializing just the twins ([Mixed_prec.Twin_materialized]) reaches the same seeds at
    arm A's cost; see benchmarks/report-gh546-metal.md.

    {b The callbacks.} [on_ship] is the identity of the returned artifact: it is called once, with
    the {!shipped} record of the compiled routine about to be returned, and not at all when there is
    none. The call can still raise after it, should [on_ship] itself or the recording of the
    decision fail. The reports are measurements of the searches and do not determine what shipped --
    a flip-refined result is neither arm, a forced arm overrides the comparison, and a fallback may
    replace the winner -- so do not derive the shipped arm from their [best_ms].

    [report] is positional: it observes arm A's report first, then arm B's. An arm that failed still
    reports in its position, by {!Autotune.tune}'s reporting contract and with its one carve-out: an
    argument-precondition violation (an incompatible [timing_ctx]) reports nothing and propagates,
    and both arms, given the same contexts, raise it. Read {!Autotune.terminal_failure}, or match
    the report's [outcome], before [best_ms], as benchmarks/runners/ocannl/bench_harness.ml does.
    Holding both reports is also what makes a tensorized crown in the arm that did not ship visible
    ([best_tensorized], with [mma_best_ms] against [best_ms] for the margin; gh-ocannl-546), which
    config [autotune_log] logs too. Flip searches report through [flip_report], never [report]. A
    placement-store replay delivers one report, the shipped placement's, to [report] (see
    {e The placement-decision store}).

    An exception a callback raises is the caller's failure: it propagates, and nothing is returned.
    Not so from [report] or [flip_report] when the search reported on has itself failed, a pinned
    decision's failed replay included: the search's failure is then the one acted on, and the
    callback's is only printed on stderr, unless it is of a kind that always propagates (below).

    {b Failure containment.} An arm that fails is a {e losing} arm, not a failed run
    (gh-ocannl-550): it ranks at [infinity], the other arm's completed winner ships and stays
    cached, and the failure is on record in the failed arm's report ([Autotune.Search_died]). Its
    [best_ms] is neither shippable nor compared, since its search raised and left nothing to
    compile. When every arm fails, the first failure propagates with its original backtrace (the
    forced arm's, under a forced arm).

    These are not an arm's to absorb, and propagate at once:
    - process-level failures ([Out_of_memory], [Sys.Break]) and compiler invariant violations
      ([Assert_failure], [Stack_overflow]), the classes {!Ir.Schedule_outcome.classify_raw} refuses
      to classify;
    - a malformed registered setting ([Utils.Invalid_config_value], naming the key), from an arm, a
      flip or the decision surface alike: contained, it would ship whichever placement happened not
      to read the key;
    - a change to a regime-affecting setting during the call ([Utils.Settings_changed],
      gh-ocannl-2919): {!Ir.Numerics.set_policy} or a [Code_borne]/[Keyed] {!Utils.state_config}
      key, changed and changed back included, on cold and replay paths, in a [report] or
      [flip_report] callback too. [on_ship] runs after the last such check, so a change made there
      neither aborts the shipped routine nor enters what the placement store records;
    - a failure that poisoned the lineage the arms share ({!Context.poisoned_failure}): every later
      timing run in it would refuse to execute.

    A host-side wait expiry leaves the device marked for the rest of the process (gh-ocannl-2192).
    The arm's failure still propagates with its original cause. A caller's later {!Context.release}
    independently raises {!Ir.Backend_intf.Device_wedged}; this function does not catch that later
    call or replace the arm's report with its cleanup failure. The device's still-live pools are
    deliberately retained rather than freed under outstanding writes.

    {b The call budget.} [call_budget] (config [tune_call_budget_seconds], gh-ocannl-1440; zero or
    less means none) is a wall-clock budget for the whole call, on one clock from its start, the
    placement-store replay included. Each search the call starts gets a share
    ({!Autotune.call_budget}): what is left of the budget divided among the searches still planned
    -- the arms not yet searched plus the flip slots still planned ([inline_flips], or the decision
    surface's alternatives if fewer) -- and is cut at the tighter of its share and
    [autotune_budget_seconds] by that key's rule. Both arms are always searched: a spent budget
    leaves arm B only its untuned floors. The flip refinement stops before any further alternative
    once the budget is spent. The budget is cooperative: compiles and timing windows cannot be
    cancelled, so the call can overrun it by each search's own overrun, by arm B's floors when arm A
    spent everything, and by the shipped routine's compile. Every report carries the call's budget
    and the search's share ([call_budget_s], [call_share_s]).

    {b The flips.} [inline_flips] (config [tune_inline_flips], default 0) is the number of flips the
    refinement may measure; each costs a full search, like an arm. The candidates are the searchable
    decision dimensions arm A's compile reports ({!Ir.Low_level.field-flip_candidates}), tried one
    node at a time from arm A's context by {!Context.decide_materialized} (a step toward arm B),
    {!Context.decide_inline} or {!Context.decide_footprint}. An accepted flip becomes the base for
    the next, and the refined result ships only if it beats the A/B winner.
    - {e Order} (gh-ocannl-514): {!Autotune.placement_surface}'s ranking, which config
      [tune_flip_ordering] selects. [cost] orders by recompute cost. Family-unlocking (enablement)
      [Materialize] flips come before cost otherwise, except that the default [profitable]
      (gh-ocannl-579) drops that priority when the two arms just measured the family to lose here by
      more than [tune_flip_profit_margin] ({!Autotune.family_profit_of_reports}).
    - {e Bound pruning}: under config [autotune_bound_pruning], a [Materialize] flip is skipped
      without using the budget when the roofline floor of the chain's partial placement vector
      extended by it already meets the best measured time. The floor lower-bounds every completion,
      so the flip cannot win.
    - {e Abandonment} (gh-ocannl-1110): a flip whose best after its first [beam_width] timed
      candidates trails the incumbent's best at the same depth by more than
      {!Autotune.flip_abandon_ratio} stops there ({!Autotune.tune}'s [?abandon]). It reports
      {!Autotune.Abandoned} or, on a cache replay, {!Autotune.Abandonment_replay}, it loses, and it
      uses the budget. Flips run in full against an incumbent that failed, or whose report has no
      [best_steps] (a cache entry older than the field, or stored under another search shape).
    - {e Structural twins} (gh-ocannl-1274): a flip whose local reading is canonically identical
      ({!Autotune.placement_surface}'s [ps_twin_identity]) to one already measured and lost in this
      chain is rejected as [twin-of] that flip without using the budget, with a log line and an
      [event=flip_twin] progress line. A failed search and an accepted flip anchor no twin. The rule
      is a function of what the chain measured, so a warm chain whose anchors replay skips the same
      twins.

    {b The placement-decision store} (gh-ocannl-786). What shipped -- the arm, or the accepted flips
    -- is recorded beside the schedule entries in [cache_dir]
    ({!Ir.Schedule_cache.store_placements}), keyed by {!placement_problem} under the schedule
    cache's own key regime and guarded by the digest of the lowering the decision produces
    ({!placement_outcome_digest}). A later process whose problem hits applies the decision and runs
    {e one} search from the resulting context, normally itself a schedule-cache replay, instead of
    both arms and every flip. [report] then observes that one search and [flip_report] nothing. That
    search compiles at once, so a decision that does not compile is a failed replay.
    - {e Under an ordinary cache}, only clean evidence is recorded: {!placement_evidence_clean} of
      every observed search, a finite time for the shipped one, and a flip chain no call budget
      stopped. A replay that fails without poisoning the lineage, or whose compile substitutes the
      untuned default, is not reported: the decision is treated as stale and the two arms are
      searched and reported in position. A decision that no longer reproduces the program it was
      measured on is ignored and overwritten, and an entry marked [call_budget_stopped_flips] is
      ignored.
    - {e Under a pin directory} ([autotune_pin_dir], gh-ocannl-2874), any decision whose observed
      searches all completed and measured a finite time is recorded, marked with
      [call_budget_stopped_flips] and published keep-first
      ({!Ir.Schedule_cache.publish_placements}). A valid recorded decision whose replayed search or
      compile fails, or substitutes, fails the call, after its report has reached [report].

    The directory is resolved as {!Autotune.tune} resolves it ({!Autotune.resolve_cache_dir}), so a
    pin directory takes precedence over [cache_dir], and without one [cache_dir = ""] disables both
    stores. [placement_store = false] (config [tune_placement_store], default [true];
    gh-ocannl-1020) neither consults nor records decisions while the schedule cache keeps replaying:
    on a warm schedule cache that is the placement A/B with both arms' schedules replayed, the
    comparison a store hit short-circuits into one search.

    {b Forcing} (gh-ocannl-638). [ship_arm] (config [tune_ship_arm], default [Measured_winner])
    ships a chosen {!placement_arm} instead of the measured winner, for measurements that must
    execute the artifact they profile. It announces itself on stderr whatever [autotune_log] says,
    both when it is resolved and at the decision it changes. It skips the flip refinement, whose
    result is neither arm, and neither consults nor records a placement decision. A forced arm has
    no fallback: its failure propagates, and a substituted compile ships unrecorded.

    {b Other arguments} are forwarded to {!Autotune.tune}, with the same caveats, notably on
    [timing_ctx] and non-idempotent routines. Both arms share [timing_ctx]'s device and buffers, and
    each search restores the training state it found when it ends (gh-ocannl-1621), so every arm and
    flip is timed from the caller's values. [name] names both arms' compiles and the flip
    refinement's decision-surface lowerings, and lets a comp carrying no
    {!Ir.Assignments.Block_comment} be tuned here (gh-ocannl-669). [log] and [progress] override
    configs [autotune_log] and [autotune_progress] for the whole call, its own arm lines and every
    search it runs.

    The whole call is one search ({!Autotune.exclusive_search}, gh-ocannl-1352): made while another
    domain searches, it raises {!Autotune.Concurrent_search} before doing anything. It reads
    {!Context.timing_identity} at most once (through {!Autotune.read_timing_identity},
    gh-ocannl-2953) for the placement store and every search, and each delivered
    {!Autotune.report.timing_identity} carries that value if its search reached cache identity
    resolution. Reports emitted before the base lowering completes, or on a search-less call with no
    cache directory, carry [None]. *)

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
    ({!Context.same_release_unit}). [held] is read once. [f]'s exception propagates with its
    backtrace: a failure of [held] or of the release is only reported, as ["<what> failed: <exn>"],
    to [log] when given and on stderr otherwise, and a failure of that report is dropped. Only an
    exception {!Ir.Schedule_outcome.must_propagate} names, raised by one of them, replaces it. *)
