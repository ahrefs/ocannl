open Base
open Autotune_types

(** {1 The tuner's timing instrument}

    What decides whether a measurement counts: the calibration of a queued batch's depth, the sample
    window and its early ends, the admission verdict and the attribution of a dispersed window, with
    the observers and test seams on them, the diagnostic streams they write to, and the lock that
    keeps one search running at a time. A device appears here only as a [batch] function from a
    launch count to a wall time, so {!calibrate_and_time_with_retry_observer} drives the whole
    policy on an injected clock.

    {!Autotune_core} includes this module, and callers use that spelling. The module names no
    lowered code or schedule: the search that chooses what to time is [autotune.ml]'s. *)

(** {2 Progress lines (gh-ocannl-1061)}

    A search's cost record, for a search that may be killed before it reports: with config
    [autotune_progress=true] (default [false]), or for one call its [~progress:true],
    {!Autotune_core.Make.tune} and [Train.tune_placements] write single lines to stderr, each
    flushed as it is written, of the form

    {v autotune-progress: wall_s=<s> event=<event> <key>=<value> ... v}

    [wall_s] is seconds since the process started (this module's initialization); string values are
    OCaml-quoted ([%S]), so a line splits on spaces outside quotes, and a time that was never
    measured prints as [none]. The events, with the keys each carries beyond [wall_s] and [event]:

    - [search_start] ({!Autotune_core.Make.tune}): [routine], [elapsed_s], [backend], [device],
      [search], [beam], [rounds], [budget_s], and [call_budget_s] and [call_share_s]
      (gh-ocannl-1440; [none] outside a budgeted [Train.tune_placements] call).
    - [phase] ({!Autotune_core.Make.tune}, one per phase with a known size): [routine], [elapsed_s],
      [phase] ([seeds] or [round<k>]), [candidates] (the phase's total), [timed], [attempts],
      [compile_s], [timing_s], [best_ms], [best].
    - [candidate] ({!Autotune_core.Make.tune}, as EVERY candidate attempt starts): [routine],
      [elapsed_s], [phase] ([seeds], [staffed] (gh-ocannl-1138's staffed sweep, config
      [autotune_staffed_singles]), [recombine], [playoff] or [round<k>]), [tried=<k>/<total>] (the
      ordinal of the attempt starting within its phase; [?] when the phase's total is not known up
      front), [timed], [attempts] (this one included), [compile_s], [timing_s], [best_ms], [best]
      (all as of the attempt's start), and [attempt], the starting candidate's label. A search
      killed inside a candidate is therefore inside the one its last [candidate] line names. The
      rate is bounded by the attempts themselves, not by a clock: a time bound would leave a window
      in which the candidate being worked on is unnamed.
    - [compiled] ({!Autotune_core.Make.tune}, as every compile it makes RETURNS, gh-ocannl-1314; see
      {!compile_record}): [routine], [stage], [attempt], [verdict], [took_s] (this compile's wall),
      [lower_s], [floor_s], [transform_s], [codegen_s], [device_s] ([none] where the backend
      compiles at link), [link_s], [kernels], [kernels_compiled] and [kernels_reused]
      (gh-ocannl-1667). A candidate's [compiled] line follows its [candidate] line; a compile killed
      before returning writes none, so the stream's last [candidate] or [stage] line still names it.
    - [stage] ({!Autotune_core.Make.tune}): [routine], [elapsed_s], [stage], [attempts],
      [compile_s], [timing_s], written BEFORE each step outside the candidates that can block for
      long: [base_compile], [cache_replay], [baseline_timing], [seed_enumeration] (the lowerings the
      seeds are derived from), [winner_compile], [untuned_default_compile], [untuned_control] (under
      [autotune_log] or a [?log] only), and from {!Autotune_core.Make.compile_deferred} of a cache
      hit [cache_replay_relink] (gh-ocannl-1440). From [Train.tune_placements], [stage] alone:
      [placement_store] (the decision problem's lowering and replay check) and [flip_surface].
      Together with [candidate] and [arm_start] this is the rule the stream keeps: every step that
      can block is named by a line written before it, so a killed search is inside the step its last
      line names.
    - [search_done] ({!Autotune_core.Make.tune}, exactly once per call, with its report): [routine],
      [elapsed_s], [outcome] ({!outcome_name}), [timed], [contended], [timings_retried],
      [unbatched], [unreadable] ([timings_unreadable]), [dispersed] ([timings_dispersed]),
      [hopeless] ([timings_hopeless]), [retimed] ([timings_retimed]), [failed], [rounds],
      [budget_cut], [baseline_refused] (whether [baseline_refusal] is [Some _]) and
      [privatize_dropped] (the report's [privatize_drops] counts summed; gh-ocannl-1438),
      [attempts], [compile_s], [timing_s], [best_ms], [best].
    - [placements_start] ([Train.tune_placements], once, before anything is searched or replayed):
      [working_bytes], [device_free] and [device_total] (gh-ocannl-1424). The first is the
      {!Ir.Alloc_census} live working-pool bytes (process-wide, counted at the shared allocator
      seam, so deterministic on every backend), the other two the driver's reading of the device
      ([Context.get_free_and_total_memory]; [none] where the backend has none).
    - [arm_start] / [arm_done] ([Train.tune_placements], around each arm's, flip's or replayed
      placement's search): [arm]; a flip's carry [flip=<k>/<budget>]; [arm_done] adds [result]
      ([ok], [failed] or [abandoned]), [best_ms] and [elapsed_s]. An abandoned flip's [best_ms] is
      its best at the verdict's depth, followed by that depth as [after] and the incumbent's best
      there as [incumbent_ms] (gh-ocannl-1110). Both end with [working_bytes] and [device_free],
      read as for [placements_start]: an arm that starts with more working bytes than the call did
      started next to something an earlier search left in OCANNL's pools, and a [device_free] lower
      than the call's at equal working bytes is device memory no pool table accounts for. As for
      every arm and flip, a replayed placement's frame covers its search and not its deferred
      compile (gh-ocannl-2697).
    - [replay_compile_failed] ([Train.tune_placements], gh-ocannl-2697): the replayed placement's
      deferred compile failed with a contained exception and the call falls back to searching the
      arms: [arm] and [elapsed_s].
    - [flip_twin] ([Train.tune_placements], gh-ocannl-1274): a flip skipped without a budget slot as
      a structural twin of one that lost: [arm], and that flip's arm label as [twin_of]. No
      [arm_start] / [arm_done] frames it, since nothing is searched.
    - [flips_start] / [flips_done] ([Train.tune_placements]): [candidates] and [budget];
      [flips_done] adds [measured], [pruned], [abandoned] (of the [measured]), [twinned] (skipped as
      twins, not among the [measured]), [improved] (whether the chain beat the A/B winner) and
      [best_ms].
    - [call_budget_spent] ([Train.tune_placements], gh-ocannl-1440): the flip refinement stopped
      because the call's budget ([tune_call_budget_seconds]) is spent: [budget_s], [elapsed_s]
      (since the call started) and [measured] (the flips searched before the stop).

    [elapsed_s] is seconds since that search (or arm) started; [compile_s] and [timing_s] are the
    parts of it spent in candidate compiles and in candidate timing windows, [attempts] the
    candidates attempted so far (bound-pruned, declined, deduplicated and timed alike), counting one
    whose fatal failure ended the search. *)

val progress_enabled : unit -> bool
(** Whether the progress lines are on in this domain: the [?progress] of the innermost enclosing
    {!Autotune_core.Make.tune} or [Train.tune_placements] call that passed one, else config
    [autotune_progress]. *)

val log_enabled : unit -> bool
(** Whether the [autotune:] diagnostics (and the untuned-default control they gate) are on in this
    domain: the [?log] of the innermost enclosing {!Autotune_core.Make.tune} or
    [Train.tune_placements] call that passed one, else config [autotune_log] at [true]. Its [crown]
    level leaves this off: that level prints only each call's [autotune-crown:] line
    ({!crown_fields}), which a [?log] override turns on ([true]) or off ([false]) together with the
    rest. *)

val with_streams : ?log:bool -> ?progress:bool -> (unit -> 'a) -> 'a
(** [with_streams ?log ?progress f] runs [f] with {!log_enabled} and {!progress_enabled} overridden
    by whichever of the two is given, in the calling domain only, restoring the enclosing settings
    on return or exception. It is how {!Autotune_core.Make.tune} and [Train.tune_placements] scope
    their arguments; an omitted argument leaves the enclosing setting in place. *)

val progressf : ('a, unit, string, unit) format4 -> 'a
(** Writes one progress line (prefix and [wall_s] added) when {!progress_enabled}; the format
    supplies [event=...] and the rest. *)

val progress_ms : float -> string
(** A time in milliseconds as progress lines print it: [%.4f], or [none] when not finite. *)

val progress_stopwatch : unit -> unit -> float
(** Starts a clock; the returned function reads the seconds since. *)

(** {2 Objectives and admission} *)

val timing_string : timing_mode -> string
(** The mode's canonical spelling ([isolated] / [queued]) — what a cache key's ["timing"] component
    carries, what a report's mode is rendered as, and the round trip of {!timing_of_setting}. *)

val timing_of_setting : string -> timing_mode
(** Parses the [autotune_timing] spelling ([isolated] / [queued], case- and space-insensitive);
    raises {!Utils.Invalid_config_value} naming [autotune_timing] on anything else. *)

val configured_timing : unit -> timing_mode
(** The configured timing objective ([autotune_timing]), read through
    {!Ir.Schedule_cache.configured_timing_objective}; raises {!Utils.Invalid_config_value} on an
    unknown spelling. *)

val admitted_timing_ms : timing_result -> float option
(** The shared admission gate for the consumers that RANK: candidate selection, the calibration
    rows, the roofline consistency check, cache attribution. Returns a positive finite [ms] only for
    an uncontended result; a refused or degenerate result is [None]. Deliberately NOT the gate for
    {!queued_batch_depth_with_cap}, which chooses a scale rather than consuming a measurement
    (gh-ocannl-888). *)

val timing_admission : timing_result -> batch_admission
(** The admission verdict of one timing window, naming the cause of a refusal (gh-ocannl-1517):
    [Admitted] exactly when {!admitted_timing_ms} is [Some]. A refusal names the first cause that
    holds of [unbatched] ({!field-unbatched}), an unreadable reading (a minimum that is not finite
    and positive: a clock that resolved nothing) and [contended] ({!field-contended}). The reading
    precedes contention because a non-positive minimum is also the dispersion check's floor, against
    which every positive sample reads as a stall: such a window is usually [contended] as well, and
    named so it put a clock that resolved nothing down to a loaded host. What the search counts per
    cause in {!report}, what its [NOT TIMED] log lines name, and the [admission] of each
    {!timing_call} all come from here -- the last applied to the PHYSICAL reading, as calibration
    took it, before the test scopes and {!on_candidate_measured} act on admission (see
    {!with_contended_test_windows}). Exposed for tests. *)

val batch_settle_name : batch_settle -> string
(** The settle's spelling in the calibration TSV and the benchmarks' timing trace and result line:
    {!Ir.Cost_model.Calibration.settle_name}. *)

val batch_admission_name : batch_admission -> string
(** Likewise: {!Ir.Cost_model.Calibration.admission_name}. *)

(** {2 Calibration, windows and their observers} *)

val queued_batch_ms : float
(** The wall time, in milliseconds, one {!Queued} batch aims for (10 ms). Exposed so a test can
    state a batch-wall bound against the policy's own target rather than a copy of it. *)

val queue_calibration_wall_ms : float
(** The wall budget, in milliseconds, on one CUDA/HIP queued calibration's batch probes
    (gh-ocannl-1098): eight target-sized twelve-minimum probes. Once the probes' summed wall reaches
    it, no further validation, confirmation or retry starts and the calibration ends unresolved, for
    the wall-bounded fallback to decide from what was measured; only the one rescue probe may
    follow. Exposed so a test states the budget against the policy's own value. *)

val queue_batch_probe_runs : int
(** The minima one queued calibration batch probe takes when its wall stays within twice the target
    (12); an over-target probe may stop at three. Exposed so a dispatch bound is stated against the
    policy's own count. Exposed for tests. *)

val queue_calibration_max_probes : int
(** The most batch probes one CUDA/HIP queued calibration dispatches (9): the provisional probe,
    four validations, a confirmation, its stall retry, a sampled shallower crossing, and the rescue.
    Enforced alongside {!queue_calibration_wall_ms}: once all but the last have started, only the
    rescue may follow. Exposed so {!Autotune_core.Make.time_routine}'s dispatch maximum is stated
    against it. *)

val slow_singles_ratio : float
(** How many times the batch target ({!queued_batch_ms}) a CUDA/HIP queued calibration's
    synchronized singles must read for depth 1 to be kept without the provisional depth-2 probe (2,
    gh-ocannl-1627). Past it the probe can move the depth only on a fixed synchronization term of at
    least the target, over a hundred times the round trip batching amortizes, so the probe's six
    launches are skipped: on gfx1151 they were ~0.8 s of a ~3 s per-segment single. Exposed so a
    test states the boundary against the policy's own value. *)

val max_depth_validation_probes : int
(** The maximum number of queued depth validations (4), including measured doublings toward an
    unmeasured cap. Exposed so synthetic timing fixtures hold convergence against its probe budget.
    Exposed for tests. *)

val queue_depth_projection_factor : int
(** How far past the deepest batch it probed a CUDA/HIP queued calibration may settle, as a multiple
    of that depth (2, one doubling; gh-ocannl-1100). An affine projection or a linear scale can land
    far past every measured batch, where a queue cost may jump unseen; the settled depth is capped
    here after calibration ends. A projection to an unmeasured cap in depth validation uses its
    remaining probes to walk toward it by this factor (gh-ocannl-1144). Exposed so a test states the
    bound against the policy's own factor. *)

val queue_depth_cap_for_backend : Ir.Backend_intf.backend_facts -> int
(** Queue-memory bound selected by the backend's [queued_timing] fact: 2048 under [Queued_deep]
    (CUDA/HIP), and the historical 200 under [Queued_legacy] (cc/Metal). Exposed with the
    neighboring pure calibration seams so the backend scoping of gh-ocannl-892 is pinned without
    running a full search. Exposed for tests. *)

val queued_batch_depth_with_cap : max_depth:int -> timing_result -> int
(** How many launches {!Queued} puts in one batch, given an estimate of what one launch plus one
    synchronization costs. Aims at ~10 ms of wall time per batch, capped at [max_depth] launches
    ({!queue_depth_cap_for_backend}'s value, 2048 on CUDA/HIP) and floored at 1 — so a routine at or
    above the target is batched at depth 1 and measured exactly as {!Isolated} measures it, and a
    microsecond routine cannot mint an unbounded batch. A non-positive or NaN estimate is a clock
    that resolved nothing rather than a zero-cost kernel and batches at the cap; an infinite one
    floors at 1, the far end of the scale the policy is for. Total, over every float and every
    verdict: a positive subnormal estimate saturates rather than raising. Exposed because those two
    boundaries are what a regression would cross silently: a depth stuck at 1 turns a queued search
    back into an isolated one.

    [contended] is deliberately unread (gh-ocannl-888). The 2x-majority rule judges a ~10 ms batch,
    while this estimate is one dispatch plus one synchronization, whose dispersion on a GPU is the
    round trip's own tail; refusing on it starved every search on both GPU backends. A depth is not
    a measurement — an overestimate only shortens the batch, an underestimate is capped — and a
    deeper batch is the remedy for that dispersion, so the refusal belongs downstream in the timed
    loop, where the window judged IS a batch. Exposed for tests. *)

val rescue_depth : observed:(int * float) list -> int option
(** The depth of the one rescue probe a CUDA/HIP calibration makes before refusing a candidate whose
    single launch owed it a batch but whose calibration settled at depth 1 (gh-ocannl-1098), from
    every [(depth, minimum wall)] it measured: the shallowest batch over the target, projected
    linearly down to 80% of the target to leave room for noise (gh-ocannl-2061), at least 2 and
    strictly shallower than that batch; [None] when no depth lies between. The rescue must still
    measure a batch within the full target. Exposed so a test can tell the rescue from the probes
    before it. *)

exception Timing_hopeless of hopeless
(** Raised by {!sample_window} when its [hopeless] answers, and so by
    {!Autotune_core.Make.time_routine} and the calibration helpers given a [hopeless_against]
    reference. *)

val sample_window :
  ?prior:timing_sample list ->
  ?hopeless:(timing_sample list -> hopeless option) ->
  ?bounded:(timing_sample list -> bool) ->
  repeats:int ->
  sample:(unit -> timing_sample) ->
  unit ->
  timing_sample list
(** The sampling policy shared by calibration and the timed loop (gh-ocannl-855), returning the
    window itself, oldest first; {!window_result} reads it. A window neither [bounded] nor
    [hopeless] stops early takes at least [max 16 repeats] samples; after that floor is met, it tops
    up until their accumulated [per_launch_ms] reaches ~25 ms or 64 samples have been taken. Thus
    [repeats > 64] deliberately overrides the top-up limit. [prior] (default empty) is a window
    already taken, which the loop resumes under the same stopping rule rather than restarting
    (gh-ocannl-1074): a resumed window stops exactly where one uninterrupted window over the same
    samples would, so it takes no fresh sample when [prior] already meets the floor and the top-up
    budget. [hopeless] (default: never) is asked after every fresh sample with the window so far,
    oldest first, and when it answers the loop raises {!Timing_hopeless} at once (gh-ocannl-1527).
    [bounded] (default: never, gh-ocannl-1666) is asked before each fresh sample once the window
    holds [max 1 repeats] samples; when it answers [true] the window ends there and is returned --
    an admitted reading, unlike a hopeless one. {!window_bounded} is the rule the tuner passes.
    Exposed for tests. *)

val window_result : timing_sample list -> timing_result
(** A window's reading: its minimum [per_launch_ms], its sample count, its [spread], and a
    dispersion-only verdict, as both [dispersed] and [contended]: at least half the raw
    [contention_ms] samples exceed their minimum by 2x. A minimum that is non-positive or non-finite
    is refused by {!admitted_timing_ms} instead. Exposed for tests. *)

val hopeless_ratio : float
(** 4: how far over its reference a window's minimum must be for {!hopeless_window} to cut it --
    twice the 2x {!window_result} ratio at which a sample counts as a stall. Exposed for tests. *)

val hopeless_min_samples : int
(** 3: the fewest samples {!hopeless_window} cuts on. Exposed for tests. *)

val seeded_hopeless_ratio : float
(** 1.05: the ratio {!Autotune_core.Make.tune} cuts a seeded single's window at (gh-ocannl-1697),
    where {!seeded_hopeless_cut} is on (it is off by default), against what that reading must
    undercut to matter -- the running seeded composite, or the beam's bar where that is higher. A
    seeded single is the seeded plan with one choice changed, so it reads within a few percent of
    its reference (on the gh-ocannl-1664 measurement of [gpt2_mini_train] on HIP, a median 1.035x
    the running best, the slowest 1.6x), and {!hopeless_ratio} would cut none of them. What bounds
    this cut is the window's own noise rather than a stall: noise only adds time, and those windows'
    medians sat within 2% of their minima, so a full window reading under the reference needs every
    one of its first samples more than 5% over a later one. The stated boundary is
    {!hopeless_window}'s at this ratio: a uniform delay of more than 5% over the first samples that
    then leaves. Exposed for tests. *)

val baseline_window_ms : float
(** 3000: the sampled time at which the serial baseline's timing window may end ({!window_bounded},
    gh-ocannl-1666). Exposed for tests. *)

val wait_bound_floor_s : float
(** The floor of {!wait_bound_s}, in seconds (60 s). On macOS, a never-ending kernel can outlast
    WindowServer's 40 s userspace watchdog and cost the login session before this floor expires; an
    expiry ends only the host wait, not the kernel, which keeps holding the GPU until the process
    exits (gh-ocannl-2895). Exposed for tests. *)

val wait_bound_multiple : float
(** The multiple of the reference wait in {!wait_bound_s}. Exposed for tests. *)

val wait_bound_s : ?reference_ms:float -> depth:int -> unit -> float
(** The host-side bound, in seconds, on one wait of a tuner timing window that closes [depth]
    launches (gh-ocannl-2134): [max wait_bound_floor_s (wait_bound_multiple * depth * reference)],
    with [reference_ms] the larger of the incumbent's admitted per-launch reading and the window's
    own completed waits' per-launch wall; the floor alone where it is absent, non-finite or not
    positive. An expiry raises {!Ir.Schedule_outcome.Wait_bound_expired}, a decline that may have
    written, so the search counts it once and ends; the device is left marked
    ({!Ir.Backend_intf.Device_wedged}). Exposed for tests. *)

val window_bounded : ?at_least_ms:float -> bound_ms:float -> timing_sample list -> bool
(** Whether a timing window, oldest sample first, has sampled enough to end before its sample floor
    and still be ranked (gh-ocannl-1666): at least {!hopeless_min_samples} samples, which
    {!window_result} does not find dispersed, whose minimum [per_launch_ms] is finite, positive and
    at least [at_least_ms] (default 0), and whose [per_launch_ms] sum to at least [bound_ms].
    {!Autotune_core.Make.tune} bounds the serial baseline's window alone, at {!baseline_window_ms}:
    on cc a seconds-long serial step paid the sixteen-sample floor in full (56-80 s per
    [gpt2_mini_train] placement arm). The floor is there for sub-millisecond kernels, whose min-of-3
    is launch jitter; a window under the bound keeps it. Noise only adds time, so a bounded reading
    is at least the full window's: the baseline can lose a near-tie it would have won, never win one
    it would have lost. The candidates keep the floor. [at_least_ms] gates a queued calibration's
    singles as {!hopeless_window}'s does. Exposed for tests. *)

val hopeless_window :
  ?ratio:float -> ?at_least_ms:float -> reference_ms:float -> timing_sample list -> hopeless option
(** Whether a timing window, oldest sample first, may end before its sample floor because its
    candidate is out of the running against [reference_ms] -- the reading its caller ranks it by
    (gh-ocannl-1527): at least {!hopeless_min_samples} samples, whose minimum [per_launch_ms] is
    finite, over [ratio] (default {!hopeless_ratio}) times the reference and at least [at_least_ms]
    (default 0), and which {!window_result} does not find dispersed. [None] for a reference that is
    not finite and positive. {!Autotune_core.Make.tune} passes {!seeded_hopeless_ratio} for a seeded
    single's window, whose argument is that constant's.

    Why it cannot flip a ranking within the noise the timing rules bound: noise only adds time, so a
    window's minimum only falls; the full window could read under the reference only if every sample
    so far were inflated beyond twice the stall ratio, and a stall that spares some sample leaves
    the minimum clean, while one that inflates most but not all of them disperses the window, which
    then never cuts. The stated boundary: a co-tenant that delays every one of the first samples
    uniformly by more than the ratio and then leaves is not detected -- the uniform delay the
    admission rule already accepts as a valid reading of a whole window.

    [at_least_ms] is how {!Autotune_core.Make.time_routine} gates a queued calibration's
    synchronized singles: it passes {!queued_batch_ms}, the minimum at which cc and Metal settle at
    depth 1, where the singles are the reading. On CUDA/HIP a depth-2 probe follows and could settle
    deeper; a single of at least the target over the ratio stays out of the running at any depth
    unless the fixed per-batch synchronization term exceeds three quarters of it (7.5 ms, against a
    ~60 us round trip). Exposed for tests. *)

val dispersion_policy_for_backend : Ir.Backend_intf.backend_facts -> dispersion_policy
(** [Attribute_dispersion] where the backend's facts state [host_load_attributable] (the CPU
    backends), [Refuse_dispersed] elsewhere: host CPU accounting cannot see a device co-tenant, and
    Metal's queued retry is for a transient device-scheduler burst. On a quiet many-core host a
    many-thread cc routine's own run-to-run spread meets the 2x rule (step p90 1.7-4.9x p10 on a
    32-thread Zen 5, gh-ocannl-1482), and refusing it made every search there uncacheable. Exposed
    for tests. *)

val attribute_dispersion : Utils.Host_load.verdict -> timing_result -> timing_result
(** Pure. A window that is [dispersed] and [contended] is admitted ([contended] cleared, [dispersed]
    and [spread] kept) on a [Quiet] verdict; every other window and verdict is returned unchanged. A
    co-tenant refuses only a dispersed window: a window that is not dispersed is admitted under load
    exactly as before, since a uniformly delayed window is a valid reading. An [Unavailable] signal
    keeps the refusal: no evidence of quiet is not evidence of it. Exposed for tests. *)

val search_measurements_cacheable : nothing_timed:bool -> timings_contended:int -> bool
(** Pure cache-policy seam (gh-ocannl-855). A search result is cacheable only when at least one
    candidate was timed and no timing window was refused as unusable. The current call may still
    ship its best usable candidate, but an incomplete measurement set must be retried by a later
    cache-cold search. Exposed for tests. *)

val fit_queued_batch_depth_between_with_cap :
  keep_depth2_base:bool ->
  max_depth:int ->
  base_depth:int ->
  base_ms:float ->
  probe_depth:int ->
  probe_ms:float ->
  int * float * affine_fit
(** Refines a queued depth from two batch observations: the wall minimum [base_ms] of a batch at
    [base_depth] (the synchronized single-launch minimum at depth 1) and [probe_ms] at the deeper
    [probe_depth]. Returns the final depth, at most [max_depth], its estimated whole-batch wall, and
    the fit that chose it. When [keep_depth2_base] is [true] (synchronized singles below the target
    owed a queued batch), a resolved shallower-crossing fit whose base is a depth-2 batch with fixed
    term below the target and marginal work within it retains depth 2 ([Fit_boundary_floor],
    gh-ocannl-1184) instead of projecting to depth 1; when [keep_depth2_base] is [false], or for any
    other fit (fixed-dominated, marginal work above the target, or [base_depth <> 2]), a resolved
    fit floors at 1. The two observations separate fixed synchronization cost from marginal launch
    cost, so even a shallow provisional batch reaches the ~10 ms contention scale rather than
    counting a fraction of the fixed cost against every launch. Where a resolved fit's crossing lies
    between the base and the probe, a probe exactly at the target keeps its depth and one that
    overshoots is interpolated back inside that bracket; a fixed term at or over the target instead
    sizes the batch by one target of marginal work, and the returned [verdict] names which branch
    chose the depth. An already-target-sized [base_ms] is retained only when the pair's inferred
    fixed component is below the target and no more negative than a quarter of the larger of the
    target and [base_ms] (the noise tolerance matching the 25% confirmation step, relative to the
    base's wall since gh-ocannl-1098 so that a slow candidate's slightly superlinear pair still
    fits), and only when the base is the fit's first target crossing; a resolved base further over
    the target projects to that crossing instead, shallower than the base. This is the
    depth-separated confirmation that keeps a shared fixed stall or a physically invalid fit from
    selecting a shallow final depth while preserving legitimate submit/sync overhead. An unresolved
    pair requests a doubled retry and returns [nan] for the wall rather than jumping to the cap or
    labeling the shallow probe as a cap-wall estimate; repeated unresolved batch pairs eventually
    reach [max_depth], which {!calibrate_and_time_with_retry_observer} then bounds by the deepest
    depth measured within the target (gh-ocannl-1096). Exposed as the deterministic calibration
    policy seam for tests. *)

val install_timing_call_observer : (timing_call -> unit) -> unit
(** Adds an observer of every {!Autotune_core.Make.time_routine} /
    {!calibrate_and_time_with_retry_observer} call that returns IN THE CALLING DOMAIN, for the rest
    of the domain's life, after the observers already installed there. Trace-only (gh-ocannl-1263):
    observing changes nothing measured or ranked -- an observer that raises is reported on stderr
    and dropped (a process-fatal exception excepted), so the call still returns its reading
    (gh-ocannl-2246) -- and a search running in another domain neither reaches nor disturbs it — the
    treatment [autotune_log] got for searches in different domains (see {!with_streams}). A newly
    spawned domain starts with none. How the benchmarks' [BENCH_TIMING_TRACE] is installed. No
    configuration selects it. *)

val install_compile_observer : (compile_record -> unit) -> unit
(** Adds an observer of every compile a {!Autotune_core.Make.tune} call IN THE CALLING DOMAIN makes,
    as {!install_timing_call_observer} does for timing calls: trace-only, per domain, observers
    called in installation order. How the benchmarks' [BENCH_TIMING_TRACE] prints compiles. *)

val with_timing_call_observer : (timing_call -> unit) -> (unit -> 'a) -> 'a
(** [with_timing_call_observer f body] runs [body] with [f] added as by
    {!install_timing_call_observer}, restoring the domain's observers on return or exception, so
    scopes nest. *)

val install_timing_call_raised_observer : (timing_call_raised -> unit) -> unit
(** Adds an observer of every tagged {!Autotune_core.Make.time_routine} call that raises IN THE
    CALLING DOMAIN after its pre-dispatch validation began, for the rest of the domain's life, after
    the observers already installed there -- {!install_timing_call_observer}'s sibling for the calls
    that return no record (gh-ocannl-2246). Called where the exception leaves the call, before the
    search's failure boundary classifies it; trace-only: the observer cannot catch the failure, and
    an observer that raises is reported on stderr and dropped (a process-fatal exception excepted),
    so the observers after it still see the call and the call's own exception propagates unchanged,
    with its backtrace. How the benchmarks' [BENCH_TIMING_TRACE] names each raised call's candidate
    and exception and prints the calibration it had finished. No configuration selects it. *)

val with_timing_call_raised_observer : (timing_call_raised -> unit) -> (unit -> 'a) -> 'a
(** [with_timing_call_raised_observer f body] runs [body] with [f] added as by
    {!install_timing_call_raised_observer}, restoring the domain's observers on return or exception,
    so scopes nest. *)

exception Timing_stopped
(** Raised by {!Autotune_core.Make.time_routine} when its [stop] answers [true] (gh-ocannl-1556). *)

val calibrate_and_time_with_retry_observer :
  hopeless_against:float option ->
  prior_depth:int option ->
  on_retry:(unit -> unit) ->
  on_call:(timing_call -> unit) ->
  phase:string option ->
  retry_contended:bool ->
  dispersion:dispersion_policy ->
  timing:timing_mode ->
  repeats:int ->
  queue_depth_cap:int ->
  batch:(int -> float) ->
  timing_result
(** {!Autotune_core.Make.time_routine} after its warmup — the calibration and the timed loop, the
    domain's {!with_timing_call_observer} observers included — with the device reduced to
    [batch depth], which must dispatch [depth] launches back to back, synchronize once and return
    the wall in milliseconds. [queue_depth_cap] is {!queue_depth_cap_for_backend}'s value for the
    backend being modelled; it also selects between the CUDA/HIP affine calibration and the
    historical cc/Metal single estimate. Exposed so a test can drive the whole timing policy on an
    injected clock and count its launches exactly (gh-ocannl-1074). [retry_contended] is
    {!retry_contended_window_for_backend}'s value for the backend being modelled; it enables one
    retry only under [Queued], never [Isolated]. [dispersion] is the policy
    {!Autotune_core.Make.time_routine} picks with {!dispersion_policy_for_backend}. [on_retry] runs
    once when a fresh contention retry starts, before any retry dispatch; [on_call] receives the
    call's {!timing_call} record as {!Autotune_core.Make.time_routine}'s does, its [setup_ms] timed
    from this call's own start and its [tagged] false. [phase] is reported as {!batch_decision}'s,
    and [hopeless_against] ([None]: never) cuts as {!Autotune_core.Make.time_routine}'s does, and
    [prior_depth] ([None]: none) settles as its does. *)

val retry_contended_window_for_backend : Ir.Backend_intf.backend_facts -> bool
(** Whether a backend's contended queued windows get one immediate retry: its
    [retries_contended_window] fact (Metal only). Exposed for tests. *)

(** {2 Test seams} *)

module Seam : sig
  type 'a t
  (** A test seam of the search: one value PER DOMAIN (the treatment the timing-call observers got,
      gh-ocannl-1263). A domain's searches call the value set in that domain; a search in another
      domain neither reaches nor disturbs it, so searches in different domains -- which take turns,
      {!Concurrent_search} -- can each be observed and injected into on their own. A newly spawned
      domain starts with the seam's default. Unlike {!install_timing_call_observer}, setting a seam
      REPLACES its value rather than chaining onto it: a caller that wants the enclosing value too
      reads it with {!get} first and calls it. *)

  val get : 'a t -> 'a
  (** The calling domain's current value. *)

  val set : 'a t -> 'a -> unit
  (** Replaces the calling domain's value for the rest of the domain's life (or until set again);
      what a long-lived harness installs. *)

  val with_value : 'a t -> 'a -> (unit -> 'b) -> 'b
  (** [with_value seam v body] runs [body] with the calling domain's value replaced by [v],
      restoring the previous value on return or exception, so scopes nest. *)

  (**/**)

  val make : 'a -> 'a t
end

val on_candidate_preflight : (string -> unit) Seam.t
(** Fault-injection seam for the pre-dispatch containment tests (gh-ocannl-564), called with a
    routine's name inside the {!Ir.Schedule_outcome.Preflight} region of its timing run, just before
    [Context.check_launch_bindings]. Raising from it classifies exactly as a real per-candidate
    validation failure does: for a candidate a contained decline under
    [Unclassified_key (Preflight, _)]; for the baseline the propagating pre-search failure a
    baseline timing failure always is.

    It exists because even the per-candidate trigger — an out-of-range static binding — needs a
    candidate whose static ranges differ from its siblings' to arise naturally, which the preset
    families do not supply. The lineage-wide triggers cannot be reached through it at all any more:
    [Context.check_lineage_runnable] runs outside this region (gh-ocannl-569), so injecting one of
    their exceptions here exercises the containment machinery with a realistic payload but does not
    mirror where a real one is now raised. Default a no-op; no configuration selects it. *)

val on_candidate_timed : (string -> timed_so_far:int -> unit) Seam.t
(** Observation seam for the containment tests (gh-ocannl-898), called with a routine's name each
    time a timing run's window yields an admitted measurement — the moment the search's
    [candidates_timed] accounting grows, for the dispatched baseline and candidates alike.
    [timed_so_far] is that accounting's own value after this admission — what a report cut at this
    instant would state as [candidates_timed] — passed so a precondition of the form "the arm under
    injection has timed N candidates" pins the tuner's number rather than maintaining a second
    counter that can drift from it. {!on_candidate_preflight} is upstream of the window's verdict
    and not a substitute: under the {!Queued} objective a preflighted run can still be refused (a
    contended window, a degenerate clock reading; gh-ocannl-855) and then times nothing, so counted
    in preflights such a precondition fires, on a loaded device, on an arm whose report says it
    timed nothing. Default a no-op; no configuration selects it. *)

val on_candidate_callback :
  ([ `Timed | `Calibration ] -> candidate_ms:float -> incumbent_ms:float -> unit) Seam.t
(** Default-no-op fault-injection seam immediately before each post-admission callback. The times
    are the admitted measurements the search ranks, after {!on_candidate_measured}; a strictly
    larger [candidate_ms] selects a nonwinner while an already measured incumbent exists. *)

val on_candidate_measured : (label:string -> digest:string -> float -> float) Seam.t
(** Measurement seam (gh-ocannl-1027), called once per ADMITTED timing window — the dispatched
    baseline's (label ["baseline"]), each candidate's, and each beam-finals re-timing's
    (gh-ocannl-1635, under the contender's own label and digest, after the search's windows) — with
    the candidate's label, its schedule digest and the admitted time in milliseconds. The returned
    time replaces the reading before the admission gate, so it is what the search ranks, records and
    reports: the beam, the best-so-far incumbent, {!on_candidate_callback},
    [report.best_ms]/[baseline_ms], the calibration rows and the schedule cache's stored times. A
    refused window (contended, unbatched, or a degenerate clock reading) never reaches it unless the
    test explicitly opts into {!with_uncontended_test_windows}; degenerate readings still never
    reach it. A returned time that is not finite and positive refuses the window the way a
    degenerate reading does, and is counted as one ([timings_unreadable]). It must return rather
    than raise: it runs outside the search's containment boundaries. It exists so a test about the
    nonwinner paths can pin the ranking — make the first admitted window the fastest and every later
    one slower — instead of depending on the machine's timings. The default is the identity and no
    configuration selects it. *)

val with_uncontended_test_windows : (unit -> 'a) -> 'a
(** Explicit test-only scope (gh-ocannl-1156) for scripted measurements: clear the physical window's
    contention flag before candidate admission and {!on_candidate_measured}, and, where a script is
    in force, its [unbatched] flag (gh-ocannl-1995): both are verdicts on the host's load, so what a
    scripted search admits, ranks and stores is the script's. Invalid physical or scripted readings
    still refuse admission, and so does an unbatched window with no script, whose depth-1 reading
    would rank. Calibration and dispatch remain real. Restores the previous mode on return or
    exception, including for nested scopes. No configuration selects it; normal searches retain
    production contention refusal. Like the {!Seam} test hooks it is per domain: it covers the
    searches the calling domain runs, and neither reaches nor disturbs a search in another domain.
*)

val with_contended_test_windows : (unit -> 'a) -> 'a
(** The opposite test-only scope (gh-ocannl-1517): SET every window's contention flag before
    candidate admission, the baseline's included, so a test can drive the contention refusal's
    accounting ([contention_refusals], [baseline_refusal], the [NOT TIMED] lines) on any host, as
    {!on_candidate_measured} drives the degenerate-reading one. Only the flag: a window that is
    unbatched or unreadable keeps that cause, which {!timing_admission} names first. The innermost
    of it and {!with_uncontended_test_windows} applies; restoration, nesting and per-domain scope as
    there. Like that scope and a scripted {!on_candidate_measured} reading, it acts downstream of
    the timing call's own record: each {!timing_call}'s [admission] and the report's
    [timing_decisions] keep recording the physical reading (a forced window there reads as admitted,
    as a cleared one reads as contended), while the report's refusal counts and [baseline_refusal]
    follow the scoped verdict. A test reading the two side by side relies on that split, as
    [autotune_measured_refusal] does to tell the host's refusals from the seam's. Both scopes also
    set the flags of the {!timing_result} that {!Autotune_core.Make.time_routine} itself RETURNS,
    exactly as admission does (the two applications agree): a test timing a routine directly, as
    [autotune_timing_modes] does, reads the scoped verdict there, so a hatched claim over that
    reading is driven through its bypass on a host that never contends (gh-ocannl-996's bypass path,
    on cc). No configuration selects either scope, and no library or [bin/] caller enters one. *)

val host_load_reading : (unit -> Utils.Host_load.reading option) Seam.t
(** The host-load signal an {!Attribute_dispersion} timing call reads around its window
    (gh-ocannl-1558), as a seam so a test supplies load evidence independently of its clock. Default
    {!Utils.Host_load.read}; no configuration selects another. Per domain, like every {!Seam}.

    With config [autotune_log_host_load=true] (gh-ocannl-1640, default [false], read per window),
    every {!Attribute_dispersion} timing window that reaches host-load classification writes one
    flushed line to stderr:

    {v
    autotune-host-load: verdict=<verdict> foreign=<f> bar=<f> allowance=<f> span_s=<f> window_s=<f> busy_s=<f> own_s=<f> padded=<bool> dispersed=<bool> spread=<f> depth=<n> samples=<n> admission=<admission>
    v}

    formatted through {!Utils.Host_load.format_detail} with [none] for absent or non-finite floats.
    Windows cut early by [Timing_hopeless] or a search budget stop unwind before host-load
    classification and emit no line (matching {!timing_call}); {!Refuse_dispersed} (GPU) timing
    calls read no host-load counter and emit no lines. *)

val on_batch_wall : (depth:int -> ordinal:int -> float -> float) Seam.t
(** The scripted clock for an executed search (gh-ocannl-1558): {!Autotune_core.Make.time_routine}
    passes every batch wall it measures through it -- the warmup's excluded -- with the batch's
    depth and the call's 0-based batch ordinal, so a test can make a real routine's windows
    dispersed and drive the ordinary admission path end to end. Default the identity; no
    configuration selects another. *)

val apply_measurement_seam : label:string -> digest:string -> timing_result -> timing_result
(** Candidate-window admission and scripted measurement, shared by real searches and deterministic
    opposing controls. Production refuses contended and unbatched windows before calling
    {!on_candidate_measured}; {!with_uncontended_test_windows} explicitly opts a scripted fixture
    out of those refusals only, and {!with_contended_test_windows} into the first for every window.
    Exposed for tests. *)

(** {2 One search at a time} *)

exception Concurrent_search of { holder : int; caller : int }
(** Raised by {!Autotune_core.Make.tune} and [Train.tune_placements] when another domain's search is
    running (gh-ocannl-1352): searches run one at a time per process. [holder] and [caller] are the
    two domains' ids ([Domain.self ()]). The compile path a search drives keeps process-wide state
    that was never made safe for two domains at once (tensor-node registries and uid counters, the
    lowering's analysis cache, a device's constant buffer cache, Base hash tables throughout), so a
    second search is refused before it does anything -- before it resolves a setting, compiles,
    emits a report or calls a seam -- rather than left to race the first. Searches in different
    domains taking TURNS are supported, and what the per-domain {!Seam}s, streams and observers are
    for. *)

val exclusive_search : (unit -> 'a) -> 'a
(** [exclusive_search f] runs [f] as this process's one search: raises {!Concurrent_search} when
    another domain is inside [exclusive_search], and otherwise holds the search for [f]'s duration,
    releasing it on return or exception. Nested calls in the holding domain proceed, so a search
    started inside a search of the same domain (the arms of [Train.tune_placements], a [?report]
    callback that tunes) is not refused. {!Autotune_core.Make.tune} runs inside it; a caller
    wrapping several searches that must not interleave with another domain's (as
    [Train.tune_placements] does) takes it for the whole span. *)

(**/**)

(* Harness-internal helpers consumed by [autotune.ml]; hidden from published docs while included
   through this signature. *)

val crown_enabled : unit -> bool
val logf : ('a, unit, string, unit) format4 -> 'a
val seconds_since : Mtime_clock.counter -> float
val refusal_reason : batch_admission -> string
val measurement_is_physical : unit -> bool
val scoped_window_contention : timing_result -> timing_result

module Observer : sig
  type 'a t

  val notify : 'a t -> 'a -> unit
end

val compile_observer : compile_record Observer.t

val report_timing_call_raised :
  label:string ->
  search_phase:string option ->
  timing_phase:Ir.Hip_timing_phase.probe_event option ->
  calibration:completed_calibration option ->
  finals:bool ->
  exn ->
  unit

val publish_timing_call : on_call:(timing_call -> unit) -> timing_call -> unit

val calibrate_and_time_from :
  window_bound_ms:float option ->
  hopeless_against:float option ->
  hopeless_ratio:float ->
  prior_depth:int option ->
  phase:string option ->
  started:Mtime_clock.counter ->
  on_calibrated:(completed_calibration -> unit) ->
  on_retry:(unit -> unit) ->
  retry_contended:bool ->
  dispersion:dispersion_policy ->
  timing:timing_mode ->
  repeats:int ->
  queue_depth_cap:int ->
  batch:(int -> float) ->
  timing_result * timing_call
