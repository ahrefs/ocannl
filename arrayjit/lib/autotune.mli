open Base
(** {1 Empirical schedule search (autotuning)}

    tinygrad-style beam search over {!Ir.Schedule} transforms, timed on the real device
    (docs/design/schedule-ir-optops.md; the search-harness half of the OptOps port). {!Make.tune} is
    a drop-in replacement for {!Context.compile}: it compiles candidate schedules through the
    [?lowered_transform] seam, times each on the context's device, and returns the routine of the
    fastest one. Every candidate (and the winner replay) derives from a hermetic copy of the {e one}
    base lowering captured at the start — each candidate compile's own fresh lowering is ignored,
    because timing runs settle tensor-node value bounds and later lowerings can fold guards or
    re-segment fission differently, silently corrupting digest comparisons and replays. Winning
    schedules are persisted, in the structurally-rebindable saved form of {!Ir.Schedule_cache}, to a
    disk cache keyed by the code's canonical digest and the backend, so a re-run of the same program
    skips the search (cross-process replay is guarded by digest equality against that process's own
    base lowering).

    The candidate space:

    - {b Whole-routine presets}: the serial baseline, the default annotator, and a block-size sweep
      through {!Ir.Schedule.default_gpu}. On GPU backends the serial baseline (and any candidate
      that degenerates to it) is enumerated but never dispatched: with no hardware dimension bound
      the whole routine runs in one work-item, which cannot win and whose cost is unbounded — hours
      of uninterruptible dispatch on a device shared with the display (gh-ocannl-532). It keeps its
      role as the search's starting point for menu moves and as the code every candidate derives
      from; it just carries no measurement. On CPU backends it runs at full single-core speed and is
      timed as before. Every such refusal enters the report's decline census under
      [Not_dispatched_key] (gh-ocannl-543): [candidates_timed] alone cannot distinguish a GPU search
      whose serial candidates were all refused from one whose candidate space was empty. Beam rounds
      expanding an incumbent that was never dispatched propose only the moves that can bind a
      hardware dimension ([Tensorize], placement retypes); the rest are pruned before compile and
      counted in the same census. These refusals, and the search's dedup of a candidate whose code
      an earlier one already compiled to, are decided inside the lowered transform, before codegen
      (gh-ocannl-1340): a refused or duplicate candidate, the GPU baseline included, costs no
      codegen, device compile or link. Separately, the baseline's compile is protected like any
      candidate's (gh-ocannl-533) where it reaches codegen (on CPU backends): a typed rejection — a
      large softmax/cross-entropy head whose unscheduled form exceeds the HIP scratch budget is the
      case in hand — declines the baseline ([baseline_declined] in the report, and its own key in
      the census rather than a [Not_dispatched] refusal, which would assert a reason that is not the
      one) and the search proceeds on the scheduled candidates, which fission and placement
      promotion routinely bring back within budget. Only the base lowering itself is indispensable:
      a failure before it is captured has no search to run and propagates.
    - {b Fissioned candidates}: the kernel-fission pipeline ({!Ir.Schedule.fission_scheduled}) with
      per-segment schedules — the same preset sweep per segment, and beam rounds that extend
      {e one segment at a time}. [`Zeros] segments keep the default zero-expansion; [`Solo] segments
      stay unscheduled. A fissioned winner is cached with its whole segmentation — each segment's
      kind, length and pre-schedule canonical digest, and its schedule, zero expansions included
      ({!Ir.Schedule_cache.saved_segment}, gh-ocannl-1164) — and replays by cutting there
      ({!Ir.Schedule.fission_replay}) rather than by re-segmenting under the current policy: a
      segmentation that no longer fits, or a segment whose digest differs from the saved one, fails
      the replay into a re-search. One seed uses the config-default thresholds, reproducing the
      untuned default pipeline exactly — so the winner is never worse than not tuning, even on
      launch-overhead-bound workloads where every aggressive preset loses to it; its measured time
      is surfaced as the report's [default_ms] reference (gh-ocannl-552). On CUDA and HIP, where the
      recipes' untuned compile ships the seeded plan ({!Make.seeded_default}) rather than that
      pipeline, the plan is seeded too, as the very FIRST candidate ({!val-seeded_plan},
      gh-ocannl-1388; its time is [seeded_ms]): a search that stops after its first timing, or whose
      every later window is refused, crowns the step that ships untuned; a refused window of the
      plan's own is retried once after the seed pass. Under config [model_default_schedule=true]
      (the [performance] and [approximate] profiles) the recipes' untuned compile is
      {!Make.model_default}'s pick instead, which no candidate reproduces (its placement pre-search
      changes the program), so there the floor is the seeded plan, not the step that ships untuned,
      until gh-ocannl-1253 starts the model's pick from this plan. Each preset is additionally
      seeded in a {e privatized} variant ({!privatize_extension}): per segment, every materialized
      read-modify-write accumulator is contracted into a per-thread register tile
      ({!Ir.Schedule.optop.Privatize}) over its serial reduction loop where the op's preconditions
      permit — a routine-local accumulator beats a device-memory RMW, and on Metal it sidesteps the
      volatile scalar-RMW workaround.
    - {b Matmul sketches}: when a matmul micro-kernel is detected, parameterized instantiations of
      the composed pipelines pinned by the schedule tests — register blocktiling (Split + Swap +
      shared Stage + Privatize + materializing Unroll) on GPU backends, operand packing (non-shared
      Stage + Privatize) on CPU backends — with dividing tile sizes. When the backend reports an mma
      capability, additionally the {e tensorized} pipelines (docs/design/tensorize-mma.md): Split
      into Grid blocks + [Tensorize] targeting [simdgroup_matrix]/tensor cores, both unstaged (one
      full-reduction [Tile_mma] block) and cooperatively staged through shared tiles (lane-aware
      Stage) — Stage-only by design, [Privatize] would move the accumulator into thread-space the
      MMA loads cannot address. On the C backends the tensorized whole-triple and Grid-split-row
      forms are seeded regardless of [limits.mma] — their [Tile_mma] renders as the register-tiled
      vector micro-kernel. Seeding matters because the beam cannot reach these compositions
      incrementally: a bare [Tensorize] from the serial baseline loses its round and is discarded
      before Grid retypes could join it. The sketches are seeded whole-routine {e and} per fission
      segment: on a fissionable computation, the fission segmentation is enumerated once and the
      sketch pipelines are instantiated for each segment where a matmul site is detected, the
      remaining segments keeping the default preset. The candidates replay that segmentation and
      find their segments in it by position ({!seg_key}, gh-ocannl-1243): segments of one structure
      are sketched together only when their placements agree too. GPU segments can carry a covering
      per-cell zero companion, mapped with the site's geometry; [Privatize] forwards its seed when
      its scope owns the whole reduction. Whole-node zeros retained by the policy (including CPU
      zeros) remain separate, and the accumulator init-load observes them. [Tile_mma] loads its
      accumulator fragment before the reduction. On GPU backends the segmentation is additionally
      enumerated under {!Ir.Schedule.fission_scheduled}'s [arity_cuts] (finer) mode (gh-ocannl-574):
      a segment carrying a companion that cannot follow its site's full arity — the lm_head GEMM
      with its max-logits row reduction — has every seed of the shared segment decline on companion
      coverage, and the finer cut frees the site into its own kernel; segments whose key is new
      versus the coarse segmentation seed [fine]-flagged singles, one composite recombines the fine
      keys' best-timed singles (coarse-timed bests staff the segments the finer cuts leave
      unchanged); a fine winner's cached segmentation is the fine one, so its replay needs no record
      of the mode.
    - {b Convolution sketches} (gh-ocannl-493): when a convolution accumulation site is detected
      ({!detect_conv}), the implicit-GEMM pipeline — the packing [Stage] serving as im2col, the
      micro-kernel the ordinary [Tile_mma]. On the C backends: serial and Grid-parallel flavors, the
      latter adopting the default preset's aligned whole-segment Grid geometry on merged segments
      (lenet's conv+bias/relu+pooling). On GPU backends with an mma capability: the staged flavor —
      outer output loops Grid-typed, both slices staged through cooperative shared tiles at the
      kernel-window anchor, the accumulator fragment resident across the window (gh-ocannl-480).
      Strided rows (stride-2 stems and downsample blocks) are seeded on both legs since the
      compacting [Stage] (gh-ocannl-502) packs the strided window densely.
    - {b Split-reduce seeds} (gh-ocannl-484 task 3): when a reduction-dominated site is detected
      ({!split_reduce_sites} — an rmw accumulation, or the gh-466 [Set_dynamic] scatter, whose
      target has little output parallelism while a long serial reduction loop feeds it: bias and
      weight gradients of convolutions, softmax denominators, skinny split-K GEMMs), the
      deterministic two-pass split reduction ({!Ir.Schedule.optop.Split_reduce}) with a few
      [num_blocks] values as the tunable. The prelude applies {e whole-routine before fission}: the
      per-block partials edge it mints is exactly the materialized cross-nest edge kernel fission
      cuts at, so the two passes compile as separate kernels with the event chain supplying the
      grid-wide synchronization the combine needs, and each segment then gets the default preset
      (the block loop parallelizes pass 1). Sites are seeded as singles plus one composite
      recombining each site's best-timed [num_blocks]. A split winner persists as prelude +
      post-prelude per-segment schedules; note the numerics pin — the combine tree is a function of
      the schedule, so retuning may change low bits (see the schedule-cache docs).
    - {b Beam-round menu actions} on the incumbents: dividing serial Splits, Swaps of perfect serial
      pairs, Unrolls, Retype-Vectorized on innermost loops (explicit SIMD on CPU including the
      reduction-chains rendering of accumulations — gh-ocannl-468 — while GPU accumulations stay
      excluded; 128-bit packed loads/stores on GPU — gh-ocannl-463), and Tensorize role permutations
      when the backend reports an mma capability — including the CPU backends, whose [Tile_mma]
      renders as the register-tiled vector micro-kernel (gh-ocannl-469). The loop enumeration
      descends into the [Local_scope] bodies the accumulation mints of [Unroll ~materialize:true] /
      [Partition] create (gh-ocannl-666, matching [Schedule.rewrite_loop]'s reach since
      gh-ocannl-639), so a materialized unroll or partition does not hide the segment/inner loops
      from later rounds; scope-nested loops are proposed only for the ops that survive scope nesting
      — [Tensorize]'s hardware lane loop does not, so its triples stay statement-level.

    Caveats (v1):

    - Timing runs execute the routine many times, and a training step trains on every run. The
      search therefore restores its lineage's state (gh-ocannl-1621): every node the computation
      writes that the lineage ([timing_ctx], else the caller's context) already holds a buffer for
      -- parameters, optimizer state, counters -- is copied to the host before the search's first
      timing window, written back before every later window, and once more when the call ends,
      however it ends (short of a poisoned lineage). Every candidate is thus timed from the same
      values, on the routine it ships, optimizer update included, and the lineage ends the call as
      the call found it. Within one window the runs still train from there. Initialize inputs before
      tuning: what is restored is what the lineage held, so the values a candidate is timed on are
      the caller's to choose (see [?timing_ctx]).
    - Timing uses wall clock around a device sync, so it includes queue overhead; times are
      min-of-N, where fast routines get extra runs beyond [repeats] until ~25 ms of accumulated
      per-launch samples — not queued-batch wall. Queued timing can consequently spend hundreds of
      milliseconds on its timed batches and calibration; {!Make.time_routine} documents the exact
      dispatch bounds. On sub-millisecond kernels a min-of-3 is launch-jitter roulette and can crown
      the wrong candidate. Static indices are bound to the midpoint of their declared ranges during
      timing and restored afterwards.

    Implementation note: the {e structured} half of the candidate space — matmul/conv site
    detection, the composed schedule pipelines those sites parameterize, and the refinement trees
    whose leaves are the seed lists — lives in [sketch_families.ml] and its interface
    ([Sketch_families]) is included directly below (gh-ocannl-580): {!sketch_params},
    {!detect_conv}, {!matmul_sketch_tree}, {!sketch_schedule}, {!sketch_path_traffic_floor}, and
    {!sketch_seed_params} all originate there. *)

include module type of struct
  include Sketch_families
end

(** The concrete types of this interface and the {!Driver} signature, declared once with their docs
    in [autotune_types.ml]. *)
include module type of struct
  include Autotune_types
end

(** {2 Candidate labels and the seeded candidate space} *)

val digest_tag : string -> string
(** The short tag of a candidate's post-schedule digest (the [~digest] {!on_candidate_measured}
    receives; a fissioned candidate's is its segments' digests joined by ['+']) that the
    [autotune_log] lines print and that a beam-round candidate's label names its parent by
    ([F_saved[N segs from <tag>]+seg<i>:<move>], gh-ocannl-1230). Exposed for tests. *)

val sketch_params_label : sketch_params -> string
(** How a sketch's parameters print inside its candidate label ([W_sketch[...]], and each entry of
    [F_sketch[...]]) in the [autotune_log] lines and {!report.best_label}: every field renders, so
    two seeds that differ in any one field — a swizzled, pipelined or register-tile twin of one
    geometry — never share a label (gh-ocannl-1230). Contains no [','], the separator of a
    composite's entries. *)

val fiss_sketch_label :
  ?staff:(seg_key * sketch_params) list -> fine:bool -> (seg_key * sketch_params) list -> string
(** The label of a per-segment sketch candidate ([F_sketch[...]]) over its [(segment key, params)]
    entries: each entry is {!sketch_params_label} followed by [" @"] and a tag of its segment key —
    a tag of the digest, then [":u"] and the keyed segments' first units joined by ["+u"] — so
    one-entry candidates of two segments that admit the same parameters print apart, structurally
    identical segments included. Entries are separated by [','] in key order; [fine] marks the finer
    segmentation. A staffed candidate (gh-ocannl-1138) appends [" | staff "] and its [?staff]
    entries rendered alike, so the part before it is the candidate's focus and reads as the bare
    single's whole label does. *)

val segment_preset :
  ?block_size:int ->
  presets:[ `Search | `Config ] ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Low_level.optimized ->
  Ir.Schedule.schedule
(** The default preset a segment gets in the tuner's fission pipelines (gh-ocannl-1483):
    {!Ir.Schedule.default_gpu} on a GPU backend, {!Ir.Schedule.default_cpu} on a CPU one, nothing
    otherwise. [`Search] is the search's aggressive [min_parallel:1] thresholds — what
    {!Make.tune}'s candidates, their per-segment seeding, and the threshold of
    {!Make.model_default}'s per-segment substitution use (gh-ocannl-1512); [`Config] the configured
    ones — with no [block_size] the untuned default pipeline's own presets, and what that
    substitution ships on the segments it leaves unsketched. *)

val tuner_fission :
  ?arity_cuts:bool ->
  ?fold_zeros:bool ->
  ?scatter_packets:bool ->
  is_gpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  preset:(Ir.Low_level.optimized -> (Ir.Schedule.schedule, Ir.Schedule.refusal) Result.t) ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.segmentation * Ir.Schedule.fission_segment list, Ir.Schedule.refusal) Result.t
(** The fission pipeline the tuner's call sites segment under (gh-ocannl-1483):
    {!Ir.Schedule.fission_segmented} {e in place} on the argument (its placements receive the
    promotions, restored on [Error] or raise), with the untuned default pipeline's placements
    ([promote_locals] on GPU), its schedule-aware merge probes ({!Ir.Schedule.fission_keep_mapping})
    and its zero policy ({!Ir.Schedule.zero_expansion} on GPU, none otherwise). *)

val tuner_fission_replay :
  ?scatter_packets:bool ->
  is_gpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  plan:Ir.Schedule.segmentation ->
  schedule:
    (int -> Ir.Low_level.optimized -> (Ir.Schedule.schedule option, Ir.Schedule.refusal) Result.t) ->
  preset:(Ir.Low_level.optimized -> (Ir.Schedule.schedule, Ir.Schedule.refusal) Result.t) ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.segmentation * Ir.Schedule.fission_segment list, Ir.Schedule.refusal) Result.t
(** The replay twin of {!tuner_fission}: {!Ir.Schedule.fission_replay} {e in place} on the argument
    with the same GPU local promotion and zero policy, applying [plan] and [schedule] without
    re-deriving cuts or coalescing. *)

val sketch_segmentation :
  ?arity_cuts:bool ->
  ?scatter_packets:bool ->
  presets:[ `Search | `Config ] ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.segmentation * Ir.Schedule.fission_segment list, Ir.Schedule.refusal) Result.t
(** The segmentation the per-segment sketch candidates are enumerated ({!Make.tune}, [arity_cuts]
    for its finer pass), modeled ({!Make.model_default}) and explained ({!Make.model_explain})
    under, all at [`Search] presets (gh-ocannl-1483, gh-ocannl-1512): the configured thresholds
    leave a below-threshold nest unannotated, and fission coalesces adjacent unannotated segments
    back into one kernel, so at [`Config] a small routine's sites are never cut apart.
    {!tuner_fission} with the zero fold ([fold_zeros], gh-ocannl-1175) and {!segment_preset}'s
    presets, derived on a hermetic copy of the argument, so its placements are left as they were.
    The tuples' segments carry the copy's placements, promotions included. A test that needs the
    tuner's per-segment view derives it here rather than restating these settings. Returns
    [Error refusal] as {!Ir.Schedule.fission_segmented} does. *)

val search_seeding :
  ?census:(where:string -> Ir.Low_level.optimized -> unit) ->
  ?scatter_packets:bool ->
  capabilities:Ir.Backend_intf.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  search_seeding
(** The seeds {!Make.tune} proposes for a base lowering before its model pre-filter
    (gh-ocannl-1490): {!sketch_seed_params} then {!coalesced_seed_params}, on the whole routine and
    on each keyed segment of {!sketch_segmentation} at [`Search] presets. {!Make.tune} enumerates
    through this, so a driver taking the seeding census, or executing the seeds one by one, sees
    what a search seeds without running one. [census] is called on every lowering seeded, tagged as
    the [autotune_log_seeding] stream tags it (default: that stream, a no-op unless the key is on).
*)

val sketch_replay :
  static_indices:Ir.Indexing.static_symbol list ->
  sketch:
    (sketch_params ->
    Ir.Low_level.optimized ->
    (Ir.Schedule.schedule, Ir.Schedule.refusal) Result.t) ->
  Ir.Schedule.segmentation ->
  (seg_key * sketch_params) list ->
  Ir.Schedule.segmentation
  * (int -> Ir.Low_level.optimized -> (Ir.Schedule.schedule option, Ir.Schedule.refusal) Result.t)
(** The replay a per-segment sketch candidate compiles under ({!tuner_fission_replay}): the
    segmentation, with each segment a key names by position — and whose structural digest is the
    key's — scheduled by [sketch], every other one left to its preset. *)

val log_seeding_enabled : unit -> bool
(** Config [autotune_log_seeding], read once per process. Exposed for tests. *)

val log_seeding :
  ?coalesced:bool ->
  ?capabilities:Ir.Backend_intf.codegen_capabilities ->
  where:string ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Low_level.optimized ->
  unit
(** The census of one lowering on stderr, tagged [where]; a no-op unless {!log_seeding_enabled}.
    Exposed for tests. *)

(** {2 Privatization and split-reduce sites; the beam's action menu} *)

val privatize_extension :
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Schedule.schedule ->
  Ir.Low_level.optimized ->
  Ir.Schedule.schedule * privatize_drop list
(** The privatized preset extension used by the fissioned candidates: appends a
    [Schedule.privatize ~accum_prec ~target ~over] for every materialized read-modify-write
    accumulator detected in the schedule's application to the segment — [over] being the outermost
    enclosing [Serial] loop whose symbol the access vector does not mention and whose subtree
    contains no hardware-typed loop. Each proposal is validated by try-applying the grown schedule
    against a hermetic copy of the segment (proposals violating the op's preconditions are dropped),
    so the schedule returned always applies cleanly where the input schedule does. Returned beside
    the proposals it dropped, in detection order. Where a search's privatized presets drop
    proposals, they reach its report as [privatize_drops] (gh-ocannl-1438); this is where a census
    of [Privatize]'s refusals on segments no search compiles reads them (gh-ocannl-1395:
    [test/operations/privatize_census]). Empty when the input schedule itself does not apply.
    Exposed for tests. *)

val split_sites_label : ?staff:(sr_site * int) list -> (sr_site * int) list -> string
(** The label of a split-reduce candidate ([F_split[...]]) over its [(site, num_blocks)] entries, in
    the [autotune_log] lines and {!report.best_label}: each entry renders every field of its site —
    the target by debug name and, where that differs, its id ([name#id]), the split axis, [red],
    [out], [cost], the block count, [dyn], the interchange chain pair by pair ([swap:o/i+o/i]) and
    the coalesced reduction pair ([coalesce:o*i]) and the cell loops the block loop is hoisted above
    ([hoist:c+c]) — so two sites that differ in any one field never share a label (gh-ocannl-1230).
    Entries are separated by [','], which no entry contains. *)

val split_reduce_sites :
  ?static_indices:Ir.Indexing.static_symbol list -> Ir.Low_level.optimized -> sr_site list
(** The split-reduce seeding sites of the given lowering: rmw accumulations (and gh-466
    [Set_dynamic] scatters) whose target has at most a few thousand cells while a serial reduction
    loop of substantial extent feeds it — little output parallelism, lots of splittable reduction
    work. Per site the largest-extent enclosing serial loop that passes the hermetic
    {!Ir.Schedule.op_legality} probe of the corresponding [Split_reduce] is chosen (the op's own
    recognizer decides the pinning discipline), so every returned site is seedable as proposed.

    Every detected site is returned, ranked by descending estimated segment cost ([sr_cost], the
    accumulation's trip count) — gh-ocannl-541: the earlier [sr_red / sr_out] integer-division ratio
    zeroed every large-output site, and the in-detection cap then silently excluded (and, once
    gh-537 made more sites reachable, evicted) exactly the sites carrying the most serial work. The
    candidate-volume cap now lives in {!Make.tune} ([max_split_reduce_sites] / config
    [autotune_split_reduce_max_sites]), which records evicted sites in the decline census.

    A candidate rejected {e only} because the accumulation cell's loops sit inside the reduction
    loop — how OCANNL lowers conv bias/weight gradients, where nothing else in the schedule space
    reaches the dominant segment — is re-probed after the enabling loop interchange
    ({!Ir.Schedule.split_reduce_hoist} names the loops, each [Swap] confirmed [Op_legal] on the code
    it acts on); the chain is recorded in [sr_swaps] and replayed by the candidate's prelude.

    A site no single loop splits — a small-batch parameter gradient [for b, s, o: g[o] += dy[b,s,o]]
    with [b] too short to split and [s] enclosed by [b], which pins no component of the cell — is
    re-probed with its two outermost reduction loops merged (gh-ocannl-1414): the cell loops below
    the outer one are hoisted as above, the pair is merged by
    [Sketch_families.coalesce_reduction_pair], and the split is probed on the merged loop, whose
    extent is [sr_red]. A site one loop already splits keeps that split. [static_indices] only
    reaches the interchange and coalescing probes' [Sched.apply]. Exposed for tests. *)

val same_split_site : sr_site -> sr_site -> bool
(** Whether two {!split_reduce_sites} enumerations' sites are one site (gh-ocannl-1697): the same
    target, and the same split loop -- or, for a coalesced site, whose merged loop each enumeration
    mints afresh, the same pair of loops merged. Exposed for tests. *)

val split_reduce_prelude : (sr_site * int) list -> Ir.Schedule.schedule
(** The whole-routine prelude splitting each [(site, num_blocks)]: per site its interchange
    ([sr_swaps]), its coalescing ([sr_coalesce], minting the merged loop under the symbol [sr_axis]
    names, as detection probed it), the {!Ir.Schedule.optop.Split_reduce}, then the [Swap]s hoisting
    the split's block loop above the cell loops [sr_block_hoist] names (gh-ocannl-1412). The
    schedule the search's [F_split] candidates and the untuned split ({!seeded_split_sites}) both
    apply. Exposed for tests. *)

val share_cap : cap:int -> (string * 'a list) list -> 'a list * (string * int) list
(** gh-ocannl-685: spend a cap round-robin across named categories instead of as a prefix over their
    concatenation, returning the survivors (in the original category order, so an under-cap input
    comes back unchanged) and the per-category drop counts. One proposal per category per round, a
    category that runs out stops taking turns: every non-empty category is represented before any
    gets a second, and unused share spills to the others without imposing a ranking. Used for
    {!menu}'s per-unit action cap, whose list is a category-ordered concatenation and NOT ranked --
    a plain prefix there starved every category after the first outright. Exposed for tests. *)

val menu :
  ?admits:(Ir.Schedule_cache.saved_optop -> bool) ->
  is_cpu:bool ->
  is_gpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  registry:Ir.Schedule_cache.registry ->
  Ir.Low_level.optimized ->
  Ir.Schedule_cache.saved_optop list
(** The beam-round action menu over one unit's transformed code — [registry] must resolve its loop
    binders, including symbols minted by the schedule applied so far (the search harness builds it
    with {!Ir.Schedule_cache.to_saved} over that schedule): dividing serial [Split]s, [Swap]s of
    perfect serial pairs, [Unroll]s, [Retype]-[Vectorized] on innermost loops, and [Tensorize] role
    permutations, each proposal vetted by {!Ir.Schedule.op_legality} (proven-illegal ones are pruned
    before they cost a candidate compile; [Op_unknown] proceeds to compile-and-time). The loop
    enumeration descends into accumulation-minted [Local_scope] bodies and treats binder-sharing
    mint copies as one decision (gh-ocannl-666). It descends virtualization's inlined computations
    too, but a loop reached through one draws the [Retype]-[Vectorized] proposal ALONE
    ([Ir.Low_level.scope_mint], gh-ocannl-687): that is the one category with a renderer built for
    the shape (an inlined reduction's [Set_local] accumulation is what
    [C_syntax.try_vectorize_reduce] recognizes, and the enclosing loop -- whose body holds a
    [Local_scope] -- cannot be explicitly vectorized at all), while [Split]s, [Swap]s and [Unroll]s
    there are up to eight descriptors per loop that nothing proposed before gh-666 and that displace
    proposals for the main nest.

    The per-unit action cap is shared across the categories by {!share_cap} rather than spent in
    category order (gh-ocannl-685). [admits] filters proposals BEFORE that cap, so the budget is
    shared over moves the caller can use rather than over moves it is about to discard -- the beam
    passes its GPU dispatchability rule here, since an incumbent binding no hardware dimension can
    only be expanded through a move that binds one. It may record its refusals. Exposed for tests.
*)

(** {2 Reading a report: admission, the beam finals and the crown} *)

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

val finals_outcome_name : finals_outcome -> string
(** ["not run"], ["kept"], ["swapped"] or ["inconclusive"]. Exposed for tests. *)

val finals_contenders : margin:float -> width:int -> ('a * float) list -> ('a * float) list
(** The beam finals' contenders (gh-ocannl-1635) among [pool], each entry paired with its search
    reading in ms: the entries with a finite reading within [margin] (a fraction) of the fastest, by
    reading with ties in [pool] order, at most [width] of them; empty when fewer than two qualify or
    [margin <= 0]. Every candidate of a search is timed in a window of its own, and a window's
    reading carries the window's offset (drift, or contention that only slows it), so ranking by
    those readings crowns the luckiest window as often as the fastest schedule -- the winner's curse
    [Bench_select] fixed for [projection_shape_bench] (gh-ocannl-1531). {!Make.tune} passes as
    [pool] every entry it ranked as an incumbent -- the final beam, then the beams accepted rounds
    replaced and the round a rejected round discarded -- with [margin] config
    [autotune_finals_margin] (default [0.1]) and [width] its [beam_width]; it re-times the
    contenders in {!finals_order} and crowns by {!finals_crown}. The composite playoff decides its
    near ties the same way (gh-ocannl-1665): its pool is the incumbent composite and one alternate,
    in that order, at width 2, so an alternate replaces the incumbent by winning a finals of the two
    when both qualify, and by reading faster otherwise ([fiss_sketch_playoff_finals]). So do the
    staffed sweeps' joins (gh-ocannl-1698): the pool is the incumbent and the key's fastest single
    ([staffed_finals]).

    The width is the beam's so that every entry outside the finals that the beam ranked read no
    faster than every contender: each such entry was evicted from a beam (or a round's accumulator)
    by [beam_width] faster ones, all in the pool. So a report's [best_ms] -- the crown's SEARCH
    reading -- exceeds such an entry's reading only when the entry was a contender that the finals
    ranked behind the crown ({!finals_outranked}). A beam of one holds no finals. The composite
    playoff's windows are such entries, ranked by their search readings like any candidate's: its
    swaps choose which composites are built and timed next, never the crown, so the same holds for a
    fissioned crown, and a playoff swap needs no record of its own (gh-ocannl-1725). A staffed join
    likewise chooses only the staff the later keys' singles are timed with (gh-ocannl-1698). Exposed
    for tests. *)

val finals_order : 'a list -> 'a list
(** The finals' windows, in order: the contenders, then the same in reverse, so each is timed twice
    and a drift across the finals reaches every contender alike. Every window is a compile of its
    own, the adjacent pair in the middle included, so each starts from the state a search
    candidate's window starts from. Exposed for tests. *)

val finals_crown : ('a * float list) list -> ('a * float) option
(** The finals' crown from each contender's admitted finals readings: a contender's finals reading
    is the least of its readings, and the crown is the contender with the least, ties to the
    earlier, beside that reading; [None] when some contender has no reading -- it cannot be compared
    in the shared round, so the search keeps its own head. Exposed for tests. *)

val schedule_asks_grid : Ir.Schedule_cache.saved_schedule -> bool
(** Whether a candidate's schedule places a loop on the [Grid] axis: a [Split] with a [Grid] side or
    a [Retype] to [Grid] (gh-ocannl-1702). Read off the schedule, not the label, for the reason
    {!report.best_tensorized} is: a beam move can append such a placement to a plainly-labeled
    incumbent, and every packed Grid sketch states its row-block loop this way. A [Grid] loop the
    default pipeline placed is not one the schedule asked for. *)

val grid_rendered_serially : Ir.C_syntax.grid_summary -> bool
(** Whether a routine's Grid census records a serial outermost [Grid] loop on a pool-backed backend:
    [pool] holds and [serial > 0] (gh-ocannl-1702). On a backend with no CPU pool a [Grid] loop is a
    hardware grid and the census is empty, so this is [false] there. *)

val contention_refusals : report -> int
(** The refused windows a report puts down to host contention alone (gh-ocannl-1517):
    [timings_contended] minus its [timings_unbatched] and [timings_unreadable] subsets, so the three
    causes {!timing_admission} names partition the report's refusals. A skip or a retry excused by a
    loaded host reads this, not [timings_contended], which a degenerate clock reading also grows.
    Exposed for tests. *)

val min_progress : float
(** The fraction (0.01) by which a beam round's best reading must undercut the incumbent's for the
    round to be adopted. A round that improves by less is timed and discarded with the incumbent
    still crowned, so an entry of that round can read below [best_ms] by less than this fraction
    (gh-ocannl-716): the band, beside {!finals_outranked}, in which another entry's search reading
    may sit below the crown's. Exposed for tests. *)

val finals_outranked : report -> search_ms:float -> bool
(** Whether the beam finals crowned the report's winner over a contender that read [search_ms] in
    the search (gh-ocannl-1635): [finals_outcome] is [Finals_swapped], the fastest admitted finals
    reading belongs to a contender whose search reading is [best_ms] -- the reported winner's, so a
    report whose finals crowned another entry explains nothing (gh-ocannl-1741) -- and a contender
    of that search reading has an admitted finals reading no faster than the crown's. Outside a
    rejected round's {!min_progress} band, the one way [best_ms], the crown's search reading, can
    exceed the search reading of another entry the beam ranked -- the untuned default's [default_ms]
    among them ({!finals_contenders}) -- and by up to the finals' margin, config
    [autotune_finals_margin]: a claim that another entry's reading undercuts [best_ms] only inside
    the round band reads [|| finals_outranked r ~search_ms] (gh-ocannl-1716). Exposed for tests. *)

val no_search_report : timing:timing_mode -> report
(** The report of a {!Make.tune} call that never searched (config [autotune_search=false],
    gh-ocannl-559, and no cache entry to replay): [outcome = Search_disabled], every counter zero,
    every time [infinity], [best_label] empty, [best_tensorization = None] and [source_digest = ""].
    The caller gets the untuned default compile. Also the base the pre-search failure reports are
    built on, with [outcome] replaced and whatever census the call had reached filled in.

    [timing] is the objective the call resolved, which is all that distinguishes one of these from
    another: it names what the (absent) times {e would} have been measured under, and keeps
    {!report.timing} a plain field rather than an option every consumer of a real report would have
    to unwrap. A caller synthesizing a report — a test building a search outcome to feed
    {!family_profit_of_reports}, say — passes whichever objective its scenario is about. Exposed for
    tests. *)

(** {2 Progress lines (gh-ocannl-1061)}

    A search's cost record, for a search that may be killed before it reports: with config
    [autotune_progress=true] (default [false]), or for one call its [~progress:true], {!Make.tune}
    and [Train.tune_placements] write single lines to stderr, each flushed as it is written, of the
    form

    {v autotune-progress: wall_s=<s> event=<event> <key>=<value> ... v}

    [wall_s] is seconds since the process started (this module's initialization); string values are
    OCaml-quoted ([%S]), so a line splits on spaces outside quotes, and a time that was never
    measured prints as [none]. The events, with the keys each carries beyond [wall_s] and [event]:

    - [search_start] ({!Make.tune}): [routine], [elapsed_s], [backend], [device], [search], [beam],
      [rounds], [budget_s], and [call_budget_s] and [call_share_s] (gh-ocannl-1440; [none] outside a
      budgeted [Train.tune_placements] call).
    - [phase] ({!Make.tune}, one per phase with a known size): [routine], [elapsed_s], [phase]
      ([seeds] or [round<k>]), [candidates] (the phase's total), [timed], [attempts], [compile_s],
      [timing_s], [best_ms], [best].
    - [candidate] ({!Make.tune}, as EVERY candidate attempt starts): [routine], [elapsed_s], [phase]
      ([seeds], [staffed] (gh-ocannl-1138's staffed sweep, config [autotune_staffed_singles]),
      [recombine], [playoff] or [round<k>]), [tried=<k>/<total>] (the ordinal of the attempt
      starting within its phase; [?] when the phase's total is not known up front), [timed],
      [attempts] (this one included), [compile_s], [timing_s], [best_ms], [best] (all as of the
      attempt's start), and [attempt], the starting candidate's label. A search killed inside a
      candidate is therefore inside the one its last [candidate] line names. The rate is bounded by
      the attempts themselves, not by a clock: a time bound would leave a window in which the
      candidate being worked on is unnamed.
    - [compiled] ({!Make.tune}, as every compile it makes RETURNS, gh-ocannl-1314; see
      {!compile_record}): [routine], [stage], [attempt], [verdict], [took_s] (this compile's wall),
      [lower_s], [transform_s], [codegen_s], [device_s] ([none] where the backend compiles at link),
      [link_s], [kernels], [kernels_compiled] and [kernels_reused] (gh-ocannl-1667). A candidate's
      [compiled] line follows its [candidate] line; a compile killed before returning writes none,
      so the stream's last [candidate] or [stage] line still names it.
    - [stage] ({!Make.tune}): [routine], [elapsed_s], [stage], [attempts], [compile_s], [timing_s],
      written BEFORE each step outside the candidates that can block for long: [base_compile],
      [cache_replay], [baseline_timing], [seed_enumeration] (the lowerings the seeds are derived
      from), [winner_compile], [untuned_default_compile], [untuned_control] (under [autotune_log] or
      a [?log] only), and from {!Make.compile_deferred} of a cache hit [cache_replay_relink]
      (gh-ocannl-1440). From [Train.tune_placements], [stage] alone: [placement_store] (the decision
      problem's lowering and replay check) and [flip_surface]. Together with [candidate] and
      [arm_start] this is the rule the stream keeps: every step that can block is named by a line
      written before it, so a killed search is inside the step its last line names.
    - [search_done] ({!Make.tune}, exactly once per call, with its report): [routine], [elapsed_s],
      [outcome] ({!outcome_name}), [timed], [contended], [timings_retried], [unbatched],
      [unreadable] ([timings_unreadable]), [dispersed] ([timings_dispersed]), [hopeless]
      ([timings_hopeless]), [retimed] ([timings_retimed]), [failed], [rounds], [budget_cut],
      [baseline_refused] (whether [baseline_refusal] is [Some _]) and [privatize_dropped] (the
      report's [privatize_drops] counts summed; gh-ocannl-1438), [attempts], [compile_s],
      [timing_s], [best_ms], [best].
    - [placements_start] ([Train.tune_placements], once, before anything is searched or replayed):
      [working_bytes], [device_free] and [device_total] (gh-ocannl-1424). The first is the
      {!Ir.Alloc_census} live working-pool bytes (process-wide, counted at the shared allocator
      seam, so deterministic on every backend), the other two the driver's reading of the device
      ({!Context.get_free_and_total_memory}; [none] where the backend has none).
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
    {!Make.tune} or [Train.tune_placements] call that passed one, else config [autotune_progress].
*)

val log_enabled : unit -> bool
(** Whether the [autotune:] diagnostics (and the untuned-default control they gate) are on in this
    domain: the [?log] of the innermost enclosing {!Make.tune} or [Train.tune_placements] call that
    passed one, else config [autotune_log] at [true]. Its [crown] level leaves this off: that level
    prints only each call's [autotune-crown:] line ({!crown_fields}), which a [?log] override turns
    on ([true]) or off ([false]) together with the rest. *)

val with_streams : ?log:bool -> ?progress:bool -> (unit -> 'a) -> 'a
(** [with_streams ?log ?progress f] runs [f] with {!log_enabled} and {!progress_enabled} overridden
    by whichever of the two is given, in the calling domain only, restoring the enclosing settings
    on return or exception. It is how {!Make.tune} and [Train.tune_placements] scope their
    arguments; an omitted argument leaves the enclosing setting in place. *)

val progressf : ('a, unit, string, unit) format4 -> 'a
(** Writes one progress line (prefix and [wall_s] added) when {!progress_enabled}; the format
    supplies [event=...] and the rest. *)

val progress_ms : float -> string
(** A time in milliseconds as progress lines print it: [%.4f], or [none] when not finite. *)

val progress_stopwatch : unit -> unit -> float
(** Starts a clock; the returned function reads the seconds since. *)

(** {2 Rendering a report} *)

val outcome_name : outcome -> string
(** The stable one-word name of an outcome state — ["searched"], ["searched-untimed"],
    ["searched-budget-fallback"], ["searched-replay-fallback"], ["search-died"], ["cache-replay"],
    ["search-disabled"], ["pre-search-failure"], ["abandoned"], ["abandonment-replay"],
    ["lineage-refused"] — for logs, JSON records and test goldens. *)

val terminal_failure : report -> terminal_failure option
(** The fatal failure that ended the call, from whichever of the two failing states carried it;
    [None] otherwise. A projection over {!type-outcome}, not a re-derivation of it: "did this call
    fail" spans two states, and every caller that ranks or attributes arms asks exactly that — an
    arm carrying one is {e never} the shipped arm, whatever its pre-failure [best_ms] says
    (gh-ocannl-550). The failure's [phase] is the one it carries — where the call actually died (at
    link, at launch, at sync), not where the report was assembled.

    {!Make.tune} reports exactly once per call, on every path that does any work. Argument
    validation is the exception, and deliberately so: an incompatible [timing_ctx] is a precondition
    violation detected before anything happens, not an outcome of a search, and reporting it would
    attribute a phase to a call that never reached one. *)

val crown_fields : report -> string
(** What the call crowned and how the beam finals decided it, as one line of fields
    (gh-ocannl-1718):
    [outcome=<{!outcome_name}> crowned=<{!report.best_label}, quoted> best_ms=<%.4f>] then
    {!finals_fields}. The label is [""] exactly when nothing was timed, which [outcome] then
    explains. The line config [autotune_log=crown] prints once per {!Make.tune} call,
    [autotune-crown: routine=<name, quoted> <fields>] on stderr, carries exactly these fields, so a
    caller rendering a {!report} itself (a test's stderr, a bench's trace) spells it the same way.
*)

val finals_fields : report -> string
(** The finals' {!finals_outcome_name}, its spaces as underscores ([finals=not_run]), and how many
    contenders they re-timed ([finals_contenders=<n>], zero when they did not run). *)

(** {2 The cost model's readings, the ranking and the placement prefilter} *)

val model_score :
  static_indices:Ir.Indexing.static_symbol list ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Low_level.optimized ->
  Ir.Schedule.schedule ->
  float option
(** The analytic cost model's ranking score of a candidate schedule (gh-ocannl-491, the selection
    half): {!Ir.Schedule.apply} on a hermetic copy, {!Ir.Cost_model.analyze}, then the roofline
    lower-bound seconds under the envelope constants — [limits]' advisory [peak_flops] /
    [peak_memory_bandwidth], each overridable by config [model_peak_flops] /
    [model_peak_memory_bandwidth] (calibrated per-machine values beat the class constants). [None] —
    no model coverage — when the schedule fails to apply, the code is opaque to the extraction (its
    counts may under-estimate, so ranking on them could prune the true winner), or no envelope
    constant is present. A ranking score, not a runtime prediction. Exposed for tests. *)

val envelope_legs :
  limits:Ir.Backend_intf.hardware_limits ->
  (float * [ `Config | `Backend ]) option * (float * [ `Config | `Backend ]) option
(** The envelope constants {!model_score} scores against — [(peak_flops, peak_memory_bandwidth)],
    FLOP/s and bytes/s — each with where it came from: [`Config] for a [model_peak_flops] /
    [model_peak_memory_bandwidth] override, [`Backend] for [limits]' advisory class constant. [None]
    for a leg neither provides (the C backends carry no class constant). Exposed so that a report
    scoring a measured kernel against the envelope reads the very constants the model ranks with,
    and can say whose they are (gh-ocannl-1006). *)

val mma_peak_leg :
  limits:Ir.Backend_intf.hardware_limits ->
  accum_prec:Ir.Ops.prec ->
  Ir.Backend_intf.mma_input_format ->
  mma_peak_result
(** Advisory per-format matrix-unit peak in FLOP/s with its provenance, for the benchmark report's
    [kernel %peak] column (gh-ocannl-1092). Resolution order: explicit finite positive
    [model_peak_mma_<fmt>] config override, then [limits]' per-format advisory constant (checked
    against [accum_prec] when the constant is [F32_accum_only]), then — when
    {!Ir.Backend_intf.hardware_limits.mma_uses_scalar_peak} is [true] — the scalar {!envelope_legs}
    compute leg. Reporting-only: never consulted by {!model_score}, {!Make.model_default},
    {!Make.seeded_default}, or {!Make.tune} ([test/operations/limits_field_classes] enforces this).
*)

val ranking_config_refusal : unit -> string option
(** Why a ranking-score setting is malformed -- the first of the [model_*] overrides registered at
    module initialization for the ranking readings below and the envelope ({!envelope_legs}) -- or
    [None] when every one parses. Each is otherwise refused only when a sweep first reads it. The
    calibration tools check it with their own arguments, so a malformed ranking setting on their
    command line is an argument refusal, not a crash. The reporting-only [model_peak_mma_*]
    overrides are deliberately outside this registry: their parser never raises and a malformed
    value degrades to [Mma_peak_unavailable]. *)

val ranking_override_keys : unit -> string list
(** The config keys registered for {!ranking_config_refusal}, in registration order. Exposed for
    tests. *)

val parse_rate : key:string -> what:string -> string -> [ `Advisory | `Off | `Value of float ]
(** A ranking-score rate override's grammar ([model_cache_bandwidth], [model_issue_rate], ...):
    empty defers to the backend's advisory figure, [none] switches the term off, anything else must
    be a positive finite rate or raises {!Utils.User_error} naming [ocannl_<key>]. Exposed for
    tests. *)

val cache_capacity_of_string : string -> [ `Advisory | `Off | `Value of int ]
(** Config [model_cache_capacity]'s grammar, read by {!ranking_capacity}: empty defers to the
    backend's advisory capacity, [none] turns it off, anything else must be a non-negative byte
    count below [Int.max_value] or raises {!Utils.User_error}. Exposed for tests. *)

val ranking_capacity : limits:Ir.Backend_intf.hardware_limits -> int option * int option
(** The cache capacity (bytes) and device residency (threads) the ranking score
    ({!Ir.Cost_model.ranking_seconds_of}, gh-ocannl-1253) uses: config [model_cache_capacity]
    ([none] turns the capacity off) over the backend's advisory [cache_capacity_bytes], and its
    [max_resident_threads]. Both are [Untimed] readings of the device description: only the untimed
    choosers and the calibration tools call this, never anything {!Make.tune} reaches. *)

val ranking_cache_bandwidth : limits:Ir.Backend_intf.hardware_limits -> float option
(** The ranking score's within-capacity tier, in bytes/s: config [model_cache_bandwidth] ([none]
    turns it off) over the backend's advisory [cache_bandwidth]. An [Untimed] reading, like
    {!ranking_capacity}. *)

val ranking_issue_rate : limits:Ir.Backend_intf.hardware_limits -> float option
(** The ranking score's scalar issue rate, in operations/s (gh-ocannl-1442): config
    [model_issue_rate] ([none]: scalar work priced at the envelope's [peak_flops]) over the
    backend's advisory [issue_rate]. An [Untimed] reading, like {!ranking_capacity}. *)

val ranking_staged_idle_rate : limits:Ir.Backend_intf.hardware_limits -> float option
(** The ranking score's staged-idle rate, in refused bytes/s (gh-ocannl-2280,
    {!Ir.Cost_model.type-operand_census}'s [oc_idle]): config [model_staged_idle_rate] ([none]: no
    staged-idle term) over the backend's advisory [staged_idle_rate]. Read by the leaf ranking, not
    the [auto] seeding gate. An [Untimed] reading, like {!ranking_capacity}. Exposed for tests. *)

val ranking_shared_load_rate : limits:Ir.Backend_intf.hardware_limits -> float option
(** The ranking score's shared-load rate, in cells/s (gh-ocannl-2262,
    {!Ir.Cost_model.excess_shared_loads}): config [model_shared_load_rate] ([none]: no
    register-reuse term) over the backend's advisory [shared_load_rate]. Read by the leaf ranking,
    not the [auto] seeding gate. An [Untimed] reading, like {!ranking_capacity}. Exposed for tests.
*)

val ranking_fill_lane_width : limits:Ir.Backend_intf.hardware_limits -> int
(** The launch fill's lane group (gh-ocannl-2262, {!Ir.Cost_model.rates}'s [lane_width]): config
    [model_fill_lane_width] ([none]: 1) over the backend's advisory [fill_lane_width], 1 -- the
    thread-only fill -- where neither states one. Read by the leaf ranking, not the [auto] seeding
    gate's preset comparison, which prices at 1. An [Untimed] reading, like {!ranking_capacity}.
    Exposed for tests. *)

val ranking_barrier_rate : limits:Ir.Backend_intf.hardware_limits -> float option
(** The ranking score's workgroup-barrier rate, in explicit thread-barriers/s (gh-ocannl-2516,
    {!Ir.Cost_model.type-operand_census}'s [oc_barriers]): config [model_barrier_rate] ([none]: no
    barrier term) over the backend's advisory [barrier_rate]. Read by the leaf ranking and
    model-ordered seeding, not the [auto] seeding gate's preset comparison. An [Untimed] reading,
    like {!ranking_capacity}. Exposed for tests. *)

val ranking_fill_chains : limits:Ir.Backend_intf.hardware_limits -> int
(** The launch fill's per-thread ILP cap (gh-ocannl-1639, {!Ir.Cost_model.fill_model}'s
    [fm_chains]): config [model_fill_chains] ([none]: 1) over the backend's advisory [fill_chains],
    1 -- the thread-only fill -- where neither states one. Resolved on its own, whether or not the
    fill model's other two constants do: [tools/calibrate_issue_rate.exe] fits [fill_threads] under
    it. An [Untimed] reading, like {!ranking_capacity}. Exposed for tests. *)

val ranking_fill_model : limits:Ir.Backend_intf.hardware_limits -> Ir.Cost_model.fill_model option
(** The ranking score's launch fill model (gh-ocannl-1479, {!Ir.Cost_model.context_fill}): config
    [model_multiprocessors] and [model_fill_threads] (each [none]: no launch fill) over the
    backend's advisory [multiprocessors] / [fill_threads]; [None] unless both resolve. The score
    takes the launch tail where it prices a staged-copy rate ({!Ir.Cost_model.ranking_filled},
    gh-ocannl-1821) and the lane group from {!ranking_fill_lane_width}. An [Untimed] reading, like
    {!ranking_capacity}. Exposed for tests. *)

val ranking_rates : limits:Ir.Backend_intf.hardware_limits -> Ir.Cost_model.rates
(** Every ranking reading, as the score reads them where its caller supplies no rates: the readings
    above and {!ranking_fill_lane_width}. Exposed for tests. *)

val ranking_dram_bandwidth : limits:Ir.Backend_intf.hardware_limits -> float option
(** The ranking score's achieved DRAM rate, in bytes/s (gh-ocannl-1442): config
    [model_dram_bandwidth] ([none]: DRAM traffic priced at the envelope's [peak_memory_bandwidth])
    over the backend's advisory [dram_bandwidth]. An [Untimed] reading, like {!ranking_capacity}. *)

val ranking_ms :
  ?capabilities:Ir.Backend_intf.codegen_capabilities ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Low_level.optimized list ->
  (float * float) option
(** [(rank, bound)] in milliseconds for scheduled kernels run in sequence: the ranking score
    {!Make.model_default} minimizes and {!model_score}'s roofline lower bound, under
    {!envelope_legs}' constants and {!ranking_capacity}, pricing at the matrix units' rate only the
    tile-MMA work [capabilities]' hook accepts (none without them, gh-ocannl-1442). [None] without
    model coverage. For reports ([benchmarks/runners/ocannl/bench_wgrad.ml],
    [tools/calibrate_cache_capacity.exe]): a ranking score, not a runtime prediction. *)

val ranking_legs_ms :
  ?capabilities:Ir.Backend_intf.codegen_capabilities ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Low_level.optimized list ->
  (float option * float option) option
(** The ranking score's [(compute, memory)] legs in milliseconds, each summed over the kernels
    ({!Ir.Cost_model.ranking_legs_of}; [None] for a leg whose envelope constant is absent), under
    the same readings as {!ranking_ms} — the issue and DRAM rates included (gh-ocannl-1442). [None]
    where {!ranking_ms} is. For reports. *)

val model_prefilter : keep_fraction:float -> ('a * float option) list -> ('a * float option) list
(** The order-preserving pre-filter over model-scored candidates: keeps every unscored ([None])
    candidate — the no-coverage exemption: never dropped, only measured — plus the best
    [ceil (keep_fraction * n)] of the [n] scored ones (at least one; ties at the cutoff are all
    kept, so the outcome is independent of enumeration order). The identity when
    [keep_fraction >= 1]. Exposed for tests. *)

val placement_enablement :
  is_gpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  base:Ir.Low_level.optimized ->
  allmat:Ir.Low_level.optimized ->
  Set.M(Ir.Tnode).t * Set.M(Ir.Tnode).t
(** The enablement prior of the placement levels (gh-ocannl-514, the gh-ocannl-558 lesson): given
    the default-policy lowering and its all-materialized specialization, classify the flip
    candidates by whether their placement decides a sketch family's {e expressibility} — computable
    from the seeders' own site classification, before any compile. Returns
    [(enablement, disablement)]:

    - [enablement]: operand/destination nodes of an mma-eligible matmul site (the backend advertises
      a format tile and the wide-f16 policy's required scope for the site's unstaged form,
      whole-routine or per-fission-segment — the granularity the seeders detect at, segmented as the
      seeders of a GPU ([is_gpu]) or a CPU backend segment, gh-ocannl-1430) that exists in the
      all-materialized lowering but has no eligible counterpart under default placements.
      Materializing such a node is what makes the tensorized family expressible — the flip changes
      the feasible set, not just the objective, which the per-node recompute-cost bound has no term
      for (on gh-558's [mlp_wide]/hip/bf16, cost ranking buried the family-unlocking cast twins
      below four no-op [`Inline] flips and a budget-5 chain found nothing).
    - [disablement]: operand/destination nodes of sites already eligible under default placements.
      An [`Inline] flip of a node in {e either} set can only move away from an eligible site —
      {!rank_flip_candidates} demotes those.

    Empty on backends without an [mma] capability. A classified fission failure degrades to
    whole-routine detection; the classification is a ranking prior, never a legality fact. Exposed
    for tests. *)

val flip_profit_margin_of_string : string -> float
(** Parse config [tune_flip_profit_margin] (gh-ocannl-579): a ratio of at least 1.0. Anything else —
    unparseable, non-finite, or below 1.0, which would demote a family that WON — raises
    {!Utils.Invalid_config_value} rather than falling back to the default, since a run that asked
    for a profitability policy it also made impossible should not quietly get a different one.
    Exposed for tests. *)

(** {2 Abandoning a hopeless flip (gh-ocannl-1110)}

    [Train.tune_placements]' flip chain runs a full {!Make.tune} per tried flip, and on gh-719's
    approximate CUDA gpt2_mini cell two flips that ended 9-15x behind the arm they refined took 4747
    s of a 9145 s search. The rule that cuts them is a comparison at EQUAL DEPTH: a flip is
    abandoned once its best after its first [k] admitted timings trails the incumbent's best after
    the incumbent's own first [k] by more than [trailing_ratio]. Against the incumbent's FINAL best
    the same rule would abandon every flip, the profitable ones included: that cell's arm A itself
    sat at 80.6 ms — 11.7x its final 6.862 ms — for 207 of its 209 timed candidates, and only the
    last two (the recombination composites) brought it down. At equal depth the two flips trailed by
    2.0x and 1.7x, and arm B (the materialize-all specialization, the other direction a flip can
    take) by 1.07x. *)

exception Search_abandoned of abandonment
(** Raised by {!Make.tune} when its [?abandon] rule decides, including from cached evidence. Its
    report ({!Abandoned} or {!Abandonment_replay}) has already been delivered, and every candidate
    this call compiled released. *)

val best_after : (int * float) list -> int -> float
(** [best_after steps k]: the best after the first [k] admitted timings of the search whose
    {!report.best_steps} is [steps] — its final best when it timed fewer than [k], [infinity] when
    it timed nothing. Exposed for tests. *)

val abandon_verdict : abandon_rule -> k:int -> steps:(int * float) list -> abandonment option
(** [Some] exactly when [best_after steps k] exceeds [trailing_ratio] times the incumbent's
    [best_after] at the same [k] — strictly, so a flip trailing by exactly the ratio keeps searching
    — and the incumbent timed something by then. {!Make.tune} decides once, as soon as it has
    [k = beam_width] admitted timings (the depth at which its first beam is full), before its next
    attempt. Exposed for tests. *)

val flip_abandon_ratio : ?margin:float -> unit -> float
(** The trailing ratio the flip chain abandons at: config [tune_flip_profit_margin], squared (1.5625
    at the default 1.25). The margin is the gap the chain already calls a measured loss for a
    family; squared, a flip must trail by that much once more than the rest of its search could be
    granted to catch up. That separates gh-719's hopeless flips (2.0x, 1.7x at equal depth) from arm
    B's 1.07x with room on both sides. [margin] overrides the configured one; a malformed configured
    value raises {!Utils.Invalid_config_value} as {!flip_profit_margin_of_string} does. *)

val family_profit_of_reports : ?margin:float -> report list -> family_profit
(** What completed searches measured about the tensorized family's profitability on this device
    (gh-ocannl-579): [mma_best_ms] against [best_ms], compared to config [tune_flip_profit_margin].
    A report with any [timings_contended] contributes [Unmeasured]: its admitted minima cover an
    incomplete candidate set and cannot safely price the family. Over several reports the most
    favourable evidence wins — the expressibility prior is deleted only by evidence that contradicts
    it, never by the absence of a confirmation. A failing arm's report counts: its timings are
    measurements of the family even though its [best_ms] is not shippable. Exposed for tests and for
    [Train.tune_placements], which derives it from the placement A/B's two arm reports. *)

val family_profit_summary : family_profit -> string
(** A log-line phrase naming the evidence and its ratio. *)

val effective_flip_ordering :
  ordering:[ `Cost | `Enablement | `Profitable ] -> profit:family_profit -> [ `Cost | `Enablement ]
(** The ordering [`Profitable] resolves to under the given evidence: [`Enablement] when the family
    is unmeasured or competitive, [`Cost] when it is measured to lose here. Both of the prior's
    classes go at once, because the promotion of family-unlocking flips and the demotion of
    family-breaking ones are the same bet on the same family. Exposed for tests. *)

val rank_flip_candidates :
  ordering:[ `Cost | `Enablement | `Profitable ] ->
  ?profit:family_profit ->
  enablement:Set.M(Ir.Tnode).t ->
  disablement:Set.M(Ir.Tnode).t ->
  Ir.Low_level.flip_candidate list ->
  Ir.Low_level.flip_candidate list
(** Deduplicate (by [Tn.uid], keep-first), drop refused alternatives
    ({!Ir.Low_level.flip_alternative.fa_refused}, gh-ocannl-1093: each replays to the materialized
    placement) and the nodes left with none, and rank the decision surface. [`Cost] is the legacy
    recompute-cost-descending order (the gh-555 chain's, kept as the evaluation baseline);
    [`Enablement] sorts family-unlocking [`Materialize] flips ([enablement] members) first and
    family-breaking [`Inline] flips (members of either set) last, cost-descending within each class.
    The unit ranked is the candidate (gh-ocannl-1017): each node's alternatives are sorted by that
    order and the node ranks where its best-ranked alternative does, so a top-N prefix is N nodes;
    equal ranks keep the input's order (gh-ocannl-1777: the surface's program order, never node id).
    [`Profitable] (gh-ocannl-579) is [`Enablement] weighed against [profit] per
    {!effective_flip_ordering} — the prior models expressibility, and on a device where the family
    it unlocks is measured hopeless, promotion is pure opportunity cost that displaces the winning
    flip out of a small budget. [profit] defaults to [Unmeasured] (so a caller with no measurements,
    such as {!Make.model_default}, gets the prior). Config [tune_flip_ordering] selects the default
    ordering. Exposed for tests. *)

val placement_floor_withheld : Ir.Low_level.flip_candidate list -> bool
(** Whether {!Make.placement_surface} withholds [ps_floor_ms] over these candidates: when one of
    them is not materialized by default ([fc_default]) and offers no [`Materialize] alternative — a
    node an earlier routine of the lineage left virtual and this routine footprint-scoped, which
    nothing here writes (gh-ocannl-616). The all-materialized specialization the floor is read from
    keeps that node's scratch, so the floor would not lower-bound its inline completion. Decided by
    the default reading (gh-ocannl-1017), not by which alternatives exist: a cap-materialized node
    with no smaller footprint offers the same lone [`Inline] and leaves the floor sound. Exposed for
    tests. *)

val flip_twin_identity :
  static_indices:Ir.Indexing.static_symbol list ->
  lineage:Ir.Tnode.Placements.t ->
  inherited:(Ir.Tnode.t -> bool) ->
  enablement:Set.M(Ir.Tnode).t ->
  disablement:Set.M(Ir.Tnode).t ->
  Ir.Low_level.optimized ->
  node_tag:(Ir.Tnode.t -> string option) ->
  chain:(Ir.Tnode.t -> Ir.Low_level.reading option) ->
  Ir.Low_level.flip_candidate ->
  Ir.Low_level.flip_alternative ->
  string option
(** The rule behind {!type-placement_surface}'s [ps_twin_identity], over an already-lowered routine:
    [placement_surface] applies it to its decision lowering with the context's placements as
    [lineage], {!Context.inherits_computation} as [inherited] and the surface's enablement classes.
    Exposed so a test can reach the two refusals no [Assignments] lowering can isolate
    (test/operations/flip_twins.ml): a neighbourhood whose statement-level local is defined in a
    separate top-level statement, or by none -- shapes only hand-built raw code has -- and the
    inherited-computation refusal with everything else held fixed ([inherited] swapped on the same
    lowering). *)

(** {2 The untuned default: the model's choice and the seeded plan} *)

val model_default_enabled : bool Lazy.t
(** Config [model_default_schedule]: recipe-level untuned compiles ([Train.to_routine],
    [Train.run_once], the benchmark runners) route through {!Make.model_default} instead of
    {!Context.compile}. *)

val model_operand_loads :
  capabilities:Ir.Backend_intf.codegen_capabilities ->
  Ir.Low_level.optimized ->
  Ir.Cost_model.load_count
(** {!Ir.Cost_model.operand_load_count} under [capabilities]' [mma_operand_loads] rule and
    [mma_operand_fragments] structure, for the statements its [mma_accepts] hook probe accepts: the
    count {!model_family_search} breaks exact ties with and {!Make.model_explain} reports
    (gh-ocannl-1254): [Undescribed] where the backend describes no arm for some statement (every
    backend but CUDA). The walk keys only [Loads]. Exposed for tests. *)

val scalar_blocktile : sketch_params -> bool
(** The unfused GPU scalar blocktile with no twin flavor. The seeded untuned default draws from this
    set (gh-ocannl-1324), and {!Make.model_default} admits it under the seeded ranking policy
    (gh-ocannl-1253). Exposed for tests. *)

val model_family_search :
  ?on_rejected:(unit -> unit) ->
  ?admit:(sketch_params -> bool) ->
  ?on_excluded:(unit -> unit) ->
  ?coalesced:bool ->
  capabilities:Ir.Backend_intf.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  peak_flops:float option ->
  peak_memory_bandwidth:float option ->
  score:(Ir.Low_level.optimized list -> float option) ->
  incumbent:float ->
  Ir.Low_level.optimized ->
  ((sketch_params * float) option * Ir.Schedule_space.search_stats * float option) option
(** {!Make.model_default}'s branch-and-bound walk over the factored family of one lowering
    ({!sketch_family_tree}: the matmul family, or since gh-ocannl-697 the conv family):
    [(best, stats, bound)], where [best] is the first leaf whose [score] (of its scheduled form) is
    strictly below [incumbent], the threshold tightening as leaves improve on it, and [bound] the
    family's schedule-invariant roofline floor under the envelope. Exact ties between leaves go to
    fewer tile-MMA operand load instructions ({!model_operand_loads} under [capabilities] —
    {!Make.model_default} passes the backend's; gh-ocannl-1254) between leaves that both have
    tile-MMA sites, then to the first; a tie never displaces [incumbent]. Sketches are scheduled at
    [capabilities]' [accum_prec]. [on_rejected] is called for each leaf whose schedule fails to
    apply; a leaf [admit] refuses is left unscored, [on_excluded] called, before it is scheduled
    ({!Make.model_default}'s seeded admission policy). [None] for a lowering neither family claims.
    A conv path carries no certain-traffic increment, so its bound is the schedule-invariant floor,
    sound for every completion. With [coalesced] (default [false]; {!Make.model_default} passes
    {!model_ranks_coalesced}), the coalesced layouts' leaves ({!coalesced_seed_params}) are scored
    after the walk, leaf by leaf under the same [admit] and accounting and with no bound, and one
    displaces the walk's pick (or [incumbent]) only by strict improvement (gh-ocannl-1600). Exposed
    so a test can drive the walk with stand-in limits and load rules on any backend. *)

val model_ranks_coalesced : limits:Ir.Backend_intf.hardware_limits -> bool
(** gh-ocannl-1600: whether {!Make.model_default} ranks the coalesced layouts -- where the terms
    that tell them from their uncoalesced twins are priced: [ranking_transaction_rate] resolves, the
    backend states its [simdgroup_width], and a geometry term is priced: the occupancy factor
    ([ranking_workgroup_capacity], the device residency and {!ranking_fill_model} all resolve) or,
    since gh-ocannl-1821, the staged-copy term ([ranking_staged_copy_rate] and {!ranking_fill_model}
    resolve). Its numerics-preserving set then also admits a coalesced scalar blocktile. Exposed for
    tests. *)

val seeded_candidates_judged :
  ?capabilities:Ir.Backend_intf.codegen_capabilities ->
  limits:Ir.Backend_intf.hardware_limits ->
  min_reduction:int ->
  rank_coalesced:bool ->
  Ir.Low_level.optimized ->
  (sketch_params list, string) Result.t
(** Untuned GPU candidates in fallback order, before schedule validation. Exposed for tests. *)

val seeded_params :
  ?capabilities:Ir.Backend_intf.codegen_capabilities ->
  limits:Ir.Backend_intf.hardware_limits ->
  min_reduction:int ->
  Ir.Low_level.optimized ->
  sketch_params option
(** The parameters {!Make.seeded_default} seeds into one fission segment (gh-ocannl-1324): [None]
    unless the segment is a matmul site ({!detect_matmul_canonical}, so backprop's contractions
    count) with a reduction extent (its innermost contraction loop's extent times every enclosing
    contraction loop's — for a backprop weight gradient, the batch-and-sequence product) of at least
    [min_reduction]. The output's storage precision does not enter (gh-ocannl-2195): a site whose
    accumulator precision widens its storage is seeded too, since [Privatize] mints its tile wide
    only where the default's serial rendering widens (gh-ocannl-1151), so the seeded sketch keeps
    the default's narrowing points; see {!Make.seeded_default}. Otherwise one leaf of the segment's
    own GPU {!matmul_sketch_tree} — so every refutation the search applies applies here — restricted
    to the unfused scalar blocktile pipeline without twin flavors: batch loops as grid blocks on a
    batched site where the device admits them, and the first geometry of a fixed preference list
    (64x64x8/4x4, 32x32x8/4x4, 32x32x16/2x2, 16x16x8/2x2, 16x16x8/4x4) whose launch has 128 blocks,
    else the one putting the most threads on the output — among the geometries padding the output by
    at most an eighth, where there are any. [capabilities] as for {!matmul_sketch_tree}: the
    compiling context's {!Context.codegen_capabilities}, so the tree's workgroup-memory refutation
    charges the staged tiles exactly as the gate judging the seeded kernel does; every caller
    holding a context passes them, the seeded plan's decision rule included. Exposed for tests. *)

val seeded_default_backend : Ir.Backend_intf.backend_facts -> bool
(** Whether {!Make.seeded_default} seeds on a backend with these facts: its [seeds_untuned_default]
    (CUDA and HIP). Exposed for tests. *)

val seeded_split_backend : Ir.Backend_intf.backend_facts -> bool
(** Whether {!Make.seeded_default} splits long reductions on this backend: its
    [splits_untuned_reductions] (CUDA, HIP and Metal; see {!seeded_split_sites}). A test states what
    each backend promises through these, never a restated list. Exposed for tests. *)

val search_shaping_key_read : facts:Ir.Backend_intf.backend_facts -> string -> bool
(** Whether a search on a backend with [facts] can read the [Utils.Search_shaping] configuration key
    [key] (gh-ocannl-1331): the [gpu_default_*] keys follow the backend's contraction seeding, split
    and sink capabilities, respectively. [autotune_seeded_singles] applies where the backend seeds
    sketches. [autotune_register_tile_rm_twin] is read where {!Ir.Backend_intf.renders_on_host_pool}
    does (only the CPU register-tiled rendering reads it), the default pipeline's keys per
    {!Ir.Schedule.search_shaping_key_read}, and every other key everywhere. A key a backend's search
    cannot read keys nothing in its trajectory identity ({!search_shaping_identity}). Exposed for
    tests. *)

val search_shaping_identity :
  facts:Ir.Backend_intf.backend_facts -> limits:Ir.Backend_intf.hardware_limits -> string
(** The [Search_shaping] part of {!Make.tune}'s search-trajectory identity on a backend with [facts]
    at [limits]: [Utils.config_class_fingerprint] of the class, over the keys
    {!search_shaping_key_read} says the backend reads, with defaults resolved per device
    ({!Ir.Schedule.resolve_search_shaping_value}). Exposed for tests. *)

val seeded_split_sites :
  facts:Ir.Backend_intf.backend_facts ->
  min_serial:int ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (sr_site * int) list
(** The reductions {!Make.seeded_default} splits (gh-ocannl-1325), each with its block count: the
    {!split_reduce_sites} (the split's own legality and enabling interchange, as the search proposes
    them) whose serial chain per output cell -- [sr_cost / sr_out] -- is at least [min_serial] ([0]:
    none), scatter sites excepted; each at the block count of the search's menu ([32; 128; 512], at
    most half the split loop's extent and at most the square root of the chain, gh-ocannl-1414)
    giving the most first-pass threads up to 32768, else the smallest such; a chain too short for
    every count is not split. The choice reads no device property, so the split, and the summation
    order it fixes, depend on the routine alone. Empty where {!seeded_split_backend} is false for
    [facts]. The split was CUDA's alone until its first pass ran the block loop outside the cell
    loops ([sr_block_hoist], gh-ocannl-1412): before that, HIP's gpt2_mini_train b256 step measured
    1.42x SLOWER split (885 to 1256 ms, gfx1151 unified memory) where CUDA gained 1.39x. Exposed for
    tests. *)

val seed_gate_setting : unit -> [ `Auto of [ `Delivery | `Legacy ] | `Threshold of int ]
(** The configured [gpu_default_sketch_min_reduction], unresolved: [`Auto] (either pricing) or a
    threshold, as {!seeded_default_gate} reads it before resolving [auto] (gh-ocannl-2306). Raises
    [Utils.Invalid_config_value] naming the key on anything else. Exposed for tests. *)

val seeded_default_gate : limits:Ir.Backend_intf.hardware_limits -> seed_gate
(** Config [gpu_default_sketch_min_reduction]: an integer is [Min_reduction]; [auto] is [Ranked]
    under {!ranking_capacity}'s capacity and {!ranking_cache_bandwidth}, and [Min_reduction 32] —
    the threshold's measured default — where nothing calibrates either tier: no advisory (Metal) and
    no [model_cache_capacity] / [model_cache_bandwidth] override. An explicit [none] override is a
    calibration and keeps [Ranked], even with both tiers off. [auto-legacy] uses the same rule with
    no operand-delivery charge or launch tail in the gate score, leaving leaf pricing intact
    (gh-ocannl-2335). Raises [Utils.Invalid_config_value] naming the key on anything else
    (gh-ocannl-1332). Exposed for tests. *)

val model_seeding :
  facts:Ir.Backend_intf.backend_facts ->
  limits:Ir.Backend_intf.hardware_limits ->
  (seed_gate * int * bool * bool) option
(** Whether {!Make.model_default} uses the seeded plan's sketch admission policy, and the settings
    it uses there. A backend with only reduction sinking can use the sunk incumbent while ranking
    the ordinary sketch menu. Exposed for tests. *)

val seeded_memo : unit -> seeded_memo
(** An empty {!type-seeded_memo}. Exposed for tests. *)

val seeded_plan :
  ?min_reduction:int ->
  ?seed_gate:seed_gate ->
  ?min_serial:int ->
  ?reduction_sink:bool ->
  ?seed_narrow:bool ->
  ?memo:seeded_memo ->
  ?capabilities:Ir.Backend_intf.codegen_capabilities ->
  facts:Ir.Backend_intf.backend_facts ->
  limits:Ir.Backend_intf.hardware_limits ->
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  seeded_plan option
(** The plan {!Make.seeded_default} would compile [opt] under, derived on a hermetic copy; [None]
    where that is the plain default pipeline (another backend, scheduling or fission off, the
    thresholds at 0, or nothing to split, seed or sink). The optional arguments are
    {!Make.seeded_default}'s, the [auto] gate included: {!Make.tune} seeds this plan first, and the
    plan's {!seeded_plan_digest} joins the search trajectory's identity, so a gate steered by the
    device description's [Untimed] capacity reaches the search only as the plan it resolved to
    (gh-ocannl-1253). [capabilities] are the compiling context's, which {!seeded_params} prices
    workgroup memory by — in the plan's segments and in its decision rule; {!Make.tune} passes its
    context's, as the untuned compile does. [memo] (default: a fresh one) takes and records the
    derivation's per-segment decisions; {!Make.tune} shares one with its {!seeded_resplit}s. *)

val seeded_resplit :
  ?memo:seeded_memo ->
  seeded_plan ->
  (sr_site * int) list ->
  Ir.Low_level.optimized ->
  seeded_plan option
(** [seeded_resplit plan split opt] (gh-ocannl-1697): [plan] re-derived with [split] for its split
    prelude -- the prelude applied to a hermetic copy of [opt], the lowering [plan] was derived on,
    then the plan's decision rule over the split routine, exactly as {!val-seeded_plan} derived
    [plan] (the rule is [plan]'s [sp_start], so the gate's device readings reach {!Make.tune} only
    through the plan). A seeded split single is this with one site's choice changed: every segment
    the change leaves alone is decided as [plan] decided it, by the same rule on the same code,
    which [memo] (default: a fresh one) shares instead of probing again; it prints no seeding
    census. [None] for a plan without a rule (one the untuned compile builds for itself) or where
    the prelude does not apply. With [plan]'s own split it is [plan] again. Exposed for tests. *)

val seeded_resplit_label : from:string -> sr_site -> int option -> string
(** A seeded split single's label: [F_resplit[<site at its block count>; plan <prefix of from>]],
    the site rendered as a split-reduce label renders it, [b0 unsplit] for [None]; [from] is the
    {!seeded_plan_digest} of the plan the single changes. Never prefixed [F_seeded] or [F_swap].
    Exposed for tests. *)

val seeded_plan_digest : seeded_plan -> string
(** The plan's identity from its content (split sites by target name, extents and block count; the
    segmentation; each segment's decision and the structural digest it was decided on), alike in
    every process deriving it from the same lowering under the same settings. Exposed for tests. *)

val seeded_plan_label : seeded_plan -> string
(** The search's label for the plan's seed:
    [F_seeded[<n> segs, <k> seeded, <s> sunk, <p> split, plan <digest prefix>]]. *)

val seeded_swap : seeded_plan -> (seg_key * sketch_params) list -> seeded_plan
(** [seeded_swap plan choices] (gh-ocannl-1664): [plan] with every segment a key of [choices] names
    -- by its first unit in the plan's own segmentation -- decided [Seeded_sketch] of the key's
    parameters, under the key's structural digest. The split prelude, the segmentation, every other
    decision and the narrow-storage admission are [plan]'s own, so the swapped plan's replay cuts
    and schedules as [plan]'s does except on the named segments. [plan] itself where it has no
    segmentation of its own. Exposed for tests. *)

val seeded_swap_label :
  ?staff:(seg_key * sketch_params) list -> seeded_plan -> (seg_key * sketch_params) list -> string
(** A seeded single's label: [F_swap[<entries>[ | staff <staff>]; plan <digest prefix>]], the
    entries and staff rendered as {!fiss_sketch_label} renders its entries, the digest prefix the
    one {!seeded_plan_label} prints for [plan]. Exposed for tests. *)

val seeded_single_seeds :
  ?census:(where:string -> Ir.Low_level.optimized -> unit) ->
  ?scatter_packets:bool ->
  capabilities:Ir.Backend_intf.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  seeded_plan ->
  Ir.Low_level.optimized ->
  segment_seeds list
(** The seeded singles' menu before {!Make.tune}'s model pre-filter (gh-ocannl-1664): the keyed
    segments of the plan's own segmentation, cut on a hermetic copy of the base lowering as an
    [F_seeded] candidate cuts it -- the plan's split prelude applied whole-routine, then its
    recorded segmentation replayed -- each with the seeds {!val-search_seeding} proposes for a
    segment ({!sketch_seed_params} then {!coalesced_seed_params}); a segment with none is left out.
    Keys are {!seg_key}s of that segmentation, so {!seeded_swap} finds their segments. Empty where
    the plan has no segmentation of its own or it no longer applies. [census] as
    {!val-search_seeding}'s, tagged [tune seeded segment <key tag>]. Exposed for tests. *)

val refine_segments :
  coarse:(int * 'k * int * 'p) list ->
  fine:(int * 'k * int * 'p) list option Lazy.t ->
  seed:('k -> 'p -> 's option) ->
  (int * 'k * int * 's option * 'p) list * int
(** The site refinement of {!Make.seeded_default} (gh-ocannl-1413): two segmentations of one
    routine, given as [(first unit, kind, units, pre-schedule slice)] per segment, are compared
    block by block, a block being a maximal run of units whose ends are segment boundaries in both.
    A block takes its [fine] segments when more of them [seed] than of its [coarse] ones, and keeps
    its coarse segments otherwise. Returns the result with each segment's seed, and the number of
    coarse segments replaced. Exposed for tests. *)

(** {2 The timing instrument: calibration, windows and their observers} *)

val ranking_multiprocessors : limits:Ir.Backend_intf.hardware_limits -> int option
(** The launch fill's multiprocessor count alone (gh-ocannl-1479): config [model_multiprocessors]
    over the backend's advisory [multiprocessors]; the calibration's input, which needs it before a
    saturating thread count exists. An [Untimed] reading, like {!ranking_capacity}. Exposed for
    tests. *)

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
    rescue may follow. Exposed so {!Make.time_routine}'s dispatch maximum is stated against it. *)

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
(** Raised by {!sample_window} when its [hopeless] answers, and so by {!Make.time_routine} and the
    calibration helpers given a [hopeless_against] reference. *)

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
(** 1.05: the ratio {!Make.tune} cuts a seeded single's window at (gh-ocannl-1697), where
    {!seeded_hopeless_cut} is on (it is off by default), against what that reading must undercut to
    matter -- the running seeded composite, or the beam's bar where that is higher. A seeded single
    is the seeded plan with one choice changed, so it reads within a few percent of its reference
    (on the gh-ocannl-1664 measurement of [gpt2_mini_train] on HIP, a median 1.035x the running
    best, the slowest 1.6x), and {!hopeless_ratio} would cut none of them. What bounds this cut is
    the window's own noise rather than a stall: noise only adds time, and those windows' medians sat
    within 2% of their minima, so a full window reading under the reference needs every one of its
    first samples more than 5% over a later one. The stated boundary is {!hopeless_window}'s at this
    ratio: a uniform delay of more than 5% over the first samples that then leaves. Exposed for
    tests. *)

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
    {!Make.tune} bounds the serial baseline's window alone, at {!baseline_window_ms}: on cc a
    seconds-long serial step paid the sixteen-sample floor in full (56-80 s per [gpt2_mini_train]
    placement arm). The floor is there for sub-millisecond kernels, whose min-of-3 is launch jitter;
    a window under the bound keeps it. Noise only adds time, so a bounded reading is at least the
    full window's: the baseline can lose a near-tie it would have won, never win one it would have
    lost. The candidates keep the floor. [at_least_ms] gates a queued calibration's singles as
    {!hopeless_window}'s does. Exposed for tests. *)

val hopeless_window :
  ?ratio:float -> ?at_least_ms:float -> reference_ms:float -> timing_sample list -> hopeless option
(** Whether a timing window, oldest sample first, may end before its sample floor because its
    candidate is out of the running against [reference_ms] -- the reading its caller ranks it by
    (gh-ocannl-1527): at least {!hopeless_min_samples} samples, whose minimum [per_launch_ms] is
    finite, over [ratio] (default {!hopeless_ratio}) times the reference and at least [at_least_ms]
    (default 0), and which {!window_result} does not find dispersed. [None] for a reference that is
    not finite and positive. {!Make.tune} passes {!seeded_hopeless_ratio} for a seeded single's
    window, whose argument is that constant's.

    Why it cannot flip a ranking within the noise the timing rules bound: noise only adds time, so a
    window's minimum only falls; the full window could read under the reference only if every sample
    so far were inflated beyond twice the stall ratio, and a stall that spares some sample leaves
    the minimum clean, while one that inflates most but not all of them disperses the window, which
    then never cuts. The stated boundary: a co-tenant that delays every one of the first samples
    uniformly by more than the ratio and then leaves is not detected -- the uniform delay the
    admission rule already accepts as a valid reading of a whole window.

    [at_least_ms] is how {!Make.time_routine} gates a queued calibration's synchronized singles: it
    passes {!queued_batch_ms}, the minimum at which cc and Metal settle at depth 1, where the
    singles are the reading. On CUDA/HIP a depth-2 probe follows and could settle deeper; a single
    of at least the target over the ratio stays out of the running at any depth unless the fixed
    per-batch synchronization term exceeds three quarters of it (7.5 ms, against a ~60 us round
    trip). Exposed for tests. *)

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
(** Adds an observer of every {!Make.time_routine} / {!calibrate_and_time_with_retry_observer} call
    that returns IN THE CALLING DOMAIN, for the rest of the domain's life, after the observers
    already installed there. Trace-only (gh-ocannl-1263): observing changes nothing measured or
    ranked -- an observer that raises is reported on stderr and dropped (a process-fatal exception
    excepted), so the call still returns its reading (gh-ocannl-2246) -- and a search running in
    another domain neither reaches nor disturbs it — the treatment [autotune_log] got for searches
    in different domains (see {!with_streams}). A newly spawned domain starts with none. How the
    benchmarks' [BENCH_TIMING_TRACE] is installed. No configuration selects it. *)

val install_compile_observer : (compile_record -> unit) -> unit
(** Adds an observer of every compile a {!Make.tune} call IN THE CALLING DOMAIN makes, as
    {!install_timing_call_observer} does for timing calls: trace-only, per domain, observers called
    in installation order. How the benchmarks' [BENCH_TIMING_TRACE] prints compiles. *)

val with_timing_call_observer : (timing_call -> unit) -> (unit -> 'a) -> 'a
(** [with_timing_call_observer f body] runs [body] with [f] added as by
    {!install_timing_call_observer}, restoring the domain's observers on return or exception, so
    scopes nest. *)

val install_timing_call_raised_observer : (timing_call_raised -> unit) -> unit
(** Adds an observer of every tagged {!Make.time_routine} call that raises IN THE CALLING DOMAIN
    after its pre-dispatch validation began, for the rest of the domain's life, after the observers
    already installed there -- {!install_timing_call_observer}'s sibling for the calls that return
    no record (gh-ocannl-2246). Called where the exception leaves the call, before the search's
    failure boundary classifies it; trace-only: the observer cannot catch the failure, and an
    observer that raises is reported on stderr and dropped (a process-fatal exception excepted), so
    the observers after it still see the call and the call's own exception propagates unchanged,
    with its backtrace. How the benchmarks' [BENCH_TIMING_TRACE] names each raised call's candidate
    and exception. No configuration selects it. *)

val with_timing_call_raised_observer : (timing_call_raised -> unit) -> (unit -> 'a) -> 'a
(** [with_timing_call_raised_observer f body] runs [body] with [f] added as by
    {!install_timing_call_raised_observer}, restoring the domain's observers on return or exception,
    so scopes nest. *)

exception Timing_stopped
(** Raised by {!Make.time_routine} when its [stop] answers [true] (gh-ocannl-1556). *)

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
(** {!Make.time_routine} after its warmup — the calibration and the timed loop, the domain's
    {!with_timing_call_observer} observers included — with the device reduced to [batch depth],
    which must dispatch [depth] launches back to back, synchronize once and return the wall in
    milliseconds. [queue_depth_cap] is {!queue_depth_cap_for_backend}'s value for the backend being
    modelled; it also selects between the CUDA/HIP affine calibration and the historical cc/Metal
    single estimate. Exposed so a test can drive the whole timing policy on an injected clock and
    count its launches exactly (gh-ocannl-1074). [retry_contended] is
    {!retry_contended_window_for_backend}'s value for the backend being modelled; it enables one
    retry only under [Queued], never [Isolated]. [dispersion] is the policy {!Make.time_routine}
    picks with {!dispersion_policy_for_backend}. [on_retry] runs once when a fresh contention retry
    starts, before any retry dispatch; [on_call] receives the call's {!timing_call} record as
    {!Make.time_routine}'s does, its [setup_ms] timed from this call's own start and its [tagged]
    false. [phase] is reported as {!batch_decision}'s, and [hopeless_against] ([None]: never) cuts
    as {!Make.time_routine}'s does, and [prior_depth] ([None]: none) settles as its does. *)

val retry_contended_window_for_backend : Ir.Backend_intf.backend_facts -> bool
(** Whether a backend's contended queued windows get one immediate retry: its
    [retries_contended_window] fact (Metal only). Exposed for tests. *)

(** {2 Seams, settings and the one-search-at-a-time lock} *)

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
end

val on_candidate_attempt : (string -> unit) Seam.t
(** Fault-injection seam for the containment tests (gh-ocannl-550), called with each candidate's
    label just before its compile — including the baseline's, which is a candidate (gh-ocannl-533);
    that one is called inside the base compile's transform, so a fault injected there is classified
    like any other and surfaces as the pre-search failure of a search that never started. The
    default is a no-op and no configuration selects it; raising from it terminates the search the
    way an uncontainable failure does — the [Search_died] report (carrying its failure) is emitted
    to [?report] and the exception propagates out of {!Make.tune}, which is what
    [Train.tune_placements] must survive without losing the other arm's winner. Not a production
    seam: candidate failures that a backend {e can} attribute are contained without it (see
    [declines]). *)

val on_staffed_start :
  (menu:(seg_key * sketch_params list) list ->
  (seg_key * sketch_params) list ->
  (seg_key * sketch_params) list)
  Seam.t
(** Test seam for the staffed sweep (gh-ocannl-1138, config [autotune_staffed_singles]), called once
    per search that sweeps with [~menu], the coarse segment keys and the parameters seeded for each,
    and the running composite the sweep would start from (the seeded untuned plan's sketches matched
    to those keys; empty where there is no seeded plan, on cc always); the sweep starts from its
    result. It is how a test gives a key a choice before that key's own sweep, which only a seeded
    plan does in production. The default is the identity and no configuration selects it. *)

val on_seeded_plan : (seeded_plan option -> seeded_plan option) Seam.t
(** Test seam for the search's seed (gh-ocannl-1441): called with the seeded untuned plan
    {!Make.tune} derived on its base lowering ({!val-seeded_plan}; [None] off CUDA/HIP or where it
    is the default pipeline), at most once per call; the search seeds, falls back to and names in
    its trajectory identity what it returns. It is how a test runs two seeds against one trajectory,
    which no setting does alone: the keys that steer the plan render in the trajectory's settings
    themselves. The default is the identity and no configuration selects it. *)

val on_timing_identity :
  (Ir.Backend_intf.timing_identity option -> Ir.Backend_intf.timing_identity option) Seam.t
(** Test seam for the backend timing-identity read (gh-ocannl-2953): called once per
    {!Make.read_timing_identity} invocation with the value {!Driver.timing_identity} returned; the
    caller keys its cache (or disables caching on [None]) under what it returns. It is how a test
    injects a transient OS error between reads to verify that [Train.tune_placements] reads once and
    threads the result across its placement store and every arm, flip and replay search. The default
    is the identity and no configuration selects it. *)

val seeded_hopeless_cut : bool Seam.t
(** Whether {!Make.tune} cuts a seeded single's window as hopeless, at {!seeded_hopeless_ratio}
    (gh-ocannl-1697). Default [false], and no configuration selects it: on [gpt2_mini_train]/HIP
    (unified memory, minix) the cut bought 7-12% more seeded singles per 600 s budget, but its arm's
    tuned step p50 lost to the base in 5 of 6 pairs (median ratio 1.009 over 4 pairs) where the
    split singles alone lost in none, and the 1.05 ratio is the suspect. Kept, and exercised by its
    tests, for the follow-up that measures another ratio. Exposed for tests. *)

val on_privatize_proposal :
  (target:Ir.Tnode.t -> over:Ir.Indexing.symbol -> (unit, Ir.Schedule_outcome.cause) Result.t)
  Seam.t
(** Fault-injection seam (gh-ocannl-1438, gh-ocannl-1463): called with each proposal just before
    {!privatize_extension} validates it; returning [Error cause] drops the proposal as the op's own
    refusal would, while an untyped exception escapes as a bug. No workload of the tuning corpus
    reaches a real refusal on cc, so this is how a test puts a dropped proposal through a real
    search. The default returns [Ok ()] and no configuration selects it. *)

val on_candidate_preflight : (string -> unit) Seam.t
(** Fault-injection seam for the pre-dispatch containment tests (gh-ocannl-564), called with a
    routine's name inside the {!Ir.Schedule_outcome.Preflight} region of its timing run, just before
    {!Context.check_launch_bindings}. Raising from it classifies exactly as a real per-candidate
    validation failure does: for a candidate a contained decline under
    [Unclassified_key (Preflight, _)]; for the baseline the propagating pre-search failure a
    baseline timing failure always is.

    It exists because even the per-candidate trigger — an out-of-range static binding — needs a
    candidate whose static ranges differ from its siblings' to arise naturally, which the preset
    families do not supply. The lineage-wide triggers cannot be reached through it at all any more:
    {!Context.check_lineage_runnable} runs outside this region (gh-ocannl-569), so injecting one of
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

val search_setting : unit -> bool
(** Config [autotune_search] (default [true]): what {!Make.tune} searches under when its caller
    passes no [?search]. *)

val resolve_cache_dir : ?cache_dir:string -> search:bool -> unit -> string
(** The schedule cache directory a tuning call uses, or [""] for none: [cache_dir] when given, else
    config [autotune_cache_dir] — except that with the search off only a CHOSEN directory (passed,
    or set at some config source) counts, the built-in default being treated as no cache
    (gh-ocannl-559). {!Make.tune} resolves its directory through this, and so does
    [Train.tune_placements] for the placement-decision store it keeps in the same directory
    (gh-ocannl-786), so the two open the same directory under the same rule. A pin directory
    ({!pin_dir_setting}) takes precedence over [cache_dir] and the configured directory alike, with
    the search on or off (gh-ocannl-2797). *)

val pin_dir_setting : unit -> string
(** Config [autotune_pin_dir] (default unset, [""]): the pinned-crown store (gh-ocannl-2797,
    gh-ocannl-2874). When set, it is the directory {!resolve_cache_dir} returns, so every
    {!Make.tune} call and the placement-decision store read and write it; a search there stores its
    crown even when some of its timing windows were refused, a process losing a concurrent pin
    publication replays the kept pin strictly as a [Cache_replay], and a stored crown replays
    strictly: one that no longer replays ends the call as a [Pre_search_failure] rather than
    searching again. *)

exception Concurrent_search of { holder : int; caller : int }
(** Raised by {!Make.tune} and [Train.tune_placements] when another domain's search is running
    (gh-ocannl-1352): searches run one at a time per process. [holder] and [caller] are the two
    domains' ids ([Domain.self ()]). The compile path a search drives keeps process-wide state that
    was never made safe for two domains at once (tensor-node registries and uid counters, the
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
    callback that tunes) is not refused. {!Make.tune} runs inside it; a caller wrapping several
    searches that must not interleave with another domain's (as [Train.tune_placements] does) takes
    it for the whole span. *)

val lineage_accesses : Ir.Low_level.optimized -> Ir.Tnode.t -> string
(** How the lowering's code accesses the node: ["r"], ["w"], ["rw"], or ["-"] for not at all. Stable
    under the bounds drift, and per node, so [Train.placement_problem] tags each node with it inside
    its canonically numbered (process-independent) key. *)

val budget_setting : unit -> float option
(** Config [autotune_budget_seconds] as {!Make.tune} resolves it (gh-ocannl-1409): [Some] seconds
    when the setting is a positive number, [None] (no budget) when it is empty, zero or negative;
    text that is no number raises [Utils.Invalid_config_value] (gh-ocannl-1332). Exposed for tests.
*)

val budget_floor_unmeasured :
  budget_cut:bool -> auto_sched:bool -> baseline_dispatched:bool -> floor_measured:bool -> bool
(** gh-ocannl-1409: whether a cut search ships the untuned default compile and stores nothing. The
    budget cut it ([budget_cut]), it measured neither untuned floor ([floor_measured]: the default
    seed's time, the baseline's when automatic scheduling is off, or the seeded plan's), and the
    untuned default is a form a timed candidate could be slower than -- a scheduled pipeline
    ([auto_sched]) or a dispatched serial baseline ([baseline_dispatched]), not the undispatched
    serial form of a GPU with automatic scheduling off. Exposed for tests. *)

val budget_elapsed : (float -> float) Seam.t
(** Test seam (gh-ocannl-1409): maps the call's real elapsed seconds to the seconds a budget check
    reads. A test substitutes a virtual clock -- the attempts so far, say -- to place a cut at a
    chosen candidate, which a wall clock cannot. The default is the identity and no configuration
    selects it. Read as each attempt and beam round starts, around each candidate compile (the
    projection's evidence) and before each batch of a non-floor candidate's timing (gh-ocannl-1556).
*)

val call_budget_setting : unit -> float option
(** Config [tune_call_budget_seconds] as [Train.tune_placements] resolves it (gh-ocannl-1440), by
    {!budget_setting}'s grammar: [Some] seconds for a positive number, [None] for empty, zero or
    negative, [Utils.Invalid_config_value] for text that is no number. *)

val call_budget_elapsed : (float -> float) Seam.t
(** Test seam (gh-ocannl-1440): {!budget_elapsed} one level up -- maps a [Train.tune_placements]
    call's real elapsed seconds to the seconds its budget split reads. The default is the identity
    and no configuration selects it. *)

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
    set the flags of the {!timing_result} that {!Make.time_routine} itself RETURNS, exactly as
    admission does (the two applications agree): a test timing a routine directly, as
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
(** The scripted clock for an executed search (gh-ocannl-1558): {!Make.time_routine} passes every
    batch wall it measures through it -- the warmup's excluded -- with the batch's depth and the
    call's 0-based batch ordinal, so a test can make a real routine's windows dispersed and drive
    the ordinary admission path end to end. Default the identity; no configuration selects another.
*)

val apply_measurement_seam : label:string -> digest:string -> timing_result -> timing_result
(** Candidate-window admission and scripted measurement, shared by real searches and deterministic
    opposing controls. Production refuses contended and unbatched windows before calling
    {!on_candidate_measured}; {!with_uncontended_test_windows} explicitly opts a scripted fixture
    out of those refusals only, and {!with_contended_test_windows} into the first for every window.
    Exposed for tests. *)

val staffed_singles_setting : unit -> bool
(** Config [autotune_staffed_singles] as {!Make.tune} resolves it (gh-ocannl-1138, default [false]):
    whether its per-segment singles are swept against a running composite. A staffed search times
    its recombination composites inside the sweep, so a test counting the bare search's extra
    composite window reads this rather than restating the default. Exposed for tests. *)

val default_seed_label : facts:Ir.Backend_intf.backend_facts -> string option
(** The label {!on_candidate_measured} receives for the candidate a search on a backend with [facts]
    attributes as the untuned default — the one whose refused window sets [report.default_refused]
    and whose time is [report.default_ms]. [Some "baseline"] with automatic scheduling inactive,
    where the default is the serial form — [None] there on a GPU backend, which never dispatches it
    (gh-ocannl-532); the default-reproducing [config_thresholds] seed's label with it active and
    fissioning; [None] when it is active without fission, where no candidate reproduces the default.
    {!Make.tune}'s own attribution reads this, so the two cannot disagree. One case it cannot
    foresee: a default seed whose code equals the serial baseline's dedups against it, and is timed
    only under the label ["baseline"]. Exposed for tests. *)

(** {2 The context driver (gh-ocannl-1754)}

    The autotuner reaches an execution context only through a {!Driver}: everything above this point
    is driver-independent, and {!Make} is the part of the autotuner that compiles, runs and times.
    The top-level [tune], [time_routine], [model_default] and their siblings are [Make]'s
    instantiation over {!Context}. Types {!Make} declares are generative per instantiation; types,
    exceptions and process-wide state declared above (reports, outcomes, {!Concurrent_search}, the
    {!Seam} hooks) are shared by every instantiation. *)

(** The autotuner's entry points over a driver: what compiles, runs and times. *)
module Make (D : Driver) : sig
  val placement_surface :
    ?name:string ->
    ?ordering:[ `Cost | `Enablement | `Profitable ] ->
    ?evidence:report list ->
    ?target:model_target ->
    D.ctx ->
    D.program ->
    Ir.Indexing.unit_bindings ->
    placement_surface
  (** Read and rank the decision surface from [ctx] (analyze-only — two hermetic lowerings via
      {!Context.lowered_for_decisions}, sharing the gh-560 analysis cache; no backend codegen, no
      effect on [ctx]). [name] names the computation for those lowerings exactly as
      {!Context.compile}'s does, and is what makes this work for a comp carrying no
      {!Ir.Assignments.Block_comment} (gh-ocannl-669). [ordering] defaults from config
      [tune_flip_ordering] ([profitable]). [evidence] is the completed searches [`Profitable] weighs
      the enablement prior against ({!family_profit_of_reports}, reported as [ps_profit]):
      [Train.tune_placements]' flip refinement passes the placement A/B arms' reports, while
      {!model_default}'s placement search (config [model_default_placements]) passes none — it
      measures nothing, so the prior stands there. Under an unconditional ordering the evidence is
      not derived at all, so such a run never reads [tune_flip_profit_margin]. [target] (default:
      the context's) is the target the lowerings and the enablement judge for ({!model_target}). *)

  val compile_advisory :
    ?name:string ->
    ?on_fallback:(exn -> unit) ->
    ?fallback_if:(unit -> bool) ->
    ?on_unrecovered:(Ir.Schedule_outcome.classified_cause -> D.ctx * D.routine) ->
    (Ir.Low_level.optimized -> Ir.Low_level.optimized list) ->
    D.ctx ->
    D.program ->
    Ir.Indexing.unit_bindings ->
    D.ctx * D.routine
  (** {!Context.compile_outcome} with advisory provenance and the given [lowered_transform], falling
      back to a plain {!Context.compile} — the ordinary default pipeline — for a classified compiler
      rejection, including validation in backend codegen. Fatal failures propagate without retrying.
      [on_fallback] is called with the public rendering of the cause when fallback fires.
      [fallback_if] (default: always) is consulted first, for transforms that may themselves have
      degraded to the default pipeline — [false] re-raises the original exception, backtrace
      included, instead of duplicating a compile that has nothing to fall back to; given
      [on_unrecovered], that classified cause is handed to it instead of raised — as is a classified
      failure of the fallback compile itself — so a caller with a fallback of its own acts on a
      classified rejection alone, never on a fatal failure (gh-ocannl-1390). For advisory transforms
      only: a failure of the default pipeline itself propagates. [name] names the routine, exactly
      as {!Context.compile}'s does, and reaches the fallback compile too. See {!model_default}
      (gh-ocannl-519). Exposed for tests. *)

  val model_default :
    ?name:string ->
    ?report:(model_choice -> unit) ->
    D.ctx ->
    D.program ->
    Ir.Indexing.unit_bindings ->
    D.ctx * D.routine
  (** A drop-in for {!Context.compile} that raises the untuned floor (gh-ocannl-491 task 3): inside
      the compile's own transform seam, the untuned default pipeline and the sketch families
      (whole-routine, and per-fission-segment substitutions where the search's segmentation splits
      the routine, their unsketched segments on the configured presets, gh-ocannl-1512) are scored
      with the cost model's ranking score ({!Ir.Cost_model.ranking_seconds_of}, gh-ocannl-1253: the
      roofline, with operand re-reads requested per block and charged at DRAM bandwidth once the
      working set exceeds the cache capacity, at the cache bandwidth within it —
      {!ranking_capacity}, {!ranking_cache_bandwidth}), and the argmin schedule is applied — zero
      measurement, one backend compile. The family search's bound stays the distinct-cell floor,
      below every ranking score. Sketch leaves whose scores tie exactly are ordered by their
      tile-MMA operand loads under the backend's [mma_operand_loads] capability
      ({!model_family_search}, gh-ocannl-1254). Advisory by construction: a candidate without model
      coverage is never picked over the default, ties go to the default, and missing envelope
      constants, a disabled default annotator ({!Ir.Schedule.automatic_schedule_active}), or any
      classified scoring, application, backend validation, or compilation failure fall back to the
      ordinary default pipeline — the reported {!model_choice} then says ["default"]. On CUDA and
      HIP with the seeding on (as for {!seeded_default}), the model starts from the seeded untuned
      plan instead (gh-ocannl-1253, {!val-seeded_plan} under the configured gate, [auto] included):
      it is the incumbent and the pick when no candidate strictly beats it ([mc_label] ["seeded"],
      even where no segment seeds and the plan is the default pipeline -- a plan the compile then
      does not retry on a backend failure, as for the default). Each family walk -- the whole
      routine's, and each keyed segment's of the per-segment substitution -- is anchored at the
      seeded plan's own sketch on that program (the parameters its record says it applied there,
      never its gate re-run on that program), scored as the walk's leaves are (gh-ocannl-1477): the
      plan runs its zero-fill as a kernel of its own, which the per-kernel score charges separately
      while a leaf hides it under its compute leg, so without the anchor a leaf that only ties the
      seeded geometry beat the plan. A leaf the score separates from it still can; a per-segment
      substitution keeps the seeded sketch on every segment no leaf strictly improves. The
      candidates compete on the program after the plan's split prelude. The seeded ranking admits
      scalar blocktiles and tensorized matmuls allowed by the backend and the numerics policy.
      [model_default_tensorize] controls admission of the tensorized leaves (gh-ocannl-1663), and
      [reproducible] pins it off. Fatal failures propagate without retrying. Once the compile is on
      that pipeline there is nothing left to fall back to, so its failures propagate as they would
      from {!Context.compile}, without a duplicate attempt. Unlike {!tune}, nothing is executed and
      no cache is involved — results depend only on the computation, backend, and envelope
      constants.

      Being a drop-in for {!Context.compile} includes its [name] (gh-ocannl-669): it names the
      routine and every artifact of this compile — the model pick's, the fallback's, and the
      hermetic lowerings of the placement search alike — and, as there, a comp carrying no
      {!Ir.Assignments.Block_comment} requires it. *)

  val seeded_transform :
    ?min_reduction:int ->
    ?seed_gate:seed_gate ->
    ?min_serial:int ->
    ?reduction_sink:bool ->
    ?seed_narrow:bool ->
    ?on_choice:(seeded_choice -> unit) ->
    D.ctx ->
    Ir.Indexing.unit_bindings ->
    (Ir.Low_level.optimized -> Ir.Low_level.optimized list) option
  (** The [lowered_transform] {!seeded_default} compiles through, for a caller that drives
      {!Context.compile_outcome} itself (a benchmark keeping its own failure classification): [None]
      where {!seeded_default} would compile the plain default (another backend, automatic scheduling
      inactive, fission off, a threshold of 0 with the reduction sink off). The transform calls
      [on_choice] with what it seeded and sank, and falls back to the default segments itself when
      the seeded pipeline does not apply; a failure in backend compilation is the caller's, as
      {!seeded_default}'s fallback is not part of it. *)

  val pinned_sketch_transform :
    select:(sketch_params -> bool) ->
    D.ctx ->
    Ir.Indexing.unit_bindings ->
    Ir.Low_level.optimized ->
    Ir.Low_level.optimized list
  (** A [lowered_transform] applying, to a routine with one matmul site, the first whole-routine
      scalar blocktile leaf ({!scalar_blocktile}) of {!matmul_sketch_tree} that [select] accepts, as
      {!model_default} applies a whole-routine pick (gh-ocannl-1479: the launch sweep of [Calibrate]
      pins one geometry across sizes). Raises [Utils.User_error] on a backend without the GPU sketch
      family (checked at partial application), and when no site is detected or no leaf matches. *)

  val seeded_default :
    ?name:string ->
    ?min_reduction:int ->
    ?seed_gate:seed_gate ->
    ?min_serial:int ->
    ?reduction_sink:bool ->
    ?seed_narrow:bool ->
    ?report:(seeded_choice -> unit) ->
    D.ctx ->
    D.program ->
    Ir.Indexing.unit_bindings ->
    D.ctx * D.routine
  (** A drop-in for {!Context.compile} that gives the untuned GPU default operand reuse on its large
      contractions (gh-ocannl-1324), without timing or scoring anything: the default pipeline's own
      fission segmentation, with each segment {!seeded_params} admits scheduled by that sketch
      instead of the default preset. The default segmentation is compared with the finer
      [arity_cuts] one ({!Ir.Schedule.fission_segmented}) block by block ({!refine_segments},
      gh-ocannl-1413): where a run of default segments, between boundaries the two share, holds
      fewer seeding segments than the finer segments covering the same units, the finer ones replace
      it — a weight gradient cut away from the bias gradient over the same rows, a projection's data
      gradients cut away from its weight gradient, attention's score product cut away from the row
      maximum's initialization (a moved boundary). Such a replacement can change the launch count;
      every segment outside those runs is exactly the default's. On CUDA and HIP only, with
      automatic scheduling active and fission on; [seed_gate] (default: {!seeded_default_gate},
      config [gpu_default_sketch_min_reduction], [auto]: the ranked gate, or 32 on a device
      publishing no cache constants) decides which segments seed, and [min_reduction] is
      [~seed_gate:(Min_reduction n)] (passing both is an [Invalid_argument]). Every seeded segment
      is probed alone first (the sketch must apply and pass {!Ir.Low_level.validate_parallel}); a
      segment that fails keeps the preset, and a classified failure of the whole seeded compile
      recompiles the default pipeline ({!compile_advisory}). The scalar blocktile pipeline keeps
      each output's summation order, and its [Privatize] tile is wide exactly where the default's
      serial rendering is (one accumulator-width decision, gh-ocannl-1151), so the seeded sketches
      leave the routine's results bitwise the default's -- including the sites whose accumulator
      precision widens their storage precision under the backend's [accum_prec] (a bf16 weight
      gradient on CUDA, fp8, f16 on CUDA and HIP under the default [fp16_arithmetic]), which are
      seeded in every profile since gh-ocannl-2195 (executed per precision by
      test/operations/seeded_narrow_storage).

      [seed_narrow] (default: config [gpu_default_seed_narrow_storage], false; true in the
      [approximate] profile, pinned false in [reproducible]; gh-ocannl-1405) admits those widening
      sites to the reduction sink too. A sunk one does not keep its result: localized below its
      write loops, the accumulator is held wide across the whole reduction and rounds to storage
      once where the default rounds after every step, so the result changes, towards the exact sum
      -- which is why the admission is a numerics gate. {!model_default}'s numerics-preserving set
      takes the widening sites as the seeding does.

      Before segmenting (on CUDA and HIP), the reductions {!seeded_split_sites} admits at
      [min_serial] (default: config [gpu_default_split_reduce_min_serial], 1024; 0 disables) are
      split whole-routine, as the search's [F_split] seeds split them (gh-ocannl-1325): a bias or
      layer-norm parameter gradient, which the default runs as one thread per output cell walking
      every batch row in sequence, becomes a parallel pass over blocks of rows and a combine. That
      DOES change the summation order of those reductions -- a deterministic balanced tree over the
      blocks, chosen from the routine alone -- as the default plan's cooperative all-reduces
      (gh-ocannl-1124) do.

      On CUDA, HIP and Metal, every eligible [`Normal] segment no sketch takes gets
      {!reduction_sink}'s interchange, then the default preset of the interchanged code
      (gh-ocannl-1348, gh-ocannl-2507), probed alone like a seed, and covered by the same fallback
      to the default pipeline when the compile fails classified: a batch reduction into a bias or
      layer-norm parameter gradient then keeps its accumulator in a register instead of reading and
      writing its device cell every step under the preset's in-loop guard — which HIP's compiler
      does not promote, though NVRTC does. Values stay bitwise the default's. [reduction_sink]
      (default: config [gpu_default_reduction_sink], true) turns it off; it applies with the seeding
      disabled too. Metal uses only the plain-cell, same-precision sink. Reads and writes no
      schedule cache. *)

  val model_pick :
    ?name:string ->
    ?target:model_target ->
    D.ctx ->
    D.program ->
    Ir.Indexing.unit_bindings ->
    model_choice
  (** {!model_default}'s choice for one computation, decided and not compiled (gh-ocannl-1780): the
      same selection -- the placement pre-search where configured, then the in-compile selection run
      on {!Context.lowered_for_decisions}' hermetic lowering under the placements it picked,
      prepared as the compile prepares its own ({!Context.lowered_transform_input}) -- reported as
      {!model_default} reports it before its compile. What it cannot see is the compile-level
      fallback, which only a backend compile triggers: where {!model_default}'s compile of the pick
      fails, it reports ["default"] and this reports the pick. The context is untouched. [target]
      (default: the context's) is the target the selection judges for ({!model_target}): a host
      judging a GPU's pick on cc, which no compile could. Exposed for tests. *)

  val model_explain :
    ?name:string ->
    ?coalesced:bool ->
    ?target:model_target ->
    D.ctx ->
    D.program ->
    Ir.Indexing.unit_bindings ->
    explanation
  (** What {!model_default} sees of the candidates it ranks for one computation, without choosing or
      compiling (gh-ocannl-1254, the interface gh-ocannl-1269 reads): the whole-routine candidates
      and, per segment, the per-segment ones (gh-ocannl-1438), each with whether the numerics
      restriction admits it. The lowering is {!Context.lowered_for_decisions}', prepared as the
      compile prepares its own ({!Context.lowered_transform_input}), so the context is untouched.
      The placement pre-search is not listed. Candidates whose scheduled form fails to apply or
      validate are omitted, as {!model_default} excludes them; a segment whose preset has no score
      is listed with its unscored entries, where {!model_default} skips it. Where {!model_default}
      ranks nothing — no envelope constants, or the default annotator off — [x_routine] is the
      default pipeline alone and [x_segments] is empty.

      [~coalesced:true] (default [false]) appends to [x_routine] the whole-routine leaves of the
      coalesced tuner branch ({!coalesced_seed_params}), so the score's ranking of them can be
      checked against timings (gh-ocannl-1278); they are appended regardless where {!model_default}
      ranks them ({!model_ranks_coalesced}, gh-ocannl-1600), so its pick is a listed row -- on each
      segment's candidates too, labeled as the segment's leaves are. Each is marked admitted exactly
      when its uncoalesced form would be.

      [target] (default: the context's) is the target the candidates are ranked for, the lowering
      included ({!model_target}, gh-ocannl-1780). *)

  val untuned_compile :
    ?name:string -> D.ctx -> D.program -> Ir.Indexing.unit_bindings -> D.ctx * D.routine
  (** The recipes' untuned compile ([Train.to_routine], [Train.run_once] and the benchmark runners'
      untuned arms): {!model_default} under config [model_default_schedule=true], {!seeded_default}
      otherwise. *)

  val set_test_bindings : D.routine -> unit
  (** Binds representative values for timing runs: ranged static indices at [range / 2], and gh-490
      symbolic extents at their upper bound [range] (the schedule-cache identity is
      extent-value-independent, so the single tuned entry is measured at the maximum). Unranged
      bindings are left at their current values. Exposed for tests and custom timing harnesses. *)

  val time_routine :
    ?label:string ->
    ?on_retry:(unit -> unit) ->
    ?on_call:(timing_call -> unit) ->
    ?tag_failures:bool ->
    ?phase:string ->
    ?stop:(unit -> bool) ->
    ?hopeless_against:float ->
    ?hopeless_ratio:float ->
    ?window_bound_ms:float ->
    ?prior_depth:int ->
    ?incumbent_ms:float ->
    timing:timing_mode ->
    repeats:int ->
    D.ctx ->
    D.routine ->
    timing_result
  (** [incumbent_ms] (default: none) is the incumbent's admitted per-launch reading, which with the
      window's own completed waits scales the host-side bound on every wait ({!wait_bound_s},
      gh-ocannl-2134): an expired wait raises {!Ir.Schedule_outcome.Wait_bound_expired}, inside the
      [Sync] tag under [tag_failures]. [on_retry] defaults to a no-op and observes each fresh
      contention retry as it starts; [on_call] (also a no-op by default) receives the call's
      {!timing_call} record as it returns, before the domain's {!with_timing_call_observer}
      observers. Both are per call, which is how a search's accounting stays its own
      (gh-ocannl-1263). The tuner's own instrument, exposed so a harness can rank candidates by
      exactly what a search ranks them by (gh-ocannl-755) rather than by a re-derivation of it.

      A backend may probe and pad the dispatch queue before warmup. Both finish within setup,
      outside ranked samples and the routine's dispatch counts.

      Binds test values ({!set_test_bindings}) and restores the routine's bindings afterwards, runs
      one warmup, then minimizes the per-launch time over at least 16 and [repeats] timed runs,
      topping up until ~25 ms of per-launch samples has accumulated (up to 64 runs unless the
      [repeats] floor is larger) so that a host stall cannot collapse the min-of-N.
      [window_bound_ms] (default: none) ends the window, admitted, as soon as {!window_bounded}
      holds of it at that bound (gh-ocannl-1666: the serial baseline's window). [prior_depth]
      (default: none) is a depth a calibration of a near-identical routine settled at: on CUDA/HIP,
      singles that agree with it settle there without the batch probes (settle {!Prior_depth};
      gh-ocannl-1697), and any others calibrate as without it. Under [~timing:Queued] a "run" is a
      whole batch of dispatches whose depth is calibrated per candidate to ~10 ms of wall, capped at
      2048 on CUDA/HIP and at the historical 200 on cc/Metal, and floored at 1. cc/Metal retain the
      historical synchronized-single estimate. On CUDA/HIP that estimate instead seeds a provisional
      depth; when that is above 1, a provisional queued probe separates fixed synchronization from
      marginal launch cost and selects the depth whose affine wall estimate reaches the target. The
      batch probes take the minimum of twelve runs: unlike ranked timing, they only choose scale and
      are already milliseconds long. Since gh-ocannl-1098 both are wall-budgeted: a probe stops at
      three minima once its own wall passes two target-sized probes', and once the probes' summed
      wall reaches {!queue_calibration_wall_ms} no further probe starts and the calibration ends
      unresolved. Up to four further probes validate the depth; a resolved crossing shallower than
      the batches it was fitted from is sampled and checked like an interpolation. The first
      target-sized batch is confirmed at a 25% deeper depth (clamped to and measured at the cap) and
      retained only when the pair's inferred fixed component is below the target. A confirmation
      over 2x its supported base is retried once before an unresolved pair selects the cap. Such a
      no-verdict fallback is then wall-bounded (gh-ocannl-1096): it never goes deeper than the
      deepest depth any calibration batch was measured at within the ~10 ms target, and is depth 1
      when none was -- the only bound sound for any cost that grows with depth, since the readings
      that left the fits unresolved cannot tell a host stall from a queue threshold. So a slow
      candidate whose fits never resolve is timed at depth 1, not in 2048-launch batches, while a
      fast one whose deeper probes stalled still batches. When the singles owed a batch and
      calibration settles at depth 1, {!rescue_depth} projects the shallowest over-target
      observation down to 80% of the target (gh-ocannl-2061). A rescue within the full target is
      timed. A missed rescue retains the deepest earlier batch measured within the target, when
      available. A candidate left at depth 1 after owing a batch is refused as [unbatched]. An
      unresolved single/probe pair retries at double depth, and the next affine fit uses the two
      batch observations so an inflated single window cannot force the cap. If the bounded loop
      first reaches the target on its last probe, the interpolated target depth is still sampled and
      checked against the measured overshoot. A non-monotone confirmation scales from the deeper
      measured batch, never the earlier suspect crossing. When a clean pair's fixed component
      already fills the target, its marginal slope selects a depth carrying ~10 ms of launch work
      instead of accepting a shallow stalled window or jumping to the cap. After four noisy but
      resolved underestimates, calibration keeps the latest affine projection rather than jumping to
      a 20--30 ms cap batch that would blunt the 2x contention threshold. None of these projections
      settles deeper than {!queue_depth_projection_factor} times the deepest batch the calibration
      probed (gh-ocannl-1100): past it a queue cost can jump where nothing measured. A CUDA/HIP
      routine slower than the target stays at depth 1 and is measured identically in both modes; it
      is confirmed by a depth-2 probe only while its singles read under {!slow_singles_ratio} times
      the target (gh-ocannl-1627). When singles below the target owe batching, a resolved pair
      starting at depth 2 whose marginal launch cost fits the target and whose fixed term is below
      it retains that measured batch even if its fixed term puts the fitted depth-1 wall above the
      target (gh-ocannl-1184). It neither returns to the isolated singles nor refuses an ordinary
      integer-depth boundary; unresolved or over-target marginal fits keep their refusal. Whenever a
      queued call settles at depth 1 its timed window resumes the calibration's synchronized singles
      ({!sample_window}'s [prior]) rather than timing a fresh one (gh-ocannl-1074): at depth 1 they
      are samples of the very quantity the window measures, taken under the same stopping rule, so
      the loop dispatches only what the caller's [repeats] floor asks beyond the calibration's
      sixteen. The calibration always yields a depth; the result of the timed loop reports when most
      of ITS samples were stalled, and the tuner refuses such a candidate measurement rather than
      ranking and caching it (gh-ocannl-888). Since the budget is per-launch rather than batch wall,
      queued timing can spend up to [max 64 repeats] batches on a fast candidate; [max_timing_runs]
      bounds the top-up beyond the caller's requested floor. Metal queued timing retries a
      contention-refused window once at the same depth with fresh samples (gh-ocannl-1060). The
      retry faces the same admission rule; only its outcome reaches the search's refusal accounting.
      Other backends and isolated timing take no retry. Inside a test scope
      ({!with_contended_test_windows}, {!with_uncontended_test_windows}) the returned reading's
      [contended] (and, where that scope says, [unbatched]) flag is the scope's, not the window's;
      [on_call]'s record keeps the physical one.

      [phase] labels the call's {!batch_decision} (gh-ocannl-1199); none by default.

      With [~tag_failures:true] the pre-dispatch validation, the launches and the synchronization
      are wrapped in their {!Ir.Schedule_outcome} phases, which is what lets a caller's
      {!Ir.Schedule_outcome.protect} attribute a failure to the phase it happened in; without it
      they propagate raw. Timing dispatches the routine repeatedly against live buffers, and this
      function restores nothing, so an accumulating routine timed here leaves its state advanced by
      every dispatch; {!tune} restores its lineage's state around each window (gh-ocannl-1621).
      [Queued] raises how many such dispatches happen. For [repeats <= 64], the maxima are 65 under
      [Isolated] and, under [Queued], 352321 on CUDA/HIP, 12865 on cc or 25665 on Metal. The
      CUDA/HIP bound includes warmup, 64 single-launch calibration runs, at most
      {!queue_calibration_max_probes} (nine) {!queue_batch_probe_runs}-sample calibration probes
      (the provisional probe, four validations, a confirmation, its stall retry, a sampled shallower
      crossing, and the rescue) and 64 timed batches at the cap; cc/Metal have no batch probes. In
      general the queued bounds are [65 + 2048 * (108 + max 64 repeats)] on CUDA/HIP and
      [65 + 200 * max 64 repeats] on cc, twice the timed part on Metal for its one retry. Thus a
      routine whose values grow per run reaches larger ones. That is a fact about the scratch
      buffers, not about the measurement: the cap bounds each in-memory queue while the ~25 ms
      budget accumulates per-launch samples, and a candidate's time is not what it accumulated.

      [stop] (default: never) is asked before the warmup and before every batch -- each calibration
      probe's and each timed window's -- and when it answers [true] the call raises
      {!Timing_stopped} at once, with every batch it dispatched synchronized and the bindings
      restored: a caller can abandon a timing within one batch of deciding to (gh-ocannl-1556;
      {!tune}'s budget is the caller).

      [hopeless_against] (default: none) is the reading the caller will rank this one against
      (gh-ocannl-1527): the calibration's synchronized singles, gated at {!queued_batch_ms}, and
      every timed window (a Metal retry's included) end as soon as {!hopeless_window} cuts them, and
      the call raises {!Timing_hopeless} with every batch it dispatched synchronized and the
      bindings restored. Neither [on_call] nor the domain's observers see a cut call.
      [hopeless_ratio] (default {!hopeless_ratio}) is the cut's [ratio] (gh-ocannl-1697). [label]
      (default: the routine's name) names the call to the domain's
      {!install_timing_call_raised_observer} observers: a search passes its candidate's label, and
      ["baseline"] for its baseline (gh-ocannl-2246). Those observers see every tagged call that
      raises after its validation began, a cut or stopped one included. *)

  val read_timing_identity : D.ctx -> Ir.Backend_intf.timing_identity option
  (** Reads {!Driver.timing_identity} once through {!on_timing_identity} (gh-ocannl-2953): the one
      seam-observing entry point shared by {!tune}/{!tune_deferred} and callers such as
      [Train.tune_placements] that thread a single lazy read across several searches. *)

  val tune :
    ?name:string ->
    (* Names the computation, exactly as {!Context.compile}'s [name] names its single routine
       (gh-ocannl-669): every compile of this search -- each candidate, the baseline, the cache
       replay, the winner, the untuned fallbacks, the [autotune_log] control -- is named alike, and
       so is the [routine] column of the calibration rows this search emits. Required, as there, for
       a comp carrying no {!Ir.Assignments.Block_comment}; omitted, the name is derived per compile
       via {!Ir.Assignments.get_name_exn}. *)
    ?search:bool ->
    (* Whether to search at all; default from config [autotune_search] (true). With [false]
       (gh-ocannl-559: the [reproducible] profile) a committed cache entry still replays -- a pinned
       schedule is deterministic -- but nothing is timed, and a cache miss compiles the untuned
       default pipeline and reports {!no_search_report} under the resolved objective. Only a CHOSEN
       cache replays: [cache_dir] passed here, or [autotune_cache_dir] set at some config source.
       The built-in default counts as no cache, so a search-less run cannot silently pin itself to
       whatever an earlier local search left in ./autotune_cache. *)
    ?beam_width:int ->
    (* Default from config [autotune_beam_width] (2). *)
    ?rounds:int ->
    (* Maximum beam-expansion rounds beyond the seeds; default from config [autotune_rounds] (2).
       The search also stops when a round improves the incumbent by less than 1%. A round expands
       the beam's head in full and, on a fissioned routine, every other entry only on the segments
       where it differs from the head (config [autotune_round_expansion], gh-ocannl-1229). *)
    ?repeats:int ->
    (* Timed runs per candidate (after one warmup), min taken; default from config
       [autotune_repeats] (3). In [Queued] timing each such run is a whole batch of dispatches, so
       this is a floor on batches rather than on launches. *)
    ?timing:timing_mode ->
    (* What a candidate's time is a measurement of; default from config [autotune_timing]
       ([queued]). See {!timing_mode}. *)
    ?seed_block_sizes:int list ->
    (* Workgroup sizes swept through {!Ir.Schedule.default_gpu} as seed candidates on GPU backends
       (default [[64; 128; 256; 512]]), both whole-routine and per-fission-segment, in addition to
       the config-default preset and the serial baseline. *)
    ?cache_dir:string ->
    (* Directory of the schedule disk cache; [""] disables caching. Default from config
       [autotune_cache_dir] ([autotune_cache]). *)
    ?keep_fraction:float ->
    (* The model pre-filter of the sketch seeding (gh-ocannl-491): per candidate family (the
       whole-routine sketches; each fission segment's sketches), rank with {!model_score} and keep
       the best [keep_fraction] of the scored candidates before compiling or timing anything.
       Default from config [autotune_keep_fraction] (1 = pre-filter off). Candidates without model
       coverage are always kept — never dropped, only measured — so the pre-filter never overrides
       (or precludes) a measured result; presets, saved schedules and the baseline are never
       pruned. *)
    ?max_split_reduce_sites:int ->
    (* Candidate-volume cap on the split-reduce seed family: the top so-many {!split_reduce_sites}
       (ranked by estimated segment cost) are seeded; evicted sites are recorded in the decline
       census under [Seed_evicted_key "split_reduce"] (gh-ocannl-541). Default from config
       [autotune_split_reduce_max_sites] (8); [0] disables the family. *)
    ?timing_ctx:D.ctx ->
    (* A scratch context lineage against which candidates are compiled and timed, so the timing runs
       never touch [ctx]'s live buffers (parameters, accumulators) and a timing failure that
       condemns its lineage condemns the scratch one, not [ctx]'s. It must contain the nodes the
       computation requires from a prior context, e.g. by repeating parameter initialization on a
       fresh root context, and must live on the same backend and device as the target context
       (raises [Invalid_argument] otherwise — candidates timed elsewhere do not predict this
       device). The winning schedule is compiled from [ctx], exactly like a cache hit, with or
       without it. Without it, the search times on [ctx]'s own buffers; either way the search
       lineage's training state is restored before every timing window and when the call ends
       (gh-ocannl-1621; the Caveats above). Its VALUES are part of what is timed: code that branches
       on data (the ReLU and max-pool backward selects an inlined placement recomputes in its nests)
       runs at a speed set by the activations, so a scratch lineage holding the init draw crowns a
       time the routine does not keep on other weights — 23% on cifar_resnet/cc's default-placements
       arm (gh-ocannl-1557). Give it the weights [ctx] will run with ([Context.set_values]) when
       they are known. *)
    ?timing_identity:Ir.Backend_intf.timing_identity option Lazy.t ->
    (* Optional single-read timing identity owned by an enclosing caller (gh-ocannl-2953), such as
       [Train.tune_placements] sharing one read across its placement store and every arm, flip and
       replay search. Omitted, this search reads its own lazily via {!read_timing_identity}, once
       per search (gh-ocannl-1026). *)
    ?abandon:abandon_rule ->
    (* gh-ocannl-1110: stop the search, raising {!Search_abandoned} after delivering an {!Abandoned}
       report, when {!abandon_verdict} decides at [k = beam_width] admitted timings. Absent (the
       default), a search always runs to completion. [Train.tune_placements] passes it for flips
       only, against the incumbent they refine. A clean abandoned prefix is saved under the
       unchanged schedule key in a separate filename space. With the same search shape, a later call
       re-evaluates this rule on that prefix and may raise without searching, reporting
       {!Abandonment_replay}; without a rule, it always searches or replays a winner. *)
    ?log:bool ->
    (* Whether this call writes the [autotune:] diagnostic lines to stderr and, after a search,
       compiles and times the untuned-default in-process control. Omitted, it inherits the [?log] of
       an enclosing [tune] or [Train.tune_placements] call in the same domain, and only without one
       falls back to config [autotune_log] (false), which is read once per process. Scoped to this
       call and to the calling domain, and restored on return or exception, so a test can turn the
       diagnostics on for one search. It decides the call's [autotune-crown:] line too (see
       {!crown_fields}): [true] prints it with the rest, [false] silences it even under
       [autotune_log=crown]. *)
    ?progress:bool ->
    (* Whether this call writes the [autotune-progress:] lines (see {!progressf}); inherited and
       scoped exactly as [?log] is, falling back to config [autotune_progress] (false). *)
    ?report:(report -> unit) ->
    D.ctx ->
    D.program ->
    Ir.Indexing.unit_bindings ->
    D.ctx * D.routine
  (** Like {!Context.compile}, but returns the empirically fastest of the searched schedule
      candidates. The returned context/routine come from an ordinary sibling compile of [ctx], so
      execution-dependency tracking behaves as if the winning compile were the only one. Raises like
      {!Context.run} would (e.g. uninitialized inputs) — tune in the same state you would run in.

      "Like {!Context.compile}" includes its [name] (gh-ocannl-669) — without which a comp that
      carries no {!Ir.Assignments.Block_comment} but that {!Context.compile} can name (as
      [Parallel]'s collective routines are named) could be compiled but not tuned. The schedule
      cache deliberately does not see it: a cache key is [Ir.Schedule_cache.cache_key] over the
      canonical lowering, the backend, the numerics and codegen tags, and the worker pool — and the
      name reaches only codegen's artifact and kernel naming, never the lowering. Two identical
      computations under different names therefore share one tuned entry, which is what the cache is
      for; naming a routine neither invalidates a crown nor mints a private one.

      Memory (gh-ocannl-550, gh-ocannl-1326): every candidate this searches is {!Context.release}d
      as soon as its timing window is over — the incumbents the beam ranks included, which are kept
      as descriptions (saved schedules), not artifacts — so at most one candidate's {e working}
      pools are live at a time, and a step that uses over half the device can be tuned. The winner
      is then compiled from [ctx] out of its saved schedule, the one compile this costs over keeping
      it, and the returned routine is the only artifact left when [tune] returns. The bound holds
      across contained failures and across dedups — a deduplicated candidate has still paid for a
      compile and a link. A cache replay is not co-resident with a baseline either: since
      gh-ocannl-1666 the base compile only lowers, and the baseline is compiled by the search that
      times it.

      A device that refuses what every schedule of the base lowering must allocate — the floor of
      {!Context.probe_link_floor} (gh-ocannl-1554) — has answered for every candidate, a replay and
      the untuned fallback: the call reports {!Pre_search_failure} at [Backend_link] with
      [baseline_declined] and one device-memory decline as the baseline's account, and raises,
      instead of declining every candidate in turn. The floor is asked before the cache is consulted
      where the baseline is refused before codegen (every GPU backend, gh-ocannl-1340), and in the
      search where the baseline's own link (on a CPU backend, gh-ocannl-1666) is refused for device
      memory: the base link's own delta bounds no candidate from below under the liveness planner
      (config [buffer_aliasing]: one kernel overlaps no buffers a fissioned candidate can, and a CPU
      [Split_reduce] candidate refines its statement-grained spans) or on-chip fusion (a shared
      epilogue placement keeps its target off the device). The floor's refusal is decisive under a
      page-granular allocator that admits by the total of page-rounded requests, not against a
      contiguous-block or fragmentation limit. A device that admits the floor answers nothing about
      any candidate, which is declined on its own at link.

      The bound is on working pools, and that qualifier is load-bearing: {!Context.release} cannot
      free per-device constants, and a hoisted [Stage] candidate mints a fresh packed constant per
      application. A search that seeds those (the CPU [hoist] sketches) therefore still grows one
      constant pool per such candidate — measured on [cc] at 1 -> 109 constant pools over 181
      candidates, against working pools held within 2-6. Bounding it needs an eviction rule inside
      the shared constant cache, which is gh-ocannl-565's subject; pinned as far as it can be by
      [test/operations/autotune_candidate_release].

      Budget (gh-ocannl-1409, config [autotune_budget_seconds], default none): a search whose
      wall-clock time since the call started has reached the budget attempts no further candidate,
      and crowns its incumbent as a completed search does. A compile cannot be cancelled, so the
      budget is kept by checks against one clock (gh-ocannl-1556, gh-ocannl-1604): an attempt (or
      beam round) starts only while the elapsed time is below the budget and the elapsed time plus
      two compiles of the projected cost -- the attempt's own and a reserve for the winner's
      recompile -- is within it; and a non-floor candidate's timing is abandoned before its first
      batch past the budget less that reserve ([time_routine]'s [stop]), the candidate unranked. The
      projection is the costliest compile the call has made, the base compile's included, except
      that once a compile has reused a kernel an earlier one published ({!Ir.Compile_cost.t}'s
      [kernels_reused]), the cold compiles before it, which filled the kernel code cache, stop
      counting (gh-ocannl-1667). A search therefore overruns its budget by at most the excess of the
      compile in flight, or of the winner's recompile, over the projection before it, one timing
      batch, and the exempt floors; the untuned floors (the seeded untuned plan and the
      default-pipeline seed, {!default_seed_label}) are attempted regardless, so the crown is no
      slower than what the caller ships untuned. Where the cut left the untuned default unmeasured
      -- no candidate reproduces it (automatic scheduling with [schedule_fission=false] and no
      seeded plan), or its windows were refused -- the call ships the untuned default compile, and
      stores nothing ({!budget_floor_unmeasured}). Its report says {!Searched_budget_fallback} if it
      admitted a timing, or {!Searched_untimed} if it admitted none. A cut search with a crown and
      clean timings stores the crown marked as cut ({!Ir.Schedule_cache.entry}'s [budget_cut]); a
      later call with a budget replays it, and one without a budget searches in full and overwrites
      it. The budget's value is part of the search trajectory's identity, so a cut search's
      [best_steps] serve early stopping only under the same budget.

      Untuned fallback (gh-ocannl-1441): every path on which {!tune} ships "the untuned default
      compile" -- search disabled with nothing to replay, a refused lineage, a deferred cache replay
      that failed, a search that timed nothing, a budget cut that left the floor unmeasured, a
      winner replay that failed -- compiles the step the recipes ship untuned without
      [model_default_schedule]: {!seeded_default}'s plan wherever its settings admit one (including
      the sink-only plan on Metal), the plain default pipeline elsewhere. After a search the plan is
      the one the search seeded, replayed as its [F_seeded] candidate; without one it is derived
      inside the fallback's own compile, as {!seeded_default} derives it. Under
      [model_default_schedule=true] the fallback is still the seeded plan, not {!model_default}'s
      pick: the floor the search measured. A seeded fallback that fails classified recompiles the
      plain default. *)

  type deferred
  (** The outcome of a {!tune_deferred} search: the compile of what it ships, not yet run. Holds no
      device resources. *)

  val tune_deferred :
    ?name:string ->
    ?search:bool ->
    ?beam_width:int ->
    ?rounds:int ->
    ?repeats:int ->
    ?timing:timing_mode ->
    ?seed_block_sizes:int list ->
    ?cache_dir:string ->
    ?keep_fraction:float ->
    ?max_split_reduce_sites:int ->
    ?timing_ctx:D.ctx ->
    ?timing_identity:Ir.Backend_intf.timing_identity option Lazy.t ->
    ?abandon:abandon_rule ->
    ?call_budget:call_budget ->
    ?log:bool ->
    ?progress:bool ->
    ?report:(report -> unit) ->
    D.ctx ->
    D.program ->
    Ir.Indexing.unit_bindings ->
    deferred
  (** {!tune}, except that the routine it ships is not compiled: {!compile_deferred} compiles it
      (gh-ocannl-1408). The search, its cache store and its report happen here, with {!tune}'s
      arguments, failures and reporting contract; then nothing the call compiled is left resident --
      every candidate, the baseline and a validating cache replay are released -- so a caller
      running several searches before choosing one, as [Train.tune_placements] does with its
      placement arms and flips, holds no searched routine while the next one searches, and compiles
      only the one that ships.

      The difference from {!tune} is the order of the report and the compile: the report is
      delivered before the compile, so a failure of {!compile_deferred} raises without a report of
      its own -- it comes after the search has reported its outcome. Call {!compile_deferred} within
      the same [Code_borne]/[Keyed] settings scope that ran {!tune_deferred}: mutating a tracked
      regime-affecting setting ({!Utils.key_affects_regime} or {!Ir.Numerics.set_policy}, including
      via {!Utils.with_stated_config} scope exit) before the first {!compile_deferred} causes it to
      refuse with {!Utils.Settings_changed}, and that failure is memoized for the deferred handle
      (gh-ocannl-2919). What the compile runs is what {!tune} would have: the winner's saved
      schedule replayed from [ctx] (falling back to the untuned default where {!tune}'s winner
      replay would), the untuned default where the search shipped that, and for a cache hit the
      entry's replay. A cache hit compiles that replay once (gh-ocannl-1440): the replay that tells
      a stale entry from a sound one, and supplies the report's emission census, is released but its
      compiled code is kept, and {!compile_deferred} links it again on [ctx]
      ({!Context.link_outcome}) -- a link, not a compile. A searched winner is still compiled again
      from its saved form, since its candidate was compiled in the search lineage.

      [call_budget] (gh-ocannl-1440) is this search's share of an enclosing call's wall-clock
      budget, [Train.tune_placements]' [tune_call_budget_seconds]: the search is cut at the tighter
      of that share and its own [autotune_budget_seconds], by the same rule as the latter (see
      {!tune}'s Budget), and a search the share cut reports [budget_cut] like one its own budget
      cut. A share of zero or less attempts only the untuned floors when the call searches; a
      schedule-cache hit replays regardless, as under [autotune_budget_seconds] -- its compile is
      the one that ships (linked again), and skipping it would compile the untuned default in its
      place. *)

  val compile_deferred : deferred -> D.ctx * D.routine
  (** Compiles what a {!tune_deferred} call ships, from its [ctx], under the [?log] and [?progress]
      that call ran under, and like {!tune_deferred} itself inside {!exclusive_search} -- the first
      call only, which compiles; a later one returns the memoized outcome unguarded. At most once: a
      second call returns the same context and routine, or raises the same exception. A [deferred]
      dropped without this call costs nothing on the device. *)

  val shipped_substitute : deferred -> bool
  (** Whether {!compile_deferred} shipped the untuned default IN PLACE of the schedule the call's
      report named -- the winner's or the cache entry's replay failed or degenerated, the fallbacks
      {!tune} takes too. The report, delivered before the compile, still describes that schedule, so
      a caller that ranked or recorded by it reads this before relying on the routine: what it got
      was never measured. [false] before the compile, and after one that raised: nothing shipped. *)
end
