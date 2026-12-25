(** [Schedule] seals the driver's [optop] type. Share the preset contracts across that boundary
    without exposing [Schedule_transforms] or the fingerprint helpers. *)

open Base

module type S = sig
  type schedule

  (** How the default GPU schedule's lane geometry treats a preamble reduction — a serial loop
      accumulating into the fused attention backward's [dp] scope local ahead of the lane loop,
      [dp = Σ_e dO·v] (gh-ocannl-1124); only that local qualifies
      ({!Online_softmax.reassociable_local}), since the cooperative form reassociates under the
      fused backward's approximate-tier license. [Preamble_refused]: such a nest keeps its plain
      plan (the gh-ocannl-1003 stage-1 rule). [Preamble_duplicated]: the nest takes lanes and every
      lane recomputes the reduction serially, in its summation order. [Preamble_cooperative]: a
      reduction whose extent is the lane's whole one-loop workgroup and [k] of the device's
      [simdgroup_width], [k] at most {!lane_all_reduce_simdgroups_for}, is retyped
      [Workgroup_reduce], sharing the lane's slot, and renders as an all-reduce leaving the sum in
      every lane (a butterfly within each simdgroup, then, past one, the partials through
      workgroup-shared memory between two barriers, gh-ocannl-1168); a kernel holding any other
      admitted reduction keeps its plain plan, never duplicated lanes (a renderer that still cannot
      shuffle runs the loop in every lane, the retype's serial meaning). Config
      [gpu_lane_preamble_reduction], whose [auto] default resolves per device
      ({!lane_preamble_reduction_for}). *)
  type lane_preamble_reduction = Preamble_refused | Preamble_duplicated | Preamble_cooperative
  [@@deriving sexp_of, equal]

  val lane_preamble_reduction_for : Device_description.hardware_limits -> lane_preamble_reduction
  (** The treatment {!default_gpu} applies at [limits] absent an explicit [?preamble_reduction]: the
      configured mode, or under [auto] the device's economics — [Preamble_cooperative] where
      {!Device_description.hardware_limits}' [lane_scalar_recompute_cheap] holds (measured: Metal,
      CUDA), [Preamble_refused] otherwise (HIP, the C backends, anything unmeasured), since the
      lanes recompute each pair's scalar preamble once per lane (gh-ocannl-1124). *)

  val lane_all_reduce_simdgroups_for : Device_description.hardware_limits -> int
  (** The most simdgroups a [Preamble_cooperative] reduction may span at [limits] absent an explicit
      [?all_reduce_simdgroups]: the configured count, or under [auto] the device's measured
      {!Device_description.hardware_limits}' [lane_all_reduce_simdgroups] (1 wherever unmeasured, so
      a head wider than one simdgroup keeps its plain plan; gh-ocannl-1168). *)

  (** How {!default_gpu} weighs its lane geometry (gh-ocannl-1167). Every lane recomputes its nest's
      per-pair scalar preamble, which the plain plan pays once per thread. [Lanes_cut]: taken
      wherever a kernel admits it, and {!Schedule.fission_keep_mapping} cuts a kernel rather than
      merge a lane nest out of its lanes. [Lanes_admitted]: taken wherever a kernel admits it, but
      merges between nests with a lane path are judged on the plain plans, so such a merge costing a
      nest nothing but its lanes is taken; a neighbour with no lane path is still cut off rather
      than cost a nest its lanes (gh-ocannl-1239, {!Schedule.val-mapping_probe}). [Lanes_off]: never
      taken, so the preamble-reduction treatment has nothing to apply to. Config [gpu_serial_lanes],
      whose [auto] default resolves per device ({!serial_lanes_for}). *)
  type serial_lanes = Lanes_cut | Lanes_admitted | Lanes_off [@@deriving sexp_of, equal]

  val gpu_serial_lanes : unit -> serial_lanes option
  (** Config [gpu_serial_lanes] ([auto], the default, is [None] | [cut] | [admitted] | [off]). *)

  val serial_lanes_for : Device_description.hardware_limits -> serial_lanes
  (** The configured mode, or under [auto] the device's economics: [Lanes_cut] where
      {!Device_description.hardware_limits}' [lane_scalar_recompute_cheap] holds (measured: Metal,
      CUDA), [Lanes_admitted] otherwise (HIP: the forward value pass wins on lanes in its own
      kernel, the fused backward's dV loses when cut from dK for them). *)

  val resolve_search_shaping_value :
    Device_description.hardware_limits -> key:string -> string -> string
  (** What the canonical value of the configuration key [key] ([Utils.canonical_config_value])
      resolves to on the device [limits] describes, for [Utils.config_class_fingerprint ~resolve]
      (gh-ocannl-1272): an [auto] lane mode becomes the mode {!lane_preamble_reduction_for},
      {!lane_all_reduce_simdgroups_for} or {!serial_lanes_for} picks at [limits], and an explicit
      one stays itself; a [gpu_schedule_block_size] becomes its clamp to the device's caps. Any
      other key, and a value its parser rejects, is returned unchanged. *)

  val default_gpu :
    ?block_size:int ->
    ?min_parallel:int ->
    ?workgroup_fill:int ->
    ?preamble_reduction:lane_preamble_reduction ->
    ?all_reduce_simdgroups:int ->
    ?lanes:bool ->
    ?limits:Device_description.hardware_limits ->
    Low_level.optimized ->
    schedule
  (** The default GPU annotator preset (schedule-ir-optops §6): for each top-level loop nest whose
      parallelism is provable from the lowered code alone, annotate every loop of its proved
      parallel chain (gh-ocannl-1133) — the leading loops [Grid] ([Grid] slots [>= 2] fold onto
      [.z]), the innermost the [Workgroup] lane, split [Grid] blocks x [Workgroup] by [block_size]
      when it is longer (default from config [gpu_schedule_block_size] = 256, clamped to [limits]'
      {!field:Device_description.max_threads_per_workgroup} and [.x] workgroup cap when given — the
      configured block size is a target, the device's workgroup capacity a hard cap). While the
      workgroup holds fewer than [workgroup_fill] threads (default from config
      [gpu_schedule_workgroup_fill] = 256), the loops just above the lane join it as further
      [Workgroup] dimensions (at most three, the product within the block size, each extent within
      its dimension's cap). The plan is taken only when every chain-carrying nest of the kernel fits
      one common hardware topology (a nest one [Grid] slot short may split its lane into a one-block
      [Grid] loop), the launch fits the device's per-dimension caps, and no nest does less useful
      parallel work than under the two-loop presets below, with more work somewhere; otherwise the
      presets apply. The presets annotate exactly one [Grid] and one [Workgroup] loop per nest
      (splitting a single parallel loop by [block_size]; a second loop longer than the block size
      keeps its outer part [Serial]). A loop is parallelizable when its index occurs as a plain
      [Iterator] component in every materialized write vector beneath it — the same coverage
      property [Low_level.validate_parallel] enforces, used generatively — and the kernel passes a
      conservative race analysis (all accesses to written nodes agree on parallel-index components,
      no [Zero_out] of materialized nodes, no barriers or opaque statements; reduction loops stay
      serial). Both plans map proved chains: the lane plans propose each nest's whole chain to that
      analysis, the presets a pair — when the leading parallel extent is below [min_parallel], a
      later pair with no fewer grid groups and a larger grid-times-clamped-workgroup product.
      Skipped leading loops remain serial. This choice precedes the race analysis; if it fails, or
      alignment loses groups, active lanes, or the launch threshold, the original outermost pair is
      used instead. Expanded whole-node zeros ({!zero_expansion}) use the same plans. Unless [lanes]
      is false (default: the {!serial_lanes_for} mode at [limits] is not [Lanes_off]), a lane
      geometry takes priority over both (gh-ocannl-1003): when every nest carrying a chain has a
      parallel loop under a serial loop past loop-free lane-uniform scalar work (declarations and
      assignments of scope locals -- the online-softmax hoist's value pass,
      [for (b, s, h) { for t { p := P[s, t]; for e { O[s, e] += p * V[t, e] } } }]; a preamble
      holding an inlined reduction is excluded, since every lane would recompute it; a preamble
      reduction loop into a scope local is admitted per [?preamble_reduction], see
      {!type-lane_preamble_reduction}, spanning at most [?all_reduce_simdgroups] simdgroups when
      cooperative), the chain extends through that preamble uncapped: the loops above the serial
      loop become [Grid] loops (slots [>= 2] fold onto [.z]) and the loop past it a [Workgroup]
      lane, [Grid (b, s, h) -> Serial t -> Workgroup e] — taken when the planner finds such nests
      one common topology, the launch fits the device's caps, and it has more threads than the plain
      plan's geometry. The race analysis is the same: thread identity is the tuple of chain symbols
      wherever they sit, the serial loop runs whole in every thread, and
      [Low_level.validate_parallel] already accepts a hardware loop under a serial one. Cross-nest
      producer/consumer (or WAW/WAR) pairs over a written node are allowed only when {e aligned}:
      the linked nests' chains are trimmed to a common equal-extent prefix — identical annotation
      geometry, so each hardware thread covers the same index slice in every linked nest — and per
      axis position the paired accesses either both use plain [Iterator]s of same-chain-position
      parallel symbols or neither mentions one; otherwise the analysis bails. For non-materialized
      (per-thread copy) scratch the edge additionally requires value thread-invariance at the chosen
      trim: a chain symbol feeding a scratch write's value without pinning the written cell would
      leave each consumer thread's copy holding its own chunk's last value where the serial
      reference holds the last chunk's, so the trim search serializes that loop (gh-494; direct
      syntactic dependence only). Returns the empty schedule when any check fails or when the
      largest parallelizable nest has fewer than [min_parallel] iterations (default from config
      [gpu_schedule_min_parallel] = 64: a kernel launches either way, so any real parallelism beats
      the serial 1x1 fallback — a single GPU thread is 1-2 orders of magnitude slower than a CPU
      core; the remaining small threshold keeps sub-simdgroup-scale programs fully serial so their
      segments coalesce and placements stay unchanged). *)

  val default_cpu : ?min_work:int -> Low_level.optimized -> schedule
  (** The default CPU annotator preset (gh-ocannl-1458): per top-level nest, at most one loop is
      retyped to [Grid] -- pool-backed Grid rendering in the C backend
      (docs/design/gh-ocannl-164.md) partitions it into contiguous chunks on a process-global native
      thread pool, and a [Workgroup] split would only add loop structure that runs serially inside a
      chunk. The candidate is the nest's first path loop whose index is a plain [Iterator] in every
      materialized write -- in every scratch write for a nest writing only scratch ([Local], one
      function-scope array on the C backends; gh-ocannl-1343) -- with at least two iterations and
      the per-nest hazard analysis passing over that ONE symbol: the loop actually made parallel is
      the one proven independent.

      No cross-nest alignment, unlike {!default_gpu}. The C renderer runs each pool-parallel [Grid]
      loop as one synchronous dispatch ([dispatch_apply] / [#pragma omp parallel for]) that joins
      before the next statement, and everything outside those loops once, on the calling thread, in
      program order. So two accesses in different top-level statements are ordered by a join for
      every placement -- materialized buffers and shared function-scope locals alike; a [Local] is
      privatized per chunk only when all its accesses in the kernel sit inside that loop's body, so
      no privatized value crosses statements; within one dispatch the hazard proof,
      [C_syntax.parallel_grid_safe] (locals) and the renderer's store-separation check decide; a
      [Grid] loop under serial loops forks and joins per instance. {!Low_level.validate_parallel}'s
      [~fork_join] mode is the validator's side of the same model: writes outside every [Grid] loop
      are not subject to coverage, so a serial nest may sit beside a parallel one. A statement the
      access scan cannot model, or a nest with no candidate or a failed proof, stays serial without
      affecting its siblings.

      Profitability is per dispatch: a candidate is retyped only when one run of it does at least
      [min_work] scalar updates ({!Cost_model.fork_join_updates}, the renderer's launch-floor units;
      enclosing serial iterations and sibling nests do not count). Default from config
      [cpu_schedule_min_work] = 16384; a non-positive value disables the gate (the tuner's ungated
      presets pass [~min_work:0]). *)

  val channel_vectors : base:schedule -> Low_level.optimized -> schedule
  (** Per-channel vector accumulators for direct conv nests (gh-ocannl-1630): per top-level
      statement that is a perfect [Serial] accumulation nest of write loops then reduction loops,
      whose destination's minor axis is the innermost write loop [oc], with one operand reading [oc]
      (and otherwise only reduction loops, not written in the routine) and some operand reading a
      sliding window, at single or double storage throughout: [Swap]s sinking [oc] below every
      reduction loop (each cell keeps its terms in order), a packing [Stage] of the [oc] operand
      channel-minor at the routine root (skipped when it is channel-minor already), a [Privatize] of
      the destination over the outermost reduction loop at its storage precision, and [oc] retyped
      [Vectorized]. Bitwise identical to the scalar-chain rendering. A site whose ops do not apply
      after [base] is left out, and so is everything when the sites do not apply together. *)

  val cpu_preset : ?min_work:int -> Low_level.optimized -> schedule
  (** The default CPU preset: {!default_cpu}, followed, under config [cpu_schedule_channel_vectors]
      (default true), by {!channel_vectors} over it. What {!Schedule.maybe_default_schedules}
      applies on CPU backends, and the tuner's segment presets. *)

  val zero_expansion :
    ?block_size:int ->
    ?min_parallel:int ->
    ?workgroup_fill:int ->
    limits:Device_description.hardware_limits ->
    Tnode.t list ->
    schedule
  (** The expand-and-annotate schedule {!Schedule.maybe_default_schedules} applies to a fission
      segment of materialized whole-node [Zero_out]s on GPU backends: {!Schedule.expand_zero} plus
      the same geometry policy as {!default_gpu} — the lane plans over each node's non-singleton
      axes (its whole loop set is a proved chain: each cell is written once), under one common
      topology across the segment's nodes, else the two-loop presets. Below [min_parallel] (largest
      node) the zeros stay whole-node (a serial kernel renders them as [memset]). Exposed for
      callers (e.g. the autotuner) that replicate the default fission pipeline with custom
      per-segment schedules. *)
end
