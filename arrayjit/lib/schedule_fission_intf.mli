(** The facade seals [schedule]. Share the fission contracts without exposing the transform driver
    or the default pipeline's internal entry point. *)

open Base

module type S = sig
  type schedule
  type refusal

  val committed_scratch : Tnode.Placements.open_ -> Tnode.t -> bool
  (** Whether an earlier routine of the lineage committed the node [Local]: no fission can promote
      it, so its accesses stay in one kernel, where a [Local] this compile may still revise can
      cross. *)

  val code_footprint : Low_level.t -> Set.M(Tnode).t * bool
  (** All tensor nodes the code references (scope ids' backing nodes included) — the set a fission
      segment's traced store is filtered to — and whether it reads the merge buffer. *)

  val statement_mappings : Low_level.t -> schedule -> (int * int) list
  (** The hardware mapping [schedule] gives each top-level statement of the code, as
      [(groups, active threads)] of the statement's OWN loops, read off the ops: what schedule-aware
      fission ({!fission_keep_mapping}) compares between a merged kernel and a statement alone. A
      [Workgroup_reduce] retype shares the slot of the statement's widest [Workgroup] loop (the lane
      geometry's cooperative preamble reduction, gh-ocannl-1124), adding threads only past its
      width. *)

  type mapping_probe = {
    mp_kernel : Low_level.optimized -> schedule;
    mp_lane_trade : (Low_level.optimized -> schedule) option Lazy.t;
  }
  (** The probes of schedule-aware fission's merge rule (gh-ocannl-1126): [mp_kernel], the schedule
      a merged kernel will receive, against which a merge is refused when it gives some statement
      fewer groups or active threads of its own loops than it gets alone; and, where lanes are only
      [Lanes_admitted] (gh-ocannl-1167), [mp_lane_trade], the same schedule without the lane
      geometry, on which a merge is judged instead -- unless the merged kernel would hold a loop
      nest with no lane path beside one with a lane path, which must pass on both (gh-ocannl-1239:
      such a kernel declines the lanes for a neighbour that could never take them). *)

  val mapping_probe :
    ?lane_trade:(Low_level.optimized -> schedule) ->
    (Low_level.optimized -> schedule) ->
    mapping_probe
  (** [mapping_probe ?lane_trade kernel]: the probes, no lane trade unless given. *)

  val fission_keep_mapping :
    is_gpu:bool -> limits:Device_description.hardware_limits -> mapping_probe option
  (** The [keep_mapping] probes {!Schedule.maybe_default_schedules} passes to {!fission_scheduled}:
      {!Schedule.default_gpu} at [limits] on a GPU backend while config [gpu_fission_keep_mapping]
      is on (the default), [None] otherwise -- with its lane geometry unless
      {!Schedule.serial_lanes_for} is [Lanes_off], and under [Lanes_admitted] with the lane-free
      {!Schedule.default_gpu} as the lane trade, so a merge costing a nest only its lanes is taken
      where every nest of the kernel has a lane path. A caller replicating the default segmentation
      (the autotuner's fissioned candidates) passes the same, so its segments are the untuned
      pipeline's. *)

  type segment_class = [ `Normal | `Zeros | `Solo ]
  (** A fissioned segment's kind ({!fission_scheduled} states what each one is scheduled with). *)

  val fission_scheduled :
    ?promote_locals:bool ->
    ?arity_cuts:bool ->
    ?fold_zeros:bool ->
    ?keep_mapping:mapping_probe ->
    preset:(Low_level.optimized -> schedule) ->
    zero_sched:(Tnode.t list -> schedule) ->
    static_indices:Indexing.static_symbol list ->
    Low_level.optimized ->
    (segment_class * Low_level.optimized * schedule * Low_level.optimized) list
  (** The kernel-fission pipeline underlying {!Schedule.maybe_default_schedules}, with
      caller-supplied per-segment schedules and a per-segment result: the routine's top-level
      statements are partitioned at cross-workgroup dependency edges exactly as described there
      (edges the aligned cross-nest rule of {!Schedule.default_gpu} proves race-free without losing
      any nest's standalone parallelism do not cut), [preset] is called on each [`Normal] segment's
      (pre-schedule) [optimized] slice and [zero_sched] on each [`Zeros] segment's nodes, and each
      result tuple carries the segment kind, the pre-schedule segment, the schedule chosen for it,
      and the scheduled segment ({!Schedule.apply} of the schedule). [`Solo] segments (opaque to the
      analysis, or coalesced runs of unannotated segments) get the empty schedule.

      [fold_zeros] (default [false], gh-ocannl-1175): a [`Zeros] segment holding a single zero that
      initializes the reduction opening the next segment folds into that segment, expanded by
      [zero_sched]'s [Expand_zero], when the merge rules below re-admit the whole segment with the
      per-cell zero at its head; no other boundary moves, so the fold never merges two reductions
      the zero kept apart. Only the autotuner's and model selector's per-segment sketch candidates
      pass it, so the fold ships only where a timed (or modeled) sketch pipeline carries it: the
      untuned default keeps the separate zero kernel, because an untiled accumulation with its zero
      folded measured 7% slower on HIP (unified memory) although its emitted source only drops the
      opening read. A replayed segmentation refolds where its record says.

      When fission does not apply (single segment, unfissionable crossings, or everything coalesces
      back) the result is a single [`Normal] tuple over the whole routine with [preset]'s schedule.
      Callers compile each scheduled segment as its own kernel in order (the plural transform seam
      of backend [compile]); see {!Schedule.maybe_default_schedules} for the synchronization
      contract.

      [arity_cuts] (default [false], gh-ocannl-574): segment for the {e full-arity} sketch pipelines
      instead of the default presets. The no-parallelism-loss guard normally compares chains under
      the presets' Grid+Workgroup cap, so a merge that trims a rank-3+ site's minor axis reads as
      lossless — correct for the default annotators, which never bind more than that prefix, but the
      GPU matmul sketches annotate the site's whole chain and cover every materialized-writing nest
      of the kernel with the same geometry ([companion_geometry], gh-ocannl-521/569). Under
      [arity_cuts] chains are analyzed uncapped and a merge additionally requires every
      materialized-writing nest to keep an identical extent list, so a companion that cannot follow
      the site's arity — a reduction {e over} the site's minor axis and the reduction target's
      initialization nest, the lm_head's max-logits row — is cut into its own downstream kernel
      (stream order supplies the synchronization) and the site's kernel seeds at full arity. The
      finer segmentation costs launches the default pipeline does not want to pay unconditionally,
      so this is a candidate-generation mode (the autotuner times it), never the default.

      [keep_mapping] (gh-ocannl-1126): the default GPU schedule, as {!fission_keep_mapping} probes
      it -- the schedule each candidate kernel would actually receive, except that where lanes are
      [Lanes_admitted] a merge between nests with a lane path is judged without the lane geometry,
      so no boundary is kept for lanes between them ({!val-mapping_probe}, gh-ocannl-1239). A merge
      the rules above admit -- an aligned dependent merge, and a conflict-free one, which they admit
      unconditionally -- is still refused when some statement of the merged kernel gets fewer [Grid]
      groups or fewer active threads of its OWN loops under [keep_mapping] than it gets in a kernel
      of its own: the kernel boundary is kept rather than a nest's mapping lost. Only the refused
      merges add cuts, so a merge that keeps every mapping (an elementwise tail over the same chain)
      still saves its launch. The same rule holds a [`Zeros] segment together (gh-ocannl-1169): a
      zero joins one only when no node of the merged segment gets fewer groups or active threads
      under [zero_sched] than alone -- a union of zeros with no common lane-plan topology sends
      every node to the two-loop presets. Each maximal run of whole-node zeros is stably sorted by
      the zeroed node's rank and dimensions in every mode (the zeros commute), so the cuts fall at
      shape changes rather than at every alternation of a backward pass's gradient zeros. Ignored
      under [arity_cuts]. [None] (the default): the legality rules alone decide.

      [promote_locals] (default [false]): promote statement-crossing [Local] scratch to [On_device]
      before segmentation. A nest whose only writes land in [Local] scratch gets no parallel chain
      (the annotator's coverage property quantifies over materialized writes), and Local
      producer/consumer edges do not cut — so such producers either drag their segment down to a
      serial 1x1 launch or are redundantly re-executed by every hardware thread; small reduction
      intermediates (layer-norm statistics, softmax max/denominator) land exactly here via the
      [Local] stack threshold. Promotion lets the ordinary materialized machinery apply; promotions
      fission does not end up needing (single-kernel fallbacks, or all accesses within one segment
      after coalescing) are restored. {!Schedule.maybe_default_schedules} passes [true] on GPU
      backends, where a serial nest costs orders of magnitude more than on CPU. *)

  type segment_kind = [ segment_class | `Unfolded ] [@@deriving sexp, equal]
  (** A recorded segment's kind: a derived segment's ([`Normal], [`Zeros], [`Solo]), or [`Unfolded]
      (gh-ocannl-1480) -- the unfissioned routine's one segment whose head is a whole-node zero left
      whole although its fold is provable. A [`Normal] segment opening with such a zero is a folded
      one and replays with the zero expanded; an [`Unfolded] one replays as a [`Normal] segment with
      the zero as it stands, so a replay rebuilds exactly the code its recording compile ran. *)

  type segmentation = (segment_kind * int) list [@@deriving sexp, equal]
  (** A fission segmentation as data (gh-ocannl-1164): the kind and the length, in units, of each
      segment in order — a unit being one top-level statement with the comments before it, with each
      maximal run of whole-node zeros stably sorted by the zeroed node's shape, so the units are a
      function of the code alone. One segment over every unit is the unfissioned routine. The
      schedule cache persists it with a fissioned winner, so a replay cuts where the winner was cut
      instead of re-deriving the cuts under the current policy. *)

  type fission_segment = segment_class * Low_level.optimized * schedule * Low_level.optimized
  (** One scheduled segment tuple: [(kind, pre_schedule, schedule, post_schedule)]. *)

  val segment_class : segment_kind -> segment_class
  (** The kind a recorded segment is replayed as: [`Unfolded] is a [`Normal] segment. *)

  val fission_segmented :
    ?scatter_packets:bool ->
    ?promote_locals:bool ->
    ?arity_cuts:bool ->
    ?fold_zeros:bool ->
    ?keep_mapping:mapping_probe ->
    preset:(Low_level.optimized -> (schedule, refusal) Result.t) ->
    zero_sched:(Tnode.t list -> schedule) ->
    static_indices:Indexing.static_symbol list ->
    Low_level.optimized ->
    (segmentation * fission_segment list, refusal) Result.t
  (** {!fission_scheduled}, also returning the segmentation of its result (one element per tuple)
      and propagating callback or transform declines as [Error refusal] rather than raising.
      [scatter_packets] prepares row-owned scatter statements before deriving the segmentation.
      Whenever [preset], zero expansion, or {!Schedule.apply_classified} returns [Error], or any
      exception (including asynchronous interrupts) escapes, every promotion registered so far is
      restored before returning or re-raising. *)

  val fission_replay :
    ?scatter_packets:bool ->
    ?promote_locals:bool ->
    plan:segmentation ->
    schedule:(int -> Low_level.optimized -> (schedule option, refusal) Result.t) ->
    preset:(Low_level.optimized -> (schedule, refusal) Result.t) ->
    zero_sched:(Tnode.t list -> schedule) ->
    static_indices:Indexing.static_symbol list ->
    Low_level.optimized ->
    (segmentation * fission_segment list, refusal) Result.t
  (** Apply a recorded {!segmentation} [plan] instead of deriving one. [scatter_packets] prepares
      the same row-owned scatter statements before replaying the segmentation. A recorded
      segmentation is neither re-grouped nor coalesced; the promotions and scope-local replicas are
      recomputed for its boundaries exactly as for derived ones, and the [i]th segment's
      (pre-schedule) slice gets [schedule i] whatever its kind — by position, because segments of
      one structure can differ in placements, hence in kind and schedule. Where [schedule i] returns
      [Ok None] the segment gets its kind's schedule as in a derived segmentation ([preset],
      [zero_sched], or none for a [`Solo]): a per-segment substitution over a recorded segmentation
      (the autotuner's sketch candidates, gh-ocannl-1243) names only the segments it schedules. A
      segmentation that does not fit the routine — its lengths do not sum to the routine's units, a
      segment is empty, or a boundary separates a scope-local definition from a use it cannot be
      replicated for — returns [Error] with an [Illegal_schedule] cause (check name
      ["Schedule.fission_segmented"]), a candidate's ordinary decline; it is never repaired into
      another segmentation. Whenever [schedule], [preset], zero expansion, or
      {!Schedule.apply_classified} returns [Error], or any exception (including asynchronous
      interrupts) escapes, every promotion registered so far is restored before returning or
      re-raising. *)

  type fission = private {
    plan : segmentation;
    tuples : fission_segment list;
    scheduled : Low_level.Scheduled.open_;
  }
  (** Compile [scheduled]. The [tuples] pair its kernel views with their kind, input and schedule.
  *)

  val fission_result :
    ?scatter_packets:bool ->
    ?promote_locals:bool ->
    ?arity_cuts:bool ->
    ?fold_zeros:bool ->
    ?keep_mapping:mapping_probe ->
    preset:(Low_level.optimized -> (schedule, refusal) Result.t) ->
    zero_sched:(Tnode.t list -> schedule) ->
    static_indices:Indexing.static_symbol list ->
    Low_level.optimized ->
    (fission, refusal) Result.t
  (** Like {!fission_segmented}, retaining the scheduled routine for compilation. *)

  val replay_result :
    ?scatter_packets:bool ->
    ?promote_locals:bool ->
    plan:segmentation ->
    schedule:(int -> Low_level.optimized -> (schedule option, refusal) Result.t) ->
    preset:(Low_level.optimized -> (schedule, refusal) Result.t) ->
    zero_sched:(Tnode.t list -> schedule) ->
    static_indices:Indexing.static_symbol list ->
    Low_level.optimized ->
    (fission, refusal) Result.t
  (** Like {!fission_replay}, retaining the replayed routine for compilation. *)

  val fission :
    ?promote_locals:bool ->
    ?arity_cuts:bool ->
    ?fold_zeros:bool ->
    ?keep_mapping:mapping_probe ->
    preset:(Low_level.optimized -> schedule) ->
    zero_sched:(Tnode.t list -> schedule) ->
    static_indices:Indexing.static_symbol list ->
    Low_level.optimized ->
    fission
  (** Like {!fission_scheduled}, retaining the plan and scheduled routine for compilation. *)
end
