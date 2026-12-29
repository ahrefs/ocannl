open Base
open Autotune_types
open Autotune_timing

(** Dispatchability, privatization and split-reduce proposals for {!Autotune_core}. *)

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
    against the segment (proposals violating the op's preconditions are dropped), so the schedule
    returned always applies cleanly where the input schedule does. Returned beside the proposals it
    dropped, in detection order. Where a search's privatized presets drop proposals, they reach its
    report as [privatize_drops] (gh-ocannl-1438); this is where a census of [Privatize]'s refusals
    on segments no search compiles reads them (gh-ocannl-1395: [test/operations/privatize_census]).
    Empty when the input schedule itself does not apply. Exposed for tests. *)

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
    candidate-volume cap now lives in {!Autotune_core.Make.tune} ([max_split_reduce_sites] / config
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
    schedule the search's [F_split] candidates and the untuned split
    ({!Autotune_core.seeded_split_sites}) both apply. Exposed for tests. *)

val on_privatize_proposal :
  (target:Ir.Tnode.t -> over:Ir.Indexing.symbol -> (unit, Ir.Schedule_outcome.cause) Result.t)
  Seam.t
(** Fault-injection seam (gh-ocannl-1438, gh-ocannl-1463): called with each proposal just before
    {!privatize_extension} validates it; returning [Error cause] drops the proposal as the op's own
    refusal would, while an untyped exception escapes as a bug. No workload of the tuning corpus
    reaches a real refusal on cc, so this is how a test puts a dropped proposal through a real
    search. The default returns [Ok ()] and no configuration selects it. *)

(**/**)

val dispatchable : is_gpu:bool -> _ Ir.Low_level.optimized_over list -> bool
val optop_can_bind_hardware : Ir.Schedule_cache.saved_optop -> bool
val optop_family : Ir.Schedule_cache.saved_optop -> string

val apply_if_legal :
  static_indices:Ir.Indexing.static_symbol list ->
  (unit -> Ir.Schedule.schedule) ->
  Ir.Low_level.optimized ->
  Ir.Low_level.optimized option
