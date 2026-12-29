open Base
open Autotune_types

(** Placement flips and comparisons between lowerings for {!Autotune_core}. *)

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
    such as {!Autotune_core.Make.model_default}, gets the prior). Config [tune_flip_ordering]
    selects the default ordering. Exposed for tests. *)

val placement_floor_withheld : Ir.Low_level.flip_candidate list -> bool
(** Whether {!Autotune_core.Make.placement_surface} withholds [ps_floor_ms] over these candidates:
    when one of them is not materialized by default ([fc_default]) and offers no [`Materialize]
    alternative — a node an earlier routine of the lineage left virtual and this routine
    footprint-scoped, which nothing here writes (gh-ocannl-616). The all-materialized specialization
    the floor is read from keeps that node's scratch, so the floor would not lower-bound its inline
    completion. Decided by the default reading (gh-ocannl-1017), not by which alternatives exist: a
    cap-materialized node with no smaller footprint offers the same lone [`Inline] and leaves the
    floor sound. Exposed for tests. *)

val flip_twin_identity :
  static_indices:Ir.Indexing.static_symbol list ->
  lineage:Ir.Tnode.Placements.open_ ->
  inherited:(Ir.Tnode.t -> bool) ->
  enablement:Set.M(Ir.Tnode).t ->
  disablement:Set.M(Ir.Tnode).t ->
  Ir.Low_level.optimized ->
  node_tag:(Ir.Tnode.t -> string option) ->
  chain:(Ir.Tnode.t -> Ir.Tnode.Search_request.t option) ->
  Ir.Low_level.flip_candidate ->
  Ir.Low_level.flip_alternative ->
  string option
(** The rule behind {!type-placement_surface}'s [ps_twin_identity], over an already-lowered routine:
    [placement_surface] applies it to its decision lowering with the context's placements as
    [lineage], [Context.inherits_computation] as [inherited] and the surface's enablement classes.
    Exposed so a test can reach the two refusals no [Assignments] lowering can isolate
    (test/operations/flip_twins.ml): a neighbourhood whose statement-level local is defined in a
    separate top-level statement, or by none -- shapes only hand-built raw code has -- and the
    inherited-computation refusal with everything else held fixed ([inherited] swapped on the same
    lowering). *)

val lineage_accesses : Ir.Low_level.optimized -> Ir.Tnode.t -> string
(** How the lowering's code accesses the node: ["r"], ["w"], ["rw"], or ["-"] for not at all. Stable
    under the bounds drift, and per node, so [Train.placement_problem] tags each node with it inside
    its canonically numbered (process-independent) key. *)

(**/**)

val flip_ordering : unit -> [ `Cost | `Enablement | `Profitable ]
val offers_materialize : Ir.Low_level.flip_candidate -> bool

val lineage_identity :
  static_indices:Ir.Indexing.static_symbol list -> Ir.Low_level.optimized -> string

val partition_search_requests :
  (Ir.Tnode.t * Ir.Tnode.Search_request.t) list ->
  Ir.Tnode.t list * Ir.Tnode.t list * Ir.Tnode.t list

val placements_label : (Ir.Tnode.t * Ir.Tnode.Search_request.t) list -> string -> string
val segments_differing : Autotune_spec.form -> Autotune_spec.form -> int list option
val units_differing : Autotune_spec.form -> Autotune_spec.form -> int option
