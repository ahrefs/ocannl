open Base
open Sketch_families
open Autotune_types

(** Model selection and the seeded untuned default for {!Autotune_core}. *)

val model_default_enabled : bool Lazy.t
(** Config [model_default_schedule]: recipe-level untuned compiles ([Train.to_routine],
    [Train.run_once], the benchmark runners) route through {!Autotune_core.Make.model_default}
    instead of [Context.compile]. *)

val model_operand_loads :
  capabilities:Ir.Backend_intf.codegen_capabilities ->
  Ir.Low_level.optimized ->
  Ir.Cost_model.load_count
(** {!Ir.Cost_model.operand_load_count} under [capabilities]' [mma_operand_loads] rule and
    [mma_operand_fragments] structure, for the statements its [mma_accepts] hook probe accepts: the
    count {!model_family_search} breaks exact ties with and {!Autotune_core.Make.model_explain}
    reports (gh-ocannl-1254): [Undescribed] where the backend describes no arm for some statement
    (every backend but CUDA). The walk keys only [Loads]. Exposed for tests. *)

val scalar_blocktile : sketch_params -> bool
(** The unfused GPU scalar blocktile with no twin flavor. The seeded untuned default draws from this
    set (gh-ocannl-1324), and {!Autotune_core.Make.model_default} admits it under the seeded ranking
    policy (gh-ocannl-1253). Exposed for tests. *)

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
(** {!Autotune_core.Make.model_default}'s branch-and-bound walk over the factored family of one
    lowering ({!sketch_family_tree}: the matmul family, or since gh-ocannl-697 the conv family):
    [(best, stats, bound)], where [best] is the first leaf whose [score] (of its scheduled form) is
    strictly below [incumbent], the threshold tightening as leaves improve on it, and [bound] the
    family's schedule-invariant roofline floor under the envelope. Exact ties between leaves go to
    fewer tile-MMA operand load instructions ({!model_operand_loads} under [capabilities] —
    {!Autotune_core.Make.model_default} passes the backend's; gh-ocannl-1254) between leaves that
    both have tile-MMA sites, then to the first; a tie never displaces [incumbent]. Sketches are
    scheduled at [capabilities]' [accum_prec]. [on_rejected] is called for each leaf whose schedule
    fails to apply; a leaf [admit] refuses is left unscored, [on_excluded] called, before it is
    scheduled ({!Autotune_core.Make.model_default}'s seeded admission policy). [None] for a lowering
    neither family claims. A conv path carries no certain-traffic increment, so its bound is the
    schedule-invariant floor, sound for every completion. With [coalesced] (default [false];
    {!Autotune_core.Make.model_default} passes {!model_ranks_coalesced}), the coalesced layouts'
    leaves ({!coalesced_seed_params}) are scored after the walk, leaf by leaf under the same [admit]
    and accounting and with no bound, and one displaces the walk's pick (or [incumbent]) only by
    strict improvement (gh-ocannl-1600). Exposed so a test can drive the walk with stand-in limits
    and load rules on any backend. *)

val seeded_default_backend : Ir.Backend_intf.backend_facts -> bool
(** Whether {!Autotune_core.Make.seeded_default} seeds on a backend with these facts: its
    [seeds_untuned_default] (CUDA and HIP). Exposed for tests. *)

val seeded_split_backend : Ir.Backend_intf.backend_facts -> bool
(** Whether {!Autotune_core.Make.seeded_default} splits long reductions on this backend: its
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
(** The [Search_shaping] part of {!Autotune_core.Make.tune}'s search-trajectory identity on a
    backend with [facts] at [limits]: [Utils.config_class_fingerprint] of the class, over the keys
    {!search_shaping_key_read} says the backend reads, with defaults resolved per device
    ({!Ir.Schedule.resolve_search_shaping_value}). Exposed for tests. *)

val seeded_split_sites :
  facts:Ir.Backend_intf.backend_facts ->
  min_serial:int ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (sr_site * int) list
(** The reductions {!Autotune_core.Make.seeded_default} splits (gh-ocannl-1325), each with its block
    count: the {!Autotune_core.split_reduce_sites} (the split's own legality and enabling
    interchange, as the search proposes them) whose serial chain per output cell --
    [sr_cost / sr_out] -- is at least [min_serial] ([0]: none), scatter sites excepted; each at the
    block count of the search's menu ([32; 128; 512], at most half the split loop's extent and at
    most the square root of the chain, gh-ocannl-1414) giving the most first-pass threads up to
    32768, else the smallest such; a chain too short for every count is not split. The choice reads
    no device property, so the split, and the summation order it fixes, depend on the routine alone.
    Empty where {!seeded_split_backend} is false for [facts]. The split was CUDA's alone until its
    first pass ran the block loop outside the cell loops ([sr_block_hoist], gh-ocannl-1412): before
    that, HIP's gpt2_mini_train b256 step measured 1.42x SLOWER split (885 to 1256 ms, gfx1151
    unified memory) where CUDA gained 1.39x. Exposed for tests. *)

val seed_gate_setting : unit -> [ `Auto of [ `Delivery | `Legacy ] | `Threshold of int ]
(** The configured [gpu_default_sketch_min_reduction], unresolved: [`Auto] (either pricing) or a
    threshold, as {!seeded_default_gate} reads it before resolving [auto] (gh-ocannl-2306). Raises
    [Utils.Invalid_config_value] naming the key on anything else. Exposed for tests. *)

val seeded_resplit :
  ?memo:seeded_memo ->
  seeded_plan ->
  (sr_site * int) list ->
  Ir.Low_level.optimized ->
  seeded_plan option
(** [seeded_resplit plan split opt] (gh-ocannl-1697): [plan] re-derived with [split] for its split
    prelude -- the prelude applied to [opt], the lowering [plan] was derived on, then the plan's
    decision rule over the split routine, exactly as {!val-seeded_plan} derived [plan] (the rule is
    [plan]'s [sp_start], so the gate's device readings reach {!Autotune_core.Make.tune} only through
    the plan). A seeded split single is this with one site's choice changed: every segment the
    change leaves alone is decided as [plan] decided it, by the same rule on the same code, which
    [memo] (default: a fresh one) shares instead of probing again; it prints no seeding census.
    [None] for a plan without a rule (one the untuned compile builds for itself) or where the
    prelude does not apply. With [plan]'s own split it is [plan] again. Exposed for tests. *)

val refine_segments :
  coarse:(int * 'k * int * 'p) list ->
  fine:(int * 'k * int * 'p) list option Lazy.t ->
  seed:('k -> 'p -> 's option) ->
  (int * 'k * int * 's option * 'p) list * int
(** The site refinement of {!Autotune_core.Make.seeded_default} (gh-ocannl-1413): two segmentations
    of one routine, given as [(first unit, kind, units, pre-schedule slice)] per segment, are
    compared block by block, a block being a maximal run of units whose ends are segment boundaries
    in both. A block takes its [fine] segments when more of them [seed] than of its [coarse] ones,
    and keeps its coarse segments otherwise. Returns the result with each segment's seed, and the
    number of coarse segments replaced. Exposed for tests. *)

(**/**)

(* [model_default]'s selection, as its compile and {!model_pick} consume it: the transform the
   compile hands its lowering to (it runs the selection and records it in [sel_choice]), whether the
   applied segments came from a pick ([sel_applied_pick], the compile-level fallback's condition),
   the fallback's report, the placement pre-search's pick, and the rank it gave the leaf it won with
   -- the pick's, or the default placements' where those won. *)
type model_selection = {
  sel_transforms : Ir.Backend_intf.lowered_transform;
  sel_choice : model_choice ref;
  sel_applied_pick : bool ref;
  sel_on_fallback : exn -> unit;
  sel_placement_pick : (Ir.Tnode.t * Ir.Tnode.Search_request.t) list option;
  sel_placement_rank_ms : float option;
}

val no_selection : model_choice
val geometry_lattice_enabled : bool Lazy.t

val apply_seeded_candidate :
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  static_indices:Ir.Indexing.static_symbol list ->
  sketch_params ->
  Ir.Low_level.optimized ->
  (Ir.Low_level.optimized, Ir.Schedule.refusal) Result.t

val seeded_choice_changed : seeded_choice -> bool
val gpu_split_blocks : int list
val no_seeded_choice : seeded_choice

val seeded_settings :
  ?min_reduction:int ->
  ?seed_gate:seed_gate ->
  ?min_serial:int ->
  ?reduction_sink:bool ->
  facts:Ir.Backend_intf.backend_facts ->
  configured_gate:(unit -> seed_gate) ->
  unit ->
  (seed_gate * int * bool) option

(**/**)

module Seeded_untimed : sig
  val model_ranks_coalesced : limits:Ir.Backend_intf.hardware_limits -> bool
  (** gh-ocannl-1600: whether {!Autotune_core.Make.model_default} ranks the coalesced layouts --
      where the terms that tell them from their uncoalesced twins are priced:
      [ranking_transaction_rate] resolves, the backend states its [simdgroup_width], and a geometry
      term is priced: the occupancy factor ([ranking_workgroup_capacity], the device residency and
      {!Autotune_core.ranking_fill_model} all resolve) or, since gh-ocannl-1821, the staged-copy
      term ([ranking_staged_copy_rate] and {!Autotune_core.ranking_fill_model} resolve). Its
      numerics-preserving set then also admits a coalesced scalar blocktile. Exposed for tests. *)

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
  (** The parameters {!Autotune_core.Make.seeded_default} seeds into one fission segment
      (gh-ocannl-1324): [None] unless the segment is a matmul site ({!detect_matmul_canonical}, so
      backprop's contractions count) with a reduction extent (its innermost contraction loop's
      extent times every enclosing contraction loop's — for a backprop weight gradient, the
      batch-and-sequence product) of at least [min_reduction]. For scalar tiles the output's storage
      precision does not enter (gh-ocannl-2195): a site whose accumulator precision widens its
      storage is seeded too, since [Privatize] mints its tile wide only where the default's serial
      rendering widens (gh-ocannl-1151), so the seeded sketch keeps the default's narrowing points;
      see {!Autotune_core.Make.seeded_default}. Otherwise one leaf of the segment's own GPU
      {!matmul_sketch_tree}. The fallback order prefers scalar blocktiles with a batch grid where
      available. Rated devices rank these and eligible coalesced layouts. With
      [model_default_tensorize], matrix and staged-copy rates, launch fill and reuse pricing, a pure
      narrow product accumulating in f32 over at least 128 terms can also seed a staged matrix tile.
      Scalar candidates win ties. [capabilities] as for {!matmul_sketch_tree}: the compiling
      context's [Context.codegen_capabilities], so the tree's workgroup-memory refutation charges
      the staged tiles exactly as the gate judging the seeded kernel does; every caller holding a
      context passes them, the seeded plan's decision rule included. Exposed for tests. *)

  val seeded_default_gate : limits:Ir.Backend_intf.hardware_limits -> seed_gate
  (** Config [gpu_default_sketch_min_reduction]: an integer is [Min_reduction]; [auto] is [Ranked]
      under {!Autotune_core.ranking_capacity}'s capacity and
      {!Autotune_core.ranking_cache_bandwidth}, and [Min_reduction 32] — the threshold's measured
      default — where nothing calibrates either tier: no advisory (Metal) and no
      [model_cache_capacity] / [model_cache_bandwidth] override. An explicit [none] override is a
      calibration and keeps [Ranked], even with both tiers off. [auto-legacy] uses the same rule
      with no operand-delivery charge or launch tail in the gate score, leaving leaf pricing intact
      (gh-ocannl-2335). Raises [Utils.Invalid_config_value] naming the key on anything else
      (gh-ocannl-1332). Exposed for tests. *)

  val model_seeding :
    facts:Ir.Backend_intf.backend_facts ->
    limits:Ir.Backend_intf.hardware_limits ->
    (seed_gate * int * bool) option
  (** Whether {!Autotune_core.Make.model_default} uses the seeded plan's sketch admission policy,
      and the settings it uses there. A backend with only reduction sinking can use the sunk
      incumbent while ranking the ordinary sketch menu. Exposed for tests. *)

  val seeded_plan :
    ?min_reduction:int ->
    ?seed_gate:seed_gate ->
    ?min_serial:int ->
    ?reduction_sink:bool ->
    ?memo:seeded_memo ->
    ?capabilities:Ir.Backend_intf.codegen_capabilities ->
    facts:Ir.Backend_intf.backend_facts ->
    limits:Ir.Backend_intf.hardware_limits ->
    accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
    static_indices:Ir.Indexing.static_symbol list ->
    Ir.Low_level.optimized ->
    seeded_plan option
  (** The plan {!Autotune_core.Make.seeded_default} would compile [opt] under; [None] where that is
      the plain default pipeline (another backend, scheduling or fission off, the thresholds at 0,
      or nothing to split, seed or sink). The optional arguments are
      {!Autotune_core.Make.seeded_default}'s, the [auto] gate included: {!Autotune_core.Make.tune}
      seeds this plan first, and the plan's {!Autotune_core.seeded_plan_digest} joins the search
      trajectory's identity, so a gate steered by the device description's [Untimed] capacity
      reaches the search only as the plan it resolved to (gh-ocannl-1253). [capabilities] are the
      compiling context's, which {!seeded_params} prices workgroup memory by — in the plan's
      segments and in its decision rule; {!Autotune_core.Make.tune} passes its context's, as the
      untuned compile does. [memo] (default: a fresh one) takes and records the derivation's
      per-segment decisions; {!Autotune_core.Make.tune} shares one with its {!seeded_resplit}s. *)

  (**/**)

  val seeded_apply_result :
    ?on_choice:(seeded_choice -> unit) ->
    capabilities:Ir.Backend_intf.codegen_capabilities ->
    facts:Ir.Backend_intf.backend_facts ->
    limits:Ir.Backend_intf.hardware_limits ->
    accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
    static_indices:Ir.Indexing.static_symbol list ->
    seeding:seed_gate * int * bool ->
    Ir.Low_level.optimized ->
    (Ir.Low_level.Scheduled.open_, Ir.Schedule.refusal) Result.t

  val seeded_apply :
    ?on_choice:(seeded_choice -> unit) ->
    capabilities:Ir.Backend_intf.codegen_capabilities ->
    facts:Ir.Backend_intf.backend_facts ->
    limits:Ir.Backend_intf.hardware_limits ->
    accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
    static_indices:Ir.Indexing.static_symbol list ->
    seeding:seed_gate * int * bool ->
    Ir.Low_level.optimized ->
    (Ir.Low_level.Scheduled.open_, Ir.Schedule.refusal) Result.t

  val model_untuned_plan :
    facts:Ir.Backend_intf.backend_facts ->
    limits:Ir.Backend_intf.hardware_limits ->
    (seed_gate * int * bool) option

  val model_incumbent_with :
    validate:
      (Ir.Low_level.optimized list -> (Ir.Low_level.optimized list, Ir.Schedule.refusal) Result.t) ->
    capabilities:Ir.Backend_intf.codegen_capabilities ->
    facts:Ir.Backend_intf.backend_facts ->
    limits:Ir.Backend_intf.hardware_limits ->
    static_indices:Ir.Indexing.static_symbol list ->
    untuned:(seed_gate * int * bool) option ->
    Ir.Low_level.optimized ->
    ( string
      * [> `Default | `Seeded of seed_gate * int * bool ]
      * Ir.Low_level.Scheduled.open_
      * seeded_choice,
      Ir.Schedule.refusal )
    Result.t

  val model_incumbent :
    capabilities:Ir.Backend_intf.codegen_capabilities ->
    facts:Ir.Backend_intf.backend_facts ->
    limits:Ir.Backend_intf.hardware_limits ->
    static_indices:Ir.Indexing.static_symbol list ->
    untuned:(seed_gate * int * bool) option ->
    Ir.Low_level.optimized ->
    ( string
      * [> `Default | `Seeded of seed_gate * int * bool ]
      * Ir.Low_level.Scheduled.open_
      * seeded_choice,
      Ir.Schedule.refusal )
    Result.t

  val model_split_prelude :
    facts:Ir.Backend_intf.backend_facts ->
    static_indices:Ir.Indexing.static_symbol list ->
    untuned:('a * int * 'b) option ->
    Ir.Low_level.optimized ->
    Ir.Low_level.optimized

  val model_admits : ?coalesced:bool -> seeding:'a option -> sketch_params -> bool

  val model_seeded_anchors :
    limits:Ir.Backend_intf.hardware_limits ->
    accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
    static_indices:Ir.Indexing.static_symbol list ->
    seeded:sketch_params list ->
    Ir.Low_level.optimized ->
    (sketch_params * Ir.Low_level.optimized list) list

  val seeded_record_for_key :
    plan:Ir.Schedule.segmentation -> record:(int * 'a) list -> seg_key -> 'a list
end
[@@alert untimed_limits "Untimed readings must not guide a timed search"]
