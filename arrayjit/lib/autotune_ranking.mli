open Autotune_types

(** Analytic scoring and reporting for the tuner. {!Autotune_core} includes this module. *)

val envelope_legs :
  limits:Ir.Backend_intf.hardware_limits ->
  (float * [ `Config | `Backend ]) option * (float * [ `Config | `Backend ]) option
(** The envelope constants {!Autotune_core.model_score} scores against —
    [(peak_flops, peak_memory_bandwidth)], FLOP/s and bytes/s — each with where it came from:
    [`Config] for a [model_peak_flops] / [model_peak_memory_bandwidth] override, [`Backend] for
    [limits]' advisory class constant. [None] for a leg neither provides (the C backends carry no
    class constant). Exposed so that a report scoring a measured kernel against the envelope reads
    the very constants the model ranks with, and can say whose they are (gh-ocannl-1006). *)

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

(**/**)

(* Search and calibration also consume the resolved readings and individual kernel legs. *)
val envelope : limits:Ir.Backend_intf.hardware_limits -> float option * float option

val summaries_roofline :
  peak_flops:float option ->
  peak_memory_bandwidth:float option ->
  Ir.Cost_model.summary list ->
  float option

module Ranking_override : sig
  type 'a t

  val force : 'a t -> 'a
end

val cache_capacity_override : [ `Advisory | `Off | `Value of int ] Ranking_override.t
val cache_bandwidth_override : [ `Advisory | `Off | `Value of float ] Ranking_override.t
val admission_rates : Ir.Cost_model.preset_rates -> Ir.Cost_model.rates

type kernel_legs = {
  kl_legs : Ir.Cost_model.legs;
  kl_spilled : bool;
  kl_fill : float;
      (** gh-ocannl-1479: the kernel's scalar launch fill ({!Ir.Cost_model.launch_fill}), 1 without
          a fill model. A diagnostic: the compute leg sums per context. *)
  kl_mma_work : float;
  kl_device_gathers : float;
      (** gh-ocannl-1495: the accepted tile-MMA work and the device gathers as the compute leg
          divides them by their rates ({!Ir.Cost_model.ranking_mma_terms}). *)
  kl_transactions : float;
  kl_transactions_uncovered : int;
      (** gh-ocannl-1600: the excess memory transactions as the compute leg divides them by the
          transaction rate ({!Ir.Cost_model.filled} over its [tx_excess]), and how many global
          accesses were estimated rather than counted; 0 where they were not counted (no rate and no
          request, or no lane width). *)
  kl_transactions_by_sector : (int * float) list;
      (** The same fill-weighted excess at the 64- and 128-byte sector sizes, on request only: a
          diagnostic for whether the counting unit changes the ordering. *)
  kl_staged_bytes : float;
  kl_idle_bytes : float;
  kl_shared_loads : float;
  kl_barriers : float;
      (** gh-ocannl-1821/2280/2262/2516: the operand staging copies' bytes ({!Ir.Cost_model.filled},
          0 where no copy rate prices them), the partition-guarded workgroup idle bytes, excess
          shared loads, and explicit workgroup thread-barriers (each counted where priced or
          requested). *)
  kl_workgroup_bytes : int;
  kl_block_threads : int;
      (** The kernel's static workgroup-shared bytes ({!Ir.Schedule.workgroup_memory_bytes}; 0
          without capabilities) and its launch block's threads: what its occupancy reads. *)
  kl_occupancy : float;
      (** gh-ocannl-1600: the kernel's occupancy ({!Ir.Cost_model.val-occupancy}) where the score
          reads one (a workgroup capacity, the device residency and a multiprocessor count
          resolved), 1 otherwise. *)
}

val kernel_rank : kernel_legs -> float

(**/**)

module Ranking_untimed : sig
  val ranking_capacity : limits:Ir.Backend_intf.hardware_limits -> int option * int option
  (** The cache capacity (bytes) and device residency (threads) the ranking score
      ({!Ir.Cost_model.ranking_seconds_of}, gh-ocannl-1253) uses: config [model_cache_capacity]
      ([none] turns the capacity off) over the backend's advisory [cache_capacity_bytes], and its
      [max_resident_threads]. Both are [Untimed] readings. The search receives the seeded plan
      derived with them and records its digest in the trajectory. *)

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
      staged-idle term) over the backend's advisory [staged_idle_rate]. Read by the leaf ranking,
      not the [auto] seeding gate. An [Untimed] reading, like {!ranking_capacity}. Exposed for
      tests. *)

  val ranking_shared_load_rate : limits:Ir.Backend_intf.hardware_limits -> float option
  (** The ranking score's shared-load rate, in cells/s (gh-ocannl-2262,
      {!Ir.Cost_model.excess_shared_loads}): config [model_shared_load_rate] ([none]: no
      register-reuse term) over the backend's advisory [shared_load_rate]. Read by the leaf ranking,
      not the [auto] seeding gate. An [Untimed] reading, like {!ranking_capacity}. Exposed for
      tests. *)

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
      [fm_chains]): config [model_fill_chains] ([none]: 1) over the backend's advisory
      [fill_chains], 1 -- the thread-only fill -- where neither states one. Resolved on its own,
      whether or not the fill model's other two constants do: [tools/calibrate_issue_rate.exe] fits
      [fill_threads] under it. An [Untimed] reading, like {!ranking_capacity}. Exposed for tests. *)

  val ranking_fill_model : limits:Ir.Backend_intf.hardware_limits -> Ir.Cost_model.fill_model option
  (** The ranking score's launch fill model (gh-ocannl-1479, {!Ir.Cost_model.context_fill}): config
      [model_multiprocessors] and [model_fill_threads] (each [none]: no launch fill) over the
      backend's advisory [multiprocessors] / [fill_threads]; [None] unless both resolve. The score
      takes the launch tail where it prices a staged-copy rate ({!Ir.Cost_model.ranking_filled},
      gh-ocannl-1821) and the lane group from {!ranking_fill_lane_width}. An [Untimed] reading, like
      {!ranking_capacity}. Exposed for tests. *)

  val ranking_rates : limits:Ir.Backend_intf.hardware_limits -> Ir.Cost_model.rates
  (** Every ranking reading, as the score reads them where its caller supplies no rates: the
      readings above and {!ranking_fill_lane_width}. Exposed for tests. *)

  val ranking_multiprocessors : limits:Ir.Backend_intf.hardware_limits -> int option
  (** The launch fill's multiprocessor count alone (gh-ocannl-1479): config [model_multiprocessors]
      over the backend's advisory [multiprocessors]; the calibration's input, which needs it before
      a saturating thread count exists. An [Untimed] reading, like {!ranking_capacity}. Exposed for
      tests. *)

  val ranking_dram_bandwidth : limits:Ir.Backend_intf.hardware_limits -> float option
  (** The ranking score's achieved DRAM rate, in bytes/s (gh-ocannl-1442): config
      [model_dram_bandwidth] ([none]: DRAM traffic priced at the envelope's [peak_memory_bandwidth])
      over the backend's advisory [dram_bandwidth]. An [Untimed] reading, like {!ranking_capacity}.
  *)

  val ranking_ms :
    ?capabilities:Ir.Backend_intf.codegen_capabilities ->
    limits:Ir.Backend_intf.hardware_limits ->
    Ir.Low_level.optimized list ->
    (float * float) option
  (** [(rank, bound)] in milliseconds for scheduled kernels run in sequence: the ranking score
      {!Autotune_core.Make.model_default} minimizes and {!Autotune_core.model_score}'s roofline
      lower bound, under {!envelope_legs}' constants and {!ranking_capacity}, pricing at the matrix
      units' rate only the tile-MMA work [capabilities]' hook accepts (none without them,
      gh-ocannl-1442). [None] without model coverage. For reports
      ([benchmarks/runners/ocannl/bench_wgrad.ml], [tools/calibrate_cache_capacity.exe]): a ranking
      score, not a runtime prediction. *)

  val ranking_legs_ms :
    ?capabilities:Ir.Backend_intf.codegen_capabilities ->
    limits:Ir.Backend_intf.hardware_limits ->
    Ir.Low_level.optimized list ->
    (float option * float option) option
  (** The ranking score's [(compute, memory)] legs in milliseconds, each summed over the kernels
      ({!Ir.Cost_model.ranking_legs_of}; [None] for a leg whose envelope constant is absent), under
      the same readings as {!ranking_ms} — the issue and DRAM rates included (gh-ocannl-1442).
      [None] where {!ranking_ms} is. For reports. *)

  (**/**)

  val ranking_mma_rate : limits:Ir.Backend_intf.hardware_limits -> float option
  val ranking_device_gather_rate : limits:Ir.Backend_intf.hardware_limits -> float option
  val ranking_transaction_rate : limits:Ir.Backend_intf.hardware_limits -> float option

  val ranking_workgroup_capacity :
    limits:Ir.Backend_intf.hardware_limits -> Ir.Cost_model.occupancy_policy

  val ranking_staged_copy_rate : limits:Ir.Backend_intf.hardware_limits -> float option

  val leaf_rates :
    limits:Ir.Backend_intf.hardware_limits -> Ir.Cost_model.preset_rates -> Ir.Cost_model.rates

  val pricing_wavefront : limits:Ir.Backend_intf.hardware_limits -> int option

  val segments_legs :
    ?capabilities:Ir.Backend_intf.codegen_capabilities ->
    ?rates:Ir.Cost_model.rates ->
    ?count_transactions:bool ->
    ?price_direct_loads:bool ->
    peak_flops:float option ->
    peak_memory_bandwidth:float option ->
    limits:Ir.Backend_intf.hardware_limits ->
    Ir.Low_level.optimized list ->
    (float * kernel_legs list) option

  val segments_ranking :
    ?capabilities:Ir.Backend_intf.codegen_capabilities ->
    ?rates:Ir.Cost_model.rates ->
    ?price_direct_loads:bool ->
    peak_flops:float option ->
    peak_memory_bandwidth:float option ->
    limits:Ir.Backend_intf.hardware_limits ->
    Ir.Low_level.optimized list ->
    (float * float) option
end
[@@alert untimed_limits "Untimed readings must not guide a timed search"]

module Ranking_reporting : sig
  val mma_peak_leg :
    limits:Ir.Backend_intf.hardware_limits ->
    accum_prec:Ir.Ops.prec ->
    Ir.Backend_intf.mma_input_format ->
    mma_peak_result
  (** Advisory per-format matrix-unit peak in FLOP/s with its provenance, for the benchmark report's
      [kernel %peak] column (gh-ocannl-1092). Resolution order: explicit finite positive
      [model_peak_mma_<fmt>] config override, then [limits]' per-format advisory constant (checked
      against [accum_prec] when the constant is [F32_accum_only]), then — when
      {!Ir.Backend_intf.reporting_limits.mma_uses_scalar_peak} is [true] — the scalar
      {!envelope_legs} compute leg. Reporting-only: never consulted by {!Autotune_core.model_score},
      {!Autotune_core.Make.model_default}, {!Autotune_core.Make.seeded_default}, or
      {!Autotune_core.Make.tune}. *)
end
[@@alert reporting_limits "MMA peaks are for reports only"]
