open Base
open Sketch_families
open Autotune_types
open Autotune_spec

(** Fission, seeding and candidate replay for {!Autotune_core}. *)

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
    {!Autotune_core.Make.tune}'s candidates, their per-segment seeding, and the threshold of
    {!Autotune_core.Make.model_default}'s per-segment substitution use (gh-ocannl-1512); [`Config]
    the configured ones — with no [block_size] the untuned default pipeline's own presets, and what
    that substitution ships on the segments it leaves unsketched. *)

val tuner_fission_result :
  ?arity_cuts:bool ->
  ?fold_zeros:bool ->
  ?scatter_packets:bool ->
  is_gpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  preset:(Ir.Low_level.optimized -> (Ir.Schedule.schedule, Ir.Schedule.refusal) Result.t) ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.fission, Ir.Schedule.refusal) Result.t
(** Like {!tuner_fission}, retaining the scheduled routine for compilation. *)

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

val tuner_replay_result :
  ?scatter_packets:bool ->
  is_gpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  plan:Ir.Schedule.segmentation ->
  schedule:
    (int -> Ir.Low_level.optimized -> (Ir.Schedule.schedule option, Ir.Schedule.refusal) Result.t) ->
  preset:(Ir.Low_level.optimized -> (Ir.Schedule.schedule, Ir.Schedule.refusal) Result.t) ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.fission, Ir.Schedule.refusal) Result.t
(** Like {!tuner_fission_replay}, retaining the scheduled routine for compilation. *)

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

val sketch_fission :
  ?arity_cuts:bool ->
  ?scatter_packets:bool ->
  presets:[ `Search | `Config ] ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.fission, Ir.Schedule.refusal) Result.t
(** Like {!sketch_segmentation}, retaining the scheduled routine for compilation. *)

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
(** The segmentation the per-segment sketch candidates are enumerated ({!Autotune_core.Make.tune},
    [arity_cuts] for its finer pass), modeled ({!Autotune_core.Make.model_default}) and explained
    ({!Autotune_core.Make.model_explain}) under, all at [`Search] presets (gh-ocannl-1483,
    gh-ocannl-1512): the configured thresholds leave a below-threshold nest unannotated, and fission
    coalesces adjacent unannotated segments back into one kernel, so at [`Config] a small routine's
    sites are never cut apart. {!tuner_fission} with the zero fold ([fold_zeros], gh-ocannl-1175)
    and {!segment_preset}'s presets. The tuples' segments carry the segmentation's placements,
    promotions included; the argument's are left as they were. A test that needs the tuner's
    per-segment view derives it here rather than restating these settings. Returns [Error refusal]
    as {!Ir.Schedule.fission_segmented} does. *)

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
(** The seeds {!Autotune_core.Make.tune} proposes for a base lowering before its model pre-filter
    (gh-ocannl-1490): {!sketch_seed_params} then {!coalesced_seed_params}, on the whole routine and
    on each keyed segment of {!sketch_segmentation} at [`Search] presets. {!Autotune_core.Make.tune}
    enumerates through this, so a driver taking the seeding census, or executing the seeds one by
    one, sees what a search seeds without running one. [census] is called on every lowering seeded,
    tagged as the [autotune_log_seeding] stream tags it (default: that stream, a no-op unless the
    key is on). *)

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

val model_score :
  static_indices:Ir.Indexing.static_symbol list ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Low_level.optimized ->
  Ir.Schedule.schedule ->
  float option
(** The analytic cost model's ranking score of a candidate schedule (gh-ocannl-491, the selection
    half): {!Ir.Schedule.apply}, {!Ir.Cost_model.analyze}, then the roofline lower-bound seconds
    under the envelope constants — [limits]' advisory [peak_flops] / [peak_memory_bandwidth], each
    overridable by config [model_peak_flops] / [model_peak_memory_bandwidth] (calibrated per-machine
    values beat the class constants). [None] — no model coverage — when the schedule fails to apply,
    the code is opaque to the extraction (its counts may under-estimate, so ranking on them could
    prune the true winner), or no envelope constant is present. A ranking score, not a runtime
    prediction. Exposed for tests. *)

val model_prefilter : keep_fraction:float -> ('a * float option) list -> ('a * float option) list
(** The order-preserving pre-filter over model-scored candidates: keeps every unscored ([None])
    candidate — the no-coverage exemption: never dropped, only measured — plus the best
    [ceil (keep_fraction * n)] of the [n] scored ones (at least one; ties at the cutoff are all
    kept, so the outcome is independent of enumeration order). The identity when
    [keep_fraction >= 1]. Exposed for tests. *)

val seeded_memo : unit -> seeded_memo
(** An empty {!type-seeded_memo}. Exposed for tests. *)

val seeded_swap : seeded_plan -> (seg_key * sketch_params) list -> seeded_plan
(** [seeded_swap plan choices] (gh-ocannl-1664): [plan] with every segment a key of [choices] names
    -- by its first unit in the plan's own segmentation -- decided [Seeded_sketch] of the key's
    parameters, under the key's structural digest. The split prelude, the segmentation and every
    other decision are [plan]'s own, so the swapped plan's replay cuts and schedules as [plan]'s
    does except on the named segments. [plan] itself where it has no segmentation of its own.
    Exposed for tests. *)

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
(** The seeded singles' menu before {!Autotune_core.Make.tune}'s model pre-filter (gh-ocannl-1664):
    the keyed segments of the plan's own segmentation, cut on the base lowering as an [F_seeded]
    candidate cuts it -- the plan's split prelude applied whole-routine, then its recorded
    segmentation replayed -- each with the seeds {!val-search_seeding} proposes for a segment
    ({!sketch_seed_params} then {!coalesced_seed_params}); a segment with none is left out. Keys are
    {!seg_key}s of that segmentation, so {!seeded_swap} finds their segments. Empty where the plan
    has no segmentation of its own or it no longer applies. [census] as {!val-search_seeding}'s,
    tagged [tune seeded segment <key tag>]. Exposed for tests. *)

(**/**)

module Result_syntax : sig
  val ( let* ) : ('a, 'b) Result.t -> ('a -> ('c, 'b) Result.t) -> ('c, 'b) Result.t
  val ( let+ ) : ('a, 'b) Result.t -> ('a -> 'c) -> ('c, 'b) Result.t
end

val print_seeding_lines : string list -> unit
val equal_seg_key : seg_key -> seg_key -> bool

(* A running composite over keys ['k], each with one choice ['p] (gh-ocannl-1138): what the search's
   [sweeper] returns. *)
type ('k, 'p) sweeper = {
  running : ('k * 'p) list ref;  (** The composite: one choice per key, in key order. *)
  running_ms : float option ref;  (** Its time, when a window timed exactly it. *)
  swept_against : ('k * ('k * 'p) list) list ref;
      (** Per swept key, the staff its sweep ran against (for the playoff), latest first. *)
  start : ('k * 'p) list -> unit;  (** Sets the composite to these choices, in key order. *)
  sweep_key : 'k * 'p list -> ('p * float) list;
      (** The sweep of one key over its choices: that key's results, in its own backdrop. *)
}

(* A segmentation's sketch sweeper: the composite, and the sweep of every key of a menu ([pre_of]:
   each key's pre-schedule segment; [start]: the composite's starting choices). *)
type sketch_sweeper = {
  composite : (seg_key, sketch_params) sweeper;
  sweep :
    pre_of:(seg_key * Ir.Low_level.optimized) list ->
    start:(seg_key * sketch_params) list ->
    (seg_key * sketch_params list) list ->
    unit;
}

val segment_starts : Ir.Schedule.segmentation -> int array
val spec_expects_mma : spec -> bool

val model_segments :
  ?arity_cuts:bool ->
  scatter_packets:bool ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  ( (Ir.Schedule.segmentation * (seg_key * Ir.Low_level.optimized * Ir.Low_level.optimized) list)
    option,
    Ir.Schedule.refusal )
  Result.t

val configured_segment :
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  Ir.Low_level.optimized option

val validate_segments_result :
  ?fork_join:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Low_level.optimized list ->
  (Ir.Low_level.optimized list, Ir.Schedule.refusal) Result.t

val validate_segments_for_model :
  ?fork_join:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Low_level.optimized list ->
  Ir.Low_level.optimized list

val seeded_preset :
  limits:Ir.Backend_intf.hardware_limits -> Ir.Low_level.optimized -> Ir.Schedule.schedule

val seeded_fission :
  ?arity_cuts:bool ->
  ?keep_mapping:Ir.Schedule.mapping_probe ->
  scatter_packets:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.fission, Ir.Schedule.refusal) Result.t

val seeded_sunk_schedule :
  limits:Ir.Backend_intf.hardware_limits ->
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  (int * Ir.Schedule.schedule) option

val seeded_replay_fission :
  ?fallback:bool ->
  scatter_packets:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  static_indices:Ir.Indexing.static_symbol list ->
  (Ir.Schedule.segmentation * seeded_segment list) option ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.fission * bool, Ir.Schedule.refusal) Result.t

val not_dispatched_origin : Ir.Schedule_outcome.provenance -> string

val apply_before_fission :
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Schedule.schedule ->
  Ir.Low_level.optimized ->
  (Ir.Low_level.optimized, Ir.Schedule.refusal) Result.t

val saved_fission_replay :
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Schedule_cache.saved_segment list ->
  Ir.Schedule.segmentation
  * (int ->
    Ir.Low_level.optimized ->
    (Ir.Schedule.schedule option, Ir.Schedule_outcome.cause) Result.t)

val strict_replay_enabled : unit -> bool

val strict_replay_refusal :
  static_indices:Ir.Indexing.static_symbol list ->
  canon:Ir.Schedule_cache.canonical ->
  limits:Ir.Backend_intf.hardware_limits ->
  scatter_packets:bool ->
  is_gpu:bool ->
  pristine:Ir.Low_level.optimized ->
  form ->
  string option

val is_not_dispatched : Ir.Schedule_outcome.failure -> bool
val is_device_memory : Ir.Schedule_outcome.classified_cause -> bool
val outcome_verdict : ('a, Ir.Schedule_outcome.failure) Result.t -> string
val lowering_verdict : ('a, 'b) Result.t -> string
