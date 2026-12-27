(** Search state and driver-independent phases shared by the searches in [Autotune.Make]. *)

open Base
open Sketch_families
open Autotune_types
open Autotune_settings
open Autotune_spec

type baseline_summary = {
  bl_declined : bool;
  bl_dispatched : bool;
  bl_refusal : batch_admission option;
  bl_ms : float;
}

type search_census = {
  sc_source_digest : string;
  sc_timing_identity : Ir.Backend_intf.timing_identity option;
  sc_declines : (Ir.Schedule_outcome.rejection_key, decline_acc) Hashtbl.Poly.t;
  sc_privatize_declines : (Ir.Schedule_outcome.rejection_key, decline_acc) Hashtbl.Poly.t;
  sc_cache_replay_refusal : Ir.Schedule_outcome.classified_cause option;
}

type digest_tables = {
  seen : string Hash_set.Poly.t;
  contended_digests : string Hash_set.Poly.t;
  departed_digests : string Hash_set.Poly.t;
  label_by_digest : (string, string) Hashtbl.Poly.t;
  spread_by_digest : (string, float) Hashtbl.Poly.t;
  timed_ms_by_digest : (string, float) Hashtbl.Poly.t;
  timed_depth_by_digest : (string, int) Hashtbl.Poly.t;
  mutable default_seed_digest : string option;
  mutable seeded_seed_digest : string option;
}

type timing_counts = {
  mutable n_timed : int;
  mutable n_timings_contended : int;
  mutable n_timings_unbatched : int;
  mutable n_timings_unreadable : int;
  mutable n_timings_dispersed : int;
  mutable n_timings_hopeless : int;
  mutable n_timings_retimed : int;
  mutable n_bound_pruned : int;
  mutable n_mma_proposed : int;
  mutable n_fiss_mma_proposed : int;
  mutable n_mma_timed : int;
  mutable best_mma_ms : float;
  mutable serial_grid_timed : grid_serial_candidate list;
}

type search_control = {
  mutable progress_phase : search_phase;
  mutable progress_total : int option;
  mutable progress_tried : int;
  mutable budget_spent : bool;
  mutable budget_was_cut : bool;
  mutable abandon_decided : bool;
  mutable partial_emitted : bool;
}

type seed_counts = {
  mutable n_model_scored : int;
  mutable n_model_pruned : int;
  mutable n_sketch_candidates : int;
  mutable n_epilogue_sketch_candidates : int;
  mutable n_fiss_sketch_candidates : int;
  mutable n_split_reduce_candidates : int;
}

type finals_counts = { mutable fc_settled : int; mutable fc_timed : int; mutable fc_admitted : int }

type staffed_state = {
  mutable n_staffed_timed : int;
  mutable n_backdrop_fallbacks : int;
  staffed_finals : finals_counts;
}

type seeded_sweep_state = {
  mutable n_seeded_single_candidates : int;
  mutable n_seeded_single_timed : int;
  mutable n_seeded_single_joins : int;
  mutable n_seeded_split_candidates : int;
  mutable n_seeded_split_timed : int;
  mutable n_seeded_split_joins : int;
  mutable n_seeded_hopeless : int;
}

type fiss_sketch_state = {
  mutable n_fiss_sketch_timed : int;
  mutable fs_composite : [ `Ineligible | `Proposed | `Refused | `Singles_refused | `Timed ];
  coarse_single_measured : seg_key Hash_set.Poly.t;
  coarse_single_refused : seg_key Hash_set.Poly.t;
  mutable fiss_single_results : (seg_key * bool * (sketch_params * float)) list;
  mutable n_playoff_timed : int;
  mutable n_playoff_swaps : int;
  playoff_finals : finals_counts;
}

type split_reduce_state = {
  mutable n_sr_timed : int;
  mutable sr_composite_eligible : bool;
  mutable sr_composite_timed : bool;
  mutable sr_single_results : (sr_site * int * float) list;
}

type rounds_state = { mutable n_rounds_run : int; mutable recorded_round_moves : round_moves list }

type beam_finals_state = {
  mutable finals_record : Ir.Schedule_cache.finals_contender list;
  mutable playoff_extra : bool;
  beam_finals_counts : finals_counts;
  mutable beam_finals_outcome : Ir.Schedule_cache.finals_outcome;
}

val make_finals_counts : unit -> finals_counts

val record_not_dispatched :
  (Ir.Schedule_outcome.rejection_key, decline_acc) Hashtbl.Poly.t ->
  origin:string ->
  detail:string ->
  unit

val count_refusal : timing_counts -> batch_admission -> unit
val depart : digest_tables -> string -> unit
val note_admitted_window : digest_tables -> timing_counts -> digest:string -> timing_result -> unit
val default_ms : digest_tables -> float option
val seeded_ms : digest_tables -> float option
val seeded_depth : digest_tables -> int option
val candidates_contended : digest_tables -> int
val default_refused : digest_tables -> bool
val is_baseline_timed : baseline_summary -> bool
val in_playoff : search_control -> bool

exception Abandon_now of abandonment

val budget_allows_state :
  cfg:search_settings ->
  inst:call_instrumentation ->
  search_control ->
  timing_counts ->
  what:string ->
  floor:bool ->
  bool

val is_budget_floor : default_candidate_label:string option -> spec -> bool

val budget_stop_state :
  cfg:search_settings ->
  inst:call_instrumentation ->
  default_candidate_label:string option ->
  search_control ->
  timing_counts ->
  spec ->
  unit ->
  bool

val progress_where_str :
  inst:call_instrumentation ->
  digests:digest_tables ->
  timings:timing_counts ->
  control:search_control ->
  best_digest:string option ->
  best_ms:float ->
  string

val progress_phase_begin_state :
  inst:call_instrumentation ->
  digests:digest_tables ->
  timings:timing_counts ->
  control:search_control ->
  best_digest:string option ->
  best_ms:float ->
  search_phase ->
  int option ->
  unit

val check_abandon_state :
  abandon:abandon_rule option ->
  cfg:search_settings ->
  search_control ->
  timing_counts ->
  trajectory_steps:(int * float) list ->
  unit

type seed_menu_inputs = {
  sm_cfg : search_settings;
  sm_facts : Ir.Backend_intf.backend_facts;
  sm_capabilities : Ir.Backend_intf.codegen_capabilities;
  sm_is_gpu : bool;
  sm_is_cpu : bool;
  sm_limits : Ir.Backend_intf.hardware_limits;
  sm_accum_prec : Ir.Ops.prec -> Ir.Ops.prec;
  sm_static_indices : Ir.Indexing.static_symbol list;
  sm_base_opt : Ir.Low_level.optimized;
  sm_declines : (Ir.Schedule_outcome.rejection_key, decline_acc) Hashtbl.Poly.t;
  sm_seeds : seed_counts;
}

type seed_enumeration = {
  se_seeded_singles_plan : seeded_plan option;
  se_coarse_plan : Ir.Schedule.segmentation;
  se_coarse_pre : (seg_key * Ir.Low_level.optimized) list;
  se_fiss_sketch_entries : (seg_key * sketch_params list) list;
  se_fine_plan : Ir.Schedule.segmentation;
  se_fine_all_entries : (seg_key * sketch_params list) list;
  se_fine_pre : (seg_key * Ir.Low_level.optimized) list;
  se_fine_new_entries : (seg_key * sketch_params list) list;
  se_sr_sites : sr_site list;
  se_sr_num_blocks : int list;
  se_sr_specs : spec list;
  se_seeded_specs : spec list;
  se_coarse_single_specs : spec list;
  se_pre_sweep_specs : spec list;
  se_post_sweep_specs : spec list;
  se_total_candidates : int;
}

val seeded_menu :
  seed_menu_inputs ->
  seeded_plan ->
  (seg_key * sketch_params list) list * (seg_key * Ir.Low_level.optimized) list

val enumerate_seeds :
  seed_menu_inputs -> seeded_plan_value:seeded_plan option Lazy.t -> seed_enumeration

val seed_hopeless_against_state :
  cfg:search_settings ->
  default_candidate_label:string option ->
  beam:(unit -> ('a * float) list) ->
  spec ->
  unit ->
  float option

val store_crown_cache :
  cache_dir:string ->
  settings_guard:Ir.Schedule_cache.settings_guard ->
  use_cache:bool ->
  pinning:bool ->
  regime:Ir.Schedule_cache.regime ->
  base_digest:string ->
  key:string option ->
  facts:Ir.Backend_intf.backend_facts ->
  search_shape:string Lazy.t ->
  floor_unmeasured:bool ->
  nothing_timed:bool ->
  best_form:(form * Ir.Schedule_cache.final_identity) option ->
  best_ms:float ->
  best_spread:float option ->
  trajectory_steps:(int * float) list ->
  baseline:baseline_summary ->
  digests:digest_tables ->
  timings:timing_counts ->
  control:search_control ->
  beam_finals:beam_finals_state ->
  Ir.Schedule_cache.entry option

val finals_stop_state : cfg:search_settings -> inst:call_instrumentation -> unit -> bool

val budget_allows_finals_state :
  cfg:search_settings -> inst:call_instrumentation -> search_control -> bool

val finals_contender_state : digest_tables -> spec -> string option -> string * spec * string option

type sweep_results = {
  sw_coarse_running : (seg_key * sketch_params) list;
  sw_coarse_running_ms : float option;
  sw_coarse_swept_against : (seg_key * (seg_key * sketch_params) list) list;
  sw_fine_running : (seg_key * sketch_params) list;
  sw_fine_running_ms : float option;
  sw_fine_swept_against : (seg_key * (seg_key * sketch_params) list) list;
  sw_sr_running : (sr_site * int) list;
  sw_sr_running_ms : float option;
}

val without_seg_key : seg_key -> (seg_key * 'a) list -> (seg_key * 'a) list

val heaviest_first_entries :
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  static_indices:Ir.Indexing.static_symbol list ->
  limits:Ir.Backend_intf.hardware_limits ->
  pre_of:(seg_key, Ir.Low_level.optimized) List.Assoc.t ->
  what:string ->
  (seg_key * sketch_params list) list ->
  (seg_key * sketch_params list) list

val seeded_cut_reference_state :
  cfg:search_settings ->
  seeded_cut_on:bool ->
  beam:('a * float) list ->
  float option ->
  float option

val seeded_choice_of :
  seeded_plan_value:seeded_plan option Lazy.t ->
  pre_of:(seg_key, Ir.Low_level.optimized) List.Assoc.t ->
  seg_key ->
  (seg_key * sketch_params) option

val best_single_for_state :
  fiss_sketch_state -> fine_ok:bool -> seg_key -> (seg_key * sketch_params) option

val composite_spec : seed_enumeration -> fine:bool -> (seg_key * sketch_params) list -> spec

val playoff_contenders_state :
  cfg:search_settings ->
  fiss_sketch_state ->
  fine_ok:bool ->
  current:sketch_params ->
  seg_key ->
  sketch_params list

type timing_state = { mutable settle : (after_exn:bool -> unit) option }

val with_timing_state_restored : (timing_state -> 'a) -> 'a

type 'a attempt = Timed of ('a * float) | Dedup of float option | Declined | Unranked

val timed_of : 'a attempt -> ('a * float) option
