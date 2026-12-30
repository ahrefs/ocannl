open Base
open Sketch_families
open Autotune_types
include Autotune_timing
include Autotune_settings
include Autotune_spec
include Autotune_replay
include Autotune_seeded
module Sched = Ir.Schedule
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Outcome = Ir.Schedule_outcome
module SC = Ir.Schedule_cache

(* Driver-free parts of [Autotune.Make.search_state], grouped by writer. Keep field names distinct
   from [report] and [Make.base] to avoid record-label shadowing in the driver. *)
type baseline_summary = {
  bl_declined : bool;
  bl_dispatched : bool;
  bl_refusal : batch_admission option;
  bl_ms : float;
}

(* Pre-search and live decline tables plus the arm-entry [cache_replay_refusal] snapshot, shared
   with {!Make.base} without duplicating its hashtables so {!Make.report_of_state} never retains
   [base] or [search_env]. *)
type search_census = {
  sc_source_digest : string;
  sc_timing_identity : Ir.Backend_intf.timing_identity option;
  sc_declines : (Outcome.rejection_key, decline_acc) Hashtbl.Poly.t;
  sc_privatize_declines : (Outcome.rejection_key, decline_acc) Hashtbl.Poly.t;
  sc_cache_replay_refusal : Outcome.classified_cause option;
}

type digest_tables = {
  seen : string Hash_set.t;
  contended_digests : string Hash_set.t;
  departed_digests : string Hash_set.t;
  label_by_digest : (string, string) Hashtbl.t;
  spread_by_digest : (string, float) Hashtbl.t;
  timed_ms_by_digest : (string, float) Hashtbl.t;
  timed_depth_by_digest : (string, int) Hashtbl.t;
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
  mutable fs_composite : [ `Ineligible | `Proposed | `Singles_refused | `Refused | `Timed ];
  coarse_single_measured : seg_key Hash_set.t;
  coarse_single_refused : seg_key Hash_set.t;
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
  mutable finals_record : finals_contender list;
  mutable playoff_extra : bool;
  beam_finals_counts : finals_counts;
  mutable beam_finals_outcome : finals_outcome;
}

let make_finals_counts () : finals_counts = { fc_settled = 0; fc_timed = 0; fc_admitted = 0 }

(* Every gh-ocannl-532 refusal enters the same decline census (gh-ocannl-543). Without it a GPU
   search that timed a single candidate reports [candidates_timed = 1] with an empty census — the
   same report a computation with a one-element schedule space would give — and the difference (how
   many candidates existed and were refused, and why) was only ever visible in the [autotune_log]
   stderr stream. *)
let record_not_dispatched declines ~origin ~detail =
  record_decline declines
    {
      Outcome.phase = Outcome.Transform;
      cause = Outcome.Not_dispatched { origin; detail };
      execution_effect = Outcome.No_device_writes;
    }

(* Every refused window is counted here, by its cause, so the per-cause counts stay subsets of
   [n_timings_contended] by construction. *)
let count_refusal (tc : timing_counts) refusal =
  tc.n_timings_contended <- tc.n_timings_contended + 1;
  match refusal with
  | Refused_unbatched -> tc.n_timings_unbatched <- tc.n_timings_unbatched + 1
  | Refused_unreadable -> tc.n_timings_unreadable <- tc.n_timings_unreadable + 1
  | Refused_contended | Admitted -> ()

let depart (dt : digest_tables) digest =
  Hash_set.remove dt.seen digest;
  Hash_set.add dt.departed_digests digest

let note_admitted_window (dt : digest_tables) (tc : timing_counts) ~digest (r : timing_result) =
  Hashtbl.set dt.spread_by_digest ~key:digest ~data:r.spread;
  if r.dispersed then tc.n_timings_dispersed <- tc.n_timings_dispersed + 1

let default_ms (dt : digest_tables) =
  Option.bind dt.default_seed_digest ~f:(Hashtbl.find dt.timed_ms_by_digest)

let seeded_ms (dt : digest_tables) =
  Option.bind dt.seeded_seed_digest ~f:(Hashtbl.find dt.timed_ms_by_digest)

let seeded_depth (dt : digest_tables) =
  Option.bind dt.seeded_seed_digest ~f:(Hashtbl.find dt.timed_depth_by_digest)

(* A digest that was refused and later timed by an equivalent seed is not an unmeasured candidate,
   so the count is over the refusals that stuck. *)
let candidates_contended (dt : digest_tables) =
  Hash_set.count dt.contended_digests ~f:(fun d -> not (Hashtbl.mem dt.timed_ms_by_digest d))

let default_refused (dt : digest_tables) =
  Option.value_map dt.default_seed_digest ~default:false ~f:(Hash_set.mem dt.contended_digests)

let is_baseline_timed (s : baseline_summary) = s.bl_dispatched && Float.is_finite s.bl_ms

(* gh-ocannl-1166: the composite playoff's F_sketch windows are counted as playoff windows rather
   than as singles or as the coarse composite's own outcome. *)
let in_playoff (ctrl : search_control) =
  match ctrl.progress_phase with Playoff -> true | _ -> false

exception Abandon_now of abandonment

(* gh-ocannl-1409, gh-ocannl-1556, gh-ocannl-1604: the search's wall-clock budget, measured from the
   start of the call ([budget_clock]), so the base compile and the baseline's timing window are
   charged to it. Nothing in flight can be cancelled -- a compile runs to its end -- so the budget
   is kept by three checks against that clock: - as each attempt (and each beam round) starts, it is
   refused once the budget is spent, or once the elapsed time plus two compiles of the projected
   cost ([projected_compile_s]: the costliest this search has made, the cold ones that filled the
   kernel cache aside once a compile reused a kernel, gh-ocannl-1667) would pass it: one for the
   attempt's own compile, which nothing can stop, and one reserved for the winner's recompile, which
   runs after every check (a replay of a candidate compiled here, whose kernels the cache, when it
   is on, already holds); - as each batch of a candidate's timing starts, and before its warmup, the
   timing is abandoned once the elapsed time plus that reserve passes the budget
   ([budget_stop_state]): the candidate is not ranked, its compile is spent, and the search ends as
   at a refused attempt. The evidence starts at the base compile, so no candidate compile goes
   unprojected. Once the budget is spent (or projected to be), nothing more is compiled -- the seeds
   left, the composites, the playoff and the rounds are skipped where they would have been
   attempted, which costs no compile -- and the search crowns its incumbent exactly as a completed
   one does. The untuned floors are exempt from all three ([floor]): the seeded untuned plan
   (gh-ocannl-1388) and the default-pipeline seed, so a cut search has measured what the caller
   ships without tuning and crowns nothing slower. A skipped spec's attempt is [Unranked]: the
   staffed sweep must neither retry it bare nor rank a stale dedup time for it. *)
let spend_budget ~(inst : call_instrumentation) (ctrl : search_control) (timings : timing_counts) ~b
    ~elapsed reason =
  ctrl.budget_spent <- true;
  logf "budget of %gs %s (%.1f s elapsed, %d timed): crowning the incumbent" b reason elapsed
    timings.n_timed;
  progress_line inst "budget_spent"
    (Printf.sprintf "budget_s=%g timed=%d %s" b timings.n_timed (progress_costs inst))

let budget_allows_state ~(cfg : search_settings) ~(inst : call_instrumentation)
    (ctrl : search_control) (timings : timing_counts) ~what ~floor =
  match cfg.budget with
  | None -> true
  | Some b ->
      (if not ctrl.budget_spent then
         let elapsed = budget_clock inst in
         if Float.(elapsed >= b) then spend_budget ~inst ctrl timings ~b ~elapsed "spent"
         else
           let projected = projected_compile_s inst in
           if Float.(elapsed + (2. * projected) > b) then
             spend_budget ~inst ctrl timings ~b ~elapsed
               (Printf.sprintf
                  "would be overrun by a compile of the projected cost (%.1f s) and the winner's \
                   recompile reserved at the same cost"
                  projected));
      if (not ctrl.budget_spent) || floor then true
      else (
        if not ctrl.budget_was_cut then
          logf "budget spent: skipping %s and every later non-floor candidate" what;
        ctrl.budget_was_cut <- true;
        false)

let is_budget_floor ~default_candidate_label spec =
  match spec with
  | Fiss (F_seeded _) -> true
  | _ -> Option.exists default_candidate_label ~f:(String.equal (spec_label spec))

(* Every candidate compile is the projection's evidence ([budget_compile]). Floors' compiles count
   -- they are compiles of the same computation. The timing check, for a non-floor candidate:
   [time_routine] raises [Timing_stopped] before the first batch it starts past the budget less the
   winner's reserve. *)
let budget_stop_state ~(cfg : search_settings) ~(inst : call_instrumentation)
    ~default_candidate_label (ctrl : search_control) (timings : timing_counts) spec =
  match cfg.budget with
  | Some b when not (is_budget_floor ~default_candidate_label spec) ->
      fun () ->
        let elapsed = budget_clock inst in
        Float.(elapsed + projected_compile_s inst > b)
        &&
        (if not ctrl.budget_spent then
           spend_budget ~inst ctrl timings ~b ~elapsed
             "passed, less the winner's reserve, during a candidate's timing";
         ctrl.budget_was_cut <- true;
         true)
  | Some _ | None -> fun () -> false

(* gh-ocannl-1061: where the search is, on the [autotune_progress] stream. A phase is the seed pass,
   the recombination composites that follow it, the composite playoff (gh-ocannl-1166), or one beam
   round; its candidate total is known up front except for the composites' and the playoff's. *)
let progress_best_str ~(digests : digest_tables) ~best_digest ~best_ms =
  let label =
    match best_digest with
    | None -> if Float.is_finite best_ms then "baseline" else ""
    | Some digest -> Option.value (Hashtbl.find digests.label_by_digest digest) ~default:"baseline"
  in
  Printf.sprintf "best_ms=%s best=%S" (progress_ms best_ms) label

let progress_where_str ~(inst : call_instrumentation) ~(digests : digest_tables)
    ~(timings : timing_counts) ~(control : search_control) ~best_digest ~best_ms =
  Printf.sprintf "phase=%s tried=%d/%s timed=%d %s %s"
    (search_phase_name control.progress_phase)
    control.progress_tried
    (Option.value_map control.progress_total ~default:"?" ~f:Int.to_string)
    timings.n_timed (progress_costs inst)
    (progress_best_str ~digests ~best_digest ~best_ms)

let progress_phase_begin_state ~(inst : call_instrumentation) ~(digests : digest_tables)
    ~(timings : timing_counts) ~(control : search_control) ~best_digest ~best_ms phase total =
  control.progress_phase <- phase;
  control.progress_total <- total;
  control.progress_tried <- 0;
  Option.iter total ~f:(fun n ->
      progress_line inst "phase"
        (Printf.sprintf "phase=%s candidates=%d timed=%d %s %s" (search_phase_name phase) n
           timings.n_timed (progress_costs inst)
           (progress_best_str ~digests ~best_digest ~best_ms)))

(* gh-ocannl-1110: the caller's abandonment rule, decided once, as soon as the search has
   [beam_width] admitted timings. Checked as the NEXT attempt starts, so every candidate already
   timed has been admitted (the exit sweep owns it) and none is cut short. *)
let check_abandon_state ~abandon ~(cfg : search_settings) (ctrl : search_control)
    (timings : timing_counts) ~trajectory_steps =
  match abandon with
  | Some rule when (not ctrl.abandon_decided) && timings.n_timed >= cfg.beam_width -> (
      ctrl.abandon_decided <- true;
      match abandon_verdict rule ~k:cfg.beam_width ~steps:trajectory_steps with
      | Some ab -> raise (Abandon_now ab)
      | None -> ())
  | Some _ | None -> ()

(* Phase 3 (driver-free): seed enumeration, model pre-filtering, seeded-plan menu, seed hopeless-cut
   reference, and the crown cache store (G13 stage d, AT-5 step 8). *)
type seed_menu_inputs = {
  sm_cfg : search_settings;
  sm_facts : Ir.Backend_intf.backend_facts;
  sm_capabilities : Ir.Backend_intf.codegen_capabilities;
  sm_is_gpu : bool;
  sm_is_cpu : bool;
  sm_limits : Ir.Backend_intf.hardware_limits;
  sm_accum_prec : Ir.Ops.prec -> Ir.Ops.prec;
  sm_static_indices : Idx.static_symbol list;
  sm_base_opt : LL.optimized;
  sm_declines : (Outcome.rejection_key, decline_acc) Hashtbl.Poly.t;
  sm_seeds : seed_counts;
}

type seed_enumeration = {
  se_seeded_singles_plan : seeded_plan option;
  se_coarse_plan : Sched.segmentation;
  se_coarse_pre : (seg_key * LL.optimized) list;
  se_fiss_sketch_entries : (seg_key * sketch_params list) list;
  se_fine_plan : Sched.segmentation;
  se_fine_all_entries : (seg_key * sketch_params list) list;
  se_fine_pre : (seg_key * LL.optimized) list;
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

let plan_of_seeds (se : seed_enumeration) ~fine =
  if fine then se.se_fine_plan else se.se_coarse_plan

(* The model pre-filter of the sketch seeding (gh-ocannl-491 task 3): rank each candidate family
   (the whole-routine sketches; each fission segment's sketches) with the roofline model and keep
   the best [keep_fraction] of the scored candidates before any compilation or timing. Only
   candidates the model fully covers are droppable — a candidate without model coverage (opaque
   code, a schedule the model cannot apply, missing envelope constants) is always kept, only
   measured — so the pre-filter never precludes a measured result and its outcome is independent of
   enumeration order. Presets, saved schedules and the baseline are never pruned. A candidate its
   builder refuses typed ([Sketch_families.refuse], gh-ocannl-1390) is dropped here as the decline
   its compile would have been, under the same cause in the census (gh-ocannl-1437): the pre-filter
   builds outside the candidates' failure boundary, where the refusal used to end the search. An
   untyped raise is a builder bug and still propagates. *)
let model_prefilter_params (inputs : seed_menu_inputs) ~seg_opt ~family params =
  if Float.(inputs.sm_cfg.keep_fraction >= 1.) || List.length params <= 1 then params
  else
    let scored =
      List.filter_map params ~f:(fun p ->
          match Sketch_families.sketch_schedule ~accum_prec:inputs.sm_accum_prec ~p seg_opt with
          | Error cause when not (Outcome.uncontainable Outcome.Transform cause) ->
              logf "model pre-filter (%s): %s refused by its builder, declined: %s" family
                (spec_label (Whole (W_sketch p))) (Outcome.detail_of_cause cause);
              record_decline inputs.sm_declines
                {
                  Outcome.phase = Outcome.Transform;
                  cause;
                  execution_effect = Outcome.No_device_writes;
                };
              None
          | Error cause -> raise (Outcome.Cause_at (Outcome.Transform, cause))
          | Ok sched ->
              Some
                ( p,
                  Autotune_replay.model_score ~static_indices:inputs.sm_static_indices
                    ~limits:inputs.sm_limits seg_opt sched ))
    in
    inputs.sm_seeds.n_model_scored <-
      inputs.sm_seeds.n_model_scored + List.count scored ~f:(fun (_, s) -> Option.is_some s);
    let kept = model_prefilter ~keep_fraction:inputs.sm_cfg.keep_fraction scored in
    List.iter scored ~f:(fun ((p, s) as entry) ->
        if not (List.mem kept entry ~equal:phys_equal) then (
          inputs.sm_seeds.n_model_pruned <- inputs.sm_seeds.n_model_pruned + 1;
          logf "model prune (%s, keep %.2f): %s scored %.3e s" family inputs.sm_cfg.keep_fraction
            (spec_label (Whole (W_sketch p))) (Option.value_exn s)));
    List.map kept ~f:fst

(* Per-segment pre-filtering: each segment's sketches are their own family — cross-segment scores
   are incomparable (different code volumes), and the singles below are also ranked per segment by
   the recombination step. *)
let prefilter_entries (inputs : seed_menu_inputs) ~tag entries =
  List.map entries ~f:(fun (key, pre, ps) ->
      (key, model_prefilter_params inputs ~seg_opt:pre ~family:(tag ^ seg_key_tag key) ps))

(* The seeded singles' menu on [plan] -- the running seeded plan once the split sweep has run
   (gh-ocannl-1697), whose segmentation a split it joined can have changed. *)
let seeded_menu (inputs : seed_menu_inputs) (plan : seeded_plan) =
  let seeds =
    Autotune_replay.seeded_single_seeds
      ~scatter_packets:(Sched.scatter_packets_enabled ~facts:inputs.sm_facts)
      ~capabilities:inputs.sm_capabilities ~is_gpu:inputs.sm_is_gpu ~is_cpu:inputs.sm_is_cpu
      ~limits:inputs.sm_limits ~static_indices:inputs.sm_static_indices plan inputs.sm_base_opt
  in
  ( prefilter_entries inputs ~tag:"seeded segment " seeds,
    List.map seeds ~f:(fun (key, pre, _) -> (key, pre)) )

let enumerate_seeds (inputs : seed_menu_inputs) ~(seeded_plan_value : seeded_plan option Lazy.t) :
    seed_enumeration =
  (* The search's seeds for each lowering it seeds ({!search_seeding}, gh-ocannl-1490): the family
     seeds, then the coalesced layout's branch beside them (gh-ocannl-1165) — prepared from the same
     lowering, its candidates' schedules carry their structural [Coalesce] prefix. *)
  let seeding =
    Autotune_replay.search_seeding
      ~scatter_packets:(Sched.scatter_packets_enabled ~facts:inputs.sm_facts)
      ~capabilities:inputs.sm_capabilities ~is_gpu:inputs.sm_is_gpu ~is_cpu:inputs.sm_is_cpu
      ~limits:inputs.sm_limits ~static_indices:inputs.sm_static_indices inputs.sm_base_opt
  in
  let block_size_presets mk =
    mk None
    ::
    (if inputs.sm_is_gpu then List.map inputs.sm_cfg.seed_block_sizes ~f:(fun bs -> mk (Some bs))
     else [])
  in
  let sketch_params =
    model_prefilter_params inputs ~seg_opt:inputs.sm_base_opt ~family:"whole-routine"
      seeding.ss_whole
  in
  inputs.sm_seeds.n_sketch_candidates <- List.length sketch_params;
  inputs.sm_seeds.n_epilogue_sketch_candidates <-
    List.count sketch_params ~f:(fun p -> p.sk_epilogue);
  (* gh-ocannl-1664: where the seeded plan has a segmentation of its own, the per-segment singles
     are timed inside it (config [autotune_seeded_singles]): each single is the plan with one
     segment code's choice swapped for a sketch, over the plan's own segments, whose seeds are
     enumerated there. Its time is then the plan's own basis, about the incumbent's, where a single
     around presets reads several times the composite it would join (131-144 ms around an 18 ms plan
     on gpt2_mini_train/HIP, gh-ocannl-1528) and is comparable only with its key's other singles.
     Those singles -- coarse and fine, bare or staffed -- are not seeded then: the plan's
     segmentation already took the finer pieces where more of them seed (gh-ocannl-1413). *)
  let se_seeded_singles_plan =
    if not inputs.sm_cfg.seeded_singles then None
    else
      match Lazy.force seeded_plan_value with
      | Some ({ sp_segments = Some _; _ } as plan) -> Some plan
      | Some { sp_segments = None; _ } | None -> None
  in
  let seeded_sweep = Option.is_some se_seeded_singles_plan in
  (* Per-fission-segment sketch seeds (the [F_sketch] flavor): heavily fissioned graphs tune per
     segment, where the whole-routine sketches never apply. Enumerate the fission segmentation once,
     on the base lowering with the same pipeline settings the candidate transform uses
     ([preset_sched]'s defaults), and detect a matmul site per keyed segment ({!keyed_segments}):
     the candidates replay this segmentation and find their segments in it by position
     (gh-ocannl-1243). Enumerated in [seeding] above. *)
  let se_coarse_plan, coarse_entries =
    if seeded_sweep then (seeding.ss_coarse_plan, [])
    else (seeding.ss_coarse_plan, seeding.ss_coarse)
  in
  (* Each coarse key's pre-schedule segment, which the staffed sweep weighs its key by. *)
  let se_coarse_pre = List.map coarse_entries ~f:(fun (key, pre, _) -> (key, pre)) in
  let se_fiss_sketch_entries = prefilter_entries inputs ~tag:"segment " coarse_entries in
  (* The finer ([arity_cuts]) segmentation (gh-ocannl-574): cutting apart a companion that cannot
     follow its site's full arity — the lm_head's max-logits reduction and that reduction's
     initialization nest — frees the site's kernel to seed at full arity, where the shared segment's
     every seed declines on companion coverage. GPU-only: the constraint the cut relieves is the GPU
     sketches' kernel-global launch geometry. Only segments whose digest is {e new} versus the
     coarse segmentation seed singles — an unchanged segment's parameters are already timed by its
     coarse single, and the extra cuts elsewhere in a fine twin could only add launches — but the
     full fine key list is kept so the fine recombination below can staff unchanged segments from
     coarse-timed bests. A segment the finer cuts leave unchanged keeps its first unit and its
     digest, so its key is the coarse one. *)
  let se_fine_plan, se_fine_all_entries, se_fine_pre =
    (* Empty off GPU, and when the finer mode cut nothing new: the coarse seeds cover every
       segment. *)
    ( seeding.ss_fine_plan,
      (if seeded_sweep then [] else prefilter_entries inputs ~tag:"fine segment " seeding.ss_fine),
      List.map seeding.ss_fine ~f:(fun (key, pre, _) -> (key, pre)) )
  in
  let se_fine_new_entries =
    List.filter se_fine_all_entries ~f:(fun (k, _) ->
        List.exists seeding.ss_fine_new ~f:(fun (k', _, _) -> equal_seg_key k k'))
  in
  let se_coarse_single_specs, fine_single_specs =
    (* Single-segment specs: each parameter set of each keyed segment is proposed alone, every other
       segment falling back to its default preset (an absent key degrades to the preset in the
       transform closure). Any zipping of segments' seeds into shared combos — index pairing, or
       pinning the other segments to their first set — lets one segment's invalid seed mask another
       segment's seeds from ever being timed (observed on cifar_conv: the fc matmul's invalid
       packrest-grid seed masked the conv segments' row-block seed; and a segment's FIRST seed can
       itself be the invalid one, e.g. GPU conv seeds with a companion tail). Cross-segment
       combination is recovered below by recombining each segment's best-timed single into one
       composite candidate. *)
    let singles ~plan ~fine entries =
      List.concat_map entries ~f:(fun (key, ps) ->
          List.map ps ~f:(fun p ->
              Fiss (F_sketch { plan; entries = [ (key, p) ]; staff = []; fine })))
    in
    ( singles ~plan:se_coarse_plan ~fine:false se_fiss_sketch_entries,
      singles ~plan:se_fine_plan ~fine:true se_fine_new_entries )
  in
  inputs.sm_seeds.n_fiss_sketch_candidates <-
    List.length se_coarse_single_specs + List.length fine_single_specs;
  (* Split-reduce seeds (gh-ocannl-484 task 3), detected on the base lowering — the prelude applies
     whole-routine, so no segment enumeration is needed first — and proposed as single-site
     candidates over a few [num_blocks] values (the tunable of the family; [2*b <= extent] keeps
     chunks at least two elements, below which the split is all combine overhead). On GPU the block
     loop is the bulk of pass 1's launch parallelism at these low-output sites, so the sweep leans
     larger; the CPU pool saturates at core counts. Multi-site combination is recovered below by
     recombining the best-timed singles. *)
  let sr_ranked =
    if inputs.sm_is_gpu || inputs.sm_is_cpu then
      Autotune_sites.split_reduce_sites ~static_indices:inputs.sm_static_indices inputs.sm_base_opt
    else []
  in
  let se_sr_sites = List.take sr_ranked inputs.sm_cfg.max_split_reduce_sites in
  (* The candidate-volume cap binding is an eviction, not a judgement about the site: it was
     reachable and ranked, and lost only to the cap. Record each evicted site in the decline census
     — the gh-ocannl-541 blind spot was exactly a previously-seeded site silently dropping out of
     the proposal set when newly-reachable sites filled the cap. *)
  List.iter (List.drop sr_ranked inputs.sm_cfg.max_split_reduce_sites) ~f:(fun s ->
      let detail =
        Stdlib.Format.asprintf
          "site %a red%d out%d cost%d%s%s evicted by autotune_split_reduce_max_sites=%d"
          Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name s.sr_target) s.sr_red s.sr_out s.sr_cost
          (match List.length s.sr_swaps with 0 -> "" | n -> Printf.sprintf " swap%d" n)
          (if Option.is_some s.sr_coalesce then " coalesced" else "")
          inputs.sm_cfg.max_split_reduce_sites
      in
      logf "split_reduce: %s" detail;
      record_decline inputs.sm_declines
        {
          Outcome.phase = Outcome.Transform;
          cause = Outcome.Seed_evicted { family = "split_reduce"; detail };
          execution_effect = Outcome.No_device_writes;
        });
  let se_sr_num_blocks = if inputs.sm_is_gpu then gpu_split_blocks else [ 8; 32; 128 ] in
  (* gh-ocannl-1697: with the seeded sweep, the split singles are the seeded plan's own
     ([F_resplit], the seeded split sweep below), so none is timed around presets. *)
  let se_sr_specs =
    if seeded_sweep then []
    else
      List.concat_map se_sr_sites ~f:(fun s ->
          List.filter_map se_sr_num_blocks ~f:(fun b ->
              if 2 * b <= s.sr_red then Some (Fiss (F_split { sites = [ (s, b) ]; staff = [] }))
              else None))
  in
  inputs.sm_seeds.n_split_reduce_candidates <- List.length se_sr_specs;
  (* gh-ocannl-1388: the untuned plan the recipes ship ({!seeded_default}), seeded FIRST: wherever
     the search stops after its first timing, or refuses every later window, it crowns that step, so
     tuned is never worse than untuned by construction. Absent where the plan is the default
     pipeline (no seed, split or sink; another backend), which the [config_thresholds] preset seed
     reproduces, so those searches keep their candidate order. *)
  let se_seeded_specs =
    match Lazy.force seeded_plan_value with None -> [] | Some plan -> [ Fiss (F_seeded plan) ]
  in
  (* gh-ocannl-1138: with staffed singles the coarse singles are not seeded as a list but swept key
     by key against the running composite (below), where the list would time them: after the
     whole-routine sketches, before the fine singles. The seeded sweep replaces that sweep with the
     seeded plan's. *)
  let staffed = inputs.sm_cfg.staffed_singles in
  let se_pre_sweep_specs =
    se_seeded_specs
    @ block_size_presets (fun block_size -> Whole (W_preset { block_size }))
    @ (if inputs.sm_is_gpu || inputs.sm_is_cpu then
         (* Each fissioned preset is seeded plain and privatized (the latter dedups away by digest
            when no accumulator is eligible). The [config_thresholds] seeds reproduce the untuned
            default pipeline exactly (plus its privatized variant), so the winner is never worse
            than not tuning — the aggressive ungated presets can all lose to it on
            launch-overhead-bound workloads. *)
         List.concat_map [ false; true ] ~f:(fun privatize ->
             Fiss (F_preset { block_size = None; privatize; config_thresholds = true })
             :: block_size_presets (fun block_size ->
                 Fiss (F_preset { block_size; privatize; config_thresholds = false })))
       else [])
    @ List.map sketch_params ~f:(fun p -> Whole (W_sketch p))
  in
  let se_post_sweep_specs = if staffed then [] else fine_single_specs @ se_sr_specs in
  let se_total_candidates =
    List.length se_pre_sweep_specs
    + (if staffed then 0 else List.length se_coarse_single_specs)
    + List.length se_post_sweep_specs
  in
  {
    se_seeded_singles_plan;
    se_coarse_plan;
    se_coarse_pre;
    se_fiss_sketch_entries;
    se_fine_plan;
    se_fine_all_entries;
    se_fine_pre;
    se_fine_new_entries;
    se_sr_sites;
    se_sr_num_blocks;
    se_sr_specs;
    se_seeded_specs;
    se_coarse_single_specs;
    se_pre_sweep_specs;
    se_post_sweep_specs;
    se_total_candidates;
  }

(* gh-ocannl-1527: what a seed's reading is ranked against, for its window's hopeless cut. A
   whole-routine seed -- a preset, or a sketch applied to the whole routine -- feeds only the beam:
   with rounds to run every one of its [beam_width] entries is expanded, so once it is full its
   slowest entry is the reference (a reading over it enters nothing); with none to run, only its
   head is ever read. A per-segment single feeds its key's ranking instead -- the recombination's
   per-key minimum and the playoff's near-ties, at the playoff margin -- timed around a backdrop
   that can be ten times the composite it joins (gh-ocannl-1166), so against the search's best every
   single would look hopeless while its rank among its key's singles is the very thing it measures:
   singles, composites and the floors are timed in full. *)
let seed_hopeless_against_state ~(cfg : search_settings) ~default_candidate_label
    ~(beam : unit -> ('a * float) list) spec () =
  match spec with
  | (Whole (W_preset _ | W_sketch _) | Fiss (F_preset _))
    when not (is_budget_floor ~default_candidate_label spec) ->
      let beam = beam () in
      if cfg.rounds = 0 then Option.map (List.hd beam) ~f:snd
      else if List.length beam >= cfg.beam_width then Option.map (List.last beam) ~f:snd
      else None
  | Whole (W_preset _ | W_sketch _ | W_saved _)
  | Fiss
      ( F_preset _ | F_saved _ | F_sketch _ | F_split _ | F_split_saved _ | F_seeded _ | F_swap _
      | F_resplit _ ) ->
      None

(* Crown cache store (driver-free): checks the settings guard unconditionally, skips storage on
   unmeasured-floor / nothing-timed / uncacheable-refusal paths, and either returns [Some entry] for
   pinned-crown validation ([publish_pin]) or stores directly via [SC.store ~dir:cache_dir].
   [cache_dir] stays a bare labelled parameter so [test/operations/cache_dir_ignores] tracks its
   forwarding without loosening the scan. *)
let store_crown_cache ~cache_dir ~(settings_guard : SC.settings_guard) ~use_cache ~pinning
    ~(regime : SC.regime) ~base_digest ~key ~facts ~search_shape ~floor_unmeasured ~nothing_timed
    ~(best_form : (form * SC.final_identity) option) ~best_ms ~best_spread ~trajectory_steps
    ~(baseline : baseline_summary) ~(digests : digest_tables) ~(timings : timing_counts)
    ~(control : search_control) ~(beam_finals : beam_finals_state) : SC.entry option =
  (* gh-ocannl-2919: refuse before storing or pinning if any tracked regime-affecting setting
     changed (including A -> B -> A) since this operation started. *)
  SC.check_settings_guard settings_guard;
  if not use_cache then None
  else if floor_unmeasured then (
    logf
      "the budget cut the search before it measured the untuned default: storing no cache entry \
       (gh-ocannl-1409)";
    None)
  else if nothing_timed then (
    logf "nothing was timed: storing no cache entry (gh-ocannl-532)";
    None)
  else if
    (not pinning)
    && not
         (search_measurements_cacheable ~nothing_timed
            ~timings_contended:timings.n_timings_contended)
  then (
    logf "%d timing window(s) were refused as unusable: storing no cache entry"
      timings.n_timings_contended;
    None)
  else (
    (* gh-ocannl-2797: a pin directory keeps the crown of a search whose other windows were refused:
       the crown was timed in an admitted window, and what the pin promises is that every later call
       ships it, not that its search was clean. An ordinary cache must not hold such an entry, which
       is why the directory never doubles as one. *)
    if pinning && timings.n_timings_contended > 0 then
      logf "%d timing window(s) were refused as unusable: pinning the crown anyway"
        timings.n_timings_contended;
    let form, final_identity = Option.value_exn best_form ~message:timed_winner_exists in
    let saved, segments =
      match form with
      | Whole_saved saved -> (saved, None)
      | Fiss_saved segs -> ([], Some segs)
      | Split_saved (prelude, segs) -> (prelude, Some segs)
    in
    let entry =
      {
        SC.version = SC.Version.number SC.entry_version;
        backend = SC.regime_backend regime;
        numerics = SC.regime_numerics regime;
        codegen = SC.regime_codegen regime;
        objective = SC.regime_objective regime;
        source_digest = base_digest;
        saved;
        segments;
        final_identity;
        best_ms;
        baseline_ms = baseline.bl_ms;
        (* gh-ocannl-579: a measurement of the program, stored like the two above so the flip
           chain's profitability term reads the same evidence on a warm cache as on the cold run
           that measured it. Absent when nothing tensorized was timed. *)
        mma_best_ms =
          (if Float.is_finite timings.best_mma_ms then Some timings.best_mma_ms else None);
        best_spread;
        default_ms = default_ms digests;
        default_fingerprint =
          Option.map (default_ms digests) ~f:(fun _ -> Sched.default_schedule_fingerprint ~facts);
        best_steps =
          Some { SC.search_shape = Lazy.force search_shape; steps = List.rev trajectory_steps };
        budget_cut = control.budget_was_cut;
        (* gh-ocannl-1725: what explains [best_ms] against the other readings above, so the replay
           can explain it too. *)
        finals =
          Some
            {
              SC.outcome = beam_finals.beam_finals_outcome;
              contenders = beam_finals.finals_record;
              playoff_extra = beam_finals.playoff_extra;
            };
        (* gh-ocannl-2797: nonzero only in a pin directory, the one store that keeps a search with
           refused windows. *)
        refusals =
          (if timings.n_timings_contended > 0 then
             Some
               {
                 SC.refused = timings.n_timings_contended;
                 unbatched = timings.n_timings_unbatched;
                 unreadable = timings.n_timings_unreadable;
               }
           else None);
      }
    in
    if pinning then Some entry
    else (
      SC.store ~dir:cache_dir ~key entry;
      None))

(* Phase 4 (driver-free): finals budget predicates and contender label lookup (G13 stage e, AT-5
   step 8). *)
let finals_stop_state ~(cfg : search_settings) ~(inst : call_instrumentation) () =
  match cfg.budget with Some b -> Float.(budget_clock inst > b) | None -> false

let budget_allows_finals_state ~(cfg : search_settings) ~(inst : call_instrumentation)
    (ctrl : search_control) =
  match cfg.budget with
  | None -> true
  | Some b -> (not ctrl.budget_spent) && Float.(budget_clock inst +. projected_compile_s inst <= b)

(* A finals contender for a schedule [spec] whose window timed [digest] when known: its windows run
   under the label that digest was admitted under, else the spec's own. *)
let finals_contender_state (digests : digest_tables) spec digest =
  let label =
    Option.value
      (Option.bind digest ~f:(Hashtbl.find digests.label_by_digest))
      ~default:(spec_label spec)
  in
  (label, spec, digest)

(* Phase 5 (driver-free): sweep results snapshot, key ordering, seeded cut bar, and seeded-plan
   start choice (G13 stage e, AT-5 step 8). *)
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

let without_seg_key key choices = List.filter choices ~f:(fun (k, _) -> not (equal_seg_key k key))

(* The order a sweep decides its keys in. Heaviest key first: its weight is its segment count times
   the roofline score of its best-scored sketch, so the keys whose geometries differ most, whose
   gaps can absorb a noisy backdrop, are decided first, and the near-tie keys last, in the smallest
   backdrop. A key the model cannot score keeps its enumeration order, after the scored ones. [what]
   names the keys in the log. *)
let heaviest_first_entries ~accum_prec ~static_indices ~limits ~pre_of ~what entries =
  let weighed =
    List.map entries ~f:(fun ((key, ps) as entry) ->
        let weight =
          Option.bind (List.Assoc.find pre_of ~equal:equal_seg_key key) ~f:(fun pre ->
              (* A sketch that does not construct here is left unscored, as the candidate compile
                 would decline it. *)
              List.filter_map ps ~f:(fun p ->
                  match Sketch_families.sketch_schedule ~accum_prec ~p pre with
                  | Error _ -> None
                  | Ok sched -> Autotune_replay.model_score ~static_indices ~limits pre sched)
              |> List.min_elt ~compare:Float.compare
              |> Option.map ~f:(fun s -> Float.of_int (List.length key.key_units) *. s))
        in
        logf "staffed: %s %s weighs %s" what (seg_key_tag key)
          (Option.value_map weight ~default:"unscored" ~f:(Printf.sprintf "%.6e"));
        (entry, weight))
  in
  let scored, unscored = List.partition_tf weighed ~f:(fun (_, w) -> Option.is_some w) in
  List.map
    (List.stable_sort scored ~compare:(fun (_, a) (_, b) -> Option.compare Float.compare b a)
    @ unscored)
    ~f:fst

(* gh-ocannl-1697: what a seeded single's reading must undercut to matter, given the running seeded
   composite's reading [running_ms] -- the window's hopeless reference. A single joins only by
   reading faster than the running composite, and otherwise it feeds only the beam: with rounds to
   run, a full beam's slowest entry is the bar (a reading over it enters nothing, as for a
   whole-routine seed); with none, the beam finals' too -- a reading within [finals_margin] of the
   head and among the beam's [beam_width] fastest is re-timed beside it ({!finals_contenders}), so
   the bar is the head over that margin, or the full beam's slowest entry where that is lower. The
   reference is the larger of the two bars, and [None] -- a window timed in full -- while either is
   unknown. *)
let seeded_cut_reference_state ~(cfg : search_settings) ~seeded_cut_on ~(beam : ('a * float) list)
    running_ms =
  if not seeded_cut_on then None
  else
    Option.bind running_ms ~f:(fun running ->
        let full = List.length beam >= cfg.beam_width in
        let slowest () = Option.map (List.last beam) ~f:snd in
        let beam_bar =
          if cfg.rounds = 0 then
            Option.map (List.hd beam) ~f:(fun (_, head) ->
                let finals =
                  if Float.(cfg.finals_margin > 0.) then head *. (1. +. cfg.finals_margin) else head
                in
                match slowest () with
                | Some last when full -> Float.min finals last
                | Some _ | None -> finals)
          else if full then slowest ()
          else None
        in
        Option.map beam_bar ~f:(Float.max running))

(* The seeded plan's choice for a key: its decision rule ({!seeded_params}, probed and validated as
   {!seeded_decisions} does) applied to the key's own segment. The plan's recorded decisions cannot
   be matched to the keys: they were taken on the split routine, under the untuned pipeline's
   segmentation without the search's zero fold, so a recorded digest equals no key's (on
   gpt2_mini/CUDA the composite started empty), and two keys of one structure but different
   placements would share a digest's decision (Codex P2 on PR #1215). The rule is the plan's whole
   gate ({!seeded_segment_params}: a threshold, or gh-ocannl-1253's ranked [auto]); where it seeds
   nothing ([gpu_default_sketch_min_reduction=0], another backend) no key has a start. *)
let seeded_choice_of ~(seeded_plan_value : seeded_plan option Lazy.t) ~pre_of key =
  Option.bind (Lazy.force seeded_plan_value) ~f:(fun plan ->
      Option.bind plan.sp_start ~f:(fun start ->
          Option.bind (List.Assoc.find pre_of ~equal:equal_seg_key key) ~f:(fun pre ->
              Option.map (start.decide pre) ~f:(fun p -> (key, p)))))

(* Phase 6 (driver-free): recombination best-single selection, composite spec builder, and playoff
   contender selection (G13 stage e, AT-5 step 8). *)
let best_single_for_state (fs : fiss_sketch_state) ~fine_ok key =
  List.filter fs.fiss_single_results ~f:(fun (k, fine, _) ->
      equal_seg_key k key && (fine_ok || not fine))
  |> List.min_elt ~compare:(fun (_, _, (_, a)) (_, _, (_, b)) -> Float.compare a b)
  |> Option.map ~f:(fun (_, _, (p, _)) -> (key, p))

let composite_spec (seeds : seed_enumeration) ~fine entries =
  Fiss (F_sketch { plan = plan_of_seeds seeds ~fine; entries; staff = []; fine })

let playoff_contenders_state ~(cfg : search_settings) (fs : fiss_sketch_state) ~fine_ok ~current key
    =
  let singles =
    List.filter_map fs.fiss_single_results ~f:(fun (k, fine, (p, ms)) ->
        if equal_seg_key k key && (fine_ok || not fine) then Some (p, ms) else None)
    |> List.sort ~compare:(fun (_, a) (_, b) -> Float.compare a b)
  in
  match singles with
  | [] -> []
  | (_, best_ms) :: _ ->
      List.fold singles ~init:[] ~f:(fun acc (p, ms) ->
          if
            Float.(ms <= best_ms *. (1. +. cfg.playoff_margin))
            && (not (Poly.equal p current))
            && not (List.mem acc p ~equal:Poly.equal)
          then p :: acc
          else acc)
      |> List.rev
      |> Fn.flip List.take cfg.playoff_width

(* How a search's end restores its lineage (gh-ocannl-1621): [settle] is set once the search has
   taken its snapshot, and [with_timing_state_restored] calls it on the way out of the call. *)
type timing_state = { mutable settle : (after_exn:bool -> unit) option }

(* The search leaves every buffer it found as it found it, however it ends: completed, budget-cut,
   abandoned ([Search_abandoned]) or failed -- unless the lineage is poisoned, which is unusable by
   contract and which a search can return over (a contained candidate failure on a [timing_ctx]). So
   the next search of the lineage -- the other arm and the flips of [Train.tune_placements], whose
   lineages share these buffers -- starts from the caller's values, and a search without a
   [timing_ctx] does not train the caller's context. After an exception the restore is best effort:
   never after a process-fatal exception, and a failure of the restore itself is logged, never
   raised over the exception being propagated. *)
let with_timing_state_restored f =
  let state = { settle = None } in
  match f state with
  | result ->
      Option.iter state.settle ~f:(fun settle -> settle ~after_exn:false);
      result
  | exception exn when not (process_fatal_exn exn) ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Option.iter state.settle ~f:(fun settle -> settle ~after_exn:true);
      Stdlib.Printexc.raise_with_backtrace exn backtrace

(* How one candidate attempt of a search ended. [Timed]: admitted, at that time. The rest are not
   ranked; the staffed sweep (gh-ocannl-1138) tells two of them apart. [Dedup]: deduplicated before
   codegen, with the time its twin was admitted at, if it was. [Declined]: refused by its compile,
   or by a run that wrote nothing, so it is retried without its staff. [Unranked]: anything else --
   not attempted, pruned, not dispatched, hopeless, stopped, or a refused window. *)
type 'a attempt = Timed of ('a * float) | Dedup of float option | Declined | Unranked

let timed_of = function Timed r -> Some r | Dedup _ | Declined | Unranked -> None
