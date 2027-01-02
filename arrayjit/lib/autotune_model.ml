open Base
open Autotune_types

(* Config_key_scan follows includes to the settings the model reads. The signature keeps these
   dependencies local to the implementation. *)
include Sketch_families
include Autotune_timing
include Autotune_ranking
include Autotune_spec
include Autotune_replay
include Autotune_placement
include Autotune_seeded
module Sched = Ir.Schedule
module Sspace = Ir.Schedule_space
module LL = Ir.Low_level
module Outcome = Ir.Schedule_outcome
module CM = Ir.Cost_model

module Model_untimed = struct
  open Autotune_ranking.Ranking_untimed [@@alert "-untimed_limits"]
  open Autotune_seeded.Seeded_untimed [@@alert "-untimed_limits"]

  (* gh-ocannl-1780: [model_default]'s selection for one computation, up to the compile it hands
     [sel_transforms] to, under [target] -- the context's own for [model_default], a stand-in's for
     {!model_pick}. [None] where it ranks nothing (no envelope constants, or the default annotator
     off). The selection itself runs in [sel_transforms], on whatever lowering it is handed; the
     placement pre-search (config [model_default_placements]) has already run. [admit] narrows the
     leaves {!model_admits} lets compete. *)
  let model_selection_of ~admit ~target ~static_indices ~placement_surface ~selection_input =
    let facts = target.mt_facts in
    let is_gpu = Ir.Backend_intf.binds_hardware_grid facts
    and is_cpu = Ir.Backend_intf.renders_on_host_pool facts in
    let limits = target.mt_limits in
    let capabilities = target.mt_capabilities in
    let accum_prec = capabilities.Ir.Backend_intf.accum_prec in
    let peak_flops, peak_memory_bandwidth = envelope ~limits in
    if
      (Option.is_none peak_flops && Option.is_none peak_memory_bandwidth)
      || not (Sched.automatic_schedule_active ~facts)
    then None
    else
      let choice = ref no_selection in
      (* Whether the segments the compile actually received came from a model pick rather than the
         default pipeline — the condition for the compile-level fallback below to have anywhere to
         fall back to. *)
      let applied_pick = ref false in
      (* Counters and scoring helpers at [model_default] scope rather than per-compile: the
         placement pre-search (config [model_default_placements]) scores hermetic lowerings before
         any compile runs, and its work accumulates into the same reported totals as the in-compile
         selection. *)
      let n_scored = ref 0 and n_skipped = ref 0 and n_rejected = ref 0 and n_excluded = ref 0 in
      (* Candidates rank by the ranking score (gh-ocannl-1253), which charges operand re-reads once
         the working set leaves the cache — under [analyze]'s distinct-cell roofline an untiled
         contraction scores at the family's floor and no sketch can win. The family search's bound
         below stays [completion_floor]'s roofline: the ranking score is never below [analyze]'s, so
         it is never below the bound, and fathoming stays sound. *)
      let score opts =
        match segments_ranking ~capabilities ~peak_flops ~peak_memory_bandwidth ~limits opts with
        | Some (rank, _bound) ->
            Int.incr n_scored;
            Some rank
        | None ->
            Int.incr n_skipped;
            None
      in
      (* The model must rank the best viable schedule, not crown an invalid argmin and fall all the
         way back to default. The validator is typed, so only an expected schedule rejection is
         excluded; compiler assertions and other failures still escape. *)
      let score_valid opts =
        match validate_segments_result ~fork_join:is_cpu ~limits opts with
        | Ok opts -> score opts
        | Error _ ->
            Int.incr n_rejected;
            None
      in
      let seeding_here = lazy (model_seeding ~facts ~limits) in
      (* gh-ocannl-1253, gh-ocannl-2506: the model keeps the untuned plan as the incumbent unless a
         candidate strictly beats it. [seeds_untuned_default] (CUDA/HIP) adds sketch seeding;
         [sinks_untuned_reductions] and [splits_untuned_reductions] (CUDA/HIP/Metal) sink and split
         long reductions before mapping. *)
      let untuned_here = lazy (model_untuned_plan ~facts ~limits) in
      (* [model_admits] applies the numerics gate under [seeds_untuned_default] (CUDA/HIP
         sketch-seeding). An unseeded Metal incumbent (sink/split only) keeps the same candidate
         family as the plain preset. *)
      let coalesced = model_ranks_coalesced ~limits in
      let admits p = admit p && model_admits ~coalesced ~seeding:(Lazy.force seeding_here) p in
      (* gh-ocannl-1477: under seeding, a walk's threshold is the seeded plan's own sketch on the
         searched program, scored as its leaves are ({!model_seeded_anchors}), where it is below the
         incumbent: a leaf that only ties the seeded geometry never displaces the seeded plan, while
         one the score separates from it (a memory leg past the cache, say) still can. Placement
         leaves reuse [select], so they are anchored too. Returns the walk's threshold on [prog] and
         the anchor setting it: the lower of [incumbent] and the best-scoring of the seeded plan's
         own sketches that apply to [prog] ([seeded], the plan's record for the units [prog]
         covers). *)
      let anchored ~seeded ~incumbent prog =
        List.fold (model_seeded_anchors ~limits ~accum_prec ~static_indices ~seeded prog)
          ~init:(incumbent, None) ~f:(fun ((threshold, best) as acc) (p, segs) ->
            match score segs with
            | Some a ->
                logf
                  "model_default: anchored at the seeded sketch %s (rank %.6f ms, incumbent %.6f \
                   ms)"
                  (sketch_params_label p) (a *. 1e3) (incumbent *. 1e3);
                let best =
                  match best with Some (_, b) when Float.(b <= a) -> best | _ -> Some (p, a)
                in
                (Float.min threshold a, best)
            | None -> acc)
      in
      (* [model_family_search] with the default as incumbent, logging its ledger; a leaf [admits]
         refuses, by the caller's word or the model's own policy, is excluded before it is
         scheduled. Returns the first leaf strictly better than [incumbent] (exact ties broken by
         operand loads, gh-ocannl-1254). *)
      let tree_search ~incumbent base_opt =
        (* Snapshot the caller-side counters so the log can split the driver's unscored leaves into
           compiler rejections vs genuine no-coverage — st_unscored alone would misclassify
           rejections as cost-model gaps in the phase-6 ledger. *)
        let r0 = !n_rejected and k0 = !n_skipped and e0 = !n_excluded in
        match
          model_family_search
            ~on_rejected:(fun () -> Int.incr n_rejected)
            ~admit:admits
            ~on_excluded:(fun () -> Int.incr n_excluded)
            ~coalesced ~capabilities ~is_gpu ~is_cpu ~limits ~static_indices ~peak_flops
            ~peak_memory_bandwidth ~score:score_valid ~incumbent base_opt
        with
        | None -> None
        | Some (best, stats, fb) ->
            logf
              "model_default: family search: %d expanded, %d scored, %d unscored (%d rejected, %d \
               without coverage, %d not admitted), %d fathomed (bound %s), %d refuted, %d excluded"
              stats.Sspace.st_expanded stats.Sspace.st_scored stats.Sspace.st_unscored
              (!n_rejected - r0) (!n_skipped - k0) (!n_excluded - e0) stats.Sspace.st_fathomed
              (match fb with Some b -> Printf.sprintf "%.6f ms" (b *. 1e3) | None -> "n/a")
              stats.Sspace.st_refuted stats.Sspace.st_excluded;
            Some best
      in
      (* A per-segment substitution, as [tune]'s [F_sketch] candidates apply one: [plan] replayed,
         each keyed segment found by position (gh-ocannl-1243), the others on their kind's
         CONFIGURED preset (gh-ocannl-1512) -- what the incumbent ships, not the search's
         [min_parallel:1] one its segments were ranked against ({!model_segments}). The model times
         nothing: on GPU the search's preset can give a small segment a lane reduction, which
         reorders its sums, where the configured one keeps it serial -- under seeding, a result the
         seeded plan would not compute; on cc it would fan a tiny segment out over the pool, an
         overhead the score does not see. So a pick labeled [F_sketch[...]] is the search's
         candidate of that label up to the presets of the segments it leaves unsketched; the
         substituted pipeline is scored whole and must still strictly beat the incumbent. *)
      let preset seg = Ok (segment_preset ~presets:`Config ~is_gpu ~is_cpu ~limits seg) in
      let apply_fiss ~plan ~entries opt =
        let plan, schedule =
          sketch_replay ~static_indices
            ~sketch:(fun p seg -> sketch_schedule ~accum_prec ~p seg)
            plan entries
        in
        Result.map
          (tuner_replay_result
             ~scatter_packets:(Sched.scatter_packets_enabled ~facts)
             ~is_gpu ~limits ~plan ~schedule ~preset ~static_indices opt)
          ~f:(fun result -> result.Sched.scheduled)
      in
      (* Whether the applied seeded plan differs from the default pipeline, as [seeded_default]
         judges it: a plan that seeds, splits and sinks nothing IS the default pipeline, so a
         compilation failure of it is the default's and is not retried. *)
      let seeded_changed = ref false in
      (* The untuned plan's split prelude (gated by [splits_untuned_reductions], gh-ocannl-1325,
         gh-ocannl-2506); the program itself where the model does not start from an untuned plan
         with splits. The pick is applied to the compile's own lowering, as the [`Seeded] action's
         [seeded_apply] splits it: the nodes its transforms create (a fissioned segment's promoted
         locals) are placed in the state it returns, which is the one the compile links. *)
      let prelude opt =
        model_split_prelude ~facts ~static_indices ~untuned:(Lazy.force untuned_here) opt
      in
      (* The model-argmin pipeline choice for one lowering — label, roofline score (seconds), and
         the action reproducing it. Shared between the in-compile transform seam and the placement
         pre-search's leaf scoring (hermetic lowerings of decided placement vectors). *)
      let select (opt : LL.optimized) =
        (* The incumbent: both the anchor candidate and the fallback. *)
        match
          model_incumbent ~capabilities ~facts ~limits ~static_indices
            ~untuned:(Lazy.force untuned_here) opt
        with
        | Error cause ->
            logf "model_default: scoring declined (%s); using the default pipeline"
              (Outcome.detail_of_cause cause);
            ("default", None, `Default)
        | Ok (incumbent_label, incumbent_action, incumbent_scratch, incumbent_choice) -> (
            (* gh-ocannl-1477: what the incumbent plan seeded, by first unit. *)
            let seeded_record = incumbent_choice.sd_seeded in
            let default_score = score (LL.Scheduled.segments incumbent_scratch) in
            (* The candidates compete on the program the seeded plan starts from, its split prelude
               included, so a winner keeps the reductions the untuned compile splits. *)
            let base = prelude opt in
            match default_score with
            | None ->
                (* No coverage of the incumbent itself: nothing to honestly compare against. *)
                (incumbent_label, None, incumbent_action)
            | Some ds -> (
                (* Whole-routine sketch candidates. A candidate without coverage is skipped — it is
                   never picked over the default without a measured run ({!tune} covers that). *)
                log_seeding ~capabilities ~where:"model_default whole-routine" ~is_gpu ~is_cpu
                  ~limits base;
                (* The claiming family's tree (matmul or conv), twins included, searched with the
                   default as incumbent. *)
                let whole_best =
                  Option.join
                    (tree_search
                       ~incumbent:
                         (fst (anchored ~seeded:(List.map seeded_record ~f:snd) ~incumbent:ds base))
                       base)
                in
                let contenders =
                  match whole_best with
                  | Some (p, sc) -> [ (spec_label (Whole (W_sketch p)), sc, `Whole p) ]
                  | None -> []
                in
                (* Per-segment sketch substitution when the search's segmentation splits the routine
                   or exposes a new lowering (a covering GPU zero companion) for sketching
                   ({!model_segments}, gh-ocannl-1512). Mirrors [tune]'s [F_sketch] flavor: the
                   derived segmentation replayed, keyed segments found in it by position
                   (gh-ocannl-1243), a digest mismatch degrading to the configured preset. *)
                let fiss =
                  match
                    model_segments
                      ~scatter_packets:(Sched.scatter_packets_enabled ~facts)
                      ~is_gpu ~is_cpu ~limits ~static_indices base
                  with
                  | Error _ ->
                      Int.incr n_rejected;
                      None
                  | Ok None -> None
                  | Ok (Some (plan, keyed)) -> (
                      let decided =
                        List.filter_map keyed ~f:(fun (key, pre, post) ->
                            match score [ post ] with
                            | None -> None
                            | Some bs -> (
                                log_seeding ~capabilities
                                  ~where:("model_default segment " ^ seg_key_tag key)
                                  ~is_gpu ~is_cpu ~limits pre;
                                (* gh-ocannl-1687: the segment under its configured preset -- what
                                   the substitution ships if it leaves the segment unsketched --
                                   scored beside the search's. A sketch enters only by strictly
                                   beating the lower of the two; where the configured one has no
                                   score, the segment forms no strict entry: an unpriced alternative
                                   must not lower the bar. *)
                                let configured =
                                  Option.bind
                                    (configured_segment ~is_gpu ~is_cpu ~limits ~static_indices pre)
                                    ~f:(fun c -> score [ c ])
                                in
                                Option.iter configured ~f:(fun cs ->
                                    if Float.(cs < bs) then
                                      logf
                                        "model_default: segment %s priced at its configured preset \
                                         (%.6f ms, search preset %.6f ms)"
                                        (seg_key_tag key) (cs *. 1e3) (bs *. 1e3));
                                (* The segment's family tree searched with that price as incumbent,
                                   anchored at the seeded plan's own sketch on the segment under
                                   seeding (gh-ocannl-1477). *)
                                let threshold, anchor =
                                  anchored
                                    ~seeded:(seeded_record_for_key ~plan ~record:seeded_record key)
                                    ~incumbent:
                                      (Option.value_map configured ~default:bs ~f:(Float.min bs))
                                    pre
                                in
                                let strict =
                                  match configured with
                                  | None -> None
                                  | Some _ -> Option.join (tree_search ~incumbent:threshold pre)
                                in
                                match strict with
                                | Some (p, _s) -> Some (`Strict (key, p))
                                | None -> Option.map anchor ~f:(fun (p, _) -> `Anchor (key, p))))
                      in
                      (* A substitution only where some segment strictly improves on its anchor;
                         every other segment the seeded plan seeds keeps its seeded sketch (round 1
                         of staging#1332), so the contender is the seeded plan with strict
                         improvements, not those improvements over default presets. *)
                      let entries =
                        if
                          List.exists decided ~f:(function `Strict _ -> true | `Anchor _ -> false)
                        then List.map decided ~f:(function `Strict e | `Anchor e -> e)
                        else []
                      in
                      if List.is_empty entries then None
                      else
                        (* Score the substituted pipeline whole, so it competes on the same footing
                           as the other candidates. *)
                        match apply_fiss ~plan ~entries base with
                        | Error _ ->
                            Int.incr n_rejected;
                            None
                        | Ok posts ->
                            Option.map
                              (score_valid (LL.Scheduled.segments posts))
                              ~f:(fun s -> (plan, entries, s)))
                in
                let contenders =
                  contenders
                  @
                  match fiss with
                  | Some (plan, entries, s) ->
                      [
                        ( spec_label (Fiss (F_sketch { plan; entries; staff = []; fine = false })),
                          s,
                          `Fiss (plan, entries) );
                      ]
                  | None -> []
                in
                (* Argmin with ties to the default: the model only displaces the honest default on a
                   strict improvement. *)
                let best =
                  List.min_elt contenders ~compare:(fun (_, a, _) (_, b, _) -> Float.compare a b)
                in
                match best with
                | Some (lbl, s, act) when Float.(s < ds) -> (lbl, Some s, act)
                | _ -> (incumbent_label, Some ds, incumbent_action)))
      in
      let transforms (opt : LL.optimized) =
        let default_segs () =
          Sched.maybe_default_schedules_classified ~facts ~limits ~static_indices opt
        in
        let label, model_s, action = select opt in
        choice :=
          {
            mc_label = label;
            mc_model_ms = None;
            mc_rank_ms = Option.map model_s ~f:(fun s -> s *. 1e3);
            mc_scored = !n_scored;
            mc_skipped = !n_skipped;
            mc_rejected = !n_rejected;
            mc_excluded = !n_excluded;
            mc_placement_rank_ms = None;
          };
        let apply_action () =
          let open Result_syntax in
          (* Schedule application uses the typed seam. Backend validation is deliberately left to
             [compile_advisory], which now receives its classified cause directly from codegen. *)
          let validate schedule =
            let+ _ =
              validate_segments_result ~fork_join:is_cpu ~limits (LL.Scheduled.segments schedule)
            in
            schedule
          in
          match action with
          | `Default -> default_segs ()
          | `Seeded seeding ->
              seeded_changed := false;
              let* segs =
                seeded_apply_result
                  ~on_choice:(fun c -> seeded_changed := seeded_choice_changed c)
                  ~capabilities ~facts ~limits ~accum_prec ~static_indices ~seeding opt
              in
              validate segs
          | `Whole p ->
              let opt = prelude opt in
              let* opt' = apply_seeded_candidate ~accum_prec ~static_indices p opt in
              validate (LL.Scheduled.whole opt')
          | `Fiss (plan, entries) ->
              let opt = prelude opt in
              let* segs = apply_fiss ~plan ~entries opt in
              validate segs
        in
        match apply_action () with
        | Ok segs ->
            (* The lower bound of what is applied, beside the rank the pick minimized. *)
            (if Option.is_some model_s then
               let bound =
                 summaries_roofline ~peak_flops ~peak_memory_bandwidth
                   (List.map (LL.Scheduled.segments segs) ~f:(fun o -> CM.analyze o.LL.llc))
               in
               choice :=
                 {
                   !choice with
                   mc_model_ms = Option.map bound ~f:(fun s -> s *. 1e3);
                   mc_rank_ms = Option.bind bound ~f:(fun _ -> !choice.mc_rank_ms);
                 });
            logf
              "model_default: chose %s (rank %s; %d scored, %d without coverage, %d unbuildable, \
               %d not admitted)"
              label
              (match model_s with Some s -> Printf.sprintf "%.6f ms" (s *. 1e3) | None -> "n/a")
              !n_scored !n_skipped !n_rejected !n_excluded;
            (applied_pick :=
               match action with
               | `Default -> false
               | `Seeded _ -> !seeded_changed
               | `Whole _ | `Fiss _ -> true);
            Ok segs
        | Error cause ->
            logf
              "model_default: winner %s FAILED to apply or validate (%s); using the default \
               pipeline"
              label (Outcome.detail_of_cause cause);
            choice :=
              {
                no_selection with
                mc_scored = !n_scored;
                mc_skipped = !n_skipped;
                mc_rejected = !n_rejected;
                mc_excluded = !n_excluded;
              };
            applied_pick := false;
            default_segs ()
      in
      let on_fallback exn =
        logf "model_default: compiling the pick %s FAILED (%s); recompiling the default pipeline"
          !choice.mc_label (Exn.to_string exn);
        choice := { !choice with mc_label = "default"; mc_model_ms = None; mc_rank_ms = None }
      in
      (* gh-ocannl-514, the placement levels of the untuned regime (config
         [model_default_placements] = N > 0): before the compile, branch-and-bound over the top-N
         ranked flip candidates of the decision surface — one node per level, kept at its default
         reading or flipped to one of its alternatives, the all-keep leaf visited first so the
         default placements' own selection score is the running incumbent (ties stay with the
         default placements), [select] pricing each leaf's hermetic lowering in the form the compile
         would hand it ([selection_input], gh-ocannl-1878: the leaf's fission is the one that
         ships), and the partial-vector roofline floor ([placement_surface.ps_floor_ms], monotone in
         the committed materializations) fathoming subtrees that cannot beat it. The floor is read
         off the unprepared lowering: it folds per-node access images, no statement order, so the
         compile's preparation leaves it a bound. This is where the bound differentiates {e within}
         the tree: the family levels' floor is schedule-invariant, the placement levels' is not
         (phase 3). *)
      let placement_budget = Utils.registered_int ~arg_name:"model_default_placements" in
      let placement_pick, placement_rank_ms =
        if placement_budget <= 0 then (None, None)
        else
          match
            let surface = placement_surface () in
            (* The cut counts nodes (gh-ocannl-1017): a candidate is the whole node, so a level
               always decides every reading it has. *)
            let cands = List.take surface.ps_candidates placement_budget in
            if List.is_empty cands then (None, None)
            else
              let level_name (fc : LL.flip_candidate) =
                Stdlib.Format.asprintf "placement#%d %a %s" fc.LL.fc_tn.Ir.Tnode.uid
                  Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name fc.LL.fc_tn)
                  (String.concat ~sep:"/"
                     (List.map fc.LL.fc_alternatives ~f:(fun fa ->
                          Ir.Tnode.Search_request.to_string fa.LL.fa_flip)))
              in
              (* The placement levels commit to DATA like the family levels do (gh-ocannl-591): each
                 child carries the candidate it decides and which way, so the bound below reads the
                 path instead of finding the candidate back through the level name and the
                 commitment back through the label. [level_name] is the display name only. A leaf is
                 the vector of the flips taken, one per flipped node. *)
              let rec build vector = function
                | [] -> Sspace.Leaf (List.rev vector)
                | (fc : LL.flip_candidate) :: rest ->
                    (* One MULTIWAY level per node (gh-ocannl-616): its alternatives are mutually
                       exclusive readings, so a level keeps the default or takes exactly one. *)
                    Sspace.Choice
                      {
                        level = level_name fc;
                        children =
                          ((fc, `Keep), Sspace.Child (lazy (build vector rest)))
                          :: List.map fc.LL.fc_alternatives ~f:(fun (fa : LL.flip_alternative) ->
                              ( (fc, `Flip fa.LL.fa_flip),
                                Sspace.Child
                                  (lazy (build ((fc.LL.fc_tn, fa.LL.fa_flip) :: vector) rest)) ));
                      }
              in
              let score vector =
                match selection_input ~decisions:vector with
                | opt_v ->
                    let _lbl, s, _act = select opt_v in
                    s
                | exception Outcome.Cause_at _ -> None
              in
              let bound ~path _sub =
                let mat =
                  List.filter_map path ~f:(fun (_level, ((fc : LL.flip_candidate), commitment)) ->
                      (* Certainly materialized below this node: a committed [Materialize] flip, or
                         a kept node whose default reading is [Materialize] — the candidate's own
                         field (gh-ocannl-1017), not an inference from which alternatives it offers.
                         A level decides its whole node, so a kept level is the whole node kept. The
                         other commitments (and every open level) contribute zero. *)
                      match commitment with
                      | `Flip Ir.Tnode.Search_request.Materialize -> Some fc.LL.fc_tn
                      | `Keep ->
                          Option.some_if
                            (Ir.Tnode.Search_request.equal fc.LL.fc_default Materialize)
                            fc.LL.fc_tn
                      | `Flip (Inline | Footprint) -> None)
                in
                (* [ps_floor_ms] is milliseconds; [select]'s scores are roofline seconds. *)
                Option.map (surface.ps_floor_ms ~materialized:mat) ~f:(fun ms -> ms /. 1e3)
              in
              let best, stats = Sspace.search ~bound ~score (build [] cands) in
              logf
                "model_default: placement search over %d level(s): %d expanded, %d scored, %d \
                 unscored, %d fathomed"
                (List.length cands) stats.Sspace.st_expanded stats.Sspace.st_scored
                stats.Sspace.st_unscored stats.Sspace.st_fathomed;
              match best with
              | Some (vector, s) when not (List.is_empty vector) ->
                  let mat, inl, fp = partition_search_requests vector in
                  let names tns =
                    String.concat ~sep:","
                      (List.map tns ~f:(fun tn ->
                           Stdlib.Format.asprintf "%a" Ir.Tnode.Debug_name.pp
                             (Ir.Tnode.debug_name tn)))
                  in
                  logf
                    "model_default: placement pick: materialize [%s], inline [%s], footprint [%s] \
                     (model %.6f ms)"
                    (names mat) (names inl) (names fp) (s *. 1e3);
                  (Some vector, Some (s *. 1e3))
              | Some (_, s) -> (None, Some (s *. 1e3))
              | None -> (None, None)
          with
          | pick -> pick
          | exception Outcome.Cause_at (_, cause) ->
              logf
                "model_default: placement search declined (%s); selecting from the default \
                 placements"
                (Outcome.detail_of_cause cause);
              (None, None)
      in
      Some
        {
          sel_transforms = transforms;
          sel_choice = choice;
          sel_applied_pick = applied_pick;
          sel_on_fallback = on_fallback;
          sel_placement_pick = placement_pick;
          sel_placement_rank_ms = placement_rank_ms;
        }

  let model_explain_of ~coalesced ~target ~static_indices ~selection_input =
    let facts = target.mt_facts in
    let is_gpu = Ir.Backend_intf.binds_hardware_grid facts
    and is_cpu = Ir.Backend_intf.renders_on_host_pool facts in
    let limits = target.mt_limits in
    let caps = target.mt_capabilities in
    let accum_prec = caps.Ir.Backend_intf.accum_prec in
    let peak_flops, peak_memory_bandwidth = envelope ~limits in
    let opt = selection_input () in
    let ms = Option.map ~f:(fun s -> s *. 1e3) in
    let explain ?(ex_admitted = true) ?(ex_anchor = false) segs =
      let ex_operand_loads =
        CM.combine_load_counts (List.map segs ~f:(model_operand_loads ~capabilities:caps))
      in
      match
        segments_legs ~capabilities:caps ~count_transactions:true ~peak_flops ~peak_memory_bandwidth
          ~limits segs
      with
      | None ->
          {
            ex_kernels = None;
            ex_floor_ms = None;
            ex_rank_ms = None;
            ex_compute_ms = None;
            ex_memory_ms = None;
            ex_spilled = None;
            ex_fills = None;
            ex_mma_work = None;
            ex_device_gathers = None;
            ex_operand_loads;
            ex_admitted;
            ex_anchor;
          }
      | Some (bound, legs) ->
          (* A leg is present on every kernel or on none: its peak is one constant. *)
          let total leg =
            List.fold legs ~init:(Some 0.) ~f:(fun acc l -> Option.map2 acc (leg l) ~f:Float.( + ))
          in
          {
            ex_floor_ms = Some (bound *. 1e3);
            ex_rank_ms = Some (List.fold legs ~init:0. ~f:(fun acc l -> acc +. kernel_rank l) *. 1e3);
            ex_compute_ms = ms (total (fun l -> l.kl_legs.CM.compute));
            ex_memory_ms = ms (total (fun l -> l.kl_legs.CM.memory));
            ex_spilled = Some (List.exists legs ~f:(fun l -> l.kl_spilled));
            ex_fills = Some (List.map legs ~f:(fun l -> l.kl_fill));
            ex_mma_work = Some (List.map legs ~f:(fun l -> l.kl_mma_work));
            ex_device_gathers = Some (List.map legs ~f:(fun l -> l.kl_device_gathers));
            ex_kernels =
              Some
                (List.map legs ~f:(fun l ->
                     {
                       ek_compute_ms = ms l.kl_legs.CM.compute;
                       ek_memory_ms = ms l.kl_legs.CM.memory;
                       ek_transactions = l.kl_transactions;
                       ek_transactions_uncovered = l.kl_transactions_uncovered;
                       ek_transactions_by_sector = l.kl_transactions_by_sector;
                       ek_workgroup_bytes = l.kl_workgroup_bytes;
                       ek_block_threads = l.kl_block_threads;
                       ek_occupancy = l.kl_occupancy;
                       ek_staged_bytes = l.kl_staged_bytes;
                       ek_idle_bytes = l.kl_idle_bytes;
                       ek_shared_loads = l.kl_shared_loads;
                       ek_barriers = l.kl_barriers;
                     }));
            ex_operand_loads;
            ex_admitted;
            ex_anchor;
          }
    in
    (* [model_default]'s early exits: without envelope constants, or with the default annotator off,
       it ranks nothing and compiles the default pipeline. *)
    if
      (Option.is_none peak_flops && Option.is_none peak_memory_bandwidth)
      || not (Sched.automatic_schedule_active ~facts)
    then
      {
        x_routine =
          [
            ("default", explain (Sched.maybe_default_schedules ~facts ~limits ~static_indices opt));
          ];
        x_segments = [];
      }
    else
      (* [model_default]'s incumbent and searched program, as it derives them. *)
      let seeding = model_seeding ~facts ~limits in
      let untuned = model_untuned_plan ~facts ~limits in
      let incumbent_label, _, incumbent, record =
        Sched.or_raise_transform
          (model_incumbent_with
             ~validate:(fun posts -> Ok (validate_segments_for_model ~limits posts))
             ~capabilities:caps ~facts ~limits ~static_indices ~untuned opt)
      in
      let base = model_split_prelude ~facts ~static_indices ~untuned opt in
      (* The sketch leaves [model_default]'s family search visits on [prog] (a whole routine or one
         segment), in its visiting order. Exactly the leaves it can score: a schedule that fails to
         apply, or whose scheduled form fails validation, is excluded from its ranking too. *)
      let explain_leaves ~label ~admits prog leaves =
        List.filter_map leaves ~f:(fun p ->
            match apply_seeded_candidate ~accum_prec ~static_indices p prog with
            | Error _ -> None
            | Ok post -> (
                match validate_segments_result ~fork_join:is_cpu ~limits [ post ] with
                | Error _ -> None
                | Ok segs -> Some (label p, explain ~ex_admitted:(admits p) segs)))
      in
      let record = record.sd_seeded in
      (* gh-ocannl-1278: the coalesced tuner branch's whole-routine leaves, listed on request to
         check the score's ranking of them against timings, and always where [model_default] ranks
         them (gh-ocannl-1600, {!model_ranks_coalesced}), so its pick is among the listed rows.
         Admission here is conditional on ranking the coalesced branch. *)
      let coalesced_explains ?(label = fun p -> spec_label (Whole (W_sketch p))) prog =
        if not (coalesced || model_ranks_coalesced ~limits) then []
        else
          explain_leaves ~label
            ~admits:(model_admits ~seeding ~coalesced:true)
            prog
            (coalesced_seed_params ~capabilities:caps ~is_gpu ~is_cpu ~limits prog)
      in
      (* gh-ocannl-1477 / gh-ocannl-2516: the leaf [model_default] anchors the walk on [prog] at --
         the best-ranked of the seeded plan's own sketches there ({!model_seeded_anchors}, from
         [seeded], the plan's record for the units [prog] covers) -- marked [ex_anchor] across the
         combined uncoalesced and coalesced listings so a coalesced seeded anchor marks its existing
         row in place rather than emitting a duplicate label; listed after the leaves only when
         neither listing includes it. *)
      let leaf_explains ~seeded ~label prog =
        let leaves =
          match sketch_family_tree ~capabilities:caps ~is_gpu ~is_cpu ~limits prog with
          | Some tree ->
              Sspace.leaves
                (if Lazy.force geometry_lattice_enabled then lift_geometry_lattice tree else tree)
          | None -> []
        in
        let listed =
          explain_leaves ~label ~admits:(fun p -> model_admits ~seeding p) prog leaves
          @ coalesced_explains ~label prog
        in
        let rank (_, ex) = Option.value ex.ex_rank_ms ~default:Float.infinity in
        let anchors =
          List.map (model_seeded_anchors ~limits ~accum_prec ~static_indices ~seeded prog)
            ~f:(fun (p, segs) -> (label p, explain ~ex_anchor:true segs))
        in
        match
          List.min_elt
            (List.filter anchors ~f:(fun (_, ex) -> Option.is_some ex.ex_rank_ms))
            ~compare:(fun a b -> Float.compare (rank a) (rank b))
        with
        | None -> listed
        | Some ((anchor, _) as row) ->
            if List.exists listed ~f:(fun (l, _) -> String.equal l anchor) then
              List.map listed ~f:(fun (l, ex) ->
                  if String.equal l anchor then (l, { ex with ex_anchor = true }) else (l, ex))
            else listed @ [ row ]
      in
      (* gh-ocannl-1438: [model_default]'s per-segment substitution, as it derives it
         ({!model_segments}: the search's fold-zeros segmentation of the searched program, when it
         splits the routine or exposes a changed lowering, gh-ocannl-1512) -- one entry per keyed
         segment: the segment under the search's preset, then the sketch leaves it searches there,
         and the segment under the configured preset; its sketches must strictly beat the lower of
         the two presets (gh-ocannl-1687). *)
      let x_segments =
        match
          model_segments
            ~scatter_packets:(Sched.scatter_packets_enabled ~facts)
            ~is_gpu ~is_cpu ~limits ~static_indices base
        with
        | Error _ | Ok None -> []
        | Ok (Some (plan, keyed)) ->
            List.map keyed ~f:(fun (key, pre, post) ->
                let tag = seg_key_tag key in
                {
                  xs_segment = tag;
                  xs_candidates =
                    ("preset", explain [ post ])
                    :: leaf_explains
                         ~seeded:(seeded_record_for_key ~plan ~record key)
                         ~label:(fun p -> sketch_params_label p ^ " @" ^ tag)
                         pre;
                  (* gh-ocannl-1633: the segment under the configured preset -- what a substitution
                     ships where it leaves the segment unsketched ([model_default]'s
                     [apply_fiss]). *)
                  xs_configured =
                    Option.map (configured_segment ~is_gpu ~is_cpu ~limits ~static_indices pre)
                      ~f:(fun configured -> explain [ configured ]);
                })
      in
      {
        x_routine =
          (incumbent_label, explain (LL.Scheduled.segments incumbent))
          :: leaf_explains ~seeded:(List.map record ~f:snd)
               ~label:(fun p -> spec_label (Whole (W_sketch p)))
               base;
        x_segments;
      }
end
[@@alert untimed_limits "Untimed readings must not guide a timed search"]
