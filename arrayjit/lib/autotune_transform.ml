open Base

(* Keep the same paths to settings readers as in [Autotune]. Config_key_scan follows includes and
   top-level aliases. The interface hides these implementation dependencies. *)
include Sketch_families
include Autotune_timing
include Autotune_sites
include Autotune_spec
include Autotune_replay
module Sched = Ir.Schedule
module LL = Ir.Low_level
module Outcome = Ir.Schedule_outcome
module SC = Ir.Schedule_cache

let flat_schedule = function
  | Whole_saved saved -> saved
  | Fiss_saved segs -> List.concat_map segs ~f:(fun s -> s.SC.seg_saved)
  | Split_saved (prelude, segs) -> prelude @ List.concat_map segs ~f:(fun s -> s.SC.seg_saved)

let is_fissioned = function Whole_saved _ -> false | Fiss_saved _ | Split_saved _ -> true

(* A timed candidate's saved form as the spec that recompiles it: the winner replay's, and the beam
   finals' re-timings (gh-ocannl-1635). *)
let spec_of_form = function
  | Whole_saved saved -> Whole (W_saved (saved, None))
  | Fiss_saved segs -> Fiss (F_saved (segs, None))
  | Split_saved (prelude, segs) -> Fiss (F_split_saved (prelude, segs, None))

(* Whether the crowned schedule tensorizes is read off the schedule, not off the winning spec's
   label (gh-ocannl-546): the beam can extend a plainly-labeled incumbent with a [Tensorize] move,
   and a sketch label promises tensorization the transform may not have kept. *)
let saved_is_tensorized (saved : SC.saved_schedule) =
  List.exists saved ~f:(function SC.Tensorize _ -> true | _ -> false)

let has_shared =
  List.exists ~f:(function SC.Fuse_epilogue { shared = true; _ } -> true | _ -> false)

(* Extend one unit of a compiled candidate with a menu action: a segment's unit extends that segment
   alone, by position — a structurally identical segment elsewhere can differ in placements and
   keeps its own schedule. *)
let extend_spec ~digest_after (form : form) (u : unit_gen) (op : SC.saved_optop) : spec option =
  let extend segs i =
    List.mapi segs ~f:(fun j (s : SC.saved_segment) ->
        if i = j then { s with seg_saved = u.u_saved @ [ op ] } else s)
  in
  let move mv_segment = { mv_parent = dshort digest_after; mv_segment; mv_op = op } in
  match (form, u.u_segment) with
  | Whole_saved _, None -> Some (Whole (W_saved (u.u_saved @ [ op ], Some (move None))))
  | Fiss_saved segs, Some i -> Some (Fiss (F_saved (extend segs i, Some (move (Some i)))))
  | Split_saved (prelude, segs), Some i ->
      Some (Fiss (F_split_saved (prelude, extend segs i, Some (move (Some i)))))
  | _ -> None

(* What a transform made of the program, read once the gate let it through. *)
type captured = {
  cap_form : form;
  cap_units : unit_gen list;
  cap_opts : LL.optimized list;
  cap_digest_after : string;
}

type candidate_transform_plan = {
  ct_transform : Ir.Backend_intf.lowered_transform;
  ct_duplicate : string option ref;
  ct_captured : captured option ref;
  ct_pristine : LL.optimized option ref;
}

let candidate_transform ?seen ?(on_privatize_drops = fun _ -> ()) ~static_indices ~canon ~limits
    ~scatter_packets ~accum_prec ~is_gpu ~is_cpu ~provenance ~strict_replay ~candidate spec :
    candidate_transform_plan =
  let duplicate = ref None in
  let gate ~digest_after opts : (LL.optimized list, Sched.refusal) Result.t =
    if Option.exists seen ~f:(fun seen -> Hash_set.mem seen digest_after) then (
      duplicate := Some digest_after;
      (* Unwinds out of the backend's compile before codegen; the [duplicate] cell, not this cause,
         is what the result reports. *)
      Error (Outcome.Not_dispatched { origin = "dedup"; detail = candidate ^ " is a duplicate" }))
    else if not (dispatchable ~is_gpu opts) then (
      Option.iter seen ~f:(fun seen -> Hash_set.add seen digest_after);
      Error
        (Outcome.Not_dispatched
           {
             origin = not_dispatched_origin provenance;
             detail =
               Printf.sprintf
                 "%s binds no hardware dimension (gh-ocannl-532), refused before codegen (digest \
                  %s)"
                 candidate (dshort digest_after);
           }))
    else Ok opts
  in
  let captured = ref None in
  let finish cap_form cap_units cap_opts scheduled ~digest_after =
    Result.map (gate ~digest_after cap_opts) ~f:(fun cap_opts ->
        captured := Some { cap_form; cap_units; cap_opts; cap_digest_after = digest_after };
        scheduled)
  in
  let preset_sched ?block_size ?(config_thresholds = false) opt =
    segment_preset ?block_size
      ~presets:(if config_thresholds then `Config else `Search)
      ~is_gpu ~is_cpu ~limits opt
  in
  let pristine = ref None in
  let transform =
    let open Result_syntax in
    match spec with
    | Whole flavor ->
        fun opt ->
          let* sched, saved, registry =
            match flavor with
            | W_saved (saved, _) ->
                let+ sched, registry = SC.of_saved canon saved in
                (sched, saved, registry)
            | W_preset { block_size } ->
                let sched = preset_sched ?block_size opt in
                let+ saved, registry = SC.to_saved (SC.base_registry canon) sched in
                (sched, saved, registry)
            | W_sketch p ->
                let* sched = sketch_schedule ~accum_prec ~p opt in
                let+ saved, registry = SC.to_saved (SC.base_registry canon) sched in
                (sched, saved, registry)
          in
          let* opt' = Sched.apply_classified ~static_indices sched opt in
          let digest_after = SC.digest (SC.canonicalize ~static_indices opt') in
          finish (Whole_saved saved)
            [ { u_segment = None; u_saved = saved; u_registry = registry; u_opt = opt' } ]
            [ opt' ] (LL.Scheduled.whole opt') ~digest_after
    | Fiss flavor ->
        fun opt ->
          if strict_replay then pristine := Some opt;
          (* The split-reduce prelude (gh-ocannl-484 task 3) applies whole-routine BEFORE fission:
             the partials edge it mints is what fission cuts at, giving the two passes separate
             kernels and the event-chain synchronization the combine needs. *)
          let split_prelude = function
            | [] -> Ok ([], [])
            | sites ->
                let sched = split_reduce_prelude sites in
                let+ saved, _ = SC.to_saved (SC.base_registry canon) sched in
                (sched, saved)
          in
          let* prelude, prelude_saved =
            match flavor with
            | F_preset _ | F_saved _ | F_sketch _ -> Ok ([], [])
            | F_split { sites; staff } -> split_prelude (sites @ staff)
            | F_seeded plan | F_swap { plan; _ } | F_resplit { plan; _ } ->
                split_prelude plan.sp_split
            | F_split_saved (psaved, _, _) ->
                let+ sched, _ = SC.of_saved canon psaved in
                (sched, psaved)
          in
          let* opt = apply_before_fission ~static_indices prelude opt in
          (* A replay cuts where its saved segments say ({!saved_fission_replay}); the sketch
             candidates replay the segmentation their seeds were enumerated under the same way
             ({!sketch_replay}). Neither the [arity_cuts] (finer) segmentation (gh-ocannl-574) nor
             the zero fold (gh-ocannl-1175) reaches a replay: the sketches' recorded segmentation
             was enumerated under both, and carries them as data. The preset flavors keep the
             untuned pipeline's coarse cuts and separate zero, with the default pipeline's
             placements (statement-crossing [Local]s promoted on GPU). *)
          let run_seeded ~fallback segments =
            let+ ({ Sched.tuples; _ } as segmented), applied =
              seeded_replay_fission ~fallback ~scatter_packets ~limits ~accum_prec ~static_indices
                segments opt
            in
            if applied then
              ignore
                (validate_segments_for_model ~limits
                   (List.map tuples ~f:(fun (_, _, _, post) -> post))
                  : LL.optimized list);
            (segmented, applied)
          in
          let* { Sched.plan = segmentation; tuples; scheduled } =
            match flavor with
            | F_seeded plan ->
                (* The untuned compile's own replay, so the candidate is the step it ships, its
                   fallback to the default segments included. *)
                let+ segmented, applied = run_seeded ~fallback:true plan.sp_segments in
                if Option.is_some plan.sp_segments && not applied then
                  logf "%s: the plan's segments did not apply; compiled the default segments"
                    candidate;
                segmented
            | F_swap { plan; entries; staff } ->
                (* gh-ocannl-1664: the same replay of the swapped plan, without its fallback: a swap
                   that does not apply is this single's decline. *)
                let+ segmented, _ =
                  run_seeded ~fallback:false (seeded_swap plan (entries @ staff)).sp_segments
                in
                segmented
            | F_resplit { plan; _ } ->
                (* gh-ocannl-1697: the re-derived plan's replay, likewise without the fallback. *)
                let+ segmented, _ = run_seeded ~fallback:false plan.sp_segments in
                segmented
            | F_preset { block_size; privatize; config_thresholds } ->
                let preset seg =
                  let sched = preset_sched ?block_size ~config_thresholds seg in
                  if privatize then (
                    (* gh-ocannl-1438: what the extension dropped reaches the search's report. *)
                    let sched, drops = privatize_extension ~accum_prec ~static_indices sched seg in
                    on_privatize_drops drops;
                    Ok sched)
                  else Ok sched
                in
                tuner_fission_result ~scatter_packets ~is_gpu ~limits ~preset ~static_indices opt
            | F_split _ ->
                tuner_fission_result ~scatter_packets ~is_gpu ~limits
                  ~preset:(fun seg -> Ok (preset_sched seg))
                  ~static_indices opt
            | F_sketch { plan; entries; staff; _ } ->
                let plan, schedule =
                  sketch_replay ~static_indices
                    ~sketch:(fun p seg -> sketch_schedule ~accum_prec ~p seg)
                    plan (entries @ staff)
                in
                tuner_replay_result ~scatter_packets ~is_gpu ~limits ~plan ~schedule
                  ~preset:(fun seg -> Ok (preset_sched seg))
                  ~static_indices opt
            | F_saved (saved, _) | F_split_saved (_, saved, _) ->
                let plan, schedule = saved_fission_replay ~static_indices saved in
                tuner_replay_result ~scatter_packets ~is_gpu ~limits ~plan ~schedule
                  ~preset:(fun _ -> Ok [])
                  ~static_indices opt
          in
          let* saved_with_registries = SC.save_segments ~static_indices segmentation tuples in
          let posts = List.map tuples ~f:(fun (_, _, _, post) -> post) in
          let units =
            List.filter_mapi (List.zip_exn saved_with_registries posts)
              ~f:(fun i ((s, registry), post) ->
                match Sched.segment_class s.SC.seg_kind with
                | `Zeros | `Solo -> None
                | `Normal ->
                    Some
                      {
                        u_segment = Some i;
                        u_saved = s.SC.seg_saved;
                        u_registry = registry;
                        u_opt = post;
                      })
          in
          let digest_after =
            String.concat ~sep:"+"
              (List.map posts ~f:(fun post -> SC.digest (SC.canonicalize ~static_indices post)))
          in
          let segs = List.map saved_with_registries ~f:fst in
          let form =
            if List.is_empty prelude_saved then Fiss_saved segs
            else Split_saved (prelude_saved, segs)
          in
          finish form units posts scheduled ~digest_after
  in
  (* A schedule's trailing simplification can fold a gather guard even after fission. Only the base
     lowering may use live node bounds: a link can supply them between timing and replay, or before
     timing on a CPU while a replay on fresh nodes has none. Both must produce the same kernels for
     [SC.final_identity] (gh-ocannl-3091). *)
  let ct_transform opt = LL.without_node_bounds (fun () -> transform opt) in
  { ct_transform; ct_duplicate = duplicate; ct_captured = captured; ct_pristine = pristine }

(* The replay of a stored entry's schedules. A fissioned entry with a non-empty [saved] is a
   split-reduce winner: [saved] is the whole-routine prelude, [segments] the post-prelude
   per-segment schedules. *)
let spec_of_saved ~saved ~segments =
  match segments with
  | Some segs when not (List.is_empty saved) -> Fiss (F_split_saved (saved, segs, None))
  | Some segs -> Fiss (F_saved (segs, None))
  | None -> Whole (W_saved (saved, None))
