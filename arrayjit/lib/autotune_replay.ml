open Base

(* Config_key_scan follows bare names through includes. Keep calls such as [sketch_seed_params]
   visible on the search path even when no seeded plan is built. The interface hides both
   includes. *)
include Sketch_families
open Autotune_types
open Autotune_timing
open Autotune_sites
include Autotune_ranking
open Autotune_spec
module Sched = Ir.Schedule
module LL = Ir.Low_level
module Outcome = Ir.Schedule_outcome
module SC = Ir.Schedule_cache
module CM = Ir.Cost_model

module Result_syntax = struct
  let ( let* ) r f = Result.bind r ~f
  let ( let+ ) r f = Result.map r ~f
end

(* gh-ocannl-1407: the seeding census on stderr, gated by config [autotune_log_seeding]. Seeding
   refusals happen before any candidate exists, so the decline report cannot hold them; this is
   where an evidence gate citing a seeding gate is checked. Separate from [autotune_log]: that
   stream pays for an extra control compile, and a census of a whole search wants nothing else. *)
let log_seeding_enabled =
  let on = lazy (Utils.get_global_flag ~default:false ~arg_name:"autotune_log_seeding") in
  fun () -> Lazy.force on

let print_seeding_lines lines =
  List.iter lines ~f:(fun l -> Stdio.eprintf "%s\n" l);
  Stdio.Out_channel.flush Stdio.stderr

(* One lowering's census, taken where the caller seeds it; a no-op unless the key is on. *)
let log_seeding ?coalesced ?capabilities ~where ~is_gpu ~is_cpu ~limits opt =
  if log_seeding_enabled () then
    print_seeding_lines
      (seeding_census_lines ~where
         (seeding_census ?coalesced ?capabilities ~is_gpu ~is_cpu ~limits opt))

(** {2 Analytic cost-model scoring (gh-ocannl-491, the selection half)}

    The extraction half lives in {!Ir.Cost_model}; here it is consumed for ranking candidate
    schedules — the beam pre-filter of {!Autotune_core.Make.tune} and the untuned-default selection
    of {!Autotune_core.Make.model_default}. The model is advisory throughout: a candidate class
    without model coverage (opaque code, a schedule the model cannot apply, missing envelope
    constants) is never dropped, only measured — consistent with never overriding a measured result,
    and keeping the search independent of enumeration order. *)

(* Fission can expose new sketch sites without adding a kernel: GPU zero expansion makes a covering
   initializer a per-cell companion even when the routine stays in one segment. Only an unchanged
   singleton is already covered by whole-routine sketches. *)
let fission_exposes_sites ~static_indices (opt : LL.optimized) tuples =
  match tuples with
  | [] -> false
  | [ (_, pre, _, _) ] ->
      let key o = SC.digest (SC.canonicalize ~static_indices ~with_placements:false o) in
      not (String.equal (key pre) (key opt))
  | _ -> true

(* gh-ocannl-1483: the default preset a segment gets in the tuner's fission pipelines. [`Search] is
   the search's ungated presets ([min_parallel:1] on GPU, [min_work:0] on CPU), [`Config] the
   configured thresholds -- which, with no [block_size], reproduce the untuned default pipeline's
   presets. *)
let segment_preset ?block_size ~presets ~is_gpu ~is_cpu ~limits seg =
  let search = match presets with `Search -> true | `Config -> false in
  if is_gpu then Sched.default_gpu ?block_size ?min_parallel:(Option.some_if search 1) ~limits seg
  else if is_cpu then Sched.cpu_preset ?min_work:(Option.some_if search 0) seg
  else []

(* gh-ocannl-1483: the fission pipeline every tuner call site segments under, in place on [opt]:
   statement-crossing [Local]s promoted on GPU and the GPU zero policy, as the untuned default
   pipeline ([Sched.maybe_default_schedules]) has them, and the same schedule-aware merge probes
   ([Sched.fission_keep_mapping]), so a fissioned candidate and the untuned baseline schedule the
   same code. *)
let tuner_fission_result ?arity_cuts ?fold_zeros ?(scatter_packets = false) ~is_gpu ~limits ~preset
    ~static_indices opt =
  Sched.fission_result ~scatter_packets ~promote_locals:is_gpu ?arity_cuts ?fold_zeros
    ?keep_mapping:(Sched.fission_keep_mapping ~is_gpu ~limits)
    ~preset
    ~zero_sched:(fun tns -> if is_gpu then Sched.zero_expansion ~limits tns else [])
    ~static_indices opt

let tuner_replay_result ?(scatter_packets = false) ~is_gpu ~limits ~plan ~schedule ~preset
    ~static_indices opt =
  Sched.replay_result ~scatter_packets ~promote_locals:is_gpu ~plan ~schedule ~preset
    ~zero_sched:(fun tns -> if is_gpu then Sched.zero_expansion ~limits tns else [])
    ~static_indices opt

(* gh-ocannl-1483: the segmentation the per-segment sketch candidates are enumerated, modeled and
   explained under, derived from [opt]: {!tuner_fission} with the zero fold (gh-ocannl-1175) and the
   default presets [presets] names. *)
let sketch_fission ?arity_cuts ?(scatter_packets = false) ~presets ~is_gpu ~is_cpu ~limits
    ~static_indices opt =
  tuner_fission_result ?arity_cuts ~fold_zeros:true ~scatter_packets ~is_gpu ~limits
    ~preset:(fun seg -> Ok (segment_preset ~presets ~is_gpu ~is_cpu ~limits seg))
    ~static_indices opt

(* Inspection callers only need the schedule and its projections. *)
let inspect_fission (f : Sched.fission) = (f.plan, f.tuples)

let tuner_fission ?arity_cuts ?fold_zeros ?scatter_packets ~is_gpu ~limits ~preset ~static_indices
    opt =
  Result.map
    (tuner_fission_result ?arity_cuts ?fold_zeros ?scatter_packets ~is_gpu ~limits ~preset
       ~static_indices opt)
    ~f:inspect_fission

let tuner_fission_replay ?scatter_packets ~is_gpu ~limits ~plan ~schedule ~preset ~static_indices
    opt =
  Result.map
    (tuner_replay_result ?scatter_packets ~is_gpu ~limits ~plan ~schedule ~preset ~static_indices
       opt)
    ~f:inspect_fission

let sketch_segmentation ?arity_cuts ?scatter_packets ~presets ~is_gpu ~is_cpu ~limits
    ~static_indices opt =
  Result.map
    (sketch_fission ?arity_cuts ?scatter_packets ~presets ~is_gpu ~is_cpu ~limits ~static_indices
       opt)
    ~f:inspect_fission

let model_score ~static_indices ~limits (opt : LL.optimized) (sched : Sched.schedule) : float option
    =
  let peak_flops, peak_memory_bandwidth = envelope ~limits in
  Option.bind
    (apply_if_legal ~static_indices (fun () -> sched) opt)
    ~f:(fun post ->
      summaries_roofline ~peak_flops ~peak_memory_bandwidth [ CM.analyze post.LL.llc ])

let model_prefilter ~keep_fraction (scored : ('a * float option) list) : ('a * float option) list =
  let scores = List.filter_map scored ~f:snd in
  let n = List.length scores in
  if Float.(keep_fraction >= 1.) || n <= 1 then scored
  else
    let n_keep =
      Int.min n (Int.max 1 (Int.of_float (Float.round_up (keep_fraction *. Float.of_int n))))
    in
    let cutoff = List.nth_exn (List.sort scores ~compare:Float.compare) (n_keep - 1) in
    (* Ties at the cutoff are all kept: which of two equal-scored candidates survives must not
       depend on enumeration order. Unscored candidates ([None]) always pass — the no-coverage
       exemption. *)
    List.filter scored ~f:(fun (_, s) ->
        match s with None -> true | Some v -> Float.(v <= cutoff))

(** {2 Candidate compilation}

    A candidate is a recipe producing schedules against a {e fresh} lowering: backend [compile]
    re-lowers (with fresh symbols) on every call, so schedules are rebound structurally inside the
    transform closure, after checking the fresh code's canonical digest against the base compile's.
    Whole-routine candidates return a singleton from the [?lowered_transform] seam; fissioned
    candidates return one element per segment, with per-segment schedules keyed by the pre-schedule
    segment's canonical digest. *)

let equal_seg_key a b =
  List.equal Int.equal a.key_units b.key_units && String.equal a.key_digest b.key_digest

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
    pre_of:(seg_key * LL.optimized) list ->
    start:(seg_key * sketch_params) list ->
    (seg_key * sketch_params list) list ->
    unit;
}

(* Each segment's first unit in a segmentation, by position. *)
let segment_starts (plan : Sched.segmentation) =
  Array.of_list (List.folding_map plan ~init:0 ~f:(fun at (_, n) -> (at + n, at)))

(* The keyable segments of a fission result ([plan] and its tuples, in order): its [`Normal]
   segments, grouped by their structural AND their placement-aware pre-schedule digests, in order of
   first occurrence -- each group's key, and its first member's pre- and post-schedule slices. *)
let keyed_segments ~static_indices plan tuples =
  let starts = segment_starts plan in
  let digest ~with_placements pre =
    SC.digest (SC.canonicalize ~static_indices ~with_placements pre)
  in
  List.filter_mapi tuples ~f:(fun i (kind, pre, _, post) ->
      match kind with
      | `Zeros | `Solo -> None
      | `Normal ->
          Some
            ( (digest ~with_placements:false pre, digest ~with_placements:true pre),
              starts.(i),
              pre,
              post ))
  |> List.fold ~init:[] ~f:(fun groups (ids, at, pre, post) ->
      if List.exists groups ~f:(fun (ids', _, _, _) -> Poly.equal ids ids') then
        List.map groups ~f:(fun ((ids', ats, pre', post') as g) ->
            if Poly.equal ids ids' then (ids', at :: ats, pre', post') else g)
      else (ids, [ at ], pre, post) :: groups)
  |> List.rev_map ~f:(fun ((structural, _), ats, pre, post) ->
      ({ key_units = List.rev ats; key_digest = structural }, pre, post))

(* The replay a per-segment sketch candidate compiles under ({!Sched.fission_replay}): [plan], with
   each segment that a key of [entries] names by position scheduled by [sketch] -- once its
   structural digest is the key's -- and every other segment left to its kind's preset. *)
let sketch_replay ~static_indices ~sketch plan entries =
  let starts = segment_starts plan in
  let schedule i seg =
    let digest = lazy (SC.digest (SC.canonicalize ~static_indices ~with_placements:false seg)) in
    match
      List.find_map entries ~f:(fun (key, p) ->
          if
            List.mem key.key_units starts.(i) ~equal:Int.equal
            && String.equal key.key_digest (Lazy.force digest)
          then Some p
          else None)
    with
    | Some p -> Result.map (sketch p seg) ~f:Option.some
    | None -> Ok None
  in
  (plan, schedule)

let seeded_memo = Seeded_memo.create

(* Whether the spec's label promises a tensorized pipeline — used to flag "no Tile_mma emitted"
   census anomalies (gh-ocannl-479). *)
let spec_expects_mma = function
  | Whole (W_sketch p) -> p.sk_mma
  | Fiss (F_sketch { entries; staff; _ } | F_swap { entries; staff; _ }) ->
      List.exists (entries @ staff) ~f:(fun (_, p) -> p.sk_mma)
  | _ -> false

(* gh-ocannl-1512: the per-segment view [model_default] ranks and [model_explain] lists -- exactly
   what {!Autotune_core.Make.tune}'s seed enumeration derives: {!sketch_segmentation} at [`Search]
   of [base], when it splits the routine or exposes a changed lowering, as the plan and one [(key,
   pre, post)] per keyed segment, [post] being the segment under the search's preset. The
   segmentation is the search's, not the configured thresholds': they leave a below-threshold nest
   unannotated, and fission coalesces adjacent unannotated segments back into one kernel, so on cc
   below [cpu_schedule_min_parallel] that segmentation was the single kernel and the per-segment
   path never fired. What a segment's sketches must strictly beat to enter a substitution is the
   lower of [post]'s score and the segment under its CONFIGURED preset ({!configured_segment},
   gh-ocannl-1687): a substitution ships the configured preset on every segment it leaves unsketched
   ([model_default]'s [apply_fiss]), so a sketch that only beats the search's preset makes the
   shipped pipeline worse than leaving the segment out. [Ok None] where fission exposes no site;
   returns [Error refusal] as {!Sched.fission_segmented} does. [tune] enumerates its per-segment
   seeds on it ({!search_segment_entries}, gh-ocannl-1490), its finer pass with [arity_cuts]. *)
let model_segments ?arity_cuts ~scatter_packets ~is_gpu ~is_cpu ~limits ~static_indices
    (base : LL.optimized) =
  Result.map
    (sketch_segmentation ?arity_cuts ~presets:`Search ~scatter_packets ~is_gpu ~is_cpu ~limits
       ~static_indices base) ~f:(function
    | _, tuples when not (fission_exposes_sites ~static_indices base tuples) -> None
    | plan, tuples -> Some (plan, keyed_segments ~static_indices plan tuples))

(* gh-ocannl-1633, gh-ocannl-1687: a keyed segment under the CONFIGURED preset, applied to [pre] --
   what a per-segment substitution ships on a segment it leaves unsketched. [None] where the preset
   fails to apply. One derivation for [model_explain]'s [xs_configured] row and [model_default]'s
   threshold, so the explained row is the price. *)
let configured_segment ~is_gpu ~is_cpu ~limits ~static_indices (pre : LL.optimized) =
  match
    Sched.apply_classified ~static_indices
      (segment_preset ~presets:`Config ~is_gpu ~is_cpu ~limits pre)
      pre
  with
  | Error _ -> None
  | Ok configured -> Some configured

(* gh-ocannl-1490: the search's seeding, as one value a driver can take without a search -- the
   seeding census without a budget hack, and the seeds a per-seed parity check executes. [tune]
   enumerates through it, so the census and the parity driver see exactly what a search seeds.
   [census] takes each seeded lowering's census line where [tune] takes it (default: the
   [autotune_log_seeding] stream). *)
let default_census ~capabilities ~is_gpu ~is_cpu ~limits ~where opt =
  log_seeding ~coalesced:true ~capabilities ~where ~is_gpu ~is_cpu ~limits opt

let search_seed_params ?census ~capabilities ~is_gpu ~is_cpu ~limits ~where opt =
  (match census with
  | Some census -> census ~where opt
  | None -> default_census ~capabilities ~is_gpu ~is_cpu ~limits ~where opt);
  sketch_seed_params ~capabilities ~is_gpu ~is_cpu ~limits opt
  @ coalesced_seed_params ~capabilities ~is_gpu ~is_cpu ~limits opt

(* The search's per-fission-segment seeds on one segmentation (coarse, or the finer [arity_cuts]
   one): the keyed segments of {!sketch_segmentation} at the search's presets, each with the seeds
   it admits; a segment with none is left out. Empty off the C and GPU backends, where the
   segmentation refuses, and where fission exposes no site the whole-routine seeds miss. *)
let search_segment_entries ?census ~capabilities ~arity_cuts ~scatter_packets ~is_gpu ~is_cpu
    ~limits ~static_indices base_opt =
  if not (is_gpu || is_cpu) then ([], [])
  else
    match
      model_segments ~arity_cuts ~scatter_packets ~is_gpu ~is_cpu ~limits ~static_indices base_opt
    with
    | Error _ | Ok None -> ([], [])
    | Ok (Some (plan, keyed)) ->
        ( plan,
          List.filter_map keyed ~f:(fun (key, pre, _) ->
              let where =
                Printf.sprintf "tune %s segment %s"
                  (if arity_cuts then "fine" else "coarse")
                  (seg_key_tag key)
              in
              match search_seed_params ?census ~capabilities ~is_gpu ~is_cpu ~limits ~where pre with
              | [] -> None
              | params -> Some (key, pre, params)) )

let search_seeding ?census ?(scatter_packets = false) ~capabilities ~is_gpu ~is_cpu ~limits
    ~static_indices base_opt =
  let ss_whole =
    search_seed_params ?census ~capabilities ~is_gpu ~is_cpu ~limits ~where:"tune whole-routine"
      base_opt
  in
  let entries ~arity_cuts =
    search_segment_entries ?census ~capabilities ~arity_cuts ~scatter_packets ~is_gpu ~is_cpu
      ~limits ~static_indices base_opt
  in
  let ss_coarse_plan, ss_coarse = entries ~arity_cuts:false in
  (* The finer segmentation (gh-ocannl-574) is GPU-only, and is dropped whole when it cuts nothing
     new: see [tune]. *)
  let coarse_keys = List.map ss_coarse ~f:(fun (k, _, _) -> k) in
  let is_new (k, _, _) = not (List.mem coarse_keys k ~equal:equal_seg_key) in
  let ss_fine_plan, ss_fine =
    if not is_gpu then ([], [])
    else
      let plan, fine = entries ~arity_cuts:true in
      if List.exists fine ~f:is_new then (plan, fine) else ([], [])
  in
  {
    ss_whole;
    ss_coarse_plan;
    ss_coarse;
    ss_fine_plan;
    ss_fine;
    ss_fine_new = List.filter ss_fine ~f:is_new;
  }

(* gh-ocannl-1664: [plan] with each segment a key of [choices] names (by its first unit in the
   plan's segmentation) decided [Seeded_sketch] of that key's parameters, matched on the key's
   structural digest as a recorded decision is. Every other decision, the split prelude and the
   segmentation are the plan's own, so the swapped plan times on the plan's basis. *)
let seeded_swap (plan : seeded_plan) choices =
  match plan.sp_segments with
  | None -> plan
  | Some (segmentation, segs) ->
      let starts = segment_starts segmentation in
      let segs =
        List.mapi segs ~f:(fun i decision ->
            match
              List.find choices ~f:(fun (key, _) ->
                  List.mem key.key_units starts.(i) ~equal:Int.equal)
            with
            | Some (key, params) -> Seeded_sketch { digest = key.key_digest; params }
            | None -> decision)
      in
      { plan with sp_segments = Some (segmentation, segs) }

(* What a candidate's nodes would be decided as if it were compiled: for a check of it, published
   nowhere. *)
let sealed_for_check (o : LL.optimized) = (LL.seal o).LL.optimize_ctx.LL.placements

(* The model ranks several scheduled forms without compiling them. Keep this eager validation in
   that ranking loop: removing it made an invalid tensorized argmin displace a viable schedule and
   then fall back all the way to the default. This is no longer needed for exception attribution or
   advisory containment -- codegen carries the same typed cause -- only to preserve "best viable
   model candidate" selection without compiling every contender. [limits]' shuffle width lets it see
   the barriers the warp-shuffle renderings insert (gh-ocannl-1238), as codegen's does. *)
let validate_segments_result ?(fork_join = false) ~(limits : Ir.Backend_intf.hardware_limits)
    (segs : LL.optimized list) : (LL.optimized list, Sched.refusal) Result.t =
  let warp_size = Option.value limits.simdgroup_width ~default:0 in
  match
    List.find_map segs ~f:(fun (o : LL.optimized) ->
        LL.parallel_violation ~warp_size ~reassociable:Ir.Online_softmax.reassociable_local
          ~fork_join (sealed_for_check o) o.LL.llc)
  with
  | None -> Ok segs
  | Some v ->
      Error
        (Outcome.Illegal_schedule
           {
             check = "Low_level.validate_parallel";
             detail = "Low_level.validate_parallel: " ^ LL.parallel_violation_message v;
           })

let validate_segments_for_model ?(fork_join = false) ~(limits : Ir.Backend_intf.hardware_limits)
    (segs : LL.optimized list) =
  let warp_size = Option.value limits.simdgroup_width ~default:0 in
  List.iter segs ~f:(fun (o : LL.optimized) ->
      LL.validate_parallel_classified ~warp_size ~reassociable:Ir.Online_softmax.reassociable_local
        ~fork_join (sealed_for_check o) o.LL.llc);
  segs

let seeded_preset ~limits seg = Sched.default_gpu ~limits seg

(* The seeded pipeline's fission: locals promoted, the seeded preset on each segment, and its zero
   expansion. *)
let seeded_fission ?arity_cuts ?keep_mapping ~scatter_packets ~limits ~static_indices opt =
  Sched.fission_result ~scatter_packets ~promote_locals:true ?arity_cuts ?keep_mapping
    ~preset:(fun seg -> Ok (seeded_preset ~limits seg))
    ~zero_sched:(fun tns -> Sched.zero_expansion ~limits tns)
    ~static_indices opt

let seeded_fission_replay ~plan ~schedule ~scatter_packets ~limits ~static_indices opt =
  Sched.replay_result ~scatter_packets ~promote_locals:true ~plan ~schedule
    ~preset:(fun seg -> Ok (seeded_preset ~limits seg))
    ~zero_sched:(fun tns -> Sched.zero_expansion ~limits tns)
    ~static_indices opt

(* gh-ocannl-1348: a segment no sketch takes gets its accumulations' reduction loops sunk below
   their write loops, then the default preset of the interchanged code: the number of [Swap]s and
   the schedule, or [None] where nothing sinks. *)
let seeded_sunk_schedule ~limits ~accum_prec ~static_indices seg =
  match reduction_sink ~accum_prec seg with
  | [] -> None
  | swaps ->
      Option.map
        (apply_if_legal ~static_indices (fun () -> swaps) seg)
        ~f:(fun swapped -> (List.length swaps, swaps @ seeded_preset ~limits swapped))

(* The seeded plan's fission/replay step on [opt], the routine its split (if any) has been applied
   to: the segmentation and [Sched.fission_segmented]'s tuples, and whether the plan's segments
   applied. Where the plan has none, or its segmentation/replay returns [Error], falls back to the
   default pipeline's own segments ([maybe_default_schedules]'s, derived the same way). A plan
   segment is matched by position, as a replayed segmentation is; a slice whose code is not the
   decided one's keeps its preset. With [~fallback:false] (a seeded single, gh-ocannl-1664) a plan
   that does not apply returns its refusal instead of compiling the default segments: the single is
   then a decline, not a second timing of the default pipeline under the single's label. Post-replay
   parallel validation stays outside this fallback, matching the original [match ... | exception]
   boundary: a validation failure on applied segments is not caught as a replay fallback. *)
let seeded_replay_fission ?(fallback = true) ~scatter_packets ~limits ~accum_prec ~static_indices
    segments (opt : LL.optimized) : (Sched.fission * bool, Sched.refusal) Result.t =
  let default () =
    Result.map
      (seeded_fission
         ?keep_mapping:(Sched.fission_keep_mapping ~is_gpu:true ~limits)
         ~scatter_packets ~limits ~static_indices opt)
      ~f:(fun segmented -> (segmented, false))
  in
  match segments with
  | None -> default ()
  | Some (plan, segs) -> (
      let segs = Array.of_list segs in
      let digest seg = SC.digest (SC.canonicalize ~static_indices ~with_placements:false seg) in
      let schedule i seg =
        match segs.(i) with
        | Seeded_sketch { digest = d; params = p } when String.equal d (digest seg) ->
            Result.map (sketch_schedule ~accum_prec ~p seg) ~f:Option.some
        | Seeded_sunk { digest = d; _ } when String.equal d (digest seg) ->
            Ok (Option.map (seeded_sunk_schedule ~limits ~accum_prec ~static_indices seg) ~f:snd)
        | Seeded_preset | Seeded_sketch _ | Seeded_sunk _ -> Ok None
      in
      match seeded_fission_replay ~plan ~schedule ~scatter_packets ~limits ~static_indices opt with
      | Ok segmented -> Ok (segmented, true)
      | Error _ as refused when not fallback -> refused
      | Error cause ->
          logf "seeded_default: the seeded pipeline FAILED to apply (%s); using the default"
            (Outcome.detail_of_cause cause);
          default ())

let not_dispatched_origin = function
  | Outcome.Cache_replay -> "cache_replay"
  | Outcome.Candidate | Outcome.Advisory | Outcome.User_schedule -> "candidate"

(* gh-ocannl-1480, gh-ocannl-1560: every whole-routine transform ahead of fission applies through
   here -- the split-reduce prelude, in the search's candidates, their replays and the seeded plan.
   Blind to node bounds candidates, so its trailing fold is a function of the code alone: the
   segments fission cuts from the result are what a replay's digests check, and a bounds candidate
   proposed by a link between a candidate's compile and the winner's replay (on GPU the search's
   first candidate compiles before anything has linked) used to fold a gather guard in the replay
   only -- the saved segmentation "no longer applied" and the untuned default shipped. Plan
   derivation also calls this outside the scope of {!candidate_transform}. *)
let apply_before_fission ~static_indices prelude (opt : LL.optimized) :
    (LL.optimized, Sched.refusal) Result.t =
  if List.is_empty prelude then Ok opt
  else LL.without_node_bounds (fun () -> Sched.apply_classified ~static_indices prelude opt)

(* gh-ocannl-1664: the seeded singles' menu -- the keyed segments of the seeded plan's OWN
   segmentation, cut as an [F_seeded] candidate cuts it (the plan's split prelude applied
   whole-routine, then its recorded segmentation replayed), each with the seeds the search proposes
   for a segment ({!search_seed_params}). Empty where the plan has no segmentation of its own or its
   segmentation no longer applies. *)
let seeded_single_seeds ?census ?(scatter_packets = false) ~capabilities ~is_gpu ~is_cpu ~limits
    ~static_indices (plan : seeded_plan) (opt : LL.optimized) : segment_seeds list =
  match plan.sp_segments with
  | None -> []
  | Some (segmentation, _) -> (
      let open Result_syntax in
      match
        let* opt = apply_before_fission ~static_indices (split_reduce_prelude plan.sp_split) opt in
        seeded_fission_replay ~plan:segmentation
          ~schedule:(fun _ _ -> Ok None)
          ~scatter_packets ~limits ~static_indices opt
      with
      | Error _ -> []
      | Ok { Sched.tuples; _ } ->
          List.filter_map (keyed_segments ~static_indices segmentation tuples)
            ~f:(fun (key, pre, _) ->
              let where = "tune seeded segment " ^ seg_key_tag key in
              match search_seed_params ?census ~capabilities ~is_gpu ~is_cpu ~limits ~where pre with
              | [] -> None
              | params -> Some (key, pre, params)))

(* The replay a saved fissioned form compiles under ({!Sched.fission_replay}): the routine cut where
   the saved segments say, the [i]th segment given the [i]th saved schedule -- by position, never by
   digest: the digest leaves placements out, and two segments of one structure can differ in
   placements, hence in kind and schedule. The replay-validity check rides on the same position: the
   segment cut there must be the one its schedule was saved against, otherwise the entry no longer
   applies and the candidate fails (a cache replay then re-searches) rather than running a segment
   under a schedule saved for other code. The check compares the STRUCTURAL canon
   ([with_placements:false]): placement classes can render differently across compilation lineages
   on byte-identical segments (decided in one, undecided in the other -- e.g. tuning with
   [timing_ctx]), which used to fail winner replays wholesale. *)
let saved_fission_replay ~static_indices (saved : SC.saved_segment list) =
  let segs = Array.of_list saved in
  let schedule i seg =
    let seg_canon = SC.canonicalize ~static_indices ~with_placements:false seg in
    let s = segs.(i) in
    if not (String.equal (SC.digest seg_canon) s.SC.seg_digest) then
      Error
        (Outcome.Illegal_schedule
           {
             check = "Autotune.fission_replay";
             detail =
               Printf.sprintf
                 "segment %d differs from the one its schedule was saved against: the saved \
                  segmentation no longer applies"
                 i;
           })
    else Result.map (SC.of_saved seg_canon s.SC.seg_saved) ~f:(fun (sched, _) -> Some sched)
  in
  (SC.segmentation_of saved, schedule)

(* gh-ocannl-1560: the [autotune_strict_replay] check. Read per search, so a test can state it for
   one search. *)
let strict_replay_enabled () =
  Utils.get_global_flag ~default:false ~arg_name:"autotune_strict_replay"

(* Whether a fissioned candidate's saved form replays: the code a winner's replay
   ({!Autotune_core.Make.tune}'s [winner_compile]) or a cache hit would derive from it -- the saved
   prelude decoded and applied, then the saved segmentation cut with every saved schedule
   digest-checked by position and applied -- rebuilt now, after the candidate's own link, on
   [base_opt] and [pristine] (the candidate's lowering as its transform received it). [None] when it
   replays, else the refusal's detail. A whole-routine form has no segmentation to check: its replay
   decodes its schedule against [canon] and checks no digest. Point-in-time: it sees the process
   state of this moment, so it catches a transform reading state the candidate's own link changed
   (gh-ocannl-1480's CUDA shape, where the first candidate's link uploads the index tensor) and any
   encoding asymmetry between what a candidate records and what a replay reads back
   (gh-ocannl-1480's single-kernel head zero), not state a later, unrelated link changes. *)
let strict_replay_refusal ~static_indices ~canon ~limits ~scatter_packets ~is_gpu
    ~(pristine : LL.optimized) form =
  match form with
  | Whole_saved _ -> None
  | Fiss_saved segs | Split_saved (_, segs) -> (
      let open Result_syntax in
      match
        let* opt =
          match form with
          | Split_saved (psaved, _) ->
              let* prelude, _ = SC.of_saved canon psaved in
              apply_before_fission ~static_indices prelude pristine
          | Whole_saved _ | Fiss_saved _ -> Ok pristine
        in
        let plan, schedule = saved_fission_replay ~static_indices segs in
        LL.without_node_bounds (fun () ->
            tuner_fission_replay ~scatter_packets ~is_gpu ~limits ~plan ~schedule
              ~preset:(fun _ -> Ok [])
              ~static_indices opt)
      with
      | Ok (_ : Sched.segmentation * _) -> None
      | Error cause -> Some (Outcome.detail_of_cause cause))

(* Whether a failure is the gate's pre-codegen refusal above. *)
let is_not_dispatched = function
  | Outcome.Classified { cause = Outcome.Not_dispatched _; _ } -> true
  | Outcome.Classified _ | Outcome.Fatal _ -> false

let is_device_memory = function
  | { Outcome.cause = Outcome.Resource_exceeded { resource = Outcome.Device_memory; _ }; _ } -> true
  | _ -> false

let outcome_verdict = function
  | Ok _ -> "compiled"
  | Error failure when is_not_dispatched failure -> "refused"
  | Error _ -> "failed"

(* The base stage's: it lowers and compiles nothing. *)
let lowering_verdict = function Ok _ -> "lowered" | Error _ -> "failed"
