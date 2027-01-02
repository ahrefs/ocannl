open Base

(* Config_key_scan follows bare names through includes. Keep the sketch and ranking keys reachable
   from [tune] through the seeded plan. The interface exports neither include. *)
include Sketch_families
open Autotune_types
open Autotune_timing
open Autotune_sites
include Autotune_ranking
open Autotune_spec
open Autotune_replay
module Sched = Ir.Schedule
module Sspace = Ir.Schedule_space
module LL = Ir.Low_level
module Outcome = Ir.Schedule_outcome
module SC = Ir.Schedule_cache
module CM = Ir.Cost_model

(** {2 Model-picked untuned defaults (gh-ocannl-491 task 3)}

    A drop-in for [Context.compile] that raises the untuned floor: with no measurement at all, the
    default pipeline and the sketch families are scored with the roofline model inside the compile's
    own transform seam, and the model-argmin schedule is applied. Advisory by construction — a
    candidate without model coverage is never picked over the default, ties go to the default, and
    any scoring or application failure falls back to the ordinary default pipeline. *)

(* What the model reports where it ranks nothing: the default pipeline, unscored. *)
let no_selection =
  {
    mc_label = "default";
    mc_model_ms = None;
    mc_rank_ms = None;
    mc_scored = 0;
    mc_skipped = 0;
    mc_rejected = 0;
    mc_excluded = 0;
    mc_placement_rank_ms = None;
  }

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

let model_default_enabled =
  lazy (Utils.get_global_flag ~default:false ~arg_name:"model_default_schedule")

(* gh-ocannl-514 phase 5: whether [model_default]'s family search lifts the tile-size lattice
   exclusions ([lift_geometry_lattice]) — the full dividing lattice searched under non-uniform
   bounds instead of the curated menus alone. Never affects [tune]'s seed lists. *)
let geometry_lattice_enabled =
  lazy (Utils.get_global_flag ~default:false ~arg_name:"model_default_geometry_lattice")

(* gh-ocannl-1254: a candidate's tile-MMA operand loads under the backend's own description of its
   arms: their load rule and fragment structure. *)
let model_operand_loads ~(capabilities : Ir.Backend_intf.codegen_capabilities) (opt : LL.optimized)
    =
  CM.operand_load_count ~capabilities opt

let apply_seeded_candidate ~accum_prec ~static_indices p pre =
  Result.bind (sketch_schedule ~accum_prec ~p pre) ~f:(fun sched ->
      Sched.apply_classified ~static_indices sched pre)

(* The branch-and-bound walk over the factored matmul family (gh-ocannl-514 phase 4), shared by
   [model_default] and the tests that drive it with stand-in limits and load rules: verdict-carrying
   children are the construction-time fathoms, and the bound is the schedule-invariant roofline
   floor — sketch completions share the base program's semantics, so [completion_floor] lower-bounds
   every one; it fathoms the whole family exactly when the incumbent already achieves it (the
   memory-bound kernels where the default preset is optimal) — raised per subtree by the committed
   staging decisions' certain traffic (phase 5, [sketch_path_traffic_floor]). The epilogue twins are
   the claiming family's root level (gh-ocannl-613), below the combined view's [family] root whose
   other child is refuted (gh-ocannl-1488), so they compete inside the walk, after the unfused
   leaves and at the threshold those tightened to, with the same bound and on the same stats ledger.
   Leaves whose scores tie exactly are ordered by their tile-MMA operand loads under
   [mma_operand_loads] (gh-ocannl-1254, {!model_operand_loads}): fewer load instructions win, so a
   staged twin that brings its operands in through [ldmatrix] beats its gathering twin of equal
   flops and bytes; a leaf with no tile-MMA site has no count and stays out of the comparison (its
   operands load by paths the count does not see), and the incumbent still wins every tie. The walk
   covers whichever family claims the lowering ({!sketch_family_tree}): the conv family is a tree
   under the same fusion root since gh-ocannl-697, and since gh-ocannl-1489 its committed row
   geometries raise the bound by their two staged operand tiles' certain traffic, so conv geometry
   subtrees fathom as matmul ones do. [None] = neither family has a site. *)
let model_family_search ?(on_rejected = fun () -> ()) ?(admit = fun _ -> true)
    ?(on_excluded = fun () -> ()) ?(coalesced = false) ~capabilities ~is_gpu ~is_cpu ~limits
    ~static_indices ~peak_flops ~peak_memory_bandwidth ~score ~incumbent (base_opt : LL.optimized) =
  let accum_prec = capabilities.Ir.Backend_intf.accum_prec in
  match sketch_family_tree ~capabilities ~is_gpu ~is_cpu ~limits base_opt with
  | None -> None
  | Some tree ->
      (* gh-ocannl-514 phase 5: the tile-size lattice beyond the curated menus enters the searched
         space when lifted (config [model_default_geometry_lattice]), and the bound is no longer
         uniform across the family — each subtree's committed staging decisions contribute their
         certain traffic ([sketch_path_traffic_floor]) on top of the schedule-invariant floor, so
         whole boxes of the lattice fathom without expansion. *)
      let tree = if Lazy.force geometry_lattice_enabled then lift_geometry_lattice tree else tree in
      let f = CM.completion_floor base_opt.LL.llc in
      let path_inc = sketch_path_traffic_floor ~limits base_opt in
      let bound_at inc =
        CM.roofline_seconds ?peak_flops ?peak_memory_bandwidth ~flops:f.CM.fr_flops
          ~bytes:(f.CM.fr_bytes + inc) ()
      in
      let applied p = Result.ok (apply_seeded_candidate ~accum_prec ~static_indices p base_opt) in
      let score_sketch p =
        if not (admit p) then (
          on_excluded ();
          None)
        else
          match applied p with
          | None ->
              on_rejected ();
              None
          | Some post -> score [ post ]
      in
      (* Computed only for leaves that tie; a leaf that cannot be applied scored nothing, so never
         reaches a tie. *)
      let tie_break p =
        match applied p with
        | None -> None
        | Some post -> (
            match model_operand_loads ~capabilities post with
            | CM.Loads n -> Some n
            | CM.No_tile_mma | CM.Undescribed -> None)
      in
      let best, stats =
        Sspace.search
          ~bound:(fun ~path _sub -> bound_at (path_inc path))
          ~incumbent ~tie_break ~score:score_sketch tree
      in
      (* gh-ocannl-1600: the coalesced layouts' leaves ({!coalesced_seed_params}, the menu [tune]
         seeds beside the family on the whole routine and on every segment), where the caller's
         score can tell one from its uncoalesced twin (the memory-transaction term). A structurally
         different lowering, so no bound of the family tree applies: the bounded menu is scored leaf
         by leaf, in its order, under the same admission and rejection accounting, and a leaf
         displaces the tree's pick (or the incumbent) only by strict improvement -- a tie keeps the
         uncoalesced pick. *)
      let best =
        if not coalesced then best
        else
          List.fold (coalesced_seed_params ~capabilities ~is_gpu ~is_cpu ~limits base_opt)
            ~init:best ~f:(fun acc p ->
              let threshold = match acc with Some (_, b) -> b | None -> incumbent in
              match score_sketch p with
              | Some sc when Float.(sc < threshold) -> Some (p, sc)
              | _ -> acc)
      in
      Some (best, stats, bound_at 0)

(** {2 The seeded untuned default (gh-ocannl-1324)} *)

let seeded_choice_changed c =
  not (List.is_empty c.sd_seeded && List.is_empty c.sd_split && List.is_empty c.sd_sunk)

(* A matmul site's reduction extent: its innermost contraction loop's extent times every enclosing
   contraction loop's — for a backprop weight gradient, the batch-and-sequence product. *)
let site_reduction_extent (site : matmul_site) =
  List.fold site.m_ko ~init:site.m_nk ~f:(fun acc (_, n) -> acc * n)

(* CUDA and HIP only: the backends where the contraction sketches were measured (gh-ocannl-1183). *)
let seeded_default_backend (facts : Ir.Backend_intf.backend_facts) = facts.seeds_untuned_default
let reduction_sink_backend (facts : Ir.Backend_intf.backend_facts) = facts.sinks_untuned_reductions

let uses_seeded_incumbent ~facts choice =
  seeded_default_backend facts || seeded_choice_changed choice

(* The threshold [auto] falls back to where the device publishes no capacity (gh-ocannl-1253):
   gh-ocannl-1324's measured value. *)
let seed_gate_fallback = 32
let format_tag_rate = Option.value_map ~default:"none" ~f:Float.to_string

let format_tag_set key =
  Option.value_map ~default:"" ~f:(fun r -> Printf.sprintf " %s=%s" key (format_tag_rate (Some r)))

(* The gate rendered with every reading its decisions rest on: the staffed start's search shape
   ([seeded_start.gate_tag]) and the untuned compile's log line (gh-ocannl-1641: a survey of the
   seeding's decisions can then say which gate, and which launch fill, decided them). Destructure
   all fields of [CM.preset_rates] without [; _] so a new reading is a compile error here. *)
let seed_gate_tag = function
  | Min_reduction n -> Printf.sprintf "min_reduction=%d" n
  | Ranked
      {
        CM.capacity;
        cache_rate;
        scalar_rate;
        dram_rate;
        matrix_rate;
        gather_rate;
        fill;
        sector_rate;
        wg_capacity;
        copy_rate;
      } ->
      (* gh-ocannl-1495: the tile-MMA and device-gather rates only where set, so a gate without them
         keeps its tag. *)
      Printf.sprintf "ranked capacity=%s cache_rate=%s scalar_rate=%s dram_rate=%s%s%s%s"
        (Option.value_map capacity ~default:"none" ~f:Int.to_string)
        (format_tag_rate cache_rate) (format_tag_rate scalar_rate) (format_tag_rate dram_rate)
        (format_tag_set "matrix_rate" matrix_rate)
        (format_tag_set "gather_rate" gather_rate)
        (Option.value_map fill ~default:""
           ~f:(fun { Ir.Cost_model.fm_multiprocessors; fm_fill_threads; fm_chains } ->
             if fm_chains > 1 then
               Printf.sprintf " fill=%dx%dc%d" fm_multiprocessors fm_fill_threads fm_chains
             else Printf.sprintf " fill=%dx%d" fm_multiprocessors fm_fill_threads))
      (* gh-ocannl-1600: likewise only where set. *)
      ^ format_tag_set "sector_rate" sector_rate
      ^ (match wg_capacity with
        | Capacity n -> Printf.sprintf " wg_capacity=%d" n
        | Auto | Disabled -> "")
      ^ format_tag_set "copy_rate" copy_rate

(* The untuned pipeline can still split or sink reductions on a backend without sketches. Its
   effective zero threshold then comes from the capability, before any config lookup. *)
let backend_seed_refusal ~facts =
  if seeded_default_backend facts then None
  else Some "backend capability seeds_untuned_default=false"

let seed_gate_diagnostic_tag ~facts gate =
  Option.value_or_thunk (backend_seed_refusal ~facts) ~default:(fun () -> seed_gate_tag gate)

let configured_seed_refusal = "gpu_default_sketch_min_reduction=0"
let sketch_seeding_off reason = "sketch seeding is off (" ^ reason ^ ")"

(* Both automatic variants use the ranked gate. The legacy score predates the operand-delivery
   charge, which includes the staged-copy term and its launch tail. *)
let seed_gate_setting () =
  Utils.registered_keyword ~arg_name:"gpu_default_sketch_min_reduction"
    ~expected:"auto, auto-legacy or a non-negative integer (0 disables the seeded default)"
    ~parse:(function
    | "auto" -> Some (`Auto `Delivery)
    | "auto-legacy" -> Some (`Auto `Legacy)
    | raw -> (
        match Int.of_string_opt raw with Some n when n >= 0 -> Some (`Threshold n) | _ -> None))

(* The seeded geometries in preference order: the largest block tile first, for its operand reuse,
   then the 4x4 register tile at a smaller block, then the 2x2 register tiles, which put four times
   as many threads on the same outputs. A geometry is taken once its launch has [seeded_min_blocks]
   blocks — about two per multiprocessor on the RTX 5070 Ti (70 SMs), more per compute unit on the
   HIP parts — so a small output does not leave most of the device idle behind a few large tiles. *)
(* gh-ocannl-1348: whether the untuned compile sinks the reduction loops of the segments it does not
   seed below their write loops ({!reduction_sink}). *)
let reduction_sink_enabled () = Utils.registered_flag ~arg_name:"gpu_default_reduction_sink"

let seeded_geometries =
  [ (64, 64, 8, 4, 4); (32, 32, 8, 4, 4); (32, 32, 16, 2, 2); (16, 16, 8, 2, 2); (16, 16, 8, 4, 4) ]

let seeded_min_blocks = 128

let plain_gpu_matmul p =
  p.sk_gpu && (not p.sk_conv) && (not p.sk_epilogue) && Option.is_none p.sk_coalesce
  && (not p.sk_batch_inner) && Option.is_none p.sk_swizzle && p.sk_depth = 1 && p.sk_warps = 1

let scalar_blocktile p = plain_gpu_matmul p && not p.sk_mma

(* The untuned split runs on every hardware-grid backend that admits it (CUDA, HIP, Metal;
   gh-ocannl-1325, gh-ocannl-1412, gh-ocannl-2506). It was CUDA's alone until its first pass ran the
   block loop outside the cell loops ([sr_block_hoist]): with the lanes walking the blocks, the HIP
   b256 step went from 885 to 1256 ms on gfx1151's unified memory where CUDA's caches absorbed the
   scattered loads. *)
let seeded_split_backend (facts : Ir.Backend_intf.backend_facts) = facts.splits_untuned_reductions

(* gh-ocannl-1331: whether a search on a backend with [facts] can read the [Search_shaping] key
   [key]: the seeded plan's keys where {!seeded_settings} resolves them (its backend tests come
   first, so another backend never reads them), the seeded-singles setting where the backend seeds
   sketches, the register-tile twin gate where the matmul family's CPU branch reads it
   ([matmul_flavor_tree]'s [is_cpu] arm), and the default pipeline's keys per
   {!Sched.search_shaping_key_read}. *)
let search_shaping_key_read ~facts key =
  match key with
  | "autotune_register_tile_rm_twin" -> Ir.Backend_intf.renders_on_host_pool facts
  | "gpu_default_sketch_min_reduction" | "autotune_seeded_singles" -> seeded_default_backend facts
  | "gpu_default_reduction_sink" -> reduction_sink_backend facts
  | "gpu_default_split_reduce_min_serial" -> seeded_split_backend facts
  | _ -> Sched.search_shaping_key_read ~facts key

let search_shaping_identity ~facts ~limits =
  Utils.config_class_fingerprint ~reads:(search_shaping_key_read ~facts)
    ~resolve:(Sched.resolve_search_shaping_value limits)
    Utils.Search_shaping

let seeded_split_min_serial () =
  match Utils.registered_int ~arg_name:"gpu_default_split_reduce_min_serial" with
  | n when n >= 0 -> n
  | n ->
      raise
        (Utils.Invalid_config_value
           {
             key = "gpu_default_split_reduce_min_serial";
             value = Int.to_string n;
             expected = "a non-negative integer (0 disables the untuned split)";
           })

(* The first pass's thread count a split aims for: every output cell gets [num_blocks] partial sums
   computed in parallel. About two waves of the RTX 5070 Ti's 70 multiprocessors at 256 threads
   each; deliberately a constant rather than a device query, so that which split the plan takes --
   hence the summation order, hence the result -- depends on the routine alone. *)
let seeded_split_threads = 32768

(* The split-reduce block counts a search times on a GPU, smallest first. *)
let gpu_split_blocks = [ 32; 128; 512 ]

(* The untuned plan's split reductions (gh-ocannl-1325): the {!split_reduce_sites} -- so the split's
   own legality and the gh-537 enabling interchange are the search's -- whose serial chain per
   output cell (the accumulation's trip count over its cell count) is at least [min_serial], each at
   the block count of the search's menu ({!gpu_split_blocks}, at most half the split loop) that
   comes closest to {!seeded_split_threads} first-pass threads without exceeding it, else the
   smallest. A scatter site ([Set_dynamic]) is left to the search.

   The block count also stays within the square root of the chain (gh-ocannl-1414): the combine
   reads one partial per block, so beyond it the combine's serial chain outgrows the first pass's. A
   1024-row chain into one cell would otherwise take 512 blocks of 2 rows each; it takes 32 of 32.
   The cap binds the fallback too: a chain shorter than 32 * 32, reachable only below the default
   threshold, is not split. Every split of gh-ocannl-1325's b256 measurement chains 32768 rows and
   keeps its count. *)
let seeded_split_sites ~facts ~min_serial ~static_indices (opt : LL.optimized) :
    (sr_site * int) list =
  if min_serial <= 0 || not (seeded_split_backend facts) then []
  else
    List.filter_map (split_reduce_sites ~static_indices opt) ~f:(fun s ->
        let chain = s.sr_cost / s.sr_out in
        if s.sr_dynamic || chain < min_serial then None
        else
          let fitting =
            List.filter (List.rev gpu_split_blocks) ~f:(fun b ->
                2 * b <= s.sr_red && b * b <= chain)
          in
          match List.find fitting ~f:(fun b -> s.sr_out * b <= seeded_split_threads) with
          | Some b -> Some (s, b)
          | None -> Option.map (List.last fitting) ~f:(fun b -> (s, b)))

(* The site refinement of a segmentation (gh-ocannl-574's [arity_cuts] pieces, gh-ocannl-1413):
   [coarse] and [fine] are two segmentations of one routine as [(first unit, kind, units,
   pre-schedule slice)] per segment, and [seed kind pre] decides a segment's seed. They are compared
   block by block, a block being a maximal run of units whose two ends are segment boundaries in
   both, and a block takes its fine segments when more of them seed than of its coarse ones; every
   other block keeps its coarse segments, so no launch is added that buys no seed.

   A kernel has one launch geometry, so a sketch tiles one product per segment and covers the others
   only untiled ([companion_geometry]), and a companion that cannot follow the site's full arity
   refutes every seed of the segment. Fission keeps a weight gradient with the bias gradient
   reducing the same rows, and a projection's weight gradient with its input's data gradients
   ([w_k.grad] with the two [x.grad] products and [w_q.grad] in a transformer layer): the fine
   segments give each its own kernel. A block, not a single coarse segment, because the finer cuts
   can also move a boundary: attention's score product shares its coarse segment with the row
   maximum's initialization, which the fine segmentation keeps with the maximum instead -- the
   segments [(qk, init) (max)] become [(qk) (init, max)], and no coarse segment is partitioned
   exactly. Returns the refined segmentation, each segment with its decided seed, and the number of
   coarse segments replaced. *)
let refine_segments ~coarse ~(fine : _ list option Lazy.t) ~seed =
  let decide (at, kind, n, pre) = (at, kind, n, seed kind pre, pre) in
  let seeds segs = List.count segs ~f:(fun (_, _, _, s, _) -> Option.is_some s) in
  let end_of (at, _, n, _) = at + n in
  (* The blocks, as [(coarse segments, fine segments)] in order; [None] when the two do not cover
     the same units. *)
  let rec blocks acc cb fb coarse fine =
    match (coarse, fine) with
    | [], [] when List.is_empty cb && List.is_empty fb -> Some (List.rev acc)
    | c :: cs, f :: fs ->
        if end_of c = end_of f then
          blocks ((List.rev (c :: cb), List.rev (f :: fb)) :: acc) [] [] cs fs
        else if end_of c < end_of f then blocks acc (c :: cb) fb cs fine
        else blocks acc cb (f :: fb) coarse fs
    | _ -> None
  in
  match Option.bind (Lazy.force fine) ~f:(blocks [] [] [] coarse) with
  | None -> (List.map coarse ~f:decide, 0)
  | Some blocks ->
      let segs, refined =
        List.fold blocks ~init:([], 0) ~f:(fun (acc, refined) (cb, fb) ->
            let whole = List.map cb ~f:decide in
            match fb with
            | [ _ ] when List.length cb = 1 -> (List.rev_append whole acc, refined)
            | _ ->
                let pieces = List.map fb ~f:decide in
                if seeds pieces > seeds whole then
                  (List.rev_append pieces acc, refined + List.length cb)
                else (List.rev_append whole acc, refined))
      in
      (List.rev segs, refined)

let no_seeded_choice =
  { sd_seeded = []; sd_sunk = []; sd_refined = 0; sd_split = []; sd_fell_back = false }

(* Resolve each component only on backends that use it, so a malformed CUDA/HIP threshold cannot
   break the sink-only Metal compile. *)
let seeded_settings ?min_reduction ?seed_gate ?min_serial ?reduction_sink:sink_override ~facts
    ~configured_gate () =
  let gate () =
    if not (seeded_default_backend facts) then Min_reduction 0
    else
      match (seed_gate, min_reduction) with
      | Some _, Some _ ->
          invalid_arg "Autotune.seeded_transform: pass ~min_reduction or ~seed_gate, not both"
      | Some g, None -> g
      | None, Some n -> Min_reduction n
      | None, None -> configured_gate ()
  in
  let gate_off () = match gate () with Min_reduction n -> n <= 0 | Ranked _ -> false in
  (* Resolved only where the split runs, so a malformed value breaks no compile that ignores it. *)
  let min_serial () =
    if not (seeded_split_backend facts) then 0
    else match min_serial with Some n -> n | None -> seeded_split_min_serial ()
  in
  let sink_enabled () =
    reduction_sink_backend facts
    && Option.value_or_thunk sink_override ~default:reduction_sink_enabled
  in
  if
    (not
       (seeded_default_backend facts || reduction_sink_backend facts || seeded_split_backend facts))
    || (not (Sched.automatic_schedule_active ~facts))
    || (not (Sched.default_pipeline_fissions ()))
    || (gate_off () && min_serial () <= 0 && not (sink_enabled ()))
  then None
  else Some (gate (), min_serial (), sink_enabled ())

(* The split reductions first, whole-routine and before any segmentation, as the search's [F_split]
   seeds apply them: the partials edge each split mints is what fission cuts the two passes apart
   at, and every later step -- the default segments, the seeding -- works on the split routine. A
   copy of the traced store only, as the search's [F_split] candidates rebase: the placement table
   is the caller's, which the partials nodes the prelude mints must be registered in for the routine
   to link. A prelude that fails leaves at most placements for nodes no routine mentions, and the
   routine unsplit. *)
let seeded_split ~facts ~min_serial ~static_indices (opt : LL.optimized) =
  match seeded_split_sites ~facts ~min_serial ~static_indices opt with
  | [] -> (opt, [])
  | sites -> (
      match
        (* Blind to node bounds, as the search's prelude is (gh-ocannl-1480): the plan's seeded
           digests are taken on these segments, and an [F_seeded] candidate replays the prelude. *)
        apply_before_fission ~static_indices (split_reduce_prelude sites) opt
      with
      | Ok split_opt ->
          logf "seeded_default: %d reduction(s) split: %s" (List.length sites)
            (String.concat ~sep:", " (List.map sites ~f:split_site_label));
          (split_opt, sites)
      | Error cause ->
          logf "seeded_default: the split reductions FAILED to apply (%s); left unsplit"
            (Outcome.detail_of_cause cause);
          (opt, []))

(* gh-ocannl-1697: [plan] re-derived with [split] for its split prelude: the prelude applied to
   [opt] (the lowering [plan] was derived on), then the plan's own decision rule over the split
   routine, as {!seeded_plan} derived it -- its rule is the plan's [sp_start] -- so a seeded split
   single is the plan with one site's choice changed, every segment the change leaves alone decided
   as the plan decided it (by the same rule on the same code, which [memo] shares rather than
   probing again). [None] for a plan without a rule, or where the prelude does not apply. *)
let seeded_resplit ?memo (plan : seeded_plan) split (opt : LL.optimized) =
  Option.bind plan.sp_start ~f:(fun start ->
      start.rederive (Option.value_or_thunk memo ~default:seeded_memo) split opt)

module Seeded_untimed = struct
  (* Qualified calls keep the ranking overrides in the seeded plan's configuration reach. *)
  [@@@alert "-untimed_limits"]

  (* Every reading the per-segment decisions rest on (gh-ocannl-1442, gh-ocannl-1479,
     gh-ocannl-2516): the staffed start re-decides on the search's own segments, which the plan
     digest does not cover. Model-ordered geometry selection reads the ranking rates on both
     positive-threshold and delivery-mode ranked gates. *)
  let selection_tag ~limits gate =
    let occ_tag ~(wg_capacity : CM.occupancy_policy) =
      match wg_capacity with Disabled -> " occ=off" | Auto | Capacity _ -> ""
    in
    (* Destructure all fields of [CM.rates] without [; _] so a new leaf-only reading is a compile
       error here, matching {!seed_gate_tag}'s exhaustiveness over [CM.preset_rates]. *)
    let extra_rates ({ CM.preset = _; idle_rate; shared_rate; sync_rate; lane_width } : CM.rates) =
      format_tag_set "idle_rate" idle_rate
      ^ format_tag_set "shared_rate" shared_rate
      ^ format_tag_set "barrier_rate" sync_rate
      ^ if lane_width > 1 then Printf.sprintf " lane_width=%d" lane_width else ""
    in
    match gate with
    | Min_reduction n when n <= 0 -> seed_gate_tag gate
    | Min_reduction _ ->
        let model_tag =
          match envelope ~limits with
          | None, None -> ""
          | _ ->
              let r = Autotune_ranking.Ranking_untimed.ranking_rates ~limits in
              " "
              ^ seed_gate_tag (Ranked r.CM.preset)
              ^ occ_tag ~wg_capacity:r.CM.preset.wg_capacity
              ^ extra_rates r
        in
        seed_gate_tag gate ^ model_tag
    | Ranked ({ CM.wg_capacity; copy_rate; _ } as g) ->
        seed_gate_tag gate ^ occ_tag ~wg_capacity
        ^
        if Option.is_some copy_rate then
          extra_rates (Autotune_ranking.Ranking_untimed.leaf_rates ~limits g)
        else ""

  (* The [auto] gate shares the copy rate with leaf ranking. [admission_rates] keeps thread-only
     fill and omits shared-load pricing for the preset comparison. On CUDA, warp fill corrected two
     choices against two-thread presets, but even with shared pricing and direct deduplication two
     slower sketches still won the comparison (gh-ocannl-2375). *)
  let seeded_default_gate ~limits =
    match seed_gate_setting () with
    | `Threshold n -> Min_reduction n
    | `Auto pricing -> (
        (* The fallback is for a device nothing has calibrated -- no advisory and no override. An
           explicit [none] override is a calibration too (no DRAM tier, or uncharged re-reads): its
           ranking stands, even when both tiers resolve to [None]. *)
        let stated override =
          match Ranking_override.force override with `Advisory -> false | `Off | `Value _ -> true
        in
        let explicit =
          stated Autotune_ranking.Ranking_untimed.cache_capacity_override
          || stated Autotune_ranking.Ranking_untimed.cache_bandwidth_override
        in
        match
          ( fst (Autotune_ranking.Ranking_untimed.ranking_capacity ~limits),
            Autotune_ranking.Ranking_untimed.ranking_cache_bandwidth ~limits )
        with
        | None, None when not explicit -> Min_reduction seed_gate_fallback
        | capacity, cache_rate ->
            Ranked
              {
                CM.capacity;
                cache_rate;
                scalar_rate = Autotune_ranking.Ranking_untimed.ranking_issue_rate ~limits;
                dram_rate = Autotune_ranking.Ranking_untimed.ranking_dram_bandwidth ~limits;
                matrix_rate = Autotune_ranking.Ranking_untimed.ranking_mma_rate ~limits;
                gather_rate = Autotune_ranking.Ranking_untimed.ranking_device_gather_rate ~limits;
                fill = Autotune_ranking.Ranking_untimed.ranking_fill_model ~limits;
                sector_rate = Autotune_ranking.Ranking_untimed.ranking_transaction_rate ~limits;
                wg_capacity = Autotune_ranking.Ranking_untimed.ranking_workgroup_capacity ~limits;
                copy_rate =
                  (match pricing with
                  | `Delivery -> Autotune_ranking.Ranking_untimed.ranking_staged_copy_rate ~limits
                  | `Legacy -> None);
              })

  (* gh-ocannl-2543: compare the single-warp matrix tile to the scalar blocktile only where the
     score accounts for both deliveries and the thread fill of each launch. A supplied Ranked gate
     owns its readings, including explicit overrides. *)
  let ranks_seeded_matrix ~limits (g : CM.preset_rates) =
    let positive = Option.exists ~f:(fun r -> Float.(r > 0.)) in
    positive g.matrix_rate && positive g.copy_rate && Option.is_some g.fill
    && (Option.is_some g.capacity || Option.is_some g.cache_rate)
    && positive (fst (envelope ~limits))
    && Utils.registered_flag ~arg_name:"model_default_tensorize"

  (* A plain leaf can still carry other nests. Those companions would run on just one warp. Only the
     product's own covering initialization belongs with it. *)
  let pure_matmul site (opt : LL.optimized) =
    match LL.nonempty_stmts opt.LL.llc with
    | [ _ ] -> true
    | [ init; _ ] -> Option.exists (LL.zero_initializer_target init) ~f:(Ir.Tnode.equal site.m_d)
    | _ -> false

  let seeded_matrix_filter ~(capabilities : Ir.Backend_intf.codegen_capabilities) ~accum_prec site
      opt =
    let prec tn round = Option.value round ~default:(Lazy.force tn.Ir.Tnode.storage_prec) in
    let a_prec = prec site.m_a site.m_a_round and b_prec = prec site.m_b site.m_b_round in
    let d_prec = Lazy.force site.m_d.Ir.Tnode.storage_prec in
    let single p = Ir.Ops.equal_prec p Ir.Ops.single in
    (* QK at K=32 lost even with staging. The first winning attention product in the gh-ocannl-2360
       attribution (softmax times V) reduced 128 terms. *)
    if
      site_reduction_extent site >= 128
      && pure_matmul site opt && Ir.Ops.is_narrow_float a_prec && Ir.Ops.is_narrow_float b_prec
      && single (accum_prec d_prec)
      && single (capabilities.accum_prec d_prec)
    then fun p ->
      plain_gpu_matmul p && p.sk_mma && p.sk_bk > 0
      && Option.exists
           (capabilities.mma_arm ~a_prec ~b_prec ~d_prec ~scope:(matmul_mma_scope site ~bk:p.sk_bk))
           ~f:(fun arm -> single arm.arm_accumulator)
    else fun _ -> false

  (* gh-ocannl-1600: whether [model_default] (and model-ordered untuned seeding, gh-ocannl-2516)
     ranks the coalesced layouts: only where the terms that tell them apart are priced -- the
     memory-transaction rate (with the lane group's width stated), and a geometry term: the
     occupancy factor (its workgroup capacity, the device residency and the fill model's
     multiprocessor count) or, since gh-ocannl-1821, the staged-copy term (its rate and a fill
     model, whose launch tail it switches on). A coalesced layout never changes which lanes read
     contiguous cells (its transactions equal its twin's); what it adds is geometry the uncoalesced
     site cannot reach -- deep-K tiles and wider block tiles at a merged contraction -- which only
     those terms order: the occupancy factor by their workgroup memory, the copy term by their
     operands' reuse across the block. *)
  let ranks_coalesced_with ~limits ~fill ~sector_rate ~wg_capacity ~copy_rate =
    let fill = Option.is_some fill in
    Option.is_some sector_rate
    && ((match (wg_capacity : CM.occupancy_policy) with
          | Capacity _ -> true
          | Auto | Disabled -> false)
        (* The occupancy factor needs the residency and a multiprocessor count too (segments_legs):
           a capacity that prices nothing must not admit what only it ranks. *)
        && Option.is_some
             (Ir.Backend_intf.untimed_limits limits.Ir.Backend_intf.untimed).max_resident_threads
        && fill
       || (Option.is_some copy_rate && fill))
    && Option.is_some (Autotune_ranking.Ranking_untimed.pricing_wavefront ~limits)

  let model_ranks_coalesced ~limits =
    ranks_coalesced_with ~limits
      ~fill:(Autotune_ranking.Ranking_untimed.ranking_fill_model ~limits)
      ~sector_rate:(Autotune_ranking.Ranking_untimed.ranking_transaction_rate ~limits)
      ~wg_capacity:(Autotune_ranking.Ranking_untimed.ranking_workgroup_capacity ~limits)
      ~copy_rate:(Autotune_ranking.Ranking_untimed.ranking_staged_copy_rate ~limits)

  let is_seeded_tile_shape p =
    match p.sk_coalesce with
    | Some Coalesce_columns ->
        List.exists seeded_geometries ~f:(fun (bm, bn, bk, tm, tn) ->
            p.sk_bm = bm && p.sk_bn = bn && p.sk_bk = bk && p.sk_tm = tm && p.sk_tn = tn)
    | _ ->
        List.exists seeded_geometries ~f:(fun (bm, bn, _bk, tm, tn) ->
            p.sk_bm = bm && p.sk_bn = bn && p.sk_tm = tm && p.sk_tn = tn)

  (* gh-ocannl-2516: enumerate eligible untuned seed candidates for one segment in fallback
     preference order (uncoalesced [seeded_geometries] first, ordered by [blocks >=
     seeded_min_blocks] then descending [threads], followed by numerics-preserving coalesced scalar
     blocktiles when [rank_coalesced] holds, then eligible staged matrix tiles). [Error] names the
     refusing gate, for the seeding census (gh-ocannl-1407). *)
  let seeded_candidates_with ?capabilities ~matrix ~limits ~min_reduction ~rank_coalesced
      (seg : LL.optimized) : (sketch_params list, string) Result.t =
    match detect_matmul_canonical seg with
    | None -> Error "no matmul site"
    | Some (site, _, _) when site_reduction_extent site < min_reduction ->
        Error
          (Stdlib.Format.asprintf "site %a: reduction extent %d is under the seeding threshold %d"
             Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name site.m_d) (site_reduction_extent site)
             min_reduction)
    | Some ((site, prefix, canonical_opt) as canonical) ->
        let tree =
          matmul_sketch_tree_of_canonical ?capabilities ~is_gpu:true ~is_cpu:false ~limits canonical
        in
        let all = Sspace.leaves tree in
        let leaves = List.filter all ~f:scalar_blocktile in
        let batch = List.map (site.m_bo @ site.m_bi) ~f:snd in
        let prefer_batch_grid_by ~params xs =
          match List.filter xs ~f:(fun x -> (params x).sk_batch_grid) with
          | [] -> xs
          | grid when not (List.is_empty batch) -> grid
          | _ -> xs
        in
        (* A batched site's batch loops launch as grid blocks where the device's [.z] cap admits
           them (the tree refutes the flavor otherwise); serial inside each block otherwise. *)
        let prefer_batch_grid = prefer_batch_grid_by ~params:Fn.id in
        let leaves = prefer_batch_grid leaves in
        let blocks p =
          (site.m_ni + p.sk_bm - 1)
          / p.sk_bm
          * ((site.m_nj + p.sk_bn - 1) / p.sk_bn)
          * if p.sk_batch_grid then List.fold batch ~init:1 ~f:( * ) else 1
        in
        let threads p = blocks p * (p.sk_bm / p.sk_tm) * (p.sk_bn / p.sk_tn) in
        let ranked =
          List.filter_map seeded_geometries ~f:(fun (bm, bn, bk, tm, tn) ->
              List.find leaves ~f:(fun p ->
                  p.sk_bm = bm && p.sk_bn = bn && p.sk_bk = bk && p.sk_tm = tm && p.sk_tn = tn))
        in
        (* A block tile wider than the output pads it with cells every thread computes and discards
           — attention's value product (a 32-column output) under a 64-column tile wastes half its
           threads. Geometries padding the output by at most an eighth go first. *)
        let padded_dims ~ni ~nj p =
          8 * ((ni + p.sk_bm - 1) / p.sk_bm * p.sk_bm) * ((nj + p.sk_bn - 1) / p.sk_bn * p.sk_bn)
          > 9 * ni * nj
        in
        let padded p = padded_dims ~ni:site.m_ni ~nj:site.m_nj p in
        let ranked =
          match List.filter ranked ~f:(fun p -> not (padded p)) with [] -> ranked | snug -> snug
        in
        let enough_blocks, under_blocks =
          List.partition_tf ranked ~f:(fun p -> blocks p >= seeded_min_blocks)
        in
        let under_blocks_sorted =
          List.stable_sort under_blocks ~compare:(fun a b -> Int.compare (threads b) (threads a))
        in
        let uncoalesced = enough_blocks @ under_blocks_sorted in
        (* gh-ocannl-2516: when non-padded >= 32x32 tiles already saturate [seeded_min_blocks],
           16x16 tiles only add redundant probe cost during untuned seeding without winning against
           32x32/64x64 tiles. Retain 16x16 on tiny or narrow shapes where no >= 32x32 non-padded
           tile meets the block floor. *)
        let drop_small_tiles =
          List.exists enough_blocks ~f:(fun p -> p.sk_bm >= 32 && p.sk_bn >= 32 && not (padded p))
        in
        let keep_tile p = (not drop_small_tiles) || (p.sk_bm >= 32 && p.sk_bn >= 32) in
        let uncoalesced =
          match List.filter uncoalesced ~f:keep_tile with [] -> uncoalesced | xs -> xs
        in
        (* gh-ocannl-2516: when the ranking model admits coalesced layouts, include the
           numerics-preserving coalesced scalar blocktile leaves (preserving summation order bitwise
           per test/operations/coalesce_numerics) so untuned seeding can pick deep-K [coal-k] and
           merged-column [coal-n] schedules directly without hard-coding geometries. *)
        let coalesced =
          if
            (not rank_coalesced)
            || (not (List.is_empty prefix))
            || (List.is_empty site.m_bi && List.is_empty site.m_ko)
          then []
          else
            (* Judge padding on each prepared site, but prefer grid launches and fall back to padded
               tiles across both layouts together. *)
            let raw =
              coalesced_seeding ~site ?capabilities ~is_gpu:true ~is_cpu:false ~limits seg
              |> List.concat_map ~f:(fun v ->
                  match v.cv_output_dims with
                  | None -> []
                  | Some (ni, nj) ->
                      List.filter_map v.cv_seeds ~f:(fun p ->
                          if
                            Option.is_some p.sk_coalesce
                            && scalar_blocktile { p with sk_coalesce = None }
                            && is_seeded_tile_shape p && keep_tile p
                          then Some (p, padded_dims ~ni ~nj p)
                          else None))
              |> prefer_batch_grid_by ~params:fst
            in
            match List.filter_map raw ~f:(fun (p, padded) -> Option.some_if (not padded) p) with
            | [] -> List.map raw ~f:fst
            | snug -> snug
        in
        let candidates = uncoalesced @ coalesced in
        if List.is_empty candidates then
          Error
            (Stdlib.Format.asprintf
               "site %a: no seeded geometry is a scalar blocktile leaf of its family tree (%d such \
                leaves, %d refutations)"
               Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name site.m_d) (List.length leaves)
               (List.length (Sspace.refutations tree)))
        else
          (* Keep every scalar preference, including coalescing, on a price tie. *)
          let staged =
            match matrix with
            | None -> []
            | Some filter ->
                List.filter all ~f:(filter site canonical_opt)
                |> List.filter ~f:(fun p -> not (padded p))
                |> prefer_batch_grid
          in
          Ok (candidates @ staged)

  let threshold_candidates ?capabilities ~limits ~min_reduction ~rank_coalesced ~accum_prec seg =
    let matrix =
      Option.bind capabilities ~f:(fun capabilities ->
          Option.some_if
            (ranks_seeded_matrix ~limits
               (Autotune_ranking.Ranking_untimed.ranking_rates ~limits).preset)
            (seeded_matrix_filter ~capabilities ~accum_prec))
    in
    seeded_candidates_with ?capabilities ~matrix ~limits ~min_reduction ~rank_coalesced seg

  let seeded_candidates_judged ?capabilities ~limits ~min_reduction ~rank_coalesced seg =
    let caps = Option.value capabilities ~default:Ir.Backend_intf.no_codegen_capabilities in
    threshold_candidates ?capabilities ~limits ~min_reduction ~rank_coalesced
      ~accum_prec:caps.accum_prec seg

  (* gh-ocannl-2516: the two ways a seeding gate picks among its eligible [candidates], each probing
     under [Ir.Indexing.discarding_symbols], applying via [Sched.apply_classified] and validating
     via [validate_segments_for_model]. Typed refusals drop only that candidate; untyped exceptions
     escape as bugs (gh-ocannl-1390). [admit], when given, must accept the pick's code; otherwise
     the result is [Error] naming the top candidate that validated. *)
  let seeded_candidate_refusals () =
    let first_refusal = ref None in
    let record p cause =
      logf "seeded_default: %s declined on a segment; skipping" (sketch_params_label p);
      if Option.is_none !first_refusal then
        first_refusal :=
          Some (sketch_params_label p ^ " declined on the segment: " ^ Outcome.detail_of_cause cause)
    in
    (first_refusal, record)

  (* [valid] is the candidates that validated, in preference order, forced only as far as [admit]
     needs. *)
  let admitted_seeded_candidate ?admit ~first_refusal
      (valid : (sketch_params * LL.optimized) Sequence.t) =
    match Sequence.next valid with
    | None ->
        Error
          (Option.value !first_refusal ~default:"every seeded candidate declined on the segment")
    | Some ((top_p, top_post), rest) -> (
        match admit with
        | None -> Ok top_p
        | Some (admit_fn, refuse_msg) -> (
            if admit_fn top_post then Ok top_p
            else
              match Sequence.find rest ~f:(fun (_, post) -> admit_fn post) with
              | Some (p, _) -> Ok p
              | None -> Error (refuse_msg top_p)))

  (* The first candidate, in [candidates]' order (the pre-2516 preference), that applies and
     validates; nothing after it is probed. *)
  let first_viable_seeded_candidate ?admit ~limits ~accum_prec ~static_indices
      (candidates : sketch_params list) (pre : LL.optimized) : (sketch_params, string) Result.t =
    Ir.Indexing.discarding_symbols (fun () ->
        let first_refusal, record_refusal = seeded_candidate_refusals () in
        let viable =
          List.find_map candidates ~f:(fun p ->
              match apply_seeded_candidate ~accum_prec ~static_indices p pre with
              | Error cause ->
                  record_refusal p cause;
                  None
              | Ok post -> (
                  match validate_segments_result ~limits [ post ] with
                  | Error cause ->
                      record_refusal p cause;
                      None
                  | Ok [ post ] -> Some (p, post)
                  | Ok _ -> Some (p, post)))
        in
        admitted_seeded_candidate ?admit ~first_refusal (Sequence.of_list (Option.to_list viable)))

  (* Every candidate probed once and ordered by ascending [score] (ties, and a candidate the score
     cannot rate, retain list order within their class). Unrated matrix leaves drop out. Validation
     is lazy. *)
  let best_ranked_seeded_candidate ?admit ~capabilities ~limits ~accum_prec ~static_indices ~score
      (candidates : sketch_params list) (pre : LL.optimized) : (sketch_params, string) Result.t =
    Ir.Indexing.discarding_symbols (fun () ->
        let first_refusal, record_refusal = seeded_candidate_refusals () in
        let probed =
          List.filter_mapi candidates ~f:(fun idx p ->
              match apply_seeded_candidate ~accum_prec ~static_indices p pre with
              | Error cause ->
                  record_refusal p cause;
                  None
              | Ok post -> (
                  let refuse detail =
                    record_refusal p
                      (Outcome.Unsupported { feature = "seeded matrix tile"; detail });
                    None
                  in
                  let accepted () =
                    let ops = CM.accepted_tile_mma_flops ~capabilities post in
                    ops > 0
                    && ops
                       = List.sum
                           (module Int)
                           (CM.launch_contexts post.LL.llc)
                           ~f:(fun c -> if c.lc_tile_mma then c.lc_ops else 0)
                  in
                  try
                    if p.sk_mma && not (accepted ()) then refuse "backend declined tile-MMA work"
                    else
                      match score post with
                      | None when p.sk_mma -> refuse "no ranking score"
                      | s -> Some (idx, p, post, s)
                  with Outcome.Cause_at (_, cause) ->
                    record_refusal p cause;
                    None))
        in
        let ranked =
          List.sort probed ~compare:(fun (i1, _, _, s1) (i2, _, _, s2) ->
              match (s1, s2) with
              | Some a, Some b ->
                  let c = Float.compare a b in
                  if c <> 0 then c else Int.compare i1 i2
              | Some _, None -> -1
              | None, Some _ -> 1
              | None, None -> Int.compare i1 i2)
        in
        let valid =
          Sequence.filter_map (Sequence.of_list ranked) ~f:(fun (_, p, post, _) ->
              match validate_segments_result ~limits [ post ] with
              | Error cause ->
                  record_refusal p cause;
                  None
              | Ok [ post ] -> Some (p, post)
              | Ok _ -> Some (p, post))
        in
        admitted_seeded_candidate ?admit ~first_refusal valid)

  (* [capabilities] are the compiling context's, so the family's workgroup-memory refutation charges
     the tiles as the gate that judges the seeded kernel does ([Sched.kernel_workgroup_bytes],
     gh-ocannl-1330). gh-ocannl-2516: when the device has rated envelope limits and a launch fill
     model, ranks the eligible candidates through [segments_ranking] (preserving fallback preference
     order on exact ties, unrated limits, or absent launch fill). *)
  let seeded_params ?capabilities ~limits ~min_reduction (seg : LL.optimized) : sketch_params option
      =
    let rank_coalesced = model_ranks_coalesced ~limits in
    match seeded_candidates_judged ?capabilities ~limits ~min_reduction ~rank_coalesced seg with
    | Error _ -> None
    | Ok candidates -> (
        let peak_flops, peak_memory_bandwidth = envelope ~limits in
        match
          ( peak_flops,
            peak_memory_bandwidth,
            Autotune_ranking.Ranking_untimed.ranking_fill_model ~limits )
        with
        | None, None, _ | _, _, None -> Some (List.hd_exn candidates)
        | _, _, Some _ ->
            let caps = Option.value capabilities ~default:Ir.Backend_intf.no_codegen_capabilities in
            let accum_prec = caps.Ir.Backend_intf.accum_prec in
            let score post =
              Option.map
                (Autotune_ranking.Ranking_untimed.segments_ranking ~capabilities:caps ~peak_flops
                   ~peak_memory_bandwidth ~limits [ post ])
                ~f:fst
            in
            Result.ok
              (best_ranked_seeded_candidate ~capabilities:caps ~limits ~accum_prec
                 ~static_indices:[] ~score candidates seg))

  (* gh-ocannl-1253, the [auto] gate's test: the seeded sketch's ranking score strictly below the
     preset's, on the segment alone, under the gate's capacity and cache bandwidth. Either failing
     to build, to apply or to score keeps the preset. Only a typed refusal fails: any other
     exception is a builder or transform bug and propagates (gh-ocannl-1390).

     At reduction extent 3 on CUDA, raw direct pricing favored the slower sketch for a 1024x1024
     output initialized with [C *. C] (gh-ocannl-2375). Counting the repeated read once tied the
     scores and kept the faster preset. At extent 4 both counts favored the slower sketch. See the
     register reuse note in docs/agent-notes/training-and-performance.md for all eight variants.

     gh-ocannl-2306 / gh-ocannl-2382: what this gate seeds on CUDA/HIP decides which singles a
     search times there (the seeded plan's [F_swap] singles, or the staffed [F_sketch] ones). The
     [seeded-plan] backend-default marker in [arrayjit/lib/dune] routes diffs touching
     [admission_rates], [Ranking_untimed] or [Seeded_untimed] to its readers via [affected
     --gpu-gated --referenced-only], [model_seeded_anchor] included (its CUDA/HIP claim pins this
     gate's exact count on its chain). A change to the [Cost_model] terms the score sums still owes
     the CUDA run described in docs/agent-notes/scheduling-and-autotune.md ("A change to what the
     [auto] gate seeds"). *)
  let seeded_ranker ~capabilities ~limits ~static_indices (gate : CM.preset_rates) pre =
    let peak_flops, peak_memory_bandwidth = envelope ~limits in
    (* gh-ocannl-2516 / gh-ocannl-2873: price preset admission via {!admission_rates} (without the
       leaf-only readings; listed in [arrayjit/lib/dune]'s [seeded-plan] marker so changes to the
       admission defaults route to the CUDA/HIP readers) and hoist the preset build + score to once
       per segment across any fallthrough checks. *)
    let rates = admission_rates gate in
    let score seg =
      Option.map
        (Autotune_ranking.Ranking_untimed.segments_ranking ~capabilities ~rates
           ~price_direct_loads:true ~peak_flops ~peak_memory_bandwidth ~limits [ seg ])
        ~f:fst
    in
    let plain =
      lazy
        (Ir.Indexing.discarding_symbols (fun () ->
             Option.bind
               (apply_if_legal ~static_indices (fun () -> seeded_preset ~limits pre) pre)
               ~f:score))
    in
    fun post ->
      match (score post, Lazy.force plain) with
      | Some sketch, Some plain -> Float.(sketch < plain)
      | _ -> false

  (* What the seeded plan does with each segment of the (split) routine: the segmentation and one
   decision per segment, plus how many default segments were refined, or [None] where the plan is
   the default segments (nothing seeds or sinks, or the segmentation is refused). *)
  (* The seeded plan's decision for one segment: the sketch its gate admits there, probed and validated
   on the segment alone, or [None] where the segment keeps its preset. Also the staffed search's
   start (gh-ocannl-1138), which applies it to each key's own segment. The judgment's [Error]
   names the refusing gate, for the seeding census (gh-ocannl-1407). *)
  let seeded_segment_judgment ~capabilities ~limits ~accum_prec ~static_indices ~gate ~ranked_below
      (pre : LL.optimized) : (sketch_params, string) Result.t =
    (* [seeded_decisions] handles backend-disabled gates before judgment, and the staffed start
       exists only on seeding backends. *)
    match gate with
    | Min_reduction n when n <= 0 -> Error (sketch_seeding_off configured_seed_refusal)
    | Min_reduction min_reduction -> (
        let rank_coalesced = model_ranks_coalesced ~limits in
        match
          threshold_candidates ~capabilities ~accum_prec ~limits ~min_reduction ~rank_coalesced pre
        with
        | Error _ as refused -> refused
        | Ok candidates -> (
            let peak_flops, peak_memory_bandwidth = envelope ~limits in
            match
              ( peak_flops,
                peak_memory_bandwidth,
                Autotune_ranking.Ranking_untimed.ranking_fill_model ~limits )
            with
            | None, None, _ | _, _, None ->
                first_viable_seeded_candidate ~limits ~accum_prec ~static_indices candidates pre
            | _, _, Some _ ->
                let score post =
                  Option.map
                    (Autotune_ranking.Ranking_untimed.segments_ranking ~capabilities ~peak_flops
                       ~peak_memory_bandwidth ~limits [ post ])
                    ~f:fst
                in
                best_ranked_seeded_candidate ~capabilities ~limits ~accum_prec ~static_indices
                  ~score candidates pre))
    | Ranked g -> (
        let delivery = Option.is_some g.CM.copy_rate in
        let rank_coalesced =
          ranks_coalesced_with ~limits ~fill:g.CM.fill ~sector_rate:g.CM.sector_rate
            ~wg_capacity:g.CM.wg_capacity ~copy_rate:g.CM.copy_rate
        in
        let matrix =
          Option.some_if (ranks_seeded_matrix ~limits g)
            (seeded_matrix_filter ~capabilities ~accum_prec)
        in
        match
          seeded_candidates_with ~matrix ~capabilities ~limits ~min_reduction:1 ~rank_coalesced pre
        with
        | Error _ as refused -> refused
        | Ok candidates ->
            let peak_flops, peak_memory_bandwidth = envelope ~limits in
            let admit_below = ranked_below g pre in
            let refuse_msg p =
              sketch_params_label p
              ^ ": the auto gate's ranking score does not place it below the preset"
            in
            let admit = (admit_below, refuse_msg) in
            if not (delivery && Option.is_some g.CM.fill) then
              first_viable_seeded_candidate ~admit ~limits ~accum_prec ~static_indices candidates
                pre
            else
              (* gh-ocannl-2873: delivery-mode leaf-rate and lane-width resolution is owned by
                 [Ranking_untimed.leaf_rates], covered by the [seeded-plan] marker. *)
              let rates = Autotune_ranking.Ranking_untimed.leaf_rates ~limits g in
              let score post =
                Option.map
                  (Autotune_ranking.Ranking_untimed.segments_ranking ~capabilities ~rates
                     ~peak_flops ~peak_memory_bandwidth ~limits [ post ])
                  ~f:fst
              in
              best_ranked_seeded_candidate ~admit ~capabilities ~limits ~accum_prec ~static_indices
                ~score candidates pre)

  let seeded_segment_params ~capabilities ~limits ~accum_prec ~static_indices ~gate ~ranked_below
      pre =
    Result.ok
      (seeded_segment_judgment ~capabilities ~limits ~accum_prec ~static_indices ~gate ~ranked_below
         pre)

  let seeded_decisions ?memo ?(print_census = true) ~facts ~scatter_packets ~capabilities ~limits
      ~accum_prec ~static_indices ~gate ~ranked_below ~sink_enabled (opt : LL.optimized) =
    let keep_mapping = Sched.fission_keep_mapping ~is_gpu:true ~limits in
    let digest ~with_placements seg =
      SC.digest (SC.canonicalize ~static_indices ~with_placements seg)
    in
    (* One decision per distinct segment code — a model's repeated layers decide once. Probed on the
       segment alone: a sketch that does not apply or validate there leaves the segment to the
       default preset rather than costing the routine its other seeds. A search's derivations share
       its [memo] (gh-ocannl-1697), and only the plan's own prints the census ([print_census]): a
       seeded split single's derivation is not the untuned plan. *)
    let decided =
      match memo with Some m -> Seeded_memo.seeds m | None -> Hashtbl.create (module String)
    in
    let census_on () = print_census && log_seeding_enabled () in
    (* Each segment code's census verdict, every kind of segment included (gh-ocannl-1407). Recorded
       as decided and printed once the plan's segmentation is chosen ([census_plan]), so a segment
       of the segmentation the refinement discards prints nothing. *)
    let census_verdicts = Hashtbl.create (module String) in
    let census_verdict ~key verdict =
      if census_on () then Hashtbl.set census_verdicts ~key:(Lazy.force key) ~data:verdict
    in
    let census_plan segments =
      if census_on () then
        print_seeding_lines
          (List.map segments ~f:(fun (at, _, _, _, pre) ->
               Printf.sprintf "%s where=\"seeded_default segment u%d\" %s" seeding_census_prefix at
                 (Option.value ~default:"undecided"
                    (Hashtbl.find census_verdicts
                       (digest ~with_placements:false pre ^ "|" ^ digest ~with_placements:true pre)))))
    in
    let seed_of kind pre =
      let key = lazy (digest ~with_placements:false pre ^ "|" ^ digest ~with_placements:true pre) in
      match (kind, gate) with
      | `Zeros, _ ->
          census_verdict ~key "refused: a zero-fill segment, which no sketch seeds";
          None
      | `Solo, _ ->
          census_verdict ~key "refused: a solo segment, which no sketch seeds";
          None
      | `Normal, Min_reduction n when n <= 0 ->
          let reason =
            Option.value (backend_seed_refusal ~facts) ~default:configured_seed_refusal
          in
          census_verdict ~key ("refused: " ^ sketch_seeding_off reason);
          None
      | `Normal, _ ->
          Hashtbl.find_or_add decided (Lazy.force key) ~default:(fun () ->
              let judged =
                seeded_segment_judgment ~capabilities ~limits ~accum_prec ~static_indices ~gate
                  ~ranked_below pre
              in
              census_verdict ~key
                (match judged with
                | Ok p -> "seeded: " ^ sketch_params_label p
                | Error why -> "refused: " ^ why);
              Result.ok judged)
    in
    (* Probed on the segment alone like a seed; a chain that does not validate leaves the plain
       preset. *)
    let sink_of kind pre =
      match kind with
      | `Zeros | `Solo -> None
      | `Normal when not sink_enabled -> None
      | `Normal -> (
          match seeded_sunk_schedule ~limits ~accum_prec ~static_indices pre with
          | None -> None
          | Some (n_swaps, sched) -> (
              match Sched.apply_classified ~static_indices sched pre with
              | Error _ ->
                  logf
                    "seeded_default: the reduction sink declined on a segment; keeping the preset";
                  None
              | Ok post -> (
                  match validate_segments_result ~limits [ post ] with
                  | Ok _ -> Some n_swaps
                  | Error _ ->
                      logf
                        "seeded_default: the reduction sink declined on a segment; keeping the \
                         preset";
                      None)))
    in
    (* A segmentation derived from the lowering, as [(first unit, kind, units, pre-schedule slice)]
       per segment. *)
    let derive ~arity_cuts =
      match
        seeded_fission ?keep_mapping ~arity_cuts ~scatter_packets ~limits ~static_indices opt
      with
      | Error _ -> None
      | Ok { Sched.plan; tuples; _ } ->
          Some
            (List.map2_exn
               (Array.to_list (segment_starts plan))
               (List.zip_exn plan tuples)
               ~f:(fun at ((kind, n), (_, pre, _, _)) -> (at, kind, n, pre)))
    in
    (* The default pipeline's own segmentation — derived exactly as [maybe_default_schedules]
       derives it, no zero fold — so every segment the seeding leaves alone is the default's segment
       under the default's schedule. *)
    match derive ~arity_cuts:false with
    | None -> None
    | Some coarse ->
        (* A default segment can hold sites its own seed cannot reach: fission keeps aligned nests
           together, so a weight gradient shares its kernel with the bias gradient reducing the same
           rows, and a projection's weight gradient with its input's data gradients, and only the
           first product is tiled. The finer [arity_cuts] segmentation (gh-ocannl-574) cuts those
           apart; {!refine_segments} takes its pieces where more of them seed (gh-ocannl-1413), and
           elsewhere the default segmentation stands, so no launch is added that buys no seed. *)
        let fine =
          lazy
            (match gate with Min_reduction n when n <= 0 -> None | _ -> derive ~arity_cuts:true)
        in
        let hybrid, refined =
          refine_segments ~coarse ~fine ~seed:(fun k pre ->
              Option.map
                (seed_of (Sched.segment_class k) pre)
                ~f:(fun p -> (p, digest ~with_placements:false pre)))
        in
        census_plan hybrid;
        (* The segments no sketch takes, one decision per distinct segment code like the seeds. *)
        let sink_decided =
          match memo with Some m -> Seeded_memo.sinks m | None -> Hashtbl.create (module String)
        in
        let segments =
          List.map hybrid ~f:(fun (_, k, _, s, pre) ->
              match s with
              | Some (params, digest) -> Seeded_sketch { digest; params }
              | None -> (
                  let d = digest ~with_placements:false pre in
                  match
                    Hashtbl.find_or_add sink_decided
                      (d ^ "|" ^ digest ~with_placements:true pre)
                      ~default:(fun () -> sink_of (Sched.segment_class k) pre)
                  with
                  | Some swaps -> Seeded_sunk { digest = d; swaps }
                  | None -> Seeded_preset))
        in
        if List.for_all segments ~f:(function Seeded_preset -> true | _ -> false) then None
        else Some (List.map hybrid ~f:(fun (_, k, n, _, _) -> (k, n)), segments, refined)

  let seeded_plan_choice (plan : seeded_plan) =
    let split = List.map plan.sp_split ~f:(fun (s, b) -> (s.sr_target, b)) in
    match plan.sp_segments with
    | None -> { no_seeded_choice with sd_split = split }
    | Some (segmentation, segs) ->
        let starts = segment_starts segmentation in
        {
          no_seeded_choice with
          sd_split = split;
          sd_seeded =
            List.filter_mapi segs ~f:(fun i -> function
              | Seeded_sketch { params; _ } -> Some (starts.(i), params)
              | _ -> None);
          sd_sunk =
            List.filter_mapi segs ~f:(fun i -> function
              | Seeded_sunk { swaps; _ } -> Some (starts.(i), swaps)
              | _ -> None);
          sd_refined = plan.sp_refined;
        }

  (* The splits alone: the plan before any per-segment decision, and where none is taken. *)
  let unsegmented_plan split =
    { sp_split = split; sp_segments = None; sp_refined = 0; sp_start = None }

  (* The plan on [opt], the routine [split] was applied to. *)
  let seeded_plan_on ?memo ?print_census ~facts ~scatter_packets ~capabilities ~limits ~accum_prec
      ~static_indices ~gate ~ranked_below ~sink_enabled ~split opt =
    match
      seeded_decisions ?memo ?print_census ~facts ~scatter_packets ~capabilities ~limits ~accum_prec
        ~static_indices ~gate ~ranked_below ~sink_enabled opt
    with
    | None -> unsegmented_plan split
    | Some (segmentation, segs, refined) ->
        {
          (unsegmented_plan split) with
          sp_segments = Some (segmentation, segs);
          sp_refined = refined;
        }

  let seeded_plan ?min_reduction ?seed_gate ?min_serial ?reduction_sink ?memo
      ?(capabilities = Ir.Backend_intf.no_codegen_capabilities) ~facts ~limits ~accum_prec
      ~static_indices (opt : LL.optimized) =
    match
      seeded_settings ?min_reduction ?seed_gate ?min_serial ?reduction_sink ~facts
        ~configured_gate:(fun () -> seeded_default_gate ~limits)
        ()
    with
    | None -> None
    | Some (gate, min_serial, sink_enabled) -> (
        (* Hermetic, prelude included: deriving the plan must leave the caller's lowering as it
           was. *)
        let scatter_packets = Sched.scatter_packets_enabled ~facts in
        let opt, split = seeded_split ~facts ~min_serial ~static_indices opt in
        let ranked_below = seeded_ranker ~capabilities ~limits ~static_indices in
        let report_plan label =
          if log_seeding_enabled () then
            print_seeding_lines
              [
                Printf.sprintf "%s gate %s" seeding_census_prefix
                  (seed_gate_diagnostic_tag ~facts gate);
                Printf.sprintf "%s plan %s" seeding_census_prefix (label ());
              ]
        in
        match
          seeded_plan_on ?memo ~facts ~scatter_packets ~capabilities ~limits ~accum_prec
            ~static_indices ~gate ~ranked_below ~sink_enabled ~split opt
        with
        | { sp_split = []; sp_segments = None; _ } ->
            (* [seeded_settings] requires automatic scheduling and fission here. The tuner's serial
               baseline is a different program, and GPUs never dispatch it. *)
            report_plan (fun () -> Option.value_exn (default_seed_label ~facts));
            None
        | plan when not (seeded_default_backend facts) ->
            report_plan (fun () -> seeded_plan_label plan);
            Some plan
        | plan ->
            report_plan (fun () -> seeded_plan_label plan);
            let gate_tag = selection_tag ~limits gate in
            (* gh-ocannl-1697: the derivation over another split, under this one's settings, its
               decisions shared through the search's [memo]; it prints no census (the census is the
               untuned plan's). *)
            let rec start =
              {
                decide =
                  seeded_segment_params ~capabilities ~limits ~accum_prec ~static_indices ~gate
                    ~ranked_below;
                gate_tag;
                rederive =
                  (fun memo split opt ->
                    match apply_before_fission ~static_indices (split_reduce_prelude split) opt with
                    | Error _ -> None
                    | Ok split_opt ->
                        Some
                          {
                            (seeded_plan_on ~memo ~print_census:false ~facts ~scatter_packets
                               ~capabilities ~limits ~accum_prec ~static_indices ~gate ~ranked_below
                               ~sink_enabled ~split split_opt)
                            with
                            sp_start = Some start;
                          });
              }
            in
            Some { plan with sp_start = Some start })

  (* The seeded pipeline on [opt] (mutated as a compile's transform input is): the splits, the plan
     decided on the split routine, its replay. Shared by the untuned compile's transform and by
     [model_default], which starts from it (gh-ocannl-1253). [seeding] is {!seeded_settings}'s
     answer. *)
  let seeded_apply_with ~validate ?(on_choice = fun (_ : seeded_choice) -> ()) ~capabilities ~facts
      ~limits ~accum_prec ~static_indices ~seeding:(gate, min_serial, sink_enabled)
      (opt : LL.optimized) =
    let open Result_syntax in
    let t0 = Unix.gettimeofday () in
    let scatter_packets = Sched.scatter_packets_enabled ~facts in
    let opt, split = seeded_split ~facts ~min_serial ~static_indices opt in
    on_choice (seeded_plan_choice (unsegmented_plan split));
    let plan =
      seeded_plan_on ~facts ~scatter_packets ~capabilities ~limits ~accum_prec ~static_indices ~gate
        ~ranked_below:(seeded_ranker ~capabilities ~limits ~static_indices)
        ~sink_enabled ~split opt
    in
    (* gh-ocannl-1253: the derivation [tune] repeats (as [seeded_plan]) on a trajectory-matched warm
       hit, timed so its cost can be read off any untuned compile. *)
    logf "seeded_default: plan derived in %.3f s" (Unix.gettimeofday () -. t0);
    logf "seeded_default: gate %s" (seed_gate_diagnostic_tag ~facts gate);
    let* { Sched.scheduled; tuples; _ }, applied =
      seeded_replay_fission ~scatter_packets ~limits ~accum_prec ~static_indices plan.sp_segments
        opt
    in
    let posts = List.map tuples ~f:(fun (_, _, _, post) -> post) in
    let+ _ = if applied then validate posts else Ok posts in
    if applied then (
      let choice = seeded_plan_choice plan in
      logf
        "seeded_default: %d of %d segments seeded (%d default segments refined), %d with \
         reductions sunk: %s"
        (List.length choice.sd_seeded)
        (List.length (fst (Option.value_exn plan.sp_segments)))
        choice.sd_refined (List.length choice.sd_sunk)
        (String.concat ~sep:", "
           (List.map choice.sd_seeded ~f:(fun (at, p) ->
                Printf.sprintf "u%d %s" at (sketch_params_label p))));
      on_choice choice);
    scheduled

  let seeded_apply_result ?on_choice ~capabilities ~facts ~limits ~accum_prec ~static_indices
      ~seeding opt =
    seeded_apply_with
      ~validate:(validate_segments_result ~limits)
      ?on_choice ~capabilities ~facts ~limits ~accum_prec ~static_indices ~seeding opt

  (* Its validation still raises: that refusal is codegen's, at phase [Backend_codegen], which a
     returned cause does not say. *)
  let seeded_apply ?on_choice ~capabilities ~facts ~limits ~accum_prec ~static_indices ~seeding opt
      =
    seeded_apply_with
      ~validate:(fun posts -> Ok (validate_segments_for_model ~limits posts))
      ?on_choice ~capabilities ~facts ~limits ~accum_prec ~static_indices ~seeding opt

  (* gh-ocannl-1253, gh-ocannl-2506: where the untuned default adds sketch seeding
     ([seeds_untuned_default]), plain-cell reduction sinking ([sinks_untuned_reductions]) or split
     reductions ([splits_untuned_reductions]), the model starts from that untuned plan
     ({!seeded_default}'s, [auto] gate included) rather than the plain default pipeline: it is the
     incumbent, and the action taken when no candidate strictly beats it -- measured, on each
     searched program, against its own sketch there ({!model_seeded_anchors}, gh-ocannl-1477) when
     sketch seeding is active. [None] where the untuned compile is the plain default (another
     backend, or every untuned feature off). Shared by [model_default] and [model_explain]. *)
  let model_untuned_plan ~facts ~limits =
    seeded_settings ~facts ~configured_gate:(fun () -> seeded_default_gate ~limits) ()

  let model_seeding ~facts ~limits =
    if seeded_default_backend facts then model_untuned_plan ~facts ~limits else None

  (* [model_default]'s incumbent, scored on [opt]: the seeded plan where [untuned] is one and
     {!uses_seeded_incumbent} holds, else the untuned default pipeline (gh-ocannl-1253,
     gh-ocannl-2506). Its label, the action reproducing it, its segments, and the seeded plan's
     choice -- the anchors' source (gh-ocannl-1477). {!Make.model_explain} reads the incumbent
     through this too, so the explained incumbent is the selected one. *)
  let model_incumbent_with ~validate ~capabilities ~facts ~limits ~static_indices ~untuned opt =
    match untuned with
    | Some seeding ->
        let choice = ref no_seeded_choice in
        Result.map
          (seeded_apply_with ~validate
             ~on_choice:(fun c -> choice := c)
             ~capabilities ~facts ~limits ~accum_prec:capabilities.Ir.Backend_intf.accum_prec
             ~static_indices ~seeding opt)
          ~f:(fun segs ->
            if uses_seeded_incumbent ~facts !choice then ("seeded", `Seeded seeding, segs, !choice)
            else ("default", `Default, segs, !choice))
    | None ->
        Result.map (Sched.maybe_default_schedules_classified ~facts ~limits ~static_indices opt)
          ~f:(fun segs -> ("default", `Default, segs, no_seeded_choice))

  let model_incumbent ~capabilities ~facts ~limits ~static_indices ~untuned opt =
    model_incumbent_with
      ~validate:(validate_segments_result ~limits)
      ~capabilities ~facts ~limits ~static_indices ~untuned opt

  (* The program [model_default]'s candidates compete on: [untuned]'s split prelude applied (gated
     by [splits_untuned_reductions], gh-ocannl-1325, gh-ocannl-2506), or [opt] itself where there is
     no untuned plan. *)
  let model_split_prelude ~facts ~static_indices ~untuned (opt : LL.optimized) =
    match untuned with
    | Some (_, min_serial, _) -> fst (seeded_split ~facts ~min_serial ~static_indices opt)
    | None -> opt

  (* With a seeded incumbent, the scalar blocktiles keep the default preset's narrowing points and
     summation order, including at sites with widened accumulators (gh-ocannl-1405, gh-ocannl-2195).
     The model may also rank tensorized matmuls (gh-ocannl-1663), which can reround the sum. The
     family tree still judges the backend formats and numerics policy. Convolution reorders the
     reduction and stays outside this admission. A coalesced layout competes only where the score
     prices what distinguishes its geometry (gh-ocannl-1600). The coalesced columns layout's fused
     twins (gh-ocannl-1306) compete there too, but only against a seeded incumbent, on CUDA and HIP,
     where the score was measured on them (gh-ocannl-3209): on Metal nothing has, and no pick may
     change on their account. The tensorized tiles of several warps are the timed search's alone
     (gh-ocannl-3107). *)
  let model_admits ?(coalesced = false) ~seeding p =
    match p with
    | { sk_warps; _ } when sk_warps > 1 -> false
    | { sk_coalesce = Some Coalesce_columns; sk_epilogue = true; _ } ->
        coalesced && Option.is_some seeding
        && scalar_blocktile { p with sk_coalesce = None; sk_epilogue = false }
    | _ ->
        Option.is_none seeding || scalar_blocktile p
        || coalesced && Option.is_some p.sk_coalesce
           && scalar_blocktile { p with sk_coalesce = None }
        || p.sk_mma && (not p.sk_conv)
           && (coalesced || Option.is_none p.sk_coalesce)
           && Utils.registered_flag ~arg_name:"model_default_tensorize"

  (* gh-ocannl-1477: the seeded plan's own sketches on a program [model_default] searches -- the
     whole routine, or one keyed segment of its per-segment substitution: each sketch the plan
     applied ([seeded], its [sd_seeded] parameters, deduplicated), applied to [prog] and validated
     as a family leaf is, those that apply. Empty without seeding, or where the plan seeds nothing.
     The caller's threshold is the best-scoring one.

     Why the walks need it: the seeded plan runs its zero-fill as a kernel of its own (the default
     segmentation, no zero fold), while a family leaf keeps the zero nest inside its one kernel, and
     the ranking score sums [max (compute, memory)] per kernel. So the seeded plan pays the zero
     kernel's memory leg as a separate term that a leaf hides under its compute leg; with every
     scalar leaf of a site tied on the compute leg, the first leaf of the walk -- a plain one, its
     batch loops serial inside one block, measured 2.6-35x slower -- "strictly" beat the plan.
     Scored in the candidates' own decomposition, the seeded geometry ties them, and the incumbent
     wins every tie.

     The parameters are the plan's RECORD, never its gate re-run on [prog]: under the [auto] gate
     the ranked judgment of the whole routine (zero nest and companions inside) can decline a site
     whose own segment the plan seeds, which left the walk unanchored and the defect in place under
     the [performance] and [approximate] profiles. A segment of a multi-site routine is held to
     every seeded geometry that applies to it, not only its own site's: the stricter threshold,
     never a looser one. Shared by [model_default] and [model_explain]. *)
  let model_seeded_anchors ~limits ~accum_prec ~static_indices ~(seeded : sketch_params list)
      (prog : LL.optimized) : (sketch_params * LL.optimized list) list =
    List.dedup_and_sort seeded ~compare:(fun a b ->
        String.compare (sketch_params_label a) (sketch_params_label b))
    |> List.filter_map ~f:(fun p ->
        match apply_seeded_candidate ~accum_prec ~static_indices p prog with
        | Error _ -> None
        | Ok post -> (
            match validate_segments_result ~limits [ post ] with
            | Ok segs -> Some (p, segs)
            | Error _ -> None))

  (* The seeded plan's record ([sd_seeded]: first unit, parameters) for one keyed segment of a
     fission of the same routine ([plan]): the entries whose unit lies in one of the segment's
     occurrences. Both segmentations number the routine's units alike; the fold-zeros one merges a
     zero-fill into the segment of the site it initializes, which still holds the site's unit. *)
  let seeded_record_for_key ~(plan : Sched.segmentation) ~record (key : seg_key) =
    let starts = segment_starts plan in
    let spans = List.mapi plan ~f:(fun i (_, n) -> (starts.(i), n)) in
    List.filter_map record ~f:(fun (u, p) ->
        Option.some_if
          (List.exists spans ~f:(fun (start, n) ->
               List.mem key.key_units start ~equal:Int.equal && start <= u && u < start + n))
          p)
end
[@@alert untimed_limits "Untimed readings must not guide a timed search"]
