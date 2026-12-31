open Base
include Schedule_transforms
include Schedule_legality
include Parallel_chains
include Hardware_gate
include Schedule_presets
include Schedule_fission

(** {2 Wiring: the implicit transform for GPU and CPU backends} *)

let automatic_gpu_schedule = lazy (Utils.registered_flag ~arg_name:"automatic_gpu_schedule")
let automatic_cpu_schedule = lazy (Utils.registered_flag ~arg_name:"automatic_cpu_schedule")

(* A tile lookup is common to both seeders. Matmul's additional logging veto does not apply to the
   convolution family. Include every operand pair to cover sites exposed by segmentation and narrow
   rounded reads into an f32 accumulator. *)
let seedable_shared_target ~limits lowered =
  let operands = lazy (Low_level.operand_read_precisions lowered) in
  let by_precision = Hashtbl.Poly.create () in
  fun tn ->
    let d_prec = Lazy.force tn.Tn.storage_prec in
    Hashtbl.find_or_add by_precision d_prec ~default:(fun () ->
        Option.exists limits.Device_description.mma ~f:(fun mma ->
            let ps = Lazy.force operands in
            List.exists ps ~f:(fun a_prec ->
                List.exists ps ~f:(fun b_prec ->
                    Option.is_some
                      (Device_description.mma_tile_for_precisions mma ~a_prec ~b_prec ~d_prec)))))

(* gh-ocannl-1554: whether some schedule can keep the existing node [tn] off the device -- the
   premise the device-memory floor ([Backends.link_floor]) leaves such a node out on. The only
   schedule op that turns an existing node's placement [Local] is the shared epilogue placement of
   [apply_fuse_epilogue] (every other [Local] update in this module is of a node the op minted), and
   it does so for a fusion target -- written by the reduction, read by the fused tail -- that is not
   [settled_on_device]. Shared placement exists only where the backend states
   [workgroup_shared_placement] (hardware shared memory; CPU backends keep it [false]), and the
   target is then charged its whole size by [workgroup_memory_bytes], which
   [check_hardware_limits_classified] holds to [max_workgroup_memory_bytes] for every kernel a
   compile emits: a larger node cannot leave the device in any kernel the hardware gate admits. An
   unknown limit bounds nothing. *)
let may_keep_off_device ?(shared_target = fun _ -> true) ~(facts : Device_description.backend_facts)
    ~(limits : Device_description.hardware_limits) plc tn (node : Low_level.traced_array) =
  facts.Device_description.workgroup_shared_placement
  && (not (settled_on_device plc tn))
  && node.Low_level.has_assignment && node.Low_level.read_by_other
  && Option.for_all limits.Device_description.max_workgroup_memory_bytes ~f:(fun limit ->
      (* The peek is the forced size's value without forcing it; see [thread_private_bytes]. *)
      Tn.size_in_bytes_peek tn <= limit)
  && shared_target tn

(* gh-ocannl-1331: the default pipeline's [Search_shaping] keys that only one kind of backend reads
   -- the GPU presets, lane geometry and fission mapping, and the CPU preset's threshold -- each
   through the predicate its read sites are gated on ([Device_description.binds_hardware_grid] /
   [renders_on_host_pool], or the [is_gpu] / [is_cpu] the tuner derives from them). Any other key is
   read wherever a search runs: an omission over-keys, which costs a warm cache its records but
   never replays one across regimes. *)
let search_shaping_key_read ~facts key =
  match key with
  | "automatic_gpu_schedule" | "gpu_fission_keep_mapping" | "gpu_schedule_block_size"
  | "gpu_schedule_min_parallel" | "gpu_schedule_workgroup_fill" | "gpu_lane_preamble_reduction"
  | "gpu_lane_all_reduce_simdgroups" | "gpu_serial_lanes" ->
      Device_description.binds_hardware_grid facts
  | "automatic_cpu_schedule" | "cpu_schedule_min_work" | "cpu_schedule_channel_vectors" ->
      Device_description.renders_on_host_pool facts
  | _ -> true

let schedule_fission = lazy (Utils.registered_flag ~arg_name:"schedule_fission")

(* Per-compile launch-geometry trace on stderr; consumed by backend [compile]. *)
let log_launches = lazy (Utils.get_global_flag ~default:false ~arg_name:"schedule_log_launches")

let automatic_schedule_active ~facts =
  (not (Utils.debug_log_from_routines ()))
  && ((Device_description.binds_hardware_grid facts && Lazy.force automatic_gpu_schedule)
     || (Device_description.renders_on_host_pool facts && Lazy.force automatic_cpu_schedule))

let default_pipeline_fissions () = Lazy.force schedule_fission

let scatter_packets_enabled ~(facts : Device_description.backend_facts) =
  facts.seeds_untuned_default && automatic_schedule_active ~facts && default_pipeline_fissions ()

let default_schedule_fingerprint ~facts =
  if not (automatic_schedule_active ~facts) then "inactive"
  else
    let fission = Lazy.force schedule_fission in
    if Device_description.binds_hardware_grid facts then
      let bs = Utils.registered_int ~arg_name:"gpu_schedule_block_size" in
      let mp = Utils.registered_int ~arg_name:"gpu_schedule_min_parallel" in
      let fill = gpu_schedule_workgroup_fill () in
      (* [lane-plans-v1] (gh-ocannl-1133): the default maps every loop of a proved chain, so a
         [default_ms] timed under the two-loop presets describes another algorithm. [keep_mapping]
         (gh-ocannl-1126): the segmentation itself depends on those mappings. *)
      let keep = Lazy.force gpu_fission_keep_mapping in
      (* [lane-reductions-v1] (gh-ocannl-1124): lanes over a preamble reduction, per [preamble];
         [auto] resolves per device from the limits, which the cache key hashes whole. *)
      let preamble =
        lane_mode_keyword lane_preamble_reduction_name (gpu_lane_preamble_reduction ())
      in
      (* [lane-economics-v1] (gh-ocannl-1167): whether the lane geometry is taken and whether
         fission cuts for it, per [lanes]; [auto] resolves per device from the limits, as [preamble]
         does. *)
      let lanes = lane_mode_keyword serial_lanes_name (gpu_serial_lanes ()) in
      (* [lane-all-reduce-v1] (gh-ocannl-1168): how many simdgroups a cooperative reduction may
         span, per [all_reduce]; [auto] resolves per device from the limits, as [preamble] does. *)
      let all_reduce = lane_mode_keyword Int.to_string (gpu_lane_all_reduce_simdgroups ()) in
      let scatter = if scatter_packets_enabled ~facts then "+scatter-packets-v1" else "" in
      (* [zero-topology-v1] (gh-ocannl-1169): under [keep_mapping], zero segments cut where a node
         would lose its lane plan, over shape-sorted zero runs. *)
      (* [lane-trade-v1] (gh-ocannl-1239): under [admitted], a merge bringing a nest with no lane
         path into a kernel is judged on the lanes too. *)
      [%string
        "gpu:policy=small-leading-v1+lanes-v1+fold-mma-v1+lane-plans-v1+lane-reductions-v1+lane-economics-v1+lane-all-reduce-v1+zero-topology-v1+lane-trade-v1%{scatter}:fission=%{fission#Bool}:keep_mapping=%{keep#Bool}:block_size=%{bs#Int}:min_parallel=%{mp#Int}:workgroup_fill=%{fill#Int}:preamble=%{preamble}:serial_lanes=%{lanes}:all_reduce_simdgroups=%{all_reduce}"]
    else
      let mw = Utils.registered_int ~arg_name:"cpu_schedule_min_work" in
      (* [channel-vectors-v1] (gh-ocannl-1630): direct conv nests take per-channel vector
         accumulators ({!cpu_preset}). *)
      let cv = Utils.registered_flag ~arg_name:"cpu_schedule_channel_vectors" in
      (* [scratch-chains-v1] (gh-ocannl-1343): scratch-writing nests take chains, and a scratch
         node's whole-node zero joins the segment of its accumulation. [fork-join-v1]
         (gh-ocannl-1458): per-nest one-loop proofs with no cross-nest alignment, gated per dispatch
         by [Cost_model.fork_join_updates] against [cpu_schedule_min_work]. *)
      [%string
        "cpu:policy=scratch-chains-v1+fork-join-v1+channel-vectors-v1:fission=%{fission#Bool}:min_work=%{mw#Int}:channel_vectors=%{cv#Bool}"]

(* The whole-routine default schedule: {!maybe_default_schedules_classified} without fission. *)
let maybe_default_schedule_classified ~facts ?(limits = Device_description.no_hardware_limits)
    ~static_indices (opt : Low_level.optimized) : (Low_level.optimized, refusal) Result.t =
  (* [automatic_schedule_active] keeps logged runs serial: runtime kernel logging is
     line-interleaved under parallel execution, and serial logs stay deterministic and readable. *)
  if not (automatic_schedule_active ~facts) then Ok opt
  else if Device_description.binds_hardware_grid facts then
    apply_classified ~static_indices (default_gpu ~limits opt) opt
  else apply_classified ~static_indices (cpu_preset opt) opt

let maybe_default_schedules_classified ~facts ?(limits = Device_description.no_hardware_limits)
    ~static_indices (opt : Low_level.optimized) : (Low_level.Scheduled.open_, refusal) Result.t =
  if not (automatic_schedule_active ~facts) then Ok (Low_level.Scheduled.whole opt)
  else
    let gpu = Device_description.binds_hardware_grid facts in
    if not (Lazy.force schedule_fission) then
      Result.map
        (maybe_default_schedule_classified ~facts ~limits ~static_indices opt)
        ~f:Low_level.Scheduled.whole
    else
      let preset o = if gpu then default_gpu ~limits o else cpu_preset o in
      (* CPU zero segments stay whole-node: a serial kernel renders them as [memset], which is hard
         to beat below many-megabyte sizes; parallel zero expansion on CPU is a follow-up. *)
      let zero_sched tns = if gpu then zero_expansion ~limits tns else [] in
      (* Statement-crossing [Local]s are promoted on GPU only: a serial (or per-thread redundant)
         producer nest costs little next to CPU cores but is catastrophic next to GPU threads, and
         keeping CPU placements unchanged keeps small-routine codegen stable. *)
      fission_default_classified ~scatter_packets:(scatter_packets_enabled ~facts)
        ~promote_locals:gpu
        ?keep_mapping:(fission_keep_mapping ~is_gpu:gpu ~limits)
        ~preset ~zero_sched ~static_indices opt

let default_schedule ~facts ?limits ~static_indices opt =
  or_raise_transform (maybe_default_schedules_classified ~facts ?limits ~static_indices opt)

let maybe_default_schedules ~facts ?limits ~static_indices opt =
  Low_level.Scheduled.segments (default_schedule ~facts ?limits ~static_indices opt)

(* --- Finished-kernel legality and shared binding/warp-reduce decisions (gh-ocannl-1463) --- *)

type resolved_bindings = {
  rb_hardware_axes : Low_level.hardware_axis_info list;
  rb_active_slots : Low_level.thread_slot list;
  rb_thread_axes : (Indexing.symbol * Low_level.thread_slot) list;
  rb_deferred_lanes : Indexing.symbol list;
}

let axis_is_bound ~(facts : Device_description.legality_facts) (a : Low_level.hardware_axis_info) :
    bool =
  match a.Low_level.ha_kind with
  | `Grid -> facts.binds_grid
  | `Workgroup -> facts.binds_workgroup && a.Low_level.ha_slot >= 0 && a.Low_level.ha_slot <= 2

let resolve_bindings ~(facts : Device_description.legality_facts)
    ?(parallel_grid = Set.empty (module Indexing.Symbol)) (llc : Low_level.t) : resolved_bindings =
  let rb_hardware_axes = Low_level.hardware_axes llc in
  let rb_active_slots =
    List.filter_map rb_hardware_axes ~f:(fun a ->
        if axis_is_bound ~facts a && a.ha_extent > 1 then Some (a.ha_kind, a.ha_slot) else None)
    |> List.dedup_and_sort ~compare:Poly.compare
  in
  let rb_thread_axes =
    List.filter_map rb_hardware_axes ~f:(fun a ->
        if axis_is_bound ~facts a || (Poly.equal a.ha_kind `Grid && Set.mem parallel_grid a.ha_index)
        then Some (a.ha_index, (a.ha_kind, a.ha_slot))
        else None)
  in
  let rb_deferred_lanes =
    List.filter_map rb_hardware_axes ~f:(fun a ->
        if Low_level.equal_axis_type a.ha_axis Low_level.Workgroup_reduce && facts.warp_size > 0
        then Some a.ha_index
        else None)
  in
  { rb_hardware_axes; rb_active_slots; rb_thread_axes; rb_deferred_lanes }

type warp_reduce_violation =
  | Warp_reduce_nested_accumulation of { index : Indexing.symbol }
  | Warp_reduce_narrow_residency of {
      index : Indexing.symbol;
      store_prec : Ops.prec;
      residency : Ops.prec;
    }
  | Warp_reduce_debug_logging of { index : Indexing.symbol }
  | Warp_reduce_width_overflow of { index : Indexing.symbol }
  | Warp_reduce_dead_level of { index : Indexing.symbol }
  | Warp_reduce_rng_widened of {
      index : Indexing.symbol;
      store_prec : Ops.prec;
      residency : Ops.prec;
    }
  | Warp_reduce_extent_not_warp_multiple of { index : Indexing.symbol; extent : int; warp : int }
  | Warp_reduce_nonzero_slot of { index : Indexing.symbol; slot : int }
  | Warp_reduce_partial_workgroup_x of { index : Indexing.symbol; extent : int; workgroup_x : int }
  | Warp_reduce_no_workgroup_binding of { index : Indexing.symbol }
  | Warp_reduce_warps_not_pow2 of { index : Indexing.symbol; num_warps : int }
  | Warp_reduce_too_many_warps of { index : Indexing.symbol; num_warps : int; warp : int }
  | Warp_reduce_no_workgroup_staging of { index : Indexing.symbol }
  | Warp_reduce_extra_workgroup_axes of { index : Indexing.symbol }
  | Warp_reduce_non_uniform_control of { index : Indexing.symbol; multi_warp : bool }
[@@deriving sexp_of]

let warp_reduce_violation_message ?(site = "Schedule.Validated") (v : warp_reduce_violation) :
    string =
  let detail index msg =
    site ^ ": Workgroup_reduce loop " ^ Indexing.symbol_ident index
    ^ " is a recognized accumulation, but the warp-shuffle rendering requires " ^ msg
    ^ " (a plain hardware binding would race the accumulator update)"
  in
  match v with
  | Warp_reduce_nested_accumulation { index } ->
      detail index
        "a single accumulation statement as its body: the accumulation found under this level (a \
         nest of inner levels, or a schedule-minted scope) is one the shuffle cannot render, and \
         it is unguarded, so every lane would update the same cell"
  | Warp_reduce_narrow_residency { index; store_prec; residency } ->
      detail index
        (Printf.sprintf
           "a single- or double-precision accumulator residency (accum_prec resolves %s storage to \
            %s)"
           (Ops.prec_string store_prec) (Ops.prec_string residency))
  | Warp_reduce_debug_logging { index } -> detail index "debug_log_from_routines to be disabled"
  | Warp_reduce_width_overflow { index } ->
      site ^ ": Workgroup_reduce loop " ^ Indexing.symbol_ident index
      ^ " trip count exceeds the integer range"
  | Warp_reduce_dead_level { index } ->
      detail index "a live extent (the level is dead: to_ < from_)"
  | Warp_reduce_rng_widened { index; store_prec; residency } ->
      detail index
        (Printf.sprintf
           "a contribution free of RNG conversions when the accumulator residency (%s) is wider \
            than storage (%s): the serial rendering of an RNG-bearing accumulation declines \
            localization and narrows its accumulator every iteration, so shuffling this one at the \
            residency would change the accumulation width rather than only its association"
           (Ops.prec_string residency) (Ops.prec_string store_prec))
  | Warp_reduce_extent_not_warp_multiple { index; extent; warp } ->
      detail index
        (Printf.sprintf "the extent (%d) to be a multiple of the warp size (%d)" extent warp)
  | Warp_reduce_nonzero_slot { index; slot = _ } ->
      detail index "the reduce axis at workgroup slot 0 (warp lanes are consecutive .x threads)"
  | Warp_reduce_partial_workgroup_x { index; extent = _; workgroup_x = _ } ->
      detail index
        "the extent to cover the whole workgroup .x dimension (a smaller sibling extent would \
         diverge the shuffles)"
  | Warp_reduce_no_workgroup_binding { index } ->
      detail index "the backend to bind workgroup slot 0"
  | Warp_reduce_warps_not_pow2 { index; num_warps = _ } ->
      detail index "a power-of-two number of warps (for the identity-free second phase)"
  | Warp_reduce_too_many_warps { index; num_warps = _; warp = _ } ->
      detail index "at most warp-size warps (one second-phase slot per warp)"
  | Warp_reduce_no_workgroup_staging { index } ->
      detail index "barrier and workgroup-shared support"
  | Warp_reduce_extra_workgroup_axes { index } ->
      detail index
        "the reduce axis to be the only workgroup axis (the per-warp staging slots are not \
         replicated per sibling workgroup thread)"
  | Warp_reduce_non_uniform_control { index; multi_warp } ->
      detail index
        (if multi_warp then
           "workgroup-uniform enclosing control (no enclosing workgroup loop, and no enclosing \
            guard reading a scope local, memory, or a workgroup symbol): lanes on the other side \
            of the guard would skip the cross-warp barrier"
         else
           "warp-uniform enclosing control (no enclosing guard reading a scope local, memory, or a \
            slot-0 workgroup symbol): lanes on the other side of the guard would leave the rest \
            shuffling with inactive lanes")

type warp_reduce_plan = {
  wr_tn : Tnode.t;
  wr_idcs : Indexing.Index_vec.t;
  wr_op : Ops.binop;
  wr_contrib : Low_level.scalar_t;
  wr_store_prec : Ops.prec;
  wr_prec : Ops.prec;
  wr_num_warps : int;
  wr_pinned : Low_level.accum_skip option;
}

type warp_reduce_decision =
  | Wr_lane_all_reduce
  | Wr_shuffle of warp_reduce_plan
  | Wr_bound_lane
  | Wr_violation of warp_reduce_violation

let decide_warp_reduce ~(facts : Device_description.legality_facts)
    ~(hardware_axes : Low_level.hardware_axis_info list) ~(loop_ranges : Affine.Loop_ranges.t)
    ~(dominating_guards : Low_level.scalar_arg list)
    ~(inserted_collectives : Low_level.inserted_collective list Lazy.t) ~(index : Indexing.symbol)
    ~from_ ~to_ (body : Low_level.t) : warp_reduce_decision =
  let ( let* ) width f =
    match width with
    | None -> Wr_violation (Warp_reduce_width_overflow { index })
    | Some extent -> f extent
  in
  let* extent = Low_level.loop_trip_count from_ to_ in
  if
    Option.is_some
      (Low_level.lane_all_reduce_local ~reassociable:Online_softmax.reassociable_local ~index
         ~extent body)
  then Wr_lane_all_reduce
  else if facts.warp_size <= 0 then Wr_bound_lane
  else
    let stmts = Low_level.strip_launch_guard ~index ~extent body in
    let serialized_hardware sym = function
      | Low_level.Workgroup_reduce -> (
          match
            List.find hardware_axes ~f:(fun a -> Indexing.equal_symbol a.Low_level.ha_index sym)
          with
          | Some a -> not (axis_is_bound ~facts a)
          | None -> false)
      | _ -> false
    in
    let decision =
      Low_level.decide_accum_width ~extra_level:serialized_hardware ~dominating_guards ~loop_ranges
        ~index ~from_ ~to_ (Low_level.unflat_lines stmts)
    in
    let single_stmt =
      match decision with
      | Low_level.Accum_base
          { tn; idcs; base = `Update llsc; report = { levels = 0; guards = []; _ }; pinned; _ } ->
          Option.map (Low_level.accum_update_parts ~tn ~idcs llsc) ~f:(fun (op, contrib) ->
              (tn, idcs, op, contrib, pinned))
      | Accum_base _ | Accum_not_a_nest _ -> None
    in
    match single_stmt with
    | None -> (
        match decision with
        | Low_level.Accum_base { report = { guards = []; _ }; _ } ->
            Wr_violation (Warp_reduce_nested_accumulation { index })
        | Accum_base _ | Accum_not_a_nest _ -> Wr_bound_lane)
    | Some (tn, idcs, op, contrib, pinned) -> (
        let warp = facts.warp_size in
        assert (warp > 1 && Int.is_pow2 warp);
        let store_prec = Lazy.force tn.Tn.storage_prec in
        let prec = facts.accum_prec store_prec in
        let check () =
          let ( let* ) r f = Result.bind r ~f in
          let* () =
            match prec with
            | Ops.Single_prec _ | Ops.Double_prec _ -> Ok ()
            | _ -> Error (Warp_reduce_narrow_residency { index; store_prec; residency = prec })
          in
          let* () =
            match pinned with
            | None -> Ok ()
            | Some Low_level.Skip_debug_logging -> Error (Warp_reduce_debug_logging { index })
            | Some Low_level.Skip_dead_level -> Error (Warp_reduce_dead_level { index })
            | Some Low_level.Skip_accum_pinned ->
                if Ops.equal_prec prec store_prec then Ok ()
                else Error (Warp_reduce_rng_widened { index; store_prec; residency = prec })
          in
          let* () =
            if extent % warp <> 0 then
              Error (Warp_reduce_extent_not_warp_multiple { index; extent; warp })
            else Ok ()
          in
          let num_warps = extent / warp in
          let axis_info =
            match
              List.find hardware_axes ~f:(fun a -> Indexing.equal_symbol a.Low_level.ha_index index)
            with
            | Some a -> a
            | None ->
                invalid_arg
                  ("Schedule.decide_warp_reduce: hardware axis " ^ Indexing.symbol_ident index
                 ^ " missing from hardware-axis table")
          in
          let* () =
            if axis_info.Low_level.ha_slot <> 0 then
              Error (Warp_reduce_nonzero_slot { index; slot = axis_info.ha_slot })
            else Ok ()
          in
          let wg_x = Low_level.slot_max_extent hardware_axes `Workgroup 0 in
          let* () =
            if extent <> wg_x then
              Error (Warp_reduce_partial_workgroup_x { index; extent; workgroup_x = wg_x })
            else Ok ()
          in
          let* () =
            if not facts.binds_workgroup then Error (Warp_reduce_no_workgroup_binding { index })
            else Ok ()
          in
          let* () =
            if num_warps > 1 then
              let* () =
                if not (Int.is_pow2 num_warps) then
                  Error (Warp_reduce_warps_not_pow2 { index; num_warps })
                else Ok ()
              in
              let* () =
                if num_warps > warp then
                  Error (Warp_reduce_too_many_warps { index; num_warps; warp })
                else Ok ()
              in
              let* () =
                if not facts.has_workgroup_staging then
                  Error (Warp_reduce_no_workgroup_staging { index })
                else Ok ()
              in
              if
                List.exists hardware_axes ~f:(fun a ->
                    match a.Low_level.ha_kind with
                    | `Workgroup -> not (Indexing.equal_symbol a.Low_level.ha_index index)
                    | `Grid -> false)
              then Error (Warp_reduce_extra_workgroup_axes { index })
              else Ok ()
            else Ok ()
          in
          (* Internal compiler drift invariant (gh-ocannl-1238 / gh-ocannl-1334): stays
             [invalid_arg], never declined as a schedule violation. *)
          let form, what =
            if num_warps > 1 then (Low_level.Warp_reduce_partials, "multi-warp")
            else (Low_level.Warp_reduce_shuffle, "single-warp")
          in
          let* () =
            match
              List.filter (Lazy.force inserted_collectives) ~f:(fun ic ->
                  Indexing.equal_symbol ic.Low_level.ic_index index
                  && Low_level.equal_inserted_collective_form ic.Low_level.ic_form form)
            with
            | [] ->
                invalid_arg
                  ("C_syntax.pp_ll: Workgroup_reduce loop " ^ Indexing.symbol_ident index
                 ^ " renders the " ^ what
                 ^ " warp-shuffle reduction, but Low_level.inserted_collectives does not list it: \
                    the validator's notion of which statements insert a lane collective has \
                    drifted from this renderer's")
            | sites ->
                if List.exists sites ~f:(fun ic -> not ic.Low_level.ic_uniform) then
                  Error (Warp_reduce_non_uniform_control { index; multi_warp = num_warps > 1 })
                else Ok ()
          in
          Ok
            {
              wr_tn = tn;
              wr_idcs = idcs;
              wr_op = op;
              wr_contrib = contrib;
              wr_store_prec = store_prec;
              wr_prec = prec;
              wr_num_warps = num_warps;
              wr_pinned = pinned;
            }
        in
        match check () with Ok plan -> Wr_shuffle plan | Error v -> Wr_violation v)

type loop_extent_limit = Trip_count_overflow | Index_width_exceeded [@@deriving sexp_of, equal]

type legality_violation =
  | Parallel_violation of Low_level.parallel_violation
  | Pipeline_violation of pipeline_violation
  | Privatize_tile_lifetime of privatize_tile_violation
  | Dynamic_access_of_transformed_tile of { tn : Tnode.t; is_write : bool }
  | Hardware_binding_race of {
      site : string;
      tn : Tnode.t;
      idcs : Indexing.Index_vec.t;
      reason : string;
    }
  | Warp_reduce_violation of warp_reduce_violation
  | Loop_index_extent of {
      index : Indexing.symbol;
      from_ : int;
      to_ : int;
      limit : loop_extent_limit;
    }
[@@deriving sexp_of]

let legality_violation_message = function
  | Parallel_violation pv ->
      "Low_level.validate_parallel: " ^ Low_level.parallel_violation_message pv
  | Pipeline_violation pv -> pipeline_violation_message pv
  | Privatize_tile_lifetime pv -> privatize_tile_violation_message pv
  | Dynamic_access_of_transformed_tile { tn; is_write } ->
      Stdlib.Format.asprintf
        "C_syntax: %s %s swizzled or pipelined node %a (dynamic offsets are not swizzle-remapped)"
        (if is_write then "Set_dynamic" else "Get_dynamic")
        (if is_write then "targets" else "reads")
        Tn.Debug_name.pp (Tn.debug_name tn)
  | Hardware_binding_race { site; tn; idcs; reason } -> format_binding_race ~site ~tn ~idcs ~reason
  | Warp_reduce_violation wv -> warp_reduce_violation_message wv
  | Loop_index_extent { index; from_; to_; limit } ->
      Printf.sprintf "C_syntax: the extent of the loop %s (indices %d to %d) %s"
        (Indexing.symbol_ident index) from_ to_
        (match limit with
        | Trip_count_overflow -> "overflows the compiler's integers"
        | Index_width_exceeded ->
            "exceeds the 32-bit loop index type; set large_models=true to use 64-bit indices")

let legality_cause v =
  let open Schedule_outcome in
  match v with
  | Parallel_violation _ ->
      Illegal_schedule
        { check = "Low_level.validate_parallel"; detail = legality_violation_message v }
  | Pipeline_violation (Rotor_not_serial _ as pv) ->
      pipeline_violation_cause ~site:"C_syntax.compile_proc" pv
  | Pipeline_violation (Read_outside_rotor _ as pv) -> pipeline_violation_cause ~site:"C_syntax" pv
  | Privatize_tile_lifetime pv -> privatize_tile_violation_cause ~site:"C_syntax.compile_proc" pv
  | Dynamic_access_of_transformed_tile _ ->
      Unsupported
        {
          feature = "dynamic_access_of_swizzled_or_pipelined_tile";
          detail = legality_violation_message v;
        }
  | Hardware_binding_race _ ->
      Illegal_schedule { check = "hardware_binding_race"; detail = legality_violation_message v }
  | Warp_reduce_violation wv -> (
      let detail = warp_reduce_violation_message ~site:"C_syntax.pp_ll" wv in
      match wv with
      | Warp_reduce_nested_accumulation _ ->
          Illegal_schedule { check = "warp_shuffle_nested_accumulation"; detail }
      | Warp_reduce_nonzero_slot _ | Warp_reduce_partial_workgroup_x _
      | Warp_reduce_extra_workgroup_axes _ | Warp_reduce_non_uniform_control _
      | Warp_reduce_width_overflow _ | Warp_reduce_dead_level _ ->
          Illegal_schedule { check = "warp_shuffle_launch_geometry"; detail }
      | Warp_reduce_extent_not_warp_multiple _ | Warp_reduce_warps_not_pow2 _
      | Warp_reduce_too_many_warps _ | Warp_reduce_no_workgroup_binding _
      | Warp_reduce_no_workgroup_staging _ | Warp_reduce_narrow_residency _
      | Warp_reduce_rng_widened _ | Warp_reduce_debug_logging _ ->
          Unsupported { feature = "warp_shuffle_unsupported"; detail })
  | Loop_index_extent _ ->
      Unsupported { feature = "loop_index_extent"; detail = legality_violation_message v }

let or_decline_kernel = function
  | Ok legal -> legal
  | Error v ->
      raise ((Schedule_outcome.codegen_decline [@alert "-codegen_decline"]) (legality_cause v))

let check_parallel ~warp_size ~reassociable ~fork_join placements llc =
  match Low_level.parallel_violation ~warp_size ~reassociable ~fork_join placements llc with
  | Some v -> Error (Parallel_violation v)
  | None -> Ok ()

(* 64-bit indices have room for a step past any OCaml [int]. *)
let index_can_step ~wide =
  let lo = Int.of_int32_exn Int32.min_value and hi = Int.of_int32_exn Int32.max_value in
  fun bound step -> wide || Option.is_some (Indexing.Checked.Int.add ~lo ~hi bound step)

(* A loop tests its index one past the last iteration before it ends: [i <= last] is always true at
   the index type's largest value, and [i >= first] at its smallest, which a backward scan counts
   down to. So one value past each end must fit too, whichever rendering a loop takes. The node
   contract ([Tnode]'s padded element count) does not bound this: [Pad] can round a loop past the
   node it indexes. Whatever the index type, the renderings compute with the number of iterations,
   so OCaml's [int] must hold that. Each loop is judged alone: sibling loops can share a symbol, and
   {!Low_level.loop_ranges} joins their bounds. *)
let check_loop_extents ~wide ~grid_loops llc =
  let can_step = index_can_step ~wide in
  let check index ~from_ ~to_ =
    let refused limit = Some (Loop_index_extent { index; from_; to_; limit }) in
    if Option.is_none (Low_level.loop_trip_count from_ to_) then refused Trip_count_overflow
    else if not (can_step from_ (-1) && can_step to_ 1) then refused Index_width_exceeded
    else None
  in
  let open Low_level.Access_fold in
  let statement _ found stmt =
    match (found, stmt) with
    | Some _, _ -> Prune found
    | None, (Low_level.For_loop { index; from_; to_; _ } | Scan_loop { index; from_; to_; _ }) ->
        Continue (check index ~from_ ~to_)
    | None, _ -> Continue None
  in
  let found =
    match List.find_map grid_loops ~f:(fun (i, extent) -> check i ~from_:0 ~to_:(extent - 1)) with
    | Some _ as found -> found
    | None -> fold ~policy:structural ~hooks:{ (hooks ()) with statement } ~init:None llc
  in
  match found with Some v -> Error v | None -> Ok ()

let dynamic_access_of_transformed_tile (opt : _ Low_level.optimized_over) : (Tn.t * bool) option =
  if Map.is_empty opt.Low_level.swizzled && Map.is_empty opt.Low_level.pipelined then None
  else
    let is_transformed tn =
      Map.mem opt.Low_level.swizzled tn || Map.mem opt.Low_level.pipelined tn
    in
    let policy =
      { Low_level.Access_fold.structural with discarded_operands = Low_level.Access_fold.Skip }
    in
    let hooks =
      {
        (Low_level.Access_fold.hooks ()) with
        statement =
          (fun _ acc stmt ->
            match acc with
            | Some _ -> Low_level.Access_fold.Prune acc
            | None -> (
                match stmt with
                | Low_level.Set_dynamic { tn; _ } when is_transformed tn ->
                    Low_level.Access_fold.Prune (Some (tn, true))
                | _ -> Low_level.Access_fold.Continue None));
        scalar =
          (fun _ acc sc ->
            match acc with
            | Some _ -> Low_level.Access_fold.Prune acc
            | None -> (
                match sc with
                | Low_level.Get_dynamic { tn; _ } when is_transformed tn ->
                    Low_level.Access_fold.Prune (Some (tn, false))
                | _ -> Low_level.Access_fold.Continue None));
      }
    in
    Low_level.Access_fold.fold ~policy ~hooks ~init:None opt.Low_level.llc

let check_entry ~(facts : Device_description.legality_facts) (opt : Low_level.sealed_routine) :
    (bool, legality_violation) Result.t =
  let serial_workgroup_staging =
    (not facts.has_workgroup_staging)
    && ((not (Set.is_empty opt.Low_level.workgroup_shared))
       || Low_level.contains_explicit_barrier opt.Low_level.llc)
  in
  let fork_join = facts.fork_join_default && not serial_workgroup_staging in
  let ( let* ) r f = Result.bind r ~f in
  (* First, since what prepares the kernel for its launch computes with the iteration counts: the
     serialization of workgroup staging would drop a loop whose count wraps, or fail on it. Whether
     the index type holds a loop is asked of the loops that render. *)
  let* () = check_loop_extents ~wide:true ~grid_loops:[] opt.Low_level.llc in
  let* () =
    check_parallel ~warp_size:facts.warp_size ~reassociable:Online_softmax.reassociable_local
      ~fork_join opt.Low_level.optimize_ctx.placements opt.Low_level.llc
  in
  match pipeline_violation opt with
  | Some pv -> Error (Pipeline_violation pv)
  | None -> (
      match privatize_tile_violation opt with
      | Some pv -> Error (Privatize_tile_lifetime pv)
      | None -> (
          match dynamic_access_of_transformed_tile opt with
          | Some (tn, is_write) -> Error (Dynamic_access_of_transformed_tile { tn; is_write })
          | None -> Ok serial_workgroup_staging))

let check_resolved ~(facts : Device_description.legality_facts) ~storage ?bindings ?parallel_grid
    ?loop_ranges ?inserted_collectives (opt : Low_level.sealed_routine) :
    (unit, legality_violation) Result.t =
  let llc = opt.Low_level.llc in
  let bindings =
    match bindings with Some b -> b | None -> resolve_bindings ~facts ?parallel_grid llc
  in
  let loop_ranges = match loop_ranges with Some r -> r | None -> Low_level.loop_ranges llc in
  let inserted_collectives =
    match inserted_collectives with
    | Some ic -> ic
    | None ->
        lazy
          (Low_level.inserted_collectives ~reassociable:Online_softmax.reassociable_local
             ~warp_size:facts.warp_size llc)
  in
  let thread s = List.Assoc.find bindings.rb_thread_axes s ~equal:Indexing.equal_symbol in
  let check_separation ~site ~deferred =
    let deferred_pred s = List.mem deferred s ~equal:Indexing.equal_symbol in
    match
      Low_level.unseparated_thread_write ~active:bindings.rb_active_slots ~thread
        ~deferred:deferred_pred ~storage llc
    with
    | None -> Ok ()
    | Some (tn, idcs, reason) -> Error (Hardware_binding_race { site; tn; idcs; reason })
  in
  let ( let* ) r f = Result.bind r ~f in
  let* () =
    match pipeline_violation opt with Some pv -> Error (Pipeline_violation pv) | None -> Ok ()
  in
  (* Pass 1: kernel-wide Grid/Workgroup binding separation with [Workgroup_reduce] lanes
     deferred. *)
  let* () =
    check_separation
      ~site:"C_syntax.compile_proc: the hardware binding of the kernel's Grid/Workgroup axes"
      ~deferred:bindings.rb_deferred_lanes
  in
  (* Pass 2: walk every [Workgroup_reduce] loop in [pp_ll]'s order with dominating [If] guards.
     Visits [Seq], [If] (pushing its condition), [For_loop] (recursing into body unless a collective
     owns the loop), and [Scan_loop.body]; does not enter [Tile_mma.fallback] or [Local_scope]
     bodies. *)
  let rec walk ~dominating_guards (stmt : Low_level.t) : (unit, legality_violation) Result.t =
    match stmt with
    | Low_level.Seq (c1, c2) ->
        let* () = walk ~dominating_guards c1 in
        walk ~dominating_guards c2
    | If { cond; body } -> walk ~dominating_guards:(cond :: dominating_guards) body
    | Scan_loop { body; _ } -> walk ~dominating_guards body
    | For_loop { index; from_; to_; body; axis = Low_level.Workgroup_reduce } -> (
        match
          decide_warp_reduce ~facts ~hardware_axes:bindings.rb_hardware_axes ~loop_ranges
            ~dominating_guards ~inserted_collectives ~index ~from_ ~to_ body
        with
        | Wr_lane_all_reduce | Wr_shuffle _ -> Ok ()
        | Wr_violation wv -> Error (Warp_reduce_violation wv)
        | Wr_bound_lane ->
            let* () =
              if
                List.mem bindings.rb_deferred_lanes index ~equal:Indexing.equal_symbol
                && Option.is_some (thread index)
              then
                check_separation
                  ~site:
                    ("C_syntax.pp_ll: Workgroup_reduce loop " ^ Indexing.symbol_ident index
                   ^ " binds the lane index (its body is not a single accumulation the warp \
                      shuffle can render: a sibling statement, a guard, or an inner nest), and \
                      under that binding the kernel")
                  ~deferred:
                    (List.filter bindings.rb_deferred_lanes
                       ~f:(Fn.non (Indexing.equal_symbol index)))
              else Ok ()
            in
            walk ~dominating_guards body)
    | For_loop { body; _ } -> walk ~dominating_guards body
    | Noop | Zero_out _ | Set _ | Set_dynamic _ | Comment _ | Staged_compilation _ | Set_from_vec _
    | Set_local _ | Declare_local _ | Workgroup_barrier | Tile_mma _ ->
        Ok ()
  in
  walk ~dominating_guards:[] llc

module Validated = struct
  type t = { facts : Device_description.legality_facts }

  let check ~(facts : Device_description.legality_facts) (opt : Low_level.optimized) :
      (t, legality_violation) Result.t =
    let ( let* ) r f = Result.bind r ~f in
    let opt = Low_level.seal opt in
    let* serial_workgroup_staging = check_entry ~facts opt in
    let opt_for_resolved =
      if serial_workgroup_staging then opt
      else
        let should_guard = function
          | `Grid -> facts.binds_grid
          | `Workgroup -> facts.binds_workgroup
        in
        { opt with llc = Low_level.guard_annotated_extents ~should_guard opt.llc }
    in
    let storage =
      thread_storage ~workgroup_shared:opt.Low_level.workgroup_shared
        ~decision:(Tn.Placements.decided_exn opt.Low_level.optimize_ctx.placements)
    in
    let* () =
      check_loop_extents ~wide:Utils.settings.large_models ~grid_loops:[]
        opt_for_resolved.Low_level.llc
    in
    let* () = check_resolved ~facts ~storage opt_for_resolved in
    Ok { facts }

  let facts t = t.facts
end
