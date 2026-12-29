open Base
include Device_description_types

let mma_input_format_name = function
  | Mma_f32 -> "f32"
  | Mma_tf32 -> "tf32"
  | Mma_f16 -> "f16"
  | Mma_bf16 -> "bf16"
  | Mma_fp8_e5m2 -> "fp8"

let mma_peak_provenance_string = function
  | Datasheet_class cite -> Printf.sprintf "datasheet (%s)" cite
  | Measured_run cite -> Printf.sprintf "measured (%s)" cite

let sexp_of_timing_identity_key { device_signature; toolchain_signature } =
  let module Printed = struct
    type t = { device_signature : string; toolchain_signature : string option } [@@deriving sexp_of]
  end in
  let text = function Sexp.Atom s -> s | Sexp.List _ as signature -> Sexp.to_string signature in
  Printed.sexp_of_t
    { device_signature; toolchain_signature = Option.map toolchain_signature ~f:text }

let hip_device_workgroup_residency (q : hip_device_residency_query) : mp_residency_limits option =
  if
    q.hip_multiprocessor_count <= 0
    || q.hip_max_threads_per_multiprocessor <= 0
    || q.hip_shared_mem_per_multiprocessor <= 0
  then None
  else if
    (String.is_prefix q.hip_gcn_arch_name ~prefix:"gfx11"
    || String.is_prefix q.hip_gcn_arch_name ~prefix:"gfx12")
    && q.hip_warp_size = 32
  then
    (* RDNA3/4 wave32: HIP reports WGPs in [multiprocessor_count] and
       [max_threads_per_multiprocessor], with 128 KiB LDS and 32 workgroups per WGP, while
       [shared_mem_per_multiprocessor] reports only the 64 KiB per-CU slice. *)
    Some
      {
        mp_count = q.hip_multiprocessor_count;
        mp_max_threads = q.hip_max_threads_per_multiprocessor;
        mp_max_blocks = Some 32;
        mp_warp_size = Some 32;
        mp_workgroup_memory_bytes = 131072;
        mp_workgroup_memory_reserve_bytes = 0;
        mp_integrated = q.hip_integrated;
      }
  else if String.is_prefix q.hip_gcn_arch_name ~prefix:"gfx9" && q.hip_warp_size = 64 then
    (* CDNA / GCN wave64: HIP reports CUs consistently across count, resident threads and
       [shared_mem_per_multiprocessor]. *)
    Some
      {
        mp_count = q.hip_multiprocessor_count;
        mp_max_threads = q.hip_max_threads_per_multiprocessor;
        mp_max_blocks = None;
        mp_warp_size = Some 64;
        mp_workgroup_memory_bytes = q.hip_shared_mem_per_multiprocessor;
        mp_workgroup_memory_reserve_bytes = 0;
        mp_integrated = q.hip_integrated;
      }
  else
    (* Unverified or unknown LDS accounting unit (including RDNA1/2 [gfx10*], whose WGP vs CU
       attribute reporting is unmeasured here): fail closed to [None] rather than assuming CU. *)
    None

let hip_workgroup_residency_of_devices (devices : hip_device_residency_query list) :
    mp_residency_limits list =
  List.filter_map devices ~f:hip_device_workgroup_residency
  |> List.dedup_and_sort ~compare:compare_mp_residency_limits

let device_wavefronts_of_warp_sizes (warp_sizes : int list) : int option list =
  List.map warp_sizes ~f:(fun w -> if w > 0 then Some w else None)
  |> List.dedup_and_sort ~compare:(Option.compare Int.compare)

let hip_device_wavefronts_of_devices (devices : hip_device_residency_query list) : int option list =
  device_wavefronts_of_warp_sizes (List.map devices ~f:(fun q -> q.hip_warp_size))

let resident_blocks_per_mp ?simdgroup_width ~workgroup_bytes ~wg_threads (r : mp_residency_limits) :
    int option =
  if
    r.mp_count <= 0 || r.mp_max_threads <= 0 || r.mp_workgroup_memory_bytes <= 0
    || workgroup_bytes <= 0 || wg_threads <= 0
  then None
  else
    let reserve = Int.max 0 r.mp_workgroup_memory_reserve_bytes in
    let eff_threads =
      match Option.first_some r.mp_warp_size simdgroup_width with
      | Some w when w > 1 -> (wg_threads + w - 1) / w * w
      | _ -> wg_threads
    in
    let by_threads =
      let t = r.mp_max_threads / eff_threads in
      match r.mp_max_blocks with Some b when b > 0 -> Int.min t b | _ -> t
    in
    let charge = workgroup_bytes + reserve in
    if by_threads <= 0 || charge <= 0 then None
    else Some (Int.min by_threads (r.mp_workgroup_memory_bytes / charge))

let equal_mma_format_triple (a1, b1, d1) (a2, b2, d2) =
  equal_mma_input_format a1 a2 && equal_mma_input_format b1 b2 && equal_mma_input_format d1 d2

let mma_format_triples, mma_format_triple_for_precisions =
  let triples_with ~tf32_matmuls ~a_prec ~b_prec ~d_prec =
    let input_formats (prec : Ops.prec) =
      match prec with
      | Ops.Half_prec _ -> [ Mma_f16 ]
      | Ops.Bfloat16_prec _ -> [ Mma_bf16 ]
      | Ops.Fp8_prec _ -> [ Mma_fp8_e5m2 ]
      | Ops.Single_prec _ -> if tf32_matmuls then [ Mma_tf32; Mma_f32 ] else [ Mma_f32 ]
      | _ -> []
    in
    let accumulator =
      match (d_prec : Ops.prec) with
      | Ops.Half_prec _ -> Some Mma_f16
      | Ops.Bfloat16_prec _ -> Some Mma_bf16
      | Ops.Single_prec _ -> Some Mma_f32
      | _ -> None
    in
    match accumulator with
    | None -> []
    | Some d_format ->
        List.concat_map (input_formats a_prec) ~f:(fun a_format ->
            List.map (input_formats b_prec) ~f:(fun b_format -> (a_format, b_format, d_format)))
  in
  let mma_format_triples ~a_prec ~b_prec ~d_prec =
    triples_with ~tf32_matmuls:(Numerics.get ()).Numerics.tf32_matmuls ~a_prec ~b_prec ~d_prec
  in
  let mma_format_triple_for_precisions ~tf32_matmuls (mma : mma_capability) ~a_prec ~b_prec ~d_prec
      =
    List.find (triples_with ~tf32_matmuls ~a_prec ~b_prec ~d_prec) ~f:(fun key ->
        List.Assoc.mem mma.mma_format_tiles key ~equal:equal_mma_format_triple)
  in
  (mma_format_triples, mma_format_triple_for_precisions)

let mma_tile_for_precisions (mma : mma_capability) ~a_prec ~b_prec ~d_prec =
  List.find_map (mma_format_triples ~a_prec ~b_prec ~d_prec) ~f:(fun key ->
      List.Assoc.find mma.mma_format_tiles key ~equal:equal_mma_format_triple)

let advertises_mma_format (limits : hardware_limits) ~a ~b ~d =
  match limits.mma with
  | None -> false
  | Some mma -> List.Assoc.mem mma.mma_format_tiles (a, b, d) ~equal:equal_mma_format_triple

let advertises_mma_format_in_scope (limits : hardware_limits) ~(policy : Numerics.t) ~scope ~a ~b ~d
    =
  advertises_mma_format limits ~a ~b ~d
  && ((not (equal_mma_input_format a Mma_tf32 || equal_mma_input_format b Mma_tf32))
     || policy.tf32_matmuls)
  &&
  match limits.mma with
  | None -> false
  | Some mma -> (
      let has scopes = List.mem scopes scope ~equal:equal_mma_emission_scope in
      match (a, b, d) with
      | Mma_f16, Mma_f16, Mma_f16
        when Numerics.fp16_mode_accum_wide ~auto_wide:mma.mma_f16_auto_wide
               ~narrow_floored:mma.mma_f16_narrow_floored policy.fp16_arithmetic ->
          has mma.mma_f16_wide_acc_scopes
      | Mma_bf16, Mma_bf16, Mma_bf16
        when Numerics.equal_bf16_mode policy.bf16_arithmetic Numerics.Bf16_wide ->
          has mma.mma_bf16_wide_acc_scopes
      | _ -> true)

let no_codegen_capabilities =
  {
    supports_f64 = false;
    compute_prec = Fn.id;
    accum_prec = Fn.id;
    asynchronous_staging_copy = false;
    compiler_contraction_off = (fun () -> false);
    mma_arm = (fun ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ -> None);
    mma_operand_loads =
      (fun ~a_prec ~b_prec ~d_prec:_ ~scope:_ ~ta:_ ~tb:_ ~a:_ ~b:_ ->
        gathered_operands ~a_prec ~b_prec);
    mma_accepts =
      (fun ~d_prec:_
        ~a_prec:_
        ~b_prec:_
        ~ta:_
        ~tb:_
        ~m:_
        ~n:_
        ~k:_
        ~fragment_target:_
        ~d:_
        ~a:_
        ~b:_
      -> false);
    mma_operand_fragments = (fun ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ -> None);
    mma_kernel_workgroup_bytes = (fun ~workgroup_threads:_ ~triples:_ -> 0);
    workgroup_allocation_alignment = 1;
    workgroup_start_alignment = 1;
    workgroup_reporting_granule = 1;
    lane_all_reduce_workgroup_bytes = (fun ~extent:_ ~prec:_ -> 0);
    warp_reduce_workgroup_bytes = (fun ~extent:_ ~prec:_ -> 0);
    select_blend = (fun _ -> None);
    legality_facts = None;
  }

let codegen_capabilities_fingerprint
    {
      supports_f64;
      compute_prec;
      accum_prec;
      asynchronous_staging_copy;
      (* Keyed by each backend's own [codegen_tag] (its [mma-fallback-unfused] component,
         gh-ocannl-1457), only in the pinned regime, so default keys stay as they were. *)
      compiler_contraction_off = _;
      mma_arm;
      mma_operand_loads = _;
      mma_accepts = _;
      mma_operand_fragments = _;
      mma_kernel_workgroup_bytes = _;
      workgroup_allocation_alignment = _;
      workgroup_start_alignment = _;
      workgroup_reporting_granule = _;
      lane_all_reduce_workgroup_bytes = _;
      warp_reduce_workgroup_bytes = _;
      (* Fixed per backend (already in the schedule cache key), and {!with_select_blend} is
         deliberately outside the schedule cache's identity (gh-ocannl-2326, gh-ocannl-2386). *)
      select_blend = _;
      (* Derived from dialect-fixed hardware/staging hooks (already in the backend identity of the
         schedule cache key) plus [accum_prec] (already tabulated above). *)
      legality_facts = _;
    } =
  let p = Ops.prec_string in
  let resolution f =
    String.concat ~sep:"," (List.map Ops.all_precs ~f:(fun prec -> p prec ^ ">" ^ p (f prec)))
  in
  (* gh-ocannl-1153: the arm table, over every storage triple and scope, listing only the triples
     that have an arm. A policy-chosen arm [accum_prec] does not describe (CUDA's tf32 gate) moves
     the identity through this row — and so does a code change to which arm a mode selects, what it
     accumulates at, or the floor it checks, with the mode unchanged. *)
  let arms =
    List.concat_map all_of_mma_emission_scope ~f:(fun scope ->
        List.concat_map Ops.all_precs ~f:(fun a_prec ->
            List.concat_map Ops.all_precs ~f:(fun b_prec ->
                List.filter_map Ops.all_precs ~f:(fun d_prec ->
                    Option.map (mma_arm ~a_prec ~b_prec ~d_prec ~scope)
                      ~f:(fun { arm_name; arm_accumulator; arm_floor } ->
                        String.concat ~sep:" "
                          [
                            Sexp.to_string (sexp_of_mma_emission_scope scope);
                            p a_prec ^ "*" ^ p b_prec ^ ">" ^ p d_prec;
                            arm_name;
                            "acc=" ^ p arm_accumulator;
                            (match arm_floor with
                            | None -> "no-floor"
                            | Some floor -> "floor=" ^ Int.to_string floor);
                          ])))))
  in
  (* Only a backend with arms carries the row, so the keys of cc and multidev_cc (and of any backend
     without tensor units) are the ones they had before it existed. *)
  let mma_row = if List.is_empty arms then [] else [ "mma:" ^ String.concat ~sep:"," arms ] in
  String.concat ~sep:";"
    ([
       (if supports_f64 then "f64" else "no-f64");
       "compute:" ^ resolution compute_prec;
       "accum:" ^ resolution accum_prec;
       (if asynchronous_staging_copy then "async-staging" else "no-async-staging");
     ]
    @ mma_row)

let no_hardware_limits =
  {
    max_bound_pools = None;
    max_threads_per_workgroup = None;
    max_workgroup_memory_bytes = None;
    workgroup_residency = [];
    max_thread_private_bytes = None;
    max_workgroup_dims = None;
    max_grid_x = None;
    max_work_items_per_dim = None;
    max_grid_yz = None;
    mma = None;
    simd_vector = Vector_file.none;
    peak_flops = None;
    peak_memory_bandwidth = None;
    cache_capacity_bytes = None;
    max_resident_threads = None;
    cache_bandwidth = None;
    issue_rate = None;
    dram_bandwidth = None;
    mma_rate = None;
    device_gather_rate = None;
    multiprocessors = None;
    fill_threads = None;
    fill_chains = None;
    transaction_rate = None;
    device_wavefronts = [];
    workgroup_bytes_per_multiprocessor = None;
    staged_copy_rate = None;
    staged_idle_rate = None;
    shared_load_rate = None;
    fill_lane_width = None;
    barrier_rate = None;
    mma_peak_f16 = None;
    mma_peak_bf16 = None;
    mma_peak_tf32 = None;
    mma_peak_fp8 = None;
    mma_uses_scalar_peak = false;
    native_fp16_arithmetic = false;
    simdgroup_width = None;
    lane_scalar_recompute_cheap = false;
    lane_all_reduce_simdgroups = 1;
    online_softmax_auto_block = 0;
    worker_pool_tag = None;
    codegen_tag = None;
  }

(* A load-free blend adds no arm loads, and a serial-loop-only blend leaves parallel GPU kernels
   short-circuiting, so the wider-arm charge suffices for both. Only an eager blend of loaded arms
   across all kernels needs their union (gh-ocannl-1775). *)
let charges_select_arm_union facts =
  equal_select_blend_policy facts.select_blend_policy Blend_speculable

let blends_serial_loop_selects facts =
  match facts.select_blend_policy with
  | Blend_speculable | Blend_serial_loop -> true
  | No_blend | Blend_load_free -> false

(* The select-blend override (and optional source capture) in effect on this domain: the facts
   record it targets, the select policy it states for them, and any source accumulator. *)
let select_blend_override :
    (backend_facts * select_blend_policy * string list ref option) option Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () -> None)

let with_select_blend ~facts ~blend f =
  let saved = Stdlib.Domain.DLS.get select_blend_override in
  let policy = if blend then Blend_speculable else No_blend in
  Stdlib.Domain.DLS.set select_blend_override (Some (facts, policy, None));
  Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set select_blend_override saved)

let record_select_source ~facts source =
  match Stdlib.Domain.DLS.get select_blend_override with
  | Some (target, _, Some sources) when phys_equal target facts -> sources := source :: !sources
  | _ -> ()

let with_select_rendering_policy ~facts ~policy f =
  let saved = Stdlib.Domain.DLS.get select_blend_override in
  let sources = ref [] in
  Stdlib.Domain.DLS.set select_blend_override (Some (facts, policy, Some sources));
  let result =
    Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set select_blend_override saved)
  in
  (result, List.rev !sources)

let with_select_rendering ~facts ~blend f =
  with_select_rendering_policy ~facts ~policy:(if blend then Blend_speculable else No_blend) f

let effective_facts facts =
  match Stdlib.Domain.DLS.get select_blend_override with
  | Some (target, select_blend_policy, _) when phys_equal target facts ->
      { facts with select_blend_policy }
  | _ -> facts

let binds_hardware_grid facts = equal_grid_execution facts.grid_execution Hardware_grid
let renders_on_host_pool facts = equal_grid_execution facts.grid_execution Host_pool

let facts_inconsistencies facts =
  let grid = binds_hardware_grid facts in
  List.filter_map
    [
      ( facts.workgroup_shared_placement && not grid,
        "workgroup_shared_placement without a hardware grid" );
      (facts.seeds_untuned_default && not grid, "seeds_untuned_default without a hardware grid");
      ( facts.sinks_untuned_reductions && not grid,
        "sinks_untuned_reductions without a hardware grid" );
      ( facts.splits_untuned_reductions && not grid,
        "splits_untuned_reductions without a hardware grid" );
      ( equal_queued_timing facts.queued_timing Queued_deep && not grid,
        "Queued_deep without a hardware grid" );
      ( facts.retries_contended_window && not grid,
        "retries_contended_window without a hardware grid" );
      ( Bool.( <> ) (not (String.is_empty facts.node_ident_prefix)) grid,
        "node_ident_prefix non-empty exactly when not on a hardware grid" );
      ( facts.disables_barrier_loop_unroll && not grid,
        "disables_barrier_loop_unroll without a hardware grid" );
    ]
    ~f:(fun (violated, what) -> Option.some_if violated what)

let cc_facts =
  {
    grid_execution = Host_pool;
    workgroup_shared_placement = false;
    seeds_untuned_default = false;
    sinks_untuned_reductions = false;
    splits_untuned_reductions = false;
    queued_timing = Queued_legacy;
    retries_contended_window = false;
    host_load_attributable = true;
    node_ident_prefix = "";
    source_extension = ".c";
    select_blend_policy = Blend_speculable;
    renders_lane_bounds_check = true;
    disables_barrier_loop_unroll = false;
  }

let cuda_facts =
  {
    grid_execution = Hardware_grid;
    workgroup_shared_placement = true;
    seeds_untuned_default = true;
    sinks_untuned_reductions = true;
    splits_untuned_reductions = true;
    queued_timing = Queued_deep;
    retries_contended_window = false;
    host_load_attributable = false;
    node_ident_prefix = "t_";
    source_extension = ".cu";
    select_blend_policy = No_blend;
    renders_lane_bounds_check = false;
    disables_barrier_loop_unroll = false;
  }

let hip_facts =
  {
    grid_execution = Hardware_grid;
    workgroup_shared_placement = true;
    seeds_untuned_default = true;
    sinks_untuned_reductions = true;
    splits_untuned_reductions = true;
    queued_timing = Queued_deep;
    retries_contended_window = false;
    host_load_attributable = false;
    node_ident_prefix = "t_";
    source_extension = ".hip";
    select_blend_policy = Blend_load_free;
    renders_lane_bounds_check = false;
    disables_barrier_loop_unroll = true;
  }

let metal_facts =
  {
    grid_execution = Hardware_grid;
    workgroup_shared_placement = true;
    seeds_untuned_default = false;
    sinks_untuned_reductions = true;
    splits_untuned_reductions = true;
    queued_timing = Queued_legacy;
    retries_contended_window = true;
    host_load_attributable = false;
    node_ident_prefix = "t_";
    source_extension = ".metal";
    select_blend_policy = Blend_serial_loop;
    renders_lane_bounds_check = false;
    disables_barrier_loop_unroll = false;
  }

let metal_grid_limits =
  let groups = Some (1 lsl 32) in
  { no_hardware_limits with max_grid_x = groups; max_grid_yz = groups }

let limits_key
    ({
       max_bound_pools;
       max_threads_per_workgroup;
       max_workgroup_memory_bytes;
       workgroup_residency;
       max_thread_private_bytes;
       max_workgroup_dims;
       max_grid_x;
       max_work_items_per_dim;
       max_grid_yz;
       mma;
       simd_vector;
       peak_flops;
       peak_memory_bandwidth;
       cache_capacity_bytes = _;
       max_resident_threads = _;
       cache_bandwidth = _;
       issue_rate = _;
       dram_bandwidth = _;
       mma_rate = _;
       device_gather_rate = _;
       multiprocessors = _;
       fill_threads = _;
       fill_chains = _;
       transaction_rate = _;
       device_wavefronts = _;
       workgroup_bytes_per_multiprocessor = _;
       staged_copy_rate = _;
       staged_idle_rate = _;
       shared_load_rate = _;
       fill_lane_width = _;
       barrier_rate = _;
       mma_peak_f16 = _;
       mma_peak_bf16 = _;
       mma_peak_tf32 = _;
       mma_peak_fp8 = _;
       mma_uses_scalar_peak = _;
       native_fp16_arithmetic;
       simdgroup_width;
       lane_scalar_recompute_cheap;
       lane_all_reduce_simdgroups;
       online_softmax_auto_block;
       worker_pool_tag;
       codegen_tag;
     } :
      hardware_limits) : Limits_key.t =
  {
    Limits_key.max_bound_pools;
    max_threads_per_workgroup;
    max_workgroup_memory_bytes;
    workgroup_residency;
    max_thread_private_bytes;
    max_workgroup_dims;
    max_grid_x;
    max_work_items_per_dim;
    max_grid_yz;
    mma;
    simd_vector;
    peak_flops;
    peak_memory_bandwidth;
    native_fp16_arithmetic;
    simdgroup_width;
    lane_scalar_recompute_cheap;
    lane_all_reduce_simdgroups;
    online_softmax_auto_block;
    worker_pool_tag;
    codegen_tag;
  }

let untimed_limits (l : hardware_limits) : untimed_limits =
  {
    cache_capacity = l.cache_capacity_bytes;
    resident_threads = l.max_resident_threads;
    cache_rate = l.cache_bandwidth;
    scalar_rate = l.issue_rate;
    dram_rate = l.dram_bandwidth;
    matrix_rate = l.mma_rate;
    gather_rate = l.device_gather_rate;
    core_count = l.multiprocessors;
    saturation_threads = l.fill_threads;
    chain_cap = l.fill_chains;
    sector_rate = l.transaction_rate;
    wavefronts = l.device_wavefronts;
    workgroup_capacity = l.workgroup_bytes_per_multiprocessor;
    copy_rate = l.staged_copy_rate;
    idle_rate = l.staged_idle_rate;
    shared_rate = l.shared_load_rate;
    lane_width = l.fill_lane_width;
    sync_rate = l.barrier_rate;
  }

let reporting_limits (l : hardware_limits) : reporting_limits =
  {
    rep_mma_peak_f16 = l.mma_peak_f16;
    rep_mma_peak_bf16 = l.mma_peak_bf16;
    rep_mma_peak_tf32 = l.mma_peak_tf32;
    rep_mma_peak_fp8 = l.mma_peak_fp8;
    rep_mma_uses_scalar_peak = l.mma_uses_scalar_peak;
  }

let minimal_mma_capability =
  {
    mma_simd_width = 32;
    mma_tile = (16, 16, 16);
    mma_format_tiles = [];
    mma_f16_wide_acc_scopes = [];
    mma_f16_auto_wide = false;
    mma_f16_narrow_floored = false;
    mma_bf16_wide_acc_scopes = [];
    mma_staged_layouts = [];
    mma_pipeline_depths = [];
  }

let parse_static_properties (props : Sexp.t) : device_dump option =
  let entry = function
    | Sexp.List (Sexp.Atom "device" :: (_ :: _ as fields)) ->
        List.map fields ~f:(function
          | Sexp.List [ Sexp.Atom key; value ] -> Some (key, value)
          | _ -> None)
        |> Option.all
    | _ -> None
  in
  match props with
  | Sexp.List (Sexp.Atom group :: entries) when String.is_suffix group ~suffix:"_devices" ->
      Option.map (Option.all (List.map entries ~f:entry)) ~f:(fun devices -> { group; devices })
  | _ -> None

let simd_lane_ladder = Register_tile.simd_lane_ladder

let simd_lanes_for ~vector_bytes ~elt_bytes ~extent =
  simd_lane_ladder ~vector_bytes ~elt_bytes
  |> List.filter ~f:(fun lanes -> extent >= lanes)
  (* Loop trips: [extent / lanes] vector steps plus [extent mod lanes] scalar remainder iterations.
     Both issue one instruction per body operation, so the sum is comparable across widths with no
     fitted constant -- and it is what makes the choice extent-shaped rather than width-shaped: it
     takes the full width on a long loop (517 at 16 lanes is 32 + 5 trips against 8 lanes' 64 + 5),
     and steps down where the wider vector would leave a remainder the narrower one divides away (40
     is 2 + 8 against 5 + 0). *)
  |> List.min_elt ~compare:(fun a b ->
      let trips lanes = (extent / lanes) + (extent % lanes) in
      match compare_int (trips a) (trips b) with
      | 0 -> compare_int b a (* equal trips: the wider vector *)
      | c -> c)

let simd_reduce_chains ~lanes ~extent =
  if 4 * lanes <= extent then 4 else if 2 * lanes <= extent then 2 else 1

let simd_reduce_lanes_for ~vector_bytes ~elt_bytes ~extent =
  let cost lanes =
    let chains = simd_reduce_chains ~lanes ~extent in
    let step = chains * lanes in
    let steps = extent / step in
    (* One vector update per chain per step (the first step is the chains' initialization), the
       leftover iterations serially, then the epilogue: [chains - 1] whole-vector combines and the
       [lanes - 1] scalar operations of the horizontal fold. *)
    (steps * chains) + (extent - (steps * step)) + (chains - 1) + (lanes - 1)
  in
  simd_lane_ladder ~vector_bytes ~elt_bytes
  |> List.filter ~f:(fun lanes -> extent >= lanes)
  |> List.min_elt ~compare:(fun a b ->
      match compare_int (cost a) (cost b) with
      | 0 -> compare_int b a (* equal cost: the wider vector *)
      | c -> c)
