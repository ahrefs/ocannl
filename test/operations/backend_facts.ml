(* gh-ocannl-1723: what a compiler decision asks of a backend is the backend's stated capability
   facts ([Ir.Backend_intf.backend_facts]), never a test of its name.

   Two relationships, each from where its link cost is paid. [marker_backend_vocabulary] holds the
   facts over every backend without a device (names reach their module's facts; the facts are
   consistent; a non-backend name is refused). This test adds the two that need more:

   - the running backend: the facts a live context reports are the facts its name parses to, and its
   [grid_execution] agrees with the device's own limits, which bound a workgroup's threads exactly
   on a backend that binds hardware axes ([Backend_device_common.hardware_limits]). An agreement
   check only: the facts are never inferred from the limits. - the consumers: holding every other
   fact fixed, varying one fact moves the decision that reads it. A migration that threaded the
   facts through and kept deciding on something else would leave these claims false. *)

open Base
open Verdict.Claims
module BI = Ir.Backend_intf
module Sched = Ir.Schedule
module Tn = Ir.Tnode
module LL = Ir.Low_level

let () =
  let ctx = Context.auto () in
  let name = Context.backend_name ctx in
  (* A backend-uniform golden cannot say which backend ran it (gh-ocannl-622). *)
  Stdio.eprintf "backend_facts: on the %s backend (not part of the golden)\n%!" name;
  let facts = Context.backend_facts ctx in
  p "a live context's facts are the facts its backend's name parses to"
    (BI.equal_backend_facts facts (Context.backend_facts_of_name name));
  let limits = Context.hardware_limits ctx in
  p "the facts bind a hardware grid exactly where the device bounds a workgroup's threads"
    (Bool.equal (BI.binds_hardware_grid facts) (Option.is_some limits.max_threads_per_workgroup));
  let caps = Context.codegen_capabilities ctx in
  let blend_precs =
    if String.equal name "metal" then [ Ir.Ops.single ] else [ Ir.Ops.single; Ir.Ops.double ]
  in
  p_all "codegen_capabilities.select_blend at f32 and f64 agrees with the select blend policy"
    blend_precs ~f:(fun prec ->
      Bool.equal
        (Option.is_some (caps.BI.select_blend prec))
        (not (BI.equal_select_blend_policy facts.BI.select_blend_policy No_blend)));
  let cc_leg = Verdict.leg ~when_:(BI.renders_on_host_pool facts) ~on:name () in
  Verdict.in_leg ~leg:cc_leg
    "on cc, codegen_capabilities.select_blend reports Blend_truth at f32 and f64 and None elsewhere"
    (fun label ->
      p_all label Ir.Ops.all_precs ~f:(fun prec ->
          match (prec, caps.BI.select_blend prec) with
          | (Ir.Ops.Single_prec _ | Ir.Ops.Double_prec _), Some `Blend_truth -> true
          | (Ir.Ops.Single_prec _ | Ir.Ops.Double_prec _), _ -> false
          | _, None -> true
          | _, Some _ -> false));
  (* Has teeth on backends that blend by default (cc, HIP); trivially true where [select_blend] is
     already [None], kept unconditional so the golden stays backend-uniform. *)
  p_all "under with_select_blend ~blend:false, codegen_capabilities.select_blend answers None"
    Ir.Ops.all_precs ~f:(fun prec ->
      BI.with_select_blend ~facts ~blend:false (fun () ->
          Option.is_none (caps.BI.select_blend prec)))

(* Each fact varied alone, from both a host-pool and a hardware-grid record, so a consumer that read
   another fact in its place -- one that happens to agree on today's backends -- moves where it
   should not, or stays where it should move. *)
let bases = [ BI.cc_facts; BI.cuda_facts; BI.metal_facts ]

let moves what ~vary ~decide =
  p_all what bases ~f:(fun base ->
      let a, b = vary base in
      not (Poly.equal (decide a) (decide b)))

let () =
  moves "grid_execution alone moves the GPU and CPU search-shaping key reads"
    ~vary:(fun f ->
      ({ f with BI.grid_execution = Hardware_grid }, { f with BI.grid_execution = Host_pool }))
    ~decide:(fun facts ->
      ( Sched.search_shaping_key_read ~facts "gpu_schedule_block_size",
        Sched.search_shaping_key_read ~facts "cpu_schedule_min_work",
        Autotune.search_shaping_key_read ~facts "autotune_register_tile_rm_twin" ));
  (* The premise of the device-memory floor (gh-ocannl-1554): a node written, read by another
     statement and not settled on the device, under limits that bound nothing. *)
  let tn =
    Tn.create (Tn.Specified Ir.Ops.single) ~id:960_000_001 ~label:[ "bf_fused" ]
      ~unpadded_dims:(lazy [| 4 |])
      ~padding:(lazy None)
      ()
  in
  let node = LL.get_node (Hashtbl.create (module Tn)) tn in
  node.has_assignment <- true;
  node.read_by_other <- true;
  let plc = Tn.Placements.create () in
  moves "workgroup_shared_placement alone moves whether a node may be kept off the device"
    ~vary:(fun f ->
      ( { f with BI.workgroup_shared_placement = true },
        { f with BI.workgroup_shared_placement = false } ))
    ~decide:(fun facts ->
      Sched.may_keep_off_device ~facts ~limits:BI.no_hardware_limits plc tn node);
  p_all "the sketch and seeded-singles keys follow the sketch seeding fact"
    (List.cartesian_product bases [ false; true ])
    ~f:(fun (f, seeds_untuned_default) ->
      let facts = { f with BI.seeds_untuned_default } in
      let reads key =
        Bool.equal (Autotune.search_shaping_key_read ~facts key) seeds_untuned_default
      in
      reads "gpu_default_sketch_min_reduction" && reads "autotune_seeded_singles");
  moves "sinks_untuned_reductions alone moves whether the untuned sink key is read"
    ~vary:(fun f ->
      ({ f with BI.sinks_untuned_reductions = true }, { f with BI.sinks_untuned_reductions = false }))
    ~decide:(fun facts -> Autotune.search_shaping_key_read ~facts "gpu_default_reduction_sink");
  moves "splits_untuned_reductions alone moves whether the untuned split key is read"
    ~vary:(fun f ->
      ( { f with BI.splits_untuned_reductions = true },
        { f with BI.splits_untuned_reductions = false } ))
    ~decide:(fun facts ->
      Autotune.search_shaping_key_read ~facts "gpu_default_split_reduce_min_serial");
  moves "queued_timing alone moves the queued batch depth cap"
    ~vary:(fun f ->
      ({ f with BI.queued_timing = Queued_deep }, { f with BI.queued_timing = Queued_legacy }))
    ~decide:Autotune.queue_depth_cap_for_backend;
  moves "retries_contended_window alone moves the contended-window retry"
    ~vary:(fun f ->
      ({ f with BI.retries_contended_window = true }, { f with BI.retries_contended_window = false }))
    ~decide:Autotune.retry_contended_window_for_backend;
  moves "host_load_attributable alone moves the dispersion policy"
    ~vary:(fun f ->
      ({ f with BI.host_load_attributable = true }, { f with BI.host_load_attributable = false }))
    ~decide:Autotune.dispersion_policy_for_backend;
  (* gh-ocannl-1990: read at every backend's compile, with the key asked for. *)
  moves
    "renders_lane_bounds_check alone moves whether a compile under the key owes the cc-only notice"
    ~vary:(fun f ->
      ( { f with BI.renders_lane_bounds_check = true },
        { f with BI.renders_lane_bounds_check = false } ))
    ~decide:(fun facts ->
      Context.Backends.unchecked_lane_bounds_notice ~facts ~requested:true ~backend:"probe");
  (* gh-ocannl-2535: read by Cuda_like_config to gate guarded barrier-carrying loop no-unroll
     pragmas and HIP's schedule-cache codegen_tag. *)
  moves
    "disables_barrier_loop_unroll alone moves the CUDA-like barrier-loop no-unroll pragma and HIP \
     codegen_tag"
    ~vary:(fun f ->
      ( { f with BI.disables_barrier_loop_unroll = true },
        { f with BI.disables_barrier_loop_unroll = false } ))
    ~decide:(fun facts ->
      let module Cfg =
        Ir.Cuda_like_config.Make
          (struct
            include Ir.Cuda_like_config.Hip

            let backend_facts = facts
            let builtins = []
            let extra_blacklist = []
          end)
          (struct
            let procs = [||]
          end)
      in
      ( Cfg.barrier_loop_nounroll_pragma,
        Ir.Cuda_like_config.Hip.codegen_tag ~facts ~target_archs:[] () ))

(* gh-ocannl-1775: the inline fan-in guard charges a value select as the backend renders it, read at
   the lowering seam every compile and the autotune decision surface go through
   ([Backends.lower_assignments ~facts]). [y = where mask (a1 + a2 + a3) (b1 + ... + b5)], reduced
   into a materialized root: short-circuiting, [y]'s fan-in is the mask and the wider arm (6, within
   the cap of 8); blended, the mask and both arms (9), and the cap materializes it. *)
let () =
  let open Ocannl.Operation.DSL_modules in
  let init l k =
    NTDSL.init ~l ~prec:Ir.Ops.single ~o:[ 4 ] ~f:(fun idcs -> Float.of_int (k + idcs.(0))) ()
  in
  let mask = init "bf_mask" 0 in
  let sum ks =
    List.map ks ~f:(fun k -> init (Printf.sprintf "bf_w%d" k) k) |> List.reduce_exn ~f:TDSL.O.( + )
  in
  let y = TDSL.O.where mask (sum [ 1; 2; 3 ]) (sum [ 4; 5; 6; 7; 8 ]) in
  let root = TDSL.O.einsum1 "i=>0" y in
  Ocannl.Train.set_materialized root.Tensor.value;
  let comp = Ocannl.Train.forward root in
  (* The frontend gate, which finishes shape inference, as a compile would. *)
  ignore (Context.lowered_for_decisions (Context.auto ()) comp Ir.Indexing.Empty : LL.optimized);
  let materializes facts =
    let _, (o : LL.optimized) =
      Context.Backends.lower_assignments ~facts ~limits:BI.no_hardware_limits ~accum_prec:Fn.id
        (LL.empty_optimize_ctx ()) Ir.Indexing.Empty comp.Ir.Assignments.asgns
    in
    Tn.Placements.known_non_virtual o.LL.optimize_ctx.placements y.Tensor.value
  in
  moves "speculating loaded arms moves the inline fan-in cap's decision on a select"
    ~vary:(fun f ->
      ( { f with BI.select_blend_policy = Blend_speculable },
        { f with BI.select_blend_policy = No_blend } ))
    ~decide:materializes;
  p_none "load-free blending keeps the loaded select within the fan-in cap" bases ~f:(fun f ->
      materializes { f with BI.select_blend_policy = Blend_load_free });
  p_none "serial-loop blending keeps the loaded select within the fan-in cap" bases ~f:(fun f ->
      materializes { f with BI.select_blend_policy = Blend_serial_loop })
