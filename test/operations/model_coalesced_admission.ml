(* gh-ocannl-1600: model_default ranks the coalesced layouts where both terms that tell them apart
   are priced.

   A coalesced layout never changes which lanes read contiguous cells -- at every gh-ocannl-1479
   cell a coal-n or coal-k leaf measured as its uncoalesced twin, with equal memory transactions.
   What it adds is geometry the uncoalesced site cannot reach: the attention out projection's
   contraction merged into one k of 256 takes deep K tiles (32-256 per block), and those differ from
   their twins only in workgroup memory, which the occupancy factor charges. On HIP's unified
   gfx1151 (minix) the deep-K leaves were the fastest at outproj, and the occupancy factor at the
   physical 128 KiB per WGP made the score's argmin the fastest leaf.

   Here, at that outproj site (b8), lowered on the CPU and scheduled hermetically under a
   minix-shaped stand-in record (nothing compiles, so the claims run on every backend):
   [model_ranks_coalesced] holds exactly where both the transaction rate and the workgroup capacity
   resolve; [model_family_search] with [~coalesced:true] never returns a leaf ranked above the
   uncoalesced walk's pick, which [~coalesced:false] returns. (Without the capacity the menu's best
   would be a 256-deep tile measured 3.6x slower, ahead by a sub-1% op count: hence the gate.)

   Since gh-ocannl-1661 partitions a staged copy across the block's threads, the leaves near the
   outproj argmin scored within 0.1% of each other: the compute leg is flat across the staged block
   tiles. gh-ocannl-1821 adds what orders them -- the staged copies' volume, which a 64-wide block
   tile halves against a 32-wide one -- and, with it, the gate's second geometry term: on a
   rog-shaped record (CUDA's RTX 5070 Ti: no workgroup capacity, a staged-copy rate)
   [model_ranks_coalesced] holds through the copy rate, and at the outproj site at b256 -- where a
   64-wide coal-k tile measured 1.48x faster than the uncoalesced pick -- the walk over the
   coalesced menu returns a coal-k leaf ranked strictly below the uncoalesced walk's pick, which
   without the copy rate it does not. Ranks go to stderr: device constants' quotients. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module BI = Ir.Backend_intf

let minix_like =
  {
    BI.no_hardware_limits with
    max_threads_per_workgroup = Some 1024;
    max_workgroup_memory_bytes = Some 65536;
    workgroup_residency =
      [
        {
          BI.mp_count = 20;
          mp_max_threads = 2048;
          mp_max_blocks = Some 32;
          mp_warp_size = Some 32;
          mp_workgroup_memory_bytes = 131072;
          mp_workgroup_memory_reserve_bytes = 0;
          mp_integrated = true;
        };
      ];
    max_workgroup_dims = Some (1024, 1024, 1024);
    max_grid_yz = Some 65535;
    simdgroup_width = Some 32;
    peak_flops = Some 3.0e13;
    peak_memory_bandwidth = Some 2.56e11;
    untimed =
      BI.seal_untimed
        {
          BI.no_untimed_limits with
          max_resident_threads = Some (20 * 2048);
          issue_rate = Some 2.8e12;
          dram_bandwidth = Some 2.35e11;
          multiprocessors = Some 20;
          fill_threads = Some 384;
          transaction_rate = Some 1.26e13;
          workgroup_bytes_per_multiprocessor = Some 131072;
        };
  }

let without_capacity =
  Limits_fixtures.with_untimed minix_like (fun u ->
      { u with workgroup_bytes_per_multiprocessor = None })

let without_rate =
  Limits_fixtures.with_untimed minix_like (fun u -> { u with transaction_rate = None })

(* CUDA's advisories on rog-nv's RTX 5070 Ti laptop part (46 SMs of 1536 threads), with its
   staged-copy rate and no occupancy capacity. *)
let rog_like =
  {
    BI.no_hardware_limits with
    max_threads_per_workgroup = Some 1024;
    max_workgroup_memory_bytes = Some 49152;
    workgroup_residency =
      [
        {
          BI.mp_count = 46;
          mp_max_threads = 1536;
          mp_max_blocks = Some 24;
          mp_warp_size = Some 32;
          mp_workgroup_memory_bytes = 102400;
          mp_workgroup_memory_reserve_bytes = 1024;
          mp_integrated = false;
        };
      ];
    max_workgroup_dims = Some (1024, 1024, 64);
    max_grid_yz = Some 65535;
    simdgroup_width = Some 32;
    peak_flops = Some 1.5e13;
    peak_memory_bandwidth = Some 8.0e12;
    untimed =
      BI.seal_untimed
        {
          BI.no_untimed_limits with
          cache_capacity_bytes = Some (12 * 1024 * 1024 * 1024);
          cache_bandwidth = Some 1.8e12;
          issue_rate = Some 8.2e12;
          dram_bandwidth = Some 6.0e11;
          max_resident_threads = Some (46 * 1536);
          multiprocessors = Some 46;
          fill_threads = Some 256;
          transaction_rate = Some 1.0e12;
          staged_copy_rate = Some 1.6e12;
          barrier_rate = Some 2.5e11;
        };
  }

let rog_without_copy_rate =
  Limits_fixtures.with_untimed rog_like (fun u ->
      { u with staged_copy_rate = None; barrier_rate = None })

(* Discrete RDNA wave32 HIP advisories (tuf, RX 7700S: 16 WGPs of 2048 threads, gh-ocannl-2280). *)
let tuf_like =
  {
    BI.no_hardware_limits with
    max_threads_per_workgroup = Some 1024;
    max_workgroup_memory_bytes = Some 65536;
    workgroup_residency =
      [
        {
          BI.mp_count = 16;
          mp_max_threads = 2048;
          mp_max_blocks = Some 32;
          mp_warp_size = Some 32;
          mp_workgroup_memory_bytes = 131072;
          mp_workgroup_memory_reserve_bytes = 0;
          mp_integrated = false;
        };
      ];
    max_workgroup_dims = Some (1024, 1024, 1024);
    max_grid_yz = Some 65535;
    simdgroup_width = Some 32;
    peak_flops = Some 1.0e13;
    peak_memory_bandwidth = Some 6.0e12;
    untimed =
      BI.seal_untimed
        {
          BI.no_untimed_limits with
          cache_capacity_bytes = Some (2 * 1024 * 1024 * 1024);
          cache_bandwidth = Some 1.3e12;
          issue_rate = Some 1.9e12;
          dram_bandwidth = Some 2.6e11;
          max_resident_threads = Some (16 * 2048);
          multiprocessors = Some 16;
          fill_threads = Some 512;
          transaction_rate = Some 1.0e11;
          workgroup_bytes_per_multiprocessor = Some 131072;
          staged_copy_rate = Some 5.0e11;
          staged_idle_rate = Some 3.0e11;
          shared_load_rate = Some 6.3e11;
          fill_lane_width = Some 32;
          barrier_rate = Some 2.0e10;
        };
  }

let () =
  p "the coalesced layouts are ranked where the rate and the capacity both resolve"
    (Autotune.model_ranks_coalesced ~limits:minix_like);
  p "not without the workgroup capacity"
    (not (Autotune.model_ranks_coalesced ~limits:without_capacity));
  p "not without the transaction rate" (not (Autotune.model_ranks_coalesced ~limits:without_rate));
  p "not without the launch fill's multiprocessor count, which the occupancy factor reads"
    (not
       (Autotune.model_ranks_coalesced
          ~limits:
            (Limits_fixtures.with_untimed minix_like (fun u ->
                 { u with multiprocessors = None; fill_threads = None }))));
  p "not without the device residency"
    (not
       (Autotune.model_ranks_coalesced
          ~limits:
            (Limits_fixtures.with_untimed minix_like (fun u ->
                 { u with max_resident_threads = None }))));
  p "not without a lane width"
    (not (Autotune.model_ranks_coalesced ~limits:{ minix_like with simdgroup_width = None }))

(* gh-ocannl-1821: the copy rate is the other geometry term the gate accepts. *)
let () =
  p "the coalesced layouts are ranked through the staged-copy rate, without a capacity"
    (Autotune.model_ranks_coalesced ~limits:rog_like);
  p "not without the staged-copy rate (and no capacity)"
    (not (Autotune.model_ranks_coalesced ~limits:rog_without_copy_rate));
  p "not through the copy rate without the launch fill it prices with"
    (not
       (Autotune.model_ranks_coalesced
          ~limits:
            (Limits_fixtures.with_untimed rog_like (fun u ->
                 { u with multiprocessors = None; fill_threads = None }))));
  p "not through the copy rate without the transaction rate"
    (not
       (Autotune.model_ranks_coalesced
          ~limits:
            (Limits_fixtures.with_untimed rog_like (fun u -> { u with transaction_rate = None }))));
  p "the coalesced layouts are ranked on discrete RDNA wave32 HIP (tuf)"
    (Autotune.model_ranks_coalesced ~limits:tuf_like);
  p "not on discrete RDNA wave32 HIP without the transaction rate"
    (not
       (Autotune.model_ranks_coalesced
          ~limits:
            (Limits_fixtures.with_untimed tuf_like (fun u -> { u with transaction_rate = None }))))

let () =
  let ctx = Context.cpu () in
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  let w = NTDSL.init ~l:"mca_wout" ~prec:Ir.Ops.single ~o:[ 256 ] ~i:[ 8; 32 ] ~f:cell () in
  let x = NTDSL.init ~l:"mca_xout" ~prec:Ir.Ops.single ~b:[ 8; 128 ] ~o:[ 8; 32 ] ~f:cell () in
  let%op d = w * x in
  let base =
    Context.lowered_for_decisions ~name:"mca_outproj" ctx (Train.forward d) Ir.Indexing.Empty
  in
  let capabilities = BI.no_codegen_capabilities in
  let ranked ~limits segs = Option.map (Autotune.ranking_ms ~capabilities ~limits segs) ~f:fst in
  let search ~limits ~coalesced () =
    let score = ranked ~limits in
    match
      Autotune.model_family_search ~coalesced ~capabilities ~is_gpu:true ~is_cpu:false ~limits
        ~static_indices:[] ~peak_flops:limits.peak_flops
        ~peak_memory_bandwidth:limits.peak_memory_bandwidth ~score ~incumbent:Float.infinity base
    with
    | Some (Some (p, rank), _, _) ->
        Stdio.eprintf "model_coalesced_admission: coalesced=%b pick %s rank %.6f ms%s\n" coalesced
          (Autotune.sketch_params_label p) rank " (not part of the golden)";
        Some (p, rank)
    | _ -> None
  in
  (* Every coalesced leaf's rank, for the record. *)
  List.iter
    (Autotune.coalesced_seed_params ~capabilities ~is_gpu:true ~is_cpu:false ~limits:minix_like base)
    ~f:(fun p ->
      let rank =
        match
          Ir.Schedule.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p base))
            base
        with
        | exception e -> "refused: " ^ Exn.to_string e
        | post ->
            Option.value_map (Autotune.ranking_ms ~capabilities ~limits:minix_like [ post ])
              ~default:"n/a" ~f:(fun (r, _) -> Printf.sprintf "%.6f" r)
      in
      Stdio.eprintf "model_coalesced_admission: %s rank %s (not part of the golden)\n"
        (Autotune.sketch_params_label p) rank);
  let plain = search ~limits:minix_like ~coalesced:false () in
  let with_coal = search ~limits:minix_like ~coalesced:true () in
  p "the uncoalesced walk returns an uncoalesced leaf"
    (Option.exists plain ~f:(fun (p, _) -> Option.is_none p.Autotune.sk_coalesce));
  p "with the coalesced menu, the pick ranks no higher than the uncoalesced walk's"
    (match (plain, with_coal) with Some (_, r0), Some (_, r1) -> Float.(r1 <= r0) | _ -> false);
  (* gh-ocannl-2280 / gh-ocannl-2516: on discrete RDNA wave32 HIP (tuf_like) at outproj b8, 3D
     workgroup splitting drops 64x64x8/4x4's copy guard, so the uncoalesced walk prefers guard-free
     64x64x8/4x4 bgrid while the coalesced walk picks 64x64x32/4x4 bgrid coal-k (thanks to
     barrier_rate); dropping workgroup_bytes_per_multiprocessor flips the coalesced pick to
     64x64x128/4x4 bgrid coal-k nopad. *)
  let pick_label res = Option.map res ~f:(fun (p, _) -> Autotune.sketch_params_label p) in
  let tuf_plain = search ~limits:tuf_like ~coalesced:false () in
  let tuf_coal = search ~limits:tuf_like ~coalesced:true () in
  let tuf_noocc =
    search
      ~limits:
        (Limits_fixtures.with_untimed tuf_like (fun u ->
             { u with workgroup_bytes_per_multiprocessor = None }))
      ~coalesced:true ()
  in
  p "on tuf_like at outproj b8, the coalesced walk picks 64x64x32/4x4 bgrid coal-k"
    (Option.equal String.equal (pick_label tuf_coal) (Some "gpu 64x64x32/4x4 bgrid coal-k"));
  p "on tuf_like at outproj b8, the uncoalesced walk picks guard-free 64x64x8/4x4 bgrid"
    (Option.equal String.equal (pick_label tuf_plain) (Some "gpu 64x64x8/4x4 bgrid"));
  p
    "dropping workgroup capacity on tuf_like flips the coalesced b8 pick to 64x64x128/4x4 bgrid \
     coal-k"
    (Option.equal String.equal (pick_label tuf_noocc) (Some "gpu 64x64x128/4x4 bgrid coal-k nopad"));
  (* gh-ocannl-2280: staged_idle_rate still separates genuinely guarded 64x64x8/4x4 (wgrad b8, where
     the transposed operand keeps its Workgroup i < 8 copy guard) from 32x32x8/4x4. *)
  let k_wg = 8 * 128 in
  let dy = NTDSL.init ~l:"mca_wg_dy" ~prec:Ir.Ops.single ~o:[ k_wg; 256 ] ~f:cell () in
  let xw = NTDSL.init ~l:"mca_wg_x" ~prec:Ir.Ops.single ~o:[ k_wg; 1024 ] ~f:cell () in
  let%op dw = dy +* "ko; ki => oi" xw in
  let wg_base =
    Context.lowered_for_decisions ~name:"mca_wgrad" ctx (Train.forward dw) Ir.Indexing.Empty
  in
  let wg_search ~limits =
    let score = ranked ~limits in
    match
      Autotune.model_family_search ~coalesced:false ~capabilities ~is_gpu:true ~is_cpu:false ~limits
        ~static_indices:[] ~peak_flops:limits.peak_flops
        ~peak_memory_bandwidth:limits.peak_memory_bandwidth ~score ~incumbent:Float.infinity wg_base
    with
    | Some (Some (p, _), _, _) -> Some (Autotune.sketch_params_label p)
    | _ -> None
  in
  p "at guarded wgrad b8, a tight staged_idle_rate flips 64x64x8/4x4 to 32x32x8/4x4"
    (Option.equal String.equal
       (wg_search
          ~limits:
            (Limits_fixtures.with_untimed tuf_like (fun u ->
                 { u with staged_idle_rate = Some 1.0e11 })))
       (Some "gpu 32x32x8/4x4")
    && Option.equal String.equal
         (wg_search
            ~limits:
              (Limits_fixtures.with_untimed tuf_like (fun u -> { u with staged_idle_rate = None })))
         (Some "gpu 64x64x8/4x4"));
  ()

(* gh-ocannl-1821: at outproj b256 under the rog-shaped record, the real score's coalesced walk
   finds a coal-k leaf strictly below the uncoalesced pick; without the copy rate, nothing below
   it. *)
let () =
  let ctx = Context.cpu () in
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  let w = NTDSL.init ~l:"mca_wout256" ~prec:Ir.Ops.single ~o:[ 256 ] ~i:[ 8; 32 ] ~f:cell () in
  let x = NTDSL.init ~l:"mca_xout256" ~prec:Ir.Ops.single ~b:[ 256; 128 ] ~o:[ 8; 32 ] ~f:cell () in
  let%op d = w * x in
  let base =
    Context.lowered_for_decisions ~name:"mca_outproj256" ctx (Train.forward d) Ir.Indexing.Empty
  in
  let capabilities = BI.no_codegen_capabilities in
  let search ~limits ~coalesced =
    let score segs = Option.map (Autotune.ranking_ms ~capabilities ~limits segs) ~f:fst in
    match
      Autotune.model_family_search ~coalesced ~capabilities ~is_gpu:true ~is_cpu:false ~limits
        ~static_indices:[] ~peak_flops:limits.BI.peak_flops
        ~peak_memory_bandwidth:limits.peak_memory_bandwidth ~score ~incumbent:Float.infinity base
    with
    | Some (Some (p, rank), _, _) ->
        Stdio.eprintf "model_coalesced_admission: b256 coalesced=%b pick %s rank %.6f ms%s\n"
          coalesced (Autotune.sketch_params_label p) rank " (not part of the golden)";
        Some (p, rank)
    | _ -> None
  in
  let is_coal_k (p : Autotune.sketch_params) =
    match p.sk_coalesce with Some Autotune.Coalesce_contraction -> true | _ -> false
  in
  let strictly_better ~limits =
    match (search ~limits ~coalesced:false, search ~limits ~coalesced:true) with
    | Some (p0, r0), Some (p, r1) ->
        Option.is_none p0.Autotune.sk_coalesce && is_coal_k p && Float.(r1 < r0)
    | _ -> false
  in
  p "under the staged-copy rate, a coal-k leaf strictly beats the uncoalesced walk's pick at b256"
    (strictly_better ~limits:rog_like);
  p
    "without it, both walks return a pick, the uncoalesced one uncoalesced, and the coalesced \
     menu's ranks no lower"
    (match
       ( search ~limits:rog_without_copy_rate ~coalesced:false,
         search ~limits:rog_without_copy_rate ~coalesced:true )
     with
    | Some (p0, r0), Some (_, r1) -> Option.is_none p0.Autotune.sk_coalesce && Float.(r1 >= r0)
    | _ -> false);
  let pick_label res = Option.map res ~f:(fun (p, _) -> Autotune.sketch_params_label p) in
  (* gh-ocannl-2516: verify outproj b256 64x64x8/4x4 bgrid is 3D-split (8, 2, 16) with zero copy
     guards, so 64x64x64/4x4 bgrid coal-k beats it purely through the barrier term (negative
     control: dropping barrier_rate flips the coalesced pick back to 64x64x8/4x4 bgrid). *)
  let p_64x8_opt =
    match Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:rog_like base with
    | None -> None
    | Some tree ->
        List.find (Ir.Schedule_space.leaves tree) ~f:(fun sp ->
            Autotune.scalar_blocktile sp && sp.sk_bm = 64 && sp.sk_bn = 64 && sp.sk_bk = 8
            && sp.sk_tm = 4 && sp.sk_tn = 4 && sp.sk_batch_grid)
  in
  p "gh2516: outproj b256 64x64x8/4x4 bgrid launches 3D (8, 2, 16) with zero copy guards"
    (match p_64x8_opt with
    | None -> false
    | Some sp ->
        let post =
          Ir.Schedule.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:sp base))
            base
        in
        let dims = LL.launch_dims post.LL.llc in
        let census =
          Ir.Cost_model.operand_census ~is_staged:(Ir.Cost_model.staged_in post) post.LL.llc
        in
        let idle = List.sum (module Float) census.oc_idle ~f:(fun c -> c.Ir.Cost_model.cx_count) in
        Array.equal Int.equal dims.LL.block [| 8; 2; 16 |]
        && (not (List.is_empty census.oc_staged))
        && Float.equal idle 0.);
  let rog_coal = search ~limits:rog_like ~coalesced:true in
  let rog_nobar =
    search
      ~limits:(Limits_fixtures.with_untimed rog_like (fun u -> { u with barrier_rate = None }))
      ~coalesced:true
  in
  p "on rog_like at outproj b256, the coalesced walk keeps padded 64x64x64/4x4 bgrid coal-k"
    (Option.equal String.equal (pick_label rog_coal) (Some "gpu 64x64x64/4x4 bgrid coal-k"));
  p "negative control: dropping barrier_rate on rog_like flips outproj b256 back to 64x64x8/4x4"
    (Option.equal String.equal (pick_label rog_nobar) (Some "gpu 64x64x8/4x4 bgrid"));
  let tuf_plain = search ~limits:tuf_like ~coalesced:false in
  let tuf_coal = search ~limits:tuf_like ~coalesced:true in
  let tuf_nobar =
    search
      ~limits:(Limits_fixtures.with_untimed tuf_like (fun u -> { u with barrier_rate = None }))
      ~coalesced:true
  in
  let tuf_noocc =
    search
      ~limits:
        (Limits_fixtures.with_untimed tuf_like (fun u ->
             { u with workgroup_bytes_per_multiprocessor = None }))
      ~coalesced:true
  in
  p "on tuf_like at outproj b256, the coalesced walk picks 64x64x32/4x4 bgrid coal-k nopad"
    (Option.equal String.equal (pick_label tuf_coal) (Some "gpu 64x64x32/4x4 bgrid coal-k nopad"));
  p "on tuf_like at outproj b256, the uncoalesced walk picks guard-free 64x64x8/4x4 bgrid"
    (Option.equal String.equal (pick_label tuf_plain) (Some "gpu 64x64x8/4x4 bgrid"));
  p "negative control: dropping barrier_rate on tuf_like flips outproj b256 back to 64x64x8/4x4"
    (Option.equal String.equal (pick_label tuf_nobar) (Some "gpu 64x64x8/4x4 bgrid"));
  p
    "dropping workgroup capacity on tuf_like flips the coalesced b256 pick to 64x64x128/4x4 bgrid \
     coal-k"
    (Option.equal String.equal (pick_label tuf_noocc) (Some "gpu 64x64x128/4x4 bgrid coal-k nopad"))

(* gh-ocannl-3209: the q/k/v projection with a per-column bias and a relu. Over a seeded incumbent
   (CUDA and HIP) the model's walk picks a fused columns leaf, ranked strictly below the pick it
   makes without them; over any other (Metal) it makes that same pick with or without them. *)
let () =
  let ctx = Context.cpu () in
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  let w = NTDSL.init ~l:"mca_wtail" ~prec:Ir.Ops.single ~o:[ 8; 32 ] ~i:[ 256 ] ~f:cell () in
  let x = NTDSL.init ~l:"mca_xtail" ~prec:Ir.Ops.single ~b:[ 256; 128 ] ~o:[ 256 ] ~f:cell () in
  let b = NTDSL.init ~l:"mca_btail" ~prec:Ir.Ops.single ~o:[ 8; 32 ] ~f:cell () in
  let%op d = relu ((w * x) + b) in
  let base =
    Context.lowered_for_decisions ~name:"mca_qkv_tail" ctx (Train.forward d) Ir.Indexing.Empty
  in
  let capabilities = BI.no_codegen_capabilities in
  let is_fused (q : Autotune.sketch_params) =
    q.sk_epilogue && match q.sk_coalesce with Some Autotune.Coalesce_columns -> true | _ -> false
  in
  let pick ~limits ~admit =
    let score segs = Option.map (Autotune.ranking_ms ~capabilities ~limits segs) ~f:fst in
    match
      Autotune.model_family_search ~admit ~coalesced:true ~capabilities ~is_gpu:true ~is_cpu:false
        ~limits ~static_indices:[] ~peak_flops:limits.BI.peak_flops
        ~peak_memory_bandwidth:limits.peak_memory_bandwidth ~score ~incumbent:Float.infinity base
    with
    | Some (Some (q, rank), _, _) ->
        Stdio.eprintf "model_coalesced_admission: qkv_tail pick %s rank %.6f ms%s\n"
          (Autotune.sketch_params_label q) rank " (not part of the golden)";
        Some (q, rank)
    | _ -> None
  in
  List.iter
    [
      ("rog_like", rog_like, BI.cuda_facts, true);
      ("tuf_like", tuf_like, BI.hip_facts, true);
      ("rog_like under Metal's facts", rog_like, BI.metal_facts, false);
    ]
    ~f:(fun (what, limits, facts, takes_fused) ->
      let admits =
        Autotune.model_admits
          ~coalesced:(Autotune.model_ranks_coalesced ~limits)
          ~seeding:(Autotune.model_seeding ~facts ~limits)
      in
      let with_fused = pick ~limits ~admit:admits
      and without = pick ~limits ~admit:(fun q -> admits q && not (is_fused q)) in
      p
        (Printf.sprintf "on %s at qkv_tail b256, the walk %s" what
           (if takes_fused then "picks a fused columns leaf, strictly below its pick without them"
            else "picks as it does without the fused columns leaves"))
        (match (with_fused, without) with
        | Some (q, r1), Some (q0, r0) when takes_fused ->
            is_fused q && (not (is_fused q0)) && Float.(r1 < r0)
        | Some (q, _), Some (q0, _) -> (not (is_fused q)) && Poly.equal q q0
        | _ -> false))
