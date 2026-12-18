(* gh-ocannl-1253: the ranking score charges an untiled contraction for its operand re-reads.

   [Ir.Cost_model.analyze] charges distinct cells under a perfect cache, so it scores the untiled
   weight gradient [dw[o,i] += dy[k,o] * x[k,i]] exactly at its roofline floor however often each
   block re-reads the operands, and no reuse-tiled plan can rank below it. The ranking score
   ([Cost_model.ranking_seconds]) charges global reads per block -- the cells one block touches, its
   [Grid] loops standing still, times the blocks -- once the working set (per-block bytes times
   resident blocks) exceeds the cache capacity.

   Hand-built IR, scheduled by the default GPU preset and by the GPU sketch family under a
   GPU-shaped [hardware_limits] record, on whatever backend runs the test: nothing is compiled or
   executed, and every claim is an integer or a comparison of two scores. The envelope is passed
   explicitly (bandwidth-dominant, so the byte counts decide), never read from configuration.

   The claims: the untiled default plan requests between [M·N·K·elt] and [M·N·K·elt·(1 + 1/wg)] of
   its operands, [wg] its workgroup size; a [bm × bn] scalar blocktile requests exactly
   [M·N·K·elt·(1/bm + 1/bn)]; at or below capacity, and with no capacity, the score is [analyze]'s
   roofline; raising the capacity never raises the score; within capacity a cache tier charges the
   re-reads at the cache bandwidth, monotonically in it; and on every leaf of the site's GPU sketch
   tree and on the default plan, the branch-and-bound's bound ([completion_floor]'s roofline) is at
   most [analyze]'s roofline, which is at most the score -- the score can never make the bound prune
   a winner. *)

open Base
module LL = Ir.Low_level
module Sched = Ir.Schedule
module CM = Ir.Cost_model
module Tn = Ir.Tnode
open Verdict.Claims

let nk = 512
and nm = 128
and nn = 256

let elt = 4
let node = Ll_test.node_factory ~first_id:125300 ~dims:[| 1 |] ()
let dy = node ~dims:[| nk; nm |] "cmr_dy"
let x = node ~dims:[| nk; nn |] "cmr_x"
let dw = node ~dims:[| nm; nn |] "cmr_dw"
let () = List.iter [ dy; x; dw ] ~f:Ll_test.materialize
let it = Ll_test.iter

(* [dw[o,i] += dy[k,o] * x[k,i]], loops (o, i, k): the contraction innermost, as the matmul
   detection reads it. No [Zero_out]: the default GPU preset's race analysis declines a kernel
   zeroing a materialized node (the pipeline expands such zeros into a segment of their own). *)
let wgrad () =
  let o = Ll_test.sym () and i = Ll_test.sym () and k = Ll_test.sym () in
  Ll_test.loop_n o nm
    (Ll_test.loop_n i nn
       (Ll_test.loop_n k nk
          (Ll_test.set dw
             [| it o; it i |]
             (LL.Ternop
                ( Ir.Ops.FMA,
                  (Ll_test.get dy [| it k; it o |], Ll_test.single),
                  (Ll_test.get x [| it k; it i |], Ll_test.single),
                  (Ll_test.get dw [| it o; it i |], Ll_test.single) )))))

(* A GPU-shaped device: workgroups of up to 1024 threads, 48 KiB of shared memory, 32-wide
   simdgroups. The capacity and residency are passed to the score explicitly below. *)
let limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    max_threads_per_workgroup = Some 1024;
    max_workgroup_memory_bytes = Some 49152;
    max_workgroup_dims = Some (1024, 1024, 64);
    max_grid_yz = Some 65535;
    simdgroup_width = Some 32;
  }

let peak_flops = 1e15
and peak_memory_bandwidth = 1e11

let resident = 8192

(* The within-capacity tier: a cache 10x faster than DRAM, as the HIP boxes measured. *)
let cache = 10. *. peak_memory_bandwidth
let base = Ll_test.optimize ~name:"cmr_wgrad" (wgrad ())
let hermetic (o : LL.optimized) = LL.hermetic_copy o
let scheduled sched = Sched.apply sched (hermetic base)
let untiled = scheduled (Sched.default_gpu ~limits (hermetic base))

let requested (o : LL.optimized) =
  let r = CM.reuse_traffic ~max_resident_threads:resident ~is_global:(CM.global_in o) o.LL.llc in
  let of_ tn = List.Assoc.find r.CM.ru_requested tn ~equal:Tn.equal |> Option.value ~default:0 in
  (r, of_ dy + of_ x)

let rank ?cache_capacity_bytes ?cache_bandwidth (o : LL.optimized) =
  let rates =
    {
      CM.no_rates with
      preset =
        { CM.no_rates.preset with capacity = cache_capacity_bytes; cache_rate = cache_bandwidth };
    }
  in
  Cost_model_fixtures.ranking_seconds ~peak_flops ~peak_memory_bandwidth ~rates
    ~max_resident_threads:resident ~is_global:(CM.global_in o) o.LL.llc

let bound_of (o : LL.optimized) =
  let s = CM.analyze o.LL.llc in
  CM.roofline_seconds ~peak_flops ~peak_memory_bandwidth ~flops:s.CM.flops ~bytes:(CM.total_bytes s)
    ()

let floor_bound =
  let f = CM.completion_floor base.LL.llc in
  CM.roofline_seconds ~peak_flops ~peak_memory_bandwidth ~flops:f.CM.fr_flops ~bytes:f.CM.fr_bytes
    ()

let mnk = nm * nn * nk * elt
let dims a = String.concat ~sep:"x" (Array.to_list (Array.map a ~f:Int.to_string))
let le a b = match (a, b) with Some a, Some b -> Float.(a <= b) | _ -> false

let () =
  let launch = LL.launch_dims untiled.LL.llc in
  let wg = Array.fold launch.LL.block ~init:1 ~f:( * ) in
  let r, req = requested untiled in
  Stdio.eprintf "untiled: grid=%s block=%s requested=%d working_set=%d (not part of the golden)\n"
    (dims launch.LL.grid) (dims launch.LL.block) req r.CM.ru_working_set_bytes;
  p "the default plan is untiled: a Grid over the rows and a workgroup over the columns"
    (launch.LL.grid.(0) > 1 && wg > 1);
  p "untiled: the operands' requested bytes are at least M*N*K*elt" (req >= mnk);
  p "untiled: the operands' requested bytes are at most M*N*K*elt*(1 + 1/wg)"
    (req * wg <= mnk * (wg + 1))

(* The unfused scalar blocktile seeds: the numerics-preserving candidates the seeded default and the
   [auto] gate choose among. *)
let leaves = Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits base

let scalar_blocktiles =
  List.filter leaves ~f:(fun q ->
      q.Autotune.sk_gpu && (not q.Autotune.sk_mma) && (not q.Autotune.sk_epilogue)
      && Option.is_none q.Autotune.sk_coalesce
      && Option.is_none q.Autotune.sk_swizzle
      && q.Autotune.sk_depth = 1)

let applied q =
  match
    Result.bind
      (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:q (hermetic base))
      ~f:(fun sched -> Sched.apply_classified sched (hermetic base))
  with
  | Ok o -> Some o
  | Error _ -> None

let () =
  let exact =
    List.filter_map scalar_blocktiles ~f:(fun q ->
        Option.map (applied q) ~f:(fun o ->
            let _, req = requested o in
            let want = (mnk / q.Autotune.sk_bm) + (mnk / q.Autotune.sk_bn) in
            Stdio.eprintf "blocktile %s: requested=%d want=%d (not part of the golden)\n"
              (Autotune.sketch_params_label q) req want;
            req = want))
  in
  p_all ~min:(List.length scalar_blocktiles)
    "every scalar blocktile requests exactly M*N*K*elt*(1/bm + 1/bn) of its operands" exact ~f:Fn.id

let () =
  let r, _ = requested untiled in
  let ws = r.CM.ru_working_set_bytes in
  p "the untiled plan's working set is positive" (ws > 0);
  let at_bound o c =
    match (rank ?cache_capacity_bytes:c o, bound_of o) with
    | Some a, Some b -> Float.equal a b
    | _ -> false
  in
  p "with no capacity the score is analyze's roofline" (at_bound untiled None);
  p "at capacity (working set = capacity) the score is analyze's roofline"
    (at_bound untiled (Some ws));
  p "past capacity the untiled score exceeds analyze's roofline"
    (match (rank ~cache_capacity_bytes:(ws - 1) untiled, bound_of untiled) with
    | Some a, Some b -> Float.(a > b)
    | _ -> false);
  let capacities = [ 0; ws / 4; ws / 2; ws - 1; ws; 2 * ws; Int.max_value / 2 ] in
  let plans = untiled :: List.filter_map scalar_blocktiles ~f:applied in
  p_all "raising the capacity never raises the score, with or without a cache tier, on every plan"
    (List.concat_map plans ~f:(fun o ->
         List.map
           (List.zip_exn (List.drop_last_exn capacities) (List.tl_exn capacities))
           ~f:(fun (lo, hi) -> (o, lo, hi))))
    ~f:(fun (o, lo, hi) ->
      le (rank ~cache_capacity_bytes:hi o) (rank ~cache_capacity_bytes:lo o)
      && le
           (rank ~cache_capacity_bytes:hi ~cache_bandwidth:cache o)
           (rank ~cache_capacity_bytes:lo ~cache_bandwidth:cache o));
  p "past capacity some scalar blocktile ranks strictly below the untiled plan"
    (List.exists (List.filter_map scalar_blocktiles ~f:applied) ~f:(fun o ->
         match (rank ~cache_capacity_bytes:0 o, rank ~cache_capacity_bytes:0 untiled) with
         | Some a, Some b -> Float.(a < b)
         | _ -> false));
  p_none ~min:(List.length scalar_blocktiles)
    "with no capacity no scalar blocktile ranks strictly below the untiled plan"
    (List.filter_map scalar_blocktiles ~f:applied) ~f:(fun o ->
      match (rank o, rank untiled) with Some a, Some b -> Float.(a < b) | _ -> false)

let () =
  (* Every leaf of the family, tensorized and twin flavors included, at capacity 0 -- the charge on
     wherever it can be -- and the default plan. *)
  let plans = untiled :: List.filter_map leaves ~f:applied in
  p_all
    ~min:(1 + List.length scalar_blocktiles)
    "the bound is at most analyze's roofline is at most the score, on every leaf" plans
    ~f:(fun o ->
      le floor_bound (bound_of o)
      && le (bound_of o) (rank ~cache_capacity_bytes:0 o)
      && le (bound_of o) (rank ~cache_bandwidth:cache o)
      && le (bound_of o) (rank o))

let () =
  (* The two tiers (the wave decision of 2026-10-18): within capacity, cross-block re-reads are
     charged at the cache bandwidth -- not for free, which is what tied the untiled and the seeded
     plans at batch 8 while the seeded one measured faster on both HIP boxes. *)
  let blocktiles = List.filter_map scalar_blocktiles ~f:applied in
  let huge = Int.max_value / 2 in
  let within ?(cb = cache) o = rank ~cache_capacity_bytes:huge ~cache_bandwidth:cb o in
  p "within capacity, the cache tier charges the untiled plan above analyze's roofline"
    (match (within untiled, bound_of untiled) with Some a, Some b -> Float.(a > b) | _ -> false);
  p "within capacity, the cache tier charges less than the DRAM tier past it"
    (match (within untiled, rank ~cache_capacity_bytes:0 ~cache_bandwidth:cache untiled) with
    | Some a, Some b -> Float.(a < b)
    | _ -> false);
  p "within capacity, some scalar blocktile ranks strictly below the untiled plan"
    (List.exists blocktiles ~f:(fun o ->
         match (within o, within untiled) with Some a, Some b -> Float.(a < b) | _ -> false));
  p_all
    ~min:(1 + List.length scalar_blocktiles)
    "raising the cache bandwidth never raises the score, on every plan" (untiled :: blocktiles)
    ~f:(fun o -> le (within ~cb:(2. *. cache) o) (within o));
  p "a cache bandwidth below DRAM's is read as DRAM's"
    (match (within ~cb:1. untiled, within ~cb:peak_memory_bandwidth untiled) with
    | Some a, Some b -> Float.equal a b
    | _ -> false)

let () =
  (* Residency comes from the kernel's ONE launch block, not a nest's own workgroup: a kernel of a
     256-thread nest and a 32-thread sibling launches 256-thread blocks for both, so the sibling has
     [resident / 256] blocks resident, not [resident / 32]. Hand-annotated, nothing scheduled. *)
  let z = node ~dims:[| 256 |] "cmr_z" and w = node ~dims:[| 256 |] "cmr_w" in
  let dwb = node ~dims:[| 128; 32 |] "cmr_dwb" in
  List.iter [ z; w; dwb ] ~f:Ll_test.materialize;
  let g = Ll_test.sym () and t = Ll_test.sym () and g' = Ll_test.sym () and t' = Ll_test.sym () in
  let k = Ll_test.sym () in
  let wide =
    Ll_test.loop_n ~axis:LL.Grid g' 1
      (Ll_test.loop_n ~axis:LL.Workgroup t' 256
         (Ll_test.set z [| it t' |] (Ll_test.get w [| it t' |])))
  in
  let narrow =
    Ll_test.loop_n ~axis:LL.Grid g 128
      (Ll_test.loop_n ~axis:LL.Workgroup t 32
         (Ll_test.loop_n k nk
            (Ll_test.set dwb
               [| it g; it t |]
               (Ll_test.add (Ll_test.get dwb [| it g; it t |]) (Ll_test.get x [| it k; it t |])))))
  in
  let ws code =
    (CM.reuse_traffic ~max_resident_threads:resident ~is_global:(fun _ -> true) code)
      .CM.ru_working_set_bytes
  in
  (* Per narrow block: x's 32 columns over the k rows, and the block's 32 accumulator cells. *)
  let per_block = ((nk * 32) + 32) * elt in
  p "a 32-thread nest launched alone keeps resident / 32 of its blocks"
    (ws narrow = per_block * min 128 (resident / 32));
  p "beside a 256-thread sibling, it keeps only resident / 256 (the launch block's)"
    (ws (Ll_test.seq wide narrow) = per_block * min 128 (resident / 256))

(* {2 The score's own rates and memory spaces (gh-ocannl-1442)}

   Ceilings shaped like CUDA's advisories ([peak_flops] 1.5e13, [peak_memory_bandwidth] 8e12) beside
   realistic rates (an issue rate of 3.4e12, a DRAM rate of 5.8e11, a cache tier of 1.8e12), within
   capacity. Not a calibration: numbers in the regime the backends' ceilings and rog's measurements
   put the score in. *)
let c_flops = 1.5e13
and c_bw = 8e12
and r_issue = 3.4e12
and r_dram = 5.8e11
and r_cache = 1.8e12
and r_mma = 1.2e13
and r_gather = 3e10

let huge = Int.max_value / 2

let rated ?issue_rate ?dram_bandwidth ?(cache_bandwidth = r_cache) (o : LL.optimized) =
  let rates =
    {
      CM.no_rates with
      preset =
        {
          CM.no_rates.preset with
          capacity = Some huge;
          cache_rate = Some cache_bandwidth;
          scalar_rate = issue_rate;
          dram_rate = dram_bandwidth;
        };
    }
  in
  Cost_model_fixtures.ranking_seconds ~peak_flops:c_flops ~peak_memory_bandwidth:c_bw ~rates
    ~max_resident_threads:resident ~is_global:(CM.global_in o) o.LL.llc

let legs ?issue_rate ?dram_bandwidth ?(scratch = true) (o : LL.optimized) =
  let s = CM.analyze o.LL.llc in
  let r = CM.reuse_traffic ~max_resident_threads:resident ~is_global:(CM.global_in o) o.LL.llc in
  let r = if scratch then r else { r with CM.ru_scratch = [] } in
  let rates =
    {
      CM.no_rates with
      preset =
        {
          CM.no_rates.preset with
          capacity = Some huge;
          cache_rate = Some r_cache;
          scalar_rate = issue_rate;
          dram_rate = dram_bandwidth;
        };
    }
  in
  let { CM.compute; memory } =
    CM.ranking_legs_of ~peak_flops:c_flops ~peak_memory_bandwidth:c_bw rates
      { (CM.counts_of s) with reuse = Some r }
  in
  (compute, memory)

let c_bound (o : LL.optimized) =
  let s = CM.analyze o.LL.llc in
  CM.roofline_seconds ~peak_flops:c_flops ~peak_memory_bandwidth:c_bw ~flops:s.CM.flops
    ~bytes:(CM.total_bytes s) ()

let () =
  let blocktiles = List.filter_map scalar_blocktiles ~f:applied in
  let plans = untiled :: List.filter_map leaves ~f:applied in
  let eq a b = Option.equal Float.equal a b in
  p_all
    ~min:(1 + List.length scalar_blocktiles)
    "a rate at or above its ceiling reads as the ceiling: the score is the one without it, on \
     every leaf"
    plans
    ~f:(fun o ->
      eq (rated ~issue_rate:c_flops ~dram_bandwidth:c_bw o) (rated o)
      && eq (rated ~issue_rate:(4. *. c_flops) ~dram_bandwidth:(4. *. c_bw) o) (rated o));
  p_all
    ~min:(1 + List.length scalar_blocktiles)
    "raising the issue rate or the DRAM rate never raises the score, on every leaf" plans
    ~f:(fun o ->
      le
        (rated ~issue_rate:(2. *. r_issue) ~dram_bandwidth:r_dram o)
        (rated ~issue_rate:r_issue ~dram_bandwidth:r_dram o)
      && le
           (rated ~issue_rate:r_issue ~dram_bandwidth:(2. *. r_dram) o)
           (rated ~issue_rate:r_issue ~dram_bandwidth:r_dram o));
  p_all
    ~min:(1 + List.length scalar_blocktiles)
    "with the score's own rates, analyze's roofline under the ceilings is at most the score, on \
     every leaf"
    plans
    ~f:(fun o -> le (c_bound o) (rated ~issue_rate:r_issue ~dram_bandwidth:r_dram o));
  (* Why the two rates come together: priced at a realistic issue rate but the ceiling's DRAM, the
     untiled plan reads compute-bound, and no sketch -- the same operations plus its staging -- can
     be strictly below it; with the achieved DRAM rate too, the re-reads it pays for are back. *)
  let below ?issue_rate ?dram_bandwidth o =
    match (rated ?issue_rate ?dram_bandwidth o, rated ?issue_rate ?dram_bandwidth untiled) with
    | Some a, Some b -> Float.(a < b)
    | _ -> false
  in
  p_exists "under the ceilings, some scalar blocktile ranks strictly below the untiled plan"
    blocktiles ~f:(fun o -> below o);
  p_none ~min:1
    "an issue rate with the ceiling's DRAM leaves no scalar blocktile strictly below the untiled \
     plan"
    blocktiles ~f:(below ~issue_rate:r_issue);
  p_exists "with both rates, some scalar blocktile ranks strictly below the untiled plan" blocktiles
    ~f:(below ~issue_rate:r_issue ~dram_bandwidth:r_dram);
  (* Memory spaces: what the reuse model keeps off the DRAM leg is exactly the chip-resident nodes,
     and every global node's distinct bytes, writes included, stay on it. *)
  let globals_bytes (o : LL.optimized) =
    List.sum
      (module Int)
      (CM.analyze o.LL.llc).CM.per_node
      ~f:(fun (tn, fp) ->
        if CM.global_in o tn then fp.CM.fp_read_bytes + fp.CM.fp_write_bytes else 0)
  in
  p_all
    ~min:(1 + List.length scalar_blocktiles)
    "every leaf's memory leg is at least its global nodes' distinct bytes, writes included, at the \
     DRAM rate"
    plans
    ~f:(fun o ->
      match snd (legs ~dram_bandwidth:r_dram o) with
      | Some m -> Float.(m >= Float.of_int (globals_bytes o) /. r_dram)
      | None -> false);
  let scratch_of o =
    (CM.reuse_traffic ~max_resident_threads:resident ~is_global:(CM.global_in o) o.LL.llc)
      .CM.ru_scratch
  in
  p_all ~min:1 "the reuse extraction lists exactly the nodes no global placement holds" plans
    ~f:(fun o ->
      let off =
        List.filter_map (CM.analyze o.LL.llc).CM.per_node ~f:(fun (tn, _) ->
            if CM.global_in o tn then None else Some tn)
      in
      List.equal Tn.equal
        (List.sort ~compare:Tn.compare off)
        (List.sort ~compare:Tn.compare (scratch_of o)));
  let staged = List.filter blocktiles ~f:(fun o -> not (List.is_empty (scratch_of o))) in
  p_all ~min:1
    "a staged blocktile's tiles are off the DRAM leg: its memory leg is below the same extraction \
     charging them"
    staged ~f:(fun o ->
      match
        (snd (legs ~dram_bandwidth:r_dram o), snd (legs ~dram_bandwidth:r_dram ~scratch:false o))
      with
      | Some a, Some b -> Float.(a < b)
      | _ -> false);
  (* The compute leg on a hand-made summary: the tile-MMA work the backend accepts (the caller's
     count) stays at the ceiling; everything else -- declined or unclassified tile-MMA work included
     -- moves with the issue rate. *)
  let summary ~flops =
    {
      CM.per_node = [];
      read_bytes = 0;
      write_bytes = 0;
      flops;
      flops_approx = false;
      opaque = false;
    }
  in
  let compute ?issue_rate ?(mma_flops = 0) s =
    let rates =
      { CM.no_rates with preset = { CM.no_rates.preset with scalar_rate = issue_rate } }
    in
    (CM.ranking_legs_of ~peak_flops:c_flops rates { (CM.counts_of s) with mma_flops }).compute
  in
  p "an all-accepted-tile-MMA kernel's compute leg does not depend on the issue rate"
    (eq
       (compute ~issue_rate:r_issue ~mma_flops:1_000_000 (summary ~flops:1_000_000))
       (compute (summary ~flops:1_000_000)));
  p "with no accepted tile-MMA work, the compute leg is all operations at the issue rate"
    (eq (compute ~issue_rate:r_issue (summary ~flops:1_000_000)) (Some (1e6 /. r_issue)));
  p "an accepted count above the operations reads as the operations"
    (eq
       (compute ~issue_rate:r_issue ~mma_flops:5_000_000 (summary ~flops:1_000_000))
       (compute ~issue_rate:r_issue ~mma_flops:1_000_000 (summary ~flops:1_000_000)));
  (* gh-ocannl-1495: the accepted work at the tile-MMA rate, and the device gathers at theirs. The
     expected values are the same float expressions in the same order, so equality is exact. *)
  let legs_of ?issue_rate ?mma_rate ?(mma_flops = 0) ?(device_gathers = 0) ?device_gather_rate s =
    let rates =
      {
        CM.no_rates with
        preset =
          {
            CM.no_rates.preset with
            scalar_rate = issue_rate;
            matrix_rate = mma_rate;
            gather_rate = device_gather_rate;
          };
      }
    in
    let { CM.compute; memory } =
      CM.ranking_legs_of ~peak_flops:c_flops ~peak_memory_bandwidth:c_bw rates
        { (CM.counts_of s) with mma_flops; device_gathers }
    in
    (compute, memory)
  in
  let compute ?issue_rate ?mma_rate ?mma_flops ?device_gathers ?device_gather_rate s =
    fst (legs_of ?issue_rate ?mma_rate ?mma_flops ?device_gathers ?device_gather_rate s)
  in
  let s1m = summary ~flops:1_000_000 in
  p "a tile-MMA rate prices exactly the accepted work: the rest at the issue rate, it at its own"
    (eq
       (compute ~issue_rate:r_issue ~mma_rate:r_mma ~mma_flops:400_000 s1m)
       (Some ((600_000. /. r_issue) +. (400_000. /. r_mma))));
  p "a tile-MMA rate alone, at the issue ceiling, still prices the accepted work at its own rate"
    (eq
       (compute ~mma_rate:r_mma ~mma_flops:400_000 s1m)
       (Some ((600_000. /. c_flops) +. (400_000. /. r_mma))));
  p "a tile-MMA rate above the ceiling reads as the ceiling"
    (eq
       (compute ~issue_rate:r_issue ~mma_rate:(c_flops *. 10.) ~mma_flops:400_000 s1m)
       (compute ~issue_rate:r_issue ~mma_flops:400_000 s1m));
  p "device gathers without a gather rate leave the compute leg as it was"
    (eq
       (compute ~issue_rate:r_issue ~mma_rate:r_mma ~mma_flops:400_000 ~device_gathers:1_000 s1m)
       (compute ~issue_rate:r_issue ~mma_rate:r_mma ~mma_flops:400_000 s1m));
  p "device gathers add exactly their count over the gather rate"
    (eq
       (compute ~issue_rate:r_issue ~mma_rate:r_mma ~mma_flops:400_000 ~device_gathers:1_000
          ~device_gather_rate:r_gather s1m)
       (Some ((600_000. /. r_issue) +. (400_000. /. r_mma) +. (1_000. /. r_gather))));
  p "at the ceilings, device gathers add their count over the gather rate to the bound's quotient"
    (eq
       (compute ~mma_flops:400_000 ~device_gathers:1_000 ~device_gather_rate:r_gather s1m)
       (Some ((1_000_000. /. c_flops) +. (1_000. /. r_gather))));
  p "a gather rate without gathers adds nothing"
    (eq
       (compute ~issue_rate:r_issue ~mma_flops:400_000 ~device_gather_rate:r_gather s1m)
       (compute ~issue_rate:r_issue ~mma_flops:400_000 s1m));
  let with_bytes = { s1m with CM.read_bytes = 1_000_000 } in
  p "the tile-MMA rate and the gathers leave the memory leg unchanged"
    (eq
       (snd
          (legs_of ~issue_rate:r_issue ~mma_rate:r_mma ~mma_flops:400_000 ~device_gathers:1_000
             ~device_gather_rate:r_gather with_bytes))
       (snd (legs_of with_bytes)));
  p "with every rate set, the compute leg is at least the bound's"
    (Option.exists
       (compute ~issue_rate:r_issue ~mma_rate:r_mma ~mma_flops:400_000 ~device_gathers:1_000
          ~device_gather_rate:r_gather s1m) ~f:(fun c -> Float.(c >= 1_000_000. /. c_flops)))

(* The staffed start re-decides each segment of the search's own segmentation under the gate, so its
   tag -- which joins the search trajectory's identity -- names every reading those decisions rest
   on: two gates differing only in the issue rate, or only in the DRAM rate, tag apart. *)
let () =
  let rated_limits = { limits with peak_flops = Some c_flops; peak_memory_bandwidth = Some c_bw } in
  let tag ?scalar_rate ?dram_rate ?matrix_rate ?gather_rate ?sector_rate ?copy_rate () =
    Autotune.seeded_plan
      ~seed_gate:
        (Autotune.Ranked
           {
             CM.no_rates.preset with
             capacity = Some 0;
             scalar_rate;
             dram_rate;
             matrix_rate;
             gather_rate;
             sector_rate;
             copy_rate;
           })
      ~facts:Ir.Backend_intf.cuda_facts ~limits:rated_limits ~accum_prec:Fn.id ~static_indices:[]
      (hermetic base)
    |> Option.bind ~f:(fun plan -> plan.Autotune.sp_start)
    |> Option.map ~f:(fun start -> start.Autotune.gate_tag)
  in
  let apart a b = match (a, b) with Some a, Some b -> not (String.equal a b) | _ -> false in
  p "the staffed start's gate tag tells two issue rates apart"
    (* At the achieved DRAM rate: an issue rate under the ceiling's DRAM seeds nothing here (above),
       and a plan that seeds nothing has no start to tag. *)
    (apart (tag ~dram_rate:r_dram ()) (tag ~scalar_rate:r_issue ~dram_rate:r_dram ()));
  p "the staffed start's gate tag tells two DRAM rates apart"
    (apart (tag ()) (tag ~dram_rate:r_dram ()));
  (* gh-ocannl-1495: and the tile-MMA and device-gather rates, each only where set. *)
  p "the staffed start's gate tag tells two tile-MMA rates apart"
    (apart (tag ~dram_rate:r_dram ()) (tag ~dram_rate:r_dram ~matrix_rate:r_mma ()));
  p "the staffed start's gate tag tells two device-gather rates apart"
    (apart (tag ~dram_rate:r_dram ()) (tag ~dram_rate:r_dram ~gather_rate:r_gather ()));
  (* gh-ocannl-1600: and the memory-transaction rate, only where set. *)
  p "the staffed start's gate tag tells two memory-transaction rates apart"
    (apart (tag ~dram_rate:r_dram ()) (tag ~dram_rate:r_dram ~sector_rate:2e11 ()));
  p "the staffed start's gate tag tells two operand delivery rates apart"
    (apart (tag ~dram_rate:r_dram ~copy_rate:1e12 ()) (tag ~dram_rate:r_dram ~copy_rate:2e12 ()))

(* gh-ocannl-1633: the serial re-reads of a one-block nest. The unscheduled wgrad is one block (no
   [Grid] loop), so the per-block charge alone requested its distinct cells whatever the capacity.
   Footprints, loops (o, i, k): the nest reads dy (256 KiB), x (512 KiB) and dw (128 KiB, the
   accumulator) -- 896 KiB; one o-iteration reads a column of dy, all of x and a row of dw (515
   KiB); one i-iteration a column of each operand and one dw cell (4100 bytes); one k-iteration 12
   bytes. Past a loop's iteration footprint, a read invariant along it is re-read once per
   iteration: x along o, dy along i, dw along k. *)
let () =
  let serial = hermetic base in
  let interchanged =
    let o = Ll_test.sym () and i = Ll_test.sym () and k = Ll_test.sym () in
    Ll_test.optimize ~name:"cmr_wgrad_io"
      (Ll_test.loop_n i nn
         (Ll_test.loop_n o nm
            (Ll_test.loop_n k nk
               (Ll_test.set dw
                  [| it o; it i |]
                  (LL.Ternop
                     ( Ir.Ops.FMA,
                       (Ll_test.get dy [| it k; it o |], Ll_test.single),
                       (Ll_test.get x [| it k; it i |], Ll_test.single),
                       (Ll_test.get dw [| it o; it i |], Ll_test.single) ))))))
  in
  let req ?cache_capacity_bytes (o : LL.optimized) =
    let r =
      CM.reuse_traffic ?cache_capacity_bytes ~max_resident_threads:resident
        ~is_global:(CM.global_in o) o.LL.llc
    in
    let of_ tn = List.Assoc.find r.CM.ru_requested tn ~equal:Tn.equal |> Option.value ~default:0 in
    (r.CM.ru_working_set_bytes, of_ dy, of_ x, of_ dw)
  in
  let bytes tn = Tn.num_elems tn * elt in
  let distinct = (bytes dy + bytes x + bytes dw, bytes dy, bytes x, bytes dw) in
  let nest = bytes dy + bytes x + bytes dw in
  let show (ws, a, b, c) = Printf.sprintf "ws=%d dy=%d x=%d dw=%d" ws a b c in
  List.iter [ None; Some nest; Some 600_000; Some 65_536; Some 1_024; Some 8 ] ~f:(fun c ->
      Stdio.eprintf "serial wgrad, capacity %s: %s (not part of the golden)\n"
        (Option.value_map c ~default:"none" ~f:Int.to_string)
        (show (req ?cache_capacity_bytes:c serial)));
  let eq4 (a, b, c, d) (a', b', c', d') = a = a' && b = b' && c = c' && d = d' in
  p "serial: with no capacity a one-block nest requests its distinct bytes"
    (eq4 (req serial) distinct);
  p "serial: at capacity (the nest's bytes) it requests its distinct bytes"
    (eq4 (req ~cache_capacity_bytes:nest serial) distinct);
  p "serial: past capacity, where every loop's iteration fits, it requests its distinct bytes"
    (eq4 (req ~cache_capacity_bytes:600_000 serial) distinct);
  p "serial: past an o-iteration, x is re-read once per o; dy and dw are kept"
    (eq4 (req ~cache_capacity_bytes:65_536 serial) (nest, bytes dy, bytes x * nm, bytes dw));
  p "serial: past an i-iteration, dy is re-read once per i as well"
    (eq4 (req ~cache_capacity_bytes:1_024 serial) (nest, bytes dy * nn, bytes x * nm, bytes dw));
  p "serial: past a k-iteration, the accumulator is re-read once per k as well"
    (eq4 (req ~cache_capacity_bytes:8 serial) (nest, bytes dy * nn, bytes x * nm, bytes dw * nk));
  p "serial: the loop interchange (i, o, k) moves the re-read from x to dy"
    (eq4 (req ~cache_capacity_bytes:65_536 interchanged) (nest, bytes dy * nn, bytes x, bytes dw));
  (* A read every loop indexes streams: nothing is re-read however small the cache. *)
  let src = node ~dims:[| nm; nn |] "cmr_src" and dst = node ~dims:[| nm; nn |] "cmr_dst" in
  List.iter [ src; dst ] ~f:Ll_test.materialize;
  let streaming =
    let o = Ll_test.sym () and i = Ll_test.sym () in
    Ll_test.optimize ~name:"cmr_stream"
      (Ll_test.loop_n o nm
         (Ll_test.loop_n i nn (Ll_test.set dst [| it o; it i |] (Ll_test.get src [| it o; it i |]))))
  in
  p "serial: a read every loop indexes is never re-read"
    (let r =
       CM.reuse_traffic ~cache_capacity_bytes:0 ~is_global:(CM.global_in streaming) streaming.LL.llc
     in
     Option.equal Int.equal
       (List.Assoc.find r.CM.ru_requested src ~equal:Tn.equal)
       (Some (bytes src)));
  (* The score: at a unit bandwidth and a negligible compute leg, the memory leg is the requested
     bytes -- analyze's total plus x's re-reads -- exactly. *)
  let unit_rank ?cache_capacity_bytes (o : LL.optimized) =
    let rates =
      { CM.no_rates with preset = { CM.no_rates.preset with capacity = cache_capacity_bytes } }
    in
    Cost_model_fixtures.ranking_seconds ~peak_flops:1e30 ~peak_memory_bandwidth:1. ~rates
      ~max_resident_threads:resident ~is_global:(CM.global_in o) o.LL.llc
  in
  let total = CM.total_bytes (CM.analyze serial.LL.llc) in
  p "serial: past an o-iteration the score charges x's re-reads"
    (Option.equal Float.equal
       (unit_rank ~cache_capacity_bytes:65_536 serial)
       (Some (Float.of_int (total + (bytes x * (nm - 1))))));
  p "serial: the score with no capacity is analyze's distinct bytes"
    (Option.equal Float.equal (unit_rank serial) (Some (Float.of_int total)));
  let capacities = [ 0; 8; 1_024; 65_536; 600_000; nest; 2 * nest ] in
  p_all "serial: raising the capacity never raises the score"
    (List.concat_map [ serial; interchanged ] ~f:(fun o ->
         List.map
           (List.zip_exn (List.drop_last_exn capacities) (List.tl_exn capacities))
           ~f:(fun (lo, hi) -> (o, lo, hi))))
    ~f:(fun (o, lo, hi) ->
      le (rank ~cache_capacity_bytes:hi o) (rank ~cache_capacity_bytes:lo o)
      && le
           (rank ~cache_capacity_bytes:hi ~cache_bandwidth:cache o)
           (rank ~cache_capacity_bytes:lo ~cache_bandwidth:cache o));
  p_all "serial: completion_floor <= analyze <= the score, at every capacity" capacities
    ~f:(fun c ->
      le floor_bound (bound_of serial) && le (bound_of serial) (rank ~cache_capacity_bytes:c serial));
  (* The descent is the one-block nest's: the Grid plans' charge does not move with it. *)
  let plans = untiled :: List.filter_map scalar_blocktiles ~f:applied in
  p_all ~min:2 "a Grid plan's requested bytes do not depend on the serial re-read charge" plans
    ~f:(fun o ->
      let charge ?cache_capacity_bytes () =
        (CM.reuse_traffic ?cache_capacity_bytes ~max_resident_threads:resident
           ~is_global:(CM.global_in o) o.LL.llc)
          .CM.ru_requested
      in
      List.equal
        (fun (a, b) (a', b') -> Tn.equal a a' && b = b')
        (charge ())
        (charge ~cache_capacity_bytes:0 ()))

(* --- cc's published capacity (gh-ocannl-1687) ---

   cc used to publish no capacity, so its score had no DRAM tier: a cc kernel's re-reads went
   uncharged however far its working set spilled. Its limits now carry a fitted advisory
   ([Schedulers.cpu_mma_limits]), read here off a cc context as the untimed choosers read it
   ([Autotune.ranking_capacity]). The same weight gradient at [k = n = 1024] under cc's own default
   plan (a [Grid] over the rows, every row re-reading all of [x]), sized from the published
   capacity: rows enough to spill it, and half as many as fit it. The score at the published
   capacity is above the no-capacity score past it and equal within it, and never below the
   bound. *)
let () =
  let cc_limits = Context.hardware_limits (Context.cpu ()) in
  let published = cc_limits.Ir.Backend_intf.cache_capacity_bytes in
  let resolved, residency = Autotune.ranking_capacity ~limits:cc_limits in
  Stdio.eprintf "cc: published capacity %s bytes (not part of the golden)\n"
    (Option.value_map published ~default:"none" ~f:Int.to_string);
  p "cc publishes a cache capacity, and the ranking score resolves it"
    (Option.is_some published && Option.equal Int.equal resolved published);
  let ck = 1024 and cn = 1024 in
  let cc_wgrad rows =
    let cdy = node ~dims:[| ck; rows |] (Printf.sprintf "cmr_cc%d_dy" rows) in
    let cx = node ~dims:[| ck; cn |] (Printf.sprintf "cmr_cc%d_x" rows) in
    let cdw = node ~dims:[| rows; cn |] (Printf.sprintf "cmr_cc%d_dw" rows) in
    List.iter [ cdy; cx; cdw ] ~f:Ll_test.materialize;
    let o = Ll_test.sym () and i = Ll_test.sym () and k = Ll_test.sym () in
    let raw =
      Ll_test.optimize ~name:(Printf.sprintf "cmr_cc%d" rows)
        (Ll_test.loop_n o rows
           (Ll_test.loop_n i cn
              (Ll_test.loop_n k ck
                 (Ll_test.set cdw
                    [| it o; it i |]
                    (LL.Ternop
                       ( Ir.Ops.FMA,
                         (Ll_test.get cdy [| it k; it o |], Ll_test.single),
                         (Ll_test.get cx [| it k; it i |], Ll_test.single),
                         (Ll_test.get cdw [| it o; it i |], Ll_test.single) ))))))
    in
    Sched.apply (Sched.default_cpu ~min_work:0 (hermetic raw)) raw
  in
  (* One row's block reads a column of [dy] and all of [x]. *)
  let per_block = (ck + (ck * cn)) * elt in
  match resolved with
  | None -> p "cc: the published capacity sizes the spilling and fitting legs" false
  | Some capacity ->
      let spilling = cc_wgrad ((capacity / per_block) + 2)
      and fitting = cc_wgrad (max 1 (capacity / per_block / 2)) in
      let cc_rank ?cache_capacity_bytes (o : LL.optimized) =
        let rates =
          { CM.no_rates with preset = { CM.no_rates.preset with capacity = cache_capacity_bytes } }
        in
        Cost_model_fixtures.ranking_seconds ~peak_flops ~peak_memory_bandwidth ~rates
          ?max_resident_threads:residency ~is_global:(CM.global_in o) o.LL.llc
      in
      let working_set (o : LL.optimized) =
        (CM.reuse_traffic ~cache_capacity_bytes:capacity ?max_resident_threads:residency
           ~is_global:(CM.global_in o) o.LL.llc)
          .CM.ru_working_set_bytes
      in
      Stdio.eprintf
        "cc: spilling working set %d, fitting %d, rank %s / %s ms past it, %s / %s ms within (not \
         part of the golden)\n"
        (working_set spilling) (working_set fitting)
        (Option.value_map ~default:"n/a" ~f:Float.to_string
           (Option.map (cc_rank ~cache_capacity_bytes:capacity spilling) ~f:(fun s -> s *. 1e3)))
        (Option.value_map ~default:"n/a" ~f:Float.to_string
           (Option.map (cc_rank spilling) ~f:(fun s -> s *. 1e3)))
        (Option.value_map ~default:"n/a" ~f:Float.to_string
           (Option.map (cc_rank ~cache_capacity_bytes:capacity fitting) ~f:(fun s -> s *. 1e3)))
        (Option.value_map ~default:"n/a" ~f:Float.to_string
           (Option.map (cc_rank fitting) ~f:(fun s -> s *. 1e3)));
      p "cc: the default plan's working set spills the published capacity, its half fits it"
        (working_set spilling > capacity && working_set fitting <= capacity);
      p "cc: past the published capacity the score is above the no-capacity score"
        (match (cc_rank ~cache_capacity_bytes:capacity spilling, cc_rank spilling) with
        | Some a, Some b -> Float.(a > b)
        | _ -> false);
      p "cc: within the published capacity the score is the no-capacity score"
        (Option.equal Float.equal
           (cc_rank ~cache_capacity_bytes:capacity fitting)
           (cc_rank fitting));
      p_all "cc: the score at the published capacity is at least the bound" [ spilling; fitting ]
        ~f:(fun o -> le (bound_of o) (cc_rank ~cache_capacity_bytes:capacity o))
