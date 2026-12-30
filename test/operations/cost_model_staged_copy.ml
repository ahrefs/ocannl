(* gh-ocannl-1821: the ranking score's staged-copy term and the launch tail it switches on.

   At the gh-ocannl-1479 cells the compute leg is flat across a site's staged blocktile leaves,
   while the leaves measure 1.3-2x apart by block tile (64-, 32-, 16-wide) and barely by k-block
   depth. What orders them is the volume the operand staging copies move into workgroup memory over
   every block and k-step -- [M * N * K * (BM + BN) / (BM * BN)] cells -- priced over a fitted rate
   and added to the compute leg; with it, the launch fill quantizes by the launch tail (the busiest
   multiprocessor's [ceil (B / P)] blocks), fitted jointly.

   First on hand-built kernels, at power-of-two rates and a stand-in fill model so every value
   compared is exact: - the census counts a copy's executions (serial and grid multiplied) times its
   element width in its own parallel context, a fringe-guarded copy too, an [i < c] partition guard
   counting the iterations it admits, and nothing for a zero fill, a reduction into a shared
   scratch, a staged-to-staged move, a copy into an unstaged node, or a wide sibling nest; nothing
   at all in a kernel with a [Tile_mma] statement; - the term adds exactly the filled bytes over the
   rate to the compute leg, and a rate of [None] or [0], or no copy, leaves both legs bitwise as
   without the term; - the tail equals the continuous fill at [B <= P] and at a saturated multiple
   of [P], and is below it between multiples (48 blocks over 32 multiprocessors: 3/4 exactly; 64
   over 46: 32/46); it reaches the tile-MMA leg through the same fill.

   Then at the attention out projection of gpt2_mini (b8), lowered here and scheduled by every
   scalar blocktile leaf of the GPU matmul family (hermetic, nothing compiles, so the claims run on
   every backend): the census of each leaf equals the block-tile arithmetic above -- what the
   offline fit (benchmarks/gh1821_geometry_fit.py) assumes of the code. *)

(* cc-fp-contract: not-executed -- the claims compare cost-model scores computed in OCaml *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module CM = Ir.Cost_model
module CMF = Cost_model_fixtures
module BI = Ir.Backend_intf

(* A rate an override probe printed with [%e], compared as a number: the C runtime picks the
   exponent's width (msvcrt prints [7.000000e+011]). *)
let probed_rate_is expected printed =
  match Float.of_string_opt printed with Some v -> Float.equal v expected | None -> false

let () =
  if Array.length Stdlib.Sys.argv >= 2 && String.equal Stdlib.Sys.argv.(1) "idle-override" then (
    let advised =
      {
        BI.no_hardware_limits with
        untimed = BI.seal_untimed { BI.no_untimed_limits with staged_idle_rate = Some 3.0e11 };
      }
    in
    Stdio.printf "%s\n%!"
      (Option.value_map
         (Autotune.ranking_staged_idle_rate ~limits:advised)
         ~default:"none" ~f:(Printf.sprintf "%.6e"));
    Stdlib.exit 0);
  if Array.length Stdlib.Sys.argv >= 2 && String.equal Stdlib.Sys.argv.(1) "barrier-override" then (
    let advised =
      {
        BI.no_hardware_limits with
        untimed = BI.seal_untimed { BI.no_untimed_limits with barrier_rate = Some 1.5e11 };
      }
    in
    Stdio.printf "%s\n%!"
      (Option.value_map
         (Autotune.ranking_barrier_rate ~limits:advised)
         ~default:"none" ~f:(Printf.sprintf "%.6e"));
    Stdlib.exit 0);
  if Array.length Stdlib.Sys.argv >= 2 && String.equal Stdlib.Sys.argv.(1) "noocc-residency" then (
    let mk = Ll_test.node_factory ~first_id:972_500_000 ~dims:[||] () in
    let ta = mk ~dims:[| 8832 |] "noocc_ta"
    and tb = mk ~dims:[| 6208 |] "noocc_tb"
    and tc = mk ~dims:[| 4480 |] "noocc_tc" in
    let b = Ll_test.sym () and w = Ll_test.sym () and s = Ll_test.sym () in
    let make_opt name nb shared_tn =
      let d = mk ~dims:[| nb; 64 |] (name ^ "_d") and a = mk ~dims:[| nb; 16; 64 |] (name ^ "_a") in
      let code =
        Ll_test.loop_n ~axis:LL.Grid b nb
          (Ll_test.loop_n ~axis:LL.Workgroup w 64
             (Ll_test.loop_n s 16
                (Ll_test.seq
                   (Ll_test.set shared_tn
                      [| Ll_test.iter w |]
                      (Ll_test.get a [| Ll_test.iter b; Ll_test.iter s; Ll_test.iter w |]))
                   (Ll_test.set d
                      [| Ll_test.iter b; Ll_test.iter w |]
                      (Ll_test.add
                         (Ll_test.get d [| Ll_test.iter b; Ll_test.iter w |])
                         (Ll_test.get shared_tn [| Ll_test.iter w |]))))))
      in
      {
        (Ll_test.optimize ~materialized:[ d; a ] ~name code) with
        LL.workgroup_shared = Set.singleton (module Ir.Tnode) shared_tn;
      }
    in
    (* Steady-state grid: 960 blocks over 32 SMs = 30 blocks/SM (exact multiple of 2 and 3). *)
    let opt = make_opt "noocc_residency" 960 ta in
    (* 24,832 B/block with 102,400 B/SM and 1,024 B per-block reserve: 102400 / (24832 + 1024) = 3
       blocks -> 192/256 = 0.75 occ -> 4/3 compute ratio. Charging reserve only once per SM would
       yield (102400 - 1024) / 24832 = 4 -> 1.0. *)
    let opt_boundary = make_opt "noocc_reserve_boundary" 960 tb in
    (* Wave-tail quantization: 192 blocks over 32 SMs = 6 blocks/SM, 17,920 B + 1,024 B reserve ->
       cap_blocks = 5 -> 2 waves -> avg 3 blocks/SM = 192/256 = 0.75 occ -> 4/3 compute ratio. *)
    let opt_wave = make_opt "noocc_wave_tail" 192 tc in
    let limits_with_residency =
      {
        BI.no_hardware_limits with
        peak_flops = Some 1e12;
        simdgroup_width = Some 32;
        workgroup_residency =
          [
            {
              BI.mp_count = 32;
              mp_max_threads = 1536;
              mp_max_blocks = Some 24;
              mp_warp_size = Some 32;
              mp_workgroup_memory_bytes = 102400;
              mp_workgroup_memory_reserve_bytes = 1024;
              mp_integrated = false;
            };
          ];
        untimed =
          BI.seal_untimed
            {
              BI.no_untimed_limits with
              issue_rate = Some 1e12;
              multiprocessors = Some 32;
              fill_threads = Some 256;
              workgroup_bytes_per_multiprocessor = None;
            };
      }
    in
    let limits_no_residency = { limits_with_residency with workgroup_residency = [] } in
    let comp o limits =
      match Autotune.ranking_legs_ms ~capabilities:BI.no_codegen_capabilities ~limits [ o ] with
      | Some (Some c, _) -> c
      | _ -> Float.nan
    in
    let r_big = comp opt limits_with_residency /. comp opt limits_no_residency in
    let r_bnd = comp opt_boundary limits_with_residency /. comp opt_boundary limits_no_residency in
    let r_wav = comp opt_wave limits_with_residency /. comp opt_wave limits_no_residency in
    Stdio.printf "%.6f %.6f %.6f\n%!" r_big r_bnd r_wav;
    Stdlib.exit 0);
  if
    Array.length Stdlib.Sys.argv >= 2
    && List.mem
         [ "noocc-gate-tag"; "explicit-policy-gate-tag" ]
         Stdlib.Sys.argv.(1) ~equal:String.equal
  then (
    let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
    let w = NTDSL.init ~l:"gt_w" ~prec:Ir.Ops.single ~o:[ 64 ] ~i:[ 64 ] ~f:cell () in
    let x = NTDSL.init ~l:"gt_x" ~prec:Ir.Ops.single ~o:[ 64 ] ~i:[ 64 ] ~f:cell () in
    let%op d = w * x in
    let base =
      Context.lowered_for_decisions ~name:"gt_mm" (Context.cpu ()) (Train.forward d)
        Ir.Indexing.Empty
    in
    let cuda_like =
      {
        BI.no_hardware_limits with
        max_threads_per_workgroup = Some 1024;
        max_workgroup_memory_bytes = Some 49152;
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
              staged_copy_rate = Some 1.6e12;
              barrier_rate = Some 2.5e11;
              workgroup_bytes_per_multiprocessor = None;
            };
      }
    in
    let tag ?(seed_gate = Autotune.Min_reduction 32) () =
      match
        Autotune.seeded_plan ~seed_gate ~facts:BI.cuda_facts ~limits:cuda_like ~accum_prec:Fn.id
          ~static_indices:[] base
      with
      | Some { Autotune.sp_start = Some { gate_tag; _ }; _ } -> gate_tag
      | _ -> "none"
    in
    (if String.equal Stdlib.Sys.argv.(1) "noocc-gate-tag" then Stdio.printf "%s\n%!" (tag ())
     else
       (* gh-ocannl-2724: a caller's explicit occupancy policy, on a gate otherwise priced like
          [cuda_like]'s readings. *)
       let explicit wg_capacity =
         tag
           ~seed_gate:
             (Autotune.Ranked
                {
                  Ir.Cost_model.no_rates.preset with
                  capacity = Some 0;
                  scalar_rate = (Limits_fixtures.untimed cuda_like).issue_rate;
                  dram_rate = (Limits_fixtures.untimed cuda_like).dram_bandwidth;
                  fill = Autotune.ranking_fill_model ~limits:cuda_like;
                  wg_capacity;
                })
           ()
       in
       List.iter [ Ir.Cost_model.Auto; Capacity 65536; Disabled ] ~f:(fun wg ->
           Stdio.printf "%s\n%!" (explicit wg)));
    Stdlib.exit 0)

let fresh_tn =
  let make = Ll_test.node_factory ~first_id:972_000_000 ~dims:[||] () in
  fun label dims -> make ~dims label

let it = Ll_test.iter
let fm = { CM.fm_multiprocessors = 4; fm_fill_threads = 64; fm_chains = 1 }

(* A staged k-step nest: [nb] blocks of [nw] threads, [ns] serial k-steps; each step copies one cell
   per thread from the global [a] into the staged [ta], and the block's threads then accumulate it
   into [d]. *)
let staged_kernel ~tag ~nb ~nw ~ns =
  let d = fresh_tn (tag ^ "_d") [| nb; nw |]
  and a = fresh_tn (tag ^ "_a") [| nb; ns; nw |]
  and ta = fresh_tn (tag ^ "_ta") [| nw |] in
  let b = Ll_test.sym () and w = Ll_test.sym () and s = Ll_test.sym () in
  let step =
    Ll_test.seq
      (Ll_test.set ta [| it w |] (Ll_test.get a [| it b; it s; it w |]))
      (Ll_test.set d
         [| it b; it w |]
         (Ll_test.add (Ll_test.get d [| it b; it w |]) (Ll_test.get ta [| it w |])))
  in
  let code =
    Ll_test.loop_n ~axis:LL.Grid b nb
      (Ll_test.loop_n ~axis:LL.Workgroup w nw (Ll_test.loop_n s ns step))
  in
  (code, ta)

let peak = 1024.
let issue = 256.

let legs ?(staged_copies = []) ?(idle_copies = []) ?(direct_loads = []) ?staged_copy_rate
    ?staged_idle_rate ?(fill = fm) code =
  let rates =
    {
      CM.no_rates with
      preset =
        {
          CM.no_rates.preset with
          scalar_rate = Some issue;
          fill = Some fill;
          copy_rate = staged_copy_rate;
        };
      idle_rate = staged_idle_rate;
    }
  in
  let counts =
    {
      (CM.counts_of (CM.analyze code)) with
      contexts = CM.launch_contexts code;
      staged_copies;
      idle_copies;
      direct_loads;
    }
  in
  let { CM.compute; memory } =
    CM.ranking_legs_of ~peak_flops:peak ~peak_memory_bandwidth:peak rates counts
  in
  (compute, memory)

let legs_equal (c1, m1) (c2, m2) = Option.equal Float.equal c1 c2 && Option.equal Float.equal m1 m2
let ctx_list copies = List.map copies ~f:(fun c -> (c.CM.cx_blocks, c.CM.cx_threads, c.CM.cx_count))

let () =
  let code, ta = staged_kernel ~tag:"scc_k" ~nb:2 ~nw:4 ~ns:3 in
  let is_staged tn = Ir.Tnode.equal tn ta in
  let copies = CMF.staged_copies ~is_staged code in
  (* 2 blocks x 4 threads x 3 steps, 4-byte cells. *)
  p "the census counts the copy's executions times its width, in its own context"
    (List.equal Poly.equal (ctx_list copies) [ (2, 4, 96.) ]);
  p_empty "nothing is staged where no node is" ~over:copies
    (CMF.staged_copies ~is_staged:(fun _ -> false) code);
  (* The context fills 2 * 4 / (4 * 64) = 1/32 of the device: 96 * 32 / 8 = 384 s. *)
  let base = legs code in
  let priced = legs ~staged_copies:copies ~staged_copy_rate:8. code in
  p "the term adds the filled bytes over the rate to the compute leg, exactly"
    (match (base, priced) with
    | (Some c0, m0), (Some c1, m1) -> Float.equal c1 (c0 +. 384.) && Option.equal Float.equal m0 m1
    | _ -> false);
  p "a rate of None leaves both legs bitwise as without the term"
    (legs_equal (legs ~staged_copies:copies code) base);
  p "a rate of 0 leaves both legs bitwise as without the term"
    (legs_equal (legs ~staged_copies:copies ~staged_copy_rate:0. code) base);
  p "no copy leaves both legs bitwise as without the term"
    (legs_equal (legs ~staged_copies:[] ~staged_copy_rate:8. code) base);
  p "the term never lowers the compute leg below the bound's"
    (match fst priced with
    | Some c -> Float.(c >= of_int (CM.analyze code).CM.flops /. peak)
    | None -> false)

let () =
  (* Two copy contexts in one kernel: the listing's per-kernel stg= (the filled bytes) moves its
     compute leg by stg * (1/R - 1/L) between rates, exactly -- what gh1600_txn_fit.py --staged-rate
     re-scores. *)
  let k1, ta1 = staged_kernel ~tag:"scc_r1" ~nb:2 ~nw:4 ~ns:3 in
  let k2, ta2 = staged_kernel ~tag:"scc_r2" ~nb:8 ~nw:16 ~ns:2 in
  let code = Ll_test.seq k1 k2 in
  let is_staged tn = Ir.Tnode.equal tn ta1 || Ir.Tnode.equal tn ta2 in
  let copies = CMF.staged_copies ~is_staged code in
  p "two nests, two copy contexts" (List.length copies = 2);
  let stg = CM.filled ~fill_model:fm copies in
  match
    ( fst (legs ~staged_copies:copies ~staged_copy_rate:8. code),
      fst (legs ~staged_copies:copies ~staged_copy_rate:32. code) )
  with
  | Some at_l, Some at_r ->
      p "a listing at rate L re-scores at R by stg * (1/R - 1/L), over every context"
        (Float.equal at_r (at_l +. (stg *. ((1. /. 32.) -. (1. /. 8.)))))
  | _ -> p "a listing at rate L re-scores at R by stg * (1/R - 1/L), over every context" false

let () =
  (* Nested guards on one index compose as their minimum, in either order. *)
  let nw = 8 in
  let a = fresh_tn "scc_g_a" [| nw |] and ta = fresh_tn "scc_g_ta" [| nw |] in
  let is_staged tn = Ir.Tnode.equal tn ta in
  let nested outer inner =
    let w = Ll_test.sym () in
    let guard n body = Ll_test.if_ (Ll_test.lt (Ll_test.embed w) (Ll_test.ic n)) body in
    Ll_test.loop_n ~axis:LL.Workgroup w nw
      (guard outer (guard inner (Ll_test.set ta [| it w |] (Ll_test.get a [| it w |]))))
  in
  (* 2 of 8 threads, 4-byte cells; 6 of 8 threads refused (24 idle bytes). *)
  p "an outer [w < 4] and an inner [w < 2] admit 2 threads"
    (List.equal Poly.equal (ctx_list (CMF.staged_copies ~is_staged (nested 4 2))) [ (1, 8, 8.) ]);
  p "an outer [w < 2] and an inner [w < 4] admit 2 threads"
    (List.equal Poly.equal (ctx_list (CMF.staged_copies ~is_staged (nested 2 4))) [ (1, 8, 8.) ]);
  p "an outer [w < 4] and an inner [w < 2] report 6 refused workgroup threads as idle"
    (List.equal Poly.equal
       (ctx_list (CMF.staged_idle_copies ~is_staged (nested 4 2)))
       [ (1, 8, 24.) ]);
  p "an outer [w < 2] and an inner [w < 4] report 6 refused workgroup threads as idle"
    (List.equal Poly.equal
       (ctx_list (CMF.staged_idle_copies ~is_staged (nested 2 4)))
       [ (1, 8, 24.) ]);
  (* gh-ocannl-2280: Serial and Grid i < c guards reduce admitted and workgroup totals alike (0 idle
     bytes); mixed Serial + Workgroup guards charge only the admitted serial steps' idle lanes, in
     either nesting order; unguarded copies and Where fringe guards report 0 idle bytes; and
     ranking_legs_of adds filled idle bytes over staged_idle_rate to compute alone. *)
  let guard_lt idx n body = Ll_test.if_ (Ll_test.lt (Ll_test.embed idx) (Ll_test.ic n)) body in
  let serial_only =
    let s = Ll_test.sym () and w = Ll_test.sym () in
    Ll_test.loop_n ~axis:LL.Workgroup w nw
      (Ll_test.loop_n s 4 (guard_lt s 2 (Ll_test.set ta [| it w |] (Ll_test.get a [| it w |]))))
  in
  let grid_only =
    let g = Ll_test.sym () and w = Ll_test.sym () in
    Ll_test.loop_n ~axis:LL.Grid g 4
      (guard_lt g 2
         (Ll_test.loop_n ~axis:LL.Workgroup w nw
            (Ll_test.set ta [| it w |] (Ll_test.get a [| it w |]))))
  in
  let mixed_order ~wg_outer =
    let s = Ll_test.sym () and w = Ll_test.sym () in
    let copy = Ll_test.set ta [| it w |] (Ll_test.get a [| it w |]) in
    let guarded =
      if wg_outer then guard_lt w 3 (guard_lt s 2 copy) else guard_lt s 2 (guard_lt w 3 copy)
    in
    Ll_test.loop_n ~axis:LL.Workgroup w nw (Ll_test.loop_n s 4 guarded)
  in
  let fringe_only =
    let w = Ll_test.sym () in
    let rhs =
      Ll_test.where_
        (Ll_test.lt (Ll_test.embed w) (Ll_test.ic 3))
        (Ll_test.get a [| it w |])
        (Ll_test.c 0.)
    in
    Ll_test.loop_n ~axis:LL.Workgroup w nw (Ll_test.set ta [| it w |] rhs)
  in
  p_empty "a Serial i < c guard on a staged copy reports no idle workgroup bytes"
    ~over:(CMF.staged_copies ~is_staged serial_only)
    (CMF.staged_idle_copies ~is_staged serial_only);
  p_empty "a Grid i < c guard on a staged copy reports no idle workgroup bytes"
    ~over:(CMF.staged_copies ~is_staged grid_only)
    (CMF.staged_idle_copies ~is_staged grid_only);
  p_empty "a Where fringe guard without a Workgroup If reports no idle workgroup bytes"
    ~over:(CMF.staged_copies ~is_staged fringe_only)
    (CMF.staged_idle_copies ~is_staged fringe_only);
  let check_mixed ~wg_outer =
    let c = CM.operand_census ~is_staged (mixed_order ~wg_outer) in
    (* 2 serial steps x 3 admitted threads x 4 B = 24; 2 serial steps x 5 idle threads x 4 B =
       40. *)
    List.equal Poly.equal (ctx_list c.oc_staged) [ (1, 8, 24.) ]
    && List.equal Poly.equal (ctx_list c.oc_idle) [ (1, 8, 40.) ]
  in
  p
    "mixed Serial and Workgroup guards charge idle lanes only for admitted serial steps (both \
     orders)"
    (check_mixed ~wg_outer:true && check_mixed ~wg_outer:false);
  (* Exact leg addition and bitwise-unchanged controls for staged_idle_rate: 1 block x 8 threads
     under fm (4 MPs x 64 threads) has fill 8/256 = 1/32, so 24 idle bytes / (1/32) / 8 = 96 s. *)
  let k_guard = nested 4 2 in
  let idle_ctxs = CMF.staged_idle_copies ~is_staged k_guard in
  let base_g = legs k_guard in
  let priced_g = legs ~idle_copies:idle_ctxs ~staged_idle_rate:8. k_guard in
  p "the staged-idle term adds filled idle bytes over the rate to the compute leg, exactly"
    (match (base_g, priced_g) with
    | (Some c0, m0), (Some c1, m1) -> Float.equal c1 (c0 +. 96.) && Option.equal Float.equal m0 m1
    | _ -> false);
  p "staged_idle_rate None, 0, or empty idle copies leave both legs bitwise unchanged"
    (legs_equal (legs ~idle_copies:idle_ctxs k_guard) base_g
    && legs_equal (legs ~idle_copies:idle_ctxs ~staged_idle_rate:0. k_guard) base_g
    && legs_equal (legs ~idle_copies:[] ~staged_idle_rate:8. k_guard) base_g);
  (* Config override resolution via fresh processes (staged_idle_rate_override is a module lazy). *)
  let probe_override flags =
    let ((status, stdout, _) as child) = Fresh_process.run ("idle-override" :: flags) in
    match status with
    | Unix.WEXITED 0 -> String.strip stdout
    | _ ->
        Fresh_process.report ~label:"idle-override" child;
        ""
  in
  p "model_staged_idle_rate value beats the backend's advisory staged_idle_rate"
    (probed_rate_is 7e11 (probe_override [ "--ocannl_model_staged_idle_rate=7e11" ]));
  p "model_staged_idle_rate=none beats the backend's advisory staged_idle_rate"
    (String.equal (probe_override [ "--ocannl_model_staged_idle_rate=none" ]) "none");
  p "empty model_staged_idle_rate resolves to the backend's advisory staged_idle_rate"
    (probed_rate_is 3e11 (probe_override [ "--ocannl_model_staged_idle_rate=" ]))

let () =
  (* What is not a copy, and what lends a copy no context. *)
  let nw = 4 and ns = 2 in
  let a = fresh_tn "scc_n_a" [| ns; nw |]
  and ta = fresh_tn "scc_n_ta" [| nw |]
  and tb = fresh_tn "scc_n_tb" [| nw |]
  and scratch = fresh_tn "scc_n_s" [| nw |]
  and out = fresh_tn "scc_n_o" [| nw |]
  and wide = fresh_tn "scc_n_w" [| 64; 64 |] in
  let staged = [ ta; tb; scratch ] in
  let is_staged tn = List.mem staged tn ~equal:Ir.Tnode.equal in
  let w = Ll_test.sym () and s = Ll_test.sym () and gi = Ll_test.sym () and gw = Ll_test.sym () in
  let fringe =
    Ll_test.where_
      (Ll_test.lt (Ll_test.embed w) (Ll_test.ic 3))
      (Ll_test.get a [| it s; it w |])
      (Ll_test.c 0.)
  in
  let body =
    List.reduce_exn ~f:Ll_test.seq
      [
        (* Counted: a fringe-guarded copy, behind a partition guard admitting 3 of the 4 threads. *)
        Ll_test.if_ (Ll_test.lt (Ll_test.embed w) (Ll_test.ic 3)) (Ll_test.set ta [| it w |] fringe);
        (* Not counted: a zero fill, a staged-to-staged move, a reduction into shared scratch, a
           copy into an unstaged node. *)
        Ll_test.set tb [| it w |] (Ll_test.c 0.);
        Ll_test.set tb [| it w |] (Ll_test.get ta [| it w |]);
        Ll_test.set scratch
          [| it w |]
          (Ll_test.add (Ll_test.get scratch [| it w |]) (Ll_test.get a [| it s; it w |]));
        Ll_test.set out [| it w |] (Ll_test.get a [| it s; it w |]);
      ]
  in
  let nest = Ll_test.loop_n ~axis:LL.Workgroup w nw (Ll_test.loop_n s ns body) in
  let sibling =
    Ll_test.loop_n ~axis:LL.Grid gi 64
      (Ll_test.loop_n ~axis:LL.Workgroup gw 64 (Ll_test.set wide [| it gi; it gw |] (Ll_test.c 0.)))
  in
  let code = Ll_test.seq sibling nest in
  (* 3 threads x 2 steps, 4-byte cells. *)
  p "only the operand copy counts, at the iterations its index guard admits, in its own context"
    (List.equal Poly.equal (ctx_list (CMF.staged_copies ~is_staged code)) [ (1, 4, 24.) ]);
  let d = fresh_tn "scc_m_d" [| 2; 2 |] and ma = fresh_tn "scc_m_a" [| 2; 2 |] in
  let mb = fresh_tn "scc_m_b" [| 2; 2 |] in
  let at tn = (tn, [| Ll_test.fixed 0; Ll_test.fixed 0 |]) in
  let mma = Ll_test.tile_mma ~d:(at d) ~a:(at ta) ~b:(at mb) LL.Noop in
  let copy =
    Ll_test.set ta [| Ll_test.fixed 0 |] (Ll_test.get ma [| Ll_test.fixed 0; Ll_test.fixed 0 |])
  in
  p_empty "a kernel with a Tile_mma statement has no counted copies"
    ~over:(CMF.staged_copies ~is_staged copy)
    (CMF.staged_copies ~is_staged (Ll_test.seq copy mma));
  let guarded_copy =
    let w = Ll_test.sym () in
    Ll_test.loop_n ~axis:LL.Workgroup w 4
      (Ll_test.if_ (Ll_test.lt (Ll_test.embed w) (Ll_test.ic 2)) copy)
  in
  p_empty "a kernel with a Tile_mma statement has no counted idle copies"
    ~over:(CMF.staged_idle_copies ~is_staged guarded_copy)
    (CMF.staged_idle_copies ~is_staged (Ll_test.seq guarded_copy mma))

let () =
  let shape = { CM.fm_multiprocessors = 32; fm_fill_threads = 64; fm_chains = 1 } in
  let both ~blocks ~threads =
    ( CM.context_fill ~tail:true shape ~blocks ~threads,
      CM.context_fill ~tail:false shape ~blocks ~threads )
  in
  let equal_at ~blocks ~threads =
    let q, c = both ~blocks ~threads in
    Float.equal q c
  in
  p "the tail is the continuous fill at B <= P" (equal_at ~blocks:16 ~threads:64);
  p "and at B = P" (equal_at ~blocks:32 ~threads:64);
  p "and at a saturated multiple of P" (equal_at ~blocks:64 ~threads:64);
  p "48 saturated blocks over 32 multiprocessors fill 3/4 under the tail, all of it without"
    (Poly.equal (both ~blocks:48 ~threads:64) (0.75, 1.));
  p "unsaturated, the busiest multiprocessor's two blocks still fit its issue: no tail"
    (Poly.equal (both ~blocks:40 ~threads:16) (0.3125, 0.3125));
  let rog = { CM.fm_multiprocessors = 46; fm_fill_threads = 256; fm_chains = 1 } in
  p "64 blocks of 256 threads over 46 multiprocessors fill 32/46"
    Float.(abs (CM.context_fill ~tail:true rog ~blocks:64 ~threads:256 -. (32. /. 46.)) < 1e-12);
  (* The tile-MMA leg divides by the same fill. *)
  let d = fresh_tn "scc_t_d" [| 2; 2 |]
  and a = fresh_tn "scc_t_a" [| 2; 2 |]
  and b = fresh_tn "scc_t_b" [| 2; 2 |] in
  let g = Ll_test.sym () in
  let at tn = (tn, [| Ll_test.fixed 0; Ll_test.fixed 0 |]) in
  let mma =
    Ll_test.loop_n ~axis:LL.Grid g 48 (Ll_test.tile_mma ~d:(at d) ~a:(at a) ~b:(at b) LL.Noop)
  in
  (* A copy rate switches the tail on ({!CM.ranking_filled}); with no staged copies counted it
     prices nothing else. *)
  let mma_leg ~tail fill =
    let s = CM.analyze mma in
    let rates =
      {
        CM.no_rates with
        preset =
          {
            CM.no_rates.preset with
            scalar_rate = Some issue;
            fill = Some fill;
            copy_rate = Option.some_if tail peak;
          };
      }
    in
    let counts =
      { (CM.counts_of s) with contexts = CM.launch_contexts mma; mma_flops = s.CM.flops }
    in
    (CM.ranking_legs_of ~peak_flops:peak ~peak_memory_bandwidth:peak rates counts).compute
  in
  let one_lane = { CM.fm_multiprocessors = 32; fm_fill_threads = 1; fm_chains = 1 } in
  p "the tail reaches the tile-MMA leg through the same fill: 48 one-lane blocks over 32, 4/3x"
    (match (mma_leg ~tail:true one_lane, mma_leg ~tail:false one_lane) with
    | Some q, Some c ->
        let ops = Float.of_int (CM.analyze mma).CM.flops in
        Float.equal c (ops /. peak) && Float.equal q (ops /. 0.75 /. peak)
    | _ -> false);
  (* The score takes the launch tail exactly where [copy_rate] is priced ({!CM.ranking_filled}): pin
     [Autotune.ranking_legs_ms] against direct [CM.ranking_legs_of] on a 48-block / 32-MP staged
     kernel, whose fill the tail takes from 1.0 to 3/4. *)
  let tail_code, tail_ta = staged_kernel ~tag:"scc_at_tail" ~nb:48 ~nw:64 ~ns:2 in
  let tail_opt =
    {
      (Ll_test.optimize ~name:"scc_at_tail_opt" tail_code) with
      LL.workgroup_shared = Set.singleton (module Ir.Tnode) tail_ta;
    }
  in
  let tail_limits ~copy_rate =
    {
      BI.no_hardware_limits with
      peak_flops = Some peak;
      peak_memory_bandwidth = Some peak;
      untimed =
        BI.seal_untimed
          {
            BI.no_untimed_limits with
            issue_rate = Some issue;
            multiprocessors = Some 32;
            fill_threads = Some 64;
            staged_copy_rate = copy_rate;
          };
    }
  in
  let tail_s = CM.analyze tail_opt.LL.llc in
  let tail_ctxs = CM.launch_contexts ~is_private:(CM.private_in tail_opt) tail_opt.LL.llc in
  let tail_copies =
    (CM.operand_census ~is_staged:(CM.staged_in tail_opt) tail_opt.LL.llc).oc_staged
  in
  let direct_rates ~copy_rate =
    {
      CM.no_rates with
      preset = { CM.no_rates.preset with scalar_rate = Some issue; fill = Some shape; copy_rate };
    }
  in
  let direct_ms ~copy_rate =
    let rates = direct_rates ~copy_rate in
    let counts =
      {
        (CM.counts_of tail_s) with
        contexts = tail_ctxs;
        staged_copies = (if Option.is_some copy_rate then tail_copies else []);
      }
    in
    Option.map
      (CM.ranking_legs_of ~peak_flops:peak ~peak_memory_bandwidth:peak rates counts).compute
      ~f:(fun s -> s *. 1e3)
  in
  let autotune_ms ~copy_rate =
    match
      Autotune.ranking_legs_ms ~capabilities:BI.no_codegen_capabilities
        ~limits:(tail_limits ~copy_rate) [ tail_opt ]
    with
    | Some (c, _) -> c
    | None -> None
  in
  let at_unpriced = autotune_ms ~copy_rate:None in
  let at_priced = autotune_ms ~copy_rate:(Some 8.) in
  let dir_unpriced = direct_ms ~copy_rate:None in
  let dir_priced = direct_ms ~copy_rate:(Some 8.) in
  let launch_fill ~copy_rate = CM.ranking_launch_fill (direct_rates ~copy_rate) tail_ctxs in
  p "Autotune.ranking_legs_ms switches the launch tail on with staged_copy_rate and off without it"
    (Option.equal Float.equal at_unpriced dir_unpriced
    && Option.equal Float.equal at_priced dir_priced
    && Float.equal (launch_fill ~copy_rate:None) 1.
    && Float.equal (launch_fill ~copy_rate:(Some 0.)) 1.
    && Float.equal (launch_fill ~copy_rate:(Some 8.)) 0.75);
  (* The score itself, against its terms computed here: unpriced, the operations at the issue rate
     over the continuous fill (1 at 48 blocks of 64 threads over 32 multiprocessors of 64); priced,
     the operations and the staged bytes each over the tail's 3/4. A score dropping the tail from
     either term misses its value by a factor of 4/3 on that term. *)
  let ops = Float.of_int tail_s.CM.flops
  and bytes = List.sum (module Float) tail_copies ~f:(fun c -> c.CM.cx_count) in
  let label =
    "Autotune.ranking_legs_ms prices the 48-block staged kernel's operations and staged bytes over \
     the tail's 3/4 fill"
  in
  p label
    (Float.(ops > 0. && bytes > 0.)
    &&
    match (at_unpriced, at_priced) with
    | Some unpriced, Some priced ->
        Verdict.within label [| unpriced; priced |]
          [| 1e3 *. ops /. issue; 1e3 *. ((ops /. 0.75 /. issue) +. (bytes /. 0.75 /. 8.)) |]
          ~tol:(fun want -> 1e-12 *. Float.abs want)
    | _ -> false)

let () =
  let half = Ll_test.node_factory ~prec:Ir.Ops.half ~first_id:972_100_000 ~dims:[| 1 |] () in
  let a = half "scc_load_a"
  and ta = fresh_tn "scc_load_ta" [| 4 |]
  and d = fresh_tn "scc_load_d" [| 2; 4 |]
  and local = fresh_tn "scc_load_local" [| 4 |]
  and out = fresh_tn "scc_load_out" [| 4; 64 |] in
  let g = Ll_test.sym () and w = Ll_test.sym () and k = Ll_test.sym () in
  let read = Ll_test.get a [| Ll_test.fixed 0 |] in
  let copy =
    Ll_test.if_ (Ll_test.lt (Ll_test.embed w) (Ll_test.ic 2)) (Ll_test.set ta [| it w |] read)
  in
  let body ~mixed =
    let idx = [| it g; it w |] in
    let first = if mixed then Ll_test.get ta [| it w |] else read in
    let local_read = Ll_test.scope local read in
    let rhs = Ll_test.add first (Ll_test.add read (Ll_test.add local_read local_read)) in
    let rhs = Ll_test.add rhs (Ll_test.get local [| it w |]) in
    let rhs = LL.Binop (Ir.Ops.Arg1, (rhs, Ir.Ops.single), (read, Ir.Ops.single)) in
    let write = Ll_test.set d idx (Ll_test.add (Ll_test.get d idx) rhs) in
    let reduction = Ll_test.loop_n k 3 write in
    let nest =
      if mixed then Ll_test.seq (Ll_test.loop_n (Ll_test.sym ()) 3 copy) reduction else reduction
    in
    Ll_test.loop_n ~axis:LL.Grid g 2 (Ll_test.loop_n ~axis:LL.Workgroup w 4 nest)
  in
  let is_staged = Ir.Tnode.equal ta in
  let is_global tn = not (is_staged tn || Ir.Tnode.equal local tn) in
  let copies code = CMF.operand_deliveries ~is_staged ~is_global code in
  let plain = body ~mixed:false in
  let staged, direct = copies plain in
  p "a plain reduction pays for each issued operand read of the same cell"
    (Poly.equal (ctx_list staged, ctx_list direct) ([], [ (2, 4, 144.) ]));
  let b = Ll_test.sym () and t = Ll_test.sym () in
  let packed_node =
    Ll_test.node_factory ~prec:Ir.Ops.uint4x32 ~first_id:972_200_000 ~dims:[| 1 |] ()
      "scc_load_packed"
  in
  let unpacked = fresh_tn "scc_load_unpacked" [| 4; 64; 4 |] in
  let pointwise =
    let idx = [| it b; it t |] in
    Ll_test.if_
      (Ll_test.lt read (Ll_test.c 1.))
      (Ll_test.set out idx (Ll_test.add (Ll_test.get out idx) read))
  in
  let unpack =
    Ll_test.set_from_vec ~length:4 ~vec_unop:Ir.Ops.Uint4x32_to_prec_uniform unpacked
      [| it b; it t; Ll_test.fixed 0 |]
      (Ll_test.get packed_node [| Ll_test.fixed 0 |], Ir.Ops.uint4x32)
  in
  let sibling =
    Ll_test.loop_n ~axis:LL.Grid b 4
      (Ll_test.loop_n ~axis:LL.Workgroup t 64 (Ll_test.seq pointwise unpack))
  in
  p "a guard, a pointwise self-read and a packed operand each issue their own load"
    (let _, direct = copies sibling in
     (* One predicate and one RHS half, one f32 self-read and one 16-byte packed operand. *)
     Poly.equal (ctx_list direct) [ (4, 64, 6144.) ]);
  let mixed = Ll_test.seq (body ~mixed:true) sibling in
  let staged, direct = copies mixed in
  p "a mixed reduction charges the guarded copy once and each direct global read"
    (Poly.equal
       (ctx_list staged, ctx_list direct)
       ([ (2, 4, 48.) ], [ (2, 4, 96.); (4, 64, 6144.) ]));
  let base = legs mixed in
  let priced = legs ~staged_copies:staged ~direct_loads:direct ~staged_copy_rate:8. mixed in
  (* The 2-by-4 context has fill 1/32 and the sibling fills the device: ((48 + 96) * 32 + 6144) / 8
     = 1344. *)
  p "both delivery paths add filled bytes over the same rate to compute alone"
    (match (base, priced) with
    | (Some c0, m0), (Some c1, m1) -> Float.equal c1 (c0 +. 1344.) && Option.equal Float.equal m0 m1
    | _ -> false);
  p "direct loads and staging copies with no rate leave both legs bitwise unchanged"
    (legs_equal base (legs ~staged_copies:staged ~direct_loads:direct mixed));
  let at tn = (tn, [| Ll_test.fixed 0; Ll_test.fixed 0 |]) in
  let mma = Ll_test.tile_mma ~d:(at d) ~a:(at out) ~b:(at out) LL.Noop in
  p_empty "the operand delivery census leaves Tile_mma kernels to their own rates"
    ~over:(staged @ direct)
    (let staged, direct = copies (Ll_test.seq mixed mma) in
     staged @ direct)

(* The out projection at b8: each scalar blocktile leaf's census against its block tile. *)
let stand_in =
  {
    BI.no_hardware_limits with
    max_threads_per_workgroup = Some 1024;
    max_workgroup_memory_bytes = Some 49152;
    max_workgroup_dims = Some (1024, 1024, 64);
    max_grid_yz = Some 65535;
    simdgroup_width = Some 32;
    peak_flops = Some 1.5e13;
    peak_memory_bandwidth = Some 8.0e12;
    untimed =
      BI.seal_untimed
        {
          BI.no_untimed_limits with
          issue_rate = Some 8.2e12;
          multiprocessors = Some 46;
          fill_threads = Some 256;
          transaction_rate = Some 1.0e12;
          staged_copy_rate = Some 1.6e12;
          barrier_rate = Some 2.5e11;
        };
  }

(* The auto gate compares both delivery paths. A copy-only score dropped both seeds of this
   two-matmul chain (model_seeded_anchor's) on CUDA. *)
let cuda_like =
  Limits_fixtures.with_untimed stand_in (fun u ->
      {
        u with
        cache_capacity_bytes = Some (12 * 1024 * 1024 * 1024);
        cache_bandwidth = Some 1.8e12;
        max_resident_threads = Some (46 * 1536);
        dram_bandwidth = Some 6.0e11;
      })

let () =
  let q = 128 in
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  let mat label = NTDSL.init ~l:label ~prec:Ir.Ops.single ~o:[ q ] ~i:[ q ] ~f:cell () in
  let qa = mat "scc_ca" and qb = mat "scc_cb" and qc = mat "scc_cc" and qf = mat "scc_cf" in
  let%op qd = qa + qb in
  let qd = Tensor.with_forward_requests [ (qd.Tensor.value, Ir.Tnode.Materialize) ] qd in
  let%op qe = qd * qc in
  let qe = Tensor.with_forward_requests [ (qe.Tensor.value, Ir.Tnode.Materialize) ] qe in
  let%op qg = qf * qe in
  let target = Ll_test.cuda_model_target ~limits:cuda_like () in
  let facts = target.Autotune.mt_facts and capabilities = target.Autotune.mt_capabilities in
  let plan ?seed_gate ~tag limits =
    let opt =
      Context.lowered_for_decisions ~name:("scc_chain_" ^ tag) ~facts ~limits (Context.cpu ())
        (Train.forward qg) Ir.Indexing.Empty
    in
    Autotune.seeded_plan ?seed_gate ~capabilities ~facts ~limits
      ~accum_prec:capabilities.Ir.Backend_intf.accum_prec ~static_indices:[] opt
  in
  let seeded_count = function
    | Some { Autotune.sp_segments = Some (_, ds); _ } ->
        List.count ds ~f:(function Autotune.Seeded_sketch _ -> true | _ -> false)
    | _ -> 0
  in
  let with_rate = plan ~tag:"rate" cuda_like in
  let without =
    plan ~tag:"norate"
      (Limits_fixtures.with_untimed cuda_like (fun u -> { u with staged_copy_rate = None }))
  in
  Stdio.eprintf
    "cost_model_staged_copy: chain seeds %d segment(s) with the copy rate, %d without (not part of \
     the golden)\n"
    (seeded_count with_rate) (seeded_count without);
  p "the auto gate (Ranked) is what derives the chain's plan here"
    (match Autotune.seeded_default_gate ~limits:cuda_like with
    | Autotune.Ranked _ -> true
    | Autotune.Min_reduction _ -> false);
  p "the no-rate gate seeds both products of the chain" (seeded_count without = 2);
  p "pricing both delivery paths keeps the two CUDA-shaped seeds" (seeded_count with_rate = 2);
  (* With no fill, transaction or cache tier and compute dominant, the unstaged and staged
     arithmetic tie. Operand delivery breaks the tie because staging reuses each copied cell. *)
  let tied =
    Limits_fixtures.with_untimed cuda_like (fun u ->
        {
          u with
          issue_rate = Some 1.0e6;
          cache_bandwidth = None;
          fill_threads = None;
          transaction_rate = None;
          staged_copy_rate = None;
        })
  in
  let rated =
    Limits_fixtures.with_untimed tied (fun u -> { u with staged_copy_rate = Some 1.0e9 })
  in
  let unpriced = plan ~seed_gate:(Autotune.seeded_default_gate ~limits:tied) ~tag:"tied" rated in
  let priced = plan ~tag:"delivery" rated in
  Stdio.eprintf "cost_model_staged_copy: tie fixture seeds %d with delivery, %d without\n"
    (seeded_count priced) (seeded_count unpriced);
  p "the actual gate's delivery charge separates the tied arithmetic"
    (seeded_count unpriced = 0 && seeded_count priced = 2);
  Utils.with_stated_config
    [ ("gpu_default_sketch_min_reduction", "auto-legacy") ]
    (fun () ->
      let legacy = plan ~tag:"legacy" rated in
      p "auto-legacy keeps the arithmetic tie and admits neither sketch" (seeded_count legacy = 0))

let () =
  let ctx = Context.cpu () in
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  let nb, ns, nj, nh, ne = (8, 128, 256, 8, 32) in
  let w = NTDSL.init ~l:"scc_wout" ~prec:Ir.Ops.single ~o:[ nj ] ~i:[ nh; ne ] ~f:cell () in
  let x = NTDSL.init ~l:"scc_xout" ~prec:Ir.Ops.single ~b:[ nb; ns ] ~o:[ nh; ne ] ~f:cell () in
  let%op d = w * x in
  let lowered =
    Context.lowered_for_decisions ~name:"scc_outproj" ctx (Train.forward d) Ir.Indexing.Empty
  in
  let capabilities = BI.no_codegen_capabilities in
  let leaves =
    (match Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:stand_in lowered with
      | None -> []
      | Some tree -> List.filter (Ir.Schedule_space.leaves tree) ~f:Autotune.scalar_blocktile)
    @ Autotune.coalesced_seed_params ~capabilities ~is_gpu:true ~is_cpu:false ~limits:stand_in
        lowered
  in
  let m = nb * ns and n = nj and k = nh * ne in
  let counted =
    List.filter_map leaves ~f:(fun (sp : Autotune.sketch_params) ->
        match
          Ir.Schedule.apply
            (Ir.Schedule.or_raise_transform
               (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:sp lowered))
            lowered
        with
        | exception _ -> None
        | post ->
            let is_staged = CM.staged_in post in
            if Set.is_empty post.LL.workgroup_shared then None
            else
              let census = CM.operand_census ~is_staged post.LL.llc in
              let bytes = List.sum (module Float) census.oc_staged ~f:(fun c -> c.CM.cx_count) in
              let idle_bytes = List.sum (module Float) census.oc_idle ~f:(fun c -> c.CM.cx_count) in
              let expected =
                Float.of_int (m * n * k / (sp.sk_bm * sp.sk_bn) * (sp.sk_bm + sp.sk_bn) * 4)
              in
              Stdio.eprintf
                "cost_model_staged_copy: %s staged %.0f bytes, idle %.0f bytes, block-tile \
                 arithmetic %.0f (not part of the golden)\n"
                (Autotune.sketch_params_label sp) bytes idle_bytes expected;
              Some (sp, bytes, idle_bytes, expected))
  in
  p_all ~min:8 "every staged leaf's census equals M*N*K*(BM+BN)/(BM*BN) cells of 4 bytes" counted
    ~f:(fun (_, bytes, _, expected) -> Float.equal bytes expected);
  p_exists "a coalesced leaf is among them" counted ~f:(fun (sp, _, _, _) ->
      Option.is_some sp.Autotune.sk_coalesce);
  let all_4x4 =
    List.filter counted ~f:(fun (sp, _, _, _) -> sp.Autotune.sk_tm = 4 && sp.sk_tn = 4)
  in
  let uncoalesced_64x8 =
    List.filter counted ~f:(fun (sp, _, _, _) ->
        sp.Autotune.sk_bm = 64 && sp.sk_bn = 64 && sp.sk_bk = 8 && sp.sk_tm = 4 && sp.sk_tn = 4
        && Option.is_none sp.sk_coalesce)
  in
  p_all ~min:1 "gh2516: lowered 64x64x8/4x4 outproj leaf uses 3D split and reports zero idle bytes"
    uncoalesced_64x8 ~f:(fun (_, _, idle_bytes, _) -> Float.equal idle_bytes 0.);
  p_all ~min:5 "every 4x4 outproj leaf reports zero idle bytes" all_4x4
    ~f:(fun (_, _, idle_bytes, _) -> Float.equal idle_bytes 0.);
  (* gh-ocannl-2280 / gh-ocannl-2516: a genuinely guarded leaf (wgrad 64x64x8/4x4, whose transposed
     operand keeps its Workgroup i < 8 copy guard) still reports nonzero idle bytes. *)
  let k_wg = 8 * 128 in
  let dy = NTDSL.init ~l:"scc_wg_dy" ~prec:Ir.Ops.single ~o:[ k_wg; 256 ] ~f:cell () in
  let xw = NTDSL.init ~l:"scc_wg_x" ~prec:Ir.Ops.single ~o:[ k_wg; 1024 ] ~f:cell () in
  let%op dw = dy +* "ko; ki => oi" xw in
  let wg_lowered =
    Context.lowered_for_decisions ~name:"scc_wgrad" ctx (Train.forward dw) Ir.Indexing.Empty
  in
  let wg_64x8 =
    match Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:stand_in wg_lowered with
    | None -> []
    | Some tree ->
        List.filter (Ir.Schedule_space.leaves tree) ~f:(fun sp ->
            Autotune.scalar_blocktile sp && sp.sk_bm = 64 && sp.sk_bn = 64 && sp.sk_bk = 8
            && sp.sk_tm = 4 && sp.sk_tn = 4)
  in
  p_all ~min:1 "lowered 64x64x8/4x4 wgrad leaf still reports nonzero partition-guarded idle bytes"
    wg_64x8 ~f:(fun sp ->
      let post =
        Ir.Schedule.apply
          (Ir.Schedule.or_raise_transform
             (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:sp wg_lowered))
          wg_lowered
      in
      let census = CM.operand_census ~is_staged:(CM.staged_in post) post.LL.llc in
      let idle_bytes = List.sum (module Float) census.oc_idle ~f:(fun c -> c.CM.cx_count) in
      Float.(idle_bytes > 0.));
  (* gh-ocannl-2516: explicit Workgroup_barrier census on outproj leaves scales inversely with
     bk. *)
  let barrier_total sp =
    let post =
      Ir.Schedule.apply
        (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:sp lowered))
        lowered
    in
    List.sum (module Float) (CMF.workgroup_barriers post.LL.llc) ~f:(fun b -> b.CM.cx_count)
  in
  let find_leaf ~bm ~bn ~bk ~coal =
    List.find_map counted ~f:(fun (sp, _, _, _) ->
        if
          sp.Autotune.sk_bm = bm && sp.sk_bn = bn && sp.sk_bk = bk && sp.sk_tm = 4 && sp.sk_tn = 4
          && sp.sk_batch_grid && Poly.equal sp.sk_coalesce coal
        then Some sp
        else None)
  in
  (match
     ( find_leaf ~bm:64 ~bn:64 ~bk:8 ~coal:None,
       find_leaf ~bm:64 ~bn:64 ~bk:32 ~coal:(Some Autotune.Coalesce_contraction),
       find_leaf ~bm:64 ~bn:64 ~bk:64 ~coal:(Some Autotune.Coalesce_contraction) )
   with
  | Some p8, Some p32, Some p64 ->
      let b8 = barrier_total p8 and b32 = barrier_total p32 and b64 = barrier_total p64 in
      p "outproj 64x64x8/4x4 carries 4x the barriers of 64x64x32 coal-k and 8x of 64x64x64 coal-k"
        Float.(b64 > 0. && equal b8 (4. *. b32) && equal b8 (8. *. b64))
  | _ -> p "outproj 64x64x{8,32,64} barrier leaves are present" false);
  ()

(* gh-ocannl-2516: hand-built IR unit tests for Cost_model.workgroup_barriers, filled,
   ranking_legs_of, and model_barrier_rate override. *)
let () =
  let sym = Ll_test.sym in
  let grid n body = Ll_test.loop_n ~axis:LL.Grid (sym ()) n body in
  let serial n body = Ll_test.loop_n (sym ()) n body in
  let wg n body = Ll_test.loop_n ~axis:LL.Workgroup (sym ()) n body in
  let sum_bar code =
    List.sum (module Float) (CMF.workgroup_barriers code) ~f:(fun b -> b.CM.cx_count)
  in
  (* 1. Exact count with nested Grid + Serial + Serial + Workgroup: 4 blocks * (16*16=256 threads) *
     3 outer serial * 5 inner serial * 2 barriers = 30720. *)
  let nested_ir =
    grid 4
      (serial 3 (serial 5 (wg 16 (wg 16 (Ll_test.seq LL.Workgroup_barrier LL.Workgroup_barrier)))))
  in
  let nested_expected = Float.of_int (4 * 256 * 3 * 5 * 2) in
  p "workgroup_barriers counts Grid * nested Serial * block_threads exactly"
    (Float.equal (sum_bar nested_ir) nested_expected);
  (* 2. 2D (16, 16) vs 3D (8, 2, 16) workgroup equivalence, and barrier inside vs beside WG
     loops. *)
  let ir_2d_inside =
    grid 6 (serial 8 (wg 16 (wg 16 (Ll_test.seq LL.Workgroup_barrier LL.Workgroup_barrier))))
  in
  let ir_3d_beside =
    grid 6
      (serial 8
         (Ll_test.seq
            (wg 16 (wg 2 (wg 8 LL.Noop)))
            (Ll_test.seq LL.Workgroup_barrier LL.Workgroup_barrier)))
  in
  let expected_2d = Float.of_int (6 * 256 * 8 * 2) in
  p "workgroup_barriers is invariant across 2D vs 3D workgroups and inside vs beside WG loops"
    (Float.equal (sum_bar ir_2d_inside) expected_2d
    && Float.equal (sum_bar ir_2d_inside) (sum_bar ir_3d_beside));
  (* 3. Copy partition guard (i < 8) and barrier-free inner loop do not alter barrier count. *)
  let wg_x = sym () in
  let ir_with_guard_and_inner =
    grid 6
      (serial 8
         (Ll_test.seq
            (Ll_test.loop_n ~axis:LL.Workgroup wg_x 16
               (wg 16
                  (Ll_test.if_ (Ll_test.lt (Ll_test.embed wg_x) (Ll_test.ic 8)) (serial 4 LL.Noop))))
            (Ll_test.seq LL.Workgroup_barrier LL.Workgroup_barrier)))
  in
  p "workgroup_barriers is invariant to copy partition guards and barrier-free inner loops"
    Float.(equal (sum_bar ir_with_guard_and_inner) (sum_bar ir_2d_inside));
  (* 4. Dead loop (to_ < from_) contributes zero barriers. *)
  let dead_ir = grid 4 (Ll_test.loop ~from_:1 ~upto:0 (sym ()) (wg 64 LL.Workgroup_barrier)) in
  p "workgroup_barriers skips dead loops (to_ < from_)" Float.(equal (sum_bar dead_ir) 0.);
  (* 5. Tile_mma kernel is excluded from barrier census. *)
  let mma_d = fresh_tn "scc_bar_d" [| 16; 16 |]
  and mma_a = fresh_tn "scc_bar_a" [| 16; 16 |]
  and mma_b = fresh_tn "scc_bar_b" [| 16; 16 |] in
  let at tn = (tn, [| Ll_test.fixed 0; Ll_test.fixed 0 |]) in
  let mma_ir =
    grid 4
      (wg 32
         (Ll_test.seq LL.Workgroup_barrier
            (Ll_test.tile_mma ~d:(at mma_d) ~a:(at mma_a) ~b:(at mma_b) LL.Noop)))
  in
  p_empty "workgroup_barriers excludes Tile_mma kernels"
    ~over:(CMF.workgroup_barriers ir_2d_inside)
    (CMF.workgroup_barriers mma_ir);
  (* 6. None and Some 0. barrier_rate leave ranking_legs_of bitwise identical; positive rate adds
     exactly filled / rate. *)
  let s = CM.analyze ir_2d_inside in
  let bars = CMF.workgroup_barriers ir_2d_inside in
  let leg ?barrier_rate () =
    let rates =
      {
        CM.no_rates with
        preset = { CM.no_rates.preset with scalar_rate = Some 1e12 };
        sync_rate = barrier_rate;
      }
    in
    let counts = { (CM.counts_of s) with barriers = bars } in
    (CM.ranking_legs_of ~peak_flops:1e12 rates counts).compute
  in
  let l_none = leg () and l_zero = leg ~barrier_rate:0. () and l_pos = leg ~barrier_rate:1e9 () in
  p "None and 0. barrier_rate leave ranking_legs_of bitwise identical"
    (Option.equal Float.equal l_none l_zero);
  p "positive barrier_rate adds exact filled barriers /. rate to compute leg"
    (match (l_none, l_pos) with
    | Some a, Some b ->
        let expected = a +. (CM.filled bars /. 1e9) in
        Float.(abs (b -. expected) < 1e-15)
    | _ -> false);
  (* 7. model_barrier_rate config override resolution via fresh processes (module lazy). *)
  let probe_bar_override flags =
    let ((status, stdout, _) as child) = Fresh_process.run ("barrier-override" :: flags) in
    match status with
    | Unix.WEXITED 0 -> String.strip stdout
    | _ ->
        Fresh_process.report ~label:"barrier-override" child;
        ""
  in
  p "model_barrier_rate value beats the backend's advisory barrier_rate"
    (probed_rate_is 5e10 (probe_bar_override [ "--ocannl_model_barrier_rate=5e10" ]));
  p "model_barrier_rate=none beats the backend's advisory barrier_rate"
    (String.equal (probe_bar_override [ "--ocannl_model_barrier_rate=none" ]) "none");
  p "empty model_barrier_rate resolves to the backend's advisory barrier_rate"
    (probed_rate_is 1.5e11 (probe_bar_override [ "--ocannl_model_barrier_rate=" ]));
  (* 8. Explicit model_workgroup_bytes_per_multiprocessor=none disables the residency saturation
     fallback too, while an unset CUDA-like default activates it (2x compute leg at 128/256
     fill). *)
  let probe_noocc flags =
    let ((status, stdout, _) as child) = Fresh_process.run ("noocc-residency" :: flags) in
    match status with
    | Unix.WEXITED 0 -> String.strip stdout
    | _ ->
        Fresh_process.report ~label:"noocc-residency" child;
        ""
  in
  p
    "residency saturation fallback charges per-block reserve and wave tails (2x at 35 KiB, 4/3x at \
     24,832 B + 1 KiB reserve, 4/3x at 6-block/5-cap wave tail)"
    (String.equal (probe_noocc []) "2.000000 1.333333 1.333333");
  p "model_workgroup_bytes_per_multiprocessor=none disables the residency saturation fallback"
    (String.equal
       (probe_noocc [ "--ocannl_model_workgroup_bytes_per_multiprocessor=none" ])
       "1.000000 1.000000 1.000000");
  let probe_gate_tag flags =
    let ((status, stdout, _) as child) = Fresh_process.run ("noocc-gate-tag" :: flags) in
    match status with
    | Unix.WEXITED 0 -> Some (String.strip stdout)
    | _ ->
        Fresh_process.report ~label:"noocc-gate-tag" child;
        None
  in
  let tag_default = probe_gate_tag [ "--ocannl_model_workgroup_bytes_per_multiprocessor=" ] in
  let tag_off = probe_gate_tag [ "--ocannl_model_workgroup_bytes_per_multiprocessor=none" ] in
  p "model_workgroup_bytes_per_multiprocessor=none produces a distinct staffed-start gate_tag"
    (match (tag_default, tag_off) with
    | Some d, Some off ->
        (not (String.is_empty d))
        && (not (String.is_empty off))
        && (not (String.equal d "none"))
        && (not (String.equal off "none"))
        && (not (String.equal d off))
        && String.is_substring off ~substring:"occ=off"
    | _ -> false);
  (* gh-ocannl-2724: an explicit occupancy policy on a [Ranked] gate is authoritative -- the
     resolved form a caller passes, where on master an explicit [wg_capacity = None] consulted
     [model_workgroup_bytes_per_multiprocessor] again. Under [none] only the configured gate (above)
     resolves to [Disabled]; an explicit [Auto] keeps the residency fallback and its tag, and each
     explicit policy tags the same with and without the key. *)
  let explicit_tags flags =
    let ((status, stdout, _) as child) = Fresh_process.run ("explicit-policy-gate-tag" :: flags) in
    match (status, String.split_lines stdout) with
    | Unix.WEXITED 0, [ auto; capacity; disabled ] -> Some (auto, capacity, disabled)
    | _ ->
        Fresh_process.report ~label:"explicit-policy-gate-tag" child;
        None
  in
  let explicit_default = explicit_tags [ "--ocannl_model_workgroup_bytes_per_multiprocessor=" ] in
  let explicit_off = explicit_tags [ "--ocannl_model_workgroup_bytes_per_multiprocessor=none" ] in
  let occ_off tag = String.is_substring tag ~substring:"occ=off" in
  List.iter
    [ ("default", explicit_default); ("none", explicit_off) ]
    ~f:(fun (key, tags) ->
      Option.iter tags ~f:(fun (a, c, d) ->
          Stdio.eprintf
            "explicit-policy tags under %s: Auto [%s] Capacity [%s] Disabled [%s] (not part of the \
             golden)\n"
            key a c d));
  p
    "an explicit occupancy policy on a Ranked gate is authoritative: under \
     model_workgroup_bytes_per_multiprocessor=none an explicit Auto or capacity keeps its tag, and \
     only Disabled tags occ=off"
    (match (explicit_default, explicit_off) with
    | Some (auto, capacity, disabled), Some (auto_off, capacity_off, disabled_off) ->
        let derived t = not (String.is_empty t || String.equal t "none") in
        derived auto && derived capacity && derived disabled && String.equal auto auto_off
        && String.equal capacity capacity_off
        && String.equal disabled disabled_off
        && (not (occ_off auto))
        && (not (occ_off capacity))
        && String.is_substring capacity ~substring:"wg_capacity=65536"
        && occ_off disabled
    | _ -> false)
