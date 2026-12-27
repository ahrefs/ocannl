(* ahrefs/ocannl#2893: per-family context census-balance claims for every [test/support/] helper
   family that creates contexts ([Scripted_search], [Ll_test], [Exact_sums], [Wait_wedge_fixture]).
   [Context_test] is pinned separately in [arrayjit/test/test_context_test_census.ml] under [-p
   arrayjit]. [Fissioned_chain] and [Shape_test] create no contexts.

   Each family asserts a two-sided balance claim ([created > 0 && created - released = 0]) over a
   non-empty set of calls covering normal returns and raising paths. The lazily shared
   [Ll_test.base_ctx] lives for the process by design and is counted once before per-call checks. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module Ops = Ir.Ops
module Tn = Ir.Tnode
module FI = Ir.Resource_fault_injection

exception Probe_abort

let record_delta family tag (d : Context_test.census_delta) =
  Stdio.eprintf "%s/%s (not part of the golden): created=%d released=%d\n%!" family tag d.created
    d.released;
  (tag, d)

let balanced_claim family calls =
  p_all (family ^ ": every call balances created and released contexts (created - released = 0)")
    calls ~f:(fun (_tag, d) -> Context_test.is_balanced d)

let () =
  (* === 1. Ll_test family === *)
  let _, d_base_first =
    Context_test.census_delta (fun () -> ignore (Lazy.force Ll_test.base_ctx))
  in
  Stdio.eprintf "Ll_test/base_ctx_first (not part of the golden): created=%d released=%d\n%!"
    d_base_first.created d_base_first.released;
  let _, d_base_second =
    Context_test.census_delta (fun () -> ignore (Lazy.force Ll_test.base_ctx))
  in
  p "Ll_test.base_ctx: first force creates exactly one process-lifetime root"
    (d_base_first.created = 1 && d_base_first.released = 0);
  p "Ll_test.base_ctx: later force creates no additional context"
    (d_base_second.created = 0 && d_base_second.released = 0);

  let _, d_cuda_cc = Context_test.census_delta (fun () -> Ll_test.cuda_compute_capabilities ()) in
  let _, d_advertised =
    Context_test.census_delta (fun () ->
        Ll_test.advertised ~backend_name:"cc" ~a_prec:Ops.single ~b_prec:Ops.single
          ~d_prec:Ops.single ())
  in

  let _, cap_comp = Wait_wedge_fixture.small () in
  let _, d_cap_ok =
    Context_test.census_delta (fun () -> Ll_test.captured_lowering ~name:"hcc_cap_ok" cap_comp)
  in
  let r_cap_raise, d_cap_raise =
    Context_test.census_delta_exn (fun () ->
        Ll_test.captured_lowering
          (Ir.Assignments.comp ~embedded:(Set.empty (module Tn)) Ir.Assignments.Noop))
  in

  let node = Ll_test.node_factory ~prec:Ops.single ~first_id:2893100 ~dims:[| 4 |] () in
  let x = node "hcc_x" and out = node "hcc_out" and virt = node "hcc_virt" in
  let i = Ll_test.sym () in
  let ix = [| Ll_test.iter i |] in
  let llc =
    Ll_test.loop_n i 4 (Ll_test.set out ix (Ll_test.add (Ll_test.get x ix) (Ll_test.c 2.)))
  in
  let opt =
    Ll_test.optimize
      ~requests:(Ll_test.inlined virt @ Ll_test.stored out)
      ~materialized:[ x; out ] ~name:"hcc_exec" llc
  in
  let x_vals = [| 1.; 2.; 3.; 4. |] in
  let _, d_exec_ok =
    Context_test.census_delta (fun () ->
        Ll_test.execute ~name:"hcc_exec_ok" opt ~seed:[ (x, x_vals) ] ~read:[ out ])
  in
  let r_exec_raise, d_exec_raise =
    Context_test.census_delta_exn (fun () ->
        Ll_test.execute ~name:"hcc_exec_raise" opt ~seed:[ (x, x_vals) ] ~read:[ virt ])
  in
  let _, d_census_ok =
    Context_test.census_delta (fun () ->
        Ll_test.execute_with_census ~name:"hcc_census_ok" opt ~seed:[ (x, x_vals) ] ~read:[ out ])
  in
  let r_census_raise, d_census_raise =
    Context_test.census_delta_exn (fun () ->
        Ll_test.execute_with_census ~name:"hcc_census_raise" opt
          ~seed:[ (x, x_vals) ]
          ~read:[ virt ])
  in
  let _, d_opt_exec_ok =
    Context_test.census_delta (fun () ->
        Ll_test.optimize_and_execute
          ~requests:(Ll_test.inlined virt @ Ll_test.stored out)
          ~materialized:[ x; out ] ~name:"hcc_opt_exec_ok" llc
          ~seed:[ (x, x_vals) ]
          ~read:[ out ])
  in

  let fp8_node = Ll_test.node_factory ~prec:Ops.fp8 ~first_id:2893150 ~dims:[| 4 |] () in
  let fp8_out = fp8_node "hcc_fp8_out" in
  let j = Ll_test.sym () in
  let jx = [| Ll_test.iter j |] in
  let fp8_code = Ll_test.loop_n j 4 (Ll_test.set fp8_out jx (Ll_test.get fp8_out jx)) in
  let _, d_fp8_ok =
    Context_test.census_delta (fun () ->
        Ll_test.execute_fp8 ~name:"hcc_fp8_ok" ~raw:fp8_code ~out:fp8_out
          ~requests:(Ll_test.stored fp8_out) ~initial:[| 0x3c; 0x40; 0x42; 0x44 |] fp8_code)
  in
  let r_fp8_raise, d_fp8_raise =
    Context_test.census_delta_exn (fun () ->
        FI.with_callback
          (fun pt -> if FI.equal_point pt FI.From_host_before_copy then raise Probe_abort)
          ~f:(fun () ->
            Ll_test.execute_fp8 ~name:"hcc_fp8_raise" ~raw:fp8_code ~out:fp8_out
              ~requests:(Ll_test.stored fp8_out) ~initial:[| 0x3c; 0x40; 0x42; 0x44 |] fp8_code))
  in

  let msrc = node "hcc_msrc" and mout = node "hcc_mout" in
  let k = Ll_test.sym () in
  let mllc =
    Ll_test.loop_n k 4
      (Ll_test.set_at mout (Ll_test.iter k)
         (LL.Get_merge_buffer (msrc, Ir.Indexing.Index_vec.singleton (Ll_test.iter k))))
  in
  let mopt =
    Ll_test.optimize
      ~requests:((msrc, Ir.Tnode.Materialize) :: Ll_test.stored mout)
      ~materialized:[ mout ] ~name:"hcc_merge" mllc
  in
  let _, d_merge_ok =
    Context_test.census_delta (fun () ->
        Ll_test.with_merge_buffer_ctx ~src:msrc x_vals (fun ctx ->
            Ll_test.execute ~ctx ~name:"hcc_merge_ok" mopt ~seed:[] ~read:[ mout ]))
  in
  let r_merge_raise, d_merge_raise =
    Context_test.census_delta_exn (fun () ->
        Ll_test.with_merge_buffer_ctx ~src:msrc x_vals (fun _ctx -> raise Probe_abort))
  in
  let merge_src_release_hits = ref 0 in
  let r_merge_src_fail, d_merge_src_fail =
    Context_test.census_delta_exn (fun () ->
        FI.with_callback
          (fun pt ->
            if FI.equal_point pt FI.Finalize_before_await then (
              Int.incr merge_src_release_hits;
              if !merge_src_release_hits = 1 then raise Probe_abort))
          ~f:(fun () -> Ll_test.with_merge_buffer_ctx ~src:msrc x_vals (fun _ctx -> ())))
  in
  Stdio.eprintf
    "Ll_test/merge_buffer_ctx_src_release_fail (not part of the golden): hits=%d created=%d \
     released=%d\n\
     %!"
    !merge_src_release_hits d_merge_src_fail.created d_merge_src_fail.released;

  let lf_out = node "hcc_lf_out" and lf_undecided = node "hcc_lf_undecided" in
  let l = Ll_test.sym () in
  let lf_llc = Ll_test.loop_n l 4 (Ll_test.set_at lf_out (Ll_test.iter l) (Ll_test.c 3.)) in
  let lf_opt = Ll_test.optimize ~materialized:[ lf_out ] ~name:"hcc_lf" lf_llc in
  let _, d_lf_ok =
    Context_test.census_delta (fun () ->
        let (ctx, _routine), _ =
          Ll_test.link_finalized ~placements:[ lf_out ] ~name:"hcc_lf_ok" lf_opt
        in
        Context.release ctx)
  in
  let r_lf_raise, d_lf_raise =
    Context_test.census_delta_exn (fun () ->
        Ll_test.link_finalized ~placements:[ lf_undecided ] ~name:"hcc_lf_raise" lf_opt)
  in

  balanced_claim "Ll_test"
    [
      record_delta "Ll_test" "cuda_compute_capabilities" d_cuda_cc;
      record_delta "Ll_test" "advertised" d_advertised;
      record_delta "Ll_test" "captured_lowering/return" d_cap_ok;
      record_delta "Ll_test" "captured_lowering/raise" d_cap_raise;
      record_delta "Ll_test" "execute/return" d_exec_ok;
      record_delta "Ll_test" "execute/raise" d_exec_raise;
      record_delta "Ll_test" "execute_with_census/return" d_census_ok;
      record_delta "Ll_test" "execute_with_census/raise" d_census_raise;
      record_delta "Ll_test" "optimize_and_execute/return" d_opt_exec_ok;
      record_delta "Ll_test" "execute_fp8/return" d_fp8_ok;
      record_delta "Ll_test" "execute_fp8/raise" d_fp8_raise;
      record_delta "Ll_test" "with_merge_buffer_ctx/return" d_merge_ok;
      record_delta "Ll_test" "with_merge_buffer_ctx/raise" d_merge_raise;
      record_delta "Ll_test" "link_finalized/return" d_lf_ok;
      record_delta "Ll_test" "link_finalized/raise" d_lf_raise;
    ];
  p "Ll_test.merge_buffer_ctx releases dst independently when source release raises"
    (match r_merge_src_fail with
    | Error Probe_abort ->
        !merge_src_release_hits = 2 && d_merge_src_fail.created = 2 && d_merge_src_fail.released = 1
    | _ -> false);

  (* === 2. Scripted_search family === *)
  let ss_y, ss_comp = Wait_wedge_fixture.small () in
  let%op ss_uncompiled = ss_y + ss_y in
  let _, d_ss_root_ok =
    Context_test.census_delta (fun () ->
        Scripted_search.with_root (fun root -> Context.backend_name root))
  in
  let r_ss_root_raise, d_ss_root_raise =
    Context_test.census_delta_exn (fun () ->
        Scripted_search.with_root (fun _root -> raise Probe_abort))
  in
  let _, d_ss_untuned_ok =
    Context_test.census_delta (fun () -> Scripted_search.untuned ss_y ss_comp)
  in
  let r_ss_untuned_raise, d_ss_untuned_raise =
    Context_test.census_delta_exn (fun () -> Scripted_search.untuned ss_uncompiled ss_comp)
  in
  let _, d_ss_search_no_out =
    Context_test.census_delta (fun () ->
        Scripted_search.search ~beam_width:1 ~rounds:0 ~log:false ~progress:false
          ~tag:"hcc_search_no_out"
          ~measure:(fun _ -> 1.0)
          ss_comp)
  in
  let _, d_ss_search_out =
    Context_test.census_delta (fun () ->
        Scripted_search.search ~beam_width:1 ~rounds:0 ~log:false ~progress:false ~output:ss_y
          ~tag:"hcc_search_out"
          ~measure:(fun _ -> 1.0)
          ss_comp)
  in
  let r_ss_search_raise, d_ss_search_raise =
    Context_test.census_delta_exn (fun () ->
        Scripted_search.search ~beam_width:1 ~rounds:0 ~log:false ~progress:false
          ~tag:"hcc_search_raise"
          ~measure:(fun _ -> raise Probe_abort)
          ss_comp)
  in
  let r_ss_search_out_raise, d_ss_search_out_raise =
    Context_test.census_delta_exn (fun () ->
        Scripted_search.search ~beam_width:1 ~rounds:0 ~log:false ~progress:false
          ~output:ss_uncompiled ~tag:"hcc_search_out_raise"
          ~measure:(fun _ -> 1.0)
          ss_comp)
  in
  balanced_claim "Scripted_search"
    [
      record_delta "Scripted_search" "with_root/return" d_ss_root_ok;
      record_delta "Scripted_search" "with_root/raise" d_ss_root_raise;
      record_delta "Scripted_search" "untuned/return" d_ss_untuned_ok;
      record_delta "Scripted_search" "untuned/raise" d_ss_untuned_raise;
      record_delta "Scripted_search" "search/no_output" d_ss_search_no_out;
      record_delta "Scripted_search" "search/with_output" d_ss_search_out;
      record_delta "Scripted_search" "search/raise_in_measure" d_ss_search_raise;
      record_delta "Scripted_search" "search/raise_in_output" d_ss_search_out_raise;
    ];

  (* === 3. Exact_sums family === *)
  let es_x = [| 1.; 2. |] and es_w = [| 3.; 4. |] in
  let run_exact fn label =
    fn label ~dims:[| 2 |] ~want:[| 3.; 8. |] ~over:[| 1 |] ~x:es_x
      ~x_at:(fun o _ -> o.(0))
      ~w:es_w
      ~w_at:(fun o _ -> o.(0))
      (fun () ->
        let xt = TDSL.ndarray es_x ~output_dims:[ 2 ] () in
        let wt = TDSL.ndarray es_w ~output_dims:[ 2 ] () in
        let%op z = xt *. wt in
        z)
  in
  let _, d_es_ok =
    Context_test.census_delta (fun () -> run_exact Exact_sums.exact_sum "hcc_exact_ok")
  in
  let r_es_raise, d_es_raise =
    Context_test.census_delta_exn (fun () ->
        FI.with_callback
          (fun pt -> if FI.equal_point pt FI.Delta_pool_allocated then raise Probe_abort)
          ~f:(fun () -> run_exact Exact_sums.exact_sum_body "hcc_exact_raise"))
  in
  balanced_claim "Exact_sums"
    [
      record_delta "Exact_sums" "exact_sum/return" d_es_ok;
      record_delta "Exact_sums" "exact_sum/raise" d_es_raise;
    ];

  (* === 4. Wait_wedge_fixture family === *)
  let _, ww_comp = Wait_wedge_fixture.small () in
  let _, d_ww_ctx_ok =
    Context_test.census_delta (fun () ->
        Context_test.with_root ~make:Wait_wedge_fixture.make_ctx (fun _ -> ()))
  in
  let r_ww_ctx_raise, d_ww_ctx_raise =
    Context_test.census_delta_exn (fun () ->
        Context_test.with_root ~make:Wait_wedge_fixture.make_ctx (fun _ -> raise Probe_abort))
  in
  let _, d_ww_setup_ok =
    Context_test.census_delta (fun () ->
        Wait_wedge_fixture.with_setup ~comp:ww_comp ~with_watchdog:false (fun _ _ _ -> ()))
  in
  let r_ww_setup_raise, d_ww_setup_raise =
    Context_test.census_delta_exn (fun () ->
        Wait_wedge_fixture.with_setup ~comp:ww_comp ~with_watchdog:false (fun _ _ _ ->
            raise Probe_abort))
  in
  let _, d_ww_setup_mdev =
    Context_test.census_delta (fun () ->
        Wait_wedge_fixture.with_setup
          ~make_context:(fun () -> Context.cpu ~threads:2 ())
          ~comp:ww_comp ~with_watchdog:false
          (fun _ _ _ -> ()))
  in
  let ww_transfer_allocs = ref 0 in
  let pool_before = Ir.Alloc_census.snapshot () in
  let r_ww_transfer_raise, d_ww_transfer_raise =
    Context_test.census_delta_exn (fun () ->
        FI.with_callback
          (fun pt ->
            if FI.equal_point pt FI.Transfer_pool_allocated then (
              Int.incr ww_transfer_allocs;
              if !ww_transfer_allocs = 2 then raise Probe_abort))
          ~f:(fun () ->
            Wait_wedge_fixture.transfer_with ~comp:ww_comp ~with_watchdog:false ~cleanup:false
              ~device_copy:false ()))
  in
  let pool_after = Ir.Alloc_census.snapshot () in
  let working_alloc = pool_after.working_pools_allocated - pool_before.working_pools_allocated
  and total_alloc =
    pool_after.working_pools_allocated + pool_after.constant_pools_allocated
    - pool_before.working_pools_allocated - pool_before.constant_pools_allocated
  and pools_freed = pool_after.pools_freed - pool_before.pools_freed in
  Stdio.eprintf
    "Wait_wedge_fixture/transfer_pre_mark_raise (not part of the golden): working_alloc=%d \
     total_alloc=%d pools_freed=%d created=%d released=%d\n\
     %!"
    working_alloc total_alloc pools_freed d_ww_transfer_raise.created d_ww_transfer_raise.released;
  balanced_claim "Wait_wedge_fixture"
    [
      record_delta "Wait_wedge_fixture" "make_ctx/return" d_ww_ctx_ok;
      record_delta "Wait_wedge_fixture" "make_ctx/raise" d_ww_ctx_raise;
      record_delta "Wait_wedge_fixture" "with_setup/return" d_ww_setup_ok;
      record_delta "Wait_wedge_fixture" "with_setup/raise" d_ww_setup_raise;
      record_delta "Wait_wedge_fixture" "with_setup/multidev" d_ww_setup_mdev;
      record_delta "Wait_wedge_fixture" "transfer/pre_mark_raise" d_ww_transfer_raise;
    ];
  p "Wait_wedge_fixture.transfer pre-mark failure frees all working and constant pools"
    (working_alloc > 0 && total_alloc = pools_freed);

  let raised = function Error _ -> true | Ok _ -> false in
  let raised_probe = function Error Probe_abort -> true | _ -> false in
  let raising_controls =
    [
      ("Ll_test/captured_lowering", raised r_cap_raise);
      ("Ll_test/execute", raised r_exec_raise);
      ("Ll_test/execute_with_census", raised r_census_raise);
      ("Ll_test/execute_fp8", raised_probe r_fp8_raise);
      ("Ll_test/with_merge_buffer_ctx", raised_probe r_merge_raise);
      ("Ll_test/link_finalized", raised r_lf_raise);
      ("Scripted_search/with_root", raised_probe r_ss_root_raise);
      ("Scripted_search/untuned", raised r_ss_untuned_raise);
      ("Scripted_search/search_measure", raised_probe r_ss_search_raise);
      ("Scripted_search/search_output", raised r_ss_search_out_raise);
      ("Exact_sums/exact_sum", raised_probe r_es_raise);
      ("Wait_wedge_fixture/make_ctx", raised_probe r_ww_ctx_raise);
      ("Wait_wedge_fixture/with_setup", raised_probe r_ww_setup_raise);
      ("Wait_wedge_fixture/transfer_pre_mark", raised_probe r_ww_transfer_raise);
    ]
  in
  p_all "every raising control path actually raised" raising_controls ~f:(fun (tag, ok) ->
      if not ok then Stdio.eprintf "raising control did NOT raise: %s\n%!" tag;
      ok)
