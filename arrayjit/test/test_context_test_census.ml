(* ahrefs/ocannl#2893: census-balance claims for [Context_test], the package-safe helper beside
   [arrayjit.ll_builders] that [arrayjit/test/] tests link without [ocannl]. *)

open Base
open Verdict.Claims
module B = Ll_builders
module LL = Ir.Low_level
module Ops = Ir.Ops

exception Probe_abort

let optimize ~requests ~name llc =
  LL.optimize
    (B.admit ~requests (LL.empty_optimize_ctx ()))
    ~unoptim_ll_source:None ~ll_source:None ~name [] llc

let build_add_one ~first_id ~name =
  let node = B.node_factory ~prec:Ops.single ~first_id ~dims:[| 4 |] () in
  let x = node (name ^ "_x") and out = node (name ^ "_out") in
  let i = B.sym () in
  let ix = [| B.iter i |] in
  let llc = B.loop_n i 4 (B.set out ix (B.add (B.get x ix) (B.c 1.))) in
  let opt = optimize ~requests:(B.stored x @ B.stored out) ~name llc in
  (x, out, opt)

let record_delta tag (d : Context_test.census_delta) =
  Stdio.eprintf "Context_test/%s (not part of the golden): created=%d released=%d\n%!" tag d.created
    d.released;
  (tag, d)

let () =
  let x, out, opt = build_add_one ~first_id:289300 ~name:"ct_add_one" in
  let x_vals = [| 10.; 20.; 30.; 40. |] in
  let prefill = [| -1.; -1.; -1.; -1. |] in
  let want_x = [| 11.; 21.; 31.; 41. |] in
  let _, d_cpu_ok =
    Context_test.census_delta (fun () ->
        Context_test.with_cpu_root (fun root -> Context.backend_name root))
  in
  let exn_cpu, d_cpu_raise =
    Context_test.census_delta_exn (fun () ->
        Context_test.with_cpu_root (fun _root -> raise Probe_abort))
  in
  let _, d_auto_ok =
    Context_test.census_delta (fun () ->
        Context_test.with_auto_root (fun root -> Context.backend_name root))
  in
  let exn_auto, d_auto_raise =
    Context_test.census_delta_exn (fun () ->
        Context_test.with_auto_root (fun _root -> raise Probe_abort))
  in
  let got_linked, d_linked_ok =
    Context_test.census_delta (fun () ->
        Context_test.with_linked_lowered (Context.lowering_as_written ~name:"ct_linked_ok" opt)
          (fun current routine ->
            current := Context.set_values !current x x_vals;
            current := Context.set_values !current out prefill;
            current := Context.run !current routine;
            Context.get_values !current out))
  in
  let exn_linked, d_linked_raise =
    Context_test.census_delta_exn (fun () ->
        Context_test.with_linked_lowered (Context.lowering_as_written ~name:"ct_linked_raise" opt)
          (fun current _routine ->
            current := Context.set_values !current x x_vals;
            current := Context.set_values !current out prefill;
            raise Probe_abort))
  in
  let got_run, d_run_ok =
    Context_test.census_delta (fun () ->
        Context_test.run_lowered
          ~seed:[ (x, x_vals); (out, prefill) ]
          ~read:[ out ]
          (Context.lowering_as_written ~name:"ct_run_ok" opt))
  in
  let exn_run, d_run_raise =
    Context_test.census_delta_exn (fun () ->
        Ir.Resource_fault_injection.with_callback
          (fun pt ->
            if
              Ir.Resource_fault_injection.equal_point pt
                Ir.Resource_fault_injection.To_host_before_copy
            then raise Probe_abort)
          ~f:(fun () ->
            Context_test.run_lowered
              ~seed:[ (x, x_vals); (out, prefill) ]
              ~read:[ out ]
              (Context.lowering_as_written ~name:"ct_run_raise" opt)))
  in
  let calls =
    [
      record_delta "with_cpu_root/return" d_cpu_ok;
      record_delta "with_cpu_root/raise" d_cpu_raise;
      record_delta "with_auto_root/return" d_auto_ok;
      record_delta "with_auto_root/raise" d_auto_raise;
      record_delta "with_linked_lowered/return" d_linked_ok;
      record_delta "with_linked_lowered/raise" d_linked_raise;
      record_delta "run_lowered/return" d_run_ok;
      record_delta "run_lowered/raise" d_run_raise;
    ]
  in
  p_all "Context_test: every call balances created and released contexts (created - released = 0)"
    calls ~f:(fun (_tag, d) -> Context_test.is_balanced d);
  p_all2 "Context_test.with_linked_lowered computes the expected values" got_linked want_x
    ~f:Float.equal;
  p_all2 "Context_test.run_lowered computes the expected values" (List.hd_exn got_run) want_x
    ~f:Float.equal;
  p_all "Context_test raising paths preserve the body exception" [ exn_cpu; exn_auto; exn_linked ]
    ~f:(function
    | Error Probe_abort -> true
    | _ -> false);
  p "Context_test.run_lowered propagates a readback failure after releasing"
    (match exn_run with Error Probe_abort -> true | _ -> false)
