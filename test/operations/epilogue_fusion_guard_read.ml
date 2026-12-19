open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule

let node = node_factory ~first_id:2621000 ~dims:[| 2 |] ()

let epilogue_program ~name ~prefix ~materialized ~consumer =
  let frag = node (prefix ^ "fragment") and acc = node (prefix ^ "acc") in
  let out = node (prefix ^ "out") and observed = node (prefix ^ "observed") in
  Tn.update_memory_mode frag Tn.Never_virtual (Site "2621:test-fragment");
  Tn.update_memory_mode acc Tn.Never_virtual (Site "2621:test-acc");
  List.iter [ out; observed ] ~f:materialize;
  let i = sym () and k = sym () and lane = sym () and s = sym () and t = sym () in
  let reduce =
    loop_n i 2 (loop_n k 3 (set frag [| iter i |] (add (get frag [| iter i |]) (tag i k))))
  in
  let store = loop_n s 2 (set acc [| iter s |] (get frag [| iter s |])) in
  let tail = loop_n t 2 (set out [| iter t |] (mul (c 2.) (get acc [| iter t |]))) in
  let later = consumer ~acc ~out ~observed in
  let llc store = seq (zero frag) (seq (seq reduce store) (seq tail later)) in
  let materialized = if materialized then [ acc ] else [] in
  let opt =
    optimize_scoped ~materialized ~name ~raw:(llc store)
      (llc (loop_n ~axis:LL.Workgroup lane 1 store))
  in
  (* Supply the lane-0 store-back and fragment membership that Tensorize normally supplies. *)
  ({ opt with masked_fragments = Set.singleton (module Tn) frag }, acc, out, observed)

let program ~name ~read_acc ~materialized =
  let g = sym () in
  let opt, acc, out, observed =
    epilogue_program ~name ~prefix:"" ~materialized ~consumer:(fun ~acc ~out ~observed ->
        let guard_node, limit = if read_acc then (acc, 20.) else (out, 40.) in
        (* The reduction yields 6 and 36, so the guard must take both branches. Only the condition
           reads the accumulator. *)
        loop_n g 2
          (seq
             (set observed [| iter g |] (ramp (-10.) g))
             (if_
                (cmp_at Ops.single Ops.Cmplt (c limit) (get guard_node [| iter g |]))
                (set observed [| iter g |] (ramp 10. g)))))
  in
  (opt, acc, [ out; observed ])

let fuse ~shared acc opt = Sched.apply [ Sched.Fuse_epilogue { target = acc; shared } ] opt
let run ~name opt read = Array.concat (execute ~name opt ~seed:[] ~read)

let () =
  let name = "epf_guard_materialized" in
  let opt, _, read = program ~name ~read_acc:true ~materialized:true in
  let want = run ~name opt read in
  p_all2 "materialized run takes both branches and computes the tail" want [| 12.; 72.; -10.; 11. |]
    ~f:Float.equal;
  List.iter [ false; true ] ~f:(fun shared ->
      let name = Printf.sprintf "epf_guard_read_%b" shared in
      let opt, acc, read = program ~name ~read_acc:true ~materialized:false in
      let refusal =
        match fuse ~shared acc opt with
        | _ -> false
        | exception Invalid_argument msg ->
            Stdio.eprintf "%s (not part of the golden)\n%!" msg;
            String.is_substring msg ~substring:"the tail is not the sole consumer"
      in
      pf "shared=%b: a later guard reading the accumulator refuses fusion" shared refusal;
      let name = Printf.sprintf "epf_guard_control_%b" shared in
      let control, acc, read_control = program ~name ~read_acc:false ~materialized:false in
      let fused = fuse ~shared acc control in
      pf "shared=%b: the guard reading the tail output allows the requested placement" shared
        (Bool.equal shared (Set.mem fused.LL.workgroup_shared acc));
      pf_all2 "shared=%b: fused control matches the materialized run" shared
        (run ~name fused read_control) want ~f:Float.equal;
      let name = Printf.sprintf "epf_guard_fallback_%b" shared in
      pf_all2 "shared=%b: unfused guard and tail match the materialized run" shared
        (run ~name opt read) want ~f:Float.equal)

(* The sole-consumer check's predicate is [Low_level.code_mentions_tn ~merge_buffer:true]: pin the
   two mentions it must see that a hand-rolled walk can miss — the #2621 read in a guard's condition
   only, and a merge-buffer read — and that [~merge_buffer] is the only difference between the
   pair's two settings: [false] does not count that merge-buffer read, statement or scalar. *)
let () =
  let acc = node "mention_acc" and other = node "mention_other" in
  let g = sym () in
  let guard_only =
    loop_n g 2
      (if_
         (cmp_at Ops.single Ops.Cmplt (c 20.) (get acc [| iter g |]))
         (set other [| iter g |] (c 1.)))
  in
  let merge_leaf = LL.Get_merge_buffer (acc, [| iter g |]) in
  let merge_read = loop_n g 2 (set other [| iter g |] merge_leaf) in
  let merge_scalar = add (c 1.) merge_leaf in
  p "code_mentions_tn ~merge_buffer:true sees a read in a guard's condition only"
    (LL.code_mentions_tn ~merge_buffer:true acc guard_only);
  p "code_mentions_tn ~merge_buffer:false sees that read too"
    (LL.code_mentions_tn ~merge_buffer:false acc guard_only);
  p "code_mentions_tn ~merge_buffer:true counts a merge-buffer read"
    (LL.code_mentions_tn ~merge_buffer:true acc merge_read);
  p "code_mentions_tn ~merge_buffer:false does not count that merge-buffer read"
    (not (LL.code_mentions_tn ~merge_buffer:false acc merge_read));
  p "scalar_mentions_tn ~merge_buffer:true counts a merge-buffer read"
    (LL.scalar_mentions_tn ~merge_buffer:true acc merge_scalar);
  p "scalar_mentions_tn ~merge_buffer:false does not count it"
    (not (LL.scalar_mentions_tn ~merge_buffer:false acc merge_scalar))

(* gh-ocannl-2870: end-to-end [Fuse_epilogue] refusal and executed/interpreted parity when a later
   statement reads the merge buffer. The refusal on [Get_merge_buffer (acc, ...)] is conservative
   today because the merge buffer is separate [Copy]-filled storage, not [acc]'s own cells; the
   executed and interpreted runs pin both the protected program and [Ll_test.interpret]'s
   [~merge_inputs] against a real backend merge buffer. *)
let merge_program ~name ~read_acc ~materialized =
  let other_src = node "mother_src" in
  materialize other_src;
  let g = sym () in
  let opt, acc, out, observed =
    epilogue_program ~name ~prefix:"m" ~materialized ~consumer:(fun ~acc ~out:_ ~observed ->
        let merge_src = if read_acc then acc else other_src in
        loop_n g 2 (set observed [| iter g |] (LL.Get_merge_buffer (merge_src, [| iter g |]))))
  in
  let merge_src = if read_acc then acc else other_src in
  (opt, acc, merge_src, out, observed)

let run_merge ~name ~src merge_vals opt read =
  with_merge_buffer_ctx ~src merge_vals (fun ctx ->
      Array.concat (execute ~ctx ~name opt ~seed:[] ~read))

let interp_merge ~src merge_vals (opt : LL.optimized) read =
  let memory = interp_memory [] in
  interpret ~merge_inputs:[ (src, merge_vals) ] memory (scalar_fallbacks opt.LL.llc);
  Array.concat (List.map read ~f:(fun tn -> Array.copy (Hashtbl.find_exn memory tn)))

let () =
  (* Differs from [acc]'s own [6.; 36.] in every cell. *)
  let merge_vals = [| 30.; 5. |] and acc_vals = [| 6.; 36. |] in
  let want_all = [| 6.; 36.; 12.; 72.; 30.; 5. |] in
  let want = [| 12.; 72.; 30.; 5. |] in
  let name = "epf_merge_materialized" in
  let opt, acc, src, out, observed = merge_program ~name ~read_acc:true ~materialized:true in
  let got_all = run_merge ~name ~src merge_vals opt [ acc; out; observed ] in
  p_all2 "merge-read materialized run writes acc and reads the merge buffer separately" got_all
    want_all ~f:Float.equal;
  p_all2 "merge-read interpreter matches the materialized backend run"
    (interp_merge ~src merge_vals opt [ acc; out; observed ])
    want_all ~f:Float.equal;
  List.iter [ false; true ] ~f:(fun shared ->
      let name = Printf.sprintf "epf_merge_read_%b" shared in
      let opt, acc, src, out, observed = merge_program ~name ~read_acc:true ~materialized:false in
      let read = [ out; observed ] in
      let refusal, result =
        match fuse ~shared acc opt with
        | fused -> (false, fused)
        | exception Invalid_argument msg ->
            Stdio.eprintf "%s (not part of the golden)\n%!" msg;
            (String.is_substring msg ~substring:"the tail is not the sole consumer", opt)
      in
      pf "shared=%b: a later merge-buffer read of the accumulator refuses fusion" shared refusal;
      let fallback_name = Printf.sprintf "epf_merge_fallback_%b" shared in
      pf_all2 "shared=%b: unfused merge-read program matches the materialized run" shared
        (run_merge ~name:fallback_name ~src merge_vals result read)
        want ~f:Float.equal;
      pf_all2 "shared=%b: unfused merge-read interpreter matches the materialized run" shared
        (interp_merge ~src merge_vals result read)
        want ~f:Float.equal;
      let swapped_name = Printf.sprintf "epf_merge_swapped_%b" shared in
      pf_all2
        "shared=%b: negative control: swapping merge values for acc's own changes every observed \
         cell (executed)"
        shared (run_merge ~name:swapped_name ~src acc_vals opt [ observed ]) merge_vals
        ~f:(fun x y -> Float.(x <> y));
      pf_all2
        "shared=%b: negative control: swapping merge values for acc's own changes every observed \
         cell (interpreted)"
        shared (interp_merge ~src acc_vals opt [ observed ]) merge_vals ~f:(fun x y ->
          Float.(x <> y));
      let control_name = Printf.sprintf "epf_merge_control_%b" shared in
      let control, acc, src, out, observed =
        merge_program ~name:control_name ~read_acc:false ~materialized:false
      in
      let read_control = [ out; observed ] in
      let fused = fuse ~shared acc control in
      pf "shared=%b: a later merge-buffer read of another node allows the requested placement"
        shared
        (Bool.equal shared (Set.mem fused.LL.workgroup_shared acc));
      pf_all2 "shared=%b: fused merge-read control matches the materialized run" shared
        (run_merge ~name:control_name ~src merge_vals fused read_control)
        want ~f:Float.equal;
      pf_all2 "shared=%b: fused merge-read control interpreter matches the materialized run" shared
        (interp_merge ~src merge_vals fused read_control)
        want ~f:Float.equal);
  (* Duplicated reduction-loop binder with a [Scan_loop] write in the second unrolled copy: execute
     both unfused and fused routines on the active backend to pin that [after_loop] places the tail
     after the [Scan_loop] sibling rather than the earlier plain [Set]. *)
  let acc = node "dup_scan_acc" and out = node "dup_scan_out" in
  List.iter [ acc; out ] ~f:materialize;
  let i = sym () and p = sym () and k = sym () and s = sym () and t = sym () in
  let scan_write = scan ~upto:0 s ~carried:[] (set acc [| iter i |] (add (c 20.) (embed i))) in
  let body =
    seq
      (if_ (eq (embed p) (c 0.)) (set acc [| iter i |] (add (c 10.) (add (embed i) (embed k)))))
      (if_ (eq (embed p) (c 1.)) scan_write)
  in
  let llc =
    seq
      (loop_n i 2 (loop_n p 2 (loop_n k 2 body)))
      (loop_n t 2 (set out [| iter t |] (add (get acc [| iter t |]) (c 1.))))
  in
  let unfused_opt = optimize ~name:"epf_dup_scan_unfused" llc in
  let fused_opt =
    Sched.apply
      [
        Sched.Unroll { axis = p; materialize = true };
        Sched.Fuse_epilogue { target = acc; shared = false };
      ]
      (optimize ~name:"epf_dup_scan_fused" llc)
  in
  let want_scan = run ~name:"epf_dup_scan_unfused" unfused_opt [ out ] in
  let got_scan = run ~name:"epf_dup_scan_fused" fused_opt [ out ] in
  p_all2 "duplicated binder (Set then Scan_loop): unfused run computes [21, 22]" want_scan
    [| 21.; 22. |] ~f:Float.equal;
  p_all2 "duplicated binder (Set then Scan_loop): fused run matches the unfused run" got_scan
    want_scan ~f:Float.equal
