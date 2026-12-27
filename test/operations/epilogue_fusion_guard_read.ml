open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule

let node = node_factory ~first_id:2621000 ~dims:[| 2 |] ()

let epilogue_program ~requests ~name ~prefix ~materialized ~consumer =
  let frag = node (prefix ^ "fragment") and acc = node (prefix ^ "acc") in
  let out = node (prefix ^ "out") and observed = node (prefix ^ "observed") in
  let i = sym () and k = sym () and lane = sym () and s = sym () and t = sym () in
  let reduce =
    loop_n i 2 (loop_n k 3 (set frag [| iter i |] (add (get frag [| iter i |]) (tag i k))))
  in
  let store = loop_n s 2 (set acc [| iter s |] (get frag [| iter s |])) in
  let tail = loop_n t 2 (set out [| iter t |] (mul (c 2.) (get acc [| iter t |]))) in
  let later = consumer ~acc ~out ~observed in
  let llc store = seq (zero frag) (seq (seq reduce store) (seq tail later)) in
  let requests = if materialized then requests @ stored acc else requests in
  let opt =
    optimize_scoped
      ~requests:(requests @ stored out @ stored observed)
      ~never_virtual:[ frag; acc ] ~name ~raw:(llc store)
      (llc (loop_n ~axis:LL.Workgroup lane 1 store))
  in
  (* Supply the lane-0 store-back and fragment membership that Tensorize normally supplies. *)
  ({ opt with masked_fragments = Set.singleton (module Tn) frag }, acc, out, observed)

let program ~name ~read_acc ~materialized =
  let g = sym () in
  let opt, acc, out, observed =
    epilogue_program ~requests:[] ~name ~prefix:"" ~materialized
      ~consumer:(fun ~acc ~out ~observed ->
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
  let merge_leaf = LL.Get_merge_buffer (acc, Idx.Index_vec.singleton (iter g)) in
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
  let g = sym () in
  let opt, acc, out, observed =
    epilogue_program ~requests:(stored other_src) ~name ~prefix:"m" ~materialized
      ~consumer:(fun ~acc ~out:_ ~observed ->
        let merge_src = if read_acc then acc else other_src in
        loop_n g 2
          (set observed
             [| iter g |]
             (LL.Get_merge_buffer (merge_src, Idx.Index_vec.singleton (iter g)))))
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
  (* gh-ocannl-2951: plain-site enclosing-loop cross-iteration dependence on the active backend.
     Three executed counterexamples against the unfused run: (1) Leaf [Zero_out] before plain [Set],
     (2) Leaf [Scan_loop] before plain [Set], (3) After duplicated reduction binder whose second
     unrolled copy writes [d[0]] via [Scan_loop]. Each pins the unfused closed form, classified
     [Illegal_schedule] refusal naming the enclosing loop, witness/[can_fuse_epilogue] agreement,
     and that running the candidate (or unfused fallback on refusal) preserves every output cell. *)
  let check_plain_dependence ~label ~prefix ~enclosing_loop ?pre_sched ~d ~out ~llc ~want_unfused ()
      =
    let seed = [ (d, [| -99.; -98. |]); (out, [| -500.; -499. |]) ] in
    let run_seeded ~name opt = Array.concat (execute ~name opt ~seed ~read:[ out ]) in
    let unfused_opt =
      optimize_scoped
        ~requests:(Ll_test.stored d @ Ll_test.stored out)
        ~materialized:[ d; out ] ~name:(prefix ^ "_unfused") ~raw:llc llc
    in
    let unfused_vals = run_seeded ~name:(prefix ^ "_unfused") unfused_opt in
    p_all2 (label ^ ": unfused run matches closed form") unfused_vals want_unfused ~f:Float.equal;
    let base_opt =
      match pre_sched with
      | None -> unfused_opt
      | Some ops -> (
          let pre_opt =
            optimize_scoped
              ~requests:(Ll_test.stored d @ Ll_test.stored out)
              ~materialized:[ d; out ] ~name:(prefix ^ "_pre") ~raw:llc llc
          in
          match Sched.apply_classified ops pre_opt with
          | Ok pre_applied ->
              p (label ^ ": pre-schedule succeeds") true;
              p_all2
                (label ^ ": pre-schedule preserves unfused values")
                (run_seeded ~name:(prefix ^ "_pre") pre_applied)
                want_unfused ~f:Float.equal;
              pre_applied
          | Error cause ->
              Stdio.eprintf "%s pre-schedule unexpected error: %s (not part of the golden)\n%!"
                label
                (Ir.Schedule_outcome.detail_of_cause cause);
              p (label ^ ": pre-schedule succeeds") false;
              unfused_opt)
    in
    let probe_opt =
      match pre_sched with
      | None ->
          optimize_scoped
            ~requests:(Ll_test.stored d @ Ll_test.stored out)
            ~materialized:[ d; out ] ~name:(prefix ^ "_fused") ~raw:llc llc
      | Some _ -> base_opt
    in
    let res =
      Sched.apply_classified [ Sched.Fuse_epilogue { target = d; shared = false } ] probe_opt
    in
    let refused =
      match res with
      | Error (Ir.Schedule_outcome.Illegal_schedule { detail; _ }) ->
          Stdio.eprintf "%s: %s (not part of the golden)\n%!" label detail;
          String.is_substring detail ~substring:"Schedule.Fuse_epilogue"
          && String.is_substring detail
               ~substring:("enclosing loop " ^ Ir.Indexing.symbol_ident enclosing_loop)
      | Error cause ->
          Stdio.eprintf "%s unexpected non-Illegal_schedule cause: %s (not part of the golden)\n%!"
            label
            (Ir.Schedule_outcome.detail_of_cause cause);
          false
      | Ok _ -> false
    in
    p (label ^ ": Fuse_epilogue refuses classified naming enclosing loop") refused;
    p
      (label ^ ": witness and can_fuse_epilogue agree")
      (Option.is_some (Sched.fuse_epilogue_witness ~target:d base_opt)
      && not (Sched.can_fuse_epilogue ~target:d base_opt));
    let cand_opt =
      match res with
      | Ok fused -> fused
      | Error _ -> (
          match pre_sched with
          | None ->
              optimize_scoped
                ~requests:(Ll_test.stored d @ Ll_test.stored out)
                ~materialized:[ d; out ] ~name:(prefix ^ "_cand") ~raw:llc llc
          | Some _ -> base_opt)
    in
    p_all2
      (label ^ ": attempted fusion preserves unfused values")
      (run_seeded ~name:(prefix ^ "_cand") cand_opt)
      unfused_vals ~f:Float.equal
  in
  (* Counterexample 1: Leaf Zero_out before plain Set under a 2-trip enclosing loop. *)
  let d1 = node "p2951_zero_d" and out1 = node "p2951_zero_out" in
  let x1 = sym () and t1 = sym () in
  let llc1 =
    seq
      (loop_n x1 2 (seq (zero d1) (set d1 [| iter x1 |] (tick x1))))
      (loop_n t1 2 (set out1 [| iter t1 |] (add (get d1 [| iter t1 |]) (c 10.))))
  in
  check_plain_dependence ~label:"plain Leaf earlier Zero_out" ~prefix:"epf2951_zero"
    ~enclosing_loop:x1 ~d:d1 ~out:out1 ~llc:llc1 ~want_unfused:[| 10.; 12. |] ();
  (* Counterexample 2: Leaf Scan_loop writing d[0] before plain Set under a 2-trip enclosing
     loop. *)
  let d2 = node "p2951_scan_d" and out2 = node "p2951_scan_out" in
  let x2 = sym () and s2 = sym () and t2 = sym () in
  let llc2 =
    seq
      (loop_n x2 2
         (seq
            (scan ~upto:0 s2 ~carried:[] (set d2 [| fixed 0 |] (add (c 7.) (embed x2))))
            (set d2 [| iter x2 |] (tick x2))))
      (loop_n t2 2 (set out2 [| iter t2 |] (add (get d2 [| iter t2 |]) (c 10.))))
  in
  check_plain_dependence ~label:"plain Leaf earlier Scan_loop" ~prefix:"epf2951_scan"
    ~enclosing_loop:x2 ~d:d2 ~out:out2 ~llc:llc2 ~want_unfused:[| 18.; 12. |] ();
  (* Counterexample 3: After duplicated reduction binder (via materializing Unroll) whose second
     copy writes d[0] via Scan_loop; both producers vary with i and k. *)
  let d3 = node "p2951_dup_d" and out3 = node "p2951_dup_out" in
  let i3 = sym () and p3 = sym () and k3 = sym () and s3 = sym () and t3 = sym () in
  let body3 =
    seq
      (if_
         (eq (embed p3) (c 0.))
         (set d3 [| iter i3 |] (add (c 9.) (add (embed i3) (mul (c 2.) (embed k3))))))
      (if_
         (eq (embed p3) (c 1.))
         (scan ~upto:0 s3 ~carried:[]
            (set d3 [| fixed 0 |] (add (c 18.) (add (embed i3) (mul (c 2.) (embed k3)))))))
  in
  let llc3 =
    seq
      (loop_n i3 2 (loop_n p3 2 (loop_n k3 2 body3)))
      (loop_n t3 2 (set out3 [| iter t3 |] (add (get d3 [| iter t3 |]) (c 1.))))
  in
  check_plain_dependence ~label:"plain After duplicated reduction binder Scan_loop"
    ~prefix:"epf2951_dup" ~enclosing_loop:i3
    ~pre_sched:[ Sched.Unroll { axis = p3; materialize = true } ]
    ~d:d3 ~out:out3 ~llc:llc3 ~want_unfused:[| 22.; 13. |] ()
