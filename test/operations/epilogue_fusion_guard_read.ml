open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule

let node = node_factory ~first_id:2621000 ~dims:[| 2 |] ()

let program ~name ~read_acc ~materialized =
  let frag = node "fragment" and acc = node "acc" in
  let out = node "out" and observed = node "observed" in
  Tn.update_memory_mode frag Tn.Never_virtual (Site "2621:test-fragment");
  Tn.update_memory_mode acc Tn.Never_virtual (Site "2621:test-acc");
  List.iter [ out; observed ] ~f:materialize;
  let i = sym () and k = sym () and lane = sym () and s = sym () in
  let t = sym () and g = sym () in
  let reduce =
    loop_n i 2 (loop_n k 3 (set frag [| iter i |] (add (get frag [| iter i |]) (tag i k))))
  in
  let store = loop_n s 2 (set acc [| iter s |] (get frag [| iter s |])) in
  let tail = loop_n t 2 (set out [| iter t |] (mul (c 2.) (get acc [| iter t |]))) in
  let guard_node, limit = if read_acc then (acc, 20.) else (out, 40.) in
  (* The reduction yields 6 and 36, so the guard must take both branches. Only the condition reads
     the accumulator. *)
  let guard =
    loop_n g 2
      (seq
         (set observed [| iter g |] (ramp (-10.) g))
         (if_
            (cmp_at Ops.single Ops.Cmplt (c limit) (get guard_node [| iter g |]))
            (set observed [| iter g |] (ramp 10. g))))
  in
  let llc store = seq (zero frag) (seq (seq reduce store) (seq tail guard)) in
  let materialized = if materialized then [ acc ] else [] in
  let opt =
    optimize_scoped ~materialized ~name ~raw:(llc store)
      (llc (loop_n ~axis:LL.Workgroup lane 1 store))
  in
  (* Supply the lane-0 store-back and fragment membership that Tensorize normally supplies. *)
  ({ opt with masked_fragments = Set.singleton (module Tn) frag }, acc, [ out; observed ])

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

(* The sole-consumer check's predicate is [Low_level.code_mentions_tn]: pin the two mentions it must
   see that a hand-rolled walk can miss — the #2621 read in a guard's condition only, and a
   merge-buffer read, which [code_touches_tn] deliberately does not count. *)
let () =
  let acc = node "mention_acc" and other = node "mention_other" in
  let g = sym () in
  let guard_only =
    loop_n g 2
      (if_
         (cmp_at Ops.single Ops.Cmplt (c 20.) (get acc [| iter g |]))
         (set other [| iter g |] (c 1.)))
  in
  let merge_read = loop_n g 2 (set other [| iter g |] (LL.Get_merge_buffer (acc, [| iter g |]))) in
  p "code_mentions_tn sees a read in a guard's condition only" (LL.code_mentions_tn acc guard_only);
  p "code_mentions_tn counts a merge-buffer read" (LL.code_mentions_tn acc merge_read);
  p "code_touches_tn does not count that merge-buffer read"
    (not (LL.code_touches_tn acc merge_read))
