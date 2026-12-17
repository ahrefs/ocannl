(* gh-ocannl-1844: [Fuse_epilogue]'s dependence check over the store-back site's enclosing loops.

   The relocated tail reads the accumulator right after the site's store-back. A write of the
   accumulator that runs after that read leaves the tail holding a value the final accumulator no
   longer has. Textually later writes are refused by the written-again check. This test is about the
   other kind: a write textually BEFORE the site, inside an enclosing loop of more than one trip,
   which runs again in the next iteration -- after the previous iteration's store-back. Before
   gh-ocannl-1844 nothing checked it when descending loops that start at zero.

   The programs are hand-built (no lowering emits an accumulator rewritten across iterations) in the
   two shapes [fuse_at_fragment] recognizes: the fragment store-back [Tensorize]'s contraction
   leaves on the CPU pipelines (a width-1 [Workgroup] lane loop over a tile nest storing a
   registered fragment into the accumulator) and the whole-K [Tile_mma] block. An elementwise tail
   [out = acc + bias] follows. Values are small dyadics, so every comparison is exact, and they run
   through [Ll_test.interpret], the IR's reference semantics ([Tile_mma] through its scalar
   fallback, which is its footprint):

   - item 1, refused: an earlier write lands on cells another iteration's tail has read. The base's
   relocation of it, built by hand and interpreted, computes different values from the unfused
   program, so the refusal guards a real miscompile, not a hypothetical one; - a separated earlier
   write (indexed by the loop as the store-back is) fuses, values equal; - equal coefficients are
   not enough: an offset carrying the write into the previous iteration's cells is refused, and its
   relocation miscomputes; - nested loops: a write separated by the outer loop but not the inner one
   is refused naming the inner loop; a transposed write (iterations (0,1) and (1,0) meet) is refused
   naming the outer loop; a write separated by both fuses, values equal; - a launch symbol can
   connect the write and site iterations, but an offset breaks that equality; - the whole-K site,
   the check's second entry point: the overlap refused, a separated write fused with values equal; -
   a whole-node [Zero_out] inside the loop is refused. *)

open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule
module Idx = Ir.Indexing

let node = node_factory ~first_id:1844000 ~dims:[| 2; 3 |] ()

type case = { llc : LL.t; acc : Tn.t; out : Tn.t; frag : Tn.t; inputs : (Tn.t * float array) list }

let seq_all = function [] -> LL.Noop | s :: tl -> List.fold tl ~init:s ~f:seq
let lane_loop ~lane body = loop ~axis:LL.Workgroup ~upto:0 lane body

(* The record [Fuse_epilogue] reads: the program itself (the record built from its [Tile_mma]-free
   twin), with [frag] registered as the fragment the contraction would have minted ([is_fragment] is
   membership, gh-ocannl-1721). *)
let optimized ?(static_indices = []) ~name (c : case) : LL.optimized =
  List.iter (c.acc :: c.out :: c.frag :: List.map c.inputs ~f:fst) ~f:materialize;
  let o = optimize ~static_indices ~name (scalar_fallbacks c.llc) in
  { o with LL.llc = c.llc; simdgroup_fragments = Set.singleton (module Tn) c.frag }

let refusal ?static_indices ~name c =
  Sched.fuse_epilogue_witness ~target:c.acc (optimized ?static_indices ~name c)

let fused ?static_indices ~name c =
  (Sched.apply
     [ Sched.Fuse_epilogue { target = c.acc; shared = false } ]
     (optimized ?static_indices ~name c))
    .LL.llc

let interpreted ?launch c llc =
  let memory = interp_memory c.inputs in
  interpret ?launch memory (scalar_fallbacks llc);
  Array.copy (Hashtbl.find_exn memory c.out)

let refused_naming ~what ~loop = function
  | Some msg ->
      Stdio.eprintf "%s: %s (not part of the golden)\n%!" what msg;
      String.is_substring msg ~substring:"Schedule.Fuse_epilogue"
      && String.is_substring msg ~substring:("enclosing loop " ^ Idx.symbol_ident loop)
  | None -> false

let tail_cell ~acc ~out ~bias row col =
  let idcs = [| row; col |] in
  set out idcs (add (get acc idcs) (get bias [| col |]))

let tail2 ~acc ~out ~bias ~d0 ~d1 =
  let t0 = sym () and t1 = sym () in
  loop_n t0 d0 (loop_n t1 d1 (tail_cell ~acc ~out ~bias (iter t0) (iter t1)))

(* A value varying with the iteration and the cell, clear of every store-back value. *)
let w_value a b = add (c 100.) (add (mul (c 10.) (embed a)) (embed b))
let ramp n ~scale = Array.init n ~f:(fun i -> scale *. Float.of_int (i + 1))

(* --- One enclosing loop [b] (two trips) over acc[b, j], [j < 3]. [earlier ~acc ~b ~j] is the write
   before the store-back, inside a loop over [j]. With [~relocated], the program is the one the
   base's relocation emitted: the tail beside the store-back at the site's indices, and no tail nest
   after the loop. --- *)
let one_loop ?(relocated = false) tag ~earlier =
  let acc = node ("acc" ^ tag) and out = node ("out" ^ tag) and x = node ("x" ^ tag) in
  let frag = node ~dims:[| 3 |] ("fragment" ^ tag) and bias = node ~dims:[| 3 |] ("bias" ^ tag) in
  let b = sym () and j = sym () and jf = sym () and js = sym () and lane = sym () in
  let tail_at bi ji = set out [| bi; ji |] (add (get acc [| bi; ji |]) (get bias [| ji |])) in
  let store =
    lane_loop ~lane (loop_n js 3 (set acc [| iter b; iter js |] (get frag [| iter js |])))
  in
  let site =
    if relocated then seq store (lane_loop ~lane (loop_n js 3 (tail_at (iter b) (iter js))))
    else store
  in
  let body =
    seq_all
      [
        loop_n j 3 (earlier ~acc ~b ~j);
        loop_n jf 3 (set frag [| iter jf |] (add (get x [| iter b; iter jf |]) (c 0.5)));
        site;
      ]
  in
  let llc =
    if relocated then loop_n b 2 body else seq (loop_n b 2 body) (tail2 ~acc ~out ~bias ~d0:2 ~d1:3)
  in
  ({ llc; acc; out; frag; inputs = [ (x, ramp 6 ~scale:1.); (bias, ramp 3 ~scale:0.25) ] }, b)

(* --- The offset case, one axis: acc[2b + j], [j < 2]. The earlier write, guarded to stay in
   bounds, is acc[2b - 1]: the same coefficient as the store-back, but in iteration 1 it rewrites
   acc[1], which iteration 0 stored and its tail read. --- *)
let offset_loop ?(relocated = false) tag =
  let acc = node ~dims:[| 4 |] ("acc" ^ tag) and out = node ~dims:[| 4 |] ("out" ^ tag) in
  let x = node ~dims:[| 4 |] ("x" ^ tag) and bias = node ~dims:[| 4 |] ("bias" ^ tag) in
  let frag = node ~dims:[| 2 |] ("fragment" ^ tag) in
  let b = sym () and jf = sym () and js = sym () and lane = sym () and t = sym () in
  let cell s = aff [ (2, b); (1, s) ] 0 in
  let tail_at idx = set out [| idx |] (add (get acc [| idx |]) (get bias [| idx |])) in
  let store = lane_loop ~lane (loop_n js 2 (set acc [| cell js |] (get frag [| iter js |]))) in
  let site =
    if relocated then seq store (lane_loop ~lane (loop_n js 2 (tail_at (cell js)))) else store
  in
  let body =
    seq_all
      [
        if_ (le (ic 1) (embed b)) (set acc [| aff [ (2, b) ] (-1) |] (w_value b b));
        loop_n jf 2 (set frag [| iter jf |] (add (get x [| cell jf |]) (c 0.5)));
        site;
      ]
  in
  let llc =
    if relocated then loop_n b 2 body else seq (loop_n b 2 body) (loop_n t 4 (tail_at (iter t)))
  in
  ({ llc; acc; out; frag; inputs = [ (x, ramp 4 ~scale:1.); (bias, ramp 4 ~scale:0.25) ] }, b)

(* --- Two nested loops b1, b2 (two trips each) over acc[b1, b2]; the earlier write sits inside
   both. --- *)
let nested tag ~earlier =
  let acc = node ~dims:[| 2; 2 |] ("acc" ^ tag) and out = node ~dims:[| 2; 2 |] ("out" ^ tag) in
  let x = node ~dims:[| 2; 2 |] ("x" ^ tag) and bias = node ~dims:[| 2 |] ("bias" ^ tag) in
  let frag = node ~dims:[| 1 |] ("fragment" ^ tag) in
  let b1 = sym () and b2 = sym () and lane = sym () in
  let body =
    seq_all
      [
        earlier ~acc ~b1 ~b2;
        set frag [| fixed 0 |] (add (get x [| iter b1; iter b2 |]) (c 0.5));
        lane_loop ~lane (set acc [| iter b1; iter b2 |] (get frag [| fixed 0 |]));
      ]
  in
  let llc = seq (loop_n b1 2 (loop_n b2 2 body)) (tail2 ~acc ~out ~bias ~d0:2 ~d1:2) in
  ({ llc; acc; out; frag; inputs = [ (x, ramp 4 ~scale:1.); (bias, ramp 2 ~scale:0.25) ] }, b1, b2)

(* A guarded write to [acc[s, b - s - offset]] against the full-cover site [acc[b, 0]]. The guard
   keeps the write in bounds. The indices themselves prove [b_L = s + offset] and [s = b_R]. *)
let launch_chain ?(relocated = false) tag ~offset =
  let dims = [| 2; 1 |] in
  let acc = node ~dims ("acc" ^ tag) and out = node ~dims ("out" ^ tag) in
  let frag = node ~dims:[| 1 |] ("fragment" ^ tag) and bias = node ~dims:[| 1 |] ("bias" ^ tag) in
  let b = sym () and s = sym () and lane = sym () in
  let launch = Idx.make_static_symbol ~static_range:2 s in
  let minor = aff [ (1, b); (-1, s) ] (-offset) in
  let body =
    seq_all
      [
        if_ (eq (embed_idx minor) (ic 0)) (set acc [| iter s; minor |] (w_value b s));
        set frag [| fixed 0 |] (tick b);
        lane_loop ~lane (set acc [| iter b; fixed 0 |] (get frag [| fixed 0 |]));
      ]
  in
  let llc =
    if relocated then
      loop_n b 2 (seq body (lane_loop ~lane (tail_cell ~acc ~out ~bias (iter b) (fixed 0))))
    else seq (loop_n b 2 body) (tail2 ~acc ~out ~bias ~d0:2 ~d1:1)
  in
  ({ llc; acc; out; frag; inputs = [ (bias, [| 0.25 |]) ] }, b, launch)

(* --- The whole-K site: per [b] (two trips), a 2x2x2 [Tile_mma] block into acc[b, 0..1, 0..1],
   after an earlier write [earlier ~acc ~b ~i ~j] inside a nest over [i, j] (the block accumulates
   onto it, so it is the block's init). [frag] is unused: no fragment is involved. --- *)
let whole_k tag ~earlier =
  let acc = node ~dims:[| 2; 2; 2 |] ("acc" ^ tag)
  and out = node ~dims:[| 2; 2; 2 |] ("out" ^ tag) in
  let ma = node ~dims:[| 2; 2 |] ("ma" ^ tag) and mb = node ~dims:[| 2; 2 |] ("mb" ^ tag) in
  let bias = node ~dims:[| 2 |] ("bias" ^ tag) and frag = node ~dims:[| 1 |] ("unused" ^ tag) in
  let b = sym () and i = sym () and j = sym () and lane = sym () in
  let fi = sym () and fj = sym () and fk = sym () in
  let cell = [| iter b; iter fi; iter fj |] in
  let fallback =
    loop_n fi 2
      (loop_n fj 2
         (loop_n fk 2
            (set acc cell
               (add (get acc cell)
                  (mul (get ma [| iter fi; iter fk |]) (get mb [| iter fk; iter fj |]))))))
  in
  let block =
    tile_mma ~m:2 ~n:2 ~k:2 ~lane
      ~d:(acc, [| iter b; fixed 0; fixed 0 |])
      ~a:(ma, [| fixed 0; fixed 0 |])
      ~b:(mb, [| fixed 0; fixed 0 |])
      fallback
  in
  let body = seq (loop_n i 2 (loop_n j 2 (earlier ~acc ~b ~i ~j))) (lane_loop ~lane block) in
  let t0 = sym () and t1 = sym () and t2 = sym () in
  let tcell = [| iter t0; iter t1; iter t2 |] in
  let tail =
    loop_n t0 2
      (loop_n t1 2 (loop_n t2 2 (set out tcell (add (get acc tcell) (get bias [| iter t2 |])))))
  in
  ( {
      llc = seq (loop_n b 2 body) tail;
      acc;
      out;
      frag;
      inputs = [ (ma, ramp 4 ~scale:1.); (mb, ramp 4 ~scale:0.5); (bias, ramp 2 ~scale:0.25) ];
    },
    b )

let () =
  (* Item 1: acc[0, j] rewritten in every iteration -- in iteration 1, after iteration 0's tail
     (fused) read acc[0, j]. *)
  let item1 ~acc ~b ~j = set acc [| fixed 0; iter j |] (w_value b j) in
  let case, b = one_loop "1" ~earlier:item1 in
  p "item 1: an earlier write onto another iteration's cells is refused, naming the loop"
    (refused_naming ~what:"item 1" ~loop:b (refusal ~name:"ep1844_item1" case));
  let relocated, _ = one_loop "1r" ~relocated:true ~earlier:item1 in
  let want = interpreted case case.llc in
  p_exists "item 1: the relocation the check refuses computes different values (premise)"
    (List.zip_exn (Array.to_list (interpreted relocated relocated.llc)) (Array.to_list want))
    ~f:(fun (a, b) -> not (Float.equal a b));
  (* The separated control: the earlier write is indexed by [b] as the store-back is. *)
  let case, _ =
    one_loop "2" ~earlier:(fun ~acc ~b ~j -> set acc [| iter b; iter j |] (w_value b j))
  in
  p "separated: an earlier write indexed by the loop fuses"
    (Option.is_none (refusal ~name:"ep1844_sep" case));
  p_all2 "separated: fused values equal the unfused program"
    (interpreted case (fused ~name:"ep1844_sepf" case))
    (interpreted case case.llc) ~f:Float.equal;
  (* Equal coefficients, an offset across the iteration boundary. *)
  let case, b = offset_loop "3" in
  p "offset: an equal-coefficient write offset into the previous iteration's cells is refused"
    (refused_naming ~what:"offset" ~loop:b (refusal ~name:"ep1844_offset" case));
  let relocated, _ = offset_loop "3r" ~relocated:true in
  p_exists "offset: the relocation the check refuses computes different values (premise)"
    (List.zip_exn
       (Array.to_list (interpreted relocated relocated.llc))
       (Array.to_list (interpreted case case.llc)))
    ~f:(fun (a, b) -> not (Float.equal a b));
  (* Nested loops. *)
  let case, _, b2 =
    nested "4" ~earlier:(fun ~acc ~b1 ~b2 -> set acc [| iter b1; fixed 0 |] (w_value b1 b2))
  in
  p "nested: a write separated by the outer loop only is refused, naming the inner loop"
    (refused_naming ~what:"nested inner" ~loop:b2 (refusal ~name:"ep1844_inner" case));
  let case, b1, _ =
    nested "5" ~earlier:(fun ~acc ~b1 ~b2 -> set acc [| iter b2; iter b1 |] (w_value b1 b2))
  in
  let msg = refusal ~name:"ep1844_transposed" case in
  p "nested: a transposed write is refused, naming the outer loop"
    (refused_naming ~what:"nested transposed" ~loop:b1 msg);
  let case, _, _ =
    nested "6" ~earlier:(fun ~acc ~b1 ~b2 -> set acc [| iter b1; iter b2 |] (w_value b1 b2))
  in
  p "nested: a write separated by both loops fuses"
    (Option.is_none (refusal ~name:"ep1844_nsep" case));
  p_all2 "nested: fused values equal the unfused program"
    (interpreted case (fused ~name:"ep1844_nsepf" case))
    (interpreted case case.llc) ~f:Float.equal;
  (* The whole-K site. *)
  let case, b =
    whole_k "7" ~earlier:(fun ~acc ~b:_ ~i ~j -> set acc [| fixed 0; iter i; iter j |] (c 0.))
  in
  p "whole-K: an earlier write onto another iteration's block is refused, naming the loop"
    (refused_naming ~what:"whole-K" ~loop:b (refusal ~name:"ep1844_wk" case));
  let case, _ =
    whole_k "8" ~earlier:(fun ~acc ~b ~i ~j -> set acc [| iter b; iter i; iter j |] (c 0.))
  in
  p "whole-K: a separated earlier write fuses" (Option.is_none (refusal ~name:"ep1844_wksep" case));
  p_all2 "whole-K: fused values equal the unfused program"
    (interpreted case (fused ~name:"ep1844_wksepf" case))
    (interpreted case case.llc) ~f:Float.equal;
  (* A whole-node write. *)
  let case, b = one_loop "9" ~earlier:(fun ~acc ~b:_ ~j:_ -> zero acc) in
  p "whole node: a Zero_out of the accumulator inside the loop is refused"
    (refused_naming ~what:"whole node" ~loop:b (refusal ~name:"ep1844_zero" case));
  let case, b, s = launch_chain "10" ~offset:1 in
  p "launch chain: an offset between iterations is refused"
    (refused_naming ~what:"launch chain offset" ~loop:b
       (refusal ~static_indices:[ s ] ~name:"ep2277_launch_offset" case));
  (* At launch index zero, iteration one rewrites the cell the relocated tail read in iteration
     zero. *)
  let relocated, _, relocated_s = launch_chain ~relocated:true "10r" ~offset:1 in
  p_exists "launch chain: relocating the offset case changes the output (premise)"
    (List.zip_exn
       (Array.to_list (interpreted ~launch:[ (s, 0) ] case case.llc))
       (Array.to_list (interpreted ~launch:[ (relocated_s, 0) ] relocated relocated.llc)))
    ~f:(fun (a, b) -> not (Float.equal a b));
  let case, _, s = launch_chain "11" ~offset:0 in
  let static_indices = [ s ] in
  let refusal = refusal ~static_indices ~name:"ep2277_launch_chain" case in
  Option.iter refusal ~f:(fun reason ->
      Stdio.eprintf "launch chain: %s (not part of the golden)\n%!" reason);
  let admitted = Option.is_none refusal in
  p "launch chain: the shared symbol proves the write stays in its iteration" admitted;
  (if admitted then
     let relocated = fused ~static_indices ~name:"ep2277_launch_fused" case in
     p_all "launch chain: fused values equal the unfused program at each launch index" [ 0; 1 ]
       ~f:(fun value ->
         let launch = [ (s, value) ] in
         Array.equal Float.equal
           (interpreted ~launch case relocated)
           (interpreted ~launch case case.llc)));
  (* Duplicated reduction-loop binders (e.g. a materialized [Unroll] over complementary guards):
     [after_loop] must place the epilogue after the LAST sibling loop writing [target], in both
     sibling orders. *)
  let duplicated_binder_zero ~zero_first tag =
    let n_i = if zero_first then 1 else 2 in
    let acc = node ~dims:[| n_i |] ("dup_acc" ^ tag) in
    let out = node ~dims:[| n_i |] ("dup_out" ^ tag) in
    let frag = node ~dims:[| 1 |] ("dup_frag" ^ tag) in
    let i = sym () and p = sym () and k = sym () and t = sym () in
    let set_acc = set acc [| iter i |] (add (c 10.) (add (embed i) (embed k))) in
    let zero_acc = zero acc in
    let body =
      if zero_first then
        seq (if_ (eq (embed p) (c 0.)) zero_acc) (if_ (eq (embed p) (c 1.)) set_acc)
      else seq (if_ (eq (embed p) (c 0.)) set_acc) (if_ (eq (embed p) (c 1.)) zero_acc)
    in
    let llc =
      seq
        (loop_n i n_i (loop_n p 2 (loop_n k 2 body)))
        (loop_n t n_i (set out [| iter t |] (add (get acc [| iter t |]) (c 1.))))
    in
    let inputs = [ (acc, Array.create ~len:n_i (-99.)); (out, Array.create ~len:n_i (-99.)) ] in
    ({ llc; acc; out; frag; inputs }, p)
  in
  let unroll_and_fuse ~name p c =
    (Sched.apply
       [
         Sched.Unroll { axis = p; materialize = true };
         Sched.Fuse_epilogue { target = c.acc; shared = false };
       ]
       (optimized ~name c))
      .LL.llc
  in
  let case_zs, p_zs = duplicated_binder_zero ~zero_first:true "zs" in
  let want_zs = interpreted case_zs case_zs.llc in
  let got_zs = interpreted case_zs (unroll_and_fuse ~name:"ep_dup_zs" p_zs case_zs) in
  p_all2 "duplicated binder (Zero_out then Set): unfused reference computes [12]" want_zs [| 12. |]
    ~f:Float.equal;
  p_all2 "duplicated binder (Zero_out then Set): fused values equal the unfused program" got_zs
    want_zs ~f:Float.equal;
  let case_sz, p_sz = duplicated_binder_zero ~zero_first:false "sz" in
  let want_sz = interpreted case_sz case_sz.llc in
  let got_sz = interpreted case_sz (unroll_and_fuse ~name:"ep_dup_sz" p_sz case_sz) in
  p_all2 "duplicated binder (Set then Zero_out): unfused reference computes [1, 1]" want_sz
    [| 1.; 1. |] ~f:Float.equal;
  p_all2 "duplicated binder (Set then Zero_out): fused values equal the unfused program" got_sz
    want_sz ~f:Float.equal;
  (* Scan-body write in the second copy of a duplicated reduction binder: [writes_tn] descends into
     [Scan_loop], so the epilogue must land after the second copy rather than the earlier [Set]. *)
  let acc_ss = node ~dims:[| 2 |] "dup_acc_ss" and out_ss = node ~dims:[| 2 |] "dup_out_ss" in
  List.iter [ acc_ss; out_ss ] ~f:materialize;
  let i = sym () and p_sym = sym () and k = sym () and s = sym () and t = sym () in
  let scan_write =
    scan ~upto:0 s ~carried:[] (set acc_ss [| iter i |] (add (c 20.) (add (embed i) (embed k))))
  in
  let body_ss =
    seq
      (if_
         (eq (embed p_sym) (c 0.))
         (set acc_ss [| iter i |] (add (c 10.) (add (embed i) (embed k)))))
      (if_ (eq (embed p_sym) (c 1.)) scan_write)
  in
  let llc_ss =
    seq
      (loop_n i 2 (loop_n p_sym 2 (loop_n k 2 body_ss)))
      (loop_n t 2 (set out_ss [| iter t |] (add (get acc_ss [| iter t |]) (c 1.))))
  in
  let opt_ss = optimize ~name:"ep_dup_ss" llc_ss in
  let fused_ss =
    (Sched.apply
       [
         Sched.Unroll { axis = p_sym; materialize = true };
         Sched.Fuse_epilogue { target = acc_ss; shared = false };
       ]
       opt_ss)
      .LL.llc
  in
  let events = ref [] in
  walk
    ~on_stmt:(function
      | LL.Scan_loop _ -> events := `Scan :: !events
      | LL.Set { tn; _ } when Tn.equal tn acc_ss -> events := `Set_acc :: !events
      | LL.Set { tn; _ } when Tn.equal tn out_ss -> events := `Set_out :: !events
      | _ -> ())
    fused_ss;
  p "duplicated binder (Set then Scan_loop): epilogue lands after the Scan_loop sibling"
    (List.equal Poly.equal (List.rev !events) [ `Set_acc; `Scan; `Set_acc; `Set_out ]);
  let interp_ss llc =
    let memory =
      interp_memory [ (acc_ss, Array.create ~len:2 (-99.)); (out_ss, Array.create ~len:2 (-99.)) ]
    in
    interpret memory llc;
    Array.copy (Hashtbl.find_exn memory out_ss)
  in
  let want_ss = interp_ss llc_ss in
  let got_ss = interp_ss fused_ss in
  p_all2 "duplicated binder (Set then Scan_loop): unfused reference computes [22, 23]" want_ss
    [| 22.; 23. |] ~f:Float.equal;
  p_all2 "duplicated binder (Set then Scan_loop): fused values equal the unfused program" got_ss
    want_ss ~f:Float.equal;
  Stdio.printf "epilogue_fusion_loop_dependence: done\n"
