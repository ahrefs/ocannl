(* gh-ocannl-1844, gh-ocannl-2951: [Fuse_epilogue]'s dependence check over the site's enclosing
   loops, covering fragment store-backs, whole-K [Tile_mma] blocks, and plain placement sites
   ([Leaf] and [After]).

   The relocated tail reads the accumulator right after the site. A write of the accumulator that
   runs after that read leaves the tail holding a value the final accumulator no longer has.
   Textually later writes are refused by the written-again check. This test is about the other kind:
   a write textually BEFORE the site (or inside a duplicated reduction binder), inside an enclosing
   loop of more than one trip, which runs again in the next iteration -- after the previous
   iteration's tail read. Before gh-ocannl-1844 nothing checked it on fragment/whole-K sites, and
   before gh-ocannl-2951 plain sites skipped it.

   The programs are hand-built (no lowering emits an accumulator rewritten across iterations) in the
   shapes [fuse_at_fragment] and [fuse_at_plain_write] recognize: the fragment store-back
   [Tensorize]'s contraction leaves on the CPU pipelines (a width-1 [Workgroup] lane loop over a
   tile nest storing a registered fragment into the accumulator), the whole-K [Tile_mma] block, and
   plain [Leaf]/[After] sites. An elementwise tail follows. Values are small dyadics/integers, so
   every comparison is exact, and they run through [Ll_test.interpret], the IR's reference semantics
   ([Tile_mma] through its scalar fallback, which is its footprint):

   - item 1, refused: an earlier write lands on cells another iteration's tail has read. The base's
   relocation of it, built by hand and interpreted, computes different values from the unfused
   program, so the refusal guards a real miscompile, not a hypothetical one; - a separated earlier
   write (indexed by the loop as the store-back is) fuses, values equal; - equal coefficients are
   not enough: an offset carrying the write into the previous iteration's cells is refused, and its
   relocation miscomputes; - nested loops: a write separated by the outer loop only is refused
   naming the inner loop; a transposed write (iterations (0,1) and (1,0) meet) is refused naming the
   outer loop; a write separated by both fuses, values equal; - a launch symbol can connect the
   write and site iterations, but an offset breaks that equality; - the whole-K site, the check's
   second entry point: the overlap refused, a separated write fused with values equal; - a
   whole-node [Zero_out] inside the loop is refused; - plain placement sites ([After] with a rebuilt
   inner output loop [site_loops], [Leaf] separated-scan control, [Leaf] opaque
   [Staged_compilation], and nested [Leaf] loops). *)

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
  let o =
    optimize
      ~requests:(List.concat_map (c.acc :: c.out :: c.frag :: List.map c.inputs ~f:fst) ~f:stored)
      ~static_indices ~name (scalar_fallbacks c.llc)
  in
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
  (* gh-ocannl-2951: plain placement sites ([Leaf] and [After]) enforce [check_enclosing_dependence]
     with [encl] collected along the descended placement spine and [site_loops] supplying any
     rebuilt inner output loops. *)
  let interp_plain ~out ~seed llc =
    let memory = interp_memory seed in
    interpret memory llc;
    Array.copy (Hashtbl.find_exn memory out)
  in
  (* Plain [After] with a rebuilt inner output loop ([site_loops = [(j, 0, 1)]]): 4-cell target
     indexed by [2*x + j] across [x in 0..1], serial [k in 0..1], [j in 0..1]. An earlier scan
     writing [2*x + s] is separated by [x] and fuses with equal values; writing [s] crosses
     iterations of [x] and is refused naming [x]. *)
  let plain_after_rebuilt ?(relocated = false) ~separated tag =
    let d = node ~dims:[| 4 |] ("pa_d_" ^ tag) and out = node ~dims:[| 4 |] ("pa_out_" ^ tag) in
    let x = sym () and k = sym () and j = sym () and s = sym () and t = sym () in
    let scan_idx = if separated then aff [ (2, x); (1, s) ] 0 else iter s in
    let cell = aff [ (2, x); (1, j) ] 0 in
    let scan_stmt =
      scan ~upto:1 s ~carried:[]
        (set d [| scan_idx |] (add (c 50.) (add (mul (c 10.) (embed x)) (embed s))))
    in
    let accum =
      loop_n k 2
        (loop_n j 2
           (set d [| cell |]
              (add (get d [| cell |])
                 (add (c 1.) (add (mul (c 2.) (embed x)) (add (embed j) (embed k)))))))
    in
    let tail_at idx = set out [| idx |] (add (get d [| idx |]) (c 10.)) in
    let llc =
      if relocated then loop_n x 2 (seq_all [ scan_stmt; accum; loop_n j 2 (tail_at cell) ])
      else seq (loop_n x 2 (seq scan_stmt accum)) (loop_n t 4 (tail_at (iter t)))
    in
    let seed = [ (d, Array.create ~len:4 0.); (out, Array.create ~len:4 (-500.)) ] in
    (d, out, x, t, llc, seed)
  in
  let d_sep, out_sep, _, t_sep, llc_sep, seed_sep = plain_after_rebuilt ~separated:true "sep" in
  let opt_sep =
    optimize_scoped
      ~requests:(Ll_test.stored d_sep @ Ll_test.stored out_sep)
      ~materialized:[ d_sep; out_sep ] ~name:"ep2951_pa_sep" ~raw:llc_sep llc_sep
  in
  let want_sep = interp_plain ~out:out_sep ~seed:seed_sep llc_sep in
  p_all2 "plain After rebuilt-inner separated scan: unfused computes [63, 66, 77, 80]" want_sep
    [| 63.; 66.; 77.; 80. |] ~f:Float.equal;
  (match Sched.fuse_epilogue_result ~target:d_sep opt_sep with
  | Error msg ->
      Stdio.eprintf "plain After separated unexpected refusal: %s (not part of the golden)\n%!" msg;
      p "plain After rebuilt-inner separated scan: Fuse_epilogue admits" false
  | Ok fused_sep ->
      p "plain After rebuilt-inner separated scan: Fuse_epilogue admits" true;
      p "plain After rebuilt-inner separated scan: removes original tail loop"
        (not (binds_loop t_sep fused_sep.LL.llc));
      p_all2 "plain After rebuilt-inner separated scan: fused matches unfused"
        (interp_plain ~out:out_sep ~seed:seed_sep fused_sep.LL.llc)
        want_sep ~f:Float.equal);
  let d_cf, out_cf, x_cf, _, llc_cf, seed_cf = plain_after_rebuilt ~separated:false "cf" in
  let _, out_cfr, _, _, reloc_cf, seed_cfr =
    plain_after_rebuilt ~relocated:true ~separated:false "cfr"
  in
  let want_cf = interp_plain ~out:out_cf ~seed:seed_cf llc_cf in
  let reloc_cf_vals = interp_plain ~out:out_cfr ~seed:seed_cfr reloc_cf in
  p_all2 "plain After rebuilt-inner conflicting scan: unfused computes [70, 71, 17, 19]" want_cf
    [| 70.; 71.; 17.; 19. |] ~f:Float.equal;
  p_all2
    "plain After rebuilt-inner conflicting scan: hand-relocated miscomputes [63, 66, 17, 19] \
     (premise)"
    reloc_cf_vals [| 63.; 66.; 17.; 19. |] ~f:Float.equal;
  let opt_cf =
    optimize_scoped
      ~requests:(Ll_test.stored d_cf @ Ll_test.stored out_cf)
      ~materialized:[ d_cf; out_cf ] ~name:"ep2951_pa_cf" ~raw:llc_cf llc_cf
  in
  let res_cf = Sched.fuse_epilogue_witness ~target:d_cf opt_cf in
  p "plain After rebuilt-inner conflicting scan: refused naming outer enclosing loop"
    (refused_naming ~what:"plain After conflicting scan" ~loop:x_cf res_cf);
  (* Plain [Leaf] positive control: earlier separated [Scan_loop] writing [d[x]] fuses with equal
     values. *)
  let d_ls = node ~dims:[| 2 |] "pl_sep_d" and out_ls = node ~dims:[| 2 |] "pl_sep_out" in
  let x_ls = sym () and s_ls = sym () and t_ls = sym () in
  let llc_ls =
    seq
      (loop_n x_ls 2
         (seq
            (scan ~upto:0 s_ls ~carried:[] (set d_ls [| iter x_ls |] (add (c 7.) (embed x_ls))))
            (set d_ls [| iter x_ls |] (add (get d_ls [| iter x_ls |]) (tick x_ls)))))
      (loop_n t_ls 2 (set out_ls [| iter t_ls |] (add (get d_ls [| iter t_ls |]) (c 10.))))
  in
  let seed_ls = [ (d_ls, [| -99.; -98. |]); (out_ls, [| -500.; -499. |]) ] in
  let want_ls = interp_plain ~out:out_ls ~seed:seed_ls llc_ls in
  p_all2 "plain Leaf separated earlier Scan_loop: unfused computes [18, 20]" want_ls [| 18.; 20. |]
    ~f:Float.equal;
  let opt_ls =
    optimize_scoped
      ~requests:(Ll_test.stored d_ls @ Ll_test.stored out_ls)
      ~materialized:[ d_ls; out_ls ] ~name:"ep2951_pl_sep" ~raw:llc_ls llc_ls
  in
  (match Sched.fuse_epilogue_result ~target:d_ls opt_ls with
  | Error msg ->
      Stdio.eprintf "plain Leaf separated unexpected refusal: %s (not part of the golden)\n%!" msg;
      p "plain Leaf separated earlier Scan_loop: Fuse_epilogue admits" false
  | Ok fused_ls ->
      p "plain Leaf separated earlier Scan_loop: Fuse_epilogue admits" true;
      p "plain Leaf separated earlier Scan_loop: removes original tail loop"
        (not (binds_loop t_ls fused_ls.LL.llc));
      p_all2 "plain Leaf separated earlier Scan_loop: fused matches unfused"
        (interp_plain ~out:out_ls ~seed:seed_ls fused_ls.LL.llc)
        want_ls ~f:Float.equal);
  (* Plain [Leaf] opaque [Staged_compilation] before plain [Set] under a 2-trip enclosing loop:
     refused naming the enclosing loop and opaque staged code. *)
  let d_st = node ~dims:[| 2 |] "pl_st_d" and out_st = node ~dims:[| 2 |] "pl_st_out" in
  let x_st = sym () and t_st = sym () in
  let tail_st =
    loop_n t_st 2 (set out_st [| iter t_st |] (add (get d_st [| iter t_st |]) (c 10.)))
  in
  let raw_st = seq (loop_n x_st 2 (set d_st [| iter x_st |] (tick x_st))) tail_st in
  let llc_st =
    seq
      (loop_n x_st 2
         (seq
            (LL.Staged_compilation (fun () -> assert false))
            (set d_st [| iter x_st |] (tick x_st))))
      tail_st
  in
  let opt_st =
    optimize_scoped
      ~requests:(Ll_test.stored d_st @ Ll_test.stored out_st)
      ~materialized:[ d_st; out_st ] ~name:"ep2951_pl_staged" ~raw:raw_st llc_st
  in
  let res_st = Sched.fuse_epilogue_witness ~target:d_st opt_st in
  p "plain Leaf earlier opaque Staged_compilation: refused naming enclosing loop"
    (refused_naming ~what:"plain Leaf staged" ~loop:x_st res_st
    && Option.exists res_st ~f:(fun msg -> String.is_substring msg ~substring:"opaque staged code")
    );
  (* Plain [Leaf] nested enclosing loops: earlier sibling [y] loop writes [d[0, y]] via [Scan_loop];
     inner loop [y] sees only the second sibling, so outer loop [x] catches the cross-iteration
     conflict and is named in the refusal. *)
  let plain_leaf_nested ?(relocated = false) tag =
    let d = node ~dims:[| 2; 2 |] ("pln_d_" ^ tag)
    and out = node ~dims:[| 2; 2 |] ("pln_out_" ^ tag) in
    let x = sym () and y1 = sym () and y2 = sym () and s = sym () and tx = sym () and ty = sym () in
    let scan_y =
      loop_n y1 2
        (scan ~upto:0 s ~carried:[]
           (set d [| fixed 0; iter y1 |] (add (c 7.) (add (mul (c 10.) (embed x)) (embed y1)))))
    in
    let set_xy = set d [| iter x; iter y2 |] (add (c 1.) (add (mul (c 2.) (embed x)) (embed y2))) in
    let tail_cell a b = set out [| a; b |] (add (get d [| a; b |]) (c 100.)) in
    let second_y =
      loop_n y2 2 (if relocated then seq set_xy (tail_cell (iter x) (iter y2)) else set_xy)
    in
    let llc =
      if relocated then loop_n x 2 (seq scan_y second_y)
      else
        seq
          (loop_n x 2 (seq scan_y second_y))
          (loop_n tx 2 (loop_n ty 2 (tail_cell (iter tx) (iter ty))))
    in
    let seed = [ (d, Array.create ~len:4 (-99.)); (out, Array.create ~len:4 (-500.)) ] in
    (d, out, x, llc, seed)
  in
  let d_nl, out_nl, x_nl, llc_nl, seed_nl = plain_leaf_nested "nl" in
  let _, out_nlr, _, reloc_nl, seed_nlr = plain_leaf_nested ~relocated:true "nlr" in
  let want_nl = interp_plain ~out:out_nl ~seed:seed_nl llc_nl in
  let reloc_nl_vals = interp_plain ~out:out_nlr ~seed:seed_nlr reloc_nl in
  p_all2 "plain Leaf nested loops earlier Scan_loop: unfused computes [117, 118, 103, 104]" want_nl
    [| 117.; 118.; 103.; 104. |] ~f:Float.equal;
  p_all2
    "plain Leaf nested loops earlier Scan_loop: hand-relocated miscomputes [101, 102, 103, 104] \
     (premise)"
    reloc_nl_vals [| 101.; 102.; 103.; 104. |] ~f:Float.equal;
  let opt_nl =
    optimize_scoped
      ~requests:(Ll_test.stored d_nl @ Ll_test.stored out_nl)
      ~materialized:[ d_nl; out_nl ] ~name:"ep2951_pl_nested" ~raw:llc_nl llc_nl
  in
  p "plain Leaf nested loops earlier Scan_loop: refused naming outer enclosing loop"
    (refused_naming ~what:"plain Leaf nested" ~loop:x_nl
       (Sched.fuse_epilogue_witness ~target:d_nl opt_nl));
  Stdio.printf "epilogue_fusion_loop_dependence: done\n"
