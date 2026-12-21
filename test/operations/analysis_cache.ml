(* gh-560: reuse one [Low_level] analysis across sibling candidate compiles.

   Phase 1 exercises the analysis cache directly on hand-built [Ir.Low_level.t] (like
   inline_decision_replay.ml): an alpha-variant re-lowering of the same routine (fresh loop symbols,
   same tensor nodes) hits the cache and reproduces the first compile's result exactly; the same
   structure over different tensor nodes, over a different static symbol, or after mutating a static
   symbol's range, does not share an entry (tensor nodes and statics key by identity — a cache hit
   reuses the stored code verbatim).

   Phase 2 exercises the seam end-to-end: sibling [Context.compile]s of one comp share the analysis,
   and the analyze-only [Context.decision_surface] reports the same flip candidates as a capture
   compile's [lowered_transform] — without advancing the context.

   Printed facts are booleans/PASS lines so the expected output stays backend-stable. *)

open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Idx = Ir.Indexing

(* Nodes and builders come from [Ll_test] (gh-ocannl-600, gh-ocannl-608), which carries the same set
   this file used to spell for itself — in one of the three mutually incompatible argument
   conventions the hand-built-IR tests had drifted into. *)
let mk = Ll_test.node_factory ~first_id:3000 ~dims:[| 3 |] ()
let materialize = Ll_test.materialize
let sym = Ll_test.sym
let iter = Ll_test.iter
let set s tn llsc = Ll_test.set_at tn (iter s) llsc
let get s tn = Ll_test.get tn [| iter s |]
let mul = Ll_test.mul
let c = Ll_test.c
let loop s body = Ll_test.loop ~upto:2 s body
let seq = Ll_test.seq

open Verdict.Claims

(* One "lowering" of the two-consumer routine: fresh loop symbols each call, tensor nodes fixed by
   the caller — the shape sibling candidate compiles produce. *)
let build_llc (x, prod, oa, ob) =
  let i = sym () and j = sym () and k = sym () in
  let producer = loop i (set i prod (mul (get i x) (c 2.))) in
  let use_a = loop j (set j oa (get j prod)) in
  let use_b = loop k (set k ob (get k prod)) in
  seq producer (seq use_a use_b)

let optimize llc ~static_indices = Ll_test.optimize ~static_indices ~name:"ac_test" llc

(* Runs [f] and reports whether the analysis cache registered a hit (and no miss) for it. *)
let delta f =
  let h0, m0 = LL.analysis_cache_stats () in
  let result = f () in
  let h1, m1 = LL.analysis_cache_stats () in
  (result, `Hits (h1 - h0), `Misses (m1 - m0))

let phase1 () =
  let mk_tns () =
    let x = mk "ac_x" and prod = mk "ac_prod" and oa = mk "ac_oa" and ob = mk "ac_ob" in
    materialize x;
    materialize oa;
    materialize ob;
    (x, prod, oa, ob)
  in
  let tns = mk_tns () in
  let o1, h1, m1 = delta (fun () -> optimize (build_llc tns) ~static_indices:[]) in
  p "first compile misses" (Poly.equal (h1, m1) (`Hits 0, `Misses 1));
  let o2, h2, m2 = delta (fun () -> optimize (build_llc tns) ~static_indices:[]) in
  p "alpha-variant sibling lowering hits" (Poly.equal (h2, m2) (`Hits 1, `Misses 0));
  p "hit reproduces the first result exactly"
    (Sexp.equal (LL.sexp_of_t o1.LL.llc) (LL.sexp_of_t o2.LL.llc));
  let _o3, h3, m3 = delta (fun () -> optimize (build_llc (mk_tns ())) ~static_indices:[]) in
  p "same structure over different tensor nodes misses" (Poly.equal (h3, m3) (`Hits 0, `Misses 1));
  (* Static symbols key by identity and by their (mutable) range facts. *)
  let mk_static () = Idx.make_static_symbol ~static_range:3 (sym ()) in
  let stns = mk_tns () in
  let sx, _, soa, _ = stns in
  let static = mk_static () in
  let static_llc (ss : Idx.static_symbol) =
    let s = ss.Idx.static_symbol in
    let i = sym () in
    loop i (set i soa (mul (get i sx) (LL.Get (sx, [| iter s |]))))
  in
  let _, h4, m4 = delta (fun () -> optimize (static_llc static) ~static_indices:[ static ]) in
  p "static-indexed first compile misses" (Poly.equal (h4, m4) (`Hits 0, `Misses 1));
  let _, h5, m5 = delta (fun () -> optimize (static_llc static) ~static_indices:[ static ]) in
  p "same static symbol hits" (Poly.equal (h5, m5) (`Hits 1, `Misses 0));
  let static' = mk_static () in
  let _, h6, m6 = delta (fun () -> optimize (static_llc static') ~static_indices:[ static' ]) in
  p "a fresh static symbol misses" (Poly.equal (h6, m6) (`Hits 0, `Misses 1));
  Idx.set_static_range static' (Some 2);
  let _, h7, m7 = delta (fun () -> optimize (static_llc static') ~static_indices:[ static' ]) in
  p "mutating the static's range misses" (Poly.equal (h7, m7) (`Hits 0, `Misses 1));
  (* ahrefs/ocannl#1000 Slice 1: sibling specializations over one cached analysis with an inherited
     template reading unmentioned operands share the analysis and keep reconciled inputs and
     traced_store hermetic. *)
  let ia = Ll_test.node_factory ~first_id:3200 ~dims:[| 4; 4 |] () "ac_ia" in
  let ix = Ll_test.node_factory ~first_id:3210 ~dims:[| 4 |] () "ac_ix" in
  let iy = Ll_test.node_factory ~first_id:3220 ~dims:[| 4 |] () "ac_iy" in
  let io = Ll_test.node_factory ~first_id:3230 ~dims:[| 4; 4 |] () "ac_io" in
  List.iter [ ix; iy; io ] ~f:materialize;
  let inh_ctx = LL.empty_optimize_ctx () in
  let i = sym () and j = sym () in
  ignore
    (Ll_test.optimize_in inh_ctx ~name:"ac_inh_prod"
       (Ll_test.loop_n i 4
          (Ll_test.loop_n j 4
             (Ll_test.set ia
                [| iter i; iter j |]
                (Ll_test.add
                   (Ll_test.get ix [| iter i |])
                   (Ll_test.add (Ll_test.get iy [| iter j |]) (Ll_test.tag i j))))))
      : LL.optimized);
  let build_consumer () =
    let i' = sym () and j' = sym () in
    Ll_test.loop_n i' 4
      (Ll_test.loop_n j' 4
         (Ll_test.set io
            [| iter i'; iter j' |]
            (Ll_test.add (Ll_test.get ia [| iter i'; iter i' |]) (Ll_test.embed j'))))
  in
  let inh1, h8, m8 =
    delta (fun () ->
        Ll_test.optimize_in (LL.copy_optimize_ctx inh_ctx) ~name:"ac_inh_cons1" (build_consumer ()))
  in
  p "inherited-template consumer first compile misses" (Poly.equal (h8, m8) (`Hits 0, `Misses 1));
  let inh2, h9, m9 =
    delta (fun () ->
        Ll_test.optimize_in (LL.copy_optimize_ctx inh_ctx) ~name:"ac_inh_cons2" (build_consumer ()))
  in
  p "inherited-template alpha-variant sibling hits" (Poly.equal (h9, m9) (`Hits 1, `Misses 0));
  p_all "inherited-template sibling specializations both reconcile unmentioned inputs read_only"
    [ inh1; inh2 ] ~f:(fun o ->
      let inputs, _ = fst (LL.input_and_output_nodes o) in
      List.for_all [ ix; iy ] ~f:(fun tn ->
          Option.exists (Hashtbl.find o.LL.traced_store tn) ~f:(fun t -> t.LL.read_only)
          && Set.mem inputs tn));
  (* Get_merge_buffer analysis reuse keeps the merge source out of traced_store and unplaced. *)
  let msrc = mk "ac_msrc" and mout = mk "ac_mout" in
  materialize mout;
  let build_merge () =
    let i = sym () in
    loop i (set i mout (Ll_test.add (LL.Get_merge_buffer (msrc, [| iter i |])) (c 1.)))
  in
  let mo1, h10, m10 = delta (fun () -> optimize (build_merge ()) ~static_indices:[]) in
  p "merge-buffer first compile misses" (Poly.equal (h10, m10) (`Hits 0, `Misses 1));
  let mo2, h11, m11 = delta (fun () -> optimize (build_merge ()) ~static_indices:[]) in
  p "merge-buffer alpha-variant sibling hits" (Poly.equal (h11, m11) (`Hits 1, `Misses 0));
  p_all "merge-buffer sibling specializations keep merge_node and leave source unplaced"
    [ mo1; mo2 ] ~f:(fun o ->
      Option.exists o.LL.merge_node ~f:(Tn.equal msrc)
      && (not (Hashtbl.mem o.LL.traced_store msrc))
      && Option.is_none (Tn.Placements.get o.LL.optimize_ctx.LL.placements msrc))

open Ocannl
open Ocannl.Operation.DSL_modules

let phase2 () =
  Utils.settings.fixed_state_for_init <- Some 42;
  Tensor.unsafe_reinitialize ();
  (* Matmul-plus-relu: the matmul intermediate is policy-virtual (it inlines into the pointwise
     consumer), so the decision surface reports at least one [`Materialize] flip candidate. *)
  let n = 8 in
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "ac2_ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ "ac2_mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op mc = ma * mb in
  let%op t2 = relu mc in
  ignore mc;
  let comp = Train.forward t2 in
  let ctx = Context.auto () in
  (* The second compile is a sibling: from the root, not the first compile's context, whose lineage
     already holds [t2]'s forward fragment (gh-ocannl-1724). *)
  let (_ctx1, _routine), _, _ = delta (fun () -> Context.compile ctx comp Idx.Empty) in
  let captured = ref [] in
  let (_ctx2, _routine2), h2, m2 =
    delta (fun () ->
        Context.compile
          ~lowered_transform:(fun o ->
            captured := o.LL.flip_candidates;
            [ o ])
          ctx comp Idx.Empty)
  in
  p "sibling Context.compile shares the analysis" (Poly.equal (h2, m2) (`Hits 1, `Misses 0));
  let surface, h3, m3 = delta (fun () -> Context.decision_surface ctx comp Idx.Empty) in
  p "decision_surface shares the analysis too" (Poly.equal (h3, m3) (`Hits 1, `Misses 0));
  let render fc = Sexp.to_string (LL.sexp_of_flip_candidate fc) in
  p "decision_surface matches the capture compile's flip candidates"
    (Poly.equal (List.map surface ~f:render) (List.map !captured ~f:render));
  p "decision_surface reports a nonempty surface here" (not (List.is_empty surface))

let () =
  phase1 ();
  phase2 ()
