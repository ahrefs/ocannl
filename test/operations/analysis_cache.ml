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
          Option.exists (Map.find o.LL.traced_store tn) ~f:(fun t -> t.LL.read_only)
          && Set.mem inputs tn));
  (* ahrefs/ocannl#1000 Slice 2 (§8.1): opposite placement arms in both orders over a shared cached
     analysis leave earlier results and source facts untouched while producing divergent placements,
     traced_store facts, residual IR, and interfaces. *)
  let placeholder = mk "ac_placeholder" in
  let store_records (o : LL.optimized) =
    (* Compare keys by [uid] and every [traced_array] field while masking shared mutable [Tn.t]
       fields ([code_name]/[bounds], outside Slice 2), mirroring [probe_record_isolation]. *)
    Map.to_alist o.LL.traced_store
    |> List.map ~f:(fun (tn, r) ->
        (tn.Tn.uid, Sexp.to_string (LL.sexp_of_traced_array { r with LL.tn = placeholder })))
  in
  let equal_records = List.equal (fun (a, sa) (b, sb) -> Int.equal a b && String.equal sa sb) in
  let arm_equal ~known a b =
    let fa = Lowering_fingerprint.sections ~known a in
    let fb = Lowering_fingerprint.sections ~known b in
    let diff = Lowering_fingerprint.differing fa fb in
    (match diff with
    | [] -> ()
    | _ ->
        Stdio.eprintf "opposite-arm fingerprint differs in: %s (not part of the golden)\n%!"
          (String.concat ~sep:", " diff));
    (not (List.is_empty fa)) && List.equal String.equal diff []
  in
  let run_virtual_arm ~ia_ctx ~build_c name =
    Ll_test.optimize_in (LL.copy_optimize_ctx ia_ctx) ~name (build_c ())
  in
  let run_mat_arm ~ia ~build_c name =
    let ctx = LL.empty_optimize_ctx () in
    LL.decide_materialized ctx [ ia ];
    Ll_test.optimize_in ctx ~name (build_c ())
  in
  let mk_opposite_fixture first_id =
    let a = Ll_test.node_factory ~first_id ~dims:[| 4; 4 |] () "ac_opp_a" in
    let x = Ll_test.node_factory ~first_id:(first_id + 10) ~dims:[| 4 |] () "ac_opp_x" in
    let y = Ll_test.node_factory ~first_id:(first_id + 20) ~dims:[| 4 |] () "ac_opp_y" in
    let o = Ll_test.node_factory ~first_id:(first_id + 30) ~dims:[| 4; 4 |] () "ac_opp_o" in
    List.iter [ x; y; o ] ~f:materialize;
    let ia_ctx = LL.empty_optimize_ctx () in
    let i = sym () and j = sym () in
    ignore
      (Ll_test.optimize_in ia_ctx ~name:"ac_opp_prod"
         (Ll_test.loop_n i 4
            (Ll_test.loop_n j 4
               (Ll_test.set a
                  [| iter i; iter j |]
                  (Ll_test.add
                     (Ll_test.get x [| iter i |])
                     (Ll_test.add (Ll_test.get y [| iter j |]) (Ll_test.tag i j))))))
        : LL.optimized);
    let build_c () =
      let i' = sym () and j' = sym () in
      Ll_test.loop_n i' 4
        (Ll_test.loop_n j' 4
           (Ll_test.set o
              [| iter i'; iter j' |]
              (Ll_test.add (Ll_test.get a [| iter i'; iter i' |]) (Ll_test.embed j'))))
    in
    let known_set = Set.of_list (module Tn) [ a; x; y; o ] in
    (a, x, y, Set.mem known_set, ia_ctx, build_c)
  in
  (* Order 1: virtual arm -> materialized arm -> virtual arm on one cached analysis. *)
  let oa1, ox1, oy1, known1, ctx1, build1 = mk_opposite_fixture 3300 in
  let v1, hv1, mv1 = delta (fun () -> run_virtual_arm ~ia_ctx:ctx1 ~build_c:build1 "ac_opp_v1") in
  let v1_snap = store_records v1 in
  let m1, hm1, mm1 = delta (fun () -> run_mat_arm ~ia:oa1 ~build_c:build1 "ac_opp_m1") in
  let v1_again, hv1_2, mv1_2 =
    delta (fun () -> run_virtual_arm ~ia_ctx:ctx1 ~build_c:build1 "ac_opp_v1")
  in
  (* Order 2: materialized arm -> virtual arm -> materialized arm on a fresh cached analysis. *)
  let oa2, ox2, oy2, known2, ctx2, build2 = mk_opposite_fixture 3400 in
  let m2, hm2, mm2 = delta (fun () -> run_mat_arm ~ia:oa2 ~build_c:build2 "ac_opp_m2") in
  let m2_snap = store_records m2 in
  let v2, hv2, mv2 = delta (fun () -> run_virtual_arm ~ia_ctx:ctx2 ~build_c:build2 "ac_opp_v2") in
  let m2_again, hm2_2, mm2_2 = delta (fun () -> run_mat_arm ~ia:oa2 ~build_c:build2 "ac_opp_m2") in
  (* Independent cold references for both Order 1 and Order 2 fixtures. *)
  LL.clear_analysis_cache ();
  let v1_cold = run_virtual_arm ~ia_ctx:ctx1 ~build_c:build1 "ac_opp_v1" in
  LL.clear_analysis_cache ();
  let m1_cold = run_mat_arm ~ia:oa1 ~build_c:build1 "ac_opp_m1" in
  LL.clear_analysis_cache ();
  let m2_cold = run_mat_arm ~ia:oa2 ~build_c:build2 "ac_opp_m2" in
  LL.clear_analysis_cache ();
  let v2_cold = run_virtual_arm ~ia_ctx:ctx2 ~build_c:build2 "ac_opp_v2" in
  p "opposite placement arms share one raw analysis in virtual-then-materialized order"
    (Poly.equal (hv1, mv1) (`Hits 0, `Misses 1)
    && Poly.equal (hm1, mm1) (`Hits 1, `Misses 0)
    && Poly.equal (hv1_2, mv1_2) (`Hits 1, `Misses 0));
  p "opposite placement arms share one raw analysis in materialized-then-virtual order"
    (Poly.equal (hm2, mm2) (`Hits 0, `Misses 1)
    && Poly.equal (hv2, mv2) (`Hits 1, `Misses 0)
    && Poly.equal (hm2_2, mm2_2) (`Hits 1, `Misses 0));
  let virtual_arm_ok ~a ~x ~y o =
    let inputs, _ = fst (LL.input_and_output_nodes (LL.hermetic_copy o)) in
    let is_ro_input tn =
      Option.exists (Map.find o.LL.traced_store tn) ~f:(fun t -> t.LL.read_only)
      && Set.mem inputs tn
    in
    Ll_test.count_get o a = 0
    && Tn.Placements.known_virtual o.LL.optimize_ctx.placements a
    && is_ro_input x && is_ro_input y
  in
  let mat_arm_ok ~a ~x ~y o =
    let inputs, _ = fst (LL.input_and_output_nodes (LL.hermetic_copy o)) in
    let is_absent tn = (not (Map.mem o.LL.traced_store tn)) && not (Set.mem inputs tn) in
    Ll_test.count_get o a > 0
    && Tn.Placements.known_non_virtual o.LL.optimize_ctx.placements a
    && Option.exists (Map.find o.LL.traced_store a) ~f:(fun t ->
        t.LL.read_only && t.LL.read_before_write)
    && Set.mem inputs a && is_absent x && is_absent y
  in
  p "opposite placement arms diverge in residual IR, placements, traced_store and interface"
    (virtual_arm_ok ~a:oa1 ~x:ox1 ~y:oy1 v1
    && mat_arm_ok ~a:oa1 ~x:ox1 ~y:oy1 m1
    && virtual_arm_ok ~a:oa2 ~x:ox2 ~y:oy2 v2
    && mat_arm_ok ~a:oa2 ~x:ox2 ~y:oy2 m2
    && not (equal_records (store_records v1) (store_records m1)));
  p "prior-arm traced_store snapshots are unchanged by opposing specializations and match cold runs"
    (equal_records v1_snap (store_records v1)
    && equal_records m2_snap (store_records m2)
    && arm_equal ~known:known1 v1 v1_again
    && arm_equal ~known:known1 v1 v1_cold
    && arm_equal ~known:known1 m1 m1_cold
    && arm_equal ~known:known2 m2 m2_again
    && arm_equal ~known:known2 m2 m2_cold
    && arm_equal ~known:known2 v2 v2_cold);
  (* Persistent traced_store is shared physically across hermetic_copy while placements stay
     forked. *)
  let hc = LL.hermetic_copy m1 in
  let probe_tn = Ll_test.node_factory ~first_id:3490 ~dims:[| 1 |] () "ac_hc_probe" in
  Tn.Placements.update hc.LL.optimize_ctx.placements probe_tn Tn.Local (Site "999:test-setup");
  p "hermetic_copy shares persistent traced_store physically while forking placements"
    (phys_equal hc.LL.traced_store m1.LL.traced_store
    && Option.is_some (Tn.Placements.get hc.LL.optimize_ctx.placements probe_tn)
    && Option.is_none (Tn.Placements.get m1.LL.optimize_ctx.placements probe_tn));
  (* [equal_traced_array ~alpha_sites:true] requires a consistent symbol bijection across
     [setter_groups]: it accepts independent lowerings with fresh loop symbols while rejecting
     same-cardinality constant-index changes ([x[0]] vs [x[1]]) and non-bijective index collapses
     ([x[i, j]] vs [x[i, i]]). *)
  let eq_x = Ll_test.node_factory ~first_id:3492 ~dims:[| 4; 4 |] () "ac_eq_x" in
  let eq_o = Ll_test.node_factory ~first_id:3493 ~dims:[| 4; 4 |] () "ac_eq_o" in
  List.iter [ eq_x; eq_o ] ~f:materialize;
  let mk_eq_2d ~diag () =
    let i = sym () and j = sym () in
    let idx2 = if diag then iter i else iter j in
    Ll_test.loop_n i 4
      (Ll_test.loop_n j 4
         (Ll_test.set eq_o [| iter i; iter j |] (Ll_test.get eq_x [| iter i; idx2 |])))
  in
  let mk_eq_const k =
    let i = sym () in
    Ll_test.loop_n i 4
      (Ll_test.set eq_o
         [| iter i; Idx.Fixed_idx 0 |]
         (Ll_test.get eq_x [| Idx.Fixed_idx k; Idx.Fixed_idx 0 |]))
  in
  LL.clear_analysis_cache ();
  let eq_ij_1 = Ll_test.optimize ~name:"ac_eq_ij1" (mk_eq_2d ~diag:false ()) in
  LL.clear_analysis_cache ();
  let eq_ij_2 = Ll_test.optimize ~name:"ac_eq_ij2" (mk_eq_2d ~diag:false ()) in
  LL.clear_analysis_cache ();
  let eq_ii = Ll_test.optimize ~name:"ac_eq_ii" (mk_eq_2d ~diag:true ()) in
  LL.clear_analysis_cache ();
  let eq_c0 = Ll_test.optimize ~name:"ac_eq_c0" (mk_eq_const 0) in
  LL.clear_analysis_cache ();
  let eq_c1 = Ll_test.optimize ~name:"ac_eq_c1" (mk_eq_const 1) in
  let ta_ij_1 = Map.find_exn eq_ij_1.LL.traced_store eq_o in
  let ta_ij_2 = Map.find_exn eq_ij_2.LL.traced_store eq_o in
  let ta_ii = Map.find_exn eq_ii.LL.traced_store eq_o in
  let ta_c0 = Map.find_exn eq_c0.LL.traced_store eq_o in
  let ta_c1 = Map.find_exn eq_c1.LL.traced_store eq_o in
  p "equal_traced_array ~alpha_sites:true matches bijective renamings and rejects changed sites"
    ((not (LL.equal_traced_array ta_ij_1 ta_ij_2))
    && LL.equal_traced_array ~alpha_sites:true ta_ij_1 ta_ij_2
    && (not (LL.equal_traced_array ~alpha_sites:true ta_ij_1 ta_ii))
    && not (LL.equal_traced_array ~alpha_sites:true ta_c0 ta_c1));
  (* Dead-loop-only unregistered read and nested inherited known_virtual reference parity
     (ensure_node): virtual_llc drops dead loops (keeping dl_dead absent from traced_store and
     inputs), while a shared-loop template for dl_w retaining a raw Read_get of later candidate dl_v
     (initialized before dl_w's second setter) hits close_replay_scalar -> ensure_node in the
     consumer routine, registering dl_v flagless in traced_store (retained by
     reconcile_traced_store, absent from inputs). *)
  let dl_x = mk "ac_dl_x"
  and dl_dead = mk "ac_dl_dead"
  and dl_v = mk "ac_dl_v"
  and dl_w = mk "ac_dl_w"
  and dl_o = mk "ac_dl_o" in
  List.iter [ dl_x; dl_o ] ~f:materialize;
  Ll_test.virtualize dl_v;
  Ll_test.virtualize dl_w;
  let dl_ctx = LL.empty_optimize_ctx () in
  let i_vw = sym () in
  ignore
    (Ll_test.optimize_in dl_ctx ~name:"ac_dl_vw_prod"
       (loop i_vw
          (seq
             (set i_vw dl_w (Ll_test.add (get i_vw dl_x) (c 1.)))
             (seq
                (set i_vw dl_v (Ll_test.add (get i_vw dl_x) (c 2.)))
                (set i_vw dl_w (Ll_test.add (get i_vw dl_w) (get i_vw dl_v))))))
      : LL.optimized);
  let i_live = sym () and i_dead = sym () in
  let dl_llc =
    seq
      (loop i_live (set i_live dl_o (get i_live dl_w)))
      (Ll_test.loop ~upto:(-1) i_dead (set i_dead dl_o (get i_dead dl_dead)))
  in
  let dl_opt = Ll_test.optimize_in (LL.copy_optimize_ctx dl_ctx) ~name:"ac_dl_cons" dl_llc in
  let dl_inputs, _ = fst (LL.input_and_output_nodes dl_opt) in
  p
    "dead-loop unregistered read and inherited virtual reference keep flagless parity in \
     traced_store"
    ((not (Map.mem dl_opt.LL.traced_store dl_dead))
    && Option.exists (Map.find dl_opt.LL.traced_store dl_v) ~f:(fun t ->
        (not t.LL.read_only) && (not t.LL.has_assignment) && not t.LL.read_before_write)
    && Option.exists (Map.find dl_opt.LL.traced_store dl_w) ~f:(fun t ->
        (not t.LL.has_assignment) && not t.LL.read_before_write)
    && (not (Set.mem dl_inputs dl_dead))
    && (not (Set.mem dl_inputs dl_v))
    && (not (Set.mem dl_inputs dl_w))
    && Set.mem dl_inputs dl_x);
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
      && (not (Map.mem o.LL.traced_store msrc))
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
  p "decision_surface reports a nonempty surface here" (not (List.is_empty surface));
  (* Independent-lowering fissioned fold-back control (strict [Backends.fold_segment_stores] with
     [~alpha_sites:true]): lower a two-stage program twice across [LL.clear_analysis_cache ()] so
     their [setter_groups] carry fresh loop symbols, then compile the second lowering with segments
     derived from the first (modeling [Autotune.rebase] after cache eviction). *)
  let fb_x = NTDSL.init ~l:"ac_fb_x" ~prec:Ir.Ops.single ~o:[ 4 ] ~f:(fun _ -> 1.) () in
  let%op fb_h = fb_x + 1. in
  let%op fb_y = fb_h + 2. in
  Train.set_materialized fb_h.Tensor.value;
  Train.set_materialized fb_y.Tensor.value;
  let fb_comp = Train.forward fb_y in
  let fb_root = Context.auto () in
  LL.clear_analysis_cache ();
  let fb_l1 = Context.lower ~name:"ac_fb_1" fb_root fb_comp Idx.Empty in
  LL.clear_analysis_cache ();
  let fb_l2 = Context.lower ~name:"ac_fb_2" fb_root fb_comp Idx.Empty in
  let fb_o1 = Context.lowered fb_l1 and fb_o2 = Context.lowered fb_l2 in
  let fb_t1 = Map.find_exn fb_o1.LL.traced_store fb_y.Tensor.value in
  let fb_t2 = Map.find_exn fb_o2.LL.traced_store fb_y.Tensor.value in
  let fb_segs1 = LL.flat_lines [ fb_o1.LL.llc ] in
  let fb_code =
    Context.compile_lowered
      ~lowered_transform:(fun o ->
        List.map fb_segs1 ~f:(fun stmt ->
            { fb_o1 with LL.llc = stmt; optimize_ctx = o.LL.optimize_ctx }))
      fb_root fb_l2
  in
  let fb_ctx, fb_routine = Context.link fb_code in
  let fb_vals = Context.get_values (Context.run fb_ctx fb_routine) fb_y.Tensor.value in
  p "strict fold_segment_stores accepts alpha-equivalent independent lowerings after cache eviction"
    (List.length fb_segs1 >= 2
    && (not (LL.equal_traced_array fb_t1 fb_t2))
    && LL.equal_traced_array ~alpha_sites:true fb_t1 fb_t2
    && Array.equal Float.equal fb_vals [| 4.; 4.; 4.; 4. |])

let () =
  phase1 ();
  phase2 ()
