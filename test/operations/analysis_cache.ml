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

let optimize ~requests llc ~static_indices =
  Ll_test.optimize ~requests ~static_indices ~name:"ac_test" llc

(* Runs [f] and reports whether the analysis cache registered a hit (and no miss) for it. *)
let delta f =
  let h0, m0 = LL.analysis_cache_stats () in
  let result = f () in
  let h1, m1 = LL.analysis_cache_stats () in
  (result, `Hits (h1 - h0), `Misses (m1 - m0))

let phase1 () =
  let mk_tns () =
    let x = mk "ac_x" and prod = mk "ac_prod" and oa = mk "ac_oa" and ob = mk "ac_ob" in
    (x, prod, oa, ob)
  in
  let compile ((x, _, oa, ob) as tns) =
    optimize
      ~requests:(List.concat_map [ x; oa; ob ] ~f:Ll_test.stored)
      (build_llc tns) ~static_indices:[]
  in
  let tns = mk_tns () in
  let o1, h1, m1 = delta (fun () -> compile tns) in
  p "first compile misses" (Poly.equal (h1, m1) (`Hits 0, `Misses 1));
  let o2, h2, m2 = delta (fun () -> compile tns) in
  p "alpha-variant sibling lowering hits" (Poly.equal (h2, m2) (`Hits 1, `Misses 0));
  p "hit reproduces the first result exactly"
    (Sexp.equal (LL.sexp_of_t o1.LL.llc) (LL.sexp_of_t o2.LL.llc));
  p "miss/hit pair has distinct source roots" (not (phys_equal o1.LL.source o2.LL.source));
  let _o3, h3, m3 = delta (fun () -> compile (mk_tns ())) in
  p "same structure over different tensor nodes misses" (Poly.equal (h3, m3) (`Hits 0, `Misses 1));
  (* Static symbols key by identity and by their (mutable) range facts. *)
  let mk_static () = Idx.make_static_symbol ~static_range:3 (sym ()) in
  let stns = mk_tns () in
  let sx, _, soa, _ = stns in
  let static = mk_static () in
  let static_llc (ss : Idx.static_symbol) =
    let s = ss.Idx.static_symbol in
    let i = sym () in
    loop i (set i soa (mul (get i sx) (Ll_test.get sx [| iter s |])))
  in
  let _, h4, m4 =
    delta (fun () ->
        optimize
          ~requests:(Ll_test.stored sx @ Ll_test.stored soa)
          (static_llc static) ~static_indices:[ static ])
  in
  p "static-indexed first compile misses" (Poly.equal (h4, m4) (`Hits 0, `Misses 1));
  let _, h5, m5 =
    delta (fun () ->
        optimize
          ~requests:(Ll_test.stored sx @ Ll_test.stored soa)
          (static_llc static) ~static_indices:[ static ])
  in
  p "same static symbol hits" (Poly.equal (h5, m5) (`Hits 1, `Misses 0));
  let static' = mk_static () in
  let _, h6, m6 =
    delta (fun () ->
        optimize
          ~requests:(Ll_test.stored sx @ Ll_test.stored soa)
          (static_llc static') ~static_indices:[ static' ])
  in
  p "a fresh static symbol misses" (Poly.equal (h6, m6) (`Hits 0, `Misses 1));
  Idx.set_static_range static' (Some 2);
  let _, h7, m7 =
    delta (fun () ->
        optimize
          ~requests:(Ll_test.stored sx @ Ll_test.stored soa)
          (static_llc static') ~static_indices:[ static' ])
  in
  p "mutating the static's range misses" (Poly.equal (h7, m7) (`Hits 0, `Misses 1));
  (* ahrefs/ocannl#1000 Slice 1: sibling specializations over one cached analysis with an inherited
     template reading unmentioned operands share the analysis and keep reconciled inputs and
     traced_store hermetic. *)
  let ia = Ll_test.node_factory ~first_id:3200 ~dims:[| 4; 4 |] () "ac_ia" in
  let ix = Ll_test.node_factory ~first_id:3210 ~dims:[| 4 |] () "ac_ix" in
  let iy = Ll_test.node_factory ~first_id:3220 ~dims:[| 4 |] () "ac_iy" in
  let io = Ll_test.node_factory ~first_id:3230 ~dims:[| 4; 4 |] () "ac_io" in
  let inh_ctx = LL.empty_optimize_ctx () in
  let i = sym () and j = sym () in
  let _, inh_ctx =
    Ll_test.optimize_chain
      ~requests:(Ll_test.stored ix @ Ll_test.stored iy)
      inh_ctx ~name:"ac_inh_prod"
      (Ll_test.loop_n i 4
         (Ll_test.loop_n j 4
            (Ll_test.set ia
               [| iter i; iter j |]
               (Ll_test.add
                  (Ll_test.get ix [| iter i |])
                  (Ll_test.add (Ll_test.get iy [| iter j |]) (Ll_test.tag i j))))))
  in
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
        Ll_test.optimize_in ~requests:(Ll_test.stored io) inh_ctx ~name:"ac_inh_cons1"
          (build_consumer ()))
  in
  p "inherited-template consumer first compile misses" (Poly.equal (h8, m8) (`Hits 0, `Misses 1));
  let inh2, h9, m9 =
    delta (fun () ->
        Ll_test.optimize_in ~requests:(Ll_test.stored io) inh_ctx ~name:"ac_inh_cons2"
          (build_consumer ()))
  in
  p "inherited-template alpha-variant sibling hits" (Poly.equal (h9, m9) (`Hits 1, `Misses 0));
  p_all "inherited-template sibling specializations both reconcile unmentioned inputs read_only"
    [ inh1; inh2 ] ~f:(fun o ->
      let inputs, _ = fst (LL.input_and_output_nodes (Ll_test.sealed o)) in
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
  let run_virtual_arm ~ia_ctx ~build_c name = build_c ia_ctx name in
  let run_mat_arm ~ia ~build_c name =
    let ctx = LL.empty_optimize_ctx () in
    let ctx = LL.decide_materialized ctx [ ia ] in
    build_c ctx name
  in
  let mk_opposite_fixture first_id =
    let a = Ll_test.node_factory ~first_id ~dims:[| 4; 4 |] () "ac_opp_a" in
    let x = Ll_test.node_factory ~first_id:(first_id + 10) ~dims:[| 4 |] () "ac_opp_x" in
    let y = Ll_test.node_factory ~first_id:(first_id + 20) ~dims:[| 4 |] () "ac_opp_y" in
    let o = Ll_test.node_factory ~first_id:(first_id + 30) ~dims:[| 4; 4 |] () "ac_opp_o" in
    let ia_ctx = LL.empty_optimize_ctx () in
    let i = sym () and j = sym () in
    let _, ia_ctx =
      Ll_test.optimize_chain
        ~requests:(Ll_test.stored x @ Ll_test.stored y)
        ia_ctx ~name:"ac_opp_prod"
        (Ll_test.loop_n i 4
           (Ll_test.loop_n j 4
              (Ll_test.set a
                 [| iter i; iter j |]
                 (Ll_test.add
                    (Ll_test.get x [| iter i |])
                    (Ll_test.add (Ll_test.get y [| iter j |]) (Ll_test.tag i j))))))
    in
    let build_c ctx name =
      let i' = sym () and j' = sym () in
      Ll_test.optimize_in ~requests:(Ll_test.stored o) ctx ~name
      @@ Ll_test.loop_n i' 4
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
    let inputs, _ = fst (LL.input_and_output_nodes (Ll_test.sealed o)) in
    let is_ro_input tn =
      Option.exists (Map.find o.LL.traced_store tn) ~f:(fun t -> t.LL.read_only)
      && Set.mem inputs tn
    in
    Ll_test.count_get o a = 0
    && Tn.Placements.known_virtual o.LL.optimize_ctx.placements a
    && is_ro_input x && is_ro_input y
  in
  let mat_arm_ok ~a ~x ~y o =
    let inputs, _ = fst (LL.input_and_output_nodes (Ll_test.sealed o)) in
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
  let probe_tn = Ll_test.node_factory ~first_id:3490 ~dims:[| 1 |] () "ac_hc_probe" in
  let hc =
    {
      m1 with
      LL.optimize_ctx = LL.place m1.LL.optimize_ctx probe_tn Tn.Local (Site "999:test-setup");
    }
  in
  p "a placement added to a derived state shares the traced_store and leaves the original's alone"
    (phys_equal hc.LL.traced_store m1.LL.traced_store
    && Option.is_some (Tn.Placements.get hc.LL.optimize_ctx.placements probe_tn)
    && Option.is_none (Tn.Placements.get m1.LL.optimize_ctx.placements probe_tn));
  (* gh-ocannl-3011: the consumer's store holds the nodes its own code mentions, not those only a
     replayed template does. [dl_w]'s template keeps a raw read of the later candidate [dl_v]
     (initialized before [dl_w]'s second setter), so the consumer replays [dl_v] without naming it;
     [dl_dead] is read only in a loop the virtualizer drops. *)
  let dl_x = mk "ac_dl_x"
  and dl_dead = mk "ac_dl_dead"
  and dl_v = mk "ac_dl_v"
  and dl_w = mk "ac_dl_w"
  and dl_o = mk "ac_dl_o" in
  let dl_producer ~v ~w =
    let i = sym () in
    loop i
      (seq
         (set i w (Ll_test.add (get i dl_x) (c 1.)))
         (seq
            (set i v (Ll_test.add (get i dl_x) (c 2.)))
            (set i w (Ll_test.add (get i w) (get i v)))))
  in
  let dl_consumer ~w =
    let i_live = sym () and i_dead = sym () in
    seq
      (loop i_live (set i_live dl_o (get i_live w)))
      (Ll_test.loop ~upto:(-1) i_dead (set i_dead dl_o (get i_dead dl_dead)))
  in
  let _, dl_ctx =
    Ll_test.optimize_chain
      ~requests:(Ll_test.stored dl_x @ Ll_test.inlined dl_v @ Ll_test.inlined dl_w)
      (LL.empty_optimize_ctx ()) ~name:"ac_dl_vw_prod" (dl_producer ~v:dl_v ~w:dl_w)
  in
  p "the inherited template reads the virtual node the consumer does not mention"
    (List.exists (Map.find_multi dl_ctx.LL.computations dl_w) ~f:(fun (_, body) ->
         Ll_test.count_scalar body ~f:(function LL.Get (tn, _) -> Tn.equal tn dl_v | _ -> false)
         > 0));
  let dl_opt =
    Ll_test.optimize_in ~requests:(Ll_test.stored dl_o) dl_ctx ~name:"ac_dl_cons"
      (dl_consumer ~w:dl_w)
  in
  let dl_inputs, dl_outputs = fst (LL.input_and_output_nodes (Ll_test.sealed dl_opt)) in
  let dl_entry = Map.find dl_opt.LL.traced_store in
  p_all "a node only a replayed template or a dropped loop mentions has no traced_store entry"
    [ dl_v; dl_dead ] ~f:(fun tn -> Option.is_none (dl_entry tn) && not (Set.mem dl_inputs tn));
  p "an inherited virtual node the routine reads keeps its raw entry and is no input"
    (Option.exists (dl_entry dl_w) ~f:(fun t -> t.LL.read_by_other && not t.LL.has_assignment)
    && not (Set.mem dl_inputs dl_w));
  p "the replayed template's leaf is a read-only input"
    (Option.exists (dl_entry dl_x) ~f:(fun t -> t.LL.read_only)
    && Set.mem dl_inputs dl_x && Set.mem dl_outputs dl_o);
  let dl_xs = [| 2.; 5.; 11. |] in
  let dl_run ~name o =
    Ll_test.execute ~name o ~seed:[ (dl_x, dl_xs); (dl_o, Ll_test.blank 3) ] ~read:[ dl_o ]
  in
  let dl_got = dl_run ~name:"ac_dl_cons" dl_opt in
  let dl_mv = mk "ac_dl_mv" and dl_mw = mk "ac_dl_mw" in
  let dl_mat =
    Ll_test.optimize
      ~requests:(Ll_test.stored dl_x @ Ll_test.stored dl_o)
      ~materialized:[ dl_mv; dl_mw ] ~name:"ac_dl_mat"
      (seq (dl_producer ~v:dl_mv ~w:dl_mw) (dl_consumer ~w:dl_mw))
  in
  p "the replayed consumer computes 2x + 3, as its materialized run does"
    (Ll_test.same dl_got [ Array.map dl_xs ~f:(fun x -> (2. *. x) +. 3.) ]
    && Ll_test.same dl_got (dl_run ~name:"ac_dl_mat" dl_mat));
  (* gh-ocannl-3011: pricing the inline flip of the capped [rw_a] walks its raw loop again, and with
     it the setter of the unread sibling [rw_v]. The final code dropped that setter, and with it the
     only read of [rw_z]: the re-walk must not take the missing entry for a refusal. *)
  let rw_x = mk "ac_rw_x"
  and rw_z = mk "ac_rw_z"
  and rw_v = mk "ac_rw_v"
  and rw_a = mk "ac_rw_a"
  and rw_o = mk "ac_rw_o" in
  let rw_opt =
    let i = sym () and r = sym () and j = sym () in
    Ll_test.optimize
      ~requests:(List.concat_map [ rw_x; rw_z; rw_o ] ~f:Ll_test.stored)
      ~name:"ac_rw"
      (seq
         (loop i
            (seq
               (set i rw_v (Ll_test.add (get i rw_z) (c 1.)))
               (seq
                  (set i rw_a (c 0.))
                  (Ll_test.loop_n r 20 (set i rw_a (Ll_test.add (get i rw_a) (get i rw_x)))))))
         (loop j (set j rw_o (get j rw_a))))
  in
  p "a raw read the final code dropped refuses no inline flip"
    (Ll_test.known_non_virtual rw_opt rw_a
    && (not (Map.mem rw_opt.LL.traced_store rw_z))
    && List.exists rw_opt.LL.flip_candidates ~f:(fun fc ->
        Tn.equal fc.LL.fc_tn rw_a
        && List.exists fc.LL.fc_alternatives ~f:(fun fa ->
            Tn.Search_request.equal fa.LL.fa_flip Inline && Option.is_none fa.LL.fa_refused)));
  (* Get_merge_buffer analysis reuse keeps the merge source out of traced_store and unplaced. *)
  let msrc = mk "ac_msrc" and mout = mk "ac_mout" in
  let build_merge () =
    let i = sym () in
    loop i
      (set i mout
         (Ll_test.add (LL.Get_merge_buffer (msrc, Idx.Index_vec.singleton (iter i))) (c 1.)))
  in
  let mo1, h10, m10 =
    delta (fun () -> optimize ~requests:(Ll_test.stored mout) (build_merge ()) ~static_indices:[])
  in
  p "merge-buffer first compile misses" (Poly.equal (h10, m10) (`Hits 0, `Misses 1));
  let mo2, h11, m11 =
    delta (fun () -> optimize ~requests:(Ll_test.stored mout) (build_merge ()) ~static_indices:[])
  in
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
  (* Scheduled registry: a segment may add nodes to the store of the lowering being compiled and may
     not change an entry, whatever [source] it carries (gh-ocannl-3012). [fb_l1] and [fb_l2] are two
     lowerings of one program with no analysis shared between them, so their stores hold distinct
     records. *)
  let fb_x = NTDSL.init ~l:"ac_fb_x" ~prec:Ir.Ops.single ~o:[ 4 ] ~f:(fun _ -> 1.) () in
  let%op fb_h = fb_x + 1. in
  let%op fb_y = fb_h + 2. in
  let fb_comp =
    Train.forward fb_y |> Ir.Assignments.with_requests [ (fb_h.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let fb_root = Context.auto () in
  let fb_lower name =
    LL.clear_analysis_cache ();
    Context.lower ~name fb_root fb_comp Idx.Empty
  in
  let fb_l1 = fb_lower "ac_fb_1" and fb_l2 = fb_lower "ac_fb_2" in
  let fb_o1 = Context.lowered fb_l1 and fb_o2 = Context.lowered fb_l2 in
  let rebased = Context.rebase_lowering ~base:fb_o1 fb_l2 in
  let slices (o : LL.optimized) = LL.Scheduled.cut o (LL.flat_lines [ o.LL.llc ]) in
  let with_changed_entry o =
    let tn = fb_y.Tensor.value in
    let entry = Map.find_exn o.LL.traced_store tn in
    let changed = { entry with LL.read_only = not entry.LL.read_only } in
    { o with LL.traced_store = Map.set o.LL.traced_store ~key:tn ~data:changed }
  in
  let changed_slices o = slices (with_changed_entry o) in
  let refuses_change ?(nodes = [ fb_y.Tensor.value ]) f =
    match f () with
    | _ -> false
    | exception Invalid_argument msg ->
        List.exists nodes ~f:(fun tn ->
            String.is_substring msg
              ~substring:
                (Stdlib.Format.asprintf "modified existing traced_array record for %a"
                   Tn.Debug_name.pp (Tn.debug_name tn)))
  in
  let refused ?nodes lowering lowered_transform =
    refuses_change ?nodes (fun () ->
        Context.compile_lowered ~kernels_transform:lowered_transform fb_root lowering)
  in
  p "the fold-back fixture has several segments and two lowerings that share no source"
    (List.length (LL.Scheduled.kernels (slices fb_o1)) >= 2
    && not (phys_equal fb_o1.LL.source fb_o2.LL.source));
  p "a segment that changes an entry is refused on the lowering" (refused fb_l1 changed_slices);
  p "a segment that changes an entry is refused on a rebased lowering"
    (refused rebased changed_slices);
  p "a segment that changes an entry is refused when its transform replaced the source"
    (refused fb_l1 (fun o -> changed_slices { o with LL.source = fb_o2.LL.source }));
  p "compile_lowered refuses a single segment that changes an entry"
    (refuses_change (fun () ->
         Context.compile_lowered
           ~lowered_transform:(fun o -> [ with_changed_entry o ])
           fb_root fb_l1));
  p "link_delta refuses a single segment that changes an entry"
    (refuses_change (fun () ->
         Context.link_delta fb_root fb_o1 (LL.Scheduled.whole (with_changed_entry fb_o1))));
  let arity f =
    match f () with
    | _ -> false
    | exception Invalid_argument msg -> String.is_substring msg ~substring:"kernels_transform"
  in
  p_all "the singleton adapter rejects empty and multiple kernels"
    [ []; [ fb_o1; fb_o1 ] ]
    ~f:(fun outputs ->
      arity (fun () -> Context.compile_lowered ~lowered_transform:(fun _ -> outputs) fb_root fb_l1));
  p "the raising API refuses simultaneous transform arguments"
    (arity (fun () ->
         Context.compile_lowered
           ~lowered_transform:(fun o -> [ o ])
           ~kernels_transform:LL.Scheduled.whole fb_root fb_l1));
  let minted =
    mk ~kind:(Minted { role = Minted_device; by = Site "99:test-setup" }) "ac_fb_minted"
  in
  let add_node (seg : LL.optimized) =
    {
      seg with
      LL.traced_store =
        Map.set seg.LL.traced_store ~key:minted ~data:(LL.default_traced_array minted);
    }
  in
  (* The extra node has no code references, so removing its entry models a projected store without
     leaving a dangling access. Observe the link itself, after the segment census. *)
  let singleton lowering transform =
    let lowered = Context.lowered lowering in
    let lowered_transform o = [ transform o ] in
    let delta = Context.link_delta fb_root lowered (LL.Scheduled.whole (transform lowered)) in
    let ctx, _ = Context.link (Context.compile_lowered ~lowered_transform fb_root lowering) in
    (Context.mem ctx minted, delta.ld_working_bytes)
  in
  let baseline = Context.link_delta fb_root fb_o1 (LL.Scheduled.whole fb_o1) in
  let allocated, added_bytes = singleton fb_l1 add_node in
  p "a single segment can add a node to both the link and its plan"
    (allocated && added_bytes > baseline.ld_working_bytes);
  let expanded = Context.rebase_lowering ~base:(add_node fb_o1) fb_l2 in
  let retained, dropped_bytes =
    singleton expanded (fun o -> { o with LL.traced_store = Map.remove o.LL.traced_store minted })
  in
  p "the link and its plan leave a single segment's dropped entry absent"
    ((not retained) && dropped_bytes = baseline.ld_working_bytes);
  p "two segments that add a node under two records are refused"
    (refused ~nodes:[ minted ] fb_l1 (fun o ->
         LL.Scheduled.build_exn o.LL.optimize_ctx (LL.flat_lines [ o.llc ])
           ~f:(fun optimize_ctx _ llc -> add_node { o with llc; optimize_ctx })));
  let base_segments (o : LL.optimized) =
    slices { fb_o1 with LL.optimize_ctx = o.LL.optimize_ctx }
  in
  p "the base's segments are refused on an independent lowering"
    (refused ~nodes:(Map.keys fb_o1.traced_store) fb_l2 base_segments);
  let fb_ctx, fb_routine =
    Context.link (Context.compile_lowered ~kernels_transform:base_segments fb_root rebased)
  in
  p_all2 "the base's segments compile and compute on a lowering rebased on it"
    (Context.get_values (Context.run fb_ctx fb_routine) fb_y.Tensor.value)
    [| 4.; 4.; 4.; 4. |] ~f:Float.equal

let () =
  phase1 ();
  phase2 ()
