(* gh-ocannl-769: a backend syntax callback may render another procedure before the outer renderer
   resumes. The inner compile must not replace the outer traversal's state. *)
open Base
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Cs = Ir.C_syntax
module B = Ll_builders

let node = B.node_factory ~first_id:76900 ~dims:[| 2 |] ()
let scratch = node "reentrant_scratch"
let output = node "reentrant_output"
let source = node "reentrant_source"
let index = B.sym ()

let outer =
  B.seq (B.zero scratch)
    (B.seq
       (B.loop ~upto:1 index
          (B.seq
             (B.set output
                [| B.fixed 0 |]
                (B.add (B.get output [| B.fixed 0 |]) (B.get source [| B.iter index |])))
             (B.set scratch [| B.iter index |] (LL.Constant 7.))))
       (B.zero scratch))

let optimized llc nodes =
  let locals, buffers = List.partition_tf nodes ~f:(Tn.equal scratch) in
  let traced_store =
    List.fold nodes
      ~init:(Map.empty (module Tn))
      ~f:(fun acc tn ->
        Map.set acc ~key:tn
          ~data:
            { (LL.default_traced_array tn) with LL.zero_initialized_by_code = Tn.equal tn scratch })
  in
  B.sealed
    {
      LL.traced_store;
      llc;
      optimize_ctx =
        B.admit ~locals ~requests:(List.concat_map buffers ~f:B.stored) (LL.empty_optimize_ctx ());
      merge_node = None;
      workgroup_shared = Set.empty (module Tn);
      simdgroup_fragments = Set.empty (module Tn);
      masked_fragments = Set.empty (module Tn);
      swizzled = Map.empty (module Tn);
      pipelined = Map.empty (module Tn);
      privatized_tiles = [];
      zero_fringe = Set.empty (module Tn);
      flip_candidates = [];
      spliced_rbw = Set.empty (module Tn);
      source = llc;
    }

let outer_proc = optimized outer [ scratch; output; source ]
let inner_proc = optimized LL.Noop []
let on_binop = ref (fun () -> ())

module Config = struct
  include Cs.Pure_C_config (struct
    let procs = [| outer; LL.Noop |]
    let full_printf_support = true
  end)

  let volatile_serial_accumulation = true

  let binop_syntax prec op a b =
    !on_binop ();
    Cs.default_binop_syntax prec op a b
end

module Syntax = Cs.C_syntax (Config)

let render name proc =
  let _, doc, _ =
    Syntax.compile_proc (Ir.Schedule.or_decline_kernel (Syntax.check_kernel ~name [] proc))
  in
  Syntax.doc_to_string doc

let zero_stores text =
  List.count (String.split_lines text) ~f:(fun line ->
      String.is_substring line ~substring:"reentrant_scratch["
      && String.is_substring line ~substring:"] = (float)(0.0)")

let () =
  let baseline, baseline_census = Cs.with_volatility_census (fun () -> render "outer" outer_proc) in
  p "baseline retains the genuine second whole-node zero" (zero_stores baseline = 1);
  p "baseline exercises volatile device RMW rendering" (baseline_census.volatile_rmw_reads = 1);
  let nested_calls = ref 0 in
  (on_binop :=
     fun () ->
       (on_binop := fun () -> ());
       Int.incr nested_calls;
       ignore (render "inner" inner_proc : string));
  let nested, census = Cs.with_volatility_census (fun () -> render "outer" outer_proc) in
  p "the nested compile ran while rendering the outer expression" (!nested_calls = 1);
  p "nested rendering retains the outer genuine second whole-node zero" (zero_stores nested = 1);
  p "nested rendering preserves the outer volatility decision" (census.volatile_rmw_reads = 1);
  p_all "nested rendering attributes every outer volatility site to its own kernel" census.entries
    ~f:(fun (name, _) -> String.equal name "outer");
  (* A callback fails after the inner compile has finished: a fresh compile still starts clean. *)
  (on_binop :=
     fun () ->
       (on_binop := fun () -> ());
       ignore (render "inner_failure" inner_proc : string);
       raise Stdlib.Exit);
  let failed =
    try
      ignore (render "interrupted" outer_proc : string);
      false
    with Stdlib.Exit -> true
  in
  p "the exception control interrupts emission" failed;
  let recovered, recovered_census =
    Cs.with_volatility_census (fun () -> render "recovered" outer_proc)
  in
  p "rendering after an interrupted compile starts with fresh traversal state"
    (zero_stores recovered = 1 && recovered_census.volatile_rmw_reads = 1);
  p_all "recovery records only the recovered kernel" recovered_census.entries ~f:(fun (name, _) ->
      String.equal name "recovered")

(* Negative control: reproduce the old inner-compile reset against an explicitly shared outer cell.
   The same emitted-code observation must see the missing re-zero. *)
let () =
  let ctx = Syntax.create_render_ctx ~name:"shared_control" outer_proc in
  (on_binop :=
     fun () ->
       (on_binop := fun () -> ());
       Hash_set.clear (Syntax.zero_out_seen ctx));
  let broken = Syntax.doc_to_string (Syntax.compile_main ctx outer) in
  p "the negative control detects the old shared zero-state reset" (zero_stores broken = 0)

(* No compiler/global fresh-id allocation is needed to overlap collection brackets. The main domain
   holds its bracket open while a child completes its own, deterministically exposing a
   process-global collector without relying on scheduling sleeps. *)
let () =
  let (), outer =
    Cs.with_census (fun () ->
        Cs.mma_census () := [ ("main", Cs.Mma_scalar_fallback) ];
        Cs.mma_scope_census () := [ "main" ];
        let inner =
          Stdlib.Domain.spawn (fun () ->
              let (), summary =
                Cs.with_census (fun () ->
                    Cs.mma_census () := [ ("child", Cs.Mma_register_tiled) ];
                    Cs.mma_scope_census () := [ "child"; "child" ])
              in
              summary)
        in
        let child = Stdlib.Domain.join inner in
        p "a child domain summarizes only its own renderings"
          (child.statements = 1 && child.scalar_fallbacks = 0 && child.fragment_scopes = 2))
  in
  p "a main-domain census excludes a child domain's renderings"
    (outer.statements = 1 && outer.scalar_fallbacks = 1 && outer.fragment_scopes = 1);
  p_all "main-domain attribution survives overlapping collection brackets" outer.renderings
    ~f:(fun (name, _) -> String.equal name "main")

(* gh-ocannl-1707: the persistent-fragment scope census nests as the statement census does: an inner
   bracket summarizes its own scopes, and they count toward the enclosing one too. *)
let () =
  let inner = ref Cs.empty_mma_summary in
  let (), outer =
    Cs.with_census (fun () ->
        Cs.mma_scope_census () := [ "outer" ];
        let (), summary = Cs.with_census (fun () -> Cs.mma_scope_census () := [ "inner" ]) in
        inner := summary)
  in
  p
    "a nested census counts its own persistent-fragment scopes, and the enclosing one counts them \
     too"
    (!inner.fragment_scopes = 1 && outer.fragment_scopes = 2)

let () =
  let (), _ =
    Cs.with_peel_census (fun () ->
        let outer = Syntax.create_render_ctx ~name:"suspended" outer_proc in
        Syntax.peel_census_enabled outer := false;
        let inner = Syntax.create_render_ctx ~name:"inner_collecting" inner_proc in
        p "suspending the outer peel census does not suspend a nested compile"
          (!(Syntax.peel_census_enabled inner) && not !(Syntax.peel_census_enabled outer)))
  in
  ()

(* gh-ocannl-724: emission-level invariants of {!Cs.render_summary} — every tensor-write emitter
   records its store, discarded projection operands are excluded from reads, unconsumed zero-seeds
   preserve emission order, discarded [debug_float] renders do not duplicate loops, peel provenance
   is scoped to the closing store occurrence, and [render_census_enabled] is read live at emission
   time for body-only [compile_main] callers. *)
let () =
  let module Ops = Ir.Ops in
  let prec = Ops.single in
  let render_pure ?(vec_bytes = 0) ~name ~nodes llc =
    let opt = optimized llc nodes in
    let module S = Cs.C_syntax (struct
      include Cs.Pure_C_config (struct
        let procs = [| opt.LL.llc |]
        let full_printf_support = true
      end)

      let vector_file = { Ir.Vector_file.bytes = vec_bytes; registers = 16 }
    end) in
    let _, summary =
      Cs.with_render_census (fun () ->
          ignore (S.compile_proc (Ir.Schedule.or_decline_kernel (S.check_kernel ~name [] opt))))
    in
    summary
  in
  let rnode = B.node_factory ~first_id:724_100_000 ~dims:[| 16 |] () in
  let r_out = rnode "rc_out"
  and r_src = rnode "rc_src"
  and r_idx = B.node_factory ~first_id:724_100_100 ~dims:[| 4 |] () "rc_idx" in
  let ri = B.sym () in
  (* 1. Set_dynamic, Set_from_vec, and try_vectorize packed stores all record store entries. *)
  let dyn_summary =
    render_pure ~name:"rc_set_dynamic" ~nodes:[ r_out; r_src ]
      (B.scatter ~tn:r_out
         ~idcs:[| B.fixed 0 |]
         ~dyn_axis:0
         ~dyn_value:(LL.Embed_index (B.fixed 1), B.iprec ())
         (B.get r_src [| B.fixed 0 |]))
  in
  p "Set_dynamic records its store entry and source read"
    (match dyn_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_plain; reads; _ } ] ->
        tn_uid = r_out.Tn.uid
        && List.equal (fun (u1, c1) (u2, c2) -> u1 = u2 && c1 = c2) reads [ (r_src.Tn.uid, 1) ]
    | _ -> false);
  let vec_unop_summary =
    render_pure ~name:"rc_set_from_vec" ~nodes:[ r_out ]
      (B.set_from_vec ~length:4 ~vec_unop:Ops.Uint4x32_to_prec_uniform r_out
         [| B.fixed 0 |]
         (LL.Constant_bits 0L, Ops.uint4x32))
  in
  p "Set_from_vec records its store entry"
    (match vec_unop_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_plain; _ } ] -> tn_uid = r_out.Tn.uid
    | _ -> false);
  let packed_summary =
    render_pure ~vec_bytes:16 ~name:"rc_try_vectorize" ~nodes:[ r_out; r_src ]
      (B.loop ~upto:15 ~axis:LL.Vectorized ri
         (B.set r_out [| B.iter ri |] (B.get r_src [| B.iter ri |])))
  in
  p "try_vectorize records its packed main-loop store beside Render_simd_elementwise"
    ((match packed_summary.Cs.loops with
       | [ { Cs.rendering = Cs.Render_simd_elementwise { lanes = 4 }; _ } ] -> true
       | _ -> false)
    && List.count packed_summary.Cs.stores ~f:(fun e ->
           e.Cs.tn_uid = r_out.Tn.uid && Cs.equal_store_rendering e.Cs.rendering Cs.Store_plain)
       >= 2);
  (* 2. Discarded projection operand (Arg1) does not turn a plain store into Store_rmw. *)
  let proj_summary =
    render_pure ~name:"rc_arg1_proj" ~nodes:[ r_out ]
      (B.set r_out
         [| B.fixed 0 |]
         (LL.Binop (Ops.Arg1, (LL.Constant 1.0, prec), (B.get r_out [| B.fixed 0 |], prec))))
  in
  p "discarded Arg1 operand is excluded from store read counts"
    (match proj_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_plain; reads = []; _ } ] -> tn_uid = r_out.Tn.uid
    | _ -> false);
  (* 3. Unconsumed zero seed preserves emission order: zero store appears before SIMD epilogue. *)
  let z_out = B.node_factory ~first_id:724_100_200 ~dims:[| 1 |] () "rc_zout" in
  let z_i = B.sym () in
  let z_summary =
    render_pure ~vec_bytes:16 ~name:"rc_unconsumed_zero" ~nodes:[ z_out; r_src ]
      (B.seq (B.zero z_out)
         (B.loop ~upto:15 ~axis:LL.Vectorized z_i
            (B.set z_out
               [| B.fixed 0 |]
               (B.add (B.get z_out [| B.fixed 0 |]) (B.get r_src [| B.iter z_i |])))))
  in
  p "unconsumed zero seed records the zero clear before the SIMD reduction epilogue"
    (match z_summary.Cs.stores with
    | [
     { Cs.tn_uid = u1; rendering = Cs.Store_plain; _ };
     { Cs.tn_uid = u2; rendering = Cs.Store_simd_epilogue; _ };
    ] ->
        u1 = z_out.Tn.uid && u2 = z_out.Tn.uid
    | _ -> false);
  (* 4. Discarded debug_float rendering of a Get_dynamic index Local_scope does not duplicate
     loops. *)
  let dbg_i = B.sym () in
  let dbg_sid = { LL.tn = r_idx; scope_id = 72401 } in
  let dbg_idx_scope =
    B.scope_of dbg_sid
      (B.seq
         (LL.Set_local (dbg_sid, LL.Constant 0.0))
         (B.loop ~upto:1 dbg_i (LL.Set_local (dbg_sid, LL.Constant 1.0))))
  in
  let dbg_llc =
    B.set r_out
      [| B.fixed 0 |]
      (B.gather ~tn:r_src ~idcs:[| B.fixed 0 |] ~dyn_axis:0 ~dyn_value:(dbg_idx_scope, prec))
  in
  let saved_dbg = Utils.settings.debug_log_from_routines and saved_lvl = Utils.settings.log_level in
  let dbg_summary =
    Exn.protect
      ~f:(fun () ->
        Utils.settings.debug_log_from_routines <- true;
        Utils.settings.log_level <- 2;
        render_pure ~name:"rc_debug_gather_scope" ~nodes:[ r_out; r_src ] dbg_llc)
      ~finally:(fun () ->
        Utils.settings.debug_log_from_routines <- saved_dbg;
        Utils.settings.log_level <- saved_lvl)
  in
  p "discarded debug_float Get_dynamic definitions do not duplicate loop census entries"
    (List.length dbg_summary.Cs.loops = 1);
  (* 5. Peel provenance is scoped to the closing store occurrence: a later unpeeled Local_scope
     reusing the same scope_id reports peeled = false. *)
  let p_out = B.node_factory ~first_id:724_100_300 ~dims:[| 2 |] () "rc_pout" in
  let p_k = B.sym () in
  let shared_sid = { LL.tn = p_out; scope_id = 72402 } in
  let hoisted_scope =
    B.scope_of
      ~orig_indices:[| B.fixed 0 |]
      ~mint:LL.Schedule_minted shared_sid
      (B.seq
         (LL.Set_local (shared_sid, B.get p_out [| B.fixed 0 |]))
         (LL.Set_local (shared_sid, B.add (LL.Get_local shared_sid) (B.get r_src [| B.iter p_k |]))))
  in
  let unpeeled_scope =
    B.scope_of
      ~orig_indices:[| B.fixed 1 |]
      ~mint:LL.Schedule_minted shared_sid
      (LL.Set_local (shared_sid, LL.Constant 2.0))
  in
  let reuse_summary =
    render_pure ~name:"rc_scope_reuse" ~nodes:[ p_out; r_src ]
      (B.seq
         (B.loop ~upto:3 p_k (B.set p_out [| B.fixed 0 |] hoisted_scope))
         (B.set p_out [| B.fixed 1 |] unpeeled_scope))
  in
  p "peel provenance is scoped to the closing store, not leaked to later uses of the same scope_id"
    (match reuse_summary.Cs.stores with
    | [
     { Cs.rendering = Cs.Store_from_scope { peeled = true; _ }; _ };
     { Cs.rendering = Cs.Store_from_scope { peeled = false; _ }; _ };
    ] ->
        true
    | _ -> false);
  (* 6. Body-only compile_main reads render_census_enabled live at emission time. *)
  let live_llc = B.loop ~upto:1 ri (B.set r_out [| B.iter ri |] (LL.Constant 3.0)) in
  let live_opt = optimized live_llc [ r_out ] in
  let module Live_syntax = Cs.C_syntax (Cs.Pure_C_config (struct
    let procs = [| live_opt.LL.llc |]
    let full_printf_support = true
  end))
  in
  let pre_ctx = Live_syntax.create_render_ctx ~name:"rc_live_switch" live_opt in
  let (), inside_summary =
    Cs.with_render_census (fun () -> ignore (Live_syntax.compile_main pre_ctx live_opt.LL.llc))
  in
  ignore (Live_syntax.compile_main pre_ctx live_opt.LL.llc);
  p "create_render_ctx before with_render_census still records compile_main inside the bracket"
    (List.length inside_summary.Cs.loops = 1 && List.length inside_summary.Cs.stores = 1);
  Verdict.p_empty "compile_main after with_render_census closes appends nothing to the loop global"
    ~over:inside_summary.Cs.loops
    !(Cs.render_loop_census ());
  Verdict.p_empty "compile_main after with_render_census closes appends nothing to the store global"
    ~over:inside_summary.Cs.stores
    !(Cs.render_store_census ());
  (* 7. Sibling Local_scope operands emitted in Scope_order.plan order (sorted by scope_id) report
     their loop census entries in emission order, not operand traversal order. *)
  let sid_hi = { LL.tn = r_idx; scope_id = 72412 }
  and sid_lo = { LL.tn = r_idx; scope_id = 72411 } in
  let l_hi = B.sym () and l_lo = B.sym () in
  let scope_hi =
    B.scope_of sid_hi
      (B.seq
         (LL.Set_local (sid_hi, LL.Constant 0.0))
         (B.loop ~upto:1 ~axis:LL.Unrolled l_hi
            (LL.Set_local (sid_hi, B.add (LL.Get_local sid_hi) (B.get r_src [| B.iter l_hi |])))))
  in
  let scope_lo =
    B.scope_of sid_lo
      (B.seq
         (LL.Set_local (sid_lo, LL.Constant 0.0))
         (B.loop ~upto:2 ~axis:LL.Serial l_lo
            (LL.Set_local (sid_lo, B.add (LL.Get_local sid_lo) (B.get r_src [| B.iter l_lo |])))))
  in
  let sibling_summary =
    render_pure ~name:"rc_sibling_scope_order" ~nodes:[ r_out; r_src ]
      (B.set r_out [| B.fixed 0 |] (B.add scope_hi scope_lo))
  in
  p "sibling Local_scope operands record loop census entries in Scope_order emission order"
    (match sibling_summary.Cs.loops with
    | [
     { Cs.rendering = Cs.Render_serial; _ }; { Cs.rendering = Cs.Render_unrolled { copies = 2 }; _ };
    ] ->
        true
    | _ -> false);
  (* 8. A shared Local_scope referenced twice in one statement is emitted once by Scope_order.plan,
     so its reads are counted once rather than per operand occurrence. *)
  let dup_summary =
    render_pure ~name:"rc_shared_scope_reads" ~nodes:[ r_out; r_src ]
      (B.set r_out [| B.fixed 0 |] (B.add scope_lo scope_lo))
  in
  p "shared Local_scope referenced twice in one statement counts its reads once"
    (match dup_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_plain; reads; _ } ] ->
        tn_uid = r_out.Tn.uid
        && List.equal (fun (u1, c1) (u2, c2) -> u1 = u2 && c1 = c2) reads [ (r_src.Tn.uid, 1) ]
    | _ -> false);
  (* 9. Unrolled loops inside a stored Local_scope count reads per emitted copy (2 for a 2-iteration
     unrolled loop, 0 for a dead unrolled loop). *)
  let u_sid = { LL.tn = r_idx; scope_id = 72413 } and u_i = B.sym () in
  let unrolled_scope =
    B.scope_of u_sid
      (B.seq
         (LL.Set_local (u_sid, LL.Constant 0.0))
         (B.loop ~upto:1 ~axis:LL.Unrolled u_i
            (LL.Set_local (u_sid, B.add (LL.Get_local u_sid) (B.get r_src [| B.iter u_i |])))))
  in
  let unrolled_summary =
    render_pure ~name:"rc_unrolled_scope_reads" ~nodes:[ r_out; r_src ]
      (B.set r_out [| B.fixed 0 |] unrolled_scope)
  in
  p "two-copy Unrolled loop inside a Local_scope records two emitted source reads"
    (match unrolled_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_from_scope { reads_target = 0; _ }; reads; _ } ] ->
        tn_uid = r_out.Tn.uid
        && List.equal (fun (u1, c1) (u2, c2) -> u1 = u2 && c1 = c2) reads [ (r_src.Tn.uid, 2) ]
    | _ -> false);
  let dead_sid = { LL.tn = r_idx; scope_id = 72414 } and dead_i = B.sym () in
  let dead_unrolled_scope =
    B.scope_of dead_sid
      (B.seq
         (LL.Set_local (dead_sid, LL.Constant 0.0))
         (B.loop ~from_:1 ~upto:0 ~axis:LL.Unrolled dead_i
            (LL.Set_local (dead_sid, B.add (LL.Get_local dead_sid) (B.get r_src [| B.iter dead_i |])))))
  in
  let dead_unrolled_summary =
    render_pure ~name:"rc_dead_unrolled_scope_reads" ~nodes:[ r_out; r_src ]
      (B.set r_out [| B.fixed 0 |] dead_unrolled_scope)
  in
  p "dead Unrolled loop inside a Local_scope records zero emitted source reads"
    (match dead_unrolled_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_from_scope { reads_target = 0; _ }; reads = []; _ } ] ->
        tn_uid = r_out.Tn.uid
    | _ -> false);
  (* 10. Declined SIMD reduction inside a Local_scope rolls back speculative uniform_scalar reads so
     the serial fallback does not double-count them. *)
  let u_uni = B.node_factory ~first_id:724_100_500 ~dims:[| 1 |] () "rc_uni" in
  let dec_sid = { LL.tn = r_idx; scope_id = 72415 } and dec_i = B.sym () in
  let dec_contrib =
    LL.Ternop
      ( Ops.FMA,
        (B.get u_uni [| B.fixed 0 |], prec),
        (LL.Unop (Ops.Exp, (B.get r_src [| B.iter dec_i |], prec)), prec),
        (LL.Constant 0.0, prec) )
  in
  let dec_scope =
    B.scope_of dec_sid
      (B.seq
         (LL.Set_local (dec_sid, LL.Constant 0.0))
         (B.loop ~upto:15 ~axis:LL.Vectorized dec_i
            (LL.Set_local (dec_sid, B.add (LL.Get_local dec_sid) dec_contrib))))
  in
  let dec_summary =
    render_pure ~vec_bytes:16 ~name:"rc_declined_simd_reads" ~nodes:[ r_out; r_src; u_uni ]
      (B.set r_out [| B.fixed 0 |] dec_scope)
  in
  let expected_dec_reads =
    List.sort
      ~compare:(fun (a, _) (b, _) -> Int.compare a b)
      [ (r_src.Tn.uid, 1); (u_uni.Tn.uid, 1) ]
  in
  p "declined SIMD reduction inside a Local_scope rolls back speculative uniform_scalar reads"
    (match dec_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_from_scope { reads_target = 0; _ }; reads; _ } ] ->
        tn_uid = r_out.Tn.uid
        && List.equal (fun (u1, c1) (u2, c2) -> u1 = u2 && c1 = c2) reads expected_dec_reads
    | _ -> false);
  (* 11. Short-circuiting Where with a hoisted Local_scope replays its condition in the scope's [if]
     guard before the final ternary, so a condition reading the target records 2 target reads
     (whereas an unhoisted Where with no Local_scope records 1). *)
  let where_hoisted_summary =
    render_pure ~name:"rc_where_hoisted_guard" ~nodes:[ r_out; r_src ]
      (B.set r_out
         [| B.fixed 0 |]
         (LL.Ternop
            ( Ops.Where,
              (B.get r_out [| B.fixed 0 |], prec),
              (scope_lo, prec),
              (LL.Constant 0.0, prec) )))
  in
  let expected_where_reads =
    List.sort
      ~compare:(fun (a, _) (b, _) -> Int.compare a b)
      [ (r_out.Tn.uid, 2); (r_src.Tn.uid, 1) ]
  in
  p "short-circuiting Where with a hoisted Local_scope counts condition reads replayed in the guard"
    (match where_hoisted_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_rmw { reads_target = 2 }; reads; _ } ] ->
        tn_uid = r_out.Tn.uid
        && List.equal (fun (u1, c1) (u2, c2) -> u1 = u2 && c1 = c2) reads expected_where_reads
    | _ -> false);
  let where_plain_summary =
    render_pure ~name:"rc_where_no_scope" ~nodes:[ r_out; r_src ]
      (B.set r_out
         [| B.fixed 0 |]
         (LL.Ternop
            ( Ops.Where,
              (B.get r_out [| B.fixed 0 |], prec),
              (B.get r_src [| B.fixed 0 |], prec),
              (LL.Constant 0.0, prec) )))
  in
  p "short-circuiting Where with no hoisted Local_scope counts condition reads once"
    (match where_plain_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_rmw { reads_target = 1 }; _ } ] -> tn_uid = r_out.Tn.uid
    | _ -> false);
  (* 12. Gated operator (Relu_gate) guarding a conditional Local_scope (inside a nested Where)
     replays its first operand twice in [gate_entries]'s inequality guard plus once in the final
     gate expression (3 reads of [r_out]), and replays the inner Where condition once in the guard
     plus once in the ternary (2 reads of [u_uni]). *)
  let gate_hoisted_summary =
    render_pure ~name:"rc_gate_hoisted_guard" ~nodes:[ r_out; r_src; u_uni ]
      (B.set r_out
         [| B.fixed 0 |]
         (LL.Binop
            ( Ops.Relu_gate,
              (B.get r_out [| B.fixed 0 |], prec),
              ( LL.Ternop
                  ( Ops.Where,
                    (B.get u_uni [| B.fixed 0 |], prec),
                    (scope_lo, prec),
                    (LL.Constant 0.0, prec) ),
                prec ) )))
  in
  let expected_gate_reads =
    List.sort
      ~compare:(fun (a, _) (b, _) -> Int.compare a b)
      [ (r_out.Tn.uid, 3); (r_src.Tn.uid, 1); (u_uni.Tn.uid, 2) ]
  in
  p "gated Relu_gate with a hoisted Local_scope counts condition reads replayed in gate_entries"
    (match gate_hoisted_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_rmw { reads_target = 3 }; reads; _ } ] ->
        tn_uid = r_out.Tn.uid
        && List.equal (fun (u1, c1) (u2, c2) -> u1 = u2 && c1 = c2) reads expected_gate_reads
    | _ -> false);
  (* 13. Explicit SIMD reduction counts reads from every emitted load site (4 chain inits + 4 main
     loop updates + 1 scalar remainder = 9 source reads) for both Cell and Local targets. *)
  let simd_cell_expected =
    List.sort
      ~compare:(fun (a, _) (b, _) -> Int.compare a b)
      [ (z_out.Tn.uid, 1); (r_src.Tn.uid, 9) ]
  in
  p "cell-targeted SIMD reduction counts emitted init, main-loop, and remainder source reads"
    (match z_summary.Cs.stores with
    | [
     { Cs.rendering = Cs.Store_plain; _ };
     { Cs.tn_uid; rendering = Cs.Store_simd_epilogue; reads; _ };
    ] ->
        tn_uid = z_out.Tn.uid
        && List.equal (fun (u1, c1) (u2, c2) -> u1 = u2 && c1 = c2) reads simd_cell_expected
    | _ -> false);
  let simd_loc_sid = { LL.tn = r_idx; scope_id = 72416 } and simd_loc_i = B.sym () in
  let simd_loc_scope =
    B.scope_of simd_loc_sid
      (B.seq
         (LL.Set_local (simd_loc_sid, LL.Constant 0.0))
         (B.loop ~upto:15 ~axis:LL.Vectorized simd_loc_i
            (LL.Set_local
               ( simd_loc_sid,
                 B.add (LL.Get_local simd_loc_sid) (B.get r_src [| B.iter simd_loc_i |]) ))))
  in
  let simd_loc_summary =
    render_pure ~vec_bytes:16 ~name:"rc_simd_local_reads" ~nodes:[ r_out; r_src ]
      (B.set r_out [| B.fixed 0 |] simd_loc_scope)
  in
  p
    "local-targeted SIMD reduction inside a Local_scope counts emitted init, main-loop, and \
     remainder source reads"
    (match simd_loc_summary.Cs.stores with
    | [ { Cs.tn_uid; rendering = Cs.Store_from_scope { reads_target = 0; _ }; reads; _ } ] ->
        tn_uid = r_out.Tn.uid
        && List.equal (fun (u1, c1) (u2, c2) -> u1 = u2 && c1 = c2) reads [ (r_src.Tn.uid, 9) ]
    | _ -> false)

(* gh-ocannl-2906 (CS-2): unified [with_compile_census] bracket collects all five censuses together,
   nests additively (except [volatility_requested], which keeps the enclosing capability, and
   [grid_pool_available], which OR-merges across nested compiles), and restores every cell when the
   body raises. *)
let () =
  let gnode = B.node_factory ~first_id:2906_000 ~dims:[| 4 |] () in
  let g_out = gnode "cc_grid_out" and g_src = gnode "cc_grid_src" in
  let gi = B.sym () in
  let grid_llc =
    B.loop ~upto:3 ~axis:LL.Grid gi (B.set g_out [| B.iter gi |] (B.get g_src [| B.iter gi |]))
  in
  let grid_opt = optimized grid_llc [ g_out; g_src ] in
  let module Grid_syntax = Cs.C_syntax (struct
    include Cs.Pure_C_config (struct
      let procs = [| grid_opt.LL.llc |]
      let full_printf_support = true
    end)

    let parallel_grid_syntax = `Openmp
    let parallel_grid_chunks = 2
  end) in
  (* [collect_parallel_grid] declines when routine logging is active; isolate these Grid probes from
     ambient logging flags (e.g. [codegen-corpus-diff.sh --logged]). *)
  let compile_grid name =
    let saved_dbg = Utils.settings.debug_log_from_routines in
    Exn.protect
      ~f:(fun () ->
        Utils.settings.debug_log_from_routines <- false;
        ignore
          (Grid_syntax.compile_proc
             (Ir.Schedule.or_decline_kernel (Grid_syntax.check_kernel ~name [] grid_opt))))
      ~finally:(fun () -> Utils.settings.debug_log_from_routines <- saved_dbg)
  in
  let peel_site n = Cs.Peel_localized { levels = n; guards = [] } in
  let loop_entry kernel =
    { Cs.kernel; axis = LL.Serial; in_peel_scope = false; rendering = Cs.Render_serial }
  in
  let store_entry kernel tn_uid = { Cs.kernel; tn_uid; rendering = Cs.Store_plain; reads = [] } in
  let prior_vol_req = !(Cs.volatility_requested ()) in
  let inner_census, outer_census =
    Cs.with_compile_census (fun () ->
        compile_grid "grid_outer";
        Cs.mma_census () := ("outer_mma", Cs.Mma_scalar_fallback) :: !(Cs.mma_census ());
        Cs.mma_scope_census () := "outer_scope" :: !(Cs.mma_scope_census ());
        Cs.peel_census () := ("outer_peel", peel_site 1) :: !(Cs.peel_census ());
        Cs.render_loop_census () := loop_entry "outer_loop" :: !(Cs.render_loop_census ());
        Cs.render_store_census () := store_entry "outer_store" 1 :: !(Cs.render_store_census ());
        Cs.volatility_census () :=
          ("outer_vol", Cs.Volatile_accumulation_reads "v_outer") :: !(Cs.volatility_census ());
        Cs.volatility_requested () := true;
        let (), inner =
          Cs.with_compile_census (fun () ->
              compile_grid "grid_inner";
              Cs.mma_census () := ("inner_mma", Cs.Mma_register_tiled) :: !(Cs.mma_census ());
              Cs.mma_scope_census () := "inner_scope" :: !(Cs.mma_scope_census ());
              Cs.peel_census () := ("inner_peel", peel_site 2) :: !(Cs.peel_census ());
              Cs.render_loop_census () := loop_entry "inner_loop" :: !(Cs.render_loop_census ());
              Cs.render_store_census () :=
                store_entry "inner_store" 2 :: !(Cs.render_store_census ());
              Cs.volatility_census () :=
                ("inner_vol", Cs.Plain_accumulator "v_inner") :: !(Cs.volatility_census ()))
        in
        inner)
  in
  let names = List.equal String.equal in
  p "inner with_compile_census summarizes only its own entries across all five censuses"
    (names (List.map inner_census.Cs.mma.renderings ~f:fst) [ "inner_mma" ]
    && inner_census.Cs.mma.fragment_scopes = 1
    && names (List.map inner_census.Cs.peel.sites ~f:fst) [ "inner_peel" ]
    && List.exists inner_census.Cs.render.loops ~f:(fun e -> String.equal e.Cs.kernel "inner_loop")
    && (not
          (List.exists inner_census.Cs.render.loops ~f:(fun e ->
               String.equal e.Cs.kernel "outer_loop")))
    && List.exists inner_census.Cs.render.stores ~f:(fun e ->
        String.equal e.Cs.kernel "inner_store")
    && (not
          (List.exists inner_census.Cs.render.stores ~f:(fun e ->
               String.equal e.Cs.kernel "outer_store")))
    && names (List.map inner_census.Cs.volatility.entries ~f:fst) [ "inner_vol" ]
    && (not inner_census.Cs.volatility.requested)
    && inner_census.Cs.grid.pool
    && names (List.map inner_census.Cs.grid.loops ~f:(fun e -> e.Cs.kernel)) [ "grid_inner" ]);
  p "outer with_compile_census additively sees outer then inner entries across all five censuses"
    (names (List.map outer_census.Cs.mma.renderings ~f:fst) [ "outer_mma"; "inner_mma" ]
    && outer_census.Cs.mma.fragment_scopes = 2
    && names (List.map outer_census.Cs.peel.sites ~f:fst) [ "outer_peel"; "inner_peel" ]
    && List.exists outer_census.Cs.render.loops ~f:(fun e -> String.equal e.Cs.kernel "outer_loop")
    && List.exists outer_census.Cs.render.loops ~f:(fun e -> String.equal e.Cs.kernel "inner_loop")
    && List.exists outer_census.Cs.render.stores ~f:(fun e ->
        String.equal e.Cs.kernel "outer_store")
    && List.exists outer_census.Cs.render.stores ~f:(fun e ->
        String.equal e.Cs.kernel "inner_store")
    && names (List.map outer_census.Cs.volatility.entries ~f:fst) [ "outer_vol"; "inner_vol" ]
    && outer_census.Cs.volatility.requested && outer_census.Cs.grid.pool
    && names
         (List.map outer_census.Cs.grid.loops ~f:(fun e -> e.Cs.kernel))
         [ "grid_outer"; "grid_inner" ]);
  let (), pool_or_outer =
    Cs.with_compile_census (fun () ->
        ignore (Cs.with_compile_census (fun () -> compile_grid "grid_inner_only")))
  in
  p "with_compile_census OR-propagates grid_pool_available from an inner bracket to the outer"
    (pool_or_outer.Cs.grid.pool
    && names (List.map pool_or_outer.Cs.grid.loops ~f:(fun e -> e.Cs.kernel)) [ "grid_inner_only" ]
    );
  let (), pool_keep_outer =
    Cs.with_compile_census (fun () ->
        compile_grid "grid_outer_only";
        ignore (Cs.with_compile_census (fun () -> ())))
  in
  p "with_compile_census preserves outer grid_pool_available across an empty inner bracket"
    (pool_keep_outer.Cs.grid.pool
    && names
         (List.map pool_keep_outer.Cs.grid.loops ~f:(fun e -> e.Cs.kernel))
         [ "grid_outer_only" ]);
  let nonempty_list_cells () =
    List.filter_map
      [
        ("mma", List.length !(Cs.mma_census ()));
        ("mma_scopes", List.length !(Cs.mma_scope_census ()));
        ("peel", List.length !(Cs.peel_census ()));
        ("render_loops", List.length !(Cs.render_loop_census ()));
        ("render_stores", List.length !(Cs.render_store_census ()));
        ("volatility", List.length !(Cs.volatility_census ()));
      ]
      ~f:(fun (name, n) -> Option.some_if (n > 0) name)
  in
  p "with_compile_census leaves collection disabled and capability flag restored on normal exit"
    ((not !(Cs.peel_census_enabled ()))
    && (not !(Cs.render_census_enabled ()))
    && (not !(Cs.volatility_census_enabled ()))
    && Bool.equal !(Cs.volatility_requested ()) prior_vol_req);
  Verdict.p_empty "with_compile_census leaves exposed census list cells empty on normal exit"
    ~over:outer_census.Cs.mma.renderings (nonempty_list_cells ());
  let (), render_suppressed_outer =
    Cs.with_compile_census (fun () ->
        Cs.render_loop_census () := loop_entry "outer_kept_loop" :: !(Cs.render_loop_census ());
        Cs.render_store_census () :=
          store_entry "outer_kept_store" 8 :: !(Cs.render_store_census ());
        let saved_render = !(Cs.render_census_enabled ()) in
        Cs.render_census_enabled () := false;
        Exn.protect
          ~f:(fun () ->
            ignore
              (Cs.with_compile_census (fun () ->
                   Cs.mma_census () :=
                     ("reentrant_mma", Cs.Mma_register_tiled) :: !(Cs.mma_census ());
                   Cs.render_loop_census () :=
                     loop_entry "suppressed_loop" :: !(Cs.render_loop_census ());
                   Cs.render_store_census () :=
                     store_entry "suppressed_store" 9 :: !(Cs.render_store_census ()))))
          ~finally:(fun () -> Cs.render_census_enabled () := saved_render))
  in
  p
    "suppressing render_census_enabled keeps additive nesting of other censuses for reentrant \
     brackets"
    (names (List.map render_suppressed_outer.Cs.mma.renderings ~f:fst) [ "reentrant_mma" ]
    && names
         (List.map render_suppressed_outer.Cs.render.loops ~f:(fun e -> e.Cs.kernel))
         [ "outer_kept_loop" ]
    && names
         (List.map render_suppressed_outer.Cs.render.stores ~f:(fun e -> e.Cs.kernel))
         [ "outer_kept_store" ]);
  (* Mixed single-census brackets keep independent scope: nesting another single-census bracket
     inside [with_volatility_census] must not reset and restore [volatility_requested] to false. *)
  let mixed_brackets =
    [
      ( "with_render_census",
        fun () ->
          snd
            (Cs.with_volatility_census (fun () ->
                 ignore (Cs.with_render_census (fun () -> render "outer" outer_proc)))) );
      ( "with_census",
        fun () ->
          snd
            (Cs.with_volatility_census (fun () ->
                 ignore (Cs.with_census (fun () -> render "outer" outer_proc)))) );
      ( "with_peel_census",
        fun () ->
          snd
            (Cs.with_volatility_census (fun () ->
                 ignore (Cs.with_peel_census (fun () -> render "outer" outer_proc)))) );
    ]
  in
  p_all
    "nesting another single-census bracket inside with_volatility_census preserves requested and \
     RMW count"
    mixed_brackets ~f:(fun (_label, run) ->
      let vol = run () in
      vol.Cs.requested && vol.Cs.volatile_rmw_reads = 1);
  let aborted_cells = ref [] in
  let raised_outer =
    try
      ignore
        (Cs.with_compile_census (fun () ->
             compile_grid "grid_aborted";
             Cs.mma_census () := ("aborted_mma", Cs.Mma_scalar_fallback) :: !(Cs.mma_census ());
             Cs.mma_scope_census () := "aborted_scope" :: !(Cs.mma_scope_census ());
             Cs.peel_census () := ("aborted_peel", peel_site 1) :: !(Cs.peel_census ());
             Cs.volatility_census () :=
               ("aborted_vol", Cs.Plain_accumulator "v_aborted") :: !(Cs.volatility_census ());
             Cs.volatility_requested () := not prior_vol_req;
             aborted_cells := nonempty_list_cells ();
             raise Stdlib.Exit));
      false
    with Stdlib.Exit -> true
  in
  p "with_compile_census restores collection switches and flags when an outermost body raises"
    (raised_outer
    && (not !(Cs.peel_census_enabled ()))
    && (not !(Cs.render_census_enabled ()))
    && (not !(Cs.volatility_census_enabled ()))
    && Bool.equal !(Cs.volatility_requested ()) prior_vol_req);
  Verdict.p_empty
    "with_compile_census restores exposed census list cells when an outermost body raises"
    ~over:!aborted_cells (nonempty_list_cells ());
  let (), nested_abort_outer =
    Cs.with_compile_census (fun () ->
        compile_grid "grid_outer_keep";
        Cs.mma_census () := ("outer_keep", Cs.Mma_scalar_fallback) :: !(Cs.mma_census ());
        Cs.volatility_requested () := true;
        (try
           ignore
             (Cs.with_compile_census (fun () ->
                  Cs.mma_census () :=
                    ("inner_before_raise", Cs.Mma_register_tiled) :: !(Cs.mma_census ());
                  compile_grid "grid_before_raise";
                  raise Stdlib.Exit))
         with Stdlib.Exit -> ());
        (try ignore (Cs.with_compile_census (fun () -> raise Stdlib.Exit)) with Stdlib.Exit -> ());
        ())
  in
  p
    "an enclosing with_compile_census preserves outer state and inner entries when a nested body \
     raises"
    (names
       (List.map nested_abort_outer.Cs.mma.renderings ~f:fst)
       [ "outer_keep"; "inner_before_raise" ]
    && nested_abort_outer.Cs.volatility.requested && nested_abort_outer.Cs.grid.pool
    && names
         (List.map nested_abort_outer.Cs.grid.loops ~f:(fun e -> e.Cs.kernel))
         [ "grid_outer_keep"; "grid_before_raise" ]
    && (not !(Cs.peel_census_enabled ()))
    && not !(Cs.render_census_enabled ()));
  (* ahrefs/ocannl#2665: the judgment of a kernel writes to no census; its rendering does. So a
     kernel judged outside a bracket is counted in the bracket it renders in, and a refused one
     nowhere. *)
  let check_grid ?(large_models = false) name opt =
    let settings = Utils.settings in
    let saved_dbg = settings.debug_log_from_routines and saved_large = settings.large_models in
    Exn.protect
      ~f:(fun () ->
        settings.debug_log_from_routines <- false;
        settings.large_models <- large_models;
        Grid_syntax.check_kernel ~name [] opt)
      ~finally:(fun () ->
        settings.debug_log_from_routines <- saved_dbg;
        settings.large_models <- saved_large)
  in
  let evidence = Ir.Schedule.or_decline_kernel (check_grid "grid_evidence" grid_opt) in
  let refused, refused_census =
    Cs.with_compile_census (fun () ->
        let j = B.sym () in
        let endless = B.loop ~upto:Int.max_value j (B.set g_out [| B.fixed 0 |] (B.c 1.)) in
        ignore (check_grid "grid_unrendered" grid_opt);
        check_grid "grid_refused" (optimized (B.seq grid_llc endless) [ g_out; g_src ]))
  in
  p "a kernel with a loop its index cannot count is refused by the judgment"
    (match refused with
    | Error (Ir.Schedule.Loop_index_extent { limit = Trip_count_overflow; _ }) -> true
    | Ok _ | Error _ -> false);
  let (first, second), evidence_census =
    Cs.with_compile_census (fun () ->
        let render () =
          let _, doc, launch = Grid_syntax.compile_proc evidence in
          (Grid_syntax.doc_to_string doc, launch)
        in
        let first = render () in
        (first, render ()))
  in
  p "a kernel judged before a census bracket is counted in the bracket each time it renders"
    (evidence_census.Cs.grid.pool
    && names
         (List.map evidence_census.Cs.grid.loops ~f:(fun e -> e.Cs.kernel))
         [ "grid_evidence"; "grid_evidence" ]);
  Verdict.p_empty "a judged kernel that is refused or never rendered enters no Grid census"
    ~over:evidence_census.Cs.grid.loops refused_census.Cs.grid.loops;
  p "nor does judging one say that the pool was available" (not refused_census.Cs.grid.pool);
  p "one judgment renders twice to the same text and launch geometry"
    ((not (String.is_empty (fst first)))
    && String.equal (fst first) (fst second)
    && LL.equal_launch_dims (snd first) (snd second));
  (* The launch arrays belong to the caller, who may write them. *)
  p "writing the launch arrays of one rendering leaves those of another alone"
    (let before = snd second in
     let kept = { LL.grid = Array.copy before.LL.grid; block = Array.copy before.LL.block } in
     let clobber = Array.map_inplace ~f:(fun d -> d + 1) in
     clobber (snd first).LL.grid;
     clobber (snd first).LL.block;
     Array.length kept.LL.grid > 0
     && Array.length kept.LL.block > 0
     && LL.equal_launch_dims (snd second) kept);
  (* Refused by Stage B, once the pool loops are chosen: every chunk stores the same cell. The floor
     on a pool launch's work is off, so that the short loop is chosen. *)
  let on_pool f = Utils.with_stated_config [ ("cc_grid_min_updates", "0") ] f in
  let race =
    let k = B.sym () in
    optimized
      (B.loop ~upto:3 ~axis:LL.Grid k (B.set g_out [| B.fixed 0 |] (B.get g_src [| B.iter k |])))
      [ g_out; g_src ]
  in
  let raced, race_census =
    Cs.with_compile_census (fun () -> on_pool (fun () -> check_grid "grid_race" race))
  in
  let (), pool_census =
    Cs.with_compile_census (fun () ->
        on_pool (fun () ->
            ignore
              (Grid_syntax.compile_proc
                 (Ir.Schedule.or_decline_kernel (check_grid "grid_pool" grid_opt)))))
  in
  p "the pool's chunks storing one cell are refused as a race"
    (match raced with
    | Error (Ir.Schedule.Hardware_binding_race { tn; _ }) -> Tn.equal tn g_out
    | Ok _ | Error _ -> false);
  let pooled =
    List.filter pool_census.Cs.grid.loops ~f:(fun e ->
        match e.Cs.site with Cs.Grid_pool _ -> true | Cs.Grid_serial _ -> false)
  in
  Verdict.p_empty "a kernel refused after its pool loops are chosen enters no Grid census"
    ~over:pooled race_census.Cs.grid.loops;
  p "nor does that refusal say that the pool was available" (not race_census.Cs.grid.pool)
