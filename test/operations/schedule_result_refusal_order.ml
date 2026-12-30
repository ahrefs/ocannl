(* gh-ocannl-1463 (Slice 3): pin competing-refusal evaluation order, short-circuiting chain
   semantics, split_reduce_hoist's structural error path, and Result-returning fault-injection seams
   after migrating Schedule transforms and Sketch_families builders from raising [refuse] to
   returning [Result.t].

   Every ordering leg uses a pair of competing defects (and, where structural symmetry allows, its
   swapped twin or a single-defect twin) so a silent reordering of [let*] binds fails a claim. No
   backend runs: every check is pure IR. *)

open Base
open Verdict.Claims
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome
module Idx = Ir.Indexing

let node = Ll_test.node_factory ~first_id:1_463_300_000 ~dims:[| 4 |] ()

let refusal_detail = function
  | Ok _ -> None
  | Error (Outcome.Illegal_schedule { detail; _ }) -> Some detail
  | Error cause ->
      failwith ("unexpected non-Illegal_schedule refusal: " ^ Outcome.detail_of_cause cause)

let has_sub ~sub res =
  match refusal_detail res with
  | Some detail -> String.is_substring detail ~substring:sub
  | None -> false

(* Every refusal's [Schedule.apply] exception text agrees byte-for-byte with [apply_classified]'s
   [Error] detail. *)
let agrees_with_apply sched opt =
  match Sched.apply_classified sched opt with
  | Ok _ -> false
  | Error cause -> (
      match Sched.apply sched opt with
      | _ -> false
      | exception Invalid_argument msg -> String.equal msg (Outcome.detail_of_cause cause))

(* --- 1. [apply_pad]: [Seq (a, b)] evaluates [b] before [a] (right-to-left). --- *)
let () =
  let open Ll_test in
  let out = node ~dims:[| 4; 4 |] "pad_out" in
  let a = node ~dims:[| 4; 4 |] "pad_a" and b = node ~dims:[| 4; 4 |] "pad_b" in
  let mk_tile_mma () =
    tile_mma ~m:4 ~n:4 ~k:4
      ~d:(out, [| fixed 0; fixed 0 |])
      ~a:(a, [| fixed 0; fixed 0 |])
      ~b:(b, [| fixed 0; fixed 0 |])
      LL.Noop
  in
  let staged = LL.Staged_compilation (fun () -> assert false) in
  let pad_of name body =
    let i = sym () in
    let raw = loop_n i 4 (set out [| iter i; fixed 0 |] (c 1.0)) in
    let opt =
      optimize_scoped
        ~requests:[ (out, Materialize); (a, Materialize); (b, Materialize) ]
        ~name ~raw (loop_n i 4 body)
    in
    (opt, [ Sched.Pad { axis = i; to_multiple_of = 8 } ])
  in
  let opt_st, sched_st = pad_of "pad_st" (seq staged (mk_tile_mma ())) in
  let opt_ts, sched_ts = pad_of "pad_ts" (seq (mk_tile_mma ()) staged) in
  p "apply_pad Seq(Staged, Tile_mma): later Tile_mma refusal wins (right-to-left)"
    (has_sub ~sub:"Tile_mma" (Sched.apply_classified sched_st opt_st)
    && agrees_with_apply sched_st opt_st);
  p "apply_pad Seq(Tile_mma, Staged): later Staged_compilation refusal wins (right-to-left)"
    (has_sub ~sub:"Staged_compilation" (Sched.apply_classified sched_ts opt_ts)
    && agrees_with_apply sched_ts opt_ts)

(* --- 2. [coalesce_body]: right-to-left on [Seq], [Set], [Set_dynamic], [Binop], [Ternop], [If],
   and [orig_indices]-before-[body] on [Local_scope] and [Read_local_scope]. --- *)
let () =
  let open Ll_test in
  let x = node ~dims:[| 4; 4 |] "coal_x"
  and y = node ~dims:[| 4; 4 |] "coal_y"
  and z = node ~dims:[| 4; 4 |] "coal_z"
  and ls_tn = node ~dims:[| 4; 4 |] "coal_ls"
  and out = node ~dims:[| 4; 4 |] "coal_out" in
  let coalesce_of name build =
    let o = sym () and i = sym () in
    let raw = loop_n o 4 (loop_n i 4 (set out [| iter o; iter i |] (get x [| iter o; iter i |]))) in
    let opt =
      optimize_scoped
        ~requests:
          [
            (x, Materialize);
            (y, Materialize);
            (z, Materialize);
            (ls_tn, Materialize);
            (out, Materialize);
          ]
        ~name ~raw
        (loop_n o 4 (loop_n i 4 (build o i)))
    in
    let op, _ = Sched.coalesce ~outer:o ~inner:i in
    (opt, [ op ])
  in
  let mk_scan o =
    let state =
      node
        ~kind:(Minted { role = Minted_virtual; by = Site "99:test-setup" })
        ~dims:[| 1 |] "coal_state"
    in
    let c0 = carry ~init:(c 0.0) state in
    scan ~upto:1 o ~carried:[ c0 ] (set_next c0 (prev c0))
  in
  let mk_mma () =
    tile_mma ~m:4 ~n:4 ~k:4
      ~d:(out, [| fixed 0; fixed 0 |])
      ~a:(x, [| fixed 0; fixed 0 |])
      ~b:(y, [| fixed 0; fixed 0 |])
      LL.Noop
  in
  (* 2a. Seq *)
  let opt_seq1, sch_seq1 = coalesce_of "coal_seq1" (fun o _ -> seq (mk_scan o) (mk_mma ())) in
  let opt_seq2, sch_seq2 = coalesce_of "coal_seq2" (fun o _ -> seq (mk_mma ()) (mk_scan o)) in
  p "coalesce_body Seq(Scan, Tile_mma): later Tile_mma refusal wins (right-to-left)"
    (has_sub ~sub:"Tile_mma" (Sched.apply_classified sch_seq1 opt_seq1));
  p "coalesce_body Seq(Tile_mma, Scan): later Scan_loop refusal wins (right-to-left)"
    (has_sub ~sub:"Scan_loop" (Sched.apply_classified sch_seq2 opt_seq2));
  (* 2b. Set: RHS scalar (llsc) wins before LHS write (idcs); fixing RHS exposes LHS write. *)
  let opt_set_both, sch_set_both =
    coalesce_of "coal_set_both" (fun o i ->
        set out [| iter i; iter o |] (get x [| iter i; iter o |]))
  in
  let opt_set_lhs, sch_set_lhs =
    coalesce_of "coal_set_lhs" (fun o i ->
        set out [| iter i; iter o |] (get x [| iter o; iter i |]))
  in
  p "coalesce_body Set: RHS read refusal wins before LHS write refusal"
    (has_sub ~sub:"the read " (Sched.apply_classified sch_set_both opt_set_both));
  p "coalesce_body Set twin: fixing RHS read exposes LHS write refusal"
    (has_sub ~sub:"the write " (Sched.apply_classified sch_set_lhs opt_set_lhs));
  (* 2c. Binop: right operand wins before left operand; fixing right operand exposes left. *)
  let opt_bin_both, sch_bin_both =
    coalesce_of "coal_bin_both" (fun o i ->
        set out [| iter o; iter i |] (add (get x [| iter i; iter o |]) (get y [| iter i; iter o |])))
  in
  let opt_bin_left, sch_bin_left =
    coalesce_of "coal_bin_left" (fun o i ->
        set out [| iter o; iter i |] (add (get x [| iter i; iter o |]) (get y [| iter o; iter i |])))
  in
  p "coalesce_body Binop: right operand refusal (y) wins before left operand refusal (x)"
    (has_sub ~sub:"coal_y" (Sched.apply_classified sch_bin_both opt_bin_both));
  p "coalesce_body Binop twin: fixing right operand exposes left operand refusal (x)"
    (has_sub ~sub:"coal_x" (Sched.apply_classified sch_bin_left opt_bin_left));
  (* 2d. If: body wins before cond; fixing body exposes cond. *)
  let opt_if_both, sch_if_both =
    coalesce_of "coal_if_both" (fun o i ->
        if_at Ir.Ops.single
          (LL.Binop
             (Ir.Ops.Cmplt, (get x [| iter i; iter o |], Ir.Ops.single), (c 1.0, Ir.Ops.single)))
          (set out [| iter i; iter o |] (c 1.0)))
  in
  let opt_if_cond, sch_if_cond =
    coalesce_of "coal_if_cond" (fun o i ->
        if_at Ir.Ops.single
          (LL.Binop
             (Ir.Ops.Cmplt, (get x [| iter i; iter o |], Ir.Ops.single), (c 1.0, Ir.Ops.single)))
          (set out [| iter o; iter i |] (c 1.0)))
  in
  p "coalesce_body If: body refusal wins before cond refusal"
    (has_sub ~sub:"the write " (Sched.apply_classified sch_if_both opt_if_both));
  p "coalesce_body If twin: fixing body exposes cond read refusal"
    (has_sub ~sub:"the read " (Sched.apply_classified sch_if_cond opt_if_cond));
  (* 2e. Set_dynamic: [mentioned idcs] wins before [llsc], which wins before [dyn_value]. *)
  let opt_sd_idcs, sch_sd_idcs =
    coalesce_of "coal_sd_idcs" (fun o i ->
        scatter ~tn:out
          ~idcs:[| fixed 0; iter i |]
          ~dyn_axis:0
          ~dyn_value:(get y [| iter i; iter o |], Ir.Ops.single)
          (get x [| iter i; iter o |]))
  in
  let opt_sd_both, sch_sd_both =
    coalesce_of "coal_sd_both" (fun o i ->
        scatter ~tn:out
          ~idcs:[| fixed 0; fixed 0 |]
          ~dyn_axis:0
          ~dyn_value:(get y [| iter i; iter o |], Ir.Ops.single)
          (get x [| iter i; iter o |]))
  in
  let opt_sd_dyn, sch_sd_dyn =
    coalesce_of "coal_sd_dyn" (fun o i ->
        scatter ~tn:out
          ~idcs:[| fixed 0; fixed 0 |]
          ~dyn_axis:0
          ~dyn_value:(get y [| iter i; iter o |], Ir.Ops.single)
          (get x [| iter o; iter i |]))
  in
  p "coalesce_body Set_dynamic: opaque dynamic-write idcs wins before RHS llsc"
    (has_sub ~sub:"a dynamic write" (Sched.apply_classified sch_sd_idcs opt_sd_idcs));
  p "coalesce_body Set_dynamic: RHS llsc refusal (x) wins before dyn_value refusal (y)"
    (has_sub ~sub:"coal_x" (Sched.apply_classified sch_sd_both opt_sd_both));
  p "coalesce_body Set_dynamic twin: fixing llsc exposes dyn_value refusal (y)"
    (has_sub ~sub:"coal_y" (Sched.apply_classified sch_sd_dyn opt_sd_dyn));
  (* 2f. Ternop: right-to-left (c -> b -> a). *)
  let opt_ter_all, sch_ter_all =
    coalesce_of "coal_ter_all" (fun o i ->
        set out
          [| iter o; iter i |]
          (where_
             (get x [| iter i; iter o |])
             (get y [| iter i; iter o |])
             (get z [| iter i; iter o |])))
  in
  let opt_ter_ab, sch_ter_ab =
    coalesce_of "coal_ter_ab" (fun o i ->
        set out
          [| iter o; iter i |]
          (where_
             (get x [| iter i; iter o |])
             (get y [| iter i; iter o |])
             (get z [| iter o; iter i |])))
  in
  let opt_ter_a, sch_ter_a =
    coalesce_of "coal_ter_a" (fun o i ->
        set out
          [| iter o; iter i |]
          (where_
             (get x [| iter i; iter o |])
             (get y [| iter o; iter i |])
             (get z [| iter o; iter i |])))
  in
  p "coalesce_body Ternop: third operand refusal (z) wins before second (y) and first (x)"
    (has_sub ~sub:"coal_z" (Sched.apply_classified sch_ter_all opt_ter_all));
  p "coalesce_body Ternop twin 1: fixing third operand exposes second operand refusal (y)"
    (has_sub ~sub:"coal_y" (Sched.apply_classified sch_ter_ab opt_ter_ab));
  p
    "coalesce_body Ternop twin 2: fixing third and second operands exposes first operand refusal \
     (x)"
    (has_sub ~sub:"coal_x" (Sched.apply_classified sch_ter_a opt_ter_a));
  (* 2g. Local_scope: [orig_indices] wins before [body]; fixing [orig_indices] exposes [body]. *)
  let opt_ls_both, sch_ls_both =
    coalesce_of "coal_ls_both" (fun o i ->
        set out
          [| iter o; iter i |]
          (scope ~orig_indices:[| iter i; iter o |] ls_tn (get x [| iter i; iter o |])))
  in
  let opt_ls_body, sch_ls_body =
    coalesce_of "coal_ls_body" (fun o i ->
        set out
          [| iter o; iter i |]
          (scope ~orig_indices:[| iter o; iter i |] ls_tn (get x [| iter i; iter o |])))
  in
  p "coalesce_body Local_scope: orig_indices refusal wins before body refusal"
    (has_sub ~sub:"the scope " (Sched.apply_classified sch_ls_both opt_ls_both));
  p "coalesce_body Local_scope twin: fixing orig_indices exposes body read refusal (x)"
    (has_sub ~sub:"coal_x" (Sched.apply_classified sch_ls_body opt_ls_body));
  (* 2h. Read_local_scope (via Round_read): [orig_indices] wins before [body]. *)
  let round_scope ~orig_indices v =
    LL.Round_read (Option.value_exn (LL.read_of_scalar (scope ~orig_indices ls_tn v)), Ir.Ops.single)
  in
  let opt_rls_both, sch_rls_both =
    coalesce_of "coal_rls_both" (fun o i ->
        set out
          [| iter o; iter i |]
          (round_scope ~orig_indices:[| iter i; iter o |] (get x [| iter i; iter o |])))
  in
  let opt_rls_body, sch_rls_body =
    coalesce_of "coal_rls_body" (fun o i ->
        set out
          [| iter o; iter i |]
          (round_scope ~orig_indices:[| iter o; iter i |] (get x [| iter i; iter o |])))
  in
  p "coalesce_body Read_local_scope: orig_indices refusal wins before body refusal"
    (has_sub ~sub:"the scope " (Sched.apply_classified sch_rls_both opt_rls_both));
  p "coalesce_body Read_local_scope twin: fixing orig_indices exposes body read refusal (x)"
    (has_sub ~sub:"coal_x" (Sched.apply_classified sch_rls_body opt_rls_body))

(* --- 3. [find_plain_write] (Fuse_epilogue): [Seq (a, b)] evaluates [b] before [a]. --- *)
let () =
  let open Ll_test in
  let acc = node "fe_acc" and out = node "fe_out" and x = node "fe_x" in
  let fuse_seq name mk_body =
    let i = sym () and ti = sym () in
    let red = loop_n i 4 (mk_body i) in
    let tail = loop_n ti 4 (set out [| iter ti |] (add (get acc [| iter ti |]) (c 1.0))) in
    let raw = seq (loop_n i 4 (set acc [| iter i |] (get x [| iter i |]))) tail in
    let opt =
      optimize_scoped
        ~requests:[ (acc, Materialize); (out, Materialize); (x, Materialize) ]
        ~name ~raw (seq red tail)
    in
    (opt, [ Sched.Fuse_epilogue { target = acc; shared = false } ])
  in
  let dyn_write i =
    scatter ~tn:acc
      ~idcs:[| fixed 0 |]
      ~dyn_axis:0
      ~dyn_value:(embed i, Ir.Ops.index_prec ())
      (c 1.0)
  in
  let guarded_write i =
    if_at Ir.Ops.single
      (LL.Binop (Ir.Ops.Cmplt, (get x [| iter i |], Ir.Ops.single), (c 1.0, Ir.Ops.single)))
      (set acc [| iter i |] (c 2.0))
  in
  let opt_dg, sch_dg = fuse_seq "fe_dg" (fun i -> seq (dyn_write i) (guarded_write i)) in
  let opt_gd, sch_gd = fuse_seq "fe_gd" (fun i -> seq (guarded_write i) (dyn_write i)) in
  p "find_plain_write Seq(Set_dynamic, non-range If): later guarded-write refusal wins"
    (has_sub ~sub:"guarded writes of the reduction output are unsupported"
       (Sched.apply_classified sch_dg opt_dg));
  p "find_plain_write Seq(non-range If, Set_dynamic): later dynamic-write refusal wins"
    (has_sub ~sub:"dynamic or vector writes of the reduction output are unsupported"
       (Sched.apply_classified sch_gd opt_gd))

(* --- 4. [rewrite_loop_with_guards] + [privatize_plan]: multi-copy right-to-left order. --- *)
let () =
  let open Ll_test in
  let acc = node ~dims:[| 1 |] "priv_acc" and x = node "priv_x" in
  let state = node ~dims:[| 1 |] "priv_state" in
  let priv_copies name mk_pair =
    let k = sym () and s = sym () in
    let c0 = carry ~init:(c 0.0) state in
    let with_scan =
      loop_n k 4
        (seq
           (scan ~upto:1 s ~carried:[ c0 ] (set_next c0 (prev c0)))
           (set acc [| fixed 0 |] (add (get acc [| fixed 0 |]) (get x [| iter k |]))))
    in
    let no_acc = loop_n k 4 (set x [| iter k |] (c 1.0)) in
    let raw =
      loop_n k 4 (set acc [| fixed 0 |] (add (get acc [| fixed 0 |]) (get x [| iter k |])))
    in
    let opt =
      optimize_scoped
        ~requests:[ (acc, Materialize); (x, Materialize); (state, Require_virtual) ]
        ~name ~raw (mk_pair ~with_scan ~no_acc)
    in
    (opt, [ Sched.privatize ~accum_prec:Fn.id ~target:acc ~over:k ])
  in
  let opt_sn, sch_sn = priv_copies "priv_sn" (fun ~with_scan ~no_acc -> seq with_scan no_acc) in
  let opt_ns, sch_ns = priv_copies "priv_ns" (fun ~with_scan ~no_acc -> seq no_acc with_scan) in
  p "privatize_plan multi-copy Seq(Scan, no-acc): later no-accesses copy wins (right-to-left)"
    (has_sub ~sub:"no accesses of" (Sched.apply_classified sch_sn opt_sn));
  p "privatize_plan multi-copy Seq(no-acc, Scan): later Scan_loop copy wins (right-to-left)"
    (has_sub ~sub:"Scan_loop" (Sched.apply_classified sch_ns opt_ns))

(* --- 5. [collect_source_accesses] (Stage): left-to-right [fold_stmt_children] order. --- *)
let () =
  let open Ll_test in
  let src = node "stg_src" and out = node "stg_out" in
  let stage_seq name mk_body =
    let i = sym () in
    let raw = loop_n i 4 (set out [| iter i |] (get src [| iter i |])) in
    let opt =
      optimize_scoped
        ~requests:[ (src, Materialize); (out, Materialize) ]
        ~name ~raw
        (loop_n i 4 (mk_body i))
    in
    (opt, [ Sched.stage ~source:src ~tile_loops:[ i ] () ])
  in
  let write_src i = set src [| iter i |] (c 1.0) in
  let dyn_read i =
    set out
      [| iter i |]
      (gather ~tn:src ~idcs:[| fixed 0 |] ~dyn_axis:0 ~dyn_value:(embed i, Ir.Ops.index_prec ()))
  in
  let opt_wd, sch_wd = stage_seq "stg_wd" (fun i -> seq (write_src i) (dyn_read i)) in
  let opt_dw, sch_dw = stage_seq "stg_dw" (fun i -> seq (dyn_read i) (write_src i)) in
  p "collect_source_accesses Seq(write, Get_dynamic): earlier write refusal wins (left-to-right)"
    (has_sub ~sub:"is written in the routine" (Sched.apply_classified sch_wd opt_wd));
  p
    "collect_source_accesses Seq(Get_dynamic, write): earlier Get_dynamic refusal wins \
     (left-to-right)"
    (has_sub ~sub:"dynamically indexed source reads are unsupported"
       (Sched.apply_classified sch_dw opt_dw))

(* --- 6. [Split_reduce] structural error ([split_reduce_hoist]) vs ordinary refusal. --- *)
let () =
  let open Ll_test in
  let y = node "sr_y" and x = node ~dims:[| 4; 8 |] "sr_x" in
  let k = sym () and i = sym () in
  let inner_cell_llc =
    loop_n k 8
      (loop_n i 4 (set y [| iter i |] (add (get y [| iter i |]) (get x [| iter i; iter k |]))))
  in
  let opt_ic =
    optimize ~requests:[ (y, Materialize); (x, Materialize) ] ~name:"sr_inner_cell" inner_cell_llc
  in
  let sr_ic, _, _, _ = Sched.split_reduce ~axis:k ~target:y ~num_blocks:2 in
  p "Split_reduce inner-cell obstruction returns typed Error naming Swap remedy"
    (has_sub ~sub:"Swap it outside" (Sched.apply_classified [ sr_ic ] opt_ic)
    && agrees_with_apply [ sr_ic ] opt_ic);
  p "split_reduce_hoist extracts the exact offending inner symbol from Result without raising"
    (List.equal Idx.equal_symbol (Sched.split_reduce_hoist opt_ic sr_ic) [ i ]);
  let y2 = node ~dims:[| 2; 2 |] "sr_y2" and x2 = node ~dims:[| 2; 2; 8 |] "sr_x2" in
  let o2 = sym () and k2 = sym () and j2 = sym () in
  let dup_llc =
    loop_n o2 2
      (loop_n j2 2
         (loop_n k2 8
            (set y2
               [| iter o2; iter j2 |]
               (add (get y2 [| iter o2; iter j2 |]) (get x2 [| iter o2; iter j2; iter k2 |])))))
  in
  let opt_dup =
    Sched.or_raise_transform
      (Sched.apply_classified
         [ Sched.Unroll { axis = j2; materialize = true } ]
         (optimize ~requests:[ (y2, Materialize); (x2, Materialize) ] ~name:"sr_dup" dup_llc))
  in
  let sr_dup, _, _, _ = Sched.split_reduce ~axis:k2 ~target:y2 ~num_blocks:2 in
  p "ordinary Split_reduce refusal (duplicate copies) returns typed Error naming 2 copies"
    (has_sub ~sub:"2 copies" (Sched.apply_classified [ sr_dup ] opt_dup));
  p_empty "split_reduce_hoist returns empty on an ordinary Split_reduce refusal (duplicate copies)"
    ~over:[ o2; j2; k2 ]
    (Sched.split_reduce_hoist opt_dup sr_dup)

(* --- 7. Short-circuiting schedule chains & Result-returning fault seams. --- *)
let () =
  let open Ll_test in
  let acc = node "ch_acc" and x = node "ch_x" in
  let i = sym () in
  let opt =
    optimize
      ~requests:[ (acc, Materialize); (x, Materialize) ]
      ~name:"chain_sc"
      (loop_n i 4 (set acc [| iter i |] (get x [| iter i |])))
  in
  let refusing = Sched.Fuse_epilogue { target = acc; shared = false } in
  let benign = Sched.Retype { axis = i; ty = LL.Serial } in
  let dispatched = ref 0 in
  let res =
    Sched.with_transform_fault
      (fun op ->
        Int.incr dispatched;
        match op with
        | Sched.Retype _ -> invalid_arg "second op must not be dispatched after first refuses"
        | _ -> Ok ())
      (fun () -> Sched.apply_classified [ refusing; benign ] opt)
  in
  p "short-circuiting chain: first op refuses, second op is never dispatched"
    (!dispatched = 1 && has_sub ~sub:"Schedule.Fuse_epilogue:" res);
  let injected_cause =
    Outcome.Illegal_schedule { check = "test.seam"; detail = "injected result" }
  in
  let dispatched2 = ref 0 in
  let res2 =
    Sched.with_transform_fault
      (fun _op ->
        Int.incr dispatched2;
        Error injected_cause)
      (fun () -> Sched.apply_classified [ benign; benign ] opt)
  in
  p "with_transform_fault returning Error short-circuits on op 1 and returns that exact cause"
    (!dispatched2 = 1
    && match res2 with Error cause -> Outcome.equal_cause cause injected_cause | Ok _ -> false);
  let conv_p : Autotune.sketch_params =
    {
      sk_gpu = false;
      sk_mma = true;
      sk_simd = 0;
      sk_warps = 1;
      sk_bm = 0;
      sk_bn = 0;
      sk_bk = 0;
      sk_tm = 0;
      sk_tn = 0;
      sk_hoist = false;
      sk_grid = false;
      sk_pack_rest = false;
      sk_conv = true;
      sk_epilogue = false;
      sk_batch_grid = false;
      sk_batch_inner = false;
      sk_coalesce = None;
      sk_swizzle = None;
      sk_depth = 1;
      sk_pack_prec = None;
      sk_tile = None;
      sk_no_bank_pad = false;
    }
  in
  let builder_res =
    Autotune.with_sketch_builder_fault
      (fun _ -> Error injected_cause)
      (fun () -> Autotune.sketch_schedule ~accum_prec:Fn.id ~p:conv_p opt)
  in
  p "with_sketch_builder_fault returning Error short-circuits sketch_schedule with that exact cause"
    (match builder_res with
    | Error cause -> Outcome.equal_cause cause injected_cause
    | Ok _ -> false);
  (* 8. [sketch_schedule]: coalesced prefix check precedes [family_schedule]. *)
  let coal_p = { conv_p with sk_conv = false; sk_coalesce = Some Autotune.Coalesce_columns } in
  let plain_p = { conv_p with sk_conv = false; sk_coalesce = None } in
  p "sketch_schedule with sk_coalesce=Some refuses on coalesced layout before family_schedule"
    (has_sub ~sub:"interior batch loop coalesces"
       (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:coal_p opt));
  p "sketch_schedule twin with sk_coalesce=None reaches family_schedule's no-matmul refusal"
    (has_sub ~sub:"no matmul micro-kernel detected"
       (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:plain_p opt))
