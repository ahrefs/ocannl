(* gh-ocannl-2573: [Low_level.axis_index_total] owns [Indexing.Doc_helpers.pp_axis_index]-order
   totality for both [Low_level.index_comparisons_total] and [Schedule.Privatize], and
   [Low_level.static_bounds] derives its inclusive [(int * int) option] bounds from
   [Low_level.static_intervals]. *)

open Base
module LL = Ir.Low_level
module Ops = Ir.Ops
module Idx = Ir.Indexing
module Iv = Ir.Interval
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome
open Ll_builders
open Verdict.Claims

let count_ands (llc : LL.t) =
  let count = ref 0 in
  let rec stmt () (l : LL.t) = LL.fold_stmt_children ~stmt ~scalar ~init:() l
  and scalar () (sc : LL.scalar_t) =
    (match sc with LL.Binop (Ops.And, _, _) -> Int.incr count | _ -> ());
    LL.fold_scalar_children ~stmt ~scalar ~init:() sc
  in
  stmt () llc;
  !count

let optimize_pure ?(static_indices = []) ~name llc : LL.optimized =
  let o =
    LL.optimize (LL.empty_optimize_ctx ()) ~unoptim_ll_source:None ~ll_source:None ~name
      static_indices llc
  in
  { o with LL.llc }

let privatize_refusal ?(static_indices = []) ~name ~target ~over llc =
  let opt = optimize_pure ~static_indices ~name llc in
  match
    Sched.apply_classified ~static_indices
      [ Sched.Privatize { target; over; acc_prec = single } ]
      opt
  with
  | Ok (_ : LL.optimized) -> None
  | Error (Outcome.Illegal_schedule { check; _ }) -> Some check
  | Error cause ->
      failwith ("unexpected non-Illegal_schedule refusal: " ^ Outcome.detail_of_cause cause)

let simplify_and_count ~static_indices cond =
  let ip = Ops.index_prec () in
  let out = node_factory ~prec:single ~first_id:257300 ~dims:[| 1 |] () "itb_out" in
  let inp = node_factory ~prec:single ~first_id:257310 ~dims:[| 1 |] () "itb_in" in
  materialize out;
  materialize inp;
  let code =
    set out
      [| fixed 0 |]
      (LL.Ternop (Ops.Where, (cond, ip), (get inp [| fixed 0 |], single), (c 0., single)))
  in
  count_ands (LL.simplify_llc static_indices code)

let cmp_ip op a b =
  let ip = Ops.index_prec () in
  LL.Binop (op, (LL.Embed_index a, ip), (LL.Embed_index b, ip))

let and_ip a b =
  let ip = Ops.index_prec () in
  LL.Binop (Ops.And, (a, ip), (b, ip))

let sym_env_of pairs =
  let map = Map.of_alist_exn (module Idx.Symbol) pairs in
  fun s -> Map.find map s |> Option.value ~default:Iv.top

(* --- Direct unit pins on [Low_level.axis_index_total] for all five divergence points --- *)
let () =
  let s = sym () and s2 = sym () and s_unb = sym () in
  let min_i32 = -2147483648 in
  let max_i32 = 2147483647 in
  let sym_interval =
    sym_env_of [ (s, Iv.of_int_range 0 3); (s2, Iv.of_int_range 0 (max_i32 + 1)) ]
  in
  (* Point 1: bare Iterator checks symbol range. *)
  p "Direct Point 1a: axis_index_total accepts in-range Iterator at int32"
    (LL.axis_index_total ~prec:Ops.int32 ~sym_interval (Idx.Iterator s));
  p "Direct Point 1b: axis_index_total declines out-of-int32 Iterator at int32"
    (not (LL.axis_index_total ~prec:Ops.int32 ~sym_interval (Idx.Iterator s2)));
  p "Direct Point 1c: axis_index_total declines unbounded Iterator at int32"
    (not (LL.axis_index_total ~prec:Ops.int32 ~sym_interval (Idx.Iterator s_unb)));
  p "Direct Point 1d: axis_index_total accepts 2^31 Iterator at int64"
    (LL.axis_index_total ~prec:Ops.int64 ~sym_interval (Idx.Iterator s2));
  (* Point 2: unit-coefficient zero-offset Affine normalizes to Iterator at Indexing's boundary. *)
  let from_ctor = Idx.affine ~symbols:[ (1, s) ] ~offset:0 in
  let sexp_str =
    Printf.sprintf "(Affine (symbols ((1 %s))) (offset 0))" (Sexp.to_string (Idx.sexp_of_symbol s))
  in
  let from_sexp = Idx.axis_index_of_sexp (Sexplib.Sexp.of_string sexp_str) in
  p "Point 2a: Indexing.affine normalizes [(1, s)] + 0 to Iterator s"
    (Idx.equal_axis_index from_ctor (Idx.Iterator s));
  p "Point 2b: Indexing.axis_index_of_sexp normalizes [(1, s)] + 0 to Iterator s"
    (Idx.equal_axis_index from_sexp (Idx.Iterator s));
  (* Point 3: coefficient 1 in Affine behaves identically to explicit product check. *)
  let s_edge = sym () in
  let sym_interval3 =
    sym_env_of [ (s, Iv.of_int_range 0 (max_i32 - 1)); (s_edge, Iv.of_int_range 0 max_i32) ]
  in
  p "Direct Point 3a: axis_index_total accepts 1*s + 1 at boundary [0, Int32.max_value - 1]"
    (LL.axis_index_total ~prec:Ops.int32 ~sym_interval:sym_interval3 (aff [ (1, s) ] 1));
  p "Direct Point 3b: axis_index_total declines 1*s + 1 when sum overflows int32"
    (not (LL.axis_index_total ~prec:Ops.int32 ~sym_interval:sym_interval3 (aff [ (1, s_edge) ] 1)));
  (* Point 4: Sub_axis and Concat decline in axis_index_total. *)
  p "Direct Point 4a: axis_index_total declines Sub_axis"
    (not (LL.axis_index_total ~prec:Ops.int32 ~sym_interval Idx.Sub_axis));
  p "Direct Point 4b: axis_index_total declines Concat"
    (not (LL.axis_index_total ~prec:Ops.int32 ~sym_interval (Idx.Concat [ s ])));
  (* Point 5: negated-offset check rejects Int32.min_value at int32 even when sum fits, accepts
     Int32.min_value + 1 at int32 and Int32.min_value at int64. *)
  p "Direct Point 5a: axis_index_total declines Affine with offset = Int32.min_value at int32"
    (not (LL.axis_index_total ~prec:Ops.int32 ~sym_interval (aff [ (1, s) ] min_i32)));
  p "Direct Point 5b: axis_index_total accepts Affine with offset = Int32.min_value + 1 at int32"
    (LL.axis_index_total ~prec:Ops.int32 ~sym_interval (aff [ (1, s) ] (min_i32 + 1)));
  p "Direct Point 5c: axis_index_total accepts Affine with offset = Int32.min_value at int64"
    (LL.axis_index_total ~prec:Ops.int64 ~sym_interval (aff [ (1, s) ] min_i32));
  (* Left-associated partial sum overflow: 1073741824*a + 1073741824*b - 1 at a=b=1 overflows on the
     first sum even though the final value is Int32.max_value. *)
  let a = sym () and b = sym () in
  let sym_psum = sym_env_of [ (a, Iv.of_int 1); (b, Iv.of_int 1) ] in
  p "Direct partial-sum: axis_index_total declines overflowing left-associated sum at int32"
    (not
       (LL.axis_index_total ~prec:Ops.int32 ~sym_interval:sym_psum
          (aff [ (1073741824, a); (1073741824, b) ] (-1))))

(* --- End-to-end Point 1: bare [Iterator s] in Schedule.Privatize and Low_level.simplify_llc --- *)
let () =
  (* 1a. Outer loop exceeding int32 max (2147483648) under [--ocannl_large_models=false]. *)
  let i_big = sym () and d_big = sym () in
  let out_big = node_factory ~prec:single ~first_id:257320 ~dims:[| 4 |] () "itb_iter_big" in
  materialize out_big;
  let big_entry =
    loop ~from_:0 ~upto:2147483648 i_big
      (loop_n d_big 2
         (if_
            (cmp_ip Ops.Cmplt (iter i_big) (fixed 4))
            (if_
               (cmp_ip Ops.Cmplt (iter d_big) (fixed 1))
               (set_at out_big (iter i_big) (add_own (get out_big [| iter i_big |]) (c 1.0))))))
  in
  p "Point 1a: Privatize refuses bare Iterator whose loop range exceeds int32"
    (Option.equal String.equal
       (privatize_refusal ~name:"itb_iter_big" ~target:out_big ~over:d_big big_entry)
       (Some "privatize_transfer_index_overflow"));
  (* 1b. Unbounded static symbol ([static_range = None]) on bare Iterator. *)
  let s_unb = Idx.make_static_symbol (sym ()) in
  let d_unb = sym () in
  let out_unb = node_factory ~prec:single ~first_id:257321 ~dims:[| 4 |] () "itb_iter_unb" in
  materialize out_unb;
  let unb_entry =
    loop_n d_unb 2
      (if_
         (cmp_ip Ops.Cmplt (iter d_unb) (fixed 1))
         (set_at out_unb (iter s_unb.static_symbol)
            (add_own (get out_unb [| iter s_unb.static_symbol |]) (c 1.0))))
  in
  p "Point 1b: Privatize refuses bare Iterator over unbounded static symbol"
    (Option.equal String.equal
       (privatize_refusal ~static_indices:[ s_unb ] ~name:"itb_iter_unb" ~target:out_unb ~over:d_unb
          unb_entry)
       (Some "privatize_transfer_index_overflow"));
  (* 1c. Bounded in-range static symbol on bare Iterator stays accepted. *)
  let s_ok = Idx.make_static_symbol ~static_range:4 (sym ()) in
  let d_ok = sym () in
  let out_ok = node_factory ~prec:single ~first_id:257322 ~dims:[| 4 |] () "itb_iter_ok" in
  materialize out_ok;
  let ok_entry =
    loop_n d_ok 2
      (if_
         (cmp_ip Ops.Cmplt (iter d_ok) (fixed 1))
         (set_at out_ok (iter s_ok.static_symbol)
            (add_own (get out_ok [| iter s_ok.static_symbol |]) (c 1.0))))
  in
  p "Point 1c: Privatize accepts bare Iterator over bounded in-range static symbol"
    (Option.is_none
       (privatize_refusal ~static_indices:[ s_ok ] ~name:"itb_iter_ok" ~target:out_ok ~over:d_ok
          ok_entry));
  (* gh-ocannl-2662: [schedule_legality] forwards [~static_indices] to [start_application] so
     [Privatize] bounds match [apply_classified]. *)
  let ok_opt = optimize_pure ~static_indices:[ s_ok ] ~name:"itb_iter_ok_legality" ok_entry in
  let ok_priv = [ Sched.Privatize { target = out_ok; over = d_ok; acc_prec = single } ] in
  p "Point 1c (gh-ocannl-2662): schedule_legality with static_indices matches apply_classified"
    (match Sched.schedule_legality ~static_indices:[ s_ok ] ok_opt ok_priv with
    | [ (_, Sched.Op_unknown _) ] -> true
    | _ -> false);
  p "Point 1c (gh-ocannl-2662): schedule_legality without static_indices refuses the same Privatize"
    (match Sched.schedule_legality ok_opt ok_priv with
    | [ (_, Sched.Op_illegal msg) ] -> String.is_substring msg ~substring:"apply failed:"
    | _ -> false);
  (* 1d-1f. simplify_llc keeps Ops.And for unbounded/out-of-range Iterator, promotes bounded one. *)
  let s_ovf = Idx.make_static_symbol ~static_range:2147483649 (sym ()) in
  let cond_of s =
    and_ip (cmp_ip Ops.Cmple (fixed 1) (iter s)) (cmp_ip Ops.Cmplt (iter s) (fixed 3))
  in
  p "Point 1d: simplify_llc retains And on unbounded bare Iterator"
    (simplify_and_count ~static_indices:[ s_unb ] (cond_of s_unb.static_symbol) = 1);
  p "Point 1e: simplify_llc retains And on out-of-int32 bare Iterator"
    (simplify_and_count ~static_indices:[ s_ovf ] (cond_of s_ovf.static_symbol) = 1);
  p "Point 1f: simplify_llc promotes And to Mul on bounded in-range bare Iterator"
    (simplify_and_count ~static_indices:[ s_ok ] (cond_of s_ok.static_symbol) = 0)

(* --- End-to-end Point 3: coefficient 1 inside Affine --- *)
let () =
  let s_ok = Idx.make_static_symbol ~static_range:10 (sym ()) in
  let s_edge = Idx.make_static_symbol ~static_range:2147483648 (sym ()) in
  let cond_of s =
    and_ip (cmp_ip Ops.Cmple (iter s) (fixed 5)) (cmp_ip Ops.Cmple (fixed 3) (aff [ (1, s) ] 1))
  in
  p "Point 3a: simplify_llc promotes And on in-range 1*s + 1"
    (simplify_and_count ~static_indices:[ s_ok ] (cond_of s_ok.static_symbol) = 0);
  p "Point 3b: simplify_llc retains And on overflowing 1*s + 1 (s up to Int32.max_value)"
    (simplify_and_count ~static_indices:[ s_edge ] (cond_of s_edge.static_symbol) = 1);
  let i_ok3 = sym () and d_ok3 = sym () in
  let out_ok3 = node_factory ~prec:single ~first_id:257325 ~dims:[| 8 |] () "itb_c1_ok" in
  materialize out_ok3;
  let ok3_cell = aff [ (1, i_ok3) ] 1 in
  let ok3_entry =
    loop_n i_ok3 4
      (loop_n d_ok3 2
         (if_
            (cmp_ip Ops.Cmplt (iter d_ok3) (fixed 1))
            (set_at out_ok3 ok3_cell (add_own (get out_ok3 [| ok3_cell |]) (c 1.0)))))
  in
  p "Point 3c: Privatize accepts in-range 1*i + 1"
    (Option.is_none (privatize_refusal ~name:"itb_c1_ok" ~target:out_ok3 ~over:d_ok3 ok3_entry));
  let i_ovf3 = sym () and d_ovf3 = sym () in
  let out_ovf3 = node_factory ~prec:single ~first_id:257326 ~dims:[| 8 |] () "itb_c1_ovf" in
  materialize out_ovf3;
  let ovf3_cell = aff [ (1, i_ovf3) ] 1 in
  let ovf3_entry =
    loop ~from_:0 ~upto:2147483647 i_ovf3
      (loop_n d_ovf3 2
         (if_
            (cmp_ip Ops.Cmplt (iter i_ovf3) (fixed 4))
            (if_
               (cmp_ip Ops.Cmplt (iter d_ovf3) (fixed 1))
               (set_at out_ovf3 ovf3_cell (add_own (get out_ovf3 [| ovf3_cell |]) (c 1.0))))))
  in
  p "Point 3d: Privatize refuses overflowing 1*i + 1 (i up to Int32.max_value)"
    (Option.equal String.equal
       (privatize_refusal ~name:"itb_c1_ovf" ~target:out_ovf3 ~over:d_ovf3 ovf3_entry)
       (Some "privatize_transfer_index_overflow"))

(* --- End-to-end Point 4: Privatize skips Sub_axis on flattened access --- *)
let () =
  let i = sym () and d = sym () in
  let out_flat = node_factory ~prec:single ~first_id:257330 ~dims:[| 2; 2 |] () "itb_sub_ok" in
  materialize out_flat;
  let flat_idcs = [| Idx.Sub_axis; iter i |] in
  let flat_entry =
    loop_n i 4
      (loop_n d 2
         (if_
            (cmp_ip Ops.Cmplt (iter d) (fixed 1))
            (set out_flat flat_idcs (add_own (get out_flat flat_idcs) (c 1.0)))))
  in
  p "Point 4: Privatize skips Sub_axis on flattened access when remaining axes are total"
    (Option.is_none (privatize_refusal ~name:"itb_sub_ok" ~target:out_flat ~over:d flat_entry))

(* --- End-to-end Point 5: negated-offset check in simplify_llc and Privatize --- *)
let () =
  let min_i32 = -2147483648 in
  let min_i32_plus_1 = -2147483647 in
  let s = Idx.make_static_symbol ~static_range:2 (sym ()) in
  let cond_min =
    and_ip
      (cmp_ip Ops.Cmple (iter s.static_symbol) (fixed 0))
      (cmp_ip Ops.Cmplt (aff [ (1, s.static_symbol) ] min_i32) (fixed min_i32_plus_1))
  in
  let cond_ok =
    and_ip
      (cmp_ip Ops.Cmple (iter s.static_symbol) (fixed 0))
      (cmp_ip Ops.Cmplt (aff [ (1, s.static_symbol) ] min_i32_plus_1) (fixed (min_i32_plus_1 + 1)))
  in
  p "Point 5a: simplify_llc retains And on Affine with offset = Int32.min_value"
    (simplify_and_count ~static_indices:[ s ] cond_min = 1);
  p "Point 5b: simplify_llc promotes And on Affine with offset = Int32.min_value + 1"
    (simplify_and_count ~static_indices:[ s ] cond_ok = 0);
  let i_min = sym () and d_min = sym () in
  let out_min = node_factory ~prec:single ~first_id:257340 ~dims:[| 4 |] () "itb_neg_off_min" in
  materialize out_min;
  let min_cell = aff [ (1, i_min) ] min_i32 in
  let min_entry =
    loop_n i_min 2
      (loop_n d_min 2
         (if_
            (cmp_ip Ops.Cmplt (iter d_min) (fixed 1))
            (set_at out_min min_cell (add_own (get out_min [| min_cell |]) (c 1.0)))))
  in
  p "Point 5c: Privatize refuses Affine with offset = Int32.min_value"
    (Option.equal String.equal
       (privatize_refusal ~name:"itb_neg_off_min" ~target:out_min ~over:d_min min_entry)
       (Some "privatize_transfer_index_overflow"))

(* --- static_bounds r <= 0 edge (derived from static_intervals) --- *)
let () =
  let check_covered ~static_indices ~write_upto ~read_idx =
    let i = sym () in
    let tn = node_factory ~prec:single ~first_id:257350 ~dims:[| 4 |] () "itb_sb_tn" in
    let out = node_factory ~prec:single ~first_id:257360 ~dims:[| 1 |] () "itb_sb_out" in
    materialize tn;
    materialize out;
    let code =
      seq
        (loop ~from_:0 ~upto:write_upto i (set_at tn (iter i) (c 1.0)))
        (set_at out (fixed 0) (get tn [| read_idx |]))
    in
    let accs = LL.affine_accesses code in
    match LL.reads_covered_query static_indices accs tn with
    | `Covered -> true
    | `Covered_rmw_exempt _ | `Unknown _ -> false
  in
  let s_zero_idx = Idx.make_static_symbol ~static_range:0 (sym ()) in
  let s_neg_idx = Idx.make_static_symbol ~static_range:(-2) (sym ()) in
  let s_neg_ext = Idx.make_static_symbol ~static_range:(-2) ~used_as:`Extent (sym ()) in
  let s_zero_ext = Idx.make_static_symbol ~static_range:0 ~used_as:`Extent (sym ()) in
  let s_pos_idx = Idx.make_static_symbol ~static_range:3 (sym ()) in
  let s_pos_ext = Idx.make_static_symbol ~static_range:3 ~used_as:`Extent (sym ()) in
  let ivs =
    LL.static_intervals [ s_zero_idx; s_neg_idx; s_neg_ext; s_zero_ext; s_pos_idx; s_pos_ext ]
  in
  p_all "static_intervals maps empty declared static ranges to Interval.top"
    [ s_zero_idx; s_neg_idx; s_neg_ext ] ~f:(fun ss ->
      Iv.is_top (Map.find_exn ivs ss.Idx.static_symbol));
  p "static_intervals maps r=0 extent to singleton [0, 0]"
    (Iv.equal (Map.find_exn ivs s_zero_ext.static_symbol) (Iv.of_int_range 0 0));
  p "static_intervals maps positive index r=3 to [0, 2] and extent r=3 to [0, 3]"
    (Iv.equal (Map.find_exn ivs s_pos_idx.static_symbol) (Iv.of_int_range 0 2)
    && Iv.equal (Map.find_exn ivs s_pos_ext.static_symbol) (Iv.of_int_range 0 3));
  p "static_bounds r=0 (index): reads_covered_query declines instead of flipping (0, -1)"
    (not
       (check_covered ~static_indices:[ s_zero_idx ] ~write_upto:1
          ~read_idx:(aff [ (1, s_zero_idx.static_symbol) ] 1)));
  p "static_bounds r=-2 (extent): reads_covered_query declines instead of flipping (0, -2)"
    (not
       (check_covered ~static_indices:[ s_neg_ext ] ~write_upto:2
          ~read_idx:(aff [ (1, s_neg_ext.static_symbol) ] 2)));
  p "static_bounds r=0 (extent): preserves exact [0, 0] coverage"
    (check_covered ~static_indices:[ s_zero_ext ] ~write_upto:0
       ~read_idx:(iter s_zero_ext.static_symbol));
  p "static_bounds r=3 (index): [0, 2] covers read at s"
    (check_covered ~static_indices:[ s_pos_idx ] ~write_upto:2
       ~read_idx:(iter s_pos_idx.static_symbol));
  p "static_bounds r=3 (index): [0, 1] does not cover read at s"
    (not
       (check_covered ~static_indices:[ s_pos_idx ] ~write_upto:1
          ~read_idx:(iter s_pos_idx.static_symbol)));
  p "static_bounds r=3 (extent): [0, 2] does not cover read at s (extent is inclusive [0, 3])"
    (not
       (check_covered ~static_indices:[ s_pos_ext ] ~write_upto:2
          ~read_idx:(iter s_pos_ext.static_symbol)));
  p "static_bounds r=3 (extent): [0, 3] covers read at s"
    (check_covered ~static_indices:[ s_pos_ext ] ~write_upto:3
       ~read_idx:(iter s_pos_ext.static_symbol));
  let s_exact_hi = Idx.make_static_symbol ~static_range:(1 lsl 52) (sym ()) in
  let s_inexact_hi = Idx.make_static_symbol ~static_range:(1 lsl 54) (sym ()) in
  p "static_bounds r=2^52 (exact in float): matching write covers read at s"
    (check_covered ~static_indices:[ s_exact_hi ]
       ~write_upto:((1 lsl 52) - 1)
       ~read_idx:(iter s_exact_hi.static_symbol));
  p "static_bounds r=2^54 (inexact in float): matching write declines because static_bounds is None"
    (not
       (check_covered ~static_indices:[ s_inexact_hi ]
          ~write_upto:((1 lsl 54) - 1)
          ~read_idx:(iter s_inexact_hi.static_symbol)))

(* --- [Low_level.eval_axis_index], the concrete twin of [axis_index_total] --- *)
(* Within the parity [Low_level.eval_axis_index]'s interface states, the two must agree:
   [eval_axis_index] is [Some] exactly when [axis_index_total] holds, and then it is the index's
   value. Each case below sits on one boundary of the shared evaluation order: the symbol value,
   the coefficient, the product, a hidden partial sum, and the offset with its negation; the last
   two sit past the stated cutoff. *)
let () =
  let a = sym () and b = sym () and unbound = sym () in
  let max_i32 = 2147483647 and min_i32 = -2147483648 in
  let check label ~prec ~env idx ~expected =
    let env64 = List.map env ~f:(fun (s, v) -> (s, Int64.of_int v)) in
    let sym_interval s =
      match List.Assoc.find env ~equal:Idx.equal_symbol s with
      | Some v -> Iv.of_int v
      | None -> Iv.top
    in
    let got = LL.eval_axis_index ~prec ~env:env64 idx in
    p
      ("eval_axis_index " ^ label ^ ": value")
      (Option.equal Int64.equal got (Option.map expected ~f:Int64.of_int));
    p
      ("eval_axis_index " ^ label ^ ": agrees with axis_index_total")
      (Bool.equal (Option.is_some got) (LL.axis_index_total ~prec ~sym_interval idx))
  in
  let i32 = Ops.int32 and i64 = Ops.int64 in
  check "in-range Iterator at int32" ~prec:i32 ~env:[ (a, 7) ] (iter a) ~expected:(Some 7);
  check "Iterator at 2^31 overflows int32" ~prec:i32
    ~env:[ (a, max_i32 + 1) ]
    (iter a) ~expected:None;
  check "Iterator at 2^31 fits int64" ~prec:i64
    ~env:[ (a, max_i32 + 1) ]
    (iter a)
    ~expected:(Some (max_i32 + 1));
  check "unbound symbol declines" ~prec:i32 ~env:[] (iter unbound) ~expected:None;
  check "Fixed_idx at int32 min fits" ~prec:i32 ~env:[] (fixed min_i32) ~expected:(Some min_i32);
  check "Fixed_idx at 2^31 overflows int32" ~prec:i32 ~env:[] (fixed (max_i32 + 1)) ~expected:None;
  check "product at 2^31 overflows int32" ~prec:i32
    ~env:[ (a, 1073741824) ]
    (aff [ (2, a) ] 0)
    ~expected:None;
  check "product just below 2^31 fits int32" ~prec:i32
    ~env:[ (a, 1073741823) ]
    (aff [ (2, a) ] 1)
    ~expected:(Some max_i32);
  check "out-of-range coefficient declines even at a zero product" ~prec:i32
    ~env:[ (a, 0) ]
    (aff [ (max_i32 + 1, a) ] 0)
    ~expected:None;
  check "overflowing partial sum hidden by an in-range total declines" ~prec:i32
    ~env:[ (a, 1); (b, 1) ]
    (aff [ (1073741824, a); (1073741824, b) ] (-1))
    ~expected:None;
  check "negated offset at int32 min declines although the sum fits" ~prec:i32
    ~env:[ (a, max_i32) ]
    (aff [ (1, a) ] min_i32)
    ~expected:None;
  check "negated offset one above int32 min fits" ~prec:i32
    ~env:[ (a, max_i32) ]
    (aff [ (1, a) ] (min_i32 + 1))
    ~expected:(Some 0);
  check "final offset addition overflows int32" ~prec:i32
    ~env:[ (a, max_i32) ]
    (aff [ (1, a) ] 1)
    ~expected:None;
  check "negative coefficient product at int64" ~prec:i64
    ~env:[ (a, max_i32 + 1); (b, 3) ]
    (aff [ (-2, a); (1, b) ] 5)
    ~expected:(Some ((-2 * (max_i32 + 1)) + 3 + 5));
  check "Sub_axis declines" ~prec:i32 ~env:[] Idx.Sub_axis ~expected:None;
  (* Past the interval analysis's exact-integer cutoff the totality check declines while the checked
     integer arithmetic still evaluates: a product, and an offset a negative symbol value
     cancels. *)
  (let big = 1 lsl 52 in
   let env = [ (a, Int64.of_int big) ] and sym_interval _ = Iv.of_int big in
   p "eval_axis_index evaluates 3 * 2^52 at int64 where axis_index_total declines"
     (Option.equal Int64.equal
        (LL.eval_axis_index ~prec:i64 ~env (aff [ (3, a) ] 0))
        (Some (Int64.of_int (3 * big)))
     && not (LL.axis_index_total ~prec:i64 ~sym_interval (aff [ (3, a) ] 0))));
  (let cutoff = 1 lsl 53 in
   let env = [ (a, -1L) ] and sym_interval _ = Iv.of_int (-1) in
   p "eval_axis_index evaluates s + 2^53 at s = -1, int64, where axis_index_total declines"
     (Option.equal Int64.equal
        (LL.eval_axis_index ~prec:i64 ~env (aff [ (1, a) ] cutoff))
        (Some (Int64.of_int (cutoff - 1)))
     && not (LL.axis_index_total ~prec:i64 ~sym_interval (aff [ (1, a) ] cutoff))));
  (* [axis_index_total] also judges float index precisions; the concrete twin evaluates only signed
     integer ones. *)
  p "eval_axis_index declines a non-integer precision"
    (Option.is_none (LL.eval_axis_index ~prec:Ops.single ~env:[ (a, 1L) ] (iter a)))

(* --- [Low_level.eval_index_condition] --- *)
let () =
  let a = sym () and b = sym () in
  let ip = Ops.index_prec () in
  let env = [ (a, 3L); (b, 2147483647L) ] in
  let lt idx n =
    LL.Binop (Ops.Cmplt, (LL.Embed_index idx, ip), (LL.Constant (Float.of_int n), ip))
  in
  let and_ x y = LL.Binop (Ops.And, (x, ip), (y, ip)) in
  let eval cond = LL.eval_index_condition ~prec:Ops.int32 ~env cond in
  p "eval_index_condition: a < 4 holds at a = 3"
    (Option.equal Bool.equal (eval (lt (iter a) 4)) (Some true));
  p "eval_index_condition: a < 3 fails at a = 3"
    (Option.equal Bool.equal (eval (lt (iter a) 3)) (Some false));
  p "eval_index_condition: an overflowing index leaves the comparison undecided"
    (Option.is_none (eval (lt (aff [ (1, b) ] 1) 4)));
  p "eval_index_condition: a false conjunct decides an And with an undecided one"
    (Option.equal Bool.equal (eval (and_ (lt (iter a) 3) (lt (aff [ (1, b) ] 1) 4))) (Some false));
  p "eval_index_condition: a non-integer condition precision declines"
    (Option.is_none (LL.eval_index_condition ~prec:Ops.single ~env (lt (iter a) 4)))
