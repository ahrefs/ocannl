(* gh-ocannl-2836: verify that every [Low_level.simplify_llc] and [Assignments.lower_set_vec_unop]
   site that previously carried a "local read order" [ignore (Lazy.force ...dims)] settles the same
   precision whether [dims] is forced first or left open, on hand-built IR with literal projections,
   unclosed shapes, and unsettled precision. For [simplify_llc], which reads no dimensions, also pin
   that the pass leaves [dims] unforced. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Ll_builders
open Verdict.Claims
module Asgns = Ir.Assignments

let next_id = ref 28360

let closed_node ?(dims = [| 1 |]) ~prec label =
  let first_id = !next_id in
  Int.incr next_id;
  let tn = (node_factory ~prec ~first_id ~dims ()) label in
  ignore (Lazy.force tn.dims : int array);
  ignore (Lazy.force tn.storage_prec : Ops.prec);
  tn

let open_leaf_linked ?(output_dims = [ 4 ]) target_prec =
  Tensor.unsafe_reinitialize ();
  let a = Operation.range_of_shape ~output_dims () in
  let%op consumer = a + a in
  Tn.update_prec consumer.value target_prec;
  a

let open_uniform_linked ?(output_dims = [ 4 ]) target_prec =
  Tensor.unsafe_reinitialize ();
  let u = TDSL.uniform () ~output_dims () in
  let%op consumer = u + u in
  Tn.update_prec consumer.value target_prec;
  u

let open_free_bottom_up_linked ?(output_dims = [ 4 ]) target_prec =
  Tensor.unsafe_reinitialize ();
  let x = Operation.range_of_shape ~output_dims () in
  let y = Operation.range_of_shape ~output_dims () in
  let%op mid = x + y in
  let%op consumer = mid + mid in
  Tn.update_prec consumer.value target_prec;
  mid

let check_open_precondition (t : Tensor.t) =
  (not t.shape.Shape.closed)
  && (not (Lazy.is_val t.value.dims))
  && not (Lazy.is_val t.value.storage_prec)

let check_fp16_exn f = match f () with () -> None | exception Utils.User_error msg -> Some msg

let has_local_scope llc =
  Ll_test.count_scalar llc ~f:(function LL.Local_scope _ -> true | _ -> false) > 0

let literal_vec_projections ~lhs_dims ~counter_size ~lanes =
  let iter_sym = sym () in
  let lhs_idx = if lanes = 1 then iter iter_sym else aff [ (lanes, iter_sym) ] 0 in
  Lazy.from_val
    Idx.
      {
        components = [| [ (counter_size, iter_sym) ] |];
        lhs_dims;
        rhs_dims = [| [| counter_size |] |];
        project_lhs = [| lhs_idx |];
        project_rhs = [| [| iter iter_sym |] |];
        extent_syms = [];
        debug_info = { spec = "gh-2836 literal"; derived_for = Sexp.Atom "gh-2836"; trace = [] };
      }

let collect_vec_lengths llc =
  let open LL.Access_fold in
  let statement _ acc = function
    | LL.Set_from_vec { length; _ } -> Continue (length :: acc)
    | _ -> Continue acc
  in
  List.rev (fold ~policy:structural ~hooks:{ (hooks ()) with statement } ~init:[] llc)

let () =
  (* 1. simplify_llc Local_scope collapse arm 1: single Set_local. *)
  Verdict.case "simplify_llc Local_scope collapse arm 1" (fun () ->
      let run ~force_dims_first =
        let a = open_leaf_linked Ops.double in
        let was_open = check_open_precondition a in
        if force_dims_first then ignore (Lazy.force a.value.dims : int array);
        let dst = closed_node ~prec:Ops.double "dst_arm1" in
        let llc = set_at dst (fixed 0) (scope a.value (LL.Constant 1.5)) in
        let simplified = LL.simplify_llc [] llc in
        let collapsed =
          (not (has_local_scope simplified))
          &&
          match simplified with
          | LL.Set { llsc = LL.Constant c; _ } -> Float.(c = 1.5)
          | _ -> false
        in
        let dims_still_unforced = not (Lazy.is_val a.value.dims) in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, collapsed, dims_still_unforced, settled)
      in
      let open_a, collapsed_a, unforced_a, prec_a = run ~force_dims_first:false in
      let open_b, collapsed_b, _, prec_b = run ~force_dims_first:true in
      p "started with open shape and unsettled precision" (open_a && open_b);
      p "collapsed Local_scope via arm 1" (collapsed_a && collapsed_b);
      p "settled to consumer double identically with or without dims forced first"
        (Ops.equal_prec prec_a Ops.double && Ops.equal_prec prec_a prec_b);
      p "simplify_llc left dims unforced" unforced_a);

  (* 2. simplify_llc Local_scope collapse arm 2: two-step Seq (Set_local, Set_local). *)
  Verdict.case "simplify_llc Local_scope collapse arm 2" (fun () ->
      let run ~force_dims_first =
        let a = open_leaf_linked Ops.double in
        let was_open = check_open_precondition a in
        if force_dims_first then ignore (Lazy.force a.value.dims : int array);
        let id = LL.get_scope a.value in
        let src = closed_node ~prec:Ops.double "src_arm2" in
        let dst = closed_node ~prec:Ops.double "dst_arm2" in
        let body =
          seq
            (LL.Set_local (id, get src [| fixed 0 |]))
            (LL.Set_local
               (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.double), (LL.Constant 2.0, Ops.double))))
        in
        let llc = set_at dst (fixed 0) (scope_of id body) in
        let simplified = LL.simplify_llc [] llc in
        let collapsed =
          (not (has_local_scope simplified))
          &&
          match simplified with
          | LL.Set { llsc = LL.Binop (Ops.Add, (LL.Get _, _), (LL.Constant c, _)); _ } ->
              Float.(c = 2.0)
          | _ -> false
        in
        let dims_still_unforced = not (Lazy.is_val a.value.dims) in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, collapsed, dims_still_unforced, settled)
      in
      let open_a, collapsed_a, unforced_a, prec_a = run ~force_dims_first:false in
      let open_b, collapsed_b, _, prec_b = run ~force_dims_first:true in
      p "started with open shape and unsettled precision" (open_a && open_b);
      p "collapsed Local_scope via arm 2" (collapsed_a && collapsed_b);
      p "settled to consumer double identically with or without dims forced first"
        (Ops.equal_prec prec_a Ops.double && Ops.equal_prec prec_a prec_b);
      p "simplify_llc left dims unforced" unforced_a);

  (* 3. simplify_llc Local_scope collapse arm 3: narrowing_read -> Round_prec. *)
  Verdict.case "simplify_llc Local_scope collapse arm 3 (narrowing_read)" (fun () ->
      let run ~force_dims_first =
        let a = open_leaf_linked Ops.half in
        let was_open = check_open_precondition a in
        if force_dims_first then ignore (Lazy.force a.value.dims : int array);
        let src = closed_node ~prec:Ops.single "src_arm3" in
        let dst = closed_node ~prec:Ops.single "dst_arm3" in
        let llc = set_at dst (fixed 0) (scope a.value (get src [| fixed 0 |])) in
        let simplified = LL.simplify_llc [] llc in
        let collapsed =
          (not (has_local_scope simplified))
          &&
          match simplified with
          | LL.Set { llsc = LL.Unop (Ops.Round_prec, (LL.Get _, p)); _ } ->
              Ops.equal_prec p Ops.half
          | _ -> false
        in
        let dims_still_unforced = not (Lazy.is_val a.value.dims) in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, collapsed, dims_still_unforced, settled)
      in
      let open_a, collapsed_a, unforced_a, prec_a = run ~force_dims_first:false in
      let open_b, collapsed_b, _, prec_b = run ~force_dims_first:true in
      p "started with open shape and unsettled precision" (open_a && open_b);
      p "collapsed Local_scope to Round_prec via arm 3" (collapsed_a && collapsed_b);
      p "settled to consumer half identically with or without dims forced first"
        (Ops.equal_prec prec_a Ops.half && Ops.equal_prec prec_a prec_b);
      p "simplify_llc left dims unforced" unforced_a);

  (* 4. simplify_llc round_proc Set_local arm (within = Some dest). *)
  Verdict.case "simplify_llc round_proc Set_local arm" (fun () ->
      let run_const ~force_dims_first =
        let a = open_leaf_linked Ops.half in
        let was_open = check_open_precondition a in
        if force_dims_first then ignore (Lazy.force a.value.dims : int array);
        let id = LL.get_scope a.value in
        let dst = closed_node ~prec:Ops.single "dst_set_local" in
        let loop_idx = sym () in
        (* 1 + 2^-11 is exact in single/double and rounds to 1.0 in half. *)
        let unrounded = 1.0 +. Float.ldexp 1. (-11) in
        let llc =
          set_at dst (fixed 0)
            (scope_of id (loop ~upto:1 loop_idx (LL.Set_local (id, LL.Constant unrounded))))
        in
        let simplified = LL.simplify_llc [] llc in
        let rounded_at_half =
          has_local_scope simplified
          &&
          match simplified with
          | LL.Set
              {
                llsc =
                  LL.Local_scope
                    { body = LL.For_loop { body = LL.Set_local (_, LL.Constant c); _ }; _ };
                _;
              } ->
              Float.(c = 1.0)
          | _ -> false
        in
        let dims_still_unforced = not (Lazy.is_val a.value.dims) in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, rounded_at_half, dims_still_unforced, settled)
      in
      (* Also exercise Set_local with a Get RHS (bypassing check_fp16) to isolate the Set_local
         arm. *)
      let run_get () =
        let a = open_leaf_linked Ops.double in
        let was_open = check_open_precondition a in
        let id = LL.get_scope a.value in
        let src = closed_node ~prec:Ops.double "src_set_local" in
        let dst = closed_node ~prec:Ops.double "dst_set_local_get" in
        let loop_idx = sym () in
        let llc =
          set_at dst (fixed 0)
            (scope_of id (loop ~upto:1 loop_idx (LL.Set_local (id, get src [| fixed 0 |]))))
        in
        let simplified = LL.simplify_llc [] llc in
        let kept = has_local_scope simplified in
        let dims_still_unforced = not (Lazy.is_val a.value.dims) in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, kept, dims_still_unforced, settled)
      in
      let open_a, rounded_a, unforced_a, prec_a = run_const ~force_dims_first:false in
      let open_b, rounded_b, _, prec_b = run_const ~force_dims_first:true in
      let open_g, kept_g, unforced_g, prec_g = run_get () in
      p "started with open shape and unsettled precision" (open_a && open_b && open_g);
      p "reached round_proc Set_local and rounded constant at half"
        (rounded_a && rounded_b && kept_g);
      p "settled to consumer precision identically with or without dims forced first"
        (Ops.equal_prec prec_a Ops.half && Ops.equal_prec prec_a prec_b
       && Ops.equal_prec prec_g Ops.double);
      p "simplify_llc left dims unforced (constant and Get RHS)" (unforced_a && unforced_g));

  (* 5. simplify_llc round_proc at_storage (Set). *)
  Verdict.case "simplify_llc round_proc at_storage" (fun () ->
      let run_const ~force_dims_first =
        let a = open_leaf_linked Ops.half in
        let was_open = check_open_precondition a in
        if force_dims_first then ignore (Lazy.force a.value.dims : int array);
        let unrounded = 1.0 +. Float.ldexp 1. (-11) in
        let llc = set_at a.value (fixed 0) (LL.Constant unrounded) in
        let simplified = LL.simplify_llc [] llc in
        let rounded_at_half =
          match simplified with LL.Set { llsc = LL.Constant c; _ } -> Float.(c = 1.0) | _ -> false
        in
        let dims_still_unforced = not (Lazy.is_val a.value.dims) in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, rounded_at_half, dims_still_unforced, settled)
      in
      (* Also exercise at_storage with a Get RHS (bypassing check_fp16) to isolate at_storage. *)
      let run_get () =
        let a = open_leaf_linked Ops.double in
        let was_open = check_open_precondition a in
        let src = closed_node ~prec:Ops.double "src_at_storage" in
        let llc = set_at a.value (fixed 0) (get src [| fixed 0 |]) in
        let _simplified = LL.simplify_llc [] llc in
        let dims_still_unforced = not (Lazy.is_val a.value.dims) in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, dims_still_unforced, settled)
      in
      let open_a, rounded_a, unforced_a, prec_a = run_const ~force_dims_first:false in
      let open_b, rounded_b, _, prec_b = run_const ~force_dims_first:true in
      let open_g, unforced_g, prec_g = run_get () in
      p "started with open shape and unsettled precision" (open_a && open_b && open_g);
      p "reached at_storage and rounded constant at half" (rounded_a && rounded_b);
      p "settled to consumer precision identically with or without dims forced first"
        (Ops.equal_prec prec_a Ops.half && Ops.equal_prec prec_a prec_b
       && Ops.equal_prec prec_g Ops.double);
      p "simplify_llc left dims unforced (constant and Get RHS)" (unforced_a && unforced_g));

  (* 6. simplify_llc check_fp16 via Set_from_vec (where loop_proc does NOT read tn.storage_prec). *)
  Verdict.case "simplify_llc check_fp16 via Set_from_vec" (fun () ->
      let run ~target_prec ~force_dims_first =
        let a = open_leaf_linked target_prec in
        let was_open = check_open_precondition a in
        if force_dims_first then ignore (Lazy.force a.value.dims : int array);
        let llc =
          set_from_vec ~length:4 ~vec_unop:Ops.Uint4x32_to_prec_uniform a.value
            [| fixed 0 |]
            (LL.Constant 100000., Ops.half)
        in
        let err = check_fp16_exn (fun () -> ignore (LL.simplify_llc [] llc : LL.t)) in
        let dims_still_unforced = not (Lazy.is_val a.value.dims) in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, err, dims_still_unforced, settled)
      in
      let open_h0, err_h0, unforced_h0, prec_h0 =
        run ~target_prec:Ops.half ~force_dims_first:false
      in
      let open_h1, err_h1, _, prec_h1 = run ~target_prec:Ops.half ~force_dims_first:true in
      let open_d0, err_d0, unforced_d0, prec_d0 =
        run ~target_prec:Ops.double ~force_dims_first:false
      in
      let open_d1, err_d1, _, prec_d1 = run ~target_prec:Ops.double ~force_dims_first:true in
      let mentions_fp16 =
        Option.value_map ~default:false ~f:(String.is_substring ~substring:"too big for FP16")
      in
      p "started with open shapes and unsettled precisions"
        (open_h0 && open_h1 && open_d0 && open_d1);
      p "half target rejected by check_fp16 with and without dims forced first"
        (mentions_fp16 err_h0 && mentions_fp16 err_h1);
      p "double target accepted by check_fp16 with and without dims forced first"
        (Option.is_none err_d0 && Option.is_none err_d1);
      p "half and double targets settled identically in both orders"
        (Ops.equal_prec prec_h0 Ops.half && Ops.equal_prec prec_h0 prec_h1
       && Ops.equal_prec prec_d0 Ops.double && Ops.equal_prec prec_d0 prec_d1);
      p "check_fp16 left dims unforced in both cases" (unforced_h0 && unforced_d0));

  (* 7. Assignments.lower_set_vec_unop with literal projections on open frontend tensors. *)
  Verdict.case "Assignments.lower_set_vec_unop with literal projections" (fun () ->
      let run ~build ~target_prec ~output_dims ~counter_size ~lanes ~force_dims_first =
        let a = build ~output_dims target_prec in
        let was_open = check_open_precondition a in
        if force_dims_first then ignore (Lazy.force a.value.dims : int array);
        let bits = closed_node ~dims:[| counter_size |] ~prec:Ops.uint4x32 "bits_vec" in
        let projections =
          literal_vec_projections ~lhs_dims:(Array.of_list output_dims) ~counter_size ~lanes
        in
        let lowered =
          Asgns.to_low_level
            (Leaf
               (Set_vec_unop
                  {
                    op = Ops.Uint4x32_to_prec_uniform;
                    lhs = a.value;
                    rhs = Node bits;
                    projections;
                    projections_debug = "gh-2836 literal";
                  }))
        in
        let lengths = collect_vec_lengths lowered in
        let dims_forced_after = Lazy.is_val a.value.dims && a.shape.Shape.closed in
        let settled = Lazy.force a.value.storage_prec in
        (was_open, lengths, dims_forced_after, settled)
      in
      let check_combo label build target_prec output_dims counter_size lanes expected_lengths =
        let open0, len0, closed0, prec0 =
          run ~build ~target_prec ~output_dims ~counter_size ~lanes ~force_dims_first:false
        in
        let open1, len1, closed1, prec1 =
          run ~build ~target_prec ~output_dims ~counter_size ~lanes ~force_dims_first:true
        in
        p (label ^ ": started open and unsettled") (open0 && open1);
        p
          (label ^ ": emitted expected Set_from_vec lane lengths")
          (List.equal Int.equal len0 expected_lengths && List.equal Int.equal len1 expected_lengths);
        p
          (label ^ ": settled to consumer precision identically in both orders")
          (Ops.equal_prec prec0 target_prec && Ops.equal_prec prec0 prec1);
        p (label ^ ": dims forced and shape closed by lowering") (closed0 && closed1)
      in
      check_combo "open leaf double"
        (fun ~output_dims p -> open_leaf_linked ~output_dims p)
        Ops.double [ 4 ] 2 2 [ 2 ];
      check_combo "open free bottom-up double"
        (fun ~output_dims p -> open_free_bottom_up_linked ~output_dims p)
        Ops.double [ 4 ] 2 2 [ 2 ];
      check_combo "open packed draw double"
        (fun ~output_dims p -> open_uniform_linked ~output_dims p)
        Ops.double [ 4 ] 2 2 [ 2 ];
      check_combo "open packed draw half tail"
        (fun ~output_dims p -> open_uniform_linked ~output_dims p)
        Ops.half [ 4 ] 1 8 [ 4 ];
      check_combo "open packed draw half full"
        (fun ~output_dims p -> open_uniform_linked ~output_dims p)
        Ops.half [ 8 ] 1 8 [ 8 ])
