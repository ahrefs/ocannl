(* Pins expansion and runtime execution of wrapped %cd operands (if, match, let open, let module)
   around .value/.grad/.merge, and non-capturing temporaries for non-identifier operands
   (gh-ocannl-2918). Both this file and its promoted _expected.ml are compiled and run on cc. *)
open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims

let mk_val v = NTDSL.ndarray [| v |] ~output_dims:[ 1 ] ()
let mk_diff_val v = Tensor.term_init [| v |] ~grad_spec:Tensor.Require_grad ()

let run_comp ?requests ctx comp =
  let ctx, routine = Train.to_routine ?requests ctx Ir.Indexing.Empty comp in
  Train.run ctx routine;
  ctx

(* 1. if-then-else around .value (unannotated / raw_accum path — the issue reproducer). *)
let run_if_value_raw cond =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 3.0 in
  let b = mk_val 7.0 in
  let%cd cd_if_value_raw = { r1 } =: (if cond then a.value else b.value) + 0 in
  let ctx = run_comp (Context.cpu ()) cd_if_value_raw in
  (Context.get_value ctx r1.Tensor.value [| 0 |], Tensor.is_fwd_root a, Tensor.is_fwd_root b)

(* 2. if-then-else around .value with explicit ~projections (process_assign path). *)
let run_if_value_proj cond =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 3.0 in
  let b = mk_val 7.0 in
  let%cd op_asn ~t ~t1 ~t2 ~projections =
    v =: fst (if cond then t1.value else t2.value) t2 ~projections
  in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.binop ~op_label:"cd_if_value_proj" ~compose_op:Shape.Pointwise_bin ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad a b ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 0 |]

(* 3. match around .value, including a pattern-bound tensor variable. *)
let run_match_value choice =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 5.0 in
  let b = mk_val 11.0 in
  let opt = match choice with `A -> Some a | `B -> None in
  let%cd cd_match_value = { r_m } =: (match opt with Some x -> x.value | None -> b.value) + 0 in
  let ctx = run_comp (Context.cpu ()) cd_match_value in
  Context.get_value ctx r_m.Tensor.value [| 0 |]

(* 4. let open around .value: reads the opened module's binding, not an outer binding of the same
   name, and accepts names bound only inside the opened module. *)
module Only_in_module = struct
  let mk_only () = mk_val 13.0
end

let run_open_value () =
  Tensor.unsafe_reinitialize ();
  let local_t = mk_val 99.0 in
  let module Local_tensors = struct
    let local_t = mk_val 17.0
    let only_here = Only_in_module.mk_only ()
  end in
  let%cd cd_open_shadow =
    { r_o1 }
    =: (let open Local_tensors in
        local_t.value)
       + 0
  in
  let%cd cd_open_only =
    { r_o2 }
    =: (let open Local_tensors in
        only_here.value)
       + 0
  in
  let ctx = run_comp (Context.cpu ()) cd_open_shadow in
  let ctx2 = run_comp (Context.cpu ()) cd_open_only in
  let _ = local_t in
  (Context.get_value ctx r_o1.Tensor.value [| 0 |], Context.get_value ctx2 r_o2.Tensor.value [| 0 |])

(* 5. let module around .value: evaluates the module expression once. *)
let run_letmodule_value () =
  Tensor.unsafe_reinitialize ();
  let calls = ref 0 in
  let%cd cd_letmodule_value =
    { r_lm }
    =: (let module M = struct
          let () = Int.incr calls
          let t = mk_val 23.0
        end in
        M.t.value)
       + 0
  in
  let ctx = run_comp (Context.cpu ()) cd_letmodule_value in
  (Context.get_value ctx r_lm.Tensor.value [| 0 |], !calls)

(* 6. Nested wrappers: if around let open and match. *)
let run_nested_wrapper cond =
  Tensor.unsafe_reinitialize ();
  let module M = struct
    let t = mk_val 29.0
  end in
  let fallback = mk_val 31.0 in
  let%cd cd_nested_wrapper =
    { r_n }
    =: (if cond then
          let open M in
          t.value
        else match Some fallback with Some x -> x.value | None -> fallback.value)
       + 0
  in
  let ctx = run_comp (Context.cpu ()) cd_nested_wrapper in
  Context.get_value ctx r_n.Tensor.value [| 0 |]

(* 7. if-then-else around .grad (raw_accum path). *)
let run_if_grad_raw cond =
  Tensor.unsafe_reinitialize ();
  let a = mk_diff_val 1.0 in
  let b = mk_diff_val 2.0 in
  let%cd cd_if_grad_raw = { r_g } =: (if cond then a.grad else b.grad) + 0 in
  let a_grad = (Option.value_exn a.Tensor.diff).Tensor.grad in
  let b_grad = (Option.value_exn b.Tensor.diff).Tensor.grad in
  let ctx = Context.cpu () in
  let ctx = Context.set_values ctx a_grad [| 41.0 |] in
  let ctx = Context.set_values ctx b_grad [| 43.0 |] in
  let ctx = run_comp ctx cd_if_grad_raw in
  Context.get_value ctx r_g.Tensor.value [| 0 |]

(* 8. Wrapped .value on the assigned-to (LHS) side. *)
let run_lhs_if_value cond =
  Tensor.unsafe_reinitialize ();
  let a = NTDSL.term ~label:[ "lhs_a" ] ~output_dims:[ 1 ] () in
  let b = NTDSL.term ~label:[ "lhs_b" ] ~output_dims:[ 1 ] () in
  let src = mk_val 53.0 in
  let%cd cd_lhs_if_value = (if cond then a.value else b.value) =: src in
  let ctx = Context.cpu () in
  let ctx = Context.set_values ctx a.Tensor.value [| 101.0 |] in
  let ctx = Context.set_values ctx b.Tensor.value [| 103.0 |] in
  let ctx =
    run_comp
      ~requests:[ (a.Tensor.value, Materialize); (b.Tensor.value, Materialize) ]
      ctx cd_lhs_if_value
  in
  (Context.get_value ctx a.Tensor.value [| 0 |], Context.get_value ctx b.Tensor.value [| 0 |])

(* 9. Capture avoidance: user variable named like the old temporary [nondiff__for_rhs1]. *)
let run_capture_old_name () =
  Tensor.unsafe_reinitialize ();
  let nondiff__for_rhs1 = NTDSL.term ~label:[ "user_old" ] ~output_dims:[ 1 ] () in
  let make () = mk_val 59.0 in
  let%cd cd_capture_old = nondiff__for_rhs1 =: id [%oc make ()] ~logic:"." in
  let ctx = Context.cpu () in
  let ctx = Context.set_values ctx nondiff__for_rhs1.Tensor.value [| 5.0 |] in
  let ctx =
    run_comp ~requests:[ (nondiff__for_rhs1.Tensor.value, Materialize) ] ctx cd_capture_old
  in
  Context.get_value ctx nondiff__for_rhs1.Tensor.value [| 0 |]

(* 10. Capture avoidance: user variable colliding with the new base temporary name [__cd_rhs1]. *)
let run_capture_new_name () =
  Tensor.unsafe_reinitialize ();
  let __cd_rhs1 = NTDSL.term ~label:[ "user_new" ] ~output_dims:[ 1 ] () in
  let make () = mk_val 61.0 in
  let%cd cd_capture_new = __cd_rhs1 =: id [%oc make ()] ~logic:"." in
  let ctx = Context.cpu () in
  let ctx = Context.set_values ctx __cd_rhs1.Tensor.value [| 5.0 |] in
  let ctx = run_comp ~requests:[ (__cd_rhs1.Tensor.value, Materialize) ] ctx cd_capture_new in
  Context.get_value ctx __cd_rhs1.Tensor.value [| 0 |]

(* 11. %oc escape in a code conditional keeps Unknown tag and combines with Code. *)
let run_if_code_oc cond =
  Tensor.unsafe_reinitialize ();
  let t = mk_val 67.0 in
  let%cd cd_if_code_oc = if cond then t.forward else [%oc Ir.Assignments.empty_comp] in
  let _ = cd_if_code_oc in
  Tensor.is_fwd_root t

(* 12. Wrapped non-identifier .merge binds once so effectful lookup runs once. *)
let check_wrapped_non_ident_merge cond a b =
  let calls = ref 0 in
  let lookup () =
    Int.incr calls;
    a
  in
  let%cd cd_wrapped_merge = { r_mg } =: if cond then [%oc lookup ()].merge else b.merge in
  ignore (r_mg, cd_wrapped_merge);
  !calls

(* 13. Projection callback binder [lhs] does not capture a user [lhs] in a wrapper condition. *)
let run_proj_callback_lhs_no_capture () =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 83.0 in
  let b = mk_val 89.0 in
  let lhs = a.Tensor.value in
  let%cd op_asn ~t ~t1:_ ~t2:_ ~projections =
    t =: fst (if Base.phys_equal lhs a.Tensor.value then a.value else b.value) b ~projections
  in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.binop ~op_label:"cd_proj_lhs_nocapture" ~compose_op:Shape.Pointwise_bin ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad a b ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 0 |]

(* 14. Direct non-identifier (if c then a else b).value and .grad bind once on raw_accum. *)
let run_non_ident_value_raw cond =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 97.0 in
  let b = mk_val 101.0 in
  let cond_calls = ref 0 in
  let check () =
    Int.incr cond_calls;
    cond
  in
  let%cd cd_non_ident_val = { r_nv } =: (if check () then a else b).value + 0 in
  let ctx = run_comp (Context.cpu ()) cd_non_ident_val in
  (Context.get_value ctx r_nv.Tensor.value [| 0 |], !cond_calls)

let run_non_ident_lhs_grad_raw cond =
  Tensor.unsafe_reinitialize ();
  let a = mk_diff_val 1.0 in
  let b = mk_diff_val 2.0 in
  let src = mk_val 107.0 in
  let a_grad = (Option.value_exn a.Tensor.diff).Tensor.grad in
  let b_grad = (Option.value_exn b.Tensor.diff).Tensor.grad in
  let%cd cd_non_ident_lhs_grad = (if cond then a else b).grad =: src in
  let ctx = Context.cpu () in
  let ctx = Context.set_values ctx a_grad [| 109.0 |] in
  let ctx = Context.set_values ctx b_grad [| 113.0 |] in
  let ctx =
    run_comp ~requests:[ (a_grad, Materialize); (b_grad, Materialize) ] ctx cd_non_ident_lhs_grad
  in
  (Context.get_value ctx a_grad [| 0 |], Context.get_value ctx b_grad [| 0 |])

(* 15. Projection callback binder [lhs] avoids identifiers synthesized from einsum spec strings
   ([Int.to_string lhs] / [Int.to_string lhs_]). *)
let run_proj_callback_einsum_lhs cond =
  Tensor.unsafe_reinitialize ();
  let x = NTDSL.ndarray [| 10.0; 20.0; 30.0; 40.0 |] ~output_dims:[ 4 ] () in
  let b = NTDSL.ndarray [| 7.0; 9.0 |] ~output_dims:[ 2 ] () in
  let lhs = 2 in
  let%cd op_asn ~t ~t1:_ ~projections =
    t =: (if cond then (x ++ "lhs*o => o").value else b.value) ~projections
  in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.unop ~op_label:"cd_proj_einsum_lhs" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad b ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 1 |]

let run_proj_callback_einsum_lhs_underscore lhs =
  Tensor.unsafe_reinitialize ();
  let x = NTDSL.ndarray [| 10.0; 20.0; 30.0; 40.0 |] ~output_dims:[ 4 ] () in
  let b = NTDSL.ndarray [| 7.0; 9.0 |] ~output_dims:[ 2 ] () in
  let lhs_ = 2 in
  let%cd op_asn ~t ~t1:_ ~projections =
    t =: (if lhs then (x ++ "lhs_*o => o").value else b.value) ~projections
  in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.unop ~op_label:"cd_proj_einsum_lhs_" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad b ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 1 |]

(* 16. make_fresh_ident avoids identifier-shaped tokens inside string literals in the payload. *)
let run_string_token_freshness cond =
  Tensor.unsafe_reinitialize ();
  let b = mk_val 127.0 in
  let%cd cd_str_tok =
    { r_st }
    =: (if cond then (NTDSL.ndarray [| 131.0 |] ~label:[ "__cd_rhs1" ] ~output_dims:[ 1 ] ()).value
        else b.value)
       + 0
  in
  let ctx = run_comp (Context.cpu ()) cd_str_tok in
  Context.get_value ctx r_st.Tensor.value [| 0 |]

(* 17. Nested [%cd] quotations inside projection callbacks do not have their einsum coefficients
   captured by the enclosing [lhs] or [rhs] callback binder. *)
let run_proj_callback_nested_lhs lhs =
  Tensor.unsafe_reinitialize ();
  let x = NTDSL.ndarray [| 10.0; 20.0; 30.0; 40.0 |] ~output_dims:[ 4 ] () in
  let b = NTDSL.ndarray [| 7.0; 9.0 |] ~output_dims:[ 2 ] () in
  let alt = NTDSL.ndarray [| 1.0; 2.0 |] ~output_dims:[ 2 ] () in
  let lhs_ = 2 in
  let%cd op_asn ~t ~t1:_ ~projections =
    (if Int.equal lhs_ 2 then t else alt).value
    =: (if lhs then [%cd x ++ "lhs_*o => o"].value else b.value) ~projections
  in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.unop ~op_label:"cd_proj_nested_lhs" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad b ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 1 |]

let run_proj_callback_nested_rhs rhs =
  Tensor.unsafe_reinitialize ();
  let x = NTDSL.ndarray [| 10.0; 20.0; 30.0; 40.0 |] ~output_dims:[ 4 ] () in
  let a = NTDSL.ndarray [| 5.0; 6.0 |] ~output_dims:[ 2 ] () in
  let b = NTDSL.ndarray [| 7.0; 9.0 |] ~output_dims:[ 2 ] () in
  let rhs_ = 2 in
  let calls = ref 0 in
  let captured = ref None in
  let choose flag (extra : Tensor.t) p =
    Int.incr calls;
    if flag then captured := Some extra;
    p
  in
  let%cd op_asn ~t ~t1:_ ~projections =
    t
    =: (if Int.equal rhs_ 2 then a.value else b.value)
         ~projections:(choose rhs [%cd x ++ "rhs_*o => o"] projections)
  in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.unop ~op_label:"cd_proj_nested_rhs" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad b ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  let main_val = Context.get_value ctx res.Tensor.value [| 1 |] in
  let extra = Option.value_exn !captured in
  let ctx_extra = Train.forward_once (Context.cpu ()) extra in
  (main_val, Context.get_value ctx_extra extra.Tensor.value [| 1 |], !calls)

let () =
  let v_false, a_root_after_false, b_root_after_false = run_if_value_raw false in
  p "if .value (raw, false) reads b (7.0)" (Float.equal v_false 7.0);
  p "if .value (raw, false) leaves untaken branch a as fwd root" a_root_after_false;
  p "if .value (raw, false) consumes taken branch b fwd code" (not b_root_after_false);
  let v_true, a_root_after_true, b_root_after_true = run_if_value_raw true in
  p "if .value (raw, true) reads a (3.0)" (Float.equal v_true 3.0);
  p "if .value (raw, true) consumes taken branch a fwd code" (not a_root_after_true);
  p "if .value (raw, true) leaves untaken branch b as fwd root" b_root_after_true;
  p "if .value (~projections, false) reads b (7.0)" (Float.equal (run_if_value_proj false) 7.0);
  p "if .value (~projections, true) reads a (3.0)" (Float.equal (run_if_value_proj true) 3.0);
  p "match .value (Some x) reads a (5.0)" (Float.equal (run_match_value `A) 5.0);
  p "match .value (None) reads b (11.0)" (Float.equal (run_match_value `B) 11.0);
  let o_shadow, o_only = run_open_value () in
  p "let open .value reads shadowed module tensor (17.0)" (Float.equal o_shadow 17.0);
  p "let open .value reads module-only tensor (13.0)" (Float.equal o_only 13.0);
  let lm_val, lm_calls = run_letmodule_value () in
  p "let module .value reads module tensor (23.0)" (Float.equal lm_val 23.0);
  p "let module .value evaluates module body once" (Int.equal lm_calls 1);
  p "nested wrapper (true) reads opened tensor (29.0)" (Float.equal (run_nested_wrapper true) 29.0);
  p "nested wrapper (false) reads matched tensor (31.0)"
    (Float.equal (run_nested_wrapper false) 31.0);
  p "if .grad (raw, false) reads b.grad (43.0)" (Float.equal (run_if_grad_raw false) 43.0);
  p "if .grad (raw, true) reads a.grad (41.0)" (Float.equal (run_if_grad_raw true) 41.0);
  let lhs_a_f, lhs_b_f = run_lhs_if_value false in
  p "lhs if .value (false) updates b (53.0)" (Float.equal lhs_b_f 53.0);
  p "lhs if .value (false) leaves a untouched (101.0)" (Float.equal lhs_a_f 101.0);
  let lhs_a_t, lhs_b_t = run_lhs_if_value true in
  p "lhs if .value (true) updates a (53.0)" (Float.equal lhs_a_t 53.0);
  p "lhs if .value (true) leaves b untouched (103.0)" (Float.equal lhs_b_t 103.0);
  p "user binding nondiff__for_rhs1 is not captured (59.0)"
    (Float.equal (run_capture_old_name ()) 59.0);
  p "user binding __cd_rhs1 is not captured (61.0)" (Float.equal (run_capture_new_name ()) 61.0);
  p "if code vs %oc empty_comp (false) leaves t as fwd root" (run_if_code_oc false);
  p "if code vs %oc empty_comp (true) consumes t fwd code" (not (run_if_code_oc true));
  Tensor.unsafe_reinitialize ();
  let ma = mk_val 71.0 in
  let mb = mk_val 73.0 in
  p "wrapped non-ident .merge evaluates lookup once"
    (Int.equal (check_wrapped_non_ident_merge true ma mb) 1);
  p "projection callback does not capture user lhs in wrapper condition (83.0)"
    (Float.equal (run_proj_callback_lhs_no_capture ()) 83.0);
  let nv_f, nv_f_calls = run_non_ident_value_raw false in
  p "(if c then a else b).value (false) reads b (101.0)" (Float.equal nv_f 101.0);
  p "(if c then a else b).value evaluates condition once" (Int.equal nv_f_calls 1);
  let nv_t, _ = run_non_ident_value_raw true in
  p "(if c then a else b).value (true) reads a (97.0)" (Float.equal nv_t 97.0);
  let ng_a_f, ng_b_f = run_non_ident_lhs_grad_raw false in
  p "(if c then a else b).grad =: src (false) updates b.grad (107.0)" (Float.equal ng_b_f 107.0);
  p "(if c then a else b).grad =: src (false) leaves a.grad untouched (109.0)"
    (Float.equal ng_a_f 109.0);
  p "projection callback avoids einsum stride lhs (true -> 30.0)"
    (Float.equal (run_proj_callback_einsum_lhs true) 30.0);
  p "projection callback avoids einsum stride lhs (false -> 9.0)"
    (Float.equal (run_proj_callback_einsum_lhs false) 9.0);
  p "projection callback avoids outer bool lhs + einsum stride lhs_ (true -> 30.0)"
    (Float.equal (run_proj_callback_einsum_lhs_underscore true) 30.0);
  p "projection callback avoids outer bool lhs + einsum stride lhs_ (false -> 9.0)"
    (Float.equal (run_proj_callback_einsum_lhs_underscore false) 9.0);
  p "make_fresh_ident avoids string-literal token __cd_rhs1 (131.0)"
    (Float.equal (run_string_token_freshness true) 131.0);
  p "projection callback avoids nested %cd einsum stride lhs_ (true -> 30.0)"
    (Float.equal (run_proj_callback_nested_lhs true) 30.0);
  p "projection callback avoids nested %cd einsum stride lhs_ (false -> 9.0)"
    (Float.equal (run_proj_callback_nested_lhs false) 9.0);
  let nr_main, nr_extra, nr_calls = run_proj_callback_nested_rhs true in
  p "projection callback avoids nested %cd einsum stride rhs_ (main -> 6.0)"
    (Float.equal nr_main 6.0);
  p "projection callback avoids nested %cd einsum stride rhs_ (nested -> 30.0)"
    (Float.equal nr_extra 30.0);
  p "projection callback evaluates non-ident ~projections once (1)" (Int.equal nr_calls 1)

(* Wrapped array operands evaluate their conditions when the projection assignment is built. *)
let () =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 2.0 and b = mk_val 3.0 and c = mk_val 5.0 in
  let evaluated = ref [] in
  let pick operand =
    evaluated := operand :: !evaluated;
    true
  in
  let%cd binary ~t ~t1 ~t2 ~projections =
    v =: (if pick 1 then v1 else v2) + (if pick 2 then v2 else v1) ~projections
  in
  let%cd ternary ~t ~t1 ~t2 ~t3 ~projections =
    v
    =: fma
         (if pick 1 then v1 else v2)
         (if pick 2 then v2 else v3)
         (if pick 3 then v3 else v1)
         ~projections
  in
  let binary_grad ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Ir.Assignments.empty_comp in
  let ternary_grad ~t:_ ~g:_ ~t1:_ ~t2:_ ~t3:_ ~projections:_ = Ir.Assignments.empty_comp in
  ignore (Tensor.binop ~op_asn:binary ~grad_asn:binary_grad ~grad_spec:Tensor.Prohibit_grad a b ());
  p "binary projection operands evaluate once from right to left"
    (Poly.equal (List.rev !evaluated) [ 2; 1 ]);
  evaluated := [];
  ignore
    (Tensor.ternop ~op_asn:ternary ~grad_asn:ternary_grad ~grad_spec:Tensor.Prohibit_grad a b c ());
  p "ternary projection operands evaluate once from right to left"
    (Poly.equal (List.rev !evaluated) [ 3; 2; 1 ])
