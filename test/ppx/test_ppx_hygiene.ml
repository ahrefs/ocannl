(* Pins %cd and %op binder hygiene and single evaluation of non-identifier ~projections
   (gh-ocannl-2956). Both this file and its promoted _expected.ml are compiled and run on cc. *)
open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims

let mk_val v = NTDSL.ndarray [| v |] ~output_dims:[ 1 ] ()

let run_comp ctx comp =
  let ctx, routine = Train.to_routine ctx Ir.Indexing.Empty comp in
  Train.run ctx routine;
  ctx

(* 1. Non-identifier ~projections in %cd is evaluated once (Accum_op and Set_vec_unop), while an
   identifier stays unwrapped; skipped grad assignments do not evaluate ~projections; a user
   variable named __cd_projections is not captured. *)
let run_cd_projections_eval_once () =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 17.0 in
  let calls = ref 0 in
  let pick p =
    Int.incr calls;
    p
  in
  let%cd op_asn ~t ~t1 ~projections = v =: id t1.value ~projections:(pick projections) in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.unop ~op_label:"cd_proj_once" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad a ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  (Context.get_value ctx res.Tensor.value [| 0 |], !calls)

let run_cd_projections_ident_unwrapped () =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 19.0 in
  let%cd op_asn ~t ~t1 ~projections = v =: id t1.value ~projections in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.unop ~op_label:"cd_proj_ident" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad a ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 0 |]

let run_cd_projections_user_name () =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 23.0 in
  let __cd_projections = 42 in
  let seen = ref 0 in
  let calls = ref 0 in
  let pick tag p =
    Int.incr calls;
    seen := tag;
    p
  in
  let%cd op_asn ~t ~t1 ~projections =
    v =: id t1.value ~projections:(pick __cd_projections projections)
  in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.unop ~op_label:"cd_proj_user_name" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad a ()
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  (Context.get_value ctx res.Tensor.value [| 0 |], !seen, !calls)

let run_cd_projections_vec_unop_once () =
  Tensor.unsafe_reinitialize ();
  let bits = NTDSL.bits 1L in
  let calls = ref 0 in
  let pick p =
    Int.incr calls;
    p
  in
  let%cd op_asn ~t ~t1 ~projections =
    v =: uint4x32_to_prec_uniform v1 ~projections:(pick projections)
  in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let res =
    Tensor.unop ~op_label:"cd_proj_vec_once" ~transpose_op:Shape.Uint4x32_to_prec ~op_asn ~grad_asn
      ~grad_spec:Tensor.Prohibit_grad bits ()
  in
  ignore res;
  !calls

let run_cd_projections_skipped_when_none () =
  Tensor.unsafe_reinitialize ();
  let a = mk_val 11.0 in
  let grad_entered = ref false in
  let lhs_missing_calls = ref 0 in
  let rhs_missing_calls = ref 0 in
  let pick counter p =
    Int.incr counter;
    p
  in
  let%cd op_asn ~t ~t1 ~projections = v =: id t1.value ~projections in
  let grad_asn ~t:_ ~g ~t1 ~projections =
    grad_entered := true;
    [%cd
      g1 =+ g ~projections:(pick lhs_missing_calls projections);
      g =+ t1.grad ~projections:(pick rhs_missing_calls projections)]
  in
  let res =
    Tensor.unop ~op_label:"cd_proj_none" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Tensor.Require_grad a ()
  in
  ignore res;
  (!grad_entered, !lhs_missing_calls, !rhs_missing_calls)

(* 2. %cd make_vb binder freshness: user __cd_declared in zero_valid flag (assignment LHS,
   standalone declaration, and nested quotation), plus non-colliding baseline. *)
let run_cd_make_vb_zero_valid __cd_declared =
  Tensor.unsafe_reinitialize ();
  let%cd cd_zv = { r_zv; o = [ 1 ]; zero_valid = __cd_declared } =: r_zv + 1 in
  ignore cd_zv;
  Ir.Tnode.is_zero_valid r_zv.Tensor.value

let run_cd_make_vb_standalone __cd_declared =
  Tensor.unsafe_reinitialize ();
  let r_standalone = [%cd { r_standalone; o = [ 1 ]; zero_valid = __cd_declared }] in
  Ir.Tnode.is_zero_valid r_standalone.Tensor.value

let run_cd_make_vb_non_colliding () =
  Tensor.unsafe_reinitialize ();
  let%cd cd_zv_plain = { r_plain; o = [ 1 ]; zero_valid = true } =: r_plain + 1 in
  ignore cd_zv_plain;
  Ir.Tnode.is_zero_valid r_plain.Tensor.value

let run_cd_make_vb_nested_quotation () =
  Tensor.unsafe_reinitialize ();
  let x = mk_val 29.0 in
  let __cd_declared = 4 in
  let captured = ref None in
  let check t =
    if Option.is_some !captured then failwith "zero_valid evaluated twice";
    captured := Some t;
    true
  in
  let%cd cd_zv_nested =
    { r_nested; o = [ 1 ]; zero_valid = check [%cd x + !..__cd_declared] } =: r_nested + 1
  in
  ignore cd_zv_nested;
  let extra = Option.value_exn !captured in
  let ctx = Train.forward_once (Context.cpu ()) extra in
  (Ir.Tnode.is_zero_valid r_nested.Tensor.value, Context.get_value ctx extra.Tensor.value [| 0 |])

(* 3. %cd block comment ~~(expr exprs; block) binder freshness: user __comment_block in comment
   terms is not captured, while non-colliding ~~(expr exprs; block) keeps __comment_block. *)
let run_cd_comment_block_no_capture () =
  Tensor.unsafe_reinitialize ();
  let __comment_block = NTDSL.ndarray ~label:[ "user_cb" ] [| 31.0 |] ~output_dims:[ 1 ] () in
  let dst = NTDSL.term ~label:[ "dst_cb" ] ~output_dims:[ 1 ] () in
  let%cd c =
    ~~("step" __comment_block;
       dst =: __comment_block)
  in
  let has_label =
    match c.Ir.Assignments.asgns with
    | Ir.Assignments.Block_comment (_, Ir.Assignments.Block_comment (msg, _)) ->
        String.is_substring msg ~substring:"user_cb"
    | _ -> false
  in
  let ctx = run_comp (Context.cpu ()) c in
  (has_label, Context.get_value ctx dst.Tensor.value [| 0 |])

let run_cd_comment_block_non_colliding () =
  Tensor.unsafe_reinitialize ();
  let a = NTDSL.ndarray ~label:[ "plain_cb" ] [| 37.0 |] ~output_dims:[ 1 ] () in
  let dst = NTDSL.term ~label:[ "dst_plain_cb" ] ~output_dims:[ 1 ] () in
  let%cd c =
    ~~("step" a;
       dst =: a)
  in
  let ctx = run_comp (Context.cpu ()) c in
  Context.get_value ctx dst.Tensor.value [| 0 |]

(* 4. %op pipeline |> binder freshness: user __x (and __x_) in RHS function (silent value capture,
   nested %op quotation), plus non-colliding baseline. *)
let run_op_pipe_no_capture_value () =
  Tensor.unsafe_reinitialize ();
  let __x = TDSL.ndarray [| 10.0 |] ~output_dims:[ 1 ] () in
  let a = TDSL.ndarray [| 3.0 |] ~output_dims:[ 1 ] () in
  let%op res = a |> ( + ) __x in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 0 |]

let run_op_pipe_no_capture_multi () =
  Tensor.unsafe_reinitialize ();
  let __x = TDSL.ndarray [| 10.0 |] ~output_dims:[ 1 ] () in
  let __x_ = TDSL.ndarray [| 20.0 |] ~output_dims:[ 1 ] () in
  let a = TDSL.ndarray [| 3.0 |] ~output_dims:[ 1 ] () in
  let%op res = a |> fun y -> y + __x + __x_ in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 0 |]

let run_op_pipe_no_capture_nested () =
  Tensor.unsafe_reinitialize ();
  let __x = TDSL.ndarray [| 10.0 |] ~output_dims:[ 1 ] () in
  let a = TDSL.ndarray [| 3.0 |] ~output_dims:[ 1 ] () in
  let%op res = a |> fun y -> [%op y + __x] in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 0 |]

let run_op_pipe_avoids_string_token () =
  Tensor.unsafe_reinitialize ();
  let a = TDSL.ndarray [| 4.0 |] ~output_dims:[ 1 ] () in
  let tag = ref "" in
  let%op res =
    a
    |>
    [%oc fun __x ->
       tag := "__x_";
       __x]
  in
  let ctx = Train.forward_once (Context.cpu ()) res in
  (Context.get_value ctx res.Tensor.value [| 0 |], !tag)

let run_op_pipe_non_colliding () =
  Tensor.unsafe_reinitialize ();
  let a = TDSL.ndarray [| -5.0; 9.0 |] ~output_dims:[ 2 ] () in
  let%op res = a |> relu in
  let ctx = Train.forward_once (Context.cpu ()) res in
  Context.get_value ctx res.Tensor.value [| 1 |]

(* 5. %op wrap_schemed binder freshness: tensor parameters named __ocannl_body / __ocannl_scheme,
   both deferred (no ()) and closure (with ()). *)
let%op schemed_param_body __ocannl_body = __ocannl_body + 1.0
let%op schemed_param_scheme __ocannl_scheme = __ocannl_scheme + 2.0
let%op schemed_param_both __ocannl_body __ocannl_scheme = __ocannl_body + __ocannl_scheme
let%op schemed_unit_both () __ocannl_body __ocannl_scheme = __ocannl_body + __ocannl_scheme + 3.0

let run_op_schemed_params () =
  Tensor.unsafe_reinitialize ();
  let x = TDSL.ndarray [| 5.0 |] ~output_dims:[ 1 ] () in
  let y = TDSL.ndarray [| 11.0 |] ~output_dims:[ 1 ] () in
  let r1 = schemed_param_body x in
  let r2 = schemed_param_scheme x in
  let r3 = schemed_param_both x y in
  let r4 = (schemed_unit_both ()) x y in
  let ctx = Context.cpu () in
  let ctx = Train.forward_once ctx r1 in
  let ctx = Train.forward_once ctx r2 in
  let ctx = Train.forward_once ctx r3 in
  let ctx = Train.forward_once ctx r4 in
  ( Context.get_value ctx r1.Tensor.value [| 0 |],
    Context.get_value ctx r2.Tensor.value [| 0 |],
    Context.get_value ctx r3.Tensor.value [| 0 |],
    Context.get_value ctx r4.Tensor.value [| 0 |] )

(* 6. %op in_source_order component temporaries avoid result-label parameters (both ~label and
   tensor label sources) in block tensors, concat, and concat with captures. *)
let%op block_label_param ~label:__op_component1 x = [ relu x; x ]
let%op concat_param_label __op_component1 x = (relu x, x) ++^ "i; j => i^j"

let%op concat_capture_param_label __op_component1 x =
  ignore i;
  (relu x, x) ++^ "i; j => i^j" [ "i" ]

let run_op_component_result_label () =
  Tensor.unsafe_reinitialize ();
  let p_lbl = TDSL.ndarray ~label:[ "param_c1" ] [| 1.0; 2.0 |] ~output_dims:[ 2 ] () in
  let x = TDSL.ndarray ~label:[ "arg_x" ] [| 3.0; 4.0 |] ~output_dims:[ 2 ] () in
  let r_block = block_label_param ~label:[ "param_lbl" ] x in
  let r_concat = concat_param_label p_lbl x in
  let r_capture = concat_capture_param_label p_lbl x in
  let lbl_list (t : Tensor.t) =
    match Ir.Tnode.Label.sexp_of_t t.value.label with
    | Sexp.List xs ->
        List.map xs ~f:(function Sexp.Atom s -> s | _ -> failwith "unexpected label sexp")
    | _ -> failwith "unexpected label sexp"
  in
  let has s t = List.mem (lbl_list t) s ~equal:String.equal in
  ( has "param_lbl" r_block,
    has "param_c1" r_concat && not (has "relu" r_concat),
    has "param_c1" r_capture && not (has "relu" r_capture) )

let () =
  let v_once, n_once = run_cd_projections_eval_once () in
  p "%cd non-ident ~projections evaluates once (calls = 1)" (Int.equal n_once 1);
  p "%cd non-ident ~projections computes expected value (17.0)" (Float.equal v_once 17.0);
  p "%cd ident ~projections computes expected value (19.0)"
    (Float.equal (run_cd_projections_ident_unwrapped ()) 19.0);
  let v_un, seen_un, calls_un = run_cd_projections_user_name () in
  (* Freshness of [__cd_projections_] is pinned by [test_ppx_hygiene_expected.ml]; the runtime
     claims verify single evaluation, argument forwarding, and computed value. *)
  p "%cd non-ident ~projections with user __cd_projections forwards tag (42)" (Int.equal seen_un 42);
  p "%cd non-ident ~projections with user __cd_projections evaluates once (calls = 1)"
    (Int.equal calls_un 1);
  p "%cd non-ident ~projections with user __cd_projections computes value (23.0)"
    (Float.equal v_un 23.0);
  p "%cd Set_vec_unop non-ident ~projections evaluates once (calls = 1)"
    (Int.equal (run_cd_projections_vec_unop_once ()) 1);
  let grad_entered, lhs_none_calls, rhs_none_calls = run_cd_projections_skipped_when_none () in
  p "%cd skipped None-operand test actually enters grad_asn" grad_entered;
  p "%cd skipped None-LHS assignment does not evaluate ~projections (calls = 0)"
    (Int.equal lhs_none_calls 0);
  p "%cd present-LHS / None-RHS assignment does not evaluate ~projections (calls = 0)"
    (Int.equal rhs_none_calls 0);
  p "%cd make_vb zero_valid reads user __cd_declared = true" (run_cd_make_vb_zero_valid true);
  p "%cd make_vb zero_valid reads user __cd_declared = false"
    (not (run_cd_make_vb_zero_valid false));
  p "%cd standalone record zero_valid reads user __cd_declared = true"
    (run_cd_make_vb_standalone true);
  p "%cd standalone record zero_valid reads user __cd_declared = false"
    (not (run_cd_make_vb_standalone false));
  p "%cd non-colliding zero_valid = true marks node" (run_cd_make_vb_non_colliding ());
  let nested_zv, nested_val = run_cd_make_vb_nested_quotation () in
  p "%cd make_vb zero_valid avoids nested quotation __cd_declared (marked)" nested_zv;
  p "%cd make_vb zero_valid avoids nested quotation __cd_declared (33.0)"
    (Float.equal nested_val 33.0);
  let cb_has_label, cb_val = run_cd_comment_block_no_capture () in
  p "%cd ~~(...) comment avoids user __comment_block (label preserved)" cb_has_label;
  p "%cd ~~(...) comment avoids user __comment_block (31.0)" (Float.equal cb_val 31.0);
  p "%cd non-colliding ~~(...) comment executes (37.0)"
    (Float.equal (run_cd_comment_block_non_colliding ()) 37.0);
  p "%op pipeline |> does not capture user __x (10.0 + 3.0 = 13.0)"
    (Float.equal (run_op_pipe_no_capture_value ()) 13.0);
  p "%op pipeline |> avoids both __x and __x_ (3.0 + 10.0 + 20.0 = 33.0)"
    (Float.equal (run_op_pipe_no_capture_multi ()) 33.0);
  p "%op pipeline |> does not capture user __x in nested %op (13.0)"
    (Float.equal (run_op_pipe_no_capture_nested ()) 13.0);
  let tok_v, tok_tag = run_op_pipe_avoids_string_token () in
  (* Freshness of [__x__] over the string token ["__x_"] is pinned by
     [test_ppx_hygiene_expected.ml]; the runtime claims verify the piped value and tag write. *)
  p "%op pipeline |> with string token __x_ computes piped value (4.0)" (Float.equal tok_v 4.0);
  p "%op pipeline |> with string token __x_ writes tag" (String.equal tok_tag "__x_");
  p "%op non-colliding pipeline |> computes relu (9.0)"
    (Float.equal (run_op_pipe_non_colliding ()) 9.0);
  let sb_v, ss_v, sboth_v, sunit_v = run_op_schemed_params () in
  p "%op schemed param __ocannl_body is not shadowed (6.0)" (Float.equal sb_v 6.0);
  p "%op schemed param __ocannl_scheme is not shadowed (7.0)" (Float.equal ss_v 7.0);
  p "%op schemed params __ocannl_body + __ocannl_scheme (16.0)" (Float.equal sboth_v 16.0);
  p "%op unit-staged schemed params __ocannl_body + __ocannl_scheme (19.0)"
    (Float.equal sunit_v 19.0);
  let block_ok, concat_ok, capture_ok = run_op_component_result_label () in
  p "%op block tensor component temporary avoids ~label:__op_component1" block_ok;
  p "%op concat component temporary avoids tensor param __op_component1 in result label" concat_ok;
  p
    "%op concat-with-captures component temporary avoids tensor param __op_component1 in result \
     label"
    capture_ok

(* Arithmetic in an embedded integer must not add [n] to the scheme or result label. *)
let%op add_size ~n x = x + !..Int.(n + 1)

let () =
  Tensor.unsafe_reinitialize ();
  let out = add_size ~n:3 (mk_val 7.0) in
  let ctx = Train.forward_once (Context.cpu ()) out in
  p "%op embeds Int.(n + 1) with a labelled integer (7 + 4 = 11)"
    (Float.equal (Context.get_value ctx out.Tensor.value [| 0 |]) 11.0)

let float_of_int = Stdlib.float_of_int

(* Exercise each scalar position independently of the [Int]/[Float] open exemption. *)
let%op _embedded ~i ~s ~bits ~e x =
  (x **. Stdlib.(e *. e)) + !..Stdlib.(i + i) + !.Stdlib.(s *. s) + !%Int64.(bits + bits)

(* No embedding around the conversions and opens. Each false positive would read a tensor label. *)
let keep _ () x = x

let%op _scalars ~a ~b ~c ~i ~s x =
  keep
    ( Float.of_int Stdlib.(a + a),
      float_of_int Stdlib.(b + b),
      Int.to_float Stdlib.(c + c),
      Int.(i + i),
      Float.(s + s) )
    () x
  + x

module Extra = struct
  let add = TDSL.O.add
end

(* [x] occurs inside the embedding too. Both it and [label] still belong to the scheme. *)
let%op _operands ~x ~label = !..(List.length x.Tensor.children) + (Extra.(add x label) **. 2)

(* Base.Int and Base.Float leave the DSL's [mul] and [div] in scope. *)
let%op _mixed ~label ~y x = where Int.(relu (mul label !..(1 + 1))) Float.(div y !.(1.0 + 1.0)) x

(* gh-ocannl-3172: the operand of [!%] is an [int64] computed in OCaml, whichever numeric modules
   compute it. No parameter but [x] is a tensor. *)
let%op bits_int64 ~n x = x + !%Int64.((n * n) - 1L)
let%op bits_literal x = x + !%5L
let%op bits_stdlib ~n x = x + !%Stdlib.(Int64.add n 2L)
let%op bits_int32 ~n x = x + !%(Int64.of_int32 Int32.(n + n))
let%op bits_nativeint ~n x = x + !%(Int64.of_nativeint Nativeint.(n - 3n))
let%op bits_int ~n x = x + !%(Int64.of_int Int.(n * 3))
let%op bits_float ~s x = x + !%(Int64.of_float Float.(s / 0.5))
let%op bits_escaped ~n x = x + !%(Int64.succ [%oc Int64.(n + n)])

(* The bits are an operand of the initializer's result here, which stays valid. *)
let%op bits_initializer_operand ~n () x = x + { w = 1.0 + !%Int64.(n + n) }
let%op number_int ~n x = x + !..Int.((n * n) - 1)
let%op number_float ~s x = x + !.Float.((s * s) - 0.5)

(* gh-ocannl-3197: the operand is the same OCaml number in a pipeline and under the qualified
   operator. No parameter but [x] is a tensor here either. *)
let%op piped_int ~n x = x + (Int.(n + n) |> ( !.. ))
let%op piped_float ~s x = x + (Float.(s * s) |> ( !. ))
let%op piped_bits ~n x = x + (Int64.(n + n) |> ( !% ))
let%op qualified_int ~n x = x + TDSL.O.( !.. ) Int.(n + n)
let%op qualified_float ~s x = x + TDSL.O.( !. ) Float.(s * s)
let%op qualified_bits ~n x = x + NTDSL.O.( !% ) Int64.(n + n)
let%op qualified_labelled ~n x = x + TDSL.O.( !.. ) ~label:[ "size" ] Int.(n + n)
let%op qualified_label_escaped ~n x = x + TDSL.O.( !.. ) ~label:[%oc [ "size" ]] Int.(n + n)
let%op bits_labelled ~n x = x + ( !% ) ~label:[ "bits" ] Int64.(n + n)

let%op bits_node_labelled ~n _x =
  ( !% ) ~node_label:[%oc Ir.Tnode.Label.of_list [ "bits" ]] Int64.(n + n)

let%op piped_qualified ~n x = x + (Int64.(n + n) |> TDSL.O.( !% ))
let%op number_escaped ~s x = x + !.(Float.neg [%oc Float.(s * s)])
let%op piped_escaped ~n x = x + ([%oc Int.(n + n)] |> ( !.. ))
let%op initializer_float_escaped ~s () x = x + { w = !.[%oc s] }
let%op initializer_int_escaped ~n () x = x + { w = !..(Int.succ [%oc n]) }

(* An operator that the definition binds embeds no number, whatever its name: its operand is a
   tensor expression, and [a] in it a tensor, also for the scheme and the result's label. *)
let%op own_bits ~a x =
  let ( !% ) ?label:_ t = neg t in
  x + !%(a *. 2.0)

let%op own_bits_parameter ~embed:( !% ) ~a x = x + !%(a *. 2.0)
let%op own_piped ~embed:( !.. ) ~a x = x + (a *. 2.0 |> ( !.. ))

(* As in prefix form, [!.] and [!..] of the definition's own need take no [?label]. *)
let%op own_piped_unlabelled x =
  let ( !. ) t = NTDSL.O.neg t in
  let ( !.. ) t = NTDSL.O.(t + t) in
  x + (2.0 |> ( !. )) + (3 |> ( !.. ))

(* A pipeline of the definition's own decides itself what the operator is applied to. *)
let%op own_pipeline ~pipe:( |> ) ~n x = x + (n |> ( !.. ))

let () =
  let value f =
    Tensor.unsafe_reinitialize ();
    let out = f (mk_val 100.0) in
    let ctx = Train.forward_once (Context.cpu ()) out in
    Context.get_value ctx out.Tensor.value [| 0 |]
  in
  p_all "%op embeds the value that each numeric module's arithmetic computes"
    [
      (bits_int64 ~n:4L, 115.0);
      (bits_literal, 105.0);
      (bits_stdlib ~n:7L, 109.0);
      (bits_int32 ~n:4l, 108.0);
      (bits_nativeint ~n:14n, 111.0);
      (bits_int ~n:4, 112.0);
      (bits_float ~s:3.5, 107.0);
      (bits_escaped ~n:8L, 117.0);
      ((fun x -> bits_initializer_operand ~n:6L () x), 113.0);
      (number_int ~n:5, 124.0);
      (number_float ~s:1.5, 101.75);
      (piped_int ~n:4, 108.0);
      (piped_float ~s:1.5, 102.25);
      (piped_bits ~n:5L, 110.0);
      (qualified_int ~n:6, 112.0);
      (qualified_float ~s:2.5, 106.25);
      (qualified_bits ~n:7L, 114.0);
      (qualified_labelled ~n:8, 116.0);
      (qualified_label_escaped ~n:12, 124.0);
      (bits_labelled ~n:13L, 126.0);
      (bits_node_labelled ~n:14L, 28.0);
      (piped_qualified ~n:9L, 118.0);
      (number_escaped ~s:3.0, 91.0);
      (piped_escaped ~n:11, 122.0);
      ((fun x -> initializer_float_escaped ~s:1.25 () x), 101.25);
      ((fun x -> initializer_int_escaped ~n:2 () x), 103.0);
    ]
    ~f:(fun (f, expected) -> Float.equal (value f) expected);
  let negate ?label:_ t = NTDSL.O.(~-t) in
  p_all "%op calls the definition's own operator, not the embedding or pipeline of that name"
    [
      ((fun x -> own_bits ~a:(mk_val 3.0) x), 94.0);
      ((fun x -> own_bits_parameter ~embed:negate ~a:(mk_val 4.0) x), 92.0);
      ((fun x -> own_piped ~embed:negate ~a:(mk_val 5.0) x), 90.0);
      (own_piped_unlabelled, 104.0);
      ((fun x -> own_pipeline ~pipe:(fun n embed -> embed (n + 1)) ~n:6 x), 107.0);
    ]
    ~f:(fun (f, expected) -> Float.equal (value f) expected)
