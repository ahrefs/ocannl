open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims
let mk_val v = NTDSL.ndarray [|v|] ~output_dims:[1] ()
let mk_diff_val v = Tensor.term_init [|v|] ~grad_spec:Tensor.Require_grad ()
let run_comp ?requests ctx comp =
  let (ctx, routine) = Train.to_routine ?requests ctx Ir.Indexing.Empty comp in
  Train.run ctx routine; ctx
let run_if_value_raw cond =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 3.0 in
   let b = mk_val 7.0 in
   let r1 = (NTDSL.term ~label:["r1"] ?fetch_op:None) () in
   let cd_if_value_raw =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs1 = if cond then a else b
         and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r1.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root __cd_rhs1
              then Tensor.embed_forward_code __cd_rhs1
              else Ir.Assignments.empty_comp in
            let __cd_fwd3 =
              if Tensor.is_fwd_root __cd_rhs2
              then Tensor.embed_forward_code __cd_rhs2
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            __cd_fwd3;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:r1 ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin,
                                   (__cd_rhs1.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs1);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_if_value_raw", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = run_comp (Context.cpu ()) cd_if_value_raw in
   ((Context.get_value ctx r1.Tensor.value [|0|]), (Tensor.is_fwd_root a),
     (Tensor.is_fwd_root b)))
let run_if_value_proj cond =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 3.0 in
   let b = mk_val 7.0 in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1 ~t2 ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 let __cd_rhs1 = if cond then t1 else t2 in
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root __cd_rhs1
                      then Tensor.embed_forward_code __cd_rhs1
                      else Ir.Assignments.empty_comp in
                    let __cd_fwd2 =
                      if Tensor.is_fwd_root t2
                      then Tensor.embed_forward_code t2
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    __cd_fwd2;
                    Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          (let __cd_operand2 =
                             Some (Ir.Assignments.Node (t2.Tensor.value)) in
                           let __cd_operand1 =
                             Some
                               (Ir.Assignments.Node (__cd_rhs1.Tensor.value)) in
                           match (__cd_operand1, __cd_operand2) with
                           | (Some rhs1, Some rhs2) ->
                               Some
                                 (Ir.Assignments.Accum_op
                                    {
                                      initialize_neutral = false;
                                      accum = Ir.Ops.Arg2;
                                      lhs;
                                      rhs =
                                        (Binop
                                           { op = Ir.Ops.Arg1; rhs1; rhs2 });
                                      projections =
                                        (projections.Tensor.projections);
                                      projections_debug =
                                        (projections.Tensor.projections_debug)
                                    })
                           | _ -> None)))])) (Some (t.Tensor.value)))
           ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.binop ~op_label:"cd_if_value_proj"
       ~compose_op:Shape.Pointwise_bin ~op_asn ~grad_asn
       ~grad_spec:Tensor.Prohibit_grad a b () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|0|])
let run_match_value choice =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 5.0 in
   let b = mk_val 11.0 in
   let opt = match choice with | `A -> Some a | `B -> None in
   let r_m = (NTDSL.term ~label:["r_m"] ?fetch_op:None) () in
   let cd_match_value =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs1 = match opt with | Some x -> x | None -> b
         and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r_m.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root __cd_rhs1
              then Tensor.embed_forward_code __cd_rhs1
              else Ir.Assignments.empty_comp in
            let __cd_fwd3 =
              if Tensor.is_fwd_root __cd_rhs2
              then Tensor.embed_forward_code __cd_rhs2
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            __cd_fwd3;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:r_m ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin,
                                   (__cd_rhs1.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs1);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_match_value", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = run_comp (Context.cpu ()) cd_match_value in
   Context.get_value ctx r_m.Tensor.value [|0|])
module Only_in_module = struct let mk_only () = mk_val 13.0 end
let run_open_value () =
  Tensor.unsafe_reinitialize ();
  (let local_t = mk_val 99.0 in
   let module Local_tensors =
     struct
       let local_t = mk_val 17.0
       let only_here = Only_in_module.mk_only ()
     end in
     let r_o1 = (NTDSL.term ~label:["r_o1"] ?fetch_op:None) () in
     let cd_open_shadow =
       let open! NTDSL.O in
         let uncommented_comp =
           let __cd_rhs1 = let open Local_tensors in local_t
           and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
           Ir.Assignments.sequence
             (let __cd_fwd1 = Ir.Assignments.embed_node r_o1.Tensor.value in
              let __cd_fwd2 =
                if Tensor.is_fwd_root __cd_rhs1
                then Tensor.embed_forward_code __cd_rhs1
                else Ir.Assignments.empty_comp in
              let __cd_fwd3 =
                if Tensor.is_fwd_root __cd_rhs2
                then Tensor.embed_forward_code __cd_rhs2
                else Ir.Assignments.empty_comp in
              [__cd_fwd1;
              __cd_fwd2;
              __cd_fwd3;
              Ir.Assignments.to_comp
                (Tensor.raw_accum ~initialize_neutral:false
                   ~accum:Ir.Ops.Arg2 ~t:r_o1 ~lhs_is_grad:false
                   ~shape_logic:(Shape.Broadcast
                                   (Shape.Pointwise_bin,
                                     (__cd_rhs1.Tensor.shape),
                                     (__cd_rhs2.Tensor.shape)))
                   ~rhs:(Ir.Assignments.Binop
                           {
                             op = Ir.Ops.Add;
                             rhs1 =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false __cd_rhs1);
                             rhs2 =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false __cd_rhs2)
                           }))]) in
         {
           uncommented_comp with
           Ir.Assignments.asgns =
             (Ir.Assignments.Block_comment
                ("cd_open_shadow", (uncommented_comp.Ir.Assignments.asgns)))
         } in
     let r_o2 = (NTDSL.term ~label:["r_o2"] ?fetch_op:None) () in
     let cd_open_only =
       let open! NTDSL.O in
         let uncommented_comp =
           let __cd_rhs1 = let open Local_tensors in only_here
           and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
           Ir.Assignments.sequence
             (let __cd_fwd1 = Ir.Assignments.embed_node r_o2.Tensor.value in
              let __cd_fwd2 =
                if Tensor.is_fwd_root __cd_rhs1
                then Tensor.embed_forward_code __cd_rhs1
                else Ir.Assignments.empty_comp in
              let __cd_fwd3 =
                if Tensor.is_fwd_root __cd_rhs2
                then Tensor.embed_forward_code __cd_rhs2
                else Ir.Assignments.empty_comp in
              [__cd_fwd1;
              __cd_fwd2;
              __cd_fwd3;
              Ir.Assignments.to_comp
                (Tensor.raw_accum ~initialize_neutral:false
                   ~accum:Ir.Ops.Arg2 ~t:r_o2 ~lhs_is_grad:false
                   ~shape_logic:(Shape.Broadcast
                                   (Shape.Pointwise_bin,
                                     (__cd_rhs1.Tensor.shape),
                                     (__cd_rhs2.Tensor.shape)))
                   ~rhs:(Ir.Assignments.Binop
                           {
                             op = Ir.Ops.Add;
                             rhs1 =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false __cd_rhs1);
                             rhs2 =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false __cd_rhs2)
                           }))]) in
         {
           uncommented_comp with
           Ir.Assignments.asgns =
             (Ir.Assignments.Block_comment
                ("cd_open_only", (uncommented_comp.Ir.Assignments.asgns)))
         } in
     let ctx = run_comp (Context.cpu ()) cd_open_shadow in
     let ctx2 = run_comp (Context.cpu ()) cd_open_only in
     let _ = local_t in
     ((Context.get_value ctx r_o1.Tensor.value [|0|]),
       (Context.get_value ctx2 r_o2.Tensor.value [|0|])))
let run_letmodule_value () =
  Tensor.unsafe_reinitialize ();
  (let calls = ref 0 in
   let r_lm = (NTDSL.term ~label:["r_lm"] ?fetch_op:None) () in
   let cd_letmodule_value =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs1 =
           let module M =
             struct let () = Int.incr calls
                    let t = mk_val 23.0 end in M.t
         and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r_lm.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root __cd_rhs1
              then Tensor.embed_forward_code __cd_rhs1
              else Ir.Assignments.empty_comp in
            let __cd_fwd3 =
              if Tensor.is_fwd_root __cd_rhs2
              then Tensor.embed_forward_code __cd_rhs2
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            __cd_fwd3;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:r_lm ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin,
                                   (__cd_rhs1.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs1);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_letmodule_value", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = run_comp (Context.cpu ()) cd_letmodule_value in
   ((Context.get_value ctx r_lm.Tensor.value [|0|]), (!calls)))
let run_nested_wrapper cond =
  Tensor.unsafe_reinitialize ();
  (let module M = struct let t = mk_val 29.0 end in
     let fallback = mk_val 31.0 in
     let r_n = (NTDSL.term ~label:["r_n"] ?fetch_op:None) () in
     let cd_nested_wrapper =
       let open! NTDSL.O in
         let uncommented_comp =
           let __cd_rhs1 =
             if cond
             then let open M in t
             else (match Some fallback with | Some x -> x | None -> fallback)
           and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
           Ir.Assignments.sequence
             (let __cd_fwd1 = Ir.Assignments.embed_node r_n.Tensor.value in
              let __cd_fwd2 =
                if Tensor.is_fwd_root __cd_rhs1
                then Tensor.embed_forward_code __cd_rhs1
                else Ir.Assignments.empty_comp in
              let __cd_fwd3 =
                if Tensor.is_fwd_root __cd_rhs2
                then Tensor.embed_forward_code __cd_rhs2
                else Ir.Assignments.empty_comp in
              [__cd_fwd1;
              __cd_fwd2;
              __cd_fwd3;
              Ir.Assignments.to_comp
                (Tensor.raw_accum ~initialize_neutral:false
                   ~accum:Ir.Ops.Arg2 ~t:r_n ~lhs_is_grad:false
                   ~shape_logic:(Shape.Broadcast
                                   (Shape.Pointwise_bin,
                                     (__cd_rhs1.Tensor.shape),
                                     (__cd_rhs2.Tensor.shape)))
                   ~rhs:(Ir.Assignments.Binop
                           {
                             op = Ir.Ops.Add;
                             rhs1 =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false __cd_rhs1);
                             rhs2 =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false __cd_rhs2)
                           }))]) in
         {
           uncommented_comp with
           Ir.Assignments.asgns =
             (Ir.Assignments.Block_comment
                ("cd_nested_wrapper",
                  (uncommented_comp.Ir.Assignments.asgns)))
         } in
     let ctx = run_comp (Context.cpu ()) cd_nested_wrapper in
     Context.get_value ctx r_n.Tensor.value [|0|])
let run_if_grad_raw cond =
  Tensor.unsafe_reinitialize ();
  (let a = mk_diff_val 1.0 in
   let b = mk_diff_val 2.0 in
   let r_g = (NTDSL.term ~label:["r_g"] ?fetch_op:None) () in
   let cd_if_grad_raw =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs1 = if cond then a else b
         and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r_g.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root __cd_rhs2
              then Tensor.embed_forward_code __cd_rhs2
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:r_g ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin,
                                   (__cd_rhs1.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:true ~is_merge:false
                                __cd_rhs1);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_if_grad_raw", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let a_grad = (Option.value_exn a.Tensor.diff).Tensor.grad in
   let b_grad = (Option.value_exn b.Tensor.diff).Tensor.grad in
   let ctx = Context.cpu () in
   let ctx = Context.set_values ctx a_grad [|41.0|] in
   let ctx = Context.set_values ctx b_grad [|43.0|] in
   let ctx = run_comp ctx cd_if_grad_raw in
   Context.get_value ctx r_g.Tensor.value [|0|])
let run_lhs_if_value cond =
  Tensor.unsafe_reinitialize ();
  (let a = NTDSL.term ~label:["lhs_a"] ~output_dims:[1] () in
   let b = NTDSL.term ~label:["lhs_b"] ~output_dims:[1] () in
   let src = mk_val 53.0 in
   let cd_lhs_if_value =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_lhs = if cond then a else b in
         Ir.Assignments.sequence
           (let __cd_fwd1 =
              if Tensor.is_fwd_root __cd_lhs
              then Tensor.embed_forward_code __cd_lhs
              else Ir.Assignments.empty_comp in
            let __cd_fwd2 =
              if Tensor.is_fwd_root src
              then Tensor.embed_forward_code src
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:__cd_lhs ~lhs_is_grad:false
                 ~shape_logic:(Shape.Transpose
                                 (Shape.Pointwise_un, (src.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Unop
                         {
                           op = Ir.Ops.Identity;
                           rhs =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                src)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_lhs_if_value", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = Context.cpu () in
   let ctx = Context.set_values ctx a.Tensor.value [|101.0|] in
   let ctx = Context.set_values ctx b.Tensor.value [|103.0|] in
   let ctx =
     run_comp
       ~requests:[((a.Tensor.value), Materialize);
                 ((b.Tensor.value), Materialize)] ctx cd_lhs_if_value in
   ((Context.get_value ctx a.Tensor.value [|0|]),
     (Context.get_value ctx b.Tensor.value [|0|])))
let run_capture_old_name () =
  Tensor.unsafe_reinitialize ();
  (let nondiff__for_rhs1 = NTDSL.term ~label:["user_old"] ~output_dims:[1] () in
   let make () = mk_val 59.0 in
   let cd_capture_old =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs1 = make () in
         Ir.Assignments.sequence
           (let __cd_fwd1 =
              if Tensor.is_fwd_root nondiff__for_rhs1
              then Tensor.embed_forward_code nondiff__for_rhs1
              else Ir.Assignments.empty_comp in
            let __cd_fwd2 =
              if Tensor.is_fwd_root __cd_rhs1
              then Tensor.embed_forward_code __cd_rhs1
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:nondiff__for_rhs1 ~lhs_is_grad:false
                 ~shape_logic:(Shape.Transpose
                                 (Shape.Pointwise_un,
                                   (__cd_rhs1.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Unop
                         {
                           op = Ir.Ops.Identity;
                           rhs =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs1)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_capture_old", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = Context.cpu () in
   let ctx = Context.set_values ctx nondiff__for_rhs1.Tensor.value [|5.0|] in
   let ctx =
     run_comp ~requests:[((nondiff__for_rhs1.Tensor.value), Materialize)] ctx
       cd_capture_old in
   Context.get_value ctx nondiff__for_rhs1.Tensor.value [|0|])
let run_capture_new_name () =
  Tensor.unsafe_reinitialize ();
  (let __cd_rhs1 = NTDSL.term ~label:["user_new"] ~output_dims:[1] () in
   let make () = mk_val 61.0 in
   let cd_capture_new =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs1_ = make () in
         Ir.Assignments.sequence
           (let __cd_fwd1 =
              if Tensor.is_fwd_root __cd_rhs1
              then Tensor.embed_forward_code __cd_rhs1
              else Ir.Assignments.empty_comp in
            let __cd_fwd2 =
              if Tensor.is_fwd_root __cd_rhs1_
              then Tensor.embed_forward_code __cd_rhs1_
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:__cd_rhs1 ~lhs_is_grad:false
                 ~shape_logic:(Shape.Transpose
                                 (Shape.Pointwise_un,
                                   (__cd_rhs1_.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Unop
                         {
                           op = Ir.Ops.Identity;
                           rhs =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs1_)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_capture_new", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = Context.cpu () in
   let ctx = Context.set_values ctx __cd_rhs1.Tensor.value [|5.0|] in
   let ctx =
     run_comp ~requests:[((__cd_rhs1.Tensor.value), Materialize)] ctx
       cd_capture_new in
   Context.get_value ctx __cd_rhs1.Tensor.value [|0|])
let run_if_code_oc cond =
  Tensor.unsafe_reinitialize ();
  (let t = mk_val 67.0 in
   let cd_if_code_oc =
     let open! NTDSL.O in
       let uncommented_comp =
         if cond
         then Tensor.consume_forward_code t
         else Ir.Assignments.empty_comp in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_if_code_oc", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let _ = cd_if_code_oc in Tensor.is_fwd_root t)
let check_wrapped_non_ident_merge cond a b =
  let calls = ref 0 in
  let lookup () = Int.incr calls; a in
  let r_mg = (NTDSL.term ~label:["r_mg"] ?fetch_op:None) () in
  let cd_wrapped_merge =
    let open! NTDSL.O in
      let uncommented_comp =
        let __cd_rhs1 = if cond then lookup () else b in
        Ir.Assignments.sequence
          (let __cd_fwd1 = Ir.Assignments.embed_node r_mg.Tensor.value in
           [__cd_fwd1;
           Ir.Assignments.to_comp
             (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                ~t:r_mg ~lhs_is_grad:false
                ~shape_logic:(Shape.Transpose
                                (Shape.Pointwise_un,
                                  (__cd_rhs1.Tensor.shape)))
                ~rhs:(Ir.Assignments.Unop
                        {
                          op = Ir.Ops.Identity;
                          rhs =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:true
                               __cd_rhs1)
                        }))]) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("cd_wrapped_merge", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  ignore (r_mg, cd_wrapped_merge); !calls
let run_proj_callback_lhs_no_capture () =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 83.0 in
   let b = mk_val 89.0 in
   let lhs = a.Tensor.value in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1:_ ~t2:_ ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs_ ->
                 let __cd_rhs1 =
                   if Base.phys_equal lhs a.Tensor.value then a else b in
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root t
                      then Tensor.embed_forward_code t
                      else Ir.Assignments.empty_comp in
                    let __cd_fwd2 =
                      if Tensor.is_fwd_root __cd_rhs1
                      then Tensor.embed_forward_code __cd_rhs1
                      else Ir.Assignments.empty_comp in
                    let __cd_fwd3 =
                      if Tensor.is_fwd_root b
                      then Tensor.embed_forward_code b
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    __cd_fwd2;
                    __cd_fwd3;
                    Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          (let __cd_operand2 =
                             Some (Ir.Assignments.Node (b.Tensor.value)) in
                           let __cd_operand1 =
                             Some
                               (Ir.Assignments.Node (__cd_rhs1.Tensor.value)) in
                           match (__cd_operand1, __cd_operand2) with
                           | (Some rhs1, Some rhs2) ->
                               Some
                                 (Ir.Assignments.Accum_op
                                    {
                                      initialize_neutral = false;
                                      accum = Ir.Ops.Arg2;
                                      lhs = lhs_;
                                      rhs =
                                        (Binop
                                           { op = Ir.Ops.Arg1; rhs1; rhs2 });
                                      projections =
                                        (projections.Tensor.projections);
                                      projections_debug =
                                        (projections.Tensor.projections_debug)
                                    })
                           | _ -> None)))])) (Some (t.Tensor.value)))
           ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.binop ~op_label:"cd_proj_lhs_nocapture"
       ~compose_op:Shape.Pointwise_bin ~op_asn ~grad_asn
       ~grad_spec:Tensor.Prohibit_grad a b () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|0|])
let run_non_ident_value_raw cond =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 97.0 in
   let b = mk_val 101.0 in
   let cond_calls = ref 0 in
   let check () = Int.incr cond_calls; cond in
   let r_nv = (NTDSL.term ~label:["r_nv"] ?fetch_op:None) () in
   let cd_non_ident_val =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs1 = if check () then a else b
         and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r_nv.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root __cd_rhs1
              then Tensor.embed_forward_code __cd_rhs1
              else Ir.Assignments.empty_comp in
            let __cd_fwd3 =
              if Tensor.is_fwd_root __cd_rhs2
              then Tensor.embed_forward_code __cd_rhs2
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            __cd_fwd3;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:r_nv ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin,
                                   (__cd_rhs1.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs1);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_non_ident_val", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = run_comp (Context.cpu ()) cd_non_ident_val in
   ((Context.get_value ctx r_nv.Tensor.value [|0|]), (!cond_calls)))
let run_non_ident_lhs_grad_raw cond =
  Tensor.unsafe_reinitialize ();
  (let a = mk_diff_val 1.0 in
   let b = mk_diff_val 2.0 in
   let src = mk_val 107.0 in
   let a_grad = (Option.value_exn a.Tensor.diff).Tensor.grad in
   let b_grad = (Option.value_exn b.Tensor.diff).Tensor.grad in
   let cd_non_ident_lhs_grad =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_lhs = if cond then a else b in
         Ir.Assignments.sequence
           (let __cd_fwd1 =
              if Tensor.is_fwd_root src
              then Tensor.embed_forward_code src
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:__cd_lhs ~lhs_is_grad:true
                 ~shape_logic:(Shape.Transpose
                                 (Shape.Pointwise_un, (src.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Unop
                         {
                           op = Ir.Ops.Identity;
                           rhs =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                src)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_non_ident_lhs_grad",
                (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = Context.cpu () in
   let ctx = Context.set_values ctx a_grad [|109.0|] in
   let ctx = Context.set_values ctx b_grad [|113.0|] in
   let ctx =
     run_comp ~requests:[(a_grad, Materialize); (b_grad, Materialize)] ctx
       cd_non_ident_lhs_grad in
   ((Context.get_value ctx a_grad [|0|]),
     (Context.get_value ctx b_grad [|0|])))
let run_proj_callback_einsum_lhs cond =
  Tensor.unsafe_reinitialize ();
  (let x = NTDSL.ndarray [|10.0;20.0;30.0;40.0|] ~output_dims:[4] () in
   let b = NTDSL.ndarray [|7.0;9.0|] ~output_dims:[2] () in
   let lhs = 2 in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1:_ ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs_ ->
                 let __cd_rhs1 =
                   if cond
                   then
                     NTDSL.O.einsum1 ~spec_source:"lhs*o => o"
                       (Stdlib.String.concat ""
                          [Stdlib.Int.to_string lhs; "*"; "o"; " => "; "o"])
                       x
                   else b in
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root t
                      then Tensor.embed_forward_code t
                      else Ir.Assignments.empty_comp in
                    let __cd_fwd2 =
                      if Tensor.is_fwd_root __cd_rhs1
                      then Tensor.embed_forward_code __cd_rhs1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    __cd_fwd2;
                    Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          Stdlib.Option.map
                            (fun rhs ->
                               Ir.Assignments.Accum_op
                                 {
                                   initialize_neutral = false;
                                   accum = Ir.Ops.Arg2;
                                   lhs = lhs_;
                                   rhs = (Unop { op = Ir.Ops.Identity; rhs });
                                   projections =
                                     (projections.Tensor.projections);
                                   projections_debug =
                                     (projections.Tensor.projections_debug)
                                 })
                            (Some
                               (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.unop ~op_label:"cd_proj_einsum_lhs"
       ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
       ~grad_spec:Tensor.Prohibit_grad b () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|1|])
let run_proj_callback_einsum_lhs_underscore lhs =
  Tensor.unsafe_reinitialize ();
  (let x = NTDSL.ndarray [|10.0;20.0;30.0;40.0|] ~output_dims:[4] () in
   let b = NTDSL.ndarray [|7.0;9.0|] ~output_dims:[2] () in
   let lhs_ = 2 in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1:_ ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs__ ->
                 let __cd_rhs1 =
                   if lhs
                   then
                     NTDSL.O.einsum1 ~spec_source:"lhs_*o => o"
                       (Stdlib.String.concat ""
                          [Stdlib.Int.to_string lhs_; "*"; "o"; " => "; "o"])
                       x
                   else b in
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root t
                      then Tensor.embed_forward_code t
                      else Ir.Assignments.empty_comp in
                    let __cd_fwd2 =
                      if Tensor.is_fwd_root __cd_rhs1
                      then Tensor.embed_forward_code __cd_rhs1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    __cd_fwd2;
                    Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          Stdlib.Option.map
                            (fun rhs ->
                               Ir.Assignments.Accum_op
                                 {
                                   initialize_neutral = false;
                                   accum = Ir.Ops.Arg2;
                                   lhs = lhs__;
                                   rhs = (Unop { op = Ir.Ops.Identity; rhs });
                                   projections =
                                     (projections.Tensor.projections);
                                   projections_debug =
                                     (projections.Tensor.projections_debug)
                                 })
                            (Some
                               (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.unop ~op_label:"cd_proj_einsum_lhs_"
       ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
       ~grad_spec:Tensor.Prohibit_grad b () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|1|])
let run_string_token_freshness cond =
  Tensor.unsafe_reinitialize ();
  (let b = mk_val 127.0 in
   let r_st = (NTDSL.term ~label:["r_st"] ?fetch_op:None) () in
   let cd_str_tok =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs1_ =
           if cond
           then
             NTDSL.ndarray [|131.0|] ~label:["__cd_rhs1"] ~output_dims:[1] ()
           else b
         and __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r_st.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root __cd_rhs1_
              then Tensor.embed_forward_code __cd_rhs1_
              else Ir.Assignments.empty_comp in
            let __cd_fwd3 =
              if Tensor.is_fwd_root __cd_rhs2
              then Tensor.embed_forward_code __cd_rhs2
              else Ir.Assignments.empty_comp in
            [__cd_fwd1;
            __cd_fwd2;
            __cd_fwd3;
            Ir.Assignments.to_comp
              (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                 ~t:r_st ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin,
                                   (__cd_rhs1_.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs1_);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_str_tok", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = run_comp (Context.cpu ()) cd_str_tok in
   Context.get_value ctx r_st.Tensor.value [|0|])
let run_proj_callback_nested_lhs lhs =
  Tensor.unsafe_reinitialize ();
  (let x = NTDSL.ndarray [|10.0;20.0;30.0;40.0|] ~output_dims:[4] () in
   let b = NTDSL.ndarray [|7.0;9.0|] ~output_dims:[2] () in
   let alt = NTDSL.ndarray [|1.0;2.0|] ~output_dims:[2] () in
   let lhs_ = 2 in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1:_ ~projections ->
         let __cd_lhs = if Int.equal lhs_ 2 then t else alt in
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs__ ->
                 let __cd_rhs1 =
                   if lhs
                   then
                     let open! NTDSL.O in
                       NTDSL.O.einsum1 ~spec_source:"lhs_*o => o"
                         (Stdlib.String.concat ""
                            [Stdlib.Int.to_string lhs_;
                            "*";
                            "o";
                            " => ";
                            "o"]) x
                   else b in
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root __cd_lhs
                      then Tensor.embed_forward_code __cd_lhs
                      else Ir.Assignments.empty_comp in
                    let __cd_fwd2 =
                      if Tensor.is_fwd_root __cd_rhs1
                      then Tensor.embed_forward_code __cd_rhs1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    __cd_fwd2;
                    Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          Stdlib.Option.map
                            (fun rhs ->
                               Ir.Assignments.Accum_op
                                 {
                                   initialize_neutral = false;
                                   accum = Ir.Ops.Arg2;
                                   lhs = lhs__;
                                   rhs = (Unop { op = Ir.Ops.Identity; rhs });
                                   projections =
                                     (projections.Tensor.projections);
                                   projections_debug =
                                     (projections.Tensor.projections_debug)
                                 })
                            (Some
                               (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
              (Some (__cd_lhs.Tensor.value)))
           ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.unop ~op_label:"cd_proj_nested_lhs"
       ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
       ~grad_spec:Tensor.Prohibit_grad b () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|1|])
let run_proj_callback_nested_rhs rhs =
  Tensor.unsafe_reinitialize ();
  (let x = NTDSL.ndarray [|10.0;20.0;30.0;40.0|] ~output_dims:[4] () in
   let a = NTDSL.ndarray [|5.0;6.0|] ~output_dims:[2] () in
   let b = NTDSL.ndarray [|7.0;9.0|] ~output_dims:[2] () in
   let rhs_ = 2 in
   let calls = ref 0 in
   let captured = ref None in
   let choose flag (extra : Tensor.t) p =
     Int.incr calls; if flag then captured := (Some extra); p in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1:_ ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 let __cd_rhs1 = if Int.equal rhs_ 2 then a else b in
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root t
                      then Tensor.embed_forward_code t
                      else Ir.Assignments.empty_comp in
                    let __cd_fwd2 =
                      if Tensor.is_fwd_root __cd_rhs1
                      then Tensor.embed_forward_code __cd_rhs1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    __cd_fwd2;
                    Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          Stdlib.Option.map
                            (fun rhs__ ->
                               let __cd_projections =
                                 choose rhs
                                   (let open! NTDSL.O in
                                      NTDSL.O.einsum1
                                        ~spec_source:"rhs_*o => o"
                                        (Stdlib.String.concat ""
                                           [Stdlib.Int.to_string rhs_;
                                           "*";
                                           "o";
                                           " => ";
                                           "o"]) x) projections in
                               Ir.Assignments.Accum_op
                                 {
                                   initialize_neutral = false;
                                   accum = Ir.Ops.Arg2;
                                   lhs;
                                   rhs =
                                     (Unop
                                        { op = Ir.Ops.Identity; rhs = rhs__ });
                                   projections =
                                     (__cd_projections.Tensor.projections);
                                   projections_debug =
                                     (__cd_projections.Tensor.projections_debug)
                                 })
                            (Some
                               (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.unop ~op_label:"cd_proj_nested_rhs"
       ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
       ~grad_spec:Tensor.Prohibit_grad b () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   let main_val = Context.get_value ctx res.Tensor.value [|1|] in
   let extra = Option.value_exn (!captured) in
   let ctx_extra = Train.forward_once (Context.cpu ()) extra in
   (main_val, (Context.get_value ctx_extra extra.Tensor.value [|1|]),
     (!calls)))
let () =
  let (v_false, a_root_after_false, b_root_after_false) =
    run_if_value_raw false in
  p "if .value (raw, false) reads b (7.0)" (Float.equal v_false 7.0);
  p "if .value (raw, false) leaves untaken branch a as fwd root"
    a_root_after_false;
  p "if .value (raw, false) consumes taken branch b fwd code"
    (not b_root_after_false);
  (let (v_true, a_root_after_true, b_root_after_true) = run_if_value_raw true in
   p "if .value (raw, true) reads a (3.0)" (Float.equal v_true 3.0);
   p "if .value (raw, true) consumes taken branch a fwd code"
     (not a_root_after_true);
   p "if .value (raw, true) leaves untaken branch b as fwd root"
     b_root_after_true;
   p "if .value (~projections, false) reads b (7.0)"
     (Float.equal (run_if_value_proj false) 7.0);
   p "if .value (~projections, true) reads a (3.0)"
     (Float.equal (run_if_value_proj true) 3.0);
   p "match .value (Some x) reads a (5.0)"
     (Float.equal (run_match_value `A) 5.0);
   p "match .value (None) reads b (11.0)"
     (Float.equal (run_match_value `B) 11.0);
   (let (o_shadow, o_only) = run_open_value () in
    p "let open .value reads shadowed module tensor (17.0)"
      (Float.equal o_shadow 17.0);
    p "let open .value reads module-only tensor (13.0)"
      (Float.equal o_only 13.0);
    (let (lm_val, lm_calls) = run_letmodule_value () in
     p "let module .value reads module tensor (23.0)"
       (Float.equal lm_val 23.0);
     p "let module .value evaluates module body once" (Int.equal lm_calls 1);
     p "nested wrapper (true) reads opened tensor (29.0)"
       (Float.equal (run_nested_wrapper true) 29.0);
     p "nested wrapper (false) reads matched tensor (31.0)"
       (Float.equal (run_nested_wrapper false) 31.0);
     p "if .grad (raw, false) reads b.grad (43.0)"
       (Float.equal (run_if_grad_raw false) 43.0);
     p "if .grad (raw, true) reads a.grad (41.0)"
       (Float.equal (run_if_grad_raw true) 41.0);
     (let (lhs_a_f, lhs_b_f) = run_lhs_if_value false in
      p "lhs if .value (false) updates b (53.0)" (Float.equal lhs_b_f 53.0);
      p "lhs if .value (false) leaves a untouched (101.0)"
        (Float.equal lhs_a_f 101.0);
      (let (lhs_a_t, lhs_b_t) = run_lhs_if_value true in
       p "lhs if .value (true) updates a (53.0)" (Float.equal lhs_a_t 53.0);
       p "lhs if .value (true) leaves b untouched (103.0)"
         (Float.equal lhs_b_t 103.0);
       p "user binding nondiff__for_rhs1 is not captured (59.0)"
         (Float.equal (run_capture_old_name ()) 59.0);
       p "user binding __cd_rhs1 is not captured (61.0)"
         (Float.equal (run_capture_new_name ()) 61.0);
       p "if code vs %oc empty_comp (false) leaves t as fwd root"
         (run_if_code_oc false);
       p "if code vs %oc empty_comp (true) consumes t fwd code"
         (not (run_if_code_oc true));
       Tensor.unsafe_reinitialize ();
       (let ma = mk_val 71.0 in
        let mb = mk_val 73.0 in
        p "wrapped non-ident .merge evaluates lookup once"
          (Int.equal (check_wrapped_non_ident_merge true ma mb) 1);
        p
          "projection callback does not capture user lhs in wrapper condition (83.0)"
          (Float.equal (run_proj_callback_lhs_no_capture ()) 83.0);
        (let (nv_f, nv_f_calls) = run_non_ident_value_raw false in
         p "(if c then a else b).value (false) reads b (101.0)"
           (Float.equal nv_f 101.0);
         p "(if c then a else b).value evaluates condition once"
           (Int.equal nv_f_calls 1);
         (let (nv_t, _) = run_non_ident_value_raw true in
          p "(if c then a else b).value (true) reads a (97.0)"
            (Float.equal nv_t 97.0);
          (let (ng_a_f, ng_b_f) = run_non_ident_lhs_grad_raw false in
           p
             "(if c then a else b).grad =: src (false) updates b.grad (107.0)"
             (Float.equal ng_b_f 107.0);
           p
             "(if c then a else b).grad =: src (false) leaves a.grad untouched (109.0)"
             (Float.equal ng_a_f 109.0);
           p "projection callback avoids einsum stride lhs (true -> 30.0)"
             (Float.equal (run_proj_callback_einsum_lhs true) 30.0);
           p "projection callback avoids einsum stride lhs (false -> 9.0)"
             (Float.equal (run_proj_callback_einsum_lhs false) 9.0);
           p
             "projection callback avoids outer bool lhs + einsum stride lhs_ (true -> 30.0)"
             (Float.equal (run_proj_callback_einsum_lhs_underscore true) 30.0);
           p
             "projection callback avoids outer bool lhs + einsum stride lhs_ (false -> 9.0)"
             (Float.equal (run_proj_callback_einsum_lhs_underscore false) 9.0);
           p "make_fresh_ident avoids string-literal token __cd_rhs1 (131.0)"
             (Float.equal (run_string_token_freshness true) 131.0);
           p
             "projection callback avoids nested %cd einsum stride lhs_ (true -> 30.0)"
             (Float.equal (run_proj_callback_nested_lhs true) 30.0);
           p
             "projection callback avoids nested %cd einsum stride lhs_ (false -> 9.0)"
             (Float.equal (run_proj_callback_nested_lhs false) 9.0);
           (let (nr_main, nr_extra, nr_calls) =
              run_proj_callback_nested_rhs true in
            p
              "projection callback avoids nested %cd einsum stride rhs_ (main -> 6.0)"
              (Float.equal nr_main 6.0);
            p
              "projection callback avoids nested %cd einsum stride rhs_ (nested -> 30.0)"
              (Float.equal nr_extra 30.0);
            p "projection callback evaluates non-ident ~projections once (1)"
              (Int.equal nr_calls 1)))))))))))
let () =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 2.0
   and b = mk_val 3.0
   and c = mk_val 5.0 in
   let evaluated = ref [] in
   let pick operand = evaluated := (operand :: (!evaluated)); true in
   let binary =
     let open! NTDSL.O in
       fun ~t ~t1 ~t2 ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 Ir.Assignments.sequence
                   [Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          (let __cd_operand2 =
                             Some
                               (Ir.Assignments.Node
                                  (if pick 2
                                   then t2.Tensor.value
                                   else t1.Tensor.value)) in
                           let __cd_operand1 =
                             Some
                               (Ir.Assignments.Node
                                  (if pick 1
                                   then t1.Tensor.value
                                   else t2.Tensor.value)) in
                           match (__cd_operand1, __cd_operand2) with
                           | (Some rhs1, Some rhs2) ->
                               Some
                                 (Ir.Assignments.Accum_op
                                    {
                                      initialize_neutral = false;
                                      accum = Ir.Ops.Arg2;
                                      lhs;
                                      rhs =
                                        (Binop
                                           { op = Ir.Ops.Add; rhs1; rhs2 });
                                      projections =
                                        (projections.Tensor.projections);
                                      projections_debug =
                                        (projections.Tensor.projections_debug)
                                    })
                           | _ -> None)))]) (Some (t.Tensor.value)))
           ~default:Ir.Assignments.empty_comp in
   let ternary =
     let open! NTDSL.O in
       fun ~t ~t1 ~t2 ~t3 ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 Ir.Assignments.sequence
                   [Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          (let __cd_operand3 =
                             Some
                               (Ir.Assignments.Node
                                  (if pick 3
                                   then t3.Tensor.value
                                   else t1.Tensor.value)) in
                           let __cd_operand2 =
                             Some
                               (Ir.Assignments.Node
                                  (if pick 2
                                   then t2.Tensor.value
                                   else t3.Tensor.value)) in
                           let __cd_operand1 =
                             Some
                               (Ir.Assignments.Node
                                  (if pick 1
                                   then t1.Tensor.value
                                   else t2.Tensor.value)) in
                           match (__cd_operand1, __cd_operand2,
                                   __cd_operand3)
                           with
                           | (Some rhs1, Some rhs2, Some rhs3) ->
                               Some
                                 (Ir.Assignments.Accum_op
                                    {
                                      initialize_neutral = false;
                                      accum = Ir.Ops.Arg2;
                                      lhs;
                                      rhs =
                                        (Ternop
                                           {
                                             op = Ir.Ops.FMA;
                                             rhs1;
                                             rhs2;
                                             rhs3
                                           });
                                      projections =
                                        (projections.Tensor.projections);
                                      projections_debug =
                                        (projections.Tensor.projections_debug)
                                    })
                           | _ -> None)))]) (Some (t.Tensor.value)))
           ~default:Ir.Assignments.empty_comp in
   let binary_grad ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ =
     Ir.Assignments.empty_comp in
   let ternary_grad ~t:_ ~g:_ ~t1:_ ~t2:_ ~t3:_ ~projections:_ =
     Ir.Assignments.empty_comp in
   ignore
     (Tensor.binop ~op_asn:binary ~grad_asn:binary_grad
        ~grad_spec:Tensor.Prohibit_grad a b ());
   p "binary projection operands evaluate once from right to left"
     (Poly.equal (List.rev (!evaluated)) [2; 1]);
   evaluated := [];
   ignore
     (Tensor.ternop ~op_asn:ternary ~grad_asn:ternary_grad
        ~grad_spec:Tensor.Prohibit_grad a b c ());
   p "ternary projection operands evaluate once from right to left"
     (Poly.equal (List.rev (!evaluated)) [3; 2; 1]))
