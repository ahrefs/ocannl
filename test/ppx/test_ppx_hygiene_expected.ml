open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims
let mk_val v = NTDSL.ndarray [|v|] ~output_dims:[1] ()
let run_comp ctx comp =
  let (ctx, routine) = Train.to_routine ctx Ir.Indexing.Empty comp in
  Train.run ctx routine; ctx
let run_cd_projections_eval_once () =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 17.0 in
   let calls = ref 0 in
   let pick p = Int.incr calls; p in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1 ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root t1
                      then Tensor.embed_forward_code t1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          Stdlib.Option.map
                            (fun rhs ->
                               let __cd_projections = pick projections in
                               Ir.Assignments.Accum_op
                                 {
                                   initialize_neutral = false;
                                   accum = Ir.Ops.Arg2;
                                   lhs;
                                   rhs = (Unop { op = Ir.Ops.Identity; rhs });
                                   projections =
                                     (__cd_projections.Tensor.projections);
                                   projections_debug =
                                     (__cd_projections.Tensor.projections_debug)
                                 })
                            (Some (Ir.Assignments.Node (t1.Tensor.value)))))]))
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.unop ~op_label:"cd_proj_once" ~transpose_op:Shape.Pointwise_un
       ~op_asn ~grad_asn ~grad_spec:Tensor.Prohibit_grad a () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   ((Context.get_value ctx res.Tensor.value [|0|]), (!calls)))
let run_cd_projections_ident_unwrapped () =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 19.0 in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1 ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root t1
                      then Tensor.embed_forward_code t1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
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
                                   lhs;
                                   rhs = (Unop { op = Ir.Ops.Identity; rhs });
                                   projections =
                                     (projections.Tensor.projections);
                                   projections_debug =
                                     (projections.Tensor.projections_debug)
                                 })
                            (Some (Ir.Assignments.Node (t1.Tensor.value)))))]))
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.unop ~op_label:"cd_proj_ident" ~transpose_op:Shape.Pointwise_un
       ~op_asn ~grad_asn ~grad_spec:Tensor.Prohibit_grad a () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|0|])
let run_cd_projections_user_name () =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 23.0 in
   let __cd_projections = 42 in
   let seen = ref 0 in
   let calls = ref 0 in
   let pick tag p = Int.incr calls; seen := tag; p in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1 ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root t1
                      then Tensor.embed_forward_code t1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          Stdlib.Option.map
                            (fun rhs ->
                               let __cd_projections_ =
                                 pick __cd_projections projections in
                               Ir.Assignments.Accum_op
                                 {
                                   initialize_neutral = false;
                                   accum = Ir.Ops.Arg2;
                                   lhs;
                                   rhs = (Unop { op = Ir.Ops.Identity; rhs });
                                   projections =
                                     (__cd_projections_.Tensor.projections);
                                   projections_debug =
                                     (__cd_projections_.Tensor.projections_debug)
                                 })
                            (Some (Ir.Assignments.Node (t1.Tensor.value)))))]))
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.unop ~op_label:"cd_proj_user_name"
       ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
       ~grad_spec:Tensor.Prohibit_grad a () in
   let ctx = Train.forward_once (Context.cpu ()) res in
   ((Context.get_value ctx res.Tensor.value [|0|]), (!seen), (!calls)))
let run_cd_projections_vec_unop_once () =
  Tensor.unsafe_reinitialize ();
  (let bits = NTDSL.bits 1L in
   let calls = ref 0 in
   let pick p = Int.incr calls; p in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1 ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 Ir.Assignments.sequence
                   [Ir.Assignments.to_comp
                      (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                         ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          Stdlib.Option.map
                            (fun rhs ->
                               let __cd_projections = pick projections in
                               Ir.Assignments.Set_vec_unop
                                 {
                                   lhs;
                                   op = Ir.Ops.Uint4x32_to_prec_uniform;
                                   rhs;
                                   projections =
                                     (__cd_projections.Tensor.projections);
                                   projections_debug =
                                     (__cd_projections.Tensor.projections_debug)
                                 })
                            (Some (Ir.Assignments.Node (t1.Tensor.value)))))])
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
   let grad_asn =
     let open! NTDSL.O in
       fun ~t:_ ~g:_ ~t1:_ ~projections:_ -> Ir.Assignments.empty_comp in
   let res =
     Tensor.unop ~op_label:"cd_proj_vec_once"
       ~transpose_op:Shape.Uint4x32_to_prec ~op_asn ~grad_asn
       ~grad_spec:Tensor.Prohibit_grad bits () in
   ignore res; !calls)
let run_cd_projections_skipped_when_none () =
  Tensor.unsafe_reinitialize ();
  (let a = mk_val 11.0 in
   let grad_entered = ref false in
   let lhs_missing_calls = ref 0 in
   let rhs_missing_calls = ref 0 in
   let pick counter p = Int.incr counter; p in
   let op_asn =
     let open! NTDSL.O in
       fun ~t ~t1 ~projections ->
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root t1
                      then Tensor.embed_forward_code t1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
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
                                   lhs;
                                   rhs = (Unop { op = Ir.Ops.Identity; rhs });
                                   projections =
                                     (projections.Tensor.projections);
                                   projections_debug =
                                     (projections.Tensor.projections_debug)
                                 })
                            (Some (Ir.Assignments.Node (t1.Tensor.value)))))]))
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
   let grad_asn ~t:_ ~g ~t1 ~projections =
     grad_entered := true;
     (let open! NTDSL.O in
        Ir.Assignments.sequence
          (let __cd_stmt1 =
             Stdlib.Option.value
               (Stdlib.Option.map
                  (fun lhs ->
                     Ir.Assignments.sequence
                       [Ir.Assignments.to_comp
                          (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                             ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                             (();
                              Stdlib.Option.map
                                (fun rhs ->
                                   let __cd_projections =
                                     pick lhs_missing_calls projections in
                                   Ir.Assignments.Accum_op
                                     {
                                       initialize_neutral = false;
                                       accum = Ir.Ops.Add;
                                       lhs;
                                       rhs =
                                         (Unop { op = Ir.Ops.Identity; rhs });
                                       projections =
                                         (__cd_projections.Tensor.projections);
                                       projections_debug =
                                         (__cd_projections.Tensor.projections_debug)
                                     }) (Some (Ir.Assignments.Node g))))])
                  (Stdlib.Option.map (fun d -> d.Tensor.grad) t1.Tensor.diff))
               ~default:Ir.Assignments.empty_comp in
           [__cd_stmt1;
           Stdlib.Option.value
             (Stdlib.Option.map
                (fun lhs ->
                   Ir.Assignments.sequence
                     [Ir.Assignments.to_comp
                        (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                           ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Stdlib.Option.map
                              (fun rhs ->
                                 let __cd_projections =
                                   pick rhs_missing_calls projections in
                                 Ir.Assignments.Accum_op
                                   {
                                     initialize_neutral = false;
                                     accum = Ir.Ops.Add;
                                     lhs;
                                     rhs =
                                       (Unop { op = Ir.Ops.Identity; rhs });
                                     projections =
                                       (__cd_projections.Tensor.projections);
                                     projections_debug =
                                       (__cd_projections.Tensor.projections_debug)
                                   })
                              (Stdlib.Option.map
                                 (fun tn -> Ir.Assignments.Node tn)
                                 (Stdlib.Option.map (fun d -> d.Tensor.grad)
                                    t1.Tensor.diff))))]) (Some g))
             ~default:Ir.Assignments.empty_comp])) in
   let res =
     Tensor.unop ~op_label:"cd_proj_none" ~transpose_op:Shape.Pointwise_un
       ~op_asn ~grad_asn ~grad_spec:Tensor.Require_grad a () in
   ignore res; ((!grad_entered), (!lhs_missing_calls), (!rhs_missing_calls)))
let run_cd_make_vb_zero_valid __cd_declared =
  Tensor.unsafe_reinitialize ();
  (let r_zv =
     (Tensor.zero_valid_term ~label:["r_zv"] ~zero_valid:__cd_declared
        ~output_dims:[1]) () in
   let cd_zv =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 1) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r_zv.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root r_zv
              then Tensor.embed_forward_code r_zv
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
                 ~t:r_zv ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin, (r_zv.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                r_zv);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_zv", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   ignore cd_zv; Ir.Tnode.is_zero_valid r_zv.Tensor.value)
let run_cd_make_vb_standalone __cd_declared =
  Tensor.unsafe_reinitialize ();
  (let r_standalone =
     let r_standalone =
       (Tensor.zero_valid_term ~label:["r_standalone"]
          ~zero_valid:__cd_declared ~output_dims:[1]) () in
     let open! NTDSL.O in r_standalone in
   Ir.Tnode.is_zero_valid r_standalone.Tensor.value)
let run_cd_make_vb_non_colliding () =
  Tensor.unsafe_reinitialize ();
  (let r_plain =
     (Tensor.zero_valid_term ~label:["r_plain"] ~zero_valid:true
        ~output_dims:[1]) () in
   let cd_zv_plain =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 1) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r_plain.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root r_plain
              then Tensor.embed_forward_code r_plain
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
                 ~t:r_plain ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin,
                                   (r_plain.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                r_plain);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_zv_plain", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   ignore cd_zv_plain; Ir.Tnode.is_zero_valid r_plain.Tensor.value)
let run_cd_make_vb_nested_quotation () =
  Tensor.unsafe_reinitialize ();
  (let x = mk_val 29.0 in
   let __cd_declared = 4 in
   let captured = ref None in
   let check t =
     if Option.is_some (!captured) then failwith "zero_valid evaluated twice";
     captured := (Some t);
     true in
   let r_nested =
     (Tensor.zero_valid_term ~label:["r_nested"]
        ~zero_valid:(check
                       (let open! NTDSL.O in
                          x + (NTDSL.O.(!..) __cd_declared)))
        ~output_dims:[1]) () in
   let cd_zv_nested =
     let open! NTDSL.O in
       let uncommented_comp =
         let __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 1) in
         Ir.Assignments.sequence
           (let __cd_fwd1 = Ir.Assignments.embed_node r_nested.Tensor.value in
            let __cd_fwd2 =
              if Tensor.is_fwd_root r_nested
              then Tensor.embed_forward_code r_nested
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
                 ~t:r_nested ~lhs_is_grad:false
                 ~shape_logic:(Shape.Broadcast
                                 (Shape.Pointwise_bin,
                                   (r_nested.Tensor.shape),
                                   (__cd_rhs2.Tensor.shape)))
                 ~rhs:(Ir.Assignments.Binop
                         {
                           op = Ir.Ops.Add;
                           rhs1 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                r_nested);
                           rhs2 =
                             (Tensor.buffer_of ~is_grad:false ~is_merge:false
                                __cd_rhs2)
                         }))]) in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("cd_zv_nested", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   ignore cd_zv_nested;
   (let extra = Option.value_exn (!captured) in
    let ctx = Train.forward_once (Context.cpu ()) extra in
    ((Ir.Tnode.is_zero_valid r_nested.Tensor.value),
      (Context.get_value ctx extra.Tensor.value [|0|]))))
let run_cd_comment_block_no_capture () =
  Tensor.unsafe_reinitialize ();
  (let __comment_block =
     NTDSL.ndarray ~label:["user_cb"] [|31.0|] ~output_dims:[1] () in
   let dst = NTDSL.term ~label:["dst_cb"] ~output_dims:[1] () in
   let c =
     let open! NTDSL.O in
       let uncommented_comp =
         let __comment_block_ =
           Ir.Assignments.sequence
             (let __cd_fwd1 =
                if Tensor.is_fwd_root dst
                then Tensor.embed_forward_code dst
                else Ir.Assignments.empty_comp in
              let __cd_fwd2 =
                if Tensor.is_fwd_root __comment_block
                then Tensor.embed_forward_code __comment_block
                else Ir.Assignments.empty_comp in
              [__cd_fwd1;
              __cd_fwd2;
              Ir.Assignments.to_comp
                (Tensor.raw_accum ~initialize_neutral:false
                   ~accum:Ir.Ops.Arg2 ~t:dst ~lhs_is_grad:false
                   ~shape_logic:(Shape.Transpose
                                   (Shape.Pointwise_un,
                                     (__comment_block.Tensor.shape)))
                   ~rhs:(Ir.Assignments.Unop
                           {
                             op = Ir.Ops.Identity;
                             rhs =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false __comment_block)
                           }))]) in
         {
           __comment_block_ with
           Ir.Assignments.asgns =
             (Ir.Assignments.Block_comment
                ((Stdlib.String.concat " "
                    ["step";
                    Stdlib.Format.asprintf "%a" Ir.Tnode.pp_label_name
                      __comment_block.value]),
                  (__comment_block_.Ir.Assignments.asgns)))
         } in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("c", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let has_label =
     match c.Ir.Assignments.asgns with
     | Ir.Assignments.Block_comment
         (_, Ir.Assignments.Block_comment (msg, _)) ->
         String.is_substring msg ~substring:"user_cb"
     | _ -> false in
   let ctx = run_comp (Context.cpu ()) c in
   (has_label, (Context.get_value ctx dst.Tensor.value [|0|])))
let run_cd_comment_block_non_colliding () =
  Tensor.unsafe_reinitialize ();
  (let a = NTDSL.ndarray ~label:["plain_cb"] [|37.0|] ~output_dims:[1] () in
   let dst = NTDSL.term ~label:["dst_plain_cb"] ~output_dims:[1] () in
   let c =
     let open! NTDSL.O in
       let uncommented_comp =
         let __comment_block =
           Ir.Assignments.sequence
             (let __cd_fwd1 =
                if Tensor.is_fwd_root dst
                then Tensor.embed_forward_code dst
                else Ir.Assignments.empty_comp in
              let __cd_fwd2 =
                if Tensor.is_fwd_root a
                then Tensor.embed_forward_code a
                else Ir.Assignments.empty_comp in
              [__cd_fwd1;
              __cd_fwd2;
              Ir.Assignments.to_comp
                (Tensor.raw_accum ~initialize_neutral:false
                   ~accum:Ir.Ops.Arg2 ~t:dst ~lhs_is_grad:false
                   ~shape_logic:(Shape.Transpose
                                   (Shape.Pointwise_un, (a.Tensor.shape)))
                   ~rhs:(Ir.Assignments.Unop
                           {
                             op = Ir.Ops.Identity;
                             rhs =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false a)
                           }))]) in
         {
           __comment_block with
           Ir.Assignments.asgns =
             (Ir.Assignments.Block_comment
                ((Stdlib.String.concat " "
                    ["step";
                    Stdlib.Format.asprintf "%a" Ir.Tnode.pp_label_name
                      a.value]), (__comment_block.Ir.Assignments.asgns)))
         } in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("c", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let ctx = run_comp (Context.cpu ()) c in
   Context.get_value ctx dst.Tensor.value [|0|])
let run_op_pipe_no_capture_value () =
  Tensor.unsafe_reinitialize ();
  (let __x = TDSL.ndarray [|10.0|] ~output_dims:[1] () in
   let a = TDSL.ndarray [|3.0|] ~output_dims:[1] () in
   let res = let open! TDSL.O in let __x_ = a in ((+) ?label:None __x) __x_ in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|0|])
let run_op_pipe_no_capture_multi () =
  Tensor.unsafe_reinitialize ();
  (let __x = TDSL.ndarray [|10.0|] ~output_dims:[1] () in
   let __x_ = TDSL.ndarray [|20.0|] ~output_dims:[1] () in
   let a = TDSL.ndarray [|3.0|] ~output_dims:[1] () in
   let res =
     let open! TDSL.O in
       let __x__ = a in
       Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
         (fun () ->
            (fun y -> (+) ?label:None ((+) ?label:None y __x) __x_) __x__) in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|0|])
let run_op_pipe_no_capture_nested () =
  Tensor.unsafe_reinitialize ();
  (let __x = TDSL.ndarray [|10.0|] ~output_dims:[1] () in
   let a = TDSL.ndarray [|3.0|] ~output_dims:[1] () in
   let res =
     let open! TDSL.O in
       let __x_ = a in
       Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
         (fun () ->
            (fun y -> let open! TDSL.O in (+) ?label:(Some []) y __x) __x_) in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|0|])
let run_op_pipe_avoids_string_token () =
  Tensor.unsafe_reinitialize ();
  (let a = TDSL.ndarray [|4.0|] ~output_dims:[1] () in
   let tag = ref "" in
   let res =
     let open! TDSL.O in
       let __x__ = a in
       Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
         (fun () -> (fun __x -> tag := "__x_"; __x) __x__) in
   let ctx = Train.forward_once (Context.cpu ()) res in
   ((Context.get_value ctx res.Tensor.value [|0|]), (!tag)))
let run_op_pipe_non_colliding () =
  Tensor.unsafe_reinitialize ();
  (let a = TDSL.ndarray [|(-5.0);9.0|] ~output_dims:[2] () in
   let res = let open! TDSL.O in let __x = a in (relu ?label:None) __x in
   let ctx = Train.forward_once (Context.cpu ()) res in
   Context.get_value ctx res.Tensor.value [|1|])
let schemed_param_body =
  let open! TDSL.O in
    let __ocannl_body_ __ocannl_body =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["schemed_param_body"];
                            (__ocannl_body.Tensor.value).Ir.Tnode.label]))
        __ocannl_body (TDSL.number ?label:None 1.0) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"schemed_param_body" ~arity:1
        (function
         | __ocannl_body::[] -> __ocannl_body_ __ocannl_body
         | _ -> assert false) in
    fun __ocannl_body ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [__ocannl_body]
        (fun () -> __ocannl_body_ __ocannl_body)
let schemed_param_scheme =
  let open! TDSL.O in
    let __ocannl_body __ocannl_scheme =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["schemed_param_scheme"];
                            (__ocannl_scheme.Tensor.value).Ir.Tnode.label]))
        __ocannl_scheme (TDSL.number ?label:None 2.0) in
    let __ocannl_scheme_ =
      Tensor.Scheme.For_ppx.deferred ~name:"schemed_param_scheme" ~arity:1
        (function
         | __ocannl_scheme::[] -> __ocannl_body __ocannl_scheme
         | _ -> assert false) in
    fun __ocannl_scheme ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme_ [__ocannl_scheme]
        (fun () -> __ocannl_body __ocannl_scheme)
let schemed_param_both =
  let open! TDSL.O in
    let __ocannl_body_ __ocannl_body __ocannl_scheme =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["schemed_param_both"];
                            (__ocannl_body.Tensor.value).Ir.Tnode.label;
                            (__ocannl_scheme.Tensor.value).Ir.Tnode.label]))
        __ocannl_body __ocannl_scheme in
    let __ocannl_scheme_ =
      Tensor.Scheme.For_ppx.deferred ~name:"schemed_param_both" ~arity:2
        (function
         | __ocannl_body::__ocannl_scheme::[] ->
             __ocannl_body_ __ocannl_body __ocannl_scheme
         | _ -> assert false) in
    fun __ocannl_body __ocannl_scheme ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme_
        [__ocannl_body; __ocannl_scheme]
        (fun () -> __ocannl_body_ __ocannl_body __ocannl_scheme)
let schemed_unit_both =
  let open! TDSL.O in
    fun () ->
      let __ocannl_body_ __ocannl_body __ocannl_scheme =
        (+) ?label:(Some ["schemed_unit_both"])
          ((+) ?label:None __ocannl_body __ocannl_scheme)
          (TDSL.number ?label:None 3.0) in
      let __ocannl_scheme_ =
        Tensor.Scheme.For_ppx.closure ~name:"schemed_unit_both" ~arity:2
          (function
           | __ocannl_body::__ocannl_scheme::[] ->
               __ocannl_body_ __ocannl_body __ocannl_scheme
           | _ -> assert false) in
      fun __ocannl_body __ocannl_scheme ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme_
          [__ocannl_body; __ocannl_scheme]
          (fun () -> __ocannl_body_ __ocannl_body __ocannl_scheme)
let run_op_schemed_params () =
  Tensor.unsafe_reinitialize ();
  (let x = TDSL.ndarray [|5.0|] ~output_dims:[1] () in
   let y = TDSL.ndarray [|11.0|] ~output_dims:[1] () in
   let r1 = schemed_param_body x in
   let r2 = schemed_param_scheme x in
   let r3 = schemed_param_both x y in
   let r4 = (schemed_unit_both ()) x y in
   let ctx = Context.cpu () in
   let ctx = Train.forward_once ctx r1 in
   let ctx = Train.forward_once ctx r2 in
   let ctx = Train.forward_once ctx r3 in
   let ctx = Train.forward_once ctx r4 in
   ((Context.get_value ctx r1.Tensor.value [|0|]),
     (Context.get_value ctx r2.Tensor.value [|0|]),
     (Context.get_value ctx r3.Tensor.value [|0|]),
     (Context.get_value ctx r4.Tensor.value [|0|])))
let block_label_param =
  let open! TDSL.O in
    fun ~label:__op_component1 x ->
      let __op_component_1 = relu ?label:None x in
      (TDSL.O.stack
         ?node_label:(Some
                        (Ir.Tnode.Label.concat
                           [Ir.Tnode.Label.of_list ["block_label_param"];
                           Ir.Tnode.Label.of_list
                             (__op_component1 : string list);
                           (x.Tensor.value).Ir.Tnode.label]))) `Output
        [|__op_component_1;x|]
let concat_param_label =
  let open! TDSL.O in
    let __ocannl_body __op_component1 x =
      let __op_component_1 = relu ?label:None x in
      (TDSL.O.concat
         ?node_label:(Some
                        (Ir.Tnode.Label.concat
                           [Ir.Tnode.Label.of_list ["concat_param_label"];
                           (__op_component1.Tensor.value).Ir.Tnode.label;
                           (x.Tensor.value).Ir.Tnode.label]))) "i; j => i^j"
        [|__op_component_1;x|] in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"concat_param_label" ~arity:2
        (function
         | __op_component1::x::[] -> __ocannl_body __op_component1 x
         | _ -> assert false) in
    fun __op_component1 x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [__op_component1; x]
        (fun () -> __ocannl_body __op_component1 x)
let concat_capture_param_label =
  let open! TDSL.O in
    let __ocannl_body __op_component1 x =
      let i = Shape.get_variable_ref "i" in
      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> ignore i);
      (let __op_component_1 = relu ?label:None x in
       (TDSL.O.concat
          ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list
                               ["concat_capture_param_label"];
                            (__op_component1.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label])))
         ~capture_dims:[i] "i; j => i^j" [|__op_component_1;x|]) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"concat_capture_param_label"
        ~arity:2
        (function
         | __op_component1::x::[] -> __ocannl_body __op_component1 x
         | _ -> assert false) in
    fun __op_component1 x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [__op_component1; x]
        (fun () -> __ocannl_body __op_component1 x)
let run_op_component_result_label () =
  Tensor.unsafe_reinitialize ();
  (let p_lbl =
     TDSL.ndarray ~label:["param_c1"] [|1.0;2.0|] ~output_dims:[2] () in
   let x = TDSL.ndarray ~label:["arg_x"] [|3.0;4.0|] ~output_dims:[2] () in
   let r_block = block_label_param ~label:["param_lbl"] x in
   let r_concat = concat_param_label p_lbl x in
   let r_capture = concat_capture_param_label p_lbl x in
   let lbl_list (t : Tensor.t) =
     match Ir.Tnode.Label.sexp_of_t (t.value).label with
     | Sexp.List xs ->
         List.map xs
           ~f:(function
               | Sexp.Atom s -> s
               | _ -> failwith "unexpected label sexp")
     | _ -> failwith "unexpected label sexp" in
   let has s t = List.mem (lbl_list t) s ~equal:String.equal in
   ((has "param_lbl" r_block),
     ((has "param_c1" r_concat) && (not (has "relu" r_concat))),
     ((has "param_c1" r_capture) && (not (has "relu" r_capture)))))
let () =
  let (v_once, n_once) = run_cd_projections_eval_once () in
  p "%cd non-ident ~projections evaluates once (calls = 1)"
    (Int.equal n_once 1);
  p "%cd non-ident ~projections computes expected value (17.0)"
    (Float.equal v_once 17.0);
  p "%cd ident ~projections computes expected value (19.0)"
    (Float.equal (run_cd_projections_ident_unwrapped ()) 19.0);
  (let (v_un, seen_un, calls_un) = run_cd_projections_user_name () in
   p
     "%cd non-ident ~projections with user __cd_projections forwards tag (42)"
     (Int.equal seen_un 42);
   p
     "%cd non-ident ~projections with user __cd_projections evaluates once (calls = 1)"
     (Int.equal calls_un 1);
   p
     "%cd non-ident ~projections with user __cd_projections computes value (23.0)"
     (Float.equal v_un 23.0);
   p "%cd Set_vec_unop non-ident ~projections evaluates once (calls = 1)"
     (Int.equal (run_cd_projections_vec_unop_once ()) 1);
   (let (grad_entered, lhs_none_calls, rhs_none_calls) =
      run_cd_projections_skipped_when_none () in
    p "%cd skipped None-operand test actually enters grad_asn" grad_entered;
    p
      "%cd skipped None-LHS assignment does not evaluate ~projections (calls = 0)"
      (Int.equal lhs_none_calls 0);
    p
      "%cd present-LHS / None-RHS assignment does not evaluate ~projections (calls = 0)"
      (Int.equal rhs_none_calls 0);
    p "%cd make_vb zero_valid reads user __cd_declared = true"
      (run_cd_make_vb_zero_valid true);
    p "%cd make_vb zero_valid reads user __cd_declared = false"
      (not (run_cd_make_vb_zero_valid false));
    p "%cd standalone record zero_valid reads user __cd_declared = true"
      (run_cd_make_vb_standalone true);
    p "%cd standalone record zero_valid reads user __cd_declared = false"
      (not (run_cd_make_vb_standalone false));
    p "%cd non-colliding zero_valid = true marks node"
      (run_cd_make_vb_non_colliding ());
    (let (nested_zv, nested_val) = run_cd_make_vb_nested_quotation () in
     p
       "%cd make_vb zero_valid avoids nested quotation __cd_declared (marked)"
       nested_zv;
     p "%cd make_vb zero_valid avoids nested quotation __cd_declared (33.0)"
       (Float.equal nested_val 33.0);
     (let (cb_has_label, cb_val) = run_cd_comment_block_no_capture () in
      p "%cd ~~(...) comment avoids user __comment_block (label preserved)"
        cb_has_label;
      p "%cd ~~(...) comment avoids user __comment_block (31.0)"
        (Float.equal cb_val 31.0);
      p "%cd non-colliding ~~(...) comment executes (37.0)"
        (Float.equal (run_cd_comment_block_non_colliding ()) 37.0);
      p "%op pipeline |> does not capture user __x (10.0 + 3.0 = 13.0)"
        (Float.equal (run_op_pipe_no_capture_value ()) 13.0);
      p "%op pipeline |> avoids both __x and __x_ (3.0 + 10.0 + 20.0 = 33.0)"
        (Float.equal (run_op_pipe_no_capture_multi ()) 33.0);
      p "%op pipeline |> does not capture user __x in nested %op (13.0)"
        (Float.equal (run_op_pipe_no_capture_nested ()) 13.0);
      (let (tok_v, tok_tag) = run_op_pipe_avoids_string_token () in
       p "%op pipeline |> with string token __x_ computes piped value (4.0)"
         (Float.equal tok_v 4.0);
       p "%op pipeline |> with string token __x_ writes tag"
         (String.equal tok_tag "__x_");
       p "%op non-colliding pipeline |> computes relu (9.0)"
         (Float.equal (run_op_pipe_non_colliding ()) 9.0);
       (let (sb_v, ss_v, sboth_v, sunit_v) = run_op_schemed_params () in
        p "%op schemed param __ocannl_body is not shadowed (6.0)"
          (Float.equal sb_v 6.0);
        p "%op schemed param __ocannl_scheme is not shadowed (7.0)"
          (Float.equal ss_v 7.0);
        p "%op schemed params __ocannl_body + __ocannl_scheme (16.0)"
          (Float.equal sboth_v 16.0);
        p
          "%op unit-staged schemed params __ocannl_body + __ocannl_scheme (19.0)"
          (Float.equal sunit_v 19.0);
        (let (block_ok, concat_ok, capture_ok) =
           run_op_component_result_label () in
         p
           "%op block tensor component temporary avoids ~label:__op_component1"
           block_ok;
         p
           "%op concat component temporary avoids tensor param __op_component1 in result label"
           concat_ok;
         p
           "%op concat-with-captures component temporary avoids tensor param __op_component1 in result label"
           capture_ok)))))))
let add_size =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["add_size"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!..) (let open Int in n + 1))
let () =
  Tensor.unsafe_reinitialize ();
  (let out = add_size ~n:3 (mk_val 7.0) in
   let ctx = Train.forward_once (Context.cpu ()) out in
   p "%op embeds Int.(n + 1) with a labelled integer (7 + 4 = 11)"
     (Float.equal (Context.get_value ctx out.Tensor.value [|0|]) 11.0))
let float_of_int = Stdlib.float_of_int
let _embedded =
  let open! TDSL.O in
    fun ~i ~s ~bits ~e x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["_embedded"];
                            (x.Tensor.value).Ir.Tnode.label]))
        ((+) ?label:None
           ((+) ?label:None
              (TDSL.O.( **. ) ?label:None x (let open Stdlib in e *. e))
              (TDSL.O.(!..) (let open Stdlib in i + i)))
           (TDSL.O.(!.) (let open Stdlib in s *. s)))
        ((!%) ?label:None (let open Int64 in bits + bits))
let keep _ () x = x
let _scalars =
  let open! TDSL.O in
    fun ~a ~b ~c ~i ~s x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["_scalars"];
                            (x.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () ->
              keep
                ((Float.of_int (let open Stdlib in a + a)),
                  (float_of_int (let open Stdlib in b + b)),
                  (Int.to_float (let open Stdlib in c + c)),
                  (let open Int in i + i), (let open Float in s + s)) () x))
        x
module Extra = struct let add = TDSL.O.add end
let _operands =
  let open! TDSL.O in
    let __ocannl_body ~x ~label =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["_operands"];
                            (x.Tensor.value).Ir.Tnode.label;
                            (label.Tensor.value).Ir.Tnode.label]))
        (TDSL.O.(!..) (List.length x.Tensor.children))
        (TDSL.O.( **. ) ?label:None
           (let open Extra in add ?label:None x label)
           (Stdlib.Float.of_int 2)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"_operands" ~arity:2
        (function
         | x::label::[] -> __ocannl_body ~x ~label
         | _ -> assert false) in
    fun ~x ~label ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x; label]
        (fun () -> __ocannl_body ~x ~label)
let _mixed =
  let open! TDSL.O in
    let __ocannl_body ~label ~y x =
      where
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["_mixed"];
                          (label.Tensor.value).Ir.Tnode.label;
                          (y.Tensor.value).Ir.Tnode.label;
                          (x.Tensor.value).Ir.Tnode.label]))
        (let open Int in
           relu ?label:None (mul ?label:None label (TDSL.O.(!..) (1 + 1))))
        (let open Float in div ?label:None y (TDSL.O.(!.) (1.0 + 1.0))) x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"_mixed" ~arity:3
        (function
         | label::y::x::[] -> __ocannl_body ~label ~y x
         | _ -> assert false) in
    fun ~label ~y x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [label; y; x]
        (fun () -> __ocannl_body ~label ~y x)
let bits_int64 =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_int64"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None (let open Int64 in (n * n) - 1L))
let bits_literal =
  let open! TDSL.O in
    let __ocannl_body x =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_literal"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None 5L) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"bits_literal" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let bits_stdlib =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_stdlib"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None (let open Stdlib in Int64.add n 2L))
let bits_int32 =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_int32"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None (Int64.of_int32 (let open Int32 in n + n)))
let bits_nativeint =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_nativeint"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        ((!%) ?label:None (Int64.of_nativeint (let open Nativeint in n - 3n)))
let bits_int =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_int"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None (Int64.of_int (let open Int in n * 3)))
let bits_float =
  let open! TDSL.O in
    fun ~s x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_float"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None (Int64.of_float (let open Float in s / 0.5)))
let bits_escaped =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_escaped"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None (Int64.succ (let open Int64 in n + n)))
let bits_initializer_operand =
  let open! TDSL.O in
    fun ~n () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (NTDSL.add (TDSL.number ?label:None 1.0)
                             ((!%) ?label:None (let open Int64 in n + n))))
           "w") () in
      let __ocannl_body x =
        (+) ?label:(Some ["bits_initializer_operand"]) x w in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"bits_initializer_operand"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_int =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["number_int"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!..) (let open Int in (n * n) - 1))
let number_float =
  let open! TDSL.O in
    fun ~s x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["number_float"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!.) (let open Float in (s * s) - 0.5))
let piped_int =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["piped_int"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!..) (let open Int in n + n))
let piped_float =
  let open! TDSL.O in
    fun ~s x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["piped_float"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!.) (let open Float in s * s))
let piped_bits =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["piped_bits"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None (let open Int64 in n + n))
let qualified_int =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["qualified_int"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!..) (let open Int in n + n))
let qualified_float =
  let open! TDSL.O in
    fun ~s x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["qualified_float"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!.) (let open Float in s * s))
let qualified_bits =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["qualified_bits"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (NTDSL.O.(!%) (let open Int64 in n + n))
let qualified_labelled =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["qualified_labelled"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!..) ~label:["size"] (let open Int in n + n))
let qualified_label_escaped =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list
                               ["qualified_label_escaped"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!..) ~label:["size"] (let open Int in n + n))
let bits_labelled =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["bits_labelled"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!%) ~label:["bits"] (let open Int64 in n + n))
let bits_node_labelled =
  let open! TDSL.O in
    fun ~n _x ->
      TDSL.O.(!%) ~node_label:(Ir.Tnode.Label.of_list ["bits"])
        (let open Int64 in n + n)
let piped_qualified =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["piped_qualified"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!%) (let open Int64 in n + n))
let number_escaped =
  let open! TDSL.O in
    fun ~s x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["number_escaped"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!.) (Float.neg (let open Float in s * s)))
let piped_escaped =
  let open! TDSL.O in
    fun ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["piped_escaped"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!..) (let open Int in n + n))
let initializer_float_escaped =
  let open! TDSL.O in
    fun ~s () ->
      let w =
        (TDSL.param ?more_label:None ?value:(Some s) ?values:None
           ?param_init:None "w") () in
      let __ocannl_body x =
        (+) ?label:(Some ["initializer_float_escaped"]) x w in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"initializer_float_escaped"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let initializer_int_escaped =
  let open! TDSL.O in
    fun ~n () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some (Stdlib.Float.of_int (Int.succ n))) ?values:None
           ?param_init:None "w") () in
      let __ocannl_body x = (+) ?label:(Some ["initializer_int_escaped"]) x w in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"initializer_int_escaped"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let own_bits =
  let open! TDSL.O in
    let __ocannl_body ~a x =
      let (!%) ?label:_ t = neg ?label:(Some ["!%"]) t in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_bits"];
                            (a.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        ((!%) ?label:None
           (( *. ) ?label:None a (TDSL.number ?label:None 2.0))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"own_bits" ~arity:2
        (function | a::x::[] -> __ocannl_body ~a x | _ -> assert false) in
    fun ~a x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; x]
        (fun () -> __ocannl_body ~a x)
let own_bits_parameter =
  let open! TDSL.O in
    fun ~embed:(!%) ~a x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_bits_parameter"];
                            (a.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        ((!%) ?label:None
           (( *. ) ?label:None a (TDSL.number ?label:None 2.0)))
let own_piped =
  let open! TDSL.O in
    fun ~embed:(!..) ~a x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_piped"];
                            (a.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let __x = ( *. ) ?label:None a (TDSL.number ?label:None 2.0) in
         Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> !.. __x))
let own_piped_unlabelled =
  let open! TDSL.O in
    let __ocannl_body x =
      let (!.) t =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg t) in
      let (!..) t = let open NTDSL.O in (+) ?label:(Some ["!.."]) t t in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_piped_unlabelled"];
                            (x.Tensor.value).Ir.Tnode.label]))
        ((+) ?label:None x
           (let __x = TDSL.number ?label:None 2.0 in
            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> !. __x)))
        (let __x = TDSL.number (Stdlib.Float.of_int 3) in
         Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> !.. __x)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"own_piped_unlabelled" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let own_pipeline =
  let open! TDSL.O in
    fun ~pipe:(|>) ~n x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_pipeline"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> n |> ((!..) ?label:None)))
let () =
  let value f =
    Tensor.unsafe_reinitialize ();
    (let out = f (mk_val 100.0) in
     let ctx = Train.forward_once (Context.cpu ()) out in
     Context.get_value ctx out.Tensor.value [|0|]) in
  p_all "%op embeds the value that each numeric module's arithmetic computes"
    [((bits_int64 ~n:4L), 115.0);
    (bits_literal, 105.0);
    ((bits_stdlib ~n:7L), 109.0);
    ((bits_int32 ~n:4l), 108.0);
    ((bits_nativeint ~n:14n), 111.0);
    ((bits_int ~n:4), 112.0);
    ((bits_float ~s:3.5), 107.0);
    ((bits_escaped ~n:8L), 117.0);
    (((fun x -> bits_initializer_operand ~n:6L () x)), 113.0);
    ((number_int ~n:5), 124.0);
    ((number_float ~s:1.5), 101.75);
    ((piped_int ~n:4), 108.0);
    ((piped_float ~s:1.5), 102.25);
    ((piped_bits ~n:5L), 110.0);
    ((qualified_int ~n:6), 112.0);
    ((qualified_float ~s:2.5), 106.25);
    ((qualified_bits ~n:7L), 114.0);
    ((qualified_labelled ~n:8), 116.0);
    ((qualified_label_escaped ~n:12), 124.0);
    ((bits_labelled ~n:13L), 126.0);
    ((bits_node_labelled ~n:14L), 28.0);
    ((piped_qualified ~n:9L), 118.0);
    ((number_escaped ~s:3.0), 91.0);
    ((piped_escaped ~n:11), 122.0);
    (((fun x -> initializer_float_escaped ~s:1.25 () x)), 101.25);
    (((fun x -> initializer_int_escaped ~n:2 () x)), 103.0)]
    ~f:(fun (f, expected) -> Float.equal (value f) expected);
  (let negate ?label:_ t = let open NTDSL.O in - t in
   p_all
     "%op calls the definition's own operator, not the embedding or pipeline of that name"
     [(((fun x -> own_bits ~a:(mk_val 3.0) x)), 94.0);
     (((fun x -> own_bits_parameter ~embed:negate ~a:(mk_val 4.0) x)), 92.0);
     (((fun x -> own_piped ~embed:negate ~a:(mk_val 5.0) x)), 90.0);
     (own_piped_unlabelled, 104.0);
     (((fun x -> own_pipeline ~pipe:(fun n embed -> embed (n + 1)) ~n:6 x)),
       107.0)] ~f:(fun (f, expected) -> Float.equal (value f) expected))
