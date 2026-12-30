open Ocannl.Operation.DSL_modules
let if_value_vs_grad_raw cond a b =
  let r = (NTDSL.term ~label:["r"] ?fetch_op:None) () in
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        let __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
        Ir.Assignments.sequence
          (let __cd_fwd1 = Ir.Assignments.embed_node r.Tensor.value in
           let __cd_fwd2 =
             if Tensor.is_fwd_root __cd_rhs2
             then Tensor.embed_forward_code __cd_rhs2
             else Ir.Assignments.empty_comp in
           [__cd_fwd1;
           __cd_fwd2;
           Ir.Assignments.to_comp
             (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                ~t:r ~lhs_is_grad:false
                ~shape_logic:(Shape.Broadcast
                                (Shape.Pointwise_bin,
                                  (([%ocaml.error
                                      "ppx_ocannl %cd: if-then-else branches have incompatible kinds (tensor `.value`, tensor `.grad`)"]).Tensor.shape),
                                  (__cd_rhs2.Tensor.shape)))
                ~rhs:(Ir.Assignments.Binop
                        {
                          op = Ir.Ops.Add;
                          rhs1 =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               ([%ocaml.error
                                  "ppx_ocannl %cd: if-then-else branches have incompatible kinds (tensor `.value`, tensor `.grad`)"]));
                          rhs2 =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               __cd_rhs2)
                        }))]) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let if_value_vs_grad_proj cond c a b p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Stdlib.Option.value
          (Stdlib.Option.map
             (fun lhs ->
                Ir.Assignments.sequence
                  (let __cd_fwd1 =
                     if Tensor.is_fwd_root c
                     then Tensor.embed_forward_code c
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
                                  projections = (p.Tensor.projections);
                                  projections_debug =
                                    (p.Tensor.projections_debug)
                                })
                           ([%ocaml.error
                              "ppx_ocannl %cd: if-then-else branches have incompatible kinds (tensor `.value`, tensor `.grad`)"])))]))
             (Some (c.Tensor.value))) ~default:Ir.Assignments.empty_comp in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let match_value_vs_grad k a b =
  let r = (NTDSL.term ~label:["r"] ?fetch_op:None) () in
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        let __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
        Ir.Assignments.sequence
          (let __cd_fwd1 = Ir.Assignments.embed_node r.Tensor.value in
           let __cd_fwd2 =
             if Tensor.is_fwd_root __cd_rhs2
             then Tensor.embed_forward_code __cd_rhs2
             else Ir.Assignments.empty_comp in
           [__cd_fwd1;
           __cd_fwd2;
           Ir.Assignments.to_comp
             (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                ~t:r ~lhs_is_grad:false
                ~shape_logic:(Shape.Broadcast
                                (Shape.Pointwise_bin,
                                  (([%ocaml.error
                                      "ppx_ocannl %cd: match branches have incompatible kinds (tensor `.value`, tensor `.grad`)"]).Tensor.shape),
                                  (__cd_rhs2.Tensor.shape)))
                ~rhs:(Ir.Assignments.Binop
                        {
                          op = Ir.Ops.Add;
                          rhs1 =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               ([%ocaml.error
                                  "ppx_ocannl %cd: match branches have incompatible kinds (tensor `.value`, tensor `.grad`)"]));
                          rhs2 =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               __cd_rhs2)
                        }))]) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let if_tensor_vs_array cond c t1 p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Stdlib.Option.value
          (Stdlib.Option.map
             (fun lhs ->
                Ir.Assignments.sequence
                  (let __cd_fwd1 =
                     if Tensor.is_fwd_root c
                     then Tensor.embed_forward_code c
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
                                  projections = (p.Tensor.projections);
                                  projections_debug =
                                    (p.Tensor.projections_debug)
                                })
                           ([%ocaml.error
                              "ppx_ocannl %cd: if-then-else branches have incompatible kinds (tensor, array)"])))]))
             (Some (c.Tensor.value))) ~default:Ir.Assignments.empty_comp in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let if_untagged_vs_array cond c a p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Stdlib.Option.value
          (Stdlib.Option.map
             (fun lhs ->
                Ir.Assignments.sequence
                  (let __cd_fwd1 =
                     if Tensor.is_fwd_root c
                     then Tensor.embed_forward_code c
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
                                  projections = (p.Tensor.projections);
                                  projections_debug =
                                    (p.Tensor.projections_debug)
                                })
                           ([%ocaml.error
                              "ppx_ocannl %cd: if-then-else branches have incompatible kinds (untagged expression, array)"])))]))
             (Some (c.Tensor.value))) ~default:Ir.Assignments.empty_comp in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let if_value_vs_untagged cond a b =
  let r = (NTDSL.term ~label:["r"] ?fetch_op:None) () in
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        let __cd_rhs2 = NTDSL.number (Stdlib.Float.of_int 0) in
        Ir.Assignments.sequence
          (let __cd_fwd1 = Ir.Assignments.embed_node r.Tensor.value in
           let __cd_fwd2 =
             if Tensor.is_fwd_root __cd_rhs2
             then Tensor.embed_forward_code __cd_rhs2
             else Ir.Assignments.empty_comp in
           [__cd_fwd1;
           __cd_fwd2;
           Ir.Assignments.to_comp
             (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                ~t:r ~lhs_is_grad:false
                ~shape_logic:(Shape.Broadcast
                                (Shape.Pointwise_bin,
                                  (([%ocaml.error
                                      "ppx_ocannl %cd: if-then-else branches have incompatible kinds (tensor `.value`, untagged expression)"]).Tensor.shape),
                                  (__cd_rhs2.Tensor.shape)))
                ~rhs:(Ir.Assignments.Binop
                        {
                          op = Ir.Ops.Add;
                          rhs1 =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               ([%ocaml.error
                                  "ppx_ocannl %cd: if-then-else branches have incompatible kinds (tensor `.value`, untagged expression)"]));
                          rhs2 =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               __cd_rhs2)
                        }))]) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let match_value_vs_array k c a p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Stdlib.Option.value
          (Stdlib.Option.map
             (fun lhs ->
                Ir.Assignments.sequence
                  (let __cd_fwd1 =
                     if Tensor.is_fwd_root c
                     then Tensor.embed_forward_code c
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
                                  projections = (p.Tensor.projections);
                                  projections_debug =
                                    (p.Tensor.projections_debug)
                                })
                           ([%ocaml.error
                              "ppx_ocannl %cd: match branches have incompatible kinds (tensor `.value`, array)"])))]))
             (Some (c.Tensor.value))) ~default:Ir.Assignments.empty_comp in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let if_code_vs_value cond c a b x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Stdlib.Option.value
          (Stdlib.Option.map
             (fun lhs ->
                Ir.Assignments.sequence
                  (let __cd_fwd1 =
                     if Tensor.is_fwd_root c
                     then Tensor.embed_forward_code c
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
                                  projections = (p.Tensor.projections);
                                  projections_debug =
                                    (p.Tensor.projections_debug)
                                })
                           ([%ocaml.error
                              "ppx_ocannl %cd: if-then-else branches have incompatible kinds (code, tensor `.value`)"])))]))
             (Some (c.Tensor.value))) ~default:Ir.Assignments.empty_comp in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let if_comment_non_code cond c a b p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Stdlib.Option.value
          (Stdlib.Option.map
             (fun lhs ->
                Ir.Assignments.sequence
                  (let __cd_fwd1 =
                     if Tensor.is_fwd_root c
                     then Tensor.embed_forward_code c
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
                                  projections = (p.Tensor.projections);
                                  projections_debug =
                                    (p.Tensor.projections_debug)
                                })
                           (if cond
                            then
                              let __comment_block =
                                [%ocaml.error
                                  "ppx_ocannl %cd: only code can be commented, e.g. assignments or t.forward, t.backprop, t.zero_grads"] in
                              {
                                __comment_block with
                                Ir.Assignments.asgns =
                                  (Ir.Assignments.Block_comment
                                     ("bad",
                                       (__comment_block.Ir.Assignments.asgns)))
                              }
                            else
                              Stdlib.Option.map (fun d -> d.Tensor.grad)
                                b.Tensor.diff)))])) (Some (c.Tensor.value)))
          ~default:Ir.Assignments.empty_comp in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let if_applied_grad cond c a b p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Stdlib.Option.value
          (Stdlib.Option.map
             (fun lhs ->
                Ir.Assignments.sequence
                  (let __cd_fwd1 =
                     if Tensor.is_fwd_root c
                     then Tensor.embed_forward_code c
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
                                  projections = (p.Tensor.projections);
                                  projections_debug =
                                    (p.Tensor.projections_debug)
                                })
                           ([%ocaml.error
                              "ppx_ocannl %cd: if-then-else branches have incompatible kinds (untagged expression, tensor `.grad`)"])))]))
             (Some (c.Tensor.value))) ~default:Ir.Assignments.empty_comp in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let lhs_if_untagged_tensor cond a b x =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Ir.Assignments.sequence
          [Ir.Assignments.to_comp
             ([%ocaml.error
                "ppx_ocannl %cd: the assigned-to position cannot be an expression building a new tensor"])] in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let implicit_proj_conflicting_slots =
  let open! NTDSL.O in
    fun cond ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = if cond then t1 else t2 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let if_repeated_merge cond c a b p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Stdlib.Option.value
          (Stdlib.Option.map
             (fun lhs ->
                Ir.Assignments.sequence
                  (let __cd_fwd1 =
                     if Tensor.is_fwd_root c
                     then Tensor.embed_forward_code c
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
                                  projections = (p.Tensor.projections);
                                  projections_debug =
                                    (p.Tensor.projections_debug)
                                })
                           (if cond
                            then
                              [%ocaml.error
                                "ppx_ocannl %cd: repeated .merge not allowed"]
                            else b.Tensor.value)))])) (Some (c.Tensor.value)))
          ~default:Ir.Assignments.empty_comp in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let old_quotient =
  let open! NTDSL.O in
    fun ~g ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs2 =
                ((NTDSL.number (Stdlib.Float.of_int (-1))) *. t1) /.
                  (NTDSL.O.( **. ) t2 (Stdlib.Float.of_int 2)) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs2
                   then Tensor.embed_forward_code __cd_rhs2
                   else Ir.Assignments.empty_comp in
                 [__cd_fwd1;
                 Ir.Assignments.to_comp
                   (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                      ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                      (();
                       (let __cd_operand2 =
                          Some (Ir.Assignments.Node (__cd_rhs2.Tensor.value)) in
                        let __cd_operand1 = Some (Ir.Assignments.Node g) in
                        match (__cd_operand1, __cd_operand2) with
                        | (Some rhs1, Some rhs2) ->
                            Some
                              (Ir.Assignments.Accum_op
                                 {
                                   initialize_neutral = false;
                                   accum = Ir.Ops.Add;
                                   lhs;
                                   rhs =
                                     (Binop { op = Ir.Ops.Mul; rhs1; rhs2 });
                                   projections =
                                     (lazy
                                        (let p =
                                           Stdlib.Lazy.force
                                             projections.Tensor.projections in
                                         let open Ir.Indexing in
                                           {
                                             components = (p.components);
                                             extent_syms = (p.extent_syms);
                                             lhs_dims = ((p.rhs_dims).(1));
                                             rhs_dims =
                                               [|(p.lhs_dims);([%ocaml.error
                                                                 "ppx_ocannl %cd: operand at RHS2 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                             project_lhs =
                                               ((p.project_rhs).(1));
                                             project_rhs =
                                               [|(p.project_lhs);([%ocaml.error
                                                                    "ppx_ocannl %cd: operand at RHS2 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                             debug_info =
                                               {
                                                 (p.debug_info) with
                                                 trace =
                                                   (((Stdlib.String.concat
                                                        " "
                                                        ["ppx_cd";
                                                        "Ir.Ops.Add";
                                                        "Ir.Ops.Mul"]),
                                                      (Ir.Indexing.unique_debug_id
                                                         ())) ::
                                                   ((p.debug_info).trace))
                                               }
                                           }));
                                   projections_debug =
                                     (Stdlib.(^)
                                        projections.Tensor.projections_debug
                                        " [lhs\226\134\144rhs2, rhs1\226\134\144lhs, rhs2\226\134\144rhs1/rhs2]")
                                 })
                        | _ -> None)))]))
           (Stdlib.Option.map (fun d -> d.Tensor.grad) t2.Tensor.diff))
        ~default:Ir.Assignments.empty_comp
let mixed_einsum =
  let open! NTDSL.O in
    fun ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum "i; j => ij" t1 t2 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let applied_lambda =
  let open! NTDSL.O in
    fun ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (fun x -> x *. t1) t2 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let applied_cases =
  let open! NTDSL.O in
    fun k ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (function | `A -> t1 | `B -> t2) k in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let unknown_case =
  let open! NTDSL.O in
    fun k x ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (function | `A -> t1 | `B -> x) k in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, ?). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, ?). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let nested_slots =
  let open! NTDSL.O in
    fun gate_pspace ~t ~t1 ~t3 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = gate_pspace *. (t1 *. (t3 *. t1)) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (pspace, rhs1, rhs3). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (pspace, rhs1, rhs3). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144pspace/rhs1/rhs3]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let inner_conflict =
  let open! NTDSL.O in
    fun cond x ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (if cond then t1 else x) *. t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, ?). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, ?). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let same_slot =
  let open! NTDSL.O in
    fun f ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 =
                f (((NTDSL.number (Stdlib.Float.of_int 2)) *. t1) *. t1) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let explicit_slots =
  let open! NTDSL.O in
    fun ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = t1 *. t2 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let opaque_constraint =
  let open! NTDSL.O in
    fun ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = t1 *. (t2 : Tensor.t) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let labelled =
  let open! NTDSL.O in
    fun f ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = t1 *. (f ~arg:t2 ()) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let longer =
  let open! NTDSL.O in
    fun f x ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f t1 x t2 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let nested =
  let open! NTDSL.O in
    fun f cond x ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f ~arg:(if cond then t1 else x) t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, ?). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, ?). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let constraint_only =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (t1 : Tensor.t) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let labelled_only =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = relu ~label:["d"] t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let longer_only =
  let open! NTDSL.O in
    fun f ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f 1 2 t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let plain_int =
  let open! NTDSL.O in
    fun f ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f ~k:2 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let unknown =
  let open! NTDSL.O in
    fun x ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root x
                   then Tensor.embed_forward_code x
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (x.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let scaled_unknown =
  let open! NTDSL.O in
    fun x ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.number (Stdlib.Float.of_int 2)) *. x in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let nested_unknown =
  let open! NTDSL.O in
    fun f x ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 =
                (NTDSL.number (Stdlib.Float.of_int 2)) *.
                  (f ~k:1 (x : Tensor.t)) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let escaped =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.number (Stdlib.Float.of_int 2)) *. t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let scalar =
  let open! NTDSL.O in
    fun c ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 =
                (NTDSL.number (Stdlib.Float.of_int 2)) *. (NTDSL.O.(!.) c) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|[|1|]|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|[|(Ir.Indexing.Fixed_idx 0)|]|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144scalar]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let scalar_helper =
  let open! NTDSL.O in
    fun f ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f (NTDSL.number (Stdlib.Float.of_int 2)) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|[|1|]|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|[|(Ir.Indexing.Fixed_idx 0)|]|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144scalar]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let constant_factor =
  let open! NTDSL.O in
    fun p_t ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = p_t *. t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let transpose =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum1 "ij => ji" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let contract =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum "ij; jk => ik" t1 t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let second_changes =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum "ij; ji => ij" t1 t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let computed =
  let open! NTDSL.O in
    fun spec ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum1 spec t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let named_unary =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = einsum1 "ij => ji" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let named_binary =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = einsum "ij; jk => ik" t1 t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let nested_reduction =
  let open! NTDSL.O in
    fun f ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f ~x:(einsum1 "ij => i" t1) t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let changed_row =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum1 "..a..i => ..b..i" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let preserved =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum1 "row, col => row,col" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let preserved_binary =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum "ij; ij => ij" t1 t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let named_preserved =
  let open! NTDSL.O in
    fun x ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = einsum "ij; j => ij" t1 x in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let explicit_transpose =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum1 "ij => ji" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let nested_transpose =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 =
                (NTDSL.number (Stdlib.Float.of_int 2)) *.
                  (NTDSL.O.einsum1 "ij => ji" t1) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let changed_kind =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum1 "i|j => ij" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let computed_binary =
  let open! NTDSL.O in
    fun spec ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum spec t1 t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let optional =
  let open! NTDSL.O in
    fun f ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (f ?arg:t2) t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs2, rhs1). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs2, rhs1). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs2/rhs1]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let constrained_unknown =
  let open! NTDSL.O in
    fun x ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.O.(!.) 2.) *. (x : Tensor.t) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let partial =
  let open! NTDSL.O in
    fun f x c ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = ((f x) (!. c) : Tensor.t) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let curried =
  let open! NTDSL.O in
    fun f x c ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (f x (!. c) : Tensor.t) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let partial_lifted =
  let open! NTDSL.O in
    fun f x ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (f x) (NTDSL.number (Stdlib.Float.of_int 2)) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let callback =
  let open! NTDSL.O in
    fun f ~t ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f ~map:(fun t1 -> t1) t2 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(1))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(1))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let callback_case =
  let open! NTDSL.O in
    fun f x ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f ~map:(function | Some t1 -> t1 | None -> x) x in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let qualified_unary =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.einsum1 "ij => ji" t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let qualified_binary =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum "ij; jk => ik" t1 t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let qualified_short =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.O.einsum1 "ij => ji" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let qualified_identity =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.einsum1 "ij => ij" t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let apply_helper =
  let open! NTDSL.O in
    fun f ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f @@ (NTDSL.number (Stdlib.Float.of_int 2)) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|[|1|]|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|[|(Ir.Indexing.Fixed_idx 0)|]|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144scalar]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let pipe_helper =
  let open! NTDSL.O in
    fun c f ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.O.(!.) c) |> f in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|[|1|]|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|[|(Ir.Indexing.Fixed_idx 0)|]|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144scalar]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let pipe_unknown =
  let open! NTDSL.O in
    fun x f ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 =
                (NTDSL.number (Stdlib.Float.of_int 2)) *. (x |> f) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let labelled_unary =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.cast ~spec:"ij => ji" t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let labelled_binary =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.pointmul ~spec:"ij; jk => ik" t1 t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let labelled_partial =
  let open! NTDSL.O in
    fun spec ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.cast ?spec) t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let labelled_identity =
  let open! NTDSL.O in
    fun f ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f ~spec:"ij => ij" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let labelled_unknown =
  let open! NTDSL.O in
    fun f x ~t ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = f ~spec:"ij => ji" x in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: insufficient slot filler information at RHS1 (incorporate one of: v, v1, v2, g, g1, g2, lhs, rhs, rhs1, rhs2, or a _pspace-suffixed tensor)"])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144?]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let labelled_explicit =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = NTDSL.cast ~spec:"ij => ji" t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let pipe_identity =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = t1 |> (NTDSL.O.einsum1 "ij => ij") in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let pipe_transpose =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = t1 |> (NTDSL.O.einsum1 "ij => ji") in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let apply_identity =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.O.einsum1 "ij => ij") @@ t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let curried_identity =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.einsum1 "ij => ij") t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let pipe_binary =
  let open! NTDSL.O in
    fun x ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = x |> (NTDSL.O.einsum "ij; j => ij" t1) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let pipe_contract =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = t1 |> (NTDSL.O.einsum "ij; jk => ik" t1) in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let label_first =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.einsum1 ~label:["d"]) "ij => ji" t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: cannot verify that the einsum at RHS1 preserves operand axes in order. Use a slot-named intermediate or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144einsum]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let label_first_id =
  let open! NTDSL.O in
    fun ~t ~t1 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (NTDSL.einsum1 ~label:["d"]) "ij => ij" t1 () in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims = [|((p.rhs_dims).(0))|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|((p.project_rhs).(0))|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (projections.Tensor.projections_debug)
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
let label_first_mixed =
  let open! NTDSL.O in
    fun ~t ~t1 ~t2 ~projections ->
      Stdlib.Option.value
        (Stdlib.Option.map
           (fun lhs ->
              let __cd_rhs1 = (einsum1 ~x:t2) "ij => ij" t1 in
              Ir.Assignments.sequence
                (let __cd_fwd1 =
                   if Tensor.is_fwd_root __cd_rhs1
                   then Tensor.embed_forward_code __cd_rhs1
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
                                  (lazy
                                     (let p =
                                        Stdlib.Lazy.force
                                          projections.Tensor.projections in
                                      let open Ir.Indexing in
                                        {
                                          components = (p.components);
                                          extent_syms = (p.extent_syms);
                                          lhs_dims = (p.lhs_dims);
                                          rhs_dims =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          project_lhs = (p.project_lhs);
                                          project_rhs =
                                            [|([%ocaml.error
                                                 "ppx_ocannl %cd: operand at RHS1 needs one projection but has conflicting slots (rhs1, rhs2). Compute a part into a slot-named intermediate (e.g. { part_rhs1 } =: ...), keep operands separate (e.g. mul3), or pass ~projections explicitly."])|];
                                          debug_info =
                                            {
                                              (p.debug_info) with
                                              trace =
                                                (((Stdlib.String.concat " "
                                                     ["ppx_cd"; "=:"; "id"]),
                                                   (Ir.Indexing.unique_debug_id
                                                      ())) ::
                                                ((p.debug_info).trace))
                                            }
                                        }));
                                projections_debug =
                                  (Stdlib.(^)
                                     projections.Tensor.projections_debug
                                     " [rhs1\226\134\144rhs1/rhs2]")
                              })
                         (Some (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))))]))
           (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp
