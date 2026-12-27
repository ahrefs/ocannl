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
              let __cd_rhs1 = einsum "i; j => ij" t1 t2 in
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
