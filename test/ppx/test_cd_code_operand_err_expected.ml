open Ocannl.Operation.DSL_modules
let rhs_plain_assignment c a x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs_ ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        (Option.value ~default:Ir.Assignments.empty_comp) @@
                          (Option.map (Some (a.Tensor.value))
                             ~f:(fun lhs ->
                                   Ir.Assignments.sequence
                                     (let __cd_fwd1 =
                                        if Tensor.is_fwd_root a
                                        then Tensor.embed_forward_code a
                                        else Ir.Assignments.empty_comp in
                                      let __cd_fwd2 =
                                        if Tensor.is_fwd_root x
                                        then Tensor.embed_forward_code x
                                        else Ir.Assignments.empty_comp in
                                      [__cd_fwd1;
                                      __cd_fwd2;
                                      Ir.Assignments.to_comp
                                        (Option.value_map
                                           ~default:Ir.Assignments.Noop
                                           ~f:(fun leaf ->
                                                 Ir.Assignments.Leaf leaf)
                                           (();
                                            Option.map
                                              (Some
                                                 (Ir.Assignments.Node
                                                    (x.Tensor.value)))
                                              ~f:(fun rhs ->
                                                    Ir.Assignments.Accum_op
                                                      {
                                                        initialize_neutral =
                                                          false;
                                                        accum = Ir.Ops.Arg2;
                                                        lhs;
                                                        rhs =
                                                          (Unop
                                                             {
                                                               op =
                                                                 Ir.Ops.Identity;
                                                               rhs
                                                             });
                                                        projections =
                                                          (p.Tensor.projections);
                                                        projections_debug =
                                                          (p.Tensor.projections_debug)
                                                      })))]))) in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: code cannot be used as an assignment operand; assign to the target in an earlier statement, then reference that target"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs = lhs_;
                                        rhs =
                                          (Unop { op = Ir.Ops.Identity; rhs });
                                        projections = (p.Tensor.projections);
                                        projections_debug =
                                          (p.Tensor.projections_debug)
                                      })))]))) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let lhs_plain_assignment a x y p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map
             ([%ocaml.error
                "ppx_ocannl %cd: code cannot be used as an assignment operand; assign to the target in an earlier statement, then reference that target"])
             ~f:(fun lhs_ ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        (Option.value ~default:Ir.Assignments.empty_comp) @@
                          (Option.map (Some (a.Tensor.value))
                             ~f:(fun lhs ->
                                   Ir.Assignments.sequence
                                     (let __cd_fwd1 =
                                        if Tensor.is_fwd_root a
                                        then Tensor.embed_forward_code a
                                        else Ir.Assignments.empty_comp in
                                      let __cd_fwd2 =
                                        if Tensor.is_fwd_root x
                                        then Tensor.embed_forward_code x
                                        else Ir.Assignments.empty_comp in
                                      [__cd_fwd1;
                                      __cd_fwd2;
                                      Ir.Assignments.to_comp
                                        (Option.value_map
                                           ~default:Ir.Assignments.Noop
                                           ~f:(fun leaf ->
                                                 Ir.Assignments.Leaf leaf)
                                           (();
                                            Option.map
                                              (Some
                                                 (Ir.Assignments.Node
                                                    (x.Tensor.value)))
                                              ~f:(fun rhs ->
                                                    Ir.Assignments.Accum_op
                                                      {
                                                        initialize_neutral =
                                                          false;
                                                        accum = Ir.Ops.Arg2;
                                                        lhs;
                                                        rhs =
                                                          (Unop
                                                             {
                                                               op =
                                                                 Ir.Ops.Identity;
                                                               rhs
                                                             });
                                                        projections =
                                                          (p.Tensor.projections);
                                                        projections_debug =
                                                          (p.Tensor.projections_debug)
                                                      })))]))) in
                      let __cd_fwd_2 =
                        if Tensor.is_fwd_root y
                        then Tensor.embed_forward_code y
                        else Ir.Assignments.empty_comp in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              (Some (Ir.Assignments.Node (y.Tensor.value)))
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs = lhs_;
                                        rhs =
                                          (Unop { op = Ir.Ops.Identity; rhs });
                                        projections = (p.Tensor.projections);
                                        projections_debug =
                                          (p.Tensor.projections_debug)
                                      })))]))) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let rhs_sequence c a b x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs_ ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        Ir.Assignments.sequence
                          (let __cd_stmt1 =
                             (Option.value ~default:Ir.Assignments.empty_comp)
                               @@
                               (Option.map (Some (a.Tensor.value))
                                  ~f:(fun lhs ->
                                        Ir.Assignments.sequence
                                          (let __cd_fwd1 =
                                             if Tensor.is_fwd_root a
                                             then Tensor.embed_forward_code a
                                             else Ir.Assignments.empty_comp in
                                           let __cd_fwd2 =
                                             if Tensor.is_fwd_root x
                                             then Tensor.embed_forward_code x
                                             else Ir.Assignments.empty_comp in
                                           [__cd_fwd1;
                                           __cd_fwd2;
                                           Ir.Assignments.to_comp
                                             (Option.value_map
                                                ~default:Ir.Assignments.Noop
                                                ~f:(fun leaf ->
                                                      Ir.Assignments.Leaf
                                                        leaf)
                                                (();
                                                 Option.map
                                                   (Some
                                                      (Ir.Assignments.Node
                                                         (x.Tensor.value)))
                                                   ~f:(fun rhs ->
                                                         Ir.Assignments.Accum_op
                                                           {
                                                             initialize_neutral
                                                               = false;
                                                             accum =
                                                               Ir.Ops.Arg2;
                                                             lhs;
                                                             rhs =
                                                               (Unop
                                                                  {
                                                                    op =
                                                                    Ir.Ops.Identity;
                                                                    rhs
                                                                  });
                                                             projections =
                                                               (p.Tensor.projections);
                                                             projections_debug
                                                               =
                                                               (p.Tensor.projections_debug)
                                                           })))]))) in
                           [__cd_stmt1;
                           (Option.value ~default:Ir.Assignments.empty_comp)
                             @@
                             (Option.map (Some (b.Tensor.value))
                                ~f:(fun lhs ->
                                      Ir.Assignments.sequence
                                        (let __cd_fwd1 =
                                           if Tensor.is_fwd_root b
                                           then Tensor.embed_forward_code b
                                           else Ir.Assignments.empty_comp in
                                         let __cd_fwd2 =
                                           if Tensor.is_fwd_root a
                                           then Tensor.embed_forward_code a
                                           else Ir.Assignments.empty_comp in
                                         [__cd_fwd1;
                                         __cd_fwd2;
                                         Ir.Assignments.to_comp
                                           (Option.value_map
                                              ~default:Ir.Assignments.Noop
                                              ~f:(fun leaf ->
                                                    Ir.Assignments.Leaf leaf)
                                              (();
                                               Option.map
                                                 (Some
                                                    (Ir.Assignments.Node
                                                       (a.Tensor.value)))
                                                 ~f:(fun rhs ->
                                                       Ir.Assignments.Accum_op
                                                         {
                                                           initialize_neutral
                                                             = false;
                                                           accum =
                                                             Ir.Ops.Arg2;
                                                           lhs;
                                                           rhs =
                                                             (Unop
                                                                {
                                                                  op =
                                                                    Ir.Ops.Identity;
                                                                  rhs
                                                                });
                                                           projections =
                                                             (p.Tensor.projections);
                                                           projections_debug
                                                             =
                                                             (p.Tensor.projections_debug)
                                                         })))])))]) in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: code cannot be used as an assignment operand; assign to the target in an earlier statement, then reference that target"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs = lhs_;
                                        rhs =
                                          (Unop { op = Ir.Ops.Identity; rhs });
                                        projections = (p.Tensor.projections);
                                        projections_debug =
                                          (p.Tensor.projections_debug)
                                      })))]))) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let lhs_sequence a b x y p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map
             ([%ocaml.error
                "ppx_ocannl %cd: code cannot be used as an assignment operand; assign to the target in an earlier statement, then reference that target"])
             ~f:(fun lhs_ ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        Ir.Assignments.sequence
                          (let __cd_stmt1 =
                             (Option.value ~default:Ir.Assignments.empty_comp)
                               @@
                               (Option.map (Some (a.Tensor.value))
                                  ~f:(fun lhs ->
                                        Ir.Assignments.sequence
                                          (let __cd_fwd1 =
                                             if Tensor.is_fwd_root a
                                             then Tensor.embed_forward_code a
                                             else Ir.Assignments.empty_comp in
                                           let __cd_fwd2 =
                                             if Tensor.is_fwd_root x
                                             then Tensor.embed_forward_code x
                                             else Ir.Assignments.empty_comp in
                                           [__cd_fwd1;
                                           __cd_fwd2;
                                           Ir.Assignments.to_comp
                                             (Option.value_map
                                                ~default:Ir.Assignments.Noop
                                                ~f:(fun leaf ->
                                                      Ir.Assignments.Leaf
                                                        leaf)
                                                (();
                                                 Option.map
                                                   (Some
                                                      (Ir.Assignments.Node
                                                         (x.Tensor.value)))
                                                   ~f:(fun rhs ->
                                                         Ir.Assignments.Accum_op
                                                           {
                                                             initialize_neutral
                                                               = false;
                                                             accum =
                                                               Ir.Ops.Arg2;
                                                             lhs;
                                                             rhs =
                                                               (Unop
                                                                  {
                                                                    op =
                                                                    Ir.Ops.Identity;
                                                                    rhs
                                                                  });
                                                             projections =
                                                               (p.Tensor.projections);
                                                             projections_debug
                                                               =
                                                               (p.Tensor.projections_debug)
                                                           })))]))) in
                           [__cd_stmt1;
                           (Option.value ~default:Ir.Assignments.empty_comp)
                             @@
                             (Option.map (Some (b.Tensor.value))
                                ~f:(fun lhs ->
                                      Ir.Assignments.sequence
                                        (let __cd_fwd1 =
                                           if Tensor.is_fwd_root b
                                           then Tensor.embed_forward_code b
                                           else Ir.Assignments.empty_comp in
                                         let __cd_fwd2 =
                                           if Tensor.is_fwd_root a
                                           then Tensor.embed_forward_code a
                                           else Ir.Assignments.empty_comp in
                                         [__cd_fwd1;
                                         __cd_fwd2;
                                         Ir.Assignments.to_comp
                                           (Option.value_map
                                              ~default:Ir.Assignments.Noop
                                              ~f:(fun leaf ->
                                                    Ir.Assignments.Leaf leaf)
                                              (();
                                               Option.map
                                                 (Some
                                                    (Ir.Assignments.Node
                                                       (a.Tensor.value)))
                                                 ~f:(fun rhs ->
                                                       Ir.Assignments.Accum_op
                                                         {
                                                           initialize_neutral
                                                             = false;
                                                           accum =
                                                             Ir.Ops.Arg2;
                                                           lhs;
                                                           rhs =
                                                             (Unop
                                                                {
                                                                  op =
                                                                    Ir.Ops.Identity;
                                                                  rhs
                                                                });
                                                           projections =
                                                             (p.Tensor.projections);
                                                           projections_debug
                                                             =
                                                             (p.Tensor.projections_debug)
                                                         })))])))]) in
                      let __cd_fwd_2 =
                        if Tensor.is_fwd_root y
                        then Tensor.embed_forward_code y
                        else Ir.Assignments.empty_comp in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              (Some (Ir.Assignments.Node (y.Tensor.value)))
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs = lhs_;
                                        rhs =
                                          (Unop { op = Ir.Ops.Identity; rhs });
                                        projections = (p.Tensor.projections);
                                        projections_debug =
                                          (p.Tensor.projections_debug)
                                      })))]))) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let rhs_if_code_branches cond c a b x y p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs_ ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        if cond
                        then
                          (Option.value ~default:Ir.Assignments.empty_comp)
                            @@
                            (Option.map (Some (a.Tensor.value))
                               ~f:(fun lhs ->
                                     Ir.Assignments.sequence
                                       (let __cd_fwd1 =
                                          if Tensor.is_fwd_root a
                                          then Tensor.embed_forward_code a
                                          else Ir.Assignments.empty_comp in
                                        let __cd_fwd2 =
                                          if Tensor.is_fwd_root x
                                          then Tensor.embed_forward_code x
                                          else Ir.Assignments.empty_comp in
                                        [__cd_fwd1;
                                        __cd_fwd2;
                                        Ir.Assignments.to_comp
                                          (Option.value_map
                                             ~default:Ir.Assignments.Noop
                                             ~f:(fun leaf ->
                                                   Ir.Assignments.Leaf leaf)
                                             (();
                                              Option.map
                                                (Some
                                                   (Ir.Assignments.Node
                                                      (x.Tensor.value)))
                                                ~f:(fun rhs ->
                                                      Ir.Assignments.Accum_op
                                                        {
                                                          initialize_neutral
                                                            = false;
                                                          accum = Ir.Ops.Arg2;
                                                          lhs;
                                                          rhs =
                                                            (Unop
                                                               {
                                                                 op =
                                                                   Ir.Ops.Identity;
                                                                 rhs
                                                               });
                                                          projections =
                                                            (p.Tensor.projections);
                                                          projections_debug =
                                                            (p.Tensor.projections_debug)
                                                        })))])))
                        else
                          (Option.value ~default:Ir.Assignments.empty_comp)
                            @@
                            (Option.map (Some (b.Tensor.value))
                               ~f:(fun lhs ->
                                     Ir.Assignments.sequence
                                       (let __cd_fwd1 =
                                          if Tensor.is_fwd_root b
                                          then Tensor.embed_forward_code b
                                          else Ir.Assignments.empty_comp in
                                        let __cd_fwd2 =
                                          if Tensor.is_fwd_root y
                                          then Tensor.embed_forward_code y
                                          else Ir.Assignments.empty_comp in
                                        [__cd_fwd1;
                                        __cd_fwd2;
                                        Ir.Assignments.to_comp
                                          (Option.value_map
                                             ~default:Ir.Assignments.Noop
                                             ~f:(fun leaf ->
                                                   Ir.Assignments.Leaf leaf)
                                             (();
                                              Option.map
                                                (Some
                                                   (Ir.Assignments.Node
                                                      (y.Tensor.value)))
                                                ~f:(fun rhs ->
                                                      Ir.Assignments.Accum_op
                                                        {
                                                          initialize_neutral
                                                            = false;
                                                          accum = Ir.Ops.Arg2;
                                                          lhs;
                                                          rhs =
                                                            (Unop
                                                               {
                                                                 op =
                                                                   Ir.Ops.Identity;
                                                                 rhs
                                                               });
                                                          projections =
                                                            (p.Tensor.projections);
                                                          projections_debug =
                                                            (p.Tensor.projections_debug)
                                                        })))]))) in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: code cannot be used as an assignment operand; assign to the target in an earlier statement, then reference that target"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs = lhs_;
                                        rhs =
                                          (Unop { op = Ir.Ops.Identity; rhs });
                                        projections = (p.Tensor.projections);
                                        projections_debug =
                                          (p.Tensor.projections_debug)
                                      })))]))) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let lhs_if_code_branches cond a b x y z p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map
             ([%ocaml.error
                "ppx_ocannl %cd: code cannot be used as an assignment operand; assign to the target in an earlier statement, then reference that target"])
             ~f:(fun lhs_ ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if cond
                        then
                          (Option.value ~default:Ir.Assignments.empty_comp)
                            @@
                            (Option.map (Some (a.Tensor.value))
                               ~f:(fun lhs ->
                                     Ir.Assignments.sequence
                                       (let __cd_fwd1 =
                                          if Tensor.is_fwd_root a
                                          then Tensor.embed_forward_code a
                                          else Ir.Assignments.empty_comp in
                                        let __cd_fwd2 =
                                          if Tensor.is_fwd_root x
                                          then Tensor.embed_forward_code x
                                          else Ir.Assignments.empty_comp in
                                        [__cd_fwd1;
                                        __cd_fwd2;
                                        Ir.Assignments.to_comp
                                          (Option.value_map
                                             ~default:Ir.Assignments.Noop
                                             ~f:(fun leaf ->
                                                   Ir.Assignments.Leaf leaf)
                                             (();
                                              Option.map
                                                (Some
                                                   (Ir.Assignments.Node
                                                      (x.Tensor.value)))
                                                ~f:(fun rhs ->
                                                      Ir.Assignments.Accum_op
                                                        {
                                                          initialize_neutral
                                                            = false;
                                                          accum = Ir.Ops.Arg2;
                                                          lhs;
                                                          rhs =
                                                            (Unop
                                                               {
                                                                 op =
                                                                   Ir.Ops.Identity;
                                                                 rhs
                                                               });
                                                          projections =
                                                            (p.Tensor.projections);
                                                          projections_debug =
                                                            (p.Tensor.projections_debug)
                                                        })))])))
                        else
                          (Option.value ~default:Ir.Assignments.empty_comp)
                            @@
                            (Option.map (Some (b.Tensor.value))
                               ~f:(fun lhs ->
                                     Ir.Assignments.sequence
                                       (let __cd_fwd1 =
                                          if Tensor.is_fwd_root b
                                          then Tensor.embed_forward_code b
                                          else Ir.Assignments.empty_comp in
                                        let __cd_fwd2 =
                                          if Tensor.is_fwd_root y
                                          then Tensor.embed_forward_code y
                                          else Ir.Assignments.empty_comp in
                                        [__cd_fwd1;
                                        __cd_fwd2;
                                        Ir.Assignments.to_comp
                                          (Option.value_map
                                             ~default:Ir.Assignments.Noop
                                             ~f:(fun leaf ->
                                                   Ir.Assignments.Leaf leaf)
                                             (();
                                              Option.map
                                                (Some
                                                   (Ir.Assignments.Node
                                                      (y.Tensor.value)))
                                                ~f:(fun rhs ->
                                                      Ir.Assignments.Accum_op
                                                        {
                                                          initialize_neutral
                                                            = false;
                                                          accum = Ir.Ops.Arg2;
                                                          lhs;
                                                          rhs =
                                                            (Unop
                                                               {
                                                                 op =
                                                                   Ir.Ops.Identity;
                                                                 rhs
                                                               });
                                                          projections =
                                                            (p.Tensor.projections);
                                                          projections_debug =
                                                            (p.Tensor.projections_debug)
                                                        })))]))) in
                      let __cd_fwd_2 =
                        if Tensor.is_fwd_root z
                        then Tensor.embed_forward_code z
                        else Ir.Assignments.empty_comp in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              (Some (Ir.Assignments.Node (z.Tensor.value)))
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs = lhs_;
                                        rhs =
                                          (Unop { op = Ir.Ops.Identity; rhs });
                                        projections = (p.Tensor.projections);
                                        projections_debug =
                                          (p.Tensor.projections_debug)
                                      })))]))) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let rhs_raw_plain_assignment c a x =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Ir.Assignments.sequence
          (let __cd_fwd_1 =
             if Tensor.is_fwd_root c
             then Tensor.embed_forward_code c
             else Ir.Assignments.empty_comp in
           let __cd_fwd_2 =
             Ir.Assignments.sequence
               (let __cd_fwd1 =
                  if Tensor.is_fwd_root a
                  then Tensor.embed_forward_code a
                  else Ir.Assignments.empty_comp in
                let __cd_fwd2 =
                  if Tensor.is_fwd_root x
                  then Tensor.embed_forward_code x
                  else Ir.Assignments.empty_comp in
                [__cd_fwd1;
                __cd_fwd2;
                Ir.Assignments.to_comp
                  (Tensor.raw_accum ~initialize_neutral:false
                     ~accum:Ir.Ops.Arg2 ~t:a ~lhs_is_grad:false
                     ~shape_logic:(Shape.Transpose
                                     (Shape.Pointwise_un, (x.Tensor.shape)))
                     ~rhs:(Ir.Assignments.Unop
                             {
                               op = Ir.Ops.Identity;
                               rhs =
                                 (Tensor.buffer_of ~is_grad:false
                                    ~is_merge:false x)
                             }))]) in
           [__cd_fwd_1;
           __cd_fwd_2;
           Ir.Assignments.to_comp
             (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                ~t:c ~lhs_is_grad:false
                ~shape_logic:(Shape.Transpose
                                (Shape.Pointwise_un,
                                  (([%ocaml.error
                                      "ppx_ocannl %cd: code cannot be used as an assignment operand; assign to the target in an earlier statement, then reference that target"]).Tensor.shape)))
                ~rhs:(Ir.Assignments.Unop
                        {
                          op = Ir.Ops.Identity;
                          rhs =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               ([%ocaml.error
                                  "ppx_ocannl %cd: code cannot be used as an assignment operand; assign to the target in an earlier statement, then reference that target"]))
                        }))]) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
let sequenced_then_referenced c a x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        Ir.Assignments.sequence
          (let __cd_stmt1 =
             (Option.value ~default:Ir.Assignments.empty_comp) @@
               (Option.map (Some (a.Tensor.value))
                  ~f:(fun lhs ->
                        Ir.Assignments.sequence
                          (let __cd_fwd1 =
                             if Tensor.is_fwd_root a
                             then Tensor.embed_forward_code a
                             else Ir.Assignments.empty_comp in
                           let __cd_fwd2 =
                             if Tensor.is_fwd_root x
                             then Tensor.embed_forward_code x
                             else Ir.Assignments.empty_comp in
                           [__cd_fwd1;
                           __cd_fwd2;
                           Ir.Assignments.to_comp
                             (Option.value_map ~default:Ir.Assignments.Noop
                                ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                                (();
                                 Option.map
                                   (Some
                                      (Ir.Assignments.Node (x.Tensor.value)))
                                   ~f:(fun rhs ->
                                         Ir.Assignments.Accum_op
                                           {
                                             initialize_neutral = false;
                                             accum = Ir.Ops.Arg2;
                                             lhs;
                                             rhs =
                                               (Unop
                                                  { op = Ir.Ops.Identity; rhs
                                                  });
                                             projections =
                                               (p.Tensor.projections);
                                             projections_debug =
                                               (p.Tensor.projections_debug)
                                           })))]))) in
           [__cd_stmt1;
           (Option.value ~default:Ir.Assignments.empty_comp) @@
             (Option.map (Some (c.Tensor.value))
                ~f:(fun lhs ->
                      Ir.Assignments.sequence
                        (let __cd_fwd1 =
                           if Tensor.is_fwd_root c
                           then Tensor.embed_forward_code c
                           else Ir.Assignments.empty_comp in
                         let __cd_fwd2 =
                           if Tensor.is_fwd_root a
                           then Tensor.embed_forward_code a
                           else Ir.Assignments.empty_comp in
                         [__cd_fwd1;
                         __cd_fwd2;
                         Ir.Assignments.to_comp
                           (Option.value_map ~default:Ir.Assignments.Noop
                              ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                              (();
                               Option.map
                                 (Some (Ir.Assignments.Node (a.Tensor.value)))
                                 ~f:(fun rhs ->
                                       Ir.Assignments.Accum_op
                                         {
                                           initialize_neutral = false;
                                           accum = Ir.Ops.Arg2;
                                           lhs;
                                           rhs =
                                             (Unop
                                                { op = Ir.Ops.Identity; rhs });
                                           projections =
                                             (p.Tensor.projections);
                                           projections_debug =
                                             (p.Tensor.projections_debug)
                                         })))])))]) in
      {
        uncommented_comp with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("_r", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  _r
