open Ocannl.Operation.DSL_modules
let if_two_code_branches cond c a b x y p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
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
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let if_unknown_and_code cond c prev b y p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        if cond
                        then prev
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
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let match_code_branches cond c a b x y p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        match cond with
                        | true ->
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
                                                          })))])))
                        | false ->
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
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let sequence_forwarding_last c a b x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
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
                              (Option.map (Some (b.Tensor.value))
                                 ~f:(fun tn -> Ir.Assignments.Node tn))
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let sequence_without_last_lead_array c a x t p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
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
                           [__cd_stmt1; Tensor.consume_forward_code t]) in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let one_armed_if_forwarding cond c a x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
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
                        else Ir.Assignments.empty_comp in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              (Option.map (Some (a.Tensor.value))
                                 ~f:(fun tn -> Ir.Assignments.Node tn))
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let one_armed_if_without_lead_array cond c t p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd2 =
                        if cond
                        then Tensor.consume_forward_code t
                        else Ir.Assignments.empty_comp in
                      [__cd_fwd1;
                      __cd_fwd2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let power_over_code_re_coded c a x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        Tensor.consume_forward_code
                          (NTDSL.O.( **. )
                             ((Option.value
                                 ~default:Ir.Assignments.empty_comp)
                                @@
                                (Option.map (Some (a.Tensor.value))
                                   ~f:(fun lhs ->
                                         Ir.Assignments.sequence
                                           (let __cd_fwd1 =
                                              if Tensor.is_fwd_root a
                                              then
                                                Tensor.embed_forward_code a
                                              else Ir.Assignments.empty_comp in
                                            let __cd_fwd2 =
                                              if Tensor.is_fwd_root x
                                              then
                                                Tensor.embed_forward_code x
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
                                                            })))]))))
                             (Float.of_int 2)) in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let local_open_clears_lead_array c x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        let open! M in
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
                                                        })))]))) in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let local_module_clears_lead_array c x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        let module M = N in
                          (Option.value ~default:Ir.Assignments.empty_comp)
                            @@
                            (Option.map (Some (M.a.Tensor.value))
                               ~f:(fun lhs ->
                                     Ir.Assignments.sequence
                                       (let __cd_fwd1 =
                                          if Tensor.is_fwd_root M.a
                                          then Tensor.embed_forward_code M.a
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
                                                        })))]))) in
                      [__cd_fwd_1;
                      __cd_fwd_2;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let conditional_array_lhs_clears_lead_array pick c t1 t2 x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        (Option.value ~default:Ir.Assignments.empty_comp) @@
                          (Option.map
                             (Some
                                (if pick ()
                                 then t1.Tensor.value
                                 else t2.Tensor.value))
                             ~f:(fun lhs ->
                                   Ir.Assignments.sequence
                                     (let __cd_fwd1 =
                                        if Tensor.is_fwd_root x
                                        then Tensor.embed_forward_code x
                                        else Ir.Assignments.empty_comp in
                                      [__cd_fwd1;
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
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let match_array_lhs_clears_lead_array pick c t1 t2 x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        (Option.value ~default:Ir.Assignments.empty_comp) @@
                          (Option.map
                             (Some
                                (match pick () with
                                 | true -> t1.Tensor.value
                                 | false -> t2.Tensor.value))
                             ~f:(fun lhs ->
                                   Ir.Assignments.sequence
                                     (let __cd_fwd1 =
                                        if Tensor.is_fwd_root x
                                        then Tensor.embed_forward_code x
                                        else Ir.Assignments.empty_comp in
                                      [__cd_fwd1;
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
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let conditional_grad_lhs_clears_lead_array pick c t1 t2 x p =
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        (Option.value ~default:Ir.Assignments.empty_comp) @@
                          (Option.map
                             (if pick ()
                              then
                                Option.map t1.Tensor.diff
                                  ~f:(fun d -> d.Tensor.grad)
                              else
                                Option.map t2.Tensor.diff
                                  ~f:(fun d -> d.Tensor.grad))
                             ~f:(fun lhs ->
                                   Ir.Assignments.sequence
                                     (let __cd_fwd1 =
                                        if Tensor.is_fwd_root x
                                        then Tensor.embed_forward_code x
                                        else Ir.Assignments.empty_comp in
                                      [__cd_fwd1;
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
                                 "ppx_ocannl %cd: could not determine a lead array of provided code"])
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
let static_array_and_grad_lhs_forward c t1 a x p =
  let _r1 =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        (Option.value ~default:Ir.Assignments.empty_comp) @@
                          (Option.map (Some (t1.Tensor.value))
                             ~f:(fun lhs ->
                                   Ir.Assignments.sequence
                                     (let __cd_fwd1 =
                                        if Tensor.is_fwd_root x
                                        then Tensor.embed_forward_code x
                                        else Ir.Assignments.empty_comp in
                                      [__cd_fwd1;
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
                              (Option.map (Some (t1.Tensor.value))
                                 ~f:(fun tn -> Ir.Assignments.Node tn))
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
             ("_r1", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  let _r2 =
    let open! NTDSL.O in
      let uncommented_comp =
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd_1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      let __cd_fwd_2 =
                        (Option.value ~default:Ir.Assignments.empty_comp) @@
                          (Option.map
                             (Option.map a.Tensor.diff
                                ~f:(fun d -> d.Tensor.grad))
                             ~f:(fun lhs ->
                                   Ir.Assignments.sequence
                                     (let __cd_fwd1 =
                                        if Tensor.is_fwd_root x
                                        then Tensor.embed_forward_code x
                                        else Ir.Assignments.empty_comp in
                                      [__cd_fwd1;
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
                              (Option.map
                                 (Option.map a.Tensor.diff
                                    ~f:(fun d -> d.Tensor.grad))
                                 ~f:(fun tn -> Ir.Assignments.Node tn))
                              ~f:(fun rhs ->
                                    Ir.Assignments.Accum_op
                                      {
                                        initialize_neutral = false;
                                        accum = Ir.Ops.Arg2;
                                        lhs;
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
             ("_r2", (uncommented_comp.Ir.Assignments.asgns)))
      } in
  (_r1, _r2)
