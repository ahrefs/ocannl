open Ocannl.Operation.DSL_modules
let if_value_vs_grad_raw cond a b =
  let r = (NTDSL.term ~label:["r"] ?fetch_op:None) () in
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        let __cd_rhs2 = NTDSL.number (Float.of_int 0) in
        Ir.Assignments.sequence
          (let __cd_fwd1 =
             Ir.Assignments.comp
               ~embedded:(Base.Set.singleton (module Ir.Tnode) r.Tensor.value)
               Ir.Assignments.Noop in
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
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      [__cd_fwd1;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: if-then-else branches have incompatible kinds (tensor `.value`, tensor `.grad`)"])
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
let match_value_vs_grad k a b =
  let r = (NTDSL.term ~label:["r"] ?fetch_op:None) () in
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        let __cd_rhs2 = NTDSL.number (Float.of_int 0) in
        Ir.Assignments.sequence
          (let __cd_fwd1 =
             Ir.Assignments.comp
               ~embedded:(Base.Set.singleton (module Ir.Tnode) r.Tensor.value)
               Ir.Assignments.Noop in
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
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      [__cd_fwd1;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: if-then-else branches have incompatible kinds (tensor, array)"])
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
let if_untagged_vs_array cond c a p =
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
                      [__cd_fwd1;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: if-then-else branches have incompatible kinds (untagged expression, array)"])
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
let if_value_vs_untagged cond a b =
  let r = (NTDSL.term ~label:["r"] ?fetch_op:None) () in
  let _r =
    let open! NTDSL.O in
      let uncommented_comp =
        let __cd_rhs2 = NTDSL.number (Float.of_int 0) in
        Ir.Assignments.sequence
          (let __cd_fwd1 =
             Ir.Assignments.comp
               ~embedded:(Base.Set.singleton (module Ir.Tnode) r.Tensor.value)
               Ir.Assignments.Noop in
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
        (Option.value ~default:Ir.Assignments.empty_comp) @@
          (Option.map (Some (c.Tensor.value))
             ~f:(fun lhs ->
                   Ir.Assignments.sequence
                     (let __cd_fwd1 =
                        if Tensor.is_fwd_root c
                        then Tensor.embed_forward_code c
                        else Ir.Assignments.empty_comp in
                      [__cd_fwd1;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: match branches have incompatible kinds (tensor `.value`, array)"])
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
let if_code_vs_value cond c a b x p =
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
                      [__cd_fwd1;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: if-then-else branches have incompatible kinds (code, tensor `.value`)"])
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
let if_comment_non_code cond c a b p =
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
                      [__cd_fwd1;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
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
                                 Option.map b.Tensor.diff
                                   ~f:(fun d -> d.Tensor.grad))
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
let if_applied_grad cond c a b p =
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
                      [__cd_fwd1;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              ([%ocaml.error
                                 "ppx_ocannl %cd: if-then-else branches have incompatible kinds (untagged expression, tensor `.grad`)"])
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
      (Option.value ~default:Ir.Assignments.empty_comp) @@
        (Option.map (Some (t.Tensor.value))
           ~f:(fun lhs ->
                 let __cd_rhs1 = if cond then t1 else t2 in
                 Ir.Assignments.sequence
                   (let __cd_fwd1 =
                      if Tensor.is_fwd_root __cd_rhs1
                      then Tensor.embed_forward_code __cd_rhs1
                      else Ir.Assignments.empty_comp in
                    [__cd_fwd1;
                    Ir.Assignments.to_comp
                      (Option.value_map ~default:Ir.Assignments.Noop
                         ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                         (();
                          Option.map
                            (Some
                               (Ir.Assignments.Node (__cd_rhs1.Tensor.value)))
                            ~f:(fun rhs ->
                                  Ir.Assignments.Accum_op
                                    {
                                      initialize_neutral = false;
                                      accum = Ir.Ops.Arg2;
                                      lhs;
                                      rhs =
                                        (Unop { op = Ir.Ops.Identity; rhs });
                                      projections =
                                        (lazy
                                           (let p =
                                              Lazy.force
                                                projections.Tensor.projections in
                                            let open Ir.Indexing in
                                              {
                                                components = (p.components);
                                                extent_syms = (p.extent_syms);
                                                lhs_dims = (p.lhs_dims);
                                                rhs_dims =
                                                  [|([%ocaml.error
                                                       "ppx_ocannl %cd: branches at RHS1 have conflicting projection slots (rhs1, rhs2); pass ~projections explicitly or use branches with the same slot"])|];
                                                project_lhs = (p.project_lhs);
                                                project_rhs =
                                                  [|([%ocaml.error
                                                       "ppx_ocannl %cd: branches at RHS1 have conflicting projection slots (rhs1, rhs2); pass ~projections explicitly or use branches with the same slot"])|];
                                                debug_info =
                                                  {
                                                    (p.debug_info) with
                                                    trace =
                                                      ((("ppx_cd " ^
                                                           ("=:" ^
                                                              (" " ^ "id"))),
                                                         (Ir.Indexing.unique_debug_id
                                                            ())) ::
                                                      ((p.debug_info).trace))
                                                  }
                                              }));
                                      projections_debug =
                                        (projections.Tensor.projections_debug
                                           ^ " [rhs1\226\134\144rhs1/rhs2]")
                                    })))])))
let if_repeated_merge cond c a b p =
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
                      [__cd_fwd1;
                      Ir.Assignments.to_comp
                        (Option.value_map ~default:Ir.Assignments.Noop
                           ~f:(fun leaf -> Ir.Assignments.Leaf leaf)
                           (();
                            Option.map
                              (if cond
                               then
                                 [%ocaml.error
                                   "ppx_ocannl %cd: repeated .merge not allowed"]
                               else b.Tensor.value)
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
