open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Option = struct  end
module Float = struct  end
module List = struct  end
module Lazy = struct  end
module String = struct  end
let (@) () () = ()
let (^) () () = ()
let (@@) () () = ()
let raise () = ()
let _ = ((@), (^), (@@), raise)
let _projected t1 t2 t3 =
  let work_pspace =
    (NTDSL.term
       ~node_label:(Ir.Tnode.Label.cons "work_pspace"
                      (t1.Tensor.value).Ir.Tnode.label) ?fetch_op:None) () in
  let build =
    let open! NTDSL.O in
      fun ~t ~projections ->
        Ir.Assignments.sequence
          (let __cd_stmt___1 =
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
                                       rhs =
                                         (Unop { op = Ir.Ops.Identity; rhs });
                                       projections =
                                         (projections.Tensor.projections);
                                       projections_debug =
                                         (projections.Tensor.projections_debug)
                                     })
                                (Some (Ir.Assignments.Node (t1.Tensor.value)))))]))
                  (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
           [__cd_stmt___1;
           Ir.Assignments.sequence
             (let __cd_stmt__1 =
                Stdlib.Option.value
                  (Stdlib.Option.map
                     (fun lhs ->
                        Ir.Assignments.sequence
                          (let __cd_fwd1 =
                             Ir.Assignments.embed_node
                               work_pspace.Tensor.value in
                           [__cd_fwd1;
                           Ir.Assignments.to_comp
                             (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                                ~some:(fun leaf -> Ir.Assignments.Leaf leaf)
                                (Shape.infer_equal work_pspace.Tensor.shape
                                   (Stdlib.Lazy.force
                                      projections.Tensor.product_shape);
                                 Stdlib.Option.map
                                   (fun rhs ->
                                      Ir.Assignments.Accum_op
                                        {
                                          initialize_neutral = false;
                                          accum = Ir.Ops.Arg2;
                                          lhs;
                                          rhs =
                                            (Unop
                                               { op = Ir.Ops.Identity; rhs });
                                          projections =
                                            (lazy
                                               (let p =
                                                  Stdlib.Lazy.force
                                                    projections.Tensor.projections in
                                                let open Ir.Indexing in
                                                  {
                                                    components =
                                                      (p.components);
                                                    extent_syms =
                                                      (p.extent_syms);
                                                    lhs_dims =
                                                      (Ir.Tnode.dims_array
                                                         work_pspace.Tensor.value);
                                                    rhs_dims =
                                                      [|((p.rhs_dims).(0))|];
                                                    project_lhs =
                                                      (Ir.Indexing.prod_project_for
                                                         p
                                                         ~dims:(Ir.Tnode.dims_array
                                                                  work_pspace.Tensor.value));
                                                    project_rhs =
                                                      [|((p.project_rhs).(0))|];
                                                    debug_info =
                                                      {
                                                        (p.debug_info) with
                                                        trace =
                                                          (((Stdlib.String.concat
                                                               " "
                                                               ["ppx_cd";
                                                               "=:";
                                                               "id"]),
                                                             (Ir.Indexing.unique_debug_id
                                                                ())) ::
                                                          ((p.debug_info).trace))
                                                      }
                                                  }));
                                          projections_debug =
                                            (Stdlib.(^)
                                               projections.Tensor.projections_debug
                                               " [lhs\226\134\144pspace]")
                                        })
                                   (Some
                                      (Ir.Assignments.Node (t1.Tensor.value)))))]))
                     (Some (work_pspace.Tensor.value)))
                  ~default:Ir.Assignments.empty_comp in
              [__cd_stmt__1;
              Ir.Assignments.sequence
                (let __cd_stmt_1 =
                   Stdlib.Option.value
                     (Stdlib.Option.map
                        (fun lhs ->
                           Ir.Assignments.sequence
                             [Ir.Assignments.to_comp
                                (Stdlib.Option.fold ~none:Ir.Assignments.Noop
                                   ~some:(fun leaf ->
                                            Ir.Assignments.Leaf leaf)
                                   (();
                                    (let __cd_operand2 =
                                       Stdlib.Option.map
                                         (fun tn -> Ir.Assignments.Node tn)
                                         (Stdlib.Option.map
                                            (fun d -> d.Tensor.grad)
                                            t2.Tensor.diff) in
                                     let __cd_operand1 =
                                       Stdlib.Option.map
                                         (fun tn -> Ir.Assignments.Node tn)
                                         (Stdlib.Option.map
                                            (fun d -> d.Tensor.grad)
                                            t1.Tensor.diff) in
                                     match (__cd_operand1, __cd_operand2)
                                     with
                                     | (Some rhs1, Some rhs2) ->
                                         Some
                                           (Ir.Assignments.Accum_op
                                              {
                                                initialize_neutral = false;
                                                accum = Ir.Ops.Arg2;
                                                lhs;
                                                rhs =
                                                  (Binop
                                                     {
                                                       op = Ir.Ops.Add;
                                                       rhs1;
                                                       rhs2
                                                     });
                                                projections =
                                                  (lazy
                                                     (let p =
                                                        Stdlib.Lazy.force
                                                          projections.Tensor.projections in
                                                      let open Ir.Indexing in
                                                        {
                                                          components =
                                                            (p.components);
                                                          extent_syms =
                                                            (p.extent_syms);
                                                          lhs_dims =
                                                            (p.lhs_dims);
                                                          rhs_dims =
                                                            [|((p.rhs_dims).(0));(
                                                              (p.rhs_dims).(1))|];
                                                          project_lhs =
                                                            (p.project_lhs);
                                                          project_rhs =
                                                            [|((p.project_rhs).(0));(
                                                              (p.project_rhs).(1))|];
                                                          debug_info =
                                                            {
                                                              (p.debug_info) with
                                                              trace =
                                                                (((Stdlib.String.concat
                                                                    " "
                                                                    ["ppx_cd";
                                                                    "Ir.Ops.Arg2";
                                                                    "Ir.Ops.Add"]),
                                                                   (Ir.Indexing.unique_debug_id
                                                                    ())) ::
                                                                ((p.debug_info).trace))
                                                            }
                                                        }));
                                                projections_debug =
                                                  (projections.Tensor.projections_debug)
                                              })
                                     | _ -> None)))]) (Some (t.Tensor.value)))
                     ~default:Ir.Assignments.empty_comp in
                 [__cd_stmt_1;
                 Ir.Assignments.sequence
                   (let __cd_stmt1 =
                      Stdlib.Option.value
                        (Stdlib.Option.map
                           (fun lhs ->
                              Ir.Assignments.sequence
                                [Ir.Assignments.to_comp
                                   (Stdlib.Option.fold
                                      ~none:Ir.Assignments.Noop
                                      ~some:(fun leaf ->
                                               Ir.Assignments.Leaf leaf)
                                      (();
                                       (let __cd_operand3 =
                                          Stdlib.Option.map
                                            (fun tn -> Ir.Assignments.Node tn)
                                            (Stdlib.Option.map
                                               (fun d -> d.Tensor.grad)
                                               t3.Tensor.diff) in
                                        let __cd_operand2 =
                                          Stdlib.Option.map
                                            (fun tn -> Ir.Assignments.Node tn)
                                            (Stdlib.Option.map
                                               (fun d -> d.Tensor.grad)
                                               t2.Tensor.diff) in
                                        let __cd_operand1 =
                                          Stdlib.Option.map
                                            (fun tn -> Ir.Assignments.Node tn)
                                            (Stdlib.Option.map
                                               (fun d -> d.Tensor.grad)
                                               t1.Tensor.diff) in
                                        match (__cd_operand1, __cd_operand2,
                                                __cd_operand3)
                                        with
                                        | (Some rhs1, Some rhs2, Some rhs3)
                                            ->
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
                                                     (lazy
                                                        (let p =
                                                           Stdlib.Lazy.force
                                                             projections.Tensor.projections in
                                                         let open Ir.Indexing in
                                                           {
                                                             components =
                                                               (p.components);
                                                             extent_syms =
                                                               (p.extent_syms);
                                                             lhs_dims =
                                                               (p.lhs_dims);
                                                             rhs_dims =
                                                               [|((p.rhs_dims).(0));(
                                                                 (p.rhs_dims).(1));(
                                                                 (p.rhs_dims).(2))|];
                                                             project_lhs =
                                                               (p.project_lhs);
                                                             project_rhs =
                                                               [|((p.project_rhs).(0));(
                                                                 (p.project_rhs).(1));(
                                                                 (p.project_rhs).(2))|];
                                                             debug_info =
                                                               {
                                                                 (p.debug_info) with
                                                                 trace =
                                                                   (((Stdlib.String.concat
                                                                    " "
                                                                    ["ppx_cd";
                                                                    "Ir.Ops.Arg2";
                                                                    "Ir.Ops.FMA"]),
                                                                    (Ir.Indexing.unique_debug_id
                                                                    ())) ::
                                                                   ((p.debug_info).trace))
                                                               }
                                                           }));
                                                   projections_debug =
                                                     (projections.Tensor.projections_debug)
                                                 })
                                        | _ -> None)))])
                           (Some (t.Tensor.value)))
                        ~default:Ir.Assignments.empty_comp in
                    [__cd_stmt1;
                    Stdlib.Option.value
                      (Stdlib.Option.map
                         (fun lhs ->
                            Ir.Assignments.sequence
                              [Ir.Assignments.to_comp
                                 (Stdlib.Option.fold
                                    ~none:Ir.Assignments.Noop
                                    ~some:(fun leaf ->
                                             Ir.Assignments.Leaf leaf)
                                    (();
                                     Stdlib.Option.map
                                       (fun rhs ->
                                          Ir.Assignments.Accum_op
                                            {
                                              initialize_neutral = false;
                                              accum = Ir.Ops.Arg2;
                                              lhs;
                                              rhs =
                                                (Unop
                                                   {
                                                     op = Ir.Ops.Identity;
                                                     rhs
                                                   });
                                              projections =
                                                (projections.Tensor.projections);
                                              projections_debug =
                                                (projections.Tensor.projections_debug)
                                            })
                                       (Stdlib.Option.map
                                          (fun tn ->
                                             Ir.Assignments.Merge_buffer tn)
                                          (Stdlib.Option.map
                                             (fun d -> d.Tensor.grad)
                                             t1.Tensor.diff))))])
                         (Some (t.Tensor.value)))
                      ~default:Ir.Assignments.empty_comp])])])]) in
  build
let _wrapped_gradients =
  let open! NTDSL.O in
    fun ~t ~t1 ~t2 ~projections pick_first ->
      Ir.Assignments.sequence
        (let __cd_stmt1 =
           Stdlib.Option.value
             (Stdlib.Option.map
                (fun lhs ->
                   let __cd_rhs1 = if pick_first then t1 else t2 in
                   Ir.Assignments.sequence
                     [Ir.Assignments.to_comp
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
                                     rhs =
                                       (Unop { op = Ir.Ops.Identity; rhs });
                                     projections =
                                       (projections.Tensor.projections);
                                     projections_debug =
                                       (projections.Tensor.projections_debug)
                                   })
                              (Stdlib.Option.map
                                 (fun tn -> Ir.Assignments.Node tn)
                                 (Stdlib.Option.map (fun d -> d.Tensor.grad)
                                    __cd_rhs1.Tensor.diff))))])
                (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp in
         [__cd_stmt1;
         Stdlib.Option.value
           (Stdlib.Option.map
              (fun lhs ->
                 let __cd_rhs1 = if pick_first then t1 else t2 in
                 Ir.Assignments.sequence
                   [Ir.Assignments.to_comp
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
                            (Stdlib.Option.map
                               (fun tn -> Ir.Assignments.Merge_buffer tn)
                               (Stdlib.Option.map (fun d -> d.Tensor.grad)
                                  __cd_rhs1.Tensor.diff))))])
              (Some (t.Tensor.value))) ~default:Ir.Assignments.empty_comp])
let _zero_gradients =
  let open! NTDSL.O in
    fun (x : Tensor.t) ->
      match x.diff with
      | None ->
          Stdlib.raise
            (Stdlib.Invalid_argument
               "ppx_ocannl %cd: .zero_grads requires a differentiable tensor")
      | Some diff -> diff.zero_grads
let _layer =
  let open! TDSL.O in
    fun ~label () ->
      let __ocannl_result_label =
        Stdlib.List.append ["_layer"] (label : string list) in
      let w =
        (TDSL.param ?more_label:(Some label) ?value:None ?values:None
           ?param_init:None "w") () in
      let bias =
        (TDSL.param ?more_label:(Some label)
           ?value:(Some (Stdlib.Float.of_int 2)) ?values:None
           ?param_init:None "bias") () in
      let __ocannl_body x =
        (+) ?label:(Some __ocannl_result_label) (( *. ) ?label:None w x) bias in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"_layer" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let _renamed =
  let open! TDSL.O in
    fun ~binding_label ~label () ->
      let __ocannl_result_label =
        Stdlib.List.append (binding_label : string list)
          (label : string list) in
      let __ocannl_body x =
        (+) ?label:(Some __ocannl_result_label)
          (TDSL.O.( **. ) ?label:None x (Stdlib.Float.of_int 2))
          (TDSL.number (Stdlib.Float.of_int 1)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"_renamed" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let _embedded =
  let open! TDSL.O in
    fun n () ->
      let scale =
        (TDSL.param ?more_label:None ?value:(Some (Stdlib.Float.of_int n))
           ?values:None ?param_init:None "scale") () in
      let __ocannl_body x = ( *. ) ?label:(Some ["_embedded"]) scale x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"_embedded" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let _late =
  let open! TDSL.O in
    fun ~label (n : int) ->
      (+) ?label:(Some
                    (Stdlib.List.concat [["_late"]; (label : string list)]))
        (TDSL.O.(!..) n) (TDSL.number (Stdlib.Float.of_int 1))
let () =
  let out =
    let open! TDSL.O in
      (+) ?label:(Some ["out"])
        (TDSL.ndarray [|(Stdlib.Float.of_int 1);(Stdlib.Float.of_int 2)|]
           ~batch_dims:[] ~input_dims:[] ~output_dims:[2] ())
        (TDSL.number (Stdlib.Float.of_int 3)) in
  let ctx = Ocannl.Train.forward_once (Context.cpu ()) out in
  p "%op integer scalar and vector literals evaluate to [4; 5]"
    ((Context.get_values ctx out.Tensor.value) = [|4.0;5.0|])
let () =
  Tensor.unsafe_reinitialize ();
  (let input =
     let open! NTDSL.O in
       NTDSL.O.( **. ) (NTDSL.number (Stdlib.Float.of_int 2))
         (Stdlib.Float.of_int 3) in
   let dst = NTDSL.term ~label:["dst"] () in
   let step =
     let open! NTDSL.O in
       let uncommented_comp =
         let __comment_block =
           Ir.Assignments.sequence
             (let __cd_fwd1 =
                if Tensor.is_fwd_root dst
                then Tensor.embed_forward_code dst
                else Ir.Assignments.empty_comp in
              let __cd_fwd2 =
                if Tensor.is_fwd_root input
                then Tensor.embed_forward_code input
                else Ir.Assignments.empty_comp in
              [__cd_fwd1;
              __cd_fwd2;
              Ir.Assignments.to_comp
                (Tensor.raw_accum ~initialize_neutral:false
                   ~accum:Ir.Ops.Arg2 ~t:dst ~lhs_is_grad:false
                   ~shape_logic:(Shape.Transpose
                                   (Shape.Pointwise_un, (input.Tensor.shape)))
                   ~rhs:(Ir.Assignments.Unop
                           {
                             op = Ir.Ops.Identity;
                             rhs =
                               (Tensor.buffer_of ~is_grad:false
                                  ~is_merge:false input)
                           }))]) in
         {
           __comment_block with
           Ir.Assignments.asgns =
             (Ir.Assignments.Block_comment
                ((Stdlib.String.concat " "
                    ["copy";
                    Stdlib.Format.asprintf "%a" Ir.Tnode.pp_label_name
                      input.value]), (__comment_block.Ir.Assignments.asgns)))
         } in
       {
         uncommented_comp with
         Ir.Assignments.asgns =
           (Ir.Assignments.Block_comment
              ("step", (uncommented_comp.Ir.Assignments.asgns)))
       } in
   let (ctx, routine) =
     Ocannl.Train.to_routine (Context.cpu ()) Ir.Indexing.Empty step in
   Ocannl.Train.run ctx routine;
   p "%cd commented assignment copies the value 8"
     ((Context.get_values ctx dst.Tensor.value) = [|8.0|]))
