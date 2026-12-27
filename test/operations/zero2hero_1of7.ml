open Base
open Ocannl
module Nd = Ir.Ndarray
module Asgns = Ir.Assignments
module IDX = Train.IDX
module CDSL = Train.CDSL
open Nn_blocks.DSL_modules

module type Backend = Ir.Backend_intf.Backend

(* The tree printer reads intermediate values too. Observation alone leaves their placement open. *)
let observe_tree t =
  let nodes = ref [] in
  Tensor.iter_embedded t ~f:(fun node -> nodes := (node, Ir.Tnode.Observe) :: !nodes);
  !nodes

let store_tree t = Train.materialize_non_literals t @ observe_tree t

let%expect_test "Graph drawing recompile" =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let open Operation.At in
  let%op f_nd = (3 *. ({ x = [ 5 ] } **. 2)) - (4 *. x) + 5 in
  let ctx = Train.forward_once ~requests:(observe_tree f_nd) ctx f_nd in
  Train.printf_tree ~with_grad:true ~depth:9 ctx f_nd;
  [%expect
    {|
                     #15 +_f_nd
                      6.00e+1
                     #16 grad_+_f_nd unknown
                     <not-computed>
                    #13 -                             │#2 5
                     5.50e+1                          │ 5.00
                    #14 grad_- unknown                │
                    <not-computed>                    │
          #11 *.                   │#4 *.             │
           7.50e+1                 │ 2.00e+1          │
          #12 grad_*. unknown      │#5 grad_*. unknown│
          <not-computed>           │<not-computed>    │
    #10 3 │  #7 **.                │#3 4  │[#0 x]     │
     3.00 │   2.50e+1              │ 4.00 │           │
          │  #8 grad_**. unknown   │      │           │
          │  <not-computed>        │      │           │
          │#0 x non-emb     │#6 2  │      │           │
          │ 5.00            │ 2.00 │      │           │
          │#1 grad_x unknown│      │      │           │
          │<not-computed>   │      │      │           │
    |}];
  let%op f = (3 *. ({ x = [ 5 ] } **. 2)) - (4 *. x) + 5 in
  let f_upd = Train.grad_update f in
  let ctx = Train.init_params ctx IDX.empty f in
  let ctx, f_bprop = Train.to_routine ~requests:(store_tree f) ctx IDX.empty f_upd in
  Train.run ctx f_bprop;
  Train.printf_tree ~with_grad:true ~depth:9 ctx f;
  [%expect
    {|
                      #32 +_f
                       6.00e+1
                      #33 grad_+_f
                       1.00
                    #30 -                     │#19 5
                     5.50e+1                  │ 5.00
                    #31 grad_-                │
                     1.00                     │
            #28 *.             │ #21 *.       │
             7.50e+1           │  2.00e+1     │
            #29 grad_*.        │ #22 grad_*.  │
             1.00              │  -1.00       │
    #27 3 │    #24 **.         │#20 4 │[#17 x]│
     3.00 │     2.50e+1        │ 4.00 │       │
          │    #25 grad_**.    │      │       │
          │     3.00           │      │       │
          │#17 x non-emb│#23 2 │      │       │
          │ 5.00        │ 2.00 │      │       │
          │#18 grad_x   │      │      │       │
          │ 2.60e+1     │      │      │       │
    |}];
  let xs = Array.init 10 ~f:Float.(fun i -> of_int i - 5.) in
  let ys =
    Array.map xs ~f:(fun v ->
        (* This is inefficient because it compiles the argument update inside the loop. *)
        let _, assign_x =
          Train.to_routine f_bprop.Context.context IDX.empty
            [%cd
              ~~("assign_x";
                 x =: !.v)]
        in
        Train.run ctx assign_x;
        Train.run ctx f_bprop;
        (ctx, f).@[0])
  in
  let plot_box =
    PrintBox_utils.plot ~x_label:"x" ~y_label:"f(x)"
      [ Scatterplot { points = Array.zip_exn xs ys; content = PrintBox.line "#" } ]
  in
  PrintBox_text.output Stdio.stdout plot_box;
  [%expect
    {|
    f(x)
        ┌────────────────────────────────────────────────────────────────────────────────────────────────────┐
     100┤#                                                                                                   │
        │                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
      90┤                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
      80┤                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
      70┤           #                                                                                        │
        │                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
      60┤                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
        │                                                                                                    │
      50┤                                                                                                    │
        │                                                                                                    │
        │                      #                                                                             │
        │                                                                                                    │
      40┤                                                                                                    │
        │                                                                                                   #│
        │                                                                                                    │
        │                                                                                                    │
      30┤                                                                                                    │
        │                                                                                                    │
        │                                 #                                                                  │
        │                                                                                                    │
      20┤                                                                                        #           │
        │                                                                                                    │
        │                                                                                                    │
        │                                            #                                                       │
      10┤                                                                             #                      │
        │                                                                                                    │
    4.00┤                                                       #          #                                 │
        └┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬┘
         -5        -4         -3         -2         -1          0          1          2          3          4
                                                          x
    |}]

let%expect_test "Graph drawing fetch" =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let open Operation.At in
  let%op f x = (3 *. (x **. 2)) - (4 *. x) + 5 in
  let%op f5 = f 5 in
  let ctx = Train.forward_once ~requests:(store_tree f5) ctx f5 in
  Train.printf_tree ~with_grad:false ~depth:9 ctx f5;
  [%expect
    {|
                    #9 +_f_5
                     6.00e+1
                #8 -                  │#1 5
                 5.50e+1              │ 5.00
         #7 *.          │  #3 *.      │
          7.50e+1       │   2.00e+1   │
    #6 3  │  #5 **.     │#2 4  │#0 5  │
     3.00 │   2.50e+1   │ 4.00 │ 5.00 │
          │[#0 5]│#4 2  │      │      │
          │      │ 2.00 │      │      │
    |}];
  let size = 100 in
  let xs = Array.init size ~f:Float.(fun i -> (of_int i / 10.) - 5.) in
  (* Yay, the whole shape gets inferred! *)
  let x_flat = Tensor.term_init xs ~label:[ "x_flat" ] ~grad_spec:Require_grad () in
  let step_sym, bindings = IDX.get_static_symbol ~static_range:size IDX.empty in
  let%op x = x_flat @| step_sym in
  let%op fx = f x in
  let update = Train.grad_update fx in
  let ctx, fx_routine =
    Train.to_routine
      ~requests:
        [
          ((Option.value_exn ~here:[%here] x.diff).grad, Ir.Tnode.Materialize);
          ((Option.value_exn ~here:[%here] x.diff).grad, Ir.Tnode.Observe);
        ]
      ctx bindings update
  in
  let step_ref = IDX.find_exn fx_routine.Context.bindings step_sym in
  let ys, dys =
    Array.unzip
    @@ Array.mapi xs ~f:(fun i _ ->
        step_ref := i;
        Train.run ctx fx_routine;
        ((ctx, fx).@[0], (ctx, x).@%[0]))
  in
  (* It is fine to loop around the data: it's "next epoch". We redo the work though. *)
  let plot_box =
    PrintBox_utils.plot ~x_label:"x" ~y_label:"f(x)"
      ~legend:[ ("#", "f(x)"); ("*", "f'(x)"); ("-", "0") ]
      [
        Scatterplot { points = Array.zip_exn xs ys; content = PrintBox.line "#" };
        Scatterplot { points = Array.zip_exn xs dys; content = PrintBox.line "*" };
        Line_plot { points = Array.create ~len:20 0.; content = PrintBox.line "-" };
      ]
  in
  PrintBox_text.output Stdio.stdout plot_box;
  [%expect
    {|
    f(x)
         ┌────────────────────────────────────────────────────────────────────────────────────────────────────┐
      100┤#                                                                                                   │
         │#                                                                                                   │
         │  #                                                                                                 │
       90┤  #                                                                                                 │
         │    #                                                                                               │
         │     #                                                                                              │
       80┤     #                                                                                              │
         │       #                                                                                            │
         │       #                                                                                            │
       70┤         #                                                                                          │
         │          ##                                                                                        │
         │            #                                                                                       │
       60┤            #                                                                                       │
         │             # #                                                                                   #│
         │                #                                                                               # # │
       50┤                 #                                                                              #   │
         │                   #                                                                          ##    │
         │                    ##                                                                       #      │
       40┤                      #                                                                    #        │
         │                      # #                                                                ##         │
         │                         ##                                                             #           │
       30┤                           #                                                          #             │
         │                            # #                                                    ###            **│
         │                               ##                                                #         * ****   │
       20┤                                 # #                                           ##     * ****        │
         │                                    ###                                     ##   * ***              │
         │                                      # #                               # ##** **                   │
       10┤                                          ####                     # ###* *                         │
         │                                             # #### # #    ## # ####                                │
         │                                                       # # ** *                                     │
        0┤-    -    -    -    -    -    -    -    -    -    - * ** *  -    -    -    -    -    -    -    -    │
         │                                             * ****                                                 │
         │                                        * ****                                                      │
      -10┤                                   **** *                                                           │
         │                            * ****                                                                  │
      -20┤                      * ****                                                                        │
         │                 * ****                                                                             │
         │            ** ***                                                                                  │
         │     * * ***                                                                                        │
    -34.0┤* * **                                                                                              │
         └┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬────────┬┘
          -5       -4        -3        -2        -1         0         1         2         3         4     4.90
                                                           x
                                                                                                      ┌───────┐
                                                                                                      │# f(x) │
                                                                                                      │* f'(x)│
                                                                                                      │- 0    │
                                                                                                      └───────┘
    |}]

let%expect_test "Simple gradients hosted" =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op e = { a = [ 2 ] } *. { b = [ -3 ] } in
  let%op d = e + { c = [ 10 ] } in
  let%op l = d *. { f = [ -2 ] } in
  (* We need to either call `grad_update` before introducing `learning_rate`, or disable the
     rootness check. *)
  let grad = Train.grad_update l in
  let%op learning_rate = 0.1 in
  let sgd = Train.sgd_update ~learning_rate l in
  let ctx = Train.init_params ctx IDX.empty l in
  let ctx, grad_routine = Train.to_routine ~requests:(store_tree l) ctx IDX.empty grad in
  let ctx, sgd_routine =
    Train.to_routine ~requests:(Train.materialize_non_literals learning_rate) ctx IDX.empty sgd
  in
  (* Note the initial state without running an init or forward pass can contain garbage. *)
  (* Train.printf_tree ~with_grad:true ~depth:9 l; *)
  (* Do not update the params: all values and gradients will be at initial points, which are
     specified in the tensor in the brackets. *)
  let ctx = Context.run ctx grad_routine in
  Train.printf_tree ~with_grad:true ~depth:9 ctx l;
  [%expect
    {|
                       #12 *._l
                        -8.00
                       #13 grad_*._l
                        1.00
                 #8 +_d                   │#10 f non-emb
                  4.00                    │ -2.00
                 #9 grad_+_d              │#11 grad_f
                  -2.00                   │ 4.00
          #4 *._e            │#6 c non-emb│
           -6.00             │ 1.00e+1    │
          #5 grad_*._e       │#7 grad_c   │
           -2.00             │ -2.00      │
    #0 a non-emb│#2 b non-emb│            │
     2.00       │ -3.00      │            │
    #1 grad_a   │#3 grad_b   │            │
     6.00       │ -4.00      │            │
    |}];
  (* Now we update the params, but we are not doing the forward and backward passes: only params
     values will change, compared to the above. The update is in the opposite direction of the
     gradient. *)
  let ctx = Context.run ctx sgd_routine in
  Train.printf_tree ~with_grad:true ~depth:9 ctx l;
  [%expect
    {|
                       #12 *._l
                        -8.00
                       #13 grad_*._l
                        1.00
                 #8 +_d                   │#10 f non-emb
                  4.00                    │ -2.40
                 #9 grad_+_d              │#11 grad_f
                  -2.00                   │ 4.00
          #4 *._e            │#6 c non-emb│
           -6.00             │ 1.02e+1    │
          #5 grad_*._e       │#7 grad_c   │
           -2.00             │ -2.00      │
    #0 a non-emb│#2 b non-emb│            │
     1.40       │ -2.60      │            │
    #1 grad_a   │#3 grad_b   │            │
     6.00       │ -4.00      │            │
    |}];

  (* Now the params will remain as above, but both param gradients and the values and gradients of
     other nodes will change thanks to the forward and backward passes. *)
  let _ctx = Context.run ctx grad_routine in
  Train.printf_tree ~with_grad:true ~depth:9 ctx l;
  [%expect
    {|
                       #12 *._l
                        -1.57e+1
                       #13 grad_*._l
                        1.00
                 #8 +_d                   │#10 f non-emb
                  6.56                    │ -2.40
                 #9 grad_+_d              │#11 grad_f
                  -2.40                   │ 6.56
          #4 *._e            │#6 c non-emb│
           -3.64             │ 1.02e+1    │
          #5 grad_*._e       │#7 grad_c   │
           -2.40             │ -2.40      │
    #0 a non-emb│#2 b non-emb│            │
     1.40       │ -2.60      │            │
    #1 grad_a   │#3 grad_b   │            │
     6.24       │ -3.36      │            │
    |}]

let%expect_test "Simple gradients virtual" =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op e = { a = [ 2 ] } *. { b = [ -3 ] } in
  let%op d = e + { c = [ 10 ] } in
  let%op l = d *. { f = [ -2 ] } in
  (* We pretend this is for parallel updates, to force materializing gradients, because our SGD
     update is compiled separately from our gradient update. Alternatively we could compile
     grad_update and sgd_update together.*)
  let grad = Train.grad_update ~setup_for_parallel:true l in
  let%op learning_rate = 0.1 in
  let sgd = Train.sgd_update ~learning_rate l in
  let ctx = Train.init_params ctx IDX.empty l in
  let ctx, grad_routine = Train.to_routine ~requests:(observe_tree l) ctx IDX.empty grad in
  (* Note the state without running initialization can contain garbage. *)
  (* Train.printf_tree ~with_grad:true ~depth:9 l; *)
  (* Do not update the params: all values and gradients will be at initial points, which are
     specified in the tensor in the brackets. *)
  let ctx = Context.run ctx grad_routine in
  Train.printf_tree ~with_grad:true ~depth:9 ctx l;
  [%expect
    {|
                       #12 *._l
                        -8.00
                       #13 grad_*._l
                        1.00
                 #8 +_d                   │#10 f non-emb
                  4.00                    │ -2.00
                 #9 grad_+_d              │#11 grad_f
                  -2.00                   │ 4.00
          #4 *._e            │#6 c non-emb│
           -6.00             │ 1.00e+1    │
          #5 grad_*._e       │#7 grad_c   │
           -2.00             │ -2.00      │
    #0 a non-emb│#2 b non-emb│            │
     2.00       │ -3.00      │            │
    #1 grad_a   │#3 grad_b   │            │
     6.00       │ -4.00      │            │
    |}];
  (* Only now compile the SGD update. *)
  let ctx, sgd_routine = Train.to_routine grad_routine.Context.context IDX.empty sgd in
  (* Now we update the params, but are not doing the forward and backward passes: only params values
     will change, compared to the above. Since virtual tensors are computed by-need, they will
     always be recomputed using the latest parameter state. *)
  let ctx = Context.run ctx sgd_routine in
  Train.printf_tree ~with_grad:true ~depth:9 ctx l;
  [%expect
    {|
                       #12 *._l
                        -8.00
                       #13 grad_*._l
                        1.00
                 #8 +_d                   │#10 f non-emb
                  6.56                    │ -2.40
                 #9 grad_+_d              │#11 grad_f
                  -2.40                   │ 4.00
          #4 *._e            │#6 c non-emb│
           -3.64             │ 1.02e+1    │
          #5 grad_*._e       │#7 grad_c   │
           -2.40             │ -2.00      │
    #0 a non-emb│#2 b non-emb│            │
     1.40       │ -2.60      │            │
    #1 grad_a   │#3 grad_b   │            │
     6.00       │ -4.00      │            │
    |}];
  (* Now the params will remain as above, but both param gradients and the values and gradients of
     other nodes will change thanks to the forward and backward passes. *)
  let _ctx = Context.run ctx grad_routine in
  Train.printf_tree ~with_grad:true ~depth:9 ctx l;
  [%expect
    {|
                       #12 *._l
                        -1.57e+1
                       #13 grad_*._l
                        1.00
                 #8 +_d                   │#10 f non-emb
                  6.56                    │ -2.40
                 #9 grad_+_d              │#11 grad_f
                  -2.40                   │ 6.56
          #4 *._e            │#6 c non-emb│
           -3.64             │ 1.02e+1    │
          #5 grad_*._e       │#7 grad_c   │
           -2.40             │ -2.40      │
    #0 a non-emb│#2 b non-emb│            │
     1.40       │ -2.60      │            │
    #1 grad_a   │#3 grad_b   │            │
     6.24       │ -3.36      │            │
    |}]

let%expect_test "tanh plot" =
  Tensor.unsafe_reinitialize ();
  (* TODO: NOT IMPLEMENTED *)
  ()

let%expect_test "2D neuron hosted" =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op v = ({ w = [ (-3, 1) ] } * { x = [ 2; 0 ] }) + { b = [ 6.7 ] } in
  let update = Train.grad_update v in
  let ctx = Train.init_params ctx IDX.empty v in
  let ctx, routine = Train.to_routine ~requests:(store_tree v) ctx IDX.empty update in
  Train.run ctx routine;
  Train.printf_tree ~with_grad:true ~depth:9 ctx v;
  [%expect
    {|
                  #8 +_v
                   7.00e-1
                  #9 grad_+_v
                   1.00
             #6 *              │#4 b non-emb
              -6.00            │ 6.70
             #7 grad_*         │#5 grad_b
              1.00             │ 1.00
    #0 w non-emb │#2 x non-emb │
     -3.00  1.00 │ 2.00  0.00  │
    #1 grad_w    │#3 grad_x    │
     2.00  0.00  │ -3.00  1.00 │
    |}]

let%expect_test "2D neuron virtual" =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op v = ({ w = [ (-3, 1) ] } * { x = [ 2; 0 ] }) + { b = [ 6.7 ] } in
  let update = Train.grad_update v in
  let ctx = Train.init_params ctx IDX.empty v in
  let ctx, routine = Train.to_routine ~requests:(observe_tree v) ctx IDX.empty update in
  Train.run ctx routine;
  Train.printf_tree ~with_grad:true ~depth:9 ctx v;
  [%expect
    {|
                  #8 +_v
                   7.00e-1
                  #9 grad_+_v
                   1.00
             #6 *              │#4 b non-emb
              -6.00            │ 6.70
             #7 grad_*         │#5 grad_b
              1.00             │ 1.00
    #0 w non-emb │#2 x non-emb │
     -3.00  1.00 │ 2.00  0.00  │
    #1 grad_w    │#3 grad_x    │
     2.00  0.00  │ -3.00  1.00 │
    |}]
