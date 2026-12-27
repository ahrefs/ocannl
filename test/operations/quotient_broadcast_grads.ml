open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Train = Ocannl.Train

let gradients ?loss_scale loss inputs =
  let grad (x, _) = (Option.get x.Tensor.diff).grad in
  let requests = List.map (fun x -> (grad x, Ir.Tnode.Observe)) inputs in
  let ctx, run =
    Train.to_routine (Context.auto ()) ~requests Train.IDX.empty
      (Train.grad_update ?loss_scale loss)
  in
  let ctx =
    List.fold_left (fun ctx (x, values) -> Context.set_values ctx x.Tensor.value values) ctx inputs
  in
  let ctx = Context.run ctx run in
  let result = List.map (fun x -> Context.get_values ctx (grad x)) inputs in
  Context.release ctx;
  result

let run ~backend ~when_ name prec eps =
  let leg = Verdict.leg ~when_ ~on:backend () in
  let check ?(eps = eps) label got want =
    in_leg ~leg
      (name ^ " " ^ label)
      (fun label -> p_close label (Lazy.force got) want ~tol:(fun x -> eps *. max 1. (abs_float x)))
  in
  (* Exercise explicit double operands and gradient destinations with single defaults. A temporary
     that silently takes the default cannot hold the double slope below. *)
  Tensor.default_value_prec := Ir.Ops.single;
  Tensor.default_grad_prec := Ir.Ops.single;
  let leaf ?(batch_dims = []) l o =
    (* A plain size-one axis is fixed. Only the broadcast basis admits a larger use site. *)
    let output_axes =
      List.map (fun d -> ((if d = 1 then Row.bcast_if_1 else Row.default_basis), d)) o
    in
    let data =
      Ir.Ndarray.init_array ~debug:l prec
        ~dims:(Array.of_list (batch_dims @ o))
        ~padding:None
        ~f:(fun _ -> 0.)
    in
    let t =
      Tensor.init_term ~batch_alignment:`Prefix ~mutable_:true
        ~init_data:(Ir.Assignments.Reshape data) ~grad_spec:Tensor.Require_grad ~label:[ l ]
        ~batch_dims ~input_dims:[] ~output_axes ()
    in
    Ir.Tnode.update_prec (Option.get t.Tensor.diff).grad prec;
    t
  in
  let weights ?(b = []) o values =
    Tensor.term_init ~prec ~grad_spec:Prohibit_grad ~label:[ "upstream" ] ~batch_dims:b
      ~output_dims:o ~input_dims:[] values ()
  in
  let upstream = [| 1.; 4.; 2.; 16. |] in
  let scalar =
    lazy
      (let x = leaf "x" [ 2 ] in
       let loss = TDSL.O.(!.0. + einsum1 "i=>" (!.1. /. x)) in
       List.hd (gradients loss [ (x, [| 2.; 4. |]) ]))
  in
  check "scalar over vector" scalar [| -0.25; -0.0625 |];
  (* Row-major oracles sum w / y and -w x / y² over the cells sharing each input. *)
  let quotient ?spec label (xo, xs) (yo, ys) dx dy =
    Verdict.case
      (name ^ " " ^ label)
      (fun () ->
        let both =
          lazy
            (Tensor.unsafe_reinitialize ();
             let x = leaf "x" xo and y = leaf "y" yo in
             let z = TDSL.pointdiv ?spec x y () in
             let w = weights [ 2; 2 ] upstream in
             let loss = TDSL.O.(einsum1 "ij=>0" (z *. w)) in
             gradients loss [ (x, xs); (y, ys) ])
        in
        check (label ^ ", gradient of x") (lazy (List.hd (Lazy.force both))) dx;
        check (label ^ ", gradient of y") (lazy (List.nth (Lazy.force both) 1)) dy)
  in
  let matrix = ([ 2; 2 ], [| 2.; 4.; 8.; 16. |]) in
  quotient "fewer axes" ([ 2 ], [| 2.; 8. |]) matrix [| 0.75; 2. |] [| -0.5; -2.; -0.0625; -0.5 |];
  (* In FP32, 1 / tiny² overflows while (tiny / tiny) / tiny is finite. *)
  let tiny = if Ir.Ops.equal_prec prec Ir.Ops.double then 0x1p-165 else 0x1p-65 in
  let large = 1. /. tiny in
  let small = ([ 2; 2 ], [| tiny; 4.; 8.; 16. |]) in
  quotient "small divisor" small small [| large; 1.; 0.25; 1. |] [| -.large; -1.; -0.25; -1. |];
  (if Ir.Ops.equal_prec prec Ir.Ops.double then
     quotient ~spec:"ij;ij=>ij" "specified small divisor" small small [| large; 1.; 0.25; 1. |]
       [| -.large; -1.; -0.25; -1. |]
   else
     (* Seed backprop without scaling the forward loss. Weighting x/y before the second division
        would form 2^140, although the derivative fits in FP32. *)
     let large_upstream =
       lazy
         (Tensor.unsafe_reinitialize ();
          let x = leaf "large_x" [ 2 ] and y = leaf "large_y" [ 2 ] in
          let z = TDSL.pointdiv ~spec:"i;i=>i" x y () in
          let w = weights [ 2 ] [| 1.; 2. |] in
          let loss = TDSL.O.(einsum1 ~label:[ "large_upstream" ] "i=>0" (z *. w)) in
          let loss_scale = weights [ 1 ] [| 0x1p70 |] in
          List.hd (gradients ~loss_scale loss [ (y, [| 0x1p30; 4. |]); (x, [| 0x1p100; 8. |]) ]))
     in
     check "large upstream denominator" large_upstream [| -0x1p110; -0x1p70 |]);
  let column = ([ 2; 1 ], [| 2.; 8. |]) in
  quotient "singleton axis" column matrix [| 1.5; 1.25 |] [| -0.5; -0.5; -0.25; -0.5 |];
  let row = ([ 1; 2 ], [| 2.; 4. |]) in
  quotient "two-way" column row [| 1.5; 5. |] [| -4.5; -8.5 |];
  quotient "full numerator" matrix row [| 0.5; 1.; 1.; 4. |] [| -4.5; -17. |];
  quotient ~spec:"ij;j=>ij" "shared divisor" matrix
    ([ 2 ], snd row)
    [| 0.5; 1.; 1.; 4. |] [| -4.5; -17. |];
  quotient ~spec:"ij;ji=>ij" "transposed" matrix matrix [| 0.5; 0.5; 0.5; 1. |]
    [| -0.5; -1.; -0.25; -1. |];
  (* The full reduction contracts multiple rows. The batch reduction leaves both result rows open.
     Neither spec has a product-space proxy shape. *)
  let row_reduction spec label loss_of dy =
    Verdict.case
      (name ^ " " ^ label)
      (fun () ->
        let got =
          lazy
            (Tensor.unsafe_reinitialize ();
             let operand l = leaf ~batch_dims:[ 2 ] l [ 2 ] in
             let x = operand "x" and y = operand "y" in
             let z = TDSL.pointdiv ~spec x y () in
             List.hd (gradients (loss_of z) [ (y, snd matrix); (x, [| 2.; 8.; 4.; 16. |]) ]))
        in
        check label got dy)
  in
  row_reduction "...|...; ...|... => |->0" "full reduction denominator" Fun.id
    [| -0.5; -0.5; -0.0625; -0.0625 |];
  row_reduction "...|...; ...|... => |..." "batch reduction denominator"
    (fun z ->
      let w = weights [ 2 ] [| 1.; 4. |] in
      TDSL.O.(einsum1 "i=>0" (z *. w)))
    [| -0.5; -2.; -0.0625; -0.25 |];
  let vector_result spec label ys dy =
    let got =
      lazy
        (Tensor.unsafe_reinitialize ();
         let dims, xs = matrix in
         let x = leaf "x" dims and y = leaf "y" dims in
         let z = TDSL.pointdiv ~spec x y () in
         let w = weights [ 2 ] [| 1.; 4. |] in
         let loss = TDSL.O.(einsum1 "i=>0" (z *. w)) in
         List.hd (gradients loss [ (y, ys); (x, xs) ]))
    in
    check label got dy
  in
  vector_result "ij;ij=>i" "row reduction denominator" (snd matrix) [| -0.5; -0.25; -0.5; -0.25 |];
  (* Off-diagonal zeros are never divisors. Their gradients must stay zero. *)
  vector_result "ii;ii=>i" "diagonal denominator" [| 2.; 0.; 0.; 16. |] [| -0.5; 0.; 0.; -0.25 |];
  Verdict.case (name ^ " batch only") (fun () ->
      let batch_only =
        lazy
          (Tensor.unsafe_reinitialize ();
           let x = leaf "x" [ 2 ] and y = leaf "y" ~batch_dims:[ 2 ] [] in
           let w = weights ~b:[ 2 ] [ 2 ] upstream in
           let loss = TDSL.O.(einsum1 "i|j=>0" (x /. y *. w)) in
           List.hd (gradients loss [ (y, [| 2.; 4. |]); (x, [| 2.; 8. |]) ]))
      in
      check "batch-only denominator" batch_only [| -8.5; -8.25 |]);
  Tensor.unsafe_reinitialize ();
  let unary ?eps ?(xs = [| 0.25; 1.; 4. |]) label op derivative =
    let got =
      lazy
        (let x = leaf "x" [ 3 ] in
         let w = weights [ 2; 3 ] [| 1.; 2.; 4.; 8.; 16.; 32. |] in
         let loss = TDSL.O.(einsum1 "ij=>0" (op x *. w)) in
         List.hd (gradients loss [ (x, xs) ]))
    in
    check ?eps (label ^ " before broadcast") got
      (Array.map2 (fun x g -> g *. derivative x) xs [| 9.; 18.; 36. |])
  in
  unary "power" (fun x -> TDSL.O.(x **. 3.)) (fun x -> 3. *. x *. x);
  unary "sin" (fun x -> TDSL.O.sin x) cos;
  unary "cos" (fun x -> TDSL.O.cos x) (fun x -> -.sin x);
  unary "log2" (fun x -> TDSL.O.log2 x) (fun x -> 1. /. (x *. log 2.));
  unary "exp2" (fun x -> TDSL.O.exp2 x) (fun x -> log 2. *. (2. ** x));
  unary "sqrt" (fun x -> TDSL.O.sqrt x) (fun x -> 0.5 /. sqrt x);
  unary "recip" (fun x -> TDSL.O.recip x) (fun x -> -1. /. (x *. x));
  unary "recip_sqrt" (fun x -> TDSL.O.recip_sqrt x) (fun x -> -0.5 /. (x *. sqrt x));
  (* Stay out of saturation. For x <= 1 the relative error of 1 - tanh² x is at most (2δ + δ²) sinh²
     1 for relative tanh error δ (CUDA __tanhf allows 2^-10.987). On cc even FP64 uses tanhf. *)
  let tanh_eps = if Ir.Ops.equal_prec prec Ir.Ops.single then 2e-3 else 1e-5 in
  unary ~eps:tanh_eps ~xs:[| 0.25; 0.5; 1. |] "tanh"
    (fun x -> TDSL.O.tanh x)
    (fun x -> 1. -. (tanh x ** 2.))

let () =
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  Printf.eprintf "quotient gradients on %s\n%!" backend;
  let f64 = (Context.codegen_capabilities ctx).supports_f64 in
  Context.release ctx;
  run ~backend ~when_:true "FP32" Ir.Ops.single 1e-5;
  run ~backend ~when_:f64 "FP64" Ir.Ops.double 1e-11
