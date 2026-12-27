open Base
open Ocannl
open Nn_blocks.DSL_modules
open Stdio

(** Test concatenation operation with forward and backprop computation graph.

    Uses sin of concatenated tensor to show both forward and backward pass. *)

let stored_result_and_grads result inputs =
  let stored tn = [ (tn, Ir.Tnode.Materialize); (tn, Ir.Tnode.Observe) ] in
  stored result.Tensor.value
  @ List.concat_map inputs ~f:(fun t -> stored (Option.value_exn ~here:[%here] t.Tensor.diff).grad)

(* Each fixture concatenates consecutive integers from 1 through n. *)
let check_loss ctx label ~n loss =
  let expected =
    List.sum (module Float) (List.range 1 (n + 1)) ~f:(fun i -> Float.sin (Float.of_int i))
  in
  let actual = (Context.get_values ctx loss.Tensor.value).(0) in
  eprintf "%s loss %.9g, expected %.9g (not part of the golden)\n%!" label actual expected;
  (* Allow a few f32 ulps per sine and per addition of at most seven unit-bounded terms. *)
  Verdict.p (label ^ " loss matches the sum of sines") Float.(abs (actual - expected) <= 1e-5)

let () =
  printf "=== Concatenation Forward and Backprop Graph Test ===\n\n%!";
  Tensor.unsafe_reinitialize ();

  (* Create two input tensors with different sizes *)
  let x1 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 1.0; 2.0; 3.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 3 ] ()
  in
  let x2 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 4.0; 5.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in

  (* Concatenate and apply sin for a nice differentiable function *)
  let%op result = sin ((x1, x2) ++^ "a; b => a^b") in

  (* Sum to scalar for backprop *)
  let%op loss = result ++ "...|... => |->0" in

  let ctx = Context.auto () in

  (* Run forward and backward pass *)
  let ctx =
    Train.update_once
      ~requests:(stored_result_and_grads result [ x1; x2 ])
      ~output_cd_file:false ctx loss
  in

  printf "--- Input tensors ---\n%!";
  printf "x1 = [1.0, 2.0, 3.0] (dim 3)\n%!";
  printf "x2 = [4.0, 5.0] (dim 2)\n%!";
  printf "\n--- Forward pass: sin((x1, x2) ++^ \"a; b => a^b\") ---\n%!";
  printf "Concatenated result (after sin):\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx result;

  printf "\n--- Backward pass: gradients ---\n%!";
  printf "Loss (sum of all sin values):\n%!";
  check_loss ctx "two-way" ~n:5 loss;

  printf "\nGradient of x1 (cos of original values):\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx x1;

  printf "\nGradient of x2:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx x2;

  printf "\n=== Three-way Concatenation Forward and Backprop Graph Test ===\n\n%!";
  (* Create three input tensors with different sizes *)
  let x1_3 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 1.0; 2.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in
  let x2_3 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 3.0; 4.0; 5.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 3 ] ()
  in
  let x3_3 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 6.0; 7.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in

  (* Concatenate and apply sin *)
  let%op result3 = sin ((x1_3, x2_3, x3_3) ++^ "a; b; c => a^b^c") in

  (* Sum to scalar for backprop *)
  let%op loss3 = result3 ++ "...|... => |->0" in

  let ctx3 = Context.auto () in

  (* Run forward and backward pass *)
  let ctx =
    Train.update_once
      ~requests:(stored_result_and_grads result3 [ x1_3; x2_3; x3_3 ])
      ~output_cd_file:false ctx3 loss3
  in

  printf "--- Input tensors ---\n%!";
  printf "x1_3 = [1.0, 2.0] (dim 2)\n%!";
  printf "x2_3 = [3.0, 4.0, 5.0] (dim 3)\n%!";
  printf "x3_3 = [6.0, 7.0] (dim 2)\n%!";
  printf "\n--- Forward pass: sin((x1_3, x2_3, x3_3) ++^ \"a; b; c => a^b^c\") ---\n%!";
  printf "Concatenated result (after sin):\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx result3;

  printf "\n--- Backward pass: gradients ---\n%!";
  printf "Loss (sum of all sin values):\n%!";
  check_loss ctx "three-way" ~n:7 loss3;

  printf "\nGradient of x1_3 (cos of original values):\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx x1_3;

  printf "\nGradient of x2_3:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx x2_3;

  printf "\nGradient of x3_3:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx x3_3;

  printf "\n=== Three-way Concat With Unit Dimension Test ===\n\n%!";
  (* One concatenated dimension is 1 to exercise Fixed_idx 0 behavior. *)
  let x1_u =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 1.0; 2.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in
  let x2_u =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 3.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 1 ] ()
  in
  let x3_u =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 4.0; 5.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in

  let%op result_u = sin ((x1_u, x2_u, x3_u) ++^ "a; b; c => a^b^c") in
  let%op loss_u = result_u ++ "...|... => |->0" in

  let ctx_u = Context.auto () in

  (match
     Train.update_once
       ~requests:(stored_result_and_grads result_u [ x1_u; x2_u; x3_u ])
       ~output_cd_file:false ctx_u loss_u
   with
  | exception exn -> printf "ERROR: %s\n%!" (Exn.to_string exn)
  | ctx ->
      printf "--- Input tensors ---\n%!";
      printf "x1_u = [1.0, 2.0] (dim 2)\n%!";
      printf "x2_u = [3.0] (dim 1)\n%!";
      printf "x3_u = [4.0, 5.0] (dim 2)\n%!";
      printf "\n--- Forward pass: sin((x1_u, x2_u, x3_u) ++^ \"a; b; c => a^b^c\") ---\n%!";
      printf "Concatenated result (after sin):\n%!";
      Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx result_u;

      printf "\n--- Backward pass: gradients ---\n%!";
      printf "Loss (sum of all sin values):\n%!";
      check_loss ctx "unit axis" ~n:5 loss_u;

      printf "\nGradient of x1_u (cos of original values):\n%!";
      Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx x1_u;

      printf "\nGradient of x2_u:\n%!";
      Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx x2_u;

      printf "\nGradient of x3_u:\n%!";
      Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx x3_u);

  printf "\n=== Nested Concatenation Test ===\n\n%!";
  (* Concatenate results of concatenations: (a^b)^c *)
  let n1 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 1.0; 2.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in
  let n2 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 3.0; 4.0; 5.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 3 ] ()
  in
  let n3 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 6.0; 7.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in

  (* First concatenate n1 and n2, then concatenate with n3 *)
  let%op inner = (n1, n2) ++^ "a; b => a^b" in
  let%op nested = sin ((inner, n3) ++^ "a; b => a^b") in
  let%op loss_n = nested ++ "...|... => |->0" in

  let ctx_n = Context.auto () in

  let ctx =
    Train.update_once
      ~requests:(stored_result_and_grads nested [ n1; n2; n3 ])
      ~output_cd_file:false ctx_n loss_n
  in

  printf "--- Input tensors ---\n%!";
  printf "n1 = [1.0, 2.0] (dim 2)\n%!";
  printf "n2 = [3.0, 4.0, 5.0] (dim 3)\n%!";
  printf "n3 = [6.0, 7.0] (dim 2)\n%!";
  printf "\n--- Forward pass: sin(((n1, n2) ++^ \"a; b => a^b\", n3) ++^ \"a; b => a^b\") ---\n%!";
  printf "Nested concatenation result (after sin):\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx nested;

  printf "\n--- Backward pass: gradients ---\n%!";
  printf "Loss:\n%!";
  check_loss ctx "nested" ~n:7 loss_n;

  printf "\nGradient of n1:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx n1;

  printf "\nGradient of n2:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx n2;

  printf "\nGradient of n3:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx n3;

  printf "\n=== Boundary Unit Dim: First Component Dim 1 ===\n\n%!";
  (* First component has dim 1 (boundary position) *)
  let b1 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 1.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 1 ] ()
  in
  let b2 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 2.0; 3.0; 4.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 3 ] ()
  in
  let b3 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 5.0; 6.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in

  let%op result_b1 = sin ((b1, b2, b3) ++^ "a; b; c => a^b^c") in
  let%op loss_b1 = result_b1 ++ "...|... => |->0" in

  let ctx_b1 = Context.auto () in

  let ctx =
    Train.update_once
      ~requests:(stored_result_and_grads result_b1 [ b1; b2; b3 ])
      ~output_cd_file:false ctx_b1 loss_b1
  in

  printf "--- Input tensors ---\n%!";
  printf "b1 = [1.0] (dim 1)\n%!";
  printf "b2 = [2.0, 3.0, 4.0] (dim 3)\n%!";
  printf "b3 = [5.0, 6.0] (dim 2)\n%!";
  printf "\n--- Forward pass ---\n%!";
  printf "Concatenated result (after sin):\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx result_b1;

  printf "\n--- Backward pass: gradients ---\n%!";
  printf "\nGradient of b1:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx b1;

  printf "\nGradient of b2:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx b2;

  printf "\nGradient of b3:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx b3;

  printf "\n=== Boundary Unit Dim: Last Component Dim 1 ===\n\n%!";
  (* Last component has dim 1 (boundary position) *)
  let l1 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 1.0; 2.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 2 ] ()
  in
  let l2 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 3.0; 4.0; 5.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 3 ] ()
  in
  let l3 =
    Tensor.ndarray ~grad_spec:Tensor.Require_grad [| 6.0 |] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ 1 ] ()
  in

  let%op result_l = sin ((l1, l2, l3) ++^ "a; b; c => a^b^c") in
  let%op loss_l = result_l ++ "...|... => |->0" in

  let ctx_l = Context.auto () in

  let ctx =
    Train.update_once
      ~requests:(stored_result_and_grads result_l [ l1; l2; l3 ])
      ~output_cd_file:false ctx_l loss_l
  in

  printf "--- Input tensors ---\n%!";
  printf "l1 = [1.0, 2.0] (dim 2)\n%!";
  printf "l2 = [3.0, 4.0, 5.0] (dim 3)\n%!";
  printf "l3 = [6.0] (dim 1)\n%!";
  printf "\n--- Forward pass ---\n%!";
  printf "Concatenated result (after sin):\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx result_l;

  printf "\n--- Backward pass: gradients ---\n%!";
  printf "\nGradient of l1:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx l1;

  printf "\nGradient of l2:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx l2;

  printf "\nGradient of l3:\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx l3;

  printf "\n=== Concatenation Graph Test Complete ===\n%!"
