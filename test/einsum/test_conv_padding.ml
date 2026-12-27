open! Base
open! Ocannl
open! Nn_blocks.DSL_modules
open Stdio

let conv2d = Nn_blocks.conv2d

(** Test that conv2d with use_padding=true preserves spatial dimensions.

    With use_padding=true, the output spatial dimensions should match input/stride. For stride=1 and
    any kernel_size, output should have the same spatial dims as input. *)
let test_conv2d_padding_preserves_dims () =
  printf "Testing conv2d with use_padding=true preserves dimensions...\n%!";
  Tensor.unsafe_reinitialize ();

  (* Create a simple 5x5 input with 1 channel *)
  let input = TDSL.range_of_shape ~output_dims:[ 5; 5; 1 ] () in

  (* Apply conv2d with kernel_size=3, stride=1, use_padding=true, out_channels=4 *)
  let%op output =
    conv2d ~label:[ "test_conv" ] ~kernel_size:3 ~stride:1 ~use_padding:true ~out_channels:4 ()
      input
  in

  let ctx = Context.auto () in
  let ctx = Train.forward_once ctx output in

  printf "Input shape: 5x5x1\n%!";
  printf "Kernel size: 3x3\n%!";
  printf "Stride: 1\n%!";
  printf "use_padding: true\n%!";
  printf "out_channels: 4\n%!";
  printf "Expected output spatial dims: 5x5 (same as input)\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx output;
  printf "\n%!"

(** Test that conv2d with use_padding=false reduces spatial dimensions.

    With use_padding=false, the output spatial dimensions should be reduced by (kernel_size - 1).
    For 5x5 input, kernel_size=3, stride=1: output should be 3x3. *)
let test_conv2d_no_padding_reduces_dims () =
  printf "Testing conv2d with use_padding=false reduces dimensions...\n%!";
  Tensor.unsafe_reinitialize ();

  (* Create a simple 5x5 input with 1 channel *)
  let input = TDSL.range_of_shape ~output_dims:[ 5; 5; 1 ] () in

  (* Apply conv2d with kernel_size=3, stride=1, use_padding=false, out_channels=4 *)
  let%op output =
    conv2d ~label:[ "test_conv" ] ~kernel_size:3 ~stride:1 ~use_padding:false ~out_channels:4 ()
      input
  in

  let ctx = Context.auto () in
  let ctx = Train.forward_once ctx output in

  printf "Input shape: 5x5x1\n%!";
  printf "Kernel size: 3x3\n%!";
  printf "Stride: 1\n%!";
  printf "use_padding: false\n%!";
  printf "out_channels: 4\n%!";
  printf "Expected output spatial dims: 3x3 (reduced by kernel_size-1)\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx output;
  printf "\n%!"

(** Test conv2d with stride=2 and use_padding=true.

    With stride=2 and use_padding=true, output dims should be ceil(input/stride). For 6x6 input,
    stride=2: output should be 3x3. *)
let test_conv2d_stride_with_padding () =
  printf "Testing conv2d with stride=2 and use_padding=true...\n%!";
  Tensor.unsafe_reinitialize ();

  (* Create a 6x6 input with 1 channel *)
  let input = TDSL.range_of_shape ~output_dims:[ 6; 6; 1 ] () in

  (* Apply conv2d with kernel_size=3, stride=2, use_padding=true, out_channels=4 *)
  let%op output =
    conv2d ~label:[ "test_conv" ] ~kernel_size:3 ~stride:2 ~use_padding:true ~out_channels:4 ()
      input
  in

  let ctx = Context.auto () in
  let ctx = Train.forward_once ctx output in

  printf "Input shape: 6x6x1\n%!";
  printf "Kernel size: 3x3\n%!";
  printf "Stride: 2\n%!";
  printf "use_padding: true\n%!";
  printf "out_channels: 4\n%!";
  printf "Expected output spatial dims: 3x3 (input/stride)\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx output;
  printf "\nInput: %s\n%!" @@ Ir.Tnode.dims_to_string input.value

(** Test backpropagation for conv2d with stride=2 and use_padding=true.

    This tests that shape inference works correctly during backpropagation for strided convolutions
    with padding. *)
let test_conv2d_stride_with_padding_backprop () =
  printf "\nTesting backprop for conv2d with stride=2 and use_padding=true...\n%!";
  Tensor.unsafe_reinitialize ();

  (* Create a 6x6 input with 1 channel *)
  let input = TDSL.range_of_shape ~output_dims:[ 6; 6; 1 ] () in

  (* Apply conv2d with kernel_size=3, stride=2, use_padding=true, out_channels=4 *)
  let%op output =
    conv2d ~label:[ "test_conv" ] ~kernel_size:3 ~stride:2 ~use_padding:true ~out_channels:4 ()
      input
  in
  (* Sum to scalar for backprop *)
  let%op loss = output ++ "...|... => |->0" in

  let ctx = Context.auto () in
  let loss_grad = (Option.value_exn ~here:[%here] loss.Tensor.diff).Tensor.grad in
  let ctx = Train.update_once ~requests:[ (loss_grad, Observe) ] ctx loss in

  printf "Input shape: 6x6x1\n%!";
  printf "Kernel size: 3x3\n%!";
  printf "Stride: 2\n%!";
  printf "use_padding: true\n%!";
  printf "out_channels: 4\n%!";
  printf "Backprop completed successfully!\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx loss

(** Test conv2d with stride=2 and use_padding=false.

    With stride=2 and use_padding=false, output dims are (input - kernel) / stride + 1. IMPORTANT:
    For no-padding convolutions, (input - kernel) must be divisible by stride. For 9x9 input,
    kernel_size=3, stride=2: (9-3)/2 + 1 = 4, so output should be 4x4. *)
let test_conv2d_stride_without_padding () =
  printf "Testing conv2d with stride=2 and use_padding=false...\n%!";
  Tensor.unsafe_reinitialize ();

  (* Create a 9x9 input with 1 channel - sized for stride=2, kernel=3 without padding. For
     no-padding conv: (input - kernel) must be divisible by stride. (9 - 3) = 6, 6 % 2 = 0 ✓ *)
  let input = TDSL.range_of_shape ~output_dims:[ 9; 9; 1 ] () in

  (* Apply conv2d with kernel_size=3, stride=2, use_padding=false, out_channels=4 *)
  let%op output =
    conv2d ~label:[ "test_conv" ] ~kernel_size:3 ~stride:2 ~use_padding:false ~out_channels:4 ()
      input
  in

  let ctx = Context.auto () in
  let ctx = Train.forward_once ctx output in

  printf "Input shape: 9x9x1\n%!";
  printf "Kernel size: 3x3\n%!";
  printf "Stride: 2\n%!";
  printf "use_padding: false\n%!";
  printf "out_channels: 4\n%!";
  printf "Expected output spatial dims: 4x4 ((9-3)/2 + 1)\n%!";
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx output;
  printf "\n%!"

(** Test backpropagation for conv2d with stride=2 and use_padding=false.

    This tests that shape inference works correctly during backpropagation for strided convolutions
    without padding.

    IMPORTANT: For no-padding convolutions, (input - kernel) must be divisible by stride, otherwise
    shape inference will fail with "incompatible stride" error. *)
let test_conv2d_stride_without_padding_backprop () =
  printf "\nTesting backprop for conv2d with stride=2 and use_padding=false...\n%!";
  Tensor.unsafe_reinitialize ();

  let input_size = 9 and stride = 2 and kernel_size = 3 and out_channels = 4 in
  let output_size = ((input_size - kernel_size) / stride) + 1 in
  let input = TDSL.range_of_shape ~output_dims:[ input_size; input_size; 1 ] () in

  let%op output =
    conv2d ~label:[ "test_conv" ] ~kernel_size ~stride ~use_padding:false ~out_channels () input
  in
  (* Sum to scalar for backprop *)
  let%op loss = output ++ "...|... => |->0" in

  let ctx = Context.auto () in
  let grad_of t = (Option.value_exn ~here:[%here] t.Tensor.diff).grad in
  let param_grad name =
    Test_utils.Node_lookup.find_by_component_exn (Set.to_list output.params)
      ~tnode:(fun t -> t.Tensor.value)
      name
    |> grad_of
  in
  let bias_grad = param_grad "bias" and kernel_grad = param_grad "kernel" in
  let loss_grad = grad_of loss in
  let requests =
    List.concat_map [ loss_grad; bias_grad; kernel_grad ] ~f:(fun node ->
        [ (node, Ir.Tnode.Materialize); (node, Ir.Tnode.Observe) ])
  in
  let ctx = Train.update_once ~requests ~output_cd_file:false ctx loss in

  printf "Input shape: 9x9x1\n%!";
  printf "Kernel size: 3x3\n%!";
  printf "Stride: 2\n%!";
  printf "use_padding: false\n%!";
  printf "out_channels: 4\n%!";
  printf "Expected output shape: 4x4 ((9-3)/2 + 1)\n%!";
  eprintf "Unpadded convolution loss %.9g (not part of the golden)\n%!"
    (Context.get_value ctx loss.value [| 0 |]);
  printf "Loss gradient: %s\n%!" (Float.to_string (Context.get_value ctx loss_grad [| 0 |]));

  (* Each output contributes 1 to its bias and the corresponding input cell to its kernel gradient.
     Kernel storage orders output channels before the input axes kh, kw and ic. Use the fixture's
     row-major range so a bad input fetch cannot also change the expected gradient. *)
  let expected_at_offset kh kw =
    let total = ref 0 in
    for oh = 0 to output_size - 1 do
      for ow = 0 to output_size - 1 do
        let row = (stride * oh) + kh and col = (stride * ow) + kw in
        total := !total + (row * input_size) + col
      done
    done;
    Float.of_int !total
  in
  let expected_channel =
    List.init kernel_size ~f:(fun kh -> Array.init kernel_size ~f:(expected_at_offset kh))
    |> Array.concat
  in
  let expected_kernel = Array.concat (List.init out_channels ~f:(fun _ -> expected_channel)) in
  let expected_bias = Array.create ~len:out_channels (Float.of_int (output_size * output_size)) in
  Verdict.p_all2 "unpadded convolution bias gradient counts every output position"
    (Context.get_values ctx bias_grad)
    expected_bias ~f:Float.equal;
  Verdict.p_all2 "unpadded convolution kernel gradient sums strided input cells"
    (Context.get_values ctx kernel_grad)
    expected_kernel ~f:Float.equal

let () =
  test_conv2d_padding_preserves_dims ();
  test_conv2d_no_padding_reduces_dims ();
  test_conv2d_stride_with_padding ();
  test_conv2d_stride_with_padding_backprop ();
  test_conv2d_stride_without_padding ();
  test_conv2d_stride_without_padding_backprop ();
  printf "\nAll conv padding tests completed!\n%!"
