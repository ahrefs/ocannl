open! Base
open Ocannl.Nn_blocks.DSL_modules
module At = Ocannl_tensor.Operation.At

(* === Test 1: Deinterleave roundtrip === *)
let () =
  Stdio.printf "=== Test 1: Deinterleave roundtrip ===\n";
  let ctx = Context.auto () in
  let x_deint =
    NTDSL.init ~l:"x_deint" ~prec:Ir.Ops.single ~b:[] ~i:[] ~o:[ 6 ]
      ~f:(function [| i |] -> Float.of_int (i + 1) | _ -> assert false)
      ()
  in
  let%op roundtrip = interleave (deinterleave_even x_deint) (deinterleave_odd x_deint) in
  let ctx = Ocannl.Train.forward_once ctx roundtrip in
  Stdio.printf "Original: ";
  for i = 0 to 5 do
    Stdio.printf "%.0f " At.((ctx, x_deint).@{[| i |]})
  done;
  Stdio.printf "\nRoundtrip: ";
  for i = 0 to 5 do
    Stdio.printf "%.0f " At.((ctx, roundtrip).@{[| i |]})
  done;
  let ok = ref true in
  for i = 0 to 5 do
    if Float.(abs (At.((ctx, x_deint).@{[| i |]}) - At.((ctx, roundtrip).@{[| i |]})) > 1e-5) then
      ok := false
  done;
  (* Through [Verdict], so that a mismatch exits the run nonzero. Printed as `Match: %b` and exited
     0, as this line stood, the only gate was the golden diff -- and the first move on a failing
     golden diff is `dune promote`, which would have recorded `Match: false` as the expected output
     (gh-ocannl-601, gh-ocannl-668). *)
  Stdio.printf "\n";
  Verdict.p "deinterleave and interleave roundtrip to the original" !ok;
  Stdio.printf "\n"

(* === Test 2: RoPE basic shape and numeric === *)
let () =
  Tensor.unsafe_reinitialize ();
  Stdio.printf "=== Test 2: RoPE basic shape and numeric ===\n";
  let ctx = Context.auto () in
  let d_k = 4 in
  let seq_len = 3 in
  let freqs = Ocannl.Nn_blocks.rope_frequencies ~half_d:(d_k / 2) () in
  let positions = Ocannl.Nn_blocks.position_indices ~seq_len () in
  let x =
    NTDSL.init ~l:"x" ~prec:Ir.Ops.single ~b:[ seq_len ] ~i:[] ~o:[ d_k ]
      ~f:(function [| pos; i |] -> Float.of_int ((pos * d_k) + i + 1) | _ -> assert false)
      ()
  in
  let rotated = Ocannl.Nn_blocks.rope ~freqs ~positions x in
  let ctx = Ocannl.Train.forward_once ctx rotated in
  (* Position 0: identity (all angles = 0) *)
  Stdio.printf "Position 0 (should match [1,2,3,4]):\n";
  for i = 0 to d_k - 1 do
    Stdio.printf "  rotated[0,%d]=%.2f\n" i At.((ctx, rotated).@{[| 0; i |]})
  done;
  Stdio.printf "Position 1 (rotated [5,6,7,8]):\n";
  for i = 0 to d_k - 1 do
    Stdio.printf "  rotated[1,%d]=%.4f\n" i At.((ctx, rotated).@{[| 1; i |]})
  done;
  Stdio.printf "\n"

(* === Test 3: Sinusoidal encoding === *)
let () =
  Tensor.unsafe_reinitialize ();
  Stdio.printf "=== Test 3: Sinusoidal encoding ===\n";
  let ctx = Context.auto () in
  let enc = Ocannl.Nn_blocks.sinusoidal_position_encoding ~d_model:8 ~max_len:4 () in
  let ctx = Ocannl.Train.forward_once ctx enc in
  Stdio.printf "PE(0,0)=%.4f PE(0,1)=%.4f PE(1,0)=%.4f PE(1,1)=%.4f\n\n"
    At.((ctx, enc).@{[| 0; 0 |]})
    At.((ctx, enc).@{[| 0; 1 |]})
    At.((ctx, enc).@{[| 1; 0 |]})
    At.((ctx, enc).@{[| 1; 1 |]})

(* === Test 4: RoPE with multi_head_attention === *)
let () =
  Tensor.unsafe_reinitialize ();
  Stdio.printf "=== Test 4: RoPE attention ===\n";
  let ctx = Context.auto () in
  (* Follow existing attention_test.ml pattern: d_k = d_model *)
  let d_model = 16 in
  let num_heads = 2 in
  let d_k = d_model in
  let seq_len = 4 in
  let freqs = Ocannl.Nn_blocks.rope_frequencies ~half_d:(d_k / 2) () in
  let positions = Ocannl.Nn_blocks.position_indices ~seq_len () in
  let attn =
    Ocannl.Nn_blocks.multi_head_attention ~label:[ "rope_attn" ] ~num_heads ~d_k ~d_v:d_k
      ~pos_embed:(RoPE { freqs; positions })
      ()
  in
  let x =
    TDSL.range_of_shape ~label:[ "x" ] ~batch_dims:[ 1; seq_len ] ~input_dims:[]
      ~output_dims:[ d_model ] ()
  in
  let mask =
    NTDSL.init ~batch_alignment:`Suffix ~l:"mask" ~prec:Ir.Ops.single ~b:[ seq_len ] ~i:[ seq_len ]
      ~o:[]
      ~f:(function [| s; t |] -> if s >= t then 1. else 0. | _ -> assert false)
      ()
  in
  (* Add x to output to constrain output shape via shape inference, like attention_test.ml *)
  let%op out = x + attn ~train_step:None ~mask x in
  let _ctx = Ocannl.Train.forward_once ctx out in
  Stdio.printf "RoPE attention output shape: %s\n\n" (Shape.to_string_hum out.Tensor.shape)

(* PoPE test removed: PoPE requires doubling dimensionality (d → 2d), deferred to follow-up — see
   TODO in nn_blocks.ml *)

(* === Test 5: Gradient flow through RoPE === *)
let () =
  Tensor.unsafe_reinitialize ();
  Stdio.printf "=== Test 5: Gradient flow ===\n";
  let ctx = Context.auto () in
  let d_model = 16 in
  let num_heads = 2 in
  let d_k = d_model in
  let seq_len = 4 in
  let freqs = Ocannl.Nn_blocks.rope_frequencies ~half_d:(d_k / 2) () in
  let positions = Ocannl.Nn_blocks.position_indices ~seq_len () in
  let attn =
    Ocannl.Nn_blocks.multi_head_attention ~label:[ "grad_attn" ] ~num_heads ~d_k ~d_v:d_k
      ~pos_embed:(RoPE { freqs; positions })
      ()
  in
  let x =
    TDSL.range_of_shape ~label:[ "x" ] ~batch_dims:[ 1; seq_len ] ~input_dims:[]
      ~output_dims:[ d_model ] ()
  in
  let%op out = x + attn ~train_step:None x in
  let%op loss = out ++ "...|... => |->0" in
  let ctx = Ocannl.Train.update_once ctx loss in
  (* 2 decimals only: the loss is a float32 full-tensor sum of magnitude ~2e3, where one ULP is
     ~1.2e-4, so the 4th decimal depends on reduction order and differs across backends (e.g. hip's
     parallel reduction; cc and hip agree exactly when run at double precision). *)
  Stdio.printf "Loss: %.2f\n" At.((ctx, loss).@{[| 0 |]});
  (* Renamed so that [true] is the passing reading: in a golden a blessed regression and a designed
     negative are the same line (gh-ocannl-624). *)
  Verdict.p "freqs has no grad" (not (Option.is_some freqs.Tensor.diff));
  Verdict.p "positions has no grad" (not (Option.is_some positions.Tensor.diff));
  (* Verify that learnable params exist and have gradients allocated. This proves the backward pass
     through RoPE successfully allocated gradients for the attention weights (w_q, w_k, w_v,
     w_o). *)
  let num_params = Set.length loss.Tensor.params in
  let num_with_grad = Set.count loss.Tensor.params ~f:(fun p -> Option.is_some p.Tensor.diff) in
  Stdio.printf "learnable params: %d, with grad: %d (expect >0)\n" num_params num_with_grad;
  (* Verify loss is finite and non-zero — backward pass completed without NaN/inf *)
  let loss_val = At.((ctx, loss).@{[| 0 |]}) in
  Verdict.p "loss finite and nonzero" Float.(is_finite loss_val && abs loss_val > 1e-10);
  Stdio.printf "\n"

(* Transformer default regression is covered by transformer_test.ml *)
