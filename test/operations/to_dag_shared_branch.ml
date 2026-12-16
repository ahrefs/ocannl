(* Control for TNS-15: [to_dag] accumulates its read list during the post-order planning traversal,
   independently of whether an ancestor is subsequently elided.

   Here [x] is a host-backed [Tensor.ndarray] whose forward code has already been handed out, so [x]
   never appears embedded anywhere. In [out = a + b] with [a = relu x] and [b = relu a], the first
   occurrence of [a] is non-embedded and is elided after planning visits its child [x]; the embedded
   occurrence of [a] under [b] then sees [x] as already visited. With a fresh context, reading [x]
   through [Host_init] forces [x]'s lazy dims and closes inference, matching the base recording
   pass. *)

open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims

let () =
  Tensor.unsafe_reinitialize ();
  let x =
    Tensor.ndarray (Array.init 20 ~f:Float.of_int) ~label:[ "dag_sb_x" ] ~batch_dims:[]
      ~input_dims:[] ~output_dims:[ 20 ] ()
  in
  ignore (Tensor.consume_forward_code x : Ir.Assignments.comp);
  let a = NTDSL.relu x ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let b = NTDSL.relu a ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let out = NTDSL.add a b ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  p "before to_printbox: host-backed leaf shape is still open" (not x.shape.Shape.closed);
  let ctx = Context.auto () in
  ignore (Tensor.to_printbox ~ctx ~with_grad:false ~depth:4 out : PrintBox.t);
  p "after to_printbox: shared-branch read forced host-backed leaf dims and closed inference"
    x.shape.Shape.closed;
  Context.release ctx
