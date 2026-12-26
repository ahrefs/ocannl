open Base
open Ocannl
module IDX = Train.IDX
module CDSL = Train.CDSL
open Nn_blocks.DSL_modules

module type Backend = Ir.Backend_intf.Backend

let inline_inner () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let a = TDSL.range_of_shape ~label:[ "a" ] ~input_dims:[ 5 ] ~output_dims:[ 3 ] () in
  let b = TDSL.range_of_shape ~label:[ "b" ] ~input_dims:[ 4 ] ~output_dims:[ 5 ] () in
  let%op c = (a * b) ++ "...|i->j => ...|ij" in
  let ctx = Train.forward_once ~requests:[ (a.value, Materialize); (b.value, Materialize) ] ctx c in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c;
  Stdio.printf "\n%!"

let inline_view () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let a = TDSL.range_of_shape ~label:[ "a" ] ~input_dims:[ 5 ] ~output_dims:[ 3 ] () in
  let b = TDSL.range_of_shape ~label:[ "b" ] ~input_dims:[ 4 ] ~output_dims:[ 5 ] () in
  let%op c1 = (a * b) ++ "...|i->j => ...|ij" in
  let%op d = c1 + 1 in
  (Ir.Low_level.virtualize_settings ()).inline_complex_computations <- false;
  let ctx =
    Train.forward_once
      ~requests:
        [ (a.value, Materialize); (a.value, Observe); (b.value, Materialize); (b.value, Observe) ]
      ctx d
  in
  Train.printf_tree ~here:[%here] ~with_grad:false ctx d;
  Stdio.printf "\n%!"

let () =
  inline_inner ();
  inline_view ()
