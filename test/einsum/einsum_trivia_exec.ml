open Base
open Ocannl
module Tn = Ir.Tnode
module IDX = Train.IDX
module CDSL = Train.CDSL
open Nn_blocks.DSL_modules

module type Backend = Ir.Backend_intf.Backend

(* A standalone-executable version of einsum_trivia.ml. *)

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let hey = TDSL.range_of_shape ~batch_dims:[ 2 ] ~input_dims:[ 3 ] ~output_dims:[ 4 ] () in
  let%op ho = hey ++ "b|i->o => o|b->i" in
  let ctx = Train.forward_once ctx ho in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho;
  let hey2 =
    TDSL.range_of_shape ~batch_dims:[ 2; 3 ] ~input_dims:[ 4; 5 ] ~output_dims:[ 6; 7 ] ()
  in
  let%op ho2 = hey2 ++ "ab|cd->ef => cf|ae->db" in
  let ctx = Train.forward_once ctx ho2 in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho2;
  let a = TDSL.range_of_shape ~batch_dims:[ 3 ] ~input_dims:[ 4 ] ~output_dims:[ 2 ] () in
  let b = TDSL.range_of_shape ~batch_dims:[ 3 ] ~input_dims:[ 1 ] ~output_dims:[ 4 ] () in
  let%op c = a +* "...|i->1; ...|...->i => ...|->i" b in
  let ctx = Train.forward_once ctx c in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let hey = TDSL.range_of_shape ~batch_dims:[ 2 ] ~input_dims:[ 3 ] ~output_dims:[ 4 ] () in
  let%op ho = hey ++ "b|i->o => b|i" in
  let ctx = Train.forward_once ctx ho in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho;
  let hey2 =
    TDSL.range_of_shape ~batch_dims:[ 2; 3 ] ~input_dims:[ 4; 5 ] ~output_dims:[ 6; 7 ] ()
  in
  let%op ho2 = hey2 ++ "ab|cd->ef => c|a->d" in
  let ctx = Train.forward_once ctx ho2 in
  (* Axis 5 of hey2, i.e. d in the einsum spec, has the lowest variation (progresses by 1), that's
     why axis 1 of ho2 appears nearly constant. *)
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho2

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let a = TDSL.range_of_shape ~batch_dims:[] ~input_dims:[] ~output_dims:[ 2 ] () in
  let b = TDSL.range_of_shape ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] () in
  let%op c = a + 1 +* "i; j => i->j" b in
  let ctx = Train.forward_once ctx c in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c;
  let a = TDSL.range_of_shape ~batch_dims:[ 2 ] ~input_dims:[ 3 ] ~output_dims:[ 4 ] () in
  let b = TDSL.range_of_shape ~batch_dims:[ 5 ] ~input_dims:[ 6 ] ~output_dims:[ 7 ] () in
  let%op c = a +* "i|j->k; l|m->n => il|jm->kn" b in
  let ctx = Train.forward_once ctx c in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let a = TDSL.range_of_shape ~batch_dims:[ 2 ] ~input_dims:[ 3 ] ~output_dims:[ 4 ] () in
  let b = TDSL.range_of_shape ~batch_dims:[ 2 ] ~input_dims:[ 4 ] ~output_dims:[ 5 ] () in
  let%op a2 = a +* "b|i->o; b|i->o => b|i->o" a in
  let ctx = Train.forward_once ctx a2 in
  let%op c = b +* "b|h->o; b|i->h => b|i->o" a in
  let ctx = Train.forward_once ctx c in
  let%op d = a +* "a|i->h; b|h->o => ab|i->o" b in
  let ctx = Train.forward_once ctx d in
  let%op e = a +* "b|i->h; b|h->o => i->o" b in
  let ctx = Train.forward_once ctx e in
  let%op f = a +* "a|i->h; b|h->o => i->o" b in
  let ctx = Train.forward_once ctx f in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx a2;
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c;
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx d;
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx e;
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx f

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let hey = TDSL.range_of_shape ~batch_dims:[ 2 ] ~input_dims:[ 3 ] ~output_dims:[ 4 ] () in
  let%op ho = hey ++ "...|i->o => ...|o->i" in
  let hey_ctx = Train.forward_once ctx ho in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho;
  let%op ho2 = hey ++ "b|...->o => o|...->b" in
  ignore (Train.forward_once hey_ctx ho2);
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho2;

  let hey2 =
    TDSL.range_of_shape ~batch_dims:[ 2; 3 ] ~input_dims:[ 4; 5 ] ~output_dims:[ 6; 7 ] ()
  in
  let%op ho3 = hey2 ++ "...b|...i->...o => ...i|...o->...b" in
  let hey2_ctx = Train.forward_once ctx ho3 in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho3;
  let%op ho4 = hey2 ++ "...b|...i->...o => i|o->b" in
  ignore (Train.forward_once hey2_ctx ho4);
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho4;
  let%op ho5 = hey ++ "...|...->...o => |->o" in
  ignore (Train.forward_once hey_ctx ho5);
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho5;
  let hey3 = TDSL.range_of_shape ~output_dims:[ 3; 4 ] () in
  let%op ho6 = hey3 ++ "...|...->...o => |->o" in
  let ctx = Train.forward_once ctx ho6 in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho6;
  (* Broadcast with a shift. *)
  let hey4 = TDSL.range_of_shape ~input_dims:[ 2 ] ~output_dims:[ 3; 4 ] () in
  let%op ho7 = hey4 ++ "i->...o => ...io" in
  let ctx = Train.forward_once ctx ho7 in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho7

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let a = TDSL.range_of_shape ~batch_dims:[ 3 ] ~input_dims:[ 4 ] ~output_dims:[ 2 ] () in
  let b = TDSL.range_of_shape ~batch_dims:[ 3 ] ~input_dims:[ 1 ] ~output_dims:[ 4 ] () in
  let%op c = a +* "...|i->...; ...|...->i => ...|->i" b in
  let ctx = Train.forward_once ctx c in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c;
  (* Broadcast with a shift. *)
  let d = TDSL.range_of_shape ~input_dims:[ 2 ] ~output_dims:[ 3 ] () in
  let e = TDSL.range_of_shape ~input_dims:[ 4 ] ~output_dims:[ 3 ] () in
  let%op f = d +* "i->...;j->... => ...ij" e in
  let ctx = Train.forward_once ctx f in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx f

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let hey = TDSL.range_of_shape ~batch_dims:[ 2 ] ~input_dims:[ 3 ] ~output_dims:[ 4 ] () in
  let%op ho = hey ++ "...|1->... => ...|..." in
  let ctx = Train.forward_once ctx ho in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho;
  let%op ho2 = hey ++ "...|...->... => ...|...->0" in
  let ctx = Train.forward_once ctx ho2 in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho2;

  let hey2 = TDSL.range_of_shape ~input_dims:[ 2 ] ~output_dims:[ 3 ] () in
  let%op ho3 = hey2 ++ "...|...->... => |->0" in
  let ctx = Train.forward_once ctx ho3 in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho3;
  let%op ho4 = hey2 ++ "i->j => i0j" in
  let ctx = Train.forward_once ctx ho4 in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ho4

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let a = TDSL.range_of_shape ~batch_dims:[ 3 ] ~input_dims:[ 4 ] ~output_dims:[ 2 ] () in
  let b = TDSL.range_of_shape ~batch_dims:[ 3 ] ~input_dims:[ 1 ] ~output_dims:[ 4 ] () in
  let%op c = a +* "...|i->1; ...|...->i => ...|->i" b in
  let ctx = Train.forward_once ctx c in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let ri = TDSL.range 4 in
  let%op ti = ri ++ "i=>i0" in
  (* Write position 2 of ti, otherwise shape inference concludes it's dim-1 and broadcasted. *)
  let%cd _ = ti =: 0 ++ "i=>i2" in
  let rj = TDSL.range 5 in
  let%op tj = rj ++ "j=>j1" in
  let rk = TDSL.range 6 in
  let%op tk = rk ++ "k=>k2" in
  let positions = TDSL.outer_sum "ijl;kl=>ijkl" (TDSL.outer_sum "il;jl=>ijl" ti tj ()) tk () in
  let ctx =
    Train.forward_once
      ~requests:[ (ti.value, Observe); (tk.value, Materialize); (tk.value, Observe) ]
      ctx positions
  in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx positions;
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx ti;
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx tk

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let a =
    TDSL.range_of_shape ~label:[ "a" ] ~batch_dims:[ 3 ] ~input_dims:[ 4 ] ~output_dims:[ 2 ] ()
  in
  let b =
    TDSL.range_of_shape ~label:[ "b" ] ~batch_dims:[ 3 ] ~input_dims:[ 2; 3 ] ~output_dims:[ 4 ] ()
  in
  let%op c = a +* "...|i->1; ...|j...->i => ...|->ij" b in
  let ctx = Train.forward_once ctx c in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in

  let a = TDSL.range_of_shape ~label:[ "a" ] ~input_dims:[ 2 ] ~output_dims:[ 2 ] () in
  let b = TDSL.range_of_shape ~label:[ "b" ] ~input_dims:[ 2; 3; 4 ] ~output_dims:[ 2 ] () in
  let%op c = a +* "i->1; ij...->0 => ...->ji" b in
  let ctx = Train.forward_once ctx c in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx c
