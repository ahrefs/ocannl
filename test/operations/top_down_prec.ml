(* A simple demo of using the Threefry4x32 PRNG in OCANNL *)

open Base
module Train = Ocannl.Train
open Ocannl.Nn_blocks.DSL_modules
module Tn = Ir.Tnode

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op d = ({ a = [ 2 ] } + { b = [ 2 ] }) *. { c = [ 2 ] } in
  Tn.update_prec b.value Ir.Ops.half;
  Tn.update_prec d.value Ir.Ops.bfloat16;
  (* Even when the default precision is single, c is bfloat16 and a is half. *)
  let ctx =
    Ocannl.Train.forward_once
      ~requests:(Set.to_list d.forward.embedded_nodes |> List.map ~f:(fun tn -> (tn, Tn.Observe)))
      ctx d
  in
  Train.printf_tree ctx d
