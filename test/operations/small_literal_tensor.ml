open! Base
open! Ocannl
open! Nn_blocks.DSL_modules

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op hey = [ (1, 2, 3); (4, 5, 6) ] in
  let ctx = Train.forward_once ctx hey in
  (* Placement here is [Ir.Tnode.Placements.get (Context.placements ctx) hey.value]. *)
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ~style:`Inline ctx hey;
  let%op hoo = [| [ 1; 2; 3 ]; [ 4; 5; 6 ] |] in
  let ctx = Train.forward_once ctx hoo in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ~style:`Inline ctx hoo
