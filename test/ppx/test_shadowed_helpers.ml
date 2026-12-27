(* The caller only opens the DSL and can shadow the names used by its expansions. *)
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Option = struct end
module Float = struct end
module List = struct end
module Lazy = struct end
module String = struct end

let ( @ ) () () = ()
let ( ^ ) () () = ()
let ( @@ ) () () = ()
let raise () = ()
let _ = (( @ ), ( ^ ), ( @@ ), raise)

(* The projection callbacks can be type-checked without running a merge-buffer computation. *)
let _projected t1 t2 t3 =
  let%cd build ~t ~projections =
    v =: id t1.value ~projections;
    { work_pspace } =: v1;
    v =: g1 + g2;
    v =: fma g1 g2 g3;
    v =: t1.grad.merge ~projections
  in
  build

let%cd _wrapped_gradients ~t ~t1 ~t2 ~projections pick_first =
  v =: (if pick_first then t1 else t2).grad ~projections;
  v =: (if pick_first then t1 else t2).grad.merge ~projections

let%cd _zero_gradients (x : Tensor.t) = x.zero_grads
let%op _layer ~label () x = ({ w } *. x) + { bias = 2 }
let%op _renamed ~binding_label ~label () x = (x **. 2) + 1
let%op _embedded n () x = { scale = !..n } *. x
let%op _late ~label (n : int) = !..n + 1

let () =
  let%op out = [ 1; 2 ] + 3 in
  let ctx = Ocannl.Train.forward_once (Context.cpu ()) out in
  p "%op integer scalar and vector literals evaluate to [4; 5]"
    (Context.get_values ctx out.Tensor.value = [| 4.0; 5.0 |])

let () =
  Tensor.unsafe_reinitialize ();
  let%cd input = 2 **. 3 in
  let dst = NTDSL.term ~label:[ "dst" ] () in
  let%cd step =
    ~~("copy" input;
       dst =: input)
  in
  let ctx, routine = Ocannl.Train.to_routine (Context.cpu ()) Ir.Indexing.Empty step in
  Ocannl.Train.run ctx routine;
  p "%cd commented assignment copies the value 8"
    (Context.get_values ctx dst.Tensor.value = [| 8.0 |])
