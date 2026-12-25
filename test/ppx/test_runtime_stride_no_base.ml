(* Compile and execution control for runtime einsum stride reconstruction without [Base] in scope
   (gh-ocannl-3028): opens only [Ocannl.Nn_blocks.DSL_modules] (and [Verdict.Claims]), with no [open
   Base], no [open Ocannl], and no [base] library dependency. *)

open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims

let project_op_operator a stride =
  let%op b = a ++ "b|stride*c => b|c" in
  b

let project_op_named a stride =
  let%op b = einsum1 "b|stride*c => b|c" a in
  b

let project_cd_operator a stride =
  let%cd b = a ++ "b|stride*c => b|c" in
  b

let project_cd_named a stride =
  let%cd b = einsum1 "b|stride*c => b|c" a in
  b

let assign_cd_operator out a stride =
  let%cd step = out =: a ++ "b|stride*c => b|c" in
  step

let assign_cd_named out a stride =
  let%cd step = out =: einsum1 "b|stride*c => b|c" a in
  step

(* Generated reconstruction must also stay independent of shadowed [String] and [Int] modules. *)
module Shadowed = struct
  module String = struct end
  module Int = struct end

  let project_op_operator a stride =
    let%op b = a ++ "b|stride*c => b|c" in
    b

  let project_op_named a stride =
    let%op b = einsum1 "b|stride*c => b|c" a in
    b

  let project_cd_operator a stride =
    let%cd b = a ++ "b|stride*c => b|c" in
    b

  let project_cd_named a stride =
    let%cd b = einsum1 "b|stride*c => b|c" a in
    b
end

let mk_input () =
  NTDSL.ndarray [| 1.0; 2.0; 3.0; 4.0; 5.0; 6.0 |] ~batch_dims:[ 1 ] ~output_dims:[ 6 ] ()

let check_tensor label ~stride ~expected build =
  Tensor.unsafe_reinitialize ();
  let a = mk_input () in
  let out = build a stride in
  let ctx = Ocannl.Train.forward_once (Context.cpu ()) out in
  let dims = Ir.Tnode.dims_array out.Tensor.value in
  let n = Stdlib.Array.length expected in
  let actual = Stdlib.Array.init n (fun i -> Context.get_value ctx out.Tensor.value [| 0; i |]) in
  p (Stdlib.Printf.sprintf "%s (stride=%d): output dims are 1x%d" label stride n) (dims = [| 1; n |]);
  p (Stdlib.Printf.sprintf "%s (stride=%d): strided values match" label stride) (actual = expected)

let check_cd_assign label ~stride ~expected build =
  Tensor.unsafe_reinitialize ();
  let a = mk_input () in
  let n = Stdlib.Array.length expected in
  let out = NTDSL.term ~label:[ "out" ] () in
  Ocannl.Train.set_materialized out.Tensor.value;
  let comp = build out a stride in
  let ctx, routine = Ocannl.Train.to_routine (Context.cpu ()) Ir.Indexing.Empty comp in
  Ocannl.Train.run ctx routine;
  let dims = Ir.Tnode.dims_array out.Tensor.value in
  let actual = Stdlib.Array.init n (fun i -> Context.get_value ctx out.Tensor.value [| 0; i |]) in
  p (Stdlib.Printf.sprintf "%s (stride=%d): output dims are 1x%d" label stride n) (dims = [| 1; n |]);
  p (Stdlib.Printf.sprintf "%s (stride=%d): strided values match" label stride) (actual = expected)

let () =
  let cases = [ (2, [| 1.0; 3.0; 5.0 |]); (3, [| 1.0; 4.0 |]) ] in
  Stdlib.List.iter
    (fun (stride, expected) ->
      check_tensor "%op operator" ~stride ~expected project_op_operator;
      check_tensor "%op named form" ~stride ~expected project_op_named;
      check_tensor "%cd operator" ~stride ~expected project_cd_operator;
      check_tensor "%cd named form" ~stride ~expected project_cd_named;
      check_cd_assign "%cd operator assignment" ~stride ~expected assign_cd_operator;
      check_cd_assign "%cd named form assignment" ~stride ~expected assign_cd_named;
      check_tensor "%op operator (shadowed String/Int)" ~stride ~expected
        Shadowed.project_op_operator;
      check_tensor "%op named form (shadowed String/Int)" ~stride ~expected
        Shadowed.project_op_named;
      check_tensor "%cd operator (shadowed String/Int)" ~stride ~expected
        Shadowed.project_cd_operator;
      check_tensor "%cd named form (shadowed String/Int)" ~stride ~expected
        Shadowed.project_cd_named)
    cases
