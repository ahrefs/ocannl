open Ocannl.Operation.DSL_modules
open Verdict.Claims

let check name (t : Tensor.t) want =
  let requests = [ (t.value, Ir.Tnode.Observe) ] in
  let ctx = Ocannl.Train.forward_once ~requests (Context.auto ()) t in
  let got = Context.get_values ctx t.value in
  Context.release ctx;
  p_close name got want ~tol:(fun _ -> 0.)

let unary transpose_op op_asn input =
  let grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  Tensor.unop ~transpose_op ~op_asn ~grad_asn ~grad_spec:Tensor.Prohibit_grad input ()

let () =
  case "broadcast" (fun () ->
      Tensor.unsafe_reinitialize ();
      let a =
        NTDSL.ndarray [| 2.; 3. |] ~output_axes:[ (Row.bcast_if_1, 1); (Row.default_basis, 2) ] ()
      in
      let b =
        NTDSL.ndarray [| 5.; 7. |] ~output_axes:[ (Row.default_basis, 2); (Row.bcast_if_1, 1) ] ()
      in
      (* The two factors broadcast along different axes. Reading their product by RHS1 alone would
         repeat its first row. Give each factor its own projection. *)
      let%cd op_asn ~t ~t1 ~t2 ~projections = v =: v1 * v2 in
      let grad_asn ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Ir.Assignments.empty_comp in
      let t =
        Tensor.binop ~compose_op:Shape.Pointwise_bin ~op_asn ~grad_asn
          ~grad_spec:Tensor.Prohibit_grad a b ()
      in
      check "broadcast" t [| 10.; 15.; 14.; 21. |]);
  case "scale" (fun () ->
      Tensor.unsafe_reinitialize ();
      let x = NTDSL.ndarray [| 1.; 2.; 3. |] ~output_dims:[ 3 ] () in
      (* The number supplies no information about x. Name the input in the rule. *)
      let%cd op_asn ~t ~t1 ~projections = v =: 2 *. t1 in
      check "scale" (unary Shape.Pointwise_un op_asn x) [| 2.; 4.; 6. |]);
  case "transpose" (fun () ->
      Tensor.unsafe_reinitialize ();
      let a = NTDSL.ndarray [| 1.; 2.; 3.; 4. |] ~output_dims:[ 2; 2 ] () in
      let permute = Shape.Permute (Shape.einsum_spec "ij => ji", []) in
      (* RHS1 already transposes. Applying it to a transposed tensor would undo the permutation.
         Read the operand directly with that projection. *)
      let%cd op_asn ~t ~t1 ~projections = v =: v1 ~projections in
      check "transpose" (unary permute op_asn a) [| 1.; 3.; 2.; 4. |])
