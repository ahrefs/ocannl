(* A packed conversion's update step ([Transpose (Uint4x32_to_prec, _)]) reads its packing factor
   from the step's [result_prec], so [Shape.make_update_step] refuses one made without it. The
   refusal must come before anything is registered: [get_inequalities] marks the result shape used
   ([unmark_unused]) before it would reach the precision, and that mutation taints the session when
   propagation fails after it (gh-ocannl-1301). The result shape here is marked unused by
   [Shape.set_terminal], as a parameter's is, so a refusal at propagation would taint. The control
   is an unrelated operation completing afterwards with no rewind. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let () =
  let bits = Shape.make ~output_dims:[ 4 ] ~debug_name:"packed_bits" ~id:(-1) () in
  let result = Shape.make ~debug_name:"packed_result" ~id:(-1) () in
  Shape.set_terminal ~is_param:false result;
  let logic = Shape.Transpose (Shape.Uint4x32_to_prec, bits) in
  let refused =
    match Shape.make_update_step ~shape:result ~logic ~neutral_elem:None ~result_prec:None with
    | step -> (
        match ignore (Shape.propagate_shapes step : Shape.registered_step) with
        | () -> None
        | exception exn ->
            Stdio.eprintf "propagation raised: %s (not part of the golden)\n%!" (Exn.to_string exn);
            None)
    | exception Invalid_argument msg ->
        Stdio.eprintf "%s (not part of the golden)\n%!" msg;
        Some msg
  in
  p "make_update_step refuses a packed step without its result precision"
    (Option.exists refused ~f:(String.is_substring ~substring:"~result_prec"));
  p "the refusal leaves the shape session untainted" (Option.is_none (Shape.taint_provenance ()));
  let x =
    Tensor.term_init [| 1.; 2.; 3. |] ~label:[ "packed_x" ] ~grad_spec:Tensor.Prohibit_grad
      ~output_dims:[ 3 ] ()
  in
  let%op y = x *. 2. in
  let dims =
    match Lazy.force y.Tensor.value.Ir.Tnode.dims with
    | dims -> Some dims
    | exception exn ->
        Stdio.eprintf "the unrelated operation failed: %s (not part of the golden)\n%!"
          (Exn.to_string exn);
        None
  in
  p "an unrelated operation then closes its shape, with no rewind"
    (Option.exists dims ~f:(Array.equal Int.equal [| 3 |]))
