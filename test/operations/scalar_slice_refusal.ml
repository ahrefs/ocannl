open Ocannl.Operation.DSL_modules

let () =
  let scalar =
    Tensor.term ~label:[ "scalar_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  (* A slice fetch derives exact dimensions only from a source whose dimensions are already
     known. *)
  ignore (Lazy.force scalar.Tensor.value.Ir.Tnode.dims : int array);
  let batch_idx, _ = Ir.Indexing.get_static_symbol ~static_range:1 Ir.Indexing.Empty in
  match
    Tensor.term
      ~fetch_op:(Slice { sliced = scalar.Tensor.value; batch_idx })
      ~grad_spec:Prohibit_grad ()
  with
  | _ -> Verdict.fail "slicing a scalar unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) -> Stdio.printf "Shape_error: %s\n" msg
