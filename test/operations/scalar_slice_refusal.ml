open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* A slice fetch needs a leading axis on its source, whether the source's dims are already forced or
   still lazy (gh-ocannl-2763). The lazy cases leave the source's dims unforced up to the slice's
   construction, so they reach the check through the source's open shape. *)

let batch_idx () = fst (Ir.Indexing.get_static_symbol ~static_range:1 Ir.Indexing.Empty)

let slice_of ?batch_dims ?input_dims ?output_dims sliced =
  Tensor.term
    ~fetch_op:(Slice { sliced; batch_idx = batch_idx () })
    ?batch_dims ?input_dims ?output_dims ~grad_spec:Prohibit_grad ()

let dims_lazy t = not (Lazy.is_val t.Tensor.value.Ir.Tnode.dims)
let refused case msg = Stdio.printf "%s: Shape_error: %s\n%!" case msg

let () =
  let forced =
    Tensor.term ~label:[ "forced_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  ignore (Lazy.force forced.Tensor.value.Ir.Tnode.dims : int array);
  match slice_of forced.Tensor.value with
  | _ -> Verdict.fail "slicing a forced 0-D source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) -> refused "forced" msg

(* The source's rows are closed at construction while its dims stay lazy: refused when the slice is
   built. *)
let () =
  let source =
    Tensor.term ~label:[ "lazy_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  match slice_of source.Tensor.value with
  | _ -> Verdict.fail "slicing a lazy 0-D source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "lazy: the source's dims were still unforced at the slice" (dims_lazy source);
      refused "lazy" msg

(* A gradient node has an id of its own but reads its dims from the value's open shape. *)
let () =
  let source =
    Tensor.term ~label:[ "grad_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Require_grad ()
  in
  let grad = (Option.value_exn source.Tensor.diff).grad in
  match slice_of grad with
  | _ -> Verdict.fail "slicing a lazy 0-D gradient unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "grad: the gradient's dims were still unforced at the slice"
        (not (Lazy.is_val grad.Ir.Tnode.dims));
      refused "grad" msg

(* A hand-made node sharing an open scalar's id is not that scalar: its own dims [2] decide, so the
   slice stands. *)
let () =
  let scalar =
    Tensor.term ~label:[ "id_owner" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  let node =
    Ir.Tnode.create ~namespace:"scalar_slice_refusal" (Ir.Tnode.Default Ir.Ops.single)
      ~id:scalar.Tensor.value.Ir.Tnode.id ~label:[ "same_id_node" ]
      ~unpadded_dims:(lazy [| 2 |])
      ~padding:(lazy None)
      ()
  in
  let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[] node in
  p "same id: the node's dims were still unforced at the slice" (not (Lazy.is_val node.dims));
  let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
  Stdio.printf "same id: slice dims [%s]\n"
    (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))

(* A lazy source with a leading axis keeps slicing: the result drops that axis. *)
let () =
  let source =
    Tensor.term ~label:[ "ranked_source" ] ~batch_dims:[ 2 ] ~input_dims:[] ~output_dims:[ 3 ]
      ~grad_spec:Prohibit_grad ()
  in
  let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] source.Tensor.value in
  p "ranked: the source's dims were still unforced at the slice" (dims_lazy source);
  let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
  Stdio.printf "ranked: slice dims [%s]\n"
    (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))

(* A closure commits the source's shape without forcing its node's dims: the committed rows
   decide. *)
let () =
  let source =
    Tensor.term ~label:[ "closed_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  ignore (Shape.to_dims source.Tensor.shape : int array);
  match slice_of source.Tensor.value with
  | _ -> Verdict.fail "slicing a closed 0-D source with lazy dims unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "closed: the source's dims were still unforced at the slice" (dims_lazy source);
      refused "closed" msg

(* The source's rank is still open when the slice is built and closes to 0-D: refused by the closure
   that settles it. Last, since a failed closure taints the session. *)
let () =
  let source = Tensor.term ~label:[ "open_source" ] ~grad_spec:Prohibit_grad () in
  let slice = slice_of source.Tensor.value in
  p "closure: the source's dims were still unforced at the slice" (dims_lazy source);
  match Lazy.force slice.Tensor.value.Ir.Tnode.dims with
  | _ -> Verdict.fail "a slice over a source closing to 0-D unexpectedly closed"
  | exception Row.Shape_error (msg, _) -> refused "closure" msg
