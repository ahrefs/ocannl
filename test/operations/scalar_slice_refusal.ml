open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* A slice fetch needs a leading axis on its source, whether the source's dims are already forced or
   still lazy (gh-ocannl-2763). The lazy cases leave the source's dims unforced up to the slice's
   construction, so they reach the check through the source's open shape. *)

let batch_idx () = fst (Ir.Indexing.get_static_symbol ~static_range:1 Ir.Indexing.Empty)

let slice_of ?batch_dims ?input_dims ?output_dims source =
  Tensor.term
    ~fetch_op:(Slice { sliced = source.Tensor.value; batch_idx = batch_idx () })
    ?batch_dims ?input_dims ?output_dims ~grad_spec:Prohibit_grad ()

let dims_lazy t = not (Lazy.is_val t.Tensor.value.Ir.Tnode.dims)
let refused case msg = Stdio.printf "%s: Shape_error: %s\n%!" case msg

let () =
  let forced =
    Tensor.term ~label:[ "forced_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  ignore (Lazy.force forced.Tensor.value.Ir.Tnode.dims : int array);
  match slice_of forced with
  | _ -> Verdict.fail "slicing a forced 0-D source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) -> refused "forced" msg

(* The source's rows are closed at construction while its dims stay lazy: refused when the slice is
   built. *)
let () =
  let source =
    Tensor.term ~label:[ "lazy_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  match slice_of source with
  | _ -> Verdict.fail "slicing a lazy 0-D source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "lazy: the source's dims were still unforced at the slice" (dims_lazy source);
      refused "lazy" msg

(* A lazy source with a leading axis keeps slicing: the result drops that axis. *)
let () =
  let source =
    Tensor.term ~label:[ "ranked_source" ] ~batch_dims:[ 2 ] ~input_dims:[] ~output_dims:[ 3 ]
      ~grad_spec:Prohibit_grad ()
  in
  let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] source in
  p "ranked: the source's dims were still unforced at the slice" (dims_lazy source);
  let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
  Stdio.printf "ranked: slice dims [%s]\n"
    (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))

(* The source's rank is still open when the slice is built and closes to 0-D: refused by the closure
   that settles it. Last, since a failed closure taints the session. *)
let () =
  let source = Tensor.term ~label:[ "open_source" ] ~grad_spec:Prohibit_grad () in
  let slice = slice_of source in
  p "closure: the source's dims were still unforced at the slice" (dims_lazy source);
  match Lazy.force slice.Tensor.value.Ir.Tnode.dims with
  | _ -> Verdict.fail "a slice over a source closing to 0-D unexpectedly closed"
  | exception Row.Shape_error (msg, _) -> refused "closure" msg
