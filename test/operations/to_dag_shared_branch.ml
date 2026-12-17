(* Regression test for B15 (follow-up to lukstafi/ocannl-staging#2789 / TNS-15): [to_dag] decides
   elision before visiting children, so a shared leaf first met under a hidden (elided) branch is
   still shown under its surviving occurrence rather than disappearing from the printout.

   Case 1: [x] is a host-backed [Tensor.ndarray] whose forward code has already been handed out, so
   [x] never appears embedded anywhere. In [out = a + b] with [a = relu x] and [b = relu a], the
   first occurrence of [a] is non-embedded and is elided before visiting [x]; the surviving embedded
   occurrence of [a] under [b] then shows [x] (and reads it through [Host_init], closing inference).

   Case 2: [y] is shared across an elided occurrence of [a2] and two surviving branches ([c2] and
   [b2 -> a2]); [y] is shown once under the first surviving branch and elided once under the second,
   rather than being elided under both. *)

open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims

let collect_lines (box : PrintBox.t) : string list =
  let acc = ref [] in
  let rec walk b =
    match PrintBox.view b with
    | PrintBox.Empty | PrintBox.Ext _ -> ()
    | PrintBox.Text { l; _ } -> List.iter l ~f:(fun s -> acc := s :: !acc)
    | PrintBox.Frame { sub; _ }
    | PrintBox.Pad (_, sub)
    | PrintBox.Align { inner = sub; _ }
    | PrintBox.Link { inner = sub; _ }
    | PrintBox.Anchor { inner = sub; _ } ->
        walk sub
    | PrintBox.Grid (_, rows) -> Array.iter rows ~f:(Array.iter ~f:walk)
    | PrintBox.Tree (_, head, children) ->
        walk head;
        Array.iter children ~f:walk
  in
  walk box;
  List.rev !acc

let count_lines lines ~f = List.count lines ~f

let () =
  Tensor.unsafe_reinitialize ();
  let x =
    Tensor.ndarray (Array.init 20 ~f:Float.of_int) ~label:[ "dag_sb_x" ] ~batch_dims:[]
      ~input_dims:[] ~output_dims:[ 20 ] ()
  in
  ignore (Tensor.consume_forward_code x : Ir.Assignments.comp);
  let a = NTDSL.relu x ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let b = NTDSL.relu a ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let out = NTDSL.add a b ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  p "before to_printbox: host-backed leaf shape is still open" (not x.shape.Shape.closed);
  let ctx = Context.auto () in
  let box = Tensor.to_printbox ~with_id:true ~ctx ~with_grad:false ~depth:4 out in
  p "after to_printbox: shared-branch read forced host-backed leaf dims and closed inference"
    x.shape.Shape.closed;
  let lines = collect_lines box in
  let is_shown_non_emb (t : Tensor.t) label s =
    String.is_prefix s ~prefix:(Printf.sprintf "#%d " t.value.id)
    && String.is_substring s ~substring:label
    && String.is_substring s ~substring:" non-emb"
  in
  let is_elided (t : Tensor.t) s =
    String.is_prefix s ~prefix:(Printf.sprintf "[#%d " t.value.id) && String.is_suffix s ~suffix:"]"
  in
  p "shared leaf under an elided branch is shown once under the surviving branch"
    (count_lines lines ~f:(is_shown_non_emb x "dag_sb_x") = 1);
  p_none "shared leaf is not elided under the surviving branch" lines ~f:(is_elided x);
  p "embedded branch is elided once at its non-embedded occurrence"
    (count_lines lines ~f:(is_elided a) = 1);
  let y =
    Tensor.ndarray (Array.init 20 ~f:Float.of_int) ~label:[ "dag_sb_y" ] ~batch_dims:[]
      ~input_dims:[] ~output_dims:[ 20 ] ()
  in
  ignore (Tensor.consume_forward_code y : Ir.Assignments.comp);
  let a2 = NTDSL.relu y ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let c2 = NTDSL.relu y ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let b2 = NTDSL.relu a2 ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let ac2 = NTDSL.add a2 c2 ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let out2 = NTDSL.add ac2 b2 ~batch_dims:[] ~input_dims:[] ~output_dims:[ 20 ] () in
  let box2 = Tensor.to_printbox ~with_id:true ~ctx ~with_grad:false ~depth:4 out2 in
  let lines2 = collect_lines box2 in
  p "shared leaf across an elided branch and two surviving branches is shown once and elided once"
    (count_lines lines2 ~f:(is_shown_non_emb y "dag_sb_y") = 1
    && count_lines lines2 ~f:(is_elided y) = 1);
  Context.release ctx
