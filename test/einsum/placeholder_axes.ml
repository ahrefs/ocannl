(* gh-ocannl-2637: the placeholder [_] is not a variable. Each occurrence is an axis of its own,
   which no other axis of the spec names: [x ++ "__ => 0"] sums a 2x3 tensor. The parser reads it as
   [Label "_"], and every elaborator keys its variables by label, so before Shape renamed each
   occurrence ([anonymize_placeholders]) the placeholders of one spec shared a dimension variable:
   the three operand cases below were refused ("solved dimensions for axis: mismatch"), the
   result-side one was a transpose (3,2), the shape spec's two axes were one variable, and a capture
   of ["_"] was accepted.

   Operands hold distinct values, so a reduction that visited only some cells, or a cell twice, is
   told from the full one; every value is a small integer, so equality is exact on every backend.
   Every execution context is [Context.auto ()], so the reductions and the gradient run on the
   backend [OCANNL_BACKEND] selects. *)

open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims

let leaf ~o ~base () =
  let n = List.fold o ~init:1 ~f:( * ) in
  Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad
    (Array.init n ~f:(fun k -> Float.of_int (base + k)))
    ~batch_dims:[] ~input_dims:[] ~output_dims:o ()

let dims t = Array.to_list (Ir.Tnode.dims_array t.Tensor.value)
let values t = Context.get_values (Train.forward_once (Context.auto ()) t) t.Tensor.value
let show_dims ds = String.concat ~sep:"x" (List.map ds ~f:Int.to_string)

(* [make] builds the operation; the case claims its dimensions and its values. *)
let computes label make ~want_dims ~want =
  case label (fun () ->
      Tensor.unsafe_reinitialize ();
      match make () with
      | exception Row.Shape_error (msg, _) ->
          Stdio.printf "%s: refused: %s\n" label msg;
          p (label ^ ": accepted") false
      | t ->
          let got = values t in
          pf "%s: has dimensions %s" label (show_dims want_dims)
            (List.equal Int.equal (dims t) want_dims);
          pf_close "%s: computes the full reduction" label got want ~tol:(fun _ -> 0.))

let refused label ~needle make =
  case label (fun () ->
      Tensor.unsafe_reinitialize ();
      let outcome =
        match make () with
        | () -> `Accepted
        | exception Row.Shape_error (msg, _) -> `Shape_error msg
      in
      (match outcome with
      | `Shape_error msg -> Stdio.printf "%s: refused: %s\n" label msg
      | `Accepted -> Stdio.eprintf "%s: accepted\n" label);
      pf "%s: refused with a shape error" label
        (match outcome with
        | `Shape_error msg -> String.is_substring msg ~substring:needle
        | `Accepted -> false))

(* Row-major [o] dims; [at x ~cols r c] is [x]'s cell at row [r], column [c]. *)
let range ~o ~base = Array.init (List.fold o ~init:1 ~f:( * )) ~f:(fun k -> Float.of_int (base + k))
let at x ~cols r c = x.((r * cols) + c)

let () =
  let x23 = range ~o:[ 2; 3 ] ~base:1 in
  let total = Array.fold x23 ~init:0. ~f:( +. ) in
  computes "x(2x3) ++ \"__ => 0\": two placeholders of different sizes"
    (fun () -> TDSL.einsum1 "__ => 0" (leaf ~o:[ 2; 3 ] ~base:1 ()) ())
    ~want_dims:[ 1 ] ~want:[| total |];
  computes "x(2x3) ++ \"_, _ => 0\": the multichar spelling"
    (fun () -> TDSL.einsum1 "_, _ => 0" (leaf ~o:[ 2; 3 ] ~base:1 ()) ())
    ~want_dims:[ 1 ] ~want:[| total |];
  (* Placeholders in different operands are different axes too: c[i] = (sum_j a[j,i]) (sum_k
     b[k,i]). *)
  let a = range ~o:[ 2; 4 ] ~base:1 and b = range ~o:[ 3; 4 ] ~base:1 in
  let col_sum x ~rows i =
    List.sum (module Float) (List.range 0 rows) ~f:(fun r -> at x ~cols:4 r i)
  in
  computes "a(2x4) +* \"_ i; _ i => i\" b(3x4): one placeholder per operand"
    (fun () ->
      TDSL.einsum "_ i; _ i => i" (leaf ~o:[ 2; 4 ] ~base:1 ()) (leaf ~o:[ 3; 4 ] ~base:1 ()) ())
    ~want_dims:[ 4 ]
    ~want:(Array.init 4 ~f:(fun i -> col_sum a ~rows:2 i *. col_sum b ~rows:3 i));
  (* A result-side placeholder is not the operand's: the operand's is summed, and the result's,
     which nothing constrains, closes to 1. *)
  computes "x(2x3) ++ \"i _ => _ i\": a result placeholder is not the operand's"
    (fun () -> TDSL.einsum1 "i _ => _ i" (leaf ~o:[ 2; 3 ] ~base:1 ()) ())
    ~want_dims:[ 1; 2 ]
    ~want:
      (Array.init 2 ~f:(fun i -> List.sum (module Float) (List.range 0 3) ~f:(at x23 ~cols:3 i)));
  (* The backward pass of a max-reduction gates through a product-space intermediate, whose
     contracted axes the proxy collects by label from the spec's axis lists: with the two
     placeholders one label there, a contracted axis would go missing. Only the unique maximum
     receives the gradient. *)
  case "einmax1 \"__ => 0\" backward" (fun () ->
      Tensor.unsafe_reinitialize ();
      let cells = [| 1.; 5.; 2.; 3.; 0.; 4. |] in
      let x =
        Tensor.ndarray ~grad_spec:Tensor.Require_grad cells ~batch_dims:[] ~input_dims:[]
          ~output_dims:[ 2; 3 ] ()
      in
      let y = TDSL.einmax1 "__ => 0" x () in
      let grad = (Option.value_exn ~here:[%here] x.Tensor.diff).Tensor.grad in
      let ctx =
        Train.update_once
          ~requests:[ (grad, Materialize); (grad, Observe) ]
          ~output_cd_file:false (Context.auto ()) y
      in
      pf_close "einmax1 \"__ => 0\" backward: only the maximum of x(2x3) receives the gradient"
        (Context.get_values ctx grad)
        (Array.map cells ~f:(fun c -> if Float.equal c 5. then 1. else 0.))
        ~tol:(fun _ -> 0.));
  (* The shape-spec elaborator ([Shape.of_spec]) gives each placeholder its own variable too. Its
     constraints wait for a solve, so the claim reads the elaborated row. *)
  case "Shape.of_spec \"_ _\"" (fun () ->
      Tensor.unsafe_reinitialize ();
      let sh = Shape.of_spec ~debug_name:"placeholders" ~id:(-1) "_ _" in
      p "Shape.of_spec \"_ _\" gives its two axes two dimension variables"
        (match sh.output.dims with
        | [ Row.Var v1; Row.Var v2 ] -> not (Row.equal_dim_var v1 v2)
        | _ -> false));
  (* A placeholder is not a variable, so it cannot be captured: not as written, and not by the name
     Shape gives it. *)
  List.iter
    [
      ("_", "Capture label \"_\" is a placeholder");
      ("_1", "Capture label \"_1\" is a reserved placeholder name");
    ]
    ~f:(fun (name, needle) ->
      refused (Printf.sprintf "capturing %s in x(2x3) ++ \"__ => 0\"" name) ~needle (fun () ->
          let r = Shape.get_variable_ref name in
          let t = TDSL.einsum1 ~capture_dims:[ r ] "__ => 0" (leaf ~o:[ 2; 3 ] ~base:1 ()) () in
          ignore (values t : float array)))
