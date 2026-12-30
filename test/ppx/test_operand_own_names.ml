open Ocannl
open Nn_blocks.DSL_modules

(* An operator that [%op] replaces by the DSL's own ([**.], [!.], [!..], [|>] and the einsum
   operators) is the user's where the definition binds it, in an operand as in the result
   (gh-ocannl-3223). Every case also type-checks with the DSL's operator, so only the values tell.
   What is refused is in [test_param_errors]. *)

(* A binding whose call goes to the DSL is unused. Keep that a wrong value here, not an error of the
   dev profile. *)
[@@@warning "-26-27-32-39"]

(* The references: the same definitions, under names that the DSL does not have. *)

let%op other_power a =
  let my_op b _ = NTDSL.O.relu b in
  neg (my_op a 2.0)

let%op other_embedding a =
  let my_op x = NTDSL.O.neg x in
  a + my_op 2.0

let%op other_pipeline a =
  let double b = b + b in
  let my_op b f = NTDSL.O.neg (f b) in
  neg (my_op a double)

let%op other_einsum a =
  let my_op b _ = NTDSL.O.relu b in
  neg (my_op a "i => i")

(* Each operator that [%op] replaces. *)

let%op power a =
  let ( **. ) b _ = NTDSL.O.relu b in
  neg (a **. 2.0)

let%op embedding a =
  let ( !. ) x = NTDSL.O.neg x in
  a + !.2.0

let%op integer_embedding a =
  let ( !.. ) x = NTDSL.O.neg x in
  a + !..2

let%op pipeline a =
  let double b = b + b in
  let ( |> ) b f = NTDSL.O.neg (f b) in
  neg (a |> double)

let%op einsum_sum a =
  let ( ++ ) b _ = NTDSL.O.relu b in
  neg (a ++ "i => i")

let%op einsum_max a =
  let ( @^^ ) b _ = NTDSL.O.relu b in
  neg (a @^^ "i => i")

let%op concatenation a =
  let ( ++^ ) b _ = NTDSL.O.relu b in
  neg (a ++^ "i => i")

(* Each position of a call. *)

let%op result a =
  let ( **. ) b _ = NTDSL.O.relu b in
  a **. 2.0

let%op right_hand_side a =
  let ( **. ) b _ = NTDSL.O.relu b in
  let y = a **. 2.0 in
  neg y

let initializer_operand a =
  [%op
    {
      w =
        (let ( **. ) b _ = NTDSL.O.relu b in
         neg (a **. 2.0));
    }]

(* Each binding form, in its scope. *)

(* Not in scope in its own right-hand side: that power is the DSL's. *)
let%op let_outer_name a =
  let ( **. ) b _ = NTDSL.O.relu b - (b **. 2.0) in
  neg (a **. 2.0)

let%op let_rec ~again a =
  let rec ( **. ) b e =
    if Stdlib.(!again > 0) then (
      decr again;
      neg (b **. e))
    else NTDSL.O.relu b
  in
  neg (a **. 2.0)

(* The first use is the DSL's. *)
let%op branch_scope a =
  neg (a **. 2.0)
  +
  let ( **. ) b _ = NTDSL.O.relu b in
  neg (a **. 2.0)

let relu_power b _ = NTDSL.O.relu b
let%op parameter ~pow:( **. ) a = neg (a **. 2.0)
let%op inner_parameter ~pow a = (fun ( **. ) -> neg (a **. 2.0)) pow
let%op match_case ~pow a = match pow with ( **. ) -> neg (a **. 2.0)
let%op function_case ~pow a = (function ( **. ) -> neg (a **. 2.0)) pow

exception Power of (Tensor.t -> Tensor.t -> Tensor.t)

let%op try_case ~pow a = try raise (Power pow) with Power ( **. ) -> neg (a **. 2.0)
let ( let* ) x f = f x

let%op binding_operator ~pow a =
  let* ( **. ) = pow in
  neg (a **. 2.0)

(* A parameter before the [()] is in scope where the inline declaration is created. *)

let%op power_before_unit ~pow:( **. ) a () = { w = a **. 2.0 }
let%op embedding_before_unit ~embed:( !. ) () = { w = !.2.0 }

(* The names an [open] brings in are unknown to the PPX: the power is the DSL's. Bound outside the
   [open] too, the name is left to OCaml, for which the [open] wins. *)

module Own_power = struct
  let ( **. ) b _ = NTDSL.O.relu b
end

let%op name_from_open a =
  let open! Own_power in
  neg (a **. 2.0)

let%op let_then_open a =
  let ( **. ) b _ = b in
  let open! Own_power in
  neg (a **. 2.0)

[%%extend_dsls
let ext_other_power a =
  let my_op b _ = NTDSL.O.relu b in
  neg (my_op a 2.0)

let ext_power a =
  let ( **. ) b _ = NTDSL.O.relu b in
  neg (a **. 2.0)

let ext_parameter ~pow:( **. ) a = neg (a **. 2.0)

let ext_right_hand_side a =
  let ( **. ) b _ = NTDSL.O.relu b in
  let y = a **. 2.0 in
  neg y

let ext_embedding a =
  let ( !. ) x = NTDSL.O.neg x in
  a + !.2.0

let ext_pipeline a =
  let double b = b + b in
  let ( |> ) b f = NTDSL.O.neg (f b) in
  neg (a |> double)

let ext_einsum a =
  let ( ++ ) b _ = NTDSL.O.relu b in
  neg (a ++ "i => i")

(* The escape around the result does not hide the definition's own name from its operands. *)
let ext_escaped a =
  let ( **. ) b _ = NTDSL.O.relu b in
  [%oc NTDSL.neg (a **. 2.0)]]

let () =
  let source = Tensor.term_init [| 2.; -4.; 8.; -16. |] ~grad_spec:Prohibit_grad () in
  (* The initializers read [source]. *)
  let ctx =
    Train.forward_once
      ~requests:[ (source.Tensor.value, Materialize) ]
      (Context.cpu ()) (TDSL.O.neg source)
  in
  let relu = [| 2.; 0.; 8.; 0. |] and neg_relu = [| -2.; 0.; -8.; 0. |] in
  let minus_two = [| 0.; -6.; 6.; -18. |] and doubled = [| 4.; -8.; 16.; -32. |] in
  let neg_square = [| -4.; -16.; -64.; -256. |] in
  let pow = relu_power in
  let op =
    [
      ("a power of another name", other_power source, neg_relu);
      ("an embedding of another name", other_embedding source, minus_two);
      ("a pipeline of another name", other_pipeline source, doubled);
      ("an einsum of another name", other_einsum source, neg_relu);
      ("**.", power source, neg_relu);
      ("!.", embedding source, minus_two);
      ("!..", integer_embedding source, minus_two);
      ("|>", pipeline source, doubled);
      ("++", einsum_sum source, neg_relu);
      ("@^^", einsum_max source, neg_relu);
      ("++^", concatenation source, neg_relu);
      ("the result", result source, relu);
      ("a right-hand side", right_hand_side source, neg_relu);
      ("an operand of an initializer", initializer_operand source, neg_relu);
      ("let over the DSL's name", let_outer_name source, [| 2.; 16.; 56.; 256. |]);
      ("let rec, called again once", let_rec ~again:(ref 1) source, relu);
      ("a use outside the let", branch_scope source, [| -6.; -16.; -72.; -256. |]);
      ("parameter", parameter ~pow source, neg_relu);
      ("inner parameter", inner_parameter ~pow source, neg_relu);
      ("match case", match_case ~pow source, neg_relu);
      ("function case", function_case ~pow source, neg_relu);
      ("try case", try_case ~pow source, neg_relu);
      ("binding operator", binding_operator ~pow source, neg_relu);
      ( "**. before (), in an initializer",
        power_before_unit ~pow:(fun b _ -> NTDSL.relu b) source (),
        relu );
      ( "!. before (), in an initializer",
        embedding_before_unit ~embed:(fun _ -> NTDSL.relu source) (),
        relu );
      ("a name from an open", name_from_open source, neg_square);
      ("let, then an open", let_then_open source, neg_relu);
    ]
  in
  let tdsl =
    let open DSL_modules.TDSL.O in
    [
      ("a power of another name", ext_other_power source, neg_relu);
      ("**.", ext_power source, neg_relu);
      ("parameter", ext_parameter ~pow source, neg_relu);
      ("a right-hand side", ext_right_hand_side source, neg_relu);
      ("!.", ext_embedding source, minus_two);
      ("|>", ext_pipeline source, doubled);
      ("++", ext_einsum source, neg_relu);
      ("an escaped result", ext_escaped source, neg_relu);
    ]
  in
  let ntdsl =
    let open DSL_modules.NTDSL.O in
    [
      ("a power of another name", ext_other_power source, neg_relu);
      ("**.", ext_power source, neg_relu);
      ("parameter", ext_parameter ~pow source, neg_relu);
    ]
  in
  let cases =
    List.concat_map
      (fun (dsl, cases) -> List.map (fun (name, t, expected) -> (dsl, name, t, expected)) cases)
      [ ("%op", op); ("extended TDSL", tdsl); ("extended NTDSL", ntdsl) ]
  in
  let requests =
    List.concat_map
      (fun (_, _, t, _) ->
        [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ])
      cases
  in
  let combined = List.fold_left (fun acc (_, _, t, _) -> TDSL.O.add acc t) source cases in
  let ctx = Train.forward_once ~requests ctx combined in
  List.iter
    (fun (dsl, name, t, expected) ->
      Verdict.Claims.pf "%s, %s: the definition computes its expected values" dsl name
        (Array.for_all2 Float.equal (Context.get_values ctx t.Tensor.value) expected))
    cases
