open Ocannl
open Nn_blocks.DSL_modules

(* A definition of [%%extend_dsls] calls a function that it binds itself, not the DSL's function of
   that name (gh-ocannl-3212). Every case also type-checks with the call sent to the DSL, so only
   the values tell. What does not type-check that way is in [test_initializer_heads]. *)

(* A binding whose call goes to the DSL is unused. Keep that a wrong value here, not an error of the
   dev profile. The NTDSL table below covers only some of the definitions. *)
[@@@warning "-unused-var-unused-value-declaration"]

module Own_add = struct
  let add a b = NTDSL.sub a b
end

[%%extend_dsls
(* The reference: the definition of [let_bound] under a name that the DSL does not have. The escape
   keeps the name from being qualified without the rule under test, too. *)
let other_name a b =
  let my_sub a b = NTDSL.sub a b in
  [%oc my_sub] a b

let let_bound a b =
  let add a b = NTDSL.sub a b in
  add a b

let let_pattern a b =
  let add, _ = ((fun a b -> NTDSL.sub a b), ()) in
  add a b

let let_rec a b =
  let rec add ?label:_ ?(swap = true) a b = if swap then add ~swap:false b a else NTDSL.sub a b in
  add a b

(* A non-recursive binding is not in scope in its own right-hand side: that [add] is the DSL's, and
   the result is [(a + b) - b]. *)
let let_outer_name a b =
  let add a b =
    let sum = add a b in
    NTDSL.sub sum b
  in
  add a b

let parameter ~(add : Tensor.t -> Tensor.t -> Tensor.op_fun) a b = add a b

(* One branch's binding is not in scope in the other, whose [add] is the DSL's. *)
let branch_scope ~own a b =
  if own then
    let add a b = NTDSL.sub a b in
    add a b
  else add a b

let sequence a b =
  let add a b = NTDSL.sub a b in
  ignore b;
  add a b

let infix a b =
  let ( - ) a b = NTDSL.add a b in
  a - b

let power a =
  let ( **. ) base _ = NTDSL.relu base in
  a **. 2.0

(* A pipeline into a larger expression whose results are all names of the definition. The operand is
   translated once, by the DSL that is extended. *)
let pipeline ~own a b =
  let sub b a = NTDSL.sub b a in
  let add b a = NTDSL.sub a b in
  a + 0.0 |> if own then sub b else add b

(* An escape around the head does not send the call to the DSL either. *)
let escaped_head a b =
  let add a b = NTDSL.sub a b in
  [%oc add] a b

(* The names an [open] brings in are unknown to the PPX: the call is the DSL's. *)
let name_from_open a b =
  let open! Own_add in
  add a b

(* A name the definition binds outside the [open] is left to OCaml, for which the [open] wins. *)
let let_then_open a b =
  let add a _ = NTDSL.relu a in
  let _ = [%oc add] in
  let open! Own_add in
  add a b

(* A definition does not bind its own name: this [mul] is the DSL's. *)
let mul a b = mul a b]

let () =
  let source = Tensor.term_init [| 2.; -4.; 8.; -16. |] ~grad_spec:Prohibit_grad () in
  let other = Tensor.term_init [| 1.; 2.; -3.; 4. |] ~grad_spec:Prohibit_grad () in
  let sum = [| 3.; -2.; 5.; -12. |] and difference = [| 1.; -6.; 11.; -20. |] in
  let positives = [| 2.; 0.; 8.; 0. |] in
  let swapped a b = NTDSL.sub b a in
  let tdsl =
    let open DSL_modules.TDSL.O in
    [
      ("other name", other_name source other, difference);
      ("let", let_bound source other, difference);
      ("let with a tuple pattern", let_pattern source other, difference);
      ("let rec, swapping once", let_rec source other, [| -1.; 6.; -11.; 20. |]);
      ("let over the outer name", let_outer_name source other, [| 2.; -4.; 8.; -16. |]);
      ("parameter", parameter ~add:swapped source other, [| -1.; 6.; -11.; 20. |]);
      ("branch with its own binding", branch_scope ~own:true source other, difference);
      ("branch without one", branch_scope ~own:false source other, sum);
      ("sequence", sequence source other, difference);
      ("infix operator", infix source other, sum);
      ("power operator", power source, positives);
      ("pipeline into a branch", pipeline ~own:true source other, [| -1.; 6.; -11.; 20. |]);
      ("pipeline into the other branch", pipeline ~own:false source other, difference);
      ("escaped head", escaped_head source other, difference);
      ("name from an open", name_from_open source other, sum);
      ("let, then an open", let_then_open source other, difference);
      ("the definition's own name", mul source other, [| 2.; -8.; -24.; -64. |]);
    ]
  in
  let ntdsl =
    let open DSL_modules.NTDSL.O in
    [
      ("other name", other_name source other, difference);
      ("let", let_bound source other, difference);
      ("parameter", parameter ~add:swapped source other, [| -1.; 6.; -11.; 20. |]);
      ("infix operator", infix source other, sum);
      ("power operator", power source, positives);
    ]
  in
  let cases =
    List.map (fun (name, t, expected) -> ("TDSL", name, t, expected)) tdsl
    @ List.map (fun (name, t, expected) -> ("NTDSL", name, t, expected)) ntdsl
  in
  let requests =
    List.concat_map
      (fun (_, _, t, _) ->
        [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ])
      cases
  in
  let combined =
    List.fold_left (fun acc (_, _, t, _) -> TDSL.O.add acc t) (TDSL.O.add source other) cases
  in
  let ctx = Train.forward_once ~requests (Context.cpu ()) combined in
  let values t = Context.get_values ctx t.Tensor.value in
  List.iter
    (fun (dsl, name, t, expected) ->
      Verdict.Claims.pf "%s, %s: the definition computes its expected values" dsl name
        (Array.for_all2 Float.equal (values t) expected))
    cases;
  let value_of name =
    let _, _, t, _ = List.find (fun (dsl, n, _, _) -> dsl = "TDSL" && n = name) cases in
    values t
  in
  Verdict.Claims.p "a local add computes what the same function of another name does"
    (Array.for_all2 Float.equal (value_of "let") (value_of "other name"))
