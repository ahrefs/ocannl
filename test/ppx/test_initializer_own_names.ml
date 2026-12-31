open Ocannl
open Nn_blocks.DSL_modules

(* An inline initializer calls a function that it binds itself, not [NTDSL]'s function of that name
   (gh-ocannl-3200). Every case also type-checks with the call sent to the DSL, so only the values
   tell. What does not type-check that way is in [test_initializer_heads]. *)

(* A binding whose call goes to the DSL is unused. Keep that a wrong value here, not an error of the
   dev profile. *)
[@@@warning "-unused-var"]

let let_bound a b =
  [%op
    {
      w =
        (let add ?label:_ a b = NTDSL.sub a b in
         add a b);
    }]

let let_unlabelled a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         add a b);
    }]

let let_pattern a b =
  [%op
    {
      w =
        (let add, _ = ((fun a b -> NTDSL.sub a b), ()) in
         add a b);
    }]

let let_rec a b swaps =
  [%op
    {
      w =
        (let rec add ?label:_ a b =
           if Stdlib.(!swaps > 0) then (
             decr swaps;
             add b a)
           else NTDSL.sub a b
         in
         add a b);
    }]

(* A non-recursive binding is not in scope in its own right-hand side: that [add] is the DSL's, and
   the result is [(a + b) - b]. *)
let let_outer_name a b =
  [%op
    {
      w =
        (let add a b =
           let sum = add a b in
           NTDSL.sub sum b
         in
         add a b);
    }]

(* One branch's binding is not in scope in the other, whose [add] is the DSL's. *)
let branch_scope own a b =
  [%op
    {
      w =
        (if own then
           let add a b = NTDSL.sub a b in
           add a b
         else add a b);
    }]

let infix a b =
  [%op
    {
      w =
        (let ( - ) a b = NTDSL.add a b in
         a - b);
    }]

let power a =
  [%op
    {
      w =
        (let ( **. ) base _ = NTDSL.relu base in
         a **. 2.0);
    }]

let pipeline a b =
  [%op
    {
      w =
        (let sub b a = NTDSL.sub a b in
         a |> sub b);
    }]

let sequence a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         ignore b;
         add a b);
    }]

(* An escape around the call, or around its head, does not send it to the DSL either. *)
let escaped_call a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         [%oc add a b]);
    }]

let escaped_head a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         [%oc add] a b);
    }]

(* A parameter before the [()] shadows the DSL's function of its name, which a constrained call then
   leaves alone. *)
let%op parameter_before_unit (uniform : unit -> Tensor.op_fun) () = { w = (uniform () : _) }
let%op labelled_before_unit ~(stretch : Tensor.t -> Tensor.op_fun) a () = { w = (stretch a : _) }

(* An unconstrained call of one is refused (gh-ocannl-3219, [test_param_errors]), and this is the
   way that the error shows to make it. *)
let%op escaped_parameter add a b () = { w = [%oc add a b] }

(* In a larger initializer the rest of it is plain OCaml too. *)
let%op escaped_branch ~own add a b () = { w = [%oc if own then add a b else NTDSL.add a b] }
let%op escaped_literal add a () = { w = [%oc add a !.1.0] }

(* An operator that is called as written needs no escape. *)
let%op parameter_pipeline ( |> ) a b () = { w = a |> b }

module Own_add = struct
  let add a b = NTDSL.sub a b
  let stretch a = NTDSL.neg a
end

(* The names an [open] brings in are unknown to the PPX: the call is the DSL's. *)
let name_from_open a b =
  [%op
    {
      w =
        (let open! Own_add in
         add a b);
    }]

let name_through_open a b =
  [%op
    {
      w =
        (let open! Own_add in
         Own_add.add a b);
    }]

(* A name the initializer binds outside the [open] is left to OCaml, for which the [open] wins. *)
let let_then_open a b =
  [%op
    {
      w =
        (let add a _ = NTDSL.relu a in
         let _ = [%oc add] in
         let open! Own_add in
         add a b);
    }]

(* In an arm the names of the DSL are its functions, also beside the user's own (gh-ocannl-3218). *)
let apart a b = NTDSL.sub a b
let arm k a b = [%op { w = (match k with 0 -> add a b | _ -> apart a b) }]

(* But not where an [open], around the [match] or in the arm, can bring them in: the call was the
   opened module's before arms were qualified. *)
let arm_under_open k a =
  [%op
    {
      w =
        (let open! Own_add in
         match k with 0 -> stretch a | _ -> NTDSL.relu a);
    }]

let arm_with_open k a = [%op { w = (match k with 0 -> Own_add.(stretch a) | _ -> NTDSL.relu a) }]

let arm_own k a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         match k with 0 -> add a b | _ -> NTDSL.relu a);
    }]

let%op arm_parameter ~k ~(stretch : Tensor.t -> Tensor.op_fun) a () =
  { w = (match k with 0 -> stretch a | _ -> NTDSL.relu a) }

(* A parameter named like OCaml's own operator is called in an escape within the initializer. *)
let%op inner_pipeline_parameter ( |> ) a b () =
  {
    w =
      (let _ = () in
       [%oc a |> b]);
  }

let () =
  let source = Tensor.term_init [| 2.; -4.; 8.; -16. |] ~grad_spec:Prohibit_grad () in
  let other = Tensor.term_init [| 1.; 2.; -3.; 4. |] ~grad_spec:Prohibit_grad () in
  let ctx =
    Train.forward_once
      ~requests:[ (source.Tensor.value, Materialize); (other.Tensor.value, Materialize) ]
      (Context.cpu ()) (TDSL.O.add source other)
  in
  let sum = [| 3.; -2.; 5.; -12. |] and difference = [| 1.; -6.; 11.; -20. |] in
  let negated = [| -2.; 4.; -8.; 16. |] in
  let cases =
    [
      ("let", let_bound source other, difference);
      ("let without a label", let_unlabelled source other, difference);
      ("let with a tuple pattern", let_pattern source other, difference);
      ("let rec, swapping once", let_rec source other (ref 1), [| -1.; 6.; -11.; 20. |]);
      ("let over the outer name", let_outer_name source other, [| 2.; -4.; 8.; -16. |]);
      ("branch with its own binding", branch_scope true source other, difference);
      ("branch without one", branch_scope false source other, sum);
      ("infix operator", infix source other, sum);
      ("power operator", power source, [| 2.; 0.; 8.; 0. |]);
      ("pipeline", pipeline source other, difference);
      ("sequence", sequence source other, difference);
      ("escaped call", escaped_call source other, difference);
      ("escaped head", escaped_head source other, difference);
      ( "constrained call of a parameter before ()",
        parameter_before_unit (fun () -> NTDSL.sub source other) (),
        difference );
      ( "constrained call of a labelled parameter before ()",
        labelled_before_unit ~stretch:(fun a -> NTDSL.sub a other) source (),
        difference );
      ( "escaped call of a parameter before ()",
        escaped_parameter (fun a b -> NTDSL.sub a b) source other (),
        difference );
      ( "escaped branch calling the parameter",
        escaped_branch ~own:true (fun a b -> NTDSL.sub a b) source other (),
        difference );
      ( "escaped branch calling the DSL",
        escaped_branch ~own:false (fun a b -> NTDSL.sub a b) source other (),
        sum );
      ( "escaped call with an embedded number",
        escaped_literal (fun a b -> NTDSL.sub a b) source (),
        [| 1.; -5.; 7.; -17. |] );
      ( "pipeline operator before ()",
        parameter_pipeline (fun a b -> NTDSL.sub a b) source other (),
        difference );
      ("name from an open", name_from_open source other, sum);
      ("name qualified by its module", name_through_open source other, difference);
      ("let, then an open", let_then_open source other, difference);
      ("an arm calling the DSL", arm 0 source other, sum);
      ("an arm calling an outer function", arm 1 source other, difference);
      ("an arm under an open", arm_under_open 0 source, negated);
      ("an arm with an open", arm_with_open 0 source, negated);
      ("an arm calling a local add", arm_own 0 source other, difference);
      ( "an arm calling a parameter before ()",
        arm_parameter ~k:0 ~stretch:(fun a -> NTDSL.sub a other) source (),
        difference );
      ( "escaped pipeline operator before ()",
        inner_pipeline_parameter (fun a b -> NTDSL.sub a b) source other (),
        difference );
    ]
  in
  let requests =
    List.concat_map
      (fun (_, t, _) ->
        [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ])
      cases
  in
  let combined =
    List.fold_left (fun acc (_, t, _) -> TDSL.O.add acc t) (TDSL.O.add source other) cases
  in
  let ctx = Train.forward_once ~requests ctx combined in
  List.iter
    (fun (name, t, expected) ->
      Verdict.Claims.pf "%s: the initializer computes its expected values" name
        (Array.for_all2 Float.equal (Context.get_values ctx t.Tensor.value) expected))
    cases
