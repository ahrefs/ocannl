(* Pins that %cd refuses if/match expressions whose branches disagree in kind, preserves diagnostics
   and applications inside wrappers, refuses conflicting projection slots under implicit
   ~projections, and keeps refusing non-identifier Tensor LHS expressions (gh-ocannl-2918).
   Expansion only: the refusals emit [%ocaml.error] nodes and do not compile. *)
open Ocannl.Operation.DSL_modules

(* Differing branches in if-then-else: .value vs .grad (raw_accum and ~projections). *)
let if_value_vs_grad_raw cond a b =
  let%cd _r = { r } =: (if cond then a.value else b.grad) + 0 in
  _r

let if_value_vs_grad_proj cond c a b p =
  let%cd _r = c =: (if cond then a.value else b.grad) ~projections:p in
  _r

(* Differing branches in match: .value vs .grad. *)
let match_value_vs_grad k a b =
  let%cd _r = { r } =: (match k with `V -> a.value | `G -> b.grad) + 0 in
  _r

(* Differing branches: tensor vs array (both tagged Tensor t1 and untagged variable a). *)
let if_tensor_vs_array cond c t1 p =
  let%cd _r = c =: (if cond then t1 else v1) ~projections:p in
  _r

let if_untagged_vs_array cond c a p =
  let%cd _r = c =: (if cond then a else v1) ~projections:p in
  _r

(* Differing branches: .value vs untagged tensor variable, and .value vs array. *)
let if_value_vs_untagged cond a b =
  let%cd _r = { r } =: (if cond then a.value else b) + 0 in
  _r

let match_value_vs_array k c a p =
  let%cd _r = c =: (match k with `V -> a.value | `A -> v1) ~projections:p in
  _r

(* Differing branches: code vs .value. *)
let if_code_vs_value cond c a b x p =
  let%cd _r = c =: (if cond then a =: x ~projections:p else b.value) ~projections:p in
  _r

(* Rejected block comment inside a wrapper keeps its Error diagnostic instead of Grad_of_tensor. *)
let if_comment_non_code cond c a b p =
  let%cd _r =
    c
    =: (if cond then
          ~~("bad";
             a.grad)
        else b.grad)
         ~projections:p
  in
  _r

(* Application of an accessor does not inherit the accessor tag, so wrapping it fails as
   mismatch. *)
let if_applied_grad cond c a b p =
  let%cd _r = c =: (if cond then a.grad () else b.grad) ~projections:p in
  _r

(* Boundary: non-identifier Tensor/Unknown wrapper on LHS stays refused. *)
let lhs_if_untagged_tensor cond a b x =
  let%cd _r = (if cond then a else b) =: x in
  _r

(* Implicit projections: branches with conflicting projection slots (rhs1 vs rhs2) are refused. *)
let%cd implicit_proj_conflicting_slots cond ~t ~t1 ~t2 ~projections =
  v =: if cond then t1.value else t2.value

(* Invalid accessor diagnostics inside a wrapper (e.g. repeated .merge) are preserved as Error. *)
let if_repeated_merge cond c a b p =
  let%cd _r = c =: (if cond then a.merge.merge else b.merge) ~projections:p in
  _r

(* Each of these needs one implicit projection (gh-ocannl-3131). The former pointdiv rule silently
   indexed its quotient by t1, even when the denominator broadcast differently. *)
let%cd old_quotient ~g ~t1 ~t2 ~projections = g2 =+ g * (-1 *. t1 /. (t2 **. 2))
let%cd mixed_einsum ~t ~t1 ~t2 ~projections = v =: t1 +* "i; j => ij" t2
let%cd applied_lambda ~t ~t1 ~t2 ~projections = v =: (fun x -> x *. t1) t2
let%cd applied_cases k ~t ~t1 ~t2 ~projections = v =: (function `A -> t1 | `B -> t2) k
let%cd unknown_case k x ~t ~t1 ~projections = v =: (function `A -> t1 | `B -> x) k

(* Include each distinct slot once, preserving the order even through a nested conflict. *)
let%cd nested_slots gate_pspace ~t ~t1 ~t3 ~projections = v =: gate_pspace *. (t1 *. (t3 *. t1))

(* An unknown alternative still conflicts when surrounded by an application. *)
let%cd inner_conflict cond x ~t ~t1 ~projections = v =: (if cond then t1 else x) *. t1

(* A repeated slot, a scalar and a helper agree on rhs1. Explicit projections bypass slot selection
   altogether, even when the operand combines both inputs. *)
let%cd same_slot f ~t ~t1 ~projections = v =: f (2 *. t1 *. t1)
let%cd explicit_slots ~t ~t1 ~t2 ~projections = v =: (t1 *. t2) ~projections

(* These parts stay plain OCaml, but their tensor arguments still name slots. *)
let%cd opaque_constraint ~t ~t1 ~t2 ~projections = v =: t1 *. (t2 : Tensor.t)
let%cd labelled f ~t ~t1 ~t2 ~projections = v =: t1 *. f ~arg:t2 ()
let%cd longer f x ~t ~t1 ~t2 ~projections = v =: f t1 x t2
let%cd nested f cond x ~t ~t1 ~projections = v =: f ~arg:(if cond then t1 else x) t1
let%cd constraint_only ~t ~t1 ~projections = v =: (t1 : Tensor.t)
let%cd labelled_only ~t ~t1 ~projections = v =: relu ~label:[ "d" ] t1
let%cd longer_only f ~t ~t1 ~projections = v =: f 1 2 t1
let%cd plain_int f ~t ~projections = v =: f ~k:2 ()

(* Unknown arguments need a named part. Neither a scalar nor an operator supplies one. *)
let%cd unknown x ~t ~projections = v =: x
let%cd scaled_unknown x ~t ~projections = v =: 2 *. x
let%cd nested_unknown f x ~t ~projections = v =: 2 *. f ~k:1 (x : Tensor.t)
let%cd escaped ~t ~t1 ~projections = v =: 2 *. [%oc t1]
let%cd scalar c ~t ~projections = v =: 2 *. !.c
let%cd scalar_helper f ~t ~projections = v =: f 2
let%cd constant_factor p_t ~t ~t1 ~projections = v =: p_t *. t1

(* Check both operands, including when they name the same slot. *)
let%cd transpose ~t ~t1 ~projections = v =: t1 ++ "ij => ji"
let%cd contract ~t ~t1 ~projections = v =: t1 +* "ij; jk => ik" t1
let%cd second_changes ~t ~t1 ~projections = v =: t1 +* "ij; ji => ij" t1
let%cd computed spec ~t ~t1 ~projections = v =: t1 ++ spec
let%cd named_unary ~t ~t1 ~projections = v =: einsum1 "ij => ji" t1
let%cd named_binary ~t ~t1 ~projections = v =: einsum "ij; jk => ik" t1 t1
let%cd nested_reduction f ~t ~t1 ~projections = v =: f ~x:(einsum1 "ij => i" t1) t1
let%cd changed_row ~t ~t1 ~projections = v =: t1 ++ "..a..i => ..b..i"
let%cd preserved ~t ~t1 ~projections = v =: t1 ++ "row, col => row,col"
let%cd preserved_binary ~t ~t1 ~projections = v =: t1 +* "ij; ij => ij" t1
let%cd named_preserved x ~t ~t1 ~projections = v =: einsum "ij; j => ij" t1 x
let%cd explicit_transpose ~t ~t1 ~projections = v =: (t1 ++ "ij => ji") ~projections

(* An enclosing operation cannot undo a known change of axes. *)
let%cd nested_transpose ~t ~t1 ~projections = v =: 2 *. (t1 ++ "ij => ji")
let%cd changed_kind ~t ~t1 ~projections = v =: t1 ++ "i|j => ij"
let%cd computed_binary spec ~t ~t1 ~projections = v =: t1 +* spec t1
let%cd optional f ~t ~t1 ~t2 ~projections = v =: (f ?arg:t2) t1
let%cd constrained_unknown x ~t ~projections = v =: !.2. *. (x : Tensor.t)

(* Partial application retains an earlier unknown argument. Locally bound names in untouched
   callbacks cannot stand for the enclosing operation's tensors. *)
let%cd partial f x c ~t ~projections = v =: ((f x) !.c : Tensor.t)
let%cd curried f x c ~t ~projections = v =: (f x !.c : Tensor.t)
let%cd partial_lifted f x ~t ~projections = v =: (f x) 2
let%cd callback f ~t ~t2 ~projections = v =: f ~map:(fun t1 -> t1) t2
let%cd callback_case f x ~t ~projections = v =: f ~map:(function Some t1 -> t1 | None -> x) x

(* Qualified DSL calls expose the same spec. Only the non-O forms take a final unit. *)
let%cd qualified_unary ~t ~t1 ~projections = v =: NTDSL.einsum1 "ij => ji" t1 ()
let%cd qualified_binary ~t ~t1 ~projections = v =: NTDSL.O.einsum "ij; jk => ik" t1 t1
let%cd qualified_short ~t ~t1 ~projections = v =: NTDSL.O.einsum1 "ij => ji" t1
let%cd qualified_identity ~t ~t1 ~projections = v =: NTDSL.einsum1 "ij => ij" t1 ()

(* An application operator still has a function position and an argument position. *)
let%cd apply_helper f ~t ~projections = v =: f @@ 2
let%cd pipe_helper c f ~t ~projections = v =: (!.c |> f)
let%cd pipe_unknown x f ~t ~projections = v =: 2 *. (x |> f)

(* A labelled spec supplies no correspondence between argument positions and axes. *)
let%cd labelled_unary ~t ~t1 ~projections = v =: NTDSL.cast ~spec:"ij => ji" t1 ()
let%cd labelled_binary ~t ~t1 ~projections = v =: NTDSL.pointmul ~spec:"ij; jk => ik" t1 t1 ()
let%cd labelled_partial spec ~t ~t1 ~projections = v =: (NTDSL.cast ?spec) t1 ()
let%cd labelled_identity f ~t ~t1 ~projections = v =: f ~spec:"ij => ij" t1
let%cd labelled_unknown f x ~t ~projections = v =: f ~spec:"ij => ji" x
let%cd labelled_explicit ~t ~t1 ~projections = v =: (NTDSL.cast ~spec:"ij => ji" t1 ()) ~projections

(* The spec precedes its last operand in all three application spellings. *)
let%cd pipe_identity ~t ~t1 ~projections = v =: (t1 |> NTDSL.O.einsum1 "ij => ij")
let%cd pipe_transpose ~t ~t1 ~projections = v =: (t1 |> NTDSL.O.einsum1 "ij => ji")
let%cd apply_identity ~t ~t1 ~projections = v =: NTDSL.O.einsum1 "ij => ij" @@ t1
let%cd curried_identity ~t ~t1 ~projections = v =: (NTDSL.einsum1 "ij => ij") t1 ()
let%cd pipe_binary x ~t ~t1 ~projections = v =: (x |> NTDSL.O.einsum "ij; j => ij" t1)
let%cd pipe_contract ~t ~t1 ~projections = v =: (t1 |> NTDSL.O.einsum "ij; jk => ik" t1)

(* Applying metadata first leaves the spec in the first positional argument. *)
let%cd label_first ~t ~t1 ~projections = v =: (NTDSL.einsum1 ~label:[ "d" ]) "ij => ji" t1 ()
let%cd label_first_id ~t ~t1 ~projections = v =: (NTDSL.einsum1 ~label:[ "d" ]) "ij => ij" t1 ()
let%cd label_first_mixed ~t ~t1 ~t2 ~projections = v =: (einsum1 ~x:t2) "ij => ij" t1
