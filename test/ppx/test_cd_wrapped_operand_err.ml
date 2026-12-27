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

(* Known limit: the constraint hides t2, leaving RHS1 as the only visible slot. This can be wrong
   under broadcasting. Revisit this expansion if transl starts inspecting constraints. *)
let%cd opaque_constraint ~t ~t1 ~t2 ~projections = v =: t1 *. (t2 : Tensor.t)
