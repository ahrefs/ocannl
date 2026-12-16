(* Pins how %cd carries and clears [lead_array] inside [Code] (gh-ocannl-2892). The only
   user-visible surface of [lead_array] is a [Code] expression used as an operand of an assignment
   with explicit [~projections]: when [lead_array] is [Some _], that node is used as the operand
   buffer; when [None], the ppx emits "could not determine a lead array of provided code". Expansion
   only: the negative cases emit [%ocaml.error] nodes and do not compile. *)
open Ocannl.Operation.DSL_modules

(* Two-armed if with two code branches has no single static lead array. *)
let if_two_code_branches cond c a b x y p =
  let%cd _r = c =: (if cond then a =: x ~projections:p else b =: y ~projections:p) ~projections:p in
  _r

(* Two-armed if whose first branch is Unknown and second is Code also clears lead_array. *)
let if_unknown_and_code cond c prev b y p =
  let%cd _r = c =: (if cond then prev else b =: y ~projections:p) ~projections:p in
  _r

(* Match with code branches clears lead_array. *)
let match_code_branches cond c a b x y p =
  let%cd _r =
    c
    =: (match cond with true -> a =: x ~projections:p | false -> b =: y ~projections:p)
         ~projections:p
  in
  _r

(* A sequence forwards its last statement's lead array (b, not a). *)
let sequence_forwarding_last c a b x p =
  let%cd _r =
    c
    =: (a =: x ~projections:p;
        b =: a ~projections:p)
         ~projections:p
  in
  _r

(* A sequence whose last statement has no lead array does not fall back to an earlier statement. *)
let sequence_without_last_lead_array c a x t p =
  let%cd _r =
    c
    =: (a =: x ~projections:p;
        t.forward)
         ~projections:p
  in
  _r

(* One-armed if forwards its body's lead array when the body has one. *)
let one_armed_if_forwarding cond c a x p =
  let%cd _r = c =: (if cond then a =: x ~projections:p) ~projections:p in
  _r

(* One-armed if whose body has no lead array stays without one. *)
let one_armed_if_without_lead_array cond c t p =
  let%cd _r = c =: (if cond then t.forward) ~projections:p in
  _r

(* A Tensor-typed result (here **. over code) cannot carry a lead array into .forward. *)
let power_over_code_re_coded c a x p =
  let%cd _r = c =: ((a =: x ~projections:p) **. 2).forward ~projections:p in
  _r
