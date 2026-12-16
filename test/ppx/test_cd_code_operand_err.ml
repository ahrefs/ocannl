(* Pins that %cd refuses code as an assignment operand on either side of an assignment, telling the
   user to assign to the target first and then reference it (gh-ocannl-2892). Expansion only: the
   refusals emit [%ocaml.error] nodes and do not compile. *)
open Ocannl.Operation.DSL_modules

(* Plain assignment as RHS. *)
let rhs_plain_assignment c a x p =
  let%cd _r = c =: (a =: x ~projections:p) ~projections:p in
  _r

(* Plain assignment as LHS. *)
let lhs_plain_assignment a x y p =
  let%cd _r = a =: x ~projections:p =: y ~projections:p in
  _r

(* Sequence as RHS. *)
let rhs_sequence c a b x p =
  let%cd _r =
    c
    =: (a =: x ~projections:p;
        b =: a ~projections:p)
         ~projections:p
  in
  _r

(* Sequence as LHS. *)
let lhs_sequence a b x y p =
  let%cd _r =
    (a =: x ~projections:p;
     b =: a ~projections:p)
    =: y ~projections:p
  in
  _r

(* Two-armed if with code branches as RHS. *)
let rhs_if_code_branches cond c a b x y p =
  let%cd _r = c =: (if cond then a =: x ~projections:p else b =: y ~projections:p) ~projections:p in
  _r

(* Two-armed if with code branches as LHS. *)
let lhs_if_code_branches cond a b x y z p =
  let%cd _r = (if cond then a =: x ~projections:p else b =: y ~projections:p) =: z ~projections:p in
  _r

(* Raw/derived assignment (no explicit ~projections) also reports the code-operand refusal. *)
let rhs_raw_plain_assignment c a x =
  let%cd _r = c =: (a =: x) in
  _r

(* Positive control: what the refusal directs the user to write instead. *)
let sequenced_then_referenced c a x p =
  let%cd _r =
    a =: x ~projections:p;
    c =: a ~projections:p
  in
  _r
