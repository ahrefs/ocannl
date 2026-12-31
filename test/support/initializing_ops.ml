(* The initializing accumulation operators of [%cd], for the tests that owe each of them a case
   (gh-ocannl-3244, gh-ocannl-3245): derived from the spellings [Ops] gives, so a new operator
   without a case fails those tests. *)

open Base
module Ops = Ir.Ops

let all =
  List.filter Ops.all_of_binop ~f:(fun op ->
      match Ops.assign_op_cd_syntax ~initialize_neutral:true op with
      | syntax -> not (String.equal syntax (Ops.assign_op_cd_syntax ~initialize_neutral:false op))
      | exception Invalid_argument _ -> false)

let spelled = Ops.assign_op_cd_syntax ~initialize_neutral:true

let neutral prec op =
  match Ops.neutral_elem_at prec op with Either.First c -> c | Second bits -> Int64.to_float bits

(* Four decimals hold every value of these tests exactly. *)
let show a = String.concat_array ~sep:" " (Array.map a ~f:(Printf.sprintf "%.4f"))
let same got want = Array.equal Float.equal got want
