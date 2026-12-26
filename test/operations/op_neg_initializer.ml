open Base
open Ocannl
open Nn_blocks.DSL_modules
open Verdict.Claims

module Extended = struct
  [%%extend_dsls let negative x = -x]
end

let () =
  let init = Tensor.term_init [| 2.; -4.; 8.; -16. |] ~grad_spec:Prohibit_grad in
  let source = init () in
  let source = Tensor.with_forward_requests [ (source.Tensor.value, Materialize) ] source in
  let positive = [%op { positive = [%oc init] }] in
  let negative = [%op { negative = -source }] in
  let tdsl = Extended.DSL_modules.TDSL.O.negative source in
  let ntdsl = Extended.DSL_modules.NTDSL.O.negative source in
  let requests =
    List.concat_map [ positive; negative; tdsl; ntdsl ] ~f:(fun t ->
        [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ])
  in
  let result = TDSL.O.(positive + negative + tdsl + ntdsl) in
  let ctx = Train.forward_once ~requests (Context.cpu ()) result in
  let values t = Context.get_values ctx t.Tensor.value in
  p "original initializer retains its nonzero values"
    (Array.equal Float.equal (values positive) [| 2.; -4.; 8.; -16. |]);
  p "negated initializer is exactly the negation of the original"
    (Array.equal Float.equal (values negative) (Array.map (values positive) ~f:Float.neg));
  List.iter
    [ ("TDSL", tdsl); ("NTDSL", ntdsl) ]
    ~f:(fun (name, t) ->
      pf "extend_dsls %s negates its argument" name
        (Array.equal Float.equal (values t) [| -2.; 4.; -8.; 16. |]))
