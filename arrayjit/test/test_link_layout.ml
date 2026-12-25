open Base
open Ir
open Verdict.Claims

let working_node id words =
  let tn =
    Tnode.create (Tnode.Default Ops.single) ~id ~label:(Tnode.Label.of_string "working")
      ~unpadded_dims:(lazy [| words |])
      ~padding:(lazy None)
      ()
  in
  (tn, Low_level.default_traced_array tn)

let () =
  let stride = Ops.buffer_alignment in
  let words = stride / Ops.prec_in_bytes Ops.single in
  let working = [ working_node 1 (words - 1); working_node 2 words; working_node 3 1 ] in
  let plan =
    Link_layout.plan_delta ~cap:(2 * stride) ~root:0
      ~find_constant:(fun ~root:_ _ -> None)
      ~alias_spans:None ~working ~constants:[]
  in
  let group = Option.value_exn plan.dp_working in
  p "two aligned buffers fit exactly and the third starts a second pool"
    (List.equal Int.equal group.gl_pools [ 2 * stride; Ops.prec_in_bytes Ops.single ]
    && List.equal
         (fun (a, b) (c, d) -> a = c && b = d)
         group.gl_places
         [ (0, 0); (0, stride); (1, 0) ])
