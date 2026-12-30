open Base
open Ir
open Verdict.Claims

let node id words =
  let tn =
    Tnode.Create.node (Tnode.Default Ops.single) ~id ~label:(Tnode.Label.of_string "layout")
      ~unpadded_dims:(lazy [| words |])
      ~padding:(lazy None)
      ()
  in
  (tn, Low_level.default_traced_array tn)

let () =
  let stride = Ops.buffer_alignment in
  let words = stride / Ops.prec_in_bytes Ops.single in
  let working = [ node 1 (words - 1); node 2 words; node 3 1 ] in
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

let () =
  let stride = Ops.buffer_alignment in
  let words = stride / Ops.prec_in_bytes Ops.single in
  let shared = node 4 words and rooted = node 5 words and cached = node 6 words in
  Host_inits.register (fst shared)
    (lazy (Ndarray.create_array ~debug:"shared" Ops.single ~dims:[| words |] ~padding:None));
  let hit = Backend_intf.{ pool_id = 7; offset = stride } in
  let find_constant ~root tn = Option.some_if (root = 42 && Tnode.equal tn (fst cached)) hit in
  let plan =
    Link_layout.plan_delta ~cap:(3 * stride) ~root:42 ~find_constant ~alias_spans:None ~working:[]
      ~constants:[ rooted; cached; shared ]
  in
  p "a cache hit keeps its location and adds no pool bytes"
    (List.equal
       (fun (tn, loc) (key, expected) ->
         Tnode.equal tn key && Backend_intf.equal_buffer_loc loc expected)
       plan.dp_cached_constants
       [ (fst cached, hit) ]
    && Poly.equal (Link_layout.delta_bytes plan) (0, 2 * stride));
  let holds_only entry group =
    Option.exists group ~f:(fun (g : Link_layout.group_layout) ->
        g.gl_constant
        && List.equal Int.equal g.gl_pools [ stride ]
        && List.equal Tnode.equal (List.map g.gl_group ~f:fst) [ fst entry ])
  in
  p "shared literals and rooted constants occupy separate pools"
    (holds_only shared plan.dp_new_constants && holds_only rooted plan.dp_new_root_constants)
