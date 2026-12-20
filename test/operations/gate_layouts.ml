(* gh-ocannl-2977. Observe the two backward scatters made by [Operation.tropical]. Study direct
   Boolean layouts for static, unpadded, small integer fixtures. Every sum, maximum and gradient in
   this test is representable exactly in f32. *)

open Base
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module A = Ir.Assignments
module I = Ir.Indexing
module N = Ir.Tnode

let exact label got expected = p_close label got expected ~tol:(fun _ -> 0.)
let grad t = (Option.value_exn ~here:[%here] t.Tensor.diff).grad

let offset dims indices =
  Array.fold2_exn dims indices ~init:0 ~f:(fun acc size i ->
      if i < 0 || i >= size then failwith "outside the unpadded study fragment";
      (acc * size) + i)

(* Enumerate static product valuations, independently of the compiler's lowering. *)
let project (projection : I.projections) ~f =
  if not (List.is_empty projection.extent_syms) then failwith "dynamic extent";
  let envs =
    Array.fold projection.components ~init:[ [] ] ~f:(fun envs -> function
      | [ (n, s) ] -> List.concat_map envs ~f:(fun env -> List.init n ~f:(fun i -> (s, i) :: env))
      | _ -> failwith "segmented component")
  in
  List.map envs ~f:(fun env ->
      let value s = List.Assoc.find_exn env ~equal:I.equal_symbol s in
      let axis = function
        | I.Fixed_idx i -> i
        | Iterator s -> value s
        | Affine { symbols; offset } ->
            List.fold symbols ~init:offset ~f:(fun a (k, s) -> a + (k * value s))
        | Sub_axis | Concat _ -> failwith "unsupported axis"
      in
      let addr dims proj = offset dims (Array.map proj ~f:axis) in
      f (addr projection.lhs_dims projection.project_lhs) (fun n ->
          addr projection.rhs_dims.(n) projection.project_rhs.(n)))

type event = { a : int; b : int; out : int; slot : int }

let scatter asgns dst dy =
  A.find_map_leaves asgns ~f:(function
    | Accum_op
        {
          lhs;
          accum = Add;
          rhs = Ternop { op = Where; rhs1 = Node gate; rhs2 = Node g; _ };
          projections;
          _;
        }
      when N.equal lhs dst && N.equal dy g ->
        Some (gate, Lazy.force projections)
    | _ -> None)
  |> Option.value_exn ~here:[%here]

let events asgns y x k =
  let gate, sx = scatter asgns (grad x) (grad y) in
  let other, sk = scatter asgns (grad k) (grad y) in
  p "the two scatters load the same gate" (N.equal gate other);
  (* Join by actual gate address. Product order can differ from tensor order. *)
  let reads proj =
    project proj ~f:(fun dst rhs -> (rhs 0, (dst, rhs 1))) |> Map.of_alist_exn (module Int)
  in
  let xs = reads sx and ks = reads sk in
  let es =
    List.init (N.num_elems gate) ~f:(fun slot ->
        let a, out = Map.find_exn xs slot and b, out' = Map.find_exn ks slot in
        if out <> out' then failwith "two cotangents for the same gate";
        { a; b; out; slot })
  in
  p "every gate cell has exactly one reader per scatter"
    (Map.length xs = List.length es && Map.length ks = List.length es);
  let forward =
    A.find_map_leaves asgns ~f:(function
      | Accum_op
          {
            lhs;
            accum = Max;
            rhs = Binop { op = Add; rhs1 = Node a; rhs2 = Node b };
            projections;
            _;
          }
        when N.equal lhs y.Tensor.value && N.equal a x.Tensor.value && N.equal b k.Tensor.value ->
          Some (Lazy.force projections)
      | _ -> None)
    |> Option.value_exn ~here:[%here]
  in
  let canonical = List.sort ~compare:Poly.compare in
  p "the gate joins recover the forward event multiset"
    (Poly.equal
       (canonical (project forward ~f:(fun out rhs -> (rhs 0, rhs 1, out))))
       (canonical (List.map es ~f:(fun e -> (e.a, e.b, e.out)))));
  (gate, es)

let input name dims values =
  Operation.init ~l:name ~prec:Ir.Ops.single ~b:[] ~o:dims
    ~f:(fun idx -> values.(offset (Array.of_list dims) idx))
    ~grad_spec:Tensor.Require_grad ()

let run x k y loss =
  let update = Train.grad_update loss in
  let gate, es = events update.asgns y x k in
  Stdio.printf "Product gate cells %d, logical bytes %d\n" (N.num_elems gate)
    (N.size_in_bytes_peek gate);
  List.iter
    [ gate; grad x; grad k ]
    ~f:(fun n ->
      N.set_observable n;
      Train.set_materialized n);
  let ctx = Train.run_once ~f:(fun _ -> update) (Context.auto ()) loss in
  let get = Context.get_values ctx in
  let bits = get gate and ga = get (grad x) and gb = get (grad k) in
  Context.release ctx;
  (es, bits, ga, gb)

(* Evaluate each gate on demand, with no saved gate cells. The comparison includes all ties, just
   like the product assignment. *)
let wins es x k e =
  let score t = x.(t.a) +. k.(t.b) in
  List.for_all es ~f:(fun t -> t.out <> e.out || Float.(score t <= score e))

let route es x k dy read =
  let ga = Array.create ~len:(Array.length x) 0. and gb = Array.create ~len:(Array.length k) 0. in
  List.iter es ~f:(fun e ->
      if read e then (
        ga.(e.a) <- ga.(e.a) +. dy.(e.out);
        gb.(e.b) <- gb.(e.b) +. dy.(e.out)));
  (ga, gb)

let check es bits x k dy (ga, gb) =
  let recompute = wins es x k in
  let expected = Array.create ~len:(List.length es) (-1.) in
  List.iter es ~f:(fun e -> expected.(e.slot) <- (if recompute e then 1. else 0.));
  exact "every product gate matches recomputation" bits expected;
  let da, db = route es x k dy recompute in
  exact "recomputing preserves the left gradient" da ga;
  exact "recomputing preserves the right gradient" db gb

let window name ~disjoint x_values want_a want_b =
  Verdict.case name @@ fun () ->
  Stdio.printf "%s\n" name;
  Tensor.unsafe_reinitialize ();
  let k_values = [| 0.; 0. |] and weights = [| 7.; 11. |] in
  let x = input (name ^ "_x") [ Array.length x_values ] x_values in
  let k = input (name ^ "_k") [ 2 ] k_values in
  let y =
    if disjoint then
      let%op y = x @^+ "2*o<+k; k => o" k in
      y
    else
      let%op y = x @^+ "o<+k; k => o" k in
      y
  in
  let dy = NTDSL.ndarray weights ~label:[ name ^ "_dy" ] ~output_dims:[ 2 ] () in
  let%op loss = y +* "o; o => 0" dy in
  let es, bits, ga, gb = run x k y loss in
  exact "executed left gradient" ga want_a;
  exact "executed right gradient" gb want_b;
  check es bits x_values k_values weights (ga, gb)

let () =
  (* Independent closed forms with different cotangents, 7 and 11. The middle input first loses,
     then wins. All ties credit both taps. *)
  window "gl_overlap" ~disjoint:false [| 3.; 2.; 1. |] [| 7.; 11.; 0. |] [| 18.; 0. |];
  window "gl_ties" ~disjoint:false [| 7.; 7.; 7. |] [| 7.; 18.; 11. |] [| 18.; 18. |];
  window "gl_disjoint" ~disjoint:true [| 3.; 2.; 1.; 1. |] [| 7.; 0.; 11.; 11. |] [| 18.; 11. |]
