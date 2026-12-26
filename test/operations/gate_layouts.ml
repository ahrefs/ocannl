(* gh-ocannl-2977. Observe the two backward scatters made by [Operation.tropical]. Study direct
   Boolean layouts for finite, static, unpadded fixtures. The integer implication study requires
   exact sums. The incidence study also exercises rounded sums. All gradient contributions and
   accumulations are exactly representable in binary32. *)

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

let run name x k y loss =
  let update = Train.grad_update loss in
  let gate, es = events update.asgns y x k in
  let update = { update with asgns = A.Block_comment (name, update.asgns) } in
  Stdio.printf "Product gate cells %d, logical bytes %d\n" (N.num_elems gate)
    (N.size_in_bytes_peek gate);
  let ctx =
    Train.run_once
      ~requests:
        [ (gate, Materialize); (gate, Observe); (grad x, Materialize); (grad k, Materialize) ]
      ~f:(fun _ -> update)
      (Context.auto ()) loss
  in
  let get = Context.get_values ctx in
  let bits = get gate and ga = get (grad x) and gb = get (grad k) in
  Context.release ctx;
  (es, bits, ga, gb, Ir.Ops.prec_in_bytes (Lazy.force gate.storage_prec))

(* Evaluate each gate on demand, with no saved gate cells. The comparison includes all ties, just
   like the product assignment. *)
let wins ?(round = Fn.id) es x k e =
  let score t = round (x.(t.a) +. k.(t.b)) in
  (not (List.is_empty es))
  && List.for_all es ~f:(fun t -> t.out <> e.out || Float.(score t <= score e))

let route es x k dy read =
  let ga = Array.create ~len:(Array.length x) 0. and gb = Array.create ~len:(Array.length k) 0. in
  List.iter es ~f:(fun e ->
      if read e then (
        ga.(e.a) <- ga.(e.a) +. dy.(e.out);
        gb.(e.b) <- gb.(e.b) +. dy.(e.out)));
  (ga, gb)

(* Adjoint.Tropical.Rounded.Incidence. Infer a dense class number from the three projections alone.
   Intern a whole neighborhood once per output. Together with the selected pair, the neighborhood
   identifies exactly the same information as the set of rivals. Singleton neighborhoods all yield
   the same constant gate. *)
let pair e = (e.a, e.b)

let infer es =
  let intern table key = Hashtbl.find_or_add table key ~default:(fun () -> Hashtbl.length table) in
  let groups = Hashtbl.Poly.create () and keys = Hashtbl.Poly.create () in
  let neighborhood =
    Map.of_alist_multi (module Int) (List.map es ~f:(fun e -> (e.out, pair e)))
    |> Map.map ~f:(fun taps ->
        match List.dedup_and_sort taps ~compare:Poly.compare with
        | [ _ ] -> None
        | ps -> Some (intern groups ps))
  in
  let slots = Array.create ~len:(List.length es) (-1) in
  List.iter es ~f:(fun e ->
      let key = Option.map (Map.find_exn neighborhood e.out) ~f:(fun id -> (id, pair e)) in
      slots.(e.slot) <- intern keys key);
  (Hashtbl.length keys, fun e -> slots.(e.slot))

(* Prefer a dense direct address that needs no class lookup when it reaches the inferred lower
   bound. The checked addresses already lie in the corresponding tensor domains. If no candidate
   attains the bound, keep the event-to-class map. Its cost is outside the gate cell count. *)
let choose es cells class_of ~left ~right =
  let safe address =
    let assigned = Hashtbl.Poly.create () in
    List.for_all es ~f:(fun e ->
        Hashtbl.find_or_add assigned (address e) ~default:(fun () -> class_of e) = class_of e)
  in
  let candidates =
    [
      ("constant", 1, Fn.const 0);
      ("left", left, fun e -> e.a);
      ("right", right, fun e -> e.b);
      ("product", List.length es, fun e -> e.slot);
    ]
  in
  List.find_map candidates ~f:(fun (name, capacity, address) ->
      Option.some_if (capacity = cells && safe address) (name, address))
  |> Option.value ~default:("packed", class_of)

let round a = Int32.float_of_bits (Int32.bits_of_float a)

(* A separate numerical oracle. Mark a single pair by setting its two summands to H+1 with H=2^23. A
   background of H makes it the sole high pair, while H+2 makes it the sole low pair. The half-way
   sums 2H+1 and 2H+3 round in opposite directions. Compare every gate signature with the inferred
   partition, including pairs which never occur at a common output. *)
let probe_masks es outputs =
  let probes =
    List.cartesian_product
      (List.dedup_and_sort ~compare:Poly.compare (List.map es ~f:pair))
      [ 8388608.; 8388610. ]
  in
  List.map probes ~f:(fun ((a, b), bg) ->
      let value addr target = if addr = target then 8388609. else bg in
      let score e = round (value e.a a +. value e.b b) in
      let maxima = Array.create ~len:outputs Float.neg_infinity in
      List.iter es ~f:(fun e -> maxima.(e.out) <- Float.max maxima.(e.out) (score e));
      let mask = Array.create ~len:(List.length es) false in
      List.iter es ~f:(fun e -> mask.(e.slot) <- Float.equal (score e) maxima.(e.out));
      mask)

let rounded_probes es outputs slot =
  let masks = probe_masks es outputs in
  let signature e = List.map masks ~f:(fun mask -> mask.(e.slot)) in
  p_all "rounded probes distinguish exactly the inferred classes" (List.cartesian_product es es)
    ~f:(fun (e, f) ->
      Bool.equal (slot e = slot f) (List.equal Bool.equal (signature e) (signature f)))

let check ~cells es bits x k dy (ga, gb) =
  let recompute = wins ~round es x k in
  let expected = Array.create ~len:(List.length es) (-1.) in
  List.iter es ~f:(fun e -> expected.(e.slot) <- (if recompute e then 1. else 0.));
  exact "every product gate matches recomputation" bits expected;
  let da, db = route es x k dy recompute in
  exact "recomputing preserves the left gradient" da ga;
  exact "recomputing preserves the right gradient" db gb;
  let count, class_of = infer es in
  let name, slot = choose es count class_of ~left:(Array.length x) ~right:(Array.length k) in
  Stdio.printf "Rounded direct cells %d (%s)\n" count name;
  p "inferred rounded capacity" (count = cells);
  rounded_probes es (Array.length dy) slot;
  (* Host replay of the inferred layout. Write once per class, scatter every occurrence. *)
  let saved = Array.create ~len:count None in
  List.iter es ~f:(fun e ->
      if Option.is_none saved.(slot e) then saved.(slot e) <- Some (recompute e));
  let read e = Option.value_exn ~here:[%here] saved.(slot e) in
  p_all "representative writes preserve all product gates" es ~f:(fun e ->
      Float.equal bits.(e.slot) (if read e then 1. else 0.));
  let da, db = route es x k dy read in
  exact "inferred layout preserves the left gradient" da ga;
  exact "inferred layout preserves the right gradient" db gb

(* Adjoint.Tropical.covers and implies. Compare f's selected pair against every rival. A shared
   coordinate cancels. Two separate one-coordinate comparisons also entail their sum. *)
let implies es e f =
  let tap i j = List.exists es ~f:(fun t -> t.out = e.out && i = t.a && j = t.b) in
  (not (List.is_empty es))
  && List.for_all es ~f:(fun t ->
      if t.out <> f.out then true
      else if t.a = f.a then t.b = f.b || (f.b = e.b && tap e.a t.b)
      else if t.b = f.b then f.a = e.a && tap t.a e.b
      else f.a = e.a && f.b = e.b && (tap t.a t.b || (tap t.a e.b && tap e.a t.b)))

(* Exhaustive oracle for these small fixtures. For each input, first reduce maxima, then compare
   with each selected pair. No symbolic reasoning here. Adjoint.Tropical.binary_iff shows why two
   input levels suffice. *)
let binary_witnesses es na nb outputs =
  let samples = 1 lsl (na + nb) in
  let separated = Array.make_matrix ~dimx:(List.length es) ~dimy:(List.length es) false in
  for assignment = 0 to samples - 1 do
    let bit j = (assignment lsr j) land 1 in
    let score e = bit e.a + bit (na + e.b) in
    let maxima = Array.create ~len:outputs (-1) in
    List.iter es ~f:(fun e -> maxima.(e.out) <- Int.max maxima.(e.out) (score e));
    let passes e = score e = maxima.(e.out) in
    List.iter es ~f:(fun e ->
        if passes e then
          List.iter es ~f:(fun f -> if not (passes f) then separated.(e.slot).(f.slot) <- true))
  done;
  Stdio.printf "%d binary inputs\n" samples;
  p_all "every symbolic implication agrees with exhaustive binary inputs"
    (List.cartesian_product es es) ~f:(fun (e, f) ->
      Bool.equal (implies es e f) (not separated.(e.slot).(f.slot)))

(* One logical gate cell per distinct implication row. Packing is an experiment on the extracted
   relations, separate from executing the compiler's original product-space program. *)
let study es x k dy (ga, gb) ~cells ~left_safe ~left_observed ~bytes_per_cell =
  binary_witnesses es (Array.length x) (Array.length k) (Array.length dy);
  let key e = List.map es ~f:(implies es e) in
  let keys = List.dedup_and_sort ~compare:Poly.compare (List.map es ~f:key) in
  let slot e =
    fst
      (Option.value_exn ~here:[%here]
         (List.findi keys ~f:(fun _ k -> List.equal Bool.equal k (key e))))
  in
  let count = List.length keys in
  Stdio.printf "Packed gate cells %d, logical bytes %d, recomputed gate cells 0\n" count
    (count * bytes_per_cell);
  p "predicted universal capacity" (count = cells);
  let recompute = wins es x k in
  let replay size address =
    let saved = Array.create ~len:size false in
    List.iter es ~f:(fun e -> saved.(address e) <- recompute e);
    let read e = saved.(address e) in
    (read, route es x k dy read)
  in
  let packed, (da, db) = replay count slot in
  p_all "packed direct reads recover every gate" es ~f:(fun e ->
      Bool.equal (packed e) (recompute e));
  exact "sharing preserves the left gradient" da ga;
  exact "sharing preserves the right gradient" db gb;
  let pairs = List.cartesian_product es es in
  let conflict (e, f) = e.a = f.a && not (implies es e f) in
  if left_safe then p_none "left address is universally safe" pairs ~f:conflict
  else p_exists "left address fails for some input" pairs ~f:conflict;
  let left, (ua, ub) = replay (Array.length x) (fun e -> e.a) in
  let differs e = Bool.(left e <> recompute e) in
  if left_observed then p_none "left address works on this input" es ~f:differs
  else p_exists "left address fails on this input" es ~f:differs;
  p "the left-address experiment distinguishes wrong pullbacks"
    (Bool.equal (Array.equal Float.equal ua ga && Array.equal Float.equal ub gb) left_observed)

let window name ~disjoint ~left_observed x_values want_a want_b =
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
  let es, bits, ga, gb, bytes_per_cell = run name x k y loss in
  exact "executed left gradient" ga want_a;
  exact "executed right gradient" gb want_b;
  check ~cells:4 es bits x_values k_values weights (ga, gb);
  study es x_values k_values weights (ga, gb) ~cells:4 ~left_safe:disjoint ~left_observed
    ~bytes_per_cell

(* The inference concerns final Boolean values, not pre-comparison sums (sum_rhs1) or physical
   writes. Even final bits can differ after rounding. On the same extracted matrix events, adding
   2^24 rounds 1 and 0 to a tie. *)
let rounding_control es =
  let x = [| 1.; 0.; 0.; 0. |] and k = [| 0.; 16777216.; 0. |] in
  let pick b = List.find_exn es ~f:(fun e -> e.a = 1 && e.b = b) in
  let e = pick 0 and f = pick 1 in
  p "exactly equivalent gates separate when sums round to binary32"
    (implies es e f && implies es f e
    && (not (wins es x k f))
    && (not (wins ~round es x k e))
    && wins ~round es x k f)

(* Row 0 has scores [3,2], row 1 has [0,0]. Without k in the right projection, all three columns
   share a comparison per row. With k, the three columns can prefer opposite indices or tie. The
   powers of two identify the outputs contributing to each input gradient. *)
let matrix name ~shared want_a want_b =
  Verdict.case name @@ fun () ->
  Stdio.printf "%s\n" name;
  Tensor.unsafe_reinitialize ();
  let xv = [| 3.; 2.; 0.; 0. |] and weights = [| 1.; 2.; 4.; 8.; 16.; 32. |] in
  let dims, kv =
    if shared then ([ 3 ], [| 1.; 0.; 2. |]) else ([ 3; 2 ], [| 1.; 0.; 0.; 2.; 0.; 1. |])
  in
  let x = input (name ^ "_x") [ 2; 2 ] xv and k = input (name ^ "_k") dims kv in
  let y =
    if shared then
      let%op y = x @^+ "ik; j => ij" k in
      y
    else
      let%op y = x @^+ "ik; jk => ij" k in
      y
  in
  let dy = NTDSL.ndarray weights ~label:[ name ^ "_dy" ] ~output_dims:[ 2; 3 ] () in
  let%op loss = y +* "ij; ij => 0" dy in
  let es, bits, ga, gb, bytes_per_cell = run name x k y loss in
  exact "executed left gradient" ga want_a;
  exact "executed right gradient" gb want_b;
  check ~cells:12 es bits xv kv weights (ga, gb);
  study es xv kv weights (ga, gb)
    ~cells:(if shared then 4 else 12)
    ~left_safe:shared ~left_observed:shared ~bytes_per_cell;
  if shared then rounding_control es

(* These fixtures use powers of two for the output cotangents. Pin both gradients from the
   specifications independently of the extracted projections and inferred layout. *)
let fixture ?(control = fun _ _ _ _ _ -> ()) name (xdims, xv) (kdims, kv) n build cells want_a
    want_b =
  Verdict.case name @@ fun () ->
  Stdio.printf "%s\n" name;
  Tensor.unsafe_reinitialize ();
  let weights = Array.init (n * n) ~f:(fun i -> Float.of_int (1 lsl i)) in
  let x = input (name ^ "_x") xdims xv and k = input (name ^ "_k") kdims kv in
  let y = build x k in
  let dy = NTDSL.ndarray weights ~label:[ name ^ "_dy" ] ~output_dims:[ n; n ] () in
  let%op loss = y +* "ij; ij => 0" dy in
  let es, bits, ga, gb, _ = run name x k y loss in
  exact "executed left gradient" ga want_a;
  exact "executed right gradient" gb want_b;
  check ~cells es bits xv kv weights (ga, gb);
  control es bits xv kv (Array.length weights)

(* Neither i nor j can be dropped. Each anti-diagonal of i+j sees the same two pairs. *)
let diagonals x k =
  let%op y = x @^+ "i<+j,k; k => i,j" [ "i"; "j" ] k in
  Shape.set_dim i 3;
  Shape.set_dim j 3;
  y

let transpose x k =
  let%op y = x @^+ "k; i<+j,k => i,j" [ "i"; "j" ] k in
  Shape.set_dim i 3;
  Shape.set_dim j 3;
  y

(* (u,v)=(0,1) and (1,0) reach the same pair within a window. Both win at (0,0). Their shared bit
   must still contribute twice. *)
let repeated x k =
  let%op y = x @^+ "i,u<+v; j,u<+v => i,j" [ "u"; "v" ] k in
  Shape.set_dim u 2;
  Shape.set_dim v 2;
  y

let rivals x k =
  let%op y = x @^+ "o<+w; j => o,j" [ "w" ] k in
  Shape.set_dim w 2;
  y

let trivial x k =
  let%op y = x @^+ "i; j => ij" k in
  y

(* Adjoint.Tropical.Rounded.Incidence.forced. Treat an arbitrary assignment of bits as hidden,
   retaining only the integer-valued gradients it gives for each one-hot cotangent. *)
let rival_control es bits x k outputs =
  (* x[1]+k[0] loses to x[0]+k[0] and beats x[2]+k[0]. Neither input address distinguishes the two
     gates, even together. *)
  p_exists "same selected pair with different rivals has conflicting gates"
    (List.cartesian_product es es) ~f:(fun (e, f) ->
      Poly.equal (pair e) (pair f) && not (Float.equal bits.(e.slot) bits.(f.slot)));
  let probes = probe_masks es outputs in
  p "six distinct pairs give twelve probes over eight events"
    (List.length probes = 12 && List.length es = 8 && outputs = 4);
  let masks = List.init 256 ~f:(fun m -> Array.init 8 ~f:(fun i -> (m lsr i) land 1 <> 0)) in
  let scatter mask dy = route es x k dy (fun e -> mask.(e.slot)) in
  let one_hot =
    List.init outputs ~f:(fun i -> Array.init outputs ~f:(fun j -> if i = j then 1. else 0.))
  in
  let margins mask = List.unzip (List.map one_hot ~f:(scatter mask)) in
  let observations ms = List.map ms ~f:(fun m -> (m, margins m)) in
  let candidates = observations masks in
  let comparisons = List.cartesian_product (observations probes) candidates in
  let same = List.equal (Array.equal Float.equal) in
  p_all "each probe mask is uniquely determined by both one-hot gradients" comparisons
    ~f:(fun ((m, (a, b)), (other, (c, d))) ->
      Bool.equal (same a c && same b d) (Array.equal Bool.equal m other));
  p_exists "the right one-hot gradients alone can miss a wrong mask" comparisons
    ~f:(fun ((_, (a, b)), (_, (c, d))) -> same b d && not (same a c));
  let actual = Array.map bits ~f:(Float.equal 1.) in
  let all = Array.create ~len:outputs 1. in
  let left, right = scatter actual all in
  let a, b = margins actual in
  p_exists "even both gradients with all ones can miss a one-hot mismatch" candidates
    ~f:(fun (other, (c, d)) ->
      let l, r = scatter other all in
      Array.equal Float.equal left l && Array.equal Float.equal right r && not (same a c && same b d))

let () =
  (* Independent closed forms with different cotangents, 7 and 11. The middle input first loses,
     then wins. All ties credit both taps. *)
  window "gl_overlap" ~disjoint:false ~left_observed:false [| 3.; 2.; 1. |] [| 7.; 11.; 0. |]
    [| 18.; 0. |];
  window "gl_ties" ~disjoint:false ~left_observed:true [| 7.; 7.; 7. |] [| 7.; 18.; 11. |]
    [| 18.; 18. |];
  window "gl_disjoint" ~disjoint:true ~left_observed:true [| 3.; 2.; 1.; 1. |]
    [| 7.; 0.; 11.; 11. |] [| 18.; 11. |];
  matrix "gl_constant" ~shared:true [| 7.; 0.; 56.; 56. |] [| 17.; 34.; 68. |];
  matrix "gl_mixed" ~shared:false [| 5.; 6.; 8.; 48. |] [| 9.; 0.; 0.; 18.; 4.; 36. |];
  let first = ([ 5; 2 ], [| 2.; 1.; 0.; 1.; 2.; 2.; 0.; 1.; 3.; 2. |])
  and second = ([ 2 ], [| 0.; 0. |]) in
  let df = [| 1.; 0.; 0.; 10.; 84.; 84.; 0.; 160.; 256.; 0. |] and ds = [| 341.; 254. |] in
  fixture "gl_diagonals" first second 3 diagonals 10 df ds;
  fixture "gl_transpose" second first 3 transpose 10 ds df;
  fixture "gl_repeated"
    ([ 2; 3 ], [| 2.; 3.; 1.; 0.; 0.; 1. |])
    ([ 2; 3 ], [| 1.; 1.; 1.; 1.; 0.; 2. |])
    2 repeated 12 [| 2.; 6.; 2.; 0.; 0.; 12. |] [| 0.; 2.; 4.; 2.; 4.; 10. |];
  fixture "gl_trivial"
    ([ 2 ], [| 2.; 1. |])
    ([ 2 ], [| 0.; 1. |])
    2 trivial 1 [| 3.; 12. |] [| 5.; 10. |];
  fixture ~control:rival_control "gl_rivals"
    ([ 3 ], [| 2.; 1.; 0. |])
    ([ 2 ], [| 0.; 16777216. |])
    2 rivals 8 [| 3.; 12.; 8. |] [| 5.; 18. |]
