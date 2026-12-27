open! Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Train = Ocannl.Train

(* gh-ocannl-3077: executed cc witness for packed draws whose block count is already known (stated
   on [Range_over_offsets] or fixed by a shared-bits sibling conversion in either order). Checks
   exact batch/input/output rows and counts finite distinct values on both the draw(s) and the
   all-ones pointwise result so a repeated/broadcast draw can never pass. *)

let row_dims (r : Row.t) =
  match r.bcast with
  | Row.Row_var _ -> None
  | Row.Broadcastable ->
      Option.all
        (List.map (r.beg_dims @ r.dims) ~f:(function Row.Dim { d; _ } -> Some d | _ -> None))

let shape_matches (sh : Shape.t) ~b ~i ~o =
  match (row_dims sh.batch, row_dims sh.input, row_dims sh.output) with
  | Some rb, Some ri, Some ro ->
      List.equal Int.equal rb b && List.equal Int.equal ri i && List.equal Int.equal ro o
  | _ -> false

let product dims = List.fold dims ~init:1 ~f:( * )

let check_finite_distinct label ctx (t : Tensor.t) expected_cells =
  let values = Array.to_list (Context.get_values ctx t.Tensor.value) in
  let seen = Hash_set.create (module Float) in
  p_all ~min:expected_cells label values ~f:(fun x ->
      let fresh = Float.is_finite x && not (Hash_set.mem seen x) in
      Hash_set.add seen x;
      fresh)

type counter_source = [ `Stated | `Shared_first of int | `Shared_last of int ]

let make_graph ~source ~blocks ?batch_dims ?input_dims ?output_dims () =
  let offset_dims = match source with `Stated -> Some [ blocks ] | _ -> None in
  let offsets = NTDSL.term ~fetch_op:Range_over_offsets ?output_dims:offset_dims () in
  let bits =
    TDSL.threefry4x32 ~spec:Ocannl.Operation.pin_counter_spec (TDSL.embed_self_id ()) offsets ()
  in
  let mk_draw () =
    let d = TDSL.uint4x32_to_prec_uniform bits ?batch_dims ?input_dims ?output_dims () in
    Ir.Tnode.update_prec d.Tensor.value Ir.Ops.single;
    d
  in
  let mk_sibling n =
    let s =
      TDSL.uint4x32_to_prec_uniform bits ~batch_dims:[] ~input_dims:[] ~output_dims:[ n ] ()
    in
    Ir.Tnode.update_prec s.Tensor.value Ir.Ops.single;
    s
  in
  let draw, sibling =
    match source with
    | `Stated -> (mk_draw (), None)
    | `Shared_first n ->
        let s = mk_sibling n in
        (mk_draw (), Some (s, n))
    | `Shared_last n ->
        let d = mk_draw () in
        (d, Some (mk_sibling n, n))
  in
  (bits, draw, sibling)

let build_graph ~source ~blocks ?input_dims ?output_dims () =
  Tensor.unsafe_reinitialize ();
  make_graph ~source ~blocks ?input_dims ?output_dims ()

let observe t = [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ]

let run_graph ~source ~sibling ~draw ~result =
  let requests = observe draw @ Option.value_map sibling ~default:[] ~f:(fun (s, _) -> observe s) in
  match (source, sibling) with
  | _, None -> Train.forward_once ~requests (Context.cpu ()) result
  | `Shared_first _, Some (s, _) ->
      let forward r =
        (* Evaluate [Train.forward] in construction order so the first consumer of [bits] owns and
           executes its code before the second reads it. *)
        let s_code = Train.forward s in
        let r_code = Train.forward r in
        Ir.Assignments.sequence [ s_code; r_code ]
      in
      Train.run_once ~requests ~f:forward (Context.cpu ()) result
  | `Shared_last _, Some (s, _) ->
      let forward r =
        let r_code = Train.forward r in
        let s_code = Train.forward s in
        Ir.Assignments.sequence [ r_code; s_code ]
      in
      Train.run_once ~requests ~f:forward (Context.cpu ()) result
  | `Stated, Some _ -> assert false

let check_executed ~source ~source_label ~label ~blocks ~b ~o =
  let expected_cells = product (b @ o) in
  Verdict.case (Printf.sprintf "%s with %s" label source_label) @@ fun () ->
  let bits, draw, sibling = build_graph ~source ~blocks () in
  let use = NTDSL.init ~l:"use" ~prec:Ir.Ops.single ~b ~o ~f:(fun _ -> 1.) () in
  let result = TDSL.pointmul draw use () in
  let ctx = run_graph ~source ~sibling ~draw ~result in
  pf "%s (%s): exact bits/draw/result shapes and cell counts" label source_label
    (shape_matches bits.Tensor.shape ~b:[] ~i:[] ~o:[ blocks ]
    && shape_matches draw.Tensor.shape ~b ~i:[] ~o
    && shape_matches result.Tensor.shape ~b ~i:[] ~o
    && Array.length (Context.get_values ctx draw.Tensor.value) = expected_cells
    && Array.length (Context.get_values ctx result.Tensor.value) = expected_cells);
  check_finite_distinct
    (Printf.sprintf "%s (%s): draw has %d finite distinct values" label source_label expected_cells)
    ctx draw expected_cells;
  check_finite_distinct
    (Printf.sprintf "%s (%s): result has %d finite distinct values" label source_label
       expected_cells)
    ctx result expected_cells;
  Option.iter sibling ~f:(fun (s, n) ->
      pf "%s (%s): shared sibling has exact shape [%d] and cell count" label source_label n
        (shape_matches s.Tensor.shape ~b:[] ~i:[] ~o:[ n ]
        && Array.length (Context.get_values ctx s.Tensor.value) = n);
      check_finite_distinct
        (Printf.sprintf "%s (%s): shared sibling has %d finite distinct values" label source_label n)
        ctx s n)

let check_refused ~source ~source_label ~label ~blocks ~b ~o =
  let _bits, draw, sibling = build_graph ~source ~blocks () in
  let use = NTDSL.init ~l:"use" ~prec:Ir.Ops.single ~b ~o ~f:(fun _ -> 1.) () in
  let result = TDSL.pointmul draw use () in
  let refused =
    match run_graph ~source ~sibling ~draw ~result with
    | exception Row.Shape_error _ -> true
    | _ -> false
  in
  pf "%s (%s): refused before execution" label source_label refused

let stretch draw = TDSL.stretch draw ()
let times2 t = TDSL.pointmul t (TDSL.number 2.) ()
let indexed i t = TDSL.einsum1 (Printf.sprintf "%d => 0" i) t ()

let check_index ~blocks ~source ~source_label ~index ~scale f =
  let n = 4 * blocks in
  Verdict.case source_label @@ fun () ->
  let bits, draw, sibling = build_graph ~source ~blocks () in
  let result = indexed index (f draw) in
  let ctx = run_graph ~source ~sibling ~draw ~result in
  let cells = Context.get_values ctx draw.Tensor.value in
  let output = Context.get_values ctx result.Tensor.value in
  pf "index %d (%s) reads cell %d of [%d] and gives a singleton" index source_label index n
    (shape_matches bits.Tensor.shape ~b:[] ~i:[] ~o:[ blocks ]
    && shape_matches draw.Tensor.shape ~b:[] ~i:[] ~o:[ n ]
    && shape_matches result.Tensor.shape ~b:[] ~i:[] ~o:[ 1 ]
    && Array.length cells = n
    && Array.length output = 1
    && Float.equal output.(0) (scale *. cells.(index)));
  check_finite_distinct
    (Printf.sprintf "index %d (%s) draws %d finite distinct values" index source_label n)
    ctx draw n

let check_coupled_draws () =
  Verdict.case "coupled draws at 1|5" @@ fun () ->
  Tensor.unsafe_reinitialize ();
  let _, u, _ = make_graph ~source:`Stated ~batch_dims:[] ~input_dims:[] ~blocks:2 () in
  let _, w, _ = make_graph ~source:`Stated ~input_dims:[] ~blocks:3 () in
  let result = TDSL.einsum1 "1|5 => 0" (TDSL.pointmul (stretch u) (stretch w) ()) () in
  let ctx = Train.forward_once ~requests:(observe u @ observe w) (Context.cpu ()) result in
  let cells t = Context.get_values ctx t.Tensor.value in
  let us, ws, out = (cells u, cells w, cells result) in
  p "coupled draws keep [6] and [2; 6] and read the last cell of each"
    (shape_matches u.Tensor.shape ~b:[] ~i:[] ~o:[ 6 ]
    && shape_matches w.Tensor.shape ~b:[ 2 ] ~i:[] ~o:[ 6 ]
    && shape_matches result.Tensor.shape ~b:[] ~i:[] ~o:[ 1 ]
    && Array.length us = 6
    && Array.length ws = 12
    && Array.length out = 1
    && Float.equal out.(0) Stdlib.Int32.(float_of_bits (bits_of_float (us.(5) *. ws.(11)))));
  check_finite_distinct "first draw has 6 finite distinct values" ctx u 6;
  check_finite_distinct "second draw has 12 finite distinct values" ctx w 12

let joint_draws ~index left right =
  Tensor.unsafe_reinitialize ();
  let draw blocks =
    let _, u, _ = make_graph ~source:`Stated ~blocks ~batch_dims:[] ~input_dims:[] () in
    u
  in
  let u = draw left in
  let w = draw right in
  (u, w, indexed index (TDSL.pointmul (stretch u) (stretch w) ()))

let check_joint_draws () =
  List.iter [ 2; 3 ] ~f:(fun blocks ->
      let n = blocks * 4 in
      Verdict.case (Printf.sprintf "independent draws at index 5 with %d blocks" blocks)
      @@ fun () ->
      let u, w, result = joint_draws ~index:5 blocks blocks in
      let ctx = Train.forward_once ~requests:(observe u @ observe w) (Context.cpu ()) result in
      let cells t = Context.get_values ctx t.Tensor.value in
      let us, ws, out = (cells u, cells w, cells result) in
      pf "two independent draws read cell 5 of both [%d] operands" n
        (shape_matches u.Tensor.shape ~b:[] ~i:[] ~o:[ n ]
        && shape_matches w.Tensor.shape ~b:[] ~i:[] ~o:[ n ]
        && shape_matches result.Tensor.shape ~b:[] ~i:[] ~o:[ 1 ]
        && Array.length us = n
        && Array.length ws = n
        && Array.length out = 1
        && Float.equal out.(0) Stdlib.Int32.(float_of_bits (bits_of_float (us.(5) *. ws.(5)))));
      check_finite_distinct
        (Printf.sprintf "first independent draw has %d finite distinct values" n)
        ctx u n;
      check_finite_distinct
        (Printf.sprintf "second independent draw has %d finite distinct values" n)
        ctx w n);
  p "index 13 exceeds the common two-block capacity"
    (match
       let _, _, result = joint_draws ~index:13 2 2 in
       Train.forward_once (Context.cpu ()) result
     with
    | exception Row.Shape_error (msg, _) ->
        String.is_substring msg ~substring:"no total in 5..8 is a multiple of 14"
    | _ -> false);
  p "two and three blocks at index 5 name the minimum, both ranges and remedy"
    (match
       let _, _, result = joint_draws ~index:5 2 3 in
       Train.forward_once (Context.cpu ()) result
     with
    | exception Row.Shape_error (msg, _) ->
        String.is_substring msg ~substring:"at least 6"
        && String.is_substring msg ~substring:"5..8"
        && String.is_substring msg ~substring:"9..12"
        && String.is_substring msg ~substring:"Specify compatible draw sizes"
    | _ -> false)

let check_reader blocks =
  let n = 4 * blocks in
  Verdict.case (Printf.sprintf "extra reader with %d blocks" blocks) @@ fun () ->
  let _, draw, _ = build_graph ~source:`Stated ~blocks () in
  let s = stretch draw in
  let read = indexed 5 s in
  let sum = TDSL.einsum1 "i => 0" (times2 s) () in
  let forward t =
    let first = Train.forward read in
    Ir.Assignments.sequence [ first; Train.forward t ]
  in
  let ctx =
    Train.run_once ~requests:(observe draw @ observe read) ~f:forward (Context.cpu ()) sum
  in
  let cells t = Context.get_values ctx t.Tensor.value in
  let xs, out, reduced = (cells draw, cells read, cells sum) in
  pf "extra reader keeps [%d] and index 5 reads its sixth cell" n
    (shape_matches draw.Tensor.shape ~b:[] ~i:[] ~o:[ n ]
    && shape_matches s.Tensor.shape ~b:[] ~i:[] ~o:[ n ]
    && shape_matches read.Tensor.shape ~b:[] ~i:[] ~o:[ 1 ]
    && Array.length xs = n
    && Array.length out = 1
    && Float.equal out.(0) xs.(5));
  let expected = 2. *. Array.sum (module Float) xs ~f:Fn.id in
  pf "second reader sums twice all %d cells" n
    (shape_matches sum.Tensor.shape ~b:[] ~i:[] ~o:[ 1 ]
    && Array.length reduced = 1
    && Float.(abs (reduced.(0) - expected) <= 0.00001));
  check_finite_distinct (Printf.sprintf "shared draw has %d finite distinct values" n) ctx draw n

let ones_table ~batch_alignment ~b ~o =
  let values =
    Ir.Ndarray.init_array ~debug:"c" Ir.Ops.single
      ~dims:[| product (b @ o) |]
      ~padding:None
      ~f:(fun _ -> 1.)
  in
  NTDSL.reshape ~batch_alignment ~l:"c" ~b ~o values ()

let mixed_batch_use draw ~spec ~b ~o =
  let consume alignment =
    let c = ones_table ~batch_alignment:alignment ~b ~o in
    TDSL.einsum spec (TDSL.relu draw ()) c ()
  in
  TDSL.add (consume `Prefix) (consume `Suffix) ()

let check_mixed_executed ~label ~blocks ?output_dims ~spec ~b ~o () =
  let expected_cells = product (b @ o) in
  Verdict.case label @@ fun () ->
  let bits, draw, sibling = build_graph ~source:`Stated ~blocks ~input_dims:[] ?output_dims () in
  let result = mixed_batch_use draw ~spec ~b ~o in
  let ctx = run_graph ~source:`Stated ~sibling ~draw ~result in
  pf "%s: exact bits/draw shapes and cell count" label
    (shape_matches bits.Tensor.shape ~b:[] ~i:[] ~o:[ blocks ]
    && shape_matches draw.Tensor.shape ~b ~i:[] ~o
    && Array.length (Context.get_values ctx draw.Tensor.value) = expected_cells);
  check_finite_distinct
    (Printf.sprintf "%s: draw has %d finite distinct values" label expected_cells)
    ctx draw expected_cells

let check_mixed_refused ~label ~blocks ?output_dims ~spec ~b ~o () =
  let _bits, draw, sibling = build_graph ~source:`Stated ~blocks ~input_dims:[] ?output_dims () in
  let result = mixed_batch_use draw ~spec ~b ~o in
  let refused =
    match run_graph ~source:`Stated ~sibling ~draw ~result with
    | exception Row.Shape_error _ -> true
    | _ -> false
  in
  pf "%s: refused before execution" label refused

let () =
  let three_sources : (counter_source * string) list =
    [
      (`Stated, "stated 3 blocks");
      (`Shared_first 12, "shared [12] sibling first");
      (`Shared_last 12, "shared [12] sibling last");
    ]
  in
  List.iter
    [
      ("[12]", [], [ 12 ]);
      ("[9]", [], [ 9 ]);
      ("[10]", [], [ 10 ]);
      ("[11]", [], [ 11 ]);
      ("[3; 4]", [], [ 3; 4 ]);
    ]
    ~f:(fun (label, b, o) ->
      List.iter three_sources ~f:(fun (source, source_label) ->
          check_executed ~source ~source_label ~label ~blocks:3 ~b ~o));
  List.iter three_sources ~f:(fun (source, source_label) ->
      check_refused ~source ~source_label ~label:"[13]" ~blocks:3 ~b:[] ~o:[ 13 ]);
  let one_sources : (counter_source * string) list =
    [
      (`Stated, "stated 1 block");
      (`Shared_first 4, "shared [4] sibling first");
      (`Shared_last 4, "shared [4] sibling last");
    ]
  in
  List.iter one_sources ~f:(fun (source, source_label) ->
      check_executed ~source ~source_label ~label:"batch [2] output [2]" ~blocks:1 ~b:[ 2 ] ~o:[ 2 ];
      check_refused ~source ~source_label ~label:"batch [2] output [3]" ~blocks:1 ~b:[ 2 ] ~o:[ 3 ];
      check_refused ~source ~source_label ~label:"[3; 4]" ~blocks:1 ~b:[] ~o:[ 3; 4 ]);
  List.iter three_sources ~f:(fun (source, source_label) ->
      check_index ~blocks:3 ~source ~source_label ~index:5 ~scale:1. stretch);
  List.iter
    [
      (`Stated, "stated 2 blocks");
      (`Shared_first 8, "shared [8] sibling first");
      (`Shared_last 8, "shared [8] sibling last");
    ]
    ~f:(fun (source, source_label) ->
      check_index ~blocks:2 ~source ~source_label ~index:5 ~scale:1. stretch);
  check_coupled_draws ();
  check_joint_draws ();
  check_index ~source:`Stated ~blocks:1 ~source_label:"stated 1 block" ~index:0 ~scale:1. stretch;
  List.iter [ 2; 3 ] ~f:(fun blocks ->
      let check label =
        check_index ~source:`Stated ~blocks
          ~source_label:(Printf.sprintf "%s, %d blocks" label blocks)
      in
      check "direct u" ~index:5 ~scale:1. Fn.id;
      check_reader blocks;
      check "stretch u" ~index:0 ~scale:1. stretch;
      check "stretch u *. 2" ~index:5 ~scale:2. (fun u -> times2 (stretch u));
      check "(u *. 2) *. 2" ~index:5 ~scale:4. (fun u -> times2 (times2 u)));
  List.iter one_sources ~f:(fun (source, source_label) ->
      let _, draw, _ = build_graph ~source ~blocks:1 () in
      pf "index 5 (%s) exceeds capacity" source_label
        (match
           indexed 5 (stretch draw) |> ignore;
           Shape.finish_inference ()
         with
        | exception Row.Shape_error (msg, _) ->
            String.is_substring msg ~substring:"no total in 1..4 is a multiple of 6"
        | _ -> false));
  (* Opposite-marker batch controls: fitting multi-row [6] on 2 blocks, fitting multi-row [2]x[2] on
     1 block, fitting single-row [6] on 2 blocks, and over-capacity single-row [6] on 1 block. *)
  check_mixed_executed ~label:"opposite-marker multi-row batch [6] (stated 2 blocks)" ~blocks:2
    ~spec:"..b..|; ..b..| => ..b..|" ~b:[ 6 ] ~o:[] ();
  check_mixed_executed ~label:"opposite-marker multi-row batch [2] output [2] (stated 1 block)"
    ~blocks:1 ~spec:"..b..|->..o..; ..b..|->..o.. => ..b..|->..o.." ~b:[ 2 ] ~o:[ 2 ] ();
  check_mixed_executed ~label:"opposite-marker single-row batch [6] (stated 2 blocks)" ~blocks:2
    ~output_dims:[] ~spec:"..b..|; ..b..| => |" ~b:[ 6 ] ~o:[] ();
  check_mixed_refused ~label:"opposite-marker single-row batch [6] (stated 1 block)" ~blocks:1
    ~output_dims:[] ~spec:"..b..|; ..b..| => |" ~b:[ 6 ] ~o:[] ()
