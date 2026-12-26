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

let check_executed ~source ~source_label ~label ~blocks ~b ~o =
  let expected_cells = product (b @ o) in
  Verdict.case (Printf.sprintf "%s with %s" label source_label) @@ fun () ->
  Tensor.unsafe_reinitialize ();
  let output_dims = match source with `Stated -> Some [ blocks ] | _ -> None in
  let offsets = NTDSL.term ~fetch_op:Range_over_offsets ?output_dims () in
  let bits =
    TDSL.threefry4x32 ~spec:Ocannl.Operation.pin_counter_spec (TDSL.embed_self_id ()) offsets ()
  in
  let mk_draw () =
    let d = TDSL.uint4x32_to_prec_uniform bits () in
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
    | `Inferred | `Stated -> (mk_draw (), None)
    | `Shared_first n ->
        let s = mk_sibling n in
        (mk_draw (), Some (s, n))
    | `Shared_last n ->
        let d = mk_draw () in
        (d, Some (mk_sibling n, n))
  in
  let use = NTDSL.init ~l:"use" ~prec:Ir.Ops.single ~b ~o ~f:(fun _ -> 1.) () in
  let result = TDSL.pointmul draw use () in
  Train.set_materialized draw.Tensor.value;
  Option.iter sibling ~f:(fun (s, _) -> Train.set_materialized s.Tensor.value);
  let ctx =
    match (source, sibling) with
    | _, None -> Train.forward_once (Context.cpu ()) result
    | `Shared_first _, Some (s, _) ->
        let forward r =
          (* Evaluate [Train.forward] in construction order so the first consumer of [bits] owns and
             executes its code before the second reads it. *)
          let s_code = Train.forward s in
          let r_code = Train.forward r in
          Ir.Assignments.sequence [ s_code; r_code ]
        in
        Train.run_once ~f:forward (Context.cpu ()) result
    | `Shared_last _, Some (s, _) ->
        let forward r =
          let r_code = Train.forward r in
          let s_code = Train.forward s in
          Ir.Assignments.sequence [ r_code; s_code ]
        in
        Train.run_once ~f:forward (Context.cpu ()) result
    | (`Inferred | `Stated), Some _ -> assert false
  in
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
  Tensor.unsafe_reinitialize ();
  let output_dims = match source with `Stated -> Some [ blocks ] | _ -> None in
  let offsets = NTDSL.term ~fetch_op:Range_over_offsets ?output_dims () in
  let bits =
    TDSL.threefry4x32 ~spec:Ocannl.Operation.pin_counter_spec (TDSL.embed_self_id ()) offsets ()
  in
  let mk_draw () =
    let d = TDSL.uint4x32_to_prec_uniform bits () in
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
        (mk_draw (), Some s)
    | `Shared_last n ->
        let d = mk_draw () in
        (d, Some (mk_sibling n))
  in
  let use = NTDSL.init ~l:"use" ~prec:Ir.Ops.single ~b ~o ~f:(fun _ -> 1.) () in
  let result = TDSL.pointmul draw use () in
  let refused =
    match
      match (source, sibling) with
      | _, None -> Train.forward_once (Context.cpu ()) result
      | `Shared_first _, Some s ->
          let forward r =
            let s_code = Train.forward s in
            let r_code = Train.forward r in
            Ir.Assignments.sequence [ s_code; r_code ]
          in
          Train.run_once ~f:forward (Context.cpu ()) result
      | `Shared_last _, Some s ->
          let forward r =
            let r_code = Train.forward r in
            let s_code = Train.forward s in
            Ir.Assignments.sequence [ r_code; s_code ]
          in
          Train.run_once ~f:forward (Context.cpu ()) result
      | `Stated, Some _ -> assert false
    with
    | exception Row.Shape_error _ -> true
    | _ -> false
  in
  pf "%s (%s): refused before execution" label source_label refused

let () =
  let three_sources =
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
  let one_sources =
    [
      (`Stated, "stated 1 block");
      (`Shared_first 4, "shared [4] sibling first");
      (`Shared_last 4, "shared [4] sibling last");
    ]
  in
  List.iter one_sources ~f:(fun (source, source_label) ->
      check_executed ~source ~source_label ~label:"batch [2] output [2]" ~blocks:1 ~b:[ 2 ] ~o:[ 2 ];
      check_refused ~source ~source_label ~label:"batch [2] output [3]" ~blocks:1 ~b:[ 2 ] ~o:[ 3 ];
      check_refused ~source ~source_label ~label:"[3; 4]" ~blocks:1 ~b:[] ~o:[ 3; 4 ])
