(* gh-ocannl-2982. A rank fact propagates along a chain, but a marked broadcast comparison need not.
   V = [2,9], E = [2].<> and W = <>.[2] satisfy V <= E <= W. The direct comparison V <= W instead
   pairs 9 and 2. Observe both propagation paths in Stage1. The order dependence is a limit of the
   current implementation, not a requirement on future solvers. *)

open Base
open Ocannl
open Verdict.Claims

type history = Closed | Shortcut | Pinned | Stored | Reversed | Center_first | Forwarded
type outcome = Solved | Compared_nine_with_two

let run ?(aligned = false) history =
  let fresh () = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
  let v = fresh () and e = fresh () and w = fresh () in
  let dims = List.map ~f:(fun d -> Row.get_default_dim ~d ()) in
  let closed l r = { v with bcast = Broadcastable; beg_dims = dims l; dims = dims r } in
  let wide = closed [] [ 2; 9 ] and leading = closed [ 2 ] [] in
  let last = if aligned then leading else closed [] [ 2 ] in
  let pin r1 r2 = Row.Row_eq { r1; r2; origin = [] } in
  let le res opnd = Row.Row_ineq { res; opnd; origin = [] } in
  let a = [ le v e ] and b = [ le e w ] and root = [ pin v wide ] in
  let downstream = [ pin e leading; pin w last ] in
  let pins = root @ downstream in
  let steps =
    match history with
    | Closed -> [ [ le wide leading; le leading last ] ]
    | Shortcut -> [ [ le wide last ] ]
    | Pinned -> [ pins; a; b ]
    | Stored -> [ a; b; pins ]
    | Reversed -> [ b; a; pins ]
    | Center_first -> [ a; b; downstream; root ]
    | Forwarded -> [ root; a; b; downstream ]
  in
  Row.reset_row_visit_emissions ();
  let verdict =
    match
      List.fold steps ~init:([], Row.empty_env) ~f:(fun (pending, env) next ->
          Row.solve_inequalities ~stage:Stage1 (next @ pending) env)
    with
    | [], _ -> Solved
    | _ -> failwith "a comparison was deferred despite concrete pins"
    | exception (Row.Shape_error (_, trace) as exn) ->
        if
          List.exists trace ~f:(function
            | Row.Dim_mismatch [ Row.Dim { d = 9; _ }; Row.Dim { d = 2; _ } ] -> true
            | _ -> false)
        then Compared_nine_with_two
        else raise exn
  in
  (verdict, Row.row_visit_emissions ())

let () =
  let solved history = match run history with Solved, _ -> true | _ -> false in
  p_all "both local comparisons hold directly and with early pins" [ Closed; Pinned; Center_first ]
    ~f:solved;
  p "the transitive shortcut alone compares 9 with 2"
    (match run Shortcut with Compared_nine_with_two, 0 -> true | _ -> false);
  p_all "late pins succeed or expose the specific mismatch after a visit" [ Stored; Reversed ]
    ~f:(fun h -> match run h with Compared_nine_with_two, n -> n > 0 | Solved, _ -> true);
  p "wide cap forwarding succeeds or exposes the mismatch without a visit emission"
    (match run Forwarded with Solved, _ | Compared_nine_with_two, 0 -> true | _ -> false);
  p_all "aligning the last marker admits all schedules"
    [ Closed; Shortcut; Pinned; Stored; Reversed; Center_first; Forwarded ] ~f:(fun h ->
      match run ~aligned:true h with Solved, _ -> true | _ -> false)

(* The same chain through public tensor operations. Capture each entire output row. The middle
   identity permutation of a vector moves its marker past the one explicit axis. The open leaf W
   supplies offsets [0,1], so the first ReLU maps those two cells directly and the second repeats
   each of them nine times. Only the registration order of the three pins changes. *)
open Ocannl.Nn_blocks.DSL_modules

let capture t =
  let r = Shape.get_variable_ref "r" in
  let identity = NTDSL.einsum1 ~capture_dims:[ r ] "..r.. => ..r.." t () in
  (r, identity)

let surface (first, second, third) =
  Tensor.unsafe_reinitialize ();
  Row.reset_row_visit_emissions ();
  let w = NTDSL.term ~label:[ "w" ] ~batch_dims:[] ~input_dims:[] ~fetch_op:Range_over_offsets () in
  let e = NTDSL.relu w () in
  let v = NTDSL.relu e () in
  let wide = NTDSL.range_of_shape ~output_dims:[ 2; 9 ] () in
  let trailing = NTDSL.range_of_shape ~output_dims:[ 2 ] () in
  let leading = NTDSL.einsum1 "i,..r.. => i,..r.." trailing () in
  let output = ref None in
  let pair t u =
    let x, y = capture t in
    let z, _ = capture u in
    Shape.set_equal x z;
    y
  in
  let pin = function
    | 'v' -> output := Some (pair v wide)
    | 'e' -> ignore (pair e leading : Tensor.t)
    | 'w' -> ignore (pair w trailing : Tensor.t)
    | _ -> assert false
  in
  pin first;
  pin second;
  pin third;
  let name = Printf.sprintf "marker_chain_%c%c%c" first second third in
  let check = name ^ " computes the requested broadcast or reports the known late-pin mismatch" in
  match Shape.to_dims v.Tensor.shape with
  | exception Row.Shape_error (_, trace) ->
      Stdlib.Printf.eprintf "(not part of the golden) %s rejected with %d visit emissions\n%!" name
        (Row.row_visit_emissions ());
      p check
        (Char.equal third 'v'
        && Row.row_visit_emissions () > 0
        && List.exists trace ~f:(function
          | Row.Dim_mismatch [ Row.Dim { d = 9; _ }; Row.Dim { d = 2; _ } ] -> true
          | _ -> false))
  | dims ->
      let shape_ok =
        Array.equal Int.equal dims [| 2; 9 |]
        && List.length e.Tensor.shape.output.beg_dims = 1
        && List.length w.Tensor.shape.output.beg_dims = 0
      in
      let forward t =
        let comp = Train.forward t in
        { comp with asgns = Ir.Assignments.Block_comment (name, comp.asgns) }
      in
      let out = match !output with Some o -> o | None -> assert false in
      let ctx = Train.run_once ~f:forward (Context.cpu ()) out in
      Exn.protect
        ~finally:(fun () -> Context.release ctx)
        ~f:(fun () ->
          p check
            (shape_ok
            && Array.equal Float.equal
                 (Context.get_values ctx out.Tensor.value)
                 (Array.init 18 ~f:(fun i -> Float.of_int (i / 9)))))

let () =
  List.iter
    [
      ('v', 'e', 'w');
      ('v', 'w', 'e');
      ('e', 'v', 'w');
      ('w', 'v', 'e');
      ('e', 'w', 'v');
      ('w', 'e', 'v');
    ]
    ~f:surface
