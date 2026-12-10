open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2635, gh-ocannl-2679: [apply_rows_constraint] answers an [Exact] of one axis over a
   multi-variable [Row.row_group] by peeling trailing empty rows: a closed empty row is dropped, an
   empty input-kind row variable is closed empty, and the remaining prefix is solved structurally.
   [Row.row_group] bounds [Rows_constr.r] to at most three rows ([One_row | Two_rows | Three_rows])
   by construction, making the old 19+/66-row hand-built lists unrepresentable at compile time and
   making [apply_rows_constraint] non-recursive (at most two peels: [Three_rows] -> [Two_rows] ->
   [One_row]). These cases pin every representable peel shape of [row_group]. Solver tests, with no
   backend. *)

let origin : Row.constraint_origin list = []
let size = 5

let empty_var ~sh_id kind : Row.t * Row.row_var =
  let v = Row.get_row_var () in
  ({ beg_dims = []; dims = []; bcast = Row_var v; prov = Row.provenance ~sh_id ~kind }, v)

let closed_empty : Row.t =
  { beg_dims = []; dims = []; bcast = Broadcastable; prov = Row.empty_provenance }

(* The sizes of a solved closed row, [None] while the variable is open. *)
let solved_sizes env v =
  match Row.find_row_entry env v with
  | Some (Solved_row { beg_dims; dims; bcast = Broadcastable; _ }) ->
      Some (List.map (beg_dims @ dims) ~f:(function Row.Dim { d; _ } -> Some d | _ -> None))
  | _ -> None

let show = function
  | None -> "open"
  | Some sizes ->
      "["
      ^ String.concat ~sep:"; " (List.map sizes ~f:(Option.value_map ~default:"?" ~f:Int.to_string))
      ^ "]"

let constr = Row.Exact [ Row.get_default_dim ~d:size () ]

let check_two_outputs ~peel_kind ~label =
  Row.reset_transient ();
  let first, a = empty_var ~sh_id:1 `Output in
  let last, b = empty_var ~sh_id:2 `Output in
  let rows, peeled_var =
    match peel_kind with
    | `None -> (Row.Two_rows (first, last), None)
    | `Closed -> (Row.Three_rows (first, last, closed_empty), None)
    | `Input ->
        let inp, v = empty_var ~sh_id:3 `Input in
        (Row.Three_rows (first, last, inp), Some v)
  in
  let _pending, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Rows_constr { r = rows; constr; origin } ]
      Row.empty_env
  in
  Stdio.printf "%s: first %s, last %s\n" label
    (show (solved_sizes env a))
    (show (solved_sizes env b));
  p
    (label ^ ": the last output row takes the axis")
    ([%equal: int option list option] (solved_sizes env b) (Some [ Some size ]));
  p
    (label ^ ": the first output row closes empty")
    ([%equal: int option list option] (solved_sizes env a) (Some []));
  Option.iter peeled_var ~f:(fun v ->
      p
        (label ^ ": the peeled input row closes empty")
        ([%equal: int option list option] (solved_sizes env v) (Some [])))

(* Two peels from [Three_rows] down to [One_row], or one peel dropping to a single open row: the
   peeled inputs close empty at Stage1 and the surviving output variable receives [Exact [size]],
   closing to [size] through the closing stages. *)
let check_peel_to_single ~mid_kind ~label =
  Row.reset_transient ();
  let out, o = empty_var ~sh_id:1 `Output in
  let inp_last, i_last = empty_var ~sh_id:3 `Input in
  let rows, mid_var =
    match mid_kind with
    | `Closed -> (Row.Three_rows (out, closed_empty, inp_last), None)
    | `Input ->
        let mid, v = empty_var ~sh_id:2 `Input in
        (Row.Three_rows (out, mid, inp_last), Some v)
  in
  let pending, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Rows_constr { r = rows; constr; origin }; Row.Shape_row (out, origin) ]
      Row.empty_env
  in
  let _pending, env =
    Row.solve_closing_stages
      ~stages:[ Stage2; Stage3; Stage4; Stage5; Stage6a; Stage6b; Stage7 ]
      pending env
  in
  Stdio.printf "%s: output %s\n" label (show (solved_sizes env o));
  p
    (label ^ ": the surviving output row takes the axis")
    ([%equal: int option list option] (solved_sizes env o) (Some [ Some size ]));
  p
    (label ^ ": the trailing input row closes empty")
    ([%equal: int option list option] (solved_sizes env i_last) (Some []));
  Option.iter mid_var ~f:(fun v ->
      p
        (label ^ ": the middle input row closes empty")
        ([%equal: int option list option] (solved_sizes env v) (Some [])))

(* The [Shape] layout: [Three_rows (batch, output, input)]. *)
let check_shape_triple () =
  Row.reset_transient ();
  let batch, b = empty_var ~sh_id:1 `Batch in
  let out, o = empty_var ~sh_id:2 `Output in
  let inp, i = empty_var ~sh_id:3 `Input in
  let _pending, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Rows_constr { r = Three_rows (batch, out, inp); constr; origin } ]
      Row.empty_env
  in
  Stdio.printf "shape triple: batch %s, output %s, input %s\n"
    (show (solved_sizes env b))
    (show (solved_sizes env o))
    (show (solved_sizes env i));
  p "shape triple: batch closes empty"
    ([%equal: int option list option] (solved_sizes env b) (Some []));
  p "shape triple: output takes the axis"
    ([%equal: int option list option] (solved_sizes env o) (Some [ Some size ]));
  p "shape triple: input closes empty"
    ([%equal: int option list option] (solved_sizes env i) (Some []))

let () =
  Verdict.case "two outputs" (fun () ->
      check_two_outputs ~peel_kind:`None ~label:"two outputs (0 peels)";
      check_two_outputs ~peel_kind:`Closed ~label:"two outputs + closed (1 peel)";
      check_two_outputs ~peel_kind:`Input ~label:"two outputs + input (1 peel)");
  Verdict.case "peel to single" (fun () ->
      check_peel_to_single ~mid_kind:`Closed ~label:"output + closed + input (1 peel to single var)";
      check_peel_to_single ~mid_kind:`Input ~label:"output + input + input (2 peels)");
  Verdict.case "shape triple" check_shape_triple
