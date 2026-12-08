open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2635: [apply_rows_constraint] answers an [Exact] of one axis over rows with several row
   variables by peeling the last row while it is empty: a closed empty row is dropped, an empty
   input-kind row variable is closed empty, then the rest is solved again. Each peel recursed one
   level deeper, and a guard at depth 16 returned no constraints and the unchanged environment: the
   constraint was neither applied nor retained, so the output row variable stayed open. The
   recursion needs no bound, since every peel shortens the row list. Each case puts two empty
   output-kind row variables in front of [n] peelable rows; the last output variable must take the
   one axis and the first must close empty, for every [n], below the old bound and past it. These
   are solver tests, with no backend. *)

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

let check ~peel ~n =
  let label = Printf.sprintf "%s x %d" peel n in
  Row.reset_transient ();
  let first, a = empty_var ~sh_id:1 `Output in
  let last, b = empty_var ~sh_id:2 `Output in
  let peeled, peeled_vars =
    List.unzip
    @@ List.init n ~f:(fun i ->
        match peel with
        | "closed" -> (closed_empty, None)
        | _ ->
            let r, v = empty_var ~sh_id:(3 + i) `Input in
            (r, Some v))
  in
  let constr = Row.Exact [ Row.get_default_dim ~d:size () ] in
  let _pending, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Rows_constr { r = first :: last :: peeled; constr; origin } ]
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
  match List.filter_opt peeled_vars with
  | [] -> (* Closed rows, or no rows peeled: no input variable to close. *) ()
  | input_vars ->
      p_all (label ^ ": every peeled input row closes empty") input_vars ~f:(fun v ->
          [%equal: int option list option] (solved_sizes env v) (Some []))

(* 16 peels stayed under the old guard; 17 is the first that reached it. *)
let () =
  List.iter [ "closed"; "input" ] ~f:(fun peel ->
      Verdict.case peel (fun () -> List.iter [ 0; 16; 17; 64 ] ~f:(fun n -> check ~peel ~n)))
