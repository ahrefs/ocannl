open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2631: an [Exact] constraint over rows with no row variable reaches
   [apply_row_constraint]'s closed-row arm, which pairs the exact dims with the row's axes. When the
   two lengths differ, the refusal must be a [Row.Shape_error] naming both lengths, as the
   multi-variable path and the open-row arm already refuse, not an exception from the standard
   library. The shape programs are the issue's own: [wrap] of an array whose axis count differs from
   the axes its [~b]/[~o] name (inputs default to none). The direct solver cases reach the arm at
   Stage1 ([apply_rows_constraint]) and through elimination (Stage3, Stage5). Each kind of case
   carries a control of equal length that must solve. These are solver tests, with no backend. *)

type outcome = Solved | Shape_error of string | Other of string

let outcome f =
  match f () with
  | () -> Solved
  | exception Row.Shape_error (msg, _) -> Shape_error msg
  | exception exn -> Other (Stdlib.Printexc.to_string exn)

let describe = function
  | Solved -> "solved"
  | Shape_error msg -> "Shape_error: " ^ msg
  | Other exn -> "other exception: " ^ exn

(* The refusal names both lengths: the row's axis count and the constraint's. *)
let names_both_lengths ~row_len ~exact_len msg =
  String.is_substring msg ~substring:(Printf.sprintf "%d axes" row_len)
  && String.is_substring msg ~substring:(Printf.sprintf "%d axes" exact_len)

let check_refused label ~row_len ~exact_len f =
  let got = outcome f in
  Stdio.printf "%s: %s\n" label (describe got);
  p
    (Printf.sprintf "%s: refused with a Shape_error naming %d and %d axes" label row_len exact_len)
    (match got with
    | Shape_error msg -> names_both_lengths ~row_len ~exact_len msg
    | Solved | Other _ -> false)

let check_solved label f =
  let got = outcome f in
  Stdio.printf "%s: %s\n" label (describe got);
  p (label ^ ": solves") (match got with Solved -> true | Shape_error _ | Other _ -> false)

(* Shape programs: [wrap ~b ~o] closes all three rows, and the array's dims become the [Exact]. *)
let wrap_case ~b ~o ~dims () =
  let nd =
    Ir.Ndarray.init_array ~debug:"data" Ir.Ops.single ~dims:(Array.of_list dims) ~padding:None
      ~f:(fun _ -> 0.)
  in
  (* A refusal can taint the open suffix (gh-ocannl-1301): discard it before the next case. *)
  Exn.protect
    ~f:(fun () -> ignore (TDSL.wrap ~l:"data" ~b ~o nd () : Tensor.t))
    ~finally:(fun () ->
      if Option.is_some (Shape.taint_provenance ()) then Tensor.rewind_to_last_closure ())

let origin : Row.constraint_origin list = []
let dim d = Row.get_default_dim ~d ()

let closed dims : Row.t =
  { beg_dims = []; dims = List.map dims ~f:dim; bcast = Broadcastable; prov = Row.empty_provenance }

let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)

(* Direct solver: an [Exact] over two closed rows, as [wrap]'s batch and output rows. *)
let solver_case ~stage ~rows ~exact () =
  Row.reset_transient ();
  let constr = Row.Exact (List.map exact ~f:dim) in
  let _pending, _env =
    Row.solve_inequalities ~stage
      [ Row.Rows_constr { r = List.map rows ~f:closed; constr; origin } ]
      Row.empty_env
  in
  ()

let () =
  Verdict.case "wrap" (fun () ->
      (* The issue's case: two named axes over a three-axis array. *)
      check_refused "wrap ~b:[2] ~o:[3] of a 2x3x5 array" ~row_len:2 ~exact_len:3
        (wrap_case ~b:[ 2 ] ~o:[ 3 ] ~dims:[ 2; 3; 5 ]);
      (* The converse: three named axes over a two-axis array. *)
      check_refused "wrap ~b:[2] ~o:[3; 5] of a 2x3 array" ~row_len:3 ~exact_len:2
        (wrap_case ~b:[ 2 ] ~o:[ 3; 5 ] ~dims:[ 2; 3 ]);
      check_solved "wrap ~b:[2] ~o:[3; 5] of a 2x3x5 array (control)"
        (wrap_case ~b:[ 2 ] ~o:[ 3; 5 ] ~dims:[ 2; 3; 5 ]));
  List.iter [ Row.Stage1; Stage3; Stage5 ] ~f:(fun stage ->
      let at = " at " ^ stage_name stage in
      Verdict.case ("solver" ^ at) (fun () ->
          check_refused
            ("closed rows [2] [3] against Exact [2; 3; 5]" ^ at)
            ~row_len:2 ~exact_len:3
            (solver_case ~stage ~rows:[ [ 2 ]; [ 3 ] ] ~exact:[ 2; 3; 5 ]);
          check_refused
            ("closed rows [2] [3; 5] against Exact [2; 3]" ^ at)
            ~row_len:3 ~exact_len:2
            (solver_case ~stage ~rows:[ [ 2 ]; [ 3; 5 ] ] ~exact:[ 2; 3 ]);
          check_solved
            ("closed rows [2] [3; 5] against Exact [2; 3; 5] (control)" ^ at)
            (solver_case ~stage ~rows:[ [ 2 ]; [ 3; 5 ] ] ~exact:[ 2; 3; 5 ])))
