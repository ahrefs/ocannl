open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2633: an [Exact] constraint over an open row [{ beg_dims; ..v..; dims }] consumes the
   row's flank axes: [v] is left the middle of the exact dims, and each flank axis must equal the
   exact dim it consumes. The solver reduces the constraint by the flanks before storing it on [v]
   (Stage1, Stage2) or before closing [v] (elimination, from Stage3), so whatever equates the flank
   axes must happen where the constraint is reduced. The shape program is the issue's own: [wrap]
   with output [7] over a 2x5 array and the batch row open, whose output axis 7 consumes the array's
   last axis 5. The direct solver cases reach the store phase at Stage1 and Stage2 and elimination
   at Stage3 and Stage5: a constant flank that disagrees must be refused, at either end of the row,
   and a variable flank must be solved to the dim it consumes. The refusals have controls that agree
   and solve; the stored cases are the routes of gh-ocannl-2632 (a stored [Exact] or [Total_elems]
   conjoined with the reduction). These are solver tests, with no backend. *)

type outcome = Solved of Row.environment | Shape_error of string | Other of string

let outcome f =
  match f () with
  | env -> Solved env
  | exception Row.Shape_error (msg, _) -> Shape_error msg
  | exception exn -> Other (Stdlib.Printexc.to_string exn)

let describe = function
  | Solved _ -> "solved"
  | Shape_error msg -> "Shape_error: " ^ msg
  | Other exn -> "other exception: " ^ exn

let origin : Row.constraint_origin list = []
let dim d = Row.get_default_dim ~d ()
let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)

let row ?(beg_dims = []) ?(dims = []) v : Row.t =
  { beg_dims; dims; bcast = Row_var v; prov = Row.empty_provenance }

let exact sizes = Row.Exact (List.map sizes ~f:dim)

(* What [v] is left admitting: its stored [Exact], or the row it is solved to. *)
let admits_exactly env v sizes =
  let size_of = function Row.Dim { d; _ } -> Some d | _ -> None in
  let is_sizes ds =
    List.equal (Option.equal Int.equal) (List.map ds ~f:size_of) (List.map sizes ~f:Option.some)
  in
  match Row.find_row_entry env v with
  | Some (Bounds_row { constr = Exact ds; _ }) -> is_sizes ds
  | Some (Solved_row { beg_dims = []; dims; bcast = Broadcastable; _ }) -> is_sizes dims
  | _ -> false

let sizes_to_string sizes = String.concat ~sep:"x" (List.map sizes ~f:Int.to_string)

(* [first] is solved at Stage1 (an earlier constraint stored on [v]), then [second] at [stage]. *)
let solve ~stage ?(first = []) second () =
  let _, env = Row.solve_inequalities ~stage:Stage1 first Row.empty_env in
  snd @@ Row.solve_inequalities ~stage second env

let check_refused label f =
  let got = outcome f in
  Stdio.printf "%s: %s\n" label (describe got);
  p
    (label ^ ": refused with a Shape_error")
    (match got with Shape_error _ -> true | Solved _ | Other _ -> false)

(* [vars]: each flank variable with the dim it must be solved to. *)
let check_solved label ~v ~expect_v ~vars f =
  let got = outcome f in
  Stdio.printf "%s: %s\n" label (describe got);
  p (label ^ ": solves") (match got with Solved _ -> true | Shape_error _ | Other _ -> false);
  match got with
  | Shape_error _ | Other _ -> ()
  | Solved env ->
      pf "%s: v admits exactly %s" label (sizes_to_string expect_v) (admits_exactly env v expect_v);
      List.iter vars ~f:(fun (name, x, n) ->
          pf "%s: %s = %d" label name n (Option.equal Int.equal (Row.get_dim_val env x) (Some n)))

let solver_cases stage =
  let at = " at " ^ stage_name stage in
  let fresh () =
    Row.reset_transient ();
    Row.get_row_var ()
  in
  (* The issue's case: the trailing flank 7 consumes the exact dim 5. *)
  (let v = fresh () in
   check_refused
     ("{ ..v.., 7 } against Exact [2; 5]" ^ at)
     (solve ~stage
        [ Row.Rows_constr { r = [ row ~dims:[ dim 7 ] v ]; constr = exact [ 2; 5 ]; origin } ]));
  (let v = fresh () in
   check_solved
     ("{ ..v.., 5 } against Exact [2; 5] (control)" ^ at)
     ~v ~expect_v:[ 2 ] ~vars:[]
     (solve ~stage
        [ Row.Rows_constr { r = [ row ~dims:[ dim 5 ] v ]; constr = exact [ 2; 5 ]; origin } ]));
  (* The leading flank, as block and stack rows carry it. *)
  (let v = fresh () in
   check_refused
     ("{ 7, ..v.. } against Exact [5; 2]" ^ at)
     (solve ~stage
        [ Row.Rows_constr { r = [ row ~beg_dims:[ dim 7 ] v ]; constr = exact [ 5; 2 ]; origin } ]));
  (let v = fresh () in
   check_solved
     ("{ 5, ..v.. } against Exact [5; 2] (control)" ^ at)
     ~v ~expect_v:[ 2 ] ~vars:[]
     (solve ~stage
        [ Row.Rows_constr { r = [ row ~beg_dims:[ dim 5 ] v ]; constr = exact [ 5; 2 ]; origin } ]));
  (* Variable flanks at both ends are solved to the dims they consume. *)
  (let v = fresh () in
   let a = Row.get_var () and c = Row.get_var () in
   check_solved
     ("{ a, ..v.., c } against Exact [3; 2; 5]" ^ at)
     ~v ~expect_v:[ 2 ]
     ~vars:[ ("a", a, 3); ("c", c, 5) ]
     (solve ~stage
        [
          Row.Rows_constr
            {
              r = [ row ~beg_dims:[ Var a ] ~dims:[ Var c ] v ];
              constr = exact [ 3; 2; 5 ];
              origin;
            };
        ]));
  (* gh-ocannl-2632's routes: [v] already holds a constraint, and the reduction is conjoined with
     it, the conjunction replacing what [v] held. *)
  (let v = fresh () in
   let x = Row.get_var () in
   check_refused
     ("v holds Exact [x], then { ..v.., 7 } against Exact [3; 5]" ^ at)
     (solve ~stage
        ~first:[ Row.Rows_constr { r = [ row v ]; constr = Exact [ Var x ]; origin } ]
        [ Row.Rows_constr { r = [ row ~dims:[ dim 7 ] v ]; constr = exact [ 3; 5 ]; origin } ]));
  (let v = fresh () in
   let x = Row.get_var () and a = Row.get_var () in
   check_solved
     ("v holds Exact [x], then { ..v.., a } against Exact [3; 5]" ^ at)
     ~v ~expect_v:[ 3 ]
     ~vars:[ ("x", x, 3); ("a", a, 5) ]
     (solve ~stage
        ~first:[ Row.Rows_constr { r = [ row v ]; constr = Exact [ Var x ]; origin } ]
        [ Row.Rows_constr { r = [ row ~dims:[ Var a ] v ]; constr = exact [ 3; 5 ]; origin } ]));
  let total_3 : Row.row_constraint =
    Total_elems { numerator = Num_elems 3; divided_by = []; keep_axis = false }
  in
  (let v = fresh () in
   check_refused
     ("v holds Total_elems 3, then { ..v.., 7 } against Exact [3; 5]" ^ at)
     (solve ~stage
        ~first:[ Row.Rows_constr { r = [ row v ]; constr = total_3; origin } ]
        [ Row.Rows_constr { r = [ row ~dims:[ dim 7 ] v ]; constr = exact [ 3; 5 ]; origin } ]));
  (* The total is over the flank variable too, and the exact dims size it to 1: the conjunction must
     see [a = 1] first, or the total sizes [a] with a broadcast basis that the flank equation's
     default 1 contradicts (local review of gh-ocannl-2633). *)
  (let v = fresh () in
   let a = Row.get_var () in
   check_solved
     ("{ ..v.., a } holds Total_elems 3, then { ..v.., a } against Exact [3; 1]" ^ at)
     ~v ~expect_v:[ 3 ]
     ~vars:[ ("a", a, 1) ]
     (solve ~stage
        ~first:[ Row.Rows_constr { r = [ row ~dims:[ Var a ] v ]; constr = total_3; origin } ]
        [ Row.Rows_constr { r = [ row ~dims:[ Var a ] v ]; constr = exact [ 3; 1 ]; origin } ]));
  let v = fresh () in
  check_solved
    ("v holds Total_elems 3, then { ..v.., 5 } against Exact [3; 5] (control)" ^ at)
    ~v ~expect_v:[ 3 ] ~vars:[]
    (solve ~stage
       ~first:[ Row.Rows_constr { r = [ row v ]; constr = total_3; origin } ]
       [ Row.Rows_constr { r = [ row ~dims:[ dim 5 ] v ]; constr = exact [ 3; 5 ]; origin } ])

(* The shape program: [wrap] with the batch row open stores the array's dims, reduced by the output
   axis, on the batch row variable at construction; forcing the dims closes it. *)
let wrap_case ~o () =
  let nd =
    Ir.Ndarray.init_array ~debug:"data" Ir.Ops.single ~dims:[| 2; 5 |] ~padding:None ~f:(fun _ ->
        0.)
  in
  (* A refusal can taint the open suffix (gh-ocannl-1301): discard it before the next case. *)
  Shape_test.with_rewind (fun () ->
      let t = TDSL.wrap ~l:"data" ~o nd () in
      Shape.to_dims t.Tensor.shape |> Array.to_list)

let () =
  Verdict.case "wrap" (fun () ->
      let run label ~o =
        match wrap_case ~o () with
        | dims ->
            Stdio.printf "%s: solved, dims %s\n" label (sizes_to_string dims);
            `Solved dims
        | exception Row.Shape_error (msg, _) ->
            Stdio.printf "%s: Shape_error: %s\n" label msg;
            `Refused
        | exception exn ->
            Stdio.printf "%s: other exception: %s\n" label (Stdlib.Printexc.to_string exn);
            `Other
      in
      let label = "wrap ~o:[7] of a 2x5 array, batch open" in
      p
        (label ^ ": refused with a Shape_error")
        (match run label ~o:[ 7 ] with `Refused -> true | `Solved _ | `Other -> false);
      let label = "wrap ~o:[5] of a 2x5 array, batch open (control)" in
      p (label ^ ": solves to 2x5")
        (match run label ~o:[ 5 ] with
        | `Solved dims -> List.equal Int.equal dims [ 2; 5 ]
        | `Refused | `Other -> false));
  List.iter [ Row.Stage1; Stage2; Stage3; Stage5 ] ~f:(fun stage ->
      Verdict.case ("solver at " ^ stage_name stage) (fun () -> solver_cases stage))
