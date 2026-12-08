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
   conjoined with the reduction). A data dim claims only its size, so a flank axis pairs with it as
   a held size, which the solver spends after the ordinary equations: Stage1 is followed by a Stage2
   pass over what it leaves pending, as closure re-solves the active constraints. The review cases
   meet a total that sizes the flank axis to 1 itself, in both orders, through an identity window
   and through a later alias: each solves, and the axis takes the same basis whatever the order.
   These are solver tests, with no backend. *)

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

(* The basis [x] is solved to, through any aliases. *)
let rec basis_of env x =
  match Row.find_dim_entry env x with
  | Some (Solved_dim (Dim { basis; _ })) -> Some basis
  | Some (Solved_dim (Var y)) -> basis_of env y
  | _ -> None

let sizes_to_string sizes = String.concat ~sep:"x" (List.map sizes ~f:Int.to_string)

(* [first] is solved at Stage1 (an earlier constraint stored on [v]), then [second] at [stage];
   after Stage1, a Stage2 pass spends the sizes it held. *)
let solve ~stage ?(first = []) second () =
  let pending, env = Row.solve_inequalities ~stage:Stage1 first Row.empty_env in
  let pending, env = Row.solve_inequalities ~stage (pending @ second) env in
  match stage with
  | Row.Stage1 -> snd @@ Row.solve_inequalities ~stage:Stage2 pending env
  | _ -> env

let check_refused label f =
  let got = outcome f in
  Stdio.printf "%s: %s\n" label (describe got);
  p
    (label ^ ": refused with a Shape_error")
    (match got with Shape_error _ -> true | Solved _ | Other _ -> false)

(* [vars]: each flank variable with the dim it must be solved to. Returns each one's basis. *)
let check_solved label ~v ~expect_v ~vars f =
  let got = outcome f in
  Stdio.printf "%s: %s\n" label (describe got);
  p (label ^ ": solves") (match got with Solved _ -> true | Shape_error _ | Other _ -> false);
  match got with
  | Shape_error _ | Other _ -> List.map vars ~f:(fun _ -> None)
  | Solved env ->
      pf "%s: v admits exactly %s" label (sizes_to_string expect_v)
        (Shape_test.admits_exactly env v expect_v);
      List.map vars ~f:(fun (name, x, n) ->
          pf "%s: %s = %d" label name n (Option.equal Int.equal (Row.get_dim_val env x) (Some n));
          let basis = basis_of env x in
          Stdio.printf "%s: %s has basis %s\n" label name (Option.value basis ~default:"(none)");
          basis)

let same_basis label b1 b2 =
  p
    (label ^ ": the axes take one basis")
    (match (b1, b2) with Some b1, Some b2 -> String.equal b1 b2 | _ -> false)

let total_3 : Row.row_constraint =
  Total_elems { numerator = Num_elems 3; divided_by = []; keep_axis = false }

let fresh () =
  Row.reset_transient ();
  Row.get_row_var ()

let solver_cases stage =
  let at = " at " ^ stage_name stage in
  let check_solved label ~v ~expect_v ~vars f =
    ignore (check_solved label ~v ~expect_v ~vars f : string option list)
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
  (let v = fresh () in
   check_refused
     ("v holds Total_elems 3, then { ..v.., 7 } against Exact [3; 5]" ^ at)
     (solve ~stage
        ~first:[ Row.Rows_constr { r = [ row v ]; constr = total_3; origin } ]
        [ Row.Rows_constr { r = [ row ~dims:[ dim 7 ] v ]; constr = exact [ 3; 5 ]; origin } ]));
  let v = fresh () in
  check_solved
    ("v holds Total_elems 3, then { ..v.., 5 } against Exact [3; 5] (control)" ^ at)
    ~v ~expect_v:[ 3 ] ~vars:[]
    (solve ~stage
       ~first:[ Row.Rows_constr { r = [ row v ]; constr = total_3; origin } ]
       [ Row.Rows_constr { r = [ row ~dims:[ dim 5 ] v ]; constr = exact [ 3; 5 ]; origin } ])

(* A total over the flank axis sizes it to 1 as the exact dims do: the total's quotient deduction
   gives it the broadcast top, the data dim only its size (local review and review checkpoint of
   gh-ocannl-2633). Each order of the two constraints solves, to one basis, and every outcome here
   equals the base solver's, which had no flank equations. The cases run at Stage1 and Stage2, where
   constraints arrive: given to elimination fresh, the base solver itself picks the basis by order
   at Stage3 and refuses the batches at Stage5, with or without the flank pairs. *)
let review_cases stage =
  let at = " at " ^ stage_name stage in
  let one_var label ?first second =
    let v = fresh () in
    let a = Row.get_var () in
    let rows = row ~dims:[ Var a ] v in
    match
      check_solved (label ^ at) ~v ~expect_v:[ 3 ]
        ~vars:[ ("a", a, 1) ]
        (solve ~stage ?first:(Option.map first ~f:(fun f -> f rows)) (second rows))
    with
    | [ basis ] -> basis
    | _ -> None
  in
  let exact_c r = Row.Rows_constr { r = [ r ]; constr = exact [ 3; 1 ]; origin } in
  let total_c r = Row.Rows_constr { r = [ r ]; constr = total_3; origin } in
  let stored_total =
    one_var "{ ..v.., a } holds Total_elems 3, then gets Exact [3; 1]"
      ~first:(fun r -> [ total_c r ])
      (fun r -> [ exact_c r ])
  in
  let stored_exact =
    one_var "{ ..v.., a } holds Exact [3; 1], then gets Total_elems 3"
      ~first:(fun r -> [ exact_c r ])
      (fun r -> [ total_c r ])
  in
  same_basis ("stored total and stored exact" ^ at) stored_total stored_exact;
  let batch_exact_first =
    one_var "{ ..v.., a } gets [Exact [3; 1]; Total_elems 3]" (fun r -> [ exact_c r; total_c r ])
  in
  let batch_total_first =
    one_var "{ ..v.., a } gets [Total_elems 3; Exact [3; 1]]" (fun r -> [ total_c r; exact_c r ])
  in
  same_basis ("both batch orders" ^ at) batch_exact_first batch_total_first;
  same_basis ("batch and stored" ^ at) batch_exact_first stored_total;
  (* The identity window [1*a], as [Shape.affine_dim_of_spec] builds it: the total reduces to 3 / a
     through it, and the exact dim pairs with the window. *)
  (let v = fresh () in
   let a = Row.get_var () in
   let r = row ~dims:[ Affine { stride = 1; over = Var a; conv = None; stride_offset = 0 } ] v in
   ignore
     (check_solved
        ("{ ..v.., 1*a } gets [Total_elems 3; Exact [3; 1]]" ^ at)
        ~v ~expect_v:[ 3 ]
        ~vars:[ ("a", a, 1) ]
        (solve ~stage [ total_c r; exact_c r ])
       : string option list));
  (* The flank variable also sits in the exact dims' middle (Codex review): [v] holds [Total_elems
     1], then [{ ..v.., a }] gets [Exact [a; 1]], reduced to [Exact [a]] on [v]. *)
  (let v = fresh () in
   let a = Row.get_var () in
   ignore
     (check_solved
        ("v holds Total_elems 1, then { ..v.., a } gets Exact [a; 1]" ^ at)
        ~v ~expect_v:[ 1 ]
        ~vars:[ ("a", a, 1) ]
        (solve ~stage
           ~first:
             [
               Row.Rows_constr
                 {
                   r = [ row v ];
                   constr =
                     Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = false };
                   origin;
                 };
             ]
           [
             Row.Rows_constr
               { r = [ row ~dims:[ Var a ] v ]; constr = Exact [ Var a; dim 1 ]; origin };
           ])
       : string option list));
  (* A later alias: the total sizes [a], the exact dims [b], then an einsum slot equates them. *)
  let v = fresh () in
  let a = Row.get_var () and b = Row.get_var () in
  match
    check_solved
      ("{ ..v.., a } holds Total_elems 3, then { ..v.., b } gets Exact [3; 1], then a = b" ^ at)
      ~v ~expect_v:[ 3 ]
      ~vars:[ ("a", a, 1); ("b", b, 1) ]
      (solve ~stage
         ~first:[ total_c (row ~dims:[ Var a ] v) ]
         [ exact_c (row ~dims:[ Var b ] v); Row.Dim_eq { d1 = Var a; d2 = Var b; origin } ])
  with
  | [ ba; bb ] -> same_basis ("the alias" ^ at) ba bb
  | _ -> ()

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
      Verdict.case ("solver at " ^ stage_name stage) (fun () -> solver_cases stage));
  List.iter [ Row.Stage1; Stage2 ] ~f:(fun stage ->
      Verdict.case ("review cases at " ^ stage_name stage) (fun () -> review_cases stage))
