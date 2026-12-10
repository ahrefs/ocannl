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
   conjoined with the reduction). The pairing is strict, as the closed-row arm pairs: a data
   extent's [default] tag is an atom, so a flank [3_rgb] is refused whichever comes first, and an
   [Exact [x]] pairs the same whether or not [x] is solved first. A 0 among the exact dims handed on
   by a row equation is inherited, one stated over the row waits and is refused from Stage5. The
   known gap (ahrefs/ocannl#2677) pins today's order-dependent verdicts where a total sizes the
   flank axis to 1 itself. These are solver tests, with no backend. *)

type 'a outcome = Solved of 'a | Shape_error of string * Row.error_trace list | Other of string

let outcome f =
  match f () with
  | result -> Solved result
  | exception Row.Shape_error (msg, trace) -> Shape_error (msg, trace)
  | exception exn -> Other (Stdlib.Printexc.to_string exn)

let describe = function
  | Solved _ -> "solved"
  | Shape_error (msg, _) -> "Shape_error: " ^ msg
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

(* [first] is solved at Stage1 (an earlier constraint stored on [v]), then [second] at [stage]. *)
let solve ~stage ?(first = []) second () =
  let pending, env = Row.solve_inequalities ~stage:Stage1 first Row.empty_env in
  snd @@ Row.solve_inequalities ~stage (pending @ second) env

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
        [ Row.Rows_constr { r = One_row (row ~dims:[ dim 7 ] v); constr = exact [ 2; 5 ]; origin } ]));
  (let v = fresh () in
   check_solved
     ("{ ..v.., 5 } against Exact [2; 5] (control)" ^ at)
     ~v ~expect_v:[ 2 ] ~vars:[]
     (solve ~stage
        [ Row.Rows_constr { r = One_row (row ~dims:[ dim 5 ] v); constr = exact [ 2; 5 ]; origin } ]));
  (* The leading flank, as block and stack rows carry it. *)
  (let v = fresh () in
   check_refused
     ("{ 7, ..v.. } against Exact [5; 2]" ^ at)
     (solve ~stage
        [
          Row.Rows_constr
            { r = One_row (row ~beg_dims:[ dim 7 ] v); constr = exact [ 5; 2 ]; origin };
        ]));
  (let v = fresh () in
   check_solved
     ("{ 5, ..v.. } against Exact [5; 2] (control)" ^ at)
     ~v ~expect_v:[ 2 ] ~vars:[]
     (solve ~stage
        [
          Row.Rows_constr
            { r = One_row (row ~beg_dims:[ dim 5 ] v); constr = exact [ 5; 2 ]; origin };
        ]));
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
              r = One_row (row ~beg_dims:[ Var a ] ~dims:[ Var c ] v);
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
        ~first:[ Row.Rows_constr { r = One_row (row v); constr = Exact [ Var x ]; origin } ]
        [ Row.Rows_constr { r = One_row (row ~dims:[ dim 7 ] v); constr = exact [ 3; 5 ]; origin } ]));
  (let v = fresh () in
   let x = Row.get_var () and a = Row.get_var () in
   check_solved
     ("v holds Exact [x], then { ..v.., a } against Exact [3; 5]" ^ at)
     ~v ~expect_v:[ 3 ]
     ~vars:[ ("x", x, 3); ("a", a, 5) ]
     (solve ~stage
        ~first:[ Row.Rows_constr { r = One_row (row v); constr = Exact [ Var x ]; origin } ]
        [ Row.Rows_constr { r = One_row (row ~dims:[ Var a ] v); constr = exact [ 3; 5 ]; origin } ]));
  (let v = fresh () in
   check_refused
     ("v holds Total_elems 3, then { ..v.., 7 } against Exact [3; 5]" ^ at)
     (solve ~stage
        ~first:[ Row.Rows_constr { r = One_row (row v); constr = total_3; origin } ]
        [ Row.Rows_constr { r = One_row (row ~dims:[ dim 7 ] v); constr = exact [ 3; 5 ]; origin } ]));
  let v = fresh () in
  check_solved
    ("v holds Total_elems 3, then { ..v.., 5 } against Exact [3; 5] (control)" ^ at)
    ~v ~expect_v:[ 3 ] ~vars:[]
    (solve ~stage
       ~first:[ Row.Rows_constr { r = One_row (row v); constr = total_3; origin } ]
       [ Row.Rows_constr { r = One_row (row ~dims:[ dim 5 ] v); constr = exact [ 3; 5 ]; origin } ])

let rgb d = Row.get_dim ~d ~basis:"rgb" ()

let closed dims : Row.t =
  { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance }

(* A data extent is a solved dimension, and its [default] tag is an atom: against a flank [3_rgb] it
   is refused whichever comes first, the [Exact] over the open row or the row's closure, as the
   closed-row arm refuses it. An [Exact [x]] pairs [x] with the flank whether or not [x] is solved
   first. The controls carry a [default] flank and solve (review checkpoint of gh-ocannl-2633). *)
let basis_cases stage =
  let at = " at " ^ stage_name stage in
  let check_solved label ~v ~expect_v ~vars f =
    ignore (check_solved label ~v ~expect_v ~vars f : string option list)
  in
  let data r = Row.Rows_constr { r = One_row r; constr = exact [ 2; 3 ]; origin } in
  let close v = Row.Row_eq { r1 = row v; r2 = closed [ dim 2 ]; origin } in
  List.iter
    [ ("3_rgb", rgb 3, false); ("3 (control)", dim 3, true) ]
    ~f:(fun (name, flank, agrees) ->
      (let v = fresh () in
       let label = "{ ..v.., " ^ name ^ " } gets Exact [2; 3], then v = [2]" ^ at in
       if agrees then
         check_solved label ~v ~expect_v:[ 2 ] ~vars:[]
           (solve ~stage ~first:[ data (row ~dims:[ flank ] v) ] [ close v ])
       else check_refused label (solve ~stage ~first:[ data (row ~dims:[ flank ] v) ] [ close v ]));
      (let v = fresh () in
       let label = "v = [2], then { ..v.., " ^ name ^ " } gets Exact [2; 3]" ^ at in
       if agrees then
         check_solved label ~v ~expect_v:[ 2 ] ~vars:[]
           (solve ~stage ~first:[ close v ] [ data (row ~dims:[ flank ] v) ])
       else check_refused label (solve ~stage ~first:[ close v ] [ data (row ~dims:[ flank ] v) ]));
      (let label = "closed [2; " ^ name ^ "] gets Exact [2; 3]" ^ at in
       if agrees then
         p (label ^ ": solves")
           (match outcome (solve ~stage [ data (closed [ dim 2; flank ]) ]) with
           | Solved _ -> true
           | Shape_error _ | Other _ -> false)
       else check_refused label (solve ~stage [ data (closed [ dim 2; flank ]) ]));
      let exact_x x r = Row.Rows_constr { r = One_row r; constr = Exact [ Var x ]; origin } in
      let x_is_3 x = Row.Dim_eq { d1 = Var x; d2 = dim 3; origin } in
      (let v = fresh () in
       let x = Row.get_var () in
       let label = "x = 3, then { ..v.., " ^ name ^ " } gets Exact [x]" ^ at in
       if agrees then
         check_solved label ~v ~expect_v:[]
           ~vars:[ ("x", x, 3) ]
           (solve ~stage ~first:[ x_is_3 x ] [ exact_x x (row ~dims:[ flank ] v) ])
       else
         check_refused label
           (solve ~stage ~first:[ x_is_3 x ] [ exact_x x (row ~dims:[ flank ] v) ]));
      let v = fresh () in
      let x = Row.get_var () in
      let label = "{ ..v.., " ^ name ^ " } gets Exact [x], then x = 3" ^ at in
      if agrees then
        check_solved label ~v ~expect_v:[]
          ~vars:[ ("x", x, 3) ]
          (solve ~stage ~first:[ exact_x x (row ~dims:[ flank ] v) ] [ x_is_3 x ])
      else
        check_refused label (solve ~stage ~first:[ exact_x x (row ~dims:[ flank ] v) ] [ x_is_3 x ]))

(* Refusal of a stated 0 on [a]: match the structured [Dim_mismatch [ Var v; Dim { d = 0; _ } ]]
   payload rather than printing the message, which carries a file-wide [$id] counter. *)
let check_refused_zero label a f =
  let got = outcome f in
  let ok =
    match got with
    | Shape_error (_, trace) ->
        List.exists trace ~f:(function
          | Row.Dim_mismatch [ Row.Var v; Row.Dim { d = 0; _ } ] -> Row.equal_dim_var v a
          | _ -> false)
    | Solved _ | Other _ -> false
  in
  if not ok then
    Stdio.eprintf "%s: unexpected outcome: %s (not part of the golden)\n" label (describe got);
  p (label ^ ": refused with a Shape_error sizing a to 0") ok

(* A 0 among the exact dims: handed to a flank through a row equation it is inherited, as the
   equivalent row equation binds it; stated over the row directly, for a variable that may not be
   empty, it waits and is refused from Stage5 (docs/agent-notes/shape-inference.md, "Statement"). *)
let zero_cases stage =
  let at = " at " ^ stage_name stage in
  let check_solved label ~v ~expect_v ~vars f =
    ignore (check_solved label ~v ~expect_v ~vars f : string option list)
  in
  (let v = fresh () in
   let w = Row.get_row_var () and a = Row.get_var () in
   check_solved
     ("w holds Exact [3; 0], then w = { ..v.., a }" ^ at)
     ~v ~expect_v:[ 3 ]
     ~vars:[ ("a", a, 0) ]
     (solve ~stage
        ~first:[ Row.Rows_constr { r = One_row (row w); constr = exact [ 3; 0 ]; origin } ]
        [ Row.Row_eq { r1 = row w; r2 = row ~dims:[ Var a ] v; origin } ]));
  (let v = fresh () in
   let a = Row.get_var () in
   check_solved
     ("[3; 0] = { ..v.., a } (control)" ^ at)
     ~v ~expect_v:[ 3 ]
     ~vars:[ ("a", a, 0) ]
     (solve ~stage
        [ Row.Row_eq { r1 = closed [ dim 3; dim 0 ]; r2 = row ~dims:[ Var a ] v; origin } ]));
  let v = fresh () in
  let a = Row.get_var () in
  let label = "{ ..v.., a } gets Exact [3; 0]" ^ at in
  let constr =
    [ Row.Rows_constr { r = One_row (row ~dims:[ Var a ] v); constr = exact [ 3; 0 ]; origin } ]
  in
  match stage with
  | Row.Stage5 -> check_refused_zero label a (solve ~stage constr)
  | stage -> (
      let got = outcome (fun () -> Row.solve_inequalities ~stage constr Row.empty_env) in
      Stdio.printf "%s: %s\n" label (describe got);
      p (label ^ ": waits") (match got with Solved _ -> true | Shape_error _ | Other _ -> false);
      match got with
      | Shape_error _ | Other _ -> ()
      | Solved (pending, env) -> (
          pf "%s: v admits exactly 3" label (Shape_test.admits_exactly env v [ 3 ]);
          p (label ^ ": a is unsized") (Option.is_none (Row.get_dim_from_env env a));
          (* Carry the pending constraints and environment through the remaining pre-Stage5 closure
             stages into Stage5 (as [Shape.finish_inference] and [Shape.derive_projections] do), so
             the refusal proves [zero_waits] kept the held equation rather than dropping it. *)
          let pre_stage5 =
            List.filter [ Row.Stage2; Stage3; Stage4 ] ~f:(fun s -> Row.compare_stage s stage > 0)
          in
          let carried_label =
            match List.last pre_stage5 with
            | Some last -> label ^ ", through " ^ stage_name last
            | None -> label
          in
          let carried =
            outcome (fun () ->
                List.fold pre_stage5 ~init:(pending, env) ~f:(fun (pending, env) s ->
                    Row.solve_inequalities ~stage:s pending env))
          in
          Stdio.printf "%s: %s\n" carried_label (describe carried);
          p
            (carried_label ^ ": still waits, a is unsized")
            (match carried with
            | Solved (_pending, env) -> Option.is_none (Row.get_dim_from_env env a)
            | Shape_error _ | Other _ -> false);
          match carried with
          | Shape_error _ | Other _ -> ()
          | Solved (pending, env) ->
              check_refused_zero (label ^ ", through Stage5") a (fun () ->
                  snd @@ Row.solve_inequalities ~stage:Stage5 pending env)))

(* Known gap, ahrefs/ocannl#2677: a total that sizes the flank axis to 1 itself, through
   [row_conjunction]'s quotient deduction, commits the broadcast top [1_(bcast_if_1)], a size fact
   given a basis. The data's strict [1_default] is then refused when the deduction runs first, and
   accepted when the data's equation does (a stored [Exact], then the total): the verdict depends on
   the order. Each scenario carries today's verdict (refused: [true]); #2677's size-only deduction
   is to flip each refusal to a solve. *)
let known_gap_cases stage =
  let at = " at " ^ stage_name stage in
  let exact_c r = Row.Rows_constr { r = One_row r; constr = exact [ 3; 1 ]; origin } in
  let total_c r = Row.Rows_constr { r = One_row r; constr = total_3; origin } in
  let total_1 r =
    Row.Rows_constr
      {
        r = One_row r;
        constr = Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = false };
        origin;
      }
  in
  let scenarios =
    [
      ( "{ ..v.., a } holds Total_elems 3, then gets Exact [3; 1]",
        true,
        fun v a ->
          solve ~stage
            ~first:[ total_c (row ~dims:[ Var a ] v) ]
            [ exact_c (row ~dims:[ Var a ] v) ] );
      ( "{ ..v.., a } holds Exact [3; 1], then gets Total_elems 3",
        false,
        fun v a ->
          solve ~stage
            ~first:[ exact_c (row ~dims:[ Var a ] v) ]
            [ total_c (row ~dims:[ Var a ] v) ] );
      ( "{ ..v.., a } gets [Exact [3; 1]; Total_elems 3]",
        true,
        fun v a -> solve ~stage [ exact_c (row ~dims:[ Var a ] v); total_c (row ~dims:[ Var a ] v) ]
      );
      ( "{ ..v.., a } gets [Total_elems 3; Exact [3; 1]]",
        true,
        fun v a -> solve ~stage [ total_c (row ~dims:[ Var a ] v); exact_c (row ~dims:[ Var a ] v) ]
      );
      ( "{ ..v.., 1*a } gets [Total_elems 3; Exact [3; 1]]",
        true,
        fun v a ->
          let r =
            row ~dims:[ Affine { stride = 1; over = Var a; conv = None; stride_offset = 0 } ] v
          in
          solve ~stage [ total_c r; exact_c r ] );
      ( "v holds Total_elems 1, then { ..v.., a } gets Exact [a; 1]",
        true,
        fun v a ->
          solve ~stage
            ~first:[ total_1 (row v) ]
            [
              Row.Rows_constr
                { r = One_row (row ~dims:[ Var a ] v); constr = Exact [ Var a; dim 1 ]; origin };
            ] );
      ( "{ ..v.., a } holds Total_elems 3, then { ..v.., b } gets Exact [3; 1], then a = b",
        true,
        fun v a ->
          let b = Row.get_var () in
          solve ~stage
            ~first:[ total_c (row ~dims:[ Var a ] v) ]
            [ exact_c (row ~dims:[ Var b ] v); Row.Dim_eq { d1 = Var a; d2 = Var b; origin } ] );
    ]
  in
  List.iter scenarios ~f:(fun (name, expect_refused, run) ->
      let v = fresh () in
      let a = Row.get_var () in
      let label = name ^ at in
      let got = outcome (run v a) in
      Stdio.printf "%s: %s\n" label (describe got);
      let refused = match got with Shape_error _ -> true | Solved _ | Other _ -> false in
      pf "%s: %s (known gap, ahrefs/ocannl#2677)" label
        (if expect_refused then "refused" else "solves")
        (Bool.equal refused expect_refused
        && match got with Other _ -> false | Solved _ | Shape_error _ -> true))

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
      Verdict.case ("solver at " ^ stage_name stage) (fun () -> solver_cases stage);
      Verdict.case ("data bases at " ^ stage_name stage) (fun () -> basis_cases stage);
      Verdict.case ("zero extents at " ^ stage_name stage) (fun () -> zero_cases stage));
  List.iter [ Row.Stage1; Stage2 ] ~f:(fun stage ->
      Verdict.case
        ("known gap ahrefs/ocannl#2677 at " ^ stage_name stage)
        (fun () -> known_gap_cases stage))
