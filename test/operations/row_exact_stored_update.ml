open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2632: [apply_row_constraint] on an open row [{ dims; ..v.. }] first stores the
   constraint, reduced by the row's flanks, on [v]. When [v] already holds a constraint, the reduced
   one is conjoined with it, and a conjunction that differs from what [v] held is written back: the
   store phase reports both [stored] and [updated]. The arms after the store phase then see that
   conjunction, a constraint on [v], against the row [r]. The open-row [Exact] arm read it as a
   constraint on [r] and asserted [not stored] whenever the conjunction was no longer than [r]'s
   flanks: [v] holds [Exact [x]], and [r = { dims = [a]; ..v.. }] receives [Exact [3; 5]], whose
   reduction [Exact [3]] replaces [Exact [x]]. A [Rows_constr] reaches that arm at Stage1 and Stage2
   ([apply_rows_constraint]); from Stage3 on, elimination stores no conjunction there. Two more
   routes reach the same state: a row equation, whose [unify_row] hands the solved variable's
   constraint straight to [apply_row_constraint] at every stage, and a single [Exact] meeting a
   stored [Total_elems] (as [Shape.set_dim] on a captured row stores), at Stage1 and Stage2.
   Controls at every stage: the same constraint after [x] is solved to 3 (the issue suspected the
   store phase's comparison with the unsubstituted stored constraint, but a dimension solution
   re-substitutes [v]'s entry, so the conjunction equals it), on a fresh [v] (the plain store), and
   a stored constraint longer than the flanks, which the arm's length guard always kept out. [a]'s
   own equation with 5 is not claimed here: that is gh-ocannl-2633. These are solver tests, with no
   backend. *)

type outcome = Solved of Row.environment | Other of string

let outcome f =
  match f () with env -> Solved env | exception exn -> Other (Stdlib.Printexc.to_string exn)

let describe = function Solved _ -> "solved" | Other exn -> "raised " ^ exn
let origin : Row.constraint_origin list = []
let dim d = Row.get_default_dim ~d ()
let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)

let open_row ?(dims = []) v : Row.t =
  { beg_dims = []; dims; bcast = Row_var v; prov = Row.empty_provenance }

let exact dims = Row.Exact dims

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

let check ~label ~stage ~stored ~solve_first ~flank ~incoming ~expect_v ~expect_vars =
  Row.reset_transient ();
  let label = label ^ " at " ^ stage_name stage in
  let v = Row.get_row_var () in
  let a = Row.get_var () in
  let vars = List.map stored ~f:(fun _ -> Row.get_var ()) in
  let run () =
    let env = Row.empty_env in
    (* The first constraint, stored on [v] alone (no flanks, so it is stored unreduced). *)
    let env =
      if List.is_empty vars then env
      else
        snd
        @@ Row.solve_inequalities ~stage:Stage1
             [
               Row.Rows_constr
                 {
                   r = [ open_row v ];
                   constr = exact (List.map vars ~f:(fun x -> Row.Var x));
                   origin;
                 };
             ]
             env
    in
    let env =
      if not solve_first then env
      else
        snd
        @@ Row.solve_inequalities ~stage:Stage1
             (List.map2_exn vars expect_vars ~f:(fun x n ->
                  Row.Dim_eq { d1 = Var x; d2 = dim n; origin }))
             env
    in
    let flank_dims = if flank then [ Row.Var a ] else [] in
    snd
    @@ Row.solve_inequalities ~stage
         [
           Row.Rows_constr
             {
               r = [ open_row ~dims:flank_dims v ];
               constr = exact (List.map incoming ~f:dim);
               origin;
             };
         ]
         env
  in
  let got = outcome run in
  Stdio.printf "%s: %s\n" label (describe got);
  p (label ^ ": solves") (match got with Solved _ -> true | Other _ -> false);
  match got with
  | Other _ -> ()
  | Solved env ->
      pf "%s: v admits exactly %s" label
        (String.concat ~sep:"x" (List.map expect_v ~f:Int.to_string))
        (admits_exactly env v expect_v);
      List.iter2_exn vars expect_vars ~f:(fun x n ->
          pf "%s: the stored variable is %d" label n
            (Option.equal Int.equal (Row.get_dim_val env x) (Some n)))

(* Two more routes to the same state, each with one solver call at Stage1 and one at [stage]:
   [first] stores on bare row variables, [second] brings [v] its conjunction. *)
let check_steps ~label ~stage ~first ~second ~v ~expect_v ~expect_vars =
  let label = label ^ " at " ^ stage_name stage in
  let run () =
    let _, env = Row.solve_inequalities ~stage:Stage1 first Row.empty_env in
    snd @@ Row.solve_inequalities ~stage second env
  in
  let got = outcome run in
  Stdio.printf "%s: %s\n" label (describe got);
  p (label ^ ": solves") (match got with Solved _ -> true | Other _ -> false);
  match got with
  | Other _ -> ()
  | Solved env ->
      pf "%s: v admits exactly %s" label
        (String.concat ~sep:"x" (List.map expect_v ~f:Int.to_string))
        (admits_exactly env v expect_v);
      List.iter expect_vars ~f:(fun (x, n) ->
          pf "%s: the stored variable is %d" label n
            (Option.equal Int.equal (Row.get_dim_val env x) (Some n)))

(* A row equation: [w] holds [Exact [3; 5]], [v] holds [Exact [x]], then [w = { dims = [5]; ..v..
   }]. [unify_row] hands [w]'s constraint to [apply_row_constraint] over the row [w] is solved to,
   whose store phase conjoins the reduced [Exact [3]] with [Exact [x]] -- at every stage, since this
   route bypasses elimination. *)
let check_row_eq ~stage =
  Row.reset_transient ();
  let v = Row.get_row_var () and w = Row.get_row_var () and x = Row.get_var () in
  check_steps ~label:"w holds Exact [3; 5], v holds Exact [x], then w = { dims = [5]; ..v.. }"
    ~stage
    ~first:
      [
        Row.Rows_constr { r = [ open_row w ]; constr = exact [ dim 3; dim 5 ]; origin };
        Row.Rows_constr { r = [ open_row v ]; constr = exact [ Var x ]; origin };
      ]
    ~second:[ Row.Row_eq { r1 = open_row w; r2 = open_row ~dims:[ dim 5 ] v; origin } ]
    ~v ~expect_v:[ 3 ]
    ~expect_vars:[ (x, 3) ]

(* One [Exact] suffices: [Shape.set_dim] on a captured row stores [Total_elems 3] on [v], then a
   data terminal's [Exact [3; 5]] arrives over [{ dims = [5]; ..v.. }]. The conjunction of the
   reduced [Exact [3]] with the total is [Exact [3]], replacing the total. *)
let check_total ~stage =
  Row.reset_transient ();
  let v = Row.get_row_var () in
  check_steps ~label:"v holds Total_elems 3, then { dims = [5]; ..v.. } gets Exact [3; 5]" ~stage
    ~first:
      [
        Row.Rows_constr
          {
            r = [ open_row v ];
            constr = Total_elems { numerator = Num_elems 3; divided_by = []; keep_axis = false };
            origin;
          };
      ]
    ~second:
      [
        Row.Rows_constr
          { r = [ open_row ~dims:[ dim 5 ] v ]; constr = exact [ dim 3; dim 5 ]; origin };
      ]
    ~v ~expect_v:[ 3 ] ~expect_vars:[]

let () =
  List.iter [ Row.Stage1; Stage2; Stage3; Stage5 ] ~f:(fun stage ->
      Verdict.case
        ("stored update at " ^ stage_name stage)
        (fun () ->
          (* The issue's case: the conjunction [Exact [3]] replaces the stored [Exact [x]]. *)
          check ~label:"{ dims = [a]; ..v.. }, v holds Exact [x], then Exact [3; 5]" ~stage
            ~stored:[ () ] ~solve_first:false ~flank:true ~incoming:[ 3; 5 ] ~expect_v:[ 3 ]
            ~expect_vars:[ 3 ];
          (* Control: [x] solved first, so the conjunction equals what [v] holds. *)
          check
            ~label:
              "{ dims = [a]; ..v.. }, v holds Exact [x] with x = 3, then Exact [3; 5] (control)"
            ~stage ~stored:[ () ] ~solve_first:true ~flank:true ~incoming:[ 3; 5 ] ~expect_v:[ 3 ]
            ~expect_vars:[ 3 ];
          (* Control: a fresh [v] takes the plain store and returns at once. *)
          check ~label:"{ dims = [a]; ..v.. }, v fresh, then Exact [3; 5] (control)" ~stage
            ~stored:[] ~solve_first:false ~flank:true ~incoming:[ 3; 5 ] ~expect_v:[ 3 ]
            ~expect_vars:[];
          (* Control: a conjunction longer than the flanks never met the arm's length guard. *)
          check
            ~label:"{ dims = [a]; ..v.. }, v holds Exact [x; y], then Exact [3; 5; 7] (control)"
            ~stage ~stored:[ (); () ] ~solve_first:false ~flank:true ~incoming:[ 3; 5; 7 ]
            ~expect_v:[ 3; 5 ] ~expect_vars:[ 3; 5 ];
          check_row_eq ~stage;
          check_total ~stage))
