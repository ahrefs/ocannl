open! Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* B9 follow-up to gh-ocannl-2815 / lukstafi/ocannl-staging#2784: in [Row.unify_row], flank
   unification can solve a dimension variable that also occurs in [value]'s absorbed axes.
   Re-substituting [value] before calling [apply_row_constraint] prevents [apply_row_constraint]
   from seeing stale [Var]s in [value]'s flanks.

   Six cases pin the concrete failure modes: 1-2. Closed row with [Total_elems (Num_elems 3)] and a
   named basis [3_rgb] in trailing or leading flank: stale [[Var d]] emits [Dim_eq (Var d,
   3_default)] and falsely refuses [rgb] vs [default]. 3. Closed row with [Total_elems (Num_elems
   3)] where flank unification solves [d := Concat [a; b]]: stale [[Var d]] commits [3_default]
   instead of deferring with [Given_up], falsely refusing later [a = 1_rgb; b = 2_rgb]. 4. Closed
   row with [Total_elems (Strided_var)] at [Stage2] and [2_rgb]: flank unification solves [d :=
   2_rgb] and [visit_rows_for_dim_solution] normalizes the stored [Strided_var] to [Num_elems 2]
   (and [apply_row_constraint] normalizes at entry); the stale [[Var d]] then reaches the ordinary
   closed-total arm, which emits the conflicting [2_default] equation. 5. Open row [<v2>.[d; d]]
   with [Total_elems (Num_elems 6)] and concrete [3]: a single [Row.unify_row] call must immediately
   store [Num_elems 2] with empty [divided_by] on [v2], not defer [d] into [divided_by]. 6. Open row
   [<v2>.[d; d]] with [Total_elems (Num_elems 6)] where flank unification solves [d := Concat [a;
   b]]: [reduce_row_constraint] must raise [Given_up] ([In_extras]) and store nothing on [v2]
   (gh-ocannl-2127), rather than storing a stale [divided_by = [d]] on [v2]. 7. Single-call
   [Row.unify_row] emission count: closed-row discharge and unconstrained [Bounds_row] entries
   (closed or open) emit zero [Rows_constr]s; deferred closed-row constraints and open-row
   [Given_up] ([In_extras]) emit exactly one (no duplicate). 8. Late-stage ([Stage7]) open-row
   [Exact] transfers preserve elimination. 9. Incremental open-row transfer regressions: unit-coeff
   [Strided_var] product-tie contradiction, delayed [Concat] factor retry (gh-ocannl-2127),
   [keep_axis] rank preference, and retry-before-inequality order against a [beg_dims]-only GLB. 10.
   Retry-independent direct/incremental regressions (gh-ocannl-2930): equal-ratio [Strided_var]
   conjunction (unit, non-unit, named-basis, single-call [unify_row] before retry), incremental
   composite divisor flank handoff ([Concat], unpadded [Affine], repeated divisor, closing-stage
   survival and [Shape.refuse_unsolved]), and [eliminate_row_constraint] against closed vs. open
   [beg_dims]-only GLBs (both zero-divisor and one-divisor arms). *)

let origin : Row.constraint_origin list = []
let dim_default d = Row.get_default_dim ~d ()
let dim_rgb d = Row.get_dim ~d ~basis:"rgb" ()

let open_row ?(beg_dims = []) ?(dims = []) v : Row.t =
  { beg_dims; dims; bcast = Row_var v; prov = Row.empty_provenance }

let closed_row ?(beg_dims = []) ?(dims = []) () : Row.t =
  { beg_dims; dims; bcast = Broadcastable; prov = Row.empty_provenance }

let total_elems n : Row.row_constraint =
  Total_elems { numerator = Num_elems n; divided_by = []; keep_axis = false }

let dim_str env v =
  match Row.get_dim_from_env env v with
  | Some (Row.Dim { d; basis; _ }) -> Printf.sprintf "%d(%s)" d basis
  | Some _ -> "non-dim"
  | None -> "unsolved"

let row_dims_str env v =
  match Row.get_row_from_env env v with
  | Some { beg_dims; dims; bcast = Broadcastable; _ } ->
      let pp = function
        | Row.Dim { d; basis; _ } -> Printf.sprintf "%d(%s)" d basis
        | _ -> "non-dim"
      in
      "[" ^ String.concat ~sep:"; " (List.map (beg_dims @ dims) ~f:pp) ^ "]"
  | Some _ -> "open-row"
  | None -> "unsolved"

let check_solved ~stage label cs ~v ~d ~expect_dim ~expect_row =
  match Row.solve_inequalities ~stage cs Row.empty_env with
  | exception Row.Shape_error (msg, _) ->
      Stdio.printf "%s: Shape_error: %s\n" label msg;
      p (label ^ ": solves without Shape_error") false
  | [], env ->
      let got_d = dim_str env d and got_v = row_dims_str env v in
      Stdio.printf "%s: solved (d=%s, v=%s)\n" label got_d got_v;
      p (label ^ ": solves without Shape_error") true;
      p (label ^ ": no leftover constraints") true;
      pf "%s: d = %s" label expect_dim (String.equal got_d expect_dim);
      pf "%s: v = %s" label expect_row (String.equal got_v expect_row)
  | leftover, env ->
      let got_d = dim_str env d and got_v = row_dims_str env v in
      Stdio.printf "%s: %d leftover (d=%s, v=%s)\n" label (List.length leftover) got_d got_v;
      p (label ^ ": solves without Shape_error") true;
      p (label ^ ": no leftover constraints") false

let () =
  (* 1. Closed row, trailing flank, named basis 3_rgb, Total_elems 3. *)
  (let v = Row.get_row_var () and d = Row.get_var () in
   check_solved ~stage:Stage1 "closed trailing flank 3_rgb with Total_elems 3"
     [
       Row.Rows_constr { r = One_row (open_row v); constr = total_elems 3; origin };
       Row.Row_eq
         {
           r1 = open_row ~dims:[ dim_rgb 3 ] v;
           r2 = closed_row ~dims:[ Row.Var d; Row.Var d ] ();
           origin;
         };
     ]
     ~v ~d ~expect_dim:"3(rgb)" ~expect_row:"[3(rgb)]");

  (* Control for 1: d = 3_rgb given before Row_eq. *)
  (let v = Row.get_row_var () and d = Row.get_var () in
   check_solved ~stage:Stage1 "closed trailing flank 3_rgb control (d solved first)"
     [
       Row.Rows_constr { r = One_row (open_row v); constr = total_elems 3; origin };
       Row.Dim_eq { d1 = Row.Var d; d2 = dim_rgb 3; origin };
       Row.Row_eq
         {
           r1 = open_row ~dims:[ dim_rgb 3 ] v;
           r2 = closed_row ~dims:[ Row.Var d; Row.Var d ] ();
           origin;
         };
     ]
     ~v ~d ~expect_dim:"3(rgb)" ~expect_row:"[3(rgb)]");

  (* 2. Closed row, leading flank (beg_dims), named basis 3_rgb, Total_elems 3. *)
  (let v = Row.get_row_var () and d = Row.get_var () in
   check_solved ~stage:Stage1 "closed leading flank 3_rgb with Total_elems 3"
     [
       Row.Rows_constr { r = One_row (open_row v); constr = total_elems 3; origin };
       Row.Row_eq
         {
           r1 = open_row ~beg_dims:[ dim_rgb 3 ] v;
           r2 = closed_row ~beg_dims:[ Row.Var d; Row.Var d ] ();
           origin;
         };
     ]
     ~v ~d ~expect_dim:"3(rgb)" ~expect_row:"[3(rgb)]");

  (* 3. Closed row, flank unification binds d := Concat [a; b], later solved to 1_rgb + 2_rgb. *)
  (let v = Row.get_row_var ()
   and d = Row.get_var ()
   and a = Row.get_var ()
   and b = Row.get_var () in
   check_solved ~stage:Stage1 "closed flank Concat [a; b] with Total_elems 3 and rgb parts"
     [
       Row.Rows_constr { r = One_row (open_row v); constr = total_elems 3; origin };
       Row.Row_eq
         {
           r1 = open_row ~dims:[ Row.Concat [ Row.Var a; Row.Var b ] ] v;
           r2 = closed_row ~dims:[ Row.Var d; Row.Var d ] ();
           origin;
         };
       Row.Dim_eq { d1 = Row.Var a; d2 = dim_rgb 1; origin };
       Row.Dim_eq { d1 = Row.Var b; d2 = dim_rgb 2; origin };
     ]
     ~v ~d ~expect_dim:"3(rgb)" ~expect_row:"[3(rgb)]");

  (* 4. Closed row, Stage2 Strided_var (1 * d / 1) with named basis 2_rgb. *)
  (let v = Row.get_row_var () and d = Row.get_var () in
   let strided_constr : Row.row_constraint =
     Total_elems
       {
         numerator =
           Strided_var
             {
               coeff = Utils.safe_value "test_unify_row_stored_constraint" 1;
               var = d;
               denom = 1;
               round_up = false;
             };
         divided_by = [];
         keep_axis = false;
       }
   in
   check_solved ~stage:Stage2 "closed trailing flank 2_rgb with Stage2 Strided_var"
     [
       Row.Rows_constr { r = One_row (open_row v); constr = strided_constr; origin };
       Row.Row_eq
         {
           r1 = open_row ~dims:[ dim_rgb 2 ] v;
           r2 = closed_row ~dims:[ Row.Var d; Row.Var d ] ();
           origin;
         };
     ]
     ~v ~d ~expect_dim:"2(rgb)" ~expect_row:"[2(rgb)]");

  (* 5. Open row: single Row.unify_row divides Total_elems 6 by solved d=3 immediately, storing
     Num_elems 2 with empty divided_by on v2 rather than deferring d into divided_by. *)
  (let v = Row.get_row_var () and v2 = Row.get_row_var () and d = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       Row.empty_env
   in
   let _, env =
     Row.unify_row ~stage:Stage1 origin
       (open_row ~dims:[ dim_default 3 ] v, open_row ~dims:[ Row.Var d; Row.Var d ] v2)
       env
   in
   let stored_ok =
     match Row.find_row_entry env v2 with
     | Some
         (Bounds_row
            {
              constr = Total_elems { numerator = Num_elems 2; divided_by = []; keep_axis = false };
              _;
            }) ->
         true
     | _ -> false
   in
   p "open row unify_row divides immediately (v2 holds Num_elems 2, divided_by = [])" stored_ok;
   let ok_close =
     match
       Row.solve_inequalities ~stage:Stage1
         [ Row.Row_eq { r1 = open_row v2; r2 = closed_row ~dims:[ dim_default 2 ] (); origin } ]
         env
     with
     | [], _ -> true
     | _ -> false
   in
   p "open row follow-up v2 = [2] solves" ok_close;
   let bad_close =
     match
       Row.solve_inequalities ~stage:Stage1
         [ Row.Row_eq { r1 = open_row v2; r2 = closed_row ~dims:[ dim_default 3 ] (); origin } ]
         env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "open row follow-up v2 = [3] is refused" bad_close);

  (* 6. Open row: flank unification solves d := Concat [a; b] with Total_elems 6 on v.
     reduce_row_constraint must raise Given_up (In_extras) and store nothing on v2. *)
  (let v = Row.get_row_var ()
   and v2 = Row.get_row_var ()
   and d = Row.get_var ()
   and a = Row.get_var ()
   and b = Row.get_var () in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
         Row.Row_eq
           {
             r1 = open_row ~dims:[ Row.Concat [ Row.Var a; Row.Var b ] ] v;
             r2 = open_row ~dims:[ Row.Var d; Row.Var d ] v2;
             origin;
           };
       ]
       Row.empty_env
   in
   let v2_unconstrained =
     match Row.find_row_entry env v2 with
     | None -> true
     | Some (Bounds_row { constr = Unconstrained; _ }) -> true
     | _ -> false
   in
   p "open row Concat Given_up stores no Total_elems on v2" v2_unconstrained;
   p "open row Concat Given_up leaves whole-row constraint pending" (not (List.is_empty pending));
   let ok_follow =
     match
       Row.solve_inequalities ~stage:Stage1
         (pending
         @ [
             Row.Dim_eq { d1 = Row.Var a; d2 = dim_rgb 1; origin };
             Row.Dim_eq { d1 = Row.Var b; d2 = dim_rgb 2; origin };
             Row.Row_eq { r1 = open_row v2; r2 = closed_row ~dims:[ dim_default 2 ] (); origin };
           ])
         env
     with
     | [], _ -> true
     | _ -> false
   in
   p "open row Concat follow-up (a=1_rgb, b=2_rgb, v2=[2]) solves" ok_follow;
   let bad_follow =
     match
       Row.solve_inequalities ~stage:Stage1
         (pending
         @ [
             Row.Dim_eq { d1 = Row.Var a; d2 = dim_rgb 1; origin };
             Row.Dim_eq { d1 = Row.Var b; d2 = dim_rgb 2; origin };
             Row.Row_eq { r1 = open_row v2; r2 = closed_row ~dims:[ dim_default 3 ] (); origin };
           ])
         env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "open row Concat follow-up (a=1_rgb, b=2_rgb, v2=[3]) is refused" bad_follow);

  (* 7. Single-call Row.unify_row does not emit a second Rows_constr after apply_row_constraint. *)
  let count_rows_constrs cs =
    List.count cs ~f:(function Row.Rows_constr _ -> true | _ -> false)
  in
  (* 7a. Closed row discharges stored Total_elems immediately -> 0 Rows_constr emitted. *)
  (let v = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       Row.empty_env
   in
   let pending, _ =
     Row.unify_row ~stage:Stage1 origin
       (open_row v, closed_row ~dims:[ dim_default 2; dim_default 3 ] ())
       env
   in
   p "closed row unify_row discharging Total_elems emits zero Rows_constr"
     (count_rows_constrs pending = 0));

  (* 7b. Closed row defers stored Total_elems with unsolved divisor -> exactly 1 Rows_constr. *)
  (let v = Row.get_row_var () and k = Row.get_var () and x = Row.get_var () in
   let constr : Row.row_constraint =
     Total_elems { numerator = Num_elems 6; divided_by = [ k ]; keep_axis = false }
   in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr; origin } ]
       Row.empty_env
   in
   let pending, _ =
     Row.unify_row ~stage:Stage1 origin (open_row v, closed_row ~dims:[ Row.Var x ] ()) env
   in
   p "closed row unify_row deferring Total_elems emits exactly one Rows_constr"
     (count_rows_constrs pending = 1));

  (* 7c. Bounds_row with Unconstrained constraint (closed and open targets) -> 0 Rows_constr. *)
  (let v = Row.get_row_var () and r_res = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Row_ineq { res = open_row r_res; opnd = open_row v; origin } ]
       Row.empty_env
   in
   let pending_closed, _ =
     Row.unify_row ~stage:Stage1 origin (open_row v, closed_row ~dims:[ dim_default 3 ] ()) env
   in
   p "unconstrained Bounds_row closed unify_row emits zero Rows_constr"
     (count_rows_constrs pending_closed = 0);
   let v2 = Row.get_row_var () in
   let pending_open, _ = Row.unify_row ~stage:Stage1 origin (open_row v, open_row v2) env in
   p "unconstrained Bounds_row open unify_row emits zero Rows_constr"
     (count_rows_constrs pending_open = 0));

  (* 8. Stage7 incremental transfer to an open row preserves late-stage elimination. *)
  (* 8a. Exact [2] stored on v at Stage1, then Row_eq (v, v2) alone at Stage7 closes v2 to [2]. *)
  (let v = Row.get_row_var () and v2 = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = Exact [ dim_default 2 ]; origin } ]
       Row.empty_env
   in
   let leftover, env =
     Row.solve_inequalities ~stage:Stage7
       [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
       env
   in
   p "Stage7 Row_eq (v, v2) leaves no constraints after Exact [2] transfer"
     (List.length leftover = 0);
   p "Stage7 Row_eq (v, v2) closes v2 to [2]" (String.equal (row_dims_str env v2) "[2(default)]");
   p "Stage7 Row_eq (v, v2) resolves v to [2]" (String.equal (row_dims_str env v) "[2(default)]"));

  (* 8b. Exact [3; 2] stored on v at Stage1, then Row_eq (v, <v2>.[d]) at Stage7 closes both. *)
  (let v = Row.get_row_var () and v2 = Row.get_row_var () and d = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr
           { r = One_row (open_row v); constr = Exact [ dim_default 3; dim_default 2 ]; origin };
       ]
       Row.empty_env
   in
   let leftover, env =
     Row.solve_inequalities ~stage:Stage7
       [ Row.Row_eq { r1 = open_row v; r2 = open_row ~dims:[ Row.Var d ] v2; origin } ]
       env
   in
   p "Stage7 Row_eq (v, <v2>.[d]) leaves no constraints" (List.length leftover = 0);
   p "Stage7 Row_eq (v, <v2>.[d]) solves d = 2" (String.equal (dim_str env d) "2(default)");
   p "Stage7 Row_eq (v, <v2>.[d]) closes v2 to [3]"
     (String.equal (row_dims_str env v2) "[3(default)]"));

  (* 8c. At Stage7, closed-row discharge still emits 0 Rows_constr and open-row Given_up emits 1. *)
  (let v = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = Exact [ dim_default 2 ]; origin } ]
       Row.empty_env
   in
   let pending, _ =
     Row.unify_row ~stage:Stage7 origin (open_row v, closed_row ~dims:[ dim_default 2 ] ()) env
   in
   p "Stage7 closed-row unify_row discharging Exact emits zero Rows_constr"
     (count_rows_constrs pending = 0));

  (let v = Row.get_row_var ()
   and v2 = Row.get_row_var ()
   and a = Row.get_var ()
   and b = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       Row.empty_env
   in
   let pending, _ =
     Row.unify_row ~stage:Stage7 origin
       (open_row v, open_row ~dims:[ Row.Concat [ Row.Var a; Row.Var b ] ] v2)
       env
   in
   p "Stage7 open-row Given_up unify_row emits exactly one Rows_constr"
     (count_rows_constrs pending = 1));

  (* 9. Incremental open-row transfer regressions requiring whole-row retry and worklist position. *)
  (* 9a. Product tie: unit-coeff Strided_var on both v and v2; Stage7 v = v2, x = 2, y = 3 refuses. *)
  (let v = Row.get_row_var ()
   and v2 = Row.get_row_var ()
   and x = Row.get_var ()
   and y = Row.get_var () in
   let unit_tie var : Row.row_constraint =
     Total_elems
       {
         numerator =
           Strided_var
             {
               coeff = Utils.safe_value "test_unify_row_stored_constraint" 1;
               var;
               denom = 1;
               round_up = false;
             };
         divided_by = [];
         keep_axis = false;
       }
   in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v); constr = unit_tie x; origin };
         Row.Rows_constr { r = One_row (open_row v2); constr = unit_tie y; origin };
       ]
       Row.empty_env
   in
   let refused =
     match
       Row.solve_inequalities ~stage:Stage7
         [
           Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin };
           Row.Dim_eq { d1 = Row.Var x; d2 = dim_default 2; origin };
           Row.Dim_eq { d1 = Row.Var y; d2 = dim_default 3; origin };
         ]
         env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "Stage7 product-tie transfer (v=v2, x=2, y=3) detects contradiction" refused);

  (* 9b. Composite-factor retry: Stage1 Total_elems 6 on v, v = <v2>.[d], d = Concat [a; b], a = 2,
     b = 2 refuses 6 / 4. *)
  (let v = Row.get_row_var ()
   and v2 = Row.get_row_var ()
   and d = Row.get_var ()
   and a = Row.get_var ()
   and b = Row.get_var () in
   let refused =
     match
       Row.solve_inequalities ~stage:Stage1
         [
           Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
           Row.Row_eq { r1 = open_row v; r2 = open_row ~dims:[ Row.Var d ] v2; origin };
           Row.Dim_eq { d1 = Row.Var d; d2 = Row.Concat [ Row.Var a; Row.Var b ]; origin };
           Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 2; origin };
           Row.Dim_eq { d1 = Row.Var b; d2 = dim_default 2; origin };
         ]
         Row.empty_env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "Stage1 delayed Concat divisor (Total_elems 6, v=<v2>.[d], d=a^b, a=2, b=2) is refused" refused);

  (* 9c. Rank preference: Total_elems 1 with keep_axis=true on v and false on v2; Stage7 v = v2
     closes to [1]. *)
  (let v = Row.get_row_var () and v2 = Row.get_row_var () in
   let total_1 ~keep_axis : Row.row_constraint =
     Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis }
   in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v); constr = total_1 ~keep_axis:true; origin };
         Row.Rows_constr { r = One_row (open_row v2); constr = total_1 ~keep_axis:false; origin };
       ]
       Row.empty_env
   in
   let leftover, env =
     Row.solve_inequalities ~stage:Stage7
       [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
       env
   in
   p "Stage7 keep_axis=true transfer leaves no constraints" (List.length leftover = 0);
   p "Stage7 keep_axis=true transfer closes v2 to [1]"
     (String.equal (row_dims_str env v2) "[1(default)]"));

  (* 9d. Retry order: Total_elems 6 on v + Row_ineq (beg_dims=[6], dims=[], opnd=v); Stage3 v = v2
     closes v2 to [6] before the forwarded GLB arrives. *)
  let v = Row.get_row_var () and v2 = Row.get_row_var () in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
        Row.Row_ineq { res = closed_row ~beg_dims:[ dim_default 6 ] (); opnd = open_row v; origin };
      ]
      Row.empty_env
  in
  let leftover, env =
    Row.solve_inequalities ~stage:Stage3
      [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
      env
  in
  p "Stage3 retry-before-GLB transfer leaves no constraints" (List.length leftover = 0);
  p "Stage3 retry-before-GLB transfer closes v2 to [6]"
    (String.equal (row_dims_str env v2) "[6(default)]");

  (* 10. Retry-independent direct/incremental regressions (gh-ocannl-2930). *)
  (* 10a. Equal-ratio Strided_var conjunction emits Dim_eq (Var v1, Var v2) directly. *)
  let strided_tie ~coeff ~denom var : Row.row_constraint =
    Total_elems
      {
        numerator =
          Strided_var
            {
              coeff =
                Utils.safe_value (Printf.sprintf "test_unify_row_stored_constraint_%d" coeff) coeff;
              var;
              denom;
              round_up = false;
            };
        divided_by = [];
        keep_axis = false;
      }
  in
  (let v = Row.get_row_var ()
   and v2 = Row.get_row_var ()
   and x = Row.get_var ()
   and y = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr
           { r = One_row (open_row v); constr = strided_tie ~coeff:1 ~denom:1 x; origin };
         Row.Rows_constr
           { r = One_row (open_row v2); constr = strided_tie ~coeff:1 ~denom:1 y; origin };
       ]
       Row.empty_env
   in
   (* Single-call unify_row at Stage2: ignore returned open_retry and check env directly. *)
   let _, env_after = Row.unify_row ~stage:Stage2 origin (open_row v, open_row v2) env in
   let _, env_eq =
     Row.solve_inequalities ~stage:Stage2
       [ Row.Dim_eq { d1 = Row.Var x; d2 = dim_default 2; origin } ]
       env_after
   in
   p "Stage2 single-call unify_row equal-ratio tie links y to x before retry"
     (String.equal (dim_str env_eq y) "2(default)");
   let refused_after =
     match
       Row.solve_inequalities ~stage:Stage2
         [
           Row.Dim_eq { d1 = Row.Var x; d2 = dim_default 2; origin };
           Row.Dim_eq { d1 = Row.Var y; d2 = dim_default 3; origin };
         ]
         env_after
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "Stage2 single-call unify_row equal-ratio tie refuses x=2, y=3 before retry" refused_after);

  (* Two-step Stage2 transfer: Row_eq first (before Stage5 closes coeff/denom to default), then
     contradictory or compatible dim equations. *)
  (let v = Row.get_row_var ()
   and v2 = Row.get_row_var ()
   and x = Row.get_var ()
   and y = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr
           { r = One_row (open_row v); constr = strided_tie ~coeff:2 ~denom:3 x; origin };
         Row.Rows_constr
           { r = One_row (open_row v2); constr = strided_tie ~coeff:4 ~denom:6 y; origin };
       ]
       Row.empty_env
   in
   let pending, env =
     Row.solve_inequalities ~stage:Stage2
       [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
       env
   in
   let refused =
     match
       Row.solve_inequalities ~stage:Stage2
         (pending
         @ [
             Row.Dim_eq { d1 = Row.Var x; d2 = dim_default 3; origin };
             Row.Dim_eq { d1 = Row.Var y; d2 = dim_default 6; origin };
           ])
         env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "two-step Stage2 non-unit equal-ratio tie (2/3 vs 4/6) refuses x=3, y=6" refused;
   let ok_named =
     match
       Row.solve_inequalities ~stage:Stage2
         (pending
         @ [
             Row.Dim_eq { d1 = Row.Var x; d2 = dim_rgb 3; origin };
             Row.Dim_eq { d1 = Row.Var y; d2 = dim_rgb 3; origin };
           ])
         env
     with
     | _, env -> String.equal (dim_str env x) "3(rgb)" && String.equal (dim_str env y) "3(rgb)"
     | exception Row.Shape_error _ -> false
   in
   p "two-step Stage2 non-unit equal-ratio tie accepts compatible x=3_rgb, y=3_rgb" ok_named);

  (* 10b. Incremental delayed composite divisor evicts onto a whole-row Rows_constr flank. *)
  (let v2 = Row.get_row_var ()
   and d = Row.get_var ()
   and a = Row.get_var ()
   and b = Row.get_var () in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr
           { r = One_row (open_row ~dims:[ Row.Var d ] v2); constr = total_elems 6; origin };
       ]
       Row.empty_env
   in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       (pending
       @ [ Row.Dim_eq { d1 = Row.Var d; d2 = Row.Concat [ Row.Var a; Row.Var b ]; origin } ])
       env
   in
   let v2_evicted =
     match Row.find_row_entry env v2 with
     | Some (Bounds_row { constr = Unconstrained; _ }) | None -> true
     | _ -> false
   in
   p "incremental Concat divisor evicts Total_elems from v2 Bounds_row" v2_evicted;
   p "incremental Concat divisor leaves whole-row Rows_constr pending"
     (count_rows_constrs pending = 1);
   let pending_after_close, _ =
     List.fold [ Row.Stage2; Stage3; Stage4; Stage5; Stage6a; Stage6b; Stage7 ] ~init:(pending, env)
       ~f:(fun (pending, env) stage -> Row.solve_inequalities ~stage pending env)
   in
   p "incremental Concat divisor survives closing stages"
     (count_rows_constrs pending_after_close = 1);
   let remedy_ok =
     match Shape.refuse_unsolved ~where:"test_unify_row_stored_constraint" pending_after_close with
     | () -> false
     | exception Row.Shape_error (msg, _) ->
         String.is_substring msg ~substring:"total-elements constraint"
         && String.is_substring msg ~substring:"Shape.set_dim"
   in
   p "incremental Concat divisor triggers gh-ocannl-2127 sizing remedy" remedy_ok;
   let refused_bad =
     match
       let pending, env =
         Row.solve_inequalities ~stage:Stage1
           (pending @ [ Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 2; origin } ])
           env
       in
       Row.solve_inequalities ~stage:Stage1
         (pending @ [ Row.Dim_eq { d1 = Row.Var b; d2 = dim_default 2; origin } ])
         env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "incremental Concat divisor refuses 6 / (2 + 2) across separate solves" refused_bad;
   let solved_good =
     match
       let pending, env =
         Row.solve_inequalities ~stage:Stage1
           (pending @ [ Row.Dim_eq { d1 = Row.Var a; d2 = dim_rgb 1; origin } ])
           env
       in
       let pending, env =
         Row.solve_inequalities ~stage:Stage1
           (pending @ [ Row.Dim_eq { d1 = Row.Var b; d2 = dim_rgb 2; origin } ])
           env
       in
       Row.solve_inequalities ~stage:Stage1
         (pending
         @ [ Row.Row_eq { r1 = open_row v2; r2 = closed_row ~dims:[ dim_default 2 ] (); origin } ])
         env
     with
     | [], env -> String.equal (row_dims_str env v2) "[2(default)]"
     | _ -> false
   in
   p "incremental Concat divisor accepts 6 / (1_rgb + 2_rgb) with v2 = [2]" solved_good;
   let closed_before_parts =
     match
       let pending, env =
         Row.solve_inequalities ~stage:Stage2
           (pending
           @ [ Row.Row_eq { r1 = open_row v2; r2 = closed_row ~dims:[ dim_default 2 ] (); origin } ]
           )
           env
       in
       Row.solve_inequalities ~stage:Stage2
         (pending
         @ [
             Row.Dim_eq { d1 = Row.Var a; d2 = dim_rgb 1; origin };
             Row.Dim_eq { d1 = Row.Var b; d2 = dim_rgb 2; origin };
           ])
         env
     with
     | [], _ -> true
     | _ -> false
     | exception Row.Shape_error _ -> false
   in
   p "incremental Concat divisor with v2=[2] closed at Stage2 before rgb parts solves"
     closed_before_parts;
   (* Local Codex review P1: Shape_row / Terminal_row must not close v2 empty while its evicted
      whole-row total sits pending in the same Stage7 pass ahead of a=1, b=2. *)
   let stage7_shape_row_ok =
     match
       Row.solve_inequalities ~stage:Stage7
         (pending
         @ [
             Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 1; origin };
             Row.Dim_eq { d1 = Row.Var b; d2 = dim_default 2; origin };
             Row.Shape_row (open_row v2, origin);
           ])
         env
     with
     | [], env -> String.equal (row_dims_str env v2) "[2(default)]"
     | _ -> false
     | exception Row.Shape_error _ -> false
   in
   p "Stage7 pending evicted Concat total + a=1, b=2 + Shape_row v2 solves to [2]"
     stage7_shape_row_ok;
   let stage7_terminal_row_ok =
     match
       Row.solve_inequalities ~stage:Stage7
         (pending
         @ [
             Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 1; origin };
             Row.Dim_eq { d1 = Row.Var b; d2 = dim_default 2; origin };
             Row.Terminal_row (false, open_row v2, origin);
           ])
         env
     with
     | [], env -> String.equal (row_dims_str env v2) "[2(default)]"
     | _ -> false
     | exception Row.Shape_error _ -> false
   in
   p "Stage7 pending evicted Concat total + a=1, b=2 + Terminal_row v2 solves to [2]"
     stage7_terminal_row_ok);

  (* Review checkpoint #2: queued bare retries (from unify_row open_retry or Reapply) must not
     reinstall an evicted composite divisor onto Bounds_row. *)
  (let v = Row.get_row_var ()
   and v2 = Row.get_row_var ()
   and d = Row.get_var ()
   and a = Row.get_var ()
   and b = Row.get_var () in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr
           { r = One_row (open_row ~dims:[ Row.Var d ] v); constr = total_elems 6; origin };
       ]
       Row.empty_env
   in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       (pending
       @ [
           Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin };
           Row.Dim_eq { d1 = Row.Var d; d2 = Row.Concat [ Row.Var a; Row.Var b ]; origin };
         ])
       env
   in
   let v2_unconstrained =
     match Row.find_row_entry env v2 with
     | Some (Bounds_row { constr = Unconstrained; _ }) | None -> true
     | _ -> false
   in
   p "queued open_retry does not reinstall evicted Concat divisor on v2" v2_unconstrained;
   let stage7_ok =
     match
       Row.solve_inequalities ~stage:Stage7
         (pending
         @ [
             Row.Shape_row (open_row v2, origin);
             Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 1; origin };
             Row.Dim_eq { d1 = Row.Var b; d2 = dim_default 2; origin };
           ])
         env
     with
     | [], env -> String.equal (row_dims_str env v2) "[2(default)]"
     | _ -> false
     | exception Row.Shape_error _ -> false
   in
   p
     "queued open_retry + evicted Concat divisor carries into Stage7 (Shape_row before a=1, b=2) \
      -> [2]"
     stage7_ok);

  (let v2 = Row.get_row_var ()
   and e = Row.get_var ()
   and d = Row.get_var ()
   and a = Row.get_var ()
   and b = Row.get_var () in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr
           {
             r = One_row (open_row ~dims:[ Row.Var e; Row.Var d ] v2);
             constr = total_elems 12;
             origin;
           };
       ]
       Row.empty_env
   in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       (pending
       @ [
           Row.Dim_eq { d1 = Row.Var e; d2 = dim_default 2; origin };
           Row.Dim_eq { d1 = Row.Var d; d2 = Row.Concat [ Row.Var a; Row.Var b ]; origin };
         ])
       env
   in
   let v2_unconstrained =
     match Row.find_row_entry env v2 with
     | Some (Bounds_row { constr = Unconstrained; _ }) | None -> true
     | _ -> false
   in
   p "queued Reapply retry does not reinstall evicted Concat divisor on v2" v2_unconstrained;
   let stage7_ok =
     match
       Row.solve_inequalities ~stage:Stage7
         (pending
         @ [
             Row.Shape_row (open_row v2, origin);
             Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 1; origin };
             Row.Dim_eq { d1 = Row.Var b; d2 = dim_default 2; origin };
           ])
         env
     with
     | [], env -> String.equal (row_dims_str env v2) "[2(default)]"
     | _ -> false
     | exception Row.Shape_error _ -> false
   in
   p
     "queued Reapply + evicted Concat divisor carries into Stage7 (Shape_row before a=1, b=2) -> \
      [2]"
     stage7_ok);

  (* Unpadded Affine divisor eviction and repeated Concat divisor multiplicity. *)
  (let v2 = Row.get_row_var () and d = Row.get_var () and a = Row.get_var () in
   let unpadded_window =
     Row.Affine
       {
         stride = 2;
         over = Row.Var a;
         conv = Some { dilation = 1; kernel = dim_default 3; use_padding = false };
         stride_offset = 0;
       }
   in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr
           { r = One_row (open_row ~dims:[ Row.Var d ] v2); constr = total_elems 6; origin };
       ]
       Row.empty_env
   in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       (pending @ [ Row.Dim_eq { d1 = Row.Var d; d2 = unpadded_window; origin } ])
       env
   in
   let refused =
     match
       Row.solve_inequalities ~stage:Stage1
         (pending @ [ Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 2; origin } ])
         env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "incremental unpadded Affine divisor refuses 6 / (2*(2-1)+3 = 5)" refused);

  (let v2 = Row.get_row_var ()
   and d = Row.get_var ()
   and a = Row.get_var ()
   and b = Row.get_var () in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr
           {
             r = One_row (open_row ~dims:[ Row.Var d; Row.Var d ] v2);
             constr = total_elems 12;
             origin;
           };
       ]
       Row.empty_env
   in
   let pending, env =
     Row.solve_inequalities ~stage:Stage1
       (pending
       @ [ Row.Dim_eq { d1 = Row.Var d; d2 = Row.Concat [ Row.Var a; Row.Var b ]; origin } ])
       env
   in
   let refused_9 =
     match
       Row.solve_inequalities ~stage:Stage1
         (pending
         @ [
             Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 1; origin };
             Row.Dim_eq { d1 = Row.Var b; d2 = dim_default 2; origin };
           ])
         env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "incremental repeated Concat divisor refuses 12 / (3 * 3)" refused_9;
   let solved_4 =
     match
       let pending, env =
         Row.solve_inequalities ~stage:Stage1
           (pending
           @ [
               Row.Dim_eq { d1 = Row.Var a; d2 = dim_default 1; origin };
               Row.Dim_eq { d1 = Row.Var b; d2 = dim_default 1; origin };
             ])
           env
       in
       Row.solve_inequalities ~stage:Stage3 (pending @ [ Row.Shape_row (open_row v2, origin) ]) env
     with
     | [], env -> String.equal (row_dims_str env v2) "[3(default)]"
     | _ -> false
   in
   p "incremental repeated Concat divisor solves 12 / (2 * 2) to v2 = [3]" solved_4);

  (* 10d. eliminate_row_constraint reads closed beg_dims-only GLB in both last_dim_is arms, while
     leaving an open beg_dims-only GLB open. *)
  (let v2 = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq
           { res = closed_row ~beg_dims:[ dim_default 6 ] (); opnd = open_row v2; origin };
       ]
       Row.empty_env
   in
   let leftover, env =
     Row.solve_inequalities ~stage:Stage3
       [ Row.Rows_constr { r = One_row (open_row v2); constr = total_elems 6; origin } ]
       env
   in
   p "Stage3 direct closed beg_dims-only GLB with Total_elems 6 leaves no constraints"
     (List.length leftover = 0);
   p "Stage3 direct closed beg_dims-only GLB with Total_elems 6 closes v2 to [6]"
     (String.equal (row_dims_str env v2) "[6(default)]"));

  (* Local Codex review P2: preserve the named basis of a matching closed beg_dims-only GLB. *)
  (let v2 = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Row_ineq { res = closed_row ~beg_dims:[ dim_rgb 6 ] (); opnd = open_row v2; origin } ]
       Row.empty_env
   in
   let rgb_ok =
     match
       Row.solve_inequalities ~stage:Stage3
         [ Row.Rows_constr { r = One_row (open_row v2); constr = total_elems 6; origin } ]
         env
     with
     | [], env -> String.equal (row_dims_str env v2) "[6(rgb)]"
     | _ -> false
     | exception Row.Shape_error _ -> false
   in
   p "Stage3 direct closed beg_dims-only [6_rgb] GLB with Total_elems 6 closes v2 to [6(rgb)]"
     rgb_ok);

  (* Review checkpoint #3: named beg_dims-only GLB transferred via Row_eq preserves [6_rgb] under
     both the original retry order and the moved-retry order. *)
  (let v = Row.get_row_var () and v2 = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
         Row.Row_ineq { res = closed_row ~beg_dims:[ dim_rgb 6 ] (); opnd = open_row v; origin };
       ]
       Row.empty_env
   in
   let rgb_transfer_ok =
     match
       Row.solve_inequalities ~stage:Stage3
         [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
         env
     with
     | [], env -> String.equal (row_dims_str env v2) "[6(rgb)]"
     | _ -> false
     | exception Row.Shape_error _ -> false
   in
   p "Stage3 retry-before-GLB transfer with [6_rgb] closes v2 to [6(rgb)]" rgb_transfer_ok);

  (* Review checkpoint #5: unresolved variable bounds ([x] >= v, [y] >= v2, retained by
     gh-ocannl-2180) must not trigger pending_closed_glb_rows deferral or stall closing. *)
  (let v = Row.get_row_var ()
   and v2 = Row.get_row_var ()
   and x = Row.get_var ()
   and y = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
         Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v; origin };
         Row.Row_ineq { res = closed_row ~dims:[ Row.Var y ] (); opnd = open_row v2; origin };
       ]
       Row.empty_env
   in
   let two_consumer_ok =
     match
       let pending, env =
         Row.solve_inequalities ~stage:Stage3
           [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
           env
       in
       List.fold [ Row.Stage4; Stage5; Stage6a; Stage6b; Stage7 ] ~init:(pending, env)
         ~f:(fun (pending, env) stage -> Row.solve_inequalities ~stage pending env)
     with
     | [], env ->
         String.equal (row_dims_str env v2) "[6(default)]"
         && String.equal (dim_str env x) "6(default)"
         && String.equal (dim_str env y) "6(default)"
     | _ -> false
     | exception Row.Shape_error _ -> false
   in
   p "Stage3..Stage7 two-consumer transfer ([x]>=v, [y]>=v2, Total_elems 6) solves v2=[6], x=y=6"
     two_consumer_ok);

  (* Review checkpoint #1: one-divisor GLB arm computes the quotient from the full product of the
     row actually selected (including empty product = 1 at Stage5) and defers when indivisible. *)
  (let v2 = Row.get_row_var () and dv = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq
           {
             res = closed_row ~beg_dims:[ dim_default 2; dim_default 6 ] ();
             opnd = open_row v2;
             origin;
           };
       ]
       Row.empty_env
   in
   let constr : Row.row_constraint =
     Total_elems { numerator = Num_elems 12; divided_by = [ dv ]; keep_axis = false }
   in
   let leftover, env =
     Row.solve_inequalities ~stage:Stage3
       [ Row.Rows_constr { r = One_row (open_row v2); constr; origin } ]
       env
   in
   p "Stage3 closed beg_dims=[2; 6] GLB with Total_elems 12/dv leaves no constraints"
     (List.length leftover = 0);
   p "Stage3 closed beg_dims=[2; 6] GLB with Total_elems 12/dv closes v2 to [2; 6]"
     (String.equal (row_dims_str env v2) "[2(default); 6(default)]");
   p "Stage3 closed beg_dims=[2; 6] GLB with Total_elems 12/dv solves dv = 1 (product 12)"
     (Option.equal Int.equal (Row.get_dim_val env dv) (Some 1)));

  (let v2 = Row.get_row_var () and dv = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq
           {
             res = closed_row ~beg_dims:[ dim_default 4; dim_default 6 ] ();
             opnd = open_row v2;
             origin;
           };
       ]
       Row.empty_env
   in
   let constr : Row.row_constraint =
     Total_elems { numerator = Num_elems 12; divided_by = [ dv ]; keep_axis = false }
   in
   let _, env =
     Row.solve_inequalities ~stage:Stage3
       [ Row.Rows_constr { r = One_row (open_row v2); constr; origin } ]
       env
   in
   p "Stage3 closed beg_dims=[4; 6] GLB with Total_elems 12/dv defers (24 does not divide 12)"
     (String.equal (row_dims_str env v2) "unsolved" && Option.is_none (Row.get_dim_val env dv)));

  (let v2 = Row.get_row_var () and dv = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq
           { res = closed_row ~beg_dims:[ dim_default 6 ] (); opnd = open_row v2; origin };
       ]
       Row.empty_env
   in
   let constr : Row.row_constraint =
     Total_elems { numerator = Num_elems 6; divided_by = [ dv ]; keep_axis = false }
   in
   let leftover, env =
     Row.solve_inequalities ~stage:Stage5
       [ Row.Rows_constr { r = One_row (open_row v2); constr; origin } ]
       env
   in
   p "Stage5 closed beg_dims=[6] GLB with Total_elems 6/dv leaves no constraints"
     (List.length leftover = 0);
   p "Stage5 closed beg_dims=[6] GLB with Total_elems 6/dv closes v2 to []"
     (String.equal (row_dims_str env v2) "[]");
   p "Stage5 closed beg_dims=[6] GLB with Total_elems 6/dv solves dv = 6 (product 6)"
     (Option.equal Int.equal (Row.get_dim_val env dv) (Some 6)));

  (let v2 = Row.get_row_var () and dv = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq
           { res = closed_row ~beg_dims:[ dim_default 6 ] (); opnd = open_row v2; origin };
       ]
       Row.empty_env
   in
   let constr : Row.row_constraint =
     Total_elems { numerator = Num_elems 12; divided_by = [ dv ]; keep_axis = false }
   in
   let leftover, env =
     Row.solve_inequalities ~stage:Stage3
       [ Row.Rows_constr { r = One_row (open_row v2); constr; origin } ]
       env
   in
   p "Stage3 direct closed beg_dims-only GLB with Total_elems 12/dv leaves no constraints"
     (List.length leftover = 0);
   p "Stage3 direct closed beg_dims-only GLB with Total_elems 12/dv closes v2 to [6]"
     (String.equal (row_dims_str env v2) "[6(default)]");
   p "Stage3 direct closed beg_dims-only GLB with Total_elems 12/dv solves dv = 2"
     (String.equal (dim_str env dv) "2(default)"));

  let v2 = Row.get_row_var () and u = Row.get_row_var () in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Row_ineq { res = open_row ~beg_dims:[ dim_default 6 ] u; opnd = open_row v2; origin } ]
      Row.empty_env
  in
  let leftover, env =
    Row.solve_inequalities ~stage:Stage3
      [ Row.Rows_constr { r = One_row (open_row v2); constr = total_elems 6; origin } ]
      env
  in
  p "Stage3 open beg_dims-only GLB leaves v2 open" (String.equal (row_dims_str env v2) "unsolved");
  let solved_after_u =
    match
      Row.solve_inequalities ~stage:Stage3
        (leftover
        @ [
            Row.Row_eq { r1 = open_row u; r2 = closed_row ~dims:[ dim_default 3 ] (); origin };
            Row.Row_eq
              {
                r1 = open_row v2;
                r2 = closed_row ~dims:[ dim_default 6; Row.get_bcast_dim ~d:1 () ] ();
                origin;
              };
          ])
        env
    with
    | [], env -> String.equal (row_dims_str env v2) "[6(default); 1(bcast_if_1)]"
    | _ -> false
    | exception Row.Shape_error _ -> false
  in
  p "Stage3 open beg_dims-only GLB still admits later u=[3], v2=[6; 1_bcast]" solved_after_u
