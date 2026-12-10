open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2678: hand-built [Row.solve_inequalities] reproducers for three row-solver elimination
   arms whose reachability previously rested on reading: 1. The stage-5 [Strided_var] coefficient
   force in [eliminate_row_constraint]: kept and pinned by the Codex scenario (stage 5, round-up
   [Total_elems] with lazy coeff 4, unresolved flank divisor, stored [Range_elems], concrete GLB
   [[2]]). 2. [eliminate_rows_constraint]'s [depth > 4] re-emission and [eliminate_row_constraint]'s
   unguarded composite revisit: the two self-loops that previously relied on [depth > 4] (an
   unchanged deferral fed back through [eliminate_derived] and a duplicate [Row_var] in
   [flatten_now]) are removed structurally so [depth > 4] and [~depth] retire, while a >4-hop
   composite revisit chain pins termination past the old depth bound. 3. [(Num_elems _, [], Some
   glb)] in [eliminate_row_constraint]: reachable with two derived [Dim_eq]s and with a derived
   [Rows_constr] via [row_conjunction]; the arm itself is redundant with [keep_constr ()] (and
   [~terminal] is dead) and retires. These are solver tests, with no backend. *)

let origin : Row.constraint_origin list = []
let dim d = Row.get_default_dim ~d ()
let open_row = Row.get_row_for_var Row.empty_provenance

let closed dims : Row.t =
  { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance }

let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)

let solved_sizes env v =
  match Row.find_row_entry env v with
  | Some (Solved_row { beg_dims; dims; bcast = Broadcastable; _ }) ->
      Some (List.map (beg_dims @ dims) ~f:(function Row.Dim { d; _ } -> Some d | _ -> None))
  | _ -> None

(* Arm 1: stage-5 [Strided_var] lazy coefficient force enables [apply_row_constraint]'s GLB shortcut
   when an unresolved flank divisor skips the earlier [divided_by = []] arms and a stored
   [Range_elems] leaves [stored = false]. *)
let check_stage5_lazy_force () =
  Row.reset_transient ();
  let v = Row.get_row_var () in
  let flank = Row.get_var () and counter = Row.get_var () in
  let coeff = Utils.safe_lazy "gh-ocannl-2678-c4" (fun () -> 4) in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Row_ineq { res = closed [ dim 2 ]; opnd = open_row v; origin };
        Row.Rows_constr
          {
            r = One_row (open_row v);
            constr =
              Total_elems
                { numerator = Range_elems { lo = 1; hi = 8 }; divided_by = []; keep_axis = false };
            origin;
          };
      ]
      Row.empty_env
  in
  p "stage5 strided_var force: coeff starts lazy before Stage5" (not (Utils.is_safe_val coeff));
  let r_with_flank : Row.t =
    { beg_dims = []; dims = [ Var flank ]; bcast = Row_var v; prov = Row.empty_provenance }
  in
  let _pending, env =
    Row.solve_inequalities ~stage:Stage5
      [
        Row.Rows_constr
          {
            r = One_row r_with_flank;
            constr =
              Total_elems
                {
                  numerator = Strided_var { coeff; var = counter; denom = 1; round_up = true };
                  divided_by = [];
                  keep_axis = false;
                };
            origin;
          };
      ]
      env
  in
  p "stage5 strided_var force: coeff is forced at Stage5" (Utils.is_safe_val coeff);
  p "stage5 strided_var force: row variable takes concrete GLB [2]"
    ([%equal: int option list option] (solved_sizes env v) (Some [ Some 2 ]))

(* Arm 2a: a deferred closed-row total at Stage3 previously bounced between [keep_constr] and
   [eliminate_rows_constraint] until [depth > 4] stopped it. *)
let check_deferred_closed_total () =
  Row.reset_transient ();
  let a = Row.get_var () and b = Row.get_var () in
  let pending, env =
    Row.solve_inequalities ~stage:Stage3
      [
        Row.Rows_constr
          {
            r = One_row (closed [ Var a; Var b ]);
            constr = Total_elems { numerator = Num_elems 6; divided_by = []; keep_axis = false };
            origin;
          };
      ]
      Row.empty_env
  in
  p "deferred closed total: first variable stays unsolved" (Option.is_none (Row.get_dim_val env a));
  p "deferred closed total: second variable stays unsolved" (Option.is_none (Row.get_dim_val env b));
  p "deferred closed total: one pending constraint retained" (List.length pending = 1)

(* Arm 2b: a duplicate output [Row_var] in a multi-row [Total_elems] at Stage5 previously looped in
   [flatten_now] until [depth > 4] stopped it. *)
let check_duplicate_row_var_flatten () =
  Row.reset_transient ();
  let v1 = Row.get_row_var () in
  let r_v1 : Row.t =
    { beg_dims = []; dims = []; bcast = Row_var v1; prov = Row.provenance ~sh_id:1 ~kind:`Output }
  in
  let pending, env =
    Row.solve_inequalities ~stage:Stage5
      [
        Row.Rows_constr
          {
            r = Two_rows (r_v1, r_v1);
            constr = Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = false };
            origin;
          };
      ]
      Row.empty_env
  in
  p "duplicate row_var total=1: row closes empty"
    ([%equal: int option list option] (solved_sizes env v1) (Some []));
  p_empty "duplicate row_var total=1: no residual" ~over:[ v1 ] pending;
  Row.reset_transient ();
  let v2 = Row.get_row_var () in
  let r_v2 : Row.t =
    { beg_dims = []; dims = []; bcast = Row_var v2; prov = Row.provenance ~sh_id:2 ~kind:`Output }
  in
  let refused =
    try
      ignore
        (Row.solve_inequalities ~stage:Stage5
           [
             Row.Rows_constr
               {
                 r = Two_rows (r_v2, r_v2);
                 constr =
                   Total_elems { numerator = Num_elems 6; divided_by = []; keep_axis = false };
                 origin;
               };
           ]
           Row.empty_env
          : Row.constraint_ list * Row.environment);
      false
    with Row.Shape_error _ -> true
  in
  p "duplicate row_var total=6: raises Shape_error" refused;
  Row.reset_transient ();
  let v3 = Row.get_row_var () and x = Row.get_var () in
  let prov3 = Row.provenance ~sh_id:3 ~kind:`Output in
  let r_v3 : Row.t = { beg_dims = []; dims = []; bcast = Row_var v3; prov = prov3 } in
  let r_v3_x : Row.t = { beg_dims = []; dims = [ Var x ]; bcast = Row_var v3; prov = prov3 } in
  let rgb_dim = Row.get_dim ~d:2 ~basis:"rgb" () in
  let pending3, env3 =
    Row.solve_inequalities ~stage:Stage5
      [
        Row.Rows_constr
          {
            r = Two_rows (r_v3, r_v3_x);
            constr = Total_elems { numerator = Num_elems 2; divided_by = []; keep_axis = false };
            origin;
          };
        Row.Dim_eq { d1 = Var x; d2 = rgb_dim; origin };
      ]
      Row.empty_env
  in
  p "duplicate row_var total=2 with named basis: row closes empty"
    ([%equal: int option list option] (solved_sizes env3 v3) (Some []));
  p "duplicate row_var total=2 with named basis: flank keeps rgb basis"
    (match Row.get_dim_from_env env3 x with
    | Some (Dim { d = 2; basis = "rgb"; _ }) -> true
    | _ -> false);
  p_empty "duplicate row_var total=2 with named basis: no residual" ~over:[ v3 ] pending3

(* At Stage3 the non-flattening arm emits the total ahead of its closing equation on the next pass.
   The repeated total still needs checking after that equation closes the row. *)
let check_duplicate_row_total_at_stage3 () =
  let solve numerator =
    Row.reset_transient ();
    let v = Row.get_row_var () in
    let row = Row.get_row_for_var (Row.provenance ~sh_id:1 ~kind:`Output) v in
    let pending, env =
      Row.solve_inequalities ~stage:Stage3
        [
          Row.Rows_constr
            {
              r = Two_rows (row, row);
              constr =
                Total_elems { numerator = Num_elems numerator; divided_by = []; keep_axis = false };
              origin;
            };
        ]
        Row.empty_env
    in
    (v, pending, solved_sizes env v)
  in
  let refused =
    match solve 6 with
    | exception Row.Shape_error (message, _) ->
        String.is_substring message ~substring:"Total_elems constraint failed, shape is too small"
    | _ -> false
  in
  p "Stage3 duplicate row_var total=6: rejects empty rows" refused;
  let v, pending, sizes = solve 1 in
  p "Stage3 duplicate row_var total=1: row closes empty"
    ([%equal: int option list option] sizes (Some []));
  p_empty "Stage3 duplicate row_var total=1: no residual" ~over:[ v ] pending;
  Row.reset_transient ();
  let v = Row.get_row_var () and x = Row.get_var () in
  let row = Row.get_row_for_var (Row.provenance ~sh_id:1 ~kind:`Output) v in
  let pending, env =
    Row.solve_inequalities ~stage:Stage3
      [
        Row.Rows_constr
          {
            r = Two_rows (row, { row with dims = [ Var x ] });
            constr = Total_elems { numerator = Num_elems 2; divided_by = []; keep_axis = false };
            origin;
          };
        Row.Dim_ineq
          { res = Row.get_dim ~d:2 ~basis:"rgb" (); opnd = Var x; from_ = Sexp.List []; origin };
        Row.Dim_size { dim = Var x; size = 2; origin };
      ]
      Row.empty_env
  in
  p "Stage3 duplicate row_var total=2 with held size: flank keeps rgb basis"
    (match Row.get_dim_from_env env x with
    | Some (Dim { d = 2; basis = "rgb"; _ }) -> true
    | _ -> false);
  p_empty "Stage3 duplicate row_var total=2 with held size: no residual" ~over:[ v ] pending

(* Arm 2c: a chain of 6 composite-part closes in [eliminate_row_constraint] (exceeding the old depth
   4 bound) terminates by solving one dimension variable per step. *)
let check_composite_revisit_chain () =
  Row.reset_transient ();
  let hops = 6 in
  let stride = 2 in
  let leaf_size = 2 in
  let chain = Array.init (hops + 1) ~f:(fun _ -> Row.get_var ()) in
  let c = Row.get_var () and rv = Row.get_row_var () in
  let glb_ineqs =
    List.init hops ~f:(fun i ->
        Row.Dim_ineq
          {
            res = Concat [ Var chain.(i + 1); dim 1 ];
            opnd = Var chain.(i);
            from_ = Sexp.Atom "chain";
            origin;
          })
    @ [
        Row.Dim_ineq
          { res = dim leaf_size; opnd = Var chain.(hops); from_ = Sexp.Atom "leaf"; origin };
      ]
  in
  let _, env = Row.solve_inequalities ~stage:Stage1 glb_ineqs Row.empty_env in
  let total =
    Row.Total_elems
      {
        numerator =
          Strided_var
            {
              coeff = Utils.safe_value "gh-ocannl-2678-chain" 4;
              var = c;
              denom = 4;
              round_up = false;
            };
        divided_by = [];
        keep_axis = false;
      }
  in
  let pending, env =
    Row.solve_inequalities ~stage:Stage6a
      [
        Row.Dim_eq
          {
            d1 = Var c;
            d2 = Affine { stride; over = Var chain.(0); conv = None; stride_offset = 0 };
            origin;
          };
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      env
  in
  let expected_c = stride * (leaf_size + hops) in
  p "composite chain (6 hops): counter resolves to stride * (leaf + hops)"
    ([%equal: int option] (Row.get_dim_val env c) (Some expected_c));
  p "composite chain (6 hops): row closes to single axis of counter size"
    ([%equal: int option list option] (solved_sizes env rv) (Some [ Some expected_c ]));
  p_empty "composite chain (6 hops): no residual" ~over:(Array.to_list chain) pending

(* Arm 3: [(Num_elems _, [], Some glb)] with a concrete GLB whose last dim differs from the total.
   [row_conjunction] derives two [Dim_eq]s (quotient 1) or a fresh closed-row [Rows_constr]
   (quotient > 1). *)
let check_num_elems_with_glb ~stage =
  let sname = stage_name stage in
  (* 3a: two derived Dim_eqs (quotient = 1, two difference variables). *)
  Row.reset_transient ();
  let v = Row.get_row_var () and a = Row.get_var () and b = Row.get_var () in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Row_ineq { res = closed [ dim 3 ]; opnd = open_row v; origin };
        Row.Rows_constr
          {
            r = One_row (open_row v);
            constr =
              Total_elems { numerator = Num_elems 6; divided_by = [ a; b ]; keep_axis = false };
            origin;
          };
      ]
      Row.empty_env
  in
  let pending, env =
    Row.solve_inequalities ~stage
      [
        Row.Rows_constr
          {
            r = One_row (open_row v);
            constr = Total_elems { numerator = Num_elems 6; divided_by = []; keep_axis = false };
            origin;
          };
      ]
      env
  in
  p_all2
    (sname ^ " num_elems+glb two Dim_eqs: both difference vars solve to 1")
    [| Row.get_dim_val env a; Row.get_dim_val env b |]
    [| Some 1; Some 1 |] ~f:[%equal: int option];
  p_empty (sname ^ " num_elems+glb two Dim_eqs: no residual") ~over:[ a; b ] pending;
  (* 3b: derived single-var closed-row Rows_constr (quotient = 2) solved immediately. *)
  Row.reset_transient ();
  let v2 = Row.get_row_var () and x = Row.get_var () in
  let _, env2 =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Row_ineq { res = closed [ dim 3 ]; opnd = open_row v2; origin };
        Row.Rows_constr
          {
            r = One_row (open_row v2);
            constr = Total_elems { numerator = Num_elems 12; divided_by = [ x ]; keep_axis = false };
            origin;
          };
      ]
      Row.empty_env
  in
  let pending2, env2 =
    Row.solve_inequalities ~stage
      [
        Row.Rows_constr
          {
            r = One_row (open_row v2);
            constr = Total_elems { numerator = Num_elems 6; divided_by = []; keep_axis = false };
            origin;
          };
      ]
      env2
  in
  pf "%s num_elems+glb derived 1-var Rows_constr: var solves to 2" sname
    ([%equal: int option] (Row.get_dim_val env2 x) (Some 2));
  p_empty (sname ^ " num_elems+glb derived 1-var Rows_constr: no residual") ~over:[ x ] pending2;
  (* 3c: derived two-var closed-row Rows_constr (quotient = 2) defers cleanly without spinning. *)
  Row.reset_transient ();
  let v3 = Row.get_row_var () and y = Row.get_var () and z = Row.get_var () in
  let _, env3 =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Row_ineq { res = closed [ dim 3 ]; opnd = open_row v3; origin };
        Row.Rows_constr
          {
            r = One_row (open_row v3);
            constr =
              Total_elems { numerator = Num_elems 12; divided_by = [ y; z ]; keep_axis = false };
            origin;
          };
      ]
      Row.empty_env
  in
  let pending3, env3 =
    Row.solve_inequalities ~stage
      [
        Row.Rows_constr
          {
            r = One_row (open_row v3);
            constr = Total_elems { numerator = Num_elems 6; divided_by = []; keep_axis = false };
            origin;
          };
      ]
      env3
  in
  pf "%s num_elems+glb derived 2-var Rows_constr: vars stay open" sname
    (Option.is_none (Row.get_dim_val env3 y) && Option.is_none (Row.get_dim_val env3 z));
  pf "%s num_elems+glb derived 2-var Rows_constr: one pending constraint retained" sname
    (List.length pending3 = 1)

let () =
  Verdict.case "stage5 strided_var lazy force" check_stage5_lazy_force;
  Verdict.case "deferred closed total at Stage3" check_deferred_closed_total;
  Verdict.case "duplicate row_var in flatten_now at Stage5" check_duplicate_row_var_flatten;
  Verdict.case "duplicate row_var at the Stage3 fixpoint" check_duplicate_row_total_at_stage3;
  Verdict.case "composite revisit chain past depth 4" check_composite_revisit_chain;
  List.iter [ Row.Stage3; Stage5 ] ~f:(fun stage ->
      Verdict.case
        ("num_elems with concrete glb at " ^ stage_name stage)
        (fun () -> check_num_elems_with_glb ~stage))
