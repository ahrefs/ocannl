open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2629, gh-ocannl-2690: closing a terminal row whose variable stores a total, with no
   GLB, eliminates that total.

   1. (gh-ocannl-2629) From Stage6a on, a total over a composite counter with an open part, at
   [denom = coeff], takes the composite-parts arm (gh-ocannl-2159): it closes the part,
   re-eliminates the now concrete total, and applies both resulting equations to the environment in
   place, returning only their residue. [close_row_terminal] must keep that environment.

   2. (gh-ocannl-2690) When the total stays open at Stage6a (e.g. a [Concat] counter, an [Affine]
   counter whose part waits for Stage7's fixed-index prepass or a valid window or is a parameter
   dim, or an underdetermined divisor list), dropping [Terminal_row] at Stage6a loses the row's
   revisit: Stage6b/Stage7 never re-enter [close_row_terminal], leaving the row silently open with
   empty [pending] (or silently accepting an unsolvable concat/parameter part). Conversely, when
   elimination already closed the row in place or handed it off to a [Rows_constr] on the row
   variable at Stage7, [Terminal_row] must be dropped (to avoid a false fixpoint leaving a solved
   [Terminal_row] pending, or duplicating [Rows_constr] every pass). Also, when a composite part
   solves outside the composite-parts arm, [eliminate_row_constraint] must substitute the stored
   [Strided_var] against [env] before matching its open-counter arms.

   These are solver tests, with no backend. *)
let origin : Row.constraint_origin list = []
let open_row = Row.get_row_for_var Row.empty_provenance
let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)
let size env v = Row.get_dim_val env v

let single_axis_is env rv expected =
  match Row.get_row_from_env env rv with
  | Some { beg_dims = []; dims = [ Dim { d; _ } ]; bcast = Broadcastable; _ } -> d = expected
  | _ -> false

(* Distinct sizes, so no value can stand in for another: the counter [c = stride * p] with the part
   [p] closed to 1, and the total [coeff * c / denom = c] the terminal row takes. *)
let stride = 3
let coeff = 4

let make_total ~round_up c =
  Row.Total_elems
    {
      numerator =
        Strided_var
          { coeff = Utils.safe_value "gh-ocannl-2629" coeff; var = c; denom = coeff; round_up };
      divided_by = [];
      keep_axis = false;
    }

let has_terminal_row rv constrs =
  List.exists constrs ~f:(function
    | Row.Terminal_row (_, { bcast = Row_var v; _ }, _) -> Row.equal_row_var v rv
    | _ -> false)

let raises_shape_error f =
  try
    ignore (f () : Row.constraint_ list * Row.environment);
    false
  with Row.Shape_error _ -> true

let check ~stage ~round_up =
  Row.reset_transient ();
  let label = stage_name stage ^ if round_up then ", round-up" else ", exact" in
  let c = Row.get_var () and p = Row.get_var () in
  let rv = Row.get_row_var () in
  let total = make_total ~round_up c in
  (* Stage1 stores the total on the row variable, with no GLB, over a counter solved to a window
     whose part is still open. *)
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Dim_eq
          {
            d1 = Var c;
            d2 = Affine { stride; over = Var p; conv = None; stride_offset = 0 };
            origin;
          };
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      Row.empty_env
  in
  p_empty (label ^ ": Stage1 stores the total and leaves nothing pending") ~over:[ c; p ] stored;
  pf "%s: the part is open before closing" label (Option.is_none (size env p));
  pf "%s: the row is open before closing, storing the total with no GLB" label
    (match Row.find_row_entry env rv with
    | Some (Bounds_row { glb = None; constr; _ }) -> Row.equal_row_constraint constr total
    | _ -> false);
  (* One pass of the stage under test, closing the terminal row and nothing else. *)
  let pending, env =
    Row.solve_inequalities ~stage [ Row.Terminal_row (false, open_row rv, origin) ] env
  in
  pf "%s: the part closes to 1" label ([%equal: int option] (size env p) (Some 1));
  pf "%s: the counter is the stride" label ([%equal: int option] (size env c) (Some stride));
  pf "%s: the terminal row closes to the total as one axis" label (single_axis_is env rv stride);
  p_empty (label ^ ": nothing is left pending") ~over:[ c; p ] pending

(* Case 1 (gh-ocannl-2690): [row_close_terminal_env] setup where [p] has [At_least_dim 2], so
   [close_dim_terminal] leaves [p] open at Stage6a/6b and Stage7's fixed-index prepass closes [p =
   2], turning [c] into [Dim (stride * 2)]. *)
let check_affine_at_least_dim ~round_up =
  Row.reset_transient ();
  let label = "affine At_least_dim" ^ if round_up then ", round-up" else ", exact" in
  let c = Row.get_var () and p = Row.get_var () in
  let rv = Row.get_row_var () in
  let total = make_total ~round_up c in
  let d_min = 2 in
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Dim_eq
          {
            d1 = Var c;
            d2 = Affine { stride; over = Var p; conv = None; stride_offset = 0 };
            origin;
          };
        Row.Dim_constr { d = Var p; constr = At_least_dim { d_min; sites = [] }; origin };
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      Row.empty_env
  in
  p_empty (label ^ ": Stage1 leaves nothing pending") ~over:[ c; p ] stored;
  let pending6a, env6a =
    Row.solve_inequalities ~stage:Stage6a [ Row.Terminal_row (false, open_row rv, origin) ] env
  in
  pf "%s: part stays open at Stage6a" label (Option.is_none (size env6a p));
  pf "%s: row stays open at Stage6a" label (Option.is_none (Row.get_row_from_env env6a rv));
  pf "%s: Terminal_row is kept at Stage6a" label (has_terminal_row rv pending6a);
  let pending6b, env6b = Row.solve_inequalities ~stage:Stage6b pending6a env6a in
  pf "%s: Terminal_row is kept at Stage6b" label (has_terminal_row rv pending6b);
  let pending7, env7 = Row.solve_inequalities ~stage:Stage7 pending6b env6b in
  let expected = stride * d_min in
  pf "%s: part closes to d_min at Stage7" label ([%equal: int option] (size env7 p) (Some d_min));
  pf "%s: counter closes to stride * d_min at Stage7" label
    ([%equal: int option] (size env7 c) (Some expected));
  pf "%s: terminal row closes to [stride * d_min] at Stage7" label (single_axis_is env7 rv expected);
  p_empty (label ^ ": nothing is left pending at Stage7") ~over:[ c; p ] pending7

(* Case 2: same stale-[Strided_var] path through [Shape_row] ([process_shape_row]). *)
let check_shape_row_affine_at_least_dim ~round_up =
  Row.reset_transient ();
  let label = "Shape_row affine At_least_dim" ^ if round_up then ", round-up" else ", exact" in
  let c = Row.get_var () and p = Row.get_var () in
  let rv = Row.get_row_var () in
  let total = make_total ~round_up c in
  let d_min = 2 in
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Dim_eq
          {
            d1 = Var c;
            d2 = Affine { stride; over = Var p; conv = None; stride_offset = 0 };
            origin;
          };
        Row.Dim_constr { d = Var p; constr = At_least_dim { d_min; sites = [] }; origin };
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      Row.empty_env
  in
  p_empty (label ^ ": Stage1 leaves nothing pending") ~over:[ c; p ] stored;
  let pending, env =
    Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ]
      [ Row.Shape_row (open_row rv, origin) ]
      env
  in
  let expected = stride * d_min in
  pf "%s: row closes to [stride * d_min] at Stage7" label (single_axis_is env rv expected);
  p_empty (label ^ ": nothing is left pending") ~over:[ c; p ] pending

(* Case 3: [Concat] composite counter stays open at Stage6a/6b and closes (if discardable) or
   refuses (if non-discardable) at Stage7. *)
let check_concat_composite ~discardable ~round_up =
  Row.reset_transient ();
  let label =
    (if discardable then "concat discardable" else "concat non-discardable")
    ^ if round_up then ", round-up" else ", exact"
  in
  let c = Row.get_var () and p = Row.get_var () in
  let rv = Row.get_row_var () in
  let total = make_total ~round_up c in
  let fixed_part = 2 in
  Row.add_concat_component p;
  let init_env =
    if discardable then
      Row.add_zero_permissions ~discardable_vars:(Set.add Row.dim_var_set_empty p) Row.empty_env
    else Row.empty_env
  in
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Dim_eq
          { d1 = Var c; d2 = Concat [ Var p; Row.get_default_dim ~d:fixed_part () ]; origin };
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      init_env
  in
  p_empty (label ^ ": Stage1 leaves nothing pending") ~over:[ c; p ] stored;
  let pending6a, env6a =
    Row.solve_inequalities ~stage:Stage6a [ Row.Terminal_row (false, open_row rv, origin) ] env
  in
  pf "%s: part stays open at Stage6a" label (Option.is_none (size env6a p));
  pf "%s: Terminal_row is kept at Stage6a" label (has_terminal_row rv pending6a);
  if discardable then (
    let pending7, env7 = Row.solve_closing_stages ~stages:[ Stage6b; Stage7 ] pending6a env6a in
    pf "%s: discardable part closes to 0 at Stage7" label
      ([%equal: int option] (size env7 p) (Some 0));
    pf "%s: counter closes to fixed part" label
      ([%equal: int option] (size env7 c) (Some fixed_part));
    pf "%s: terminal row closes to [fixed_part]" label (single_axis_is env7 rv fixed_part);
    p_empty (label ^ ": nothing is left pending") ~over:[ c; p ] pending7)
  else
    pf "%s: non-discardable concat part raises Shape_error at Stage7" label
      (raises_shape_error (fun () ->
           Row.solve_closing_stages ~stages:[ Stage6b; Stage7 ] pending6a env6a))

(* Case 4: [Affine] counter whose part [p] is deferred by a valid-window equality at Stage6a. Stage7
   hits the deferred-window [Rows_constr] handoff arm of the composite-parts branch; dropping
   [Terminal_row] on that handoff avoids duplicating [Rows_constr] across passes while closing once
   the window resolves. *)
let check_affine_deferred_window ~round_up =
  Row.reset_transient ();
  let label = "affine deferred window" ^ if round_up then ", round-up" else ", exact" in
  let c = Row.get_var () and p = Row.get_var () in
  let o = Row.get_var () and k = Row.get_var () in
  let rv = Row.get_row_var () in
  let total = make_total ~round_up c in
  let win_eq =
    Row.Dim_eq
      {
        d1 = Var p;
        d2 =
          Affine
            {
              stride = 2;
              over = Var o;
              conv = Some { dilation = 1; kernel = Var k; use_padding = false };
              stride_offset = 0;
            };
        origin;
      }
  in
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Dim_eq
          {
            d1 = Var c;
            d2 = Affine { stride; over = Var p; conv = None; stride_offset = 0 };
            origin;
          };
        win_eq;
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      Row.empty_env
  in
  let ok_shape : Row.t =
    { beg_dims = []; dims = [ Var o; Var k ]; bcast = Broadcastable; prov = Row.empty_provenance }
  in
  let pending6a, env6a =
    Row.solve_inequalities ~stage:Stage6a
      (Row.Terminal_row (false, open_row rv, origin) :: Row.Shape_row (ok_shape, origin) :: stored)
      env
  in
  pf "%s: part stays open at Stage6a" label (Option.is_none (size env6a p));
  pf "%s: Terminal_row is kept at Stage6a" label (has_terminal_row rv pending6a);
  let pending7, env7 = Row.solve_closing_stages ~stages:[ Stage6b; Stage7 ] pending6a env6a in
  pf "%s: part closes to 1 at Stage7" label ([%equal: int option] (size env7 p) (Some 1));
  pf "%s: counter closes to stride at Stage7" label
    ([%equal: int option] (size env7 c) (Some stride));
  pf "%s: terminal row closes to [stride] at Stage7" label (single_axis_is env7 rv stride);
  p_empty (label ^ ": nothing is left pending") ~over:[ c; p; o; k ] pending7

(* Case 4b: same valid-window deferral with no [Shape_row] closing [o]/[k], so Stage7 must reach its
   fixpoint across multiple passes and let [next_guess] unblock [p]. Without dropping [Terminal_row]
   on the Stage7 [Rows_constr] handoff, each pass would duplicate [Rows_constr] and livelock before
   reaching [at_fixpoint]. *)
let check_affine_deferred_window_next_guess ~round_up =
  Row.reset_transient ();
  let label = "affine deferred window next_guess" ^ if round_up then ", round-up" else ", exact" in
  let c = Row.get_var () and p = Row.get_var () in
  let o = Row.get_var () and k = Row.get_var () in
  let rv = Row.get_row_var () in
  let total = make_total ~round_up c in
  let win_eq =
    Row.Dim_eq
      {
        d1 = Var p;
        d2 =
          Affine
            {
              stride = 2;
              over = Var o;
              conv = Some { dilation = 1; kernel = Var k; use_padding = false };
              stride_offset = 0;
            };
        origin;
      }
  in
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Dim_eq
          {
            d1 = Var c;
            d2 = Affine { stride; over = Var p; conv = None; stride_offset = 0 };
            origin;
          };
        win_eq;
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      Row.empty_env
  in
  let pending6a, env6a =
    Row.solve_inequalities ~stage:Stage6a
      (Row.Terminal_row (false, open_row rv, origin) :: stored)
      env
  in
  pf "%s: part stays open at Stage6a" label (Option.is_none (size env6a p));
  pf "%s: Terminal_row is kept at Stage6a" label (has_terminal_row rv pending6a);
  let pending7, env7 = Row.solve_closing_stages ~stages:[ Stage6b; Stage7 ] pending6a env6a in
  pf "%s: part closes to 1 via next_guess at Stage7" label
    ([%equal: int option] (size env7 p) (Some 1));
  pf "%s: counter closes to stride at Stage7" label
    ([%equal: int option] (size env7 c) (Some stride));
  pf "%s: terminal row closes to [stride] at Stage7" label (single_axis_is env7 rv stride);
  p_all (label ^ ": only the open window Dim_eq remains pending") pending7 ~f:(function
    | Row.Dim_eq _ -> true
    | _ -> false)

(* Case 5: [Affine] counter whose part [p] is a parameter dimension ([is_in_param = true]). Keeping
   [Terminal_row] past Stage6a lets Stage7 refuse it instead of returning silently with empty
   [pending] and an open row. *)
let check_affine_param_part ~round_up =
  Row.reset_transient ();
  let label = "affine param part" ^ if round_up then ", round-up" else ", exact" in
  let c = Row.get_var () and p = Row.get_var () in
  let rv = Row.get_row_var () in
  let total = make_total ~round_up c in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Terminal_dim (true, Var p, origin);
        Row.Dim_eq
          {
            d1 = Var c;
            d2 = Affine { stride; over = Var p; conv = None; stride_offset = 0 };
            origin;
          };
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      Row.empty_env
  in
  let pending6a, env6a =
    Row.solve_inequalities ~stage:Stage6a [ Row.Terminal_row (false, open_row rv, origin) ] env
  in
  pf "%s: Terminal_row is kept at Stage6a" label (has_terminal_row rv pending6a);
  pf "%s: Stage7 refuses unresolved param part" label
    (raises_shape_error (fun () ->
         Row.solve_closing_stages ~stages:[ Stage6b; Stage7 ] pending6a env6a))

(* Case 6: genuinely underdetermined divisor list keeps [Terminal_row] pending at Stage7 so
   [Shape.refuse_unsolved] sees it rather than letting an open row variable escape. *)
let check_unclosable_divided_by () =
  Row.reset_transient ();
  let a = Row.get_var () and b = Row.get_var () in
  let rv = Row.get_row_var () in
  let total =
    Row.Total_elems { numerator = Num_elems 6; divided_by = [ a; b ]; keep_axis = false }
  in
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Rows_constr { r = One_row (open_row rv); constr = total; origin } ]
      Row.empty_env
  in
  p_empty "unclosable divided_by: Stage1 leaves nothing pending" ~over:[ a; b ] stored;
  let pending, env =
    Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ]
      [ Row.Terminal_row (false, open_row rv, origin) ]
      env
  in
  p "unclosable divided_by: row stays open at Stage7" (Option.is_none (Row.get_row_from_env env rv));
  p "unclosable divided_by: Terminal_row stays pending at Stage7" (has_terminal_row rv pending)

(* Case 7: [Row_eq]-emitting elimination on a parameter [Terminal_row] at Stage6a closes the row,
   marks its newly exposed dim as [is_in_param], and drops [Terminal_row]. *)
let check_exact_param_marks_dims () =
  Row.reset_transient ();
  let d = Row.get_var () in
  let rv = Row.get_row_var () in
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Rows_constr { r = One_row (open_row rv); constr = Exact [ Var d ]; origin } ]
      Row.empty_env
  in
  p_empty "exact param: Stage1 leaves nothing pending" ~over:[ d ] stored;
  let pending, env =
    Row.solve_inequalities ~stage:Stage6a [ Row.Terminal_row (true, open_row rv, origin) ] env
  in
  p "exact param: row closes to [Var d]"
    (match Row.get_row_from_env env rv with
    | Some { beg_dims = []; dims = [ Var d' ]; bcast = Broadcastable; _ } -> Row.equal_dim_var d d'
    | _ -> false);
  p "exact param: exposed dim is marked is_in_param"
    (match Row.find_dim_entry env d with
    | Some (Bounds_dim { is_in_param = true; _ }) -> true
    | _ -> false);
  p_empty "exact param: nothing is left pending" ~over:[ d ] pending

(* Case 8 (local Codex review): a rank-refuted GLB with trailing flank [3] and a round-up
   [Strided_var] whose counter is already solved to 1 at Stage1 (so substitution produces
   [Range_elems { lo = 1; hi = 4 }]). [refuted_flank] must accept the compatible flank [3] rather
   than falling back to the upper endpoint [4] and contradicting [3]. *)
let check_refuted_glb_solved_round_up () =
  Row.reset_transient ();
  let rv = Row.get_row_var () and rw = Row.get_row_var () in
  let c = Row.get_var () in
  let total =
    Row.Total_elems
      {
        numerator =
          Strided_var
            {
              coeff = Utils.safe_value "gh-ocannl-2690-refuted" 4;
              var = c;
              denom = 1;
              round_up = true;
            };
        divided_by = [];
        keep_axis = false;
      }
  in
  let glb_row : Row.t =
    {
      beg_dims = [];
      dims = [ Row.get_default_dim ~d:3 () ];
      bcast = Row_var rw;
      prov = Row.empty_provenance;
    }
  in
  let stored, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Row_ineq { res = open_row rw; opnd = open_row rv; origin };
        Row.Row_ineq { res = glb_row; opnd = open_row rv; origin };
        Row.Dim_eq { d1 = Var c; d2 = Row.get_default_dim ~d:1 (); origin };
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
      ]
      Row.empty_env
  in
  let pending, env =
    Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ]
      (Row.Terminal_row (false, open_row rv, origin)
      :: Row.Shape_row (open_row rw, origin)
      :: stored)
      env
  in
  p "refuted GLB solved round-up: row takes compatible trailing flank [3]" (single_axis_is env rv 3);
  p_empty "refuted GLB solved round-up: nothing is left pending" ~over:[ c ] pending

let () =
  List.iter [ Row.Stage6a; Stage6b; Stage7 ] ~f:(fun stage ->
      List.iter [ true; false ] ~f:(fun round_up ->
          Verdict.case
            (stage_name stage ^ if round_up then " round-up" else " exact")
            (fun () -> check ~stage ~round_up)));
  List.iter [ true; false ] ~f:(fun round_up ->
      let suffix = if round_up then " round-up" else " exact" in
      Verdict.case ("affine At_least_dim" ^ suffix) (fun () -> check_affine_at_least_dim ~round_up);
      Verdict.case ("Shape_row affine At_least_dim" ^ suffix) (fun () ->
          check_shape_row_affine_at_least_dim ~round_up);
      Verdict.case ("concat discardable" ^ suffix) (fun () ->
          check_concat_composite ~discardable:true ~round_up);
      Verdict.case ("concat non-discardable" ^ suffix) (fun () ->
          check_concat_composite ~discardable:false ~round_up);
      Verdict.case ("affine deferred window" ^ suffix) (fun () ->
          check_affine_deferred_window ~round_up);
      Verdict.case ("affine deferred window next_guess" ^ suffix) (fun () ->
          check_affine_deferred_window_next_guess ~round_up);
      Verdict.case ("affine param part" ^ suffix) (fun () -> check_affine_param_part ~round_up));
  Verdict.case "unclosable divided_by" check_unclosable_divided_by;
  Verdict.case "exact param marks dims" check_exact_param_marks_dims;
  Verdict.case "refuted GLB solved round-up" check_refuted_glb_solved_round_up
