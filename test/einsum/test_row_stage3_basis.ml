open! Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2949: Stage 3 defaults in [eliminate_row_constraint] ([site:55] and [site:56]) preserve
   a matching named basis through a pass-level fixpoint-release phase in [solve_inequalities].
   Boundary: the fixpoint-release gate covers [Rows_constr] only ([close_row_terminal] and
   [process_shape_row] pass [Allow_no_glb_default]).

   Exercises every case under both [unify_row] retry placements (normal retry-first and moved
   retry-last) as well as end-to-end [Row.Row_eq]: 1. Direct named-basis GLB ([beg_dims], trailing
   [dims], and inert size>1 [bcast_if_1]). 2. Transferred named-basis GLB (Case 9d with [6_rgb]). 3.
   Counterexample (a) from #2930: mixed unequal-rank bound ([x; 6_rgb] vs [x]) in both orientations,
   plus equal-rank ([x; 6_rgb] vs [x; y]) and direct unresolved leading axis ([x; 6_rgb] >= v alone,
   hitting [site:55]'s [pending_glb]). 4. Counterexample (b) from #2930: same-pass [Dim_ineq]
   solving [x = 6_rgb] alongside [v = v2]. 5. Counterexample (c) from #2930: factorable [Affine]
   axis in closed [beg_dims] GLB. 6. gh-ocannl-2180 livelock case: held unresolved variable bounds
   ([x] >= v, [y] >= v2) carried through Stage3..Stage7 under [Bounded_run.run]. 7. Release-boundary
   and owner-parity controls: held [Dim_size] ([Fallback_default]) spent before [site:55] releases;
   bare totals via standalone [Rows_constr], [Terminal_row], and Stage7 [Shape_row]; pre-installed
   [6_rgb] GLB on [Shape_row]; open [beg_dims]-only GLB boundary controls; conflicting named caps
   ([6_rgb] vs [6_xyz]) still refusing; mixed-split and nonempty-prefix suffix truncation; and all
   six [Terminal_row]/[Shape_row] owner-parity instances verifying identical behaviour to
   [origin/master]. *)

let origin : Row.constraint_origin list = []
let dim_default d = Row.get_default_dim ~d ()
let dim_rgb d = Row.get_dim ~d ~basis:"rgb" ()
let dim_xyz d = Row.get_dim ~d ~basis:"xyz" ()
let dim_bcast d = Row.get_bcast_dim ~d ()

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

let is_singleton_with_basis env v ~d ~basis =
  match Row.subst_row env (open_row v) with
  | { beg_dims = []; dims = [ Row.Dim { d = d'; basis = b; _ } ]; bcast = Broadcastable; _ } ->
      d' = d && String.equal b basis
  | _ -> false

(* Exercise both actual [unify_row] retry placements on fresh stores: - [`Retry_first]: [List.rev
   raw_jobs], the exact order [solve_inequalities] executes on master. - [`Retry_last]: only the
   one-row [Rows_constr] retry on [v2] moved after the forwarded constraints, keeping all other jobs
   in their relative order. *)
let run_both_retry_orders ~setup ~check =
  let run order =
    let env, v, v2, extra_before, extra_after, payload = setup () in
    let raw_jobs, env = Row.unify_row ~stage:Stage3 origin (open_row v, open_row v2) env in
    let normal_order = List.rev raw_jobs in
    let is_retry = function
      | Row.Rows_constr { r = One_row { beg_dims = []; dims = []; bcast = Row_var u; _ }; _ } ->
          Row.equal_row_var u v2
      | _ -> false
    in
    let is_fwd_ineq = function
      | Row.Row_ineq { opnd = { beg_dims = []; dims = []; bcast = Row_var u; _ }; _ } ->
          Row.equal_row_var u v2
      | _ -> false
    in
    let retries, others = List.partition_tf normal_order ~f:is_retry in
    let first_retry_idx = List.findi normal_order ~f:(fun _ c -> is_retry c) |> Option.map ~f:fst in
    let first_fwd_idx =
      List.findi normal_order ~f:(fun _ c -> is_fwd_ineq c) |> Option.map ~f:fst
    in
    let shape_ok =
      List.length retries = 1
      && match (first_retry_idx, first_fwd_idx) with Some ri, Some fi -> ri < fi | _ -> false
    in
    let jobs =
      match order with
      | `Retry_first -> extra_before @ normal_order @ extra_after
      | `Retry_last -> extra_before @ others @ retries @ extra_after
    in
    shape_ok && check jobs env v v2 payload
  in
  (run `Retry_first, run `Retry_last)

let () =
  (* 1. Direct named-basis GLBs at Stage 3 (beg_dims, dims, and inert size>1 bcast_if_1). *)
  let check_direct label res_row ~basis =
    let v2 = Row.get_row_var () in
    let _, env =
      Row.solve_inequalities ~stage:Stage1
        [ Row.Row_ineq { res = res_row; opnd = open_row v2; origin } ]
        Row.empty_env
    in
    let ok =
      match
        Row.solve_inequalities ~stage:Stage3
          [ Row.Rows_constr { r = One_row (open_row v2); constr = total_elems 6; origin } ]
          env
      with
      | [], env -> is_singleton_with_basis env v2 ~d:6 ~basis
      | _ | (exception Row.Shape_error _) -> false
    in
    p label ok
  in
  check_direct "direct Stage3 closed beg_dims=[6_rgb] closes v2 to [6(rgb)]"
    (closed_row ~beg_dims:[ dim_rgb 6 ] ())
    ~basis:"rgb";
  check_direct "direct Stage3 closed dims=[6_rgb] closes v2 to [6(rgb)]"
    (closed_row ~dims:[ dim_rgb 6 ] ())
    ~basis:"rgb";
  check_direct "direct Stage3 closed dims=[6_(bcast_if_1)] preserves inert bcast_if_1 basis"
    (closed_row ~dims:[ dim_bcast 6 ] ())
    ~basis:Row.bcast_if_1;

  (* 2. Transferred named-basis GLB (Case 9d with 6_rgb) under both retry orders and end-to-end. *)
  (let setup () =
     let v = Row.get_row_var () and v2 = Row.get_row_var () in
     let _, env =
       Row.solve_inequalities ~stage:Stage1
         [
           Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
           Row.Row_ineq { res = closed_row ~beg_dims:[ dim_rgb 6 ] (); opnd = open_row v; origin };
         ]
         Row.empty_env
     in
     (env, v, v2, [], [], ())
   in
   let check jobs env v v2 () =
     match Row.solve_inequalities ~stage:Stage3 jobs env with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:"rgb"
         && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
     | _ | (exception Row.Shape_error _) -> false
   in
   let retry_first, retry_last = run_both_retry_orders ~setup ~check in
   p "Case 9d with beg_dims=[6_rgb] preserves [6(rgb)] (retry-first)" retry_first;
   p "Case 9d with beg_dims=[6_rgb] preserves [6(rgb)] (retry-last)" retry_last;
   let env, v, v2, _, _, () = setup () in
   let e2e =
     match
       Row.solve_inequalities ~stage:Stage3
         [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
         env
     with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:"rgb"
         && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "Case 9d with beg_dims=[6_rgb] preserves [6(rgb)] (end-to-end Row_eq)" e2e);

  (* 3. Counterexample (a): unequal-rank mixed bound ([x; 6_rgb] vs [x]) in both orientations and
     both retry orders, plus confirmation that gh-ocannl-2984 keeps the shorter [x] GLB stored and
     holds the longer [x; 6_rgb] comparison. *)
  (let v2 = Row.get_row_var () and x = Row.get_var () in
   let held, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v2; origin };
         Row.Row_ineq
           { res = closed_row ~dims:[ Row.Var x; dim_rgb 6 ] (); opnd = open_row v2; origin };
       ]
       Row.empty_env
   in
   let stored_short_and_held_long =
     List.length held = 1
     &&
     match Row.find_row_entry env v2 with
     | Some
         (Bounds_row
            { glb = Some { beg_dims = []; dims = [ Row.Var u ]; bcast = Broadcastable; _ }; _ }) ->
         Row.equal_dim_var u x
     | _ -> false
   in
   p "unequal-rank closed bounds ([x], [x; 6_rgb]) keep stored [x] and hold [x; 6_rgb]"
     stored_short_and_held_long);

  List.iter
    [
      (`Long_on_v, "long [x; 6_rgb] on v, short [x] on v2");
      (`Long_on_v2, "short [x] on v, long [x; 6_rgb] on v2");
    ]
    ~f:(fun (orient, desc) ->
      let setup () =
        let v = Row.get_row_var () and v2 = Row.get_row_var () and x = Row.get_var () in
        let b_v, b_v2 =
          match orient with
          | `Long_on_v ->
              (closed_row ~dims:[ Row.Var x; dim_rgb 6 ] (), closed_row ~dims:[ Row.Var x ] ())
          | `Long_on_v2 ->
              (closed_row ~dims:[ Row.Var x ] (), closed_row ~dims:[ Row.Var x; dim_rgb 6 ] ())
        in
        let _, env =
          Row.solve_inequalities ~stage:Stage1
            [
              Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
              Row.Row_ineq { res = b_v; opnd = open_row v; origin };
              Row.Row_ineq { res = b_v2; opnd = open_row v2; origin };
            ]
            Row.empty_env
        in
        (env, v, v2, [], [], x)
      in
      let check jobs env v v2 x =
        match Row.solve_inequalities ~stage:Stage3 jobs env with
        | [], env ->
            is_singleton_with_basis env v ~d:6 ~basis:"rgb"
            && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
            && String.equal (dim_str env x) "6(rgb)"
        | _ | (exception Row.Shape_error _) -> false
      in
      let retry_first, retry_last = run_both_retry_orders ~setup ~check in
      pf "Counterexample (a) (%s) -> [6(rgb)], x=6(rgb) (retry-first)" desc retry_first;
      pf "Counterexample (a) (%s) -> [6(rgb)], x=6(rgb) (retry-last)" desc retry_last;
      let env, v, v2, _, _, x = setup () in
      let e2e =
        match
          Row.solve_inequalities ~stage:Stage3
            [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
            env
        with
        | [], env ->
            is_singleton_with_basis env v ~d:6 ~basis:"rgb"
            && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
            && String.equal (dim_str env x) "6(rgb)"
        | _ | (exception Row.Shape_error _) -> false
      in
      pf "Counterexample (a) (%s) -> [6(rgb)], x=6(rgb) (end-to-end Row_eq)" desc e2e);

  (* Direct unresolved-leading-axis GLB ([x; 6_rgb] >= v alone) and equal-rank join ([x; 6_rgb] vs
     [x; y]): both hit [site:55] with [pending_glb = Some [x; 6_rgb]]. *)
  (let v = Row.get_row_var () and x = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq
           { res = closed_row ~dims:[ Row.Var x; dim_rgb 6 ] (); opnd = open_row v; origin };
       ]
       Row.empty_env
   in
   let ok =
     match
       Row.solve_inequalities ~stage:Stage3
         [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
         env
     with
     | [], env -> is_singleton_with_basis env v ~d:6 ~basis:"rgb"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "direct site:55 unresolved-leading GLB [x; 6_rgb] preserves [6(rgb)]" ok);

  (let setup () =
     let v = Row.get_row_var ()
     and v2 = Row.get_row_var ()
     and x = Row.get_var ()
     and y = Row.get_var () in
     let _, env =
       Row.solve_inequalities ~stage:Stage1
         [
           Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
           Row.Row_ineq
             { res = closed_row ~dims:[ Row.Var x; dim_rgb 6 ] (); opnd = open_row v; origin };
           Row.Row_ineq
             { res = closed_row ~dims:[ Row.Var x; Row.Var y ] (); opnd = open_row v2; origin };
         ]
         Row.empty_env
     in
     (env, v, v2, [], [], y)
   in
   let check jobs env v v2 y =
     match Row.solve_inequalities ~stage:Stage3 jobs env with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:"rgb"
         && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
         && String.equal (dim_str env y) "6(rgb)"
     | _ | (exception Row.Shape_error _) -> false
   in
   let retry_first, retry_last = run_both_retry_orders ~setup ~check in
   p "equal-rank mixed bound ([x; 6_rgb] vs [x; y]) -> [6(rgb)], y=6(rgb) (retry-first)" retry_first;
   p "equal-rank mixed bound ([x; 6_rgb] vs [x; y]) -> [6(rgb)], y=6(rgb) (retry-last)" retry_last);

  (* 4. Counterexample (b): Dim_ineq solving x = 6_rgb earlier in the same Stage3 pass as v = v2. *)
  (let setup () =
     let v = Row.get_row_var () and v2 = Row.get_row_var () and x = Row.get_var () in
     let _, env =
       Row.solve_inequalities ~stage:Stage1
         [
           Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
           Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v; origin };
         ]
         Row.empty_env
     in
     let dim_eq = [ Row.Dim_eq { d1 = Row.Var x; d2 = dim_rgb 6; origin } ] in
     (env, v, v2, dim_eq, [], x)
   in
   let check jobs env v v2 x =
     match Row.solve_inequalities ~stage:Stage3 jobs env with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:"rgb"
         && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
         && String.equal (dim_str env x) "6(rgb)"
     | _ | (exception Row.Shape_error _) -> false
   in
   let retry_first, retry_last = run_both_retry_orders ~setup ~check in
   p "Counterexample (b) same-pass x=6_rgb -> [6(rgb)] (retry-first)" retry_first;
   p "Counterexample (b) same-pass x=6_rgb -> [6(rgb)] (retry-last)" retry_last;
   List.iter
     [ (true, "Dim_ineq before Row_eq"); (false, "Row_eq before Dim_ineq") ]
     ~f:(fun (dim_first, desc) ->
       let v = Row.get_row_var () and v2 = Row.get_row_var () and x = Row.get_var () in
       let _, env =
         Row.solve_inequalities ~stage:Stage1
           [
             Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
             Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v; origin };
           ]
           Row.empty_env
       in
       let dineq =
         Row.Dim_ineq { res = Row.Var x; opnd = dim_rgb 6; from_ = Sexp.List []; origin }
       in
       let req = Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } in
       let step = if dim_first then [ dineq; req ] else [ req; dineq ] in
       let ok =
         match Row.solve_inequalities ~stage:Stage3 step env with
         | [], env ->
             is_singleton_with_basis env v ~d:6 ~basis:"rgb"
             && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
             && String.equal (dim_str env x) "6(rgb)"
         | _ | (exception Row.Shape_error _) -> false
       in
       pf "Counterexample (b) end-to-end (%s) -> [6(rgb)], x=6(rgb)" desc ok));

  (* 5. Counterexample (c): factorable Affine axis in a closed beg_dims GLB. *)
  (let setup () =
     let v = Row.get_row_var () and v2 = Row.get_row_var () in
     let affine_axis =
       Row.Affine { stride = 2; over = dim_default 2; conv = None; stride_offset = 0 }
     in
     let _, env =
       Row.solve_inequalities ~stage:Stage1
         [
           Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
           Row.Row_ineq
             { res = closed_row ~beg_dims:[ affine_axis; dim_rgb 6 ] (); opnd = open_row v; origin };
         ]
         Row.empty_env
     in
     (env, v, v2, [], [], ())
   in
   let check jobs env v v2 () =
     match Row.solve_inequalities ~stage:Stage3 jobs env with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:"rgb"
         && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
     | _ | (exception Row.Shape_error _) -> false
   in
   let retry_first, retry_last = run_both_retry_orders ~setup ~check in
   p "Counterexample (c) factorable Affine + 6_rgb in closed beg_dims -> [6(rgb)] (retry-first)"
     retry_first;
   p "Counterexample (c) factorable Affine + 6_rgb in closed beg_dims -> [6(rgb)] (retry-last)"
     retry_last;
   let env, v, v2, _, _, () = setup () in
   let e2e =
     match
       Row.solve_inequalities ~stage:Stage3
         [ Row.Row_eq { r1 = open_row v; r2 = open_row v2; origin } ]
         env
     with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:"rgb"
         && is_singleton_with_basis env v2 ~d:6 ~basis:"rgb"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "Counterexample (c) factorable Affine + 6_rgb in closed beg_dims -> [6(rgb)] (end-to-end)" e2e);

  (* 6. gh-ocannl-2180 livelock case: held unresolved variable bounds ([x] >= v, [y] >= v2)
     terminate under Bounded_run and solve v=v2=[6(default)], x=y=6(default) through Stage7 under
     both retry orders. *)
  (let setup () =
     let v = Row.get_row_var ()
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
     (env, v, v2, [], [], (x, y))
   in
   let check jobs env v v2 (x, y) =
     Bounded_run.run "gh-ocannl-2180 two-consumer transfer" (fun () ->
         match
           let pending, env = Row.solve_inequalities ~stage:Stage3 jobs env in
           List.fold [ Row.Stage4; Stage5; Stage6a; Stage6b; Stage7 ] ~init:(pending, env)
             ~f:(fun (pending, env) stage -> Row.solve_inequalities ~stage pending env)
         with
         | [], env ->
             is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
             && is_singleton_with_basis env v2 ~d:6 ~basis:Row.default_basis
             && String.equal (dim_str env x) "6(default)"
             && String.equal (dim_str env y) "6(default)"
         | _ | (exception Row.Shape_error _) -> false)
   in
   let retry_first, retry_last = run_both_retry_orders ~setup ~check in
   p
     "gh-ocannl-2180 two-consumer transfer ([x]>=v, [y]>=v2) terminates -> [6(default)] \
      (retry-first)"
     retry_first;
   p
     "gh-ocannl-2180 two-consumer transfer ([x]>=v, [y]>=v2) terminates -> [6(default)] \
      (retry-last)"
     retry_last);

  (* 7a. Release-order control: held Dim_size (Fallback_default) must run before site:55 releases,
     so x resolves to 6_rgb from its dim GLB before the row total closes. *)
  (let v = Row.get_row_var () and x = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v; origin };
         Row.Dim_ineq { res = dim_rgb 6; opnd = Row.Var x; from_ = Sexp.List []; origin };
       ]
       Row.empty_env
   in
   let ok =
     match
       Row.solve_inequalities ~stage:Stage3
         [
           Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
           Row.Dim_size { dim = Row.Var x; size = 6; fallback = Fallback_default; origin };
         ]
         env
     with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:"rgb" && String.equal (dim_str env x) "6(rgb)"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "held Dim_size (Fallback_default) solves [x] to 6_rgb before site:55 releases" ok);

  (* 7b. Bare totals without bounds close at Stage3 through all three owners: standalone
     Rows_constr, Terminal_row, and Shape_row (plus Stage7 Shape_row). *)
  (let v = Row.get_row_var () in
   let ok =
     match
       Row.solve_inequalities ~stage:Stage3
         [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
         Row.empty_env
     with
     | [], env -> is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
     | _ | (exception Row.Shape_error _) -> false
   in
   p "bare standalone Rows_constr Total_elems 6 closes at Stage3 to [6(default)]" ok);

  (let v = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       Row.empty_env
   in
   let ok =
     match
       Row.solve_inequalities ~stage:Stage3 [ Row.Terminal_row (false, open_row v, origin) ] env
     with
     | [], env -> is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
     | _ | (exception Row.Shape_error _) -> false
   in
   p "bare stored Terminal_row Total_elems 6 closes at Stage3 to [6(default)]" ok);

  (* Shape_row with an already-installed [6_rgb] GLB still preserves the named basis via site:56; a
     bare Stage7 Shape_row closes to [6(default)] directly. *)
  (let v = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
         Row.Row_ineq { res = closed_row ~dims:[ dim_rgb 6 ] (); opnd = open_row v; origin };
       ]
       Row.empty_env
   in
   let ok =
     match Row.solve_inequalities ~stage:Stage6a [ Row.Shape_row (open_row v, origin) ] env with
     | [], env -> is_singleton_with_basis env v ~d:6 ~basis:"rgb"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "Stage6a Shape_row with Total_elems 6 + pre-installed [6_rgb] GLB closes to [6(rgb)]" ok);

  (let v = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       Row.empty_env
   in
   let ok =
     match Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (open_row v, origin) ] env with
     | [], env -> is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
     | _ | (exception Row.Shape_error _) -> false
   in
   p "Stage7 bare Shape_row with Total_elems 6 closes to [6(default)]" ok);

  (* 7c. Boundary controls: open beg_dims-only GLBs do not transfer leading basis across an open
     middle, and incompatible named caps still refuse rather than suppressing a basis conflict. *)
  (let v = Row.get_row_var () and u = Row.get_row_var () and x = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Row_ineq { res = open_row ~beg_dims:[ dim_rgb 6 ] u; opnd = open_row v; origin } ]
       Row.empty_env
   in
   let _, env =
     Row.solve_inequalities ~stage:Stage3
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       env
   in
   p "open beg_dims=[6_rgb] GLB leaves v open at Stage3"
     (String.equal (row_dims_str env v) "unsolved");
   let v3 = Row.get_row_var () and u3 = Row.get_row_var () in
   let _, env3 =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Row_ineq
           { res = open_row ~beg_dims:[ Row.Var x; dim_rgb 6 ] u3; opnd = open_row v3; origin };
       ]
       Row.empty_env
   in
   let _, env3 =
     Row.solve_inequalities ~stage:Stage3
       [ Row.Rows_constr { r = One_row (open_row v3); constr = total_elems 6; origin } ]
       env3
   in
   p "open beg_dims=[x; 6_rgb] GLB does not copy leading rgb across open middle"
     (is_singleton_with_basis env3 v3 ~d:6 ~basis:Row.default_basis));

  (let v = Row.get_row_var () and x = Row.get_var () and y = Row.get_var () in
   let refused =
     match
       let pending, env =
         Row.solve_inequalities ~stage:Stage1
           [
             Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v; origin };
             Row.Row_ineq
               { res = closed_row ~dims:[ Row.Var x; dim_rgb 6 ] (); opnd = open_row v; origin };
             Row.Row_ineq
               { res = closed_row ~dims:[ Row.Var y; dim_xyz 6 ] (); opnd = open_row v; origin };
           ]
           Row.empty_env
       in
       Row.solve_inequalities ~stage:Stage3
         (pending @ [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ])
         env
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "conflicting held named caps ([x; 6_rgb] and [y; 6_xyz]) still refuse" refused);

  (* 7d. Mixed-split closed bounds (closing_flanks = (0, 0)): Stage3 total followed by beg_dims=[6]
     and dims=[6] (default and rgb, plus unresolved [x] and genuine rank-0 control). *)
  List.iter
    [ (dim_default 6, Row.default_basis, "default"); (dim_rgb 6, "rgb", "rgb") ]
    ~f:(fun (d6, basis, bname) ->
      List.iter
        [ (true, "total-first"); (false, "bounds-first") ]
        ~f:(fun (total_first, order_desc) ->
          let v = Row.get_row_var () in
          let total =
            Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin }
          in
          let bounds =
            [
              Row.Row_ineq { res = closed_row ~beg_dims:[ d6 ] (); opnd = open_row v; origin };
              Row.Row_ineq { res = closed_row ~dims:[ d6 ] (); opnd = open_row v; origin };
            ]
          in
          let jobs = if total_first then total :: bounds else bounds @ [ total ] in
          let ok =
            match Row.solve_inequalities ~stage:Stage3 jobs Row.empty_env with
            | [], env -> is_singleton_with_basis env v ~d:6 ~basis
            | _ | (exception Row.Shape_error _) -> false
          in
          pf "mixed-split closed bounds (beg=[6_%s], dims=[6_%s], %s) -> [6(%s)]" bname bname
            order_desc basis ok));

  (let v = Row.get_row_var () and x = Row.get_var () in
   let ok =
     match
       Row.solve_inequalities ~stage:Stage3
         [
           Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
           Row.Row_ineq { res = closed_row ~beg_dims:[ Row.Var x ] (); opnd = open_row v; origin };
           Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v; origin };
         ]
         Row.empty_env
     with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
         && String.equal (dim_str env x) "6(default)"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "mixed-split unresolved closed bounds (beg=[x], dims=[x]) -> [6(default)], x=6(default)" ok);

  let v = Row.get_row_var () in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Row_ineq { res = closed_row (); opnd = open_row v; origin } ]
      Row.empty_env
  in
  let _, env =
    Row.solve_inequalities ~stage:Stage3
      [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
      env
  in
  p "genuine rank-0 closed GLB [] does not take mixed-split fallback at Stage3"
    (String.equal (row_dims_str env v) "unsolved");

  (* 7e. Nonempty retained prefix after suffix truncation (closing_flanks = (1, 0)): a singleton
     emitted into dims must match the full flat closed bound's last axis, never the truncated
     prefix. Exercise each case in both total-first and bounds-first arrival orders. *)
  List.iter
    [ (true, "total-first"); (false, "bounds-first") ]
    ~f:(fun (total_first, order_desc) ->
      let run_two_bounds b1 b2 =
        let v = Row.get_row_var () in
        let total = Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } in
        let bounds =
          [
            Row.Row_ineq { res = b1; opnd = open_row v; origin };
            Row.Row_ineq { res = b2; opnd = open_row v; origin };
          ]
        in
        let jobs = if total_first then total :: bounds else bounds @ [ total ] in
        (v, Row.solve_inequalities ~stage:Stage3 jobs Row.empty_env)
      in
      let ok1 =
        match
          run_two_bounds
            (closed_row ~beg_dims:[ dim_rgb 6; dim_default 6 ] ())
            (closed_row ~beg_dims:[ dim_rgb 6 ] ~dims:[ dim_default 6 ] ())
        with
        | v, ([], env) -> is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
        | _ | (exception Row.Shape_error _) -> false
      in
      pf "truncated prefix ([6_rgb; 6_default]<>[] & [6_rgb]<>[6_default], %s) -> [6(default)]"
        order_desc ok1;
      let ok2 =
        match
          run_two_bounds
            (closed_row ~beg_dims:[ dim_default 2; dim_rgb 6 ] ())
            (closed_row ~beg_dims:[ dim_default 2 ] ~dims:[ dim_rgb 6 ] ())
        with
        | v, ([], env) -> is_singleton_with_basis env v ~d:6 ~basis:"rgb"
        | _ | (exception Row.Shape_error _) -> false
      in
      pf "truncated prefix ([2; 6_rgb]<>[] & [2]<>[6_rgb], %s) -> [6(rgb)]" order_desc ok2;
      let x = Row.get_var () in
      let ok3 =
        match
          run_two_bounds
            (closed_row ~beg_dims:[ Row.Var x; dim_rgb 6 ] ())
            (closed_row ~beg_dims:[ Row.Var x ] ~dims:[ dim_rgb 6 ] ())
        with
        | v, ([], env) -> is_singleton_with_basis env v ~d:6 ~basis:"rgb"
        | _ | (exception Row.Shape_error _) -> false
      in
      pf "truncated prefix ([x; 6_rgb]<>[] & [x]<>[6_rgb], %s) -> [6(rgb)]" order_desc ok3);

  (* 7f. Owner-parity controls from gh-ocannl-2949, with 4a and 4b agreeing (gh-ocannl-3002). 1.
     close_row_terminal + wider concrete GLB [2; 6_default] queued after Terminal_row. 2.
     close_row_terminal + pre-installed compatible full GLB [1; 6_rgb] + Row_eq(v, [1; 6_rgb]). 3.
     close_row_terminal + truncated unresolved mixed-split [x]<>[] & []<>[x] (both queued and
     pre-installed). 4. process_shape_row + mixed-split closed [6_default]<>[] & []<>[6_default]
     (both queued and pre-installed). 5. process_shape_row empty-GLB shortcut on unrelated totals
     with pre-installed [6]<>[] & []<>[6] (Num_elems 1 keep_axis=true, Num_elems 6 / [x],
     Range_elems { lo = 1; hi = 4 }). 6. process_shape_row + unresolved [x] GLB queued after
     Shape_row (Stage6a..Stage7). *)
  (let v = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       Row.empty_env
   in
   let ok =
     match
       Row.solve_inequalities ~stage:Stage3
         [
           Row.Terminal_row (false, open_row v, origin);
           Row.Row_ineq
             {
               res = closed_row ~dims:[ dim_default 2; dim_default 6 ] ();
               opnd = open_row v;
               origin;
             };
         ]
         env
     with
     | [], env -> is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
     | _ | (exception Row.Shape_error _) -> false
   in
   p "owner parity 1/6: Stage3 Terminal_row + queued [2; 6_default] -> [6(default)]" ok);

  (let v = Row.get_row_var () in
   let glb_row = closed_row ~dims:[ dim_default 1; dim_rgb 6 ] () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin };
         Row.Row_ineq { res = glb_row; opnd = open_row v; origin };
       ]
       Row.empty_env
   in
   let ok =
     match
       Row.solve_inequalities ~stage:Stage3
         [
           Row.Terminal_row (false, open_row v, origin);
           Row.Row_eq { r1 = open_row v; r2 = glb_row; origin };
         ]
         env
     with
     | [], env -> String.equal (row_dims_str env v) "[1(default); 6(rgb)]"
     | _ | (exception Row.Shape_error _) -> false
   in
   p
     "owner parity 2/6: Stage3 Terminal_row + pre-installed [1; 6_rgb] + Row_eq -> [1(default); \
      6(rgb)]"
     ok);

  (let v = Row.get_row_var () and x = Row.get_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       Row.empty_env
   in
   let ok_queued =
     match
       Row.solve_inequalities ~stage:Stage3
         [
           Row.Terminal_row (false, open_row v, origin);
           Row.Row_ineq { res = closed_row ~beg_dims:[ Row.Var x ] (); opnd = open_row v; origin };
           Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v; origin };
         ]
         env
     with
     | [], env ->
         is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
         && String.equal (dim_str env x) "6(default)"
     | _ | (exception Row.Shape_error _) -> false
   in
   p
     "owner parity 3a/6: Stage3 Terminal_row + queued [x]<>[] & []<>[x] -> [6(default)], \
      x=6(default)"
     ok_queued;
   let v2 = Row.get_row_var () and x2 = Row.get_var () in
   let _, env2 =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v2); constr = total_elems 6; origin };
         Row.Row_ineq { res = closed_row ~beg_dims:[ Row.Var x2 ] (); opnd = open_row v2; origin };
         Row.Row_ineq { res = closed_row ~dims:[ Row.Var x2 ] (); opnd = open_row v2; origin };
       ]
       Row.empty_env
   in
   let refused_pre =
     match
       Row.solve_inequalities ~stage:Stage3 [ Row.Terminal_row (false, open_row v2, origin) ] env2
     with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "owner parity 3b/6: Stage3 Terminal_row + pre-installed [x]<>[] & []<>[x] refuses" refused_pre);

  (let v = Row.get_row_var () in
   let _, env =
     Row.solve_inequalities ~stage:Stage1
       [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
       Row.empty_env
   in
   let ok_queued =
     match
       Row.solve_inequalities ~stage:Stage6a
         [
           Row.Shape_row (open_row v, origin);
           Row.Row_ineq
             { res = closed_row ~beg_dims:[ dim_default 6 ] (); opnd = open_row v; origin };
           Row.Row_ineq { res = closed_row ~dims:[ dim_default 6 ] (); opnd = open_row v; origin };
         ]
         env
     with
     | [], env -> is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
     | _ | (exception Row.Shape_error _) -> false
   in
   p "owner parity 4a/6: Stage6a Shape_row + queued [6]<>[] & []<>[6] -> [6(default)]" ok_queued;
   let v2 = Row.get_row_var () in
   let _, env2 =
     Row.solve_inequalities ~stage:Stage1
       [
         Row.Rows_constr { r = One_row (open_row v2); constr = total_elems 6; origin };
         Row.Row_ineq
           { res = closed_row ~beg_dims:[ dim_default 6 ] (); opnd = open_row v2; origin };
         Row.Row_ineq { res = closed_row ~dims:[ dim_default 6 ] (); opnd = open_row v2; origin };
       ]
       Row.empty_env
   in
   let ok_pre =
     match Row.solve_inequalities ~stage:Stage6a [ Row.Shape_row (open_row v2, origin) ] env2 with
     | [], env -> is_singleton_with_basis env v2 ~d:6 ~basis:Row.default_basis
     | _ | (exception Row.Shape_error _) -> false
   in
   p "owner parity 4b/6: Stage6a Shape_row + pre-installed [6]<>[] & []<>[6] -> [6(default)]" ok_pre);

  (let run_mixed_empty_shortcut ?(axis = dim_default 6) constr =
     let v = Row.get_row_var () in
     let _, env =
       Row.solve_inequalities ~stage:Stage1
         [
           Row.Rows_constr { r = One_row (open_row v); constr; origin };
           Row.Row_ineq { res = closed_row ~beg_dims:[ axis ] (); opnd = open_row v; origin };
           Row.Row_ineq { res = closed_row ~dims:[ axis ] (); opnd = open_row v; origin };
         ]
         Row.empty_env
     in
     (v, Row.solve_inequalities ~stage:Stage6a [ Row.Shape_row (open_row v, origin) ] env)
   in
   let x = Row.get_var () in
   let solved =
     match run_mixed_empty_shortcut ~axis:(Row.Var x) (total_elems 6) with
     | v, ([], env) ->
         is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
         && String.equal (dim_str env x) "6(default)"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "Stage6a Shape_row + pre-installed [x]<>[] & []<>[x] -> [6(default)], x=6(default)" solved;
   let refused =
     match run_mixed_empty_shortcut (total_elems 5) with
     | exception Row.Shape_error _ -> true
     | _ -> false
   in
   p "Stage6a Shape_row + pre-installed [6]<>[] & []<>[6] refuses total 5" refused;
   let ok_5a =
     match
       run_mixed_empty_shortcut
         (Row.Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = true })
     with
     | v, ([], env) -> String.equal (row_dims_str env v) "[]"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "owner parity 5a/6: Stage6a Shape_row + [6]<>[] & []<>[6] with Num_elems 1 (keep_axis) -> []"
     ok_5a;
   let x = Row.get_var () in
   let ok_5b =
     match
       run_mixed_empty_shortcut
         (Row.Total_elems { numerator = Num_elems 6; divided_by = [ x ]; keep_axis = false })
     with
     | v, ([], env) ->
         String.equal (row_dims_str env v) "[]" && String.equal (dim_str env x) "6(default)"
     | _ | (exception Row.Shape_error _) -> false
   in
   p
     "owner parity 5b/6: Stage6a Shape_row + [6]<>[] & []<>[6] with Num_elems 6 / [x] -> [], \
      x=6(default)"
     ok_5b;
   let ok_5c =
     match
       run_mixed_empty_shortcut
         (Row.Total_elems
            { numerator = Range_elems { lo = 1; hi = 4 }; divided_by = []; keep_axis = false })
     with
     | v, ([], env) -> String.equal (row_dims_str env v) "[]"
     | _ | (exception Row.Shape_error _) -> false
   in
   p "owner parity 5c/6: Stage6a Shape_row + [6]<>[] & []<>[6] with Range_elems [1..4] -> []" ok_5c);

  let v = Row.get_row_var () and x = Row.get_var () in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Rows_constr { r = One_row (open_row v); constr = total_elems 6; origin } ]
      Row.empty_env
  in
  let ok =
    match
      let pending, env =
        Row.solve_inequalities ~stage:Stage6a
          [
            Row.Shape_row (open_row v, origin);
            Row.Row_ineq { res = closed_row ~dims:[ Row.Var x ] (); opnd = open_row v; origin };
          ]
          env
      in
      List.fold [ Row.Stage6b; Stage7 ] ~init:(pending, env) ~f:(fun (pending, env) stage ->
          Row.solve_inequalities ~stage pending env)
    with
    | [], env ->
        is_singleton_with_basis env v ~d:6 ~basis:Row.default_basis
        && String.equal (dim_str env x) "6(default)"
    | _ | (exception Row.Shape_error _) -> false
  in
  p "owner parity 6/6: Stage6a..Stage7 Shape_row + queued [x] -> [6(default)], x=6(default)" ok
