open! Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2949: Stage 3 defaults in [eliminate_row_constraint] ([site:55] and [site:56]) preserve
   a matching named basis through a pass-level fixpoint-release phase in [solve_inequalities]. The
   same release protects fixed totals in [Terminal_row] and [Shape_row], including the unbounded
   [keep_axis] preference (gh-ocannl-3001). Ranges keep their arrival-dependent closure.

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
   six [Terminal_row]/[Shape_row] cases, including the range boundary in 5c. *)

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

  (* 7f. gh-ocannl-3001: only the arrival of the bounds differs. Each leg must solve the expected
     row (including basis and rank), any observed factor, and leave no residue. *)
  let parity ?(after = []) ?(constr = fun _ -> total_elems 6) ?(equate = false) ?factor owner label
      bounds expected =
    List.iter [ `Queued; `Installed ] ~f:(fun order ->
        let v = Row.get_row_var () and x = Row.get_var () in
        let r = open_row v in
        let terminal = Row.Terminal_row (false, r, origin) and shape = Row.Shape_row (r, origin) in
        let stage, owners =
          match owner with
          | `Terminal -> (Row.Stage3, [ terminal ])
          | `Shape -> (Row.Stage6a, [ shape ])
          | `Unit -> (Row.Stage5, [ terminal; shape ])
        in
        let caps = bounds x in
        let jobs = List.map caps ~f:(fun res -> Row.Row_ineq { res; opnd = r; origin }) in
        let installed, queued =
          match order with `Queued -> ([], jobs) | `Installed -> (jobs, [])
        in
        let eqs = if equate then [ Row.Row_eq { r1 = r; r2 = List.hd_exn caps; origin } ] else [] in
        let run () =
          let pending, env =
            Row.solve_inequalities ~stage:Stage1
              (Row.Rows_constr { r = One_row r; constr = constr x; origin } :: installed)
              Row.empty_env
          in
          List.fold after
            ~init:(Row.solve_inequalities ~stage (owners @ queued @ eqs @ pending) env)
            ~f:(fun (pending, env) stage -> Row.solve_inequalities ~stage pending env)
        in
        let ok =
          match run () with
          | [], env ->
              String.equal (row_dims_str env v) expected
              && Option.for_all factor ~f:(String.equal (dim_str env x))
          | _ | (exception Row.Shape_error _) -> false
        in
        pf "owner parity %s (%s) -> %s%s" label
          (match order with `Queued -> "queued" | `Installed -> "installed")
          expected
          (Option.value_map factor ~default:"" ~f:(fun d -> ", x=" ^ d))
          ok)
  in
  let full dims _ = [ closed_row ~dims () ] in
  let mixed d = [ closed_row ~beg_dims:[ d ] (); closed_row ~dims:[ d ] () ] in
  let mixed_six _ = mixed (dim_default 6) in
  let mixed_var x = mixed (Row.Var x) in
  let six = "[6(default)]" in
  parity `Terminal "1 Terminal_row [2; 6]" (full [ dim_default 2; dim_default 6 ]) six;
  parity `Terminal "1 Terminal_row [2; x; 6]"
    (fun x -> full [ dim_default 2; Row.Var x; dim_default 6 ] x)
    six;
  let unknown_tail_cap x = closed_row ~dims:[ dim_default 2; Row.Var x ] () in
  let unknown_tail x = [ unknown_tail_cap x ] in
  parity `Terminal "1 Terminal_row [2; x] total 6" unknown_tail "[2(default); 3(default)]";
  parity ~factor:"6(default)" `Shape "1 Shape_row [2; x] total 6" unknown_tail six;
  (* gh-ocannl-3051: Stage4 can commit the singleton before a later equality fixes the rank. *)
  let step stage jobs (pending, env) = Row.solve_inequalities ~stage (jobs @ pending) env in
  let shape_with_equality ~early =
    let v = Row.get_row_var () and x = Row.get_var () in
    let r = open_row v in
    let total = Row.Rows_constr { r = One_row r; constr = total_elems 6; origin } in
    let cap = Row.Row_ineq { res = unknown_tail_cap x; opnd = r; origin } in
    let r2 = closed_row ~dims:[ dim_default 2; dim_default 3 ] () in
    let eq = Row.Row_eq { r1 = r; r2; origin } in
    let initial = step Stage1 [ total; cap ] ([], Row.empty_env) in
    let before = if early then step Stage3 [ eq ] initial else initial in
    let shape = Row.Shape_row (Row.subst_row (snd before) r, origin) in
    (v, eq, step Stage4 [ shape ] before)
  in
  p "total 6 under [2; x], Stage3 equality before Shape_row keeps [2; 3]"
    (match
       let v, _, (pending, env) = shape_with_equality ~early:true in
       (v, Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env)
     with
    | v, ([], env) -> String.equal (row_dims_str env v) "[2(default); 3(default)]"
    | _ | (exception Row.Shape_error _) -> false);
  p "total 6 under [2; x], Stage4 Shape_row takes [6] and Stage5 refuses [2; 3]"
    (match shape_with_equality ~early:false with
    | exception Row.Shape_error _ -> false
    | v, eq, after -> (
        is_singleton_with_basis (snd after) v ~d:6 ~basis:"default"
        &&
        match step Stage5 [ eq ] after with
        | _ -> false
        | exception Row.Shape_error (msg, _) ->
            String.is_substring msg ~substring:"Mismatching number of axes"));
  parity
    ~constr:(fun _ -> total_elems 1)
    `Unit "1 Stage5 both owners [1] unit"
    (full [ dim_default 1 ])
    "[1(default)]";
  parity
    ~constr:(fun _ -> total_elems 3)
    ~factor:"3(default)" `Terminal "1 Terminal_row [2; x] total 3" unknown_tail "[3(default)]";
  parity
    ~constr:(fun _ -> total_elems 1)
    `Shape "1 Shape_row [1] unit"
    (full [ dim_default 1 ])
    "[1(default)]";
  let compatible = full [ dim_default 1; dim_rgb 6 ] in
  parity ~equate:true `Terminal "2 Terminal_row [1; 6_rgb] with equality" compatible
    "[1(default); 6(rgb)]";
  parity `Terminal "2 Terminal_row [1; 6_rgb] alone" compatible "[1(default); 6(rgb)]";
  parity `Terminal "2 Terminal_row [2; 3]"
    (full [ dim_default 2; dim_default 3 ])
    "[2(default); 3(default)]";
  parity `Terminal "2 Terminal_row [x; 3]"
    (fun x -> full [ Row.Var x; dim_default 3 ] x)
    "[2(default); 3(default)]";
  parity ~factor:"6(default)" `Terminal "3 Terminal_row mixed [x]" mixed_var six;
  parity `Terminal "3 Terminal_row truncated prefix"
    (fun _ ->
      let prefix = [ dim_default 2 ] in
      [
        closed_row ~beg_dims:(prefix @ [ dim_rgb 6 ]) ();
        closed_row ~beg_dims:prefix ~dims:[ dim_rgb 6 ] ();
      ])
    "[6(rgb)]";
  parity `Shape "4 Shape_row mixed [6]" mixed_six six;
  parity ~factor:"6(default)" `Shape "4 Shape_row mixed [x]" mixed_var six;
  parity
    ~constr:(fun _ -> Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = true })
    `Shape "5a Shape_row mixed [6] unit keep_axis" mixed_six "[]";
  parity
    ~constr:(fun x ->
      Total_elems { numerator = Num_elems 6; divided_by = [ x ]; keep_axis = false })
    ~factor:"6(default)" `Shape "5b Shape_row mixed [6] quotient" mixed_six "[]";
  parity ~after:[ Stage6b; Stage7 ] ~factor:"6(default)" `Shape "6 Shape_row [x]"
    (fun x -> full [ Row.Var x ] x)
    six;
  let a = dim_rgb 6 and b = dim_default 1 in
  let flat = closed_row ~dims:[ a; b ] () and split = closed_row ~beg_dims:[ a ] ~dims:[ b ] () in
  List.iter
    [ ("flat first", [ flat; split ]); ("split first", [ split; flat ]) ]
    ~f:(fun (order, caps) ->
      List.iter
        [ (`Terminal, "Terminal_row"); (`Shape, "Shape_row") ]
        ~f:(fun (owner, name) ->
          parity owner (name ^ " mixed [6_rgb; 1] " ^ order) (fun _ -> caps) "[6(rgb); 1(default)]"));
  parity `Terminal "named Terminal_row [6_rgb]" (full [ dim_rgb 6 ]) "[6(rgb)]";
  parity `Shape "named Shape_row [6_rgb]" (full [ dim_rgb 6 ]) "[6(rgb)]";

  (* 7g. Ranges keep the old arrival order. A shape with no installed bound spends the endpoint
     immediately. Reapplying Rows_constr must still allow the second cap to force a unit axis before
     Shape_row closes the row. *)
  let range lo hi _ =
    Row.Total_elems { numerator = Range_elems { lo; hi }; divided_by = []; keep_axis = false }
  in
  let range_case label expected run =
    let v = Row.get_row_var () in
    let r = open_row v in
    let total = Row.Rows_constr { r = One_row r; constr = range 1 4 (); origin } in
    let cap res = Row.Row_ineq { res; opnd = r; origin } in
    let shape = Row.Shape_row (r, origin) in
    let start caps = step Stage1 (total :: List.map caps ~f:cap) ([], Row.empty_env) in
    let ok =
      match run start step shape total cap with
      | [], env -> Option.exists expected ~f:(String.equal (row_dims_str env v))
      | _ -> false
      | exception Row.Shape_error _ -> Option.is_none expected
    in
    pf "range 1..4 %s -> %s" label (Option.value expected ~default:"refused") ok
  in
  let single d = closed_row ~dims:[ dim_default d ] () in
  range_case "5c Shape_row mixed [6] queued" None (fun start step shape _ cap ->
      start [] |> step Stage6a (shape :: List.map (mixed_six ()) ~f:cap));
  range_case "5c Shape_row mixed [6] installed" (Some "[]") (fun start step shape _ _ ->
      start (mixed_six ()) |> step Stage6a [ shape ]);
  let unit = Some "[1(bcast_if_1)]" in
  range_case "Rows_constr [2] then late [3]" unit (fun start step shape total cap ->
      start [ single 2 ]
      |> step Stage3 [ total ]
      |> step Stage4 [ cap (single 3) ]
      |> step Stage6a [ shape ]);
  range_case "Rows_constr [2] and [3] installed" unit (fun start step shape total _ ->
      start [ single 2; single 3 ]
      |> step Stage3 [ total ] |> step Stage4 [] |> step Stage6a [ shape ]);
  range_case "Rows_constr [1] keeps rank" (Some "[1(default)]") (fun start step shape total _ ->
      start [ single 1 ] |> step Stage5 [ total ] |> step Stage6a [ shape ]);

  (* As in finish_inference_body, expose the terminal's own axes to Shape_row only after stage 3. A
     bound on the use site's x may first arrive with that Shape_row. *)
  let staged ~queued ?(late = false) ?bound label dims constr expected =
    let v = Row.get_row_var () and x = Row.get_var () in
    let r = open_row v in
    let cap = Row.Row_ineq { res = closed_row ~dims:(dims (Row.Var x)) (); opnd = r; origin } in
    let installed, queued = if queued then ([], [ cap ]) else ([ cap ], []) in
    let axis =
      Option.to_list
        (Option.map bound ~f:(fun res ->
             Row.Dim_ineq { res; opnd = Row.Var x; from_ = Sexp.List []; origin }))
    in
    let early, late = if late then ([], axis) else (axis, []) in
    let run () =
      let pending, env =
        Row.solve_inequalities ~stage:Stage1
          (Row.Rows_constr { r = One_row r; constr = constr x; origin } :: (installed @ early))
          Row.empty_env
      in
      let pending, env =
        Row.solve_inequalities ~stage:Stage3
          (Row.Terminal_row (false, r, origin) :: (queued @ pending))
          env
      in
      let pending, env =
        Row.solve_inequalities ~stage:Stage4
          (Row.Shape_row (Row.subst_row env r, origin) :: (late @ pending))
          env
      in
      let pending, env = Row.solve_inequalities ~stage:Stage5 pending env in
      Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env
    in
    let ok =
      match run () with
      | [], env -> Option.exists expected ~f:(String.equal (row_dims_str env v))
      | _ -> false
      | exception Row.Shape_error _ -> Option.is_none expected
    in
    pf "staged terminal %s -> %s" label (Option.value expected ~default:"refused") ok
  in
  let two_x x = [ dim_default 2; x ] in
  let bounded = staged ~queued:false in
  bounded ~bound:(dim_default 3) "range 5..8 size" two_x (range 5 8)
    (Some "[2(default); 3(default)]");
  bounded ~bound:(dim_rgb 4) "range 5..8 basis" two_x (range 5 8) (Some "[2(default); 4(rgb)]");
  bounded ~late:true ~bound:(dim_default 3) "range 5..8 late bound" two_x (range 5 8)
    (Some "[2(default); 3(default)]");
  staged ~queued:true ~late:true ~bound:(dim_rgb 4) "queued [x; 2] total 2 late bound"
    (fun x -> [ x; dim_default 2 ])
    (fun _ -> total_elems 2)
    (Some "[1(bcast_if_1); 2(default)]");
  (* Terminal ranges deliberately keep their old order dependence. *)
  let two_six _ = [ dim_default 2; dim_default 6 ] in
  staged ~queued:true "queued [2; 6] range 5..6" two_six (range 5 6) (Some six);
  bounded "installed [2; 6] range 5..6" two_six (range 5 6) None;
  staged ~queued:true ~bound:(dim_default 3) "queued [2; x] range 1..3" two_x (range 1 3)
    (Some "[3(default)]");
  bounded ~bound:(dim_default 3) "installed [2; x] range 1..3" two_x (range 1 3) None;

  let v = Row.get_row_var () in
  let r = open_row v in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      (Row.Rows_constr { r = One_row r; constr = total_elems 5; origin }
      :: List.map (mixed_six ()) ~f:(fun res -> Row.Row_ineq { res; opnd = r; origin }))
      Row.empty_env
  in
  let refused =
    match Row.solve_inequalities ~stage:Stage6a [ Row.Shape_row (r, origin) ] env with
    | exception Row.Shape_error _ -> true
    | _ -> false
  in
  p "Stage6a Shape_row + pre-installed [6]<>[] & []<>[6] refuses total 5" refused

(* gh-ocannl-3051, gh-ocannl-3077: a packed draw whose block count is already fixed (stated on
   [Range_over_offsets] or fixed by a shared-bits sibling conversion in either order) keeps its
   packed-draw lifecycle through Stage 5 and closes its rows to their full use-site GLBs at Stage
   6a+. Every shape whose full product lies in the block slack window fills its exact batch, input,
   and output rows; out-of-window shapes are refused and never silently repeated. *)
let () =
  let row_dims (r : Row.t) =
    match r.bcast with
    | Row.Row_var _ -> None
    | Row.Broadcastable ->
        Option.all
          (List.map (r.beg_dims @ r.dims) ~f:(function Row.Dim { d; _ } -> Some d | _ -> None))
  in
  let shape_matches (sh : Shape.t) ~b ~i ~o =
    match (row_dims sh.batch, row_dims sh.input, row_dims sh.output) with
    | Some rb, Some ri, Some ro ->
        List.equal Int.equal rb b && List.equal Int.equal ri i && List.equal Int.equal ro o
    | _ -> false
  in
  let solve ~source ~blocks ~b ~o =
    Tensor.unsafe_reinitialize ();
    let output_dims = match source with `Stated -> Some [ blocks ] | _ -> None in
    let offsets = NTDSL.term ~fetch_op:Range_over_offsets ?output_dims () in
    let bits =
      TDSL.threefry4x32 ~spec:Ocannl.Operation.pin_counter_spec (TDSL.embed_self_id ()) offsets ()
    in
    let mk_draw () =
      let d = TDSL.uint4x32_to_prec_uniform bits () in
      Ir.Tnode.update_prec d.Tensor.value Ir.Ops.single;
      d
    in
    let mk_sibling n =
      let s =
        TDSL.uint4x32_to_prec_uniform bits ~batch_dims:[] ~input_dims:[] ~output_dims:[ n ] ()
      in
      Ir.Tnode.update_prec s.Tensor.value Ir.Ops.single;
      s
    in
    let draw, sibling =
      match source with
      | `Inferred | `Stated -> (mk_draw (), None)
      | `Shared_first n ->
          let s = mk_sibling n in
          (mk_draw (), Some (s, n))
      | `Shared_last n ->
          let d = mk_draw () in
          (d, Some (mk_sibling n, n))
    in
    let use = NTDSL.init ~l:"use" ~prec:Ir.Ops.single ~b ~o ~f:(fun _ -> 1.) () in
    let result = TDSL.pointmul draw use () in
    match Shape.finish_inference () with
    | exception Row.Shape_error _ -> `Refused
    | () ->
        let sibling_ok =
          Option.for_all sibling ~f:(fun (s, n) ->
              shape_matches s.Tensor.shape ~b:[] ~i:[] ~o:[ n ])
        in
        if
          shape_matches bits.Tensor.shape ~b:[] ~i:[] ~o:[ blocks ]
          && shape_matches draw.Tensor.shape ~b ~i:[] ~o
          && shape_matches result.Tensor.shape ~b ~i:[] ~o
          && sibling_ok
        then `Full
        else `Partial
  in
  let check_full ~source ~source_label ~label ~blocks ~b ~o =
    let outcome = solve ~source ~blocks ~b ~o in
    pf "%s with %s fills exact batch/input/output rows" label source_label
      (match outcome with `Full -> true | `Partial | `Refused -> false)
  in
  let check_refused ~source ~source_label ~label ~blocks ~b ~o =
    let outcome = solve ~source ~blocks ~b ~o in
    pf "%s with %s is refused (never partial)" label source_label
      (match outcome with `Refused -> true | `Full | `Partial -> false)
  in
  let three_block_sources =
    [
      (`Inferred, "inferred blocks");
      (`Stated, "stated blocks (3)");
      (`Shared_first 12, "shared [12] sibling first");
      (`Shared_last 12, "shared [12] sibling last");
    ]
  in
  List.iter
    [
      ("[12]", [], [ 12 ]);
      ("[9]", [], [ 9 ]);
      ("[10]", [], [ 10 ]);
      ("[11]", [], [ 11 ]);
      ("[3; 4]", [], [ 3; 4 ]);
    ]
    ~f:(fun (label, b, o) ->
      List.iter three_block_sources ~f:(fun (source, source_label) ->
          check_full ~source ~source_label ~label ~blocks:3 ~b ~o));
  check_full ~source:`Inferred ~source_label:"inferred blocks (4)" ~label:"[13]" ~blocks:4 ~b:[]
    ~o:[ 13 ];
  List.iter
    [
      (`Stated, "stated blocks (3)");
      (`Shared_first 12, "shared [12] sibling first");
      (`Shared_last 12, "shared [12] sibling last");
    ]
    ~f:(fun (source, source_label) ->
      check_refused ~source ~source_label ~label:"[13]" ~blocks:3 ~b:[] ~o:[ 13 ]);
  let one_block_sources =
    [
      (`Inferred, "inferred blocks");
      (`Stated, "stated blocks (1)");
      (`Shared_first 4, "shared [4] sibling first");
      (`Shared_last 4, "shared [4] sibling last");
    ]
  in
  List.iter one_block_sources ~f:(fun (source, source_label) ->
      check_full ~source ~source_label ~label:"batch [2] output [2]" ~blocks:1 ~b:[ 2 ] ~o:[ 2 ]);
  List.iter
    [
      (`Stated, "stated blocks (1)");
      (`Shared_first 4, "shared [4] sibling first");
      (`Shared_last 4, "shared [4] sibling last");
    ]
    ~f:(fun (source, source_label) ->
      check_refused ~source ~source_label ~label:"batch [2] output [3]" ~blocks:1 ~b:[ 2 ] ~o:[ 3 ];
      check_refused ~source ~source_label ~label:"[3; 4]" ~blocks:1 ~b:[] ~o:[ 3; 4 ]);
  (* Staged Row control: a multi-row [Range_elems] with a bounded batch sibling does not spend the
     batch empty at Stage 5 and closes both rows to [2] at Stage 6a+. *)
  let vb = Row.get_row_var () and vo = Row.get_row_var () in
  Row.add_resolve_at_use vb;
  Row.add_resolve_at_use vo;
  let rb =
    {
      Row.beg_dims = [];
      dims = [];
      bcast = Row_var vb;
      prov = Row.provenance ~sh_id:3077 ~kind:`Batch;
    }
  and ro =
    {
      Row.beg_dims = [];
      dims = [];
      bcast = Row_var vo;
      prov = Row.provenance ~sh_id:3077 ~kind:`Output;
    }
  in
  let two = closed_row ~dims:[ dim_default 2 ] () in
  let total =
    Row.Rows_constr
      {
        r = Two_rows (rb, ro);
        constr =
          Total_elems
            { numerator = Range_elems { lo = 1; hi = 4 }; divided_by = []; keep_axis = false };
        origin;
      }
  in
  let pending, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Row_ineq { res = two; opnd = rb; origin };
        Row.Row_ineq { res = two; opnd = ro; origin };
        total;
      ]
      Row.empty_env
  in
  let pending, env =
    Row.solve_inequalities ~stage:Stage5
      (Row.Shape_row (rb, origin) :: Row.Shape_row (ro, origin) :: pending)
      env
  in
  let batch_still_open_at_stage5 =
    match Row.get_row_from_env env vb with
    | None -> true
    | Some { bcast = Row_var _; _ } -> true
    | Some { bcast = Broadcastable; _ } -> false
  in
  p "staged multi-row Range_elems 1..4 keeps bounded batch [2] open through Stage5"
    batch_still_open_at_stage5;
  let pending, env = Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env in
  p_empty ~over:[ vb; vo ] "staged multi-row Range_elems 1..4 leaves no pending constraint" pending;
  p "staged multi-row Range_elems 1..4 closes both batch and output to [2]"
    (String.equal (row_dims_str env vb) "[2(default)]"
    && String.equal (row_dims_str env vo) "[2(default)]");
  (* Late-arriving unstored single-row [Range_elems] at Stage 6a+: emitting [Row_eq] to the closed
     GLB must retain the range total so an out-of-window GLB is refused rather than silently
     accepted. *)
  let check_late_single_row ~d ~lo ~hi =
    let v = Row.get_row_var () in
    Row.add_resolve_at_use v;
    let r = open_row v in
    let cap = closed_row ~dims:[ dim_default d ] () in
    let _, env =
      Row.solve_inequalities ~stage:Stage1
        [ Row.Row_ineq { res = cap; opnd = r; origin } ]
        Row.empty_env
    in
    let late_total =
      Row.Rows_constr
        {
          r = One_row r;
          constr =
            Total_elems { numerator = Range_elems { lo; hi }; divided_by = []; keep_axis = false };
          origin;
        }
    in
    match Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] [ late_total ] env with
    | [], env -> `Solved (row_dims_str env v)
    | _ -> `Pending
    | exception Row.Shape_error _ -> `Refused
  in
  p "late unstored Stage6a Range_elems 9..12 refuses marked row with closed GLB [13]"
    (match check_late_single_row ~d:13 ~lo:9 ~hi:12 with `Refused -> true | _ -> false);
  p "late unstored Stage6a Range_elems 9..12 accepts marked row with closed GLB [9]"
    (match check_late_single_row ~d:9 ~lo:9 ~hi:12 with
    | `Solved s -> String.equal s "[9(default)]"
    | _ -> false);
  let range_constr lo hi =
    Row.Total_elems { numerator = Range_elems { lo; hi }; divided_by = []; keep_axis = false }
  in
  (* gh-ocannl-3102: put the minimum and the total in separate passes so neither order relies on
     worklist reversal. A leading factor counts even on a different row. *)
  let indexed ?use ~marked ~first ~label ~prefix ~lo ~hi ~minimum expected =
    let x = Row.get_var () in
    if marked then Row.add_resolve_at_use_dim x;
    let axis = closed_row ~dims:[ Var x ] () in
    let r : Row.row_group =
      match prefix with
      | `None -> One_row axis
      | `Same -> One_row { axis with beg_dims = [ dim_default 2 ] }
      | `Other -> Two_rows (closed_row ~dims:[ dim_default 2 ] (), axis)
    in
    let total = Row.Rows_constr { r; constr = range_constr lo hi; origin } in
    let bound =
      Row.Dim_constr { d = Var x; constr = At_least_dim { d_min = minimum; sites = [] }; origin }
    in
    let a, b = if first then (bound, total) else (total, bound) in
    let solve () =
      let cs, env = Row.solve_inequalities ~stage:Stage1 [ a ] Row.empty_env in
      let caps =
        Option.to_list
          (Option.map use ~f:(fun d ->
               Row.Dim_ineq { res = dim_default d; opnd = Var x; from_ = Sexp.List []; origin }))
      in
      let cs, env =
        Row.solve_inequalities ~stage:Stage5 ((b :: Row.Shape_row (axis, origin) :: caps) @ cs) env
      in
      let cs, env = Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] cs env in
      if List.is_empty cs then dim_str env x else "pending"
    in
    let actual = try solve () with Row.Shape_error _ -> "refused" in
    pf "%s, %s first, minimum %d with total %d..%d -> %s" label
      (if first then "index" else "range")
      minimum lo hi expected (String.equal actual expected)
  in
  List.iter [ true; false ] ~f:(fun first ->
      let draw = indexed ~first ~marked:true in
      draw ~label:"draw [x]" ~prefix:`None ~lo:5 ~hi:8 ~minimum:6 "8(default)";
      draw ~label:"draw [x]" ~prefix:`None ~lo:9 ~hi:12 ~minimum:6 "12(default)";
      draw ~label:"draw [x]" ~prefix:`None ~lo:9 ~hi:12 ~minimum:1 "12(default)";
      draw ~label:"draw [2; x]" ~prefix:`Same ~lo:9 ~hi:12 ~minimum:5 "6(default)";
      draw ~label:"draw [2] by [x]" ~prefix:`Other ~lo:9 ~hi:12 ~minimum:5 "6(default)";
      draw ~label:"draw [x]" ~prefix:`None ~lo:9 ~hi:12 ~minimum:13 "refused";
      indexed ~use:7 ~first ~marked:true ~label:"draw [x] bounded by 7" ~prefix:`None ~lo:5 ~hi:8
        ~minimum:6 "7(default)";
      indexed ~first ~marked:false ~label:"unmarked [x]" ~prefix:`None ~lo:5 ~hi:8 ~minimum:6
        "6(default)");
  (* gh-ocannl-3133: install minima and totals separately, then expose the bound graph. Only
     ordinary closure and propagation should remain after the joint default. *)
  let bound ?(sites = []) v d_min =
    Row.Dim_constr { d = Var v; constr = At_least_dim { d_min; sites }; origin }
  in
  let link res opnd =
    Row.Dim_ineq { res = Var res; opnd = Var opnd; from_ = Sexp.List []; origin }
  in
  let axis v = closed_row ~dims:[ Var v ] () in
  let shape r = Row.Shape_row (r, origin) in
  let total r lo hi = Row.Rows_constr { r; constr = range_constr lo hi; origin } in
  let solve ?(held = []) first minima totals rest =
    let a, b = if first then (minima, totals) else (totals, minima) in
    let cs, env = Row.solve_inequalities ~stage:Stage1 a Row.empty_env in
    let cs, env = Row.solve_inequalities ~stage:Stage1 (b @ cs) env in
    let cs, env = Row.solve_inequalities ~stage:Stage5 (rest @ cs) env in
    match held with
    | [] -> Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] cs env
    | _ ->
        (* Keep the competing equation pending until the early Stage 7 decision. *)
        let cs, env = Row.solve_closing_stages ~stages:[ Stage6a; Stage6b ] cs env in
        Row.solve_inequalities ~stage:Stage7 (held @ cs) env
  in
  List.iter [ true; false ] ~f:(fun first ->
      let order = if first then "index first" else "range first" in
      let joint ?(late = false) label left lo hi right_lo right_hi expected =
        let x = Row.get_var () and y = Row.get_var () and v = Row.get_var () in
        List.iter [ x; y ] ~f:Row.add_resolve_at_use_dim;
        let rx = closed_row ~dims:(left @ [ Row.Var x ]) () in
        (* An impossible factor would already fail in Stage 1. Submit that total at the Stage 7
           boundary to check the indexed diagnostic itself. *)
        let left_total = total (One_row rx) lo hi
        and right_total = total (One_row (axis y)) right_lo right_hi in
        let held, totals =
          if late then ([ left_total ], [ right_total ]) else ([], [ left_total; right_total ])
        in
        let check =
          match
            solve ~held first
              [ bound v 6 ]
              totals
              [ link v x; link v y; shape rx; shape (axis y); shape (axis v) ]
          with
          | [], env -> (
              match expected with
              | `Size n ->
                  List.equal String.equal (List.map [ x; y; v ] ~f:(dim_str env)) [ n; n; n ]
              | _ -> false)
          | exception Row.Shape_error (msg, _) -> (
              match expected with
              | `Disjoint ->
                  String.is_substring msg ~substring:"at least 6"
                  && String.is_substring msg ~substring:"5..8"
                  && String.is_substring msg ~substring:"9..12"
                  && String.is_substring msg ~substring:"Specify compatible draw sizes"
              | `Ordinary substring -> String.is_substring msg ~substring
              | `Size _ -> false)
          | _ -> false
        in
        pf "%s, %s" label order check
      in
      joint "independent 5..8 draws take 8" [] 5 8 5 8 (`Size "8(default)");
      joint "independent 9..12 draws take 12" [] 9 12 9 12 (`Size "12(default)");
      joint "19..22 over [2; x] intersects 9..12 at 10..11 and takes 11"
        [ dim_default 2 ]
        19 22 9 12 (`Size "11(default)");
      joint "incompatible draws explain the minimum, ranges and remedy" [] 5 8 9 12 `Disjoint;
      joint "a possible unit broadcast leaves capacity checking to the draw" [] 1 4 5 8
        (`Ordinary "no total in 1..4 is a multiple of 6");
      joint ~late:true "an impossible factor leaves divisibility checking to the draw"
        [ dim_default 7 ]
        9 12 5 8 (`Ordinary "no total in 9..12 is a multiple of 7");
      let direct lo hi =
        let x = Row.get_var () and b = Row.get_row_var () and i = Row.get_row_var () in
        Row.add_resolve_at_use_dim x;
        let open_axis u kind =
          Row.add_resolve_at_use u;
          { (open_row u) with prov = Row.provenance ~sh_id:3133 ~kind }
        in
        let batch = open_axis b `Batch and input = open_axis i `Input in
        let output = axis x in
        let cs, env =
          solve first
            [ bound x 6 ]
            [ total (Three_rows (batch, output, input)) lo hi ]
            (List.map [ batch; output; input ] ~f:shape)
        in
        p_empty ~over:[ b; i ] (Printf.sprintf "direct draw of %d closes fully, %s" hi order) cs;
        pf "bare batch and input close empty with output %d, %s" hi order
          (String.equal (dim_str env x) (Printf.sprintf "%d(default)" hi)
          && String.equal (row_dims_str env b) "[]"
          && String.equal (row_dims_str env i) "[]")
      in
      direct 5 8;
      direct 9 12;
      let x = Row.get_var () and b = Row.get_row_var () and i = Row.get_row_var () in
      Row.add_resolve_at_use_dim x;
      List.iter [ b; i ] ~f:Row.add_resolve_at_use;
      let batch = open_row b and input = open_row i in
      let cs, env =
        solve first
          [ bound x 6 ]
          [ total (Three_rows (batch, axis x, input)) 9 12 ]
          (Row.Row_ineq { res = closed_row ~dims:[ dim_default 2 ] (); opnd = batch; origin }
          :: List.map [ batch; axis x; input ] ~f:shape)
      in
      p_empty ~over:[ b; i ] (Printf.sprintf "bounded batch closes fully, %s" order) cs;
      pf "bounded batch keeps [2] by [6], %s" order
        (String.equal (dim_str env x) "6(default)"
        && String.equal (row_dims_str env b) "[2(default)]"
        && String.equal (row_dims_str env i) "[]");
      let reader ?(branch = false) ?(held = fun _ -> []) label demand expected =
        let x = Row.get_var ()
        and v = Row.get_var ()
        and m = Row.get_var ()
        and w = Row.get_var () in
        Row.add_resolve_at_use_dim x;
        let sites : Row.fixed_index_site list = [ { spec = "5 => 0"; kind = `Output } ] in
        let cs, env =
          solve ~held:(held w) first (bound ~sites v 6 :: demand w)
            [ total (One_row (axis x)) 5 8 ]
            ([ link v x; link m (if branch then x else v); link w m ]
            @ List.map [ x; v; m; w ] ~f:(fun d -> shape (axis d)))
        in
        p_empty ~over:[ x; v; m; w ]
          (Printf.sprintf "extra reader %s closes fully, %s" label order)
          cs;
        pf "extra reader %s, %s" label order
          (List.equal String.equal
             (List.map [ x; v; m; w ] ~f:(dim_str env))
             [ expected; expected; expected; expected ])
      in
      reader ~branch:true "on an unsized branch follows 8" (fun _ -> []) "8(default)";
      reader "inherits the minimum through two links and follows 8" (fun _ -> []) "8(default)";
      reader "with a distant use-site bound takes 7"
        (fun w ->
          [ Row.Dim_ineq { res = dim_default 7; opnd = Var w; from_ = Sexp.List []; origin } ])
        "7(default)";
      reader
        ~held:(fun w -> [ Row.Dim_eq { d1 = Var w; d2 = dim_default 6; origin } ])
        "with a pending equation on its far end keeps 6"
        (fun _ -> [])
        "6(default)";
      reader "with a separate minimum keeps 6"
        (fun w -> [ bound ~sites:[ { spec = "|5 => 0"; kind = `Output } ] w 6 ])
        "6(default)");
  (* Both minima close in the same pass. Maximising only the draw breaks the broadcast inequality
     even though both minima fit. *)
  Verdict.case "draw and separately indexed result" (fun () ->
      let x = Row.get_var () and y = Row.get_var () in
      Row.add_resolve_at_use_dim x;
      let r = closed_row ~dims:[ Var x ] () in
      let bound v =
        Row.Dim_constr { d = Var v; constr = At_least_dim { d_min = 6; sites = [] }; origin }
      in
      let cs, env =
        Row.solve_inequalities ~stage:Stage1
          [
            Row.Rows_constr { r = One_row r; constr = range_constr 5 8; origin };
            bound x;
            bound y;
            Row.Dim_ineq { res = Var y; opnd = Var x; from_ = Sexp.List []; origin };
          ]
          Row.empty_env
      in
      let cs, env = Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] cs env in
      p_empty ~over:[ x; y ] "draw and separately indexed result leave no pending constraint" cs;
      p "draw and separately indexed result retain their common minimum 6 in 5..8"
        (String.equal (dim_str env x) "6(default)" && String.equal (dim_str env y) "6(default)"));
  (* The second total cannot supply an upper bound for y alone, but it rules out widening both
     operands of v to 8 when z takes its own minimum of 2. *)
  Verdict.case "two totals on indexed operands" (fun () ->
      let x = Row.get_var () and y = Row.get_var () and z = Row.get_var () and v = Row.get_var () in
      List.iter [ x; y; z ] ~f:Row.add_resolve_at_use_dim;
      let total dims lo hi =
        Row.Rows_constr { r = One_row (closed_row ~dims ()); constr = range_constr lo hi; origin }
      in
      let bound w d_min =
        Row.Dim_constr { d = Var w; constr = At_least_dim { d_min; sites = [] }; origin }
      in
      let link w = Row.Dim_ineq { res = Var v; opnd = Var w; from_ = Sexp.List []; origin } in
      let cs, env =
        Row.solve_inequalities ~stage:Stage1
          [
            total [ Var x ] 5 8;
            total [ Var z; Var y ] 9 12;
            link x;
            link y;
            bound v 6;
            bound z 2;
            Row.Shape_row (closed_row ~dims:[ Var x; Var y; Var z ] (), origin);
          ]
          Row.empty_env
      in
      let cs, env = Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] cs env in
      p_empty ~over:[ x; y; z; v ] "two totals on indexed operands leave no pending constraint" cs;
      p "two totals on indexed operands keep [6] and [2; 6]"
        (List.equal String.equal
           (List.map [ x; z; y; v ] ~f:(dim_str env))
           [ "6(default)"; "2(default)"; "6(default)"; "6(default)" ]));
  (* Marked mixed-marker single-row controls alongside the unmarked range 1..4 mixed [6] pin: an
     over-capacity marked draw must refuse [6] under 1..4 rather than cutting to [] and
     broadcasting, while a fitting 5..8 range keeps [6]. *)
  let six_mixed =
    [ closed_row ~beg_dims:[ dim_default 6 ] (); closed_row ~dims:[ dim_default 6 ] () ]
  in
  let check_marked_mixed ~lo ~hi =
    let v = Row.get_row_var () in
    Row.add_resolve_at_use v;
    let r = open_row v in
    let pending, env =
      Row.solve_inequalities ~stage:Stage1
        (Row.Rows_constr { r = One_row r; constr = range_constr lo hi; origin }
        :: List.map six_mixed ~f:(fun res -> Row.Row_ineq { res; opnd = r; origin }))
        Row.empty_env
    in
    match
      Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ]
        (Row.Shape_row (r, origin) :: pending)
        env
    with
    | [], env -> `Solved (row_dims_str env v)
    | _ -> `Pending
    | exception Row.Shape_error _ -> `Refused
  in
  p "marked Stage6a Shape_row + pre-installed [6]<>[] & []<>[6] refuses range 1..4"
    (match check_marked_mixed ~lo:1 ~hi:4 with `Refused -> true | _ -> false);
  p "marked Stage6a Shape_row + pre-installed [6]<>[] & []<>[6] keeps [6] for range 5..8"
    (match check_marked_mixed ~lo:5 ~hi:8 with
    | `Solved s -> String.equal s "[6(default)]"
    | _ -> false);
  (* Staged multi-row control with opposite markers on batch [2] and output [2] under range 1..4:
     closing_flanks = (0, 0) must not make Stage 5 treat batch as empty and accept only 2 cells. *)
  let vb2 = Row.get_row_var () and vo2 = Row.get_row_var () in
  Row.add_resolve_at_use vb2;
  Row.add_resolve_at_use vo2;
  let rb2 =
    {
      Row.beg_dims = [];
      dims = [];
      bcast = Row_var vb2;
      prov = Row.provenance ~sh_id:3078 ~kind:`Batch;
    }
  and ro2 =
    {
      Row.beg_dims = [];
      dims = [];
      bcast = Row_var vo2;
      prov = Row.provenance ~sh_id:3078 ~kind:`Output;
    }
  in
  let two_lead = closed_row ~beg_dims:[ dim_default 2 ] ()
  and two_trail = closed_row ~dims:[ dim_default 2 ] () in
  let total2 = Row.Rows_constr { r = Two_rows (rb2, ro2); constr = range_constr 1 4; origin } in
  let pending, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Row_ineq { res = two_lead; opnd = rb2; origin };
        Row.Row_ineq { res = two_trail; opnd = rb2; origin };
        Row.Row_ineq { res = two_trail; opnd = ro2; origin };
        total2;
      ]
      Row.empty_env
  in
  let pending, env =
    Row.solve_inequalities ~stage:Stage5
      (Row.Shape_row (rb2, origin) :: Row.Shape_row (ro2, origin) :: pending)
      env
  in
  let batch2_open_at_stage5 =
    match Row.get_row_from_env env vb2 with
    | None | Some { bcast = Row_var _; _ } -> true
    | Some { bcast = Broadcastable; _ } -> false
  in
  p "staged multi-row Range_elems 1..4 keeps opposite-marker batch [2] open through Stage5"
    batch2_open_at_stage5;
  let pending, env = Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env in
  p_empty ~over:[ vb2; vo2 ]
    "staged multi-row opposite-marker Range_elems 1..4 leaves no pending constraint" pending;
  p "staged multi-row opposite-marker Range_elems 1..4 closes both batch and output to [2]"
    (String.equal (row_dims_str env vb2) "[2(default)]"
    && String.equal (row_dims_str env vo2) "[2(default)]");
  (* Late counter solution in the same Stage 5 pass (gh-ocannl-3084): the draw starts as a two-row
     round-up [Strided_var] over [counter], and [Dim_eq (counter, 1)] solves in the ordinary
     partition before the draw partition runs. [packed_can_fill_group] must normalize the pending
     [Strided_var] to [Range_elems 1..4] so opposite-marker batch [2] is kept for fitting output [2]
     (4 cells) and over-capacity output [3] (6 cells) is refused rather than silently dropping batch
     to []. *)
  let check_late_counter_two_row ~out_d =
    let counter = Row.get_var () in
    let vb = Row.get_row_var () and vo = Row.get_row_var () in
    Row.add_resolve_at_use vb;
    Row.add_resolve_at_use vo;
    let rb =
      {
        Row.beg_dims = [];
        dims = [];
        bcast = Row_var vb;
        prov = Row.provenance ~sh_id:3084 ~kind:`Batch;
      }
    and ro =
      {
        Row.beg_dims = [];
        dims = [];
        bcast = Row_var vo;
        prov = Row.provenance ~sh_id:3084 ~kind:`Output;
      }
    in
    let total =
      Row.Rows_constr
        {
          r = Two_rows (rb, ro);
          constr =
            Total_elems
              {
                numerator =
                  Strided_var
                    {
                      coeff = Utils.safe_lazy "test block" (fun () -> 4);
                      var = counter;
                      denom = 1;
                      round_up = true;
                    };
                divided_by = [];
                keep_axis = false;
              };
          origin;
        }
    in
    let pending, env =
      Row.solve_inequalities ~stage:Stage1
        [
          Row.Row_ineq { res = two_lead; opnd = rb; origin };
          Row.Row_ineq { res = two_trail; opnd = rb; origin };
          Row.Row_ineq { res = closed_row ~dims:[ dim_default out_d ] (); opnd = ro; origin };
          total;
        ]
        Row.empty_env
    in
    let late_eq = Row.Dim_eq { d1 = Var counter; d2 = dim_default 1; origin } in
    match
      let pending, env =
        Row.solve_inequalities ~stage:Stage5
          (late_eq :: Row.Shape_row (rb, origin) :: Row.Shape_row (ro, origin) :: pending)
          env
      in
      let batch_open_at_stage5 =
        match Row.get_row_from_env env vb with
        | None | Some { bcast = Row_var _; _ } -> true
        | Some { bcast = Broadcastable; _ } -> false
      in
      let pending, env =
        Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env
      in
      `Solved (batch_open_at_stage5, List.is_empty pending, row_dims_str env vb, row_dims_str env vo)
    with
    | res -> res
    | exception Row.Shape_error _ -> `Refused
  in
  p
    "staged multi-row Strided_var with Stage5 counter=1 keeps opposite-marker batch [2] and output \
     [2]"
    (match check_late_counter_two_row ~out_d:2 with
    | `Solved (true, true, "[2(default)]", "[2(default)]") -> true
    | _ -> false);
  p
    "staged multi-row Strided_var with Stage5 counter=1 refuses opposite-marker batch [2] with \
     output [3]"
    (match check_late_counter_two_row ~out_d:3 with `Refused -> true | _ -> false);
  (* Non-packed Stage 6b control (gh-ocannl-3084): solving an ordinary operand to [6] at Stage 6b
     still lets [empty_guess] close its bare result empty and refuse on rank; only downstream
     results of a packed draw row bypass [empty_guess]. *)
  let vr = Row.get_row_var () and vu = Row.get_row_var () in
  let rr = open_row vr and ru = open_row vu in
  let pending_ord, env_ord =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Row_ineq { res = rr; opnd = ru; origin } ]
      Row.empty_env
  in
  let ord_refused =
    match
      Row.solve_inequalities ~stage:Stage6b
        (Row.Row_eq { r1 = ru; r2 = closed_row ~dims:[ dim_default 6 ] (); origin } :: pending_ord)
        env_ord
    with
    | _ -> false
    | exception Row.Shape_error _ -> true
  in
  p "ordinary Stage6b operand solution [6] still closes bare result empty and refuses on rank"
    ord_refused
