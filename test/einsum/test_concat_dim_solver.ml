open! Base
open Ocannl

(* Failures go through [Verdict], so that a regression exits nonzero instead of being `dune
   promote`d into the golden as the expected output (gh-ocannl-601). *)
let fail fmt = Printf.ksprintf Verdict.fail fmt

(* Solver-level regressions for the Concat dim-solver hardening (task-7d2ed931), following the
   [test_basis_total_order] pattern of driving [Row.solve_inequalities] on hand-built constraints.

   These exercise the two reachable defects the task fixes:

   - AC1: a broadcast inequality between two [Concat] bounds reaches [solve_dim_ineq]'s existing-GLB
   merge, whose [Affine]/[Concat] arms were [assert false]. We construct the inequality path
   directly (two [Dim_ineq]s against the same operand variable, so the first sets a [Concat] GLB and
   the second drives the merge) — the honest reachability check, since this is by construction a
   broadcast [Dim_ineq] between [Concat] bounds rather than an equality through [unify_dim].

   - AC3: an unequal-arity, variables-only [Concat = Concat] equality. A stage-4+ generalization of
   the variable pairing once equated the oldest variable of each side and re-ran, which sized a
   disjoint equation's leftover component to 0 ([[a; b; c] = [d; e]] gave [c = 0]), a size only a
   discardable component may take. The constraints decide no such pairing, so a disjoint equation
   now waits at every stage until its components are sized (gh-ocannl-2368). A shared component
   cancels, and a singleton residual side is the sum of the other ([[s; a; b] = [s; c]] solves [c =
   a + b]), so those stay solved.

   Crucially, every assertion checks the EXACT solver outcome, distinguishing three cases: [Solved]
   (returned with NO leftover constraints — the equation is actually solved), [Deferred n] (returned
   without error but left [n] unsolved constraints), and [Raised] (a [Shape_error] / occurs-check /
   [assert false] escaped). A bare "did not raise" check cannot tell a pending equation from a
   solved one, so it is not used. *)

let dummy_origin : Row.constraint_origin list =
  [ { lhs_name = "t"; lhs_kind = `Output; rhs_name = "t"; rhs_kind = `Output; operation = None } ]

let v () = Row.Var (Row.get_var ())

type outcome = Solved | Deferred of int | Raised

let outcome_to_string = function
  | Solved -> "solved"
  | Deferred n -> Printf.sprintf "deferred(%d)" n
  | Raised -> "raised"

let equal_outcome a b =
  match (a, b) with
  | Solved, Solved | Raised, Raised -> true
  | Deferred m, Deferred n -> m = n
  | _ -> false

(* Run the solver and classify: [Solved] iff it returns with an EMPTY leftover-constraint list (the
   equation is genuinely resolved, not merely deferred); [Deferred n] iff it returns [n] > 0
   leftover constraints; [Raised] iff it raised. *)
let run ?emptiable_vars ~stage cs : outcome =
  try
    match Row.solve_inequalities ~stage ?emptiable_vars cs Row.empty_env with
    | [], _ -> Solved
    | leftover, _ -> Deferred (List.length leftover)
  with Row.Shape_error _ -> Raised

let report name ~(expect : outcome) (actual : outcome) =
  if equal_outcome expect actual then
    Stdio.printf "  PASS: %s [%s]\n" name (outcome_to_string actual)
  else fail "%s (expected %s, got %s)" name (outcome_to_string expect) (outcome_to_string actual)

let binding env vv =
  match Row.get_dim_from_env env vv with
  | Some (Row.Dim { d; basis; _ }) -> Printf.sprintf "%d(%s)" d basis
  | Some _ -> "not a dimension"
  | None -> "unsolved"

let check_accepted ?emptiable_vars name cs ~checks =
  match Row.solve_inequalities ~stage:Stage4 ?emptiable_vars cs Row.empty_env with
  | exception Row.Shape_error (msg, _) -> fail "%s was refused: %s" name msg
  | exception exn -> fail "%s raised: %s" name (Exn.to_string exn)
  | [], env ->
      let results =
        List.map checks ~f:(fun (label, vv, expected) ->
            let actual = binding env vv in
            let ok = String.equal actual expected in
            if not ok then fail "%s (%s: expected %s, got %s)" name label expected actual;
            (ok, Printf.sprintf "%s = %s" label actual))
      in
      if List.for_all results ~f:fst then
        let desc = List.map results ~f:snd |> String.concat ~sep:", " in
        Stdio.printf "  PASS: %s at stage 4 is accepted, %s\n" name desc
  | leftover, env ->
      let actual =
        List.map checks ~f:(fun (label, vv, _) -> Printf.sprintf "%s = %s" label (binding env vv))
        |> String.concat ~sep:", "
      in
      fail "%s (expected solved, got %d left, %s)" name (List.length leftover) actual

(* AC1 — the existing-GLB merge of two [Concat] bounds no longer crashes AND actually merges. The
   first [Dim_ineq] records [Concat [_; _]] as [vv]'s GLB; the second drives the merge at stage 4
   (the [Concat] arm that was [assert false]). Pre-fix this raised [Assert_failure]; post-fix it
   merges with no leftover ([Solved]). *)
let test_ac1_concat_glb_merge () =
  Stdio.printf "AC1: broadcast-GLB merge of two Concat bounds resolves (was assert false)\n";
  let vv = Row.get_var () in
  let cs =
    [
      Row.Dim_ineq
        {
          res = Row.Concat [ v (); v () ];
          opnd = Row.Var vv;
          from_ = Sexp.List [];
          origin = dummy_origin;
        };
      Row.Dim_ineq
        {
          res = Row.Concat [ v (); v () ];
          opnd = Row.Var vv;
          from_ = Sexp.List [];
          origin = dummy_origin;
        };
    ]
  in
  report "two Concat GLB bounds merge at stage 4" ~expect:Solved (run ~stage:Stage4 cs)

(* AC3 — unequal-arity, variables-only [Concat = Concat] at stage 4. A disjoint equation waits
   ([Deferred 1]: its one equation stays pending), since pairing its variables would choose a split,
   and size a leftover to 0. A shared leading component cancels, leaving a singleton side that is
   the sum of the other, which is [Solved]. On the base the disjoint cases read [Solved], with the
   leftover sized 0. *)
let test_ac3_unequal_arity_solved () =
  Stdio.printf "AC3: unequal-arity variables-only Concat = Concat at stage 4: disjoint waits\n";
  report "3-var = 2-var (disjoint)" ~expect:(Deferred 1)
    (run ~stage:Stage4
       [
         Row.Dim_eq
           {
             d1 = Row.Concat [ v (); v (); v () ];
             d2 = Row.Concat [ v (); v () ];
             origin = dummy_origin;
           };
       ]);
  report "2-var = 3-var (disjoint)" ~expect:(Deferred 1)
    (run ~stage:Stage4
       [
         Row.Dim_eq
           {
             d1 = Row.Concat [ v (); v () ];
             d2 = Row.Concat [ v (); v (); v () ];
             origin = dummy_origin;
           };
       ]);
  let s = v () in
  report "shared [s;a;b] = [s;c]" ~expect:Solved
    (run ~stage:Stage4
       [
         Row.Dim_eq
           { d1 = Row.Concat [ s; v (); v () ]; d2 = Row.Concat [ s; v () ]; origin = dummy_origin };
       ]);
  let s2 = v () in
  report "shared [s;p] = [s;q;r]" ~expect:Solved
    (run ~stage:Stage4
       [
         Row.Dim_eq
           {
             d1 = Row.Concat [ s2; v () ];
             d2 = Row.Concat [ s2; v (); v () ];
             origin = dummy_origin;
           };
       ])

(* AC3 below stage 4 — the disjoint equation waits at stage 1 too: no stage pairs it. *)
let test_ac3_stage_gate_defers () =
  Stdio.printf "AC3: below stage 4 the equation is DEFERRED, not solved\n";
  report "3-var = 2-var deferred at stage 1" ~expect:(Deferred 1)
    (run ~stage:Stage1
       [
         Row.Dim_eq
           {
             d1 = Row.Concat [ v (); v (); v () ];
             d2 = Row.Concat [ v (); v () ];
             origin = dummy_origin;
           };
       ])

(* gh-ocannl-2738, gh-ocannl-2813, gh-ocannl-2860 — the existing-GLB merge's stage-4 equality
   attempt can solve the operand variable itself. The attempt's solution stands, and the merge
   re-emits the incoming [res ⊑ opnd] inequality alongside [unify_dim]'s re-emitted [glb2 ⊑ opnd]
   instead of forcing [opnd = glb2]. This fixes both directions: - [[B(3) <= vv], [[vv; B(2)] <=
   vv]] solves [vv = 1(bcast_if_1)] (the broadcast top), which satisfies both inequalities and was
   spuriously refused by the forced equation. - [[4 <= vv], [[vv; 1] <= vv]] stays refused: the
   attempt solves [vv = 3(default)], and the incomplete merge refuses [4 <= 3] rather than searching
   for [1(bcast_if_1)]. - [[[vv; 0] <= vv], [4 <= vv]] stays accepted with [vv = 4(default)]. -
   [[[u; vv] <= vv], [[u; B(1)] <= vv], [u = 0(default)]] (with [u] emptiable) is refused: the
   attempt solves [vv = 1(default)], [u = 0] erases [u], [glb2 <= vv] and [vv = glb2] both reduce to
   [1(default)] and pass, while the re-checked incoming [res <= vv] reads [1(bcast_if_1) <=
   1(default)] and fails. *)
let test_glb_merge_solving_operand () =
  Stdio.printf "GLB merge whose equality attempt solves the operand variable\n";
  let ineq vv res =
    Row.Dim_ineq { res; opnd = Row.Var vv; from_ = Sexp.List []; origin = dummy_origin }
  in
  let bcast d = Row.get_bcast_dim ~d () in
  let dim d = Row.get_dim ~d ~basis:"default" () in
  let check_refused ?emptiable_vars name cs =
    report name ~expect:Raised (run ?emptiable_vars ~stage:Stage4 cs)
  in
  let check_both_orders name mk ~check =
    List.iter
      [ (false, name); (true, name ^ " (reversed)") ]
      ~f:(fun (rev, label) ->
        let vv = Row.get_var () in
        let c1, c2 = mk vv in
        check label vv (if rev then [ c2; c1 ] else [ c1; c2 ]))
  in
  check_both_orders "[B(3) <= vv], [[vv; B(2)] <= vv]"
    (fun vv -> (ineq vv (bcast 3), ineq vv (Row.Concat [ Row.Var vv; bcast 2 ])))
    ~check:(fun label vv cs -> check_accepted label cs ~checks:[ ("vv", vv, "1(bcast_if_1)") ]);
  check_both_orders "[4 <= vv], [[vv; 1] <= vv]"
    (fun vv -> (ineq vv (dim 4), ineq vv (Row.Concat [ Row.Var vv; dim 1 ])))
    ~check:(fun label _vv cs -> check_refused (label ^ " at stage 4 is refused") cs);
  check_both_orders "[[vv; 0] <= vv], [4 <= vv]"
    (fun vv -> (ineq vv (Row.Concat [ Row.Var vv; dim 0 ]), ineq vv (dim 4)))
    ~check:(fun label vv cs -> check_accepted label cs ~checks:[ ("vv", vv, "4(default)") ]);
  (* Keep [u = 0(default)] last: placing it between the two bounds triggers a pre-existing base
     [assert false] when [s_dim_one] collapses [v]'s stored GLB [[u; v]] to [Var v]. *)
  let u = Row.get_var () and vv = Row.get_var () in
  let emptiable_vars = Set.add Row.dim_var_set_empty u in
  check_refused ~emptiable_vars "[[u; vv] <= vv], [[u; B(1)] <= vv], [u = 0] at stage 4 is refused"
    [
      ineq vv (Row.Concat [ Row.Var u; Row.Var vv ]);
      ineq vv (Row.Concat [ Row.Var u; bcast 1 ]);
      Row.Dim_eq { d1 = Row.Var u; d2 = dim 0; origin = dummy_origin };
    ];
  (* Companion control: replacing [B(1)] with [1(default)] succeeds, confirming the refusal above
     comes from [1(bcast_if_1) <= 1(default)] and not from [u = 0(default)]. *)
  let u = Row.get_var () and vv = Row.get_var () in
  let emptiable_vars = Set.add Row.dim_var_set_empty u in
  check_accepted ~emptiable_vars "[[u; vv] <= vv], [[u; 1] <= vv], [u = 0]"
    [
      ineq vv (Row.Concat [ Row.Var u; Row.Var vv ]);
      ineq vv (Row.Concat [ Row.Var u; dim 1 ]);
      Row.Dim_eq { d1 = Row.Var u; d2 = dim 0; origin = dummy_origin };
    ]
    ~checks:[ ("u", u, "0(default)"); ("vv", vv, "1(default)") ]

(* gh-ocannl-2860 — when the stage-4 equality attempt solves another variable [w] linked to a
   still-bounded operand [v], [commit] reads [v]'s post-attempt entry directly (deleting [?from]).
   In [w <= v; [x; t] <= v; [w; t] <= v] (with [t] discardable), [unify_dim] cancels [t] and solves
   [w := x], dropping [w] from [v.res] while re-emitting [x <= v]. The closing equation then binds
   [v := [x; t]], and [x <= [x; t]] defers once. Reading [before_attempt] put [w] back in [v.res],
   duplicating the deferred inequality ([2] left instead of [1]). A second fixture flags [v] as a
   parameter before the merge and adds [y <= v] in the same pass, verifying that [commit]'s entry
   preserves [is_in_param] for [y]. *)
let test_glb_merge_bounded_operand_linked_var () =
  Stdio.printf "GLB merge solving a variable linked to a still-bounded operand\n";
  let ineq res opnd = Row.Dim_ineq { res; opnd; from_ = Sexp.List []; origin = dummy_origin } in
  let w = Row.get_var () and v = Row.get_var () and x = Row.get_var () and t = Row.get_var () in
  let discardable_vars = Set.add Row.dim_var_set_empty t in
  let expected_concat = Row.Concat [ Row.Var x; Row.Var t ] in
  (match
     Row.solve_inequalities ~stage:Stage4 ~discardable_vars
       [
         ineq (Row.Var w) (Row.Var v);
         ineq (Row.Concat [ Row.Var x; Row.Var t ]) (Row.Var v);
         ineq (Row.Concat [ Row.Var w; Row.Var t ]) (Row.Var v);
       ]
       Row.empty_env
   with
  | exception Row.Shape_error (msg, _) ->
      fail "linked-var bounded-operand merge was refused: %s" msg
  | leftover, env -> (
      (match Row.get_dim_from_env env w with
      | Some (Row.Var w') when Row.equal_dim_var w' x -> ()
      | _ -> fail "linked-var bounded-operand merge: expected w = Var x");
      (match Row.get_dim_from_env env v with
      | Some d when Row.equal_dim d expected_concat -> ()
      | _ -> fail "linked-var bounded-operand merge: expected v = [x; t]");
      match leftover with
      | [ Row.Dim_ineq { res; opnd; _ } ]
        when Row.equal_dim res (Row.Var x) && Row.equal_dim opnd expected_concat ->
          Stdio.printf
            "  PASS: w <= v, [x; t] <= v, [w; t] <= v leaves 1 deferred inequality (w = x, v = [x; \
             t])\n"
      | _ ->
          fail "linked-var bounded-operand merge: expected 1 deferred [x <= [x; t]], got %d left"
            (List.length leftover)));
  let w = Row.get_var ()
  and v = Row.get_var ()
  and x = Row.get_var ()
  and t = Row.get_var ()
  and y = Row.get_var () in
  let discardable_vars = Set.add Row.dim_var_set_empty t in
  let _pending, env1 =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Terminal_dim (true, Row.Var v, dummy_origin) ]
      Row.empty_env
  in
  (match
     Row.solve_inequalities ~stage:Stage4 ~discardable_vars
       [
         ineq (Row.Var w) (Row.Var v);
         ineq (Row.Concat [ Row.Var x; Row.Var t ]) (Row.Var v);
         ineq (Row.Concat [ Row.Var w; Row.Var t ]) (Row.Var v);
         ineq (Row.Var y) (Row.Var v);
       ]
       env1
   with
  | exception Row.Shape_error (msg, _) -> fail "linked-var param-flag fixture was refused: %s" msg
  | _leftover, env -> (
      match Row.find_dim_entry env y with
      | Some (Bounds_dim { is_in_param = true; _ }) ->
          Stdio.printf "  PASS: y <= v after linked-var merge preserves is_in_param on y\n"
      | _ -> fail "linked-var param-flag fixture: expected y to inherit is_in_param = true"));
  (* Zero-padded concat GLB in the same pass as a later concrete bound: [[w; 0] <= v; [x] <= v; 4 <=
     v]. The first merge solves [x := [w; 0]]; [visit_dims_for_dim] visits [v] (in [pending_dims])
     and [s_dim_one] collapses [v]'s GLB [[w; 0]] to bare [Var w]. Keeping [~glb:glb2] on the
     bounded commit prevents [4 <= v] from hitting [solve_dim_ineq]'s [Var] assertion. *)
  let w = Row.get_var () and x = Row.get_var () and v = Row.get_var () in
  let dim d = Row.get_dim ~d ~basis:"default" () in
  check_accepted "[w; 0] <= v, [x] <= v, 4 <= v"
    [
      ineq (Row.Concat [ Row.Var w; dim 0 ]) (Row.Var v);
      ineq (Row.Concat [ Row.Var x ]) (Row.Var v);
      ineq (dim 4) (Row.Var v);
    ]
    ~checks:[ ("w", w, "4(default)"); ("x", x, "4(default)"); ("v", v, "4(default)") ]

(* Shared Row-level test fixtures for gh-ocannl-2916. *)
module Row_fixtures = struct
  let dim ?(basis = Row.default_basis) d = Row.get_dim ~d ~basis ()
  let bcast d = Row.get_bcast_dim ~d ()
  let eq d1 d2 = Row.Dim_eq { d1; d2; origin = dummy_origin }
  let ineq res opnd = Row.Dim_ineq { res; opnd; from_ = Sexp.List []; origin = dummy_origin }
  let site : Row.fixed_index_site = { spec = "4 => 0"; kind = `Input }

  let at_least ?(sites = [ site ]) d d_min =
    Row.Dim_constr { d; constr = At_least_dim { d_min; sites }; origin = dummy_origin }

  let solve_env ?emptiable_vars ?non_zero_vars ~stage cs env =
    try `Ok (Row.solve_inequalities ~stage ?emptiable_vars ?non_zero_vars cs env)
    with Row.Shape_error (msg, _) -> `Refused msg

  let solve_steps ?emptiable_vars ~stage steps =
    List.fold steps
      ~init:(`Ok ([], Row.empty_env))
      ~f:(fun acc cs ->
        match acc with
        | `Ok (pending, env) -> solve_env ?emptiable_vars ~stage (pending @ cs) env
        | `Refused _ as err -> err)

  let run_closing ?emptiable_vars cs =
    let stages = [ (Row.Stage1, cs); (Stage4, []); (Stage6a, []); (Stage6b, []); (Stage7, []) ] in
    List.fold stages
      ~init:(`Ok ([], Row.empty_env))
      ~f:(fun acc (stage, extra) ->
        match acc with
        | `Ok (pending, env) -> solve_env ?emptiable_vars ~stage (pending @ extra) env
        | `Refused _ as err -> err)

  let closed_shape dims =
    Row.Shape_row
      ( {
          beg_dims = [];
          dims;
          bcast = Broadcastable;
          prov = Row.provenance ~sh_id:2916 ~kind:`Output;
        },
        dummy_origin )

  let has_dim env vv expected = String.equal (binding env vv) expected
  let bool_pairs = List.cartesian_product [ false; true ] [ false; true ]
end

(* gh-ocannl-2916: an [At_least_dim] meeting an open [Concat] or [Affine] stays on the worklist
   until the extent is known, then checks the whole extent (or attaches if it reduces to a [Var], or
   discharges immediately for a rigid symbolic concat). *)
let test_concat_at_least_dim_retained () =
  let open Verdict.Claims in
  let open Row_fixtures in
  let has_pending_min ~d_min ~site = function
    | [ Row.Dim_constr { d = Row.Concat _; constr = At_least_dim { d_min = d; sites }; _ } ] ->
        d = d_min && List.mem sites site ~equal:(fun a b -> Row.compare_fixed_index_site a b = 0)
    | _ -> false
  in
  let refused_naming ~d_min = function
    | `Refused msg ->
        String.is_substring msg ~substring:"At_least_dim"
        && String.is_substring msg ~substring:(Int.to_string d_min)
    | `Ok _ -> false
  in
  (* Direct equality [v = [x; y]] + [At_least_dim(v, 5)]: staged solves in both arrival orders and
     both component sizing orders. *)
  p_all ~min:4
    "v = [x; y] and At_least_dim(v, 5) keep 1 pending minimum with site, then refuse x = 2, y = 2"
    bool_pairs ~f:(fun (min_first, rev_sizes) ->
      let v = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
      let c_min = at_least (Row.Var v) 5 in
      let c_eq = eq (Row.Var v) (Row.Concat [ Row.Var x; Row.Var y ]) in
      let init = if min_first then [ c_min; c_eq ] else [ c_eq; c_min ] in
      match solve_env ~stage:Stage4 init Row.empty_env with
      | `Ok (pending, env) when has_pending_min ~d_min:5 ~site pending ->
          let sizes =
            if rev_sizes then [ eq (Row.Var y) (dim 2); eq (Row.Var x) (dim 2) ]
            else [ eq (Row.Var x) (dim 2); eq (Row.Var y) (dim 2) ]
          in
          refused_naming ~d_min:5 (solve_env ~stage:Stage4 (pending @ sizes) env)
      | _ -> false);
  p_all ~min:2 "companion boundary: v = [x; y], At_least_dim(v, 4), x = 2, y = 2 solves v = 4"
    [ false; true ] ~f:(fun min_first ->
      let v = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
      let c_min = at_least (Row.Var v) 4 in
      let c_eq = eq (Row.Var v) (Row.Concat [ Row.Var x; Row.Var y ]) in
      let init = if min_first then [ c_min; c_eq ] else [ c_eq; c_min ] in
      match solve_env ~stage:Stage4 init Row.empty_env with
      | `Ok (pending, env) when has_pending_min ~d_min:4 ~site pending -> (
          match
            solve_env ~stage:Stage4
              (pending @ [ eq (Row.Var x) (dim 2); eq (Row.Var y) (dim 2) ])
              env
          with
          | `Ok ([], env) ->
              has_dim env x "2(default)" && has_dim env y "2(default)" && has_dim env v "4(default)"
          | _ -> false)
      | _ -> false);
  p_all ~min:2
    "companion non-distributing: v = [x; y], At_least_dim(v, 5), x = 2, y = 3 solves v = 5"
    [ false; true ] ~f:(fun rev_sizes ->
      let v = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
      match
        solve_env ~stage:Stage4
          [ at_least (Row.Var v) 5; eq (Row.Var v) (Row.Concat [ Row.Var x; Row.Var y ]) ]
          Row.empty_env
      with
      | `Ok (pending, env) when has_pending_min ~d_min:5 ~site pending -> (
          let sizes =
            if rev_sizes then [ eq (Row.Var y) (dim 3); eq (Row.Var x) (dim 2) ]
            else [ eq (Row.Var x) (dim 2); eq (Row.Var y) (dim 3) ]
          in
          match solve_env ~stage:Stage4 (pending @ sizes) env with
          | `Ok ([], env) ->
              has_dim env x "2(default)" && has_dim env y "3(default)" && has_dim env v "5(default)"
          | _ -> false)
      | _ -> false);
  (* Issue's bound-merge route at Stage4: At_least_dim(v, 5), [x; y] <= v, [v] <= v, x <= 2, y <= 2,
     in both bound arrival orders and both minimum placements (staged and single-pass). *)
  p_all ~min:4
    "issue bound-merge route: At_least_dim(v, 5), [x; y] <= v, [v] <= v, then x <= 2, y <= 2 \
     refuses naming 5"
    bool_pairs ~f:(fun (min_first, rev_bounds) ->
      let v = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
      let c_min = at_least (Row.Var v) 5 in
      let b1 = ineq (Row.Concat [ Row.Var x; Row.Var y ]) (Row.Var v) in
      let b2 = ineq (Row.Concat [ Row.Var v ]) (Row.Var v) in
      let bounds = if rev_bounds then [ b2; b1 ] else [ b1; b2 ] in
      let init = if min_first then c_min :: bounds else bounds @ [ c_min ] in
      match solve_env ~stage:Stage4 init Row.empty_env with
      | `Ok (pending, env) when has_pending_min ~d_min:5 ~site pending ->
          let sizes = [ ineq (Row.Var x) (dim 2); ineq (Row.Var y) (dim 2) ] in
          refused_naming ~d_min:5 (solve_env ~stage:Stage4 (pending @ sizes) env)
      | _ -> false);
  p_all ~min:2 "issue bound-merge route companion: x <= 3, y <= 2 accepts with x = 3, y = 2, v = 5"
    [ false; true ] ~f:(fun rev_bounds ->
      let v = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
      let b1 = ineq (Row.Concat [ Row.Var x; Row.Var y ]) (Row.Var v) in
      let b2 = ineq (Row.Concat [ Row.Var v ]) (Row.Var v) in
      let bounds = if rev_bounds then [ b2; b1 ] else [ b1; b2 ] in
      let all =
        (at_least (Row.Var v) 5 :: bounds) @ [ ineq (Row.Var x) (dim 3); ineq (Row.Var y) (dim 2) ]
      in
      match solve_env ~stage:Stage4 all Row.empty_env with
      | `Ok ([], env) ->
          has_dim env x "3(default)" && has_dim env y "2(default)" && has_dim env v "5(default)"
      | _ -> false);
  (* Stage 6/7 closing route: single bound [x; y] <= v with use-site bounds 2 <= x, 2 <= y closed by
     Shape_row through closing stages refuses (and 3 <= x, 2 <= y accepts with v = 5). *)
  p_all ~min:2 "Stage 6/7 closure: At_least_dim(v, 5), [x; y] <= v, 2 <= x, 2 <= y refuses naming 5"
    [ false; true ] ~f:(fun min_first ->
      let v = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
      List.iter [ x; y ] ~f:Row.add_resolve_at_use_dim;
      let c_min = at_least (Row.Var v) 5 in
      let rest =
        [
          ineq (Row.Concat [ Row.Var x; Row.Var y ]) (Row.Var v);
          ineq (dim 2) (Row.Var x);
          ineq (dim 2) (Row.Var y);
          closed_shape [ Row.Var v; Row.Var x; Row.Var y ];
        ]
      in
      let cs = if min_first then c_min :: rest else rest @ [ c_min ] in
      match run_closing cs with
      | `Refused msg -> String.is_substring msg ~substring:"5"
      | `Ok _ -> false);
  p "Stage 6/7 closure companion: 3 <= x, 2 <= y accepts with x = 3, y = 2, v = 5"
    (let v = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
     List.iter [ x; y ] ~f:Row.add_resolve_at_use_dim;
     let cs =
       [
         at_least (Row.Var v) 5;
         ineq (Row.Concat [ Row.Var x; Row.Var y ]) (Row.Var v);
         ineq (dim 3) (Row.Var x);
         ineq (dim 2) (Row.Var y);
         closed_shape [ Row.Var v; Row.Var x; Row.Var y ];
       ]
     in
     match run_closing cs with
     | `Ok ([], env) ->
         has_dim env x "3(default)" && has_dim env y "2(default)" && has_dim env v "5(default)"
     | _ -> false);
  (* Rigid symbolic concat: solved_extent_of_dim checks immediately and discharges when met. *)
  p "rigid symbolic concat [Sym(4); 2] discharges At_least_dim 5 and refuses At_least_dim 7"
    (let open Operation.DSL_modules in
     let s, _ = Ir.Indexing.get_static_symbol ~static_range:4 Ir.Indexing.Empty in
     let c = Row.Concat [ Row.get_sym_dim s; dim 2 ] in
     let ok_5 =
       match solve_env ~stage:Stage4 [ at_least c 5 ] Row.empty_env with
       | `Ok ([], _) -> true
       | _ -> false
     in
     let ref_7 = refused_naming ~d_min:7 (solve_env ~stage:Stage4 [ at_least c 7 ] Row.empty_env) in
     ok_5 && ref_7);
  (* Tensor-level pin for Defect 1: open replacement [a => a^b] on length-2 input, consumer [4 => 0]
     (requires At_least_dim 5), then [Shape.set_dim b 2]. Must refuse in [finish_inference] BEFORE
     closure publication (not merely when [derive_projections] re-solves after publishing size
     4). *)
  p
    "tensor-level: a => a^b (a = 2, set_dim b = 2) with fixed index 4 => 0 refuses before closure \
     publication"
    (Tensor.unsafe_reinitialize ();
     let open Operation.DSL_modules in
     let x = NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ 2 ] () in
     let b = Shape.get_variable_ref "b" in
     let c = NTDSL.einsum1 ~capture_dims:[ b ] "a => a^b" x () in
     let idx = NTDSL.einsum1 "4 => 0" c () in
     Shape.set_dim b 2;
     let published = ref false in
     let outcome =
       Shape.For_testing.with_closure_publication_hook
         (fun () -> published := true)
         (fun () ->
           try
             ignore (Shape.to_dims idx.Tensor.shape : int array);
             `Ok ()
           with Row.Shape_error (msg, _) -> `Refused msg)
     in
     (not !published) && refused_naming ~d_min:5 outcome);
  p "tensor-level companion: a => a^b (a = 2, set_dim b = 2) with fixed index 3 => 0 publishes [4]"
    (Tensor.unsafe_reinitialize ();
     let open Operation.DSL_modules in
     let x = NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ 2 ] () in
     let b = Shape.get_variable_ref "b" in
     let c = NTDSL.einsum1 ~capture_dims:[ b ] "a => a^b" x () in
     let idx = NTDSL.einsum1 "3 => 0" c () in
     Shape.set_dim b 2;
     let published = ref false in
     let c_dims, idx_dims =
       Shape.For_testing.with_closure_publication_hook
         (fun () -> published := true)
         (fun () -> (Shape.to_dims c.Tensor.shape, Shape.to_dims idx.Tensor.shape))
     in
     !published && Array.equal Int.equal c_dims [| 4 |] && Array.equal Int.equal idx_dims [| 1 |]);
  (* Retained whole-sum minimum must not count as a competing basis relation in
     [concat_bounded_waiting]: [[u; 4_a] = [k; 2_a]] with plain GLBs [u = 3_default, k = 5_default]
     still closes jointly when [At_least_dim([u; 4_a], 5)] is present. *)
  p
    "retained At_least_dim on [u; 4_a] does not disable joint concat closure for plain GLBs u = 3, \
     k = 5"
    (let u = Row.get_var () and k = Row.get_var () in
     let lhs = Row.Concat [ Row.Var u; dim ~basis:"a" 4 ]
     and rhs = Row.Concat [ Row.Var k; dim ~basis:"a" 2 ] in
     let cs =
       [
         eq lhs rhs;
         at_least lhs 5;
         ineq (dim 5) (Row.Var k);
         ineq (dim 3) (Row.Var u);
         closed_shape [ Row.Var u; Row.Var k ];
       ]
     in
     match run_closing cs with
     | `Ok ([], env) -> has_dim env u "3(default)" && has_dim env k "5(default)"
     | _ -> false);
  (* Zero erasure exposing an open affine component in both orders: (a) affine inside concat before
     [y = 0], and (b) [At_least_dim([x; y], 5)] + [y = 0] attaching to [x], followed by [x = 2*z].
     Both retain the whole minimum 5 and refuse [z = 2] (extent 4) while accepting [z = 3] (extent
     6). *)
  p_all ~min:2
    "zero erasure exposing open affine (both orders): retains minimum 5, refuses z = 2, accepts z \
     = 3"
    [ false; true ] ~f:(fun bind_after_erasure ->
      let run_case z_size =
        let y = Row.get_var () and z = Row.get_var () in
        let emptiable_vars = Set.add Row.dim_var_set_empty y in
        let aff = Row.Affine { stride = 2; over = Row.Var z; conv = None; stride_offset = 0 } in
        let steps =
          if bind_after_erasure then
            let x = Row.get_var () in
            [
              [ at_least (Row.Concat [ Row.Var x; Row.Var y ]) 5; eq (Row.Var y) (dim 0) ];
              [ eq (Row.Var x) aff ];
              [ eq (Row.Var z) (dim z_size) ];
            ]
          else
            [
              [ at_least (Row.Concat [ aff; Row.Var y ]) 5; eq (Row.Var y) (dim 0) ];
              [ eq (Row.Var z) (dim z_size) ];
            ]
        in
        solve_steps ~emptiable_vars ~stage:Stage4 steps
      in
      let ref_2 = refused_naming ~d_min:5 (run_case 2) in
      let ok_3 = match run_case 3 with `Ok ([], _) -> true | _ -> false in
      ref_2 && ok_3);
  (* Zero erasure exposing an unpadded window with an unsolved kernel: must defer until [k] solves
     rather than applying a plain-stride fallback against [over = Dim 1]. *)
  p
    "zero erasure exposing open-kernel unpadded window: At_least_dim([(1*1)<+k; y], 5), y = 0 \
     accepts k = 5 and refuses k = 4"
    (let run_case k_size =
       let y = Row.get_var () and k = Row.get_var () in
       let emptiable_vars = Set.add Row.dim_var_set_empty y in
       let window =
         Row.Affine
           {
             stride = 1;
             over = dim 1;
             conv = Some { dilation = 1; kernel = Row.Var k; use_padding = false };
             stride_offset = 0;
           }
       in
       solve_steps ~emptiable_vars ~stage:Stage4
         [
           [ at_least (Row.Concat [ window; Row.Var y ]) 5; eq (Row.Var y) (dim 0) ];
           [ eq (Row.Var k) (dim k_size) ];
         ]
     in
     let ok_5 = match run_case 5 with `Ok ([], _) -> true | _ -> false in
     let ref_4 = refused_naming ~d_min:5 (run_case 4) in
     ok_5 && ref_4)

(* gh-ocannl-2916: neutral zero-padded equalities ([y; 0] = [x; 0], [y; 0] <= v & [x; 0] <= v, Var x
   = [x; 0]) solve cleanly without triggering the occurs check or demoting to broadcast 1, while
   tagged zeros keep their basis claim and genuine cycles stay refused. Reachability note:
   [Shape.concat_component_dim] rejects literal 0 segments in einsum specs and [s_dim_one] already
   erases solved 0 captures, so Defect 2 is pinned at the [Row] solver layer. *)
let test_concat_zero_padded_equality () =
  let open Verdict.Claims in
  let open Row_fixtures in
  (* Direct equality [y; 0] = [x; 0] (trailing, leading, mixed, nested, and bcast_if_1 zero) in both
     orientations and both sizing choices. *)
  p_all ~min:4 "[y; 0] = [x; 0] solves y = x in both orientations and sizes both to 4(default)"
    bool_pairs ~f:(fun (flip, size_y) ->
      let x = Row.get_var () and y = Row.get_var () in
      let lhs = Row.Concat [ Row.Var y; dim 0 ] and rhs = Row.Concat [ Row.Var x; dim 0 ] in
      let c = if flip then eq rhs lhs else eq lhs rhs in
      match solve_env ~stage:Stage4 [ c ] Row.empty_env with
      | `Ok ([], env) -> (
          let size = if size_y then eq (Row.Var y) (dim 4) else eq (Row.Var x) (dim 4) in
          match solve_env ~stage:Stage4 [ size ] env with
          | `Ok ([], env) -> has_dim env x "4(default)" && has_dim env y "4(default)"
          | _ -> false)
      | _ -> false);
  p_all ~min:4 "leading, mismatched, nested, and bcast_if_1 neutral zero padding solve y = x"
    [
      (fun x y -> (Row.Concat [ dim 0; Row.Var y ], Row.Concat [ dim 0; Row.Var x ]));
      (fun x y -> (Row.Concat [ dim 0; Row.Var y ], Row.Concat [ Row.Var x; dim 0 ]));
      (fun x y -> (Row.Concat [ Row.Var y; Row.Concat [ dim 0 ] ], Row.Concat [ Row.Var x; dim 0 ]));
      (fun x y -> (Row.Concat [ Row.Var y; bcast 0 ], Row.Concat [ Row.Var x; bcast 0 ]));
    ]
    ~f:(fun mk ->
      let x = Row.get_var () and y = Row.get_var () in
      let lhs, rhs = mk x y in
      match solve_env ~stage:Stage4 [ eq lhs rhs ] Row.empty_env with
      | `Ok ([], env) -> (
          match solve_env ~stage:Stage4 [ eq (Row.Var x) (dim 4) ] env with
          | `Ok ([], env) -> has_dim env x "4(default)" && has_dim env y "4(default)"
          | _ -> false)
      | _ -> false);
  (* Symmetric padded equality with emptiable components sized to [0_(bcast_if_1)] or [0_rgb]: must
     accept in both orders (equality first or sizes first) with matching bindings. *)
  p_all ~min:4
    "emptiable [y; 0] = [x; 0] with x = y = 0(bcast_if_1) or 0(rgb) accepts in both orders"
    (List.cartesian_product
       [ (bcast 0, "0(bcast_if_1)"); (dim ~basis:"rgb" 0, "0(rgb)") ]
       [ false; true ])
    ~f:(fun ((zero_d, expected), eq_first) ->
      let x = Row.get_var () and y = Row.get_var () in
      let emptiable_vars = Set.add (Set.add Row.dim_var_set_empty x) y in
      let c_eq = [ eq (Row.Concat [ Row.Var y; dim 0 ]) (Row.Concat [ Row.Var x; dim 0 ]) ] in
      let c_sizes = [ eq (Row.Var x) zero_d; eq (Row.Var y) zero_d ] in
      let steps = if eq_first then [ c_eq; c_sizes ] else [ c_sizes; c_eq ] in
      match solve_steps ~emptiable_vars ~stage:Stage4 steps with
      | `Ok ([], env) -> has_dim env x expected && has_dim env y expected
      | _ -> false);
  (* Bound merge: [y; 0] <= v, [x; 0] <= v in both arrival orders solves v = x = y (no demotion to
     1(bcast_if_1)). *)
  p_all ~min:4
    "bound merge [y; 0] <= v, [x; 0] <= v does not demote to broadcast 1; sizing x or y gives 4"
    bool_pairs ~f:(fun (flip, size_y) ->
      let v = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
      let b1 = ineq (Row.Concat [ Row.Var y; dim 0 ]) (Row.Var v) in
      let b2 = ineq (Row.Concat [ Row.Var x; dim 0 ]) (Row.Var v) in
      let bounds = if flip then [ b2; b1 ] else [ b1; b2 ] in
      match solve_env ~stage:Stage4 bounds Row.empty_env with
      | `Ok ([], env) -> (
          let not_demoted = not (has_dim env v "1(bcast_if_1)") in
          let size = if size_y then eq (Row.Var y) (dim 4) else eq (Row.Var x) (dim 4) in
          match solve_env ~stage:Stage4 [ size ] env with
          | `Ok ([], env) ->
              not_demoted && has_dim env x "4(default)" && has_dim env y "4(default)"
              && has_dim env v "4(default)"
          | _ -> false)
      | _ -> false);
  (* Direct identity Var x = [x; 0] and bound merge [x; 0] <= v, [x] <= v. *)
  p_all ~min:2 "Var x = [x; 0] solves in both orientations without occurs check" [ false; true ]
    ~f:(fun flip ->
      let x = Row.get_var () in
      let c =
        if flip then eq (Row.Concat [ Row.Var x; dim 0 ]) (Row.Var x)
        else eq (Row.Var x) (Row.Concat [ Row.Var x; dim 0 ])
      in
      match solve_env ~stage:Stage4 [ c; eq (Row.Var x) (dim 4) ] Row.empty_env with
      | `Ok ([], env) -> has_dim env x "4(default)"
      | _ -> false);
  p_all ~min:2 "bound merge [x; 0] <= v, [x] <= v solves v = x = 4 in both arrival orders"
    [ false; true ] ~f:(fun flip ->
      let v = Row.get_var () and x = Row.get_var () in
      let b1 = ineq (Row.Concat [ Row.Var x; dim 0 ]) (Row.Var v) in
      let b2 = ineq (Row.Concat [ Row.Var x ]) (Row.Var v) in
      let bounds = if flip then [ b2; b1 ] else [ b1; b2 ] in
      match solve_env ~stage:Stage4 bounds Row.empty_env with
      | `Ok (pending, env) -> (
          let not_demoted = not (has_dim env v "1(bcast_if_1)") in
          match solve_env ~stage:Stage4 (pending @ [ eq (Row.Var x) (dim 4) ]) env with
          | `Ok ([], env) -> not_demoted && has_dim env x "4(default)" && has_dim env v "4(default)"
          | _ -> false)
      | _ -> false);
  (* Controls: tagged zero keeps its basis claim; genuine cycles stay refused by occurs check. *)
  p "tagged zero control: [y; 0(rgb)] = [x; 0(rgb)], x = 3(hsv) is refused"
    (let x = Row.get_var () and y = Row.get_var () in
     let lhs = Row.Concat [ Row.Var y; dim ~basis:"rgb" 0 ] in
     let rhs = Row.Concat [ Row.Var x; dim ~basis:"rgb" 0 ] in
     match
       solve_env ~stage:Stage4 [ eq lhs rhs; eq (Row.Var x) (dim ~basis:"hsv" 3) ] Row.empty_env
     with
     | `Refused msg -> String.is_substring msg ~substring:"conflicting dimension bases"
     | `Ok _ -> false);
  p_all ~min:4 "genuine occurs-check controls: x = [x; 1] and x = [x; x] stay refused" bool_pairs
    ~f:(fun (flip, self_dup) ->
      let x = Row.get_var () in
      let rhs = Row.Concat [ Row.Var x; (if self_dup then Row.Var x else dim 1) ] in
      let c = if flip then eq rhs (Row.Var x) else eq (Row.Var x) rhs in
      match solve_env ~stage:Stage4 [ c ] Row.empty_env with
      | `Refused msg -> String.is_substring msg ~substring:"occurs check"
      | `Ok _ -> false);
  (* Self-bound GLBs (direct [[v; 0] <= v], [[v; 0] <= v] normalized to [Var v] by an unrelated [w =
     7] visit, and [[v; y] <= v] normalized to [Var v] by an emptiable [y = 0]) must all close [v]
     to [5(default)] at Stage 7 rather than stalling. *)
  p_all ~min:3
    "self-bound GLB (raw [v; 0], unrelated w = 7 visit, or [v; y] with y = 0) closes v to \
     5(default) at Stage 7" [ `Raw; `Unrelated_visit; `Emptiable_y ] ~f:(fun mode ->
      let v = Row.get_var () in
      let c_min = at_least ~sites:[] (Row.Var v) 5 in
      let emptiable_vars, extra, shape_dims =
        match mode with
        | `Raw -> (None, [ ineq (Row.Concat [ Row.Var v; dim 0 ]) (Row.Var v) ], [ Row.Var v ])
        | `Unrelated_visit ->
            let w = Row.get_var () in
            ( None,
              [ ineq (Row.Concat [ Row.Var v; dim 0 ]) (Row.Var v); eq (Row.Var w) (dim 7) ],
              [ Row.Var v ] )
        | `Emptiable_y ->
            let y = Row.get_var () in
            ( Some (Set.add Row.dim_var_set_empty y),
              [ ineq (Row.Concat [ Row.Var v; Row.Var y ]) (Row.Var v); eq (Row.Var y) (dim 0) ],
              [ Row.Var v ] )
      in
      match run_closing ?emptiable_vars ((c_min :: extra) @ [ closed_shape shape_dims ]) with
      | `Ok ([], env) -> has_dim env v "5(default)"
      | _ -> false);
  (* Bare-variable identity [x = [x; 0_default]] with explicit zeros: parameterized across direct
     emptiable [x], late emptiable alias [v = w] (only [w] emptiable), and incremental emptiable
     permission arriving later. Refuses [0_rgb] and accepts [0_default] in both arrival orders. *)
  p_all ~min:6
    "bare-variable v = [v; 0_default] refuses 0_rgb and accepts 0_default in both orders (direct, \
     late alias, incremental permission)"
    (List.cartesian_product [ `Direct; `Late_alias; `Incremental_perm ] [ false; true ])
    ~f:(fun (mode, id_first) ->
      let run_zero zero_d =
        match mode with
        | `Direct ->
            let x = Row.get_var () in
            let emptiable_vars = Set.add Row.dim_var_set_empty x in
            let c_id = [ eq (Row.Var x) (Row.Concat [ Row.Var x; dim 0 ]) ] in
            let c_zero = [ eq (Row.Var x) zero_d ] in
            let steps = if id_first then [ c_id; c_zero ] else [ c_zero; c_id ] in
            (x, solve_steps ~emptiable_vars ~stage:Stage4 steps)
        | `Late_alias ->
            let v = Row.get_var () and w = Row.get_var () in
            let emptiable_vars = Set.add Row.dim_var_set_empty w in
            let c_id = [ eq (Row.Var v) (Row.Concat [ Row.Var v; dim 0 ]) ] in
            let c_alias_zero = [ eq (Row.Var v) (Row.Var w); eq (Row.Var w) zero_d ] in
            let steps = if id_first then [ c_id; c_alias_zero ] else [ c_alias_zero; c_id ] in
            (v, solve_steps ~emptiable_vars ~stage:Stage4 steps)
        | `Incremental_perm ->
            let x = Row.get_var () in
            let perm = Set.add Row.dim_var_set_empty x in
            let c_id = [ eq (Row.Var x) (Row.Concat [ Row.Var x; dim 0 ]) ] in
            let c_zero = [ eq (Row.Var x) zero_d ] in
            let res =
              if id_first then
                match solve_env ~stage:Stage4 c_id Row.empty_env with
                | `Ok (pending, env) ->
                    solve_env ~emptiable_vars:perm ~stage:Stage4 (pending @ c_zero) env
                | `Refused _ as err -> err
              else solve_steps ~emptiable_vars:perm ~stage:Stage4 [ c_zero; c_id ]
            in
            (x, res)
      in
      let ref_rgb =
        match snd (run_zero (dim ~basis:"rgb" 0)) with
        | `Refused msg -> String.is_substring msg ~substring:"different bases"
        | `Ok _ -> false
      in
      let ok_default =
        let target, res = run_zero (dim 0) in
        match res with `Ok ([], env) -> has_dim env target "0(default)" | _ -> false
      in
      ref_rgb && ok_default)

let () =
  Stdio.printf "Concat dim-solver hardening regressions:\n\n";
  test_ac1_concat_glb_merge ();
  test_ac3_unequal_arity_solved ();
  test_ac3_stage_gate_defers ();
  test_glb_merge_solving_operand ();
  test_glb_merge_bounded_operand_linked_var ();
  Verdict.case "Concat At_least_dim retention (gh-ocannl-2916)" test_concat_at_least_dim_retained;
  Verdict.case "Zero-padded concat equality (gh-ocannl-2916)" test_concat_zero_padded_equality
