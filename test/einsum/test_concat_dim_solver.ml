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
let run ~stage cs : outcome =
  try
    match Row.solve_inequalities ~stage cs Row.empty_env with
    | [], _ -> Solved
    | leftover, _ -> Deferred (List.length leftover)
  with Row.Shape_error _ -> Raised

let report name ~(expect : outcome) (actual : outcome) =
  if equal_outcome expect actual then
    Stdio.printf "  PASS: %s [%s]\n" name (outcome_to_string actual)
  else fail "%s (expected %s, got %s)" name (outcome_to_string expect) (outcome_to_string actual)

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
  let binding env vv =
    match Row.get_dim_from_env env vv with
    | Some (Row.Dim { d; basis; _ }) -> Printf.sprintf "%d(%s)" d basis
    | Some _ -> "not a dimension"
    | None -> "unsolved"
  in
  let check_accepted ?emptiable_vars name cs ~checks =
    match Row.solve_inequalities ~stage:Stage4 ?emptiable_vars cs Row.empty_env with
    | exception Row.Shape_error (msg, _) -> fail "%s was refused: %s" name msg
    | [], env ->
        let desc =
          List.map checks ~f:(fun (label, vv, expected) ->
              let actual = binding env vv in
              if not (String.equal actual expected) then
                fail "%s (%s: expected %s, got %s)" name label expected actual;
              Printf.sprintf "%s = %s" label actual)
          |> String.concat ~sep:", "
        in
        Stdio.printf "  PASS: %s at stage 4 is accepted, %s\n" name desc
    | leftover, env ->
        let actual =
          List.map checks ~f:(fun (label, vv, _) -> Printf.sprintf "%s = %s" label (binding env vv))
          |> String.concat ~sep:", "
        in
        fail "%s (expected solved, got %d left, %s)" name (List.length leftover) actual
  in
  let check_refused ?emptiable_vars name cs =
    let actual =
      try
        match Row.solve_inequalities ~stage:Stage4 ?emptiable_vars cs Row.empty_env with
        | [], _ -> Solved
        | leftover, _ -> Deferred (List.length leftover)
      with Row.Shape_error _ -> Raised
    in
    report name ~expect:Raised actual
  in
  let check_both_orders_accepted name mk ~expect =
    List.iter
      [ (false, name); (true, name ^ " (reversed)") ]
      ~f:(fun (rev, label) ->
        let vv = Row.get_var () in
        let c1, c2 = mk vv in
        let cs = if rev then [ c2; c1 ] else [ c1; c2 ] in
        check_accepted label cs ~checks:[ ("vv", vv, expect) ])
  in
  let check_both_orders_refused name mk =
    List.iter
      [ (false, name); (true, name ^ " (reversed)") ]
      ~f:(fun (rev, label) ->
        let vv = Row.get_var () in
        let c1, c2 = mk vv in
        let cs = if rev then [ c2; c1 ] else [ c1; c2 ] in
        check_refused (label ^ " at stage 4 is refused") cs)
  in
  check_both_orders_accepted "[B(3) <= vv], [[vv; B(2)] <= vv]"
    (fun vv -> (ineq vv (bcast 3), ineq vv (Row.Concat [ Row.Var vv; bcast 2 ])))
    ~expect:"1(bcast_if_1)";
  check_both_orders_refused "[4 <= vv], [[vv; 1] <= vv]" (fun vv ->
      (ineq vv (dim 4), ineq vv (Row.Concat [ Row.Var vv; dim 1 ])));
  check_both_orders_accepted "[[vv; 0] <= vv], [4 <= vv]"
    (fun vv -> (ineq vv (Row.Concat [ Row.Var vv; dim 0 ]), ineq vv (dim 4)))
    ~expect:"4(default)";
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
  let binding env vv =
    match Row.get_dim_from_env env vv with
    | Some (Row.Dim { d; basis; _ }) -> Printf.sprintf "%d(%s)" d basis
    | Some _ -> "not a dimension"
    | None -> "unsolved"
  in
  match
    Row.solve_inequalities ~stage:Stage4
      [
        ineq (Row.Concat [ Row.Var w; dim 0 ]) (Row.Var v);
        ineq (Row.Concat [ Row.Var x ]) (Row.Var v);
        ineq (dim 4) (Row.Var v);
      ]
      Row.empty_env
  with
  | exception exn -> fail "zero-padded concat GLB batch raised: %s" (Exn.to_string exn)
  | [], env
    when String.equal (binding env w) "4(default)"
         && String.equal (binding env x) "4(default)"
         && String.equal (binding env v) "4(default)" ->
      Stdio.printf
        "  PASS: [w; 0] <= v, [x] <= v, 4 <= v at stage 4 is accepted, w = x = v = 4(default)\n"
  | leftover, env ->
      fail
        "zero-padded concat GLB batch (expected solved with w = x = v = 4(default), got %d left, w \
         = %s, x = %s, v = %s)"
        (List.length leftover) (binding env w) (binding env x) (binding env v)

let () =
  Stdio.printf "Concat dim-solver hardening regressions:\n\n";
  test_ac1_concat_glb_merge ();
  test_ac3_unequal_arity_solved ();
  test_ac3_stage_gate_defers ();
  test_glb_merge_solving_operand ();
  test_glb_merge_bounded_operand_linked_var ()
