open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2680: shape-inference refusal messages name what they refuse: 1. Unresolved parameter
   refusals (dim fallback, row fallback, empty-output check) name the parameter(s) and the bound
   that left them unsized, independent of constraint arrival order and without confusing a
   non-parameter leaf terminal for a parameter. 2. Open-row [Exact] / [reduce_row_constraint]
   refusals name both axis counts, matching the closed-row arm (gh-ocannl-2631). 3.
   [Shape.check_capture_labels] names a captured placeholder ([_] or reserved [_1]) a placeholder
   instead of "Variable ... not found". These are solver and shape-construction tests, with no
   backend. *)

type outcome = Solved | Shape_error of string | Other of string

let outcome f =
  match f () with
  | () -> Solved
  | exception Row.Shape_error (msg, _) -> Shape_error msg
  | exception exn -> Other (Stdlib.Printexc.to_string exn)

let describe = function
  | Solved -> "solved"
  | Shape_error msg -> "Shape_error: " ^ msg
  | Other exn -> "other exception: " ^ exn

let check_refused ?(absent = []) label ~needles f =
  let got = outcome f in
  Stdio.printf "%s: %s\n" label (describe got);
  let msg = match got with Shape_error msg -> Some msg | Solved | Other _ -> None in
  p (label ^ ": refused with a Shape_error") (Option.is_some msg);
  p_all ~min:1 (label ^ ": message names expected facts") needles ~f:(fun needle ->
      Option.exists msg ~f:(String.is_substring ~substring:needle));
  if not (List.is_empty absent) then
    p_none ~min:1 (label ^ ": message omits old vague text") absent ~f:(fun bad ->
        Option.exists msg ~f:(String.is_substring ~substring:bad))

let check_solved label f =
  let got = outcome f in
  Stdio.printf "%s: %s\n" label (describe got);
  p (label ^ ": solves") (match got with Solved -> true | Shape_error _ | Other _ -> false)

let dim d = Row.get_default_dim ~d ()
let origin : Row.constraint_origin list = []
let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)
let ineq res opnd = Row.Dim_ineq { res; opnd; from_ = Sexp.List []; origin }

let param_origin ~name ~kind : Row.constraint_origin =
  {
    lhs_name = name;
    lhs_kind = kind;
    rhs_name = Row.param_origin_rhs;
    rhs_kind = kind;
    operation = Some "set_terminal";
  }

let leaf_origin ~name ~kind : Row.constraint_origin =
  {
    lhs_name = name;
    lhs_kind = kind;
    rhs_name = name;
    rhs_kind = kind;
    operation = Some "terminal";
  }

let close_shape f () =
  Tensor.unsafe_reinitialize ();
  let t = f () in
  ignore (Shape.to_dims t.Tensor.shape : int array)

let test_parameter_refusals () =
  Verdict.case "parameter refusals (programs)" (fun () ->
      check_refused "lone default param alpha"
        ~needles:[ "parameter \"alpha\" (output)"; "unsolved operand variable bound" ]
        ~absent:[ "hidden dimension(s) 5" ]
        (close_shape (fun () -> TDSL.param "alpha" ()));
      check_refused "default param with a punctuated name"
        ~needles:[ "parameter \"block.weight\" (output)"; "unsolved operand variable bound" ]
        (close_shape (fun () -> TDSL.param "block.weight" ()));
      check_refused "lone uniform1 param beta"
        ~needles:[ "parameter \"beta\" (output)"; "no sizing bound" ]
        ~absent:[ "hidden dimension(s) 4" ]
        (close_shape (fun () -> TDSL.param ~param_init:(NTDSL.uniform1 ()) "beta" ()));
      check_refused "neg of default param gamma (inherited dim flag)"
        ~needles:[ "parameter \"gamma\" (output)"; "unsolved" ]
        ~absent:[ "hidden dimension(s) 5" ]
        (close_shape (fun () -> TDSL.neg (TDSL.param "gamma" ()) ()));
      check_refused "neg of uniform1 param delta (inherited row flag)"
        ~needles:[ "parameter \"delta\" (output)"; "result row bound" ]
        ~absent:[ "hidden dimension(s) 4" ]
        (close_shape (fun () -> TDSL.neg (TDSL.param ~param_init:(NTDSL.uniform1 ()) "delta" ()) ()));
      check_refused "empty parameter output in compose"
        ~needles:[ "parameter \"x.hid_layer\" (output)"; "closed empty" ]
        ~absent:[ "init_label"; "w_lin" ]
        (close_shape (fun () ->
             let c = TDSL.range_of_shape ~output_dims:[ 2 ] () in
             let w = TDSL.param ~param_init:(NTDSL.uniform1 ()) "w_lin" () in
             let param_init ?label:_ = NTDSL.uniform1 () ~label:[ "init_label" ] in
             let x = Tensor.param ~t:param_init "x.hid" ~more_label:[ "layer" ] () in
             TDSL.add c (TDSL.matmul w x ()) ()));
      (* Closing to a concrete use site merges the terminal and bound origins. Inspect the terminal
         origin there so the test distinguishes an ordinary leaf from a parameter. *)
      let output_rhs_names = ref [] in
      let focus (origin : Row.constraint_origin) =
        if
          Poly.equal origin.lhs_kind `Output
          && Option.equal String.equal origin.operation (Some "set_terminal")
        then output_rhs_names := origin.rhs_name :: !output_rhs_names;
        false
      in
      check_solved "terminal with is_param:false closes to its use site" (fun () ->
          Row.with_origin_focus focus
          @@ close_shape (fun () ->
              let frozen = NTDSL.param ~param_init:(NTDSL.uniform1 ()) "frozen" () in
              let use_site = NTDSL.range_of_shape ~output_dims:[ 2 ] () in
              NTDSL.add frozen use_site ()));
      p_all ~min:1 "terminal with is_param:false uses ordinary output provenance" !output_rhs_names
        ~f:(String.equal "frozen"));
  Verdict.case "parameter refusals (direct solver)" (fun () ->
      (* Provenance from [register_parameter_output] alone, with empty terminal origin, tested in
         both Var/Var arrival orders. *)
      let run_dim_order order =
        Tensor.unsafe_reinitialize ();
        let a = Row.get_var () and p = Row.get_var () and q = Row.get_var () in
        let param_row : Row.t =
          {
            beg_dims = [];
            dims = [ Var p ];
            bcast = Row_var (Row.get_row_var ());
            prov = Row.empty_provenance;
          }
        in
        Row.register_parameter_output param_row [ param_origin ~name:"my_weight" ~kind:`Output ];
        let setup = [ Row.Terminal_dim (true, Var p, []) ] in
        let c1 = ineq (Var a) (Var p) and c2 = ineq (Var a) (Var q) in
        let _, env = Row.solve_inequalities ~stage:Stage1 setup Row.empty_env in
        let _, env =
          Row.solve_inequalities ~stage:Stage1
            (match order with `Param_first -> [ c1; c2 ] | `Other_first -> [ c2; c1 ])
            env
        in
        let a_row : Row.t =
          { beg_dims = []; dims = [ Var a ]; bcast = Broadcastable; prov = Row.empty_provenance }
        in
        outcome (fun () ->
            ignore
              (Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (a_row, []) ] env
                : Row.constraint_ list * Row.environment))
      in
      let o1 = run_dim_order `Param_first and o2 = run_dim_order `Other_first in
      Stdio.printf "register_parameter_output Var<=Var orders: %s; %s\n" (describe o1) (describe o2);
      p "register_parameter_output Var<=Var: both orders agree and name parameter and bound"
        (match (o1, o2) with
        | Shape_error m1, Shape_error m2 ->
            String.equal m1 m2
            && String.is_substring m1
                 ~substring:"an axis constrained by parameter \"my_weight\" (output)"
            && String.is_substring m1 ~substring:"unsolved operand variable bounds"
        | _ -> false);
      (* Two distinct parameters bounding one result axis, in both arrival orders: sorted &
         plural. *)
      let run_two_params order =
        Tensor.unsafe_reinitialize ();
        let a = Row.get_var () and p1 = Row.get_var () and p2 = Row.get_var () in
        let setup =
          [
            Row.Terminal_dim (true, Var p1, [ param_origin ~name:"p_b" ~kind:`Output ]);
            Row.Terminal_dim (true, Var p2, [ param_origin ~name:"p_a" ~kind:`Output ]);
          ]
        in
        let c1 = ineq (Var a) (Var p1) and c2 = ineq (Var a) (Var p2) in
        let _, env = Row.solve_inequalities ~stage:Stage1 setup Row.empty_env in
        let _, env =
          Row.solve_inequalities ~stage:Stage1
            (match order with `First -> [ c1; c2 ] | `Second -> [ c2; c1 ])
            env
        in
        let a_row : Row.t =
          { beg_dims = []; dims = [ Var a ]; bcast = Broadcastable; prov = Row.empty_provenance }
        in
        outcome (fun () ->
            ignore
              (Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (a_row, []) ] env
                : Row.constraint_ list * Row.environment))
      in
      let t1 = run_two_params `First and t2 = run_two_params `Second in
      Stdio.printf "two parameters bounding result orders: %s; %s\n" (describe t1) (describe t2);
      p "two parameters bounding result: both orders agree and list both parameters sorted"
        (match (t1, t2) with
        | Shape_error m1, Shape_error m2 ->
            String.equal m1 m2
            && String.is_substring m1
                 ~substring:"an axis constrained by parameters \"p_a\" (output), \"p_b\" (output)"
            && String.is_substring m1 ~substring:"unsolved operand variable bounds"
        | _ -> false);
      (* Late [Terminal_dim] arriving after [p = q] attaches provenance to the substituted [q] so
         both orders name both parameters. *)
      let run_eq_order eq_first =
        Tensor.unsafe_reinitialize ();
        let p = Row.get_var () and q = Row.get_var () in
        let eq = Row.Dim_eq { d1 = Var p; d2 = Var q; origin = [] } in
        let tp = Row.Terminal_dim (true, Var p, [ param_origin ~name:"eq_p" ~kind:`Output ]) in
        let tq = Row.Terminal_dim (true, Var q, [ param_origin ~name:"eq_q" ~kind:`Output ]) in
        let _, env =
          Row.solve_inequalities ~stage:Stage1
            (if eq_first then [ eq; tp; tq ] else [ tp; tq; eq ])
            Row.empty_env
        in
        let q_row : Row.t =
          { beg_dims = []; dims = [ Var q ]; bcast = Broadcastable; prov = Row.empty_provenance }
        in
        outcome (fun () ->
            ignore
              (Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (q_row, []) ] env
                : Row.constraint_ list * Row.environment))
      in
      let eq1 = run_eq_order true and eq2 = run_eq_order false in
      Stdio.printf "equated parameter terminals orders: %s; %s\n" (describe eq1) (describe eq2);
      p "equated parameter terminals: both orders agree and name both parameters"
        (match (eq1, eq2) with
        | Shape_error m1, Shape_error m2 ->
            String.equal m1 m2
            && String.is_substring m1
                 ~substring:"parameters \"eq_p\" (output), \"eq_q\" (output) are left unsized"
        | _ -> false);
      (* Provenance survives even when the operand parameter axis is later demoted to 1_(bcast_if_1)
         and removed from [a.opnd]; the message describes [a] as constrained by the parameter rather
         than blaming the already-sized parameter itself. *)
      check_refused "inherited provenance survives demoted operand"
        ~needles:[ "an axis constrained by parameter \"p_demoted\" (output)"; "no sizing bound" ]
        ~absent:[ "hidden dimension(s) 5"; ": parameter \"p_demoted\"" ] (fun () ->
          Tensor.unsafe_reinitialize ();
          let a = Row.get_var () and p = Row.get_var () in
          let _, env =
            Row.solve_inequalities ~stage:Stage1
              [
                Row.Terminal_dim (true, Var p, [ param_origin ~name:"p_demoted" ~kind:`Output ]);
                ineq (Var a) (Var p);
                ineq (dim 3) (Var p);
                ineq (dim 5) (Var p);
              ]
              Row.empty_env
          in
          let a_row : Row.t =
            { beg_dims = []; dims = [ Var a ]; bcast = Broadcastable; prov = Row.empty_provenance }
          in
          ignore
            (Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (a_row, []) ] env
              : Row.constraint_ list * Row.environment));
      (* A still-pending [Total_elems] reports it; a discharged self-cancelling [Total_elems] (which
         leaves [has_uniq_constr_unless] set) does not falsely claim one remains. *)
      check_refused "pending Total_elems reported on parameter dim"
        ~needles:[ "parameter \"p_tot\" (output)"; "an unsolved Total_elems constraint" ] (fun () ->
          Tensor.unsafe_reinitialize ();
          let p = Row.get_var () and u = Row.get_var () in
          let rv = Row.get_row_var () in
          let total : Row.row_constraint =
            Total_elems
              {
                numerator =
                  Strided_var
                    {
                      coeff = Utils.safe_value "gh-ocannl-2680" 4;
                      var = p;
                      denom = 1;
                      round_up = false;
                    };
                divided_by = [ u ];
                keep_axis = false;
              }
          in
          let _, env =
            Row.solve_inequalities ~stage:Stage1
              [
                Row.Terminal_dim (true, Var p, [ param_origin ~name:"p_tot" ~kind:`Output ]);
                Row.Rows_constr
                  {
                    r = One_row (Row.get_row_for_var Row.empty_provenance rv);
                    constr = total;
                    origin = [];
                  };
              ]
              Row.empty_env
          in
          let p_row : Row.t =
            { beg_dims = []; dims = [ Var p ]; bcast = Broadcastable; prov = Row.empty_provenance }
          in
          ignore
            (Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (p_row, []) ] env
              : Row.constraint_ list * Row.environment));
      check_refused "discharged self-cancelling Total_elems not falsely reported"
        ~needles:[ "parameter \"p_cancelled\" (output)"; "no sizing bound" ]
        ~absent:[ "Total_elems" ] (fun () ->
          Tensor.unsafe_reinitialize ();
          let p = Row.get_var () in
          let total : Row.row_constraint =
            Total_elems
              {
                numerator =
                  Strided_var
                    {
                      coeff = Utils.safe_value "gh-ocannl-2680" 1;
                      var = p;
                      denom = 1;
                      round_up = false;
                    };
                divided_by = [];
                keep_axis = false;
              }
          in
          let r_closed : Row.t =
            { beg_dims = []; dims = [ Var p ]; bcast = Broadcastable; prov = Row.empty_provenance }
          in
          let _, env =
            Row.solve_inequalities ~stage:Stage1
              [
                Row.Terminal_dim (true, Var p, [ param_origin ~name:"p_cancelled" ~kind:`Output ]);
                Row.Rows_constr { r = One_row r_closed; constr = total; origin = [] };
              ]
              Row.empty_env
          in
          ignore
            (Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (r_closed, []) ] env
              : Row.constraint_ list * Row.environment));
      (* Row-level terminal provenance in both arrival orders, with a non-parameter leaf terminal
         whose name must NOT be reported as a parameter. *)
      let run_row_order terminal_first =
        Tensor.unsafe_reinitialize ();
        let row v : Row.t =
          { beg_dims = []; dims = []; bcast = Row_var v; prov = Row.empty_provenance }
        in
        let row_ineq res opnd = Row.Row_ineq { res = row res; opnd = row opnd; origin = [] } in
        let rc = Row.get_row_var () and ra = Row.get_row_var () and rp = Row.get_row_var () in
        let terminal =
          Row.Terminal_row (true, row rp, [ param_origin ~name:"my_row_param" ~kind:`Output ])
        in
        let bounds = [ row_ineq rc ra; row_ineq ra rp ] in
        let _, env =
          Row.solve_inequalities ~stage:Stage1
            (if terminal_first then terminal :: bounds else bounds @ [ terminal ])
            Row.empty_env
        in
        outcome (fun () ->
            ignore
              (Row.solve_inequalities ~stage:Stage7
                 [
                   Row.Terminal_row
                     (false, row ra, [ leaf_origin ~name:"leaf_not_param" ~kind:`Output ]);
                 ]
                 env
                : Row.constraint_ list * Row.environment))
      in
      let r1 = run_row_order true and r2 = run_row_order false in
      Stdio.printf "row terminal provenance orders: %s; %s\n" (describe r1) (describe r2);
      p
        "row terminal provenance: both orders agree, name parameter and bound, exclude non-param \
         leaf"
        (match (r1, r2) with
        | Shape_error m1, Shape_error m2 ->
            String.equal m1 m2
            && String.is_substring m1
                 ~substring:"a row constrained by parameter \"my_row_param\" (output)"
            && String.is_substring m1 ~substring:"unsolved operand and result row bounds"
            && not (String.is_substring m1 ~substring:"leaf_not_param")
        | _ -> false);
      (* Direct [close_dim_terminal] refusal (formerly "... 1") names parameter and bound. *)
      check_refused "close_dim_terminal refusal at Stage7"
        ~needles:[ "parameter \"p_term\" (batch)"; "no sizing bound" ]
        ~absent:[ "hidden dimension(s) 1" ] (fun () ->
          Tensor.unsafe_reinitialize ();
          let p = Row.get_var () in
          ignore
            (Row.solve_inequalities ~stage:Stage7
               [ Row.Terminal_dim (true, Var p, [ param_origin ~name:"p_term" ~kind:`Batch ]) ]
               Row.empty_env
              : Row.constraint_ list * Row.environment));
      (* A parameter dimension with a concrete GLB bound still open at Stage7 names the GLB. *)
      check_refused "param dim with GLB bound at Stage7"
        ~needles:[ "parameter \"w_glb\" (input)"; "GLB 3" ] ~absent:[ "hidden dimension(s) 5" ]
        (fun () ->
          Tensor.unsafe_reinitialize ();
          let p = Row.get_var () in
          let _, env =
            Row.solve_inequalities ~stage:Stage1
              [
                Row.Terminal_dim (true, Var p, [ param_origin ~name:"w_glb" ~kind:`Input ]);
                ineq (dim 3) (Var p);
              ]
              Row.empty_env
          in
          let row : Row.t =
            { beg_dims = []; dims = [ Var p ]; bcast = Broadcastable; prov = Row.empty_provenance }
          in
          ignore
            (Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (row, []) ] env
              : Row.constraint_ list * Row.environment)))

let test_open_row_exact () =
  let wrap_open ~o ~dims () =
    let nd =
      Ir.Ndarray.init_array ~debug:"data" Ir.Ops.single ~dims:(Array.of_list dims) ~padding:None
        ~f:(fun _ -> 0.)
    in
    Shape_test.with_rewind (fun () -> ignore (TDSL.wrap ~l:"data" ~o nd () : Tensor.t))
  in
  let open_row ~beg ~dims : Row.t =
    {
      beg_dims = List.map beg ~f:dim;
      dims = List.map dims ~f:dim;
      bcast = Row_var (Row.get_row_var ());
      prov = Row.empty_provenance;
    }
  in
  let solver_open ~stage ~beg ~dims ~exact () =
    Row.reset_transient ();
    let r = open_row ~beg ~dims in
    let constr = Row.Exact (List.map exact ~f:dim) in
    ignore
      (Row.solve_inequalities ~stage
         [ Row.Rows_constr { r = One_row r; constr; origin = [] } ]
         Row.empty_env
        : Row.constraint_ list * Row.environment)
  in
  Verdict.case "open-row Exact length" (fun () ->
      check_refused "wrap ~o:[2; 3; 5] of a 2x3 array (open batch)" ~needles:[ "3 axes"; "2 axes" ]
        ~absent:[ "shape is too long" ]
        (wrap_open ~o:[ 2; 3; 5 ] ~dims:[ 2; 3 ]);
      check_solved "wrap ~o:[3; 5] of a 2x3x5 array (open batch control)"
        (wrap_open ~o:[ 3; 5 ] ~dims:[ 2; 3; 5 ]);
      List.iter [ Row.Stage1; Stage3; Stage5 ] ~f:(fun stage ->
          let at = " at " ^ stage_name stage in
          check_refused
            ("open row [2]..[3; 5] against Exact [2; 3]" ^ at)
            ~needles:[ "3 axes"; "2 axes" ] ~absent:[ "shape is too long" ]
            (solver_open ~stage ~beg:[ 2 ] ~dims:[ 3; 5 ] ~exact:[ 2; 3 ]);
          check_refused
            ("open row ..[2; 3; 5; 7] against Exact [2; 3]" ^ at)
            ~needles:[ "4 axes"; "2 axes" ] ~absent:[ "shape is too long" ]
            (solver_open ~stage ~beg:[] ~dims:[ 2; 3; 5; 7 ] ~exact:[ 2; 3 ]);
          check_solved
            ("open row [2]..[5] against Exact [2; 3; 5] (control)" ^ at)
            (solver_open ~stage ~beg:[ 2 ] ~dims:[ 5 ] ~exact:[ 2; 3; 5 ])));
  (* gh-ocannl-2740: [apply_rows_constraint]'s refusal of a multi-variable row group longer than its
     [Exact] names both counts too. Below Stage3 a [Rows_constr] reaches it directly; from Stage3
     [eliminate_rows_constraint] takes the group instead. A row is [`Open (beg, dims)] around a
     fresh row variable or [`Closed dims]. *)
  let solver_rows ~stage rows ~exact =
    Row.reset_transient ();
    let rows =
      List.map rows ~f:(function
        | `Open (beg, dims) -> open_row ~beg ~dims
        | `Closed dims ->
            ({
               beg_dims = [];
               dims = List.map dims ~f:dim;
               bcast = Broadcastable;
               prov = Row.empty_provenance;
             }
              : Row.t))
    in
    let group =
      match rows with
      | [ r1; r2 ] -> Row.Two_rows (r1, r2)
      | [ r1; r2; r3 ] -> Row.Three_rows (r1, r2, r3)
      | _ -> invalid_arg "solver_rows: two or three rows"
    in
    let constr = Row.Exact (List.map exact ~f:dim) in
    let input = [ Row.Rows_constr { r = group; constr; origin = [] } ] in
    let pending, env = Row.solve_inequalities ~stage input Row.empty_env in
    let vars =
      List.filter_map rows ~f:(fun r -> match r.bcast with Row_var v -> Some v | _ -> None)
    in
    (input, pending, env, vars)
  in
  let refuse ~stage rows ~exact () = ignore (solver_rows ~stage rows ~exact) in
  let closes_empty env v =
    match Row.find_row_entry env v with
    | Some (Solved_row { beg_dims = []; dims = []; bcast = Broadcastable; _ }) -> true
    | _ -> false
  in
  Verdict.case "multi-row Exact length" (fun () ->
      List.iter [ Row.Stage1; Stage2 ] ~f:(fun stage ->
          let at = " at " ^ stage_name stage in
          check_refused
            ("open rows [2]..[3], ..[5] against Exact [2; 3]" ^ at)
            ~needles:[ "3 axes"; "2 axes" ] ~absent:[ "too few axes" ]
            (refuse ~stage [ `Open ([ 2 ], [ 3 ]); `Open ([], [ 5 ]) ] ~exact:[ 2; 3 ]);
          check_refused
            ("open rows ..[2], ..[3], ..[5; 7] against Exact [2; 3; 5]" ^ at)
            ~needles:[ "4 axes"; "3 axes" ] ~absent:[ "too few axes" ]
            (refuse ~stage
               [ `Open ([], [ 2 ]); `Open ([], [ 3 ]); `Open ([], [ 5; 7 ]) ]
               ~exact:[ 2; 3; 5 ]);
          (* The axes may all be a closed row's, as for [TDSL.wrap ~i:[2; 3; 5]] over omitted batch
             and output rows: the message must not attribute them to the open rows. *)
          check_refused
            ("empty open rows .., .. and closed [2; 3; 5] against Exact [2; 3]" ^ at)
            ~needles:[ "rows together have at least 3 axes"; "2 axes" ]
            ~absent:[ "too few axes"; "open rows" ]
            (refuse ~stage [ `Open ([], []); `Open ([], []); `Closed [ 2; 3; 5 ] ] ~exact:[ 2; 3 ]);
          let label = "open rows ..[2], ..[3] against Exact [2; 3] (control)" ^ at in
          let input, pending, env, vars =
            solver_rows ~stage [ `Open ([], [ 2 ]); `Open ([], [ 3 ]) ] ~exact:[ 2; 3 ]
          in
          Stdio.printf "%s: %d pending\n" label (List.length pending);
          p_empty (label ^ ": the solver leaves none of its input pending") ~over:input pending;
          p_all ~min:2 (label ^ ": each row variable closes empty") vars ~f:(closes_empty env)))

let test_placeholder_capture () =
  let capture ?(spec = "__ => 0") name () =
    Tensor.unsafe_reinitialize ();
    let x =
      Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad [| 1.; 2.; 3.; 4.; 5.; 6. |] ~batch_dims:[]
        ~input_dims:[] ~output_dims:[ 2; 3 ] ()
    in
    let r = Shape.get_variable_ref name in
    let t = TDSL.einsum1 ~capture_dims:[ r ] spec x () in
    ignore (Shape.to_dims t.Tensor.shape : int array)
  in
  Verdict.case "placeholder capture refusal" (fun () ->
      check_refused "capturing reserved placeholder _1"
        ~needles:[ "\"_1\""; "reserved placeholder" ]
        ~absent:[ "not found" ] (capture "_1");
      check_refused "capturing placeholder _" ~needles:[ "\"_\""; "placeholder" ]
        ~absent:[ "not found" ] (capture "_");
      check_solved "capturing row variable .._.. (control)" (capture ~spec:".._.. => .._.." "_");
      check_refused "capturing genuinely absent variable z (control)"
        ~needles:[ "Variable z not found" ] ~absent:[ "placeholder" ] (capture "z"))

let () =
  test_parameter_refusals ();
  test_open_row_exact ();
  test_placeholder_capture ()
