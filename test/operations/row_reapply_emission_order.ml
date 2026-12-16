open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2842, gh-ocannl-2858: a dimension solution re-emits a stored row constraint whose
   substitution asks for reapplication ([s_dim_one_in_bounds_constr]), and [unify_dim] puts that
   re-emission ahead of everything else the solution emits (the entry's own bounds and the dimension
   entries' visit).

   1. Ordering pin (gh-ocannl-2842): [rv] stores [Total_elems 12] divided by [x], and [x] bounds
   [y]; solving [x = 3] through [unify_row] puts the reduced [Rows_constr] first and [x]'s bound
   after it.

   2. Necessity pins (gh-ocannl-2858): at Stage 7, [process_shape_row] drops [Shape_row] ([keep =
   []]) on a row whose stored [Total_elems] cannot eliminate yet. When a divisor or a [Strided_var]
   counter solves (or aliases to its own divisor) later in Stage 7, re-emitting the updated
   [Rows_constr] is the only revisit that closes the open row: - Full [Shape.finish_inference]
   program: an operation result [..r..] with [Total_elems 12] unified with [x, y, ..u..] leaves
   [..u..] unresolved and crashes [Shape.to_dims] without the divisor-solution re-emission. - Solver
   Stage 7 [Strided_var] counter solved to 6 after [Shape_row] dropped: solves [x = 6] and closes
   [rv] empty only with the counter-solution re-emission. - Solver Stage 7 [Strided_var] counter
   aliased to its divisor [x] after [Shape_row] dropped: cancels [x] and closes [rv = [4]] only with
   the [Var]-alias re-emission.

   Solver and shape-inference tests, with no execution backend. *)
let origin : Row.constraint_origin list = []
let dim d = Row.get_default_dim ~d ()
let open_row = Row.get_row_for_var Row.empty_provenance

let closed dims : Row.t =
  { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance }

let () =
  let x = Row.get_var () and y = Row.get_var () and rv = Row.get_row_var () in
  let total = Row.Total_elems { numerator = Num_elems 12; divided_by = [ x ]; keep_axis = false } in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
        Row.Dim_ineq { res = Var y; opnd = Var x; from_ = Sexp.List []; origin };
      ]
      Row.empty_env
  in
  p "the total is stored on the open row"
    (match Row.find_row_entry env rv with
    | Some (Bounds_row { constr; _ }) -> Row.equal_row_constraint constr total
    | _ -> false);
  let emitted, _ = Row.unify_row ~stage:Stage1 origin (closed [ Var x ], closed [ dim 3 ]) env in
  let reemission = function
    | Row.Rows_constr
        {
          r = One_row { bcast = Row_var v; _ };
          constr = Total_elems { numerator = Num_elems 4; divided_by = []; _ };
          _;
        } ->
        Row.equal_row_var v rv
    | _ -> false
  in
  let bound = function
    | Row.Dim_ineq { res = Var v; opnd = Dim { d = 3; _ }; _ } -> Row.equal_dim_var v y
    | _ -> false
  in
  p "the stored total's re-emission leads the solution's emissions"
    (match emitted with first :: _ -> reemission first | [] -> false);
  p_exists "x's bound on y follows the re-emission"
    (match emitted with _ :: rest -> rest | [] -> [])
    ~f:bound;

  Verdict.case "divisor solved after Stage7 Shape_row drops" (fun () ->
      Tensor.unsafe_reinitialize ();
      let base = NTDSL.number 1.0 in
      let r = Shape.get_variable_ref "r" in
      let t = NTDSL.einsum1 ~capture_dims:[ r ] "0 => ..r.." base () in
      Shape.set_dim r 12;
      let t2 = NTDSL.einsum1 "x, y, ..u.. => x, y, ..u.." t () in
      let dims = Shape.to_dims t2.shape in
      p "divisor solved after Stage7 Shape_row drops: inferred dims are [|1; 1; 12|]"
        (Array.equal Int.equal dims [| 1; 1; 12 |]));

  Verdict.case "Strided_var counter solved at Stage7" (fun () ->
      let c = Row.get_var () and x = Row.get_var () and rv = Row.get_row_var () in
      let total =
        Row.Total_elems
          {
            numerator =
              Strided_var
                { coeff = Utils.safe_value "t2858-c1" 1; var = c; denom = 1; round_up = false };
            divided_by = [ x ];
            keep_axis = false;
          }
      in
      let stored, env =
        Row.solve_inequalities ~stage:Stage1
          [ Row.Rows_constr { r = One_row (open_row rv); constr = total; origin } ]
          Row.empty_env
      in
      p_empty "Strided_var counter solved at Stage7: Stage1 leaves nothing pending" ~over:[ c; x ]
        stored;
      let pending, env =
        Row.solve_inequalities ~stage:Stage7
          [ Row.Shape_row (open_row rv, origin); Row.Dim_eq { d1 = Var c; d2 = dim 6; origin } ]
          env
      in
      p "Strided_var counter solved at Stage7: x solves to 6"
        (Option.equal Int.equal (Row.get_dim_val env x) (Some 6));
      p "Strided_var counter solved at Stage7: rv closes empty"
        (match Row.get_row_from_env env rv with
        | Some { beg_dims = []; dims = []; bcast = Broadcastable; _ } -> true
        | _ -> false);
      p_empty "Strided_var counter solved at Stage7: nothing pending" ~over:[ c; x ] pending);

  Verdict.case "Strided_var counter aliased to divisor at Stage7" (fun () ->
      let c = Row.get_var () and x = Row.get_var () and rv = Row.get_row_var () in
      let total =
        Row.Total_elems
          {
            numerator =
              Strided_var
                { coeff = Utils.safe_value "t2858-c4" 4; var = c; denom = 1; round_up = false };
            divided_by = [ x ];
            keep_axis = false;
          }
      in
      let stored, env =
        Row.solve_inequalities ~stage:Stage1
          [ Row.Rows_constr { r = One_row (open_row rv); constr = total; origin } ]
          Row.empty_env
      in
      p_empty "Strided_var counter aliased to divisor at Stage7: Stage1 leaves nothing pending"
        ~over:[ c; x ] stored;
      let pending, env =
        Row.solve_inequalities ~stage:Stage7
          [ Row.Shape_row (open_row rv, origin); Row.Dim_eq { d1 = Var c; d2 = Var x; origin } ]
          env
      in
      p "Strided_var counter aliased to divisor at Stage7: rv closes to [4]"
        (match Row.get_row_from_env env rv with
        | Some { beg_dims = []; dims = [ Dim { d = 4; _ } ]; bcast = Broadcastable; _ } -> true
        | _ -> false);
      p_empty "Strided_var counter aliased to divisor at Stage7: nothing pending" ~over:[ c; x ]
        pending)
