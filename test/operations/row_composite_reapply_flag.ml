open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2628: from Stage6a on, eliminating a [Strided_var] total whose counter is solved to an
   affine dimension with an open part, at [denom = coeff] and with no GLB, takes the composite-parts
   arm (gh-ocannl-2159): it closes the part to 1, then substitutes the constraint again. That
   substitution now finds the counter concrete and raises the transient [reapply_rows_constr] flag.
   Every other caller of [subst_row_constraint] clears the flag at once; this arm re-eliminates the
   substituted constraint itself, and the re-elimination here answers with an equation directly,
   never reaching [apply_row_constraint], which would clear it. A flag left raised fails the assert
   at the head of [s_dim_one_in_row_entry] on the next dimension solution that visits a row entry:
   here, [w], which a GLB stored by an earlier pass mentions, solved in the same pass or in the next
   one. These are solver tests, with no backend. *)
let origin : Row.constraint_origin list = []
let open_row = Row.get_row_for_var Row.empty_provenance

let closed dims : Row.t =
  { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance }

let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)
let size env v = Row.get_dim_val env v

(* Distinct sizes, so no value can stand in for another: the counter [c = stride * p] with the part
   [p] closed to 1, the total [coeff * c / denom = c] the open row takes, and [w]'s own size. *)
let stride = 3
let coeff = 4
let w_size = 5

let check ~stage ~same_pass =
  (* Each case starts from a clean solver state, as a shape session does, so that a flag one case
     leaves raised fails only that case. *)
  Row.reset_transient ();
  let label = stage_name stage ^ if same_pass then ", same pass" else ", next pass" in
  let c = Row.get_var () and p = Row.get_var () and w = Row.get_var () in
  let rv = Row.get_row_var () and rv2 = Row.get_row_var () in
  (* A row entry that mentions [w]: [rv2]'s GLB. *)
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [ Row.Row_ineq { res = open_row rv2; opnd = closed [ Var w ]; origin } ]
      Row.empty_env
  in
  let total =
    Row.Total_elems
      {
        numerator =
          Strided_var
            {
              coeff = Utils.safe_value "gh-ocannl-2628" coeff;
              var = c;
              denom = coeff;
              round_up = false;
            };
        divided_by = [];
        keep_axis = false;
      }
  in
  let solve_w = Row.Dim_eq { d1 = Var w; d2 = Row.get_default_dim ~d:w_size (); origin } in
  let composite =
    [
      Row.Dim_eq
        { d1 = Var c; d2 = Affine { stride; over = Var p; conv = None; stride_offset = 0 }; origin };
      Row.Rows_constr { r = One_row (open_row rv); constr = total; origin };
    ]
  in
  let pending, env =
    if same_pass then Row.solve_inequalities ~stage (composite @ [ solve_w ]) env
    else
      let pending, env = Row.solve_inequalities ~stage composite env in
      let more, env = Row.solve_inequalities ~stage [ solve_w ] env in
      (pending @ more, env)
  in
  pf "%s: the part closes to 1" label ([%equal: int option] (size env p) (Some 1));
  pf "%s: the counter is the stride" label ([%equal: int option] (size env c) (Some stride));
  pf "%s: the open row closes to the total as one axis" label
    (match Row.get_row_from_env env rv with
    | Some { beg_dims = []; dims = [ Dim { d; _ } ]; bcast = Broadcastable; _ } -> d = stride
    | _ -> false);
  pf "%s: the row-mentioned variable takes its size" label
    ([%equal: int option] (size env w) (Some w_size));
  p_empty (label ^ ": nothing is left pending") ~over:[ c; p; w ] pending

let () =
  List.iter [ Row.Stage6a; Stage6b; Stage7 ] ~f:(fun stage ->
      List.iter [ true; false ] ~f:(fun same_pass ->
          Verdict.case
            (stage_name stage ^ if same_pass then " same pass" else " next pass")
            (fun () -> check ~stage ~same_pass)))
