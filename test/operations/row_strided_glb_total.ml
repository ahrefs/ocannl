open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let origin : Row.constraint_origin list = []
let prov = Row.empty_provenance
let dim d = Row.get_default_dim ~d ()
let closed dims : Row.t = { beg_dims = []; dims; bcast = Broadcastable; prov }

let () =
  let middle = Row.get_row_var () in
  let flank = Row.get_var () and counter = Row.get_var () in
  let bare_row = Row.get_row_for_var prov middle in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Row_ineq { res = closed [ dim 2 ]; opnd = bare_row; origin };
        Rows_constr
          {
            r = One_row bare_row;
            constr =
              Total_elems
                { numerator = Range_elems { lo = 1; hi = 8 }; divided_by = []; keep_axis = false };
            origin;
          };
      ]
      Row.empty_env
  in
  (* The stored range is on the middle alone. The incoming total also covers the unresolved flank,
     so its reduced constraint cannot be merged into that range. *)
  let whole_row : Row.t = { bare_row with dims = [ Var flank ] } in
  let coeff = Utils.safe_value "gh-ocannl-2736-c4" 4 in
  let pending, env =
    Row.solve_inequalities ~stage:Stage2
      [
        Row.Rows_constr
          {
            r = One_row whole_row;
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
  p "the middle closes to its GLB [2] before the flank is sized"
    (match Row.find_row_entry env middle with
    | Some (Solved_row { beg_dims = []; dims = [ Dim { d = 2; _ } ]; bcast = Broadcastable; _ }) ->
        true
    | _ -> false);
  let _, env =
    Row.solve_inequalities ~stage:Stage2
      (Row.Dim_eq { d1 = Var flank; d2 = dim 3; origin } :: pending)
      env
  in
  p "the six-cell row needs two four-cell blocks"
    (Option.equal Int.equal (Row.get_dim_val env counter) (Some 2))
