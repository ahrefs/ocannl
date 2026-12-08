open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2629: closing a terminal row whose variable stores a total, with no GLB, eliminates
   that total. From Stage6a on, a packed-draw total over a composite counter with an open part, at
   [denom = coeff], takes the composite-parts arm (gh-ocannl-2159): it closes the part,
   re-eliminates the now concrete total, and applies both resulting equations to the environment in
   place, returning only their residue. [close_row_terminal] must keep that environment: from
   Stage6a on it re-emits no [Terminal_row] to revisit them. With the environment discarded, the
   residue (the stored total re-checked against the closed row) re-derived the counter and the part
   in the same pass, but the row's own closing equation was lost: the row stayed open, its stored
   total mentioning only the counter, which Stage1 already solved to the window, so the part's
   solution does not revisit it. These are solver tests, with no backend. *)
let origin : Row.constraint_origin list = []
let open_row = Row.get_row_for_var Row.empty_provenance
let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)
let size env v = Row.get_dim_val env v

(* Distinct sizes, so no value can stand in for another: the counter [c = stride * p] with the part
   [p] closed to 1, and the total [coeff * c / denom = c] the terminal row takes. *)
let stride = 3
let coeff = 4

let check ~stage ~round_up =
  Row.reset_transient ();
  let label = stage_name stage ^ if round_up then ", round-up" else ", exact" in
  let c = Row.get_var () and p = Row.get_var () in
  let rv = Row.get_row_var () in
  let total =
    Row.Total_elems
      {
        numerator =
          Strided_var
            { coeff = Utils.safe_value "gh-ocannl-2629" coeff; var = c; denom = coeff; round_up };
        divided_by = [];
        keep_axis = false;
      }
  in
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
        Row.Rows_constr { r = [ open_row rv ]; constr = total; origin };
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
  pf "%s: the terminal row closes to the total as one axis" label
    (match Row.get_row_from_env env rv with
    | Some { beg_dims = []; dims = [ Dim { d; _ } ]; bcast = Broadcastable; _ } -> d = stride
    | _ -> false);
  p_empty (label ^ ": nothing is left pending") ~over:[ c; p ] pending

let () =
  List.iter [ Row.Stage6a; Stage6b; Stage7 ] ~f:(fun stage ->
      List.iter [ true; false ] ~f:(fun round_up ->
          Verdict.case
            (stage_name stage ^ if round_up then " round-up" else " exact")
            (fun () -> check ~stage ~round_up)))
