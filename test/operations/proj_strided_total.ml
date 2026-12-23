(* gh-ocannl-2716, gh-ocannl-2717: [Row_proj.get_proj_equations] turns a minted strided total -- the
   rows hold [coeff * var] elements -- into the stride [coeff] over [var]'s counter, and refuses
   rows an unclosed environment leaves open. A single open row variable used to lose its [beg_dims]
   and its [Row_var] in silence, and two or more ended in an assertion.

   No route through [Shape] reaches the refusal: projection derivation closes the environment
   through Stage 7 and refuses unsolved constraints first. So the cases build the total by hand, as
   [proj_var_cycle] does; the solved case beside them pins the stride and the multi-row flattening.
   A total over a denominator or a divisor is a type error ([Row.Minted.t]). *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Idx = Ir.Indexing
module Row_proj = Ocannl.Row_proj

(* The one axis of the open-row cases. *)
let x_dim = Row.For_testing.default_dim_with_proj_id ~d:6 ~proj_id:2_636_001

(* An outer axis and a matching inner axis for multi-row flattening checks: [y_dim] (2) and [z_dim]
   (3) hold 6 elements together, matching [2*v] at [v = 3]. *)
let y_dim = Row.For_testing.default_dim_with_proj_id ~d:2 ~proj_id:2_716_001
let z_dim = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_716_002

let row : Row.t =
  { beg_dims = []; dims = [ x_dim ]; bcast = Broadcastable; prov = Row.empty_provenance }

(* The counter's axis, [v]'s solution: as in projection derivation, an axis of its own, so that it
   iterates. The stride is 2, so the rows' 6 elements are [v]'s 3 blocks. *)
let v_dim = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_636_002

let equations ~rows ~coeff ~extra_eqs =
  let v = Row.get_var ~name:"v" () in
  let eq w d2 : Row.constraint_ = Dim_eq { d1 = Var w; d2; origin = [] } in
  let _, env = Row.solve_inequalities ~stage:Stage1 (eq v v_dim :: extra_eqs) Row.empty_env in
  let total : Row.Minted.t =
    Strided_total
      {
        r = rows;
        coeff = Utils.safe_value "proj_strided_total" coeff;
        var = v;
        round_up = false;
        origin = [];
      }
  in
  Row_proj.get_proj_equations [ total ] Row.dim_map_empty env

let index_to_string i = Sexp.to_string_hum (Idx.sexp_of_axis_index i)

let check_constraint_failed label trace =
  p_exists (Printf.sprintf "%s: trace holds Constraint_failed" label) trace ~f:(function
    | Row.Constraint_failed
        (Rows_constr
           {
             constr =
               Total_elems
                 { numerator = Strided_var { denom = 1; round_up = false; _ }; divided_by = []; _ };
             _;
           }) ->
        true
    | _ -> false)

let () =
  (* gh-ocannl-2716: positive control for multi-row solved [Row_var]s, including [beg_dims]. The two
     rows hold [2 * 3 = 6] elements, matching [2*v] at [v = 3]. *)
  case "two solved row variables flatten beg_dims and dims" (fun () ->
      let rv1 = Row.get_row_var () in
      let rv2 = Row.get_row_var () in
      let r1 = Row.get_row_for_var Row.empty_provenance rv1 in
      let r2 = Row.get_row_for_var Row.empty_provenance rv2 in
      let solved1 : Row.t =
        { beg_dims = [ y_dim ]; dims = []; bcast = Broadcastable; prov = Row.empty_provenance }
      in
      let solved2 : Row.t =
        { beg_dims = []; dims = [ z_dim ]; bcast = Broadcastable; prov = Row.empty_provenance }
      in
      let extra_eqs : Row.constraint_ list =
        [ Row_eq { r1; r2 = solved1; origin = [] }; Row_eq { r1 = r2; r2 = solved2; origin = [] } ]
      in
      let eqs = equations ~rows:(Two_rows (r1, r2)) ~coeff:2 ~extra_eqs in
      let env = Row_proj.solve_proj_equations eqs ~resolved_padding:[] in
      let iz = Row_proj.get_dim_index env z_dim
      and iy = Row_proj.get_dim_index env y_dim
      and iv = Row_proj.get_dim_index env v_dim in
      Stdio.eprintf "solved row vars: z=%s, y=%s, v=%s (not part of the golden)\n"
        (index_to_string iz) (index_to_string iy) (index_to_string iv);
      p "two solved row variables: inner axis z indexes with stride 2 over v's iterator"
        (match (iz, iv) with
        | Idx.Affine { symbols = [ (2, s) ]; offset = 0 }, Idx.Iterator s_v ->
            Idx.equal_symbol s s_v
        | _ -> false);
      p "two solved row variables: outer beg_dims axis y maps to Sub_axis"
        (match iy with Idx.Sub_axis -> true | _ -> false));

  (* gh-ocannl-2716: single open row variable (previously silently fell into [Either.First] and
     dropped [beg_dims]). *)
  case "a single open row variable with beg_dims" (fun () ->
      let rv = Row.get_row_var () in
      let open_row : Row.t =
        { beg_dims = [ x_dim ]; dims = []; bcast = Row_var rv; prov = Row.empty_provenance }
      in
      match equations ~rows:(One_row open_row) ~coeff:2 ~extra_eqs:[] with
      | eqs ->
          Stdio.eprintf "single open row var: %d equations\n" (List.length eqs);
          p "a single open row variable: refused" false
      | exception Row.Shape_error (msg, trace) ->
          Stdio.eprintf "single open row var: Shape_error: %s (not part of the golden)\n" msg;
          let rv_tag = Printf.sprintf "Row_var %d" (Row.row_var_id rv) in
          let expected = [ "2*v"; "unsolved row variable:"; rv_tag ] in
          p_all "a single open row variable: refusal names total and Row_var" expected ~f:(fun s ->
              String.is_substring msg ~substring:s);
          check_constraint_failed "a single open row variable" trace;
          p_exists "a single open row variable: trace holds Row_mismatch with the open row" trace
            ~f:(function
            | Row.Row_mismatch [ { beg_dims; dims = []; bcast = Row_var v; _ } ] ->
                Row.equal_row_var v rv && List.equal Row.equal_dim beg_dims [ x_dim ]
            | _ -> false));

  (* gh-ocannl-2716: two open row variables (previously [| Second _ -> assert false]). *)
  case "two open row variables" (fun () ->
      let rv1 = Row.get_row_var () in
      let rv2 = Row.get_row_var () in
      let open1 : Row.t =
        { beg_dims = []; dims = [ x_dim ]; bcast = Row_var rv1; prov = Row.empty_provenance }
      in
      let open2 = Row.get_row_for_var Row.empty_provenance rv2 in
      match equations ~rows:(Two_rows (open1, open2)) ~coeff:2 ~extra_eqs:[] with
      | eqs ->
          Stdio.eprintf "two open row vars: %d equations\n" (List.length eqs);
          p "two open row variables: refused" false
      | exception Row.Shape_error (msg, trace) ->
          Stdio.eprintf "two open row vars: Shape_error: %s (not part of the golden)\n" msg;
          let rv1_tag = Printf.sprintf "Row_var %d" (Row.row_var_id rv1) in
          let rv2_tag = Printf.sprintf "Row_var %d" (Row.row_var_id rv2) in
          let expected = [ "2*v"; "unsolved row variables:"; rv1_tag; rv2_tag ] in
          p_all "two open row variables: refusal names total and both Row_vars" expected
            ~f:(fun s -> String.is_substring msg ~substring:s);
          check_constraint_failed "two open row variables" trace;
          p_exists "two open row variables: trace holds Row_mismatch with both open rows" trace
            ~f:(function
            | Row.Row_mismatch
                [ { dims; bcast = Row_var v1; _ }; { dims = []; bcast = Row_var v2; _ } ] ->
                Row.equal_row_var v1 rv1 && Row.equal_row_var v2 rv2
                && List.equal Row.equal_dim dims [ x_dim ]
            | _ -> false));

  (* gh-ocannl-2716: one solved row variable + one open row variable reports only the open one. *)
  case "one solved and one open row variable" (fun () ->
      let rv_solved = Row.get_row_var () in
      let rv_open = Row.get_row_var () in
      let r_solved = Row.get_row_for_var Row.empty_provenance rv_solved in
      let r_open = Row.get_row_for_var Row.empty_provenance rv_open in
      let extra_eqs : Row.constraint_ list = [ Row_eq { r1 = r_solved; r2 = row; origin = [] } ] in
      match equations ~rows:(Two_rows (r_solved, r_open)) ~coeff:2 ~extra_eqs with
      | eqs ->
          Stdio.eprintf "mixed row vars: %d equations\n" (List.length eqs);
          p "one solved and one open row variable: refused" false
      | exception Row.Shape_error (msg, trace) ->
          Stdio.eprintf "mixed row vars: Shape_error: %s (not part of the golden)\n" msg;
          let solved_tag = Printf.sprintf "Row_var %d" (Row.row_var_id rv_solved) in
          let open_tag = Printf.sprintf "Row_var %d" (Row.row_var_id rv_open) in
          p_all "one solved and one open row variable: names only the open Row_var"
            [ "unsolved row variable:"; open_tag ] ~f:(fun s ->
              String.is_substring msg ~substring:s);
          p "one solved and one open row variable: omits the solved Row_var"
            (not (String.is_substring msg ~substring:solved_tag));
          check_constraint_failed "one solved and one open row variable" trace;
          p_exists
            "one solved and one open row variable: trace holds substituted closed and open rows"
            trace ~f:(function
            | Row.Row_mismatch
                [
                  { dims; beg_dims = []; bcast = Broadcastable; _ };
                  { dims = []; beg_dims = []; bcast = Row_var v; _ };
                ] ->
                List.equal Row.equal_dim dims [ x_dim ] && Row.equal_row_var v rv_open
            | _ -> false))
