(* gh-ocannl-2636, gh-ocannl-2716: [Row.get_proj_equations] turns a [Strided_var] total -- the rows
   hold [(coeff * var) / denom] elements, divided by the product of the [divided_by] dimensions --
   into the stride [coeff / (denom * product)] over [var]'s counter. Three unclosed or indivisible
   cases used to assert or silently drop axes. An indivisible ratio ended in [else assert false]
   (gh-ocannl-2636). Unsolved divisor variables ended in [assert (List.is_empty residual_vars)]
   (gh-ocannl-2716). Two or more open row variables ended in [| Second _ -> assert false] after
   [rows_to_row_or_vars], while a single open row variable fell into [Either.First { dims; _ }],
   silently dropping its [beg_dims] and ignoring the open [Row_var] (gh-ocannl-2716).

   No route through [Shape] reaches any of these branches. Projection derivation passes
   [get_proj_equations] the constraints [Shape.get_inequalities] minted, unsubstituted, after
   closing the environment through Stage 7 and refusing unsolved constraints; both sites minting a
   [Strided_var] total ([Uint4x32_to_prec]'s and a capture's product tie) state [denom = 1] with no
   [divided_by], and every row in [r] is closed before [get_proj_equations] runs. So the cases build
   the constraint by hand, as [proj_var_cycle] does. Each invalid case is now a [Shape_error] naming
   the total and what failed; the valid cases beside them pin the stride and multi-row
   flattening. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Idx = Ir.Indexing

(* The rows' innermost axis: the strided projection pairs with it. *)
let x_dim = Row.For_testing.default_dim_with_proj_id ~d:6 ~proj_id:2_636_001

(* An outer axis and a matching inner axis for multi-row flattening checks: [y_dim] (2) and [z_dim]
   (3) hold 6 elements together, matching [(4*v)/2] at [v = 3]. *)
let y_dim = Row.For_testing.default_dim_with_proj_id ~d:2 ~proj_id:2_716_001
let z_dim = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_716_002

let row : Row.t =
  { beg_dims = []; dims = [ x_dim ]; bcast = Broadcastable; prov = Row.empty_provenance }

(* The counter's axis, [v]'s solution: as in projection derivation, an axis of its own, so that it
   iterates. Every divisible case below has stride 2, so [x]'s 6 elements are [v]'s 3 blocks. *)
let v_dim = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_636_002

let equations_raw ~rows ~coeff ~denom ~divisors ~extra_eqs =
  let v = Row.get_var ~name:"v" () in
  let eq w d2 : Row.constraint_ = Dim_eq { d1 = Var w; d2; origin = [] } in
  let _, env = Row.solve_inequalities ~stage:Stage1 (eq v v_dim :: extra_eqs) Row.empty_env in
  let total : Row.constraint_ =
    Rows_constr
      {
        r = rows;
        constr =
          Total_elems
            {
              numerator =
                Strided_var
                  {
                    coeff = Utils.safe_value "proj_strided_total" coeff;
                    var = v;
                    denom;
                    round_up = false;
                  };
              divided_by = divisors;
              keep_axis = false;
            };
        origin = [];
      }
  in
  Row.get_proj_equations [ total ] Row.dim_map_empty env

(* The rows hold [(coeff * v) / denom] elements over [divided_by]; each name in [solved] is a
   divisor the environment solves to the given size first. *)
let equations ~coeff ~denom ~solved =
  let divisors = List.map solved ~f:(fun (name, d) -> (Row.get_var ~name (), d)) in
  let extra_eqs =
    List.map divisors ~f:(fun (w, d) : Row.constraint_ ->
        Dim_eq { d1 = Var w; d2 = Row.get_default_dim ~d (); origin = [] })
  in
  equations_raw ~rows:(One_row row) ~coeff ~denom ~divisors:(List.map divisors ~f:fst) ~extra_eqs

let index_to_string i = Sexp.to_string_hum (Idx.sexp_of_axis_index i)

(* The rows' axis indexes as [stride] times [v]'s iterator: one symbol, [v]'s own, with that
   coefficient and no offset. *)
let strides label ~coeff ~denom ~solved ~stride =
  case label (fun () ->
      let env = Row.solve_proj_equations (equations ~coeff ~denom ~solved) ~resolved_padding:[] in
      let i = Row.get_dim_index env x_dim and iv = Row.get_dim_index env v_dim in
      Stdio.eprintf "%s: x indexes as %s, v as %s (not part of the golden)\n" label
        (index_to_string i) (index_to_string iv);
      pf "%s: x indexes with stride %d over v's iterator" label stride
        (match (i, iv) with
        | Idx.Affine { symbols = [ (c, s) ]; offset = 0 }, Idx.Iterator s_v ->
            c = stride && Idx.equal_symbol s s_v
        | _ -> false))

let refuses label ~coeff ~denom ~solved ~names =
  case label (fun () ->
      match equations ~coeff ~denom ~solved with
      | eqs ->
          Stdio.eprintf "%s: %d equations\n" label (List.length eqs);
          pf "%s: refused" label false
      | exception Row.Shape_error (msg, trace) ->
          (* The message names variables by id, which any earlier allocation shifts. *)
          Stdio.eprintf "%s: Shape_error: %s (not part of the golden)\n" label msg;
          p_all
            (Printf.sprintf "%s: the refusal names %s" label (String.concat ~sep:" and " names))
            names
            ~f:(fun name -> String.is_substring msg ~substring:name);
          (* The shape the refusal is about: the constrained rows, [x] alone. *)
          p_exists (Printf.sprintf "%s: the refusal's trace holds the rows [x]" label) trace
            ~f:(function
            | Row.Row_mismatch [ { dims; beg_dims = []; _ } ] ->
                List.equal Row.equal_dim dims [ x_dim ]
            | _ -> false))

let check_constraint_failed label trace =
  p_exists (Printf.sprintf "%s: trace holds Constraint_failed" label) trace ~f:(function
    | Row.Constraint_failed (Rows_constr { constr = Total_elems _; _ }) -> true
    | _ -> false)

let () =
  (* The negative controls: divisible pairs, whose stride drops a divisor if the code does. *)
  strides "a denominator dividing the coefficient, (4*v)/2" ~coeff:4 ~denom:2 ~solved:[] ~stride:2;
  strides "a divided-by dimension dividing the coefficient, (4*v)/w with w = 2" ~coeff:4 ~denom:1
    ~solved:[ ("w", 2) ]
    ~stride:2;
  strides "both, (12*v)/2 over w = 3" ~coeff:12 ~denom:2 ~solved:[ ("w", 3) ] ~stride:2;
  refuses "a denominator not dividing the coefficient, (3*v)/2" ~coeff:3 ~denom:2 ~solved:[]
    ~names:[ "(3*v)/2"; "3/2" ];
  refuses "a divided-by dimension not dividing the coefficient, (3*v)/w with w = 2" ~coeff:3
    ~denom:1
    ~solved:[ ("w", 2) ]
    ~names:[ "3*v / $"; ":w"; "3/2" ];
  refuses "a product neither factor refutes alone, (6*v)/2 over w = 2" ~coeff:6 ~denom:2
    ~solved:[ ("w", 2) ]
    ~names:[ "(6*v)/2 / $"; ":w"; "6/4" ];

  (* gh-ocannl-2716: unsolved divisor variables ([residual_vars]) in [divided_by]. *)
  case "an unsolved divisor variable, (4*v)/w" (fun () ->
      let w = Row.get_var ~name:"w" () in
      match equations_raw ~rows:(One_row row) ~coeff:4 ~denom:1 ~divisors:[ w ] ~extra_eqs:[] with
      | eqs ->
          Stdio.eprintf "unsolved divisor: %d equations\n" (List.length eqs);
          p "an unsolved divisor variable, (4*v)/w: refused" false
      | exception Row.Shape_error (msg, trace) ->
          Stdio.eprintf "unsolved divisor: Shape_error: %s (not part of the golden)\n" msg;
          let marker = "unsolved divisor variable:" in
          let prefix, suffix =
            match String.substr_index msg ~pattern:marker with
            | Some i -> (String.prefix msg i, String.drop_prefix msg (i + String.length marker))
            | None -> ("", "")
          in
          p_all "an unsolved divisor variable, (4*v)/w: refusal names total before marker"
            [ "4*v / $"; ":w" ] ~f:(fun s -> String.is_substring prefix ~substring:s);
          p "an unsolved divisor variable, (4*v)/w: refusal lists w after marker"
            (String.is_substring suffix ~substring:":w");
          check_constraint_failed "an unsolved divisor variable, (4*v)/w" trace;
          p_exists "an unsolved divisor variable, (4*v)/w: trace holds Dim_mismatch [w]" trace
            ~f:(function
            | Row.Dim_mismatch dims -> List.equal Row.equal_dim dims [ Row.Var w ]
            | _ -> false);
          p_exists "an unsolved divisor variable, (4*v)/w: trace holds Row_mismatch [x]" trace
            ~f:(function
            | Row.Row_mismatch [ { dims; beg_dims = []; bcast = Broadcastable; _ } ] ->
                List.equal Row.equal_dim dims [ x_dim ]
            | _ -> false));

  case "multiple divisors with solved, unsolved, and affine-over-unsolved" (fun () ->
      let w_solved = Row.get_var ~name:"w_solved" () in
      let w_open = Row.get_var ~name:"w_open" () in
      let w_aff = Row.get_var ~name:"w_aff" () in
      let u = Row.get_var ~name:"u" () in
      let extra_eqs : Row.constraint_ list =
        [
          Dim_eq { d1 = Var w_solved; d2 = Row.get_default_dim ~d:2 (); origin = [] };
          Dim_eq
            {
              d1 = Var w_aff;
              d2 = Affine { stride = 2; over = Var u; conv = None; stride_offset = 0 };
              origin = [];
            };
        ]
      in
      match
        equations_raw ~rows:(One_row row) ~coeff:12 ~denom:1 ~divisors:[ w_solved; w_open; w_aff ]
          ~extra_eqs
      with
      | eqs ->
          Stdio.eprintf "multiple unsolved divisors: %d equations\n" (List.length eqs);
          p "multiple unsolved divisors: refused" false
      | exception Row.Shape_error (msg, trace) ->
          Stdio.eprintf "multiple unsolved divisors: Shape_error: %s (not part of the golden)\n" msg;
          let marker = "unsolved divisor variables:" in
          let suffix =
            match String.substr_index msg ~pattern:marker with
            | Some i -> String.drop_prefix msg (i + String.length marker)
            | None -> ""
          in
          p_all "multiple unsolved divisors: refusal lists both residual variables after marker"
            [ ":w_open"; ":u" ] ~f:(fun s -> String.is_substring suffix ~substring:s);
          p "multiple unsolved divisors: refusal omits solved divisor after marker"
            (not (String.is_substring suffix ~substring:":w_solved"));
          check_constraint_failed "multiple unsolved divisors" trace;
          p_exists "multiple unsolved divisors: trace holds Dim_mismatch [w_open; u] in order" trace
            ~f:(function
            | Row.Dim_mismatch dims -> List.equal Row.equal_dim dims [ Row.Var w_open; Row.Var u ]
            | _ -> false));

  (* gh-ocannl-2716: positive control for multi-row solved [Row_var]s, including [beg_dims]. The two
     rows hold [2 * 3 = 6] elements, matching [(4*v)/2] at [v = 3]. *)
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
      let eqs = equations_raw ~rows:(Two_rows (r1, r2)) ~coeff:4 ~denom:2 ~divisors:[] ~extra_eqs in
      let env = Row.solve_proj_equations eqs ~resolved_padding:[] in
      let iz = Row.get_dim_index env z_dim
      and iy = Row.get_dim_index env y_dim
      and iv = Row.get_dim_index env v_dim in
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
      match equations_raw ~rows:(One_row open_row) ~coeff:4 ~denom:2 ~divisors:[] ~extra_eqs:[] with
      | eqs ->
          Stdio.eprintf "single open row var: %d equations\n" (List.length eqs);
          p "a single open row variable: refused" false
      | exception Row.Shape_error (msg, trace) ->
          Stdio.eprintf "single open row var: Shape_error: %s (not part of the golden)\n" msg;
          let rv_tag = Printf.sprintf "Row_var %d" (Row.row_var_id rv) in
          let expected = [ "(4*v)/2"; "unsolved row variable:"; rv_tag ] in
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
      match
        equations_raw ~rows:(Two_rows (open1, open2)) ~coeff:4 ~denom:2 ~divisors:[] ~extra_eqs:[]
      with
      | eqs ->
          Stdio.eprintf "two open row vars: %d equations\n" (List.length eqs);
          p "two open row variables: refused" false
      | exception Row.Shape_error (msg, trace) ->
          Stdio.eprintf "two open row vars: Shape_error: %s (not part of the golden)\n" msg;
          let rv1_tag = Printf.sprintf "Row_var %d" (Row.row_var_id rv1) in
          let rv2_tag = Printf.sprintf "Row_var %d" (Row.row_var_id rv2) in
          let expected = [ "(4*v)/2"; "unsolved row variables:"; rv1_tag; rv2_tag ] in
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
      match
        equations_raw ~rows:(Two_rows (r_solved, r_open)) ~coeff:4 ~denom:2 ~divisors:[] ~extra_eqs
      with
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
