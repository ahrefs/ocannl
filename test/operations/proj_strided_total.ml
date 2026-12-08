(* gh-ocannl-2636: [Row.get_proj_equations] turns a [Strided_var] total -- the rows hold [(coeff *
   var) / denom] elements, divided by the product of the [divided_by] dimensions -- into the stride
   [coeff / (denom * product)] over [var]'s counter. It ended in [else assert false] under a TODO
   for a pair that does not divide: no integer stride exists then, and the assertion was the only
   answer.

   No route through [Shape] reaches that branch. Projection derivation passes [get_proj_equations]
   the constraints [Shape.get_inequalities] minted, unsubstituted, and both sites minting a
   [Strided_var] total ([Uint4x32_to_prec]'s and a capture's product tie) state [denom = 1] with no
   [divided_by]; the solver grows the two only in the constraints it derives (stored on row
   variables, or requeued), none of which reaches [get_proj_equations]. So the cases build the
   constraint by hand, as [proj_var_cycle] does. An indivisible pair is now a [Shape_error] naming
   the total and the fraction; the divisible pairs beside it pin the stride itself, each with a
   numerator that a dropped divisor would turn into a different stride. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Idx = Ir.Indexing

(* The rows' innermost axis: the strided projection pairs with it. *)
let x_dim = Row.For_testing.default_dim_with_proj_id ~d:6 ~proj_id:2_636_001

let row : Row.t =
  { beg_dims = []; dims = [ x_dim ]; bcast = Broadcastable; prov = Row.empty_provenance }

(* The counter's axis, [v]'s solution: as in projection derivation, an axis of its own, so that it
   iterates. Every divisible case below has stride 2, so [x]'s 6 elements are [v]'s 3 blocks. *)
let v_dim = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_636_002

(* The rows hold [(coeff * v) / denom] elements over [divided_by]; each name in [solved] is a
   divisor the environment solves to the given size first. *)
let equations ~coeff ~denom ~solved =
  let v = Row.get_var ~name:"v" () in
  let divisors = List.map solved ~f:(fun (name, d) -> (Row.get_var ~name (), d)) in
  let eq w d2 : Row.constraint_ = Dim_eq { d1 = Var w; d2; origin = [] } in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      (eq v v_dim :: List.map divisors ~f:(fun (w, d) -> eq w (Row.get_default_dim ~d ())))
      Row.empty_env
  in
  let total : Row.constraint_ =
    Rows_constr
      {
        r = [ row ];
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
              divided_by = List.map divisors ~f:fst;
              keep_axis = false;
            };
        origin = [];
      }
  in
  Row.get_proj_equations [ total ] Row.dim_map_empty env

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
    ~names:[ "(6*v)/2 / $"; ":w"; "6/4" ]
