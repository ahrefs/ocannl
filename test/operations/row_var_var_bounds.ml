open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2634: the rule a [Var ⊑ Var] dimension bound follows when it rebuilds the two entries,
   as the maintainer decided it (ahrefs/ocannl#2634, comment 7409758754). First, the parameter flag
   is inherited always: a result [a] bounded by an operand takes [is_in_param = iip_a || iip_p],
   whether or not [a] already had an entry, so the flag of that edge does not depend on the order
   the constraints arrive in; the operand takes nothing from its result. Second, a rebuild preserves
   the [Total_elems] mark ([has_uniq_constr_unless], set by [mark_total_elems_vars] and read by
   [can_guess_dim_to_one]): every rebuild of an existing entry carries it, and only a fresh entry
   starts unmarked.

   The parameter cases run [a ⊑ p], [p] a parameter axis, with [a] fresh and with [a] already
   bounded by an unrelated [q], and the same pair with the roles swapped as a control. Their Stage7
   consequence is pinned too: closing [a]'s row refuses the unsized parameter axis in both orders,
   where a non-parameter axis would be guessed. The rule is per edge, and a known gap stays: in a
   chain [a ⊑ b ⊑ p], a flag [b] gains after [a ⊑ b] was recorded does not travel back down to [a]
   (the same holds for a [Terminal_dim] marking [p] after [a ⊑ p]); the chain case pins today's
   verdict in both orders. The mark cases give [m] the mark of a [Total_elems] over [m]'s block
   count and then reach each rebuild of an existing entry: [m] as the result, with the operand fresh
   and bounded; [m] as the operand, with the result fresh and bounded; and [m] as an operand bounded
   below by a dimension, with no GLB yet and with one. These are solver tests, with no backend. *)

let origin : Row.constraint_origin list = []
let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)
let ineq res opnd = Row.Dim_ineq { res; opnd; from_ = Sexp.List []; origin }

let solve ~stage ~setup constraints =
  let _pending, env = Row.solve_inequalities ~stage:Stage1 setup Row.empty_env in
  snd @@ Row.solve_inequalities ~stage constraints env

let in_param env v =
  match Row.find_dim_entry env v with
  | Some (Bounds_dim { is_in_param; _ }) -> is_in_param
  | _ -> false

let mark env v =
  match Row.find_dim_entry env v with
  | Some (Bounds_dim { has_uniq_constr_unless; _ }) -> has_uniq_constr_unless
  | _ -> None

type outcome = Refused of string | Closed | Other of string

let describe = function
  | Refused msg -> "refused: " ^ msg
  | Closed -> "closed"
  | Other exn -> "other exception: " ^ exn

(* Stage7 closes [a]'s row; a parameter axis that nothing sizes is refused there. *)
let close_row env a =
  let row : Row.t =
    { beg_dims = []; dims = [ Var a ]; bcast = Broadcastable; prov = Row.empty_provenance }
  in
  match Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (row, origin) ] env with
  | _ -> Closed
  | exception Row.Shape_error (msg, _) -> Refused msg
  | exception exn -> Other (Stdlib.Printexc.to_string exn)

let param_cases stage =
  let at = " at " ^ stage_name stage in
  List.iter [ `Fresh; `Bounded ] ~f:(fun order ->
      Row.reset_transient ();
      let a = Row.get_var () and p = Row.get_var () and q = Row.get_var () in
      let setup = [ Row.Terminal_dim (true, Var p, origin) ] in
      let first, second = (ineq (Var a) (Var p), ineq (Var a) (Var q)) in
      let label =
        match order with
        | `Fresh -> "a <= p with a fresh, then a <= q" ^ at
        | `Bounded -> "a <= q, then a <= p with a already bounded" ^ at
      in
      let env =
        solve ~stage ~setup
          (match order with `Fresh -> [ first; second ] | `Bounded -> [ second; first ])
      in
      pf "%s: p is a parameter axis" label (in_param env p);
      pf "%s: a inherits the parameter flag" label (in_param env a);
      pf "%s: q, an unrelated operand, takes no flag" label (not (in_param env q));
      let closed = close_row env a in
      Stdio.printf "%s: closing a's row at Stage7: %s\n" label (describe closed);
      pf "%s: closing a's row at Stage7 refuses the unsized parameter axis" label
        (match closed with Refused _ -> true | Closed | Other _ -> false));
  (* The control: an operand bounding a parameter takes nothing from it. *)
  List.iter [ `Fresh; `Bounded ] ~f:(fun order ->
      Row.reset_transient ();
      let a = Row.get_var () and p = Row.get_var () and q = Row.get_var () in
      let setup = [ Row.Terminal_dim (true, Var p, origin) ] in
      let label =
        match order with
        | `Fresh -> "p <= a with a fresh (control)" ^ at
        | `Bounded -> "q <= a, then p <= a with a already bounded (control)" ^ at
      in
      let env =
        solve ~stage ~setup
          (match order with
          | `Fresh -> [ ineq (Var p) (Var a) ]
          | `Bounded -> [ ineq (Var q) (Var a); ineq (Var p) (Var a) ])
      in
      pf "%s: p is a parameter axis" label (in_param env p);
      pf "%s: a, the operand, takes no flag" label (not (in_param env a)));
  (* The chain [a ⊑ b ⊑ p]: [b] inherits in either order; [a] does only when [b] had the flag when
     [a ⊑ b] was recorded. *)
  List.iter [ `Operand_first; `Result_first ] ~f:(fun order ->
      Row.reset_transient ();
      let a = Row.get_var () and b = Row.get_var () and p = Row.get_var () in
      let setup = [ Row.Terminal_dim (true, Var p, origin) ] in
      let ab = ineq (Var a) (Var b) and bp = ineq (Var b) (Var p) in
      let label, constraints =
        match order with
        | `Operand_first -> ("chain: b <= p, then a <= b" ^ at, [ bp; ab ])
        | `Result_first -> ("chain: a <= b, then b <= p" ^ at, [ ab; bp ])
      in
      let env = solve ~stage ~setup constraints in
      pf "%s: b inherits the parameter flag" label (in_param env b);
      match order with
      | `Operand_first -> pf "%s: a inherits it through b" label (in_param env a)
      | `Result_first ->
          pf "%s: known gap, a recorded below b before b met p stays unflagged" label
            (not (in_param env a)))

let mark_cases stage =
  let at = " at " ^ stage_name stage in
  let case label build =
    Row.reset_transient ();
    let m = Row.get_var () and u = Row.get_var () in
    let total : Row.row_constraint =
      Total_elems
        {
          numerator =
            Strided_var
              { coeff = Utils.safe_value "gh-ocannl-2634" 6; var = m; denom = 1; round_up = false };
          divided_by = [ u ];
          keep_axis = false;
        }
    in
    let setup =
      [
        Row.Rows_constr
          {
            r = [ Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) ];
            constr = total;
            origin;
          };
      ]
    in
    let _pending, marked = Row.solve_inequalities ~stage:Stage1 setup Row.empty_env in
    let is_marked env =
      Option.exists (mark env m) ~f:(fun unless ->
          List.equal Row.equal_dim_var (Set.to_list unless) [ u ])
    in
    let label = label ^ at in
    pf "%s: the total marks m before the bound" label (is_marked marked);
    let env = snd @@ Row.solve_inequalities ~stage (build m) marked in
    pf "%s: m keeps its mark" label (is_marked env)
  in
  let fresh () = Row.get_var () in
  case "m <= q, q fresh" (fun m -> [ ineq (Var m) (Var (fresh ())) ]);
  case "m <= q, q already bounded" (fun m ->
      let q = fresh () in
      [ ineq (Var (fresh ())) (Var q); ineq (Var m) (Var q) ]);
  case "a <= m, a fresh" (fun m -> [ ineq (Var (fresh ())) (Var m) ]);
  case "a <= m, a already bounded" (fun m ->
      let a = fresh () in
      [ ineq (Var a) (Var (fresh ())); ineq (Var a) (Var m) ]);
  case "3 <= m, m with no GLB" (fun m -> [ ineq (Row.get_default_dim ~d:3 ()) (Var m) ]);
  case "3 <= m twice, m with a GLB" (fun m ->
      [ ineq (Row.get_default_dim ~d:3 ()) (Var m); ineq (Row.get_default_dim ~d:3 ()) (Var m) ])

let () =
  List.iter [ Row.Stage1; Stage5 ] ~f:(fun stage ->
      Verdict.case ("parameter flag " ^ stage_name stage) (fun () -> param_cases stage);
      Verdict.case ("total mark " ^ stage_name stage) (fun () -> mark_cases stage))
