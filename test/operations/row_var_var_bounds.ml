open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2634: the rule a [Var ⊑ Var] bound follows when it rebuilds the two entries, as the
   maintainer decided it (ahrefs/ocannl#2634, comment 7409758754). First, the parameter flag must
   not depend on the order the constraints arrive in: a result [a] bounded by an operand takes
   [is_in_param = iip_a || iip_p] whether or not [a] already had an entry, and a flag an operand
   gains after the bound was recorded -- from another bound, or from a parameter terminal arriving
   late -- passes down the bounds recorded below it; an operand takes nothing from its result.
   Second, a rebuild preserves the [Total_elems] mark ([has_uniq_constr_unless], set by
   [mark_total_elems_vars] and read by [can_guess_dim_to_one]): every rebuild of an existing entry
   carries it, and only a fresh entry starts unmarked.

   The parameter cases run each scenario in both arrival orders and claim the same flags and the
   same Stage7 verdict -- closing [a]'s row refuses the unsized parameter axis, where a
   non-parameter axis would be guessed; for rows, closing [ra] through a non-parameter terminal
   refuses it, so the refusal comes from the inherited flag. The scenarios: [a ⊑ p], [p] a parameter
   axis, with [a] fresh and with [a] already bounded by an unrelated [q]; the chain [a ⊑ b ⊑ p]; and
   a parameter terminal on [p] before or after the bounds [c ⊑ a ⊑ p], for dimensions and for rows.
   Controls: an operand bounding a parameter, and an operand above it when its terminal arrives
   last, take no flag. The mark cases give [m] the mark of a [Total_elems] over [m]'s block count
   and then reach each rebuild of an existing entry: [m] as the result, with the operand fresh and
   bounded; [m] as the operand, with the result fresh and bounded; and [m] as an operand bounded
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

let row_in_param env v =
  match Row.find_row_entry env v with
  | Some (Bounds_row { is_in_param; _ }) -> is_in_param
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
  (* Each scenario in both orders: [check] makes its claims on one order's result and returns the
     Stage7 verdict, which must agree across the orders. *)
  let both_orders label ~orders ~check =
    let verdicts =
      List.map orders ~f:(fun (order_label, run) ->
          Row.reset_transient ();
          check (label ^ ", " ^ order_label ^ at) (run ()))
    in
    Stdio.printf "%s%s: Stage7 verdicts: %s\n" label at (String.concat ~sep:"; " verdicts);
    p_all ~min:2
      (label ^ at ^ ": every order gets the same Stage7 verdict")
      verdicts
      ~f:(String.equal (List.hd_exn verdicts))
  in
  let refuses label env a =
    let closed = close_row env a in
    pf "%s: closing a's row at Stage7 refuses the unsized parameter axis" label
      (match closed with Refused _ -> true | Closed | Other _ -> false);
    describe closed
  in
  (* The chain [a ⊑ b ⊑ p]: [a] inherits through [b] whichever bound comes first. *)
  both_orders "chain a <= b <= p"
    ~orders:
      (List.map
         [ ("b <= p first", `Operand_first); ("a <= b first", `Result_first) ]
         ~f:(fun (name, order) ->
           ( name,
             fun () ->
               let a = Row.get_var () and b = Row.get_var () and p = Row.get_var () in
               let setup = [ Row.Terminal_dim (true, Var p, origin) ] in
               let ab = ineq (Var a) (Var b) and bp = ineq (Var b) (Var p) in
               ( a,
                 b,
                 solve ~stage ~setup
                   (match order with `Operand_first -> [ bp; ab ] | `Result_first -> [ ab; bp ]) )
           )))
    ~check:(fun label (a, b, env) ->
      pf "%s: b inherits the parameter flag" label (in_param env b);
      pf "%s: a inherits it through b" label (in_param env a);
      refuses label env a);
  (* A parameter terminal on [p] before or after the bounds [c ⊑ a ⊑ p] and [p ⊑ o]. *)
  both_orders "terminal on p with c <= a <= p <= o"
    ~orders:
      (List.map
         [ ("terminal first", true); ("terminal last", false) ]
         ~f:(fun (name, first) ->
           ( name,
             fun () ->
               let a = Row.get_var () and c = Row.get_var () and p = Row.get_var () in
               let o = Row.get_var () in
               let terminal = Row.Terminal_dim (true, Var p, origin) in
               let bounds = [ ineq (Var c) (Var a); ineq (Var a) (Var p); ineq (Var p) (Var o) ] in
               ( (a, c, p, o),
                 solve ~stage ~setup:[]
                   (if first then terminal :: bounds else bounds @ [ terminal ]) ) )))
    ~check:(fun label ((a, c, p, o), env) ->
      pf "%s: p is a parameter axis" label (in_param env p);
      pf "%s: a inherits the parameter flag" label (in_param env a);
      pf "%s: c inherits it through a" label (in_param env c);
      pf "%s: o, the operand above p, takes no flag" label (not (in_param env o));
      refuses label env a);
  (* The row twin: a parameter row terminal on [rp] before or after [rc ⊑ ra ⊑ rp ⊑ ro]. *)
  let row v : Row.t =
    { beg_dims = []; dims = []; bcast = Row_var v; prov = Row.empty_provenance }
  in
  let row_ineq res opnd = Row.Row_ineq { res = row res; opnd = row opnd; origin } in
  (* Stage7 closes [ra] through a non-parameter terminal ([false]), so a refusal there comes from
     the flag [ra] inherited, not from the terminal. *)
  let close_row_var env ra =
    match Row.solve_inequalities ~stage:Stage7 [ Row.Terminal_row (false, row ra, origin) ] env with
    | _ -> Closed
    | exception Row.Shape_error (msg, _) -> Refused msg
    | exception exn -> Other (Stdlib.Printexc.to_string exn)
  in
  both_orders "row terminal on rp with rc <= ra <= rp <= ro"
    ~orders:
      (List.map
         [ ("terminal first", true); ("terminal last", false) ]
         ~f:(fun (name, first) ->
           ( name,
             fun () ->
               let ra = Row.get_row_var () and rc = Row.get_row_var () in
               let rp = Row.get_row_var () and ro = Row.get_row_var () in
               let terminal = Row.Terminal_row (true, row rp, origin) in
               let bounds = [ row_ineq rc ra; row_ineq ra rp; row_ineq rp ro ] in
               ( (ra, rc, rp, ro),
                 solve ~stage ~setup:[]
                   (if first then terminal :: bounds else bounds @ [ terminal ]) ) )))
    ~check:(fun label ((ra, rc, rp, ro), env) ->
      pf "%s: rp is a parameter row" label (row_in_param env rp);
      pf "%s: ra inherits the parameter flag" label (row_in_param env ra);
      pf "%s: rc inherits it through ra" label (row_in_param env rc);
      pf "%s: ro, the operand above rp, takes no flag" label (not (row_in_param env ro));
      let closed = close_row_var env ra in
      pf "%s: closing ra at Stage7 refuses the unsized parameter row" label
        (match closed with Refused _ -> true | Closed | Other _ -> false);
      describe closed)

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
            r = One_row (Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()));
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
