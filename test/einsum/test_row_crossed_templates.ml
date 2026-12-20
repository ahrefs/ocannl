(* gh-ocannl-2978: Stage1 can return more live row variables than it started with. In the same pass
   both <a> <= <b>.[2] and <a> <= [2].<c> expose a deficit of one. Their templates have different
   splits. The first binding of a leaves an equation between the two residual heads. This challenges
   a fixed set of chains indexed by the input variables in the termination proof. The example itself
   terminates. *)

open Base
open Ocannl
open Verdict.Claims

let bare v = Row.get_row_for_var Row.empty_provenance v
let two () = Row.get_default_dim ~d:2 ()
let trailing v = { (bare v) with dims = [ two () ] }
let leading v = { (bare v) with beg_dims = [ two () ] }

let parent env v =
  match Row.find_row_entry env v with
  | Some (Row.Bounds_row { res = [ head ]; _ }) -> head
  | _ -> failwith "expected one result bound on the operand"

let live env v = match Row.find_row_entry env v with Some (Row.Bounds_row _) -> true | _ -> false

let solve ~crossed =
  let a = Row.get_row_var () and b = Row.get_row_var () and c = Row.get_row_var () in
  let le opnd = Row.Row_ineq { res = bare a; opnd; origin = [] } in
  let jobs = [ le (trailing b); le (if crossed then leading c else trailing c) ] in
  let pending, env = Row.solve_inequalities ~stage:Stage1 jobs Row.empty_env in
  (a, b, c, parent env b, parent env c, pending, env)

let () =
  let _, _, _, t1, t2, _, _ = solve ~crossed:false in
  p "two trailing deficits share one head" (Row.equal_row_var t1 t2);
  let a, b, c, t1, t2, pending, env = solve ~crossed:true in
  let heads = [ b; c; t1; t2 ] in
  p "crossed deficits leave four distinct live heads from three inputs"
    (List.length (List.dedup_and_sort heads ~compare:Row.compare_row_var) = 4
    && not (List.mem heads a ~equal:Row.equal_row_var));
  p_all "all four heads occur in the unsolved store" heads ~f:(live env);
  let crossed (l : Row.t) (r : Row.t) =
    match (l.beg_dims, l.bcast, l.dims, r.beg_dims, r.bcast, r.dims) with
    | [ _ ], Row.Row_var u, [], [], Row.Row_var v, [ _ ] ->
        Row.equal_row_var u t2 && Row.equal_row_var v t1
    | _ -> false
  in
  p_exists "the stored heads meet in a deferred crossing" pending ~f:(function
    | Row.Row_eq { r1; r2; _ } -> crossed r1 r2 || crossed r2 r1
    | _ -> false);
  (* The input admits a = [2] and b = c = []. Supply that witness to the residual. *)
  let assign v dims =
    Row.Row_eq { r1 = bare v; r2 = { (bare v) with bcast = Broadcastable; dims }; origin = [] }
  in
  let left, env =
    Row.solve_inequalities ~stage:Stage1
      (assign a [ two () ] :: assign b [] :: assign c [] :: pending)
      env
  in
  p_empty "the witness discharges the crossing" ~over:pending left;
  p_all "the witness closes both heads to the empty row" [ t1; t2 ] ~f:(fun v ->
      match Row.subst_row env (bare v) with
      | { beg_dims = []; bcast = Broadcastable; dims = []; _ } -> true
      | _ -> false)
