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

let assign v dims =
  Row.Row_eq { r1 = bare v; r2 = { (bare v) with bcast = Broadcastable; dims }; origin = [] }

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

(* Compare the cache itself before and after a call. An equality can identify two residuals later,
   so counting the remaining variables would miss cache insertions. *)
let templates () =
  List.Assoc.find_exn (Row.solver_census ()) ~equal:String.equal "global_template_cache"

let axes n = List.init n ~f:(fun _ -> two ())
let flank v l r = { (bare v) with beg_dims = axes l; dims = axes r }
let pin v n = assign v (axes n)
let job res opnd = Row.Row_ineq { res; opnd; origin = [] }
let stage = Row.solve_inequalities ~stage:Stage1

let closed env (v, n) =
  let r = Row.subst_row env (bare v) in
  match r.bcast with
  | Row_var _ -> false
  | Broadcastable ->
      List.equal Int.equal
        (List.map (r.beg_dims @ r.dims) ~f:Row.dim_to_int_exn)
        (List.init n ~f:(fun _ -> 2))

(* The six jobs all spend one hidden axis. Their signed (trailing, leading) differences are (2,-1)
   twice, (-1,2) twice, (1,0) and (0,1). The first two twins add one leading axis to both sides, the
   next two add one trailing axis. Every negative difference is clamped away when building the
   actual template. Keying by those exposed axes alone would leave just two entries. All the jobs
   have a common witness a=[2], operands=[]. *)
let () =
  let a = Row.get_row_var () in
  let requests =
    [ (1, 0, 0, 2); (2, 0, 1, 2); (0, 1, 2, 0); (0, 2, 2, 1); (0, 0, 0, 1); (0, 0, 1, 0) ]
  in
  let operands = List.map requests ~f:(fun _ -> Row.get_row_var ()) in
  let jobs =
    List.map2_exn requests operands ~f:(fun (l, r, u, v) b -> job (flank a l r) (flank b u v))
  in
  let before = templates () in
  let pending, env = stage jobs Row.empty_env in
  let misses = templates () - before in
  p "six unit deficits occupy four signed cache entries" (misses = 4);
  let shifted = function
    | Row.Row_ineq { res; opnd; _ } -> List.length res.dims <> List.length opnd.dims
    | _ -> false
  in
  p_exists "a shifted comparison waits for a binding" pending ~f:shifted;
  let pending, env = stage pending env in
  p_exists "retry alone leaves a shifted comparison" pending ~f:shifted;
  p "retry adds no templates" (templates () - before = misses);
  let witness = (a, 1) :: List.map operands ~f:(fun v -> (v, 0)) in
  let left, env = stage (List.map witness ~f:(fun (v, n) -> pin v n) @ pending) env in
  p_empty "the common witness discharges all shifted residuals" ~over:pending left;
  p_all "the solved rows agree with the common witness" witness ~f:(closed env)

(* Both schedules equate a and d before either template is committed. An equality dispatched first
   makes the second request see the same parent immediately. Dispatched last, it leaves two keys
   whose residual heads are unified later. *)
let alias_schedule ~first =
  let a = Row.get_row_var ()
  and d = Row.get_row_var ()
  and b = Row.get_row_var ()
  and c = Row.get_row_var () in
  let alias = Row.Row_eq { r1 = bare a; r2 = bare d; origin = [] } in
  let jobs = [ job (bare a) (trailing b); job (bare d) (trailing c) ] in
  let jobs = if first then alias :: jobs else jobs @ [ alias ] in
  let before = templates () in
  let pending, env = stage jobs Row.empty_env in
  let misses = templates () - before in
  let same = Row.equal_row_var (parent env b) (parent env c) in
  let left, env = stage (pin a 1 :: pin b 0 :: pin c 0 :: pending) env in
  (misses, same, List.is_empty left && closed env (d, 1))

let () =
  let early = alias_schedule ~first:true and late = alias_schedule ~first:false in
  let count_early, _, _ = early and count_late, _, _ = late in
  p "early aliasing needs one cache entry and late aliasing needs two"
    (count_early = 1 && count_late = 2);
  p_all "both schedules recover one common residual head" [ early; late ] ~f:(fun (_, same, _) ->
      same);
  p_all "pinning one result closes its alias in both schedules" [ early; late ]
    ~f:(fun (_, _, settled) -> settled)
