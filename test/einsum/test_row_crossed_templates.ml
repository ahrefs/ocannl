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

(* These fixtures use only row comparisons over literal dimensions. Here every equality is aligned
   or has equal total flank lengths, so no asymmetric equality mints an intermediate row. Each cache
   miss mints one row. Every deficit mints one dimension per exposed axis, even on a cache hit.
   Row.var_mark counts both kinds together. Subtracting the cache growth isolates these axes. *)
let observe jobs =
  let before = templates () and start = Row.var_mark () in
  let pending, env = stage jobs Row.empty_env in
  let misses = templates () - before in
  (pending, env, misses, Row.var_mark () - start - misses)

let is_twos (r : Row.t) n =
  match r.bcast with
  | Row_var _ -> false
  | Broadcastable ->
      List.equal Int.equal
        (List.map (r.beg_dims @ r.dims) ~f:Row.dim_to_int_exn)
        (List.init n ~f:(fun _ -> 2))

let closed env (v, n) = is_twos (Row.subst_row env (bare v)) n

(* The six jobs all spend one hidden axis. Their signed (trailing, leading) differences are (2,-1)
   twice, (-1,2) twice, (1,0) and (0,1). In the first pair the second request adds one leading axis
   to both sides, and in the second pair it adds a trailing axis. Every negative difference is
   clamped away when building the actual template. Keying by those exposed axes alone would leave
   just two entries. All the jobs have a common witness a=[2], operands=[]. *)
let () =
  let a = Row.get_row_var () in
  let requests =
    [ (1, 0, 0, 2); (2, 0, 1, 2); (0, 1, 2, 0); (0, 2, 2, 1); (0, 0, 0, 1); (0, 0, 1, 0) ]
  in
  let operands = List.map requests ~f:(fun _ -> Row.get_row_var ()) in
  let jobs =
    List.map2_exn requests operands ~f:(fun (l, r, u, v) b -> job (flank a l r) (flank b u v))
  in
  let pending, env, misses, spent = observe jobs in
  p "cache hits still spend one axis per unit deficit" (spent = List.length jobs);
  p "six unit deficits occupy four signed cache entries" (misses = 4);
  let shifted = function
    | Row.Row_ineq { res; opnd; _ } -> List.length res.dims <> List.length opnd.dims
    | _ -> false
  in
  p_exists "a shifted comparison waits for a binding" pending ~f:shifted;
  let before = Row.var_mark () in
  let pending, env = stage pending env in
  p_exists "retry alone leaves a shifted comparison" pending ~f:shifted;
  p "retry adds no fresh variables" (Row.var_mark () = before);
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
  let pending, env, misses, _ = observe jobs in
  let same = Row.equal_row_var (parent env b) (parent env c) in
  let left, env = stage (pin a 1 :: pin b 0 :: pin c 0 :: pending) env in
  (misses, same, left, closed env (d, 1))

let () =
  let early = alias_schedule ~first:true and late = alias_schedule ~first:false in
  let count_early, _, _, _ = early and count_late, _, _, _ = late in
  p "early aliasing needs one cache entry and late aliasing needs two"
    (count_early = 1 && count_late = 2);
  p_all "both schedules recover one common residual head" [ early; late ] ~f:(fun (_, same, _, _) ->
      same);
  p_empty "both alias schedules discharge their residuals" ~over:[ early; late ]
    (List.concat_map [ early; late ] ~f:(fun (_, _, left, _) -> left));
  p_all "pinning one result closes its alias in both schedules" [ early; late ]
    ~f:(fun (_, _, _, settled) -> settled)

(* a_i >= a_(i+1) . [2]^width. Each row must have at least [width] more axes than its successor. The
   least witness has ranks width*n, ..., width, 0. The hidden result ranks sum to width*n*(n+1)/2. A
   chain of unit steps can exhaust this budget, even without any deferred equality siblings.
   Doubling the width separates the charge in axes from the cache size. *)
type run = {
  misses : int;
  width : int;
  spent : int;
  budget : int;
  visible : (int * int) list;
  left : Row.constraint_ list;
  stable : bool;
  solved : bool list;
}

let staircase ~n ~width ~reverse =
  let vars = Array.init (n + 1) ~f:(fun _ -> Row.get_row_var ()) in
  let jobs = List.init n ~f:(fun i -> job (bare vars.(i)) (flank vars.(i + 1) 0 width)) in
  let jobs = if reverse then List.rev jobs else jobs in
  let pending, env, misses, spent = observe jobs in
  let witness = List.init (n + 1) ~f:(fun i -> (vars.(i), width * (n - i))) in
  let budget = List.sum (module Int) witness ~f:snd in
  let visible =
    List.map witness ~f:(fun (v, rank) ->
        let t = Row.subst_row env (bare v) in
        (List.length t.beg_dims + List.length t.dims, rank))
  in
  let mark = Row.var_mark () in
  let left, env = stage (List.map witness ~f:(fun (v, k) -> pin v k) @ pending) env in
  {
    misses;
    width;
    spent;
    budget;
    visible;
    left;
    stable = Row.var_mark () = mark;
    solved = List.map witness ~f:(closed env);
  }

let () =
  let runs =
    List.concat_map [ 2; 3; 4; 5 ] ~f:(fun n ->
        List.concat_map [ 1; 2 ] ~f:(fun width ->
            List.map [ false; true ] ~f:(fun reverse -> staircase ~n ~width ~reverse)))
  in
  p_all ~min:16 "both orders exhaust the staircase budget in exposed axes" runs ~f:(fun r ->
      r.spent = r.budget);
  p_all "doubling the step width still needs one cache entry per step" runs ~f:(fun r ->
      r.misses * r.width = r.spent);
  p_all "every row exposes its least possible rank"
    (List.concat_map runs ~f:(fun r -> r.visible))
    ~f:(fun (actual, expected) -> actual = expected);
  p_empty "the staircase witnesses discharge all residuals" ~over:runs
    (List.concat_map runs ~f:(fun r -> r.left));
  p_all "the staircase witnesses settle without further fresh variables" runs ~f:(fun r -> r.stable);
  p_all "the closed rows recover all staircase witnesses"
    (List.concat_map runs ~f:(fun r -> r.solved))
    ~f:Fn.id

(* gh-ocannl-2981. Opposite splits of the same rigid result must admit both the rank-one witness and
   the scalar. Taking separate flank minima lost the former. *)
let caps ~leading_first order =
  let v = Row.get_row_var () in
  let cap l r = job { (flank v l r) with bcast = Broadcastable } (bare v) in
  let a, b = if leading_first then (cap 1 0, cap 0 1) else (cap 0 1, cap 1 0) in
  let one = pin v 1 in
  let check rank jobs env =
    let pending, env = stage jobs env in
    (pending, closed env (v, rank))
  in
  match order with
  | `Last -> check 1 [ a; b; one ] Row.empty_env
  | `Incremental ->
      let pending, env = stage [ a; b ] Row.empty_env in
      check 1 (one :: pending) env
  | `First -> check 1 [ one; a; b ] Row.empty_env
  | `Middle -> check 1 [ a; one; b ] Row.empty_env
  | `Repeated -> check 1 [ a; a; one ] Row.empty_env
  | `Scalar -> check 0 [ a; b; pin v 0 ] Row.empty_env

let () =
  let both orders =
    List.concat_map [ false; true ] ~f:(fun leading_first ->
        List.map orders ~f:(caps ~leading_first))
  in
  let controls = both [ `First; `Middle; `Repeated; `Scalar ] in
  p_all ~min:8 "both flank orders admit early rank-one witnesses, repeated bounds and scalar pins"
    controls ~f:snd;
  let late = both [ `Last; `Incremental ] in
  p_all ~min:4 "both flank orders admit late rank-one pins across calls too" late ~f:snd;
  let runs = controls @ late in
  p_empty "successful cap checks have no pending work" ~over:runs (List.concat_map runs ~f:fst)

(* gh-ocannl-2984. [2,3,9] and [2,3] agree on their prefix, but only the latter can supply a
   trailing 3. A shorter result alone cannot validate a late pin. *)
let two_caps ~reverse ~tip ~left schedule =
  let v = bare (Row.get_row_var ()) in
  let dims = List.map ~f:(fun d -> Row.get_default_dim ~d ()) in
  let rigid l r = { v with bcast = Broadcastable; beg_dims = dims l; dims = dims r } in
  let wide = rigid [ 2; 3; tip ] [] and short = rigid [ 2; 3 ] [] in
  let a, b = if reverse then (short, wide) else (wide, short) in
  let target = if left then rigid [ 2 ] [] else rigid [] [ 3 ] in
  let bind = Row.Row_eq { r1 = v; r2 = target; origin = [] } in
  let x = job a v and y = job b v in
  let steps =
    match schedule with
    | `First -> [ [ bind; x; y ] ]
    | `Last -> [ [ x; y; bind ] ]
    | `Incremental -> [ [ x; y ]; []; []; [ bind ] ]
  in
  let run (pending, env) jobs =
    let pending, env = stage (pending @ jobs) env in
    if List.length pending > 1 then failwith "cap retry grew the queue";
    (pending, env)
  in
  match List.fold steps ~init:([], Row.empty_env) ~f:run with
  | exception (Row.Shape_error (_, trace) as exn) ->
      if
        List.exists trace ~f:(function
          | Row.Dim_mismatch [ Row.Dim { d = 9; _ }; Row.Dim { d = 3; _ } ] -> true
          | _ -> false)
      then `Mismatch
      else raise exn
  | [], env -> (
      let actual = Row.subst_row env v in
      (* Replay both original comparisons on the returned solution in a fresh store. *)
      let pending, _ = stage [ job wide actual; job short actual ] Row.empty_env in
      let same = List.equal Int.equal in
      let axes = List.map ~f:Row.dim_to_int_exn in
      match actual.bcast with
      | Broadcastable
        when List.is_empty pending
             && same (axes actual.beg_dims) (axes target.beg_dims)
             && same (axes actual.dims) (axes target.dims) ->
          `Verified
      | _ -> failwith "pin missing or replay incomplete")
  | _ -> failwith "residual work despite concrete pins"

let () =
  let runs ~tip ~left =
    List.concat_map [ true; false ] ~f:(fun reverse ->
        List.map [ `First; `Last; `Incremental ] ~f:(two_caps ~tip ~left ~reverse))
  in
  p_all ~min:6 "both cap orders reject the trailing 3 against 9, even after retries"
    (runs ~tip:9 ~left:false) ~f:(function
    | `Mismatch -> true
    | _ -> false);
  p_all ~min:12 "a leading 2 or a matching trailing 3 survives independent replay"
    (runs ~tip:9 ~left:true @ runs ~tip:3 ~left:false)
    ~f:(function `Verified -> true | _ -> false)
