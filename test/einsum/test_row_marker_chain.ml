(* gh-ocannl-2982. A rank fact propagates along a chain, but a marked broadcast comparison need not.
   V = [2,9], E = [2].<> and W = <>.[2] satisfy V <= E <= W. The direct comparison V <= W instead
   pairs 9 and 2. Exercise the two propagation paths in Stage1, the direct negative control and the
   corresponding public example. *)

open Base
open Ocannl
open Verdict.Claims

type history =
  | Closed
  | Shortcut
  | Pinned
  | Stored
  | Reversed
  | Center_first
  | Forwarded
  | Split
  | Cap_last
  | Open
  | Alias

type outcome = Solved | Compared_nine_with_two

let run ?(aligned = false) history =
  let fresh () = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
  let v = fresh () and e = fresh () and w = fresh () in
  let dims = List.map ~f:(fun d -> Row.get_default_dim ~d ()) in
  let closed l r = { v with bcast = Broadcastable; beg_dims = dims l; dims = dims r } in
  let wide = closed [] [ 2; 9 ] and leading = closed [ 2 ] [] in
  let last = if aligned then leading else closed [] [ 2 ] in
  let pin r1 r2 = Row.Row_eq { r1; r2; origin = [] } in
  let le res opnd = Row.Row_ineq { res; opnd; origin = [] } in
  let a = [ le v e ] and b = [ le e w ] and root = [ pin v wide ] in
  let downstream = [ pin e leading; pin w last ] in
  let pins = root @ downstream in
  let steps =
    match history with
    | Closed -> [ [ le wide leading; le leading last ] ]
    | Shortcut -> [ [ le wide last ] ]
    | Pinned -> [ pins; a; b ]
    | Stored -> [ a; b; pins ]
    | Reversed -> [ b; a; pins ]
    | Center_first -> [ a; b; downstream; root ]
    | Forwarded -> [ root; a; b; downstream ]
    | Split -> [ a; b; root; [ pin w last ]; [ pin e leading ] ]
    | Cap_last -> [ b; root; a; downstream ]
    | Open ->
        let t = fresh () in
        [ a; b; [ pin v { t with dims = wide.dims } ]; [ pin t (closed [] []) ]; downstream ]
    | Alias ->
        let x = fresh () in
        [ a; [ le x w ]; [ pin x e ]; root; downstream ]
  in
  Row.reset_row_visit_emissions ();
  let verdict =
    match
      List.fold steps ~init:([], Row.empty_env) ~f:(fun (pending, env) next ->
          Row.solve_inequalities ~stage:Stage1 (next @ pending) env)
    with
    | [], env ->
        let closed_axes var =
          let actual = Row.subst_row env var in
          let axes = List.map ~f:Row.dim_to_int_exn in
          match actual.bcast with
          | Row_var _ -> failwith "unresolved row after a concrete pin"
          | Broadcastable -> (axes actual.beg_dims, axes actual.dims)
        in
        let same (a, b) (x, y) = List.equal Int.equal a x && List.equal Int.equal b y in
        (match history with
        | Closed | Shortcut -> ()
        | Pinned | Stored | Reversed | Center_first | Forwarded | Split | Cap_last | Open | Alias ->
            (* V appears only as a rigid result. When the intermediate is pinned first it may have
               exposed a leading 2 in V before the flat equality arrives. E and W both occur as
               operands and must retain their actual splits. *)
            let l, r = closed_axes v in
            if not (List.equal Int.equal (l @ r) [ 2; 9 ]) then failwith "lost V pin";
            if not (same (closed_axes e) ([ 2 ], [])) then failwith "lost E pin";
            if not (same (closed_axes w) (if aligned then ([ 2 ], []) else ([], [ 2 ]))) then
              failwith "lost W pin");
        Solved
    | _ -> failwith "a comparison was deferred despite concrete pins"
    | exception (Row.Shape_error (_, trace) as exn) ->
        if
          List.exists trace ~f:(function
            | Row.Dim_mismatch [ Row.Dim { d = 9; _ }; Row.Dim { d = 2; _ } ] -> true
            | _ -> false)
        then Compared_nine_with_two
        else raise exn
  in
  (verdict, Row.row_visit_emissions ())

let () =
  let solved history = match run history with Solved, _ -> true | _ -> false in
  p_all "both local comparisons hold directly and with early pins" [ Closed; Pinned; Center_first ]
    ~f:solved;
  p "the transitive shortcut alone compares 9 with 2"
    (match run Shortcut with Compared_nine_with_two, 0 -> true | _ -> false);
  let late = [ Stored; Reversed; Forwarded; Split; Cap_last; Open; Alias ] in
  p_all "the two comparisons survive late pins in both edge orders" late ~f:solved;
  p_all "aligning the last marker admits all schedules"
    ([ Closed; Shortcut; Pinned; Center_first ] @ late)
    ~f:(fun h -> match run ~aligned:true h with Solved, _ -> true | _ -> false)

(* Delaying the choice of a marker cannot change a rank contradiction. *)
let () =
  let rejects leading =
    let e = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
    let closed l r =
      let dims = List.map ~f:(fun d -> Row.get_default_dim ~d ()) in
      { e with bcast = Broadcastable; beg_dims = dims l; dims = dims r }
    in
    let le res opnd = Row.Row_ineq { res; opnd; origin = [] } in
    let cap = closed [] [ 2; 9 ] in
    let opnd = if leading then closed [ 2 ] [ 2; 9 ] else closed [] [ 2; 2; 9 ] in
    let pending, env = Row.solve_inequalities ~stage:Stage1 [ le cap e ] Row.empty_env in
    match Row.solve_inequalities ~stage:Stage1 (le e opnd :: pending) env with
    | _ -> false
    | exception Row.Shape_error (_, trace) ->
        List.exists trace ~f:(function Row.Row_mismatch _ -> true | _ -> false)
  in
  p_all "Stage1 rejects rank three under a two-axis cap before choosing a marker" [ true; false ]
    ~f:rejects

(* A cap can still guide unpinned closing. Try adding the cap before the edges and after them,
   including a diamond with the same source. *)
let () =
  let check first =
    let fresh () = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
    let v = fresh () and x = fresh () and y = fresh () and w = fresh () in
    let width = List.map [ 2; 9 ] ~f:(fun d -> Row.get_default_dim ~d ()) in
    let cap = { v with bcast = Broadcastable; dims = width } in
    let le res opnd = Row.Row_ineq { res; opnd; origin = [] } in
    let edges = [ le v x; le v y; le x w; le y w ] in
    let bounds = [ le cap v ] in
    let steps = if first then [ bounds; edges ] else [ edges; bounds ] in
    let jobs, env =
      List.fold steps ~init:([], Row.empty_env) ~f:(fun (jobs, env) step ->
          Row.solve_inequalities ~stage:Stage1 (step @ jobs) env)
    in
    let _, env =
      Row.solve_inequalities ~stage:Stage3 (Row.Terminal_row (false, w, []) :: jobs) env
    in
    Row.equal_modulo_proj cap (Row.subst_row env w)
  in
  p_all "an unpinned leaf can still take a wide bound through a diamond" [ true; false ] ~f:check

(* Direct, held and marker-sensitive upstream bounds all count at closing. Keep the two branches
   separate until the candidate is read, with the edges either first or last. *)
let () =
  let check first =
    let fresh () = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
    let v = fresh () and e = fresh () and w = fresh () in
    let dims =
      List.map ~f:(fun d -> if d = 1 then Row.get_bcast_dim ~d () else Row.get_default_dim ~d ())
    in
    let closed l r = { v with bcast = Broadcastable; beg_dims = dims l; dims = dims r } in
    let trailing = closed [] in
    let le res opnd = Row.Row_ineq { res; opnd; origin = [] } in
    let solve bounds expected =
      let edges = [ le v e; le e w ] in
      let steps = if first then [ bounds; edges ] else [ edges; bounds ] in
      match
        let jobs, env =
          List.fold steps ~init:([], Row.empty_env) ~f:(fun (jobs, env) step ->
              Row.solve_inequalities ~stage:Stage1 (step @ jobs) env)
        in
        Row.solve_inequalities ~stage:Stage3 (Row.Terminal_row (false, w, []) :: jobs) env
      with
      | _, env -> Row.equal_modulo_proj (trailing expected) (Row.subst_row env w)
      | exception Row.Shape_error _ -> false
    in
    let direct = solve [ le (trailing [ 2; 9 ]) v; le (trailing [ 7; 2; 9 ]) w ] [ 2; 9 ] in
    let held = solve [ le (trailing [ 5; 2; 9 ]) v; le (trailing [ 2; 3 ]) v ] [ 2; 1 ] in
    let split = solve [ le (closed [ 5 ] [ 2; 9 ]) v; le (trailing [ 5; 2; 9 ]) v ] [ 2; 9 ] in
    (direct, held, split)
  in
  let answers = List.map [ true; false ] ~f:check in
  p_all "a direct bound still respects the inherited rank" answers ~f:(fun (d, _, _) -> d);
  p_all "an inherited bound accounts for held upstream caps" answers ~f:(fun (_, h, _) -> h);
  p_all "an inherited bound uses the common flanks upstream" answers ~f:(fun (_, _, s) -> s)

(* The same chain through public tensor operations. Capture each entire output row. The middle
   identity permutation of a vector moves its marker past the one explicit axis. The open leaf W
   supplies offsets [0,1], so the first ReLU maps those two cells directly and the second repeats
   each of them nine times. Only the registration order of the three pins changes. *)
open Ocannl.Nn_blocks.DSL_modules

let capture t =
  let r = Shape.get_variable_ref "r" in
  let identity = NTDSL.einsum1 ~capture_dims:[ r ] "..r.. => ..r.." t () in
  (r, identity)

let surface (first, second, third) =
  Tensor.unsafe_reinitialize ();
  Row.reset_row_visit_emissions ();
  let w = NTDSL.term ~label:[ "w" ] ~batch_dims:[] ~input_dims:[] ~fetch_op:Range_over_offsets () in
  let e = NTDSL.relu w () in
  let v = NTDSL.relu e () in
  let wide = NTDSL.range_of_shape ~output_dims:[ 2; 9 ] () in
  let trailing = NTDSL.range_of_shape ~output_dims:[ 2 ] () in
  let leading = NTDSL.einsum1 "i,..r.. => i,..r.." trailing () in
  let pair t u =
    let x, y = capture t in
    let z, _ = capture u in
    ((fun () -> Shape.set_equal x z), y)
  in
  let pv, out = pair v wide in
  let pe, _ = pair e leading in
  let pw, _ = pair w trailing in
  let pin = function 'v' -> pv () | 'e' -> pe () | 'w' -> pw () | _ -> assert false in
  pin first;
  pin second;
  pin third;
  let name = Printf.sprintf "marker_chain_%c%c%c" first second third in
  let check = name ^ " computes the requested broadcast" in
  let dims = Shape.to_dims v.Tensor.shape in
  let shape_ok =
    Array.equal Int.equal dims [| 2; 9 |]
    && List.length e.Tensor.shape.output.beg_dims = 1
    && List.length w.Tensor.shape.output.beg_dims = 0
  in
  let forward t =
    let comp = Train.forward t in
    { comp with asgns = Ir.Assignments.Block_comment (name, comp.asgns) }
  in
  let ctx = Train.run_once ~f:forward (Context.cpu ()) out in
  Exn.protect
    ~finally:(fun () -> Context.release ctx)
    ~f:(fun () ->
      p check
        (shape_ok
        && Array.equal Float.equal
             (Context.get_values ctx out.Tensor.value)
             (Array.init 18 ~f:(fun i -> Float.of_int (i / 9)))))

let () =
  List.iter
    [
      ('v', 'e', 'w');
      ('v', 'w', 'e');
      ('e', 'v', 'w');
      ('w', 'v', 'e');
      ('e', 'w', 'v');
      ('w', 'e', 'v');
    ]
    ~f:surface

(* gh-ocannl-2984. The public mirror of the raw two-cap store pins W at the leading edge. Projection
   checking used to catch the mismatch only after global inference had reached the pre-commit
   publication hook. *)
let shared_operand n =
  Tensor.unsafe_reinitialize ();
  let w = NTDSL.term ~label:[ "w" ] ~batch_dims:[] ~input_dims:[] ~fetch_op:Range_over_offsets () in
  let vector = NTDSL.range_of_shape ~output_dims:[ 3 ] () in
  let leading = NTDSL.einsum1 "i,..r.. => i,..r.." vector () in
  Shape.infer_equal w.Tensor.shape leading.Tensor.shape;
  let wide = NTDSL.relu w ~output_dims:[ n; 3; 2 ] () in
  let _short = NTDSL.relu w ~output_dims:[ 3; 2 ] () in
  let published = ref false in
  let hook () = published := true in
  match
    Shape.For_testing.with_closure_publication_hook hook (fun () -> Shape.to_dims wide.Tensor.shape)
  with
  | exception (Row.Shape_error (_, trace) as exn) ->
      if
        List.exists trace ~f:(function
          | Row.Dim_mismatch [ Row.Dim { d = 9; _ }; Row.Dim { d = 3; _ } ] -> true
          | _ -> false)
      then `Mismatch !published
      else raise exn
  | dims -> `Accepted (!published, Array.to_list dims, List.length w.Tensor.shape.output.beg_dims)

let () =
  p "incompatible consumers reject before global shape publication"
    (match shared_operand 9 with `Mismatch false -> true | _ -> false);
  p "compatible consumers reach publication with a leading pin"
    (match shared_operand 3 with `Accepted (true, [ 3; 3; 2 ], 1) -> true | _ -> false)
