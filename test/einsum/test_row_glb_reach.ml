(** gh-ocannl-2126: a row's lower bound travels the whole chain of bounds, as a dimension's does, so
    what a row closes to does not depend on how many operations stand between it and the solved row
    that bounds it. A row that resolves at its use sites closes to the bound; the operation results
    on the way take no use-site bound themselves and close after their arguments, to what those
    require (gh-544).

    While the bound reached two hops (gh-ocannl-2024), a leaf three operations from a solved row
    closed empty, and a draw's sibling bounded only through a stage-6 row closed empty and repeated.
    test/operations/row_glb_reach_executed pins the executed side. Each store below prints its
    closed rows; the claims pin them. *)

open! Base
open Ocannl
open Verdict.Claims

let origin : Row.constraint_origin list =
  [
    {
      lhs_name = "test";
      lhs_kind = `Output;
      rhs_name = "test";
      rhs_kind = `Output;
      operation = None;
    };
  ]

let dim d = Row.get_default_dim ~d ()
let prov kind = Row.provenance ~sh_id:41 ~kind
let fresh ?(kind = `Output) () = Row.get_row_for_var (prov kind) (Row.get_row_var ())
let var_of (r : Row.t) = match r.bcast with Row_var v -> v | Broadcastable -> assert false

let closed dims =
  { Row.beg_dims = []; dims = List.map dims ~f:dim; bcast = Broadcastable; prov = prov `Output }

let ineq res opnd = Row.Row_ineq { res; opnd; origin }
let eq r1 r2 = Row.Row_eq { r1; r2; origin }
let all_stages = [ Row.Stage1; Stage2; Stage3; Stage4; Stage5; Stage6a; Stage6b; Stage7 ]
let block = 4

(* By default, a packed draw's round-up total over [rows], as [Uint4x32_to_prec] builds it. *)
let draw_with ?(round_up = true) counter rows =
  Row.Rows_constr
    {
      r = rows;
      constr =
        Total_elems
          {
            numerator =
              Strided_var
                {
                  coeff = Utils.safe_lazy "test block" (fun () -> block);
                  var = counter;
                  denom = 1;
                  round_up;
                };
            divided_by = [];
            keep_axis = false;
          };
      origin;
    }

let draw rows =
  let counter = Row.get_var () in
  (counter, draw_with counter rows)

(* One stage-1 solve per step, the shape of per-registration solving, then every stage. [leaves] are
   terminal rows; every row of [rows] is a shape to close. *)
let solve ~leaves ~rows steps =
  let init =
    List.map leaves ~f:(fun r -> Row.Terminal_row (false, r, origin))
    @ List.map rows ~f:(fun r -> Row.Shape_row (r, origin))
  in
  let pending, env =
    List.fold steps ~init:(init, Row.empty_env) ~f:(fun (pending, env) step ->
        Row.solve_inequalities ~stage:Stage1 (step @ pending) env)
  in
  snd
    (List.fold all_stages ~init:(pending, env) ~f:(fun (c, env) stage ->
         Row.solve_inequalities ~stage c env))

let axes env (r : Row.t) =
  let r = Row.subst_row env r in
  let shown =
    List.map (r.beg_dims @ r.dims) ~f:(function
      | Row.Dim { d; _ } -> Int.to_string d
      | Var v -> Option.value_map (Row.get_dim_val env v) ~default:"?" ~f:Int.to_string
      | _ -> "?")
  in
  "[" ^ String.concat ~sep:"," shown ^ match r.bcast with Row_var _ -> ",..]" | _ -> "]"

(* [build] makes fresh rows (rank facts are global, so every store takes its own) and returns them
   with the store; the result is the closed rows, or the error. *)
let closes name build =
  let leaves, rows, steps, extra = build () in
  let outcome =
    match solve ~leaves ~rows steps with
    | env -> Ok (List.map rows ~f:(axes env) @ List.map extra ~f:(fun f -> f env))
    | exception Row.Shape_error (msg, _) -> Error msg
  in
  Stdio.printf "%s\n  %s\n" name
    (match outcome with
    | Ok shown -> String.concat ~sep:" " shown
    | Error msg -> "Shape_error: " ^ msg);
  fun want -> match outcome with Ok shown -> List.equal String.equal shown want | Error _ -> false

(* A chain of [n] results between a solved row and a leaf: [u <= e_1 <= ... <= e_n <= leaf]. *)
let chain n () =
  let u = fresh () and l = fresh () in
  let es = List.init n ~f:(fun _ -> fresh ()) in
  Row.add_resolve_at_use (var_of l);
  let rec bounds = function a :: (b :: _ as rest) -> ineq a b :: bounds rest | _ -> [] in
  ([ l ], (u :: es) @ [ l ], [ bounds ((u :: es) @ [ l ]); [ eq u (closed [ 3 ]) ] ], [])

(* gh-ocannl-2024's store, three hops from a solved row to a leaf, and the chain at other lengths.
   The same store past an alias is test_row_bound_emissions'. *)
let () =
  Verdict.case "a leaf at the end of a chain" @@ fun () ->
  let lengths = [ 1; 2; 3; 6 ] in
  let shown =
    List.map lengths ~f:(fun n ->
        let names = ("u" :: List.init n ~f:(fun i -> Printf.sprintf "e%d" (i + 1))) @ [ "leaf" ] in
        closes
          (Printf.sprintf "%s, u := [3]  (rows %s)" (String.concat ~sep:" <= " names)
             (String.concat ~sep:" " names))
          (chain n))
  in
  (* The results between take the leaf's axes with it: a result has at least its operand's. *)
  p_all "at every length the leaf takes the bound, and the results between it"
    (List.zip_exn lengths shown) ~f:(fun (n, shows) ->
      shows (List.init (n + 2) ~f:(fun _ -> "[3]")))

(* gh-ocannl-1961's chain: a draw's sibling row [a] bounded only by [w], a use-site row whose own
   bound closes it at stage 6. *)
let () =
  Verdict.case "a draw's sibling bounded through a stage-6 row" @@ fun () ->
  let shows =
    closes "[5] <= w <= a, draw over [a; o]  (rows a o w; counter)" (fun () ->
        let a = fresh ~kind:`Batch () and ro = fresh () and w = fresh () in
        Row.add_resolve_at_use (var_of a);
        Row.add_resolve_at_use (var_of w);
        let counter, total = draw (Two_rows (a, ro)) in
        ( [],
          [ a; ro; w ],
          [ [ ineq (closed [ 5 ]) w; ineq w a ]; [ total ] ],
          [
            (fun env ->
              Option.value_map (Row.get_dim_val env counter) ~default:"?" ~f:Int.to_string);
          ] ))
  in
  pf "the sibling takes w's 5, and the draw sizes its blocks for it"
    (shows [ "[5]"; "[]"; "[5]"; "2" ])

(* Two bounds meet in the leaf's GLB: incompatible ones join to the broadcast top. *)
let () =
  Verdict.case "a join" @@ fun () ->
  let shows =
    closes "u1 <= e1 <= o <= leaf, u2 <= e2 <= o, u1 := [3], u2 := [4]  (rows u1 u2 o leaf)"
      (fun () ->
        let u1 = fresh () and u2 = fresh () and e1 = fresh () and e2 = fresh () in
        let o = fresh () and l = fresh () in
        Row.add_resolve_at_use (var_of l);
        ( [ l ],
          [ u1; u2; o; l ],
          [
            [ ineq u1 e1; ineq e1 o; ineq u2 e2; ineq e2 o; ineq o l ];
            [ eq u1 (closed [ 3 ]) ];
            [ eq u2 (closed [ 4 ]) ];
          ],
          [] ))
  in
  pf "incompatible bounds join to the broadcast top" (shows [ "[3]"; "[4]"; "[1]"; "[1]" ])

(* gh-ocannl-2180: a result with an axis of its own, a numeric literal's ([u + 1]), between a leaf
   and its use site. The leaf closing to its bound took that axis itself, which closed minimal as a
   result's does; it takes an axis of its own now, bounded by the result's, and the result's follows
   from it. With two such results the GLB join keeps one axis variable, and the other result stays
   related to the leaf through its held inequality: without it that result closed minimal under a
   leaf of 3. *)
let () =
  Verdict.case "a leaf under results with axes of their own" @@ fun () ->
  let with_axis () = { (fresh ()) with Row.dims = [ Row.Var (Row.get_var ()) ] } in
  let leaf_under results () =
    let l = fresh () in
    Row.add_resolve_at_use (var_of l);
    let rs = List.init results ~f:(fun _ -> with_axis ()) in
    ( [ l ],
      rs @ [ l ],
      [ List.map rs ~f:(fun r -> ineq r l); List.map rs ~f:(fun r -> ineq (closed [ 3 ]) r) ],
      [] )
  in
  let one = closes "[3] <= e <= leaf, e = ..,d  (rows e leaf)" (leaf_under 1) in
  let two =
    closes "[3] <= e1 <= leaf, [3] <= e2 <= leaf, e1 = ..,d1, e2 = ..,d2  (rows e1 e2 leaf)"
      (leaf_under 2)
  in
  pf "one result: the leaf takes the use site's 3, and the result with it" (one [ "[3]"; "[3]" ]);
  pf "two results: the leaf takes 3, and both results with it" (two [ "[3]"; "[3]"; "[3]" ])

(* gh-ocannl-2224: each mixed orientation retains the displaced variable's relation. A closed row
   with its own result axis has no other equation that could repair a lost bound. *)
let () =
  Verdict.case "mixed bounds retain both consumers" @@ fun () ->
  let store ~concrete_first () =
    let u = fresh () in
    Row.add_resolve_at_use (var_of u);
    let r = { (closed []) with dims = [ Row.Var (Row.get_var ()) ] } in
    let counter, total = draw (One_row u) in
    let bounds =
      if concrete_first then [ [ ineq (closed [ 3 ]) u ]; [ ineq r u ] ]
      else [ [ ineq r u ]; [ ineq (closed [ 3 ]) u ] ]
    in
    ( [],
      [ r; u ],
      bounds @ [ [ total ] ],
      [ (fun env -> Option.value_map (Row.get_dim_val env counter) ~default:"?" ~f:Int.to_string) ]
    )
  in
  let variable_first =
    closes "variable bound, then concrete 3  (rows result draw; counter)"
      (store ~concrete_first:false)
  in
  let concrete_first =
    closes "concrete 3, then variable bound  (rows result draw; counter)"
      (store ~concrete_first:true)
  in
  pf "the displaced old variable remains related to the draw" (variable_first [ "[3]"; "[3]"; "1" ]);
  pf "the displaced incoming variable remains related to the draw"
    (concrete_first [ "[3]"; "[3]"; "1" ])

(* gh-ocannl-2269: keep both bounds available for equalities that can reconcile them. At Stage6a the
   solver refuses a pair that still needs an unsupported join on an open row. *)
let () =
  Verdict.case "mixed symbolic and composite bounds" @@ fun () ->
  let check kind composite =
    List.iter [ true; false ] ~f:(fun composite_first ->
        let u = fresh () in
        let variable = Row.Var (Row.get_var ()) in
        let first, second =
          if composite_first then (composite, variable) else (variable, composite)
        in
        let bound axis = ineq { (closed []) with dims = [ axis ] } u in
        let pending, env = Row.solve_inequalities ~stage:Stage1 [ bound first ] Row.empty_env in
        let pending, env = Row.solve_inequalities ~stage:Stage1 (bound second :: pending) env in
        let refused =
          match Row.solve_inequalities ~stage:Stage6a pending env with
          | _ -> false
          | exception Row.Shape_error (msg, _) ->
              String.equal msg
                (Printf.sprintf
                   "Row GLB cannot join a dimension variable with a %s (gh-ocannl-2269)" kind)
        in
        pf "%s is refused when it is the %s GLB bound" kind
          (if composite_first then "existing" else "incoming")
          refused)
  in
  let sym, _ = Ir.Indexing.get_static_symbol ~static_range:3 Ir.Indexing.Empty in
  check "symbolic dimension" (Row.get_sym_dim sym);
  check "stride or window"
    (Affine { stride = 2; over = Var (Row.get_var ()); conv = None; stride_offset = 0 });
  check "concatenation" (Concat [ Var (Row.get_var ()); dim 2 ])

(* Stage1 still receives equalities that can make the two bounds agree. *)
let () =
  Verdict.case "a later equality reconciles mixed bounds" @@ fun () ->
  let reconciled order =
    let u = fresh () in
    let variable = Row.Var (Row.get_var ()) in
    let symbol, _ = Ir.Indexing.get_static_symbol ~static_range:3 Ir.Indexing.Empty in
    let sym = Row.get_sym_dim symbol in
    let axis d = { (closed []) with dims = [ d ] } in
    let first = ineq (axis variable) u and second = ineq (axis sym) u in
    let tie = Row.Dim_eq { d1 = variable; d2 = sym; origin } in
    let close = eq u (axis sym) in
    match solve ~leaves:[] ~rows:[] (order first second tie close) with
    | env ->
        let row = Row.subst_row env u in
        (match row.bcast with Broadcastable -> true | Row_var _ -> false)
        && List.equal Row.equal_dim row.dims [ sym ]
    | exception Row.Shape_error _ -> false
  in
  p "equal bounds settle when the equality comes first"
    (reconciled (fun first second tie close -> [ [ tie; first; second; close ] ]));
  p "equal bounds settle when the equality follows both bounds in one batch"
    (reconciled (fun first second tie close -> [ [ first; second; tie; close ] ]));
  p "equal bounds settle when the equality arrives in a later batch"
    (reconciled (fun first second tie close -> [ [ first ]; [ second ]; [ tie; close ] ]))

(* gh-ocannl-2244: a packed draw under one result, below a result row with a concrete axis and an
   open tail ([relu u *. c[|5]]: the product's row is [5].<t>). The draw's GLB, [5].<t>, has no
   variable axis; the draw waited at stage 6a on its open tail, and the result between, closing
   empty at 6b, closed the draw empty. The twin repeats the result's bound on the draw, as both
   operands of [u *. u] give it. *)
let () =
  Verdict.case "a packed draw under a result, its GLB's axes concrete" @@ fun () ->
  let store ~repeats () =
    let y = { (fresh ()) with Row.dims = [ dim 5 ] } and r = fresh () and u = fresh () in
    Row.add_resolve_at_use (var_of u);
    let counter, total = draw (One_row u) in
    ( [],
      [ u; r; y ],
      [ ineq y r :: List.init repeats ~f:(fun _ -> ineq r u); [ total ] ],
      [ (fun env -> Option.value_map (Row.get_dim_val env counter) ~default:"?" ~f:Int.to_string) ]
    )
  in
  let once = closes "[5].<t> <= r <= u, draw over [u]  (rows u r y; counter)" (store ~repeats:1) in
  let twice =
    closes "[5].<t> <= r <= u twice, draw over [u]  (rows u r y; counter)" (store ~repeats:2)
  in
  pf "the draw takes the use site's 5, the result with it, and the draw sizes its blocks"
    (once [ "[5]"; "[5]"; "[5]"; "2" ]);
  pf "the repeated bound closes the same" (twice [ "[5]"; "[5]"; "[5]"; "2" ])

(* gh-ocannl-2247: [v = value] makes [value]'s axes [v]'s own, so a row that resolves at its use
   sites passes its mark to the dimension variables of the value it is solved to. A draw read
   through an einsum spec ([u ++ "ab => ba"]) is solved to the spec's axes, minted for the
   operation's result: unmarked, they closed minimal and the draw repeated
   (test/operations/row_glb_reach_executed pins the executed side). Each store is one Stage1 solve;
   the claims read the marks. *)
let () =
  Verdict.case "a solved row passes its mark to the axes it absorbs" @@ fun () ->
  let var () = Row.get_var () in
  let marked () =
    let r = fresh () in
    Row.add_resolve_at_use (var_of r);
    r
  in
  let flat beg_dims dims = { Row.beg_dims; dims; bcast = Broadcastable; prov = prov `Output } in
  let stage1 eqs = ignore (Row.solve_inequalities ~stage:Stage1 eqs Row.empty_env : _ * _) in
  let is_marked = Row.is_resolve_at_use_dim in
  (* Both flanks of the absorbed value, and the equation's sides swapped. *)
  let a = var () and b = var () in
  stage1 [ eq (marked ()) (flat [ Var a ] [ Var b ]) ];
  pf "a marked row's absorbed axes take the mark, both flanks" (is_marked a && is_marked b);
  let a = var () and b = var () in
  stage1 [ eq (flat [ Var a ] [ Var b ]) (marked ()) ];
  pf "the same with the equation's sides swapped" (is_marked a && is_marked b);
  let a = var () and b = var () in
  stage1 [ eq (fresh ()) (flat [ Var a ] [ Var b ]) ];
  pf "an unmarked row passes nothing" (not (is_marked a || is_marked b));
  (* [[a].<v> = [a; c]]: the flank solves [a := c] first, so the value [a] is [c] when stored. *)
  let a = var () and c = var () in
  stage1 [ eq { (marked ()) with dims = [ Var a ] } (flat [] [ Var a; Var c ]) ];
  pf "an axis the flank solved passes the mark to what it was solved to" (is_marked c);
  (* An open remainder shares the mark, and passes it on when it is solved in turn. *)
  let d = var () and e = var () and w = fresh () in
  stage1 [ eq (marked ()) { w with dims = [ Var d ] }; eq w (flat [] [ Var e ]) ];
  pf "the remainder takes the mark and passes it to its own axes"
    (Row.is_resolve_at_use (var_of w) && is_marked d && is_marked e);
  (* Composite axes: a stride's and a concatenation's variables. *)
  let o = var () and p = var () and q = var () in
  stage1
    [
      eq (marked ())
        (flat []
           [
             Affine { stride = 2; over = Var o; conv = None; stride_offset = 0 };
             Concat [ Var p; Var q ];
             dim 3;
           ]);
    ];
  pf "the variables of composite axes take the mark" (is_marked o && is_marked p && is_marked q);
  (* [[x].<v> = <v2>.[y]], balanced flanks: Stage1 defers it, solving neither row. *)
  let x = var () and y = var () in
  stage1 [ eq { (marked ()) with beg_dims = [ Var x ] } { (fresh ()) with dims = [ Var y ] } ];
  pf "a deferred equation marks no axis" (not (is_marked x || is_marked y));
  (* The marks are module-level inference state, which a rewind puts back. *)
  let a = var () in
  let saved = Row.capture_globals () in
  stage1 [ eq (marked ()) (flat [] [ Var a ]) ];
  let held = is_marked a in
  Row.restore_globals saved;
  pf "a rewind takes the mark back" (held && not (is_marked a))

(* What the mark does: a use site's 5 bounds the absorbed axis. Marked, the row closes to it;
   unmarked, it closes minimal, as an operation result's axis does. *)
let () =
  Verdict.case "an absorbed axis closes by the row's role" @@ fun () ->
  let store ~mark () =
    let u = fresh () and d = Row.Var (Row.get_var ()) in
    if mark then Row.add_resolve_at_use (var_of u);
    let spec = { Row.beg_dims = []; dims = [ d ]; bcast = Broadcastable; prov = prov `Output } in
    ([], [ u ], [ [ eq u spec; ineq (closed [ 5 ]) spec ] ], [])
  in
  let marked = closes "u := [d], [5] <= [d], u marked  (rows u)" (store ~mark:true) in
  let unmarked = closes "u := [d], [5] <= [d], u unmarked  (rows u)" (store ~mark:false) in
  pf "a marked row's absorbed axis closes to its use site" (marked [ "[5]" ]);
  pf "an unmarked row's closes minimal" (unmarked [ "[1]" ])

(* gh-ocannl-2370: the leaf-wait window guard of gh-ocannl-2318 ([below_pending_minimum]). A leaf
   axis [l] under a result axis [w] with a fixed index's minimum waits for stage 7 instead of
   guessing 1 at stage 5, so the minimum reaches it. When [w] is the plain extent of an unpadded
   window with an open kernel, that window equation holds [w] ([closing_dim_dependencies]): stage 7
   does not close it to its minimum first, so waiting would bring the leaf nothing. The guard lets
   it keep its broadcast guess at stage 5, as before gh-ocannl-2318. No program reaching this was
   found (a window's extent under a fixed index and over a leaf), so the store is staged: the unheld
   twin pins the wait, the held store the guard. With the guard removed the held store's leaf waits
   through stage 6b and still closes 1 at stage 7: the guard keeps the closing order, it does not
   change this store's value. That stage-7 value is printed in the trace, not claimed: a later rule
   that let the held extent's minimum reach the leaf is a re-promotion. *)
let () =
  Verdict.case "a leaf below a minimum, through a held window extent" @@ fun () ->
  let store ~held_window =
    let l = Row.get_var () and w = Row.get_var () in
    let window =
      Row.Affine
        {
          stride = 1;
          over = Var (Row.get_var ());
          conv = Some { dilation = 1; kernel = Var (Row.get_var ()); use_padding = false };
          stride_offset = 0;
        }
    in
    let constraints =
      [
        Row.Terminal_dim (false, Var l, origin);
        Row.Dim_ineq { res = Var w; opnd = Var l; from_ = Sexp.Atom "leaf"; origin };
        Row.Dim_constr { d = Var w; constr = At_least_dim { d_min = 8; sites = [] }; origin };
      ]
      @ if held_window then [ Row.Dim_eq { d1 = Var w; d2 = window; origin } ] else []
    in
    let shown env = Option.value_map (Row.get_dim_val env l) ~default:"?" ~f:Int.to_string in
    let _, trace =
      List.fold all_stages
        ~init:((constraints, Row.empty_env), [])
        ~f:(fun ((cs, env), trace) stage ->
          let cs, env = Row.solve_inequalities ~stage cs env in
          ((cs, env), (stage, shown env) :: trace))
    in
    let trace = List.rev trace in
    Stdio.printf "leaf l <= w, w >= 8%s: l after %s\n"
      (if held_window then ", w a held window extent" else "")
      (String.concat ~sep:", "
         (List.map trace ~f:(fun (stage, l) -> Sexp.to_string (Row.sexp_of_stage stage) ^ " " ^ l)));
    List.Assoc.find_exn trace ~equal:Row.equal_stage
  in
  let unheld = store ~held_window:false in
  let held = store ~held_window:true in
  pf "with no window, the leaf waits through stage 6b and takes the minimum at stage 7"
    (String.equal (unheld Stage6b) "?" && String.equal (unheld Stage7) "8");
  pf "through a held window extent, the leaf keeps its broadcast guess at stage 5"
    (String.equal (held Stage5) "1")

(* gh-ocannl-2370, gh-ocannl-2420: [packed_counter_minimum_sizes] blocks the fixed-index-minimum
   rule on a shared packed counter while another total mentioning that counter is still pending in
   the pass ([held_totals]). When the counter is renamed earlier in the same [Stage6a] pass,
   [held_totals] must substitute with the call's environment, not the pass-start environment, or the
   renamed counter misses membership and both draws close to their minima anyway.

   To trigger an in-pass counter rename inside [Stage6a]'s [draws] pass (not earlier), an auxiliary
   packed draw [d_ren] carries an axis [c2] marked resolve-at-use with GLB [[c3; 0]] (arrived via
   [Concat [c3; z_ren]] with discardable [z_ren = 0]), plus [c1 <= c2] and [c3 <= c1]. At [Stage6a],
   [d_ren]'s [Shape_row] emits [c2 = [c3; 0]], whose re-emitted [c1 <= [c3; 0]] binds [c1 := [c3;
   0]] ahead of [u] and [v] in the same pass (gh-ocannl-2948 keeps open zero-padded [Concat]
   intact). Both no-pending-total controls confirm the renamed counter [c3] stays eligible when no
   third total is pending. *)
let () =
  Verdict.case "shared counter minimum guard with a pending total and in-pass counter rename"
  @@ fun () ->
  let run_store ~pending_total ~rename_counter =
    let u = fresh () and v = fresh () in
    Row.add_resolve_at_use (var_of u);
    Row.add_resolve_at_use (var_of v);
    let a = Row.get_var () and b = Row.get_var () in
    let c1 = Row.get_var () and c2 = Row.get_var () and c3 = Row.get_var () in
    let w_batch = fresh ~kind:`Batch () and w_out = fresh () in
    let pending_constraints =
      if pending_total then
        [
          Row.Shape_row (w_batch, origin);
          Row.Shape_row (w_out, origin);
          draw_with c1 (Two_rows (w_batch, w_out));
          ineq (closed [ 1 ]) w_batch;
        ]
      else []
    in
    let d_ren = fresh () and x_ren = Row.get_var () and z_ren = Row.get_var () in
    let r_ren = { d_ren with Row.dims = [ Row.Var c2 ] } in
    let discardable_vars = Set.add Row.dim_var_set_empty z_ren in
    let rename_constraints, rename_step2 =
      if rename_counter then (
        Row.add_resolve_at_use_dim c2;
        ( [
            draw_with (Row.get_var ()) (One_row d_ren);
            ineq { (closed []) with dims = [ Var x_ren ] } d_ren;
            Row.Dim_ineq { res = Var c1; opnd = Var c2; from_ = Sexp.Atom "c1<=c2"; origin };
            Row.Dim_ineq { res = Var c3; opnd = Var c1; from_ = Sexp.Atom "c3<=c1"; origin };
            Row.Dim_ineq
              {
                res = Concat [ Var c3; Var z_ren ];
                opnd = Var c2;
                from_ = Sexp.Atom "rename";
                origin;
              };
            Row.Shape_row (r_ren, origin);
          ],
          [ Row.Dim_eq { d1 = Var z_ren; d2 = dim 0; origin } ] ))
      else ([], [])
    in
    let constraints =
      rename_constraints
      @ [
          Row.Shape_row (u, origin);
          Row.Shape_row (v, origin);
          draw_with c1 (One_row u);
          draw_with c1 (One_row v);
          ineq { (closed []) with dims = [ Var a ] } u;
          ineq { (closed []) with dims = [ Var b ] } v;
          Row.Dim_constr { d = Var a; constr = At_least_dim { d_min = 9; sites = [] }; origin };
          Row.Dim_constr { d = Var b; constr = At_least_dim { d_min = 12; sites = [] }; origin };
        ]
      @ pending_constraints
    in
    let cs, env =
      Row.solve_inequalities ~stage:Stage1 ~discardable_vars constraints Row.empty_env
    in
    let cs, env =
      if List.is_empty rename_step2 then (cs, env)
      else Row.solve_inequalities ~stage:Stage1 ~discardable_vars (rename_step2 @ cs) env
    in
    let c1_label env =
      let c1_sub = List.hd_exn (Row.subst_row env { (closed []) with dims = [ Var c1 ] }).dims in
      if Row.equal_dim c1_sub (Var c1) then "c1"
      else if Row.equal_dim c1_sub (Var c3) then "c3"
      else
        match c1_sub with
        | Row.Concat [ Var v; Dim { d = 0; _ } ] when Row.equal_dim_var v c3 -> "c3^0"
        | _ -> Row.dim_to_string Axis_size c1_sub
    in
    let _, trace =
      List.fold
        [ Row.Stage2; Stage3; Stage4; Stage5; Stage6a ]
        ~init:((cs, env), [])
        ~f:(fun ((cs, env), trace) stage ->
          let cs, env = Row.solve_inequalities ~stage ~discardable_vars cs env in
          ((cs, env), (stage, (axes env u, axes env v, c1_label env)) :: trace))
    in
    let trace = List.rev trace in
    let at stage = List.Assoc.find_exn trace ~equal:Row.equal_stage stage in
    let u5, v5, c5 = at Stage5 and u6, v6, c6 = at Stage6a in
    Stdio.printf
      "pending_total=%b, rename=%b: Stage5(u=%s, v=%s, c1=%s), Stage6a(u=%s, v=%s, c1=%s)\n"
      pending_total rename_counter u5 v5 c5 u6 v6 c6;
    ((u5, v5, c5), (u6, v6, c6))
  in
  let _, (u_free, v_free, _) = run_store ~pending_total:false ~rename_counter:false in
  let (_, _, c5_free_ren), (u_free_ren, v_free_ren, c6_free_ren) =
    run_store ~pending_total:false ~rename_counter:true
  in
  let _, (u_held, v_held, _) = run_store ~pending_total:true ~rename_counter:false in
  let (_, _, c5_held_ren), (u_held_ren, v_held_ren, c6_held_ren) =
    run_store ~pending_total:true ~rename_counter:true
  in
  pf "without a pending total, agreeing minima close both draws at Stage6a"
    (String.equal u_free "[?]" && String.equal v_free "[?]");
  pf "without a pending total, an in-pass counter rename still closes both draws at Stage6a"
    (String.equal c5_free_ren "c1" && String.equal c6_free_ren "c3^0"
   && String.equal u_free_ren "[?]" && String.equal v_free_ren "[?]");
  pf "with a pending total on an unrenamed counter, both draws stay deferred at Stage6a"
    (String.equal u_held "[,..]" && String.equal v_held "[,..]");
  pf "with a pending total on a counter renamed within Stage6a, both draws stay deferred"
    (String.equal c5_held_ren "c1" && String.equal c6_held_ren "c3^0"
   && String.equal u_held_ren "[,..]" && String.equal v_held_ren "[,..]")

(* gh-ocannl-2463: the minima agree at three blocks, but the third total has yet to determine its
   demand. Two open non-output rows keep it in the worklist. A row equality can also transfer the
   total from a stored row bound to the worklist within the closing pass. A separate draw with a
   concrete GLB populates the cache without changing any dimension bindings. The following equality
   re-emits an exact total with the counter as a divisor, also without changing bindings. *)
let () =
  Verdict.case "shared counter minimum guard across partitions and row equality" @@ fun () ->
  let check stage ~round_up ~reemit =
    let u = fresh () and v = fresh () and w = fresh () in
    let counter = Row.get_var () in
    let packed, shapes =
      List.unzip
        (List.map
           [ (u, 9); (v, 12) ]
           ~f:(fun (r, d_min) ->
             Row.add_resolve_at_use (var_of r);
             let d = Row.Var (Row.get_var ()) in
             ( [
                 draw_with counter (One_row r);
                 ineq { (closed []) with dims = [ d ] } r;
                 Row.Dim_constr { d; constr = At_least_dim { d_min; sites = [] }; origin };
               ],
               Row.Shape_row (r, origin) )))
    in
    let value = { (closed []) with dims = [ Var (Row.get_var ()) ] } in
    let total_rows : Row.row_group =
      if reemit then One_row w else Two_rows (fresh ~kind:`Batch (), fresh ~kind:`Input ())
    in
    let exact_total =
      Row.Total_elems { numerator = Num_elems 36; divided_by = [ counter ]; keep_axis = false }
    in
    let total =
      if reemit then Row.Rows_constr { r = total_rows; constr = exact_total; origin }
      else draw_with ~round_up counter total_rows
    in
    let before_shapes, warm_constraints =
      if not reemit then ([], [])
      else
        let p = fresh () and q = fresh () and other_counter = Row.get_var () in
        Row.add_resolve_at_use (var_of p);
        ( [ Row.Shape_row (p, origin); eq w value ],
          [
            draw_with other_counter (One_row p);
            draw_with other_counter (One_row q);
            ineq (closed [ 3 ]) p;
          ] )
    in
    let cs, env =
      Row.solve_inequalities ~stage:Stage1
        (total :: (List.concat packed @ warm_constraints))
        Row.empty_env
    in
    let starts_stored =
      if not reemit then true
      else
        match Row.find_row_entry env (var_of w) with
        | Some (Bounds_row { constr; _ }) -> Row.equal_row_constraint constr exact_total
        | _ -> false
    in
    let input = before_shapes @ shapes @ cs in
    let cs, env = Row.solve_inequalities ~stage input env in
    let reads_counter = function
      | Row.Total_elems { numerator = Strided_var { var; _ }; _ } -> Row.equal_dim_var var counter
      | constr -> reemit && Row.equal_row_constraint constr exact_total
    in
    let pending =
      List.exists cs ~f:(function
        | Row.Rows_constr { r; constr; _ } ->
            reads_counter constr
            && Row.equal_row_group r (if reemit then One_row value else total_rows)
        | _ -> false)
    in
    let u_axes = axes env u and v_axes = axes env v in
    Stdio.printf "%s, round_up=%b, reemit=%b: u=%s, v=%s, %s\n"
      (Sexp.to_string (Row.sexp_of_stage stage))
      round_up reemit u_axes v_axes
      (if pending then "pending total" else "no pending total");
    starts_stored && pending && String.equal u_axes "[,..]" && String.equal v_axes "[,..]"
  in
  pf "Stage6a draws defer while the exact total is in the other partition"
    (check Stage6a ~round_up:false ~reemit:false);
  pf "Stage6b draws defer while the round-up total is in the other partition"
    (check Stage6b ~round_up:true ~reemit:false);
  pf "Stage6b draws defer when a row equality adds a pending total to the cached guard"
    (check Stage6b ~round_up:false ~reemit:true)

(* gh-ocannl-2984. Closing retains the common outer flanks. Opposite flanks leave the scalar. Two
   trailing flanks must join the conflicting literals. *)
let () =
  let check (reverse, leading) =
    let l = fresh () in
    let short = if leading then { (closed []) with beg_dims = [ dim 2 ] } else closed [ 2 ] in
    let long = closed [ 2; 9 ] in
    let first, second = if reverse then (long, short) else (short, long) in
    let env = solve ~leaves:[ l ] ~rows:[ l ] [ [ ineq first l ]; [ ineq second l ] ] in
    let actual = Row.subst_row env l in
    let want =
      if leading then closed [] else { (closed []) with dims = [ Row.get_bcast_dim ~d:1 () ] }
    in
    Row.equal_modulo_proj actual { want with prov = actual.prov }
  in
  p_all "leaf closing joins held literals at the chosen split in either order"
    [ (true, true); (false, true); (true, false); (false, false) ]
    ~f:check

(* Flat joins of opposite result splits must retain an unresolved composite comparison even when the
   other cap supplies a literal. *)
let () =
  let check (reverse, x_value) =
    let u = fresh () and x = Row.Var (Row.get_var ()) in
    let literal = { (closed []) with beg_dims = [ dim 5 ] } in
    let sum = { (closed []) with dims = [ Row.Concat [ x; dim 2 ] ] } in
    let first, second = if reverse then (sum, literal) else (literal, sum) in
    let pin = Row.Dim_eq { d1 = x; d2 = dim x_value; origin } in
    match
      Row.solve_inequalities ~stage:Stage1
        [ ineq first u; ineq second u; pin; eq u (closed [ 5 ]) ]
        Row.empty_env
    with
    | [], env -> x_value = 3 && String.equal (axes env u) "[5]"
    | _ -> false
    | exception Row.Shape_error _ -> x_value = 4
  in
  p_all "a late concatenation must agree with the opposite literal"
    [ (true, 3); (false, 3); (true, 4); (false, 4) ]
    ~f:check

let broadcast_axis env leaf =
  let actual = Row.subst_row env leaf in
  let expected = { (closed []) with dims = [ Row.get_bcast_dim ~d:1 () ]; prov = actual.prov } in
  Row.equal_modulo_proj actual expected

let () =
  let check f = try f () with Row.Shape_error _ -> false in
  let same_pass () =
    let l = fresh () in
    let pending, env =
      Row.solve_inequalities ~stage:Stage1 [ ineq (closed [ 2; 9 ]) l ] Row.empty_env
    in
    let jobs = pending @ [ ineq (closed [ 2 ]) l; Row.Terminal_row (false, l, origin) ] in
    let left, env = Row.solve_inequalities ~stage:Stage3 jobs env in
    p_empty "same-pass closing discharges both input jobs" ~over:jobs left;
    broadcast_axis env l
  in
  let packed () =
    let l = fresh () in
    Row.add_resolve_at_use (var_of l);
    let counter, total = draw (One_row l) in
    let env =
      solve ~leaves:[] ~rows:[ l ]
        [ [ ineq (closed [ 6; 9 ]) l ]; [ ineq (closed [ 6 ]) l ]; [ total ] ]
    in
    broadcast_axis env l && Option.equal Int.equal (Row.get_dim_val env counter) (Some 1)
  in
  let symbolic () =
    let l = fresh () in
    let sym, _ = Ir.Indexing.get_static_symbol ~static_range:3 Ir.Indexing.Empty in
    let short = { (closed []) with dims = [ Row.get_sym_dim sym ] } in
    let env = solve ~leaves:[ l ] ~rows:[ l ] [ [ ineq short l; ineq (closed [ 2; 3 ]) l ] ] in
    broadcast_axis env l
  in
  p "closing sees a cap displaced earlier in the same pass" (check same_pass);
  p "a packed draw sizes its counter from both caps" (check packed);
  p "a rigid symbol and a held literal close to broadcast" (check symbolic)

(* Forcing a packed coefficient may close through the store phase. *)
let forced_packed_coefficient indirect =
  let v = fresh () and mid = fresh () in
  let caps =
    if indirect then [ ineq (closed [ 2; 9 ]) mid; ineq mid v; ineq (closed [ 2 ]) v ]
    else [ ineq (closed [ 2 ]) v; ineq (closed [ 2; 9 ]) v ]
  in
  let flank = Row.get_var () and counter = Row.get_var () in
  let coeff = Utils.safe_lazy "packed coefficient" (fun () -> 4) in
  let pending, env =
    Row.solve_inequalities ~stage:Stage1
      (caps
      @ [
          Row.Rows_constr
            {
              r = One_row v;
              constr =
                Total_elems
                  { numerator = Range_elems { lo = 1; hi = 8 }; divided_by = []; keep_axis = false };
              origin;
            };
        ])
      Row.empty_env
  in
  let r = { v with dims = [ Var flank ] } in
  let total =
    Row.Rows_constr
      {
        r = One_row r;
        constr =
          Total_elems
            {
              numerator = Strided_var { coeff; var = counter; denom = 1; round_up = true };
              divided_by = [];
              keep_axis = false;
            };
        origin;
      }
  in
  let _, env = Row.solve_inequalities ~stage:Stage5 (total :: pending) env in
  broadcast_axis env v

let () =
  p_all "a forced packed coefficient uses both direct and inherited bounds" [ false; true ]
    ~f:forced_packed_coefficient

(* An equality moves the caps to the surviving representative. Its unpinned choice must not depend
   on whether the equality ran before or after the merge. *)
let () =
  let check (early, reverse) =
    let v = fresh () and u = fresh () in
    let right = closed [ 2; 3 ] in
    let left = { right with beg_dims = right.dims; dims = [] } in
    let alias = if reverse then eq u v else eq v u in
    let caps = [ ineq left v; ineq right v ] in
    let steps = if early then [ [ alias ]; caps ] else [ caps; [ alias ] ] in
    let env = solve ~leaves:[ u ] ~rows:[ u ] steps in
    String.equal (axes env u) "[]"
  in
  p_all "a bare alias carries the common closing flanks in either order"
    [ (false, false); (false, true); (true, false); (true, true) ]
    ~f:check

let () =
  let check reverse =
    let v = fresh () in
    let short = closed [ 1 ] and long = closed [ 2; 9 ] in
    let first, second = if reverse then (long, short) else (short, long) in
    let one =
      Row.Rows_constr
        {
          r = One_row v;
          constr = Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = false };
          origin;
        }
    in
    try
      let pending, env =
        Row.solve_inequalities ~stage:Stage1 [ ineq first v; ineq second v; one ] Row.empty_env
      in
      let _, env =
        Row.solve_inequalities ~stage:Stage4 (Row.Shape_row (v, origin) :: pending) env
      in
      broadcast_axis env v
    with Row.Shape_error _ -> false
  in
  p_all "singleton shape closing respects the longer comparison in either order" [ false; true ]
    ~f:check

(* A flat join keeps three axes for checking pins, but the common flanks of [2].<>.[3;m] and
   <>.[2;3;m] close the draw to <>.[3;m]. At m=3 that takes three blocks, as does the peer. Counting
   the leading 2 would predict five blocks, forcing both draws to broadcast a scalar. At unequal
   ranks the stored axis 2 conflicts with the held axis 9 and closes to broadcast top, leaving the
   same nine-cell demand. *)
let () =
  let check (held, reverse) =
    let u = fresh () and v = fresh () in
    let counter = Row.get_var () and m = Row.Var (Row.get_var ()) in
    let peer = { (closed []) with dims = [ dim 3; m ] } in
    let split = { peer with beg_dims = [ dim 2 ] } in
    let flat = { peer with dims = [ dim 2; dim 3; m ] } in
    let other = if held then { peer with dims = [ dim 7; dim 9; dim 3; m ] } else split in
    let first, second = if reverse then (flat, other) else (other, flat) in
    List.iter [ u; v ] ~f:(fun row -> Row.add_resolve_at_use (var_of row));
    let env =
      solve ~leaves:[] ~rows:[ u; v; peer ]
        [
          [
            draw_with counter (One_row u);
            draw_with counter (One_row v);
            ineq first u;
            ineq second u;
            ineq peer v;
            Row.Dim_constr { d = m; constr = At_least_dim { d_min = 3; sites = [] }; origin };
          ];
        ]
    in
    let blocks = Row.get_dim_val env counter in
    let filled r ~extra =
      let axes = [ dim 3; dim 3 ] in
      let dims = if extra then Row.get_bcast_dim ~d:1 () :: axes else axes in
      let actual = Row.subst_row env r in
      Row.equal_modulo_proj actual { (closed []) with dims; prov = actual.prov }
    in
    Stdlib.Printf.eprintf
      "(not part of the golden) held=%b reverse=%b u=%s v=%s peer=%s blocks=%s\n%!" held reverse
      (axes env u) (axes env v) (axes env peer)
      (Option.value_map blocks ~default:"?" ~f:Int.to_string);
    filled u ~extra:held && filled v ~extra:false && Option.equal Int.equal blocks (Some 3)
  in
  p_all "both packed draws fill the common flanks with three shared blocks"
    [ (false, false); (false, true); (true, false); (true, true) ]
    ~f:check

(* An inherited cap mentions its tail in the intermediate result's store. The indirect draws must
   also veto a tail closing if their shared counter cannot take the three blocks required by the two
   sites. *)
let () =
  let tails ~restricted =
    let counter = Row.get_var () in
    let fixture cells =
      let t = fresh () and leaf = fresh () and middle = fresh () and operand = fresh () in
      Row.add_resolve_at_use (var_of leaf);
      ( t,
        [
          Row.Shape_row (leaf, origin);
          ineq t operand;
          ineq { t with beg_dims = [ dim cells ] } middle;
          ineq middle leaf;
          draw_with counter (One_row leaf);
        ] )
    in
    let a, left = fixture 9 and b, right = fixture 12 in
    let pin =
      if restricted then
        [ Row.Dim_ineq { res = dim 1; opnd = Var counter; from_ = Sexp.Atom "one block"; origin } ]
      else []
    in
    let _, env =
      List.fold
        [ Row.Stage1; Stage2; Stage3; Stage4; Stage5; Stage6a ]
        ~init:(pin @ left @ right, Row.empty_env)
        ~f:(fun (cs, env) stage -> Row.solve_inequalities ~stage cs env)
    in
    List.map [ a; b ] ~f:(fun r -> Row.is_broadcastable (Row.subst_row env r).bcast)
  in
  p_all "both inherited remainders close with a free shared counter" (tails ~restricted:false)
    ~f:Fn.id;
  p_none "both inherited remainders wait with a one-block bound" (tails ~restricted:true) ~f:Fn.id
