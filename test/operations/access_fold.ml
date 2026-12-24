open Base
open Ll_builders
open Ir_walkers
open Verdict.Claims
module F = LL.Access_fold

let policy : F.policy =
  {
    discarded_operands = Skip;
    gated_operands = Visit;
    dead_loops = Visit;
    local_scopes = Visit;
    guards = Track;
    scan_implicit = Visit;
  }

let mk = node_factory ~first_id:16300 ~dims:[| 4 |] ()
let a = mk "a"
let b = mk "b"
let out = mk "out"
let st = mk "state"
let at tn = get tn [| fixed 0 |]
let put sc = set_at out (fixed 0) sc
let scope_id = LL.get_scope st

let scope ?(id = scope_id) body : LL.scalar_t =
  Local_scope
    { id; body; orig_indices = Idx.Index_vec.singleton (fixed 0); mint = Inlined_computation }

let reads policy code =
  let hooks =
    {
      (F.hooks ()) with
      after_scalar =
        (fun ctx acc sc ->
          match sc with LL.Get (tn, _) | LL.Get_dynamic { tn; _ } -> (tn, ctx) :: acc | _ -> acc);
    }
  in
  List.rev (F.fold ~policy ~hooks ~init:[] code)

let nodes xs = List.map xs ~f:fst
let same_nodes got want = List.equal Tn.equal (nodes got) want

let () =
  let projected = binop Ops.Arg1 (at a) (scope (LL.Set_local (scope_id, at b))) in
  p "projection discards its unrendered scope body"
    (same_nodes (reads policy (put projected)) [ a ]);
  p "structural policy includes discarded operands"
    (same_nodes
       (reads { policy with discarded_operands = Visit } (put (binop Ops.Arg2 (at a) (at b))))
       [ a; b ]);
  p "second projection selects only its second operand"
    (same_nodes (reads policy (put (binop Ops.Arg2 (at a) (at b)))) [ b ]);
  p_all "every binop follows the operator classifier" Ops.all_of_binop ~f:(fun op ->
      let want =
        match Ops.binop_conditionality op with
        | Only_first -> [ a ]
        | Only_second -> [ b ]
        | Both_operands | Gated_second -> [ a; b ]
      in
      same_nodes (reads policy (put (binop op (at a) (at b)))) want);
  let conditional =
    LL.Ternop
      (Ops.Where, (at a, single), (scope (LL.Set_local (scope_id, at b)), single), (at out, single))
  in
  let rs = reads policy (if_ (at a) (put conditional)) in
  p "guard read precedes conditional operands and hoisted scope reads"
    (same_nodes rs [ a; a; b; out ]);
  (* gh-ocannl-2145: a [Where] arm's scope bodies render under its condition. *)
  p "a scope in a Where arm stays gated and keeps the statement guard"
    (match List.nth rs 2 with
    | Some (_, ctx) -> ctx.gated && ctx.arm && ctx.scope_depth = 1 && List.length ctx.guards = 1
    | None -> false);
  let gated_scope = binop Ops.Relu_gate (at a) (scope (LL.Set_local (scope_id, at b))) in
  p "scope hoisting clears a gate's operand gating"
    (match List.nth (reads policy (put gated_scope)) 1 with
    | Some (_, ctx) -> (not ctx.gated) && ctx.scope_depth = 1
    | None -> false);
  p "direct Where arm remains gated"
    (match List.last rs with Some (_, ctx) -> ctx.gated && ctx.scope_depth = 0 | None -> false);
  p_all "guard policy can suppress statement context"
    (reads { policy with guards = Ignore } (if_ (at a) (put (at b))))
    ~f:(fun (_, ctx) -> List.is_empty ctx.guards);
  p "gated skip is explicit subtree pruning"
    (same_nodes (reads { policy with gated_operands = Skip } (put conditional)) [ a ]);
  p "scope policy skips bodies"
    (same_nodes (reads { policy with local_scopes = Skip } (put conditional)) [ a; out ]);
  let i = sym () in
  let dead = seq (loop ~upto:(-1) i (put (at a))) (put (at b)) in
  p "structural dead reads register without becoming live"
    (match reads policy dead with [ (_, x); (_, y) ] -> (not x.live) && y.live | _ -> false);
  p "dead-loop skip omits only the dead body"
    (same_nodes (reads { policy with dead_loops = Skip } dead) [ b ]);
  let dynamic =
    scatter ~tn:out
      ~idcs:[| fixed 0 |]
      ~dyn_axis:0
      ~dyn_value:(at a, single)
      (gather ~tn:b ~idcs:[| fixed 0 |] ~dyn_axis:0 ~dyn_value:(at out, single))
  in
  let hooks =
    {
      (F.hooks ()) with
      after_scalar =
        (fun _ acc sc ->
          match sc with LL.Get (tn, _) | LL.Get_dynamic { tn; _ } -> ("r", tn) :: acc | _ -> acc);
      after_statement =
        (fun _ acc stmt ->
          match stmt with LL.Set_dynamic { tn; _ } -> ("w", tn) :: acc | _ -> acc);
    }
  in
  p "dynamic index reads precede gather read and final scatter write"
    (List.equal
       (fun (x, a) (y, b) -> String.equal x y && Tn.equal a b)
       (List.rev (F.fold ~policy ~hooks ~init:[] dynamic))
       [ ("r", a); ("r", out); ("r", b); ("w", out) ]);
  virtualize st;
  let cr = carry ~init:(at a) st in
  let scan_code =
    scan ~upto:3 i ~carried:[ cr ] (seq (set_next cr (add (prev cr) (embed i))) (put (next cr)))
  in
  let hooks =
    {
      (F.hooks ()) with
      after_statement =
        (fun ctx acc stmt ->
          match stmt with LL.Set_local (id, _) -> (id.scope_id, ctx.implicit) :: acc | _ -> acc);
    }
  in
  let assignments p = List.rev (F.fold ~policy:p ~hooks ~init:[] scan_code) in
  p "scan init precedes body update and trailing implicit rotation"
    (Poly.equal (assignments policy)
       [
         (cr.prev.scope_id, F.Scan_init);
         (cr.next.scope_id, F.Explicit);
         (cr.prev.scope_id, F.Scan_rotate);
       ]);
  p "scan implicit policy retains only explicit body assignments"
    (Poly.equal
       (assignments { policy with scan_implicit = Skip })
       [ (cr.next.scope_id, F.Explicit) ]);
  p "scan init reads remain visible when implicit statements are skipped"
    (same_nodes (reads { policy with scan_implicit = Skip } scan_code) [ a ]);
  let locals = LL.scope_value_syms scan_code in
  p "live scope census propagates scan update symbols through rotation"
    (match Hashtbl.find locals cr.prev.scope_id with
    | Some syms -> List.mem syms i ~equal:Idx.equal_symbol
    | None -> false);
  let hidden = sym () in
  let scopes = put (scope (loop ~upto:2 hidden (LL.Set_local (scope_id, embed hidden)))) in
  p "loop bounds sees scalar-position loops"
    (Ir.Affine.Loop_ranges.mem (LL.loop_ranges scopes) hidden);
  p "statement-local census excludes assignments instantiated inside scopes"
    (not (Hashtbl.mem (LL.scope_value_syms scopes) scope_id.scope_id));
  let tile =
    tile_mma ~d:(out, [| fixed 0 |]) ~a:(a, [| fixed 0 |]) ~b:(b, [| fixed 0 |]) (put (at a))
  in
  p "tile footprint comes from fallback" (same_nodes (reads policy tile) [ a ]);
  let hooks =
    {
      (F.hooks ()) with
      statement =
        (fun _ acc stmt -> match stmt with LL.Tile_mma _ -> F.Prune acc | _ -> F.Continue acc);
      after_scalar = (fun _ n _ -> n + 1);
    }
  in
  p "pruning an opaque construct skips descendants" (F.fold ~policy ~hooks ~init:0 tile = 0)

(* gh-ocannl-1451: the enclosing-binder context, the [branches] hook, the one read collector
   ([Read_charges.evaluation_reads]) and the one statement-position walk ([LL.write_demand]). *)
let () =
  let c_ = mk "c" and d_ = mk "d" and e_ = mk "e" in
  let st2 = mk "state2" in
  virtualize st2;
  let i = sym () and j = sym () and k = sym () in
  let cr = carry ~init:(at b) st2 in
  let nest =
    loop ~upto:3 i
      (scan ~upto:2 j ~carried:[ cr ]
         (seq (set_next cr (prev cr)) (loop ~upto:1 k ~axis:LL.Unrolled (put (at a)))))
  in
  let hooks =
    {
      (F.hooks ()) with
      after_scalar =
        (fun ctx acc sc ->
          match sc with
          | LL.Get (tn, _) ->
              (tn, List.map ctx.loops ~f:(fun (b : F.binder) -> (b.index, b.axis))) :: acc
          | _ -> acc);
    }
  in
  let seen = List.rev (F.fold ~policy:{ policy with scan_implicit = Skip } ~hooks ~init:[] nest) in
  let loops_of tn = List.find_map seen ~f:(fun (tn', ls) -> Option.some_if (Tn.equal tn tn') ls) in
  let same_loops got want =
    match got with
    | None -> false
    | Some got ->
        List.equal
          (fun (s, ax) (s', ax') -> Idx.equal_symbol s s' && Option.equal LL.equal_axis_type ax ax')
          got want
  in
  p "a scan's init sits outside its binder" (same_loops (loops_of b) [ (i, Some LL.Serial) ]);
  p "a body read sees its enclosing binders innermost first, the scan's with no axis"
    (same_loops (loops_of a) [ (k, Some LL.Unrolled); (j, None); (i, Some LL.Serial) ]);
  let implicit_loops =
    F.fold ~policy
      ~hooks:
        {
          (F.hooks ()) with
          after_statement =
            (fun ctx acc stmt ->
              match (stmt, ctx.implicit) with
              | LL.Set_local _, (F.Scan_init | F.Scan_rotate) ->
                  (ctx.implicit, List.map ctx.loops ~f:(fun (b : F.binder) -> (b.index, b.axis)))
                  :: acc
              | _ -> acc);
        }
      ~init:[] nest
    |> List.rev
  in
  p "a scan's synthetic init sits outside its binder, its rotation inside"
    (match implicit_loops with
    | [ (F.Scan_init, init_loops); (F.Scan_rotate, rot_loops) ] ->
        same_loops (Some init_loops) [ (i, Some LL.Serial) ]
        && same_loops (Some rot_loops) [ (j, None); (i, Some LL.Serial) ]
    | _ -> false);
  (* A charge resolves to its tied widest alternatives (gh-ocannl-2098): [alts_eq] compares them as
     a set of node sets, [set_eq] asks for exactly one. *)
  let canonical sets = List.sort sets ~compare:Set.compare_direct in
  let alts_eq got wants =
    List.equal Set.equal (canonical got) (canonical (List.map wants ~f:(Set.of_list (module Tn))))
  in
  let set_eq got want = alts_eq got [ want ] in
  let not_ sc = LL.Unop (Ops.Not, (sc, single)) in
  let ev sc = Read_charges.evaluation_reads ~blends:false ~self:out sc in
  p "a Where charges its condition and its wider arm, not the union"
    (set_eq (ev (where_ (at a) (add (at b) (at c_)) (at d_))) [ a; b; c_ ]);
  (* gh-ocannl-2098: a tie keeps both arms' alternatives, so inverting the predicate and swapping
     the arms charges the same; keeping the first arm made the two spellings differ. *)
  p "a Where whose arms tie keeps both alternatives"
    (alts_eq (ev (where_ (at a) (at b) (at c_))) [ [ a; b ]; [ a; c_ ] ]);
  p "a predicate-inverted, arm-swapped tie keeps the same alternatives"
    (alts_eq (ev (where_ (not_ (at a)) (at c_) (at b))) [ [ a; b ]; [ a; c_ ] ]);
  p "a Where whose arms read the same nodes keeps one alternative"
    (set_eq (ev (where_ (at a) (add (at b) (at c_)) (add (at c_) (at b)))) [ a; b; c_ ]);
  p "a nested tie under the wider arm keeps both nested alternatives"
    (alts_eq
       (ev (where_ (at a) (where_ (at b) (at c_) (at d_)) (at e_)))
       [ [ a; b; c_ ]; [ a; b; d_ ] ]);
  (* gh-ocannl-2098: every tied alternative continues to the next select, so the first select's
     spelling cannot decide the second's charge. From [{a,d}], the first select ties at [{a,d,b}]
     and [{a,d,c}]; the second's [b+e] arm adds two nodes to [{a,d,c}] but one to [{a,d,b}]. *)
  let successive first = add first (where_ (at d_) (add (at b) (at e_)) (c 0.)) in
  p "successive selects charge the widest path whichever way a tie is spelled"
    (set_eq (ev (successive (where_ (at a) (at b) (at c_)))) [ a; b; c_; d_; e_ ]
    && set_eq (ev (successive (where_ (not_ (at a)) (at c_) (at b)))) [ a; b; c_; d_; e_ ]);
  (* gh-ocannl-1775: on a backend that blends value selects, a select [LL.speculable_select] admits
     evaluates both arms, so it is charged their union; one it does not admit still short-circuits
     there and keeps the wider arm. *)
  let evb sc = Read_charges.evaluation_reads ~blends:true ~self:out sc in
  p "a blended speculable Where charges the union of its arms"
    (set_eq (evb (where_ (at a) (add (at b) (at c_)) (at d_))) [ a; b; c_; d_ ]);
  p "a blended Where whose arms read the same node charges it once"
    (set_eq (evb (where_ (at a) (add (at b) (at c_)) (add (at c_) (at b)))) [ a; b; c_ ]);
  p "a blended Where over an index condition (an inliner guard) keeps the wider arm"
    (set_eq (evb (where_ (lt (embed i) (ic 2)) (add (at b) (at c_)) (at d_))) [ b; c_ ]);
  (* The refused selects short-circuit: their arms tie at 2 (the gather charges its table and its
     index), so each arm is its own alternative, never their union. *)
  p "a blended Where with a gather arm short-circuits: one arm per alternative"
    (alts_eq
       (evb
          (where_ (at a)
             (add (at b) (at c_))
             (gather ~tn:d_ ~idcs:[| fixed 0 |] ~dyn_axis:0 ~dyn_value:(at e_, single))))
       [ [ a; b; c_ ]; [ a; d_; e_ ] ]);
  p "a blended Where with an integer-division arm short-circuits: one arm per alternative"
    (alts_eq
       (evb
          (LL.Ternop
             ( Ops.Where,
               (at a, single),
               (add (at b) (at c_), Ops.int32),
               (LL.Binop (Ops.Div, (at d_, Ops.int32), (at e_, Ops.int32)), Ops.int32) )))
       [ [ a; b; c_ ]; [ a; d_; e_ ] ]);
  p "nested blended selects charge every arm"
    (set_eq (evb (where_ (at a) (where_ (at b) (at c_) (at d_)) (at e_))) [ a; b; c_; d_; e_ ]);
  p "a scope body inside an arm charges the statement, not the arm"
    (set_eq
       (ev (where_ (at a) (scope (LL.Set_local (scope_id, add (at d_) (at e_)))) (at b)))
       [ a; b; d_; e_ ]);
  p "nested alternatives take the wider arm at each level"
    (set_eq
       (ev (where_ (at a) (where_ (at b) (add (at c_) (at d_)) (at e_)) (at e_)))
       [ a; b; c_; d_ ]);
  (* gh-ocannl-1874: an arm is charged by what it adds to the evaluation, not by its own size: the
     then-arm re-reads the condition's node, so the else-arm is the wider one. *)
  p "a Where whose arm re-reads the condition charges the arm that adds more"
    (set_eq (ev (where_ (at a) (at a) (at b))) [ a; b ]);
  (* gh-ocannl-1874: the arm is chosen after each load is expanded, as the transitive guard expands
     a virtual dependency into its own fan-in. Here [c_] stands for a virtual node over [b] and [d_]
     for one over [d_] and [e_]: the then-arm loads more nodes directly (2 to 1) but fewer once
     expanded (1 to 2), so a short-circuiting select is charged the else-arm. *)
  let expand acc q =
    if Tn.equal q c_ then Set.add acc b
    else if Tn.equal q d_ then Set.add (Set.add acc d_) e_
    else Set.add acc q
  in
  let charge = LL.read_charge ~self:out (where_ (at a) (add (at b) (at c_)) (at d_)) in
  p "a short-circuiting Where charges the arm wider after expansion, not before"
    (set_eq (LL.resolve_charge ~blends:false ~expand charge) [ a; d_; e_ ]);
  p "a blended Where charges the union of its arms' expansions"
    (set_eq (LL.resolve_charge ~blends:true ~expand charge) [ a; b; d_; e_ ]);
  (* gh-ocannl-2098: arms unequal on their direct loads (1 to 2) that tie once expanded keep
     both. *)
  let tie_after = LL.read_charge ~self:out (where_ (at a) (at d_) (add (at b) (at e_))) in
  p "arms that tie only after expansion keep both alternatives"
    (alts_eq (LL.resolve_charge ~blends:false ~expand tie_after) [ [ a; d_; e_ ]; [ a; b; e_ ] ]);
  (* gh-ocannl-2128: the alternatives a consumer joins its own loads with are every MAXIMAL path,
     the narrower arm included -- read beside [b] and [c_], [{a,d_}] becomes the wider one. *)
  let alts sc =
    LL.resolve_alternatives ~blends:false
      ~expand:(fun acc q -> [ Set.add acc q ])
      (LL.read_charge ~self:out sc)
  in
  p "a short-circuiting Where keeps its narrower arm as an alternative"
    (alts_eq (alts (where_ (at a) (add (at b) (at c_)) (at d_))) [ [ a; b; c_ ]; [ a; d_ ] ]);
  p "an arm contained in the other is dropped: it can never be the wider one"
    (alts_eq (alts (where_ (at a) (add (at b) (at c_)) (at b))) [ [ a; b; c_ ] ]);
  p
    "a consumer overlapping the wider arm is charged the narrower one: the widest join, not the \
     wider arm"
    (let p_ = mk "p" and w = mk "w" in
     let dep = alts (where_ (at a) (add (at b) (at c_)) (at d_)) in
     let expand acc q =
       if Tn.equal q p_ then List.map dep ~f:(Set.union acc) else [ Set.add acc q ]
     in
     let charge = LL.read_charge ~self:out (add (at p_) (add (at b) (add (at c_) (at w)))) in
     alts_eq (LL.resolve_alternatives ~blends:false ~expand charge) [ [ a; b; c_; d_; w ] ]);
  (* The growth bound: k successive selects with disjoint arms have 2^k paths, all of one width,
     none containing another. Past [max_fanin_alternatives] the beam merges its tail into a union,
     so it keeps at most that many, every exact path inside a kept one, and the result is a function
     of the sets: the same with every select's predicate inverted and arms swapped. *)
  let cap = LL.max_fanin_alternatives in
  let n_sel = Int.ceil_log2 cap + 1 in
  let selects =
    List.init n_sel ~f:(fun s ->
        let n = Printf.sprintf "%d" s in
        (mk ("cond" ^ n), mk ("then" ^ n), mk ("else" ^ n)))
  in
  let spelled ~inverted =
    List.map selects ~f:(fun (c, t, e) ->
        if inverted then where_ (not_ (at c)) (at e) (at t) else where_ (at c) (at t) (at e))
    |> List.reduce_exn ~f:add
  in
  let exact_paths =
    List.fold selects
      ~init:[ Set.empty (module Tn) ]
      ~f:(fun paths (c, t, e) ->
        List.concat_map paths ~f:(fun path ->
            [ Set.add (Set.add path c) t; Set.add (Set.add path c) e ]))
  in
  let plain = alts (spelled ~inverted:false) and inverted = alts (spelled ~inverted:true) in
  p "the selects' exact paths outnumber the cap, so the bound is exercised"
    (List.length exact_paths > cap);
  p "past the cap the alternatives number at most max_fanin_alternatives" (List.length plain <= cap);
  p_all "every exact path lies inside a kept alternative: the cap only over-charges" exact_paths
    ~f:(fun path -> List.exists plain ~f:(fun kept -> Set.is_subset path ~of_:kept));
  p_all "no kept alternative contains another" plain ~f:(fun s ->
      List.count plain ~f:(fun s' -> Set.is_subset s ~of_:s') = 1);
  p "the capped alternatives do not depend on how the selects are spelled"
    (List.equal Set.equal plain inverted);
  p "the setter's own reads and merge-buffer reads are no contributors"
    (set_eq (ev (add (at out) (LL.Get_merge_buffer (a, Idx.Index_vec.singleton (fixed 0))))) []);
  p "a gather charges its index and its table"
    (set_eq (ev (gather ~tn:b ~idcs:[| fixed 0 |] ~dyn_axis:0 ~dyn_value:(at a, single))) [ a; b ]);
  p "a projection charges only its rendered operand"
    (set_eq (ev (binop Ops.Arg2 (at a) (at b))) [ b ]);
  p "a stored computation's dead loop replays nothing"
    (set_eq
       (Read_charges.evaluation_reads_of_proc ~blends:false ~self:out
          (seq (loop ~upto:(-1) i (put (at a))) (put (at b))))
       [ b ]);
  p "a stored computation's Tile_mma is opaque"
    (set_eq
       (Read_charges.evaluation_reads_of_proc ~blends:false ~self:out
          (tile_mma
             ~d:(d_, [| fixed 0 |])
             ~a:(a, [| fixed 0 |])
             ~b:(b, [| fixed 0 |])
             (put (at c_))))
       []);
  (* gh-ocannl-2196: the distinct sites one level reads a contributor at. *)
  let sites_of (c : LL.read_charge) q =
    Option.value_map (Map.find c.sites q) ~default:0 ~f:Set.length
  in
  let sites sc q = sites_of (LL.read_charge ~self:out sc) q in
  let at1 tn = get tn [| fixed 1 |] in
  p "the same index read twice is one site" (sites (add (at a) (at a)) a = 1);
  p "a stored computation's two sites are counted by the same collector"
    (sites_of (LL.read_charge_of_proc ~self:out (put (add (at a) (at1 a)))) a = 2);
  p "two distinct indices are two sites" (sites (add (at a) (at1 a)) a = 2);
  p "a read outside a Local_scope and one inside it are two sites of the statement"
    (sites (add (at a) (scope (LL.Set_local (scope_id, at1 a)))) a = 2);
  p "gathers splicing different values are two sites, equal ones one"
    (let g v = gather ~tn:b ~idcs:[| fixed 0 |] ~dyn_axis:0 ~dyn_value:(v, single) in
     sites (add (g (at a)) (g (at1 a))) b = 2 && sites (add (g (at a)) (g (at a))) b = 1);
  p "the setter's own reads and merge-buffer reads record no site"
    (Map.is_empty
       (LL.read_charge ~self:out
          (add
             (add (at out) (at1 out))
             (LL.Get_merge_buffer (a, Idx.Index_vec.singleton (fixed 1)))))
         .sites);
  p "reads in different arms of a select are never a pair: one site in each arm"
    (let c = LL.read_charge ~self:out (where_ (at b) (at a) (at1 a)) in
     sites_of c a = 0
     && List.equal Int.equal
          (List.concat_map c.selects ~f:(fun s -> List.map s.arms ~f:(fun arm -> sites_of arm a)))
          [ 1; 1 ]);
  (let c = LL.read_charge ~self:out (where_ (at b) (add (at a) (at1 a)) (at c_)) in
   p "two sites in one arm are two sites of that arm"
     (match c.selects with [ { arms = [ t; _ ]; _ } ] -> sites_of t a = 2 | _ -> false));
  (* An iterated site: its index mentions a loop the evaluation runs, so it reads a cell per
     trip. *)
  let iterated_of (c : LL.read_charge) q =
    Option.exists (Map.find c.sites q)
      ~f:(Set.exists ~f:(function LL.Read_site.Iterated _ -> true | _ -> false))
  in
  let r = sym () in
  p "a site under a loop inside a Local_scope body is iterated"
    (iterated_of
       (LL.read_charge ~self:out
          (scope (loop ~upto:3 r (LL.Set_local (scope_id, get a [| iter r |])))))
       a);
  p "a site under an enclosing reduction loop the caller names is iterated, a fixed one not"
    (let c =
       LL.read_charge
         ~iterated:(Set.singleton (module Ir.Indexing.Symbol) r)
         ~self:out
         (add (get a [| iter r |]) (at b))
     in
     iterated_of c a && not (iterated_of c b));
  p "a stored computation's reduction loop is iterated, its written loop not"
    (iterated_of (LL.read_charge_of_proc ~self:out (loop ~upto:3 r (put (get a [| iter r |])))) a
    && not
         (iterated_of
            (LL.read_charge_of_proc ~self:out
               (loop ~upto:3 r (set_at out (iter r) (get a [| iter r |]))))
            a));
  (* A dependency with alternatives [{b}] and [{c_}] (a concat, or a select's arms): one site keeps
     both, two sites run two of them. *)
  (let dep_alts = [ Set.singleton (module Tn) b; Set.singleton (module Tn) c_ ] in
   let expand acc q =
     if Tn.equal q a then List.map dep_alts ~f:(Set.union acc) else [ Set.add acc q ]
   in
   let res sc = LL.resolve_alternatives ~blends:false ~expand (LL.read_charge ~self:out sc) in
   p "a one-site read keeps each alternative of the dependency"
     (alts_eq (res (add (at a) (at d_))) [ [ b; d_ ]; [ c_; d_ ] ]);
   p "a two-site read is charged two of the dependency's alternatives"
     (alts_eq (res (add (add (at a) (at1 a)) (at d_))) [ [ b; c_; d_ ] ]);
   p "the same index read twice is charged one alternative"
     (alts_eq (res (add (add (at a) (at a)) (at d_))) [ [ b; d_ ]; [ c_; d_ ] ]);
   p "an iterated site is charged every alternative"
     (alts_eq
        (res (scope (loop ~upto:3 r (LL.Set_local (scope_id, add (get a [| iter r |]) (at d_))))))
        [ [ b; c_; d_ ] ]);
   (* gh-ocannl-2228: a site an enclosing level already read is the same cell, whose alternative
      every path entering the arm carries: the arm runs nothing new there. *)
   p "an arm re-reading the statement's site runs no second alternative"
     (alts_eq (res (add (at a) (where_ (at d_) (at a) (at e_)))) [ [ b; d_; e_ ]; [ c_; d_; e_ ] ]);
   p "an arm reading another site of the dependency runs a second alternative"
     (alts_eq
        (res (add (at a) (where_ (at d_) (at1 a) (at e_))))
        [ [ b; c_; d_ ]; [ b; d_; e_ ]; [ c_; d_; e_ ] ]);
   p "a nested arm re-reading its enclosing arm's site runs no second alternative"
     (alts_eq
        (res (where_ (at d_) (add (at a) (where_ (at e_) (at a) (at e_))) (at e_)))
        [ [ b; d_; e_ ]; [ c_; d_; e_ ] ]);
   p "a sibling arm's read does not discount the other arm's"
     (alts_eq (res (where_ (at d_) (at a) (add (at a) (at e_)))) [ [ b; d_; e_ ]; [ c_; d_; e_ ] ]);
   p "a site re-read under an iterated enclosing site adds nothing past the union"
     (alts_eq
        (res
           (add
              (scope (loop ~upto:3 r (LL.Set_local (scope_id, get a [| iter r |]))))
              (where_ (at d_) (at a) (at e_))))
        [ [ b; c_; d_; e_ ] ]));
  let tile =
    tile_mma
      ~d:(d_, [| fixed 0 |])
      ~a:(a, [| fixed 0 |])
      ~b:(b, [| fixed 0 |])
      (set_at e_ (fixed 0) (at a))
  in
  let scoped = put (scope (seq (set_at e_ (fixed 0) (at a)) (LL.Set_local (scope_id, at b)))) in
  let demand = LL.write_demand (seq nest (seq tile (seq scoped (zero c_)))) in
  p
    "the write demand enters a scan body, counts a Tile_mma once as its accumulator, and skips \
     expressions"
    (List.equal Tn.equal demand.written [ out; d_; out; c_ ]);
  p "the write demand reports every binder in program order, a scan's with no axis"
    (same_loops
       (Some (List.map demand.binders ~f:(fun (b : F.binder) -> (b.index, b.axis))))
       [ (i, Some LL.Serial); (j, None); (k, Some LL.Unrolled) ])

(* gh-ocannl-2213: [Emitted] visits each top-level scope of a rendering unit once, at its definition
   position and in its emission's order, with its node's events around its body, then the unit's
   operands with those scopes as leaves. The emission here is hand-written -- the order and the
   placements are its to give; [where_arm_scopes] checks the renderer's against the kernel text. *)
let () =
  let s1 = mk "emit_s1" and s2 = mk "emit_s2" and c_ = mk "emit_c" in
  let id1 = LL.get_scope s1 and id2 = LL.get_scope s2 in
  let def1 = scope ~id:id1 (LL.Set_local (id1, at a))
  and def2 = scope ~id:id2 (LL.Set_local (id2, at b)) in
  let code = put (add (at c_) (add def1 (add def2 def1))) in
  let order = [ (id2.scope_id, F.Unconditional); (id1.scope_id, F.Conditional 0) ] in
  let emission : F.emission = { order = (fun _ _ -> order) } in
  let events (local_scopes : F.scopes) code =
    let hooks =
      {
        (F.hooks ()) with
        scalar =
          (fun ctx acc sc ->
            match sc with
            | LL.Local_scope { id; _ } ->
                Continue (`Enter (id.scope_id, ctx.F.placement, ctx.gated) :: acc)
            | _ -> Continue acc);
        after_scalar =
          (fun _ acc sc ->
            match sc with
            | LL.Local_scope { id; _ } -> `Exit id.scope_id :: acc
            | LL.Get (tn, _) -> `Read tn.Tn.id :: acc
            | _ -> acc);
      }
    in
    List.rev (F.fold ~policy:{ policy with local_scopes } ~hooks ~init:[] code)
  in
  let emitted = events (Emitted emission) code in
  p "Emitted visits each definition once, in the emission's order, then the operands"
    (Poly.equal emitted
       [
         `Enter (id2.scope_id, Some F.Unconditional, false);
         `Read b.Tn.id;
         `Exit id2.scope_id;
         `Enter (id1.scope_id, Some (F.Conditional 0), true);
         `Read a.Tn.id;
         `Exit id1.scope_id;
         `Read c_.Tn.id;
       ]);
  p "the operand-order walk visits every occurrence where it stands"
    (Poly.equal (events Visit code)
       [
         `Read c_.Tn.id;
         `Enter (id1.scope_id, None, false);
         `Read a.Tn.id;
         `Exit id1.scope_id;
         `Enter (id2.scope_id, None, false);
         `Read b.Tn.id;
         `Exit id2.scope_id;
         `Enter (id1.scope_id, None, false);
         `Read a.Tn.id;
         `Exit id1.scope_id;
       ]);
  let refuses f = match f () with _ -> false | exception Invalid_argument _ -> true in
  p "Emitted refuses an emission order that omits one of the unit's scopes"
    (refuses (fun () ->
         events (Emitted { order = (fun _ _ -> [ (id2.scope_id, F.Unconditional) ]) }) code));
  p "Emitted refuses a structural visit of discarded operands"
    (refuses (fun () ->
         F.fold
           ~policy:{ policy with local_scopes = Emitted emission; discarded_operands = Visit }
           ~hooks:(F.hooks ()) ~init:() code));
  p "Emitted refuses a bare expression"
    (refuses (fun () ->
         F.fold_scalar
           ~policy:{ policy with local_scopes = Emitted emission }
           ~hooks:(F.hooks ()) ~init:() def1))

(* gh-ocannl-2213: [Scope_order]'s condition keys tell a float constant by its bits. [x / 0.0 > 0]
   and [x / -0.0 > 0] decide differently, so definitions under the two run under different
   conditions; under one condition spelled twice they share a group (Codex review of the
   gh-ocannl-2213 PR). *)
let () =
  let module O = LL.Scope_order in
  let i = sym () in
  let cond zero =
    LL.Binop
      ( Ops.Cmplt,
        (LL.Constant 0., single),
        (binop Ops.Div (add (embed i) (LL.Constant 1.)) (LL.Constant zero), single) )
  in
  let under zero scope : (unit, int list) O.entry =
    {
      scope;
      guard =
        [
          {
            key = Select { cond = cond zero; prec = single; unconverted = false };
            holds = true;
            anywhere = false;
            payload = ();
          };
        ];
      def = Some [];
    }
  in
  let groups a b = List.length (O.plan ~reads:Fn.id [ under a 1; under b 2 ]).groups in
  p "conditions differing only in a zero's sign are two conditions" (groups 0. (-0.) = 2);
  p "one condition spelled twice is one condition" (groups (-0.) (-0.) = 1);
  (* A gate's test over the same first operand renders differently where that operand renders at an
     integer precision before the test widens it ([integer_op]) and where it renders at the test's
     own float precision. *)
  let gate_under first_prec scope : (unit, int list) O.entry =
    {
      scope;
      guard =
        [
          {
            key =
              Gate
                {
                  op = Ops.Relu_gate;
                  prec = Ops.double;
                  first = add (embed i) (LL.Constant 0.5);
                  first_prec;
                };
            holds = true;
            anywhere = true;
            payload = ();
          };
        ];
      def = Some [];
    }
  in
  let gate_groups a b =
    List.length (O.plan ~reads:Fn.id [ gate_under a 1; gate_under b 2 ]).groups
  in
  p "a gate whose first operand renders at another precision is another condition"
    (gate_groups Ops.int32 Ops.double = 2);
  p "a gate spelled twice is one condition" (gate_groups Ops.int32 Ops.int32 = 1);
  (* The renderer partitions by its own test of two conditions being one; [same_plan] holds the
     IR-keyed derivation to it literal by literal, so a key the derivation merges or splits where
     the rendering does not is a mismatch, not a silent regrouping. *)
  let two = O.plan ~reads:Fn.id [ under 0. 1; under (-0.) 2 ] in
  p "same_plan accepts a plan matched against itself" (O.same_plan two two);
  p "same_plan refuses a plan whose conditions are one on one side and two on the other"
    (not (O.same_plan ~same_a:(fun _ _ -> true) two two));
  (* An integer condition renders alike under an integer select ([integer_op]) and a float one, so
     the two keys are one condition; a float-valued one is converted only on the float path. *)
  let oracle : O.oracle =
    {
      short_circuits = (fun ~prec:_ _ -> true);
      comp_prec = Fn.id;
      int_math_prec = Ops.double;
      root_precs = (fun _ -> []);
    }
  in
  let body_scope = scope (LL.Set_local (scope_id, at a)) in
  let key_at prec cond =
    let select =
      LL.Ternop (Ops.Where, (cond, Ops.int32), (body_scope, prec), (LL.Constant 0., prec))
    in
    match O.entries oracle prec select with [ { guard = [ l ]; _ } ] -> Some l.key | _ -> None
  in
  let one_condition cond =
    match (key_at Ops.int32 cond, key_at Ops.double cond) with
    | Some k, Some k' -> O.equal_key k k'
    | _ -> false
  in
  p "an integer condition is one condition under an integer and a float select"
    (one_condition (cmp_at Ops.int32 Ops.Cmplt (embed i) (LL.Constant 1.)));
  p "a float-valued condition is two: only the float path converts it"
    (not (one_condition (LL.Unop (Ops.Sin, (embed i, Ops.double)))));
  (* A homogeneous operator renders its operands at its own precision, whatever they are annotated
     at, so the annotation tells no two conditions apart. *)
  let select_key one_at : O.key =
    Select
      {
        cond = LL.Binop (Ops.Cmplt, (embed i, Ops.int32), (LL.Constant 1., one_at));
        prec = Ops.int32;
        unconverted = false;
      }
  in
  p "a homogeneous operand's annotation does not split a condition"
    (O.equal_key (select_key single) (select_key Ops.int32))

(* gh-ocannl-1628: [iter_buffer_accesses] runs on [Access_fold.structural], [direct_write] and
   [direct_read], tested through its public liveness and program-order consumers
   ([buffer_access_spans] and [first_access_positions]). Unlike [evaluation_reads], liveness must
   over-approximate and touch every buffer a statement may access: both [Where] arms, discarded
   operands, dead loops, [Local_scope] bodies, [Scan_loop] inits, gather tables and indices, and
   [Tile_mma] header operands plus fallback. *)
let () =
  let c_ = mk "buf_c" and d_ = mk "buf_d" and e_ = mk "buf_e" and f_ = mk "buf_f" in
  let st_buf = mk "buf_state" in
  virtualize st_buf;
  let span_keys code =
    Option.map (LL.buffer_access_spans ~stmt_serial:true [ code ]) ~f:(fun tbl ->
        Hashtbl.keys tbl |> Set.of_list (module Tn))
  in
  let has_keys code want =
    Option.equal Set.equal (span_keys code) (Some (Set.of_list (module Tn) want))
  in
  let sel = where_ (at c_) (at a) (add (at b) (at d_)) in
  p "buffer spans touch both arms of a Where select" (has_keys (put sel) [ out; c_; a; b; d_ ]);
  p "contrast: evaluation_reads charges only the wider arm (3 nodes) while buffer spans hold all 5"
    (let ev = Read_charges.evaluation_reads ~blends:false ~self:out sel in
     List.equal Set.equal ev [ Set.of_list (module Tn) [ c_; b; d_ ] ]
     && Option.value_map (span_keys (put sel)) ~default:false ~f:(fun s -> Set.length s = 5));
  p "buffer spans touch a projection's discarded operand"
    (has_keys (put (binop Ops.Arg1 (at a) (at b))) [ out; a; b ]);
  let i = sym () in
  p "buffer spans touch a dead loop's body" (has_keys (loop ~upto:(-1) i (put (at a))) [ out; a ]);
  p "buffer spans enter a Local_scope body"
    (has_keys (put (scope (LL.Set_local (scope_id, at b)))) [ out; b ]);
  let cr = carry ~init:(at c_) st_buf in
  let scan_code =
    scan ~upto:2 i ~carried:[ cr ] (seq (set_next cr (add (prev cr) (at a))) (put (next cr)))
  in
  p "buffer spans touch a Scan_loop's init and body buffers" (has_keys scan_code [ c_; a; out ]);
  let g = gather ~tn:b ~idcs:[| fixed 0 |] ~dyn_axis:0 ~dyn_value:(at a, single) in
  p "buffer spans touch both a gather's table and its index node" (has_keys (put g) [ out; b; a ]);
  p "buffer spans ignore Get_merge_buffer and scope locals"
    (has_keys
       (put
          (add (LL.Get_merge_buffer (a, Idx.Index_vec.singleton (fixed 0))) (LL.Get_local scope_id)))
       [ out ]);
  let tile =
    tile_mma
      ~d:(d_, [| fixed 0 |])
      ~a:(a, [| fixed 0 |])
      ~b:(b, [| fixed 0 |])
      (set_at e_ (fixed 0) (at f_))
  in
  p "buffer spans touch Tile_mma's d, a, b header operands and its fallback"
    (has_keys tile [ d_; a; b; e_; f_ ]);
  p "buffer spans decline with None on Staged_compilation"
    (Option.is_none
       (LL.buffer_access_spans ~stmt_serial:true [ LL.Staged_compilation (fun () -> assert false) ]));
  let order_of code =
    LL.first_access_positions code |> Hashtbl.to_alist
    |> List.sort ~compare:(fun (_, p1) (_, p2) -> Int.compare p1 p2)
    |> List.map ~f:fst
  in
  p "first_access_positions records a statement's write before its reads, left to right"
    (List.equal Tn.equal (order_of (put (add (at a) (at b)))) [ out; a; b ]);
  p "first_access_positions records a gather's table before its dynamic index expression"
    (List.equal Tn.equal (order_of (put g)) [ out; b; a ]);
  (* Relationship pin: every node that [read_charge] collects at any level (unconditional loads or
     select arms) must appear in the buffer-access spans of the enclosing statement. *)
  let rec charge_nodes (c : LL.read_charge) =
    List.fold c.selects ~init:c.loads ~f:(fun acc s ->
        List.fold s.arms ~init:acc ~f:(fun acc arm -> Set.union acc (charge_nodes arm)))
  in
  let corpus =
    [
      add (at a) (at b);
      sel;
      binop Ops.Arg2 (at a) (at b);
      g;
      where_ (at c_) (scope (LL.Set_local (scope_id, g))) (add (at d_) (at e_));
      add (at out) (LL.Get_merge_buffer (f_, Idx.Index_vec.singleton (fixed 0)));
    ]
  in
  p_all "every node read_charge collects at any level appears in buffer_access_spans" corpus
    ~f:(fun expr ->
      let charged = charge_nodes (LL.read_charge ~self:out expr) in
      match span_keys (put expr) with
      | None -> false
      | Some spanned -> Set.is_subset charged ~of_:spanned)

(* gh-ocannl-2536: exhaustive statement classification ([classify_statement]), shared index mapping
   ([map_indices] / [map_scalar_indices]), and [serialize_workgroup_barriers]' loop-variant
   conditional-sync unrolling ([subst_symbol_const] with binder shadowing and [Embed_index] constant
   folding). *)
let () =
  let i = sym () and j = sym () and k = sym () and lane = sym () in
  let c_ = mk "cls_c" and d_ = mk "cls_d" in
  let st_cls = mk "cls_state" in
  virtualize st_cls;
  let cr = carry ~init:(at a) st_cls in
  let idcs_i = [| iter i |] in
  let set_vec =
    set_from_vec ~length:4 ~vec_unop:Ops.Uint4x32_to_prec_uniform out idcs_i
      (LL.Constant_bits 0L, Ops.uint4x32)
  in
  let dyn_write = scatter ~tn:out ~idcs:idcs_i ~dyn_axis:0 ~dyn_value:(at a, single) (at b) in
  let tile =
    tile_mma ~m:8 ~n:8 ~k:8 ~ldd:8 ~lda:8 ~ldb:8 ~lane ~d:(d_, idcs_i) ~a:(a, idcs_i) ~b:(b, idcs_i)
      (set out idcs_i (at c_))
  in
  let sample_of_ctor = function
    | C_noop -> LL.Noop
    | C_comment -> LL.Comment "note"
    | C_seq -> seq LL.Noop LL.Noop
    | C_for_loop -> loop ~upto:1 i LL.Noop
    | C_set_local -> LL.Set_local (scope_id, at a)
    | C_declare_local -> declare_local scope_id
    | C_if -> if_ (at a) LL.Noop
    | C_scan_loop -> scan ~upto:1 i ~carried:[ cr ] (set_next cr (prev cr))
    | C_workgroup_barrier -> LL.Workgroup_barrier
    | C_staged_compilation -> LL.Staged_compilation (fun () -> assert false)
    | C_zero_out -> zero out
    | C_set -> set out idcs_i (at a)
    | C_set_from_vec -> set_vec
    | C_set_dynamic -> dyn_write
    | C_tile_mma -> tile
  in
  let all_stmts = List.map all_of_stmt_ctor ~f:(fun ctor -> (ctor, sample_of_ctor ctor)) in
  p_all "classify_statement classifies every Low_level.t constructor" all_stmts
    ~f:(fun (ctor, stmt) ->
      Poly.equal (ctor_of_t stmt) ctor
      &&
      match (ctor, LL.classify_statement stmt) with
      | (C_noop | C_comment), LL.Benign -> true
      | (C_seq | C_for_loop), LL.Structural -> true
      | C_set_local, LL.Local_write -> true
      | C_declare_local, LL.Local_decl -> true
      | C_if, LL.Guard -> true
      | C_scan_loop, LL.Scan -> true
      | C_workgroup_barrier, LL.Sync_effect -> true
      | C_staged_compilation, LL.Opaque_effect -> true
      | C_zero_out, LL.Zero_write tn -> Tn.equal tn out
      | (C_set | C_set_from_vec), LL.Indexed_write (tn, idcs) ->
          Tn.equal tn out && Idx.Index_vec.equal idcs (Idx.Index_vec.of_array idcs_i)
      | C_set_dynamic, LL.Dynamic_write tn -> Tn.equal tn out
      | C_tile_mma, LL.Cooperative_write { d; a = a'; b = b' } ->
          Tn.equal d d_ && Tn.equal a' a && Tn.equal b' b
      | _ -> false);
  p_all "direct_write agrees with classify_statement on every constructor" all_stmts
    ~f:(fun (_, stmt) ->
      let expected =
        match LL.classify_statement stmt with
        | LL.Zero_write tn
        | LL.Indexed_write (tn, _)
        | LL.Dynamic_write tn
        | LL.Cooperative_write { d = tn; _ } ->
            Some tn
        | LL.Benign | LL.Structural | LL.Local_write | LL.Local_decl | LL.Guard | LL.Scan
        | LL.Sync_effect | LL.Opaque_effect ->
            None
      in
      Option.equal Tn.equal (LL.direct_write stmt) expected);
  (* Shared index map: also maps [lane] to [j] in [fidx] so an accidental rewrite of [Tile_mma.lane]
     would be detected rather than passing vacuously. *)
  let rename_i_and_lane_to_j = function
    | Idx.Iterator s when Idx.equal_symbol s i || Idx.equal_symbol s lane -> Idx.Iterator j
    | idx -> idx
  in
  let at_j = Idx.Index_vec.singleton (iter j) in
  let mapped_tile = LL.map_indices ~fidx:rename_i_and_lane_to_j tile in
  p "map_indices rewrites Tile_mma d/a/b indices and fallback while preserving lane"
    (match mapped_tile with
    | LL.Tile_mma
        { d = _, vd; a = _, va; b = _, vb; lane = l'; fallback = LL.Set { idcs = vf; _ }; _ } ->
        Idx.Index_vec.equal vd at_j && Idx.Index_vec.equal va at_j && Idx.Index_vec.equal vb at_j
        && Idx.Index_vec.equal vf at_j && Idx.equal_symbol l' lane
    | _ -> false);
  let merge_and_scope =
    LL.Binop
      ( Ops.Add,
        (LL.Get_merge_buffer (a, Idx.Index_vec.singleton (iter i)), single),
        (scope_of ~orig_indices:[| iter i |] scope_id (LL.Set_local (scope_id, embed i)), single) )
  in
  p "map_scalar_indices rewrites Get_merge_buffer, Local_scope orig_indices, body, and Embed_index"
    (match LL.map_scalar_indices ~fidx:rename_i_and_lane_to_j merge_and_scope with
    | LL.Binop
        ( Ops.Add,
          (LL.Get_merge_buffer (_, vm), _),
          ( LL.Local_scope
              { body = LL.Set_local (_, LL.Embed_index (Idx.Iterator sb)); orig_indices = vo; _ },
            _ ) ) ->
        Idx.Index_vec.equal vm at_j && Idx.equal_symbol sb j && Idx.Index_vec.equal vo at_j
    | _ -> false);
  (* Focused witness for [serialize_workgroup_barriers]' loop-variant conditional-sync branch
     ([expand_loop_cond_sync] -> [subst_symbol_const]): unrolls [k = 0..2], substitutes [k] into
     buffer indices and folds [Embed_index (Iterator k)] into [Constant], while respecting a
     shadowed inner [For_loop] re-binding [k]. *)
  let out_cv = mk ~dims:[| 3; 4 |] "cv_out" in
  let shadow_cv = mk ~dims:[| 2 |] "cv_shadow" in
  let tile_cv = mk ~dims:[| 4 |] "cv_tile" in
  let w = sym () in
  let cv_llc =
    loop ~axis:LL.Workgroup ~upto:3 w
      (loop ~axis:LL.Serial ~upto:2 k
         (LL.unflat_lines
            [
              set tile_cv [| iter w |] (add (embed k) (embed w));
              if_idx (lt (embed k) (ic 2)) LL.Workgroup_barrier;
              set out_cv [| iter k; iter w |] (add (embed k) (get tile_cv [| iter w |]));
              loop ~axis:LL.Serial ~upto:1 k (set shadow_cv [| iter k |] (embed k));
            ]))
  in
  let serialize ~nodes llc =
    let proc : LL.optimized =
      {
        traced_store =
          List.fold nodes
            ~init:(Map.empty (module Tn))
            ~f:(fun acc tn -> Map.set acc ~key:tn ~data:(LL.default_traced_array tn));
        optimize_ctx = LL.empty_optimize_ctx ();
        llc;
        merge_node = None;
        workgroup_shared = Set.singleton (module Tn) tile_cv;
        simdgroup_fragments = Set.empty (module Tn);
        masked_fragments = Set.empty (module Tn);
        swizzled = Map.empty (module Tn);
        pipelined = Map.empty (module Tn);
        privatized_tiles = [];
        zero_fringe = Set.empty (module Tn);
        flip_candidates = [];
        spliced_rbw = Set.empty (module Tn);
        source = llc;
      }
    in
    Ir.Serial_workgroup.serialize_workgroup_barriers
      ~scope_prec:(fun _ -> single)
      ~set_local_value_prec:(fun _ _ -> single)
      ~reassociable:(fun _ -> true)
      (sealed proc)
  in
  let sw = serialize ~nodes:[ out_cv; shadow_cv; tile_cv ] cv_llc in
  let out_writes = ref [] in
  let shadow_writes = ref [] in
  let has_barrier = ref false in
  let cv_hooks =
    {
      (F.hooks ()) with
      statement =
        (fun ctx () stmt ->
          (match stmt with
          | LL.Workgroup_barrier -> has_barrier := true
          | LL.Set { tn; idcs; llsc; _ } when Tn.equal tn out_cv ->
              out_writes := (Idx.Index_vec.get idcs 0, llsc) :: !out_writes
          | LL.Set { tn; idcs; llsc; _ } when Tn.equal tn shadow_cv ->
              shadow_writes := (ctx.F.loops, Idx.Index_vec.get idcs 0, llsc) :: !shadow_writes
          | _ -> ());
          F.Continue ());
    }
  in
  F.fold ~policy:F.structural ~hooks:cv_hooks ~init:() sw.sw_proc.llc;
  let out_writes = List.rev !out_writes in
  let shadow_writes = List.rev !shadow_writes in
  p "serialize_workgroup_barriers eliminates barriers on loop-variant conditional sync"
    (not !has_barrier);
  p_all "every unrolled write substitutes Fixed_idx matching its folded Constant" out_writes
    ~f:(fun (idx0, rhs) ->
      match (idx0, rhs) with
      | Idx.Fixed_idx v, LL.Binop (Ops.Add, (LL.Constant c, _), _) -> Float.equal c (Float.of_int v)
      | _ -> false);
  p "loop-variant conditional sync unrolls k across steps 0, 1, 2"
    (let steps =
       List.filter_map out_writes ~f:(fun (idx0, _) ->
           match idx0 with Idx.Fixed_idx v -> Some v | _ -> None)
     in
     Set.equal (Set.of_list (module Int) steps) (Set.of_list (module Int) [ 0; 1; 2 ]));
  p_all "subst_symbol_const preserves a shadowed inner loop re-binding k" shadow_writes
    ~f:(fun (loops, idx0, rhs) ->
      let enclosed_by_k =
        List.exists loops ~f:(fun (b : F.binder) ->
            Idx.equal_symbol b.index k && b.from_ = 0 && b.to_ = 1)
      in
      enclosed_by_k
      &&
      match (idx0, rhs) with
      | Idx.Iterator s1, LL.Embed_index (Idx.Iterator s2) ->
          Idx.equal_symbol s1 k && Idx.equal_symbol s2 k
      | _ -> false);
  (* gh-ocannl-2659: a guard reading the loop index only inside a scope body, or only through a
     merge-buffer index, is loop-variant. Hoisting it out of [k]'s loop would leave [k] unbound in
     its condition. Fission refuses a synchronization under either guard, since a buffer or scope
     read is not provably workgroup-uniform. *)
  let guarded_sync operand =
    loop ~axis:LL.Workgroup ~upto:3 w
      (loop ~axis:LL.Serial ~upto:2 k
         (LL.unflat_lines
            [
              set tile_cv [| iter w |] (embed w);
              if_idx (lt operand (ic 2)) LL.Workgroup_barrier;
              set out_cv [| iter k; iter w |] (get tile_cv [| iter w |]);
            ]))
  in
  let hidden_reads_of_k =
    [
      scope (LL.Set_local (scope_id, embed k));
      LL.Get_merge_buffer (a, Idx.Index_vec.singleton (iter k));
    ]
  in
  p_all "scalar_mentions_symbol sees k in a scope body or a merge-buffer index, and no other symbol"
    hidden_reads_of_k ~f:(fun operand ->
      LL.scalar_mentions_symbol k operand && not (LL.scalar_mentions_symbol w operand));
  p_all "a sync guard reading the loop index in a scope body or a merge-buffer index is refused"
    hidden_reads_of_k ~f:(fun operand ->
      match serialize ~nodes:[ out_cv; tile_cv ] (guarded_sync operand) with
      | (_ : Ir.Serial_workgroup.serialized_workgroup) -> false
      | exception Invalid_argument msg ->
          String.is_substring msg ~substring:"synchronization under non-uniform If guard")

(* Row D1 of gh-ocannl-2666: the child maps ([map_stmt_children] / [map_scalar_children]) evaluate
   their children left to right, and the read-only fold twins visit exactly what the maps map, in
   the same order. The order the maps owe is the order the constructor declares its children, which
   is the order its derived sexp prints them: each sample's visited children must occur in that
   order in the parent's sexp. Every child of a sample is distinct (its own node, its own symbol),
   so a child map that evaluates right to left -- what OCaml gives a constructor's arguments here --
   finds its first-visited child last in the sexp and fails. *)
type visit = V_stmt of LL.t | V_scalar of LL.scalar_t | V_idx of Idx.axis_index

let sexp_of_visit = function
  | V_stmt s -> LL.sexp_of_t s
  | V_scalar s -> LL.sexp_of_scalar_t s
  | V_idx i -> Idx.sexp_of_axis_index i

let () =
  let mk2 = mk ~dims:[| 4; 4 |] in
  let n_a = mk "d1_a" and n_b = mk "d1_b" and n_c = mk "d1_c" and n_d = mk "d1_d" in
  let w2 = mk2 "d1_w" in
  let i = sym () and j = sym () and k = sym () and m = sym () in
  let rd tn = get tn [| fixed 0 |] in
  let st1 = mk "d1_st1" and st2 = mk "d1_st2" in
  virtualize st1;
  virtualize st2;
  let cr1 = carry ~init:(rd n_a) st1 and cr2 = carry ~init:(rd n_b) st2 in
  let sc_id = LL.get_scope n_d in
  (* One sample per constructor, from the shared exhaustive inventories, so a new constructor forces
     a sample here. Multi-child samples have pairwise distinct children. *)
  let stmt_sample : stmt_ctor -> LL.t = function
    | C_seq -> seq (set_at w2 (iter i) (rd n_a)) (set_at w2 (iter j) (rd n_b))
    | C_scan_loop -> scan ~upto:1 k ~carried:[ cr1; cr2 ] (set_at w2 (iter i) (rd n_c))
    | C_if -> if_ (rd n_a) (set_at w2 (iter i) (rd n_b))
    | C_set -> set w2 [| iter i; iter j |] (rd n_a)
    | C_set_dynamic ->
        scatter ~tn:w2 ~idcs:[| iter i; iter j |] ~dyn_axis:0 ~dyn_value:(rd n_a, single) (rd n_b)
    | C_set_from_vec ->
        set_from_vec ~length:4 ~vec_unop:Ops.Uint4x32_to_prec_uniform w2
          [| iter i; iter j |]
          (rd n_a, Ops.uint4x32)
    | C_tile_mma ->
        tile_mma
          ~d:(w2, [| iter i |])
          ~a:(n_a, [| iter j |])
          ~b:(n_b, [| iter k |])
          (set_at w2 (iter m) (rd n_c))
    | C_noop -> LL.Noop
    | C_comment -> LL.Comment "d1"
    | C_staged_compilation -> LL.Staged_compilation (fun () -> assert false)
    | C_zero_out -> zero w2
    | C_declare_local -> declare_local sc_id
    | C_workgroup_barrier -> LL.Workgroup_barrier
    | C_for_loop -> loop ~upto:1 i (set_at w2 (iter i) (rd n_a))
    | C_set_local -> LL.Set_local (sc_id, rd n_a)
  in
  let scalar_sample : scalar_ctor -> LL.scalar_t = function
    | C_binop -> add (rd n_a) (rd n_b)
    | C_ternop -> where_ (rd n_a) (rd n_b) (rd n_c)
    | C_get -> get w2 [| iter i; iter j |]
    | C_get_dynamic ->
        gather ~tn:w2 ~idcs:[| iter i; iter j |] ~dyn_axis:0 ~dyn_value:(rd n_a, single)
    | C_local_scope -> scope_of ~orig_indices:[| iter j |] sc_id (LL.Set_local (sc_id, rd n_b))
    | C_constant -> c 1.0
    | C_constant_bits -> LL.Constant_bits 1L
    | C_get_local -> LL.Get_local sc_id
    | C_embed_index -> embed i
    | C_get_merge_buffer -> LL.Get_merge_buffer (w2, Idx.Index_vec.of_list [ iter i; iter j ])
    | C_unop -> LL.Unop (Ops.Neg, (rd n_a, single))
    | C_round_read ->
        LL.Round_read (LL.Read_get (w2, Idx.Index_vec.of_list [ iter i; iter j ]), Ops.half)
  in
  let multi_child_stmts =
    List.map ~f:stmt_sample
      [ C_seq; C_scan_loop; C_if; C_set; C_set_dynamic; C_set_from_vec; C_tile_mma ]
  in
  let multi_child_scalars =
    List.map ~f:scalar_sample
      [ C_binop; C_ternop; C_get; C_get_dynamic; C_get_merge_buffer; C_local_scope ]
  in
  p_all "every child-map sample has the constructor it stands for" all_of_stmt_ctor ~f:(fun ctor ->
      Poly.equal (ctor_of_t (stmt_sample ctor)) ctor);
  p_all "every child-map scalar sample has the constructor it stands for" all_of_scalar_ctor
    ~f:(fun ctor -> Poly.equal (ctor_of_scalar (scalar_sample ctor)) ctor);
  let record () =
    let log = ref [] in
    let note v x =
      log := v :: !log;
      x
    in
    ( log,
      (fun s -> note (V_stmt s) s),
      (fun s -> note (V_scalar s) s),
      (fun r -> note (V_scalar (LL.scalar_of_read r)) r),
      fun ix -> note (V_idx ix) ix )
  in
  let map_visits_stmt c =
    let log, stmt, scalar, _, idx = record () in
    ignore (LL.map_stmt_children ~stmt ~scalar ~idx c : LL.t);
    List.rev !log
  in
  let map_visits_scalar sc =
    let log, stmt, scalar, read, idx = record () in
    ignore (LL.map_scalar_children ~stmt ~scalar ~read ~idx sc : LL.scalar_t);
    List.rev !log
  in
  let fold_hooks =
    ((fun acc s -> V_stmt s :: acc), (fun acc s -> V_scalar s :: acc), fun acc ix -> V_idx ix :: acc)
  in
  let fold_visits_stmt c =
    let stmt, scalar, idx = fold_hooks in
    List.rev (LL.fold_stmt_children ~stmt ~scalar ~idx ~init:[] c)
  in
  let fold_visits_scalar sc =
    let stmt, scalar, idx = fold_hooks in
    List.rev (LL.fold_scalar_children ~stmt ~scalar ~idx ~init:[] sc)
  in
  (* [in_order parent visits]: each visited child's sexp occurs in [parent]'s sexp after the
     previous one's, and there are at least two, so the order is observable. *)
  let in_order parent visits =
    let text = Sexp.to_string parent in
    List.length visits >= 2
    && Option.is_some
         (List.fold visits ~init:(Some 0) ~f:(fun pos v ->
              Option.bind pos ~f:(fun pos ->
                  let child = Sexp.to_string (sexp_of_visit v) in
                  Option.map (String.substr_index text ~pos ~pattern:child) ~f:(fun at ->
                      at + String.length child))))
  in
  let same_visits a b =
    List.equal (fun x y -> Sexp.equal (sexp_of_visit x) (sexp_of_visit y)) a b
  in
  p_all "map_stmt_children maps every statement's children left to right, in declaration order"
    multi_child_stmts ~f:(fun st -> in_order (LL.sexp_of_t st) (map_visits_stmt st));
  p_all "map_scalar_children maps every scalar's children left to right, in declaration order"
    multi_child_scalars ~f:(fun sc -> in_order (LL.sexp_of_scalar_t sc) (map_visits_scalar sc));
  p_all "fold_stmt_children visits exactly the children map_stmt_children maps, in its order"
    all_of_stmt_ctor ~f:(fun ctor ->
      let st = stmt_sample ctor in
      same_visits (fold_visits_stmt st) (map_visits_stmt st));
  p_all "fold_scalar_children visits exactly the children map_scalar_children maps, in its order"
    all_of_scalar_ctor ~f:(fun ctor ->
      let sc = scalar_sample ctor in
      same_visits (fold_visits_scalar sc) (map_visits_scalar sc));
  (* Row D3: the statement-position map visits the sub-statements the full map visits, in its order,
     and builds what the full map builds with every scalar kept; what has no sub-statement it
     returns physically. Without [~idx], a node the full maps map no child of comes back physically
     too. *)
  let stmt_visits visits = List.filter visits ~f:(function V_stmt _ -> true | _ -> false) in
  let bodies_visits c =
    let log, stmt, _, _, _ = record () in
    ignore (LL.map_stmt_bodies ~stmt c : LL.t);
    List.rev !log
  in
  let unindexed_visits_stmt c =
    let log, stmt, scalar, _, _ = record () in
    ignore (LL.map_stmt_children ~stmt ~scalar c : LL.t);
    List.rev !log
  in
  let unindexed_visits_scalar sc =
    let log, stmt, scalar, read, _ = record () in
    ignore (LL.map_scalar_children ~stmt ~scalar ~read sc : LL.scalar_t);
    List.rev !log
  in
  p_all "map_stmt_bodies visits exactly the sub-statements map_stmt_children maps, in its order"
    all_of_stmt_ctor ~f:(fun ctor ->
      let st = stmt_sample ctor in
      same_visits (bodies_visits st) (stmt_visits (map_visits_stmt st)));
  (* A statement callback whose result differs from its argument, so a map that visits a child but
     drops the result is told apart from one that rebuilds with it. *)
  let marked (s : LL.t) : LL.t = LL.Seq (LL.Comment "d3_mark", s) in
  p_all "map_stmt_bodies builds what map_stmt_children builds with every scalar kept"
    all_of_stmt_ctor ~f:(fun ctor ->
      let st = stmt_sample ctor in
      Sexp.equal
        (LL.sexp_of_t (LL.map_stmt_bodies ~stmt:marked st))
        (LL.sexp_of_t (LL.map_stmt_children ~stmt:marked ~scalar:Fn.id st)));
  let scan = stmt_sample C_scan_loop in
  p "map_stmt_bodies keeps a scan's carried list physically while it rebuilds the body"
    (match (scan, LL.map_stmt_bodies ~stmt:marked scan) with
    | LL.Scan_loop { carried; body; _ }, LL.Scan_loop { carried = carried'; body = body'; _ } ->
        phys_equal carried carried' && not (phys_equal body body')
    | _ -> false);
  let tile = stmt_sample C_tile_mma in
  let same_operands (mapped : LL.t) =
    match (tile, mapped) with
    | LL.Tile_mma { d; a; b; _ }, LL.Tile_mma { d = d'; a = a'; b = b'; _ } ->
        phys_equal d d' && phys_equal a a' && phys_equal b b'
    | _ -> false
  in
  p "map_stmt_bodies keeps a Tile_mma's operand pairs physically"
    (same_operands (LL.map_stmt_bodies ~stmt:marked tile));
  p "without ~idx, map_stmt_children keeps a Tile_mma's operand pairs physically"
    (same_operands (LL.map_stmt_children ~stmt:marked ~scalar:Fn.id tile));
  p_all "map_stmt_bodies returns a statement with no sub-statement physically"
    (List.filter all_of_stmt_ctor ~f:(fun ctor ->
         List.is_empty (stmt_visits (map_visits_stmt (stmt_sample ctor)))))
    ~f:(fun ctor ->
      let st = stmt_sample ctor in
      phys_equal (LL.map_stmt_bodies ~stmt:Fn.id st) st);
  p_all "without ~idx, map_stmt_children returns a statement it maps no child of physically"
    (List.filter all_of_stmt_ctor ~f:(fun ctor ->
         List.is_empty (unindexed_visits_stmt (stmt_sample ctor))))
    ~f:(fun ctor ->
      let st = stmt_sample ctor in
      phys_equal (LL.map_stmt_children ~stmt:Fn.id ~scalar:Fn.id st) st);
  p_all "without ~idx, map_scalar_children returns a scalar it maps no child of physically"
    (List.filter all_of_scalar_ctor ~f:(fun ctor ->
         List.is_empty (unindexed_visits_scalar (scalar_sample ctor))))
    ~f:(fun ctor ->
      let sc = scalar_sample ctor in
      phys_equal (LL.map_scalar_children ~stmt:Fn.id ~scalar:Fn.id ~read:Fn.id sc) sc);
  (* Row D2: [exists_stmt_children] / [exists_scalar_children] visit the same children in the same
     order as the folds when returning [false], and stop at the first [true] child. *)
  let exists_visits_stmt ?(stop_at = -1) c =
    let log = ref [] in
    let step v =
      let idx = List.length !log in
      log := v :: !log;
      idx = stop_at
    in
    let found =
      LL.exists_stmt_children
        ~stmt:(fun s -> step (V_stmt s))
        ~scalar:(fun s -> step (V_scalar s))
        ~idx:(fun ix -> step (V_idx ix))
        c
    in
    (found, List.rev !log)
  in
  let exists_visits_scalar ?(stop_at = -1) sc =
    let log = ref [] in
    let step v =
      let idx = List.length !log in
      log := v :: !log;
      idx = stop_at
    in
    let found =
      LL.exists_scalar_children
        ~stmt:(fun s -> step (V_stmt s))
        ~scalar:(fun s -> step (V_scalar s))
        ~idx:(fun ix -> step (V_idx ix))
        sc
    in
    (found, List.rev !log)
  in
  p_all "exists_stmt_children visits the same children in order as fold_stmt_children"
    all_of_stmt_ctor ~f:(fun ctor ->
      let st = stmt_sample ctor in
      let found, visits = exists_visits_stmt st in
      (not found) && same_visits visits (fold_visits_stmt st));
  p_all "exists_scalar_children visits the same children in order as fold_scalar_children"
    all_of_scalar_ctor ~f:(fun ctor ->
      let sc = scalar_sample ctor in
      let found, visits = exists_visits_scalar sc in
      (not found) && same_visits visits (fold_visits_scalar sc));
  p_all "exists_stmt_children short-circuits at the first matching child" multi_child_stmts
    ~f:(fun st ->
      let found, visits = exists_visits_stmt ~stop_at:0 st in
      found && List.length visits = 1);
  p_all "exists_scalar_children short-circuits at the first matching child" multi_child_scalars
    ~f:(fun sc ->
      let found, visits = exists_visits_scalar ~stop_at:0 sc in
      found && List.length visits = 1);
  let depth = 200_000 in
  let long_seq =
    let rec build n acc = if n = 0 then acc else build (n - 1) (LL.Seq (LL.Noop, acc)) in
    build depth (LL.Seq (LL.Workgroup_barrier, put (at a)))
  in
  let leaf = at a in
  let rec build_scalar wrap n acc = if n = 0 then acc else build_scalar wrap (n - 1) (wrap acc) in
  let long_unop = build_scalar (fun acc -> LL.Unop (Ops.Neg, (acc, single))) depth leaf in
  let long_binop =
    build_scalar (fun acc -> LL.Binop (Ops.Add, (leaf, single), (acc, single))) depth leaf
  in
  (* gh-ocannl-2765: every [Where] nests in its final (else) arm. *)
  let long_where =
    build_scalar
      (fun acc -> LL.Ternop (Ops.Where, (leaf, single), (leaf, single), (acc, single)))
      depth leaf
  in
  let rec has_barrier = function
    | LL.Workgroup_barrier -> true
    | c -> LL.exists_stmt_children ~stmt:has_barrier ~scalar:(Fn.const false) c
  in
  (* Negative control: the exception-over-fold_stmt_children shape is not tail-recursive on
     right-associated [Seq] spines and overflows the same bounded stack. *)
  let exception Found_barrier in
  let rec has_barrier_non_tail = function
    | LL.Workgroup_barrier -> true
    | c -> (
        let check () s = if has_barrier_non_tail s then raise Found_barrier in
        match LL.fold_stmt_children ~stmt:check ~scalar:(fun () _ -> ()) ~init:() c with
        | () -> false
        | exception Found_barrier -> true)
  in
  let saved_gc = Stdlib.Gc.get () in
  let ( tail_ok,
        has_accum_tail_ok,
        access_fold_tail_ok,
        hw_axes_tail_ok,
        unop_tail_ok,
        binop_tail_ok,
        where_tail_ok,
        read_charge_tail_ok,
        non_tail_overflowed,
        fold_branches_overflowed ) =
    Exn.protect
      ~finally:(fun () -> Stdlib.Gc.set saved_gc)
      ~f:(fun () ->
        Stdlib.Gc.set { saved_gc with stack_limit = 16_384 };
        let tail_ok = has_barrier long_seq in
        let has_accum_tail_ok = not (LL.has_accumulation long_seq) in
        let access_fold_tail_ok =
          F.fold ~policy:F.structural
            ~hooks:
              {
                (F.hooks ()) with
                statement =
                  (fun _ found stmt ->
                    if found then F.Prune true
                    else
                      match stmt with LL.Workgroup_barrier -> F.Prune true | _ -> F.Continue false);
              }
            ~init:false long_seq
        in
        let hw_axes_tail_ok = List.is_empty (LL.hardware_axes long_seq) in
        let completes f = try f () with Stdlib.Stack_overflow -> false in
        let count_nodes ?(hooks = F.hooks ()) code =
          let hooks = { hooks with scalar = (fun _ n _ -> F.Continue (n + 1)) } in
          F.fold_scalar ~policy:F.structural ~hooks ~init:0 code
        in
        let scalar_tail_ok code expected = completes (fun () -> count_nodes code = expected) in
        let unop_tail_ok = scalar_tail_ok long_unop (depth + 1) in
        let binop_tail_ok = scalar_tail_ok long_binop ((2 * depth) + 1) in
        let where_tail_ok = scalar_tail_ok long_where ((3 * depth) + 1) in
        let read_charge_tail_ok =
          completes (fun () -> Set.mem (LL.read_charge_of_proc ~self:out long_seq).loads a)
        in
        let non_tail_overflowed =
          try
            ignore (has_barrier_non_tail long_seq : bool);
            false
          with Stdlib.Stack_overflow -> true
        in
        (* Negative control: a [branches] reduction that calls the final arm from inside a
           [List.fold] keeps a frame per nested [Where]. *)
        let fold_branches_overflowed =
          let branches _ acc ~select:_ arms =
            List.fold arms ~init:acc ~f:(fun acc arm -> arm acc)
          in
          try
            ignore (count_nodes ~hooks:{ (F.hooks ()) with branches } long_where : int);
            false
          with Stdlib.Stack_overflow -> true
        in
        ( tail_ok,
          has_accum_tail_ok,
          access_fold_tail_ok,
          hw_axes_tail_ok,
          unop_tail_ok,
          binop_tail_ok,
          where_tail_ok,
          read_charge_tail_ok,
          non_tail_overflowed,
          fold_branches_overflowed ))
  in
  p "exists_stmt_children traverses a deep right-associated Seq tail-recursively" tail_ok;
  p "has_accumulation traverses a deep right-associated Seq tail-recursively" has_accum_tail_ok;
  p
    "Access_fold.fold without after_statement traverses a deep right-associated Seq \
     tail-recursively"
    access_fold_tail_ok;
  p "hardware_axes traverses a deep right-associated Seq tail-recursively" hw_axes_tail_ok;
  p "Access_fold.fold_scalar without after_scalar visits every node of a deep Unop chain"
    unop_tail_ok;
  p
    "Access_fold.fold_scalar without after_scalar visits every node of a deep right-associated \
     Binop"
    binop_tail_ok;
  p
    "Access_fold.fold_scalar with the default branches visits every node of a deep right-nested \
     Where"
    where_tail_ok;
  p "read_charge_of_proc reaches the final read of a deep right-associated Seq" read_charge_tail_ok;
  p "non-tail fold-plus-exception overflows the same bounded stack (negative control)"
    non_tail_overflowed;
  p "a List.fold branches reduction overflows the same bounded stack (negative control)"
    fold_branches_overflowed;
  (* gh-ocannl-2871: [Round_read] and [read] descent through [map_read_children],
     [map_scalar_indices], and [Access_fold]. *)
  let rr_scope =
    LL.Round_read
      ( LL.Read_local_scope
          {
            id = sc_id;
            body = LL.Set_local (sc_id, rd n_b);
            orig_indices = Idx.Index_vec.singleton (iter i);
            mint = LL.Inlined_computation;
          },
        Ops.half )
  in
  let rr_nested_dyn =
    LL.Round_read
      ( LL.Read_round
          ( LL.Read_get_dynamic
              {
                tn = w2;
                idcs = Idx.Index_vec.of_list [ iter i; iter j ];
                dyn_axis = 0;
                dyn_value = (rd n_a, single);
              },
            Ops.half ),
        Ops.bfloat16 )
  in
  p "Access_fold descends into a Read_local_scope body under Round_read"
    (same_nodes (reads policy (put rr_scope)) [ n_b ]);
  p "Access_fold local_scopes=Skip skips a Read_local_scope body under Round_read"
    (same_nodes (reads { policy with local_scopes = Skip } (put rr_scope)) []);
  p "Access_fold visits dynamic index before gather read inside a nested Round_read"
    (same_nodes (reads policy (put rr_nested_dyn)) [ n_a; w2 ]);
  let emitted_bodies = ref 0 in
  let emitted_hooks =
    {
      (F.hooks ()) with
      after_scalar =
        (fun _ () sc ->
          match sc with LL.Get (tn, _) when Tn.equal tn n_b -> Int.incr emitted_bodies | _ -> ());
    }
  in
  let rr_emission : F.emission = { order = (fun _ _ -> [ (sc_id.scope_id, F.Unconditional) ]) } in
  F.fold
    ~policy:{ policy with local_scopes = Emitted rr_emission }
    ~hooks:emitted_hooks ~init:() (put rr_scope);
  p "Access_fold local_scopes=Emitted enters a top-level Read_local_scope under Round_read once"
    (!emitted_bodies = 1);
  let renamed_scope =
    LL.map_scalar_indices
      ~fidx:(fun ix -> match ix with Idx.Iterator s when Idx.equal_symbol s i -> iter k | _ -> ix)
      rr_scope
  in
  let renamed_nested =
    LL.map_scalar_indices
      ~fidx:(fun ix -> match ix with Idx.Iterator s when Idx.equal_symbol s i -> iter k | _ -> ix)
      rr_nested_dyn
  in
  p "map_scalar_indices rewrites orig_indices inside Read_local_scope under Round_read"
    (match renamed_scope with
    | LL.Round_read (LL.Read_local_scope { orig_indices; _ }, _) -> (
        match Idx.Index_vec.to_list orig_indices with
        | [ Idx.Iterator s ] -> Idx.equal_symbol s k
        | _ -> false)
    | _ -> false);
  p "map_scalar_indices rewrites indices inside a nested Read_round / Read_get_dynamic"
    (match renamed_nested with
    | LL.Round_read (LL.Read_round (LL.Read_get_dynamic { idcs; _ }, _), _) -> (
        match Idx.Index_vec.to_list idcs with
        | [ Idx.Iterator s; _ ] -> Idx.equal_symbol s k
        | _ -> false)
    | _ -> false);
  let read_stmt_count = ref 0 in
  let read_dyn_count = ref 0 in
  let read_nested_count = ref 0 in
  ignore
    (LL.map_read_children
       ~stmt:(fun s ->
         Int.incr read_stmt_count;
         s)
       ~scalar:Fn.id ~read:Fn.id
       (LL.Read_local_scope
          {
            id = sc_id;
            body = LL.Set_local (sc_id, rd n_b);
            orig_indices = Idx.Index_vec.singleton (iter i);
            mint = LL.Inlined_computation;
          })
      : LL.read);
  ignore
    (LL.map_read_children ~stmt:Fn.id
       ~scalar:(fun s ->
         Int.incr read_dyn_count;
         s)
       ~read:Fn.id
       (LL.Read_get_dynamic
          {
            tn = w2;
            idcs = Idx.Index_vec.of_list [ iter i; iter j ];
            dyn_axis = 0;
            dyn_value = (rd n_a, single);
          })
      : LL.read);
  ignore
    (LL.map_read_children ~stmt:Fn.id ~scalar:Fn.id
       ~read:(fun r ->
         Int.incr read_nested_count;
         r)
       (LL.Read_round (LL.Read_get (w2, Idx.Index_vec.of_list [ iter i; iter j ]), Ops.half))
      : LL.read);
  p "map_read_children visits Read_local_scope body, Read_get_dynamic index, and Read_round child"
    (!read_stmt_count = 1 && !read_dyn_count = 1 && !read_nested_count = 1)
