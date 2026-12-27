open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_precision
open Ll_interval.For_low_level
open Ll_queries.For_low_level

exception Impure_scope of string

(** gh-ocannl-584: the scope-purity contract. A [Local_scope] body's ONLY effect is on the locals it
    owns — its own scope id, plus ids [Declare_local]d lexically within it. Raises
    [Invalid_argument] on anything else inside a body, at any nesting depth: a tensor-node write
    ([Set], [Set_from_vec], [Set_dynamic], [Zero_out], [Tile_mma]); a [Set_local] of a sibling or
    enclosing scope's local; a [Workgroup_barrier]; and a [Staged_compilation], whose callback emits
    code this cannot inspect.

    The rule exists because a scope body does not execute where it is written. [C_syntax.pp_scalar]
    returns it as a local definition, which [pp_local_defs] emits ahead of the enclosing statement,
    in its own order rather than by the operand's syntactic position (a short-circuiting [Where]
    arm's under the select's condition, gh-ocannl-2145); [simplify_llc] collapses a
    single-assignment scope into the expression, moving its reads the other way; and
    [hoist_cross_statement_cse] lifts a body shared by sibling statements out of the statement
    altogether, to run ONCE ahead of the first user. An effect in a body is therefore placed by none
    of the rules a reader of the expression would expect. Confining bodies to the locals they own
    makes all three placements unobservable to everything OUTSIDE the body, which is what
    {!Affine.read_covered_before} already assumes when it declines to order sibling [Arg] positions,
    and what makes the collapse sound.

    Purity is about a body's effects, and it is not on its own enough for the hoist, which also
    needs the body's INPUTS unchanged across the statements it is lifted over — the obligation of
    [hoist_shared_locals]'s hazard check, which covers tensor reads and scope locals alike
    ({!scope_body_inputs}, over the body's {!affine_relations}).

    The statement match is deliberately exhaustive with no catch-all: a new {!t} constructor breaks
    this build until someone classifies it as body-legal or not.

    The optimizer satisfies the contract by construction: [inline_computation] drops the inlined
    computation's [Set]s and [Zero_out]s, rewriting only the setters of the node being inlined, and
    into [Set_local] of the scope's own id. So this binds hand-built and future-pass IR, at both
    ends of the pipeline — [optimize_proc] on the way in (before any pass can launder a violation
    into a shape later gates would accept) and [C_syntax.compile_proc] on the way out (catching
    anything a later pass constructs). The raw analysis entry points [analyze_proc] and
    [specialize_proc] deliberately do NOT validate: they are the probes that must stay conservative
    on IR they may not trust (see [test/operations/affine_extraction.ml]). *)

let scope_purity_violation_gen (root : [ `Proc of t | `Scalar of scalar_t ]) : string option =
  let reject scope what =
    raise
      (Impure_scope
         (Stdlib.Format.asprintf
            "%s inside the body of local scope v%d_%a -- a scope body is hoisted out of the \
             position it is written in, so its only effect may be on the locals it owns \
             (gh-ocannl-584)"
            what scope.scope_id Tn.Debug_name.pp (Tn.debug_name scope.tn)))
  in
  let wrote construct tn () =
    Stdlib.Format.asprintf "%s writes the tensor node %a" construct Tn.Debug_name.pp
      (Tn.debug_name tn)
  in
  (* [owned] carries the ids the enclosing body may write, extended lexically by [Declare_local];
     [proc] threads it along a [Seq] and returns it. Declarations inside a loop or guard body do not
     escape it. Membership is by whole {!scope_id} ([equal_scope_id]), not by the [scope_id]
     integer: hand-built IR can mint two locals sharing an integer but naming different tensor
     nodes, and codegen renders those as DIFFERENT C variables ([pp_scope_id] concatenates both), so
     an integer-keyed set would let a body write a local it does not own. A list is the right shape
     here -- a body owns one id plus whatever it declares. *)
  let owns owned id = List.mem owned id ~equal:equal_scope_id in
  let rec proc ~scope ~owned (llc : t) : scope_id list =
    let ban what = Option.iter scope ~f:(fun s -> reject s (what ())) in
    match llc with
    | Seq (a, b) -> proc ~scope ~owned:(proc ~scope ~owned a) b
    | For_loop { body; _ } ->
        ignore (proc ~scope ~owned body : scope_id list);
        owned
    | Scan_loop { carried; body; _ } ->
        (* gh-ocannl-696: the carried pair is declared by the construct, so the body's [Set_local]s
           of a [next] are the scan's own; the declarations do not escape the scan. *)
        List.iter carried ~f:(fun c -> scalar ~scope ~owned c.init);
        let owned' = List.fold carried ~init:owned ~f:(fun acc c -> c.next :: c.prev :: acc) in
        ignore (proc ~scope ~owned:owned' body : scope_id list);
        owned
    | If { cond = c, _; body } ->
        scalar ~scope ~owned c;
        ignore (proc ~scope ~owned body : scope_id list);
        owned
    | Declare_local { id; _ } -> id :: owned
    | Set_local (id, llsc) ->
        if Option.is_some scope && not (owns owned id) then
          ban (fun () ->
              Stdlib.Format.asprintf "a Set_local of %s%a, a local the body does not own,"
                (scope_local_prefix id.scope_id) Tn.Debug_name.pp (Tn.debug_name id.tn));
        scalar ~scope ~owned llsc;
        owned
    | Zero_out tn ->
        ban (wrote "Zero_out" tn);
        owned
    | Set { tn; llsc; _ } ->
        ban (wrote "Set" tn);
        scalar ~scope ~owned llsc;
        owned
    | Set_dynamic { tn; dyn_value = v, _; llsc; _ } ->
        ban (wrote "Set_dynamic" tn);
        scalar ~scope ~owned v;
        scalar ~scope ~owned llsc;
        owned
    | Set_from_vec { tn; arg = a, _; _ } ->
        ban (wrote "Set_from_vec" tn);
        scalar ~scope ~owned a;
        owned
    | Tile_mma { d = d_tn, _; fallback; _ } ->
        ban (wrote "Tile_mma" d_tn);
        ignore (proc ~scope ~owned fallback : scope_id list);
        owned
    (* Neither is scope-local state, and neither can be placed by the hoisting rules: a barrier is a
       synchronization effect, and a staged callback emits code this walk cannot see. *)
    | Workgroup_barrier ->
        ban (fun () -> "a Workgroup_barrier, a synchronization effect,");
        owned
    | Staged_compilation _ ->
        ban (fun () -> "a Staged_compilation, whose callback emits code that cannot be inspected,");
        owned
    | Noop | Comment _ -> owned
  and scalar ~scope ~owned (llsc : scalar_t) : unit =
    match llsc with
    (* A nested body starts from its own id alone: it owns neither its parent's local nor a
       sibling's, so it cannot make their emission order observable. *)
    | Local_scope { id; body; _ } ->
        ignore (proc ~scope:(Some id) ~owned:[ id ] body : scope_id list)
    | Get_dynamic { dyn_value = v, _; _ } -> scalar ~scope ~owned v
    | Ternop (_, (s1, _), (s2, _), (s3, _)) ->
        scalar ~scope ~owned s1;
        scalar ~scope ~owned s2;
        scalar ~scope ~owned s3
    | Binop (_, (s1, _), (s2, _)) ->
        scalar ~scope ~owned s1;
        scalar ~scope ~owned s2
    | Unop (_, (s, _)) -> scalar ~scope ~owned s
    | Round_read (r, _) -> scalar ~scope ~owned (scalar_of_read r)
    | Get_local _ | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ -> ()
  in
  match
    match root with
    | `Proc llc -> ignore (proc ~scope:None ~owned:[] llc : scope_id list)
    | `Scalar llsc -> scalar ~scope:None ~owned:[] llsc
  with
  | () -> None
  | exception Impure_scope msg -> Some msg

let scope_purity_violation (llc : t) : string option = scope_purity_violation_gen (`Proc llc)

(** The scalar form: pass a [Local_scope] to ask whether ITS body is pure — [scope_purity_violation]
    on a bare body would walk it with no enclosing scope and find nothing. *)
let scope_purity_violation_scalar (llsc : scalar_t) : string option =
  scope_purity_violation_gen (`Scalar llsc)

let validate_scope_bodies (llc : t) : unit =
  Option.iter (scope_purity_violation llc) ~f:(fun msg ->
      invalid_arg ("Low_level.validate_scope_bodies: " ^ msg))

let local_reads (llc : t) : int list =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Visit;
    }
  in
  let scalar _ reads = function
    | Get_local id -> Continue (id.scope_id :: reads)
    | _ -> Continue reads
  in
  fold ~policy ~hooks:{ (hooks ()) with scalar } ~init:[] llc
  |> List.dedup_and_sort ~compare:Int.compare

(* gh-ocannl-2213: the order a statement's scope definitions are emitted in, shared by the renderer
   ([C_syntax.pp_local_defs] renders {!Scope_order.plan}) and by [Access_fold]'s [Emitted] mode
   ({!Scope_order.emission}). See the interface. *)
module Scope_order = struct
  type key =
    | Select of { cond : scalar_t; prec : Ops.prec; unconverted : bool }
    | Gate of { op : Ops.binop; prec : Ops.prec; first : scalar_t; first_prec : Ops.prec }

  (* Structural, but a float constant by its bits: [0.0] and [-0.0] compare equal as floats yet can
     decide a condition differently ([x / -0.0 > 0]), so they are different conditions (Codex review
     of the gh-ocannl-2213 PR). A key holds no [Local_scope] ({!arms}' and {!gate}'s [cond_defs]
     rule), so a leaf without a nested expression compares as {!equal_scalar_t} does. *)
  let rec equal_cond ~comp_prec ~eval (a : scalar_t) (b : scalar_t) =
    (* An operator's operands as [C_syntax.pp_scalar_op_at] renders them: at the precisions
       {!operand_eval_precisions} gives after [comp_prec] normalizes storage annotations, so an
       annotation overridden by a homogeneous operator or widened by the backend does not tell
       conditions apart (gh-ocannl-2241). [Round_prec] deliberately retains its exact target below.
       Projections use {!Ops.binop_conditionality}, as [Access_fold]'s discarded-operand policy
       does, and compare only the rendered operand at [eval], ignoring both annotations. *)
    let args op xs ys =
      let ps =
        operand_eval_precisions ~eval op
          (Array.of_list (List.map xs ~f:(fun (_, p) -> comp_prec p)))
      in
      let qs =
        operand_eval_precisions ~eval op
          (Array.of_list (List.map ys ~f:(fun (_, p) -> comp_prec p)))
      in
      Array.for_all2_exn ps qs ~f:Ops.equal_prec
      && List.for_alli xs ~f:(fun k (x, _) ->
          equal_cond ~comp_prec ~eval:ps.(k) x (fst (List.nth_exn ys k)))
    in
    match (a, b) with
    | Constant x, Constant y -> Int64.equal (Int64.bits_of_float x) (Int64.bits_of_float y)
    | Round_read (r1, p), Round_read (r2, q) ->
        Ops.equal_prec p q && equal_cond ~comp_prec ~eval:p (scalar_of_read r1) (scalar_of_read r2)
    | Unop (o, x), Unop (o', y) -> Ops.equal_unop o o' && args (Ops.Unop o) [ x ] [ y ]
    | Binop (o, x1, x2), Binop (o', y1, y2) -> (
        Ops.equal_binop o o'
        &&
        match Ops.binop_conditionality o with
        | Only_first -> equal_cond ~comp_prec ~eval (fst x1) (fst y1)
        | Only_second -> equal_cond ~comp_prec ~eval (fst x2) (fst y2)
        | Both_operands | Gated_second -> args (Ops.Binop o) [ x1; x2 ] [ y1; y2 ])
    | Ternop (o, x1, x2, x3), Ternop (o', y1, y2, y3) ->
        Ops.equal_ternop o o' && args (Ops.Ternop o) [ x1; x2; x3 ] [ y1; y2; y3 ]
    | Get_dynamic x, Get_dynamic y ->
        Ops.equal_prec (snd x.dyn_value) (snd y.dyn_value)
        && equal_cond ~comp_prec ~eval:(snd x.dyn_value) (fst x.dyn_value) (fst y.dyn_value)
        && equal_scalar_t
             (Get_dynamic { x with dyn_value = (Constant 0., snd x.dyn_value) })
             (Get_dynamic { y with dyn_value = (Constant 0., snd x.dyn_value) })
    | _ -> equal_scalar_t a b

  let equal_key ?(comp_prec = Fn.id) a b =
    match (a, b) with
    | Select a, Select b ->
        Ops.equal_prec a.prec b.prec
        && Bool.equal a.unconverted b.unconverted
        && equal_cond ~comp_prec ~eval:a.prec a.cond b.cond
    | Gate a, Gate b ->
        Ops.equal_binop a.op b.op && Ops.equal_prec a.prec b.prec
        && Ops.equal_prec a.first_prec b.first_prec
        && equal_cond ~comp_prec ~eval:a.first_prec a.first b.first
    | Select _, Gate _ | Gate _, Select _ -> false

  type 'p lit = { key : key; holds : bool; anywhere : bool; payload : 'p }
  type ('p, 'd) entry = { scope : int; guard : 'p lit list; def : 'd option }

  let same_cond x y = equal_key x.key y.key

  (* [same]: whether two literals test one condition, polarity aside -- {!same_cond} by default; the
     renderer passes its own (see {!plan}). *)
  let equal_lit ?(same = same_cond) x y = same x y && Bool.equal x.holds y.holds
  let equal_guard ~same a b = List.equal (equal_lit ~same) a b

  let equal_paths ~same a b =
    List.length a = List.length b
    && List.for_all a ~f:(fun p -> List.mem b p ~equal:(equal_guard ~same))

  (* The conditions a definition runs under, as a disjunction of [paths] (each a conjunction,
     outermost first), simplified: a path another one is a prefix of is absorbed, and two paths
     differing only in their last condition's polarity merge into their common prefix. [[[]]] is
     unconditional. *)
  let rec normalize_guards ~same paths =
    let equal_guard = equal_guard ~same in
    let paths =
      List.fold paths ~init:[] ~f:(fun acc p ->
          if List.mem acc p ~equal:equal_guard then acc else acc @ [ p ])
    in
    let rec is_prefix a b =
      match (a, b) with
      | [], _ -> true
      | x :: a, y :: b -> equal_lit ~same x y && is_prefix a b
      | _, [] -> false
    in
    let absorbed =
      List.filter paths ~f:(fun p ->
          not (List.exists paths ~f:(fun q -> (not (equal_guard p q)) && is_prefix q p)))
    in
    let complementary p q =
      match (List.rev p, List.rev q) with
      | x :: rp, y :: rq -> same x y && Bool.equal x.holds (not y.holds) && equal_guard rp rq
      | _ -> false
    in
    match
      List.find_map absorbed ~f:(fun p ->
          Option.map (List.find absorbed ~f:(complementary p)) ~f:(fun q -> (p, q)))
    with
    | None -> absorbed
    | Some (p, q) ->
        let prefix = List.drop_last_exn p in
        normalize_guards ~same
          (prefix :: List.filter absorbed ~f:(fun r -> not (equal_guard r p || equal_guard r q)))

  let rec evaluable_anywhere (s : scalar_t) =
    match s with
    | Get _ | Get_dynamic _ | Get_merge_buffer _ | Get_local _ | Local_scope _
    | Binop ((Ops.Div | Ops.Mod), _, _) ->
        false
    | _ -> not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non evaluable_anywhere) s)

  let only_anywhere entries =
    List.map entries ~f:(fun d -> { d with guard = List.filter d.guard ~f:(fun l -> l.anywhere) })

  let arms ~key ~payload ~(v1 : scalar_t) ~cond_defs d_then d_else =
    if List.is_empty d_then && List.is_empty d_else then []
    else if not (List.is_empty cond_defs) then only_anywhere (d_then @ d_else)
    else
      let anywhere = evaluable_anywhere v1 in
      let under holds =
        List.map ~f:(fun d -> { d with guard = { key; holds; anywhere; payload } :: d.guard })
      in
      under true d_then @ under false d_else

  let gate ~key ~payload ~(v1 : scalar_t) ~cond_defs d2 =
    if not (List.exists d2 ~f:(fun d -> not (List.is_empty d.guard))) then d2
    else if not (List.is_empty cond_defs) then only_anywhere d2
    else
      let lit = { key; holds = true; anywhere = evaluable_anywhere v1; payload = payload () } in
      List.map d2 ~f:(fun d ->
          if List.is_empty d.guard then d else { d with guard = lit :: d.guard })

  type ('p, 'd) plan = {
    unconditional : (int * 'd) list;
    conditional : (int * 'd) list;
    groups : ('p lit list list * (int * 'd) list) list;
  }

  let plan ?(same = same_cond) ~(reads : 'd -> int list) (entries : ('p, 'd) entry list) :
      ('p, 'd) plan =
    let normalize_guards = normalize_guards ~same and equal_paths = equal_paths ~same in
    let defs = List.filter_map entries ~f:(fun d -> Option.map d.def ~f:(fun s -> (d.scope, s))) in
    let sorted = List.dedup_and_sort defs ~compare:(fun (a, _) (b, _) -> Int.compare a b) in
    let by_scope = Hashtbl.create (module Int) in
    List.iter sorted ~f:(fun (scope, def) -> Hashtbl.set by_scope ~key:scope ~data:def);
    (* Each definition's conditions, a disjunction ({!normalize_guards}). *)
    let guards = Hashtbl.create (module Int) in
    List.iter entries ~f:(fun d ->
        if Hashtbl.mem by_scope d.scope then Hashtbl.add_multi guards ~key:d.scope ~data:d.guard);
    Hashtbl.map_inplace guards ~f:normalize_guards;
    let changed = ref true in
    while !changed do
      changed := false;
      List.iter sorted ~f:(fun (scope, def) ->
          let g = Hashtbl.find_exn guards scope in
          List.iter (reads def) ~f:(fun r ->
              match Hashtbl.find guards r with
              | Some gr when r <> scope ->
                  let gr' = normalize_guards (gr @ g) in
                  if not (equal_paths gr gr') then (
                    Hashtbl.set guards ~key:r ~data:gr';
                    changed := true)
              | _ -> ()))
    done;
    let unconditional, conditional =
      List.partition_tf sorted ~f:(fun (s, _) ->
          match Hashtbl.find_exn guards s with [ [] ] -> true | _ -> false)
    in
    (* The definitions [group], in ascending scope id except that one follows the sibling
       definitions of [group] its body reads (gh-ocannl-1895). *)
    let ordered group =
      let in_group = Hash_set.of_list (module Int) (List.map group ~f:fst) in
      let emitted = Hash_set.create (module Int) in
      let rec emit acc (scope, def) =
        if Hash_set.mem emitted scope then acc
        else (
          Hash_set.add emitted scope;
          let siblings =
            List.filter_map (reads def) ~f:(fun r ->
                if Hash_set.mem in_group r then
                  Option.map (Hashtbl.find by_scope r) ~f:(fun d -> (r, d))
                else None)
          in
          (scope, def) :: List.fold siblings ~init:acc ~f:emit)
      in
      List.rev (List.fold group ~init:[] ~f:emit)
    in
    (* The conditional definitions in one dependency order across all their conditions, and
       consecutive ones under the same conditions in one group. *)
    let groups =
      List.fold (ordered conditional) ~init:[] ~f:(fun acc (scope, def) ->
          let paths = Hashtbl.find_exn guards scope in
          match acc with
          | (paths', defs) :: rest when equal_paths paths paths' ->
              (paths', (scope, def) :: defs) :: rest
          | _ -> (paths, [ (scope, def) ]) :: acc)
      |> List.rev_map ~f:(fun (paths, defs) -> (paths, List.rev defs))
    in
    { unconditional = ordered unconditional; conditional; groups }

  let order (p : _ plan) : (int * Access_fold.placement) list =
    List.map p.unconditional ~f:(fun (s, _) -> (s, Access_fold.Unconditional))
    @ List.concat_mapi p.groups ~f:(fun i (_, defs) ->
        List.map defs ~f:(fun (s, _) -> (s, Access_fold.Conditional i)))

  let same_plan ?(same_a = same_cond) ?(same_b = same_cond) (a : ('p, 'd) plan) (b : ('q, 'e) plan)
      =
    (* The groups' literals, position by position: the same shape and polarities, and one condition
       on one side exactly where it is one condition on the other. *)
    let lits groups = List.concat_map groups ~f:(fun (paths, _) -> List.concat paths) in
    let shape groups =
      List.map groups ~f:(fun (paths, _) -> List.map paths ~f:(List.map ~f:(fun l -> l.holds)))
    in
    let la = lits a.groups and lb = lits b.groups in
    List.equal (fun (x, px) (y, py) -> x = y && Poly.equal px py) (order a) (order b)
    && List.equal Int.equal (List.map a.conditional ~f:fst) (List.map b.conditional ~f:fst)
    && Poly.equal (shape a.groups) (shape b.groups)
    && List.for_all2_exn la lb ~f:(fun x y ->
        List.for_all2_exn la lb ~f:(fun x' y' -> Bool.equal (same_a x x') (same_b y y')))

  type oracle = {
    short_circuits : prec:Ops.prec -> scalar_t -> bool;
    comp_prec : Ops.prec -> Ops.prec;
    int_math_prec : Ops.prec;
    root_precs : t -> Ops.prec list;
  }

  let is_op : scalar_t -> bool = function Unop _ | Binop _ | Ternop _ -> true | _ -> false

  (* The renderer's entries of [s] rendered at [prec]: [C_syntax.pp_scalar]'s descent, its operator
     arms ([pp_scalar_op_at], and [integer_op] at an integer compute precision) followed operand by
     operand, with their precisions and their short-circuit decisions. *)
  let rec entries o prec (s : scalar_t) : (unit, int list Lazy.t) entry list =
    match s with
    | Local_scope { id; body; _ } ->
        [ { scope = id.scope_id; guard = []; def = Some (lazy (local_reads body)) } ]
    | Get_local id -> [ { scope = id.scope_id; guard = []; def = None } ]
    | Get_dynamic { dyn_value = iv, iprec; _ } -> entries o iprec iv
    | Round_read (r, t) -> entries o t (scalar_of_read r)
    | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ -> []
    | Unop _ | Binop _ | Ternop _ ->
        if Ops.is_integer prec then integer_op o prec s else op_at o prec s

  and op_at o prec s =
    let cp = o.comp_prec in
    match s with
    | Ternop (op, (v1, p1), (v2, p2), (v3, p3)) ->
        let ps = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| cp p1; cp p2; cp p3 |] in
        let d1 = entries o ps.(0) v1 in
        let d2 = entries o ps.(1) v2 in
        let d3 = entries o ps.(2) v3 in
        if Ops.equal_ternop op Ops.Where && o.short_circuits ~prec s then
          d1
          @ arms
              ~key:(Select { cond = v1; prec = ps.(0); unconverted = false })
              ~payload:() ~v1 ~cond_defs:d1 d2 d3
        else List.concat [ d1; d2; d3 ]
    | Binop (Ops.ToPowOf, (base, _), (Constant exponent, _))
      when Ops.is_float prec && Float.is_finite exponent && Float.is_integer exponent ->
        entries o prec base
    | Binop (op, (v1, p1), (v2, p2)) -> (
        match Ops.binop_conditionality op with
        | Ops.Only_first -> entries o prec v1
        | Ops.Only_second -> entries o prec v2
        | Ops.Both_operands | Ops.Gated_second -> (
            let ps = operand_eval_precisions ~eval:prec (Ops.Binop op) [| cp p1; cp p2 |] in
            let d1 = entries o ps.(0) v1 in
            let d2 = entries o ps.(1) v2 in
            let blended =
              match op with
              | Ops.Relu_gate | Ops.Satur01_gate -> not (o.short_circuits ~prec s)
              | _ -> false
            in
            match Ops.binop_conditionality op with
            | Ops.Gated_second when not blended ->
                d1
                @ gate
                    ~key:(Gate { op; prec; first = v1; first_prec = ps.(0) })
                    ~payload:(fun () -> ())
                    ~v1 ~cond_defs:d1 d2
            | _ -> d1 @ d2))
    | Unop (op, (v, vp)) ->
        let ps = operand_eval_precisions ~eval:prec (Ops.Unop op) [| cp vp |] in
        entries o ps.(0) v
    | _ -> invalid_arg "Low_level.Scope_order.entries: not an operator node"

  and integer_op o p s =
    let fv = float_valued in
    let sub v = if is_op v then integer_op o p v else entries o p v in
    let table () = op_at o p s in
    match s with
    | Unop (op, (v, _)) -> (
        match Ops.unop_integer_valuation op with
        | Real_valued -> sub v
        | (Follows_operands | Truth) when fv v -> sub v
        | Follows_operands | Truth | Integer_only | Projection | Integer_table -> table ())
    | Binop (op, (v1, _), (v2, _)) -> (
        let any = fv v1 || fv v2 in
        let both ~at =
          let d1 = sub v1 in
          let d2 = sub v2 in
          match Ops.binop_conditionality op with
          | Ops.Gated_second ->
              d1
              @ gate
                  ~key:(Gate { op; prec = at; first = v1; first_prec = p })
                  ~payload:(fun () -> ())
                  ~v1 ~cond_defs:d1 d2
          | Ops.Both_operands | Ops.Only_first | Ops.Only_second -> d1 @ d2
        in
        match Ops.binop_integer_valuation op with
        | Real_valued -> both ~at:o.int_math_prec
        | (Follows_operands | Truth) when any -> both ~at:o.int_math_prec
        | Integer_only when any -> both ~at:p
        | Projection -> (
            match Ops.binop_conditionality op with
            | Ops.Only_first -> sub v1
            | Ops.Only_second -> sub v2
            | Ops.Both_operands | Ops.Gated_second -> table ())
        | Follows_operands | Truth | Integer_only | Integer_table -> table ())
    | Ternop (op, (v1, v1_prec), (v2, _), (v3, _)) -> (
        match (Ops.ternop_integer_valuation op, op) with
        | Follows_operands, Ops.Where ->
            let v1_prec = o.comp_prec v1_prec in
            let d1 =
              if Ops.is_integer v1_prec && is_op v1 then integer_op o v1_prec v1
              else entries o v1_prec v1
            in
            let d2 = sub v2 in
            let d3 = sub v3 in
            d1
            @ arms
                ~key:
                  (Select
                     {
                       cond = v1;
                       prec = v1_prec;
                       unconverted = Ops.is_integer v1_prec && is_op v1 && fv v1;
                     })
                ~payload:() ~v1 ~cond_defs:d1 d2 d3
        | Follows_operands, _ when fv v1 || fv v2 || fv v3 -> List.concat [ sub v1; sub v2; sub v3 ]
        | (Real_valued | Follows_operands | Truth | Integer_only | Projection | Integer_table), _ ->
            table ())
    | _ -> invalid_arg "Low_level.Scope_order.entries: not an operator node"

  let statement_entries o (roots : (Ops.prec * scalar_t) list) =
    List.concat_map roots ~f:(fun (prec, s) -> entries o prec s)

  let derived_plan o roots =
    plan
      ~same:(fun x y -> equal_key ~comp_prec:o.comp_prec x.key y.key)
      ~reads:Lazy.force (statement_entries o roots)

  let emission o : Access_fold.emission =
    {
      order =
        (fun unit roots ->
          let precs = o.root_precs unit in
          if List.length precs <> List.length roots then
            invalid_arg
              "Low_level.Scope_order.emission: the oracle's root precisions do not match the \
               statement's scalars";
          order (derived_plan o (List.zip_exn precs roots)));
    }
end

type binder_position = {
  bp_blocks : int list;
  bp_loops : Access_fold.binder list;
  bp_guards : scalar_arg list;
  bp_scopes : scope_id list;
  bp_order : int;
}

type scope_binder_entry = {
  sb_scopes : scope_id list;
  sb_blocks : int list;
  sb_owner : (scope_id * scope_mint) option;
}

type lexical_binder_entry = { lb_pos : binder_position; lb_desc : string }

type local_access_entry = {
  la_what : string;
  la_id : scope_id;
  la_scope : (scope_id * scope_mint) option;
  la_pos : binder_position;
}

type collected_local_binders = {
  clb_bound : Hash_set.M(Scope_id).t;
  clb_scope_binders : (scope_id, scope_binder_entry list) Hashtbl.t;
  clb_lexical : (scope_id, lexical_binder_entry list) Hashtbl.t;
  clb_accesses : local_access_entry list;
}

(* A statement containing scalar definitions renders them in a block shared by its operands. Do not
   give each Local_scope its own block: sibling definitions can read each other's locals. *)
let opens_lexical_block = function
  | For_loop _ | Scan_loop _ | If _ | Tile_mma _ | Set _ | Set_local _ | Set_dynamic _
  | Set_from_vec _ ->
      true
  | Seq _ | Declare_local _ | Noop | Comment _ | Staged_compilation _ | Zero_out _
  | Workgroup_barrier ->
      false

let rec has_guard_tail guards ~tail =
  phys_equal guards tail || match guards with [] -> false | _ :: rest -> has_guard_tail rest ~tail

(* Pass 1 of {!unbound_local_violation}: walks [llc] under [Access_fold] to collect every
   [Local_scope], [Declare_local] and [Scan_loop] binder together with every [Get_local] /
   [Set_local] access in program order. *)
let collect_local_binders_and_accesses ?emission (llc : t) : collected_local_binders =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = (match emission with Some e -> Emitted e | None -> Visit);
      guards = Track;
      (* Initializer definitions live in the synthetic Set_local's block. *)
      scan_implicit = Visit;
    }
  in
  let bound = Hash_set.create (module Scope_id) in
  (* gh-ocannl-2258: each [Local_scope] binder's enclosing bodies, innermost first, the statement
     blocks it renders in (gh-ocannl-2743), and the innermost body's mint, for the diagnostic. *)
  let scope_binders = Hashtbl.create (module Scope_id) in
  let lexical = Hashtbl.create (module Scope_id) in
  let blocks = ref [] and next_block = ref 0 in
  (* Body declarations cannot be seen by a scan's inits or a guard's condition, even when those
     headers contain loops/guards of their own. Keep the enclosing binders, not their depths. Guard
     lists share their tails in Access_fold: physical ancestry distinguishes separate guards even
     when they test the very same scalar. *)
  (* Innermost first: the scopes whose bodies enclose the walk's position. *)
  let enclosing = ref [] in
  (* The walk's order, shared by binders and accesses (gh-ocannl-2100). *)
  let next_order = ref 0 in
  let order () =
    Int.incr next_order;
    !next_order
  in
  let position ctx : binder_position =
    {
      bp_blocks = !blocks;
      bp_loops = ctx.loops;
      bp_guards = ctx.guards;
      bp_scopes = List.map !enclosing ~f:fst;
      bp_order = order ();
    }
  in
  (* Innermost first: every loop, scan and guard statement the walk is inside, whether at its body
     or at its header. [bind] keeps the ones whose body encloses the binder -- its [ctx] lists those
     -- which recovers the nesting order the separate [ctx.loops] and [ctx.guards] lists lose. *)
  let nest = ref [] in
  let bind ctx ~by id =
    Hash_set.add bound id;
    let in_body = function
      | `Loop s | `Scan s ->
          List.exists ctx.loops ~f:(fun (b : binder) -> Indexing.equal_symbol b.index s)
      | `Guard cond -> List.exists ctx.guards ~f:(phys_equal cond)
    in
    let body = function
      | `Loop _ -> "a loop body"
      | `Scan _ -> "a scan body"
      | `Guard _ -> "a guard body"
    in
    let where =
      match List.filter !nest ~f:in_body with
      | [] when ctx.scope_depth > 0 -> "in a Local_scope body"
      | [] -> "at statement level"
      | bodies -> "in " ^ String.concat ~sep:" inside " (List.map bodies ~f:body)
    in
    Hashtbl.add_multi lexical ~key:id ~data:{ lb_pos = position ctx; lb_desc = by ^ " " ^ where }
  in
  let accesses = ref [] in
  let access ctx la_what la_id =
    accesses :=
      { la_what; la_id; la_scope = List.hd !enclosing; la_pos = position ctx } :: !accesses
  in
  let statement ctx () stmt =
    if opens_lexical_block stmt then (
      Int.incr next_block;
      blocks := !next_block :: !blocks);
    match stmt with
    | Declare_local { id; _ } ->
        bind ctx ~by:"Declare_local" id;
        Continue ()
    | Scan_loop { carried; index; _ } ->
        List.iter carried ~f:(fun c ->
            bind ctx ~by:"Scan_loop carried pair" c.prev;
            bind ctx ~by:"Scan_loop carried pair" c.next);
        nest := `Scan index :: !nest;
        Continue ()
    | For_loop { index; _ } ->
        nest := `Loop index :: !nest;
        Continue ()
    | If { cond; _ } ->
        nest := `Guard cond :: !nest;
        Continue ()
    | Set_local (id, _) when Option.is_none emission ->
        access ctx "Set_local" id;
        Continue ()
    | _ -> Continue ()
  in
  let after_statement ctx () stmt =
    (* Under [Emitted], the target is named where it renders: after the definitions hoisted from its
       value, which the walk has just visited, inside the statement's block. *)
    (match stmt with
    | Set_local (id, _) when Option.is_some emission -> access ctx "Set_local" id
    | _ -> ());
    if opens_lexical_block stmt then blocks := List.tl_exn !blocks;
    match stmt with For_loop _ | Scan_loop _ | If _ -> nest := List.tl_exn !nest | _ -> ()
  in
  (* gh-ocannl-2213: under [Emitted], the definitions of one conditional group render in the block
     of its [if], one per group of the statement whose block is innermost. *)
  let group_blocks = Hashtbl.Poly.create () in
  let opens_group_block ctx =
    match ctx.placement with
    | Some (Conditional g) when Option.is_some emission -> Some g
    | Some (Conditional _ | Unconditional) | None -> None
  in
  let scalar ctx () = function
    | Local_scope { id; mint; _ } ->
        Hash_set.add bound id;
        (* The blocks before a conditional group's: the group's [if] is what the definition renders
           in, not what declares it to the statement's other readers. *)
        Hashtbl.add_multi scope_binders ~key:id
          ~data:
            {
              sb_scopes = List.map !enclosing ~f:fst;
              sb_blocks = !blocks;
              sb_owner = List.hd !enclosing;
            };
        (* Only at the node's definition position: [Emitted] shows it to no other. *)
        Option.iter (opens_group_block ctx) ~f:(fun g ->
            let key = (List.hd !blocks, g) in
            let block =
              Hashtbl.find_or_add group_blocks key ~default:(fun () ->
                  Int.incr next_block;
                  !next_block)
            in
            blocks := block :: !blocks);
        enclosing := (id, mint) :: !enclosing;
        Continue ()
    | Get_local id ->
        access ctx "Get_local" id;
        Continue ()
    | _ -> Continue ()
  in
  let after_scalar ctx () = function
    | Local_scope _ ->
        enclosing := List.tl_exn !enclosing;
        if Option.is_some (opens_group_block ctx) then blocks := List.tl_exn !blocks
    | _ -> ()
  in
  fold ~policy
    ~hooks:{ (hooks ()) with statement; after_statement; scalar; after_scalar }
    ~init:() llc;
  {
    clb_bound = bound;
    clb_scope_binders = scope_binders;
    clb_lexical = lexical;
    clb_accesses = List.rev !accesses;
  }

(* Pass 2 of {!unbound_local_violation}: judges each collected access in program order against the
   collected binders and formats the first stranded-access violation. *)
let judge_unbound_local_accesses ?emission (collected : collected_local_binders) : string option =
  let local (id : scope_id) =
    Stdlib.Format.asprintf "%s%a" (scope_local_prefix id.scope_id) Tn.Debug_name.pp
      (Tn.debug_name id.tn)
  in
  List.find_map collected.clb_accesses
    ~f:(fun { la_what = what; la_id = id; la_scope = scope; la_pos } ->
      let declarations = Hashtbl.find_multi collected.clb_lexical id in
      let in_scope { lb_pos; _ } =
        List.is_suffix la_pos.bp_blocks ~suffix:lb_pos.bp_blocks ~equal:Int.equal
        && List.is_suffix la_pos.bp_loops ~suffix:lb_pos.bp_loops
             ~equal:(fun (a : Access_fold.binder) (b : Access_fold.binder) ->
               Indexing.equal_symbol a.index b.index)
        && has_guard_tail la_pos.bp_guards ~tail:lb_pos.bp_guards
      in
      (* gh-ocannl-2100: a declaration in a hoisted definition the access is outside of renders
         ahead of the access's statement whatever the walk's order, so only the others are
         ordered. *)
      let precedes { lb_pos; _ } =
        lb_pos.bp_order < la_pos.bp_order
        || Option.is_none emission
           && not (List.is_suffix la_pos.bp_scopes ~suffix:lb_pos.bp_scopes ~equal:equal_scope_id)
      in
      (* gh-ocannl-2258: a [Local_scope]'s definition renders inside the C block of every body
         enclosing it, and of its statement (gh-ocannl-2743), wherever [pp_local_defs] orders it, so
         it serves only an access those enclose too: containment, never order (gh-ocannl-584).
         Judged on the tree that renders, under [emission]: before [C_syntax.collapse_exact_scopes],
         a single-assignment scope's body still encloses definitions that render where the scope
         stands. *)
      let scopes = Hashtbl.find_multi collected.clb_scope_binders id in
      let in_bodies binder =
        List.is_suffix la_pos.bp_scopes ~suffix:binder.sb_scopes ~equal:equal_scope_id
      in
      let contains binder =
        in_bodies binder
        && List.is_suffix la_pos.bp_blocks ~suffix:binder.sb_blocks ~equal:Int.equal
      in
      let visible =
        (if Option.is_some emission then List.exists scopes ~f:contains
         else not (List.is_empty scopes))
        || List.exists declarations ~f:(fun d -> in_scope d && precedes d)
      in
      let found () = String.concat ~sep:"; " (List.map declarations ~f:(fun d -> d.lb_desc)) in
      if visible then None
      else
        let where =
          match scope with
          | None -> "at statement level"
          | Some (s, mint) ->
              "inside the body of local scope " ^ local s ^ " ("
              ^ Sexp.to_string (sexp_of_scope_mint mint)
              ^ ")"
        in
        let near =
          Hash_set.find collected.clb_bound ~f:(fun b -> b.scope_id = id.scope_id)
          |> Option.value_map ~default:"" ~f:(fun b ->
              "; " ^ local b ^ " shares its integer but names another node, a different local")
        in
        let body_of binder =
          let body =
            Option.map binder.sb_owner ~f:(fun (s, mint) ->
                "the body of local scope " ^ local s ^ " ("
                ^ Sexp.to_string (sexp_of_scope_mint mint)
                ^ ")")
          in
          match (in_bodies binder, body) with
          | true, None -> "in another statement"
          | true, Some body -> "in another statement of " ^ body
          | false, Some body -> "inside " ^ body
          | false, None -> "at statement level"
        in
        if List.is_empty declarations && not (List.is_empty scopes) then
          Some
            ("a " ^ what ^ " of " ^ local id ^ " " ^ where ^ " accesses a local defined only "
            ^ String.concat ~sep:"; " (List.map scopes ~f:body_of)
            ^ ": a Local_scope's definition is visible only to its statement and the bodies \
               enclosing it, and renders inside their C blocks, so the backend compiler would \
               report an undeclared identifier "
            ^ if List.exists scopes ~f:in_bodies then "(gh-ocannl-2743)" else "(gh-ocannl-2258)")
        else if List.exists declarations ~f:in_scope then
          Some
            ("a " ^ what ^ " of " ^ local id ^ " " ^ where
           ^ " accesses a local ahead of its declaration: the binder in scope of it renders after \
              it; found binder: " ^ found () ^ " (gh-ocannl-2100)")
        else if Hash_set.mem collected.clb_bound id then
          Some
            ("a " ^ what ^ " of " ^ local id ^ " " ^ where
           ^ " accesses a local outside its lexical scope; found binder: " ^ found ()
           ^ " (gh-ocannl-2050)")
        else
          Some
            ("a " ^ what ^ " of " ^ local id ^ " " ^ where
           ^ " names a local the routine never binds: no Local_scope, Declare_local or Scan_loop \
              carried pair declares it" ^ near
           ^ " -- the pass that removed or renamed its binder left this access behind \
              (gh-ocannl-1973)"))

(** gh-ocannl-1973: every scope local the rendered code reads or writes has a binder somewhere in
    the routine -- a [Local_scope] of that id, a [Declare_local], or a [Scan_loop]'s carried pair. A
    local without one renders as an identifier nothing declares, which reaches the user as the
    backend compiler's "undeclared identifier" on a kernel they did not write.

    [Declare_local] and scan-carried locals additionally require lexical visibility
    (gh-ocannl-2050). Their enclosing statement blocks must enclose the access too. Under
    [emission], on the tree that renders, a [Local_scope] definition is held to containment only
    (gh-ocannl-2258): the scope bodies enclosing it, and the statement rendering it
    (gh-ocannl-2743), must enclose the access, since the renderer declares it inside each of their C
    blocks however it orders it -- an [If]'s condition renders in the block enclosing its body, a
    scan's initializer in its own [Set_local]'s block, closed ahead of the loop; without [emission],
    to existence only, since a single-assignment scope the collapse turns into an expression no
    longer encloses anything, and its definitions then render in an outer statement. Never to order:
    [C_syntax.pp_local_defs] orders those definitions, and replicating that order here caused false
    rejections (gh-ocannl-584). Within one statement's block, any definition of the id serves.

    A visible explicit declaration must also precede the access in rendering order (gh-ocannl-2100):
    C declares a [Declare_local] where it stands, so a read or write ahead of it in the same block
    names an identifier not yet declared. Given the backend's [emission] (gh-ocannl-2213, as
    [C_syntax.compile_proc] passes it), the walk is [Access_fold]'s [Emitted] one, whose order is
    the rendering's across hoisted definitions too, so precedence is plain walk order, and a
    conditional definition's body is a block of its own (its [if]'s, shared by its group). Without
    it the walk is in operand order, where a declaration inside a [Local_scope] body that does not
    enclose the access renders with that definition, ahead of the statement, wherever the walk met
    it, so it keeps the visibility-only rule. This is still not a definite-initialization check.

    Both sides follow the rendering: a projection's discarded operand is skipped, since
    [C_syntax.pp_scalar] never renders it -- a read there strands nothing, and a binder there
    declares nothing. Identity is the whole {!scope_id}, as in {!scope_purity_violation}: codegen
    spells a local from both the integer and the node, so a binder sharing only the integer is a
    different C variable. A [Staged_compilation] callback's text is not inspected; IR locals are
    bound by IR constructs. *)
let unbound_local_violation ?emission (llc : t) : string option =
  llc |> collect_local_binders_and_accesses ?emission |> judge_unbound_local_accesses ?emission

let validate_local_binders ?(site = "Low_level.validate_local_binders") ?emission (llc : t) : unit =
  Option.iter (unbound_local_violation ?emission llc) ~f:(fun msg ->
      invalid_arg (site ^ ": " ^ msg))

let exact_index_interval ienv (idx : Indexing.axis_index) =
  match idx with
  | Indexing.Sub_axis | Concat _ -> None
  | Fixed_idx _ | Iterator _ | Affine _ ->
      let iv = interval_of_index ienv idx in
      if iv.Interval.exact && iv.integral && Float.is_finite iv.lo && Float.is_finite iv.hi then
        Some (Float.to_int iv.lo, Float.to_int iv.hi)
      else None

(* The first axis a read provably leaves, as a description. *)
let out_of_range_read env tn idcs =
  match Lazy.force tn.Tn.dims with
  | exception _ -> None
  | dims when Indexing.Dims.length dims <> Indexing.Index_vec.length idcs -> None
  | dims ->
      (* Buffer coordinates: lowering has already shifted a padded node's semantic index by its left
         margin ([Assignments]' [apply_padding_offset]), so the margins are in range. A component
         after a run of [Sub_axis] is a flattened index over the run's extents and its own
         ([Indexing.Sub_axis]). *)
      let extent k =
        let rec run j acc =
          if j >= 0 && Indexing.equal_axis_index (Indexing.Index_vec.get idcs j) Sub_axis then
            run (j - 1) (Indexing.Dims.get dims j * acc)
          else acc
        in
        Some (0, run (k - 1) (Indexing.Dims.get dims k) - 1)
      in
      Indexing.Index_vec.find_mapi idcs ~f:(fun k idx ->
          Option.bind
            (Option.both (exact_index_interval env idx) (extent k))
            ~f:(fun ((lo, hi), (first, last)) ->
              if lo < first || hi > last then
                Some
                  (Printf.sprintf
                     "axis %d of its index %s spans [%d, %d] over its loops, outside its extent \
                      [%d, %d]"
                     k
                     (Sexp.to_string ([%sexp_of: Indexing.Index_vec.t] idcs))
                     lo hi first last)
              else None))

(* Kept exhaustive on [scalar_t] alongside the main [unguarded_read_violation] walk so a new index-
   or local-reading scalar forces a guard-protection decision rather than failing open. *)
let rec guard_mentions_index (s : scalar_t) =
  match s with
  | Embed_index _ -> true
  | Get _ | Get_local _ | Get_merge_buffer _ | Local_scope _ | Constant _ | Constant_bits _ -> false
  | Get_dynamic { dyn_value = v, _; _ } -> guard_mentions_index v
  | Round_read (r, _) -> guard_mentions_index (scalar_of_read r)
  | Unop (_, (a, _)) -> guard_mentions_index a
  | Binop (op, (a, _), (b, _)) -> (
      match Ops.binop_conditionality op with
      | Ops.Only_first -> guard_mentions_index a
      | Ops.Only_second -> guard_mentions_index b
      | Ops.Both_operands | Ops.Gated_second -> guard_mentions_index a || guard_mentions_index b)
  | Ternop (_, (a, _), (b, _), (c, _)) ->
      guard_mentions_index a || guard_mentions_index b || guard_mentions_index c

let rec guard_reads_local (s : scalar_t) =
  match s with
  | Local_scope _ | Get_local _ -> true
  | Embed_index _ | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ -> false
  | Get_dynamic { dyn_value = v, _; _ } -> guard_reads_local v
  | Round_read (r, _) -> guard_reads_local (scalar_of_read r)
  | Unop (_, (a, _)) -> guard_reads_local a
  | Binop (op, (a, _), (b, _)) -> (
      match Ops.binop_conditionality op with
      | Ops.Only_first -> guard_reads_local a
      | Ops.Only_second -> guard_reads_local b
      | Ops.Both_operands | Ops.Gated_second -> guard_reads_local a || guard_reads_local b)
  | Ternop (_, (a, _), (b, _), (c, _)) ->
      guard_reads_local a || guard_reads_local b || guard_reads_local c

let is_index_guard c = guard_mentions_index c && not (guard_reads_local c)

(* The locals some [Get_local] reads: a scope one of them names is shared, never collapsed. *)
let collect_read_locals (llc : t) : Hash_set.M(Scope_id).t =
  let read_locals = Hash_set.create (module Scope_id) in
  let rec collect_reads () (s : scalar_t) =
    match s with
    | Get_local id -> Hash_set.add read_locals id
    | Local_scope { body; _ } -> collect_stmt () body
    | Constant _ | Constant_bits _ | Embed_index _ | Get _ | Get_merge_buffer _ -> ()
    | Get_dynamic { dyn_value = v, _; _ } | Unop (_, (v, _)) -> collect_reads () v
    | Round_read (r, _) -> collect_reads () (scalar_of_read r)
    | Binop (_, (a, _), (b, _)) ->
        collect_reads () a;
        collect_reads () b
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        collect_reads () a;
        collect_reads () b;
        collect_reads () c
  and collect_stmt () (code : t) =
    fold_stmt_children ~stmt:collect_stmt ~scalar:collect_reads ~init:() code
  in
  collect_stmt () llc;
  read_locals

(* [inline]: the position's inline reads are protected; [def]: a definition or use here is;
   [anywhere_only]: an enclosing condition of this body reads a local, so a new guard protects
   definitions only if evaluable anywhere; [why]: the constructs around the position that do not
   protect it, innermost first. *)
module Guard_state = struct
  type t = { inline : bool; def : bool; anywhere_only : bool; why : string list }

  let fresh = { inline = false; def = false; anywhere_only = false; why = [] }

  let guarded (st : t) c =
    let def = st.def || (not st.anywhere_only) || Scope_order.evaluable_anywhere c in
    {
      st with
      inline = true;
      def;
      why =
        (if def then st.why
         else
           "under an index guard not evaluable anywhere (a division, a modulo or a memory read), \
            which protects no definition under a condition reading a scope local: the renderer \
            drops it wherever that select short-circuits (gh-ocannl-2311)" :: st.why);
    }
end

(** gh-ocannl-2258: the invariant [speculable_select] and [C_syntax]'s [gate_entries] rely on, as a
    check -- a tensor read the loop ranges can place outside its node sits under an index guard that
    still protects it where it renders. Lowering emits a read that can be out of range only under a
    select of its own (the inliner's guarded replay, padding and concatenation guards), and the
    renderer is free to evaluate everything else eagerly: a select on a value may blend (both arms
    run), and a gated operator's definitions that no select holds run ahead of its test. A pass that
    produced [relu_gate(1 - i, (m < 1 ? k : off))] would read [off]'s cells off the buffer at every
    iteration the gate rejects (a SIGBUS on cc, values correct-looking elsewhere).

    What it reads, and what it deliberately does not:
    - "Out of range" is PROVED, never presumed: each component of a [Get]'s index, as an exact
      integer interval over the enclosing [For_loop] / [Scan_loop] ranges (those inside scope bodies
      included) and the declared [static_range]s, against the node's buffer extent [[0, dim - 1]]
      (low-level indices are buffer coordinates, a padded node's margins included: lowering shifts
      them by the left margin), a component after a run of [Sub_axis] against the run's flattened
      extent. An unknown component ([Concat], a symbol with no declared range), an index of another
      length than the node's dims, or a dead loop gives no verdict and is accepted. [Get_dynamic]'s
      indices (its dynamic slot is a placeholder) and merge-buffer reads are not judged; its
      [dyn_value] is walked as any scalar. Tensor-node bounds candidates are never consulted.
    - Protection is STRUCTURAL: whether a guard implies the range (its polarity, its bound) is not
      checked. An index guard is a condition that mentions an index (outside discarded projection
      operands) and reads no scope local (gh-ocannl-2145: a condition reading a scope local guards
      nothing). An [If] whose condition mentions an index protects its body, local reads included:
      it is a real C [if], which nothing is hoisted past or blended through. A [Where] on an index
      guard protects its arms -- inline reads and definitions; under an enclosing select or gate
      whose condition reads a local, the renderer keeps such a guard on a definition only when it is
      evaluable anywhere ({!Scope_order.evaluable_anywhere}), and so does this check. A select or
      gated operator ([Relu_gate], [Satur01_gate], [And], [Or]) whose condition mentions an index at
      all, local reads included, never blends ([speculable_select]), so it short-circuits on every
      backend and protects the INLINE reads of what it selects, the conditions of the selects inside
      it included -- a gate only while routine logging is off, since [C_syntax.debug_float] prints
      its operands under the guard around it. A gate protects no definition: [gate_entries] hoists
      every definition no select holds ahead of the statement. A condition that mentions no index
      protects nothing: a backend may blend it.
    - A [Local_scope] body's reads are protected as far as its definition is, relative to the
      innermost enclosing body. A definition is unprotected when any occurrence is -- its own, or a
      [Get_local] of its local (a CSE'd copy), directly or inside another unprotected body: a least
      fixpoint, the disjunction [C_syntax.pp_local_defs] runs a definition under. A read inside a
      body makes the definition it reads run wherever that body's does, whatever guards sit inside
      the body ([Scope_order.plan] follows [local_reads]); at statement level a use carries its own
      select conditions.
    - At [C_syntax.compile_proc] it reads the tree that renders, after [collapse_exact_scopes]: a
      single-assignment scope renders inline, where the operator around it short-circuits it.
    - A projection's discarded operand is skipped, as the renderer skips it. *)
let unguarded_read_violation ?(inline_single_assignments = false)
    ?(static_indices : Indexing.static_symbol list = []) (llc : t) : string option =
  (* The loop and static ranges, as the interval machinery holds them ({!ienv_of_static_indices},
     {!ienv_extend}); a tensor node's bounds candidate never enters a verdict. *)
  let static_env = ienv_of_static_indices ~node_bounds:false static_indices in
  let read_locals =
    if inline_single_assignments then collect_read_locals llc else Hash_set.create (module Scope_id)
  in
  (* Routine logging prints a gated operator's operands under the guard around it, not behind the
     operator's own test ([C_syntax.debug_float]), so with it on a gate protects no inline read. *)
  let logging = Utils.debug_log_from_routines () in
  (* A select or gate whose condition mentions an index anywhere (as [speculable_select] reads it,
     discarded operands and local reads included) never blends: it short-circuits on every backend,
     so it protects the inline reads of what it selects, whatever else its condition tests. *)
  let never_blends = cond_mentions_index in
  (* Occurrences of each scope: (protected, innermost enclosing scope, why). *)
  let occurrences = Hashtbl.create (module Int) in
  let mints = Hashtbl.create (module Int) in
  let reads = ref [] in
  let occur ~kind (st : Guard_state.t) owner (id : scope_id) =
    Hashtbl.add_multi occurrences ~key:id.scope_id ~data:(st.def, owner, (kind, st.why))
  in
  let rec scalar env (st : Guard_state.t) owner (s : scalar_t) =
    match s with
    | Constant _ | Constant_bits _ | Embed_index _ | Get_merge_buffer _ -> ()
    | Get (tn, idcs) ->
        if not st.inline then
          Option.iter (out_of_range_read env tn idcs) ~f:(fun what ->
              reads := (tn, what, owner, st.why) :: !reads)
    | Get_dynamic { dyn_value = v, _; _ } -> scalar env st owner v
    | Get_local id ->
        (* Inside a body, a read of another local makes that definition run wherever the reader's
           does: [Scope_order.plan] follows [local_reads], which no guard inside the body narrows.
           At statement level, a use carries its own select conditions. *)
        let st = if Option.is_some owner then { st with Guard_state.def = false } else st in
        occur ~kind:"read" st owner id
    | Local_scope { id; body = Set_local (id', value); _ }
      when inline_single_assignments && equal_scope_id id id' && not (Hash_set.mem read_locals id)
      ->
        (* Before [C_syntax.collapse_exact_scopes], a single assignment no local reads may render
           inline where it stands, so it is judged as its value there. A superset of what collapses:
           the exit gate judges what survives as a definition. *)
        scalar env st owner value
    | Local_scope { id; body; mint; _ } ->
        occur ~kind:"defined" st owner id;
        Hashtbl.set mints ~key:id.scope_id ~data:(id, mint);
        stmt env Guard_state.fresh (Some id.scope_id) body
    | Round_read (r, _) -> scalar env st owner (scalar_of_read r)
    | Unop (_, (a, _)) -> scalar env st owner a
    | Binop (op, (a, _), (b, _)) -> (
        match Ops.binop_conditionality op with
        | Ops.Both_operands ->
            scalar env st owner a;
            scalar env st owner b
        | Ops.Only_first -> scalar env st owner a
        | Ops.Only_second -> scalar env st owner b
        | Ops.Gated_second ->
            scalar env st owner a;
            let name = Sexp.to_string (Ops.sexp_of_binop op) in
            let st' =
              {
                st with
                Guard_state.inline = st.inline || (never_blends a && not logging);
                anywhere_only = st.anywhere_only || guard_reads_local a;
                why =
                  (if never_blends a then
                     "in the second operand of " ^ name
                     ^ ", whose definitions no select holds render ahead of its test: a gate \
                        guards no definition"
                   else
                     "in the second operand of " ^ name
                     ^ ", whose first operand tests no index: a backend may blend it, and its \
                        definitions no select holds render ahead of its test")
                  :: st.why;
              }
            in
            scalar env st' owner b)
    | Ternop (op, (a, _), (b, _), (c, _)) -> (
        scalar env st owner a;
        match Ops.ternop_conditionality op with
        | Ops.All_three ->
            scalar env st owner b;
            scalar env st owner c
        | Ops.Cond_and_one_arm ->
            let st' =
              if is_index_guard a then Guard_state.guarded st a
              else
                {
                  st with
                  Guard_state.inline = st.inline || never_blends a;
                  anywhere_only = st.anywhere_only || guard_reads_local a;
                  why =
                    (if never_blends a then
                       "in an arm of a select whose condition reads a scope local, which guards no \
                        definition"
                     else
                       "in an arm of a select whose condition tests no index: a backend may \
                        evaluate both arms (a blend)")
                    :: st.why;
                }
            in
            scalar env st' owner b;
            scalar env st' owner c)
  and stmt env (st : Guard_state.t) owner (code : t) =
    match code with
    | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier ->
        ()
    | Seq (a, b) ->
        stmt env st owner a;
        stmt env st owner b
    | For_loop { index; from_; to_; body; _ } ->
        if from_ <= to_ then stmt (ienv_extend env index ~from_ ~to_) st owner body
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        List.iter carried ~f:(fun c -> scalar env st owner c.init);
        if from_ <= to_ then stmt (ienv_extend env index ~from_ ~to_) st owner body
    | If { cond = c, _; body } ->
        scalar env st owner c;
        (* A real C [if] around its whole body: nothing in it is hoisted past the test or blended,
           so a condition mentioning an index guards it even when it reads a local. *)
        stmt env
          (if never_blends c then { st with Guard_state.inline = true; def = true } else st)
          owner body
    | Tile_mma { fallback; _ } -> stmt env st owner fallback
    | Set { llsc; _ } | Set_local (_, llsc) -> scalar env st owner llsc
    | Set_from_vec { arg = a, _; _ } -> scalar env st owner a
    | Set_dynamic { dyn_value = v, _; llsc; _ } ->
        scalar env st owner v;
        scalar env st owner llsc
  in
  stmt static_env Guard_state.fresh None llc;
  (* The least fixpoint: a scope runs unprotected when some occurrence of it does. Each keeps the
     occurrence that decided it, whose owner was decided strictly earlier: the diagnostic's
     chain. *)
  let unprotected = Hashtbl.create (module Int) in
  let runs_unprotected = function None -> true | Some s -> Hashtbl.mem unprotected s in
  let changed = ref true in
  while !changed do
    changed := false;
    Hashtbl.iteri occurrences ~f:(fun ~key ~data ->
        if not (Hashtbl.mem unprotected key) then
          List.rev data
          |> List.find ~f:(fun (def, owner, _) -> (not def) && runs_unprotected owner)
          |> Option.iter ~f:(fun (_, owner, how) ->
              Hashtbl.set unprotected ~key ~data:(owner, how);
              changed := true))
  done;
  let why = function
    | [] -> "with no index guard (a Where or If testing an index) around it"
    | constructs -> String.concat ~sep:", " constructs
  in
  let local s =
    match Hashtbl.find mints s with
    | Some (id, mint) ->
        Stdlib.Format.asprintf "%s%a (%s)" (scope_local_prefix s) Tn.Debug_name.pp
          (Tn.debug_name id.tn)
          (Sexp.to_string (sexp_of_scope_mint mint))
    | None -> Int.to_string s
  in
  (* Why a scope runs unprotected: the first such occurrence's construct, outermost scope last. *)
  let rec placement s =
    match Hashtbl.find unprotected s with
    | None -> ""
    | Some (owner, (kind, constructs)) -> (
        "; local scope " ^ local s ^ " is " ^ kind ^ " " ^ why constructs
        ^
        match owner with
        | Some o -> " inside the body of local scope " ^ local o ^ placement o
        | None -> " at statement level")
  in
  List.rev !reads
  |> List.find_map ~f:(fun (node, what, owner, constructs) ->
      if not (runs_unprotected owner) then None
      else
        let where =
          match owner with
          | None -> " " ^ why constructs
          | Some s -> " in the body of local scope " ^ local s ^ placement s
        in
        Some
          (Stdlib.Format.asprintf
             "a read of %a can be out of range -- %s -- and no index guard protects it where it \
              renders:%s. Lowering emits a read that can leave its node only under an index guard \
              of its own (gh-ocannl-2258)"
             Tn.Debug_name.pp (Tn.debug_name node) what where))

let validate_guarded_reads ?(site = "Low_level.validate_guarded_reads") ?inline_single_assignments
    ?static_indices (llc : t) : unit =
  Option.iter (unguarded_read_violation ?inline_single_assignments ?static_indices llc)
    ~f:(fun msg -> invalid_arg (site ^ ": " ^ msg))

module For_low_level = struct
  let scope_purity_violation_scalar = scope_purity_violation_scalar
end
