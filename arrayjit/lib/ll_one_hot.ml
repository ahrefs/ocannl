open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision
open Ll_interval.For_low_level
open Ll_simplify.For_low_level
open Ll_queries
open Ll_queries.For_low_level
open Ll_accum.For_low_level
open Ll_scope.For_low_level
open Ll_cse.For_low_level
open Ll_zero.For_low_level

(* Count occurrences of [Iterator s] in [idcs], and report whether every occurrence is a plain
   [Iterator s] (no [Affine]/[Concat] use). Returns [(count, axis_of_last_plain_occurrence)]. *)
let count_plain_iterator (s : Indexing.symbol) (idcs : Indexing.Index_vec.t) :
    int * int option * bool =
  let count = ref 0 and axis = ref None and only_plain = ref true in
  Indexing.Index_vec.iteri idcs ~f:(fun i idx ->
      if axis_index_mentions_symbol s idx then (
        Int.incr count;
        match idx with Indexing.Iterator _ -> axis := Some i | _ -> only_plain := false));
  (!count, !axis, !only_plain)

(* gh-ocannl-2374: true when every integer in [from_, to_] is represented exactly and distinctly in
   [prec] -- no modular wrap-around for integers, and strictly below [float_exact_int_limit] for
   floats (so no out-of-range integer can round down onto a class index either). *)
let one_hot_range_exact_in (prec : Ops.prec) ~from_ ~to_ =
  from_ >= 0 && from_ <= to_ && interval_fits_exact_in prec (Interval.of_int_range from_ to_)

(* Match a Cmpeq comparing [Embed_index (Iterator k)] against an index expression free of [k].
   Returns the index expression (with its precision). An index float-valued at an integer annotation
   is no match (gh-ocannl-1957): the comparison holds at no [k] where it is not integral, and no
   precision re-evaluates it as written for the guards and the dynamic index -- an integer one
   converts its float result, a float one drops its leaves' conversions. *)
let match_one_hot_cmpeq ~ienv ~cmpeq_prec ~from_ ~to_ (k : Indexing.symbol) :
    scalar_t -> scalar_arg option =
  let index ((v, p) as arg : scalar_arg) =
    Option.some_if (not (Ops.is_integer p && float_valued v)) arg
  in
  let scoped_index ~id ~scope_prec (v : scalar_t) : scalar_arg option =
    if scalar_reads_scope ~id v then None
    else
      let read_exact ~from =
        if
          Ops.widens_exactly ~from ~to_:scope_prec
          || (Ops.is_integer from && Ops.is_float scope_prec)
        then Some (v, from)
        else None
      in
      match v with
      | Get (tn, _)
      | Get_merge_buffer (tn, _)
      | Get_dynamic { tn; _ }
      | Get_local { tn; _ }
      | Local_scope { id = { tn; _ }; _ } ->
          read_exact ~from:(Lazy.force tn.Tn.storage_prec)
      | Constant c ->
          Option.some_if (interval_fits_exact_in scope_prec (Interval.point c)) (v, scope_prec)
      | Embed_index idx ->
          Option.some_if
            (interval_fits_exact_in scope_prec (interval_of_index ienv idx))
            (v, Ops.index_prec ())
      | _ ->
          (* Compound expressions are only exact to unwrap when [scope_prec] already equals the
             guard precision ([guard_conjuncts] widens narrower types), and not float-valued at an
             integer precision (gh-ocannl-1957). *)
          let is_guard_prec =
            match scope_prec with
            | Ops.Uint64_prec _ | Ops.Int64_prec _ | Ops.Double_prec _ -> true
            | _ -> false
          in
          Option.some_if
            (is_guard_prec && not (Ops.is_integer scope_prec && float_valued v))
            (v, scope_prec)
  in
  function
  | Binop (Ops.Cmpeq, (a, pa), (b, pb)) when one_hot_range_exact_in cmpeq_prec ~from_ ~to_ ->
      if is_embedded_range_iterator k a && not (scalar_mentions_symbol k b) then index (b, pb)
      else if is_embedded_range_iterator k b && not (scalar_mentions_symbol k a) then index (a, pa)
      else None
  | Local_scope { id; body = Set_local (id', Binop (Ops.Cmpeq, (a, _), (b, _))); _ }
    when equal_scope_id id id' ->
      let scope_prec = Lazy.force id.tn.Tn.storage_prec in
      if not (one_hot_range_exact_in scope_prec ~from_ ~to_) then None
      else if is_embedded_range_iterator k a && not (scalar_mentions_symbol k b) then
        scoped_index ~id ~scope_prec b
      else if is_embedded_range_iterator k b && not (scalar_mentions_symbol k a) then
        scoped_index ~id ~scope_prec a
      else None
  | _ -> None

(* gh-343: recognize the in-range guard's reduction body. Matches the two semantically-equivalent
   one-hot selectors over loop variable [k]: - [Where (Cmpeq (Embed_index (Iterator k), index_expr),
   table_get, Constant 0.)] (either operand order of [Cmpeq]); - the multiply form [Binop (Mul,
   <cmpeq 0/1>, table_get)] (either factor order). gh-ocannl-2374: the table read may be wrapped in
   precision conversions ([Round_prec] or a single-assignment float cast [Local_scope]), which are
   kept on the gathered value; and the [Cmpeq] may remain inside its [Local_scope] (e.g. a uint32
   selector inside a bfloat16 product with vocab >= 256, which [simplify_llc] keeps uncollapsed per
   gh-ocannl-1884). On success returns [Some (table, table_idcs, rounds, index_expr)] where [rounds]
   is the innermost-first list of conversion targets and [index_expr] is the dynamic index. *)
let match_one_hot_contribution ~ienv ~eval_prec ~from_ ~to_ (k : Indexing.symbol)
    (contribution : scalar_t) : (Tn.t * Indexing.Index_vec.t * Ops.prec list * scalar_arg) option =
  (* gh-ocannl-2374: look through precision conversions wrapping the table read -- [Round_prec]
     (from [simplify_llc]'s narrowing-read fold, gh-ocannl-1975) and single-assignment float cast
     [Local_scope]s (e.g. f64 -> f32) -- preserving the conversion chain innermost-first. *)
  let rec as_table_get = function
    | Get (table, table_idcs) -> Some (table, table_idcs, [])
    | Round_read (inner, t) ->
        Option.map
          (as_table_get (scalar_of_read inner))
          ~f:(fun (table, table_idcs, rounds) -> (table, table_idcs, rounds @ [ t ]))
    | Local_scope { id; body = Set_local (id', inner); _ } when equal_scope_id id id' ->
        let scope_prec = Lazy.force id.tn.Tn.storage_prec in
        if not (Ops.is_float scope_prec) then None
        else
          Option.bind (as_table_get inner) ~f:(fun (table, table_idcs, rounds) ->
              let prev_prec =
                match List.last rounds with Some p -> p | None -> Lazy.force table.Tn.storage_prec
              in
              match Ops.prec_family prev_prec with
              | Packed_integer -> None
              | _ ->
                  let rounds =
                    if Ops.equal_prec prev_prec scope_prec then rounds else rounds @ [ scope_prec ]
                  in
                  Some (table, table_idcs, rounds))
    | _ -> None
  in
  match contribution with
  | Ternop (Ops.Where, (cond_sc, cond_prec), (then_, _), (Constant 0., _)) -> (
      (* A [Where] condition evaluates at its own annotation [cond_prec], not the accumulator's
         [eval_prec]. *)
      match
        (match_one_hot_cmpeq ~ienv ~cmpeq_prec:cond_prec ~from_ ~to_ k cond_sc, as_table_get then_)
      with
      | Some index_expr, Some (table, table_idcs, rounds) ->
          Some (table, table_idcs, rounds, index_expr)
      | _ -> None)
  | Binop (Ops.Mul, (a, _), (b, _)) -> (
      let match_cmpeq = match_one_hot_cmpeq ~ienv ~cmpeq_prec:eval_prec ~from_ ~to_ k in
      (* one factor is the comparison, the other is the table read *)
      match (match_cmpeq a, as_table_get b) with
      | Some index_expr, Some (table, table_idcs, rounds) ->
          Some (table, table_idcs, rounds, index_expr)
      | _ -> (
          match (match_cmpeq b, as_table_get a) with
          | Some index_expr, Some (table, table_idcs, rounds) ->
              Some (table, table_idcs, rounds, index_expr)
          | _ -> None))
  | _ -> None

(* gh-466: recognize the transposed one-hot contribution — the embedding-table gradient. Matches the
   same two selector forms as [match_one_hot_contribution], but where the selected operand is an
   arbitrary scalar [g] (the incoming gradient) instead of a table read: - [Where (Cmpeq
   (Embed_index (Iterator k), index_expr), g, Constant 0.)]; - the multiply form [Binop (Mul, <cmpeq
   0/1>, g)] (either factor order). On success returns [Some (index_expr, g_arg)]; the caller checks
   that [g] is free of [k] and does not read the written tensor. *)
let match_transposed_one_hot_contribution ~ienv ~eval_prec ~from_ ~to_ (k : Indexing.symbol)
    (contribution : scalar_t) : (scalar_arg * scalar_arg) option =
  match contribution with
  | Ternop (Ops.Where, (cond_sc, cond_prec), then_, (Constant 0., _)) ->
      Option.map (match_one_hot_cmpeq ~ienv ~cmpeq_prec:cond_prec ~from_ ~to_ k cond_sc)
        ~f:(fun index_expr -> (index_expr, then_))
  | Binop (Ops.Mul, a, b) -> (
      let match_cmpeq = match_one_hot_cmpeq ~ienv ~cmpeq_prec:eval_prec ~from_ ~to_ k in
      match match_cmpeq (fst a) with
      | Some index_expr -> Some (index_expr, b)
      | None -> Option.map (match_cmpeq (fst b)) ~f:(fun index_expr -> (index_expr, a)))
  | _ -> None

(* gh-343: in-range guard conjuncts for the dynamic index of a gather ([build_guarded_gather]) or,
   gh-466, a scatter ([build_guarded_scatter]). [class_count] is the size of the table axis being
   dynamically indexed.

   The guard is constructed generically -- a lower-bound conjunct, an upper-bound conjunct, and an
   integrality conjunct -- and interval analysis erases each conjunct it can prove
   (docs/design/interval-analysis-scalar-t.md, the designated re-expression target). The precision
   facts alone reproduce the previous hand-written flavors as emergent behavior: an unsigned index
   precision proves the lower bound (its machine range starts at 0), and any integer precision
   proves integrality. Settled [Tnode] bounds can additionally discharge the upper bound (and the
   lower bound for signed indices), leaving a bare gather.

   Fail-safe construction (binding constraint 1): folding is an optimization, never a correctness
   obligation. Every conjunct that can be emitted is correct unfolded at its guard precision, at
   every guard precision -- no conjunct depends on being folded away.

   Guard precision by index flavor (unchanged from the hand-written version): unsigned compares in
   uint64 (zero-extension is lossless; casting to int64 instead could map huge values to negatives
   and pass the upper bound); signed compares in int64 (exact and native on all backends, including
   Metal which lacks double); float compares in double (exact for the integer-valued indices in
   scope). Guards take one canonical shape per role: the lower bound is a direct [0 <= idx], the
   upper bound the strict [idx < class_count]; integrality is [idx == trunc(idx)] (the backend casts
   [idx] to int when gathering, so for non-integer indices, where every [k == idx] is false and the
   reduction is 0, the gather must not fire). *)
let guard_facts ~ienv ~(index_expr : scalar_arg) ~class_count : Ops.prec * bool * bool * bool =
  let iv, iprec = index_expr in
  let guard_prec, unsigned_guard, prec_proves_integral =
    match iprec with
    | Ops.Byte_prec _ | Ops.Uint16_prec _ | Ops.Uint32_prec _ | Ops.Uint64_prec _ ->
        (Ops.uint64, true, true)
    | Ops.Int32_prec _ | Ops.Int64_prec _ -> (Ops.int64, false, true)
    | _ -> (Ops.double, false, false)
  in
  (* Bounds of the index value as evaluated at the guard precision (the conjuncts are homogeneous
     binops, so this is exactly what the comparisons see). *)
  let ivr = interval_of ~ienv ~prec:guard_prec iv in
  let lower_proved =
    Float.(ivr.ival.Interval.lo >= 0.)
    (* outward endpoints: sound *)
  in
  (* The gather compares against [class_count], an exact small integer. *)
  let upper_proved = Float.(ivr.ival.Interval.hi < Float.of_int class_count) in
  let integral_proved = prec_proves_integral || ivr.ival.Interval.integral in
  (* An unsigned guard precision proves the lower bound by construction (its machine range starts at
     0), so the lower conjunct is always erased there rather than emitted vacuously. *)
  assert ((not unsigned_guard) || lower_proved);
  let dropped_any = lower_proved || upper_proved || integral_proved in
  (* Any conjunct erased while tensor-node bounds narrowed the interval settles those bounds
     (binding constraint 2; over-settling when a drop was justified by the precision alone is
     harmless -- it only locks in bounds that later writers must respect). *)
  if dropped_any && not (Set.is_empty ivr.srcs) then settle_srcs ivr;
  (guard_prec, lower_proved, upper_proved, integral_proved)

let build_guard_conjuncts ~guard_prec ~lower_proved ~upper_proved ~integral_proved ~class_count
    (iv : scalar_t) : scalar_t list =
  let lower =
    if lower_proved then None
    else Some (Binop (Ops.Cmple, (Constant 0., guard_prec), (iv, guard_prec)))
  in
  let upper =
    if upper_proved then None
    else
      Some (Binop (Ops.Cmplt, (iv, guard_prec), (Constant (Float.of_int class_count), guard_prec)))
  in
  let is_integral =
    if integral_proved then None
    else
      Some (Binop (Ops.Cmpeq, (iv, guard_prec), (Unop (Ops.Trunc, (iv, guard_prec)), guard_prec)))
  in
  List.filter_opt [ lower; upper; is_integral ]

let guard_conjuncts ~ienv ~(index_expr : scalar_arg) ~class_count : scalar_t list * Ops.prec =
  let guard_prec, lower_proved, upper_proved, integral_proved =
    guard_facts ~ienv ~index_expr ~class_count
  in
  ( build_guard_conjuncts ~guard_prec ~lower_proved ~upper_proved ~integral_proved ~class_count
      (fst index_expr),
    guard_prec )

let conjoin ~guard_prec conjuncts =
  match conjuncts with
  | [] -> None
  | first :: rest ->
      Some
        (List.fold rest ~init:first ~f:(fun acc c ->
             Binop (Ops.And, (acc, guard_prec), (c, guard_prec))))

let build_guarded_gather ~ienv ~table ~table_idcs ~dyn_axis ~(index_expr : scalar_arg) ~class_count
    ~(rounds : Ops.prec list) ~value_prec : scalar_t =
  let gathered =
    match rounds with
    | [] -> Get_dynamic { tn = table; idcs = table_idcs; dyn_axis; dyn_value = index_expr }
    | first :: rest ->
        let init =
          Read_get_dynamic { tn = table; idcs = table_idcs; dyn_axis; dyn_value = index_expr }
        in
        let inner, last =
          List.fold rest ~init:(init, first) ~f:(fun (acc, prev) prec ->
              (Read_round (acc, prev), prec))
        in
        Round_read (inner, last)
  in
  let conjuncts, guard_prec = guard_conjuncts ~ienv ~index_expr ~class_count in
  match conjoin ~guard_prec conjuncts with
  | None -> gathered (* Fully discharged: the (settled) bounds prove every access in range. *)
  | Some in_range ->
      Ternop (Ops.Where, (in_range, guard_prec), (gathered, value_prec), (Constant 0., value_prec))

(* gh-ocannl-2816: single-precision carrier nodes for hoisted narrow-float scatter index scopes,
   memoized weakly per source node so sibling specializations share one stable node without
   retaining dropped graphs (gh-ocannl-1859). Keeping the carrier at [Ops.single] preserves a
   widened narrow-float accumulator's f32 result across the [Set_local] without rounding it back to
   storage precision before the guard and scatter read it, while widening unwidened narrow results
   losslessly. *)
let scatter_index_carrier_namespace = "scatter_idx"

let fresh_scatter_index_carrier_id =
  let c = Stdlib.Atomic.make (-1) in
  fun () -> Stdlib.Atomic.fetch_and_add c 1 + 1

let scatter_index_carrier_memo : Tn.t Tn.Weak_table.t = Tn.Weak_table.create 16
let clear_scatter_index_carrier_memo () = Tn.Weak_table.reset scatter_index_carrier_memo
let () = Tn.register_before_accessibility_snapshot clear_scatter_index_carrier_memo

let scatter_index_carrier ~(like : Tn.t) : Tn.t =
  match Tn.Weak_table.find_opt scatter_index_carrier_memo like with
  | Some tn -> tn
  | None ->
      let tn =
        Tn.create ~namespace:scatter_index_carrier_namespace
          ~kind:(Minted { role = Minted_virtual; by = Site "2816:scatter-index-carrier" })
          (Tn.Specified Ops.single)
          ~id:(fresh_scatter_index_carrier_id ())
          ~label:(Tn.Label.cons "scatter_idx" like.Tn.label)
          ~unpadded_dims:(lazy [| 1 |])
          ~padding:(lazy None)
          ()
      in
      Tn.Weak_table.replace scatter_index_carrier_memo like tn;
      tn

(* gh-ocannl-2816: bind pure, unconditional top-level [Local_scope] / [Read_local_scope]
   computations in a guarded scatter's index expression once ahead of the [If], via a fresh
   [Declare_local] + [Set_local] holding the original [Local_scope], and read that local in both the
   guard and the scatter (whose write and read-back gather keep structurally equal dynamic indices,
   gh-ocannl-1244). Keeping the computation inside [Local_scope] on the [Set_local] RHS preserves
   [C_syntax.scope_census]'s accumulator classification (so a narrow-float index reduction keeps its
   widened accumulator residency instead of being disqualified by the [If] condition reading its
   local) and isolates any inner declarations inside the scope's block. For narrow-float scopes, the
   binding uses {!scatter_index_carrier} at [Ops.single] so a widened accumulator's f32 result is
   preserved without a premature narrowing conversion before the guard and scatter read it.

   Deliberately does not bind: non-scope expressions (plain [Get] / arithmetic without a scope, so
   materialized-id scatters keep their shape for {!Schedule.scatter_packet_site}); scopes inside
   [Where] arms or discarded/gated binary operands (short-circuiting / guarded-read safety,
   gh-ocannl-2077 / gh-ocannl-2145); impure scopes (never move an impure scope out of the scatter,
   gh-ocannl-584); scopes read directly via [Get_local] / [Read_local] elsewhere in the statement;
   or scopes whose body reads a local bound by another [Local_scope] in the statement. *)
let hoist_scatter_index_scopes ~(grad : scalar_t) (iv : scalar_t) : t list * scalar_t =
  let collect_all_binders_and_reads ~binders ~reads (sc : scalar_t) =
    let rec walk_stmt (llc : t) =
      fold_stmt_children
        ~stmt:(fun () c -> walk_stmt c)
        ~scalar:(fun () s -> walk_scalar s)
        ~init:() llc
    and walk_scalar (s : scalar_t) =
      (match s with
      | Local_scope { id; _ } -> Hash_set.add binders id
      | Get_local id -> Hash_set.add reads id
      | _ -> ());
      fold_scalar_children
        ~stmt:(fun () c -> walk_stmt c)
        ~scalar:(fun () s -> walk_scalar s)
        ~init:() s
    in
    walk_scalar sc
  in
  let grad_binders = Hash_set.create (module Scope_id)
  and grad_reads = Hash_set.create (module Scope_id) in
  collect_all_binders_and_reads ~binders:grad_binders ~reads:grad_reads grad;
  let candidates = ref []
  and conditional_binders = Hash_set.create (module Scope_id)
  and non_candidate_reads = Hash_set.create (module Scope_id) in
  let rec scan_read (r : read) =
    match r with
    | Read_local_scope { id; body; _ } -> candidates := (scalar_of_read r, id, body) :: !candidates
    | Read_local id -> Hash_set.add non_candidate_reads id
    | Read_round (inner, _) -> scan_read inner
    | Read_get_dynamic { dyn_value = v, _; _ } -> scan_scalar v
    | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_merge_buffer _ -> ()
  and scan_scalar (s : scalar_t) =
    match s with
    | Local_scope { id; body; _ } -> candidates := (s, id, body) :: !candidates
    | Get_local id -> Hash_set.add non_candidate_reads id
    | Round_read (r, _) -> scan_read r
    | Ternop (op, (s1, _), (s2, _), (s3, _)) -> (
        match Ops.ternop_conditionality op with
        | Ops.Cond_and_one_arm ->
            scan_scalar s1;
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s2;
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s3
        | Ops.All_three ->
            scan_scalar s1;
            scan_scalar s2;
            scan_scalar s3)
    | Binop (op, (s1, _), (s2, _)) -> (
        match Ops.binop_conditionality op with
        | Ops.Only_first ->
            scan_scalar s1;
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s2
        | Ops.Only_second ->
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s1;
            scan_scalar s2
        | Ops.Gated_second ->
            scan_scalar s1;
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s2
        | Ops.Both_operands ->
            scan_scalar s1;
            scan_scalar s2)
    | _ ->
        fold_scalar_children ~stmt:(fun () _ -> ()) ~scalar:(fun () s -> scan_scalar s) ~init:() s
  in
  scan_scalar iv;
  let candidates = List.rev !candidates in
  if List.is_empty candidates then ([], iv)
  else
    let free_reads_of_body ~own_id (body : t) : Scope_id.t Hash_set.t =
      let free = Hash_set.create (module Scope_id) in
      let rec walk_stmt bound (llc : t) =
        match llc with
        | Declare_local { id; _ } -> Set.add bound id
        | Seq (a, b) ->
            let bound = walk_stmt bound a in
            walk_stmt bound b
        | Scan_loop { carried; body; _ } ->
            List.iter carried ~f:(fun c -> walk_scalar bound c.init);
            let inner_bound =
              List.fold carried ~init:bound ~f:(fun b c -> Set.add (Set.add b c.prev) c.next)
            in
            ignore (walk_stmt inner_bound body : Set.M(Scope_id).t);
            bound
        | For_loop { body; _ } ->
            ignore (walk_stmt bound body : Set.M(Scope_id).t);
            bound
        | If { cond = c, _; body } ->
            walk_scalar bound c;
            ignore (walk_stmt bound body : Set.M(Scope_id).t);
            bound
        | Tile_mma _ -> bound
        | _ ->
            fold_stmt_children
              ~stmt:(fun () c -> ignore (walk_stmt bound c : Set.M(Scope_id).t))
              ~scalar:(fun () s -> walk_scalar bound s)
              ~init:() llc;
            bound
      and walk_scalar bound (s : scalar_t) =
        match s with
        | Get_local id -> if not (Set.mem bound id) then Hash_set.add free id
        | Local_scope { id; body; _ } ->
            ignore (walk_stmt (Set.add bound id) body : Set.M(Scope_id).t)
        | _ ->
            fold_scalar_children
              ~stmt:(fun () c -> ignore (walk_stmt bound c : Set.M(Scope_id).t))
              ~scalar:(fun () s -> walk_scalar bound s)
              ~init:() s
      in
      ignore (walk_stmt (Set.singleton (module Scope_id) own_id) body : Set.M(Scope_id).t);
      free
    in
    let all_stmt_scope_binders = Hash_set.create (module Scope_id) in
    Hash_set.iter grad_binders ~f:(Hash_set.add all_stmt_scope_binders);
    Hash_set.iter conditional_binders ~f:(Hash_set.add all_stmt_scope_binders);
    List.iter candidates ~f:(fun (_, id, _) -> Hash_set.add all_stmt_scope_binders id);
    let candidate_body_by_id = Hashtbl.create (module Scope_id) in
    let conflicting_ids = Hash_set.create (module Scope_id) in
    List.iter candidates ~f:(fun (sc, id, _) ->
        match Hashtbl.find candidate_body_by_id id with
        | None -> Hashtbl.set candidate_body_by_id ~key:id ~data:sc
        | Some prev_sc -> if not (equal_scalar_t prev_sc sc) then Hash_set.add conflicting_ids id);
    let candidate_free_reads =
      List.map candidates ~f:(fun (sc, id, body) ->
          (sc, id, body, free_reads_of_body ~own_id:id body))
    in
    let read_outside_self target_id =
      Hash_set.mem grad_reads target_id
      || Hash_set.mem non_candidate_reads target_id
      || List.exists candidate_free_reads ~f:(fun (_, id, _, free) ->
          (not (equal_scope_id id target_id)) && Hash_set.mem free target_id)
    in
    let already_lifted : (scalar_t * scope_id) list ref = ref [] in
    let replace_map = Hashtbl.create (module Scope_id) in
    let prefix_stmts = ref [] in
    List.iter candidate_free_reads ~f:(fun (scope_sc, id, _body, free_reads) ->
        if Hashtbl.mem replace_map id then ()
        else
          let safe =
            (not (Hash_set.mem conflicting_ids id))
            && Option.is_none (scope_purity_violation_scalar scope_sc)
            && (not (read_outside_self id))
            && not (Hash_set.exists free_reads ~f:(Hash_set.mem all_stmt_scope_binders))
          in
          if safe then
            let dedup =
              List.find_map !already_lifted ~f:(fun (prev_sc, prev_id) ->
                  if cse_equal_scalar prev_sc scope_sc then Some prev_id else None)
            in
            match dedup with
            | Some prev_id -> Hashtbl.set replace_map ~key:id ~data:prev_id
            | None ->
                let carrier_tn =
                  if Ops.is_narrow_float (Lazy.force id.tn.Tn.storage_prec) then
                    scatter_index_carrier ~like:id.tn
                  else id.tn
                in
                let bound_id = get_scope carrier_tn in
                Hashtbl.set replace_map ~key:id ~data:bound_id;
                already_lifted := (scope_sc, bound_id) :: !already_lifted;
                prefix_stmts :=
                  Set_local (bound_id, scope_sc)
                  :: Declare_local { id = bound_id; needs_init = false }
                  :: !prefix_stmts);
    if Hashtbl.is_empty replace_map then ([], iv)
    else
      let rec rewrite_read (r : read) : read =
        match r with
        | Read_local_scope { id; _ } -> (
            match Hashtbl.find replace_map id with Some target -> Read_local target | None -> r)
        | Read_round (inner, p) -> Read_round (rewrite_read inner, p)
        | Read_get_dynamic ({ dyn_value = v, vp; _ } as gd) ->
            Read_get_dynamic { gd with dyn_value = (rewrite_scalar v, vp) }
        | Read_constant _ | Read_constant_bits _ | Read_local _ | Read_get _ | Read_merge_buffer _
          ->
            r
      and rewrite_scalar (s : scalar_t) : scalar_t =
        match s with
        | Local_scope { id; _ } -> (
            match Hashtbl.find replace_map id with Some target -> Get_local target | None -> s)
        | Round_read (r, p) -> Round_read (rewrite_read r, p)
        | Ternop (op, (s1, p1), a2, a3) -> (
            match Ops.ternop_conditionality op with
            | Ops.Cond_and_one_arm -> Ternop (op, (rewrite_scalar s1, p1), a2, a3)
            | Ops.All_three ->
                let s2, p2 = a2 and s3, p3 = a3 in
                Ternop
                  (op, (rewrite_scalar s1, p1), (rewrite_scalar s2, p2), (rewrite_scalar s3, p3)))
        | Binop (op, (s1, p1), (s2, p2)) -> (
            match Ops.binop_conditionality op with
            | Ops.Only_first | Ops.Gated_second -> Binop (op, (rewrite_scalar s1, p1), (s2, p2))
            | Ops.Only_second -> Binop (op, (s1, p1), (rewrite_scalar s2, p2))
            | Ops.Both_operands -> Binop (op, (rewrite_scalar s1, p1), (rewrite_scalar s2, p2)))
        | _ -> map_scalar_children ~stmt:Fn.id ~scalar:rewrite_scalar ~read:rewrite_read s
      in
      (List.rev !prefix_stmts, rewrite_scalar iv)

(* gh-466: build the guarded scatter-accumulate replacing a matched transposed one-hot reduction:
   [if in_range(e) then tn[.., e @dyn_axis, ..] += g]. The write reads back its own cell via
   [Get_dynamic] (an explicit read-modify-write), so the accumulation is visible to read-tracking
   and [has_accumulation]. When interval analysis discharges every guard conjunct the [If] wrapper
   is omitted. When a guard is emitted, pure unconditional [Local_scope]s in [index_expr] are bound
   once ahead of the [If] (gh-ocannl-2816) so the index is computed once per position while keeping
   the scatter's and gather's dynamic indices structurally equal (gh-ocannl-1244). *)
let build_guarded_scatter ~ienv ~tn ~idcs ~dyn_axis ~(index_expr : scalar_arg)
    ~(grad_arg : scalar_arg) ~class_count ~debug : t =
  let value_prec = Lazy.force tn.Tn.storage_prec in
  let make_scatter index_expr =
    let gather = Get_dynamic { tn; idcs; dyn_axis; dyn_value = index_expr } in
    Set_dynamic
      {
        tn;
        idcs;
        dyn_axis;
        dyn_value = index_expr;
        llsc = Binop (Ops.Add, (gather, value_prec), grad_arg);
        debug;
      }
  in
  let guard_prec, lower_proved, upper_proved, integral_proved =
    guard_facts ~ienv ~index_expr ~class_count
  in
  if lower_proved && upper_proved && integral_proved then make_scatter index_expr
  else
    let prefix_stmts, bound_iv = hoist_scatter_index_scopes ~grad:(fst grad_arg) (fst index_expr) in
    let bound_index_expr = (bound_iv, snd index_expr) in
    let conjuncts =
      build_guard_conjuncts ~guard_prec ~lower_proved ~upper_proved ~integral_proved ~class_count
        bound_iv
    in
    let scatter = make_scatter bound_index_expr in
    let guarded =
      match conjoin ~guard_prec conjuncts with
      | None -> assert false
      | Some in_range -> If { cond = (in_range, guard_prec); body = scatter }
    in
    unflat_lines (prefix_stmts @ [ guarded ])

(* gh-343: extract the per-iteration one-hot contribution from an accumulation [acc] in which the
   running total is recognized by [acc_is]. Handles the [Binop (Add, total, contribution)] form
   (either operand order) and the fused [Ternop (FMA, a, b, total)] form, where FMA(a,b,total) = a*b
   + total so the contribution is the product [a*b]. *)
let accumulation_contribution ~(acc_is : scalar_t -> bool) (acc : scalar_t) : scalar_t option =
  Option.map ~f:snd
    (accum_parts ~is_acc:acc_is
       ~op_ok:(function Ops.Add -> true | _ -> false)
       ~contrib_ok:(Fn.const true) acc)

(* gh-343: shared core -- given a reduction over [k] with bounds [\[from_, to_\]] and a
   per-iteration [contribution], check the narrow one-hot side conditions and build the guarded
   gather. *)
let gather_of_reduction ~ienv ~eval_prec ~(k : Indexing.symbol) ~from_ ~to_
    (contribution : scalar_t) : scalar_t option =
  Option.bind (match_one_hot_contribution ~ienv ~eval_prec ~from_ ~to_ k contribution)
    ~f:(fun (table, table_idcs, rounds, index_expr) ->
      let count, axis, only_plain = count_plain_iterator k table_idcs in
      match if count = 1 && only_plain then axis else None with
      | None -> None
      | Some dyn_axis ->
          let class_count = from_ + Indexing.Dims.get (Lazy.force table.Tn.dims) dyn_axis in
          (* the loop must span exactly [0, class_count) over the gathered axis, and the index
             expression must be free of the reduction variable *)
          if (not (from_ = 0)) || to_ <> class_count - 1 then None
          else if scalar_mentions_symbol k (fst index_expr) then None
          else
            let value_prec =
              Option.value (List.last rounds) ~default:(Lazy.force table.Tn.storage_prec)
            in
            (* Neutralize the now-dead loop symbol at the dynamic axis. *)
            let table_idcs =
              Indexing.Index_vec.with_axis table_idcs dyn_axis (Indexing.Fixed_idx 0)
            in
            Some
              (build_guarded_gather ~ienv ~table ~table_idcs ~dyn_axis ~index_expr ~class_count
                 ~rounds ~value_prec))

(* gh-343: scalar-local form -- Local_scope { id; body = [init;] For k { Set_local (id, acc) } }. *)
let try_rewrite_local_scope ~ienv (id : scope_id) (body : t) : scalar_t option =
  match strip_zero_init_for_local id body with
  | Some (For_loop { index = k; from_; to_; body = Set_local (id', acc); _ })
    when equal_scope_id id id' ->
      let acc_is = function Get_local id' -> equal_scope_id id id' | _ -> false in
      let eval_prec = Lazy.force id.tn.Tn.storage_prec in
      Option.bind (accumulation_contribution ~acc_is acc) ~f:(fun contribution ->
          gather_of_reduction ~ienv ~eval_prec ~k ~from_ ~to_ contribution)
  | _ -> None

(* gh-343: materialized form -- a reduction loop [For k { Set lhs idcs acc }] at any nesting depth,
   where [acc] accumulates the one-hot contribution into [lhs\[idcs\]] (and [k] does not index
   [lhs]). The loop is replaced with a single read-accumulate of the guarded gather, dropping the
   vocabulary loop. Reading-and-adding [lhs\[idcs\]] keeps the rewrite sound regardless of any
   preceding zero-init: sum_k contribution == gather, so [lhs += gather] equals the original [lhs +
   sum_k contribution]. *)
let try_rewrite_materialized_loop ~ienv (llc : t) : t option =
  match llc with
  | For_loop { index = k; from_; to_; body = Set { tn; idcs; llsc; _ }; _ }
    when not (Indexing.Index_vec.exists idcs ~f:(axis_index_mentions_symbol k)) ->
      let acc_is = is_get_cell ~tn ~idcs in
      let eval_prec = tn_prec tn in
      Option.bind (accumulation_contribution ~acc_is llsc) ~f:(fun contribution ->
          Option.map (gather_of_reduction ~ienv ~eval_prec ~k ~from_ ~to_ contribution)
            ~f:(fun gather ->
              Set
                {
                  tn;
                  idcs;
                  llsc = Binop (Ops.Add, (Get (tn, idcs), eval_prec), (gather, eval_prec));
                  debug = "";
                }))
  | _ -> None

(* gh-466: transposed (scatter) form -- the embedding-table gradient. A loop [For k { Set { tn;
   idcs; llsc } }] where [k] indexes [tn] itself (once, as a plain [Iterator] -- the table axis) and
   each iteration accumulates the one-hot-selected contribution into its own row:

   for k in [0, class_count): tn[.., k, ..] += (k == e) * g

   with [e] and [g] free of [k] and [g] not touching [tn]. Every iteration adds 0 except [k = e]
   (when [e] is in range and integral -- one-hot semantics), so the loop equals a single guarded
   scatter-accumulate at the dynamic row [e]:

   if in_range(e): tn[.., e, ..] += g

   -- O(1) rows touched per position instead of O(class_count), llm.c's deterministic no-atomics
   encoder backward (docs/research/llmc-lessons.md B5). Enclosing position loops execute in their
   original serial order, so for every cell the accumulation order matches the dense form. Like the
   forward rewrite, contributions that the dense form multiplies by 0 are dropped rather than added
   (a NaN/Inf [g] at a non-selected or out-of-range position no longer poisons the table). *)
let try_rewrite_transposed_loop ~ienv (llc : t) : t option =
  match llc with
  | For_loop { index = k; from_; to_; body = Set { tn; idcs; llsc; _ }; _ } -> (
      let count, axis, only_plain = count_plain_iterator k idcs in
      match if count = 1 && only_plain then axis else None with
      | None -> None
      | Some dyn_axis ->
          let acc_is = is_get_cell ~tn ~idcs in
          let eval_prec = tn_prec tn in
          Option.bind (accumulation_contribution ~acc_is llsc) ~f:(fun contribution ->
              Option.bind
                (match_transposed_one_hot_contribution ~ienv ~eval_prec ~from_ ~to_ k contribution)
                ~f:(fun (index_expr, grad_arg) ->
                  let class_count = from_ + Indexing.Dims.get (Lazy.force tn.Tn.dims) dyn_axis in
                  (* The loop must span exactly [0, class_count) over the written axis; the index
                     expression is free of [k] by construction ([match_one_hot_cmpeq]); the
                     contribution must be loop-invariant and must not read (or re-write, via a
                     [Local_scope]) the scattered tensor, else dropping the per-row iterations could
                     change what it observes. *)
                  if from_ <> 0 || to_ <> class_count - 1 then None
                  else if scalar_mentions_symbol k (fst grad_arg) then None
                  else if scalar_mentions_tn ~merge_buffer:true tn (fst grad_arg) then None
                  else if scalar_mentions_tn ~merge_buffer:true tn (fst index_expr) then None
                  else
                    (* Neutralize the now-dead loop symbol at the dynamic axis. *)
                    let idcs = Indexing.Index_vec.with_axis idcs dyn_axis (Indexing.Fixed_idx 0) in
                    Some
                      (build_guarded_scatter ~ienv ~tn ~idcs ~dyn_axis ~index_expr ~grad_arg
                         ~class_count ~debug:""))))
  | _ -> None

let rewrite_one_hot_reductions ?(static_indices = []) (llc : t) : t =
  (* Keep the accumulator-shaped scope for both rounded ([Read_local_scope], gh-ocannl-2871) and
     unrounded ([Local_scope], gh-ocannl-2924) gathers: 1. Preserves accumulator residency
     ([C_syntax.scope_census] marks [id] in [accum], not [narrowing]) and scope precision narrowing
     whether bounds discharge the [Where] guard or not. 2. Preserves IEEE signed-zero semantics
     ([+0.0 + (-0.0) = +0.0]) matching the original zero-initialized reduction loop without
     depending on backend fast-math settings or settling table bounds. 3. Preserves the scope binder
     [id] for any sibling [Get_local id] reader. *)
  let accum_scope_body (id : scope_id) (gather : scalar_t) : t =
    let eval_prec = tn_prec id.tn in
    Seq
      ( Set_local (id, Constant 0.),
        Set_local (id, Binop (Ops.Add, (Get_local id, eval_prec), (gather, eval_prec))) )
  in
  let rec loop_proc ~ienv (llc : t) : t =
    match try_rewrite_materialized_loop ~ienv llc with
    | Some replacement -> replacement
    | None -> (
        match try_rewrite_transposed_loop ~ienv llc with
        | Some replacement -> replacement
        | None -> loop_unmatched ~ienv llc)
  and loop_unmatched ~ienv (llc : t) : t =
    match llc with
    | For_loop { index; from_; to_; _ } | Scan_loop { index; from_; to_; _ } ->
        (* The body sees the loop's binder; a scan's carried inits are outside it. *)
        let body_ienv = ienv_extend ienv index ~from_ ~to_ in
        map_stmt_children ~stmt:(loop_proc ~ienv:body_ienv) ~scalar:(loop_scalar ~ienv) llc
    | Tile_mma _ -> llc
    | _ -> map_stmt_children ~stmt:(loop_proc ~ienv) ~scalar:(loop_scalar ~ienv) llc
  and loop_read ~ienv (r : read) : read =
    match r with
    | Read_local_scope ({ id; body; _ } as scope) -> (
        (* Recurse into the body first so inner reductions are handled, then rewrite this scope.
           Under a rounding, a guarded gather ([Where]) or narrowing gather cannot replace the scope
           directly: keep the scope with its vocabulary loop replaced by [Set_local]. *)
        let body = loop_proc ~ienv body in
        match try_rewrite_local_scope ~ienv id body with
        | None -> Read_local_scope { scope with body }
        | Some gather -> Read_local_scope { scope with body = accum_scope_body id gather })
    | _ ->
        map_read_children ~stmt:(loop_proc ~ienv) ~scalar:(loop_scalar ~ienv)
          ~read:(loop_read ~ienv) r
  and loop_scalar ~ienv (llsc : scalar_t) : scalar_t =
    match llsc with
    | Local_scope ({ id; body; _ } as scope) -> (
        (* Recurse into the body first so inner reductions are handled, then rewrite this scope
           while keeping its accumulator shape (see [accum_scope_body]). *)
        let body = loop_proc ~ienv body in
        match try_rewrite_local_scope ~ienv id body with
        | None -> Local_scope { scope with body }
        | Some gather -> Local_scope { scope with body = accum_scope_body id gather })
    | _ ->
        map_scalar_children ~stmt:(loop_proc ~ienv) ~scalar:(loop_scalar ~ienv)
          ~read:(loop_read ~ienv) llsc
  in
  loop_proc ~ienv:(ienv_of_static_indices static_indices) llc
