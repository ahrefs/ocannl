open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision
open Ll_interval.For_low_level
open Ll_queries
open Ll_queries.For_low_level
open Ll_routine

(* Private mutable builder for {!trace_node_facts}'s single linear walk, frozen into immutable
   {!Ll_routine.traced_array} records inside persistent {!Ll_routine.traced_store} before returning
   (ahrefs/ocannl#1000 Slice 2 / row Y5a). *)
type traced_array_mut = {
  m_tn : Tn.t;
  mutable m_has_assignment : bool;
  mutable m_zero_initialized_by_code : bool;
  mutable m_zeroed_out : bool;
  mutable m_is_scalar_constexpr : bool;
  mutable m_is_accessing : bool;
  mutable m_is_complex : bool;
  mutable m_prefers_virtual_one_hot : bool;
  mutable m_has_non_one_hot_setter : bool;
  mutable m_is_range_producer : bool;
  mutable m_inline_reduction_extent : int;
  mutable m_read_by_other : bool;
  mutable m_setter_groups : read_charge list list;
}

let get_mut_node store tn =
  Hashtbl.find_or_add store tn ~default:(fun () ->
      {
        m_tn = tn;
        m_has_assignment = false;
        m_zero_initialized_by_code = false;
        m_zeroed_out = false;
        m_is_scalar_constexpr = false;
        m_is_accessing = false;
        m_is_complex = false;
        m_prefers_virtual_one_hot = false;
        m_has_non_one_hot_setter = false;
        m_is_range_producer = false;
        m_inline_reduction_extent = 1;
        m_read_by_other = false;
        m_setter_groups = [];
      })

let freeze_traced_array
    ({
       m_tn;
       m_has_assignment;
       m_zero_initialized_by_code;
       m_zeroed_out;
       m_is_scalar_constexpr;
       m_is_accessing;
       m_is_complex;
       m_prefers_virtual_one_hot;
       m_has_non_one_hot_setter;
       m_is_range_producer;
       m_inline_reduction_extent;
       m_read_by_other;
       m_setter_groups;
     } :
      traced_array_mut) : traced_array =
  {
    tn = m_tn;
    has_assignment = m_has_assignment;
    zero_initialized_by_code = m_zero_initialized_by_code;
    zeroed_out = m_zeroed_out;
    read_before_write = false;
    read_only = false;
    is_scalar_constexpr = m_is_scalar_constexpr;
    is_accessing = m_is_accessing;
    is_complex = m_is_complex;
    prefers_virtual_one_hot = m_prefers_virtual_one_hot;
    has_non_one_hot_setter = m_has_non_one_hot_setter;
    is_range_producer = m_is_range_producer;
    inline_reduction_extent = m_inline_reduction_extent;
    read_by_other = m_read_by_other;
    setter_groups = m_setter_groups;
    inline_fanin = 1;
  }

(* Read-only scalar-expression classifiers: [is_constexpr_comp] and [is_one_hot_selector_assignment]
   run only inside [trace_node_facts]'s builder walk, while [is_accessing_comp] and
   [is_complex_comp] are shared with [template_facts] over frozen [traced_store] via boolean field
   projections. Absent nodes default to [false]. *)
let is_constexpr_comp (builder : (Tn.t, traced_array_mut) Hashtbl.t) llsc =
  let rec loop llsc =
    match llsc with
    | Get_local { tn; _ }
    | Local_scope { id = { tn; _ }; _ }
    | Get (tn, _)
    | Get_merge_buffer (tn, _) ->
        Option.exists (Hashtbl.find builder tn) ~f:(fun t -> t.m_is_scalar_constexpr)
    | Get_dynamic _ | Embed_index _ -> false (* a runtime gather or index is never a constexpr *)
    | _ -> not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non loop) llsc)
  in
  loop llsc

let is_accessing_comp ~is_scalar_constexpr ~is_accessing llsc =
  let rec loop llsc =
    match llsc with
    | Get_local { tn; _ } | Local_scope { id = { tn; _ }; _ } -> is_accessing tn
    | Get (tn, _) -> not (is_scalar_constexpr tn)
    | Get_dynamic _ | Get_merge_buffer _ ->
        true (* accesses a table at a runtime index or reads the merge buffer *)
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:loop llsc
  in
  loop llsc

let is_complex_comp ~is_scalar_constexpr ~is_accessing ~is_complex llsc =
  match llsc with
  | Get_local { tn; _ } | Local_scope { id = { tn; _ }; _ } -> is_complex tn
  | _ ->
      exists_scalar_children ~stmt:(Fn.const false)
        ~scalar:(is_accessing_comp ~is_scalar_constexpr ~is_accessing)
        llsc

let is_scalar_dims tn = Indexing.Dims.for_all ~f:(( = ) 1) @@ Lazy.force tn.Tn.dims

type capture_candidate = { candidate_tn : Tn.t; fixed_index_capture : bool }

(* Records [tn] as a candidate owner of each loop symbol appearing in its assignment indices.
   Multiple tensors may share a symbol (e.g. Block/concat lowering): all are recorded, in first-seen
   (trace) order and deduplicated, so that [virtual_llc] can store one computation per candidate.
   See #134. *)
let track_symbol reverse_node_map tn idcs ~(enclosing : Access_fold.binder list) =
  let add_registration s fixed_index_capture =
    let existing = Hashtbl.find reverse_node_map s |> Option.value ~default:[] in
    match List.find existing ~f:(fun c -> Tn.equal c.candidate_tn tn) with
    | None ->
        Hashtbl.set reverse_node_map ~key:s
          ~data:(existing @ [ { candidate_tn = tn; fixed_index_capture } ])
    | Some c when c.fixed_index_capture && not fixed_index_capture ->
        (* An indexed registration retains the existing capture rule if both kinds meet here. *)
        Hashtbl.set reverse_node_map ~key:s
          ~data:
            (List.map existing ~f:(fun c ->
                 if Tn.equal c.candidate_tn tn then { c with fixed_index_capture = false } else c))
    | Some _ -> ()
  in
  let add s = add_registration s false in
  Indexing.Index_vec.iter idcs ~f:(fun idx -> List.iter (Indexing.symbols_of_index idx) ~f:add);
  (* A symbol-free output has no indexing loop to own its capture. Capture at the outermost
     enclosing loop instead, keeping the whole reduction/repetition in the replay (gh-ocannl-2149).
     Without this, per-statement storage loses its binders and refuses valid extent-1 reductions. *)
  if
    Indexing.Index_vec.for_all idcs ~f:(function
      | Indexing.Fixed_idx _ | Indexing.Sub_axis -> true
      | _ -> false)
  then Option.iter (List.last enclosing) ~f:(fun b -> add_registration b.index true)

(* task-73617488: true when a [Set] assignment is a one-hot selector producer. Recognises two forms:
   - Direct: the [llsc] is [Cmpeq(Embed_index (Iterator k), expr_free_of_k)] (or unit-affine). -
   Indirect: one side is [Get(range_tn, [|Iterator k|])] where [range_tn.is_range_producer] is true,
   meaning it was set from a bare [Embed_index] (the [Range_over_offsets] lowering). [virtual_llc]
   will inline such a tensor to [Embed_index k] so the gather rewrite fires. [traced_store] is
   consulted to classify the indirect case. [Set_from_vec] is never a one-hot selector (the caller
   sets [has_non_one_hot_setter] instead). *)
let is_one_hot_selector_assignment (builder : (Tn.t, traced_array_mut) Hashtbl.t)
    ~(idcs : Indexing.Index_vec.t) (llsc : scalar_t) : bool =
  let is_range_side k expr =
    is_embedded_range_iterator k expr
    ||
    match expr with
    | Get (rtn, inner_idcs) when Indexing.Index_vec.length inner_idcs = 1 -> (
        match Indexing.Index_vec.get inner_idcs 0 with
        | Indexing.Iterator k' when Indexing.equal_symbol k k' ->
            (* Only accept a tensor that was itself assigned from Embed_index (a real range
               producer). Read-only inputs and arbitrary computed tensors are NOT range producers
               even if they happen to be non-complex and non-accessing. *)
            Option.exists (Hashtbl.find builder rtn) ~f:(fun rt -> rt.m_is_range_producer)
        | _ -> false)
    | _ -> false
  in
  Indexing.Index_vec.exists idcs ~f:(function
    | Indexing.Iterator k -> (
        match llsc with
        | Binop (Ops.Cmpeq, (a, _), (b, _)) ->
            (is_range_side k a && not (scalar_mentions_symbol k b))
            || (is_range_side k b && not (scalar_mentions_symbol k a))
        | _ -> false)
    | _ -> false)

(* The affine form of an access position component as the retired concrete tracer evaluated it:
   statics contribute 0 (they are fixed per routine invocation, so equal statics cancel and distinct
   statics are conflated — mirroring the tracer's statics-pinned-to-0 environment). [None] =
   uninterpretable component. Shared by the read-modify-write exemption of [trace_node_facts],
   [read_multiplicity_query] and [reads_covered_query]. *)
let norm_position_comp ~statics_set (idx : Indexing.axis_index) =
  let drop_statics symbols =
    List.filter (Indexing.coalesce_affine_terms symbols) ~f:(fun (_, s) ->
        not (Set.mem statics_set s))
    |> List.sort ~compare:[%compare: int * Indexing.symbol]
  in
  Option.map (Indexing.affine_terms idx) ~f:(fun (terms, offset) -> (drop_statics terms, offset))

(* Whether two access positions denote the same cell at every iteration: per-axis affine-form
   equality with statics zeroed. The [inline_complex_computations] exemption ("a read at the
   enclosing statement's write position is a read-modify-write self-read, not a visit") compares
   positions with this — whichever nodes the two accesses touch, exactly as the retired tracer
   compared concrete index vectors. [?dyn_axis] leaves that slot out of the comparison: a caller
   passes it only for two maps whose dynamic coordinates along it are already known to agree, where
   both slots hold the placeholder rather than a position (gh-ocannl-1244). *)
let same_position ?dyn_axis ~statics_set (m : Indexing.Index_vec.t) (m' : Indexing.Index_vec.t) =
  Indexing.Index_vec.length m = Indexing.Index_vec.length m'
  && Indexing.Index_vec.for_alli m ~f:(fun i a ->
      Option.exists dyn_axis ~f:(Int.equal i)
      ||
      match
        ( norm_position_comp ~statics_set a,
          norm_position_comp ~statics_set (Indexing.Index_vec.get m' i) )
      with
      | Some fa, Some fb -> [%equal: (int * Indexing.symbol) list * int] fa fb
      | _ -> false)

let select_arm_is_load_free scalar =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Skip;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Visit;
    }
  in
  let hooks =
    {
      (hooks ()) with
      scalar =
        (fun _ load_free -> function
          | Get _ | Get_dynamic _ | Get_merge_buffer _ -> Prune false
          | Local_scope _ | Get_local _ | Round_read _ | Constant _ | Constant_bits _
          | Embed_index _ | Ternop _ | Binop _ | Unop _ ->
              if load_free then Continue true else Prune false);
      statement =
        (fun _ load_free stmt ->
          match classify_statement stmt with
          | Zero_write _ | Indexed_write _ | Dynamic_write _ | Cooperative_write _ | Sync_effect
          | Opaque_effect ->
              Prune false
          | Benign | Structural | Local_write | Local_decl | Guard | Scan ->
              if load_free then Continue true else Prune false);
    }
  in
  fold_scalar ~policy ~hooks ~init:true scalar

(* See the interface: the select a backend may render as a branchless blend (gh-ocannl-1622). Ahead
   of the read collector, which charges such a select's arms by their union on a blending backend
   (gh-ocannl-1775). *)
let speculable_select ~(cond : scalar_t) ~(arms : scalar_arg list) =
  (* Whether evaluating [s] RENDERED AT [prec] is safe whatever the select's condition is. The
     precision is the one [C_syntax.pp_scalar_op] renders each operand at -- the operator's own for
     a homogeneous operator, the operand's for a heterogeneous one, and for a [Where] its own
     precision for the condition and the operator's for the arms -- never the operand's stored
     annotation, which a homogeneous operator overrides: an integer division the annotation calls
     f32 renders as C integer division, and traps on a zero divisor (review round 1). *)
  let rec safe prec (s : scalar_t) =
    match s with
    | Get _ | Get_local _ | Get_merge_buffer _ | Local_scope _ | Constant _ | Constant_bits _
    | Embed_index _ ->
        true
    | Get_dynamic _ -> false
    | Ternop (op, (a, pa), (b, pb), (c, pc)) -> (
        let ps = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| pa; pb; pc |] in
        (* A nested select is walked whole: once the enclosing arm evaluates eagerly, its condition
           can hold where the enclosing one did not, so everything its arms evaluate is reachable
           (review round 2) -- even while it keeps short-circuiting itself. *)
        match Ops.ternop_conditionality op with
        | Ops.All_three | Ops.Cond_and_one_arm -> safe ps.(0) a && safe ps.(1) b && safe ps.(2) c)
    | Binop ((Ops.Div | Ops.Mod), _, _) when not (Ops.is_float prec) -> false
    | Binop (op, (a, pa), (b, pb)) -> (
        let ps = operand_eval_precisions ~eval:prec (Ops.Binop op) [| pa; pb |] in
        match Ops.binop_conditionality op with
        (* A gated operand is reachable, as a nested select's arms are. *)
        | Ops.Both_operands | Ops.Gated_second -> safe ps.(0) a && safe ps.(1) b
        | Ops.Only_first -> safe ps.(0) a
        | Ops.Only_second -> safe ps.(1) b)
    | Round_read (r, t) -> safe t (scalar_of_read r)
    | Unop (op, (a, pa)) ->
        let ps = operand_eval_precisions ~eval:prec (Ops.Unop op) [| pa |] in
        safe ps.(0) a
  in
  (not (cond_mentions_index cond)) && List.for_all arms ~f:(fun (s, prec) -> safe prec s)

(* gh-ocannl-1451: the one read collector -- the tensor nodes one evaluation of a setter of [self]
   loads, as the transitive inline-fanin guard (gh-573) charges them. Shared by [trace_node_facts]'
   per-setter [setter_groups] and the guard's replay of a computation an earlier routine stored, so
   the two can no longer drift. Its algebra: - a [Get] or [Get_dynamic] of a node other than [self]
   is a contributor (a gather is a read of its table, recorded after its index expression, which
   evaluates first; gh-ocannl-1327); - a projection's discarded operand is not evaluated, a gated
   binary operand is charged (its worst case evaluates both), and merge-buffer reads are not
   contributors: a merge-buffer read loads a materialized copy, never inlining the source's
   computation; - a [Cond_and_one_arm] ternary's arms are kept apart, as a
   {!Ll_routine.select_charge} ({!resolve_charge} reads them); - [Local_scope] bodies hoist to
   statement level, so their reads join the STATEMENT sink, never an arm's: exact under a gate,
   whose hoisted definitions run unconditionally, and an upper charge under a short-circuiting
   [Where], whose arm definitions run under its condition (gh-ocannl-2145); - a dead loop's body
   replays zero times, and a [Tile_mma] (constructed after the analyses) is opaque; - each
   contributor's distinct sites at its level are kept ({!Ll_queries.Read_site}, gh-ocannl-2196):
   [a[j] + a[j+dim]] evaluates two cells of [a], so two of its alternatives, where the same index
   twice is one cell. The level is the sink the read joins, so two arms of one select never pair,
   while a read beside a [Local_scope] body's does. A re-read across levels -- an arm re-reading a
   site of the statement or of an enclosing arm -- is the same cell, and {!resolve_alternatives}
   does not expand it again (gh-ocannl-2228). A site whose index mentions a loop the evaluation
   iterates is [Iterated], charged every alternative: a loop inside the right-hand side, or one
   absent from [self]'s written indices -- the caller's [~iterated] for a setter's enclosing
   reduction, a stored computation's loops outside its [self] write. *)
type eval_reads = {
  e_stmt : read_charge;
  e_cur : read_charge;
  e_saved : read_charge list;
  e_defining : Set.M(Indexing.Symbol).t;
      (** The index symbols of the innermost [self] write met: its loops pick the cell, one per
          evaluation, so they are not iterated by it. *)
}

let empty_charge = { loads = Set.empty (module Tn); sites = Map.empty (module Tn); selects = [] }

let merge_charges a b =
  {
    loads = Set.union a.loads b.loads;
    sites = Map.merge_skewed a.sites b.sites ~combine:(fun ~key:_ s1 s2 -> Set.union s1 s2);
    selects = a.selects @ b.selects;
  }

let eval_reads_traversal ~self ~iterated =
  let open Access_fold in
  let policy = live in
  (* gh-ocannl-2196: a site whose index mentions a loop the evaluation itself iterates -- one inside
     the right-hand side (a [Local_scope] body's), or an enclosing loop absent from [self]'s own
     indices (a reduction, [iterated] where the caller knows it) -- reads a cell per trip. *)
  let iterates (ctx : context) acc idcs =
    Indexing.Index_vec.exists idcs ~f:(fun idx ->
        List.exists (Indexing.symbols_of_index idx) ~f:(fun s ->
            Set.mem iterated s
            || List.exists ctx.loops ~f:(fun (b : binder) -> Indexing.equal_symbol b.index s)
               && not (Set.mem acc.e_defining s)))
  in
  let contributor ctx acc q idcs site =
    let site = if iterates ctx acc idcs then Read_site.Iterated site else Read_site.Direct site in
    if Tn.equal q self then acc
    else
      let sites =
        Map.update acc.e_cur.sites q ~f:(function
          | None -> Set.singleton (module Read_site) site
          | Some s -> Set.add s site)
      in
      { acc with e_cur = { acc.e_cur with loads = Set.add acc.e_cur.loads q; sites } }
  in
  let hooks =
    {
      (hooks ()) with
      statement =
        (fun _ acc stmt ->
          match stmt with
          | Tile_mma _ -> Prune acc
          | (Set { tn; idcs; _ } | Set_from_vec { tn; idcs; _ }) when Tn.equal tn self ->
              Continue
                {
                  acc with
                  e_defining =
                    Set.of_list
                      (module Indexing.Symbol)
                      (List.concat_map (Indexing.Index_vec.to_list idcs)
                         ~f:Indexing.symbols_of_index);
                }
          | _ -> Continue acc);
      scalar =
        (fun _ acc sc ->
          match sc with
          | Local_scope _ ->
              Continue { acc with e_cur = empty_charge; e_saved = acc.e_cur :: acc.e_saved }
          | _ -> Continue acc);
      after_scalar =
        (fun ctx acc sc ->
          match direct_read sc with
          | Some (q, idcs, site) -> contributor ctx acc q idcs site
          | None -> (
              match sc with
              | Local_scope _ -> (
                  match acc.e_saved with
                  | cur :: saved ->
                      {
                        acc with
                        e_stmt = merge_charges acc.e_stmt acc.e_cur;
                        e_cur = cur;
                        e_saved = saved;
                      }
                  | [] -> assert false)
              | _ -> acc));
      branches =
        (fun _ acc ~select arms ->
          let speculable =
            match select with
            | Ternop (_, (cond, _), b, c) -> speculable_select ~cond ~arms:[ b; c ]
            | _ -> false
          in
          let acc', arm_charges =
            List.fold arms ~init:(acc, []) ~f:(fun (acc', charges) arm ->
                let r = arm { acc' with e_cur = empty_charge } in
                ({ r with e_cur = acc.e_cur }, r.e_cur :: charges))
          in
          let select = { speculable; arms = List.rev arm_charges } in
          { acc' with e_cur = { acc.e_cur with selects = acc.e_cur.selects @ [ select ] } });
    }
  in
  ( policy,
    hooks,
    {
      e_stmt = empty_charge;
      e_cur = empty_charge;
      e_saved = [];
      e_defining = Set.empty (module Indexing.Symbol);
    } )

let eval_reads_result r = merge_charges r.e_stmt r.e_cur

(* See the comment above [eval_reads]. *)
let read_charge ?(iterated = Set.empty (module Indexing.Symbol)) ~(self : Tn.t) (llsc : scalar_t) :
    read_charge =
  let policy, hooks, init = eval_reads_traversal ~self ~iterated in
  eval_reads_result (Access_fold.fold_scalar ~policy ~hooks ~init llsc)

let read_charge_of_proc ~(self : Tn.t) (code : t) : read_charge =
  let policy, hooks, init =
    eval_reads_traversal ~self ~iterated:(Set.empty (module Indexing.Symbol))
  in
  eval_reads_result (Access_fold.fold ~policy ~hooks ~init code)

(* gh-ocannl-1874: a charge's contributors, each load folded in by [expand] (the transitive guard
   expands a virtual dependency into its own fan-in; the plain reading adds the node itself). A
   select [~blends] (when the backend charges an arm union, gh-ocannl-1775) renders as a blend --
   one {!speculable_select} admits -- evaluates every arm and is charged their union. Any other
   select evaluates exactly one arm per visit, so one arm is charged, not the union -- two arms each
   within the cap must not jointly trip it: the arm whose EXPANDED reads, joined with what this
   evaluation has already been charged, are the most. Choosing after expansion is the point: an arm
   loading fewer nodes directly can load more once a virtual dependency's computation is inlined
   into it, and a choice made on direct loads under-counts there. The loads of a level are charged
   before its selects, so an arm re-reading a node already loaded adds nothing.

   gh-ocannl-2098: the result is EVERY tied widest alternative, not one of them. Keeping the first
   arm on a tie let the spelling of a select decide its charge: [where m (x+y) (y+z)] and [where
   (not m) (y+z) (x+y)] kept different contributors, so a consumer also loading [x] and [w] cost 4
   or 5. The alternatives are a beam: each takes the level's loads, a short-circuiting select
   continues every alternative through every arm, and only the widest survive each step,
   deduplicated and in {!Set.compare_direct} order -- a function of the program's sets, never of arm
   order. That also keeps a later select's charge from depending on which tie an earlier one took.

   gh-ocannl-2128: the beam keeps every MAXIMAL alternative, not only the widest: a narrower path
   can be the widest once a consumer joins its own loads ([where m (x+y) z] read beside [x], [y] and
   [w] costs 5 on the cells taking [z], where the wider arm costs 4). Pruning to the antichain under
   inclusion is exact -- [A ⊆ B] implies [A ∪ X ⊆ B ∪ X], so a dominated set never wins later -- and
   {!resolve_alternatives} returns it; {!resolve_charge} keeps its widest members. The growth is
   bounded by {!max_fanin_alternatives}: past it the narrowest tail is unioned into one alternative,
   a superset of real paths, which can only over-charge (the materializing direction). Each
   alternative is otherwise a path some visit runs. The admission ([speculable]) is judged before
   inlining and at the arms' own annotations, while the renderer judges it after virtualization at
   the select's compute precision (and HIP keeps [?:] over a NaN literal): the difference errs only
   toward the union -- inlining can add an index to a condition or a gather to an arm, never remove
   one -- the materializing direction the guard takes for undecided dependencies too. *)
let max_fanin_alternatives = 8

(* By cardinality descending, then [Set.compare_direct]: a function of the sets, never of their
   order. A set is dominated only by a strictly larger one or an equal one, both earlier. *)
let compare_alternatives a b =
  match Int.compare (Set.length b) (Set.length a) with 0 -> Set.compare_direct a b | c -> c

let antichain alts =
  List.dedup_and_sort alts ~compare:compare_alternatives
  |> List.fold ~init:[] ~f:(fun kept s ->
      if List.exists kept ~f:(fun k -> Set.is_subset s ~of_:k) then kept else s :: kept)
  |> List.rev

(* The antichain, at most {!max_fanin_alternatives} long, and whether the cap merged a tail. *)
let cap_alternatives alts =
  let alts = antichain alts in
  if List.length alts <= max_fanin_alternatives then (alts, false)
  else
    let kept, rest = List.split_n alts (max_fanin_alternatives - 1) in
    (antichain (List.fold rest ~init:(Set.empty (module Tn)) ~f:Set.union :: kept), true)

let widest_alternatives alts =
  let width = List.fold alts ~init:0 ~f:(fun w s -> Int.max w (Set.length s)) in
  List.filter alts ~f:(fun s -> Set.length s = width)
  |> List.dedup_and_sort ~compare:Set.compare_direct

(* gh-ocannl-2196: how many of [q]'s alternatives one evaluation at this level runs -- one per
   distinct site, each a cell of its own. Past {!max_fanin_alternatives} sites nothing changes: a
   node keeps at most that many alternatives, so that many expansions already reach their union.
   gh-ocannl-2228: a site in [enclosing] -- one an enclosing level of the same evaluation (the
   statement, or an arm holding this select) already read -- is the same cell, whose alternative
   every path entering this level already carries, so it runs nothing new: an arm re-reading only
   such sites costs [0]. An [Iterated] enclosing site already reached the union. *)
let site_multiplicity ~(enclosing : Set.M(Read_site).t Map.M(Tn).t) (c : read_charge) q =
  let iterated = Set.exists ~f:(function Read_site.Iterated _ -> true | _ -> false) in
  let seen = Option.value (Map.find enclosing q) ~default:(Set.empty (module Read_site)) in
  match Map.find c.sites q with
  | None -> 1
  | Some _ when iterated seen -> 0
  | Some s ->
      let fresh = Set.diff s seen in
      if iterated fresh then max_fanin_alternatives
      else Int.min (Set.length fresh) max_fanin_alternatives

(* [resolve_alternatives] continuing from [init] instead of the empty evaluation: the setters of one
   write-overlap group replay in sequence (gh-ocannl-2228), each path through the next setter joined
   to each the earlier ones left. The enclosing sites start empty for each setter: two setters'
   equal index expressions need not name one cell. *)
let resolve_alternatives_from ~blends ~expand ~init (c : read_charge) : Set.M(Tn).t list =
  let prune alts = fst (cap_alternatives alts) in
  let rec go ~enclosing alts c =
    let alts =
      Set.fold c.loads ~init:alts ~f:(fun alts q ->
          (* A node read at [k] distinct sites is expanded [k] times, pruned after each: the
             antichain of every union of [k] of its alternatives, repetition allowed, so the widest
             is the max over [k]-multisets -- exact where which cell runs which alternative is
             unknown, and never past the union of them all. A step that changes nothing is a
             fixpoint of the (deterministic) step, so the rest are skipped: a dependency with one
             alternative, the common case of an iterated read, costs two expansions. *)
          let step alts = prune (List.concat_map alts ~f:(fun acc -> expand acc q)) in
          let rec repeat n alts =
            if n = 0 then alts
            else
              let alts' = step alts in
              if List.equal Set.equal alts alts' then alts else repeat (n - 1) alts'
          in
          match site_multiplicity ~enclosing c q with 0 -> alts | k -> repeat (k - 1) (step alts))
    in
    (* Every alternative leaving the loads above carries their expansion, so the arms below see
       these sites as already read; sibling arms and sibling selects do not (a path carries one
       arm), so their re-reads stay charged -- the materializing direction. *)
    let enclosing = Map.merge_skewed enclosing c.sites ~combine:(fun ~key:_ a b -> Set.union a b) in
    List.fold c.selects ~init:alts ~f:(fun alts s ->
        if blends && s.speculable then List.fold s.arms ~init:alts ~f:(go ~enclosing)
        else if List.is_empty s.arms then alts
        else prune (List.concat_map s.arms ~f:(go ~enclosing alts)))
  in
  go ~enclosing:(Map.empty (module Tn)) init c

let resolve_alternatives ~blends ~expand (c : read_charge) : Set.M(Tn).t list =
  resolve_alternatives_from ~blends ~expand ~init:[ Set.empty (module Tn) ] c

let resolve_charge ~blends ~expand (c : read_charge) : Set.M(Tn).t list =
  widest_alternatives (resolve_alternatives ~blends ~expand:(fun acc q -> [ expand acc q ]) c)

(* gh-ocannl-2228: the write a setter statement makes, as the affine engine reads it -- the fields
   {!Affine.may_touch_same_cell} consults: the map, the enclosing loops (outermost first) and a
   vectorized write's run. Built at the setter itself, so no association with another walk's
   accesses is needed. *)
let setter_write_access ~(tn : Tn.t) ~idcs ~vec_len ~loops : Tn.t Affine.access =
  {
    Affine.a_tn = tn;
    a_map = idcs;
    a_write = true;
    a_dyn_axis = None;
    a_whole = false;
    a_vec_last = vec_len > 0;
    a_vec_len = vec_len;
    a_guarded = false;
    a_gated = false;
    a_rmw = false;
    a_val_syms = [];
    a_stmt_write = None;
    a_loops = loops;
    a_path = [];
  }

(* Whether a charge loads nothing whichever way its selects go: a constant init, a [Zero_out]. *)
let rec loads_nothing (c : read_charge) =
  Set.is_empty c.loads && List.for_all c.selects ~f:(fun s -> List.for_all s.arms ~f:loads_nothing)

(* gh-ocannl-2228: [items] (in program order) partitioned into the connected components of [touch]
   -- two items whose writes may share a cell are in one group, transitively -- each group in
   program order, the groups ordered by their first member. Different groups write disjoint cells.
   An item whose charge loads nothing touches nothing: it adds no load to a group, so it must not
   bridge two (a whole-node init before a concat's components). *)
let write_overlap_groups (items : ('w * read_charge) list) ~(touch : 'w -> 'w -> bool) =
  let items = Array.of_list items in
  let n = Array.length items in
  let parent = Array.init n ~f:Fn.id in
  let rec find i = if parent.(i) = i then i else find parent.(i) in
  for i = 0 to n - 1 do
    for j = i + 1 to n - 1 do
      let ri = find i and rj = find j in
      let (wi, ci), (wj, cj) = (items.(i), items.(j)) in
      if ri <> rj && (not (loads_nothing ci)) && (not (loads_nothing cj)) && touch wi wj then
        parent.(Int.max ri rj) <- Int.min ri rj
    done
  done;
  let groups = Hashtbl.create (module Int) in
  for i = n - 1 downto 0 do
    Hashtbl.add_multi groups ~key:(find i) ~data:items.(i)
  done;
  Hashtbl.to_alist groups
  |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)
  |> List.map ~f:(fun (_, g) -> List.map g ~f:snd)

(* Each enclosing loop binder mapped to its full trip count, an inner binder shadowing an outer one.
   Shared by {!trace_node_facts} and {!Ll_capture.For_low_level.check_and_store_virtual}. *)
let binder_widths (ctx : Access_fold.context) =
  List.fold_right ctx.loops
    ~init:(Map.empty (module Indexing.Symbol))
    ~f:(fun (b : Access_fold.binder) m ->
      Map.set m ~key:b.index
        ~data:(Option.value (checked_loop_width b.from_ b.to_) ~default:Int.max_value))

(* Structural facts pass (gh-554): a single non-enumerating program-order traversal computing the
   per-node facts of {!Ll_routine.traced_array} that are not affine questions — setter/reader
   structure, scalar-constexpr and one-hot classifications, reduction extents, loop-symbol ownership
   and the merge node. Each statement is visited exactly once (the retired concrete-index tracer's
   [first_visit] pass); the per-cell visit counts and read-before-write facts the tracer sampled by
   enumerating loop iterations are answered exactly by the affine queries instead
   ({!Ll_placement.For_low_level.read_multiplicity_query}, {!Ll_placement.reads_covered_query},
   consumed by {!Ll_placement.For_low_level.decide_placements}).

   gh-ocannl-1451: the traversal is {!Access_fold}'s (dead loops skipped, projection-discarded
   operands skipped, both [Where] arms and scope bodies visited, scan inits as scalars outside the
   scan's binder), and a setter's fan-in sink is {!read_charge}. A write this pass does not know --
   anything {!direct_write} classifies as a write besides [Set], [Set_from_vec] and [Zero_out] -- is
   refused rather than silently passed over. *)
let trace_node_facts ~static_indices llc :
    traced_store * capture_candidate list Map.M(Indexing.Symbol).t * Tn.t option =
  let builder : (Tn.t, traced_array_mut) Hashtbl.t = Hashtbl.create (module Tnode) in
  let reverse_node_map : (Indexing.symbol, capture_candidate list) Hashtbl.t =
    Hashtbl.create (module Indexing.Symbol)
  in
  let merge_node_ref = ref None in
  let is_scalar_constexpr tn =
    Option.exists (Hashtbl.find builder tn) ~f:(fun t -> t.m_is_scalar_constexpr)
  in
  let is_accessing tn = Option.exists (Hashtbl.find builder tn) ~f:(fun t -> t.m_is_accessing) in
  let is_complex tn = Option.exists (Hashtbl.find builder tn) ~f:(fun t -> t.m_is_complex) in
  let statics_set = Indexing.statics_set static_indices in
  (* Nodes with a non-exempt read seen so far, in program order — the first-touch state behind
     [is_scalar_constexpr] and [zero_initialized_by_code] (the tracer's accesses-empty test). *)
  let read_seen = Hash_set.create (module Tnode) in
  (* Concat indices are eliminated during lowering (concatenation lowers to sequenced components);
     one reaching this pass would survive to codegen, which has no rendering for it. Reject loudly,
     as the retired tracer's concrete-index evaluator did. *)
  let check_no_concat idcs =
    Indexing.Index_vec.iter idcs ~f:(function
      | Indexing.Concat _ ->
          invalid_arg
            "BUG: Concat index encountered during virtualization - should have been eliminated \
             during lowering"
      | _ -> ())
  in
  (* At a setter, the fiber cardinality of the LHS map over the enclosing binder box — the product
     over symbols absent from the LHS indices — is the recompute cost (per read site) of inlining
     that setter's computation (gh-494: {!Affine.fiber_cardinality}; the exact-vs-lower-bound
     distinction is not needed here, the absent-symbol product is the cost either way). *)
  let reduction_extent loop_ranges idcs =
    match Affine.fiber_cardinality ~domain:(Map.to_alist loop_ranges) idcs with
    | `Exact n | `At_least n -> n
  in
  (* The innermost enclosing statement's write target, when that statement is a [Set] or
     [Set_from_vec]: a read in its right-hand side is a read by the setter itself. A [Local_scope]
     body's statements, an [If] condition and a scan's inits push [None]. *)
  let lhs : (Tn.t * Indexing.Index_vec.t) option list ref = ref [] in
  let current_lhs () = match !lhs with top :: _ -> top | [] -> None in
  (* gh-ocannl-2228: each node's setters with their write accesses, latest first; grouped by write
     overlap into [setter_groups] once the walk is done. *)
  let setters : (Tn.t, (Tn.t Affine.access * read_charge) list) Hashtbl.t =
    Hashtbl.create (module Tnode)
  in
  let setter_facts ?(vec_len = 0) (ctx : Access_fold.context) ~tn ~idcs ~(rhs : scalar_t) =
    let traced : traced_array_mut = get_mut_node builder tn in
    let loop_ranges = binder_widths ctx in
    (* gh-ocannl-2196: the enclosing loops absent from the written indices are a reduction one read
       of a cell replays, so a site mentioning one reads a cell per trip. *)
    let iterated =
      let own =
        Set.of_list
          (module Indexing.Symbol)
          (List.concat_map (Indexing.Index_vec.to_list idcs) ~f:Indexing.symbols_of_index)
      in
      Map.keys loop_ranges
      |> List.filter ~f:(fun s -> not (Set.mem own s))
      |> Set.of_list (module Indexing.Symbol)
    in
    let write =
      setter_write_access ~tn ~idcs ~vec_len
        ~loops:
          (Affine.Loop_chain.of_bindings_exn
             (List.rev_map ctx.loops ~f:(fun (b : Access_fold.binder) ->
                  (b.index, (b.from_, b.to_)))))
    in
    Hashtbl.add_multi setters ~key:tn ~data:(write, read_charge ~iterated ~self:tn rhs);
    traced.m_inline_reduction_extent <-
      max traced.m_inline_reduction_extent (reduction_extent loop_ranges idcs);
    (traced, loop_ranges)
  in
  let open Access_fold in
  let policy = live in
  let statement _ () (stmt : t) =
    (match classify_statement stmt with
    | Zero_write tn ->
        let traced : traced_array_mut = get_mut_node builder tn in
        if (not traced.m_has_assignment) && not (Hash_set.mem read_seen tn) then (
          traced.m_zero_initialized_by_code <- true;
          traced.m_is_accessing <- false;
          traced.m_is_complex <- false;
          if is_scalar_dims tn then traced.m_is_scalar_constexpr <- true);
        traced.m_zeroed_out <- true
    | Indexed_write (_, idcs) -> (
        match stmt with
        | Set _ | Set_from_vec _ -> check_no_concat idcs
        | _ -> invalid_arg "Low_level.trace_node_facts: a write this pass does not trace reached it"
        )
    | Dynamic_write _ ->
        (* gh-466: [rewrite_one_hot_reductions] constructs [Set_dynamic] after fact tracing. *)
        invalid_arg "Low_level.trace_node_facts: Set_dynamic reached fact tracing"
    | Cooperative_write _ ->
        (* Schedule transforms construct [Tile_mma] after the optimization pipeline ran; it never
           reaches fact tracing. *)
        invalid_arg "Low_level.trace_node_facts: Tile_mma reached the optimization pipeline"
    | Benign | Structural | Local_write | Local_decl | Guard | Scan | Sync_effect | Opaque_effect ->
        ());
    lhs :=
      (match stmt with
      | Set { tn; idcs; _ } | Set_from_vec { tn; idcs; _ } -> Some (tn, idcs)
      | _ -> None)
      :: !lhs;
    Continue ()
  in
  let after_statement ctx () (stmt : t) =
    lhs := List.tl_exn !lhs;
    match stmt with
    | Set { tn; idcs; llsc; debug = _ } ->
        let traced, loop_ranges = setter_facts ctx ~tn ~idcs ~rhs:llsc in
        if (not traced.m_has_assignment) && (not (Hash_set.mem read_seen tn)) && is_scalar_dims tn
        then
          (* An assignment re-executed by an enclosing loop is not a single constant assignment (the
             retired tracer cleared the flag on the statement's second enumerated visit). *)
          traced.m_is_scalar_constexpr <-
            Map.for_all loop_ranges ~f:(fun w -> w <= 1) && is_constexpr_comp builder llsc
        else if traced.m_has_assignment then traced.m_is_scalar_constexpr <- false;
        traced.m_is_accessing <-
          traced.m_is_accessing || is_accessing_comp ~is_scalar_constexpr ~is_accessing llsc;
        traced.m_is_complex <-
          traced.m_is_complex || is_complex_comp ~is_scalar_constexpr ~is_accessing ~is_complex llsc;
        traced.m_has_assignment <- true;
        (* task-73617488: track range producers (assigned purely from Embed_index) so the indirect
           arm of is_one_hot_selector_assignment can identify them precisely. *)
        (match llsc with
        | Embed_index _ -> traced.m_is_range_producer <- true
        | _ -> ());
        (* task-73617488: track whether all setters are one-hot selector assignments so the
           virtualizer can exempt this tensor from the visit-count Never_virtual rule. *)
        if is_one_hot_selector_assignment builder ~idcs llsc then
          traced.m_prefers_virtual_one_hot <- true
        else traced.m_has_non_one_hot_setter <- true;
        (* Track which tensors use which loop symbol. Multiple tensors may legitimately share a
           symbol (e.g. Block/concat lowering); all of them are recorded as candidate owners in
           first-seen (trace) order. Sharing a symbol no longer marks tensors [is_complex] -- only
           genuine computation complexity does (see #134). *)
        track_symbol reverse_node_map tn idcs ~enclosing:ctx.loops
    | Set_from_vec { tn; idcs; length; vec_unop = _; arg = arg, _; debug = _ } ->
        let traced, _ = setter_facts ~vec_len:length ctx ~tn ~idcs ~rhs:arg in
        (* Vector operations cannot be scalar constexpr or one-hot selectors. *)
        traced.m_is_scalar_constexpr <- false;
        traced.m_has_non_one_hot_setter <- true;
        traced.m_is_accessing <-
          traced.m_is_accessing || is_accessing_comp ~is_scalar_constexpr ~is_accessing arg;
        traced.m_is_complex <- traced.m_is_complex || not (is_constexpr_comp builder arg);
        traced.m_has_assignment <- true;
        track_symbol reverse_node_map tn idcs ~enclosing:ctx.loops
    | _ -> ()
  in
  let scalar _ () (sc : scalar_t) =
    (match sc with
    | Get (_, idcs) | Get_dynamic { idcs; _ } -> check_no_concat idcs
    | Get_merge_buffer (source, _) ->
        Option.iter !merge_node_ref ~f:(fun merge_node ->
            if not (Tn.equal merge_node source) then
              raise
              @@ Utils.User_error
                   (Stdlib.Format.asprintf
                      "Low_level.trace_node_facts: currently only one merge buffer per routine is \
                       allowed, found nodes %a and %a"
                      Tn.Debug_name.pp (Tn.debug_name source) Tn.Debug_name.pp
                      (Tn.debug_name merge_node)));
        merge_node_ref := Some source
    | _ -> ());
    Continue ()
  in
  let read_by_other ptr =
    let traced : traced_array_mut = get_mut_node builder ptr in
    if not (Option.exists (current_lhs ()) ~f:(fun (tn, _) -> Tn.equal ptr tn)) then
      traced.m_read_by_other <- true
  in
  let after_scalar _ () (sc : scalar_t) =
    match sc with
    | Get (ptr, indices) ->
        read_by_other ptr;
        (* The read-modify-write exemption: a read at the enclosing statement's write position is
           not a visit ([inline_complex_computations]), whichever node it reads. *)
        let exempt =
          (virtualize_settings ()).inline_complex_computations
          && Option.exists (current_lhs ()) ~f:(fun (_, w_idcs) ->
              same_position ~statics_set w_idcs indices)
        in
        if not exempt then Hash_set.add read_seen ptr
    | Get_dynamic { tn = ptr; _ } ->
        (* gh-343: the pipeline mints [Get_dynamic] after this pass; hand-built IR handed to
           [optimize] reaches it (test/operations/dynamic_axis_coverage). A gather is a read of its
           table like a static [Get] (gh-ocannl-1327): it counts for [read_by_other] and the
           setter's fan-in sink ({!read_charge}), and it is a first touch, so a later constant [Set]
           or [Zero_out] is not taken for the table's first touch. No read-modify-write exemption:
           the runtime row is not provably the write's cell, as [reads_covered_query] rules for a
           gather under a static write (gh-ocannl-1244), and the one write that could share it,
           [Set_dynamic], never reaches this pass. Recorded after the index expression
           ([after_scalar]): it is evaluated before the load (a [Local_scope] in it hoists ahead of
           the statement), so a touch inside it precedes the gather's in program order. *)
        read_by_other ptr;
        Hash_set.add read_seen ptr
    | Local_scope { id = { tn; _ }; _ } ->
        (* gh-ocannl-681 / ahrefs/ocannl#1000 Slice 1: register raw input [Local_scope] targets
           explicitly in the builder rather than relying on a side effect of [is_accessing_comp], so
           a [Local_scope] over a fresh node with no setter or declared placement still enters
           [decide_per_node_caps], lands non-virtual, and triggers [scope_target_rejection] unless
           declared virtual. Standalone [Get_local] reads belong to [Declare_local] lexical
           temporaries and deliberately stay out of the tensor registry. *)
        ignore (get_mut_node builder tn : traced_array_mut)
    | _ -> ()
  in
  fold ~policy
    ~hooks:{ statement; scalar; after_statement; after_scalar; branches = in_order }
    ~init:() llc;
  let static_range = static_bounds static_indices in
  Hashtbl.iteri setters ~f:(fun ~key:tn ~data ->
      let traced : traced_array_mut = get_mut_node builder tn in
      let dims = Lazy.force tn.Tn.dims in
      traced.m_setter_groups <-
        write_overlap_groups (List.rev data) ~touch:(Affine.may_touch_same_cell ~static_range ~dims));
  let traced_store =
    Hashtbl.fold builder
      ~init:(Map.empty (module Tn))
      ~f:(fun ~key ~data acc -> Map.add_exn acc ~key ~data:(freeze_traced_array data))
  in
  let frozen_reverse =
    Hashtbl.fold reverse_node_map
      ~init:(Map.empty (module Indexing.Symbol))
      ~f:(fun ~key ~data acc -> Map.add_exn acc ~key ~data)
  in
  (traced_store, frozen_reverse, !merge_node_ref)

module For_low_level = struct
  type nonrec capture_candidate = capture_candidate = {
    candidate_tn : Tn.t;
    fixed_index_capture : bool;
  }

  let is_complex_comp = is_complex_comp
  let same_position = same_position
  let cap_alternatives = cap_alternatives
  let widest_alternatives = widest_alternatives
  let resolve_alternatives_from = resolve_alternatives_from
  let write_overlap_groups = write_overlap_groups
  let binder_widths = binder_widths
  let trace_node_facts = trace_node_facts
end
