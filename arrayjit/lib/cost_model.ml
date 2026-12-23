open Base
module Idx = Indexing
module Tn = Tnode

(* Analytic cost model, extraction half (gh-ocannl-491 task 1). See cost_model.mli for the
   approximation contract — every count here is an upper bound (exactness tracked per node) except
   under [opaque], the flagged under-counting escape hatch. *)

type node_footprint = {
  fp_read_bytes : int;
  fp_write_bytes : int;
  fp_rmw_bytes : int;
  fp_approx : bool;
}
[@@deriving sexp_of]

type summary = {
  per_node : (Tn.t * node_footprint) list;
  read_bytes : int;
  write_bytes : int;
  flops : int;
  flops_approx : bool;
  opaque : bool;
}
[@@deriving sexp_of]

(* Distinct cells one access can touch, with exactness. Interpretable maps: image cardinality =
   loop-box size / fiber size ({!Affine.fiber_cardinality}, which reads a flattened [Sub_axis] run
   in its IR meaning, gh-ocannl-1162); an [`At_least] fiber (non-injective map) makes that an upper
   bound on the image. A dynamic access (gh-ocannl-1174) touches one cell per loop-box point, at a
   value of its dynamic coordinate the data picks (the view's unknown group: the axis, flattened
   over any [Sub_axis] run before it): the image of its map with the placeholder standing still
   counts the known coordinates' tuples, and each pairs with at most every value of that coordinate
   — an upper bound, capped by the box and by the coordinates' value sets (gh-ocannl-1676,
   gh-ocannl-1706). A vector store's runs are capped the same way, each run one more unit term of
   the coordinate it moves along. A map of another rank than its node keeps the box/fiber bound but
   never claims exactness: the renderer still computes one cell (one run, for a vector store) per
   loop-box point from the symbols the map mentions, so the image is at most the box divided by the
   unmentioned symbols' widths, though which cells is unknown. A [Concat] coordinate falls back to
   the whole node: it is a choice of segment, each adding its cumulative offset, so its extents ADD
   along the axis and no product of loop widths bounds them (segments of widths 1 and 3 name 4 cells
   where the box holds 3). Guarded accesses are counted guards-taken. All biases over-count.

   [fixed] (default: none) names enclosing loops whose symbols stand still: the count is then the
   cells ONE point of those loops touches — the box shrinks to the other loops, and a fixed symbol
   in the map reads as a constant (range 1). The ranking score's per-block count (gh-ocannl-1253)
   fixes the [Grid] loops. *)
let access_cells ?(fixed = fun (_ : Idx.symbol) -> false) (a : Tn.t Affine.access) : int * bool =
  let node_cells = Tn.num_elems a.a_tn in
  let dims = Lazy.force a.a_tn.Tn.dims in
  (* Viewed without [~dyn_axis]: the placeholder reads as the fixed index it is spelled as, so only
     the coordinates no data choice explains are unknown here. *)
  let uninterpretable =
    Array.exists (Affine.view ~dims a.a_map) ~f:(function
      | Affine.Unknown _ -> true
      | Affine.Known _ -> false)
  in
  let concat = Idx.Index_vec.exists a.a_map ~f:(function Idx.Concat _ -> true | _ -> false) in
  if a.a_whole then (node_cells, a.a_guarded)
  else if concat then (node_cells, true)
  else if not (Affine.loops_live a.a_loops) then (0, true)
  else
    let domain =
      List.filter_map (Affine.Loop_chain.to_alist a.a_loops) ~f:(fun (s, (lo, hi)) ->
          if fixed s then None else Some (s, max 0 (hi - lo + 1)))
    in
    let box = List.fold domain ~init:1 ~f:(fun acc (_, w) -> acc * w) in
    let image, exact_image =
      match Affine.fiber_cardinality ~domain a.a_map with
      | `Exact f -> (box / max 1 f, not uninterpretable)
      | `At_least f -> (box / max 1 f, false)
    in
    let range s = Affine.Loop_chain.find a.a_loops s in
    match a.a_dyn_axis with
    | Some _ ->
        (* The data picks a value of the coordinate the view marks unknown — the dynamic axis with
           any [Sub_axis] run before it, which the component flattens over (gh-ocannl-1162) — not
           merely of the axis's own extent. The coordinates' value sets cap the count as on a static
           map (gh-ocannl-1676): the unknown one takes its whole size, so the cap holds for every
           value the data picks. *)
        let vd = Affine.view ?dyn_axis:a.a_dyn_axis ~dims a.a_map in
        let rows =
          Array.fold vd ~init:1 ~f:(fun n -> function
            | Affine.Unknown { size; _ } -> n * size
            | Affine.Known _ -> n)
        in
        let range_ub = Affine.image_cardinality_ub ~domain vd in
        (min node_cells (min box (min (image * rows) range_ub)), true)
    | None when a.a_vec_last ->
        (* Each map instance is the base of a run along the minor axis. When the base image is exact
           and the runs are provably pairwise disjoint ({!Affine.vec_runs_disjoint}), the product is
           the exact distinct-cell count (gh-ocannl-578); otherwise runs may overlap for strided
           bases, so it is an upper bound. The coordinates' value sets cap it too (gh-ocannl-1676:
           the run is one more unit term of the coordinate it moves along, {!Affine.vec_run_frame}),
           and where that cap meets the run-aware lower bound the count is exact as well — close or
           overlapping bases, whose union is one interval. *)
        let disjoint_runs = Affine.vec_runs_disjoint ~dims a in
        let len = max 1 a.a_vec_len in
        let v = Affine.view ~dims a.a_map in
        let range_ub = Affine.image_cardinality_ub ~range ~run:len ~domain v in
        let ub = min node_cells (min (image * len) range_ub) in
        let met =
          (not uninterpretable) && Affine.image_cardinality_lb ~range ~run:len ~domain v >= ub
        in
        (ub, (not ((exact_image && disjoint_runs) || met)) || a.a_guarded)
    | None when exact_image -> (min node_cells image, a.a_guarded)
    | None when uninterpretable -> (min node_cells image, true)
    | None ->
        (* gh-ocannl-1601: a non-injective interpretable map — an overlapping window's [s*o + d*k] —
           touches, per coordinate, at most its terms' sumset — no more than the values between its
           extremes, and exact where the translates form an interval or stay disjoint
           (gh-ocannl-1706). The coordinates' counts multiply into a box holding the image
           ({!Affine.image_cardinality_ub}), so their product is an upper bound beside [box /
           fiber]; it is what keeps a padded input's unread margin (the window's image is one row
           short of a buffer padded [1, 2]) off the charge. Where it meets the lower bound
           {!Affine.image_cardinality_lb} (a unit-stride or stride-at-most-window window), the count
           is exact. *)
        let v = Affine.view ~dims a.a_map in
        let ub = min node_cells (min image (Affine.image_cardinality_ub ~domain v)) in
        (ub, a.a_guarded || Affine.image_cardinality_lb ~domain v < ub)

(* Same-node accesses whose images provably share no cell: the union of their images is then the sum
   of their cardinalities. *)
let rec pairwise_disjoint = function
  | [] -> true
  | a :: tl ->
      List.for_all tl ~f:(fun b ->
          not (Affine.may_touch_same_cell ~dims:(Lazy.force a.Affine.a_tn.Tn.dims) a b))
      && pairwise_disjoint tl

(* The certainty pre-pass shared by both extractions (gh-ocannl-578): which nodes' reads (or any
   accesses) are not certain to execute as the access list says. Node-granular and therefore
   conservative in both directions of use — the floor zeroes an uncertain node's whole read
   contribution (only loosening the floor), and the upper extraction refuses exactness for it (only
   widening the approximation flag).

   - [gated_reads]: read by an operand the renderers evaluate conditionally
   ({!Ops.binop_conditionality} / {!Ops.ternop_conditionality}): a [Where] arm, of which at most one
   executes, or the gated right operand of [&&] / [||] / a gate; - [open_reads]: read by a producer
   statement of an open-placement node — an inline completion instantiates the producer only at
   surviving consumer sites and [cleanup_virtual_llc] drops the setter loop, its reads included (an
   open producer computing a larger domain than its consumers demand makes "recomputation only adds
   ops" false, so its whole effect attributes to the open placement); the upper extraction has no
   open placements and passes a vacuous [open_placement]; - [dead]: any access under a dead loop
   ([to_ < from_]) — the body never executes. *)
let access_uncertainty ~open_placement (code : Low_level.t) =
  let gated_reads = Hashtbl.create (module Tn) in
  let open_reads = Hashtbl.create (module Tn) in
  let dead = Hashtbl.create (module Tn) in
  let mark tbl tn = Hashtbl.set tbl ~key:tn ~data:() in
  (* [~through_scopes:false] stops at [Local_scope] bodies: the renderers hoist a scope's definition
     out of the statement's expression, so a body under a gated operand executes unconditionally and
     its reads are certain — only the operand's inline reads are gated (gh-ocannl-637). A [Where]
     arm's bodies run under its condition (gh-ocannl-2145), so all of its reads are gated. The
     dead-loop and open-producer markings descend (a dead body never runs, hoisted or not; an open
     producer's whole effect attributes to the open placement). *)
  let rec sc_reads ~into ~through_scopes (s : Low_level.scalar_t) =
    match s with
    | Low_level.Get (tn, _) -> mark into tn
    | Get_dynamic { tn; dyn_value = v, _; _ } ->
        mark into tn;
        sc_reads ~into ~through_scopes v
    | Get_merge_buffer _ | Get_local _ | Constant _ | Constant_bits _ | Embed_index _ -> ()
    | Local_scope { body; _ } -> if through_scopes then code_reads ~into body
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        sc_reads ~into ~through_scopes a;
        sc_reads ~into ~through_scopes b;
        sc_reads ~into ~through_scopes c
    | Binop (op, (a, _), (b, _)) -> (
        (* A projection's discarded operand is never evaluated ([affine_accesses] omits it too), per
           {!Ops.binop_conditionality}. *)
        match Ops.binop_conditionality op with
        | Ops.Only_first -> sc_reads ~into ~through_scopes a
        | Ops.Only_second -> sc_reads ~into ~through_scopes b
        | Ops.Both_operands | Ops.Gated_second ->
            sc_reads ~into ~through_scopes a;
            sc_reads ~into ~through_scopes b)
    | Round_read (r, _) -> sc_reads ~into ~through_scopes (Low_level.scalar_of_read r)
    | Unop (_, (a, _)) -> sc_reads ~into ~through_scopes a
  and code_reads ~into (c : Low_level.t) =
    let sc_reads = sc_reads ~through_scopes:true in
    match c with
    | Low_level.Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _ -> ()
    | Zero_out tn -> mark into tn
    | Seq (a, b) ->
        code_reads ~into a;
        code_reads ~into b
    | For_loop { body; _ } -> code_reads ~into body
    | Scan_loop { carried; body; _ } ->
        List.iter carried ~f:(fun c -> sc_reads ~into c.init);
        code_reads ~into body
    | If { cond = c0, _; body } ->
        sc_reads ~into c0;
        code_reads ~into body
    | Set { tn; llsc; _ } | Set_dynamic { tn; llsc; _ } -> (
        mark into tn;
        sc_reads ~into llsc;
        match c with Set_dynamic { dyn_value = v, _; _ } -> sc_reads ~into v | _ -> ())
    | Set_local (_, llsc) -> sc_reads ~into llsc
    | Set_from_vec { tn; arg = a, _; _ } ->
        mark into tn;
        sc_reads ~into a
    | Tile_mma { fallback; _ } -> code_reads ~into fallback
  in
  let gated_reads_of = sc_reads ~into:gated_reads ~through_scopes:false in
  let sc_reads = sc_reads ~through_scopes:true in
  let rec sc_walk (s : Low_level.scalar_t) =
    match s with
    | Low_level.Ternop (op, (a, _), (b, _), (c, _)) -> (
        match Ops.ternop_conditionality op with
        | Ops.All_three ->
            sc_walk a;
            sc_walk b;
            sc_walk c
        | Ops.Cond_and_one_arm ->
            sc_walk a;
            (* The arms' reads are conditional, their scope bodies' included (gh-ocannl-2145); their
               nested structure still walks in its own right. *)
            sc_reads ~into:gated_reads b;
            sc_reads ~into:gated_reads c;
            sc_walk b;
            sc_walk c)
    | Binop (op, (a, _), (b, _)) -> (
        match Ops.binop_conditionality op with
        | Ops.Only_first -> sc_walk a
        | Ops.Only_second -> sc_walk b
        | Ops.Gated_second ->
            (* Short-circuiting (&& / || and the gates' ?:): the right operand's inline reads are
               conditional. *)
            gated_reads_of b;
            sc_walk a;
            sc_walk b
        | Ops.Both_operands ->
            sc_walk a;
            sc_walk b)
    | Round_read (r, _) -> sc_walk (Low_level.scalar_of_read r)
    | Unop (_, (a, _)) -> sc_walk a
    | Get_dynamic { dyn_value = v, _; _ } -> sc_walk v
    | Local_scope { body; _ } -> walk body
    | Get _ | Get_merge_buffer _ | Get_local _ | Constant _ | Constant_bits _ | Embed_index _ -> ()
  and walk (c : Low_level.t) =
    match c with
    | Low_level.Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _
    | Zero_out _ ->
        ()
    | Seq (a, b) ->
        walk a;
        walk b
    | For_loop { from_; to_; body; _ } ->
        if to_ < from_ then code_reads ~into:dead body else walk body
    | Scan_loop { from_; to_; carried; body; _ } ->
        List.iter carried ~f:(fun c -> sc_walk c.init);
        if to_ < from_ then code_reads ~into:dead body else walk body
    | If { cond = c0, _; body } ->
        sc_walk c0;
        walk body
    | Set { tn; llsc; _ } ->
        if open_placement tn then sc_reads ~into:open_reads llsc;
        sc_walk llsc
    | Set_dynamic { tn; dyn_value = v, _; llsc; _ } ->
        if open_placement tn then (
          sc_reads ~into:open_reads llsc;
          sc_reads ~into:open_reads v);
        sc_walk llsc;
        sc_walk v
    | Set_local (_, llsc) -> sc_walk llsc
    | Set_from_vec { tn; arg = a, _; _ } ->
        if open_placement tn then sc_reads ~into:open_reads a;
        sc_walk a
    | Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; fallback; _ } ->
        if open_placement d_tn then (
          mark open_reads a_tn;
          mark open_reads b_tn);
        walk fallback
  in
  walk code;
  let read_uncertain tn =
    Hashtbl.mem gated_reads tn || Hashtbl.mem open_reads tn || Hashtbl.mem dead tn
  in
  let any_uncertain tn = Hashtbl.mem dead tn in
  (read_uncertain, any_uncertain)

(* An insertion-ordered tally into the empty [tbl]: [add key x] starts [key]'s total at [first x] or
   folds [x] into it with [combine]; [totals ~f] maps [f key total] over the keys in first-[add]
   order, applying [f] from the last key back. *)
let ordered_tally tbl ~first ~combine =
  let order = ref [] in
  let add key x =
    Hashtbl.update tbl key ~f:(function
      | Some total -> combine total x
      | None ->
          order := key :: !order;
          first x)
  in
  let totals ~f = List.rev_map !order ~f:(fun key -> f key (Hashtbl.find_exn tbl key)) in
  (add, totals)

(* An [ordered_tally] grouping values in their [add] order. *)
let ordered_groups tbl =
  let add, totals = ordered_tally tbl ~first:(fun x -> [ x ]) ~combine:(fun xs x -> x :: xs) in
  (add, fun ~f -> totals ~f:(fun key xs -> f key (List.rev xs)))

(* Saturating non-negative byte arithmetic for aggregate cost-model sums and cross-block traffic
   products: negative operands clamp to 0 (so a dead-loop count never reads as overflow), while
   positive overflow saturates at [Int.max_value] rather than wrapping negative and reading as
   "fits" against a cache capacity. Per-node byte sizes go through {!Tnode.size_in_bytes_peek},
   which refuses overflow with [Utils.User_error] naming the node. *)
let sat_add a b =
  let a = max 0 a and b = max 0 b in
  Option.value ~default:Int.max_value (Idx.Checked.Int.add ~lo:0 a b)

let sat_mul a b =
  let a = max 0 a and b = max 0 b in
  Option.value ~default:Int.max_value (Idx.Checked.Int.mul ~lo:0 a b)

let footprints ~read_uncertain ~any_uncertain (accesses : Tn.t Affine.access list) :
    (Tn.t * node_footprint) list =
  (* Per node and direction: sum of per-access cell counts (a union upper bound, capped by the
     node's size); exact when every access in the direction is individually exact, the accesses are
     pairwise provably disjoint ({!Affine.may_touch_same_cell} — the union of disjoint images is
     their sum, gh-ocannl-578; subsumes the single-exact-access case), and the direction is certain
     to execute as listed ({!access_uncertainty}): a conditionally-evaluated read (a [Where] arm, a
     gated right operand) or any dead-loop access may touch fewer cells than its image, so its
     direction stays an upper bound. *)
  let add, groups = ordered_groups (Hashtbl.create (module Tn)) in
  List.iter accesses ~f:(fun a -> add a.a_tn a);
  groups ~f:(fun tn accs ->
      let writes, reads = List.partition_tf accs ~f:(fun a -> a.Affine.a_write) in
      let direction ~certain accs =
        let counted = List.map accs ~f:(fun a -> (a, access_cells a)) in
        let cells = List.fold counted ~init:0 ~f:(fun acc (_, (c, _)) -> sat_add acc c) in
        let exact =
          certain
          && List.for_all counted ~f:(fun (_, (_, approx)) -> not approx)
          && match counted with [] | [ _ ] -> true | _ -> pairwise_disjoint accs
        in
        (cells, not exact)
      in
      let read_cells, reads_approx = direction ~certain:(not (read_uncertain tn)) reads in
      let write_cells, writes_approx = direction ~certain:(not (any_uncertain tn)) writes in
      let rmw_cells =
        List.fold writes ~init:0 ~f:(fun acc a ->
            if a.Affine.a_rmw then sat_add acc (fst (access_cells a)) else acc)
      in
      let width = Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec) in
      let node_bytes = Tn.size_in_bytes_peek tn in
      let cap n = min node_bytes (sat_mul n width) in
      ( tn,
        {
          fp_read_bytes = cap read_cells;
          fp_write_bytes = cap write_cells;
          fp_rmw_bytes = cap rmw_cells;
          fp_approx = reads_approx || writes_approx;
        } ))

(* A statement's parallel context (gh-ocannl-1479): the product of its enclosing [Grid] loop extents
   and of its enclosing [Workgroup] / [Workgroup_reduce] loop extents. *)
type par_ctx = { pc_blocks : int; pc_threads : int }

let top_ctx = { pc_blocks = 1; pc_threads = 1 }

(* {2 Accumulation chains — gh-ocannl-1639}

   How many independent accumulation chains a thread carries through one reduction step: what a
   register tile buys in latency hiding that a one-accumulator thread can only buy with more
   threads. The census reads the statement tree. A statement is a chain member when it is a
   read-modify-write of a private accumulator cell -- [Set] of a node the caller's [is_private]
   admits whose value reads that node at the same indices, or [Set_local id] reading [Get_local id]
   -- with a {e carrier}: walking its enclosing loops outward, the loops whose index the target
   mentions are passed (non-hardware ones only: each contributes its extent of distinct cells), and
   the first non-hardware loop whose index the target does not mention carries the dependence. A
   guard, a hardware loop or a [Scan_loop] met before the carrier ends the walk with no chain. The
   carrier's chains are its members' distinct cells: each member's target (node and indices, so
   repeated updates of one cell are one chain) times its passed loops' extents -- unrolled copies of
   a register tile are distinct members. A passed loop counts only where it addresses distinct cells
   (its index one plain-iterator component); a looped member beside another member of its node may
   overlap it, and two single cells of one node count apart only where a component fixes them apart
   ([acc[0, j]], [acc[1, j]]; [a[i]] beside [a[0]] may be one cell). No credit where the carrier's
   body holds a barrier, where any update reads another member's accumulator (dependent chains), or
   where any other write of the body -- a guarded update, one under a deeper carrier, a scatter --
   lands on a member's accumulator. Anything else -- no carrier, no read-modify-write, a shared or
   global accumulator, elementwise work -- is not counted ([None]), which the launch fill reads as
   today's thread-only credit. Deliberately not counted: independent iterations a compiler might
   interleave (they are serial work here), and a staging copy's loads in flight. *)

type chain_frame =
  | Chain_loop of { index : Idx.symbol; extent : int; hardware : bool; body : Low_level.t }
  | Chain_stop  (** A guard or a [Scan_loop]: no chain crosses it. *)

type chain_target = Chain_cell of Tn.t * Idx.Index_vec.t | Chain_local of Low_level.scope_id

let equal_chain_target a b =
  match (a, b) with
  | Chain_cell (t1, i1), Chain_cell (t2, i2) -> Tn.equal t1 t2 && Idx.Index_vec.equal i1 i2
  | Chain_local a, Chain_local b -> Low_level.equal_scope_id a b
  | _ -> false

(* The accumulator a statement read-modify-writes, if it is a private one. *)
let chain_target ~is_private (c : Low_level.t) =
  let rec reads_cell tn idcs (sc : Low_level.scalar_t) =
    match sc with
    | Low_level.Get (tn', idcs') -> Tn.equal tn tn' && Idx.Index_vec.equal idcs idcs'
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        reads_cell tn idcs a || reads_cell tn idcs b || reads_cell tn idcs c
    | Binop (_, (a, _), (b, _)) -> reads_cell tn idcs a || reads_cell tn idcs b
    | Round_read (r, _) -> reads_cell tn idcs (Low_level.scalar_of_read r)
    | Unop (_, (a, _)) -> reads_cell tn idcs a
    | _ -> false
  in
  let rec reads_local id (sc : Low_level.scalar_t) =
    match sc with
    | Low_level.Get_local id' -> Low_level.equal_scope_id id id'
    | Ternop (_, (a, _), (b, _), (c, _)) -> reads_local id a || reads_local id b || reads_local id c
    | Binop (_, (a, _), (b, _)) -> reads_local id a || reads_local id b
    | Round_read (r, _) -> reads_local id (Low_level.scalar_of_read r)
    | Unop (_, (a, _)) -> reads_local id a
    | _ -> false
  in
  match c with
  | Low_level.Set { tn; idcs; llsc; _ } when is_private tn && reads_cell tn idcs llsc ->
      Some (Chain_cell (tn, idcs), llsc)
  | Set_local (id, llsc) when reads_local id llsc -> Some (Chain_local id, llsc)
  | _ -> None

let target_mentions target s =
  match target with
  | Chain_cell (_, idcs) -> Idx.Index_vec.exists idcs ~f:(Idx.axis_index_mentions_symbol s)
  | Chain_local _ -> false

(* Whether a passed loop's iterations write distinct cells of [target]: its index is exactly one
   component, a plain iterator, which no other component mentions. Anything else ([acc[i + j]], an
   index in two components, a [Concat]) may alias cells, so its extent proves no chains. *)
let passes_injectively target s =
  match target with
  | Chain_local _ -> false
  | Chain_cell (_, idcs) ->
      Idx.Index_vec.count idcs ~f:(Idx.axis_index_mentions_symbol s) = 1
      && Idx.Index_vec.exists idcs ~f:(function
        | Idx.Iterator s' -> Idx.equal_symbol s s'
        | _ -> false)

(* The carrier of a member with [target] under [frames] (innermost first): its index and body, and
   the product of the passed loops' extents; [None] when the walk meets a stop first, or a passed
   loop that does not address distinct cells. *)
let rec chain_carrier target ~passed = function
  | [] | Chain_stop :: _ -> None
  | Chain_loop { hardware = true; _ } :: _ -> None
  | Chain_loop { index; extent; body; _ } :: rest ->
      if target_mentions target index then
        if passes_injectively target index then chain_carrier target ~passed:(passed * extent) rest
        else None
      else Some (index, body, passed)

(* The chains of a carrier loop's body: [Some n] summing its members' distinct cells, [None] when
   the body holds a barrier or a member reads another member's accumulator. *)
let carrier_chains ~is_private ~carrier (body : Low_level.t) =
  (* [members]: one entry per distinct target, what is counted; [updates]: every member update, what
     the dependence check reads -- a later update of a counted target may read another. *)
  let members = ref [] and updates = ref [] and barrier = ref false in
  (* Every other write of the body -- guarded, under a deeper carrier, a scatter -- by its node or
     local: one landing on a counted member's accumulator couples the chains. *)
  let foreign = ref [] in
  let rec walk frames (c : Low_level.t) =
    match c with
    | Low_level.Seq (a, b) ->
        walk frames a;
        walk frames b
    | For_loop { index; from_; to_; body; axis } ->
        let extent = max 0 (to_ - from_ + 1) in
        let hardware = Option.is_some (Low_level.hardware_kind_of_axis axis) in
        walk (Chain_loop { index; extent; hardware; body } :: frames) body
    | Scan_loop { body; _ } | If { body; _ } -> walk (Chain_stop :: frames) body
    | Workgroup_barrier -> barrier := true
    | Set { tn; _ } -> update frames c (`Node tn)
    | Set_local (id, _) -> update frames c (`Local id)
    | Set_dynamic { tn; _ } | Set_from_vec { tn; _ } | Zero_out tn | Tile_mma { d = tn, _; _ } ->
        foreign := `Node tn :: !foreign
    (* Opaque code may write anything: as a barrier, it leaves the carrier uncounted. *)
    | Staged_compilation _ -> barrier := true
    (* A local declared inside the step lives one step: it is reset, not carried. *)
    | Declare_local { id; _ } -> foreign := `Local id :: !foreign
    | Noop | Comment _ -> ()
  and update frames (c : Low_level.t) written =
    match chain_target ~is_private c with
    | None -> foreign := written :: !foreign
    | Some (target, value) -> (
        (* The carrier frame itself closes [frames]: a member's walk that passes every frame below
           it reaches this body's carrier. *)
        let outer = Chain_loop { index = carrier; extent = 1; hardware = false; body } in
        match chain_carrier target ~passed:1 (frames @ [ outer ]) with
        | Some (idx, _, passed) when Idx.equal_symbol idx carrier ->
            updates := (target, value) :: !updates;
            if not (List.exists !members ~f:(fun (t, _, _) -> equal_chain_target t target)) then
              members := (target, passed, value) :: !members
        | _ -> foreign := written :: !foreign)
  in
  walk [] body;
  (* A chain reads only its own accumulator cell and values its reduction step does not produce: a
     member's value reading any node or local the carrier's body writes -- another member's, or a
     temporary that may carry one ([tmp = a[1]; a[0] += tmp]) -- other than its own target is not
     proven independent; nor is a scope body's read, which the census does not inspect. *)
  let reads_other (own : chain_target) (sc : Low_level.scalar_t) =
    let member_node tn =
      List.exists !members ~f:(fun (t, _, _) ->
          match t with Chain_cell (tn', _) -> Tn.equal tn tn' | Chain_local _ -> false)
      || List.exists !foreign ~f:(function `Node tn' -> Tn.equal tn tn' | `Local _ -> false)
    and member_local id =
      List.exists !members ~f:(fun (t, _, _) ->
          match t with Chain_local id' -> Low_level.equal_scope_id id id' | Chain_cell _ -> false)
      || List.exists !foreign ~f:(function
        | `Local id' -> Low_level.equal_scope_id id id'
        | `Node _ -> false)
    in
    let rec go (sc : Low_level.scalar_t) =
      match sc with
      | Low_level.Get (tn, idcs) ->
          member_node tn && not (equal_chain_target (Chain_cell (tn, idcs)) own)
      | Get_local id -> member_local id && not (equal_chain_target (Chain_local id) own)
      (* A scope body's reads are the update's too (its operations are charged to it): not
         inspected, so not proven independent. *)
      | Local_scope _ -> true
      | Ternop (_, (a, _), (b, _), (c, _)) -> go a || go b || go c
      | Binop (_, (a, _), (b, _)) -> go a || go b
      | Round_read (r, _) -> go (Low_level.scalar_of_read r)
      | Unop (_, (a, _)) -> go a
      (* A runtime-indexed read of a member node may land on any of its cells. *)
      | Get_dynamic { tn; dyn_value = dv, _; _ } -> member_node tn || go dv
      | Get_merge_buffer (tn, _) -> member_node tn
      | _ -> false
    in
    go sc
  in
  (* Distinct targets of one node are disjoint only while they are single cells: a member spanning a
     passed loop's cells beside another member of its node may overlap it. *)
  let overlapping =
    List.exists !members ~f:(fun (t, passed, _) ->
        passed > 1
        &&
        match t with
        | Chain_local _ -> false
        | Chain_cell (tn, _) ->
            List.count !members ~f:(fun (t', _, _) ->
                match t' with Chain_cell (tn', _) -> Tn.equal tn tn' | Chain_local _ -> false)
            > 1)
  in
  let coupled =
    List.exists !foreign ~f:(fun w ->
        List.exists !members ~f:(fun (t, _, _) ->
            match (w, t) with
            | `Node tn, Chain_cell (tn', _) -> Tn.equal tn tn'
            | `Local id, Chain_local id' -> Low_level.equal_scope_id id id'
            | _ -> false))
  in
  (* Two single-cell targets of one node are disjoint where some component fixes them apart ([acc[0,
     j]] and [acc[1, j]]: the unrolled register tile); any other pair ([a[i]] beside [a[0]], with
     [i] an enclosing loop's) may name one cell. *)
  let disjoint i1 i2 =
    Idx.Index_vec.length i1 = Idx.Index_vec.length i2
    && Idx.Index_vec.existsi i1 ~f:(fun k a ->
        match (a, Idx.Index_vec.get i2 k) with
        | Idx.Fixed_idx x, Idx.Fixed_idx y -> x <> y
        | _ -> false)
  in
  let aliasing =
    List.exists !members ~f:(fun (t, _, _) ->
        List.exists !members ~f:(fun (t', _, _) ->
            (not (phys_equal t t'))
            &&
            match (t, t') with
            | Chain_cell (tn, i1), Chain_cell (tn', i2) -> Tn.equal tn tn' && not (disjoint i1 i2)
            | _ -> false))
  in
  if !barrier || List.is_empty !members || overlapping || aliasing || coupled then None
  else if List.exists !updates ~f:(fun (t, v) -> reads_other t v) then None
  else Some (List.sum (module Int) !members ~f:(fun (_, passed, _) -> passed))

(* The arithmetic operations of one op, apart from its operands', which the op census and its dual
   floor walk both charge. FMA and Mul3 count as two each — matching [peak_flops]'
   FMA-counted-as-two convention, so an FMA-form kernel scores the same compute leg as its mul+add
   form; the select is one. A precision-preserving [Unop] is free: it renders as its operand. *)
let ternop_ops = function Ops.FMA | Ops.Mul3 -> 2 | Ops.Where -> 1
let unop_ops = function Ops.Identity -> 0 | _ -> 1

(* A [Tile_mma]'s operations per execution, before its lane group shares them. *)
let tile_mma_ops ~m ~n ~k = 2 * m * n * k

(* The op census {!analyze} charges, shared with {!launch_contexts}: [on_ops ctx ~tile ops] is
   called once per op-carrying statement of the statement tree with its parallel context, whether it
   is a [Tile_mma], and the ops it contributes to the total (a statement with none is not reported).
   The bodies of [Local_scope]s are counted into the statement that hoists them, in its context.
   With [is_private], each report also carries the statement's accumulation chains (gh-ocannl-1639,
   {!chain_carrier}); without it every report carries [None] and no chain is looked for. Returns the
   total and the [flops_approx] / [opaque] flags. *)
let op_census ?is_private ~on_ops (code : Low_level.t) : int * bool * bool =
  let flops_approx = ref false and opaque = ref false in
  (* Keyed by the carrier loop's body itself, not its index: a materialized unroll copies a body
     with its loop indices, so one symbol can carry loops of different bodies. *)
  let carriers = ref [] in
  let chains_of frames (c : Low_level.t) =
    match is_private with
    | None -> None
    | Some is_private -> (
        match chain_target ~is_private c with
        | None -> None
        | Some (target, _) -> (
            match chain_carrier target ~passed:1 frames with
            | None -> None
            | Some (carrier, body, _) -> (
                match List.Assoc.find !carriers body ~equal:phys_equal with
                | Some chains -> chains
                | None ->
                    let chains = carrier_chains ~is_private ~carrier body in
                    carriers := (body, chains) :: !carriers;
                    chains)))
  in
  let emit ?(chains = None) ~report ctx ~tile ops =
    if report && ops > 0 then on_ops ctx ~tile ~chains ops;
    ops
  in
  (* [scale] is the product of enclosing loop extents, [env] their (symbol, extent) bindings —
     needed by [Tile_mma], whose 2*m*n*k multiply-adds are cooperative across its [lane] loop, not
     repeated per lane. [report] is off inside hoisted scope bodies, whose work their hoisting
     statement reports. *)
  let rec go ~report ~ctx ~scale ~env ~frames (c : Low_level.t) : int =
    match c with
    | Low_level.Noop | Comment _ | Zero_out _ | Declare_local _ | Workgroup_barrier -> 0
    | Staged_compilation _ ->
        opaque := true;
        0
    | Seq (c1, c2) ->
        go ~report ~ctx ~scale ~env ~frames c1 + go ~report ~ctx ~scale ~env ~frames c2
    | For_loop { index; from_; to_; body; axis; _ } ->
        let extent = max 0 (to_ - from_ + 1) in
        let kind = Low_level.hardware_kind_of_axis axis in
        let ctx =
          match kind with
          | Some `Grid -> { ctx with pc_blocks = ctx.pc_blocks * extent }
          | Some `Workgroup -> { ctx with pc_threads = ctx.pc_threads * extent }
          | None -> ctx
        in
        let frames = Chain_loop { index; extent; hardware = Option.is_some kind; body } :: frames in
        go ~report ~ctx ~scale:(scale * extent) ~env:((index, extent) :: env) ~frames body
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        (* The inits run once; the body's work scales with the range like a serial loop's. *)
        let extent = max 0 (to_ - from_ + 1) in
        emit ~report ctx ~tile:false
          (scale * List.sum (module Int) carried ~f:(fun c -> sc_flops c.init))
        + go ~report ~ctx ~scale:(scale * extent) ~env:((index, extent) :: env)
            ~frames:(Chain_stop :: frames) body
    | Set { llsc; _ } ->
        emit ~chains:(chains_of frames c) ~report ctx ~tile:false (scale * sc_flops llsc)
    | Set_dynamic { dyn_value = dv, _; llsc; _ } ->
        emit ~report ctx ~tile:false (scale * (sc_flops dv + sc_flops llsc))
    | Set_from_vec { length; arg = a, _; _ } ->
        emit ~report ctx ~tile:false (scale * (length + sc_flops a))
    | Set_local (_, llsc) ->
        emit ~chains:(chains_of frames c) ~report ctx ~tile:false (scale * sc_flops llsc)
    | If { cond = cnd, _; body } ->
        (* Guards-taken: the body is charged as if the guard always passes. *)
        flops_approx := true;
        emit ~report ctx ~tile:false (scale * sc_flops cnd)
        + go ~report ~ctx ~scale ~env ~frames:(Chain_stop :: frames) body
    | Tile_mma { m; n; k; lane; _ } ->
        let lane_extent =
          List.Assoc.find env lane ~equal:Idx.equal_symbol |> Option.value ~default:1
        in
        emit ~report ctx ~tile:true (scale / max 1 lane_extent * tile_mma_ops ~m ~n ~k)
  and sc_flops (sc : Low_level.scalar_t) : int =
    let inline, hoisted = sc_split sc in
    inline + hoisted
  (* The (inline, hoisted) components of a scalar's cost (gh-ocannl-637): [hoisted] is the work of
     the [Local_scope] bodies it contains, [inline] the operations of the expression itself. The
     distinction is what the renderers do with a scope: [C_syntax.pp_scalar] returns a scope's
     definition separately and the statement emits every definition BEFORE its expression, so a
     scope body under a gated operand executes unconditionally, while the operand's inline
     operations sit inside the [?:] / [&&] and execute only when selected. A short-circuiting
     [Where]'s arm definitions run under its condition (gh-ocannl-2145), so there both arms' work,
     hoisted or inline, is a guards-taken bound. *)
  and sc_split (sc : Low_level.scalar_t) : int * int =
    match sc with
    | Low_level.Local_scope { body; _ } ->
        (0, go ~report:false ~ctx:top_ctx ~scale:1 ~env:[] ~frames:[ Chain_stop ] body)
    | Get_local _ | Get _ | Constant _ | Constant_bits _ | Embed_index _ -> (0, 0)
    | Get_merge_buffer _ ->
        (* Merge-buffer traffic is not represented by [affine_accesses] either: flag the
           under-count. *)
        opaque := true;
        (0, 0)
    | Get_dynamic { dyn_value = dv, _; _ } -> sc_split dv
    | Ternop (op, a1, a2, a3) ->
        (* The upper walk charges every operand that is {e rendered}, which for a conditional one is
           more than {!Ops.ternop_conditionality} says can execute: both arms are charged although
           only one arm's execute, its scope bodies included (C_syntax runs them under the
           condition, gh-ocannl-2145). Only an operand no renderer emits at all — a projection's
           discarded one, below — may be dropped. Charging both arms of a short-circuiting [?:] is
           an over-count whenever either arm has any work — equal costs notwithstanding — so a
           nonzero arm flags the op count approximate (gh-ocannl-578). The floor takes the smaller
           arm, hoisted bodies included. *)
        let ops = ternop_ops op in
        let i1, h1 = arg a1 and i2, h2 = arg a2 and i3, h3 = arg a3 in
        (match Ops.ternop_conditionality op with
        | Ops.All_three -> ()
        | Ops.Cond_and_one_arm ->
            if i2 <> 0 || i3 <> 0 || h2 <> 0 || h3 <> 0 then flops_approx := true);
        (ops + i1 + i2 + i3, h1 + h2 + h3)
    | Binop (op, a1, a2) -> (
        match Ops.binop_conditionality op with
        (* A projection is not an operation: it renders as its selected operand alone, and the
           discarded one is not rendered at all, hoisted definitions included. *)
        | Ops.Only_first -> arg a1
        | Ops.Only_second -> arg a2
        | Ops.Gated_second ->
            (* Gates-taken: the right operand's inline work is charged as if the gate always passes
               — an over-count whenever there is any (gh-ocannl-578); its hoisted definitions run
               regardless. *)
            let i1, h1 = arg a1 and i2, h2 = arg a2 in
            if i2 <> 0 then flops_approx := true;
            (1 + i1 + i2, h1 + h2)
        | Ops.Both_operands ->
            let i1, h1 = arg a1 and i2, h2 = arg a2 in
            (1 + i1 + i2, h1 + h2))
    | Round_read (r, _) -> sc_split (Low_level.scalar_of_read r)
    | Unop (op, a1) ->
        let i1, h1 = arg a1 in
        (unop_ops op + i1, h1)
  and arg (sc, _prec) = sc_split sc in
  let flops = go ~report:true ~ctx:top_ctx ~scale:1 ~env:[] ~frames:[] code in
  (flops, !flops_approx, !opaque)

let analyze (code : Low_level.t) : summary =
  let flops, flops_approx, opaque = op_census ~on_ops:(fun _ ~tile:_ ~chains:_ _ -> ()) code in
  let read_uncertain, any_uncertain = access_uncertainty ~open_placement:(fun _ -> false) code in
  let per_node = footprints ~read_uncertain ~any_uncertain (Low_level.affine_accesses code) in
  {
    per_node;
    read_bytes = List.fold per_node ~init:0 ~f:(fun acc (_, fp) -> sat_add acc fp.fp_read_bytes);
    write_bytes = List.fold per_node ~init:0 ~f:(fun acc (_, fp) -> sat_add acc fp.fp_write_bytes);
    flops;
    flops_approx;
    opaque;
  }

let total_bytes s = sat_add s.read_bytes s.write_bytes

(* {2 The floor (dual) extraction — gh-ocannl-514 phase 3}

   Lower bounds where [analyze] gives upper bounds, for bounding every completion of a partial
   placement vector. The duality is exact: every approximation that biases the upper extraction UP
   flips direction here — guarded ([If]) work floors to zero (guards-never-taken), a
   conditionally-evaluated operand ({!Ops.binop_conditionality} / {!Ops.ternop_conditionality})
   counts at its cheapest instead of in full, so [Where] charges its condition plus the cheaper arm
   where the upper walk charges both arms and a gated right operand floors away, a node's multiple
   same-direction accesses sum only when the exact images are pairwise provably disjoint (both
   extractions then agree the union is the sum) and otherwise take their MAX (a union is at least
   its largest member) instead of the capped sum, a non-exact image counts its affine lower bound
   ({!Affine.image_cardinality_lb}, gh-ocannl-1601) instead of the upper count, and opaque code
   ([Staged_compilation], merge-buffer reads) — the upper contract's one escape hatch — merely
   loosens a floor without breaking it. [fr_exact] is [false] when any flooring occurred: the floor
   is then sound but not tight. *)

type floor = { fr_flops : int; fr_bytes : int; fr_exact : bool } [@@deriving sexp_of]

(* An access's certain distinct-cell count, with whether it is exact: the exact image where
   [access_cells] proves one; otherwise, for an access that executes whenever its loops do, the
   lower bound {!Affine.image_cardinality_lb} reads off its coordinate view (gh-ocannl-1601) — an
   overlapping window's [s*o + d*k] image, the known coordinates of a dynamic gather or a vector
   run. A guarded or gated access (whose approximation [access_cells] folds into its verdict) is not
   certain and counts zero, as does a guarded whole-node access. *)
let access_cells_floor (a : Tn.t Affine.access) : int * bool =
  let cells, approx = access_cells a in
  if not approx then (cells, true)
  else if a.a_guarded || a.a_gated || a.a_whole then (0, false)
  else
    let dims = Lazy.force a.a_tn.Tn.dims in
    let range s = Affine.Loop_chain.find a.a_loops s in
    let run = if a.a_vec_last && a.a_vec_len > 1 then Some a.a_vec_len else None in
    let v = Affine.view ?dyn_axis:a.a_dyn_axis ~dims a.a_map in
    let domain =
      List.map (Affine.Loop_chain.to_alist a.a_loops) ~f:(fun (s, (lo, hi)) -> (s, hi - lo + 1))
    in
    (min (Tn.num_elems a.a_tn) (Affine.image_cardinality_lb ~range ?run ~domain v), false)

let floor_flops ~open_placement (code : Low_level.t) : int * bool =
  let exact = ref true in
  let rec go ~scale ~env (c : Low_level.t) : int =
    match c with
    | Low_level.Noop | Comment _ | Zero_out _ | Declare_local _ | Workgroup_barrier -> 0
    | Staged_compilation _ ->
        exact := false;
        0
    | Seq (c1, c2) -> go ~scale ~env c1 + go ~scale ~env c2
    | For_loop { index; from_; to_; body; _ } ->
        let extent = max 0 (to_ - from_ + 1) in
        go ~scale:(scale * extent) ~env:((index, extent) :: env) body
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        let extent = max 0 (to_ - from_ + 1) in
        (scale * List.sum (module Int) carried ~f:(fun c -> sc c.init))
        + go ~scale:(scale * extent) ~env:((index, extent) :: env) body
    | Set { tn; llsc; _ } -> if open_placement tn then set_open () else scale * sc llsc
    | Set_dynamic { tn; dyn_value = dv, _; llsc; _ } ->
        if open_placement tn then set_open () else scale * (sc dv + sc llsc)
    | Set_from_vec { tn; length; arg = a, _; _ } ->
        if open_placement tn then set_open () else scale * (length + sc a)
    | Set_local (_, llsc) -> scale * sc llsc
    | If { cond = cnd, _; body = _ } ->
        (* Guards-never-taken: the body\'s work is not certain, only the condition\'s is — the exact
           dual of the upper walk\'s guards-taken. *)
        exact := false;
        scale * sc cnd
    | Tile_mma { d = d_tn, _; m; n; k; lane; _ } -> (
        if
          (* Same lane-cooperative attribution as the upper walk — the count is exact when the lane
             binding is in scope; without it the certain floor is zero. An open accumulator is an
             open producer like the Set family: its work attributes to the open placement. *)
          open_placement d_tn
        then set_open ()
        else
          match List.Assoc.find env lane ~equal:Idx.equal_symbol with
          | Some lane_extent -> scale / max 1 lane_extent * tile_mma_ops ~m ~n ~k
          | None ->
              exact := false;
              0)
  and set_open () =
    (* An open producer\'s work attributes to the open placement: an inline completion computes it
       only at surviving consumer sites (possibly fewer cells than the setter loop covers), a
       materialize completion as written. Zero is the certain floor across both. *)
    exact := false;
    0
  and sc (s : Low_level.scalar_t) : int =
    let inline, hoisted = split s in
    inline + hoisted
  (* (inline, hoisted) as in the upper walk's [sc_split]: hoisted scope bodies are certain work
     under a gate (the renderers emit them before the statement), so the dual minimizes over the
     inline parts only there (gh-ocannl-637); a [Where] arm's bodies run with the arm
     (gh-ocannl-2145). *)
  and split (s : Low_level.scalar_t) : int * int =
    match s with
    | Low_level.Local_scope { body; _ } -> (0, go ~scale:1 ~env:[] body)
    | Get_local _ | Get _ | Constant _ | Constant_bits _ | Embed_index _ -> (0, 0)
    | Get_merge_buffer _ ->
        exact := false;
        (0, 0)
    | Get_dynamic { dyn_value = dv, _; _ } -> split dv
    | Ternop (op, a1, a2, a3) -> (
        (* The per-op arithmetic count is the upper walk's ([ternop_ops]); only which operands are
           charged flips, per {!Ops.ternop_conditionality}. *)
        let ops = ternop_ops op in
        let i1, h1 = arg a1 and i2, h2 = arg a2 and i3, h3 = arg a3 in
        match Ops.ternop_conditionality op with
        | Ops.All_three -> (ops + i1 + i2 + i3, h1 + h2 + h3)
        | Ops.Cond_and_one_arm ->
            (* Short-circuiting [?:]: the condition and exactly one arm execute, that arm's scope
               bodies included, which C_syntax renders under the condition (gh-ocannl-2145). A blend
               evaluates both, so the smaller arm is the floor either way. *)
            let t2 = i2 + h2 and t3 = i3 + h3 in
            if t2 <> t3 then exact := false;
            (ops + i1 + Int.min t2 t3, h1))
    | Binop (op, a1, a2) -> (
        match Ops.binop_conditionality op with
        (* The projections render only the selected operand ([C_syntax.pp_scalar]); the discarded
           one's work cannot execute, hoisted definitions included. *)
        | Ops.Only_first -> arg a1
        | Ops.Only_second -> arg a2
        | Ops.Gated_second ->
            (* Short-circuiting renderings: && / || and the gates' ?: evaluate the right operand's
               inline work only when the left one passes; its hoisted definitions run regardless. *)
            let i1, h1 = arg a1 and i2, h2 = arg a2 in
            if i2 <> 0 then exact := false;
            (1 + i1, h1 + h2)
        | Ops.Both_operands ->
            let i1, h1 = arg a1 and i2, h2 = arg a2 in
            (1 + i1 + i2, h1 + h2))
    | Round_read (r, _) -> split (Low_level.scalar_of_read r)
    | Unop (op, a1) ->
        let i1, h1 = arg a1 in
        (unop_ops op + i1, h1)
  and arg (s, _prec) = split s in
  let flops = go ~scale:1 ~env:[] code in
  (flops, !exact)

(* An enclosing dead loop makes an access never execute; the per-access filter complements the
   node-granular [dead] set (which covers whole-node fallbacks whose loop context is coarser). *)
let under_dead_loop (a : Tn.t Affine.access) = not (Affine.loops_live a.a_loops)

let completion_floor ?(open_placement = fun _ -> false) (code : Low_level.t) : floor =
  let flops, flops_exact = floor_flops ~open_placement code in
  let read_uncertain, any_uncertain = access_uncertainty ~open_placement code in
  (* Per node and direction, the certain traffic: the sum of the exact images when they are pairwise
     provably disjoint (a disjoint union attains its sum, gh-ocannl-578), otherwise the largest
     exact image (a union is at least its largest member). Nodes with an open placement level
     contribute zero: their fully-inlined completion moves no bytes for them, and the floor
     quantifies over every completion. Committing such a node to Materialize adds back
     {!node_floor_bytes} — the monotone refinement delta. Reads that are not certain in every
     completion (Where arms, open producers\' operands, dead code) floor to zero, as do guarded
     accesses; a certain access with a non-exact image counts its affine lower bound
     ([access_cells_floor]). *)
  let tbl = Hashtbl.create (module Tn) in
  let inexact = ref (not flops_exact) in
  List.iter (Low_level.affine_accesses code) ~f:(fun a ->
      if open_placement a.Affine.a_tn || under_dead_loop a || any_uncertain a.a_tn then
        inexact := true
      else
        let cell = Hashtbl.find_or_add tbl a.a_tn ~default:(fun () -> ref []) in
        cell := a :: !cell);
  let bytes =
    Hashtbl.fold tbl ~init:0 ~f:(fun ~key:tn ~data:accs acc ->
        let writes, reads = List.partition_tf !accs ~f:(fun a -> a.Affine.a_write) in
        (* An accumulation's read of its own cell ([C[i] = C[i] + ...], the read in the rmw write's
           statement at the write's own position) is not certain in every completion: a privatizing
           schedule ([Schedule.Privatize], the blocktile pipelines) accumulates in a register
           initialized to the reduction's neutral element and stores the target once, never reading
           it (gh-ocannl-1601: the composed-floor oracle over the matmul family's applied leaves
           caught the floor above a blocktile leaf's analyzed bytes). *)
        let self_read (a : Tn.t Affine.access) =
          match a.a_stmt_write with
          | Some w_map ->
              Idx.Index_vec.equal w_map a.a_map
              && List.exists writes ~f:(fun (w : Tn.t Affine.access) ->
                  w.a_rmw && Affine.same_statement w.a_path a.a_path)
          | None -> false
        in
        let checked_add a b =
          match Idx.Checked.Int.add ~lo:0 a b with
          | Some s -> s
          | None ->
              inexact := true;
              Int.max_value
        in
        let checked_mul a b =
          match Idx.Checked.Int.mul ~lo:0 a b with
          | Some p -> p
          | None ->
              inexact := true;
              Int.max_value
        in
        let direction accs =
          let counted =
            List.map accs ~f:(fun a ->
                let cells, exact = access_cells_floor a in
                let cells =
                  if (not a.a_write) && (read_uncertain a.a_tn || self_read a) then 0 else cells
                in
                if cells = 0 || not exact then inexact := true;
                (a, cells))
          in
          let nz = List.filter counted ~f:(fun (_, c) -> c > 0) in
          if pairwise_disjoint (List.map nz ~f:fst) then
            List.fold nz ~init:0 ~f:(fun s (_, c) -> checked_add s c)
          else begin
            (* The union exceeds the retained maximum unless the images coincide — which is not
               proved, so the floor is loose. *)
            if List.length nz > 1 then inexact := true;
            List.fold nz ~init:0 ~f:(fun m (_, c) -> max m c)
          end
        in
        ignore (Tn.size_in_bytes_peek tn);
        let width = Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec) in
        checked_add acc (checked_mul (checked_add (direction reads) (direction writes)) width))
  in
  { fr_flops = flops; fr_bytes = bytes; fr_exact = not !inexact }

let footprint_approximate s =
  List.exists s.per_node ~f:(fun (_, fp) -> fp.fp_approx)
  || Option.is_none
       (List.fold s.per_node ~init:(Some 0) ~f:(fun acc (_, fp) ->
            Option.bind acc ~f:(fun total ->
                Option.bind (Idx.Checked.Int.add ~lo:0 total fp.fp_read_bytes) ~f:(fun total ->
                    Idx.Checked.Int.add ~lo:0 total fp.fp_write_bytes))))

let approximate s = s.flops_approx || footprint_approximate s

let roofline_seconds ?peak_flops ?peak_memory_bandwidth ~flops ~bytes () : float option =
  let legs =
    List.filter_opt
      [
        Option.map peak_flops ~f:(fun p -> Float.of_int flops /. p);
        Option.map peak_memory_bandwidth ~f:(fun p -> Float.of_int bytes /. p);
      ]
  in
  match legs with [] -> None | l -> Some (List.reduce_exn l ~f:Float.max)

(* {2 The ranking score — gh-ocannl-1253}

   [analyze] charges distinct cells under a perfect cache, which is what keeps it a lower bound —
   and what makes every untiled contraction score at its roofline floor. The ranking score charges
   what a plan requests once its reused data cannot stay cached: per block, the cells the block
   touches (its [Grid] loops standing still), times the blocks. The reuse factor of a tiling falls
   out of the per-block footprint; nothing here knows what a matmul is.

   gh-ocannl-1442: the score's rates are its own, not the bound's ceilings — an effective scalar
   issue rate and an achieved DRAM rate, each read as at most its ceiling — and under the per-block
   model the bytes of nodes that never leave the chip (workgroup tiles, thread-private scratch) are
   off the DRAM leg: the fitted issue rate carries their cost for the geometry it was fitted on.

   gh-ocannl-1495: accepted tile-MMA work at the matrix units' own fitted rate, and the per-lane
   operand gathers its statements issue straight from device memory at theirs -- what staging buys,
   which every score before tied: at the gh-ocannl-1190 fp8 site the staged leaves ran 2.3x faster
   than the unstaged argmin. *)

type reuse = {
  ru_requested : (Tn.t * int) list;
  ru_working_set_bytes : int;
  ru_working_set_overflow : bool;
  ru_scratch : Tn.t list;
}
[@@deriving sexp_of]

(* Where a node lives once scheduled: workgroup-shared when the schedule placed it there, per-thread
   when its placement is [Local], device otherwise. *)
let node_space (opt : Low_level.optimized) (tn : Tn.t) =
  if Set.mem opt.Low_level.workgroup_shared tn then `Shared
  else if Tn.Placements.is_local_peek opt.Low_level.optimize_ctx.Low_level.placements tn then
    `Thread
  else `Device

let global_in opt tn = match node_space opt tn with `Device -> true | `Shared | `Thread -> false

(* gh-ocannl-1639: a per-thread node -- routine-local and not workgroup-shared -- whose cells an
   accumulation chain can live in. *)
let private_in opt tn = match node_space opt tn with `Thread -> true | `Shared | `Device -> false

let staged_in (opt : Low_level.optimized) (tn : Tn.t) =
  Set.mem opt.Low_level.workgroup_shared tn
  && (not (Set.mem opt.Low_level.simdgroup_fragments tn))
  && not (Set.mem opt.Low_level.masked_fragments tn)

(* Each loop symbol's hardware axis, from the statement-level loops. Symbols this walk does not
   reach — the loops of an inlined [Local_scope] body, a [Scan_loop] index — read as serial: they
   are iterated inside one work item. *)
let loop_axes (code : Low_level.t) =
  let tbl = Hashtbl.create (module Idx.Symbol) in
  let rec walk () (c : Low_level.t) =
    (match c with
    | Low_level.For_loop { index; axis; _ } -> Hashtbl.set tbl ~key:index ~data:axis
    | _ -> ());
    Low_level.fold_stmt_children ~stmt:walk ~scalar:(fun () _ -> ()) ~init:() c
  in
  walk () code;
  fun s -> Hashtbl.find tbl s |> Option.value ~default:Low_level.Serial

(* gh-ocannl-1633: the serial re-reads of a one-block nest. A nest with no [Grid] loop is one block,
   whose per-block cells are its distinct cells, so the per-block model charged it no re-reads at
   all: a serial kernel's sketches could at best tie it. Inside such a nest, read [a] is re-read
   once per iteration of each enclosing [Serial] loop [L] it is invariant along (no known coordinate
   of its map mentions [L]) whose one iteration -- [L] and every loop outside it standing still --
   touches more global read bytes than the capacity: the cells [a] touches in one iteration of [L]
   are evicted before the next one asks for them again. A loop whose iteration fits keeps them (an
   innermost invariant loop, the accumulator's reduction, always does). The footprint sums each
   node's accesses, capped at the node, and is capped at the nest's own bytes, so a re-read is
   charged only in a nest whose working set spills -- at DRAM, never in the cache tier. Reads the
   map does not describe (whole-node, [Concat], dynamic, uninterpretable) keep their distinct
   charge. The result is each read's factor: the product of its re-reading loops' widths, 1 where
   there are none. *)
(* Non-negative byte arithmetic extended with [+infinity] ([None]) so capacity comparisons preserve
   overflow even when [capacity = Int.max_value]. Negative inputs clamp to 0. *)
let add_opt a b =
  match (a, b) with
  | Some a, Some b -> Idx.Checked.Int.add ~lo:0 (max 0 a) (max 0 b)
  | None, _ | _, None -> None

let mul_opt a b =
  match (a, b) with
  | Some a, _ when a <= 0 -> Some 0
  | _, Some b when b <= 0 -> Some 0
  | Some a, Some b -> Idx.Checked.Int.mul ~lo:0 a b
  | None, _ | _, None -> None

let max_opt a b = match (a, b) with None, _ | _, None -> None | Some a, Some b -> Some (max a b)
let min_opt a b = match (a, b) with None, x | x, None -> x | Some a, Some b -> Some (min a b)
let exceeds_opt ~capacity = function None -> true | Some bytes -> bytes > capacity

let serial_reread_factors ~is_serial ~is_global ~capacity ~(nest_bytes : int option)
    (accesses : Tn.t Affine.access list) : Tn.t Affine.access -> int =
  let reads =
    List.filter accesses ~f:(fun (a : Tn.t Affine.access) -> (not a.a_write) && is_global a.a_tn)
  in
  let elt (a : Tn.t Affine.access) = Ops.prec_in_bytes (Lazy.force a.a_tn.Tn.storage_prec) in
  let footprints = Hashtbl.create (module Idx.Symbol) in
  (* The global read bytes of one iteration of loop [s]: every read under [s], its loops through [s]
     standing still. *)
  let footprint s =
    Hashtbl.find_or_add footprints s ~default:(fun () ->
        let per_node = Hashtbl.create (module Tn) in
        List.iter reads ~f:(fun (b : Tn.t Affine.access) ->
            let loops = Affine.Loop_chain.to_alist b.a_loops in
            match List.findi loops ~f:(fun _ (s', _) -> Idx.equal_symbol s s') with
            | None -> ()
            | Some (depth, _) ->
                let held = List.take loops (depth + 1) in
                let fixed v = List.exists held ~f:(fun (h, _) -> Idx.equal_symbol h v) in
                let cells = fst (access_cells ~fixed b) in
                Hashtbl.update per_node b.a_tn ~f:(fun prev ->
                    add_opt
                      (Option.value prev ~default:(Some 0))
                      (mul_opt (Some cells) (Some (elt b)))));
        min_opt nest_bytes
          (Hashtbl.fold per_node ~init:(Some 0) ~f:(fun ~key:tn ~data:bytes acc ->
               add_opt acc (min_opt bytes (Some (Tn.size_in_bytes_peek tn))))))
  in
  fun (a : Tn.t Affine.access) ->
    let dims = Lazy.force a.a_tn.Tn.dims in
    let view = Affine.view ~dims a.a_map in
    let described =
      (not a.a_whole) && Option.is_none a.a_dyn_axis
      && (not (Idx.Index_vec.exists a.a_map ~f:(function Idx.Concat _ -> true | _ -> false)))
      && not (Array.exists view ~f:(function Affine.Unknown _ -> true | Affine.Known _ -> false))
    in
    if not described then 1
    else
      let mentions s =
        Array.exists view ~f:(function
          | Affine.Known { terms; _ } ->
              List.exists terms ~f:(fun (c, s') -> c <> 0 && Idx.equal_symbol s s')
          | Affine.Unknown _ -> true)
      in
      List.fold (Affine.Loop_chain.to_alist a.a_loops) ~init:1 ~f:(fun factor (s, (lo, hi)) ->
          let w = hi - lo + 1 in
          if w > 1 && is_serial s && (not (mentions s)) && exceeds_opt ~capacity (footprint s) then
            sat_mul factor w
          else factor)

let reuse_traffic ?cache_capacity_bytes ?max_resident_threads ~is_global (code : Low_level.t) :
    reuse =
  let axis = loop_axes code in
  let is_grid s = Low_level.equal_axis_type (axis s) Low_level.Grid in
  let width (lo, hi) = max 0 (hi - lo + 1) in
  (* Per node: requested cells (blocks × per-block cells, summed over its reads). Per launch nest —
     the accesses under one sequence of [Grid] loops: per-block bytes and the blocks. The workgroup
     is the kernel's one launch block ({!Low_level.launch_dims}, per-slot maxima over its nests),
     not a nest's own loop product: a smaller sibling nest still launches the full block, so it
     cannot have more blocks resident than the hardware runs. *)
  let threads = max 1 (Array.fold (Low_level.launch_dims code).Low_level.block ~init:1 ~f:( * )) in
  let requested = Hashtbl.create (module Tn) and order = ref [] in
  let nests = Hashtbl.create (module String) in
  let scratch = Hashtbl.create (module Tn) and scratch_order = ref [] in
  let accesses = Low_level.affine_accesses code in
  let one_block = ref [] in
  List.iter accesses ~f:(fun (a : Tn.t Affine.access) ->
      if (not (is_global a.a_tn)) && not (Hashtbl.mem scratch a.a_tn) then (
        Hashtbl.set scratch ~key:a.a_tn ~data:();
        scratch_order := a.a_tn :: !scratch_order);
      if (not a.a_write) && is_global a.a_tn then (
        let grid =
          List.filter (Affine.Loop_chain.to_alist a.a_loops) ~f:(fun (s, _) -> is_grid s)
        in
        let blocks_opt =
          List.fold grid ~init:(Some 1) ~f:(fun acc (_, r) -> mul_opt acc (Some (width r)))
        in
        let node_bytes = Tn.size_in_bytes_peek a.a_tn in
        let per_block = min (Tn.num_elems a.a_tn) (fst (access_cells ~fixed:is_grid a)) in
        let w = Ops.prec_in_bytes (Lazy.force a.a_tn.Tn.storage_prec) in
        let per_block_bytes = min node_bytes (sat_mul per_block w) in
        let cell =
          Hashtbl.find_or_add requested a.a_tn ~default:(fun () ->
              order := a.a_tn :: !order;
              ref 0)
        in
        let req_delta =
          Option.value ~default:Int.max_value (mul_opt blocks_opt (Some per_block_bytes))
        in
        cell := sat_add !cell req_delta;
        if List.is_empty grid then one_block := (a, per_block_bytes, cell) :: !one_block;
        let key = String.concat ~sep:"," (List.map grid ~f:(fun (s, _) -> Idx.symbol_ident s)) in
        let bytes_opt, nest_blocks_opt =
          Hashtbl.find nests key |> Option.value ~default:(Some 0, blocks_opt)
        in
        Hashtbl.set nests ~key
          ~data:(add_opt bytes_opt (Some per_block_bytes), max_opt nest_blocks_opt blocks_opt)));
  let working_set_opt =
    Hashtbl.fold nests ~init:(Some 0) ~f:(fun ~key:_ ~data:(bytes_opt, blocks_opt) acc ->
        let resident_opt =
          match max_resident_threads with
          | None -> blocks_opt
          | Some t -> min_opt blocks_opt (Some (max 1 (t / threads)))
        in
        max_opt acc (mul_opt bytes_opt resident_opt))
  in
  (* gh-ocannl-1633: the one-block nest's serial re-reads, where it spills the capacity. *)
  (match (cache_capacity_bytes, Hashtbl.find nests "") with
  | Some capacity, Some (nest_bytes, _) when exceeds_opt ~capacity nest_bytes ->
      let factor =
        serial_reread_factors
          ~is_serial:(fun s -> Low_level.equal_axis_type (axis s) Low_level.Serial)
          ~is_global ~capacity ~nest_bytes accesses
      in
      List.iter !one_block ~f:(fun (a, bytes, cell) ->
          let f = factor a in
          if f > 1 then cell := sat_add !cell (sat_mul (f - 1) bytes))
  | _ -> ());
  {
    ru_requested = List.rev_map !order ~f:(fun tn -> (tn, !(Hashtbl.find_exn requested tn)));
    ru_working_set_bytes = Option.value ~default:Int.max_value working_set_opt;
    ru_working_set_overflow = Option.is_none working_set_opt;
    ru_scratch = List.rev !scratch_order;
  }

let spills ?cache_capacity_bytes (r : reuse) =
  match cache_capacity_bytes with
  | Some capacity -> r.ru_working_set_overflow || r.ru_working_set_bytes > capacity
  | None -> false

(* {2 Launch fill — gh-ocannl-1479}

   The compute leg divided by one issue rate tied every scalar leaf of a site whatever its launch: a
   plain leaf whose batch loops run serially inside a few blocks scored like its [bgrid] twin that
   spreads them over the grid, and measured 3-36x slower. Each op-carrying statement's work is now
   attributed to its parallel context ([op_census]'s, so the census cannot drift from [analyze]'s),
   and priced at the issue rate times that context's fill. A context of [B] blocks of [T] active
   threads fills [min 1 (B * min T t / (P * t))] of a device of [P] multiprocessors, each saturating
   its scalar issue at [t] threads: a block counts at most one multiprocessor's saturating share.
   Statements with no work (zero nests, copies) contribute nothing, so a wide sibling nest cannot
   make a narrow contraction look full — which a kernel-wide {!Low_level.launch_dims} reading
   would. *)

type launch_context = {
  lc_blocks : int;
  lc_threads : int;
  lc_tile_mma : bool;
  lc_chains : int option;
  lc_ops : int;
}
[@@deriving sexp_of]

let launch_contexts ?(is_private = fun _ -> false) (code : Low_level.t) : launch_context list =
  let add, totals = ordered_tally (Hashtbl.Poly.create ()) ~first:Fn.id ~combine:( + ) in
  let _, _, _ =
    op_census ~is_private code ~on_ops:(fun ctx ~tile ~chains ops ->
        add (ctx.pc_blocks, ctx.pc_threads, tile, chains) ops)
  in
  totals ~f:(fun (b, t, tile, chains) ops ->
      { lc_blocks = b; lc_threads = t; lc_tile_mma = tile; lc_chains = chains; lc_ops = ops })

type fill_model = { fm_multiprocessors : int; fm_fill_threads : int; fm_chains : int }
[@@deriving sexp_of]

(* gh-ocannl-1821: under [tail], the launch tail. A launch of [B] blocks over [P] multiprocessors
   puts [n = ceil (B / P)] blocks on the busiest multiprocessor, which runs them at [u n = min 1 (n
   * min T t / t)] of its issue; the launch then fills [(B / P) * u n / n] of the device. That is
   the continuous fill exactly where [B <= P], and where [B] is a multiple of [P] at saturation;
   between multiples it is below it: 64 blocks over 46 multiprocessors leave 18 of them running two
   blocks, so the launch fills 32/46 of the device rather than all of it.

   gh-ocannl-1639: a context whose threads carry [c] accumulation chains below the cap [L =
   fm_chains] counts [T * c / L] threads in place of [T]: the fitted [t] saturates with threads that
   each carry at least [L] chains (the calibration's register-tiled threads carry 16), so a thread
   with fewer hides less of the latency on its own. [c] unknown ([None]) or at least [L], or [L =
   1], is the thread-only fill, bitwise.

   gh-ocannl-2262: under [W = lane_width > 1] a block of [T] threads issues in [L = W * ceil (T /
   W)] lanes, of which [T] do work. Its issue is counted in lanes -- [L'] under the chain credit, as
   [T'] above -- and the work done is [T / L] of it: [min 1 (B * min L' t / (P * t)) * T / L] in the
   continuous form, the tail's [busiest] likewise. Unsaturated ([B * L' <= P * t]) that is [B * T' /
   (P * t)], today's fill exactly: a latency-bound launch issues as fast as its live threads.
   Saturated, a 16-thread block on 32-lane groups does half a full group's work per issue slot
   (16-thread 4x4 blocks ran 1.9x slower than 64-thread 2x2 ones at one block tile on rog). [T] a
   multiple of [W], or [W = 1]: bitwise today's. *)
let context_fill ?chains ?(tail = false) ?(lane_width = 1) (fm : fill_model) ~blocks ~threads =
  let p = max 1 fm.fm_multiprocessors and t = max 1 fm.fm_fill_threads in
  let b = max 1 blocks and threads = max 1 threads in
  let w = max 1 lane_width in
  let lanes = if w = 1 then threads else w * ((threads + w - 1) / w) in
  let issuing =
    match chains with
    | Some c when c >= 1 && c < fm.fm_chains ->
        Float.of_int lanes *. Float.of_int c /. Float.of_int fm.fm_chains
    | _ -> Float.of_int lanes
  in
  let issuing = Float.min issuing (Float.of_int t) in
  let fill =
    if tail && b > p then
      let n = (b + p - 1) / p in
      let busiest = Float.min 1. (Float.of_int n *. issuing /. Float.of_int t) in
      Float.of_int b /. Float.of_int p *. busiest /. Float.of_int n
    else
      let effective = Float.of_int b *. issuing in
      Float.min 1. (effective /. (Float.of_int p *. Float.of_int t))
  in
  (* The fraction of the lanes doing work: none to apply at [W = 1] or a lane multiple. *)
  if lanes = threads then fill else fill *. Float.of_int threads /. Float.of_int lanes

(* The contexts as [fm] prices them: those of one launch shape whose chains it credits alike --
   uncredited ([None], or at least the cap) or the same count below it -- merged, in first-reported
   order, their operations summed as integers. At [fm_chains = 1] that is exactly one context per
   launch shape, as {!launch_contexts} reported before the chain census split them, so the sums
   below are the thread-only fill's bitwise. *)
let fill_contexts (fm : fill_model) (contexts : launch_context list) =
  let credited c =
    match c.lc_chains with Some n when n >= 1 && n < fm.fm_chains -> Some n | _ -> None
  in
  let add, totals = ordered_tally (Hashtbl.Poly.create ()) ~first:Fn.id ~combine:( + ) in
  List.iter contexts ~f:(fun c ->
      add (c.lc_blocks, c.lc_threads, c.lc_tile_mma, credited c) c.lc_ops);
  totals ~f:(fun (b, t, tile, chains) ops ->
      { lc_blocks = b; lc_threads = t; lc_tile_mma = tile; lc_chains = chains; lc_ops = ops })

(* One class of statements (scalar ones, or [Tile_mma] ones): its operations, and the sum over its
   contexts of each context's operations divided by its fill. *)
let class_work ?tail ?lane_width fm (contexts : launch_context list) ~tile =
  List.fold (fill_contexts fm contexts) ~init:(0., 0.) ~f:(fun (o, w) c ->
      if Bool.equal c.lc_tile_mma tile && c.lc_ops > 0 then
        let ops = Float.of_int c.lc_ops in
        ( o +. ops,
          w
          +. ops
             /. context_fill ?chains:c.lc_chains ?tail ?lane_width fm ~blocks:c.lc_blocks
                  ~threads:c.lc_threads )
      else (o, w))

(* [work] operations of a class priced as the class's contexts price theirs: the class's own
   fill-divided sum when [work] is the class's whole work (exactly, the common case), else [work]
   scaled by the class's harmonic fill; [work] itself for a class with no work. *)
let filled_work ?tail ?lane_width fm contexts ~tile work =
  let ops, weighted = class_work ?tail ?lane_width fm contexts ~tile in
  if Float.(ops <= 0.) then work
  else if Float.equal work ops then weighted
  else work *. (weighted /. ops)

let launch_fill ?tail ?lane_width fm contexts =
  let ops, weighted = class_work ?tail ?lane_width fm contexts ~tile:false in
  if Float.(ops <= 0.) then 1. else ops /. weighted

(* {2 Staged operand copies — gh-ocannl-1821}

   What orders a site's staged blocktile geometries against each other: the bytes the operand
   staging copies move into workgroup memory, summed over every block and k-step, which is [M * N *
   K * (BM + BN) / (BM * BN)] cells for a [BM x BN] block tile -- independent of the k-block depth.
   At the gh-ocannl-1479 cells (rog, RTX 5070 Ti) this explained 71% of the within-cell variance of
   the measured times of the staged leaves on its own, and the k-step count none (R^2 0.007, a zero
   coefficient beside the others): the score's compute leg, flat across them, hid the 1.3-2x spread
   between 64-, 32- and 16-wide block tiles that the memory leg's cache term counts but [max]
   discards.

   A copy is a [Set] into a staged node -- a workgroup-shared node that is not a fragment, which the
   caller's [is_staged] says -- whose value is a plain read of an unstaged node: a [Get], possibly
   behind a precision-preserving [Unop] or the [Where]-with-a-constant fringe guard a padded tile
   renders. A zero fill (a constant), a reduction into a shared scratch (it carries operations), a
   [Set_from_vec] and a [Set_dynamic] are not copies. A kernel with a [Tile_mma] statement has none:
   the matrix units' fitted rate already prices their staging (gh-ocannl-1495). Each copy's bytes
   are its executions times the staged node's element width, attributed to its parallel context.
   Unlike the op census, a statement guard of the form [i < c] (a conjunction of them) on an
   enclosing loop's index from 0 counts the iterations it admits: that is the shape of a partitioned
   copy whose tile is narrower than the workgroup axis it spreads over (gh-ocannl-1661's restrict
   fallback -- [if (ty < 8)] on 16 rows of threads for a k-block of 8), and taken, it doubled a
   64-wide tile's volume to the 32-wide one's. Any other guard is taken.

   gh-ocannl-2262, shared loads: the same traversal counts the cells a thread reads from staged
   nodes. One cell -- one node at syntactically equal indices -- counts once per straight-line body,
   one iteration of its innermost enclosing loop: the register file serves its repeats, which is
   what a materialized register tile's [rm * rn] unrolled updates do with their [rm + rn] operand
   cells per k-step (raw reads would count two a multiply-add at every tile). A loop body, a scan
   body and a hoisted scope's body start afresh; a guard does not (its statements run in the same
   iteration). Each distinct cell counts at its first read's executions. *)

type context_count = { cx_blocks : int; cx_threads : int; cx_count : float } [@@deriving sexp_of]

type operand_census = {
  oc_staged : context_count list;
  oc_idle : context_count list;
  oc_direct : context_count list;
  oc_shared : context_count list;
  oc_barriers : context_count list;
}

(* The guards a staging copy's value sits behind, or [None] where [sc] is not a plain read of an
   unstaged node. *)
let rec staging_guards ~is_staged (sc : Low_level.scalar_t) =
  match sc with
  | Low_level.Get (src, _) when not (is_staged src) -> Some []
  | Unop (Ops.Identity, (a, _)) -> staging_guards ~is_staged a
  | Round_read (r, _) -> staging_guards ~is_staged (Low_level.scalar_of_read r)
  | Ternop (Ops.Where, (cond, _), (a, _), (Constant _, _))
  | Ternop (Ops.Where, (cond, _), (Constant _, _), (a, _)) ->
      Option.map (staging_guards ~is_staged a) ~f:(List.cons cond)
  | _ -> None

(* The iterations an enclosing loop from 0 still runs, as the guards around the walk admit them. *)
type admitted_iterations = { ai_count : int; ai_workgroup : bool }

(* The iterations an [i < c] guard admits per index, where [i] is an enclosing loop's index from 0
   -- at most what the enclosing guards already admit of it ([env] maps each such index to its
   count, its extent where unguarded); [None] for any other guard. *)
let rec admitted env (cond : Low_level.scalar_t) =
  match cond with
  | Low_level.Binop (Ops.Cmplt, (Embed_index (Idx.Iterator s), _), (Constant c, _)) -> (
      match List.Assoc.find env s ~equal:Idx.equal_symbol with
      | Some current when Float.is_integer c ->
          let ai_count = Int.clamp_exn (Float.to_int c) ~min:0 ~max:current.ai_count in
          Some [ (s, { current with ai_count }) ]
      | _ -> None)
  | Binop (Ops.And, (a, _), (b, _)) -> (
      match Option.map2 (admitted env a) (admitted env b) ~f:( @ ) with
      (* One index bounded twice in one conjunction: taken. *)
      | Some fs when List.contains_dup fs ~compare:(fun (s1, _) (s2, _) -> Idx.compare_symbol s1 s2)
        ->
          None
      | r -> r)
  | _ -> None

(* Where {!operand_census}'s traversal stands. [cw_wg_scale] tracks [cw_scale] without shrinking for
   [Workgroup] [i < c] guards (gh-ocannl-2280): [Serial] and [Grid] bounds shrink both, while a
   [Workgroup] partition guard leaves [cw_wg_scale - cw_scale] workgroup lanes idle across the phase
   barrier. [cw_barrier_trips] tracks enclosing non-[Workgroup] trips ([Grid], [Serial],
   [Scan_loop]) so explicit [Workgroup_barrier] executions scale by launch [block_threads]
   independently of 2D/3D workgroup decomposition or whether a barrier sits inside or beside
   [Workgroup] loops (gh-ocannl-2516). *)
type census_walk = {
  cw_ctx : par_ctx;
  cw_scale : int;
  cw_wg_scale : int;
  cw_barrier_trips : int;
  cw_env : (Idx.symbol * admitted_iterations) list;
  cw_guards : Low_level.scalar_arg list;
  cw_localized : chain_target option;
      (** The accumulator an enclosing serial reduction holds in a register. *)
  cw_seen : (int * Idx.Index_vec.t) Hash_set.t;
      (** The staged cells this straight-line body has read. *)
}

(* [w] narrowed to the iterations [bounds] admit. [cw_scale] carries each guarded index's count as
   [cw_env] has it -- its extent, or what an enclosing guard admits of it -- so replacing that count
   with the new one is exact, and nested guards on one index compose as their minimum. *)
let restrict_walk w bounds =
  List.fold bounds ~init:w ~f:(fun w (s, admitted) ->
      let current = (List.Assoc.find_exn w.cw_env s ~equal:Idx.equal_symbol).ai_count in
      let rescale scale = if current > 0 then scale / current * admitted.ai_count else scale in
      {
        w with
        cw_scale = rescale w.cw_scale;
        cw_wg_scale = (if admitted.ai_workgroup then w.cw_wg_scale else rescale w.cw_wg_scale);
        cw_env = List.Assoc.add w.cw_env s admitted ~equal:Idx.equal_symbol;
      })

let operand_census ?is_global ?(shared = false) ?(barriers = false) ~is_staged (code : Low_level.t)
    =
  let module Access = Low_level.Access_fold in
  let rec has_tile_mma found (c : Low_level.t) =
    if found then true
    else
      match c with
      | Low_level.Tile_mma _ -> true
      | other ->
          Low_level.fold_stmt_children ~stmt:has_tile_mma
            ~scalar:(fun acc _ -> acc)
            ~init:false other
  in
  if has_tile_mma false code then
    { oc_staged = []; oc_idle = []; oc_direct = []; oc_shared = []; oc_barriers = [] }
  else
    let tally () =
      let add, totals = ordered_tally (Hashtbl.Poly.create ()) ~first:Fn.id ~combine:( +. ) in
      let add (ctx : par_ctx) count = add (ctx.pc_blocks, ctx.pc_threads) count in
      let contexts () =
        totals ~f:(fun (b, t) count -> { cx_blocks = b; cx_threads = t; cx_count = count })
      in
      (add, contexts)
    in
    let add_staged, staged = tally () in
    let add_idle, idle = tally () in
    let direct = Option.map is_global ~f:(fun is_global -> (is_global, tally ())) in
    let shared_tally = if shared then Some (tally ()) else None in
    let barrier_tally = if barriers then Some (tally ()) else None in
    let launch_block_threads =
      lazy (max 1 (Array.fold (Low_level.launch_dims code).Low_level.block ~init:1 ~f:( * )))
    in
    let fresh () = Hash_set.Poly.create () in
    let loop_ranges = lazy (Low_level.loop_ranges code) in
    let scalar_policy : Access.policy =
      {
        discarded_operands = Skip;
        gated_operands = Visit;
        dead_loops = Skip;
        local_scopes = Skip;
        guards = Ignore;
        scan_implicit = Skip;
      }
    in
    let bytes scale tn =
      Float.of_int scale *. Float.of_int (Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec))
    in
    let rec go w (c : Low_level.t) =
      match c with
      | Low_level.Seq (a, b) ->
          go w a;
          go w b
      | For_loop { index; from_; to_; body; axis } ->
          let extent = max 0 (to_ - from_ + 1) in
          let hardware = Low_level.hardware_kind_of_axis axis in
          let ctx = w.cw_ctx in
          let cw_ctx =
            match hardware with
            | Some `Grid -> { ctx with pc_blocks = ctx.pc_blocks * extent }
            | Some `Workgroup -> { ctx with pc_threads = ctx.pc_threads * extent }
            | None -> ctx
          in
          let is_wg = match hardware with Some `Workgroup -> true | _ -> false in
          let cw_env =
            if from_ = 0 then (index, { ai_count = extent; ai_workgroup = is_wg }) :: w.cw_env
            else w.cw_env
          in
          let cw_localized =
            match (direct, w.cw_localized, hardware) with
            | Some _, None, None -> (
                (* Ask the renderer's serial peel rule before suppressing repeated reads of its
                   register-held accumulator. Hardware levels keep their scheduled reads. *)
                match
                  Low_level.decide_accum_width
                    ~extra_level:(fun _ _ -> false)
                    ~dominating_guards:w.cw_guards ~loop_ranges:(Lazy.force loop_ranges) ~index
                    ~from_ ~to_ body
                with
                | Accum_base { tn; idcs; pinned = None; base = `Update _; _ } ->
                    Some (Chain_cell (tn, idcs))
                | _ -> None)
            | _, localized, _ -> localized
          in
          let cw_barrier_trips =
            if is_wg then if extent = 0 then 0 else w.cw_barrier_trips
            else w.cw_barrier_trips * extent
          in
          go
            {
              w with
              cw_ctx;
              cw_scale = w.cw_scale * extent;
              cw_wg_scale = w.cw_wg_scale * extent;
              cw_barrier_trips;
              cw_env;
              cw_localized;
              cw_seen = fresh ();
            }
            body
      | Scan_loop { from_; to_; body; carried; _ } ->
          let extent = max 0 (to_ - from_ + 1) in
          List.iter carried ~f:(fun c -> reads w [ c.Low_level.init ]);
          go
            {
              w with
              cw_scale = w.cw_scale * extent;
              cw_wg_scale = w.cw_wg_scale * extent;
              cw_barrier_trips = w.cw_barrier_trips * extent;
              cw_seen = fresh ();
            }
            body
      | If { cond = (cond, _) as condition; body } ->
          reads w [ cond ];
          let bounds = Option.value (admitted w.cw_env cond) ~default:[] in
          go (restrict_walk { w with cw_guards = condition :: w.cw_guards } bounds) body
      | Workgroup_barrier -> (
          match barrier_tally with
          | Some (add_barriers, _) when w.cw_barrier_trips > 0 ->
              let threads = Lazy.force launch_block_threads in
              add_barriers
                { w.cw_ctx with pc_threads = threads }
                (Float.of_int w.cw_barrier_trips *. Float.of_int threads)
          | _ -> ())
      | Set { tn; llsc; _ } -> (
          match if is_staged tn then staging_guards ~is_staged llsc else None with
          | Some staged_guards ->
              add_staged w.cw_ctx (bytes w.cw_scale tn);
              if w.cw_wg_scale > w.cw_scale then
                add_idle w.cw_ctx (bytes (w.cw_wg_scale - w.cw_scale) tn);
              reads w staged_guards
          | None -> reads w ?self:w.cw_localized [ llsc ])
      | Set_local (_, llsc) | Set_from_vec { arg = llsc, _; _ } -> reads w [ llsc ]
      | Set_dynamic { dyn_value = index, _; llsc; _ } -> reads w [ index; llsc ]
      | _ -> ()
    and reads w ?self roots =
      if Option.is_some direct || Option.is_some shared_tally then
        let add_direct =
          match direct with
          | Some (is_global, (add_direct, _)) ->
              fun tn ->
                if w.cw_scale > 0 && is_global tn then add_direct w.cw_ctx (bytes w.cw_scale tn)
          | None -> fun _ -> ()
        in
        let add_shared =
          match shared_tally with
          | Some (add_shared, _) ->
              fun tn idcs ->
                let cell = (tn.Tn.id, idcs) in
                if w.cw_scale > 0 && is_staged tn && not (Hash_set.mem w.cw_seen cell) then (
                  Hash_set.add w.cw_seen cell;
                  add_shared w.cw_ctx (Float.of_int w.cw_scale))
          | None -> fun _ _ -> ()
        in
        (* The renderer emits a scope ID once per statement or scan initializer. The census counts
           both arms with their guards taken, so their order is immaterial. *)
        let emitted = lazy (Hash_set.create (module Low_level.Scope_id)) in
        let scalar _ () (sc : Low_level.scalar_t) =
          (match sc with
          | Get (tn, idcs) ->
              add_shared tn idcs;
              if not (Option.exists self ~f:(equal_chain_target (Chain_cell (tn, idcs)))) then
                add_direct tn
          | Get_dynamic { tn; _ } | Get_merge_buffer (tn, _) -> add_direct tn
          | Local_scope { id; body; _ } ->
              let emitted = Lazy.force emitted in
              if not (Hash_set.mem emitted id) then (
                Hash_set.add emitted id;
                go { w with cw_localized = None; cw_seen = fresh () } body)
          | _ -> ());
          Access.Continue ()
        in
        let hooks = { (Access.hooks ()) with scalar } in
        List.iter roots ~f:(fun sc -> Access.fold_scalar ~policy:scalar_policy ~hooks ~init:() sc)
    in
    go
      {
        cw_ctx = top_ctx;
        cw_scale = 1;
        cw_wg_scale = 1;
        cw_barrier_trips = 1;
        cw_env = [];
        cw_guards = [];
        cw_localized = None;
        cw_seen = fresh ();
      }
      code;
    {
      oc_staged = staged ();
      oc_idle = idle ();
      oc_direct = Option.value_map direct ~default:[] ~f:(fun (_, (_, contexts)) -> contexts ());
      oc_shared = Option.value_map shared_tally ~default:[] ~f:(fun (_, contexts) -> contexts ());
      oc_barriers = Option.value_map barrier_tally ~default:[] ~f:(fun (_, contexts) -> contexts ());
    }

(* The counts as the compute leg divides them by their rate: each context's over its own fill under
   a fill model, as counted without one. *)
let filled ?fill_model ?tail ?lane_width (counts : context_count list) =
  List.sum
    (module Float)
    counts
    ~f:(fun c ->
      match fill_model with
      | None -> c.cx_count
      | Some fm ->
          c.cx_count /. context_fill ?tail ?lane_width fm ~blocks:c.cx_blocks ~threads:c.cx_threads)

(* gh-ocannl-2262: the register tile the launch sweep fits [issue_rate] and [fill_threads] on
   ([Calibrate.default_launch_geometries] takes it from here), and its shared-load cells per scalar
   operation: [rm + rn] cells a k-step for [rm * rn] multiply-adds of two operations each, 1/4 at
   4x4. The fitted issue rate already carries the shared loads of that reuse, so the score prices
   only the loads beyond it. *)
let calibration_register_tile = (4, 4)

let reference_loads_per_op =
  let rm, rn = calibration_register_tile in
  Float.of_int (rm + rn) /. Float.of_int (2 * rm * rn)

(* Each context's shared loads beyond the reference reuse of its own scalar operations: the scalar
   (non-[Tile_mma]) operations of the launch contexts of its launch shape, whatever their chains.
   Contexts at or below the reference are dropped: the term only raises a leg. *)
let excess_shared_loads (contexts : launch_context list) (loads : context_count list) =
  List.filter_map loads ~f:(fun l ->
      let ops =
        List.sum
          (module Int)
          contexts
          ~f:(fun c ->
            if c.lc_blocks = l.cx_blocks && c.lc_threads = l.cx_threads && not c.lc_tile_mma then
              c.lc_ops
            else 0)
      in
      let excess = l.cx_count -. (reference_loads_per_op *. Float.of_int ops) in
      if Float.(excess > 0.) then Some { l with cx_count = excess } else None)

(* {2 Memory transactions — gh-ocannl-1600}

   Every score above ties a layout whose lanes read contiguous cells with one whose lanes stride
   through memory: same work, same launch, same per-block footprints. What differs is how many
   memory transactions an access issues. Per global access, the kernel's launch block is formed
   (threads linearized slot [.x] fastest, {!Low_level.hardware_axes}); each active lane's byte span
   is read off the access's coordinate view at the lane's coordinates, every other symbol at its
   base; and the distinct [sector]-byte sectors the block's lanes touch together are set against the
   compact count for the same distinct bytes. The excess is the feature: zero for a fully coalesced
   access, so pricing it changes no score of a kernel without one. The block's lane groups (warps,
   wavefronts, simdgroups) are counted together, not each on its own: a sector one group
   over-fetches the multiprocessor's L1 serves to the sibling group reading its other half
   (gh-ocannl-1661's partitioned staging copies put [.x] on rows and [.y] along them, so each warp
   of an 8 x 8 block reads half of eight sectors whose other halves its sibling reads; counted per
   group, that excess ranked those -- the fastest measured leaves, by 1.8x on tuf -- below 16-thread
   tiles at every gh-ocannl-1479 qkv and outproj cell). The lane width still sizes the register-tile
   window below and the uncovered estimate.

   Activity follows the access's own loops: a lane whose coordinate on a slot lies outside the
   access's loop of that slot is idle, so a wide sibling nest lends a narrow access no lanes. A slot
   the access has no loop of is a broadcast: its lanes read the same addresses. Serial and grid
   iterations shift the base. A lane's innermost run -- the serial loops nested inside every
   hardware loop, while a lane group's footprint over them stays within [transaction_tile_bytes] (8
   KiB, an L1-scale share per lane group) -- is counted as one footprint with its block's: its
   iterations issue back to back, so a sector one over-fetches serves the next from L1 (a 4-wide
   register tile's lanes stride by 16 bytes per instruction and still read contiguous sectors
   together; so do a staging copy's lanes walking a row each). Over the other serial and grid
   iterations, with [g] the gcd of the sector and the byte strides of every symbol neither a lane's
   nor the tile's, the count is averaged over the base residues [0, g, 2g, ...] below the sector
   (once where [g] is the sector itself: the count is invariant) — uniformly, an approximation where
   the loops do not cover whole residue cycles. Buffers start sector-aligned. Guarded accesses are
   counted guards-taken. An access with an [Unknown] coordinate (a dynamic axis, a [Concat]) is
   counted one sector per active lane and reported uncovered: an estimate, never exact evidence.
   [Tile_mma] statements are left out: their fallback is not what an accepted statement emits, and
   the tile-MMA and device-gather terms price what it does. Workgroup-shared and thread-private
   nodes are not global and not counted (bank conflicts are not modeled). *)

let transaction_sector_bytes = 32
let transaction_tile_bytes = 8192

type transactions = { tx_excess : context_count list; tx_uncovered : int } [@@deriving sexp_of]

let no_transactions = { tx_excess = []; tx_uncovered = 0 }

let rec without_tile_mma : Low_level.t -> Low_level.t = function
  | Low_level.Tile_mma _ -> Low_level.Noop
  | other -> Low_level.map_stmt_bodies ~stmt:without_tile_mma other

let rec gcd a b = if b = 0 then a else gcd b (a % b)

(* The distinct sectors a group's byte spans touch, the spans sorted by start and shifted by [shift]
   bytes. *)
let span_sectors ~sector ~shift (spans : (int * int) array) =
  let count = ref 0 and last = ref None in
  Array.iter spans ~f:(fun (start, len) ->
      let lo = Int.( /% ) (start + shift) sector
      and hi = Int.( /% ) (start + shift + len - 1) sector in
      let lo = match !last with Some l -> max lo (l + 1) | None -> lo in
      if hi >= lo then (
        count := !count + (hi - lo + 1);
        last := Some hi));
  !count

(* The distinct bytes of sorted spans. *)
let span_union_bytes (spans : (int * int) array) =
  let total = ref 0 and reach = ref None in
  Array.iter spans ~f:(fun (start, len) ->
      let stop = start + len in
      match !reach with
      | Some r when stop <= r -> ()
      | Some r when start < r ->
          total := !total + (stop - r);
          reach := Some stop
      | _ ->
          total := !total + len;
          reach := Some stop);
  !total

let interval_width (lo, hi) = max 0 (hi - lo + 1)

(* Row-major flat strides of the view's coordinates. *)
let view_strides view =
  let n = Array.length view in
  let st = Array.create ~len:n 1 in
  for i = n - 2 downto 0 do
    let size =
      match view.(i + 1) with Affine.Known { size; _ } | Affine.Unknown { size; _ } -> size
    in
    st.(i) <- st.(i + 1) * max 1 size
  done;
  st

(* A symbol's flat cell stride in the access's address. *)
let flat_stride view ~strides s =
  Array.foldi view ~init:0 ~f:(fun i acc -> function
    | Affine.Unknown _ -> acc
    | Affine.Known { terms; _ } ->
        List.fold terms ~init:acc ~f:(fun acc (c, s') ->
            if Idx.equal_symbol s s' then acc + (c * strides.(i)) else acc))

(* The access's flat cell address where each symbol [s] stands at [value s]. *)
let flat_address view ~strides ~value =
  Array.foldi view ~init:0 ~f:(fun i acc -> function
    | Affine.Unknown _ -> acc
    | Affine.Known { terms; offset; _ } ->
        let v = List.fold terms ~init:offset ~f:(fun v (c, s) -> v + (c * value s)) in
        acc + (v * strides.(i)))

(* What one lane reads back to back: the serial loops nested inside every hardware loop. A lane
   issues their iterations back to back, so the sectors one over-fetches serve the next from L1, and
   they are counted as one footprint with the lane group's, not one instruction at a time. Those
   that walk the lane's cells contiguously (each stride the extent the previous ones cover) fold
   into one byte span per lane; the innermost others are enumerated while the lane group's footprint
   stays within [transaction_tile_bytes]. *)
type lane_run = {
  lr_folded : Idx.symbol list;
  lr_cells : int;  (** The contiguous cells the folded loops walk. *)
  lr_tile : (Idx.symbol * (int * int)) list;  (** The enumerated loops. *)
}

(* [inner]: the serial loops inside every hardware loop, innermost first. [vec_cells]: the cells one
   instance of the access covers. *)
let lane_run ~lane_width ~elt ~vec_cells ~stride inner =
  let lr_folded, lr_cells =
    let by_stride =
      List.sort inner ~compare:(fun (s1, _) (s2, _) ->
          Int.compare (Int.abs (stride s1)) (Int.abs (stride s2)))
    in
    let rec fold acc cells = function
      | (s, r) :: rest when interval_width r > 1 && stride s = cells ->
          fold (s :: acc) (cells * interval_width r) rest
      | (s, r) :: rest when interval_width r <= 1 -> fold (s :: acc) cells rest
      | _ -> (acc, cells)
    in
    fold [] vec_cells by_stride
  in
  let lr_tile =
    let rec keep acc cells = function
      | (s, _) :: rest when List.mem lr_folded s ~equal:Idx.equal_symbol -> keep acc cells rest
      | (s, r) :: rest
        when lane_width * cells * interval_width r * lr_cells * elt <= transaction_tile_bytes ->
          keep ((s, r) :: acc) (cells * interval_width r) rest
      | _ -> acc
    in
    keep [] 1 inner
  in
  { lr_folded; lr_cells; lr_tile }

let in_lane_run run s =
  List.mem run.lr_folded s ~equal:Idx.equal_symbol
  || List.Assoc.mem run.lr_tile s ~equal:Idx.equal_symbol

(* Every point of the enumerated tile's box, as symbol values. *)
let tile_points tile =
  List.fold tile ~init:[ [] ] ~f:(fun points (s, ((lo, _) as r)) ->
      List.concat_map points ~f:(fun pt ->
          List.init (interval_width r) ~f:(fun i -> (s, lo + i) :: pt)))

(* The byte offsets within a sector an access starts at, over the iterations of the symbols that
   neither a lane nor its run binds ([fixed]): the multiples of the residue step, the gcd of the
   sector and the varying byte stride of each such symbol. A symbol in several coordinates moves
   them together, so its stride is its summed flat one ([x[k, k + w]] steps by one row plus one
   cell), never each coordinate's on its own. *)
let sector_residues view ~sector ~elt ~stride ~loops ~fixed =
  let symbols =
    Array.fold view ~init:[] ~f:(fun acc -> function
      | Affine.Unknown _ -> acc
      | Affine.Known { terms; _ } ->
          List.fold terms ~init:acc ~f:(fun acc (_, s) ->
              if List.mem acc s ~equal:Idx.equal_symbol then acc else s :: acc))
  in
  let step =
    List.fold symbols ~init:sector ~f:(fun g s ->
        let varies =
          match Affine.Loop_chain.find loops s with Some r -> interval_width r > 1 | None -> true
        in
        if varies && not (fixed s) then gcd g (Int.abs (stride s * elt)) else g)
  in
  let step = if step <= 0 then sector else step in
  List.init (sector / step) ~f:(fun i -> i * step)

(* The launch block as {!access_transactions} asks about it. *)
type thread_block = {
  tb_threads : int;
  tb_coord : int -> int -> int;
      (** Each linear thread's coordinate per workgroup slot, [.x] fastest. *)
  tb_axis : Idx.symbol -> ([ `Grid | `Workgroup ] * int) option;
      (** A hardware loop's kind and slot; [None] for a serial loop. *)
}

let thread_block (code : Low_level.t) =
  let hw = Hashtbl.create (module Idx.Symbol) in
  List.iter (Low_level.hardware_axes code) ~f:(fun (h : Low_level.hardware_axis_info) ->
      Hashtbl.set hw ~key:h.ha_index ~data:(h.ha_kind, h.ha_slot));
  let block = (Low_level.launch_dims code).Low_level.block in
  let b0 = max 1 block.(0) and b1 = max 1 block.(1) in
  {
    tb_threads = max 1 (Array.fold block ~init:1 ~f:( * ));
    tb_coord = (fun l slot -> match slot with 0 -> l % b0 | 1 -> l / b0 % b1 | _ -> l / (b0 * b1));
    tb_axis = Hashtbl.find hw;
  }

(* One access's share of {!memory_transactions}: its parallel context and excess sectors over the
   launch, and whether its address map was known. *)
let access_transactions ~sector ~lane_width (block : thread_block) (a : Tn.t Affine.access) =
  let elt = Ops.prec_in_bytes (Lazy.force a.a_tn.Tn.storage_prec) in
  let view = Affine.view ?dyn_axis:a.a_dyn_axis ~dims:(Lazy.force a.a_tn.Tn.dims) a.a_map in
  let known =
    Array.for_all view ~f:(function Affine.Known _ -> true | Affine.Unknown _ -> false)
  in
  let strides = view_strides view in
  let stride = flat_stride view ~strides in
  let loops = Affine.Loop_chain.to_alist a.a_loops in
  let run =
    lane_run ~lane_width ~elt ~stride
      ~vec_cells:(if a.a_vec_last then max 1 a.a_vec_len else 1)
      (if known then
         List.take_while (List.rev loops) ~f:(fun (s, _) -> Option.is_none (block.tb_axis s))
       else [])
  in
  let blocks = ref 1 and threads = ref 1 and serial = ref 1 and lanes = ref [] in
  List.iter loops ~f:(fun (s, r) ->
      match block.tb_axis s with
      | Some (`Grid, _) -> blocks := !blocks * interval_width r
      | Some (`Workgroup, slot) ->
          threads := !threads * interval_width r;
          lanes := (s, slot, r) :: !lanes
      | None -> if not (in_lane_run run s) then serial := !serial * interval_width r);
  let lanes = !lanes in
  let active l =
    List.for_all lanes ~f:(fun (_, slot, (lo, hi)) ->
        let c = block.tb_coord l slot in
        lo <= c && c <= hi)
  in
  let excess =
    if not known then
      (* One sector per active lane: an estimate, reported uncovered. *)
      let groups = (block.tb_threads + lane_width - 1) / lane_width in
      List.sum
        (module Float)
        (List.init groups ~f:Fn.id)
        ~f:(fun g ->
          let n =
            List.count
              (List.init lane_width ~f:(fun i -> (g * lane_width) + i))
              ~f:(fun l -> l < block.tb_threads && active l)
          in
          let compact = ((n * run.lr_cells * elt) + sector - 1) / sector in
          Float.of_int (max 0 (n - compact)))
    else
      let lane_value l s =
        List.find_map lanes ~f:(fun (s', slot, _) ->
            if Idx.equal_symbol s s' then Some (block.tb_coord l slot) else None)
      in
      (* A symbol neither a lane's nor enumerated sits at its loop's first iteration: a folded run's
         span starts there (a [Schedule.Partition] segment keeps absolute ranges), and for a symbol
         in the residue step, any base is a multiple of that step and so only permutes the residues
         averaged over. *)
      let address l pt =
        flat_address view ~strides ~value:(fun s ->
            match lane_value l s with
            | Some v -> v
            | None -> (
                match List.Assoc.find pt s ~equal:Idx.equal_symbol with
                | Some v -> v
                | None -> (
                    match Affine.Loop_chain.find a.a_loops s with Some (lo, _) -> lo | None -> 0)))
      in
      (* gh-ocannl-1600 (after gh-ocannl-1661): the block's lane groups together -- the
         multiprocessor's L1 serves a sector one group over-fetches to the sibling group reading its
         other half, as it serves a lane's next iteration. *)
      let points = tile_points run.lr_tile in
      let spans =
        Array.of_list
          (List.concat_map
             (List.filter (List.init block.tb_threads ~f:Fn.id) ~f:active)
             ~f:(fun l -> List.map points ~f:(fun pt -> (address l pt * elt, run.lr_cells * elt))))
      in
      if Array.is_empty spans then 0.
      else (
        Array.sort spans ~compare:(fun (a, _) (b, _) -> Int.compare a b);
        let compact = (span_union_bytes spans + sector - 1) / sector in
        let residues =
          sector_residues view ~sector ~elt ~stride ~loops:a.a_loops ~fixed:(fun s ->
              in_lane_run run s || List.exists lanes ~f:(fun (s', _, _) -> Idx.equal_symbol s s'))
        in
        let total =
          List.sum (module Int) residues ~f:(fun shift -> span_sectors ~sector ~shift spans)
        in
        let avg = Float.of_int total /. Float.of_int (List.length residues) in
        Float.max 0. (avg -. Float.of_int compact))
  in
  let executions = Float.of_int (!blocks * !serial) in
  ((!blocks, !threads), executions *. excess, known)

let memory_transactions ?(sector = transaction_sector_bytes) ~lane_width ~is_global
    (code : Low_level.t) : transactions =
  let code = without_tile_mma code in
  let lane_width = max 1 lane_width and sector = max 1 sector in
  let block = thread_block code in
  let add, totals = ordered_tally (Hashtbl.Poly.create ()) ~first:Fn.id ~combine:( +. ) in
  let uncovered = ref 0 in
  List.iter (Low_level.affine_accesses code) ~f:(fun (a : Tn.t Affine.access) ->
      if is_global a.a_tn && not a.a_whole then (
        let context, excess, known = access_transactions ~sector ~lane_width block a in
        if not known then Int.incr uncovered;
        add context excess));
  {
    tx_excess = totals ~f:(fun (b, t) count -> { cx_blocks = b; cx_threads = t; cx_count = count });
    tx_uncovered = !uncovered;
  }

(* gh-ocannl-1600: theoretical occupancy -- the occupancy calculator's, registers aside: the blocks
   of [block_threads] threads and [workgroup_bytes] workgroup bytes one multiprocessor keeps
   resident, at least one (a block over either budget does not launch at all, which the hardware
   limits check refuses first), as a fraction of its [threads_per_mp] thread slots. *)
let occupancy ~workgroup_bytes ~block_threads ~threads_per_mp ~bytes_per_mp =
  let t = max 1 block_threads and tpm = max 1 threads_per_mp in
  let by_threads = tpm / t in
  let by_bytes =
    if workgroup_bytes <= 0 then by_threads else max 0 bytes_per_mp / workgroup_bytes
  in
  let resident = max 1 (min by_threads by_bytes) in
  Float.min 1. (Float.of_int (resident * t) /. Float.of_int tpm)

(* A ranking rate is at most its ceiling — the envelope constant the bound divides by — so every leg
   priced at it is at least the bound's leg over the same counts; unset, it is the ceiling. *)
let ranking_rate ~ceiling rate = match rate with None -> ceiling | Some r -> Float.min r ceiling

(* Accumulate global distinct and requested bytes directly from per-node counts (excluding
   chip-resident scratch nodes) with independent saturation, rather than subtracting scratch from a
   saturated all-node total. *)
let global_memory_bytes (s : summary) (r : reuse) =
  let scratch = Set.of_list (module Tn) r.ru_scratch in
  let requested_map =
    List.fold r.ru_requested
      ~init:(Map.empty (module Tn))
      ~f:(fun acc (tn, req) ->
        if Set.mem scratch tn then acc
        else Map.update acc tn ~f:(fun prev -> sat_add (Option.value prev ~default:0) req))
  in
  let distinct, requested =
    List.fold s.per_node ~init:(0, 0) ~f:(fun (distinct, requested) (tn, fp) ->
        if Set.mem scratch tn then (distinct, requested)
        else
          let node_distinct = sat_add fp.fp_read_bytes fp.fp_write_bytes in
          let req_reads =
            match Map.find requested_map tn with
            | Some req -> max fp.fp_read_bytes req
            | None -> fp.fp_read_bytes
          in
          let node_requested = sat_add req_reads fp.fp_write_bytes in
          (sat_add distinct node_distinct, sat_add requested node_requested))
  in
  let requested =
    Map.fold requested_map ~init:requested ~f:(fun ~key:tn ~data:req acc ->
        if List.Assoc.mem s.per_node tn ~equal:Tn.equal then acc else sat_add acc req)
  in
  (distinct, requested)

(* gh-ocannl-1495: the device gathers priced, where a rate prices them: [None] without a rate or
   without gathers, so an unset rate leaves the compute leg's arithmetic exactly as before. *)
let priced_gathers ~device_gathers device_gather_rate =
  match device_gather_rate with
  | Some g when device_gathers > 0 && Float.(g > 0.) -> Some (Float.of_int device_gathers, g)
  | _ -> None

(* The tile-MMA work and the device gathers as the compute leg prices them: each over its [Tile_mma]
   contexts' fill under a launch model, as counted without one. *)
let filled_mma_terms ?tail ?lane_width ?launch ~mma ~gathers () =
  match launch with
  | Some (fm, contexts) ->
      ( filled_work ?tail ?lane_width fm contexts ~tile:true mma,
        filled_work ?tail ?lane_width fm contexts ~tile:true gathers )
  | None -> (mma, gathers)

type occupancy_policy = Auto | Capacity of int | Disabled [@@deriving sexp_of]

type preset_rates = {
  capacity : int option;
  cache_rate : float option;
  scalar_rate : float option;
  dram_rate : float option;
  matrix_rate : float option;
  gather_rate : float option;
  fill : fill_model option;
  sector_rate : float option;
  wg_capacity : occupancy_policy;
  copy_rate : float option;
}
[@@deriving sexp_of]

type rates = {
  preset : preset_rates;
  idle_rate : float option;
  shared_rate : float option;
  sync_rate : float option;
  lane_width : int;
}
[@@deriving sexp_of]

(* gh-ocannl-1821: the launch tail and the staged-copy rate are one calibration, so the score
   quantizes its fill by the tail exactly where it prices that rate -- a positive one, as the
   delivery term does. gh-ocannl-2796: derived here, never a field a caller sets beside the rate. *)
let launch_tail (p : preset_rates) =
  match p.copy_rate with Some r -> Float.(r > 0.) | None -> false

let ranking_filled (rates : rates) counts =
  filled ?fill_model:rates.preset.fill ~tail:(launch_tail rates.preset) ~lane_width:rates.lane_width
    counts

let ranking_launch_fill (rates : rates) contexts =
  Option.value_map rates.preset.fill ~default:1. ~f:(fun fm ->
      launch_fill ~tail:(launch_tail rates.preset) ~lane_width:rates.lane_width fm contexts)

let no_rates =
  {
    preset =
      {
        capacity = None;
        cache_rate = None;
        scalar_rate = None;
        dram_rate = None;
        matrix_rate = None;
        gather_rate = None;
        fill = None;
        sector_rate = None;
        wg_capacity = Auto;
        copy_rate = None;
      };
    idle_rate = None;
    shared_rate = None;
    sync_rate = None;
    lane_width = 1;
  }

let priced_reuse ?max_resident_threads ~is_global (rates : rates) (code : Low_level.t) =
  match (rates.preset.capacity, rates.preset.cache_rate) with
  | None, None -> None
  | _ ->
      Some
        (reuse_traffic ?cache_capacity_bytes:rates.preset.capacity ?max_resident_threads ~is_global
           code)

type counts = {
  summary : summary;
  reuse : reuse option;
  contexts : launch_context list;
  mma_flops : int;
  device_gathers : int;
  transactions : transactions;
  staged_copies : context_count list;
  idle_copies : context_count list;
  direct_loads : context_count list;
  shared_loads : context_count list;
  barriers : context_count list;
  occupancy : float option;
}
[@@deriving sexp_of]

let counts_of (summary : summary) =
  {
    summary;
    reuse = None;
    contexts = [];
    mma_flops = 0;
    device_gathers = 0;
    transactions = no_transactions;
    staged_copies = [];
    idle_copies = [];
    direct_loads = [];
    shared_loads = [];
    barriers = [];
    occupancy = None;
  }

type legs = { compute : float option; memory : float option } [@@deriving sexp_of]

let ranking_mma_terms (rates : rates) (counts : counts) =
  let launch = Option.map rates.preset.fill ~f:(fun fm -> (fm, counts.contexts)) in
  filled_mma_terms ~tail:(launch_tail rates.preset) ~lane_width:rates.lane_width ?launch
    ~mma:(Float.of_int (min (max 0 counts.mma_flops) counts.summary.flops))
    ~gathers:(Float.of_int (max 0 counts.device_gathers))
    ()

let ranking_legs_of ?peak_flops ?peak_memory_bandwidth (rates : rates) (counts : counts) : legs =
  let {
    preset =
      {
        capacity = cache_capacity_bytes;
        cache_rate = cache_bandwidth;
        scalar_rate = issue_rate;
        dram_rate = dram_bandwidth;
        matrix_rate = mma_rate;
        gather_rate = device_gather_rate;
        fill;
        sector_rate = transaction_rate;
        wg_capacity = _;
        copy_rate = staged_copy_rate;
      };
    idle_rate = staged_idle_rate;
    shared_rate = shared_load_rate;
    sync_rate = barrier_rate;
    lane_width;
  } =
    rates
  in
  let tail = launch_tail rates.preset in
  let {
    summary = s;
    reuse = r;
    contexts;
    mma_flops;
    device_gathers;
    transactions;
    staged_copies;
    idle_copies;
    direct_loads;
    shared_loads;
    barriers;
    occupancy;
  } =
    counts
  in
  let launch = Option.map fill ~f:(fun fm -> (fm, contexts)) in
  let total = Float.of_int (total_bytes s) in
  let memory =
    Option.map peak_memory_bandwidth ~f:(fun ceiling ->
        let dram = ranking_rate ~ceiling dram_bandwidth in
        let priced =
          match r with
          | None -> total /. dram
          | Some r -> (
              (* Under the per-block model, the chip-resident nodes' bytes leave the DRAM leg. *)
              let global_distinct, global_requested = global_memory_bytes s r in
              let global = Float.of_int global_distinct in
              let requested = Float.of_int global_requested in
              if spills ?cache_capacity_bytes r then requested /. dram
              else
                match cache_bandwidth with
                | None -> global /. dram
                | Some cache ->
                    (* A cache slower than DRAM would make raising the capacity raise the score. *)
                    Float.max (global /. dram) (requested /. Float.max cache dram))
        in
        (* Never below the bound's memory leg: all the distinct bytes at the ceiling. *)
        Float.max priced (total /. ceiling))
  in
  let compute =
    Option.map peak_flops ~f:(fun ceiling ->
        let issue = ranking_rate ~ceiling issue_rate in
        (* gh-ocannl-1495: accepted tile-MMA work at the matrix units' own fitted rate, at most the
           ceiling; per-lane operand gathers from device memory at theirs, an addition that only
           raises the leg. *)
        let matrix = ranking_rate ~ceiling mma_rate in
        let gathers = priced_gathers ~device_gathers device_gather_rate in
        (* Only tile-MMA work the backend accepts runs on its matrix units; the caller's count, at
           most the summary's operations. *)
        let mma = Float.of_int (min (max 0 mma_flops) s.flops) in
        let mma_filled, gathers_filled =
          filled_mma_terms ~tail ~lane_width ?launch ~mma
            ~gathers:(Option.value_map gathers ~default:0. ~f:fst)
            ()
        in
        let with_gathers leg =
          match gathers with None -> leg | Some (_, g) -> leg +. (gathers_filled /. g)
        in
        let filled = ranking_filled rates in
        (* An addition that only raises the leg: [amount ()] at [rate], nothing without a positive
           rate or a positive amount. *)
        let add_term rate amount leg =
          match rate with
          | Some rate when Float.(rate > 0.) ->
              let amount = amount () in
              if Float.(amount > 0.) then leg +. (amount /. rate) else leg
          | _ -> leg
        in
        (* gh-ocannl-1600: the whole leg over the kernel's occupancy, where one is given below 1:
           its resident threads hide that much less latency. *)
        let with_occupancy leg =
          match occupancy with Some o when Float.(o > 0. && o < 1.) -> leg /. o | _ -> leg
        in
        let base =
          match launch with
          | Some (fm, contexts) ->
              (* gh-ocannl-1479: scalar work at the issue rate times its contexts' fill. Tile-MMA
                 work runs where the [Tile_mma] statements sit, on the multiprocessors their launch
                 covers: accepted work at the matrix units' rate (gh-ocannl-1495), declined work
                 (its scalar fallback) at the issue rate, each times the [Tile_mma] contexts' fill.
                 Unfilled, a plain tensorized leaf -- its batch loops serial in a few blocks -- tied
                 its [bgrid] twin on Metal and was the pick, measured 12x slower. The saturating
                 thread count is the scalar sweep's; for the matrix units it is uncalibrated, and
                 what orders plain against [bgrid] is the blocks-over-multiprocessors factor. *)
              let tile_ops =
                List.sum (module Int) contexts ~f:(fun c -> if c.lc_tile_mma then c.lc_ops else 0)
              in
              let declined = Float.max 0. (Float.of_int tile_ops -. mma) in
              let scalar = Float.max 0. (Float.of_int s.flops -. mma -. declined) in
              with_gathers
                ((filled_work ~tail ~lane_width fm contexts ~tile:false scalar
                 +. filled_work ~tail ~lane_width fm contexts ~tile:true declined)
                 /. issue
                +. (mma_filled /. matrix))
          | None ->
              (* At the ceilings, the bound's own quotient: exact ties between candidates stay
                 exact. *)
              if Float.(issue >= ceiling && matrix >= ceiling) then
                with_gathers (Float.of_int s.flops /. ceiling)
              else
                let scalar = Float.of_int s.flops -. mma in
                with_gathers ((scalar /. issue) +. (mma_filled /. matrix))
        in
        base
        (* gh-ocannl-1600: the excess memory transactions, each context's over its own fill, at the
           fitted transaction rate. *)
        |> add_term transaction_rate (fun () -> filled transactions.tx_excess)
        (* gh-ocannl-1821/2279: operand delivery, each context's bytes over its own fill. The auto
           gate compares both delivery paths at the same rate. *)
        |> add_term staged_copy_rate (fun () -> filled staged_copies +. filled direct_loads)
        (* gh-ocannl-2280: workgroup lanes left idle behind a partition guard on a staged copy, each
           context's refused bytes over its own fill. *)
        |> add_term staged_idle_rate (fun () -> filled idle_copies)
        (* gh-ocannl-2262: the shared loads beyond the calibration tile's reuse
           ({!excess_shared_loads}), each context's over its own fill. *)
        |> add_term shared_load_rate (fun () -> filled shared_loads)
        (* gh-ocannl-2516: explicit [Workgroup_barrier] thread-barriers, each context's over its own
           fill. *)
        |> add_term barrier_rate (fun () -> filled barriers)
        |> with_occupancy)
  in
  { compute; memory }

let ranking_seconds_of { compute; memory } : float option =
  match List.filter_opt [ compute; memory ] with
  | [] -> None
  | l -> Some (List.reduce_exn l ~f:Float.max)

(* {2 Tile-MMA operand loads — gh-ocannl-1254}

   Not a priced term: a count the untimed choosers break exact ranking ties with. Twins that differ
   only in a staged tile's physical layout touch the same cells with the same operations, so every
   score above ties them; what differs is how many instructions a lane issues to bring the operand
   tiles into registers, which the backend's own load rule decides. *)

type operand_load =
  | Ldmatrix of { lane_bytes : int }
  | Fragment_load
  | Gather of { elt_bytes : int }
[@@deriving sexp_of, equal]

(* A [Tile_mma] operand's space and layout as the renderer classifies them: its {!node_space};
   [`Swizzled_b128] for a [Swizzle_b128] entry of [optimized.swizzled]. *)
let operand_place (opt : Low_level.optimized) (tn : Tn.t) : Backend_intf.mma_operand_place =
  let space = node_space opt tn in
  let layout =
    match Map.find opt.Low_level.swizzled tn with
    | Some Low_level.Swizzle_b128 -> `Swizzled_b128
    | Some Low_level.Swizzle_elem | None -> `Plain
  in
  (space, layout)

let operand_load_instructions ~lanes ~elements ~elt_bytes = function
  (* One matrix load delivers [lane_bytes] to each lane; a partial one still costs an
     instruction. *)
  | Ldmatrix { lane_bytes } ->
      ((elements * elt_bytes) + (lane_bytes * lanes) - 1) / (lane_bytes * lanes)
  (* One cooperative load per fragment ([nvcuda::wmma::load_matrix_sync]). *)
  | Fragment_load -> 1
  (* One load per element a lane gathers, whatever its width. *)
  | Gather _ -> (elements + lanes - 1) / lanes

(* One execution of an accepted statement, per lane: per intrinsic tile [(tm, tn, tk)] of the arm's
   own description, the emission loads [a] fragments ([tm x tk]) and [b] fragments ([tk x tn]): once
   per reduction step each, reused across the other's free axis, or -- where the arm reloads -- for
   every tile of that axis too. [a]'s [ldmatrix] form is [.x4] (16 bytes per lane), [b]'s [.x2] (8
   bytes per lane), in every inline-PTX arm; an arm whose fragments load whole ([mf_fragment_loads]:
   wmma, [simdgroup_load], rocWMMA) issues one load per fragment. Extents the tile does not divide
   (the arm declines them) have no count. *)
let statement_operand_load_forms (fragments : Backend_intf.mma_fragments) ~ldmatrix:(a_ldm, b_ldm)
    ~a_prec ~b_prec ~lanes ~m ~n ~k =
  let { Backend_intf.mf_tile = tm, tn, tk; mf_reloads; mf_fragment_loads } = fragments in
  if tm > 0 && tn > 0 && tk > 0 && m % tm = 0 && n % tn = 0 && k % tk = 0 then
    let mt = m / tm and nt = n / tn and kt = k / tk in
    let a_frags, b_frags =
      if mf_reloads then (mt * nt * kt, mt * nt * kt) else (mt * kt, nt * kt)
    in
    let loads prec ldm ~lane_bytes ~elements ~frags =
      let elt_bytes = Ops.prec_in_bytes prec in
      let form =
        if ldm then Ldmatrix { lane_bytes }
        else if mf_fragment_loads then Fragment_load
        else Gather { elt_bytes }
      in
      (form, frags * operand_load_instructions ~lanes:(max 1 lanes) ~elements ~elt_bytes form)
    in
    Some
      ( loads a_prec a_ldm ~lane_bytes:16 ~elements:(tm * tk) ~frags:a_frags,
        loads b_prec b_ldm ~lane_bytes:8 ~elements:(tk * tn) ~frags:b_frags )
  else None

let statement_operand_loads fragments ~ldmatrix ~a_prec ~b_prec ~lanes ~m ~n ~k =
  Option.map (statement_operand_load_forms fragments ~ldmatrix ~a_prec ~b_prec ~lanes ~m ~n ~k)
    ~f:(fun ((_, a), (_, b)) -> (a, b))

(* Every [Tile_mma] statement the statement walk reaches, with its executions per lane group ([scale
   / lanes]), lanes and emission scope -- [None] where the renderer's layouts or the backend's hook
   decline it, so its scalar fallback renders. Shared by the operand-load count and the accepted
   tile-MMA work the ranking score prices at the matrix units' rate (gh-ocannl-1442). *)
type mma_site = {
  ms_stmt : Low_level.t;
  ms_scale : int;
  ms_lanes : int;
  ms_scope :
    (Backend_intf.mma_emission_scope
    * Backend_intf.mma_operand_place
    * Backend_intf.mma_operand_place)
    option;
}

let tile_mma_scopes ~(capabilities : Backend_intf.codegen_capabilities) (opt : Low_level.optimized)
    : mma_site list =
  let prec tn = Lazy.force tn.Tn.storage_prec in
  let layout tn ~ld ~idcs =
    Low_level.mma_operand_layout
      (Map.find opt.Low_level.swizzled tn)
      ~ld ~idcs ~dims:(Lazy.force tn.Tn.dims)
  in
  (* An operand as the hooks receive it: its leading dimension, space and layout — or nothing, where
     the renderer declines the layout before any hook (the scalar fallback renders). *)
  let operand tn ~ld ~idcs =
    match layout tn ~ld ~idcs with
    | `Decline _ -> None
    | (`Plain | `Swizzled_b128) as layout -> Some (ld, (fst (operand_place opt tn), layout))
  in
  (* The persistent-fragment regions the renderer recognizes ([Low_level.fragment_region], its own
     recognition), keyed by fragment: the backing target as the fragment scope addresses it, or
     [None] where the target's layout declines the scope (the ordinary rendering follows). *)
  let regions = Hashtbl.create (module Tn) in
  let rec find_regions () (c : Low_level.t) =
    match c with
    (* A fragment region encloses a [Tile_mma]; its scalar fallback holds none. *)
    | Low_level.Tile_mma _ -> ()
    | other ->
        (match Low_level.fragment_region other with
        | Some r when Set.mem opt.Low_level.simdgroup_fragments r.Low_level.fr_fragment ->
            Hashtbl.set regions ~key:r.fr_fragment
              ~data:(operand r.fr_target ~ld:r.fr_target_ld ~idcs:r.fr_target_base)
        | Some _ | None -> ());
        Low_level.fold_stmt_children ~stmt:find_regions ~scalar:(fun () _ -> ()) ~init:() other
  in
  find_regions () opt.Low_level.llc;
  let sites = ref [] in
  let rec go ~scale ~env () (c : Low_level.t) =
    match c with
    | Low_level.For_loop { index; from_; to_; body; _ } | Scan_loop { index; from_; to_; body; _ }
      ->
        let extent = max 0 (to_ - from_ + 1) in
        go ~scale:(scale * extent) ~env:((index, extent) :: env) () body
    | Tile_mma
        {
          d = d_tn, d_idcs;
          a = a_tn, a_idcs;
          b = b_tn, b_idcs;
          ta;
          tb;
          m;
          n;
          k;
          ldd;
          lda;
          ldb;
          lane;
          _;
        } ->
        let lanes =
          max 1 (List.Assoc.find env lane ~equal:Idx.equal_symbol |> Option.value ~default:1)
        in
        let a_prec = prec a_tn and b_prec = prec b_tn and d_prec = prec d_tn in
        (* The emission scope and acceptance, both the renderer's and the backend hook's own
           decisions, asked in the renderer's order. A recognized region of a marked fragment
           renders in the fragment scope over its backing target when the hook accepts it there,
           else as statements against the target; any other statement on its own, with its own
           destination. A statement whose layouts or hooks decline renders scalar or register-tiled
           code: nothing the arm description says applies to it. *)
        let scope =
          match
            ( operand a_tn ~ld:lda ~idcs:a_idcs,
              operand b_tn ~ld:ldb ~idcs:b_idcs,
              operand d_tn ~ld:ldd ~idcs:d_idcs )
          with
          | Some a, Some b, own -> (
              let accepts ~fragment_target ~d =
                capabilities.mma_accepts ~d_prec ~a_prec ~b_prec ~ta ~tb ~m ~n ~k ~fragment_target
                  ~d ~a ~b
              in
              let on_its_own =
                Option.bind own ~f:(fun own ->
                    Option.some_if
                      (accepts ~fragment_target:None ~d:own)
                      (Backend_intf.Mma_per_statement, snd a, snd b))
              in
              match Hashtbl.find regions d_tn with
              | Some (Some target) ->
                  let fragment_update =
                    match own with
                    | Some own -> accepts ~fragment_target:(Some target) ~d:own
                    | None -> false
                  in
                  if fragment_update then Some (Backend_intf.Mma_fragment_scope, snd a, snd b)
                  else
                    Option.some_if
                      (accepts ~fragment_target:None ~d:target)
                      (Backend_intf.Mma_per_statement, snd a, snd b)
              | Some None | None -> on_its_own)
          | _ -> None
        in
        sites := { ms_stmt = c; ms_scale = scale; ms_lanes = lanes; ms_scope = scope } :: !sites
    | other ->
        Low_level.fold_stmt_children ~stmt:(go ~scale ~env) ~scalar:(fun () _ -> ()) ~init:() other
  in
  go ~scale:1 ~env:[] () opt.Low_level.llc;
  List.rev !sites

(* Per [Tile_mma] statement the walk reaches: its executions per lane group and, per operand, its
   place, load form and per-lane instructions per execution -- [None] where the statement is
   declined or its arm undescribed. The one description both the operand-load count and the
   device-gather count (gh-ocannl-1495) read. *)
let tile_mma_operand_forms ~(capabilities : Backend_intf.codegen_capabilities)
    (opt : Low_level.optimized) =
  let prec tn = Lazy.force tn.Tn.storage_prec in
  List.map (tile_mma_scopes ~capabilities opt)
    ~f:(fun { ms_stmt; ms_scale = scale; ms_lanes = lanes; ms_scope = scope } ->
      match ms_stmt with
      | Low_level.Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; ta; tb; m; n; k; _ } -> (
          let a_prec = prec a_tn and b_prec = prec b_tn and d_prec = prec d_tn in
          let description =
            Option.map scope ~f:(fun (scope, a_place, b_place) ->
                ( (a_place, b_place),
                  capabilities.mma_operand_loads ~a_prec ~b_prec ~d_prec ~scope ~ta ~tb ~a:a_place
                    ~b:b_place,
                  capabilities.mma_operand_fragments ~a_prec ~b_prec ~d_prec ~scope ))
          in
          match description with
          | Some ((a_place, b_place), ldmatrix, Some fragments) ->
              Option.map
                (statement_operand_load_forms fragments ~ldmatrix ~a_prec ~b_prec ~lanes ~m ~n ~k)
                ~f:(fun ((a_form, a_loads), (b_form, b_loads)) ->
                  (scale / lanes, [ (a_place, a_form, a_loads); (b_place, b_form, b_loads) ]))
          | Some (_, _, None) | None -> None)
      | _ -> None)

let tile_mma_operand_loads ~capabilities opt =
  List.map
    (tile_mma_operand_forms ~capabilities opt)
    ~f:
      (Option.map ~f:(fun (executions, operands) ->
           (executions, List.sum (module Int) operands ~f:(fun (_, _, loads) -> loads))))

(* gh-ocannl-1495: the per-lane gathers a kernel's accepted [Tile_mma] statements issue straight
   from device memory -- operands the arm gathers element by element ([Gather]) from a [`Device]
   place -- in the operand-load count's unit. A declined or undescribed statement adds nothing: its
   pricing is the score's as before. *)
let device_operand_gathers ~capabilities opt =
  List.sum
    (module Int)
    (tile_mma_operand_forms ~capabilities opt)
    ~f:(function
      | None -> 0
      | Some (executions, operands) ->
          executions
          * List.sum
              (module Int)
              operands
              ~f:(fun (((space, _) : Backend_intf.mma_operand_place), form, loads) ->
                match (space, form) with `Device, Gather _ -> loads | _ -> 0))

let accepted_tile_mma_flops ~capabilities (opt : Low_level.optimized) =
  List.sum
    (module Int)
    (tile_mma_scopes ~capabilities opt)
    ~f:(fun { ms_stmt; ms_scale; ms_lanes; ms_scope } ->
      match (ms_stmt, ms_scope) with
      | Low_level.Tile_mma { m; n; k; _ }, Some _ -> ms_scale / ms_lanes * tile_mma_ops ~m ~n ~k
      | _ -> 0)

type load_count = No_tile_mma | Undescribed | Loads of int [@@deriving sexp_of, equal]

let combine_load_counts counts =
  if List.exists counts ~f:(equal_load_count Undescribed) then Undescribed
  else
    match
      List.filter_map counts ~f:(function Loads n -> Some n | No_tile_mma | Undescribed -> None)
    with
    | [] -> No_tile_mma
    | ns -> Loads (List.sum (module Int) ns ~f:Fn.id)

let operand_load_count ~capabilities opt =
  match tile_mma_operand_loads ~capabilities opt with
  | [] -> No_tile_mma
  | sites when List.exists sites ~f:Option.is_none -> Undescribed
  | sites ->
      Loads
        (List.sum
           (module Int)
           (List.filter_opt sites)
           ~f:(fun (executions, loads) -> executions * loads))

(* {2 The cost of one inlined computation — gh-ocannl-637 Part 2, gh-ocannl-1011}

   What a node costs to recompute at one read site, priced by the extraction above rather than by
   the virtualizer's traced proxy (reduction extent × fan-in). The code priced is the code a read
   executes: the inliner's own instantiation at a synthetic read site, after the pipeline the
   emitted code receives ({!Low_level.instantiate_at_synthetic_read}) — so the guards the inliner
   emits, its binding choices, the lane-extract form of a packed-uniform producer and every rewrite
   of the pipeline are in the code, and this section walks no IR of its own and restates no rule of
   the inliner's. *)

type recompute = {
  rc_flops : int;
  rc_bytes : int;
  rc_flops_approx : bool;
  rc_bytes_approx : bool;
  rc_opaque : bool;
}
[@@deriving sexp_of]

(* [analyze] over one read's code: [self]'s own traffic is not traffic (inlined, the node is a scope
   local), so only the other nodes' reads count as bytes; the counts and their per-leg exactness are
   the extraction's own. *)
let cost_of_self ~(self : Tn.t) (s : summary) : recompute =
  let others = List.filter s.per_node ~f:(fun (tn, _) -> not (Tn.equal tn self)) in
  let rc_bytes, bytes_saturated =
    List.fold others ~init:(0, false) ~f:(fun (acc, sat) (_, fp) ->
        if sat then (Int.max_value, true)
        else
          match Idx.Checked.Int.add ~lo:0 acc fp.fp_read_bytes with
          | Some total -> (total, false)
          | None -> (Int.max_value, true))
  in
  {
    rc_flops = s.flops;
    rc_bytes;
    rc_flops_approx = s.flops_approx;
    rc_bytes_approx = bytes_saturated || List.exists others ~f:(fun (_, fp) -> fp.fp_approx);
    rc_opaque = s.opaque;
  }

let instantiation_cost ?(static_indices = []) ?(placements = Tn.Placements.create ()) ~(self : Tn.t)
    (computations : (Idx.Index_vec.t option * Low_level.t) list) : recompute option =
  match Low_level.instantiate_at_synthetic_read ~placements ~static_indices self computations with
  | Error _ -> None
  | Ok code -> Some (cost_of_self ~self (analyze code))

let modeled_recompute_flops ~static_indices
    (world :
      Tn.t -> (Tn.Placements.t * (Idx.Index_vec.t option * Low_level.t) list, string) Result.t) :
    Tn.t -> int option =
 fun tn ->
  match world tn with
  | Error _ -> None
  | Ok (placements, computations) -> (
      (* The seam prices operations, so only the op count's exactness gates it: a guarded read's
         bytes are a bound (at most one arm's reads execute) while its op count can be exact. *)
      match instantiation_cost ~static_indices ~placements ~self:tn computations with
      | Some r when (not r.rc_flops_approx) && not r.rc_opaque -> Some r.rc_flops
      | _ -> None)

let () = Low_level.recompute_pricer := modeled_recompute_flops

(* How many multiply-accumulates of a [Tile_mma] statement {!fork_join_updates} charges as one
   scalar update. On cc a [Tile_mma] renders as a register-tiled vector micro-kernel, which retires
   on the order of vector lanes x FMA ports MACs per cycle (8 x 2 on AVX2, 4 x 4 on NEON) where a
   scalar update costs about a cycle. Charging MACs at par let a 2 x (16 x 32 x 32) launch pass the
   floor and lose 10x (gh-ocannl-1564). A fixed constant, like the floors, so eligibility is
   machine-independent; a [Tile_mma] that falls back to its scalar micro-kernel is undercharged by
   this factor. *)
let tile_mma_macs_per_update = 16

(* Scalar updates per invocation, capped at [cap] before arithmetic can overflow. Conditional bodies
   are charged in full: decline only when even that upper estimate is small. Scalar Local_scope
   bodies matter because an apparently single store may contain an entire reduction. A [Tile_mma] is
   charged its covered MACs over [tile_mma_macs_per_update]. Moved here from [C_syntax]
   (gh-ocannl-1458) so the CPU default annotator and the renderer's launch floor count one thing. *)
let fork_join_updates ~cap (llc : Low_level.t) =
  let cap = Int.max 1 cap in
  let add a b = min cap (a + b) in
  let mul_capped ~cap a b = if a = 0 || b = 0 then 0 else if a > cap / b then cap else a * b in
  let mul a b = mul_capped ~cap a b in
  let extent from_ to_ =
    if to_ < from_ then 0
    else
      let diff = Int64.(of_int to_ - of_int from_) in
      if Int64.compare diff (Int64.of_int (cap - 1)) >= 0 then cap else Int64.to_int_exn diff + 1
  in
  let rec scalar (s : Low_level.scalar_t) =
    match s with
    | Local_scope { body; _ } -> stmt body
    | Get_dynamic { dyn_value = v, _; _ } | Unop (_, (v, _)) -> scalar v
    | Round_read (r, _) -> scalar (Low_level.scalar_of_read r)
    | Binop (_, (a, _), (b, _)) -> add (scalar a) (scalar b)
    | Ternop (_, (a, _), (b, _), (c, _)) -> add (scalar a) (add (scalar b) (scalar c))
    | Get_local _ | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ -> 0
  and stmt (s : Low_level.t) =
    match s with
    | Noop | Comment _ | Declare_local _ -> 0
    | Seq (a, b) -> add (stmt a) (stmt b)
    | For_loop { from_; to_; body; _ } -> mul (extent from_ to_) (stmt body)
    | If { cond = c, _; body } -> add (scalar c) (stmt body)
    | Set { llsc; _ } | Set_local (_, llsc) -> add 1 (scalar llsc)
    | Set_dynamic { dyn_value = v, _; llsc; _ } -> add 1 (add (scalar v) (scalar llsc))
    | Set_from_vec { length; arg = v, _; _ } -> add (min cap length) (scalar v)
    | Zero_out tn -> min cap (Tn.num_elems tn)
    | Tile_mma { m; n; k; _ } ->
        (* Saturate the MAC product at [cap] updates' worth before dividing, so a large tile still
           reads as [cap] rather than wrapping. *)
        let macs_cap =
          if cap > Int.max_value / tile_mma_macs_per_update then Int.max_value
          else cap * tile_mma_macs_per_update
        in
        let macs = mul_capped ~cap:macs_cap m (mul_capped ~cap:macs_cap n k) in
        min cap (macs / tile_mma_macs_per_update)
    (* These renderings have their own safety/opacity rules. Do not guess their cost here. *)
    | Staged_compilation _ | Workgroup_barrier | Scan_loop _ -> cap
  in
  stmt llc

module Calibration = struct
  (* The calibration TSV schema and the envelope fitter over it (gh-ocannl-514 phase 0). This module
     is the schema's single owner: rows are emitted through [to_line] (Autotune) and read back
     through [of_line] (tools/fit_envelope.exe), so writer and reader cannot drift apart. *)

  type admission = Admitted | Refused_unbatched | Refused_contended | Refused_unreadable
  [@@deriving equal, enumerate]

  let admission_name = function
    | Admitted -> "admitted"
    | Refused_unbatched -> "refused_unbatched"
    | Refused_contended -> "refused_contended"
    | Refused_unreadable -> "refused_unreadable"

  (* A row's diagnostic sexp shows the admission as the TSV spells it. *)
  let sexp_of_admission a = Sexp.Atom (admission_name a)

  let admission_of_name s =
    List.find all_of_admission ~f:(fun a -> String.equal (admission_name a) s)

  type settle =
    | Isolated_objective
    | Single_estimate
    | Singles_reach_target
    | Singles_far_over_target
    | Prior_depth
    | Measured_batch
    | Affine_projection
    | Wall_scaled
    | Cap_measured
    | Cap_unresolved
    | Budget_exhausted
  [@@deriving equal, enumerate]

  let settle_name = function
    | Isolated_objective -> "isolated"
    | Single_estimate -> "single_estimate"
    | Singles_reach_target -> "singles_reach_target"
    | Singles_far_over_target -> "singles_far_over_target"
    | Prior_depth -> "prior_depth"
    | Measured_batch -> "measured_batch"
    | Affine_projection -> "affine_projection"
    | Wall_scaled -> "wall_scaled"
    | Cap_measured -> "cap_measured"
    | Cap_unresolved -> "cap_unresolved"
    | Budget_exhausted -> "budget_exhausted"

  (* Like the admission, a row's diagnostic sexp shows the settle as the TSV spells it. *)
  let sexp_of_settle s = Sexp.Atom (settle_name s)
  let settle_of_name s = List.find all_of_settle ~f:(fun e -> String.equal (settle_name e) s)

  type row = {
    backend : string;
    digest : string;
    routine : string;
        (** The tuned computation's name (gh-ocannl-635): the routine name the candidate compiles
            derive from the comp's block comment, the same name its generated sources carry. It is
            what makes a row — and every fit witness quoting one — say WHICH kernel demonstrated a
            rate, rather than only which candidate of an unnamed computation. Empty for rows
            recorded before the column existed (the 11-column schema), which stay fittable. *)
    label : string;
    measured_ms : float option;
    model_ms : float option;
    kernels : int;
    flops : int;
    bytes : int;
    flops_approx : bool;
    bytes_approx : bool;
    opaque : bool;
    admission : admission;
    settle : settle option;
  }
  [@@deriving sexp_of]

  let is_admitted r = equal_admission r.admission Admitted && Option.is_some r.measured_ms

  (* Milliseconds are serialized FLOORED at the 6th decimal (not rounded to nearest): a stored time
     never exceeds the true measurement, so constants fit from the file remain conservative with
     respect to the original in-process measurement — round-to-nearest could round a short kernel's
     time up by 0.5 ns, a 1e-4 relative error at 5 us, far above [report]'s 2e-6 bump. The floored
     decimal survives the round-trip: [d /. 1e6] for integral [d] is within ~1e-11 of the decimal,
     so ["%.6f"] prints [d] back exactly. *)
  let floor6 v = Float.round_down (v *. 1e6) /. 1e6

  (* The routine and label columns are the only free text in a row, hence the only place a stray tab
     or newline could split one line into fragments no reader can parse. A name carrying one loses
     the character, not the row. *)
  let cell = String.map ~f:(function '\t' | '\n' | '\r' -> ' ' | c -> c)

  let to_line r =
    Printf.sprintf "%s\t%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%b\t%b\t%b\t%s\t%s" r.backend r.digest
      (cell r.routine) (cell r.label)
      (match r.measured_ms with Some ms -> Printf.sprintf "%.6f" (floor6 ms) | None -> "")
      (match r.model_ms with Some m -> Printf.sprintf "%.6f" (floor6 m) | None -> "")
      r.kernels r.flops r.bytes r.flops_approx r.bytes_approx r.opaque (admission_name r.admission)
      (Option.value_map r.settle ~default:"" ~f:settle_name)

  (* The Stdlib parsers accept what Base's do and raise only [Failure]: Base's wrappers re-raise
     every exception, [Out_of_memory] and [Sys.Break] included, as a parse failure, which [of_line]
     would read as a malformed row. *)
  let parse_float = Stdlib.float_of_string
  let parse_int = Stdlib.int_of_string

  let parse_finite_float s =
    let f = parse_float s in
    if Float.is_finite f then f else invalid_arg "non-finite float"

  let of_line line =
    let build backend digest routine label measured model kernels flops bytes flops_approx
        bytes_approx opaque admission settle =
      try
        let admission =
          match admission with
          | Some admission -> admission
          | None -> invalid_arg "unrecognized admission"
        in
        let settle =
          if String.is_empty settle then None
          else
            match settle_of_name settle with
            | Some settle -> Some settle
            | None -> invalid_arg "unrecognized settle"
        in
        let measured_ms =
          match admission with
          | Admitted ->
              if String.is_empty measured then invalid_arg "missing measured_ms"
              else Some (parse_finite_float measured)
          | Refused_unbatched | Refused_contended | Refused_unreadable ->
              if (not (String.is_empty measured)) || Option.is_none settle then
                invalid_arg "invalid refused calibration row"
              else None
        in
        let model_ms = if String.is_empty model then None else Some (parse_float model) in
        Some
          {
            backend;
            digest;
            routine;
            label;
            measured_ms;
            model_ms;
            kernels = parse_int kernels;
            flops = parse_int flops;
            bytes = parse_int bytes;
            flops_approx = Bool.of_string flops_approx;
            bytes_approx = Bool.of_string bytes_approx;
            opaque = Bool.of_string opaque;
            admission;
            settle;
          }
      with Invalid_argument _ | Failure _ -> None
    in
    match String.split line ~on:'\t' with
    | [
     backend;
     digest;
     routine;
     label;
     measured;
     model;
     kernels;
     flops;
     bytes;
     flops_approx;
     bytes_approx;
     opaque;
     admission;
     settle;
    ] ->
        build backend digest routine label measured model kernels flops bytes flops_approx
          bytes_approx opaque (admission_of_name admission) settle
    (* Rows recorded before the admission and settle columns (gh-ocannl-2523): all were admitted. *)
    | [
     backend;
     digest;
     routine;
     label;
     measured;
     model;
     kernels;
     flops;
     bytes;
     flops_approx;
     bytes_approx;
     opaque;
    ] ->
        build backend digest routine label measured model kernels flops bytes flops_approx
          bytes_approx opaque (Some Admitted) ""
    (* Rows recorded before the routine column (gh-ocannl-635). Unlike the 9-column rows that
       predate the approx flags, these carry everything a leg needs to prove its counts exact, so
       they still fit — they just cannot name the computation they measured. *)
    | [
     backend;
     digest;
     label;
     measured;
     model;
     kernels;
     flops;
     bytes;
     flops_approx;
     bytes_approx;
     opaque;
    ] ->
        build backend digest "" label measured model kernels flops bytes flops_approx bytes_approx
          opaque (Some Admitted) ""
    | _ -> None

  (* How a row names itself in a report: the tuned computation, then the candidate within it. *)
  let qualified ~routine ~label = if String.is_empty routine then label else routine ^ "/" ^ label
  let row_name r = qualified ~routine:r.routine ~label:r.label

  type fit = {
    fit_backend : string;
    fit_rows : int;
    fit_opaque : int;
    fit_flops_approx : int;
    fit_bytes_approx : int;
    fit_multi_kernel : int;
    fit_violations : int;
    fit_fission_slack : (float * string) option;
    fit_peak_flops : (float * string) option;
    fit_peak_memory_bandwidth : (float * string) option;
  }
  [@@deriving sexp_of]

  let fit rows =
    (* Refused rows carry per-candidate attribution in the TSV and have no admitted measurement. *)
    let rows = List.filter rows ~f:is_admitted in
    let add, by_backend = ordered_groups (Hashtbl.create (module String)) in
    List.iter rows ~f:(fun r -> add r.backend r);
    by_backend ~f:(fun backend rows ->
        (* Each leg fits from the rows where THAT leg's counts are exact (and non-opaque, positively
           timed): guards-taken / union over-counting can "achieve" a counts/time ratio far above
           any hardware peak, and letting it drive a maximum would inflate the envelope machine-wide
           — but exactness is per leg (a multi-read footprint makes bytes approximate without
           touching an exact op count), so a row feeds whichever legs it can prove. The fitted
           constant per leg is the tightest sound one for those rows — [bound <= measured] needs
           [peak >= counts/measured] on every row — so it is the maximum achieved [counts/time]. *)
        let timed =
          List.filter_map rows ~f:(fun r ->
              match r.measured_ms with
              | Some ms when (not r.opaque) && Float.(ms > 0.) -> Some (r, ms)
              | _ -> None)
        in
        let leg ~exact count =
          List.fold timed ~init:None ~f:(fun acc (r, ms) ->
              let c = count r in
              if (not (exact r)) || c <= 0 then acc
              else
                let rate = Float.of_int c /. (ms *. 1e-3) in
                match acc with
                | Some (best, _) when Float.(best >= rate) -> acc
                | _ -> Some (rate, Printf.sprintf "%s (%s)" (row_name r) r.digest))
        in
        let peak_flops = leg ~exact:(fun r -> not r.flops_approx) (fun r -> r.flops) in
        let peak_bandwidth = leg ~exact:(fun r -> not r.bytes_approx) (fun r -> r.bytes) in
        (* Multi-kernel rows aggregate per-kernel counts, so the per-leg maxima above are necessary
           for them but not sufficient: [summaries_roofline] sums per-kernel max-of-legs, which can
           exceed the aggregate legs (a compute-bound + bandwidth-bound kernel mix approaches twice
           either). The aggregate SUFFICIENT condition is [flops/peak_flops + bytes/peak_bandwidth
           <= time] (max <= sum per kernel), so both legs are raised uniformly — preserving their
           ratio — by the smallest slack that enforces it on every multi-kernel row. Raising peaks
           is the safe direction: the bound stays a lower bound, only pruning weakens. With one leg
           absent the bound degenerates to the other leg's aggregate, which the necessary maximum
           already covers. *)
        let fission_slack =
          match (peak_flops, peak_bandwidth) with
          | Some (pf, _), Some (pb, _) ->
              List.fold timed ~init:None ~f:(fun acc (r, ms) ->
                  (* Only fully-exact rows can force slack: an over-counted leg would inflate the
                     aggregate sum, and with it both fitted constants. *)
                  if r.kernels <= 1 || r.flops_approx || r.bytes_approx then acc
                  else
                    let t = ms *. 1e-3 in
                    let sum = (Float.of_int r.flops /. pf) +. (Float.of_int r.bytes /. pb) in
                    let s = sum /. t in
                    match acc with
                    | Some (best, _) when Float.(best >= s) -> acc
                    | _ when Float.(s <= 1.) -> acc
                    | _ -> Some (s, Printf.sprintf "%s (%s)" (row_name r) r.digest))
          | _ -> None
        in
        let apply_slack =
          match fission_slack with
          | None -> fun p -> p
          | Some (s, _) -> Option.map ~f:(fun (v, w) -> (v *. s, w))
        in
        {
          fit_backend = backend;
          fit_rows = List.length timed;
          fit_opaque = List.count rows ~f:(fun r -> r.opaque);
          fit_flops_approx = List.count timed ~f:(fun (r, _) -> r.flops_approx);
          fit_bytes_approx = List.count timed ~f:(fun (r, _) -> r.bytes_approx);
          fit_multi_kernel = List.count timed ~f:(fun (r, _) -> r.kernels > 1);
          fit_violations =
            (* Fully-exact rows only, matching the runtime warning: on a row with an approx leg the
               exceedance may reflect over-counting, not an understated envelope, and this counter
               prompts a refit. *)
            List.count rows ~f:(fun r ->
                match (r.model_ms, r.measured_ms) with
                | Some m, Some ms ->
                    Float.(m > ms) && (not r.flops_approx) && (not r.bytes_approx) && not r.opaque
                | _ -> false);
          fit_fission_slack = fission_slack;
          fit_peak_flops = apply_slack peak_flops;
          fit_peak_memory_bandwidth = apply_slack peak_bandwidth;
        })

  let report f =
    let buf = Buffer.create 256 in
    let addf fmt = Printf.ksprintf (Buffer.add_string buf) fmt in
    addf
      "# backend %s: %d timed row%s (%d opaque excluded, %d approx-flops / %d approx-bytes \
       excluded per leg, %d multi-kernel), %d recorded bound violation%s\n"
      f.fit_backend f.fit_rows
      (if f.fit_rows = 1 then "" else "s")
      f.fit_opaque f.fit_flops_approx f.fit_bytes_approx f.fit_multi_kernel f.fit_violations
      (if f.fit_violations = 1 then "" else "s");
    Option.iter f.fit_fission_slack ~f:(fun (s, witness) ->
        addf "# fission slack %s applied to both legs, forced by multi-kernel row: %s\n"
          (Ndarray.concise_float ~prec:6 s) witness);
    let constant ~key ~leg = function
      | None -> addf "# no scoreable row constrains %s\n" key
      | Some (implied, witness) ->
          addf "# %s-leg binding row: %s\n" leg witness;
          (* [concise_float] truncates to [prec + 1] significant digits (relative error below
             [10^-prec] toward zero); the bump keeps the printed constant at or above the implied
             minimum, so the recorded rows satisfy the bound under the printed value too. *)
          addf "%s=%s\n" key (Ndarray.concise_float ~prec:6 (implied *. (1. +. 2e-6)))
    in
    constant ~key:"model_peak_flops" ~leg:"compute" f.fit_peak_flops;
    constant ~key:"model_peak_memory_bandwidth" ~leg:"memory" f.fit_peak_memory_bandwidth;
    Buffer.contents buf
end
