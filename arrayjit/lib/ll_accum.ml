open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision
open Ll_interval
open Ll_interval.For_low_level
open Ll_queries

type launch_dims = { grid : int array; block : int array } [@@deriving sexp_of, equal]

let hardware_kind_of_axis = function
  | Grid -> Some `Grid
  | Workgroup | Workgroup_reduce -> Some `Workgroup
  | Serial | Unrolled | Vectorized -> None

let hardware_kind_label = function `Grid -> "Grid" | `Workgroup -> "Workgroup"

(* Max nesting depth of [kind]-annotated loops within [llc]. Statement tree only: annotated loops
   inside [Local_scope] bodies are rejected by [validate_parallel]. *)
let rec hardware_depth kind (llc : t) : int =
  match llc with
  | For_loop { axis; body; _ } ->
      let d = hardware_depth kind body in
      if Option.value_map (hardware_kind_of_axis axis) ~default:false ~f:(Poly.equal kind) then
        d + 1
      else d
  | Tile_mma _ -> 0
  | _ ->
      fold_stmt_children
        ~stmt:(fun acc s -> max acc (hardware_depth kind s))
        ~scalar:(fun acc _ -> acc)
        ~init:0 llc

type hardware_axis_info = {
  ha_index : Indexing.symbol;
  ha_kind : [ `Grid | `Workgroup ];
  ha_axis : axis_type;
  ha_slot : int;
  ha_from_ : int;
  ha_extent : int;
}

(* Debugging and structural queries retain the saturating view. Admission uses the same traversal,
   with a size reader that stops on the first overflow. *)
let saturate size = Option.value size ~default:Int.max_value
let launch_size_product ~size a b = size (Indexing.Checked.Int.mul a b)

let hardware_axes_with ~size (llc : t) : hardware_axis_info list =
  List.rev
    (fold_statement_positions ~init:[] llc ~statement:(fun _ acc stmt ->
         let acc =
           match stmt with
           | For_loop { axis; body; index; from_; to_; _ } -> (
               match hardware_kind_of_axis axis with
               | None -> acc
               | Some kind ->
                   {
                     ha_index = index;
                     ha_kind = kind;
                     ha_axis = axis;
                     ha_slot = hardware_depth kind body;
                     ha_from_ = from_;
                     ha_extent = size (loop_trip_count from_ to_);
                   }
                   :: acc)
           | _ -> acc
         in
         Access_fold.Continue acc))

let hardware_axes llc = hardware_axes_with ~size:saturate llc

let slot_max_extent axes kind slot =
  List.fold axes ~init:1 ~f:(fun m a ->
      if Poly.equal a.ha_kind kind && a.ha_slot = slot then max m a.ha_extent else m)

let launch_dims_with ~size (llc : t) : launch_dims =
  let axes = hardware_axes_with ~size llc in
  let grid = [| 1; 1; 1 |] and block = [| 1; 1; 1 |] in
  let max_grid_slot =
    List.fold axes ~init:(-1) ~f:(fun m a ->
        match a.ha_kind with `Grid -> max m a.ha_slot | `Workgroup -> m)
  in
  List.iter axes ~f:(fun a ->
      match a.ha_kind with
      | `Grid -> if a.ha_slot < 2 then grid.(a.ha_slot) <- max grid.(a.ha_slot) a.ha_extent
      | `Workgroup -> if a.ha_slot < 3 then block.(a.ha_slot) <- max block.(a.ha_slot) a.ha_extent);
  for s = 2 to max_grid_slot do
    grid.(2) <- launch_size_product ~size grid.(2) (slot_max_extent axes `Grid s)
  done;
  { grid; block }

let launch_dims llc = launch_dims_with ~size:saturate llc
let block_threads ~size launch = Array.fold launch.block ~init:1 ~f:(launch_size_product ~size)
let launch_block_threads launch = block_threads ~size:saturate launch

let checked_launch_dims llc =
  let exception Overflow in
  let size = function Some n -> n | None -> Stdlib.raise_notrace Overflow in
  try
    let dims = launch_dims_with ~size llc in
    let threads = block_threads ~size dims in
    Some (dims, threads)
  with Overflow -> None

let grid_fold (axes : hardware_axis_info list) ~(slot : int) : int * int option =
  assert (slot >= 2);
  let stride = ref 1 in
  for s = 2 to slot - 1 do
    stride := launch_size_product ~size:saturate !stride (slot_max_extent axes `Grid s)
  done;
  let has_higher =
    List.exists axes ~f:(fun a ->
        match a.ha_kind with `Grid -> a.ha_slot > slot | `Workgroup -> false)
  in
  (!stride, if has_higher then Some (slot_max_extent axes `Grid slot) else None)

(* The first hardware-annotated loop inside a [Local_scope] body within [llc]'s scalars (at any
   nesting depth), with the scope whose body holds it. One predicate for the compile gate
   ([validate_parallel] below) and the schedule-op check that refuses the op putting it there
   (gh-ocannl-1467). *)
let scope_hardware_loop (llc : t) : (Indexing.symbol * axis_type * scope_id) option =
  let rec go_stmt acc (c : t) =
    if Option.is_some acc then acc
    else fold_stmt_children ~stmt:go_stmt ~scalar:go_scalar ~init:None c
  and go_scalar acc (s : scalar_t) =
    if Option.is_some acc then acc
    else
      match s with
      | Local_scope { id; body; _ } -> (
          match hardware_axes body with
          | a :: _ -> Some (a.ha_index, a.ha_axis, id)
          | [] -> go_stmt None body)
      | _ -> fold_scalar_children ~stmt:go_stmt ~scalar:go_scalar ~init:None s
  in
  go_stmt None llc

let scalar_scopes_have_annotated (llc : t) : bool = Option.is_some (scope_hardware_loop llc)

(* Construct-then-fold: extents are non-negative ints at the signed index width, so every emitted
   conjunct is exact without folding. *)
let guard_annotated_extents ~(should_guard : [ `Grid | `Workgroup ] -> bool) (llc : t) : t =
  let axes = hardware_axes llc in
  let iprec = Ops.index_prec () in
  let rec walk llc =
    match llc with
    | For_loop ({ axis; index; to_; body; _ } as fc) -> (
        let body = walk body in
        match hardware_kind_of_axis axis with
        | Some kind when should_guard kind -> (
            let slot = hardware_depth kind body in
            let m = slot_max_extent axes kind slot in
            match Indexing.Checked.Int.add to_ 1 with
            | Some end_ when end_ < m ->
                let cond =
                  Binop
                    ( Ops.Cmplt,
                      (Embed_index (Indexing.Iterator index), iprec),
                      (Constant (Float.of_int end_), iprec) )
                in
                For_loop { fc with body = If { cond = (cond, iprec); body } }
            | _ -> For_loop { fc with body })
        | _ -> For_loop { fc with body })
    (* A tile's fallback loops are fresh serial symbols, never annotated. *)
    | Tile_mma _ -> llc
    | _ -> map_stmt_bodies ~stmt:walk llc
  in
  walk llc

(* Peel any leading vacuous launch guard(s) [If (index < extent)] so recognition stays consistent
   before and after {!guard_annotated_extents}, including when an as-written loop already carries
   the guard and {!guard_annotated_extents} wraps another (gh-ocannl-1463). *)
let strip_launch_guard ~index ~extent (body : t) : t list =
  let rec peel stmts =
    match stmts with
    | [
     If
       {
         cond = Binop (Ops.Cmplt, (Embed_index (Indexing.Iterator s), _), (Constant c, _)), _;
         body = guarded;
       };
    ]
      when Indexing.equal_symbol s index && Float.equal c (Float.of_int extent) ->
        peel (nonempty_stmts guarded)
    | _ -> stmts
  in
  peel (nonempty_stmts body)

(* gh-ocannl-639: the accumulation-update statement shape [tn[idcs] = op(tn[idcs], contrib)] (or its
   FMA form) over an associative-commutative [op], with [contrib] free of [tn]. The single source of
   truth for [C_syntax]'s widened renderings (the serial-fallback nest rewrite and its siblings) and
   for [Schedule.Unroll ~materialize:true]'s scope-form unrolling — sharing it is what keeps "what
   counts as an accumulation" from drifting between the schedule transform and the emission that
   must honor it. *)
let is_reduce_binop = function Ops.Add | Ops.Mul | Ops.Max | Ops.Min -> true | _ -> false

let accum_parts ~(is_acc : scalar_t -> bool) ~(op_ok : Ops.binop -> bool)
    ~(contrib_ok : scalar_t -> bool) (llsc : scalar_t) : (Ops.binop * scalar_t) option =
  match llsc with
  | Binop (op, (a, _), (b, _)) when op_ok op && is_acc a && contrib_ok b -> Some (op, b)
  | Binop (op, (a, _), (b, _)) when op_ok op && is_acc b && contrib_ok a -> Some (op, a)
  | Ternop (Ops.FMA, (a, pa), (b, pb), (c, _))
    when op_ok Ops.Add && is_acc c && contrib_ok a && contrib_ok b ->
      Some (Ops.Add, Binop (Ops.Mul, (a, pa), (b, pb)))
  | _ -> None

let accum_update_parts ~tn ~idcs (llsc : scalar_t) : (Ops.binop * scalar_t) option =
  accum_parts ~is_acc:(is_get_cell ~tn ~idcs) ~op_ok:is_reduce_binop
    ~contrib_ok:(Fn.non (scalar_mentions_tn ~merge_buffer:false tn))
    llsc

(* gh-ocannl-1116: whether an update of [tn[idcs]] is one whose accumulator code generation holds at
   the backend's accumulator residency rather than narrowing it per step — the per-update half of
   the width decision ({!decide_accum_width} with {!accum_decision_widens}, below): a recognized
   accumulation ({!accum_update_parts}), not pinned to storage by an RNG conversion, and not under
   routine logging (which keeps the traceable per-step form). A [Schedule.Privatize] tile widens
   exactly when every update it takes over passes. *)
let accum_update_widens ~tn ~idcs (llsc : scalar_t) =
  (not (Utils.debug_log_from_routines ()))
  && Option.is_some (accum_update_parts ~tn ~idcs llsc)
  && not (mentions_rng_conversion llsc)

(* The base half of the width decision ({!accum_decision_widens} over {!decide_accum_width}, below)
   for a nest [peel_accum_nest] accepted (gh-ocannl-1116): a raw update widens by
   {!accum_update_widens}; a scope-form base widens unless routine logging keeps the per-step form
   or an RNG conversion reaches one of its scope local's assignments (the codegen census that pins
   such a scope to storage). *)
let accum_base_widens ~tn ~idcs = function
  | `Update llsc -> accum_update_widens ~tn ~idcs llsc
  | `Scope (id, (updates : t list)) ->
      let rec rng_in (llc : t) =
        match llc with
        | Set_local (id', v) ->
            (equal_scope_id id id' && mentions_rng_conversion v) || rng_in_scalar v
        | Seq (a, b) -> rng_in a || rng_in b
        | For_loop { body; _ } | If { body; _ } -> rng_in body
        | _ -> false
      and rng_in_scalar (v : scalar_t) =
        match v with Local_scope { body; _ } -> rng_in body | _ -> false
      in
      (not (Utils.debug_log_from_routines ())) && not (List.exists updates ~f:rng_in)

(* Retarget an accumulation update's read of [tn[idcs]] to the scope local [id] — the shapes
   [accum_update_parts] admits only carry the accumulator read as a direct operand of the top
   operator. *)
let subst_accum_read ~tn ~idcs ~id (llsc : scalar_t) : scalar_t =
  let subst ((s, p) : scalar_arg) : scalar_arg =
    if is_get_cell ~tn ~idcs s then (Get_local id, p) else (s, p)
  in
  match llsc with
  | Binop (op, a, b) -> Binop (op, subst a, subst b)
  | Ternop (op, a, b, c) -> Ternop (op, subst a, subst b, subst c)
  | _ ->
      (* [accum_update_parts] admits only the two shapes above. *)
      assert false

(* A guard reading only embedded indices and constants — the gh-490 symbolic-extent shape [If (i <
   s)] and its constant-bound sibling (Schedule.Pad's leaf guards). Such a guard commutes with an
   accumulator's init and store: it gates which updates run, and for a cell whose guard never fires
   a widen/narrow round-trip is exact on every narrow-float value. Data-dependent guards are NOT of
   this shape and stay opaque to the peel below. *)
let pure_index_guard (llsc : scalar_t) =
  let operand = function Embed_index _ | Constant _ -> true | _ -> false in
  match llsc with
  | Binop ((Ops.Cmplt | Ops.Cmple), (a, _), (b, _)) -> operand a && operand b
  | _ -> false

(* The reduce-shaped update of a scope LOCAL: [local = op(local, contrib)] (or its FMA form) with
   [contrib] free of the local — [subst_accum_read]'s output shape. The [`Scope] arm of the peel
   below accepts a base only when every update fits this grammar, because hoisting an enclosing loop
   into a scope is licensed by the reduction reading alone: a general recurrence through the local
   (a subtraction, a scaled update) narrows per enclosing iteration by the source's own semantics,
   and holding it wide would change values outside the accumulator-width policy. *)
let accum_local_update_parts ~id (llsc : scalar_t) =
  accum_parts
    ~is_acc:(function Get_local id' -> Scope_id.equal id id' | _ -> false)
    ~op_ok:is_reduce_binop
    ~contrib_ok:(Fn.non (scalar_reads_scope ~id))
    llsc

type lane_all_reduce_site = {
  lar_index : Indexing.symbol;
  lar_extent : int;
  lar_local : scope_id;
  lar_cross_simdgroup : bool;
}

(* A scalar reading only embedded indices and constants — the semantic notion behind
   {!pure_index_guard}, closed over the index arithmetic ([And]-joined range conditions, [Cmpeq]
   unit-solve conditions) that virtualization's guarded reads build. Such an expression cannot
   observe any precision residency. *)
let rec index_only_scalar (llsc : scalar_t) =
  match llsc with
  | Get _ | Get_local _ | Get_merge_buffer _ | Get_dynamic _ | Local_scope _ -> false
  | _ -> not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non index_only_scalar) llsc)

(* The reduction operator of a scope-local update in EITHER spelling: the plain
   [accum_local_update_parts] form, or virtualization's guarded-read form — [Set_local (id, Where
   (index-only cond, update, Get_local id))], possibly nested per condition ([inline_computation]
   folds one [Where] per range/unit-solve guard). The guarded form is a reduction for RESIDENCY
   purposes (gh-ocannl-663): the condition observes no precision, the off-condition arm carries the
   accumulator through unchanged, and the on-condition arm is the reduce-shaped update — so the
   accumulator-scope census accepts it where treating the guarded self-read as a recurrence would
   leave a virtualized reduction narrow while its materialized serial twin widens
   (placement-dependent width). Deliberately NOT merged into {!accum_local_update_parts}: its [(op,
   contrib)] decomposition licenses consumers (the SIMD folding, [subst_accum_read]-style rewrites)
   to rebuild an unguarded [op(local, contrib)], which the guarded form is not; and not into
   {!scope_updates_reduce_op}: that is the HOIST license, and hoisting a guarded update across
   further levels is a separate question from what width its accumulator resides at. *)
let accum_local_update_op ~id (llsc : scalar_t) : Ops.binop option =
  let rec go llsc =
    match llsc with
    | Ternop (Ops.Where, (c, _), (t, _), (Get_local id', _))
      when Scope_id.equal id id' && index_only_scalar c ->
        go t
    | _ -> Option.map (accum_local_update_parts ~id llsc) ~f:fst
  in
  go llsc

(* Whether a scope body's update statements (everything after the opening init) fit the grammar the
   scope-form mint emits: Serial/[Unrolled]/[Vectorized] loops, pure-index-guarded [If]s, comments,
   and reduce-shaped [Set_local]s of the scope's own local — all carrying ONE reduction operator
   (the FMA form counting as [Add]). Anything else — another node's write, a nested scope, a
   non-reduction recurrence, or individually-valid updates under MIXED operators (e.g. [local += x;
   local *= y], which is not a reduction and whose per-iteration narrowing is the source's
   semantics) — disqualifies the base from hoisting. Returns the uniform operator. *)
let scope_updates_reduce_op ~id (llc : t) : Ops.binop option =
  let rec go op_acc llc =
    match llc with
    | Noop | Comment _ -> Some op_acc
    | Seq (a, b) -> Option.bind (go op_acc a) ~f:(fun acc -> go acc b)
    | For_loop { body; axis = Serial | Unrolled | Vectorized; _ } -> go op_acc body
    | If { cond = gc, _; body } -> if pure_index_guard gc then go op_acc body else None
    | Set_local (id', v) when Scope_id.equal id id' -> (
        match accum_local_update_parts ~id v with
        | Some (op, _) -> (
            match op_acc with
            | None -> Some (Some op)
            | Some op0 -> if Ops.equal_binop op0 op then Some op_acc else None)
        | None -> None)
    | _ -> None
  in
  match go None llc with Some (Some op) -> Some op | _ -> None

(* The scope-form accumulation base {!peel_accum_nest} recognizes: a [Local_scope] over [tn.idcs]
   whose body OPENS by loading that very cell into the scope local, whose remaining statements carry
   one reduction operator, and which touches the node nowhere else. Returns those statements, which
   are what a consumer re-wraps. Factored out so that the census's notion of a reduction site
   (gh-ocannl-733) is the peel's own, and cannot drift from it. *)
let scope_accum_updates ~tn ~idcs ~id sbody =
  match nonempty_stmts sbody with
  | Set_local (id', Get (tn', idcs')) :: (_ :: _ as rest)
    when Scope_id.equal id id'
         && same_cell (tn, idcs) (tn', idcs')
         && (not (List.exists rest ~f:(code_mentions_tn ~merge_buffer:false tn)))
         && Option.is_some (scope_updates_reduce_op ~id (unflat_lines rest)) ->
      Some rest
  | _ -> None

(* Whether a value reads the cell [tn[idcs]] — the recurrence test of {!has_accumulating_cell}. *)
let rec reads_cell ~tn ~idcs (sc : scalar_t) =
  let arg (s, _prec) = reads_cell ~tn ~idcs s in
  match sc with
  | Get (tn', idcs') -> same_cell (tn, idcs) (tn', idcs')
  (* The runtime slot cannot prove disjointness, but unequal fixed slots elsewhere can
     (gh-ocannl-960). Symbolic slots may alias even when their expressions differ; a rank mismatch
     is unknown too. The selector can read the written cell independently of the gathered cell. *)
  | Get_dynamic { tn = tn'; idcs = idcs'; dyn_axis; _ }
    when Tnode.equal tn tn'
         && (Indexing.Index_vec.length idcs <> Indexing.Index_vec.length idcs'
            || not
                 (Indexing.Index_vec.existsi idcs ~f:(fun k a ->
                      k <> dyn_axis
                      &&
                      match (a, Indexing.Index_vec.get idcs' k) with
                      | Indexing.Fixed_idx x, Indexing.Fixed_idx y -> x <> y
                      | _ -> false))) ->
      true
  | Binop (op, a, b) -> (
      (* A projection's discarded operand is never rendered, hence never reads the cell (the same
         rule [computation_reads_merge]'s [discarded_operands = Skip] applies); a gated second
         operand may evaluate. *)
      match Ops.binop_conditionality op with
      | Ops.Only_first -> arg a
      | Ops.Only_second -> arg b
      | Ops.Both_operands | Ops.Gated_second -> arg a || arg b)
  (* A scope NESTED inside a larger value — [a[i] = f(scope { … a[i] … })] — is descended into via
     [stmt_reads_cell]; the scope that IS the written value is handled by
     [has_accumulating_cell]. *)
  | _ -> exists_scalar_children ~stmt:(stmt_reads_cell ~tn ~idcs) ~scalar:(reads_cell ~tn ~idcs) sc

and stmt_reads_cell ~tn ~idcs (llc : t) =
  match llc with
  (* [stmt_reads_cell] runs only on nested [Local_scope] bodies, which are scope-pure and never hold
     scatters, vector stores, or cooperative tiles; keep them skipped to match the base
     predicate. *)
  | Set_dynamic _ | Set_from_vec _ | Tile_mma _ -> false
  (* [exists_stmt_children] descends into [If] conditions and [Scan_loop] carried initializers as
     well as bodies: both read the cell before/during the scope's write-back. *)
  | _ -> exists_stmt_children ~stmt:(stmt_reads_cell ~tn ~idcs) ~scalar:(reads_cell ~tn ~idcs) llc

(* gh-ocannl-733: whether a tree holds a SELF-RECURRENCE — some [Set] whose value reads the very
   cell it writes. This is the census's notion of "localization was a live question here", and it is
   deliberately narrower than {!has_accumulation} in two ways: the recurrence is on the CELL rather
   than on the node, and a [Local_scope] counts only when its body actually reads that cell, where
   [has_accumulation] counts every scope by conservative assumption (it must, being the predicate
   that decides whether iteration independence may be asserted). Censusing on the conservative one
   recorded every non-reduction virtualized scope in a loop as a declined reduction site, which
   inflates the decline count and lets a "the census is non-empty and nothing localized" claim pass
   over a routine with no reduction in it (Codex P2, round 2). *)
let has_accumulating_cell (llc : t) : bool =
  let rec loop (llc : t) =
    match llc with
    (* A scope over the written cell is judged by {!scope_accum_updates}, not by whether it reads
       that cell: EVERY scope opens by loading the cell it will write back, so a plain virtualized
       computation reads its own cell in its initializer and would count as a recurrence on that
       basis alone (Codex P2, round 3). What makes it one is the rest of the body carrying a
       scope-local accumulation, which is exactly what the recognizer asks. *)
    | Set { tn; idcs; llsc = Local_scope { id; body = sbody; orig_indices = _; mint = _ }; _ } ->
        Option.is_some (scope_accum_updates ~tn ~idcs ~id sbody)
    | Set { tn; idcs; llsc; _ } -> reads_cell ~tn ~idcs llsc
    | Scan_loop _ | Tile_mma _ -> false
    | _ -> exists_stmt_children ~stmt:loop ~scalar:(Fn.const false) llc
  in
  loop llc

(* gh-ocannl-959: the legality of a hardware binding, as a query on the written cell. Binding a
   loop's index to a hardware register makes its iterations threads, and thread identity is one
   coordinate per ACTIVE slot — a (kind, slot) of the launch some bound loop of extent above one
   occupies; cc's pool renders one outermost Grid loop at a time as chunks, a binding whose threads
   exist only under that loop. A store under a binding to storage the threads share is race-free
   exactly when no two threads own the same cell: every active slot must have a bound loop enclosing
   the store (a slot without one executes the store on each of its coordinates —
   [validate_parallel]'s coverage rule, here for workgroup-shared storage too), and the cell's index
   map must SEPARATE the enclosing thread symbols ({!Affine.separates}: two instances of the
   statement, varying every loop symbol in scope independently, address a common cell only if they
   agree on every thread symbol). Mentioning a thread symbol is not separating it: [acc[i + j]]
   mentions both of two bound axes and [(0, 1)] and [(1, 0)] share [acc[1]] (the issue's example),
   and [acc[i + k]] under a bound [i] and a serial [k] collides the same way — which is why every
   loop symbol in scope is concurrent, not only the bound ones. What separates a thread symbol is
   the injectivity the engine proves ([acc[2 * i + j]] with [j < 2]), or the guards the store sits
   under: the environment is narrowed by each enclosing [If] exactly as gh-ocannl-566's simplifier
   narrows it ({!ienv_narrow_from_cond}: conjunctions of affine comparisons), so [If (i < 16)]
   shrinks [i]'s range for the radix argument and [If (i == 0)] PINS [i] to a width-one range, which
   the engine already reads as one thread along that axis — and along that axis alone, since the
   other active slots keep their coordinates. The six ways a pin was found not to be one thread on
   staging#674 are each another coordinate the cell must still separate: a grid of blocks is a bound
   [Grid] axis (of device storage; workgroup-shared storage is per block, so [Grid] axes are not its
   threads), a second workgroup dimension is a bound [Workgroup] axis, a pin to a loop index or a
   memory read narrows nothing.

   What this judges is the store's OWN threads. The cell a pinned store writes may be read or
   written by other threads from OTHER statements — the tensorized pipeline zeroes its output on
   every lane and stores the tile back from lane 0, ordered by the barrier the intrinsic block ends
   with — and whether such a pair is ordered is dependence analysis over barrier regions: the
   schedule's obligation where it mints the pin ([Stage], [Tensorize]) and the annotating pass's
   where it mints the binding, exactly as for every unpinned store before this rule existed. It is
   deliberately not modelled here.

   Reads play no part: a plain store every thread performs to one cell is a write-write race whether
   or not the values agree, so the sound single-thread form is a pinned store or a per-thread cell.
   A dead level ([to_ < from_]) and a statically false guard execute nothing. A [Set_dynamic] is
   judged by its static slots (the dynamic one is an unknown coordinate of the store's
   {!Affine.view}, separating nothing). A [Set_from_vec] is a run of [length] flat cells from its
   base: where the base's minor coordinate is a multiple of [length] and the runs cannot spill into
   an outer coordinate, the runs are aligned blocks and the quotient is what must separate,
   otherwise the minor coordinate (or, for a possibly spilling run, the whole map) is unknown and
   what remains must ({!Affine.Blocks}). A [Zero_out] is a store of every cell. A [Tile_mma] is
   judged through its [fallback] — the scalar nest that spells the tile's stores — with its own
   cooperating [lane] excused (the tile is jointly owned by that axis and by construction mentions
   it nowhere), so a tile whose base omits an outer bound axis is refused where the plain store
   would be (gh-ocannl-960). [Set_local] and [Declare_local] are thread-private by nature.

   [active] is the launch's slots; [thread s] says whether the loop [s] is bound and to which slot;
   [deferred s] marks a bound loop whose separation another call judges (a [Workgroup_reduce] lane
   the warp shuffle may still own) — it covers its slot like any bound loop but is not a symbol a
   store must separate here; [storage] classifies a node as device-resident, workgroup-shared or
   thread-private. The whole kernel is walked, so every loop symbol a store can mention is in scope.
   Returns the first offending store's node and cell with the reason. *)
type thread_storage = [ `Device | `Shared | `Thread ]
type thread_slot = [ `Grid | `Workgroup ] * int [@@deriving sexp_of, equal]

let unseparated_thread_write ~(active : thread_slot list)
    ~(thread : Indexing.symbol -> thread_slot option) ~(deferred : Indexing.symbol -> bool)
    ~(storage : Tnode.t -> thread_storage) (kernel : t) :
    (Tnode.t * Indexing.Index_vec.t * string) option =
  let equal_slot (k1, s1) (k2, s2) = Poly.equal k1 k2 && s1 = s2 in
  let slot_matters cls (kind, _) =
    match (cls, kind) with
    | `Shared, `Grid -> false
    | (`Device | `Shared), (`Grid | `Workgroup) -> true
  in
  let describe (kind, slot) =
    (match kind with `Grid -> "Grid" | `Workgroup -> "Workgroup") ^ " slot " ^ Int.to_string slot
  in
  (* [threads]: the bound loops enclosing the store, innermost first; [excused]: the cooperating
     lanes of the tiles it sits in. [?dyn_axis]/[?vec] are what the store's map does not say
     statically (gh-ocannl-1162): they go to the coordinate view, never into the map — a dynamic
     slot is an unknown coordinate, a vector store is judged by the aligned quotient of its runs
     ({!Affine.Blocks}). *)
  let judge ~env ~threads ~excused ?dyn_axis ?vec tn idcs =
    match storage tn with
    | `Thread -> None
    | (`Device | `Shared) as cls -> (
        let covering = List.filter threads ~f:(fun (_, sl) -> slot_matters cls sl) in
        match
          List.find active ~f:(fun sl ->
              slot_matters cls sl
              && not (List.exists covering ~f:(fun (_, sl') -> equal_slot sl sl')))
        with
        | Some sl ->
            Some
              ( tn,
                idcs,
                "no enclosing bound loop of " ^ describe sl
                ^ " tells its threads apart: every coordinate of the slot executes the store" )
        | None ->
            let syms =
              List.filter_map covering ~f:(fun (s, _) ->
                  if deferred s || List.mem excused s ~equal:Indexing.equal_symbol then None
                  else Some s)
            in
            (* A Grid symbol is shared by the threads of one block, hence equal across two instances
               on workgroup-shared storage. *)
            let concurrent s =
              Map.mem env.sym_env s
              && (Poly.equal cls `Device
                 || not (Option.exists (thread s) ~f:(fun (k, _) -> Poly.equal k `Grid)))
            in
            let range = sym_int_bounds env.sym_env in
            let coords = Affine.view ~range ?dyn_axis ?vec ~dims:(Lazy.force tn.Tn.dims) idcs in
            Option.map (Affine.separation_failure ~range ~concurrent ~syms ~coords) ~f:(fun why ->
                (tn, idcs, why)))
  in
  let rec go ~env ~threads ~excused (st : t) =
    let go' = go ~env ~threads ~excused in
    let judge = judge ~env ~threads ~excused in
    let enter index ~from_ ~to_ body =
      let threads = match thread index with Some sl -> (index, sl) :: threads | None -> threads in
      go ~env:(ienv_extend env index ~from_ ~to_) ~threads ~excused body
    in
    match st with
    | Seq (a, b) -> ( match go' a with Some _ as r -> r | None -> go' b)
    | (For_loop { from_; to_; _ } | Scan_loop { from_; to_; _ }) when to_ < from_ -> None
    | If { cond = Constant c, _; _ } when Float.equal c 0. -> None
    | For_loop { index; from_; to_; body; _ } | Scan_loop { index; from_; to_; body; _ } ->
        enter index ~from_ ~to_ body
    | If { cond = c, cprec; body } ->
        go ~env:(ienv_narrow_from_cond env ~cprec c) ~threads ~excused body
    | Set { tn; idcs; _ } -> judge tn idcs
    | Set_dynamic { tn; idcs; dyn_axis; _ } -> judge ~dyn_axis tn idcs
    | Set_from_vec { tn; idcs; length; _ } -> judge ~vec:(Affine.Blocks length) tn idcs
    | Zero_out tn -> judge tn Indexing.Index_vec.empty
    | Tile_mma { lane; fallback; _ } -> go ~env ~threads ~excused:(lane :: excused) fallback
    | Noop | Comment _ | Staged_compilation _ | Set_local _ | Declare_local _ | Workgroup_barrier ->
        None
  in
  go
    ~env:
      {
        sym_env = Map.empty (module Indexing.Symbol);
        memo = Phys_memo.create 16;
        node_bounds = true;
      }
    ~threads:[] ~excused:[] kernel

type peel_guard_verdict = Guard_confined | Guard_lane_private | Guard_lane_private_unresolved
[@@deriving sexp, equal, compare]

type peel_refusal =
  | Refused_not_a_nest
  | Refused_dead_level
  | Refused_guard_fixed of string
  | Refused_cell_varies
  | Refused_cell_shared
[@@deriving sexp, equal, compare]

type peel_report = { levels : int; guards : peel_guard_verdict list; refusal : peel_refusal option }
[@@deriving sexp_of]

(* A dominating split mask can bound a cell coordinate even when the independent loop hulls include
   padding lanes. Compare the primitive linear forms: e.g. [owner < n] also bounds [stride * owner +
   residue]. Only signed, total comparisons can supply such a bound. *)
let within_accum_box ~loop_ranges ~dominating_guards coords =
  let range = Affine.Loop_ranges.find loop_ranges in
  if Affine.within_box ~range coords then true
  else if List.is_empty dominating_guards then false
  else
    let ip = Ops.index_prec () in
    let env =
      List.fold (Affine.Loop_ranges.to_alist loop_ranges)
        ~init:(ienv_of_static_indices ~node_bounds:false []) ~f:(fun env (s, (from_, to_)) ->
          ienv_extend env s ~from_ ~to_)
    in
    let primitive terms =
      if List.exists terms ~f:(fun (c, _) -> c = Int.min_value) then None
      else
        let scale = List.fold terms ~init:0 ~f:(fun g (c, _) -> Utils.gcd g c) in
        if scale = 0 then None else Some (List.map terms ~f:(fun (c, s) -> (c / scale, s)), scale)
    in
    let guards =
      List.filter_map dominating_guards ~f:(fun (cond, prec) ->
          match cond with
          | Binop (((Ops.Cmplt | Ops.Cmple) as op), (a, pa), (b, pb))
            when List.for_all [ prec; pa; pb ] ~f:(Ops.equal_prec ip)
                 && index_comparisons_total ~ienv:env ~prec cond -> (
              let strict = if Ops.equal_binop op Ops.Cmplt then 1 else 0 in
              match (affine_terms_of_scalar a, affine_terms_of_scalar b) with
              | Some (terms, off), Some ([], stop) ->
                  Option.map (primitive terms) ~f:(fun (terms, scale) ->
                      (terms, `Upper (fdiv_int (stop - off - strict) scale)))
              | Some ([], start), Some (terms, off) ->
                  Option.map (primitive terms) ~f:(fun (terms, scale) ->
                      (terms, `Lower (cdiv_int (start - off + strict) scale)))
              | _ -> None)
          | _ -> None)
    in
    let equal_terms = List.equal (fun (c, s) (c', s') -> c = c' && Indexing.equal_symbol s s') in
    Array.for_all coords ~f:(function
      | Affine.Unknown _ -> false
      | Affine.Known { size; terms; offset; _ } -> (
          let index = Indexing.affine ~symbols:terms ~offset in
          let iv = interval_of_index env index in
          let lower = Float.(iv.lo >= 0.) and upper = Float.(iv.hi < of_int size) in
          (lower && upper)
          ||
          match primitive terms with
          | None -> false
          | Some (terms, scale) ->
              let restrict (lo, hi) (guard_terms, bound) =
                if not (equal_terms terms guard_terms) then (lo, hi)
                else
                  match bound with
                  | `Lower v -> (lo || v >= cdiv_int (-offset) scale, hi)
                  | `Upper v -> (lo, hi || v <= fdiv_int (size - 1 - offset) scale)
              in
              (* These subtractions must be exact before a guard can prove a bound. *)
              let limit = Int.max_value / 4 in
              offset >= -limit && offset <= limit && size <= limit
              && axis_index_total ~prec:ip ~sym_interval:(interval_of_symbol env) index
              &&
              let lo, hi = List.fold guards ~init:(lower, upper) ~f:restrict in
              lo && hi))

(* gh-ocannl-639: peel a single-statement reduction nest down to its accumulation base. Levels are
   Serial/[Unrolled] loops and {!pure_index_guard}ed [If]s, each containing nothing else (comments
   aside); the base is either a raw accumulation update ([`Update]: an {!accum_update_parts}-shaped
   [Set] whose cell is invariant across the peeled levels) or the scope form a previous rewrite
   minted ([`Scope]: a [Set] whose value is a [Local_scope] opening with the init [Set_local (id,
   Get (tn, idcs))], returned as the id and the update statements after the init — reusing the id is
   what lets a consumer hoist the scope through further levels). Returns [(tn, idcs, base, debug,
   rebuild)] where [rebuild] re-wraps a replacement base statement in the peeled levels. The ONE
   definition shared by [C_syntax]'s widened serial fallback and the scope-form mints of
   [Schedule.Unroll ~materialize:true] and [Schedule.Partition], so the transforms and the emission
   cannot drift in what nests they recognize. Guard legality — whether the peeled levels may include
   a given [If] at all — is asked of {!Affine.peel_guard} and {!Affine.separates} rather than
   decided here (gh-ocannl-722); [loop_ranges] is {!loop_ranges} of the enclosing program, which is
   what classifies a guard symbol as an enclosing level, a peeled one, or an index bound outside
   every loop.

   Deliberately single-statement: a fused body updating several distinct accumulators is out of
   scope — no lowering or schedule op produces one (each [Assignments] accumulation lowers to its
   own nest; [Fuse_epilogue] folds elementwise tails, not sibling reductions), so no candidate pair
   can diverge on it; and a multi-accumulator hoist could not be a [Local_scope] value at all (scope
   purity forbids a sibling [Set] inside a scope body) — it would need the [Declare_local] statement
   form. A transform that starts minting fused reduction bodies must extend this peel alongside. *)
let peel_accum_nest_reported ?(extra_level = fun _ _ -> false) ?(dominating_guards = [])
    ~loop_ranges ~free_of body :
    (Tn.t
    * Indexing.Index_vec.t
    * [ `Update of scalar_t | `Scope of scope_id * t list ]
    * string
    * (t -> t))
    option
    * peel_report =
  let idx_mentions sym (idx : Indexing.axis_index) =
    match idx with
    | Indexing.Iterator s -> Indexing.equal_symbol s sym
    | Indexing.Affine { symbols; _ } ->
        List.exists symbols ~f:(fun (_, s) -> Indexing.equal_symbol s sym)
    | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> false
  in
  (* Guard legality is {!Affine.peel_guard}'s, not this function's (gh-ocannl-722). [rebuild] keeps
     a guard around the accumulating update only, so the localized form performs its opening load
     and its closing store OUTSIDE it; the engine states, in one place, when that matches the
     original and when it invents accesses or races an enclosing lane. Five review rounds of
     gh-ocannl-693 re-derived the rule here as an ad hoc predicate before it moved there.

     Two halves of the answer arrive at different times. What the guard mentions is known on the way
     DOWN, so {!Affine.peel_guard} is asked at each guard and rejects there; the enclosing loop
     symbols it can only admit conditionally are carried in [pending] until the base, where the
     accumulated cell is finally in hand and {!Affine.separates} decides whether each of those
     instances owns a distinct cell. *)
  let range = Affine.Loop_ranges.find loop_ranges in
  let loop_bound s = Option.is_some (range s) in
  let peeled ~free_of s = List.exists free_of ~f:(Indexing.equal_symbol s) in
  let guard_symbols (llsc : scalar_t) =
    let of_index (idx : Indexing.axis_index) =
      match idx with
      | Indexing.Iterator s -> [ s ]
      | Indexing.Affine { symbols; _ } -> List.map symbols ~f:snd
      | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> []
    in
    let rec go acc (s : scalar_t) =
      match s with
      | Embed_index idx -> of_index idx @ acc
      | Binop (_, (a, _), (b, _)) -> go (go acc a) b
      | Unop (_, (a, _)) -> go acc a
      | Round_read (r, _) -> go acc (scalar_of_read r)
      | Ternop (_, (a, _), (b, _), (c, _)) -> go (go (go acc a) b) c
      | _ -> acc
    in
    go [] llsc
  in
  (* The deferred half, in two parts. [concurrent] is every non-peeled loop symbol rather than only
     the [pending] ones: two instances may differ in ANY of them, and holding one equal would let a
     cell like [acc[w1 + w2]] "prove" a separation it does not have.

     And separation is distinctness, not validity. The guard being hoisted past may be what keeps
     the cell IN BOUNDS -- with a one-element [acc] and [If (w + k < 1) (acc[w] += ...)], [acc[w]]
     separates [w] while lanes 1-3 address cells that do not exist -- so the cell must also sit
     inside the node's box over the enclosing symbols' full ranges, judged without the guard. Only
     the escape needs this: a confined guard mentions no symbol the cell mentions. *)
  let cell_admits ~free_of ~pending tn idcs =
    List.is_empty pending
    ||
    let coords = Affine.view ~dims:(Lazy.force tn.Tn.dims) idcs in
    Affine.separates ~range
      ~concurrent:(fun s -> loop_bound s && not (peeled ~free_of s))
      ~syms:pending ~coords
    && within_accum_box ~loop_ranges ~dominating_guards coords
  in
  let cell_invariant ~free_of idcs =
    not
      (Indexing.Index_vec.exists idcs ~f:(fun idx ->
           List.exists free_of ~f:(fun s -> idx_mentions s idx)))
  in
  (* A DEAD level ([to_ < from_]) is never peeled. Its body performs no accesses at all — the
     interface walker propagates [live:(live && to_ >= from_)], so a node reached only under a dead
     loop is absent from the routine's parameters and may not even be allocated — while the
     localized form this peel licenses reads and writes the accumulator cell OUTSIDE the level,
     unconditionally. Hoisting there would invent accesses the program does not make, on an
     identifier the interface never declared. Refusing here covers every consumer at once: codegen's
     localization and [Schedule]'s [Unroll ~materialize:true] / [Partition] mints. The level then
     renders as the plain (access-free) dead loop it is. *)
  (* Every exit reports what it decided as well as whether it succeeded (gh-ocannl-733): the levels
     peeled so far, the verdict of each guard peeled through, and the refusal where there is one.
     [guards] is accumulated innermost-first and reversed at the exit, so a reader sees the nest
     order. *)
  let rec peel ~free_of ~pending ~levels ~guards ~rebuild body =
    (* A [Lane_private_if_separated] guard is only ADMITTED once the base's cell has been shown to
       separate the enclosing symbols it mentions, and that check happens at the base — so on a
       refusal the guard's own question was never settled, and reporting it as admitted beside a
       refusal would make the report contradict itself (Codex P2, round 1). The descent carries the
       optimistic tag and each exit resolves it: the base resolves it to admitted, every refusal to
       {!Guard_lane_private_unresolved}. *)
    let unresolved =
      List.map ~f:(function
        | Guard_lane_private -> Guard_lane_private_unresolved
        | (Guard_confined | Guard_lane_private_unresolved) as g -> g)
    in
    let refuse refusal =
      (None, { levels; guards = unresolved (List.rev guards); refusal = Some refusal })
    in
    let reached result = (Some result, { levels; guards = List.rev guards; refusal = None }) in
    match nonempty_stmts body with
    | [ For_loop ({ index; body = ibody; axis; _ } as r) ]
      when match axis with Serial | Unrolled | Vectorized -> true | _ -> extra_level index axis ->
        (* [Vectorized] levels ride into the scope: the SIMD reduction rendering recognizes the
           [Set_local] update form and folds its chains into the scope local, so the whole nest
           keeps one accumulator residency even when an inner reduction axis is vectorized (autotune
           proposes Retype-[Vectorized] over reductions); where that rendering declines, the loop
           renders serially over the scope local — same values either way.

           Beyond those annotation-free kinds are the levels the CALLER vouches for: codegen passes
           a predicate accepting a hardware-annotated reduction loop its backend will serialize (no
           hardware index for the slot), so e.g. a nested [Workgroup_reduce] on cc keeps the
           whole-nest residency. The schedule mints pass nothing: wrapping a hardware-annotated loop
           in a scope at transform time would break the schedule on backends that do bind the
           hardware dimension. *)
        if r.to_ < r.from_ then refuse Refused_dead_level
        else
          peel ~free_of:(index :: free_of) ~pending ~levels:(levels + 1) ~guards
            ~rebuild:(fun b -> rebuild (For_loop { r with body = b }))
            ibody
    | [ If { cond = gc, gp; body = gbody } ] when pure_index_guard gc -> (
        let rebuild b = rebuild (If { cond = (gc, gp); body = b }) in
        match
          Affine.peel_guard ~loop_bound ~peeled:(peeled ~free_of) ~guard_syms:(guard_symbols gc)
        with
        | Affine.Not_peelable why -> refuse (Refused_guard_fixed why)
        | Affine.Confined_to_peel ->
            peel ~free_of ~pending ~levels ~guards:(Guard_confined :: guards) ~rebuild gbody
        | Affine.Lane_private_if_separated enclosing ->
            peel ~free_of ~pending:(enclosing @ pending) ~levels
              ~guards:(Guard_lane_private :: guards) ~rebuild gbody)
    | [ Set { tn; idcs; llsc; debug } ] -> (
        (* The base's SHAPE is settled first, and only then the cell (Codex P2, round 2). The cell
           refusals describe an accumulation base — a cell that varies across the peeled levels, a
           cell the lanes an admitted guard selects among share — and a statement that is not an
           accumulation at all has neither property: reporting [Refused_cell_varies] for an ordinary
           [out[k] = x[k]] would hand a consumer of the report a reason its own contract denies.
           Which of the three it was is precisely what a form claim cannot see (gh-ocannl-733), so
           the three stay distinct once the shape admits them. *)
        let base =
          match llsc with
          | Local_scope { id; body = sbody; orig_indices = _; mint = _ } ->
              Option.map (scope_accum_updates ~tn ~idcs ~id sbody) ~f:(fun rest ->
                  `Scope (id, rest))
          | _ when Option.is_some (accum_update_parts ~tn ~idcs llsc) -> Some (`Update llsc)
          | _ -> None
        in
        match base with
        | None -> refuse Refused_not_a_nest
        | Some base ->
            if not (cell_invariant ~free_of idcs) then refuse Refused_cell_varies
            else if not (cell_admits ~free_of ~pending tn idcs) then refuse Refused_cell_shared
            else reached (tn, idcs, base, debug, rebuild))
    | _ -> refuse Refused_not_a_nest
  in
  peel ~free_of ~pending:[] ~levels:0 ~guards:[] ~rebuild:(fun b -> b) body

let peel_accum_nest ?extra_level ?dominating_guards ~loop_ranges ~free_of body =
  fst (peel_accum_nest_reported ?extra_level ?dominating_guards ~loop_ranges ~free_of body)

(* gh-ocannl-1151: the accumulator-width decision of one reduction level, extracted from code
   generation's [decide_accum_width] (c_syntax.ml, gh-ocannl-754) so that code generation and
   [Schedule.Privatize] ask ONE question. Before, the schedule side re-derived a subset of it
   ([peel_accum_nest] over a rebuilt nest plus {!accum_base_widens}) and drifted: no dead-level
   decline, no serialized hardware level. *)
type accum_skip = Skip_debug_logging | Skip_dead_level | Skip_accum_pinned

type accum_decision =
  | Accum_not_a_nest of peel_refusal
  | Accum_base of {
      tn : Tn.t;
      idcs : Indexing.Index_vec.t;
      base : [ `Update of scalar_t | `Scope of scope_id * t list ];
      debug : string;
      rebuild : t -> t;
      report : peel_report;
      pinned : accum_skip option;
    }

let decide_accum_width ?dominating_guards ~extra_level ~loop_ranges ~index ~from_ ~to_ body =
  match
    peel_accum_nest_reported ~extra_level ?dominating_guards ~loop_ranges ~free_of:[ index ] body
  with
  | None, report ->
      Accum_not_a_nest
        (match report.refusal with
        | Some refusal -> refusal
        | None ->
            (* A [None] result carries a refusal; this arm exists only so a census cannot invent a
               verdict. *)
            Refused_not_a_nest)
  | Some (tn, idcs, base, debug, rebuild), report ->
      (* The declines, in the order the serial rendering has always applied them: routine logging
         keeps the node-addressed per-step [Set] trace (C_syntax.try_localize_serial_reduce says
         why, gh-ocannl-2111); a dead level performs no accesses (the peel's own refusal covers the
         levels BELOW this one, whose bounds it sees, and this is the same refusal for the level
         being decided); an update mentioning an RNG conversion renders at storage precision, so
         localizing it would change the draw, not move it (gh-ocannl-517, gh-ocannl-682). *)
      let pinned =
        if Utils.debug_log_from_routines () then Some Skip_debug_logging
        else if to_ < from_ then Some Skip_dead_level
        else
          match base with
          | `Update llsc when mentions_rng_conversion llsc -> Some Skip_accum_pinned
          | `Update _ | `Scope _ -> None
      in
      Accum_base { tn; idcs; base; debug; rebuild; report; pinned }

(** Whether the decision holds the accumulator at the backend's residency: a base the level
    localizes ([pinned = None]) that {!accum_base_widens}. A scope-form base whose scope local an
    RNG conversion reaches is localized at storage width — codegen's census types that scope at
    storage — so it localizes without widening. *)
let accum_decision_widens = function
  | Accum_base { tn; idcs; base; pinned = None; _ } -> accum_base_widens ~tn ~idcs base
  | Accum_base { pinned = Some _; _ } | Accum_not_a_nest _ -> false

(* gh-ocannl-1151: the accumulating writes of [tn] in program order — a [Set] reading its own cell
   (raw or scope-form), an accumulating [Set_dynamic] — through the statement positions
   {!serial_accum_widths} walks: loops, guards and sequences, never a [Tile_mma] or a scope body. *)
let is_accumulating_write ~tn (llc : t) =
  match llc with
  | Set { tn = tn'; _ } -> Tn.equal tn tn' && has_accumulating_cell llc
  | Set_dynamic { tn = tn'; llsc; _ } ->
      Tn.equal tn tn' && scalar_mentions_tn ~merge_buffer:false tn llsc
  | _ -> false

let accumulating_writes ~tn (llc : t) : t list =
  List.rev
  @@ fold_statement_positions ~init:[] llc ~statement:(fun _ acc stmt ->
      Access_fold.Continue (if is_accumulating_write ~tn stmt then stmt :: acc else acc))

type serial_accum = { sa_level : Indexing.symbol option; sa_widens : bool }

(* gh-ocannl-1151: what the serial rendering of [llc] does with each accumulating write of [tn] (one
   entry per {!accumulating_writes} member, in the same order), asked of {!decide_accum_width}
   exactly where code generation asks it. [C_syntax.pp_ll] recurses top-down and decides at every
   level whose rendering can localize — Serial, [Unrolled] and [Vectorized] always, a [Workgroup] /
   [Workgroup_reduce] level only where the backend renders it serially ([serialized]), a [Grid]
   level never (its fallback is the plain serial loop) — and the first level whose decision is a
   base localizes that base, at the residency when its base widens. The peel descends
   single-statement levels only, so a localized level holds exactly one accumulating write. A write
   reached with no level localizing keeps its storage cell's width, narrowing per step, except a
   scope-form base, whose scope local codegen's census types at the residency anyway. *)
let serial_accum_widths ~serialized ~tn (llc : t) : serial_accum list =
  let loop_ranges = loop_ranges llc in
  let extra_level index axis = equal_axis_type axis Workgroup_reduce && serialized index axis in
  List.rev
  @@ fold_statement_positions ~track_guards:true ~init:[] llc ~statement:(fun ctx acc (llc : t) ->
      match llc with
      | For_loop { index; from_; to_; body; axis } -> (
          let asks =
            match axis with
            | Serial | Unrolled | Vectorized -> true
            | Workgroup | Workgroup_reduce -> serialized index axis
            | Grid -> false
          in
          let decision =
            if asks then
              Some
                (decide_accum_width ~dominating_guards:ctx.Access_fold.guards ~extra_level
                   ~loop_ranges ~index ~from_ ~to_ body)
            else None
          in
          match decision with
          | Some (Accum_base { tn = tn'; pinned = None; _ } as d) ->
              (* Localized here. Another node's base sits at the end of a single-statement chain,
                 which holds no write of [tn]. *)
              Access_fold.Prune
                (if Tn.equal tn tn' then
                   { sa_level = Some index; sa_widens = accum_decision_widens d } :: acc
                 else acc)
          | Some (Accum_base { pinned = Some _; _ } | Accum_not_a_nest _) | None ->
              Access_fold.Continue acc)
      | _ when is_accumulating_write ~tn llc ->
          let widens =
            match peel_accum_nest ~loop_ranges ~free_of:[] llc with
            | Some (_, idcs, (`Scope _ as base), _, _) -> accum_base_widens ~tn ~idcs base
            | Some (_, _, `Update _, _, _) | None -> false
          in
          Access_fold.Continue ({ sa_level = None; sa_widens = widens } :: acc)
      | _ -> Access_fold.Continue acc)

module For_low_level = struct
  let hardware_kind_label = hardware_kind_label
  let scalar_scopes_have_annotated = scalar_scopes_have_annotated
  let accum_parts = accum_parts
  let pure_index_guard = pure_index_guard
end
