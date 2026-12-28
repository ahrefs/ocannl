open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision.For_low_level
open Ll_interval.For_low_level
open Ll_queries
open Ll_queries.For_low_level
open Ll_gates.For_low_level
open Ll_routine
open Ll_capture.For_low_level

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_LOW_LEVEL=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_LOW_LEVEL"]

type replay_facts = {
  replay_reads : Set.M(Tn).t;
  replay_merge_reads : bool;
  replay_free_symbols : Set.M(Indexing.Symbol).t;
}

(* gh-ocannl-777: what one replay of a stored computation of [self] touches, for
   [Context.observability]. The statements kept are exactly the ones [instantiate_computations]'
   [loop_proc] keeps -- loops (a dead one replays nothing), [self]'s own setters, scope-local
   assignments -- and the sibling setters of a shared-loop body it drops are dropped here too, so a
   read or a launch symbol only a sibling uses cannot refuse the node. Every operand is visited: the
   stored body already had its never-evaluated operands elided
   ({!Ll_interval.For_low_level.elide_unevaluated_operands}), and an observation needs every node
   the replay may load, not the cost collector's wider arm. A free symbol is an index symbol no
   enclosing loop of the replayed code binds: a static (launch) index of the routine that stored the
   computation. The match arms are exhaustive on purpose, so a new constructor has to decide what a
   replay of it reads. *)
let collect_replay_facts ~scope_retracts ~(self : Tn.t) (code : t) : replay_facts =
  let reads = ref (Set.empty (module Tn)) in
  let merge = ref false in
  let free = ref (Set.empty (module Indexing.Symbol)) in
  let note_symbol bound s = if not (Set.mem bound s) then free := Set.add !free s in
  let note_index bound idx = List.iter (Indexing.symbols_of_index idx) ~f:(note_symbol bound) in
  let note_read tn = if not (Tn.equal tn self) then reads := Set.add !reads tn in
  let rec scalar bound (llsc : scalar_t) =
    match llsc with
    | Local_scope { id; body; orig_indices; mint = _ } ->
        Indexing.Index_vec.iter orig_indices ~f:(note_index bound);
        if scope_retracts id.tn then note_read id.tn else stmt bound body
    | Get_local _ | Constant _ | Constant_bits _ -> ()
    | Get (tn, idcs) ->
        note_read tn;
        Indexing.Index_vec.iter idcs ~f:(note_index bound)
    | Get_dynamic { tn; idcs; dyn_axis = _; dyn_value = v, _ } ->
        note_read tn;
        Indexing.Index_vec.iter idcs ~f:(note_index bound);
        scalar bound v
    | Get_merge_buffer (_, idcs) ->
        merge := true;
        Indexing.Index_vec.iter idcs ~f:(note_index bound)
    | Embed_index idx -> note_index bound idx
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        scalar bound a;
        scalar bound b;
        scalar bound c
    | Binop (_, (a, _), (b, _)) ->
        scalar bound a;
        scalar bound b
    | Round_read (r, _) -> scalar bound (scalar_of_read r)
    | Unop (_, (a, _)) -> scalar bound a
  and stmt bound (code : t) =
    match code with
    | Noop | Comment _ | Staged_compilation _ | Declare_local _ | Workgroup_barrier -> ()
    | Seq (a, b) ->
        stmt bound a;
        stmt bound b
    | For_loop { from_; to_; _ } when to_ < from_ -> ()
    | For_loop { index; body; _ } -> stmt (Set.add bound index) body
    | Scan_loop { from_; to_; _ } when to_ < from_ -> ()
    | Scan_loop { index; carried; body; _ } ->
        List.iter carried ~f:(fun c -> scalar bound c.init);
        stmt (Set.add bound index) body
    | Zero_out _ -> ()
    | Set { tn; idcs; llsc; debug = _ } ->
        if Tn.equal tn self then (
          Indexing.Index_vec.iter idcs ~f:(note_index bound);
          scalar bound llsc)
    | Set_dynamic { tn; idcs; dyn_axis = _; dyn_value = v, _; llsc; _ } ->
        if Tn.equal tn self then (
          Indexing.Index_vec.iter idcs ~f:(note_index bound);
          scalar bound v;
          scalar bound llsc)
    | Set_from_vec { tn; idcs; length = _; vec_unop = _; arg = a, _; debug = _ } ->
        if Tn.equal tn self then (
          Indexing.Index_vec.iter idcs ~f:(note_index bound);
          scalar bound a)
    | Set_local (_, llsc) -> scalar bound llsc
    | If { cond = c, _; body } ->
        scalar bound c;
        stmt bound body
    | Tile_mma { fallback; _ } -> stmt bound fallback
  in
  stmt (Set.empty (module Indexing.Symbol)) code;
  { replay_reads = !reads; replay_merge_reads = !merge; replay_free_symbols = !free }

let replay_facts ?placements ~self code =
  let scope_retracts tn =
    Option.exists placements ~f:(fun plc -> scope_retracts_to_buffer plc tn)
  in
  let facts = collect_replay_facts ~scope_retracts ~self code in
  { facts with replay_merge_reads = facts.replay_merge_reads || computation_reads_merge ~self code }

(* The instantiation half of [inline_computation] (gh-ocannl-1011): [computations] (a
   stored-template list, newest first) replayed at [call_args] as the body of the scope [id], or the
   rejection code of the read site. Loop symbols it keeps come from [fresh_symbol]. It reads
   [placements] and writes none: the lane-extract form returns its counter beside the body, which
   must be materialized wherever the body is kept ({!pin_lane_extract_counter}). Given a
   [fresh_symbol] that does not draw on [Indexing.get_symbol], it touches nothing the lineage or the
   generated code's numbering can observe. [call_range s] is the inclusive [(from_, to_)] range of a
   call-site symbol [s] -- the bounds of the read site's loop binding it -- or [None] where unknown
   (a static index, a symbol no loop of the read site binds): a range must contain every value [s]
   takes at the read, and only ever licenses a binding (gh-ocannl-1896), so [None] is always
   sound. *)
type instantiation = {
  body : t;
  counter : Tn.t option;
      (** The lane-extract form's counter, which must be materialized wherever [body] is kept
          ({!pin_lane_extract_counter}). *)
  active : Set.M(Int).t;
      (** The positions (oldest first) of the index-carrying components [body] replays, which a walk
          following a chain of replays tests for a re-entered component. The lane-extract form
          replays one value stream for every component, so it reports the sentinel [{-1}], which no
          component position equals but any other lane-extract replay of the node intersects. *)
}

type instantiation_rejection =
  | Call_site_index_mismatch
  | Empty_inlined_body
  | Vector_setter_unsupported
  | Lane_extract_layout
  | Lane_extract_counter
  | Scan_at_inline
  | Guard_fallback_unproven
  | Accumulation_without_init
  | Guard_bound_overflow

type set_from_vec_def = {
  idcs : Indexing.Index_vec.t;
  vec_unop : Ops.vec_unop;
  arg_scalar : scalar_t;
}

(* gh-509 task 4: locate a packed-uniform producer ([Set_from_vec]) writing [self]. *)
let find_set_from_vec_def ~self (computations : (Indexing.Index_vec.t option * t) list) :
    set_from_vec_def option =
  List.find_map computations ~f:(fun (_, def) ->
      fold_statement_positions ~init:None def ~statement:(fun _ found stmt ->
          if Option.is_some found then Access_fold.Prune found
          else
            match stmt with
            | Set_from_vec { tn; idcs; length = _; vec_unop; arg = arg_scalar, _; debug = _ }
              when Tn.equal tn self ->
                Prune (Some { idcs; vec_unop; arg_scalar })
            | Scan_loop _ | If _ -> Prune None
            | _ -> Continue None))

(* gh-509 task 4: a packed-uniform producer ([Set_from_vec]) is inlined via the lane-extract scalar
   form [vec_convert(counter[flat / lanes]).v[flat mod lanes]], where [flat] is the read cell's flat
   offset -- bitwise-identical to the vectorized stores (the lane builtins index the same converted
   block). The value stream depends only on the element index, so a single builder serves every
   peeled computation (interior and tail write the same stream). The counter is read at a
   runtime-computed block index ([Get_dynamic]), so it is returned for the caller to commit to a
   materialized placement; its own (inlineable) chain stays virtual inside its setter. Reads
   [placements] and writes none. *)
let instantiate_lane_extract ~(placements : Tn.Placements.open_)
    ~(static_indices : Set.M(Indexing.Symbol).t) ~id ~(self : Tn.t)
    (call_args : Indexing.Index_vec.t) ({ idcs; vec_unop; arg_scalar } : set_from_vec_def) :
    (instantiation, instantiation_rejection) Result.t =
  let exception Lane_rejected of instantiation_rejection in
  try
    (* [Set_from_vec] assumes an unpadded dense target; lowering rejects padded targets, re-check
       defensively (the flat-offset arithmetic below would be wrong under padding). *)
    (match Tn.get_padding self with
    | None -> ()
    | Some (pads, _) when Array.for_all pads ~f:(fun p -> p.Ops.left = 0 && p.Ops.right = 0) -> ()
    | Some _ -> raise @@ Lane_rejected Lane_extract_layout);
    let prec = Lazy.force self.Tn.storage_prec in
    let lanes = Ops.vec_unop_lanes prec in
    let dims = Lazy.force self.Tn.dims in
    (* Flat row-major offset of an index vector over [dims], as affine terms plus a constant. *)
    let flat_of arr =
      if Indexing.Index_vec.length arr <> Indexing.Dims.length dims then
        raise @@ Lane_rejected Lane_extract_layout;
      let module C = Indexing.Checked.Int in
      let exact = function Some v -> v | None -> raise @@ Lane_rejected Lane_extract_layout in
      let terms = ref [] and offset = ref 0 and stride = ref 1 in
      for i = Indexing.Index_vec.length arr - 1 downto 0 do
        (match Indexing.terms_of_index (Indexing.Index_vec.get arr i) with
        | Indexing.Terms (ts, o) ->
            offset := exact (Option.bind (C.mul o !stride) ~f:(C.add !offset));
            List.iter ts ~f:(fun (c, s) -> terms := (exact (C.mul c !stride), s) :: !terms)
        | Indexing.Flattened -> ()
        | Indexing.Concatenated -> raise @@ Lane_rejected Lane_extract_layout);
        stride := exact (C.mul !stride (Indexing.Dims.get dims i))
      done;
      (exact (Indexing.coalesce_affine_terms_opt !terms), !offset)
    in
    (* The producer's flat store offset must be [lanes * counter_iterator] (a single-block target
       collapses to a constant 0: its dim-1 counter axis has no iterator in the projections). *)
    let ctr_sym =
      match flat_of idcs with
      | [], 0 -> None
      | [ (c, s) ], 0 when c = lanes -> Some s
      | _ -> raise @@ Lane_rejected Lane_extract_layout
    in
    let flat_idx =
      match flat_of call_args with
      | [], offset -> Indexing.Fixed_idx offset
      | terms, offset -> Indexing.affine ~symbols:terms ~offset
    in
    let iprec = Ops.index_prec () in
    let flat_sc = Embed_index flat_idx in
    let lanes_sc = Embed_index (Indexing.Fixed_idx lanes) in
    let mentions_nonstatic = Indexing.mentions_nonstatic ~statics:static_indices in
    let ctr, ctr_read =
      match arg_scalar with
      | Get (ctr, ctr_idcs) ->
          (* The counter is about to gain a dynamically-indexed read, which recomputation cannot
             serve: it must stay materialized. Bail out (keeping the uniform result materialized, as
             before gh-509 task 4) if the counter's placement is already committed the other way. *)
          (match Tn.Placements.get placements ctr with
          | Some ((Virtual | Effectively_constant), _) ->
              raise @@ Lane_rejected Lane_extract_counter
          | _ -> ());
          let ctr_read =
            match ctr_sym with
            | None ->
                (* Single-block target: the counter read is at static indices; keep the plain [Get]
                   (cleanup commits the surviving read to [Never_virtual]). *)
                if Indexing.Index_vec.exists ctr_idcs ~f:mentions_nonstatic then
                  raise @@ Lane_rejected Lane_extract_counter;
                Get (ctr, ctr_idcs)
            | Some c ->
                let dyn_positions =
                  Indexing.Index_vec.foldi ctr_idcs ~init:[] ~f:(fun i acc idx ->
                      match idx with
                      | Indexing.Iterator s when Indexing.equal_symbol s c -> i :: acc
                      | idx when mentions_nonstatic idx -> -1 :: acc
                      | _ -> acc)
                  |> List.rev
                in
                let dyn_axis =
                  match dyn_positions with
                  | [ i ] when i >= 0 -> i
                  | _ -> raise @@ Lane_rejected Lane_extract_counter
                in
                let idcs' = Indexing.Index_vec.with_axis ctr_idcs dyn_axis (Indexing.Fixed_idx 0) in
                let block_sc = Binop (Ops.Div, (flat_sc, iprec), (lanes_sc, iprec)) in
                Get_dynamic { tn = ctr; idcs = idcs'; dyn_axis; dyn_value = (block_sc, iprec) }
          in
          (ctr, ctr_read)
      | _ ->
          (* Argument is not a plain counter read (e.g. the counter chain was materialized away or
             the computation is exotic); keep the vector store materialized. *)
          raise @@ Lane_rejected Vector_setter_unsupported
    in
    let lane_sc =
      match ctr_sym with
      | None -> flat_sc (* Single block: [flat < lanes] already. *)
      | Some _ -> Binop (Ops.Mod, (flat_sc, iprec), (lanes_sc, iprec))
    in
    let lane_op =
      match vec_unop with Ops.Uint4x32_to_prec_uniform -> Ops.Uint4x32_to_prec_uniform_lane
    in
    let body =
      Set_local (id, Binop (lane_op, (ctr_read, scalar_precision ctr_read), (lane_sc, iprec)))
    in
    Ok { body; counter = Some ctr; active = Set.singleton (module Int) (-1) }
  with Lane_rejected rej -> Error rej

(* What a computation does to [self], in statement order: [true] for a read of it, which the replay
   turns into a read of the shared local, [false] for a store reading none. Each [Set] is one entry
   -- a store that reads the node reads first -- and a dead loop replays nothing. A computation's
   writes all share one index vector ([4:lhs-idcs-differ]), and a read of the node there is at that
   vector, so a read names the cell of the store it stands in. *)
let self_accesses ~self def =
  (* Not a merge-buffer read: the replay keeps that one, and it holds no previous cell. *)
  let reads_cell = scalar_mentions_tn ~merge_buffer:false self in
  List.rev
    (fold_statement_positions ~init:[] def ~statement:(fun _ acc stmt ->
         match stmt with
         | For_loop { from_; to_; _ } when to_ < from_ -> Access_fold.Prune acc
         | If _ -> Prune acc
         | Set { tn; llsc; _ } when Tn.equal tn self -> Continue (reads_cell llsc :: acc)
         | Set_local (_, llsc) when reads_cell llsc -> Continue (true :: acc)
         | _ -> Continue acc))

type template_facts = {
  static_indices : Set.M(Indexing.Symbol).t;
  has_zero_init : bool;
  set_computation_count : int;
  literal_table : bool;
  fallback_defined : bool Lazy.t;
}
(** Pure facts derived once over a node's stored template list before per-component solving. *)

(* gh-133 Stage A, gh-ocannl-1735, gh-ocannl-1795: derive the template-wide facts shared by every
   component of [self] -- whether a [Zero_out] initializes the shared local, how many index-carrying
   [Set] components exist, whether the node is a literal table, and (lazily) whether the replay's
   fallback value is proven defined ([has_zero_init || union_covers]).

   A guard's else-branch reads [Get_local id] -- the zero/init local produced by a [Zero_out]
   computation. Without one, the guarded update starts from an explicit [0.] init, which is the
   materialized value only where some write overwrites it: the components together covering the node
   ([union_covers]), or -- for a node [decide_placements] decides -- the coverage rule, which
   materializes a node read where its writes do not reach. A node that skipped that rule
   ([coverage_exempt]) is held to [fallback_defined] (gh-ocannl-1897).

   Why [union_covers] defines the replay's fallback, in any component order: at an in-bounds read
   cell [r] some component writes [r], every component's guard is exact, and the replay applies the
   components oldest first over one shared local -- so it applies exactly the writes the
   materialized program applies to [r], in its order, and a component that does not write [r] leaves
   the local as it was. The init a guard falls back on before the first write to [r] is overwritten
   by that write -- provided that write stores without reading the node. A first write that
   ACCUMULATES reads the cell's entry value: an input by the read-before-write rule for a node
   [decide_placements] decides, and nothing the replay has for a coverage-exempt node, where it
   would build on the init (gh-ocannl-1954). So on such a node only the PLAIN PREFIX proves: the
   components, oldest first, ahead of the first one reading the node. If they cover it, every cell
   is defined before any accumulation replays -- the update of an inherited virtual, a non-zero
   neutral's fill ahead of its reduction. A component that reads the node ends the prefix even where
   it stores first, the conservative direction. A [Zero_out] proves regardless, since the
   materialized cell starts from that zero too.

   A literal table is excluded from [union_covers] and from disjoint-component omission: a
   host-constant node ([Tn.known_host_constant]), or one every setter of which stores a constant --
   the in-kernel spelling of a [Tensor.ndarray] / [Tensor.term_init] literal ([Constant_fill],
   gh-ocannl-633), one component per cell. Replaying a table at a symbolic read costs a guard per
   cell, and dissolving its buffer would hide a later host write ([Context.set_values]) from the
   reads it feeds, or turn a parameter's initial values into code; a multi-cell table read off its
   own cell stays a buffer read, refused as [13] as before. *)
let collect_template_facts ~coverage_exempt ~(self : Tn.t)
    ~(static_indices : Set.M(Indexing.Symbol).t)
    (computations : (Indexing.Index_vec.t option * t) list) : template_facts =
  let has_zero_init =
    List.exists computations ~f:(fun (_, def) ->
        fold_statement_positions ~init:false def ~statement:(fun _ found stmt ->
            if found then Access_fold.Prune true
            else
              match stmt with
              | Zero_out tn when Tn.equal tn self -> Prune true
              | If _ -> Prune false
              | _ -> Continue false))
  in
  (* For Block/Concat virtual nodes with multiple Set computations (each writing a distinct slice),
     a single init local is shared across all component computations so that each guarded update
     sees the preceding component's value via [Get_local id] rather than a per-component reset to 0.
     [None] entries are [Zero_out] computations and are excluded from the count. *)
  let set_computation_count =
    List.count computations ~f:(fun (def_args, _) -> Option.is_some def_args)
  in
  let literal_table =
    Tn.known_host_constant self
    ||
    let constant_stores def =
      fold_statement_positions ~init:true def ~statement:(fun _ ok stmt ->
          if not ok then Access_fold.Prune false
          else
            match stmt with
            | Set { tn; llsc = Constant _ | Constant_bits _; _ } when Tn.equal tn self ->
                Continue true
            | Set { tn; _ } when Tn.equal tn self -> Prune false
            | Scan_loop _ | If _ -> Prune true
            | _ -> Continue true)
    in
    set_computation_count > 1
    && List.for_all computations ~f:(fun (def_args, def) ->
        Option.is_none def_args || constant_stores def)
  in
  (* Each setter of [self] reached through loops alone, none of them dead, writes the box its view
     spans over those loops. A component holds no guard ([check_and_store_virtual] refuses an [If]
     as [142]) and no scan ([148]), so such a setter executes once per iteration of its loops.
     Static symbols have no range here and so prove nothing -- the conservative direction. The union
     includes the component a guard is built for: cell-by-cell writers cover the node only
     together. *)
  let union_covers =
    lazy
      ((not literal_table)
      &&
      let dims = Lazy.force self.Tn.dims in
      let writes acc def =
        fold_statement_positions ~init:acc def ~statement:(fun ctx acc stmt ->
            match stmt with
            | For_loop { from_; to_; _ } when to_ < from_ -> Access_fold.Prune acc
            | Scan_loop _ | If _ -> Prune acc
            | Set { tn; idcs; _ } when Tn.equal tn self ->
                let range s =
                  List.find_map ctx.loops ~f:(fun (b : Access_fold.binder) ->
                      Option.some_if (Indexing.equal_symbol b.index s) (b.from_, b.to_))
                in
                Continue ((range, Affine.view ~dims idcs) :: acc)
            | _ -> Continue acc)
      in
      let reads_self (_, def) = List.exists (self_accesses ~self def) ~f:Fn.id in
      let proving =
        if coverage_exempt then List.take_while (List.rev computations) ~f:(Fn.non reads_self)
        else computations
      in
      Affine.union_covers_box
        (List.fold proving ~init:[] ~f:(fun acc (def_args, def) ->
             if Option.is_some def_args then writes acc def else acc)))
  in
  let fallback_defined = lazy (has_zero_init || Lazy.force union_covers) in
  { static_indices; has_zero_init; set_computation_count; literal_table; fallback_defined }

(* One substitution step: replace env-bound symbols, folding nested affine/fixed contributions.
   Every image left has an affine decomposition, so [None] means coefficient or offset overflow;
   callers decline the inlining rather than substituting a wrapped index. *)
let subst_index_step (env : Indexing.axis_index Map.M(Indexing.Symbol).t)
    (idx : Indexing.axis_index) : Indexing.axis_index option =
  match idx with
  | Indexing.Iterator s when Map.mem env s -> Some (Map.find_exn env s)
  | Indexing.Affine _ ->
      let image s =
        match Map.find env s with
        (* A term bound to a [Sub_axis] contributes neither a term nor an offset. *)
        | Some Indexing.Sub_axis -> Some (Indexing.Fixed_idx 0)
        | Some (Indexing.Concat _) ->
            (* Concat should not appear in affine substitution *)
            failwith "BUG: Concat in affine substitution not supported"
        | image -> image
      in
      Indexing.subst_affine image idx
  | idx -> Some idx

(* gh-133 Stage B: a solved producer symbol can be bound to an affine expression that still mentions
   other producer symbols (e.g. [wh := t - 2*oh] when [oh]'s loop is kept). Those inner symbols are
   themselves env-bound (to a freshened loop variable), so substitution must be applied transitively
   to a fixpoint. Bindings are acyclic and finite, so this terminates. *)
let rec subst_index_fixpoint env idx =
  match subst_index_step env idx with
  | None -> None
  | Some stepped ->
      if Indexing.equal_axis_index stepped idx then Some stepped
      else subst_index_fixpoint env stepped

type range_guard = {
  unit_coeff : int;
  rest : Indexing.axis_index;
  rhs : Indexing.axis_index;
  bounds : int * int;
      (** Inclusive [(from_, to_)] bounds of the solved producer symbol's loop (gh-ocannl-2867). *)
}
(** A range constraint on a solved producer symbol: for [unit_coeff = +1],
    [rest + lo <= rhs < rest + hi + 1]; for [unit_coeff = -1], [rhs + lo <= rest < rhs + hi + 1]. *)

type binding_solution = {
  def_args : Indexing.Index_vec.t;
      (** Layout-normalized producer index vector, aligned position-for-position with [call_args].
      *)
  call_args : Indexing.Index_vec.t;
      (** Layout-normalized call-site index vector, aligned position-for-position with [def_args].
      *)
  env : Indexing.axis_index Map.M(Indexing.Symbol).t;
  bound_pos : bool array;
      (** [bound_pos.(i)] marks positions that define bindings (no consistency guard for them). *)
  range_guards : range_guard list;
}

let same_coordinate_layout (a : Indexing.Index_vec.t) (b : Indexing.Index_vec.t) =
  Indexing.Index_vec.for_alli a ~f:(fun i lhs ->
      let is_sub = function Indexing.Sub_axis -> true | _ -> false in
      Bool.equal (is_sub lhs) (is_sub (Indexing.Index_vec.get b i)))

(* gh-ocannl-1795, gh-ocannl-1898: the producer and the read must index the node in the same
   coordinate layout -- a [Sub_axis] at the same positions on both sides. Every step below solves
   positions pairwise, which is sound only when position [i] names the same coordinate on both sides
   ({!Affine.view}): after a [Sub_axis] run the next component is a flattened index over the run's
   extent product, not its own axis's. Solved raw, a one-sided [Sub_axis] bound a producer symbol to
   the run placeholder, which the substitution carried into the replay's other reads, affine reads
   and guards -- each measured to miscompute (the [flattened_read_*] rows of
   [virtual_rejection_boundary]).

   So a mismatched pair is first re-expressed in its common frame ({!Affine.common_layout}): both
   sides coarsened to the grouping either needs, each coordinate written back as a [Sub_axis] run
   and its composed row-major index -- the same flat cells, now position for position the same
   coordinates. A flattened read of a per-axis producer [x[i; k]] becomes the producer position [K·i
   + k] against the read's [t], which unit solving serves under a range guard with the [i] loop
   kept; a per-axis read of a flattened producer binds the producer's flat symbol to [K·h + e]. The
   frame is never refined below a side's own grouping, so no flattened index is split into per-axis
   components: a multi-term match on the normalized form still has to pass the containment rule of
   [try_structural_match] (gh-ocannl-1896). Only a mismatched pair is normalized -- an agreeing
   pair's frames are already identical -- and the solving below runs on the normalized copies; the
   original [def_args] itself, which the replay's setters and self-reads are checked against, is
   untouched. A pair with no common frame (a map of another rank, a [Concat] component) is refused.
   With the layouts agreeing, no symbol is ever bound to [Sub_axis]: pass 1 binds to a call index
   that is not one, and the solving rounds bind to [Iterator]s and affine forms of the call's
   symbols.

   Coarsening also folds what a per-axis reading would have checked into one index: the producer
   [x[1; k]] becomes [K + k], so its [Fixed_idx] no longer meets [fixed_guardable], and a flattened
   producer's symbol binds with no per-axis proof that the read stays inside its loop. Their guards
   are answered as any guard is: by the coverage rule, or for a [coverage_exempt] node by
   [fallback_defined] (gh-ocannl-1897); a binding without a guard, by [needs_range_guard]. *)
let normalize_component_layout ~(self : Tn.t) (def_args : Indexing.Index_vec.t option)
    (call_args : Indexing.Index_vec.t) :
    (Indexing.Index_vec.t * Indexing.Index_vec.t, instantiation_rejection) Result.t =
  let def_args_arr = Option.value def_args ~default:Indexing.Index_vec.empty in
  let n = Indexing.Index_vec.length def_args_arr in
  if n > Indexing.Index_vec.length call_args then
    failwith
      (Stdlib.Format.asprintf
         "inline_computation: call_args too short, maybe stale optimization context? Tnode: %a #%d \
          n: %d"
         Tn.Debug_name.pp (Tn.debug_name self) self.Tn.id n);
  if same_coordinate_layout def_args_arr call_args then Ok (def_args_arr, call_args)
  else
    match Affine.common_layout ~dims:(Lazy.force self.Tn.dims) def_args_arr call_args with
    | Some (d, c) when same_coordinate_layout d c -> Ok (d, c)
    | _ -> Error Call_site_index_mismatch

(* Per-symbol inclusive loop bounds of this producer computation, as [(from_, to_)], for range
   guards on solved symbols. A loop need not start at 0 (gh-ocannl-1795): a guard over [0, width)
   would admit [0] and refuse [to_] of a [from_ = 1] loop. Storing inclusive bounds directly avoids
   computing [to_ - from_ + 1] (which wraps for spans past [max_int]) and keeps every loop in the
   map rather than falling back to the missing-symbol default [(0, 0)] (gh-ocannl-2867). *)
let producer_loop_ranges (def : t) : (int * int) Map.M(Indexing.Symbol).t =
  fold_statement_positions
    ~init:(Map.empty (module Indexing.Symbol))
    def
    ~statement:(fun _ acc stmt ->
      match stmt with
      | For_loop { index; from_; to_; _ } | Scan_loop { index; from_; to_; _ } ->
          Access_fold.Continue (Map.set acc ~key:index ~data:(from_, to_))
      | If _ -> Prune acc
      | _ -> Continue acc)

(* gh-133 Stage A/B: build the substitution environment, bound positions, and range guards for one
   component in several passes, so a producer index vector that repeats a non-static symbol
   (diagonal [i;i] / partially-diagonal [i;j;i]) does not crash on duplicate keys, and so
   multi-symbol affine positions (Stage B) can be solved. *)
let solve_component_bindings ~(facts : template_facts) ~(coverage_exempt : bool)
    ~(call_range : Indexing.symbol -> (int * int) option) ~(self : Tn.t)
    (def_args : Indexing.Index_vec.t option) (def : t) (call_args : Indexing.Index_vec.t) :
    (binding_solution, instantiation_rejection) Result.t =
  Result.map (normalize_component_layout ~self def_args call_args)
    ~f:(fun (def_args_arr, call_args) ->
      let canon = Indexing.affine_terms in
      let def_loop_ranges = producer_loop_ranges def in
      let symbol_range s = Map.find def_loop_ranges s |> Option.value ~default:(0, 0) in
      let n = Indexing.Index_vec.length def_args_arr in
      let bound_pos = Array.create ~len:n false in
      let env = ref (Map.empty (module Indexing.Symbol)) in
      let range_guards = ref [] in
      (* gh-ocannl-1953: whether a binding of producer symbol [s] to the call index [idx] takes a
         range guard. A binding replays the component at the iteration [idx] names, whether or not
         the producer's loop has one. In a multi-component replay the read ranges over the whole
         node, so it always may not (the pass-1 comment). With one component, that one iteration is
         the one writing the read cell only if the read stays inside the loop, and what proves that
         is the coverage rule -- every cell read is written, and a symbol pinned by its position has
         no other iteration to write it. The rule says nothing here in two cases: a [Zero_out]
         satisfies it at cells no iteration writes, where the unguarded replay ran the producer
         outside its loop ([x[s]] for [s] in 0..1, zeroed, read at [x[t]], gave [t + 1] where the
         zeros are), and a [coverage_exempt] node skipped it. Both take the guard, which on the
         exempt node then asks the fallback proof -- unless the read's own range ([call_range]) lies
         within the loop, where the guard could never be false. That is what keeps a read inside a
         partial exempt node servable; on a zeroed node the simplifier would fold such a guard
         against the read's loop anyway. An unknown range is not containment, so a static index
         takes the guard. *)
      let needs_range_guard s (idx : Indexing.axis_index) =
        let within_loop () =
          match (canon idx, Map.find def_loop_ranges s) with
          | Some (terms, offset), Some (from_, to_) -> (
              match Indexing.affine_range ~range:call_range (terms, offset) with
              | Bounded (lo, hi) -> from_ <= to_ && from_ <= lo && hi <= to_
              | Unbounded | Overflow -> false)
          | _ -> false
        in
        facts.set_computation_count > 1
        || ((facts.has_zero_init || coverage_exempt) && not (within_loop ()))
      in
      (* Pass 1: bind the first bare non-static [Iterator] occurrence of each symbol. For
         Block/Concat virtual nodes with multiple Set computations, also emit a range guard: the
         producer's loop covers [lo, lo + width) while the consumer iterates a wider range, so
         out-of-range consumer iterations must fall back to [Get_local id]. A single component can
         need one too ([needs_range_guard]). *)
      Indexing.Index_vec.iteri def_args_arr ~f:(fun i lhs_ind ->
          match lhs_ind with
          | Indexing.Iterator s when (not (Set.mem facts.static_indices s)) && not (Map.mem !env s)
            ->
              let call_i = Indexing.Index_vec.get call_args i in
              bound_pos.(i) <- true;
              env := Map.add_exn !env ~key:s ~data:call_i;
              if needs_range_guard s call_i then
                range_guards :=
                  {
                    unit_coeff = 1;
                    rest = Indexing.Fixed_idx 0;
                    rhs = call_i;
                    bounds = symbol_range s;
                  }
                  :: !range_guards
          | _ -> ());
      (* gh-133 Stage B: structural affine match -- producer [Σ cₖ·sₖ + off] read at a call-site
         affine with the same canonical (distinct) coefficient list and equal offset binds producer
         symbols pairwise to the call-site symbols, no inversion and no guard. *)
      let try_structural_match i lhs_ind =
        if bound_pos.(i) then false
        else
          match (lhs_ind, canon (Indexing.Index_vec.get call_args i)) with
          | Indexing.Affine { symbols = psyms; offset = poff }, Some (cterms, coff) when poff = coff
            ->
              let pterms = Indexing.coalesce_affine_terms psyms in
              let pcoeffs = List.map pterms ~f:fst in
              let ccoeffs = List.map cterms ~f:fst in
              let distinct l =
                List.length (List.dedup_and_sort ~compare:Int.compare l) = List.length l
              in
              let unbound (_, s) = (not (Set.mem facts.static_indices s)) && not (Map.mem !env s) in
              let call_symbol c = snd (List.find_exn cterms ~f:(fun (cc, _) -> cc = c)) in
              (* gh-ocannl-1896: the pairwise binding replays the producer at the iteration the
                 read's symbols name, and the store-time injectivity check (51) makes that iteration
                 the one writing the read cell exactly when it lies in the producer's loops. With
                 one term the position pins its symbol, so an iteration outside the loop names a
                 cell no iteration writes, which is the question [needs_range_guard] answers, as for
                 a pass-1 binding. With several, the read's symbols need not decompose a cell the
                 way the producer's loops do: [x[2u + v]] for [v] in 0..3 reads cell [2u + 2], which
                 the producer writes as [x[2s + t]] at [(u + 1, 0)], not at the [(u, 2)] the binding
                 replays -- a silent miscompute with one component, and with several the range guard
                 below would suppress a cell the component does write (gh-ocannl-1795). So a
                 multi-term match binds only where every call-site symbol's range lies within its
                 producer symbol's loop; otherwise the position is left to unit-coefficient solving,
                 which keeps a producer loop and guards the decomposition that holds. *)
              let within_producer_bounds () =
                List.for_all pterms ~f:(fun (c, ps) ->
                    match (call_range (call_symbol c), Map.find def_loop_ranges ps) with
                    | Some (lo, hi), Some (from_, to_) -> from_ <= to_ && from_ <= lo && hi <= to_
                    | _ -> false)
              in
              if
                (not (List.is_empty pterms))
                && List.for_all pterms ~f:unbound && distinct pcoeffs
                && List.equal Int.equal
                     (List.sort ~compare:Int.compare pcoeffs)
                     (List.sort ~compare:Int.compare ccoeffs)
                && (List.length pterms = 1 || within_producer_bounds ())
              then (
                List.iter pterms ~f:(fun (c, ps) ->
                    let cs = call_symbol c in
                    env := Map.set !env ~key:ps ~data:(Indexing.Iterator cs);
                    (* As for a pass-1 binding: in a multi-component replay the call-site symbol
                       ranges over the whole node, the producer's over its own loop, so the
                       component replays only where [cs] falls in that loop (Codex review of
                       gh-ocannl-1795's PR: [x[s + 1]] for [s] in 0..1, read at [x[t + 1]], wrote
                       cell 3 at [t = 2]), and a single component only where nothing proves the read
                       stays in it. *)
                    if needs_range_guard ps (Indexing.Iterator cs) then
                      range_guards :=
                        {
                          unit_coeff = 1;
                          rest = Indexing.Fixed_idx 0;
                          rhs = Indexing.Iterator cs;
                          bounds = symbol_range ps;
                        }
                        :: !range_guards);
                bound_pos.(i) <- true;
                true)
              else false
          | _ -> false
      in
      (* gh-133 Stage B: unit-coefficient solving -- after substituting already-bound symbols, if
         exactly one unbound producer symbol has coefficient ±1, bind it to the residual affine
         expression and emit a range guard. Other unbound symbols stay free; their producer loops
         are kept (and range-guarded indirectly via injectivity), guaranteeing exactly one matching
         iteration. *)
      let try_unit_solve i lhs_ind =
        if bound_pos.(i) then false
        else
          match lhs_ind with
          | Indexing.Affine { symbols; offset } -> (
              let terms = Indexing.coalesce_affine_terms symbols in
              let unbound =
                List.filter terms ~f:(fun (_, s) ->
                    (not (Set.mem facts.static_indices s)) && not (Map.mem !env s))
              in
              match List.filter unbound ~f:(fun (c, _) -> abs c = 1) with
              | [ (uc, us) ] -> (
                  let call_i = Indexing.Index_vec.get call_args i in
                  match canon call_i with
                  | None -> false
                  | Some (rterms, roff) -> (
                      (* us = uc * (rhs − offset − Σ_{other terms} c·s). uc = ±1 so uc⁻¹ = uc. Other
                         producer terms are left symbolic and resolved by [subst] (transitively). *)
                      let value_opt =
                        let ( let* ) x f = Option.bind x ~f in
                        let module C = Indexing.Checked.Int in
                        let* r_scaled =
                          List.map rterms ~f:(fun (rc, rs) ->
                              Option.map (C.mul uc rc) ~f:(fun c -> (c, rs)))
                          |> Option.all
                        in
                        let* neg_uc = C.neg uc in
                        let* o_scaled =
                          List.filter_map terms ~f:(fun (c, s) ->
                              if Indexing.equal_symbol s us then None
                              else Some (Option.map (C.mul neg_uc c) ~f:(fun c' -> (c', s))))
                          |> Option.all
                        in
                        let* diff = C.sub roff offset in
                        let* value_offset = C.mul uc diff in
                        Indexing.affine_opt ~symbols:(r_scaled @ o_scaled) ~offset:value_offset
                      in
                      match value_opt with
                      | None -> false
                      | Some value ->
                          env := Map.set !env ~key:us ~data:value;
                          (* Range guard [lo <= us <= hi] (emitted as [lo <= us < hi + 1]),
                             reformulated with NON-NEGATIVE operands so it is correct under unsigned
                             index precision (a negative [rhs - rest] would underflow): [rest :=
                             Σ_{s≠us} c·s + offset], [rhs := call index]. uc=+1 needs [rest + lo <=
                             rhs < rest + hi + 1]; uc=-1 needs [rhs + lo <= rest < rhs + hi + 1]. *)
                          let rest_axis =
                            Indexing.affine
                              ~symbols:
                                (List.filter terms ~f:(fun (_, s) ->
                                     not (Indexing.equal_symbol s us)))
                              ~offset
                          in
                          range_guards :=
                            {
                              unit_coeff = uc;
                              rest = rest_axis;
                              rhs = call_i;
                              bounds = symbol_range us;
                            }
                            :: !range_guards;
                          bound_pos.(i) <- true;
                          true))
              | _ -> false)
          | _ -> false
      in
      (* Run the Stage B binding rounds to a fixpoint, in pinning order (structural match before
         unit-coefficient solving). *)
      let progress = ref true in
      while !progress do
        progress := false;
        Indexing.Index_vec.iteri def_args_arr ~f:(fun i lhs_ind ->
            if (not bound_pos.(i)) && (try_structural_match i lhs_ind || try_unit_solve i lhs_ind)
            then progress := true)
      done;
      {
        def_args = def_args_arr;
        call_args;
        env = !env;
        bound_pos;
        range_guards = List.rev !range_guards;
      })

type guard_derivation =
  | Omitted_component
  | Component_guards of {
      eq_guards : (Indexing.axis_index * Indexing.axis_index) list;
      range_guards : range_guard list;
    }

(* Derive consistency (equality) guards for one component from its solved bindings, detect a
   disjoint component that never writes the read cell, and enforce the coverage-exempt fallback
   proof. Pure: reads [facts], [self.dims], and [solution]. *)
let derive_component_guards ~(facts : template_facts) ~(coverage_exempt : bool) ~(self : Tn.t)
    (solution : binding_solution) : (guard_derivation, instantiation_rejection) Result.t =
  let { def_args = def_args_arr; call_args; env; bound_pos; range_guards } = solution in
  let n = Indexing.Index_vec.length def_args_arr in
  (* gh-ocannl-1795: the disjointness test runs before the guard fold, so a position of an omitted
     component that would refuse cannot refuse the read site. The layouts agree (the gate above), so
     position [i] is the same coordinate on both sides and two different fixed values there are two
     different cells. A position resolving to a fixed value through a repeated symbol counts too. If
     every component is omitted, the read site is refused as [13] in assembly: no write reaches the
     cell it reads. *)
  let rec check_disjoint i =
    if i >= n then Ok false
    else if bound_pos.(i) then check_disjoint (i + 1)
    else
      match subst_index_fixpoint env (Indexing.Index_vec.get def_args_arr i) with
      | None -> Error Call_site_index_mismatch
      | Some (Indexing.Fixed_idx a) -> (
          match Indexing.Index_vec.get call_args i with
          | Indexing.Fixed_idx b when a <> b -> Ok true
          | _ -> check_disjoint (i + 1))
      | Some _ -> check_disjoint (i + 1)
  in
  let ( let* ) x f = Result.bind x ~f in
  let* omitted = if facts.literal_table then Ok false else check_disjoint 0 in
  if omitted then Ok Omitted_component
  else
    (* Remaining non-binding positions become consistency guards: [subst(producer_pos) = call_site].
       [Fixed_idx]/[Sub_axis] carry no symbol: a [Fixed_idx] position read at a symbolic index is
       guarded too, under a fallback proof ([fixed_guardable], gh-ocannl-1735); a static mismatch
       between two fixed cells omitted the component above, and a [Sub_axis] position equals its
       counterpart (the layout gate above). Guards are materialized at the [Set] node with the live
       (freshened) env. *)
    let depends_on_symbol = Indexing.mentions_nonstatic ~statics:facts.static_indices in
    (* gh-ocannl-1690: a coordinate of extent 1 has one cell, so a producer position [Fixed_idx 0]
       there addresses the same cell as every in-bounds symbolic call index -- typically a read
       through a one-iteration loop. The two forms are equal: no guard, no refusal. The extent is
       the COORDINATE's on both sides ([Affine.axis_extents]), not the axis's dim: after a
       [Sub_axis] run a component is a flattened index over the run's extent product, so
       [x[Sub_axis; t]] on dims [4; 1] reads four cells, and a [Fixed_idx 0] component there is a
       fixed-index guard's case ([fixed_guardable]). A [Fixed_idx] call index other than 0 would
       read out of bounds, and stays a mismatch. *)
    let unit_extent =
      lazy
        (let dims = Lazy.force self.Tn.dims in
         let def_ext = Affine.axis_extents ~dims def_args_arr
         and call_ext = Affine.axis_extents ~dims call_args in
         fun i -> i < Indexing.Dims.length dims && def_ext.(i) = 1 && call_ext.(i) = 1)
    in
    let same_unit_cell i (lhs_ind : Indexing.axis_index) (rhs_ind : Indexing.axis_index) =
      (match lhs_ind with Indexing.Fixed_idx 0 -> true | _ -> false)
      && (match rhs_ind with
        | Indexing.Iterator _ | Indexing.Affine _ -> true
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> false)
      && (Lazy.force unit_extent) i
    in
    (* gh-ocannl-1735: a producer position [Fixed_idx k] on a wider coordinate, read at a symbolic
       index, writes the read cell exactly when [k = index] -- the guard (index precision on the
       condition). Where it is false the component contributes nothing and the replay's shared local
       carries on, which is the materialized value only if that local is defined at the cell: a
       [Zero_out] of the node ([has_zero_init]) or the components together covering it
       ([union_covers], gh-ocannl-1795). Without either proof the position refuses as before -- it
       is not the guard's job to invent a value for a cell no write of the replay reaches. For a
       coverage-exempt node the shape is admitted here and the proof is asked once, of every guard,
       below (gh-ocannl-1897), so its refusal names the fallback rather than an index mismatch. *)
    let fixed_guardable (lhs_ind : Indexing.axis_index) (rhs_ind : Indexing.axis_index) =
      (match lhs_ind with Indexing.Fixed_idx _ -> true | _ -> false)
      && (match rhs_ind with
        | Indexing.Iterator _ | Indexing.Affine _ -> true
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> false)
      && (coverage_exempt || Lazy.force facts.fallback_defined)
    in
    let rec collect_eq_guards i acc =
      if i >= n then Ok (List.rev acc)
      else if bound_pos.(i) then collect_eq_guards (i + 1) acc
      else
        let lhs_ind = Indexing.Index_vec.get def_args_arr i in
        let rhs_ind = Indexing.Index_vec.get call_args i in
        match subst_index_fixpoint env lhs_ind with
        | None -> Error Call_site_index_mismatch
        | Some lhs' ->
            if Indexing.equal_axis_index lhs' rhs_ind || same_unit_cell i lhs_ind rhs_ind then
              collect_eq_guards (i + 1) acc
            else if depends_on_symbol lhs_ind || fixed_guardable lhs_ind rhs_ind then
              collect_eq_guards (i + 1) ((lhs_ind, rhs_ind) :: acc)
            else Error Call_site_index_mismatch
    in
    let* eq_guards = collect_eq_guards 0 [] in
    (* gh-ocannl-1897: where a guard is false the replay carries the shared local on, which is the
       materialized value only if some write defines it. For a node [decide_placements] decides, the
       coverage rule proves that of every cell the routine reads -- a node read where its writes do
       not reach owns a buffer instead -- so any guard is sound. A node that skipped the rule
       ([coverage_exempt]: declared virtual, or committed by an earlier routine of the lineage) has
       no such proof and no buffer to fall back to, so every guard on it -- equality from a repeated
       or unsolved symbol, range from a binding or a unit solve, fixed -- needs [fallback_defined]:
       without it the guard would read, at a cell no write reaches, the [0.] the replay invents
       ([needs_init]). Checked ahead of the init and after omission, so an omitted component still
       needs nothing. *)
    if
      coverage_exempt
      && (not (List.is_empty eq_guards && List.is_empty range_guards))
      && not (Lazy.force facts.fallback_defined)
    then Error Guard_fallback_unproven
    else Ok (Component_guards { eq_guards; range_guards })

type replayed_component = { body : t option; needs_init : bool }

(* Materialize equality and range guard conditions at a replayed [Set] node under the live
   (freshened) [env]. Index comparisons use index precision; an overflowing substitution declines
   with [Call_site_index_mismatch] and an overflowing range bound declines with
   [Guard_bound_overflow] rather than comparing against a wrapped host integer. *)
let materialize_guard_conds ~index_prec ~eq_guards ~range_guards env :
    (scalar_t list, instantiation_rejection) Result.t =
  let ( let* ) x f = Result.bind x ~f in
  let subst idx = Result.of_option (subst_index_fixpoint env idx) ~error:Call_site_index_mismatch in
  let exact opt = Result.of_option opt ~error:Guard_bound_overflow in
  (* gh-133 Stage A: consistency (equality) guards for repeated / covered single-symbol affine
     positions -- the substituted producer index must equal the call-site index. Indices are
     resolved with the live (freshened) env so kept-loop symbols match the loop body. Index
     comparison uses index precision (Cmpeq is homogeneous); the [Where] keeps value precision on
     its then/else arms. *)
  let* eq_conds =
    List.fold_result eq_guards ~init:[] ~f:(fun acc (lhs_ind, rhs_ind) ->
        let* lhs' = subst lhs_ind in
        Ok
          (Binop (Ops.Cmpeq, (Embed_index lhs', index_prec), (Embed_index rhs_ind, index_prec))
          :: acc))
    |> Result.map ~f:List.rev
  in
  (* gh-133 Stage B: range guards -- a unit-solved symbol's value must fall within its producer loop
     range [[lo, hi]] (emitted as [[lo, hi + 1)]). Compare [rest] and [rhs] without subtracting them
     (either can be negative after substitution); the loop's [lo] is added on the side that keeps
     every operand non-negative. uc=+1: [rest+lo <= rhs] & [rhs < rest+hi+1]; uc=-1: [rhs+lo <=
     rest] & [rest < rhs+hi+1] -- one canonical shape per role, a direct [Cmple] lower bound and a
     strict [Cmplt] upper bound. *)
  let add_offset (idx : Indexing.axis_index) d :
      (Indexing.axis_index, instantiation_rejection) Result.t =
    if d = 0 then Ok idx
    else
      match idx with
      | Indexing.Iterator s -> Ok (Indexing.affine ~symbols:[ (1, s) ] ~offset:d)
      | Indexing.Affine { symbols; offset } ->
          let* offset = exact (Indexing.Checked.Int.add offset d) in
          Ok (Indexing.affine ~symbols ~offset)
      | Indexing.Fixed_idx i ->
          let* i = exact (Indexing.Checked.Int.add i d) in
          Ok (Indexing.Fixed_idx i)
      | Indexing.Sub_axis | Indexing.Concat _ -> Ok idx
  in
  let cmp op a b = Binop (op, (Embed_index a, index_prec), (Embed_index b, index_prec)) in
  let le = cmp Ops.Cmple and lt = cmp Ops.Cmplt in
  let* range_conds =
    List.fold_result range_guards ~init:[]
      ~f:(fun acc { unit_coeff; rest = rest_axis; rhs = rhs_axis; bounds = lo, hi } ->
        let* rest = subst rest_axis in
        let* rhs = subst rhs_axis in
        let* end_ = exact (Indexing.Checked.Int.add hi 1) in
        let* lower, upper =
          if unit_coeff >= 0 then
            let* rest_lo = add_offset rest lo in
            let* rest_end = add_offset rest end_ in
            Ok (le rest_lo rhs, lt rhs rest_end)
          else
            let* rhs_lo = add_offset rhs lo in
            let* rhs_end = add_offset rhs end_ in
            Ok (le rhs_lo rest, lt rest rhs_end)
        in
        (* The scoped simplifier can make this pure 0/1 conjunction eager when the active index
           domain proves every comparison intermediate total. Otherwise retain short-circuit
           evaluation, including its bounded operation price. *)
        Ok (Binop (Ops.And, (lower, index_prec), (upper, index_prec)) :: acc))
    |> Result.map ~f:List.rev
  in
  Ok (eq_conds @ range_conds)

(* Replay one producer component into the scope [id]: elide env-bound loops and sibling stores,
   freshen kept loops via [fresh_symbol], substitute indices, and wrap [self]'s stores in the
   derived guards. *)
let replay_component ~(fresh_symbol : unit -> Indexing.symbol) ~(facts : template_facts) ~id
    ~(self : Tn.t) ~(def_args : Indexing.Index_vec.t option)
    ~(env : Indexing.axis_index Map.M(Indexing.Symbol).t)
    ~(eq_guards : (Indexing.axis_index * Indexing.axis_index) list)
    ~(range_guards : range_guard list) (def : t) :
    (replayed_component, instantiation_rejection) Result.t =
  let exception Replay_rejected of instantiation_rejection in
  let subst_exn env idx =
    match subst_index_fixpoint env idx with
    | Some idx -> idx
    | None -> raise @@ Replay_rejected Call_site_index_mismatch
  in
  (* Set when a guard is introduced but the producer emitted no [Zero_out]: an explicit init local
     is then prepended before the (possibly loop-nested) guarded updates. *)
  let needs_init = ref false in
  let rec loop env llc : t option =
    match llc with
    | Noop -> None
    | Seq _ ->
        let body = List.filter_map ~f:(loop env) @@ flat_lines [ llc ] in
        if List.is_empty body then None else Some (unflat_lines body)
    | For_loop { index; body; _ } when Map.mem env index -> loop env body
    | For_loop { from_; to_; _ } when to_ < from_ ->
        (* A dead loop replays zero times: drop it from the spliced body (review round 10) — it
           would otherwise RENDER in the consumer (renderers emit dead loops), and a merge read
           inside it would reference a parameter the consumer cannot declare. Mirrors the tracer's
           and the fan-in collector's dead-body skips. *)
        Some Noop
    | For_loop { index; from_; to_; body; axis } ->
        (* Freshen the binding. *)
        let fresh = fresh_symbol () in
        let env = Map.add_exn ~key:index ~data:(Indexing.Iterator fresh) env in
        Option.map ~f:(fun body : t -> For_loop { index = fresh; from_; to_; body; axis })
        @@ loop env body
    | Scan_loop _ ->
        (* gh-ocannl-696: a computation containing a scan never reaches storage
           ([check_and_store_virtual]'s [Non_virtual 148] on the scan itself), so this arm is a
           consumption-time backstop with the same verdict, never a silent drop: the filter cannot
           keep a scan without re-minting its carried locals per replay, and dropping one that feeds
           the value through a scope local would return the pre-scan value. Its own tag, not 148's:
           the provenance is what says which phase spoke, so should the store-time refusal ever
           lapse, a node refused here reads as a consumption-time refusal (gh-ocannl-1015). *)
        raise @@ Replay_rejected Scan_at_inline
    | Zero_out tn when Tn.equal tn self -> Some (Set_local (id, Constant 0.0))
    | Set { tn; idcs; llsc; debug = _ } when Tn.equal tn self ->
        assert ([%equal: Indexing.Index_vec.t option] (Some idcs) def_args);
        let inlined = loop_scalar env llsc in
        let value_prec = Lazy.force self.Tn.storage_prec in
        let index_prec = Ops.index_prec () in
        let conds =
          match materialize_guard_conds ~index_prec ~eq_guards ~range_guards env with
          | Ok conds -> conds
          | Error rej -> raise @@ Replay_rejected rej
        in
        (* Off-condition reads fall back to [Get_local id] -- the init local emitted by the
           producer's [Zero_out] ([has_zero_init]) or, when absent, the explicit init prepended in
           assembly. That init is overwritten at every cell the read reaches by the write the guard
           selects -- injectivity makes it exactly one iteration's -- because something proved every
           such cell written: the coverage rule for a node [decide_placements] decides,
           [fallback_defined] for a coverage-exempt one (the check after the guard fold), and for a
           fixed-index guard on any node [fixed_guardable]. *)
        if (not (List.is_empty conds)) && not facts.has_zero_init then needs_init := true;
        (* task-9658aac9: the then-arm [acc] structurally contains the producer read at the
           unit-solved index, so for a non-matching kept-loop iteration that index (hence the flat
           offset) can be out of range. A read in the arm's EXPRESSION is safe: every backend lowers
           [Where] to a C/CUDA/Metal ternary that short-circuits, so arithmetic execution never
           dereferences the discarded then-branch -- the cc backend's branchless value selects
           (gh-ocannl-1622) never take these index-only conditions ([speculable_select]). The one
           path that would dereference it unconditionally is debug value-logging, which is made safe
           by [C_syntax.debug_float]'s [Where] arm gating each branch read on its (negated)
           condition. Full structural soundness -- index clamping or an IR branch so the discarded
           read is never even constructed -- is deferred until an eager/predicated backend that
           evaluates both [Where] arms actually lands.

           A read inside a [Local_scope] of the arm is protected too: codegen emits the scope's body
           under the [Where]'s condition ([C_syntax.pp_local_defs], gh-ocannl-2145), where it once
           ran ahead of the statement for every iteration the guard rejects (gh-ocannl-2077: a
           producer reading a virtual reduction, replayed past its writes, read its input megabytes
           outside the node). *)
        let guarded =
          List.fold conds ~init:inlined ~f:(fun acc cond ->
              Ternop (Ops.Where, (cond, index_prec), (acc, value_prec), (Get_local id, value_prec)))
        in
        Some (Set_local (id, guarded))
    | Set_from_vec { tn; idcs; length = _; vec_unop = _; arg = _; debug = _ } when Tn.equal tn self
      ->
        assert ([%equal: Indexing.Index_vec.t option] (Some idcs) def_args);
        (* Unreachable since gh-509 task 4: computations containing a [Set_from_vec] setter of this
           node are diverted to [instantiate_lane_extract] before the generic path. *)
        raise @@ Replay_rejected Vector_setter_unsupported
    | Zero_out _ -> None
    | Set _ -> None
    | Set_from_vec _ -> None
    | Set_local (id, llsc) -> Some (Set_local (id, loop_scalar env llsc))
    | Declare_local _ -> None
    | Comment _ -> Some llc
    | Staged_compilation _ -> Some llc
    (* Unreachable: [check_and_store_virtual] rejects computations containing barriers, cooperative
       tile statements, guarded statements, and (gh-466) dynamic scatters. *)
    | If _ | Workgroup_barrier | Tile_mma _ | Set_dynamic _ -> assert false
  and loop_read env (r : read) : read =
    match r with
    | Read_get (tn, indices) when Tn.equal tn self ->
        assert ([%equal: Indexing.Index_vec.t option] (Some indices) def_args);
        Read_local id
    | _ ->
        map_read_children
          ~stmt:(fun body -> Option.value_exn ~here:[%here] @@ loop env body)
          ~scalar:(loop_scalar env) ~read:(loop_read env) ~idx:(subst_exn env) r
  and loop_scalar env llsc : scalar_t =
    match llsc with
    | Get (tn, indices) when Tn.equal tn self ->
        assert ([%equal: Indexing.Index_vec.t option] (Some indices) def_args);
        Get_local id
    | _ ->
        (* gh-ocannl-2052: the map freshens nested scopes left to right, in program order. *)
        map_scalar_children
          ~stmt:(fun body -> Option.value_exn ~here:[%here] @@ loop env body)
          ~scalar:(loop_scalar env) ~read:(loop_read env) ~idx:(subst_exn env) llsc
  in
  try
    match loop env def with
    | Some body -> Ok { body = Some body; needs_init = !needs_init }
    | None -> Ok { body = None; needs_init = false }
  with Replay_rejected rej -> Error rej

type component_outcome =
  | Component_omitted
  | Component_replayed of {
      position : int;
      has_def_args : bool;
      opening : bool option;
      body : t option;
      needs_init : bool;
    }

(* Assemble oldest-first per-component replay outcomes into the final {!instantiation}: refuse
   uninitialized accumulation on a coverage-exempt node, refuse an empty replay, prepend one shared
   zero-init local when guarded updates lack a [Zero_out], and collect the active component
   positions. Pure. *)
let assemble_instantiation ~(coverage_exempt : bool) ~id (facts : template_facts)
    (outcomes : component_outcome list) : (instantiation, instantiation_rejection) Result.t =
  let first_opening =
    List.find_map outcomes ~f:(function
      | Component_replayed { opening; _ } -> opening
      | Component_omitted -> None)
  in
  (* gh-ocannl-1954: no guard is left to ask about, but a coverage-exempt node's first replayed
     access may still read the cell's entry value, which is nothing the replay holds: no init is
     prepended without a guard, so the read was an undeclared local and a backend compile failure. A
     [Zero_out] defines it, and so does a store opening the replay. *)
  if coverage_exempt && (not facts.has_zero_init) && Option.value ~default:false first_opening then
    Error Accumulation_without_init
  else
    let body =
      List.filter_map outcomes ~f:(function
        | Component_replayed { body; _ } -> body
        | Component_omitted -> None)
    in
    let omitted_any =
      List.exists outcomes ~f:(function Component_omitted -> true | Component_replayed _ -> false)
    in
    if List.is_empty body && omitted_any then Error Call_site_index_mismatch
    else if List.is_empty body then Error Empty_inlined_body
    else
      let global_needs_init =
        List.exists outcomes ~f:(function
          | Component_replayed { needs_init; _ } -> needs_init
          | Component_omitted -> false)
      in
      let active =
        List.fold outcomes
          ~init:(Set.empty (module Int))
          ~f:(fun acc -> function
            | Component_replayed { position; has_def_args = true; body = Some _; _ } ->
                Set.add acc position
            | _ -> acc)
      in
      (* Prepend a single init local when any component computation has guards but the producer has
         no [Zero_out] to supply the initial value. For multi-computation nodes (Block/Concat) this
         emits exactly one reset rather than one per component, so each component's guarded update
         sees the preceding component's value via [Get_local id] rather than 0. *)
      let body =
        if global_needs_init && not facts.has_zero_init then Set_local (id, Constant 0.0) :: body
        else body
      in
      Ok { body = unflat_lines body; counter = None; active }

let instantiate_computations ~(fresh_symbol : unit -> Indexing.symbol)
    ~(placements : Tn.Placements.open_) ~(call_range : Indexing.symbol -> (int * int) option)
    ~(coverage_exempt : bool) ~id (self : Tn.t)
    (computations : (Indexing.Index_vec.t option * t) list)
    (static_indices : Indexing.static_symbol list) (call_args : Indexing.Index_vec.t) :
    (instantiation, string) Result.t =
  let exception Non_virtual of string in
  (* Mint every Consumption rejection code in one place inside [instantiate_computations] so
     [provenance_tag_inventory] attributes the phase cleanly and no code is minted in two
     functions. *)
  let reject = function
    | Call_site_index_mismatch -> raise @@ Non_virtual "13:call-site-index-mismatch"
    | Empty_inlined_body -> raise @@ Non_virtual "14:empty-inlined-body"
    | Vector_setter_unsupported -> raise @@ Non_virtual "140:vector-setter-unsupported"
    | Lane_extract_layout -> raise @@ Non_virtual "145:lane-extract-layout"
    | Lane_extract_counter -> raise @@ Non_virtual "146:lane-extract-counter"
    | Scan_at_inline -> raise @@ Non_virtual "149:scan-at-inline"
    | Guard_fallback_unproven -> raise @@ Non_virtual "157:guard-fallback-unproven"
    | Accumulation_without_init -> raise @@ Non_virtual "158:accumulation-without-init"
    | Guard_bound_overflow -> raise @@ Non_virtual "166:guard-bound-overflow"
  in
  let ( let* ) x f = Result.bind x ~f in
  let static_indices = Indexing.statics_set static_indices in
  let result =
    match find_set_from_vec_def ~self computations with
    | Some def -> instantiate_lane_extract ~placements ~static_indices ~id ~self call_args def
    | None ->
        let facts = collect_template_facts ~coverage_exempt ~self ~static_indices computations in
        let n_comps = List.length computations in
        (* Replay components newest first (matching [computations]' storage order and preserving
           freshened symbol numbering), consing outcomes into oldest-first order for assembly. *)
        let rec instantiate_components idx acc = function
          | [] -> Ok acc
          | (def_args, def) :: rest ->
              let* solution =
                solve_component_bindings ~facts ~coverage_exempt ~call_range ~self def_args def
                  call_args
              in
              let* derived = derive_component_guards ~facts ~coverage_exempt ~self solution in
              let* outcome =
                match derived with
                | Omitted_component -> Ok Component_omitted
                | Component_guards { eq_guards; range_guards } ->
                    let opening = List.hd (self_accesses ~self def) in
                    let* { body; needs_init } =
                      replay_component ~fresh_symbol ~facts ~id ~self ~def_args ~env:solution.env
                        ~eq_guards ~range_guards def
                    in
                    Ok
                      (Component_replayed
                         {
                           position = n_comps - 1 - idx;
                           has_def_args = Option.is_some def_args;
                           opening;
                           body;
                           needs_init;
                         })
              in
              instantiate_components (idx + 1) (outcome :: acc) rest
        in
        let* outcomes = instantiate_components 0 [] computations in
        assemble_instantiation ~coverage_exempt ~id facts outcomes
  in
  try match result with Ok inst -> Ok inst | Error rej -> reject rej
  with Non_virtual i -> Error i

(* The commitment a kept lane-extract body needs ([instantiate_computations]): its counter is read
   at a runtime-computed block index, which recomputation cannot serve. The instantiation refused a
   counter already committed virtual, so this commitment does not collide. *)
let pin_lane_extract_counter counter placements =
  Option.fold counter ~init:placements ~f:(fun placements ctr ->
      Tn.Placements.update placements ctr Never_virtual (Site "146:lane-extract-counter"))

let%track7_sexp inline_computation ~fresh_symbol ?on_inherited_unservable ~call_range ~id
    ~inherited_merge_tainted ~inherited_tns ~written_here (optim_ctx : optimize_ctx) (tn : Tn.t)
    (static_indices : Indexing.static_symbol list) (call_args : Indexing.Index_vec.t) :
    (t * Set.M(Int).t) option * optimize_ctx =
  let computations =
    Map.find optim_ctx.computations tn
    |> Option.value_or_thunk ~default:(fun () ->
        raise
        @@ Utils.User_error (missing_computation_rejection optim_ctx.placements ~written_here tn))
  in
  (* Review round 2 of the gh-610/611 PR: a computation INHERITED from an earlier routine of the
     lineage that reads a merge buffer must not be consumed here — merge-buffer contents are
     transient to the routine receiving the transfer, and this routine declaring the SAME merge
     source does not rescue the splice: the deferred read would observe this routine's transfer, not
     the one it was written against. Detection is at consumption time because only the entry-time
     snapshot (taken in [virtual_llc]) can tell inherited components from ones stored during this
     routine's own walk; a post-hoc scan of the final code cannot. *)
  if Hash_set.mem inherited_merge_tainted tn then
    raise @@ Utils.User_error (cross_routine_merge_splice_rejection tn);
  (* gh-ocannl-1897: a node already committed virtual when the routine started -- declared, or by an
     earlier routine of the lineage -- skipped [decide_placements]' coverage rule, so the inliner
     must prove its guards' fallback itself. During the walk nothing else is [Virtual]: this
     routine's own commitments come at cleanup, and sibling compiles fork the lineage. An inherited
     node is one of these or was judged by that rule here (no local write covers its reads, so it
     owns a buffer and no read of it is inlined), so [inherited_tns] adds nothing. *)
  let coverage_exempt = Tn.Placements.known_virtual optim_ctx.placements tn in
  match
    instantiate_computations ~fresh_symbol ~placements:optim_ctx.placements ~call_range
      ~coverage_exempt ~id tn computations static_indices call_args
  with
  | Ok { body; counter; active } ->
      ( Some (body, active),
        { optim_ctx with placements = pin_lane_extract_counter counter optim_ctx.placements } )
  | Error i ->
      (* Review round 11: an INHERITED computation has no materialization fallback — the deferring
         routine already dropped the setters from its schedule, so committing [Never_virtual] here
         would either conflict with the lineage's [Virtual] commitment (a cryptic
         provenance-collision error) or commit the consumer to a buffer no routine writes. Fail
         actionably instead. gh-ocannl-1551: a capture walk, which cannot tell whether the read
         executes, passes [on_inherited_unservable] to record the refusal instead; the read then
         stays a buffer read and nothing is committed. *)
      if Hash_set.mem inherited_tns tn then (
        match on_inherited_unservable with
        | None -> raise (Utils.User_error (inherited_uninlinable_rejection tn ~code:i))
        | Some record ->
            record i;
            (None, optim_ctx))
      else if Tn.Placements.known_virtual optim_ctx.placements tn then
        (* Declared virtual: no materialization to decline to either ([Never_virtual] over [Virtual]
           is the placement table's "already virtual" collision). *)
        raise (Utils.User_error (declared_uninlinable_rejection tn ~code:i))
      else (None, place optim_ctx tn Never_virtual (Site i))

(* Unspecialized [Local] scratch-buffer dependency walk, matching [Context.observability]
   ([arrayjit/lib/context.ml]), which walks every arm via [replay_facts] / [collect_replay_facts].
   Keeping [Local] scratch-buffer detection on this exact same walk ensures an undecided observable
   output that [Context.observability] would classify as [Unobservable_local] materializes here
   rather than staying virtual and failing a subsequent [Context.to_host] read. *)
let replay_reads_local_buffer plc computations ~self components =
  let seen = Hash_set.create (module Tnode) in
  let rec reads_local tn =
    Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.Local
    || (not (Tn.Placements.known_non_virtual plc tn))
       && (not (Hash_set.mem seen tn))
       &&
       (Hash_set.add seen tn;
        Option.exists (Map.find computations tn) ~f:(components_read_local ~self:tn))
  and components_read_local ~self components =
    let scope_retracts tn = (not (Tn.equal tn self)) && scope_retracts_to_buffer plc tn in
    List.exists components ~f:(fun (_, code) ->
        let facts = collect_replay_facts ~scope_retracts ~self code in
        Set.exists facts.replay_reads ~f:reads_local)
  in
  Hash_set.add seen self;
  components_read_local ~self components

(* gh-ocannl-2551: unbound routine-level [Declare_local] requirements of replaying [self]'s stored
   [components]. At each retained read [(dep, idcs_opt, read_loops, site_bound)], when static
   indices and [decide_where] are available we specialize [dep] at [idcs_opt] through
   [instantiate_computations] and dead-arm / dead-gate elision (matching [close_replay_scalar]) so
   components or [Where] arms that cannot execute at the retained read's indices do not pollute
   [free_locals]; lexical binders in scope at the read site (e.g. a sibling [Local_scope],
   gh-ocannl-2258) satisfy matching free locals of [dep]. *)
let replay_free_locals ?(static_indices = [])
    ?(decide_where :
       (loops:(Indexing.symbol * (int * int)) list -> scalar_arg -> bool option) option) plc
    computations ~self components : Set.M(Scope_id).t =
  let empty_locals = Set.empty (module Scope_id) in
  let memo = Hashtbl.create (module Tnode) in
  let fresh_counter = ref (-100000) in
  let fresh_symbol () =
    Int.decr fresh_counter;
    Indexing.Symbol !fresh_counter
  in
  let fresh_scope tn =
    Int.decr fresh_counter;
    { tn; scope_id = !fresh_counter }
  in
  let elide_proc ~decide_where ~loops (code : t) : t =
    elide_operands_walk ~drop_dead_loops:true ~strip_projections:true ~only_local_stmts:true
      ~extend:(fun loops index ~from_ ~to_ -> (index, (from_, to_)) :: loops)
      ~decided:(fun loops arg -> decide_where ~loops arg)
      ~init:loops code
  in
  (* Track active [Set] component indices per node (mirroring [close_replay_scalar]'s
     [replay_stack]) so disjoint cell chains like [a[1,i] -> b[i] -> a[0,i]] are traversed fully
     rather than stopping at the second visit to [a], while [unspec_visiting] guards unspecialized
     fallback walks. *)
  let rec deps_of_unspecialized visiting unspec_visiting tn =
    if Tn.Placements.known_non_virtual plc tn then (empty_locals, false)
    else if Set.mem unspec_visiting tn then (empty_locals, true)
    else
      let prev_active = Map.find visiting tn |> Option.value ~default:(Set.empty (module Int)) in
      match (Set.is_empty prev_active, Hashtbl.find memo tn) with
      | true, Some fl -> (fl, false)
      | _ -> (
          match Map.find computations tn with
          | None -> (empty_locals, false)
          | Some comps ->
              let fl, hit_cycle =
                deps_of_components visiting (Set.add unspec_visiting tn) ~skip_indices:prev_active
                  ~self:tn comps
              in
              if Set.is_empty prev_active && not hit_cycle then Hashtbl.set memo ~key:tn ~data:fl;
              (fl, hit_cycle))
  and deps_of_read visiting unspec_visiting dep idcs_opt read_loops =
    if Tn.Placements.known_non_virtual plc dep then (empty_locals, false)
    else
      match (idcs_opt, decide_where, Map.find computations dep) with
      | Some call_args, Some decide_where, Some comps -> (
          let call_range s = List.Assoc.find read_loops s ~equal:Indexing.equal_symbol in
          let id = fresh_scope dep in
          match
            instantiate_computations ~fresh_symbol ~placements:plc ~call_range ~coverage_exempt:true
              ~id dep comps static_indices call_args
          with
          | Ok { body = inst_body; counter = _; active } ->
              let prev_active =
                Map.find visiting dep |> Option.value ~default:(Set.empty (module Int))
              in
              if not (Set.are_disjoint prev_active active) then (empty_locals, true)
              else
                let visiting' = Map.set visiting ~key:dep ~data:(Set.union prev_active active) in
                let elided = elide_proc ~decide_where ~loops:read_loops inst_body in
                deps_of_code visiting' unspec_visiting ~self:dep
                  ~init_bound:(Set.singleton (module Scope_id) id)
                  ~init_loops:read_loops elided
          | Error _ -> deps_of_unspecialized visiting unspec_visiting dep)
      | _ -> deps_of_unspecialized visiting unspec_visiting dep
  and deps_of_code visiting unspec_visiting ~self ?init_bound ?init_loops code =
    let scope_retracts tn = (not (Tn.equal tn self)) && scope_retracts_to_buffer plc tn in
    let own_free, reads =
      computation_free_locals_and_reads ~scope_retracts ?decide_where ?init_bound ?init_loops ~self
        code
    in
    List.fold reads ~init:(own_free, false)
      ~f:(fun (free_acc, cycle_acc) (dep, idcs_opt, read_loops, site_bound) ->
        let dep_free, dep_cycle = deps_of_read visiting unspec_visiting dep idcs_opt read_loops in
        let remaining = Set.diff dep_free site_bound in
        (Set.union free_acc remaining, cycle_acc || dep_cycle))
  and deps_of_components visiting unspec_visiting ?(skip_indices = Set.empty (module Int)) ~self
      components =
    let ordered = List.rev components in
    List.foldi ordered ~init:(empty_locals, false)
      ~f:(fun idx (free_acc, cycle_acc) (def_args, code) ->
        if Option.is_some def_args && Set.mem skip_indices idx then (free_acc, true)
        else
          let visiting' =
            if Option.is_some def_args then
              let prev = Map.find visiting self |> Option.value ~default:(Set.empty (module Int)) in
              Map.set visiting ~key:self ~data:(Set.add prev idx)
            else visiting
          in
          let fl, cyc = deps_of_code visiting' unspec_visiting ~self code in
          (Set.union free_acc fl, cycle_acc || cyc))
  in
  fst (deps_of_components (Map.empty (module Tnode)) (Set.empty (module Tnode)) ~self components)

let replay_reads_local ?static_indices ?decide_where plc computations ~self components =
  replay_reads_local_buffer plc computations ~self components
  || not
       (Set.is_empty
          (replay_free_locals ?static_indices ?decide_where plc computations ~self components))

let observable_replay_reads_local ?static_indices ?decide_where plc computations self components =
  Tn.Placements.is_observed_open plc self
  && (not (Tn.Placements.known_virtual plc self))
  && replay_reads_local ?static_indices ?decide_where plc computations ~self components

let materialize_observable_readers ~stores ~static_indices (optim_ctx : optimize_ctx)
    (traced_store : traced_store) : Tn.t list * optimize_ctx =
  let { placements = plc; computations; _ } = optim_ctx in
  let decide_where = where_condition_decided static_indices in
  (* A later use site can refuse a producer whose scope an earlier reader already captured. Classify
     every undecided observable reader against the same incoming placements so traversal order
     cannot affect the verdict. *)
  let readers =
    Map.fold traced_store ~init:[] ~f:(fun ~key:tn ~data:traced readers ->
        if
          Tn.Placements.is_observed_open plc tn
          && stores tn
          && (traced.has_assignment || traced.zeroed_out)
          && (not (Tn.Placements.known_non_virtual plc tn))
          && Option.exists (Map.find computations tn)
               ~f:(observable_replay_reads_local ~static_indices ~decide_where plc computations tn)
        then tn :: readers
        else readers)
  in
  (* gh-ocannl-2551: check committed-virtual observable outputs against the planned persistent
     placements ([readers] receive [On_device] buffers, which they own as observable outputs, so
     fission does not promote an unresolved placement and replace the verdict that preserves their
     earlier captures) before issuing refusals, so a committed-virtual reader whose retained
     dependency is itself observable and planned to materialize is not falsely refused; any
     committed-virtual observable output whose closed replay still has an unbound routine-level
     [Declare_local] fails in the producing routine ([19:declare-local]) so [Context.observability]
     cannot misclassify it as recomputable (gh-ocannl-777). *)
  let planned_plc =
    List.fold readers ~init:plc ~f:(fun plc tn ->
        Tn.Placements.update plc tn On_device Tn.Observed_reader_reads_local)
  in
  let incompatible_virtuals =
    Map.fold traced_store ~init:[] ~f:(fun ~key:tn ~data:traced acc ->
        if
          Tn.Placements.is_observed_open plc tn
          && stores tn
          && (traced.has_assignment || traced.zeroed_out)
        then
          match (Tn.Placements.get plc tn, Map.find computations tn) with
          | Some (Virtual, decided_by), Some comps ->
              let free_locals =
                replay_free_locals ~static_indices ~decide_where planned_plc computations ~self:tn
                  comps
              in
              if not (Set.is_empty free_locals) then (tn, decided_by) :: acc else acc
          | _ -> acc
        else acc)
  in
  (match List.sort incompatible_virtuals ~compare:(fun (a, _) (b, _) -> Tn.compare a b) with
  | (tn, decided_by) :: _ ->
      raise
        (Utils.User_error (virtual_unstorable_rejection tn ~decided_by ~code:"19:declare-local"))
  | [] -> ());
  (readers, { optim_ctx with placements = planned_plc })

(* gh-509 task 4: packed-uniform ([Set_from_vec]) producers are stored RAW -- without the phase-1
   rewriting that inlines virtual providers into the argument -- so that [inline_computation]'s
   lane-extract builder sees the argument as a plain [Get] of the counter tensor (which it turns
   into a dynamically-indexed read of block [flat / lanes]). The stored computation of such a node
   is consumed exclusively by the lane-extract builder, so skipping the rewrite loses nothing; the
   phase-2 emitted statement (used when the node stays materialized) is rewritten as before. *)
let proc_contains_set_from_vec tn (c : t) =
  fold_statement_positions ~init:false c ~statement:(fun _ found stmt ->
      if found then Access_fold.Prune true
      else
        match stmt with
        | Set_from_vec { tn = tn2; _ } when Tn.equal tn tn2 -> Prune true
        | _ -> Continue false)

(** gh-ocannl-734: a dynamic-gather table that is already committed [Virtual] is unsatisfiable — the
    gather index is only known at runtime, so recomputation cannot serve the read, while a [Virtual]
    node owns no buffer to load from. Both [Get_dynamic] arms of the virtualization pipeline report
    it with this message instead of letting [Tn.Placements.update] answer with a bare provenance
    collision ("update 152:cleanup-dropped-set -> 17:surviving-read for ... is already virtual"),
    which named neither the node's two readings nor anything the author could act on.

    The situation is out of contract for the ordinary pipeline — [Assignments] lowering builds no
    [Get_dynamic], and the one the pipeline does produce comes from [rewrite_one_hot_reductions],
    which runs after both arms — so it is reached only from hand-built IR through [optimize] /
    [Ll_test], which is a supported input class for the analysis probes. *)
let virtualized_gather_table_rejection (tn : Tn.t) ~(decided_by : string) : string =
  Stdlib.Format.asprintf
    "the program reads %a as a dynamic-gather table (Get_dynamic), but %a is virtual in this \
     routine (%s). A dynamically-indexed read cannot be served by inlining -- the gathered row is \
     only known at runtime, so there is no computation to replay at the read site -- while a \
     virtual node has no buffer to load from, so the two readings cannot both hold. %s For \
     hand-built IR, Ll_test's ~materialized also works in place of a virtual request. An undecided \
     table is materialized automatically."
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn) decided_by
    materialize_remedy

module For_low_level = struct
  type nonrec instantiation = instantiation = {
    body : t;
    counter : Tn.t option;
    active : Set.M(Int).t;
  }

  let instantiate_computations = instantiate_computations
  let pin_lane_extract_counter = pin_lane_extract_counter
  let inline_computation = inline_computation
  let observable_replay_reads_local = observable_replay_reads_local
  let materialize_observable_readers = materialize_observable_readers
  let proc_contains_set_from_vec = proc_contains_set_from_vec
  let virtualized_gather_table_rejection = virtualized_gather_table_rejection
end
