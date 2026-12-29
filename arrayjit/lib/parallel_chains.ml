(** The race-freedom argument behind [Schedule.default_gpu] (contract in schedule.mli). Thread
    identity after annotation is the tuple of annotated-loop index values; per kernel:

    - A written node's every write vector contains each of its nest's chosen parallel symbols as a
      plain [Iterator] component, so equal components imply the same thread (injectivity) — and
      [Split]'s [factor*i_o + i_i] substitution preserves injectivity because [i_i < factor].
    - All accesses to a written node agree on every component that mentions a parallel symbol, so
      reads only ever hit the reading thread's own elements.
    - Cross-nest pairs over a written node (producer/consumer, WAW, WAR) must be {e aligned} (as the
      interface defines it), judged per dependency component: the nests transitively linked by such
      pairs. Aligned, each thread touches only its own elements in both nests, and a thread's writes
      are visible to its own later reads by program order, so values match the serial execution; the
      identical geometry emitted for the component's trimmed chains maps a hardware thread to the
      same chain-index tuple in every member nest. Statically-unknown ([Get_dynamic]) accesses never
      align. If no common trim depth >= 1 aligns every pair of the component, the analysis bails.
      Bare statements (outside every nest, executed unconditionally by every thread) have no
      parallel symbols, so a bare access to a nest-written node bails by the same rule.
      Non-materialized (routine-local) scratch is per-thread, hence exempt when its writes mention
      no parallel symbols (each thread writes its whole private copy); otherwise it needs alignment
      like a materialized node (each thread reads back exactly the slice of its private copy that it
      wrote).
    - Whole-node [Zero_out] of a materialized node, barriers, opaque [Staged_compilation],
      pre-existing hardware annotations, and materialized writes outside every nest all bail. *)

open Base
module Tn = Tnode

(* Order node groups by their first access so a witness names the same node across builds. Preserve
   each group's reverse traversal order for the callers that already reverse it. *)
let accesses_by_node accesses ~node =
  let by_tn = Hashtbl.create (module Int) in
  let keys =
    List.filter_map accesses ~f:(fun access ->
        let uid = (node access).Tn.uid in
        let first = not (Hashtbl.mem by_tn uid) in
        Hashtbl.add_multi by_tn ~key:uid ~data:access;
        Option.some_if first uid)
  in
  List.map keys ~f:(Hashtbl.find_exn by_tn)

type access = {
  a_tn : Tn.t;
  a_idcs : Indexing.Index_vec.t;
  a_write : bool;
  a_dyn_axis : int option;
      (** The data-dependent component of a dynamic access ([Set_dynamic]/[Get_dynamic]'s
          [dyn_axis]; [a_idcs] holds a placeholder there), [None] for a static access — affine
          queries must treat that component as opaque ({!query_view}). *)
  a_vec : int option;
      (** [Set_from_vec]'s run length: [a_idcs] is the base of a run of that many flat cells, not a
          single cell — affine queries must treat the run as opaque ({!query_view}). *)
  a_val_syms : Indexing.symbol list;
      (** Writes only: loop symbols the written value depends on syntactically (index symbols of rhs
          reads, embedded indices, dynamic-index sub-expressions). Direct dependence only — a chain
          through another scratch node is not tracked. *)
}

exception Bail

(* Collects accesses of tensor nodes (not scalar scope-locals) in [llc]. Raises [Bail] on opaque or
   clearly unschedulable constructs. [depth] counts enclosing [Local_scope] bodies: materialized
   writes there are invisible to [validate_parallel]'s coverage check, so bail. *)
let scan_accesses plc ~local_syms (llc : Low_level.t) : access list =
  let open Low_level in
  let acc = ref [] in
  let add ~write ?dyn_axis ?vec ?(val_syms = []) tn idcs =
    acc :=
      {
        a_tn = tn;
        a_idcs = idcs;
        a_write = write;
        a_dyn_axis = dyn_axis;
        a_vec = vec;
        a_val_syms = val_syms;
      }
      :: !acc
  in
  (* Symbols the value of a setter depends on, syntactically; scope-locals resolve through the
     whole-kernel [local_syms] (a local may be assigned in another top-level statement). *)
  let scalar_syms = Low_level.scalar_value_syms ~locals:local_syms in
  let rec code ~depth () llc =
    (match classify_statement llc with
    (* Already-scheduled cooperative code: the default annotator leaves it alone. *)
    | Opaque_effect | Sync_effect | Cooperative_write _ -> raise Bail
    | Zero_write tn ->
        (* Zeroing per-thread scratch is safe: each thread zeroes its own copy. *)
        if Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device then raise Bail
    | Structural -> (
        match llc with
        | For_loop { axis; _ } when not (equal_axis_type axis Serial) -> raise Bail
        | _ -> ())
    | Indexed_write (tn, _) | Dynamic_write tn -> (
        if depth > 0 && Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device then
          raise Bail;
        match llc with
        | Set { idcs; llsc; _ } -> add ~write:true ~val_syms:(scalar_syms llsc) tn idcs
        | Set_dynamic { idcs; dyn_axis; dyn_value = v, _; llsc; _ } ->
            (* gh-466: the scatter's effective write index is not statically known. Registering it
               with its [~dyn_axis] makes the cross-nest alignment reject it, and the per-nest
               hazard analysis mask the dynamic component from the affine queries ([query_view]) —
               the deterministic no-atomics invariant: loops driving the dynamic index are never
               forced equal across threads, so they stay serial, while statically-pinning components
               (gh-484 task 2: the per-block partials row of [Split_reduce], the embedding-dim
               column) may parallelize. *)
            add ~write:true ~dyn_axis ~val_syms:(scalar_syms v @ scalar_syms llsc) tn idcs
        | Set_from_vec { idcs; length; arg = a, _; _ } ->
            add ~write:true ~vec:length ~val_syms:(scalar_syms a) tn idcs
        | _ -> raise Bail)
    | Benign | Local_write | Local_decl | Guard | Scan -> ());
    (* gh-ocannl-696: a [Scan_loop]'s own index is never a retype target (it is not a [For_loop]),
       and its body's accesses are registered like any serial loop's, so an ENCLOSING loop whose
       iterations the accesses prove independent keeps its hardware mapping -- the carried state is
       per-iteration scratch of that loop. *)
    fold_stmt_children ~stmt:(code ~depth) ~scalar:(scalar ~depth) ~init:() llc
  and scalar ~depth () (llsc : scalar_t) =
    match llsc with
    | Local_scope { body; _ } -> code ~depth:(depth + 1) () body
    | _ ->
        (match direct_read llsc with
        | Some (tn, idcs, Read_site.Static _) -> add ~write:false tn idcs
        | Some (tn, idcs, Read_site.Gather { dyn_axis; _ }) -> add ~write:false ~dyn_axis tn idcs
        | None -> ());
        fold_scalar_children ~stmt:(code ~depth) ~scalar:(scalar ~depth) ~init:() llsc
  in
  code ~depth:0 () llc;
  !acc

type nest_info = {
  n_loops : Low_level.t;  (** The nest statement itself ([For_loop] possibly under [If]). *)
  n_accesses : access list;
}

(* A loop nest: a [For_loop], possibly under [If]s. The nest's loops are its statement spine, here
   and in {!path_loops}: a loop in a condition's scope is a scalar's per-thread computation, never
   retyped (pinned in schedule_condition_walkers). *)
let rec is_nest : Low_level.t -> bool = function
  | For_loop _ -> true
  | If { body; _ } -> is_nest body
  | _ -> false

(* Top-level statements of the kernel: [For_loop] (possibly [If]-wrapped) statements become nests;
   everything else contributes to the "bare" pseudo-nest (executed unconditionally by every thread
   of the launch). *)
let split_nests plc (llc : Low_level.t) : nest_info list * access list =
  let open Low_level in
  let stmts = flat_lines [ llc ] in
  let local_syms = Low_level.scope_value_syms llc in
  let nests, bare =
    List.partition_map stmts ~f:(fun stmt ->
        if is_nest stmt then
          First { n_loops = stmt; n_accesses = scan_accesses plc ~local_syms stmt }
        else Second (scan_accesses plc ~local_syms stmt))
  in
  (nests, List.concat bare)

(* The affine-query view of an access (gh-ocannl-1162): a vectorized write is the base of a run of
   flat cells, and a dynamic access's [dyn_axis] component is a data-dependent row (the vector holds
   a placeholder there) — both are stated to {!Affine.view} as unknown, never written into the map,
   so the engine draws no (possibly wrong) disjointness or confinement conclusion from them while a
   flattened [Sub_axis] run keeps its real meaning. [range] (loop bounds) lets a run be proved not
   to spill out of its minor coordinate. *)
let query_view ~range (a : access) : Affine.coord array =
  Affine.view ~range ?dyn_axis:a.a_dyn_axis
    ?vec:(Option.map a.a_vec ~f:(fun length -> Affine.Run length))
    ~dims:(Lazy.force a.a_tn.Tn.dims) a.a_idcs

(* Whether a statement or scalar holds a loop: a [Local_scope] whose body loops counts. *)
let rec loops_in (llc : Low_level.t) =
  match llc with
  | For_loop _ | Scan_loop _ | Tile_mma _ | Staged_compilation _ -> true
  | _ -> Low_level.exists_stmt_children ~stmt:loops_in ~scalar:scalar_loops llc

and scalar_loops (llsc : Low_level.scalar_t) =
  Low_level.exists_scalar_children ~stmt:loops_in ~scalar:scalar_loops llsc

(* A preamble REDUCTION (gh-ocannl-1124): one serial loop from 0 whose body is a single loop-free
   accumulation into a scope local, [for e { acc := acc op contrib(e) }] -- the fused attention
   backward's [dp = sum_e dO . v] ahead of the dQ and dK nests' channel loop. Its symbol and extent.
   A scope local is thread-private, so under a lane every thread holds the whole sum whichever way
   it is computed: serially by each lane (the loop's plain meaning), or by the lanes together as a
   butterfly all-reduce ([Workgroup_reduce] over a local, see [C_syntax.try_lane_all_reduce]). Only
   the fused backward's own [dp] qualifies ({!Online_softmax.reassociable_local}): the all-reduce
   reassociates the reduction, and the license for that is the approximate-tier gate that minted the
   local, not the shape -- a program whose lowering happened to leave the same shape keeps its
   serial order and its plain plan. An inlined reduction in an expression (a [Local_scope] whose
   body loops, the recomputed [q . k]) is not one either: it stays refused, as stage 1 measured
   it. *)
let preamble_reduction (llc : Low_level.t) : (Indexing.symbol * int) option =
  match llc with
  | For_loop { index; from_ = 0; to_; body; axis = Serial } when to_ >= 0 -> (
      match Low_level.nonempty_stmts body with
      | [ Set_local (id, llsc) ]
        when Online_softmax.reassociable_local id.Low_level.tn
             && (not (scalar_loops llsc))
             && Option.is_some (Low_level.accum_local_update_parts ~id llsc) ->
          Some (index, to_ + 1)
      | _ -> None)
  | _ -> None

(* The single-child chain of [For_loop]s from the top of a nest, descending through [If] wrappers
   and comments; stops at the first branching ([Seq] with more than one non-comment statement).

   [~lanes:true] also descends a loop body that is cheap lane-uniform scalar work -- declarations
   and assignments of scope locals -- ahead of exactly one loop: the shape the online-softmax hoist
   leaves, [for t { p := P[.., t]; for e { O[.., e] += p * V[.., t, e] } }] (gh-ocannl-1003). The
   preamble's value depends only on loops enclosing it, so when a loop past it carries hardware
   geometry, every thread recomputes the same value into its own register; the loops past it are
   ordinary chain candidates of the same race analysis, whose thread identity is the tuple of chain
   symbols wherever in the nest they sit. Cheap means loop-free: that recomputation multiplies the
   preamble's work by the lane width, and a preamble holding an inlined reduction (a [Local_scope]
   whose body loops -- the recomputed score [q . k] when the recompute cap inlines it) turned a 1.5x
   step-time regression at seq 1024 on Metal, so such a preamble ends the path as before.

   [~preamble_reductions:true] (gh-ocannl-1124) additionally admits {!preamble_reduction} statements
   into that preamble: the fused backward's [dp], which the lanes either each recompute or compute
   together (see [Schedule.lane_geometry]). *)
let path_loops ?(lanes = false) ?(preamble_reductions = false) (nest : Low_level.t) :
    Low_level.t list =
  let open Low_level in
  let uniform = function
    | Declare_local _ -> true
    | Set_local (_, llsc) -> not (scalar_loops llsc)
    | For_loop _ as stmt when preamble_reductions -> Option.is_some (preamble_reduction stmt)
    | _ -> false
  in
  let rec go llc acc =
    match llc with
    | For_loop fc -> (
        let acc = llc :: acc in
        match nonempty_stmts fc.body with
        | [ single ] -> go single acc
        | stmts when lanes -> (
            match List.rev stmts with
            | (For_loop _ as inner) :: preamble when List.for_all preamble ~f:uniform ->
                go inner acc
            | _ -> List.rev acc)
        | _ -> List.rev acc)
    (* The spine, not the condition: see [is_nest]. *)
    | If { body; _ } -> go body acc
    | _ -> List.rev acc
  in
  go nest []

(* The preamble reductions of the preamble directly ahead of the loop [lane] on [nest]'s lane path
   ({!path_loops} [~lanes:true ~preamble_reductions:true]), in program order: the lane's siblings. A
   preamble deeper on the path sits under the lane, where a retype would nest a workgroup slot
   inside it; one higher up sits outside the serial loop the lane runs in. *)
let lane_preamble_reductions ~lane (nest : Low_level.t) : (Indexing.symbol * int) list =
  let open Low_level in
  let path = path_loops ~lanes:true ~preamble_reductions:true nest in
  List.concat_map path ~f:(function
    | For_loop fc -> (
        match List.rev (nonempty_stmts fc.body) with
        | For_loop inner :: (_ :: _ as rev_preamble) when Indexing.equal_symbol inner.index lane ->
            List.filter_map (List.rev rev_preamble) ~f:preamble_reduction
        | _ -> [])
    | _ -> [])

type chain_loop = { cl_index : Indexing.symbol; cl_extent : int; cl_stmt : Low_level.t }

(* A chain as its loops' symbols and extents, outermost first: what the lane planner and
   {!aligned_chains}' callers consume. *)
let chain_loops chain = List.map chain ~f:(fun l -> (l.cl_index, l.cl_extent))

(* One nest's parallelizable chain, before any cross-nest alignment: the outermost (up to
   [max_chain]) Serial path loops whose index occurs as a plain [Iterator] component in every
   materialized write vector of the nest -- or, under [shared_locals], of every write vector of a
   nest that writes only scratch. Also returns whether the nest writes a materialized node (the GPU
   analysis bails on such a nest with an empty chain).

   [shared_locals] is the CPU reading (gh-ocannl-1343): under the GPU reading a nest writing only
   scratch runs whole in every thread over a per-thread copy, so an empty chain is the safe default;
   on the C backends a serial nest runs once and [Local] scratch is ONE function-scope array, so the
   empty chain left a whole matmul serial whenever its product was a non-materialized intermediate.
   The C renderer's shared/privatization rule for locals under a pool-parallel [Grid] loop
   ([parallel_grid_safe]) stays the final word on whether the loop renders in parallel. *)
let nest_chain ~plc ~lanes ~preamble_reductions ~shared_locals ~select_chain ~max_chain
    (n : nest_info) : chain_loop list * bool =
  let open Low_level in
  let mat_writes =
    List.filter n.n_accesses ~f:(fun a ->
        a.a_write && Tn.equal_decision (Tn.Placements.seal_node plc a.a_tn) Tn.On_device)
  in
  let owned_writes =
    if shared_locals && List.is_empty mat_writes then
      List.filter n.n_accesses ~f:(fun a -> a.a_write)
    else mat_writes
  in
  let qualifies s =
    (not (List.is_empty owned_writes))
    && List.for_all owned_writes ~f:(fun a ->
        Indexing.Index_vec.exists a.a_idcs ~f:(fun idx ->
            Indexing.equal_axis_index idx (Indexing.Iterator s)))
  in
  let chain =
    List.filter_map (path_loops ~lanes ~preamble_reductions n.n_loops) ~f:(function
      | For_loop fc as stmt when fc.from_ = 0 && qualifies fc.index ->
          (* A loop whose extent [to_ + 1] is not representable declines like a non-qualifying one:
             no [chain_loop] holds a wrapped extent. *)
          Option.map (Indexing.Checked.Int.add fc.to_ 1) ~f:(fun cl_extent ->
              { cl_index = fc.index; cl_extent; cl_stmt = stmt })
      | _ -> None)
    |> select_chain
    |> fun l -> List.take l max_chain
  in
  (chain, not (List.is_empty mat_writes))

(* The per-nest hazard analysis over parallel symbols [syms] (see the module comment for the safety
   argument): concurrent iterations of [syms] must not conflict on any written node. Raises [Bail]
   when the nest is not provably independent over them. *)
let nest_hazards ~plc (n : nest_info) (syms : Indexing.symbol list) : unit =
  (* gh-ocannl-1463: a loop whose live body writes a scope local declared outside it cannot be
     parallelized without breaking loop-carried / escaping scalar state; bail before proposing
     hardware annotations that [Low_level.validate_parallel] refuses. *)
  (if Low_level.has_set_local n.n_loops then
     let _, effects = Low_level.affine_relations n.n_loops in
     let binders = Low_level.local_binders_of_effects effects in
     if
       List.exists effects ~f:(fun (e : _ Affine.statement_effect) ->
           match e.Affine.e_kind with
           | Affine.Local_write { local_tn; local_id } when Affine.loops_live e.Affine.e_loops ->
               let id = { Low_level.tn = local_tn; scope_id = local_id } in
               List.exists syms ~f:(fun sym ->
                   Affine.Loop_chain.mem e.Affine.e_loops sym
                   && not (Low_level.local_bound_in_loop binders ~loop_index:sym id))
           | Affine.Local_write _ | Affine.Local_declare _ | Affine.Local_read _ | Affine.Scope_body
           | Affine.Merge_read _ | Affine.Barrier | Affine.Staged | Affine.Mma ->
               false)
     then raise Bail);
  let env = Low_level.loop_ranges n.n_loops in
  let range = Affine.Loop_ranges.find env in
  let dup = Affine.Loop_ranges.mem env in
  let pairs = List.map syms ~f:(fun s -> (s, s)) in
  (* The agreement rule: all accesses agree on every component that mentions a parallel symbol. For
     materialized nodes it is the legacy (procedural) special case of the affine conflict query,
     kept for [legality_crosscheck]; for non-materialized (per-thread copy) scratch it IS the rule
     (see [pair_aligned_procedural]'s note). *)
  let agreement_ok accs =
    let rank = List.fold accs ~init:0 ~f:(fun m a -> max m (Indexing.Index_vec.length a.a_idcs)) in
    let ok = ref true in
    for p = 0 to rank - 1 do
      let comps =
        List.map accs ~f:(fun a ->
            if p < Indexing.Index_vec.length a.a_idcs then Indexing.Index_vec.get a.a_idcs p
            else Indexing.Fixed_idx 0)
      in
      if List.exists comps ~f:(Indexing.axis_index_mentions_any syms) then
        match comps with
        | [] -> ()
        | c0 :: rest ->
            if not (List.for_all rest ~f:(Indexing.equal_axis_index c0)) then ok := false
    done;
    !ok
  in
  List.iter
    (accesses_by_node (List.rev n.n_accesses) ~node:(fun a -> a.a_tn))
    ~f:(fun reversed ->
      let accs = List.rev reversed in
      let written = List.exists accs ~f:(fun a -> a.a_write) in
      if written then
        let is_mat =
          Tn.equal_decision (Tn.Placements.seal_node plc (List.hd_exn accs).a_tn) Tn.On_device
        in
        let chain_relevant =
          List.exists accs ~f:(fun a ->
              Indexing.Index_vec.exists a.a_idcs ~f:(Indexing.axis_index_mentions_any syms))
        in
        if is_mat || chain_relevant then (
          let has_dynamic = List.exists accs ~f:(fun a -> Option.is_some a.a_dyn_axis) in
          (* gh-484 (task 2, unbailing the gh-466 scatter): dynamic accesses of a materialized node
             no longer bail wholesale. The dynamic component is an unknown coordinate of
             [query_view], so the conflict query decides from the statically-known ones: a chain
             symbol pinning a same-position plain component of every access confines conflicts to
             its own thread (the per-block partials row of [Split_reduce], the embedding-dim column
             of the scatter), while loops driving the dynamic index are never forced equal across
             threads and stay serial. Per-thread (non-materialized) scratch keeps bailing: its
             containment rule ("reads hit exactly the cells the same thread wrote") is
             order-sensitive and unknowable under data-dependent rows. *)
          if has_dynamic && not is_mat then raise Bail;
          if is_mat then (
            (* Materialized: genuine shared memory — the affine conflict query decides. Every pair
               involving a write must have its conflicts confined to one thread of the chain tuple,
               or be disjoint outright. *)
            let witness = ref "" in
            let query_safe =
              List.for_all accs ~f:(fun w ->
                  (not w.a_write)
                  || List.for_all accs ~f:(fun x ->
                      match
                        Affine.pair_conflict ~left_range:range ~right_range:range ~dup_left:dup
                          ~dup_right:dup ~pairs ~left:(query_view ~range w)
                          ~right:(query_view ~range x)
                      with
                      | Affine.Disjoint | Affine.Same_thread -> true
                      | Affine.Cross_thread wit ->
                          witness := wit;
                          false))
            in
            (* The procedural agreement rule does not model dynamic accesses (it never ran on them —
               they used to bail first), so the crosscheck compares only static nodes. *)
            if not has_dynamic then
              Affine.crosscheck ~site:"schedule per-nest hazard"
                ~context:(fun () ->
                  Stdlib.Format.asprintf "%a" Tn.Debug_name.pp
                    (Tn.debug_name (List.hd_exn accs).a_tn))
                ~procedural_safe:(fun () -> agreement_ok accs)
                ~explained:(Fn.const false) ~query_safe ~witness:!witness;
            if not query_safe then raise Bail)
          else if not (agreement_ok accs) then raise Bail))

(* Shared analysis of the default annotator presets (schedule-ir-optops §6): per top-level nest, the
   parallelizable chain of outermost Serial path loops, validated by the conservative race analysis
   (see [Schedule.default_gpu]'s doc). Nests linked by cross-nest dependencies keep a common aligned
   prefix of their chains (see the module comment). Raises [Bail] when any check fails.

   [max_chain] caps the per-nest chain length. The default 2 is the two-loop presets' shape — each
   annotated nest carries exactly one Grid and one Workgroup loop; the lane plans of
   [Schedule.default_gpu_presets] (gh-ocannl-1133) analyze uncapped and map every returned loop. A
   sketch pipeline supplying its own geometry per chain position (gh-ocannl-521 companion coverage,
   via {!aligned_chains}) is not bound by that shape and passes its site's arity. [select_chain]
   chooses a suffix before the cap and every ownership check; the GPU preset uses it to look past
   small leading axes. A batched matmul's chain is batch loops plus row plus column (gh-ocannl-569 —
   capping at 2 made every rank-3+ site's companion coverage decline, serializing the axis whose
   spreading the hardware wanted most). The alignment rule is arity-independent; a longer chain only
   asks the same per-position question more times. [lanes] reads chains through {!path_loops}' lane
   extension (the GPU preset's lane geometry, see [Schedule.lane_geometry]). The CPU preset does not
   use this analysis ([Schedule.cpu_fork_join_loops]). *)
let analyze_parallel_chains ?(max_chain = 2) ?(select_chain = Fn.id) ?(lanes = false)
    ?(preamble_reductions = false) (opt : Low_level.optimized) : chain_loop list list =
  let open Low_level in
  let plc = opt.optimize_ctx.placements in
  let nests, bare = split_nests plc opt.llc in
  (* Bare materialized writes cannot be covered by annotated loops. *)
  if
    List.exists bare ~f:(fun a ->
        a.a_write && Tn.equal_decision (Tn.Placements.seal_node plc a.a_tn) Tn.On_device)
  then raise Bail;
  (* Chains: per nest, the outermost (up to [max_chain]) Serial path loops whose index occurs as a
     plain [Iterator] component in every materialized write vector of the nest. *)
  let chains =
    List.map nests ~f:(fun n ->
        let chain, has_mat_writes =
          nest_chain ~plc ~lanes ~preamble_reductions ~shared_locals:false ~select_chain ~max_chain
            n
        in
        if List.is_empty chain && has_mat_writes then raise Bail;
        chain)
  in
  let chain_syms chain = List.map chain ~f:(fun l -> l.cl_index) in
  (* Access groups: the nests plus the bare pseudo-group (executed unconditionally, no chain). *)
  let groups =
    Array.of_list (List.map2_exn nests chains ~f:(fun n c -> (n.n_accesses, c)) @ [ (bare, []) ])
  in
  let n_groups = Array.length groups in
  let group_tbls =
    Array.map groups ~f:(fun (accs, _) ->
        let tbl = Hashtbl.create (module Int) in
        List.iter accs ~f:(fun a -> Hashtbl.add_multi tbl ~key:a.a_tn.Tn.uid ~data:a);
        tbl)
  in
  let full_syms = Array.map groups ~f:(fun (_, c) -> chain_syms c) in
  let sym_arr = Array.map full_syms ~f:Array.of_list in
  let extent_arr =
    Array.map groups ~f:(fun (_, c) -> Array.of_list_map c ~f:(fun l -> l.cl_extent))
  in
  (* Per-group loop-bound environments (the bare pseudo-group binds no loops): the box domains for
     the affine conflict queries below. *)
  let env_arr =
    Array.of_list
      (List.map nests ~f:(fun n -> Low_level.loop_ranges n.n_loops) @ [ Affine.Loop_ranges.empty ])
  in
  (* Cross-group dependency edges (module comment, aligned cross-nest parallelism): a node written
     in one group and touched in another must have all its write/access pairs aligned — unless it is
     per-thread scratch whose writes never mention the writer's parallel symbols (every thread then
     writes its whole private copy, and cross-nest reads are per-thread coherent regardless of
     geometry). *)
  let edges = ref [] in
  for i = 0 to n_groups - 1 do
    for j = i + 1 to n_groups - 1 do
      Hashtbl.iteri group_tbls.(i) ~f:(fun ~key:uid ~data:accs_i ->
          match Hashtbl.find group_tbls.(j) uid with
          | None -> ()
          | Some accs_j ->
              let writes_mention accs syms =
                (* Cell mention, or unpinned value mention: a per-thread copy written with a value
                   depending on a chain symbol that does not also pin the cell diverges from the
                   serial last-writer (see [value_invariant_ok] below), so such scratch cannot be
                   exempt from the cross-nest edge either. *)
                List.exists accs ~f:(fun a ->
                    a.a_write
                    && (Indexing.Index_vec.exists a.a_idcs
                          ~f:(Indexing.axis_index_mentions_any syms)
                       || List.exists a.a_val_syms ~f:(fun s ->
                           List.mem syms s ~equal:Indexing.equal_symbol
                           && not
                                (Indexing.Index_vec.exists a.a_idcs
                                   ~f:(Indexing.axis_index_mentions_any [ s ])))))
              in
              if
                (List.exists accs_i ~f:(fun a -> a.a_write)
                || List.exists accs_j ~f:(fun a -> a.a_write))
                && (Tn.equal_decision
                      (Tn.Placements.seal_node plc (List.hd_exn accs_i).a_tn)
                      Tn.On_device
                   || writes_mention accs_i full_syms.(i)
                   || writes_mention accs_j full_syms.(j))
              then edges := (i, j, uid) :: !edges)
    done
  done;
  (* [trims.(g)]: how many chain loops group [g] keeps; alignment may lower it (uniformly per
     dependency component, so the annotator emits identical geometry for linked nests). *)
  let trims = Array.map groups ~f:(fun (_, c) -> List.length c) in
  if not (List.is_empty !edges) then (
    let parent = Array.init n_groups ~f:Fn.id in
    let rec find x =
      if parent.(x) = x then x
      else (
        parent.(x) <- find parent.(x);
        parent.(x))
    in
    List.iter !edges ~f:(fun (i, j, _) ->
        let ri = find i and rj = find j in
        if ri <> rj then parent.(ri) <- rj);
    (* One write/access pair at trim depth [l]: statically-known indices; per axis position,
       parallel symbols are mentioned on both sides or neither; where both, plain [Iterator]s at the
       same chain position (extents are equal by the [l_max] prefix rule below). For materialized
       nodes this is the legacy (procedural) special case of the affine conflict query and is kept
       for [legality_crosscheck]; for non-materialized (per-thread copy) scratch it IS the rule —
       "reads hit exactly the cells the same thread writes" is an order-sensitive per-thread-copy
       fact, not a shared-memory conflict, so it is not subsumed by [Affine.pair_conflict]. *)
    let pair_aligned_procedural ~l gi gj (a : access) (b : access) =
      Option.is_none a.a_dyn_axis && Option.is_none b.a_dyn_axis
      &&
      let syms_i = List.take full_syms.(gi) l and syms_j = List.take full_syms.(gj) l in
      let pos g s =
        Array.findi sym_arr.(g) ~f:(fun k s' -> k < l && Indexing.equal_symbol s s')
        |> Option.map ~f:fst
      in
      let comp idcs p =
        if p < Indexing.Index_vec.length idcs then Indexing.Index_vec.get idcs p
        else Indexing.Fixed_idx 0
      in
      let rank = max (Indexing.Index_vec.length a.a_idcs) (Indexing.Index_vec.length b.a_idcs) in
      let aligned_at p =
        let ci = comp a.a_idcs p and cj = comp b.a_idcs p in
        match
          (Indexing.axis_index_mentions_any syms_i ci, Indexing.axis_index_mentions_any syms_j cj)
        with
        | false, false -> true
        | true, true -> (
            match (ci, cj) with
            | Indexing.Iterator si, Indexing.Iterator sj -> (
                match (pos gi si, pos gj sj) with Some ki, Some kj -> ki = kj | _ -> false)
            (* An [Affine] over a parallel symbol is never a plain aligned slice. *)
            | _ -> false)
        | _ -> false
      in
      List.for_all (List.init rank ~f:Fn.id) ~f:aligned_at
    in
    (* Materialized edges: the affine conflict query decides — conflicts between the two nests'
       accesses must be confined to a single hardware thread (the paired trimmed-chain symbols) or
       be disjoint outright (which also admits pairs the procedural rule could only decline, e.g.
       constant-offset or strided-disjoint slices). *)
    let pair_aligned_query ~l gi gj (a : access) (b : access) =
      Option.is_none a.a_dyn_axis && Option.is_none b.a_dyn_axis
      &&
      (* Each nest ranges its own symbols: two nests may bind one symbol with different bounds, and
         one nest's bounds would drop the other's values (gh-ocannl-1282). *)
      let range g = Affine.Loop_ranges.find env_arr.(g) in
      let dup g = Affine.Loop_ranges.mem env_arr.(g) in
      let pairs = List.zip_exn (List.take full_syms.(gi) l) (List.take full_syms.(gj) l) in
      let verdict =
        Affine.pair_conflict ~left_range:(range gi) ~right_range:(range gj) ~dup_left:(dup gi)
          ~dup_right:(dup gj) ~pairs
          ~left:(query_view ~range:(range gi) a)
          ~right:(query_view ~range:(range gj) b)
      in
      let query_safe = match verdict with Affine.Cross_thread _ -> false | _ -> true in
      Affine.crosscheck ~site:"schedule cross-nest alignment"
        ~context:(fun () -> Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name a.a_tn))
        ~procedural_safe:(fun () -> pair_aligned_procedural ~l gi gj a b)
        ~explained:(fun () ->
          Option.is_none a.a_vec && Option.is_none b.a_vec
          && Affine.pinned_by_position ~left_range:(range gi) ~right_range:(range gj) ~pairs
               ~left:a.a_idcs ~right:b.a_idcs)
        ~query_safe
        ~witness:(match verdict with Affine.Cross_thread w -> w | _ -> "");
      query_safe
    in
    let edge_aligned ~l (i, j, uid) =
      let accs_i = Hashtbl.find_multi group_tbls.(i) uid
      and accs_j = Hashtbl.find_multi group_tbls.(j) uid in
      let is_mat =
        Tn.equal_decision (Tn.Placements.seal_node plc (List.hd_exn accs_i).a_tn) Tn.On_device
      in
      let pair_aligned = if is_mat then pair_aligned_query else pair_aligned_procedural in
      (* Per-thread copies of statement-crossing scratch: a consumer thread's copy holds its own
         chunk's last value, while the serial reference holds the last chunk's — they coincide only
         when the written value cannot vary across the chunks writing the same cell. At trim level
         [l], every write's value symbols must avoid the writer's parallel symbols unless they also
         pin the written cell (then only the reader's own thread wrote it). The search over [l]
         serializes the offending chain loop. Syntactic, direct dependence only. *)
      let value_invariant_ok =
        is_mat
        || List.for_all
             [ (accs_i, i); (accs_j, j) ]
             ~f:(fun (accs, g) ->
               let syms = List.take full_syms.(g) l in
               List.for_all accs ~f:(fun a ->
                   (not a.a_write)
                   || List.for_all a.a_val_syms ~f:(fun s ->
                       (not (List.mem syms s ~equal:Indexing.equal_symbol))
                       || Indexing.Index_vec.exists a.a_idcs
                            ~f:(Indexing.axis_index_mentions_any [ s ]))))
      in
      value_invariant_ok
      && List.for_all accs_i ~f:(fun a ->
          List.for_all accs_j ~f:(fun b ->
              (not (a.a_write || b.a_write)) || pair_aligned ~l i j a b))
    in
    let comps = Hashtbl.create (module Int) in
    Array.iteri parent ~f:(fun g _ -> Hashtbl.add_multi comps ~key:(find g) ~data:g);
    Hashtbl.iteri comps ~f:(fun ~key:root ~data:members ->
        if List.length members > 1 then
          let comp_edges = List.filter !edges ~f:(fun (i, _, _) -> find i = root) in
          (* Longest prefix of the members' chains with pointwise-equal extents: the geometry must
             be identical for the thread->iteration maps to coincide across the component (a 1-loop
             chain splits Grid x Workgroup while a 2-loop chain retypes in place, so even a shared
             axis maps differently across different chain shapes). *)
          let l_max =
            List.fold members ~init:max_chain ~f:(fun m g -> min m (Array.length extent_arr.(g)))
          in
          let ext_eq k =
            match members with
            | [] -> true
            | g0 :: rest -> List.for_all rest ~f:(fun g -> extent_arr.(g).(k) = extent_arr.(g0).(k))
          in
          let rec agree k = if k >= l_max || not (ext_eq k) then k else agree (k + 1) in
          let l_max = agree 0 in
          let rec search l =
            if l < 1 then raise Bail
            else if List.for_all comp_edges ~f:(edge_aligned ~l) then
              List.iter members ~f:(fun g -> trims.(g) <- l)
            else search (l - 1)
          in
          search l_max));
  let chains = List.mapi chains ~f:(fun i c -> List.take c trims.(i)) in
  (* Per-nest hazard analysis over the final (possibly trimmed) parallel symbols (see the module
     comment for the safety argument). *)
  List.iter2_exn nests chains ~f:(fun n chain -> nest_hazards ~plc n (chain_syms chain));
  chains

(* Set while the code being annotated is a fragment of a kernel ({!probing}). *)
let probing_fragment = Stdlib.Domain.DLS.new_key (fun () -> false)

let probing f =
  if not (Lazy.force Affine.crosscheck_enabled) then f ()
  else
    let previous = Stdlib.Domain.DLS.get probing_fragment in
    Stdlib.Domain.DLS.set probing_fragment true;
    Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set probing_fragment previous)

(* gh-494 waypoint 2: the per-thread-copy scratch rule, recomputed as same-thread containment
   queries over a whole kernel's code and compared under [legality_crosscheck]. Each nest's final
   (trimmed) chain symbols are renamed to canonical thread symbols — positional pairing, which is
   the annotator's thread identity across aligned nests — turning "each thread reads only cells it
   wrote itself, earlier in its own serial chunk" into exactly the engine's shared-parameter
   cancellation plus statement-order visibility (an unaligned nest's chain loops keep distinct
   bounds, fail the common-prefix test, and decline as residual thread parameters). Called from the
   default annotators after {!analyze_parallel_chains} accepted the kernel, so the procedural side
   is a constant accept: a raise means an accepted schedule contains a read of per-thread scratch
   not provably covered by the same thread's earlier writes. The question is about a whole kernel:
   code that excludes the writes of other statements answers "no prior writes" for scratch
   initialized in one of them, so a caller annotating such a fragment says so ({!probing}). Nodes
   with dynamic accesses are skipped (scatter into scratch: statically unknown cells). *)
let crosscheck_scratch_containment (opt : Low_level.optimized) (chains : chain_loop list list) :
    unit =
  if Lazy.force Affine.crosscheck_enabled && not (Stdlib.Domain.DLS.get probing_fragment) then (
    let open Low_level in
    let plc = opt.optimize_ctx.placements in
    let nests, _bare = split_nests plc opt.llc in
    let stmts = flat_lines [ opt.llc ] in
    let chain_syms chain = List.map chain ~f:(fun l -> l.cl_index) in
    (* Canonical thread symbols: per chain position, the first nest's symbol (no fresh symbols —
       allocating here would drift symbol numbering when the crosscheck is enabled). Symbols are
       unique per loop construct, so a canonical symbol cannot occur in another nest already. *)
    let max_len = List.fold chains ~init:0 ~f:(fun m c -> max m (List.length c)) in
    let canon = Array.create ~len:max_len None in
    List.iter chains ~f:(fun chain ->
        List.iteri (chain_syms chain) ~f:(fun k s ->
            if Option.is_none canon.(k) then canon.(k) <- Some s));
    let renames =
      List.map2_exn nests chains ~f:(fun n chain ->
          let idx, _ = Option.value_exn (List.findi stmts ~f:(fun _ s -> phys_equal s n.n_loops)) in
          (idx, List.mapi (chain_syms chain) ~f:(fun k s -> (s, Option.value_exn canon.(k)))))
    in
    let rename_sym m s =
      List.Assoc.find m s ~equal:Indexing.equal_symbol |> Option.value ~default:s
    in
    let rename_idx m (idx : Indexing.axis_index) =
      match idx with
      | Indexing.Iterator s -> Indexing.Iterator (rename_sym m s)
      | Indexing.Affine { symbols; offset } ->
          Indexing.affine ~symbols:(List.map symbols ~f:(fun (c, s) -> (c, rename_sym m s))) ~offset
      | Indexing.Fixed_idx _ | Indexing.Sub_axis -> idx
      | Indexing.Concat syms -> Indexing.Concat (List.map syms ~f:(rename_sym m))
    in
    let accs =
      List.map (Low_level.affine_accesses opt.llc) ~f:(fun a ->
          match a.Affine.a_path with
          | Affine.Stmt g :: _ -> (
              match List.Assoc.find renames g ~equal:Int.equal with
              | None -> a
              | Some m ->
                  {
                    a with
                    Affine.a_map = Indexing.Index_vec.map a.Affine.a_map ~f:(rename_idx m);
                    a_loops = Affine.Loop_chain.map_symbols_exn a.a_loops ~f:(rename_sym m);
                    a_val_syms = List.map a.a_val_syms ~f:(rename_sym m);
                  })
          | _ -> a)
    in
    let thread s =
      Array.exists canon ~f:(function Some c -> Indexing.equal_symbol c s | None -> false)
    in
    List.iter
      (accesses_by_node accs ~node:(fun a -> a.Affine.a_tn))
      ~f:(fun accs ->
        let accs = List.rev accs in
        let tn = (List.hd_exn accs).Affine.a_tn in
        if
          (not (Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device))
          && List.exists accs ~f:(fun a -> a.Affine.a_write)
          && not (List.exists accs ~f:(fun a -> Option.is_some a.Affine.a_dyn_axis))
        then
          let writes = List.filter accs ~f:(fun a -> a.Affine.a_write) in
          let head = Affine.stmt_head in
          let witness = ref "" in
          (* The value side of the per-thread-copy semantics (see [read_covered_before]'s doc): a
             write covering reads in other top-level statements must have every thread symbol that
             feeds its value also pin the written cell. *)
          let value_ok =
            List.for_all writes ~f:(fun w ->
                let crossing =
                  List.exists accs ~f:(fun r ->
                      (not r.Affine.a_write)
                      && not ([%equal: int option] (head r.a_path) (head w.Affine.a_path)))
                in
                (not crossing)
                || List.for_all w.Affine.a_val_syms ~f:(fun s ->
                    (not (thread s))
                    || Indexing.Index_vec.exists w.a_map ~f:(fun idx ->
                        match idx with
                        | Indexing.Iterator s' -> Indexing.equal_symbol s s'
                        | Indexing.Affine { symbols; _ } ->
                            List.exists symbols ~f:(fun (_, s') -> Indexing.equal_symbol s s')
                        | _ -> false))
                ||
                (witness := "thread-variant value in statement-crossing scratch write";
                 false))
          in
          let query_safe =
            value_ok
            && List.for_all accs ~f:(fun r ->
                r.Affine.a_write
                ||
                match
                  Affine.read_covered_before ~thread ~dims:(Lazy.force tn.Tn.dims) ~read:r ~writes
                    ()
                with
                | `Covered -> true
                | `Unknown w ->
                    witness := w;
                    false)
          in
          Affine.crosscheck ~site:"schedule per-thread scratch containment"
            ~context:(fun () -> Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
            ~procedural_safe:(fun () -> true)
            ~explained:(Fn.const false) ~query_safe ~witness:!witness))

let chain_size chain = Indexing.Checked.Int.product (List.map chain ~f:(fun l -> l.cl_extent))

(* Threshold helper: skip kernels whose largest parallelizable nest is too small to pay for a launch
   (GPU; the CPU preset gates per dispatch on work instead, gh-ocannl-1458). A chain too large to
   count clears any threshold. *)
let max_parallel_size chains =
  List.fold chains ~init:0 ~f:(fun m chain ->
      max m (Option.value ~default:Int.max_value (chain_size chain)))

(* The default annotators' cross-nest analysis, exposed as data instead of as a preset schedule
   (gh-ocannl-521). A sketch pipeline that annotates one nest by construction needs the SAME facts
   to cover the routine's other nests — which nests exist, and which of their outermost loops may
   carry hardware geometry aligned with the site's — but not the presets' choice of geometry, which
   is Grid/Workgroup-per-nest and cannot express a tensorized nest's slot structure. Returning the
   trimmed chains lets the caller supply its own geometry per chain position while the alignment
   (positional thread identity across linked nests, equal extents within a dependency component)
   stays this module's rule. *)
let aligned_chains ?max_chain ?(expanded_zeros = []) (opt : Low_level.optimized) :
    (Low_level.t * (Indexing.symbol * int) list) list option =
  (* A whole-node [Zero_out] of a materialized node is a bare materialized write, which the analysis
     rejects outright — but a caller that pairs this query with [Schedule.Expand_zero] turns it into
     a per-element nest carrying the caller's own geometry before the code is validated, so it is
     not the bare write the rule is about. Drop only materialized [Zero_out] statements: a
     non-materialized [Zero_out] does not bail {!analyze_parallel_chains}, keeps the same empty
     chain/edge behavior as an expanded scratch zero nest, and is the prior write
     {!crosscheck_scratch_containment} needs for an RMW accumulation into that scratch
     (gh-ocannl-2917). *)
  let opt =
    if List.is_empty expanded_zeros then opt
    else
      let plc = opt.optimize_ctx.placements in
      let rec drop (llc : Low_level.t) =
        match llc with
        | Low_level.Zero_out tn
          when Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device
               && List.exists expanded_zeros ~f:(Tn.equal tn) ->
            Low_level.Noop
        | Low_level.Seq (a, b) -> Low_level.Seq (drop a, drop b)
        | _ -> llc
      in
      { opt with Low_level.llc = drop opt.Low_level.llc }
  in
  match
    let chains = analyze_parallel_chains ?max_chain opt in
    crosscheck_scratch_containment opt chains;
    chains
  with
  (* Only [Bail] — the analysis declining. A [legality_crosscheck] divergence must stay loud. *)
  | exception Bail -> None
  | chains ->
      let nests, _bare = split_nests opt.optimize_ctx.placements opt.llc in
      Some (List.map2_exn nests chains ~f:(fun n chain -> (n.n_loops, chain_loops chain)))
