(** {2 Kernel fission at cross-workgroup edges}

    Contract, modes and exceptions at [Schedule.fission_scheduled] and
    [Schedule.maybe_default_schedules]. Segments start from the cross-nest edges the default
    annotator's interference check ({!analyze_parallel_chains}) rejects, {!aligned_merge}
    re-admitting a merge that keeps each nest's standalone parallelism. With the GPU mapping probe
    enabled ({!keeps_mapping}, gh-ocannl-1126), two conflict-free nests can stay split. Why the
    stream's FIFO alone does not order the segments on Metal: see [Raise_backend.link].

    Segmentation is conservative and total (no [Bail]): a statement opaque to the analysis
    ([Staged_compilation], barriers, pre-annotated loops) or one the annotator can never cover (bare
    materialized writes, materialized writes inside [Local_scope] bodies, non-injective nests) is
    isolated into its own serial segment rather than poisoning its neighbors' schedules.

    Two constructs cross segment boundaries and need repair, because a kernel's locals die at launch
    end:

    - Scalar scope-locals hoisted by [Low_level.hoist_cross_statement_cse] (top-level
      [Declare_local] + defining statements): the defining statements are {e replicated} at the head
      of every consuming segment. This is valid exactly when nothing written between the
      definition's original position and the segment start overlaps the definition's reads (the
      replica then computes the same value); otherwise the offending segments are merged back and
      run serially.
    - [Local]-placed scratch tensor nodes whose accesses end up split across segments are promoted
      to [On_device] (a revised proposal, {!Tnode.Placements.propose}): [Local] is always a compiler
      decision premised on single-kernel lifetime, and fission runs before any consumer of the
      decision (codegen parameter lists, context allocation) has read it. A [Local] the lineage
      already committed is not revisable: derived fission keeps such a node's accesses in one
      segment, a replayed plan that splits them is refused.

    A whole-node [Zero_out] of scratch (a non-materialized node) conflicts with nothing, so the
    grouping would take it into whatever segment precedes it; it joins that segment only when the
    unit accumulating into its node would join too (gh-ocannl-1343) -- otherwise the node crosses to
    its accumulation, its promotion makes the zero a bare materialized write, and both segments lose
    their annotation. *)

open Base
open Schedule_transforms
open Parallel_chains
open Schedule_presets

(* Per top-level statement: tensor-node access sets, scope-local references crossing statement
   boundaries, and the statement kind for segmentation. [None] = opaque to the analysis. *)
type stmt_summary = {
  s_reads : Set.M(Tn).t;
  s_writes : Set.M(Tn).t;  (** Includes [Zero_out] targets. *)
  s_top_zero : Tn.t option;
      (** The statement is exactly [Zero_out tn] of a materialized node (expandable). *)
  s_scope_reads : Low_level.scope_id list;
      (** [Get_local]s of scope ids bound outside this statement. *)
  s_scope_writes : Low_level.scope_id list;
      (** [Set_local]s of scope ids bound outside this statement. *)
  s_scope_declares : Low_level.scope_id list;  (** [Declare_local]s within this statement. *)
}

exception Opaque_stmt

let summarize_stmt plc (stmt : Low_level.t) : stmt_summary option =
  let open Low_level in
  let reads = ref (Set.empty (module Tn)) and writes = ref (Set.empty (module Tn)) in
  let top_zero = ref None in
  let scope_reads = ref [] and scope_writes = ref [] in
  let bound = ref [] and declares = ref [] in
  let rec code ~top () llc =
    match llc with
    | Seq (a, b) ->
        code ~top () a;
        code ~top () b
    | _ ->
        (match classify_statement llc with
        | Opaque_effect | Sync_effect | Cooperative_write _ -> raise Opaque_stmt
        | Benign | Guard -> ()
        | Structural -> (
            match llc with
            | For_loop { axis; _ } when not (equal_axis_type axis Serial) -> raise Opaque_stmt
            | _ -> ())
        | Local_decl -> (
            match llc with
            | Declare_local { id; _ } -> declares := id :: !declares
            | _ -> raise Opaque_stmt)
        | Local_write -> (
            match llc with
            | Set_local (id, _) -> scope_writes := id :: !scope_writes
            | _ -> raise Opaque_stmt)
        | Scan -> (
            (* The carried locals are bound by the statement itself, like a [Declare_local] within
               it. *)
            match llc with
            | Scan_loop { carried; _ } ->
                List.iter carried ~f:(fun c -> bound := c.prev :: c.next :: !bound)
            | _ -> raise Opaque_stmt)
        | Zero_write tn ->
            writes := Set.add !writes tn;
            if top && Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device then
              top_zero := Some tn
        | Indexed_write (tn, _) | Dynamic_write tn -> writes := Set.add !writes tn);
        fold_stmt_children ~stmt:(code ~top:false) ~scalar ~init:() llc
  and scalar () (llsc : scalar_t) =
    Option.iter (direct_read llsc) ~f:(fun (tn, _, _) -> reads := Set.add !reads tn);
    (match llsc with
    | Local_scope { id; _ } -> bound := id :: !bound
    | Get_local id -> scope_reads := id :: !scope_reads
    | _ -> ());
    fold_scalar_children ~stmt:(code ~top:false) ~scalar ~init:() llsc
  in
  match code ~top:true () stmt with
  | exception Opaque_stmt -> None
  | () ->
      let internal = !bound @ !declares in
      let externals ids =
        List.filter ids ~f:(fun id -> not (List.mem internal id ~equal:Low_level.equal_scope_id))
        |> List.dedup_and_sort ~compare:Low_level.compare_scope_id
      in
      Some
        {
          s_reads = !reads;
          s_writes = !writes;
          s_top_zero = !top_zero;
          s_scope_reads = externals !scope_reads;
          s_scope_writes = externals !scope_writes;
          s_scope_declares = List.dedup_and_sort !declares ~compare:Low_level.compare_scope_id;
        }

(* A fissioned segment's kind; a recorded segmentation's [segment_kind] adds [`Unfolded]. *)
type segment_class = [ `Normal | `Zeros | `Solo ] [@@deriving sexp, equal]

(* Per-unit chain analysis needed only when deriving a segmentation: replay instantiates ['a funit]
   at [unit], so the type checker guarantees it reads neither [fa_kind] nor [fa_chains]. *)
type derived_unit_analysis = {
  fa_kind : segment_class;
  fa_chains : chain_loop list list;
      (** The statement's chains analyzed standalone ([[]] for non-[`Normal] units): the
          no-parallelism-loss baseline for aligned segment merging (see {!aligned_merge}). *)
}

type 'a funit = {
  f_stmts : Low_level.t list;  (** Leading comments/noops + the statement, original order. *)
  f_index : int;  (** Position among units, for scope-replication validity ranges. *)
  f_sum : stmt_summary option;
  f_analysis : 'a;
  f_fold : (unit -> ('a funit, refusal) Result.t) option;
      (** For a whole-node [`Zeros] unit initializing the reduction that follows it: builds the same
          position with the zero expanded ({!optop.Expand_zero}) into a per-cell nest, which
          {!group_units} may fold into the reduction's segment. A thunk because the expansion mints
          loop symbols: the fold probes it under {!Indexing.discarding_symbols} and builds it for
          real only when it commits. Present whenever the zero-seed proof holds, so a recorded fold
          replays whatever the current zero policy; [f_fold_proposed] says whether that policy
          distributes the zero, which only a newly derived fold consults. *)
  f_fold_proposed : bool;
  f_orig : 'a funit option;
      (** On an expanded zero: the whole-node unit it was expanded from. A [`Solo] (serial) merge
          restores it, so a serial kernel is the same code whether derived or replayed. *)
}

let is_zero_unit (u : _ funit) =
  match u.f_sum with Some { s_top_zero = Some _; _ } -> true | _ -> false

(* Units: each real statement with the comments preceding it. Trailing comments attach to the last
   unit. [analyze] supplies per-unit analysis data: {!fission_segmented} runs
   {!analyze_parallel_chains}, while {!fission_replay} passes [fun _ _ -> ()] and skips it. *)
let collect_units ~analyze ~fold plc (stmts : Low_level.t list) : 'a funit list =
  let open Low_level in
  let is_glue = function Noop | Comment _ -> true | _ -> false in
  let mk index glue stmt =
    let f_sum = summarize_stmt plc stmt in
    let f_analysis = analyze f_sum stmt in
    {
      f_stmts = List.rev (stmt :: glue);
      f_index = index;
      f_sum;
      f_analysis;
      f_fold = None;
      f_fold_proposed = false;
      f_orig = None;
    }
  in
  let rec go index glue acc = function
    | [] -> (
        (* Trailing glue: attach to the last unit. *)
        match (acc, glue) with
        | _, [] | [], _ -> List.rev acc
        | last :: rest, glue ->
            List.rev ({ last with f_stmts = last.f_stmts @ List.rev glue } :: rest))
    | stmt :: tl when is_glue stmt -> go index (stmt :: glue) acc tl
    | stmt :: tl -> go (index + 1) [] (mk index glue stmt :: acc) tl
  in
  (* Each maximal run of whole-node zeros is stably sorted by the zeroed node's shape
     (gh-ocannl-1169): they are unconditional whole-node constant-zero writes with no reads and no
     computation between them, so they commute -- even a repeated node or overlapping storage
     receives the same zeros in any order ([mat_conflict] still keeps a repeated node out of one
     segment) -- and on GPU a zero segment keeps one launch only while its nodes share a lane-plan
     topology ({!zeros_keep_mapping}) -- in statement order a backward pass's gradient zeros
     alternate shapes and would cut at almost every unit. The order is a function of the code alone,
     like the units, so a recorded segmentation replays onto the same units. *)
  let shape u =
    match u.f_sum with
    | Some { s_top_zero = Some tn; _ } -> Indexing.Dims.to_list (Lazy.force tn.Tn.dims)
    | _ -> []
  in
  let sorted =
    List.group (go 0 [] [] stmts) ~break:(fun a b -> not (is_zero_unit a && is_zero_unit b))
    |> List.concat_map ~f:(function
      | u :: _ :: _ as run when is_zero_unit u ->
          List.stable_sort run ~compare:(fun a b ->
              [%compare: int * int list]
                (List.length (shape a), shape a)
                (List.length (shape b), shape b))
      | run -> run)
  in
  (* A unit's statement, between its leading glue and (on the last unit) the trailing glue. *)
  let stmt_of u = List.find_exn u.f_stmts ~f:(fun st -> not (is_glue st)) in
  let rec with_folds = function
    | u :: (v :: _ as rest) when is_zero_unit u ->
        let zero = stmt_of u in
        let fold = fold zero (stmt_of v) in
        let f_fold_proposed = Option.exists fold ~f:snd in
        let f_fold =
          Option.map fold ~f:(fun (expand, _) () ->
              Result.map (expand ()) ~f:(fun expanded ->
                  {
                    (mk u.f_index [] expanded) with
                    f_stmts =
                      List.map u.f_stmts ~f:(fun st -> if phys_equal st zero then expanded else st);
                    f_orig = Some u;
                  }))
        in
        { u with f_fold; f_fold_proposed } :: with_folds rest
    | u :: rest -> u :: with_folds rest
    | [] -> []
  in
  (* Folds pair each zero with the unit that follows it AFTER the sort, so a zero moved away from
     its reduction is simply not foldable (the zero-seed proof needs the reduction next). *)
  with_folds (List.mapi sorted ~f:(fun f_index u -> { u with f_index }))

type derived_segment_state = {
  gs_reads : Set.M(Tn).t;
  gs_writes : Set.M(Tn).t;
  gs_chains : chain_loop list list;
      (** Concatenation of the units' standalone chains, in statement order (the merged code's nest
          order): the baseline for {!aligned_merge}'s no-parallelism-loss guard. *)
}

type ('u, 's) segment = { g_units : 'u funit list; g_kind : segment_class; g_state : 's }

let seg_of_unit (u : derived_unit_analysis funit) :
    (derived_unit_analysis, derived_segment_state) segment =
  let gs_reads, gs_writes =
    match u.f_sum with
    | Some s -> (s.s_reads, s.s_writes)
    | None -> (Set.empty (module Tn), Set.empty (module Tn))
  in
  {
    g_units = [ u ];
    g_kind = u.f_analysis.fa_kind;
    g_state = { gs_reads; gs_writes; gs_chains = u.f_analysis.fa_chains };
  }

let merge_segs ~kind (a : (derived_unit_analysis, derived_segment_state) segment)
    (b : (derived_unit_analysis, derived_segment_state) segment) :
    (derived_unit_analysis, derived_segment_state) segment =
  let units = a.g_units @ b.g_units in
  {
    g_units =
      (match kind with
      | `Solo -> List.map units ~f:(fun u -> Option.value u.f_orig ~default:u)
      | `Normal | `Zeros -> units);
    g_kind = kind;
    g_state =
      {
        gs_reads = Set.union a.g_state.gs_reads b.g_state.gs_reads;
        gs_writes = Set.union a.g_state.gs_writes b.g_state.gs_writes;
        gs_chains = a.g_state.gs_chains @ b.g_state.gs_chains;
      };
  }

(* The within-kernel interference rule of {!analyze_parallel_chains}, reformulated as a cut
   criterion: a materialized node written on one side and touched on the other must not share a
   kernel — unless the merged statements pass the aligned cross-nest analysis without losing
   parallelism ({!aligned_merge}). Local-scratch pairs deliberately do NOT cut — the per-segment
   annotator retains the finer per-thread-privacy analysis for those (and simply declines to
   annotate when it fails). *)
let mat_conflict plc seg (s : stmt_summary) =
  let mat tn = Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device in
  let hits w touched = Set.exists w ~f:(fun tn -> mat tn && Set.mem touched tn) in
  hits seg.g_state.gs_writes (Set.union s.s_reads s.s_writes)
  || hits s.s_writes (Set.union seg.g_state.gs_reads seg.g_state.gs_writes)

(* Whether extending [seg] with [u] keeps one parallelizable kernel: the merged statements pass
   {!analyze_parallel_chains} (its aligned cross-nest rule proves the dependency race-free) AND no
   nest's parallel size shrinks versus its standalone analysis. Alignment may trim linked chains to
   a common prefix; when it would, cutting (a launch boundary, today's behavior) is the better
   default than trading parallelism for one launch — and keeps the fissioned candidates of the
   schedule search at full per-segment parallelism.

   [max_chain] must match the cap the standalone chains ([seg.g_state.gs_chains],
   [u.f_analysis.fa_chains]) were computed under, so the no-loss comparison is arity-for-arity.

   [uniform_shapes] (the [arity_cuts] mode of {!fission_scheduled}): additionally require every
   materialized-writing nest's merged chain to carry the {e same} extent list. The GPU matmul
   sketches emit one geometry at the site's full arity over every such nest of the kernel
   ([companion_geometry], gh-ocannl-521/569), so a nest whose chain cannot follow that arity — a
   reduction over the site's minor axis, an initialization nest of the reduction target — makes
   every sketch seed of the shared segment decline; cutting it apart frees the site (gh-ocannl-574).
   Nests with no materialized writes have empty chains and are exempt, mirroring the coverage
   demand. *)
let aligned_merge ?max_chain ?(uniform_shapes = false) (opt : Low_level.optimized)
    (seg : (derived_unit_analysis, derived_segment_state) segment) (u : derived_unit_analysis funit)
    : bool =
  let llc =
    Low_level.unflat_lines (List.concat_map (seg.g_units @ [ u ]) ~f:(fun u' -> u'.f_stmts))
  in
  match analyze_parallel_chains ?max_chain { opt with llc } with
  | exception Bail -> false
  | merged -> (
      let no_loss =
        match
          List.for_all2 merged (seg.g_state.gs_chains @ u.f_analysis.fa_chains) ~f:(fun m s ->
              (* An uncountable merged chain is at least any countable one; an uncountable separate
                 chain proves no bound. *)
              match (chain_size m, chain_size s) with
              | Some m, Some s -> m >= s
              | None, Some _ -> true
              | _, None -> false)
        with
        | List.Or_unequal_lengths.Ok ok -> ok
        | Unequal_lengths -> false
      in
      no_loss
      &&
      match uniform_shapes with
      | false -> true
      | true -> (
          let extents chain = List.map chain ~f:(fun l -> l.cl_extent) in
          let nonempty c = if List.is_empty c then None else Some (extents c) in
          match List.filter_map merged ~f:nonempty with
          | [] -> true
          | e0 :: rest -> List.for_all rest ~f:(List.equal ( = ) e0)))

(* All tensor nodes a segment's code references — including scope ids' backing tnodes, so the
   filtered traced store retains every entry codegen consults — and whether it reads the merge
   buffer. *)
let code_footprint (llc : Low_level.t) : Set.M(Tn).t * bool =
  let open Low_level in
  let tns = ref (Set.empty (module Tn)) and merge = ref false in
  let add tn = tns := Set.add !tns tn in
  let rec code () llc =
    match llc with
    (* [Tile_mma] names its operand buffers directly; its scalar fallback is not entered. *)
    | Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; _ } ->
        add d_tn;
        add a_tn;
        add b_tn
    | _ ->
        (match llc with
        | Declare_local { id; _ } | Set_local (id, _) -> add id.tn
        | Scan_loop { carried; _ } -> List.iter carried ~f:(fun c -> add c.prev.tn)
        | _ -> Option.iter (direct_write llc) ~f:add);
        fold_stmt_children ~stmt:code ~scalar ~init:() llc
  and scalar () (llsc : scalar_t) =
    Option.iter (direct_read llsc) ~f:(fun (tn, _, _) -> add tn);
    (match llsc with
    | Local_scope { id; _ } | Get_local id -> add id.tn
    | Get_merge_buffer (tn, _) ->
        add tn;
        merge := true
    | _ -> ());
    fold_scalar_children ~stmt:code ~scalar ~init:() llsc
  in
  code () llc;
  (!tns, !merge)

let segment_optimized (full : Low_level.optimized) (llc : Low_level.t) : Low_level.optimized =
  let tns, reads_merge = code_footprint llc in
  {
    Low_level.traced_store =
      Set.fold tns
        ~init:(Map.empty (module Tn))
        ~f:(fun acc tn ->
          match Map.find full.Low_level.traced_store tn with
          | Some data -> Map.add_exn acc ~key:tn ~data
          | None -> acc);
    optimize_ctx = full.Low_level.optimize_ctx;
    llc;
    merge_node = (if reads_merge then full.Low_level.merge_node else None);
    workgroup_shared = Set.filter full.Low_level.workgroup_shared ~f:(Set.mem tns);
    simdgroup_fragments = Set.filter full.Low_level.simdgroup_fragments ~f:(Set.mem tns);
    masked_fragments = Set.filter full.Low_level.masked_fragments ~f:(Set.mem tns);
    swizzled = Map.filter_keys full.Low_level.swizzled ~f:(Set.mem tns);
    pipelined = Map.filter_keys full.Low_level.pipelined ~f:(Set.mem tns);
    privatized_tiles =
      List.filter full.Low_level.privatized_tiles ~f:(fun (_target, tile) -> Set.mem tns tile);
    zero_fringe = Set.filter full.Low_level.zero_fringe ~f:(Set.mem tns);
    flip_candidates = full.Low_level.flip_candidates;
    spliced_rbw = Set.filter full.Low_level.spliced_rbw ~f:(Set.mem tns);
    source = full.Low_level.source;
  }

(* The hardware mapping a schedule gives the loops whose extents [extents] holds (one statement's,
   or one expanded zero's), as [(groups, active)]: the [Grid] groups those loops launch, and their
   iterations executed by distinct threads -- a split lane's padding threads are not work, and the
   [Serial] outer part of a preset split is work one thread repeats. Read off the schedule's ops,
   not the applied code: a probe must not mint the placements or nodes [apply] would. Only a
   statement's OWN loops count, so hardware loops elsewhere in the kernel -- which set its launch
   dimensions -- say nothing about it. A cooperative fold ({!fold_mma_schedule}) counts as a mapping
   no other schedule matches: it is the matrix-unit form of its one nest (gh-ocannl-1126). A
   [Workgroup_reduce] retype shares the workgroup slot of the statement's widest [Workgroup] loop
   rather than adding a dimension -- the lane geometry's cooperative preamble reduction is a sibling
   of its lane on the same [.x] threads (gh-ocannl-1124) -- so it adds threads only past that loop's
   width. {!statement_mappings} reads it per top-level statement of a kernel. *)
let mapping_of_loops extents (sched : schedule) : int * int =
  let open Low_level in
  let hw = function Grid | Workgroup | Workgroup_reduce -> true | _ -> false in
  let times a n = Option.value ~default:Int.max_value (Indexing.Checked.Int.mul a n) in
  let own ty =
    List.filter_map sched ~f:(function
      | Retype { axis; ty = ty' } when equal_axis_type ty ty' -> Hashtbl.find extents axis
      | _ -> None)
  in
  let widest l = List.fold l ~init:1 ~f:max in
  let lane = widest (own Workgroup) and reduce = widest (own Workgroup_reduce) in
  let g, a =
    List.fold sched
      ~init:(1, (reduce + lane - 1) / lane)
      ~f:(fun (g, a) op ->
        match op with
        | Retype { ty = Workgroup_reduce; _ } -> (g, a)
        | Retype { axis; ty } -> (
            match Hashtbl.find extents axis with
            | Some n when equal_axis_type ty Grid -> (times g n, times a n)
            | Some n when hw ty -> (g, times a n)
            | _ -> (g, a))
        | Split { axis; factor; outer; inner; _ } -> (
            match Hashtbl.find extents axis with
            | None -> (g, a)
            | Some n ->
                let blocks = (n + factor - 1) / factor in
                let g = if equal_axis_type outer Grid then times g blocks else g in
                let a =
                  match (hw outer, hw inner) with
                  | true, true -> times a n
                  | false, true -> times a (min factor n)
                  | true, false -> times a blocks
                  | false, false -> a
                in
                (g, a))
        | Fold_mma { query; _ } when Hashtbl.mem extents query -> (Int.max_value, Int.max_value)
        | _ -> (g, a))
  in
  (g, a)

(* {!mapping_of_loops} for each top-level statement of [llc] (comments and noops skipped), over the
   statement's own loops. *)
let statement_mappings (llc : Low_level.t) (sched : schedule) : (int * int) list =
  let open Low_level in
  let stmts = nonempty_stmts llc in
  List.map stmts ~f:(fun stmt ->
      let extents = Hashtbl.create (module Indexing.Symbol) in
      let rec loops () (llc : t) =
        match llc with
        | Tile_mma _ -> ()
        | _ ->
            (match llc with
            | For_loop { index; from_; to_; _ } ->
                (* Credit no parallelism for a width the mapping cannot express. *)
                Hashtbl.set extents ~key:index
                  ~data:(Option.value (loop_trip_count from_ to_) ~default:0)
            | _ -> ());
            fold_stmt_children ~stmt:loops ~scalar:(fun () _ -> ()) ~init:() llc
      in
      loops () stmt;
      mapping_of_loops extents sched)

(* The same pair for each node of a [`Zeros] segment under its zero schedule [sched]
   ({!zero_expansion} or a caller's replacement): the loops are the ones [sched]'s [Expand_zero]
   mints for the node, with the node's extents. A node the schedule does not expand stays a
   whole-node write in a serial kernel, [(1, 1)]. *)
let zero_mappings (tns : Tn.t list) (sched : schedule) : (int * int) list =
  List.map tns ~f:(fun tn ->
      match
        List.find_map sched ~f:(function
          | Expand_zero { tn = tn'; indices } when Tn.equal tn tn' -> Some indices
          | _ -> None)
      with
      | None -> (1, 1)
      | Some indices ->
          let extents = Hashtbl.create (module Indexing.Symbol) in
          List.iter2_exn indices
            (Indexing.Dims.to_list (Lazy.force tn.Tn.dims))
            ~f:(fun key data -> Hashtbl.set extents ~key ~data);
          mapping_of_loops extents sched)

(* Config [gpu_fission_keep_mapping] (gh-ocannl-1126). *)
let gpu_fission_keep_mapping = lazy (Utils.registered_flag ~arg_name:"gpu_fission_keep_mapping")

(* The probes of the schedule-aware merge decision ({!keeps_mapping}): [mp_kernel] is the schedule
   the kernel will actually receive, lanes included unless they are [off]; [mp_lane_trade], under
   [gpu_serial_lanes = admitted] only, the same schedule without the lane geometry (gh-ocannl-1167,
   gh-ocannl-1239). Lazy, so the configuration is read on the first merge probe, not for every
   routine. *)
type mapping_probe = {
  mp_kernel : Low_level.optimized -> schedule;
  mp_lane_trade : (Low_level.optimized -> schedule) option Lazy.t;
}

let mapping_probe ?lane_trade kernel =
  { mp_kernel = kernel; mp_lane_trade = Lazy.from_val lane_trade }

(* Whether a top-level statement has a lane path: the lane extension of its path ({!path_loops}
   [~lanes:true ~preamble_reductions:true] -- the shape alone, whatever the device's economics)
   reaches further than its plain path. A [laneless_nest] is a loop nest without one, which the lane
   geometry can never reach: a kernel holding one beside a lane nest is declined by
   {!lane_geometry}. *)
let lane_path stmt =
  List.length (path_loops ~lanes:true ~preamble_reductions:true stmt)
  > List.length (path_loops stmt)

let laneless_nest stmt = (not (List.is_empty (path_loops stmt))) && not (lane_path stmt)

(* The mapping [sched] gives each of [stmts], taken as one kernel. The schedule is thrown away and
   [stmts] may be a fragment of the kernel that ships, hence {!probing}. *)
let probe_statement_mappings sched (opt : Low_level.optimized) stmts =
  let llc = Low_level.unflat_lines stmts in
  Indexing.discarding_symbols (fun () ->
      statement_mappings llc (probing (fun () -> sched (segment_optimized opt llc))))

(* The schedule-aware half of the merge decision (gh-ocannl-1126): [mapping.mp_kernel] is the
   per-segment default GPU schedule ({!fission_keep_mapping}): the schedule the kernel will actually
   receive, lane plans and lane geometry included -- and a merge the legality rules admit is still
   refused when some statement of the merged kernel gets less of its own mapping than it gets alone:
   fewer groups, or fewer active threads. Both kinds of merge are judged: a dependent one whose
   alignment trims a statement's chain to the common prefix (the composed [v.grad] merged with
   [w_v.grad], which reduces over the positions [v.grad]'s blocks own), and an independent one whose
   kernel no longer admits a statement's geometry (under [cut], the fused dV lane nest merged with
   dK, which is no lane nest; the lm_head logits beside the row max that trims them). A segment's
   statements were each admitted under this test, so comparing every statement with its standalone
   mapping is the same as comparing with the segment before the extension. Per statement, never the
   kernel's largest thread count: one well-mapped nest does not pay for another's lost one.

   Under [gpu_serial_lanes = admitted] ([mp_lane_trade], gh-ocannl-1167) the merge is judged on the
   plain plans instead, so a merge costing a nest nothing but its lanes is taken: the fused dV joins
   dK, both nests with a lane path, and the two merged on the plain plan beat dV cut apart onto its
   lanes on HIP. That trade is between nests with a lane path. A kernel that would also hold a loop
   nest with no lane path at all ({!laneless_nest}: a row statistic sharing the forward value pass's
   plain chain) declines the lanes for a neighbour that could never take them, which no measurement
   backs and which would cost the forward value pass its ~13% (gh-ocannl-1239). So such a merge must
   ALSO pass on [mp_kernel], except that a statement of the segment may keep the mapping it already
   has there: a lane nest the trade already took off its lanes loses nothing more to the lane-less
   neighbour. The admitted merges are thus a subset of the plain-plan ones.

   A mapping cut needs no retest after scope-local resolution ({!resolve_scope_crossings}). A cut
   whose new segment cannot replicate its scope-local definitions -- a unit between the definition
   and the cut writes a tensor the definition reads -- is merged back into a serial [`Solo] kernel,
   but the merge the cut refused would have been serial too: the writer then sits inside the merged
   segment (else resolution merges the legality-only segmentation back as well), together with the
   definition or its replica, a bare statement reading the node a nest writes -- which
   {!analyze_parallel_chains} declines (the bare group has no chain, so the alignment trims the
   component to nothing). If that analysis ever admits such a pair, a merged-back mapping cut has to
   take the refused merge instead. *)
let keeps_mapping ~(mapping : mapping_probe) ~standalone (opt : Low_level.optimized) seg
    (u : _ funit) =
  let units = seg.g_units @ [ u ] in
  let probe sched units =
    probe_statement_mappings sched opt (List.concat_map units ~f:(fun u' -> u'.f_stmts))
  in
  let keeps (g, a) (g0, a0) = g >= g0 && a >= a0 in
  let kept sched =
    match List.zip (probe sched units) (List.map units ~f:(standalone sched)) with
    | Unequal_lengths -> true
    | Ok pairs -> List.for_all pairs ~f:(fun (m, alone) -> keeps m alone)
  in
  match Lazy.force mapping.mp_lane_trade with
  | None -> kept mapping.mp_kernel
  | Some plain -> (
      kept plain
      &&
      let stmts = List.concat_map units ~f:(fun u' -> u'.f_stmts) in
      (not (List.exists stmts ~f:lane_path && List.exists stmts ~f:laneless_nest))
      ||
      let before = lazy (probe mapping.mp_kernel seg.g_units) in
      let n_before = List.length seg.g_units in
      match
        List.zip (probe mapping.mp_kernel units) (List.map units ~f:(standalone mapping.mp_kernel))
      with
      | Unequal_lengths -> true
      | Ok pairs ->
          List.for_alli pairs ~f:(fun i (m, alone) ->
              keeps m alone
              || i < n_before
                 && Option.exists (List.nth (Lazy.force before) i) ~f:(fun b -> keeps m b)))

(* The [`Zeros] half (gh-ocannl-1169): a zero segment shares ONE launch too, and {!zero_expansion}'s
   lane plans need one common topology across its nodes and a union launch within twice the largest
   node's own, or every node falls back to the two-loop presets -- the training step's 147 gradient
   zeros, of a dozen shapes, all did. So a zero joins a zero segment only when no node of the merged
   segment gets less of its own mapping under [zero_sched] than it gets alone, the rule
   {!keeps_mapping} applies to nests. *)
let zeros_keep_mapping ~zero_sched seg (u : _ funit) standalone =
  let tns =
    List.filter_map (seg.g_units @ [ u ]) ~f:(fun u' ->
        Option.bind u'.f_sum ~f:(fun s -> s.s_top_zero))
  in
  let merged = Indexing.discarding_symbols (fun () -> zero_mappings tns (zero_sched tns)) in
  List.for_all2_exn merged (List.map tns ~f:standalone) ~f:(fun (g, a) (g0, a0) ->
      g >= g0 && a >= a0)

let group_units ?max_chain ~arity_cuts ~fold_zeros ?mapping ~zero_sched (opt : Low_level.optimized)
    (units : derived_unit_analysis funit list) :
    ((derived_unit_analysis, derived_segment_state) segment list, refusal) Result.t =
  let plc = opt.Low_level.optimize_ctx.placements in
  let close cur acc = match cur with None -> acc | Some seg -> seg :: acc in
  (* Zeros are judged only where nests are: the schedule-aware merge rule is on. *)
  let zero_sched = Option.map mapping ~f:(fun _ -> zero_sched) in
  let zero_alone =
    let memo = Hashtbl.create (module Tn) in
    fun zero_sched tn ->
      Hashtbl.find_or_add memo tn ~default:(fun () ->
          List.hd_exn
            (Indexing.discarding_symbols (fun () -> zero_mappings [ tn ] (zero_sched [ tn ]))))
  in
  (* One standalone probe per unit, taken only when a merge is judged. An expanded zero shares its
     [f_index] with its whole-node [`Zeros] original, so the key carries the kind. *)
  let standalone =
    (* Keyed by the probe too: an [admitted] merge asks both of its probes (gh-ocannl-1239). *)
    let memo = Hashtbl.create (module Int) in
    fun sched (u : derived_unit_analysis funit) ->
      let key =
        (2 * u.f_index) + match u.f_analysis.fa_kind with `Zeros -> 1 | `Normal | `Solo -> 0
      in
      let probes = Hashtbl.find_or_add memo key ~default:(fun () -> ref []) in
      match List.Assoc.find !probes sched ~equal:phys_equal with
      | Some m -> m
      | None ->
          let m =
            match probe_statement_mappings sched opt u.f_stmts with [ m ] -> m | _ -> (1, 1)
          in
          probes := (sched, m) :: !probes;
          m
  in
  let mergeable seg s u =
    (* In [arity_cuts] mode even a conflict-free extension must pass the uniform-shape rule: an
       unrelated nest of a different arity (the reduction target's initialization) fails the
       sketches' companion coverage just like a trimmed one. *)
    if arity_cuts then aligned_merge ?max_chain ~uniform_shapes:true opt seg u
    else
      ((not (mat_conflict plc seg s)) || aligned_merge ?max_chain opt seg u)
      && Option.for_all mapping ~f:(fun mapping -> keeps_mapping ~mapping ~standalone opt seg u)
  in
  (* gh-ocannl-1343: a whole-node [Zero_out] of scratch (a non-materialized node, so a [`Normal]
     unit the conflict rule never cuts) belongs with the unit that accumulates into it. Joined to
     the preceding segment while that unit cuts, the zero leaves its node crossing the boundary: the
     crossing is promoted to [On_device], and the promoted zero, a bare materialized write, bails
     the annotation of BOTH segments -- which then coalesce into one serial kernel. So such a zero
     joins the current segment only when the next unit, touching the node, would join it too. A next
     unit that cannot join a [`Normal] segment at all -- a [`Solo] one, whose accesses are unknown
     when it is opaque to the analysis -- splits the zero off whenever it may touch the node (review
     round 2): the zero then shares the serial unit's fate instead of the preceding segment's. *)
  let scratch_zero (u : _ funit) =
    match List.concat_map u.f_stmts ~f:Low_level.nonempty_stmts with
    | [ Low_level.Zero_out tn ]
      when not (Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device) ->
        Some tn
    | _ -> None
  in
  let touches tn ~reads ~writes = Set.mem reads tn || Set.mem writes tn in
  let splits_from_user seg u next =
    match (scratch_zero u, next) with
    | Some tn, v :: _
      when not (touches tn ~reads:seg.g_state.gs_reads ~writes:seg.g_state.gs_writes) -> (
        match (v.f_analysis.fa_kind, v.f_sum) with
        | `Normal, Some s' ->
            touches tn ~reads:s'.s_reads ~writes:s'.s_writes
            && not (mergeable (merge_segs ~kind:`Normal seg (seg_of_unit u)) s' v)
        | `Normal, None -> false
        | (`Solo | `Zeros), f_sum ->
            Option.for_all f_sum ~f:(fun s' -> touches tn ~reads:s'.s_reads ~writes:s'.s_writes))
    | _ -> false
  in
  let rec go cur acc = function
    | [] -> List.rev (close cur acc)
    | u :: tl -> (
        match (cur, u.f_analysis.fa_kind, u.f_sum) with
        | Some ({ g_kind = `Normal; _ } as seg), `Normal, Some s
          when mergeable seg s u && not (splits_from_user seg u tl) ->
            go (Some (merge_segs ~kind:`Normal seg (seg_of_unit u))) acc tl
        | Some ({ g_kind = `Zeros; _ } as seg), `Zeros, Some s
          when (not (mat_conflict plc seg s))
               && Option.for_all zero_sched ~f:(fun zero_sched ->
                   zeros_keep_mapping ~zero_sched seg u (zero_alone zero_sched)) ->
            go (Some (merge_segs ~kind:`Zeros seg (seg_of_unit u))) acc tl
        | _ -> go (Some (seg_of_unit u)) (close cur acc) tl)
  in
  (* The zero fold (gh-ocannl-1175), as a pass over the finished segmentation: a singleton
     whole-node zero segment folds, expanded, into the segment of the reduction it initializes only
     when that WHOLE segment re-admits every one of its units with the zero at its head. So the fold
     removes the zero's launch and changes nothing else -- no segment is cut, no other merge
     appears. Folding while grouping instead let the expanded zero join the preceding segment and
     bridge sibling reductions its whole-node form had kept apart: the q and k projections of a GPT2
     layer, merged into one kernel no matmul sketch reaches, doubled the tuned CUDA step
     (staging#934, reverted). The decision is a probe that leaves no symbol trace; only a committed
     fold builds the expansion for real (the decision does not depend on symbol names). *)
  let readmits z seg =
    match z.f_analysis.fa_kind with
    | `Normal ->
        Option.is_some
          (List.fold_until seg.g_units ~init:(seg_of_unit z)
             ~f:(fun acc u ->
               match u.f_sum with
               | Some s when mergeable acc s u ->
                   Continue (merge_segs ~kind:`Normal acc (seg_of_unit u))
               | _ -> Stop None)
             ~finish:Option.some)
    | `Zeros | `Solo -> false
  in
  let rec fold_pass = function
    | ({ g_kind = `Zeros; g_units = [ { f_fold = Some expand; f_fold_proposed = true; _ } ]; _ } as
       zeros)
      :: ({ g_kind = `Normal; _ } as seg)
      :: rest ->
        let open Result_syntax in
        let* admits =
          Indexing.discarding_symbols (fun () ->
              let+ expanded = expand () in
              readmits expanded seg)
        in
        if admits then
          (* Preserve the pre-Result right-to-left [::] minting order: evaluate the tail's accepted
             folds before committing this fold's [expand ()] so freshly minted [Expand_zero] symbol
             IDs stay identical to the base (gh-ocannl-1463). *)
          let* tail = fold_pass rest in
          let+ expanded = expand () in
          let merged =
            List.fold seg.g_units ~init:(seg_of_unit expanded) ~f:(fun acc u ->
                merge_segs ~kind:`Normal acc (seg_of_unit u))
          in
          merged :: tail
        else
          let+ tail = fold_pass (seg :: rest) in
          zeros :: tail
    | seg :: rest ->
        let open Result_syntax in
        let+ tail = fold_pass rest in
        seg :: tail
    | [] -> Ok []
  in
  let segs = go None [] units in
  if fold_zeros then fold_pass segs else Ok segs

(** {3 Scope-local replication across segments (option (b) v2)} *)

exception Unfissionable
(* Malformed scope-local shape (a scope id referenced with no defining statement before it, or a
   merge cascade reaching the first segment): the driver falls back to single-kernel compilation.
   Repairable crossings do not raise — they return [None] from [plan_replicas] and merge their
   segment range instead. *)

(* Def units of scope id [id] strictly before unit index [limit]: the declaring unit and every unit
   that [Set_local]s it from outside. *)
let def_units_of (units : 'u funit array) ~limit id =
  Array.to_list units
  |> List.filter ~f:(fun u ->
      u.f_index < limit
      &&
      match u.f_sum with
      | None -> false
      | Some s ->
          List.mem s.s_scope_declares id ~equal:Low_level.equal_scope_id
          || List.mem s.s_scope_writes id ~equal:Low_level.equal_scope_id)

(* The replica set for one segment: transitive closure of def units over the scope ids they read
   themselves. Returns [None] when replication is invalid — a def unit writes tensors or is opaque,
   or a unit between the (earliest) def and the segment start writes a tensor some def reads (the
   replica would compute a different value than the original definition did). *)
let plan_replicas (units : 'u funit array) ~seg_start (ext_ids : Low_level.scope_id list) :
    'u funit list option =
  let module SId = struct
    let equal = Low_level.equal_scope_id
  end in
  let rec closure needed_ids collected =
    match needed_ids with
    | [] -> collected
    | id :: rest ->
        let defs = def_units_of units ~limit:seg_start id in
        if List.is_empty defs then raise Unfissionable;
        let fresh = List.filter defs ~f:(fun d -> not (List.mem collected d ~equal:phys_equal)) in
        let more_ids =
          List.concat_map fresh ~f:(fun d ->
              match d.f_sum with None -> [] | Some s -> s.s_scope_reads)
          |> List.filter ~f:(fun id' ->
              (not (List.mem rest id' ~equal:SId.equal))
              && not
                   (List.exists collected ~f:(fun d ->
                        match d.f_sum with
                        | None -> false
                        | Some s -> List.mem s.s_scope_declares id' ~equal:SId.equal)))
        in
        closure (rest @ more_ids) (collected @ fresh)
  in
  match closure ext_ids [] with
  | [] -> Some []
  | defs ->
      let defs = List.sort defs ~compare:(fun a b -> Int.compare a.f_index b.f_index) in
      let valid =
        List.for_all defs ~f:(fun d ->
            match d.f_sum with None -> false | Some s -> Set.is_empty s.s_writes)
        &&
        let def_reads =
          List.fold defs
            ~init:(Set.empty (module Tn))
            ~f:(fun acc d -> match d.f_sum with None -> acc | Some s -> Set.union acc s.s_reads)
        in
        let earliest = (List.hd_exn defs).f_index in
        Array.for_all units ~f:(fun u ->
            u.f_index <= earliest || u.f_index >= seg_start
            ||
            match u.f_sum with
            | None -> false
            | Some s -> Set.is_empty (Set.inter s.s_writes def_reads))
      in
      if valid then Some defs else None

(* External scope ids a segment references: read or written by its units but not declared by an
   earlier unit of the same segment (statement order is preserved, so any in-segment declaration
   precedes in-segment uses of well-formed code). *)
let seg_external_ids seg =
  let declared =
    List.concat_map seg.g_units ~f:(fun u ->
        match u.f_sum with None -> [] | Some s -> s.s_scope_declares)
  in
  List.concat_map seg.g_units ~f:(fun u ->
      match u.f_sum with None -> [] | Some s -> s.s_scope_reads @ s.s_scope_writes)
  |> List.filter ~f:(fun id -> not (List.mem declared id ~equal:Low_level.equal_scope_id))
  |> List.dedup_and_sort ~compare:Low_level.compare_scope_id

(* Resolve scope-local crossings: per segment, either a replica plan or a forced merge of the
   def..use segment range (the merged segment runs serially — exactly today's behavior for that
   region). Restarts after each merge; terminates because the segment count strictly decreases. *)
let rec resolve_scope_crossings (units : derived_unit_analysis funit array)
    (segs : (derived_unit_analysis, derived_segment_state) segment list) :
    (derived_unit_analysis, derived_segment_state) segment list
    * derived_unit_analysis funit list list =
  let plans =
    List.map segs ~f:(fun seg ->
        let ext = seg_external_ids seg in
        if List.is_empty ext then `Replicas []
        else
          let seg_start = (List.hd_exn seg.g_units).f_index in
          match plan_replicas units ~seg_start ext with
          | Some defs -> `Replicas defs
          | None -> `Merge_back seg_start)
  in
  match List.findi plans ~f:(fun _ -> function `Merge_back _ -> true | `Replicas _ -> false) with
  | None ->
      (segs, List.map plans ~f:(function `Replicas defs -> defs | `Merge_back _ -> assert false))
  | Some (j, _) ->
      (* Merge from the segment holding the earliest def through segment [j]. We do not know the def
         segment without re-running the failed plan; merging [j] with its predecessor is the minimal
         step that makes progress and re-checks. *)
      if j = 0 then raise Unfissionable
      else
        let before = List.take segs (j - 1) in
        let merged =
          match List.drop segs (j - 1) with
          | a :: b :: rest -> merge_segs ~kind:`Solo a b :: rest
          | _ -> assert false
        in
        resolve_scope_crossings units (before @ merged)

(* Per segment (units + replicas): the (reads, writes) tensor-node footprint. *)
let seg_footprints (segs_with_replicas : (('u, 's) segment * 'u funit list) list) :
    (Set.M(Tn).t * Set.M(Tn).t) list =
  List.map segs_with_replicas ~f:(fun (seg, replicas) ->
      List.fold (replicas @ seg.g_units)
        ~init:(Set.empty (module Tn), Set.empty (module Tn))
        ~f:(fun (r, w) u ->
          match u.f_sum with
          | None -> (r, w)
          | Some s -> (Set.union r s.s_reads, Set.union w s.s_writes)))

let crosses_segments segs_with_replicas tn =
  List.count (seg_footprints segs_with_replicas) ~f:(fun (r, w) -> Set.mem r tn || Set.mem w tn)
  >= 2

(* A placement a launch boundary needs: [pr_node] outlives the kernel that writes it. Fission
   carries its promotions as a list and applies them to the placement it was given, so a promotion
   no surviving boundary needs is left out rather than undone, and a refused or failing fission has
   nothing to restore. *)
type promotion = { pr_node : Tn.t; pr_by : Tn.provenance }

let promoted_placements plc { pr_node; pr_by } =
  match Tn.Placements.get plc pr_node with
  | Some (Tn.On_device, _) -> Ok plc
  | None | Some ((Local | Never_virtual), _) -> Tn.Placements.propose plc pr_node On_device pr_by
  | Some ((Virtual | Effectively_constant), _) ->
      (* invariant: only routine-scoped scratch is eligible for promotion across a cut. *)
      invalid_arg
        (Stdlib.Format.asprintf
           "Schedule.fission: %a is virtual or constant, not routine-scoped scratch"
           Tn.Debug_name.pp (Tn.debug_name pr_node))

(* Whether [pr] is refused: the lineage committed the node as routine-scoped scratch. *)
let is_pinned plc pr = Result.is_error (promoted_placements plc pr)

let committed_scratch plc tn =
  Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.Local
  && is_pinned plc { pr_node = tn; pr_by = Low_level.settled_by }

let promote (opt : Low_level.optimized) promotions : (Low_level.optimized, refusal) Result.t =
  Result_syntax.(
    let+ placements =
      List.fold_result promotions ~init:opt.optimize_ctx.placements ~f:(fun plc pr ->
          Result.map_error (promoted_placements plc pr) ~f:(fun refused ->
              let why =
                match refused with
                | Tn.Placements.Already_sealed { inherited_by; _ } ->
                    "the lineage already placed it Local ("
                    ^ Tn.provenance_to_string inherited_by
                    ^ ")"
                | refused -> Sexp.to_string_hum (Tn.Placements.sexp_of_refusal refused)
              in
              Schedule_outcome.Illegal_schedule
                {
                  check = "Schedule.fission_promotion";
                  detail =
                    Stdlib.Format.asprintf
                      "%a crosses a kernel boundary but cannot be promoted to On_device: %s"
                      Tn.Debug_name.pp (Tn.debug_name pr.pr_node) why;
                }))
    in
    { opt with optimize_ctx = { opt.optimize_ctx with placements } })

(* The written nodes whose accesses (including replicas') span segments: kernel-local arrays do not
   survive a launch boundary. A [Never_virtual] node can look materialized to the size heuristic
   while remaining eligible for [Fuse_epilogue]'s shared placement (gh-ocannl-2347). They are
   promoted before per-segment schedules are computed so geometry and fusion both see the persistent
   allocation. *)
let crossing_promotions plc (segs_with_replicas : (('u, 's) segment * 'u funit list) list) :
    promotion list =
  let footprints = seg_footprints segs_with_replicas in
  let written =
    List.fold footprints ~init:(Set.empty (module Tn)) ~f:(fun acc (_, w) -> Set.union acc w)
  in
  let touched = List.map footprints ~f:(fun (r, w) -> Set.union r w) in
  Set.to_list written
  |> List.filter ~f:(fun tn ->
      (not (settled_on_device plc tn)) && List.count touched ~f:(fun t -> Set.mem t tn) >= 2)
  |> List.map ~f:(fun tn -> { pr_node = tn; pr_by = Site "177:fission-multi-segment" })

let seg_llc replicas seg =
  Low_level.unflat_lines (List.concat_map (replicas @ seg.g_units) ~f:(fun u -> u.f_stmts))

(* Statement-crossing [Local] intermediates: a nest whose only writes land in [Local] scratch gets
   no parallel chain — the annotator's coverage property quantifies over {e materialized} writes —
   and Local producer/consumer edges deliberately do not cut, so such producers either drag their
   whole segment down to a serial 1x1 launch (when no materialized-writing nest shares it, e.g. a
   softmax max/denominator pair feeding a scalar loss) or are redundantly re-executed by every
   hardware thread of an annotated kernel (e.g. layer-norm statistics). Small reduction
   intermediates land exactly here: [most_local_materialized_mode] keeps any node under the stack
   threshold [Local]. Promoting the statement-crossing ones to [On_device] up front lets the
   ordinary materialized machinery apply — chains qualify, [mat_conflict] cuts, aligned merges keep
   single kernels — with the fission boundary supplying the synchronization. Within-statement
   scratch is untouched, and so is a [Local] the lineage committed. The segments are placed with the
   promotions a boundary turned out to need ({!finalize_segments}) — leaving the others out is sound
   because schedules computed under the stricter materialized view remain valid for a [Local]
   node. *)
let statement_crossing_promotions plc (stmts : Low_level.t list) : promotion list =
  let summaries = List.map stmts ~f:(summarize_stmt plc) in
  let footprints = List.map stmts ~f:(fun s -> fst (code_footprint s)) in
  let crossing tn i = List.existsi footprints ~f:(fun j fp -> j <> i && Set.mem fp tn) in
  List.concat_mapi summaries ~f:(fun i -> function
    | None -> []
    | Some s ->
        Set.to_list s.s_writes
        |> List.filter_map ~f:(fun tn ->
            let pr = { pr_node = tn; pr_by = Site "178:fission-live-range-crossing" } in
            let eligible =
              match Tn.Placements.get plc tn with
              | Some ((Virtual | Effectively_constant | On_device), _) -> false
              | Some ((Local | Never_virtual), _) | None ->
                  not (Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device)
            in
            Option.some_if (eligible && crossing tn i && not (is_pinned plc pr)) pr))
  |> List.dedup_and_sort ~compare:(fun a b -> Tn.compare a.pr_node b.pr_node)

(* Where lanes are only [Lanes_admitted] (gh-ocannl-1167), a merge between nests the lanes can reach
   is judged on the plain plans: a merge that costs a nest nothing but its lanes is taken, and the
   kernel it lands in keeps them wherever it still admits them. A merge bringing in a nest the lanes
   can never reach is judged on the lanes too (gh-ocannl-1239, {!keeps_mapping}). *)
let fission_keep_mapping ~is_gpu ~limits =
  if is_gpu && Lazy.force gpu_fission_keep_mapping then
    let mode = lazy (serial_lanes_for limits) in
    let lanes = lazy (not (equal_serial_lanes (Lazy.force mode) Lanes_off)) in
    Some
      {
        mp_kernel = (fun opt -> default_gpu ~lanes:(Lazy.force lanes) ~limits opt);
        mp_lane_trade =
          lazy
            (Option.some_if
               (equal_serial_lanes (Lazy.force mode) Lanes_admitted)
               (fun opt -> default_gpu ~lanes:false ~limits opt));
      }
  else None

(* The expanded form of a whole-node [zero] that {!group_units} may fold into the reduction [next]
   that it initializes: [next] owns every cell under the shared zero-seed proof, and the supplied
   policy distributes the zero (CPU and below-threshold zeroing keep their whole-node form). It
   reuses Expand_zero itself, withholding the hardware geometry: the folded segment's own schedule
   maps the per-cell nest together with the reduction, as the sketch families' zero companions. *)
let reduction_zero_fold ?zero_sched (opt : Low_level.optimized) (zero : Low_level.t)
    (next : Low_level.t) : ((unit -> (Low_level.t, refusal) Result.t) * bool) option =
  match zero with
  | Low_level.Zero_out tn when Option.is_some (Low_level.zero_seed_candidate tn next) ->
      (* The expansion is a function of the proven target alone, so derived and replayed folds mint
         the same code whatever the policy; the policy (asked without keeping the symbols its
         schedule mints) only decides whether a NEW fold is proposed. Replay omits [zero_sched]. *)
      let expand () =
        Result.map
          (probe_opt_op { opt with llc = zero } (fst (expand_zero ~tn)))
          ~f:(fun expanded -> expanded.Low_level.llc)
      in
      let proposed =
        Option.value_map zero_sched ~default:false ~f:(fun zero_sched ->
            Indexing.discarding_symbols (fun () ->
                List.exists (zero_sched [ tn ]) ~f:(function
                  | Expand_zero { tn = target; _ } -> Tn.equal tn target
                  | _ -> false)))
      in
      Some (expand, proposed)
  | _ -> None

(* gh-ocannl-1480: [`Unfolded] is the unfissioned routine (a one-segment segmentation) whose head is
   a whole-node zero left as it is although its fold is provable. Without it a replay could not tell
   that segment from a folded one -- a [`Normal] segment opening with a [`Zeros] unit, which it
   rebuilds expanded -- and replayed every such single-kernel winner as code it was not timed as. *)
type segment_kind = [ segment_class | `Unfolded ] [@@deriving sexp, equal]
type segmentation = (segment_kind * int) list [@@deriving sexp, equal]
type fission_segment = segment_class * Low_level.optimized * schedule * Low_level.optimized

let segment_class : segment_kind -> segment_class = function
  | `Unfolded -> `Normal
  | #segment_class as k -> k

let misfit_segmentation what =
  refuse ~check:"Schedule.fission_segmented" ("the recorded segmentation " ^ what)

(* The segments a recorded plan cuts [units] into ([units] it covers exactly, checked by the
   caller): consecutive runs of the plan's lengths, each of the plan's kind. *)
let segments_of_plan (units : 'u funit list) (plan : segmentation) :
    (('u, unit) segment list, refusal) Result.t =
  let rec go rest acc = function
    | [] -> Ok (List.rev acc)
    | (kind, n) :: plan_rest -> (
        match List.split_n rest n with
        | u :: us, rest when n > 0 ->
            (* A [`Normal] segment opening with a whole-node zero is a folded one ({!group_units}):
               only the fold puts a [`Zeros] unit at a [`Normal] segment's head -- the unfissioned
               routine's one segment included, which {!fission_segmented}'s fallback records as
               [`Unfolded] when its head zero stayed whole (gh-ocannl-1480). *)
            let open Result_syntax in
            let* u =
              match (kind, u) with
              | `Normal, { f_fold = Some expand; _ } when is_zero_unit u -> expand ()
              | _ -> Ok u
            in
            let kind = segment_class kind in
            go rest ({ g_units = u :: us; g_kind = kind; g_state = () } :: acc) plan_rest
        | _ -> misfit_segmentation "has an empty segment")
  in
  go units [] plan

(* A scatter statement {!packetize_scatter} rewrites, as its recognizer matched it: what the packet
   nests are built from. *)
type scatter_packet_site = {
  sp_tn : Tn.t;
  sp_idcs : Indexing.Index_vec.t;
  sp_dyn_axis : int;
  sp_selector : Low_level.scalar_t;
  sp_guard : Low_level.scalar_arg option;
  sp_debug : string;
  sp_channel : Indexing.symbol;
  sp_channels : int;
  sp_position : Indexing.symbol;
  sp_positions : int;
  sp_outer : (Indexing.symbol * int) list;
  sp_rows : int;
  sp_packets : int;
  sp_mask_dims : int array;
  sp_update : Low_level.scalar_t -> Low_level.scalar_t;
}

(* Positions per mask word: one bit each. *)
let scatter_packet_size = 16

(* The scatter statement {!packetize_scatter} rewrites, or [None]: a read-only match that mints
   nothing. *)
let scatter_packet_site ~plc ~min_parallel (stmt : Low_level.t) : scatter_packet_site option =
  let open Low_level in
  let exception Decline in
  let independent tn =
    Option.is_none (Tn.slice_of tn) && Option.is_none (Tn.Placements.alias_of_open plc tn)
  in
  try
    let rec peel loops = function
      | For_loop { index; from_ = 0; to_; axis = Serial; body } when to_ >= 0 && to_ < 4096 ->
          peel ((index, to_ + 1) :: loops) body
      | guarded -> (List.rev loops, guarded)
    in
    let loops, guarded = peel [] stmt in
    let guard, leaf =
      match guarded with If { cond; body } -> (Some cond, body) | leaf -> (None, leaf)
    in
    match (List.rev loops, leaf) with
    | ( (channel, channels) :: (position, positions) :: outer_rev,
        Set_dynamic { tn; idcs; dyn_axis; dyn_value = selector, prec; llsc; debug } )
      when List.length outer_rev <= 1
           && channels >= 32 && channels <= 1024 && positions >= scatter_packet_size
           && Indexing.Index_vec.length idcs = 2
           && (dyn_axis = 0 || dyn_axis = 1) ->
        let dims = Lazy.force tn.Tn.dims in
        let other_axis = 1 - dyn_axis in
        if
          Indexing.Dims.length dims <> 2
          || Indexing.Dims.get dims other_axis <> channels
          || (not
                (Indexing.equal_axis_index
                   (Indexing.Index_vec.get idcs other_axis)
                   (Iterator channel)))
          || (not (Indexing.equal_axis_index (Indexing.Index_vec.get idcs dyn_axis) (Fixed_idx 0)))
          || (not (Ops.equal_prec (Lazy.force tn.Tn.storage_prec) Ops.single))
          || (not (independent tn))
          || not (Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device)
        then raise Decline;
        let rows = Indexing.Dims.get dims dyn_axis in
        let outer = List.rev outer_rev in
        let tokens = List.fold outer ~init:positions ~f:(fun n (_, extent) -> n * extent) in
        if rows < 32 || rows > 4096 || tokens < 128 || tokens > 4096 || rows * tokens > 4_194_304
        then raise Decline;
        (* A storage-typed integer read needs exactly the address cast used by Set_dynamic. The
           original guard, when present, still sees the selector at its own precision. *)
        (match (selector, Ops.prec_family prec) with
        | Get (ids, _), Ops.Scalar_integer when Ops.equal_prec (Lazy.force ids.Tn.storage_prec) prec
          ->
            ()
        | _ -> raise Decline);
        let plain_index = function
          | Indexing.Fixed_idx _ | Iterator _ | Affine _ -> true
          | Concat _ | Sub_axis -> false
        in
        let rec plain_scalar = function
          | Constant _ | Constant_bits _ -> true
          | Embed_index idx -> plain_index idx
          | Get (src, idx) ->
              (not (Tn.equal tn src))
              && independent src
              && Indexing.Index_vec.for_all idx ~f:plain_index
          | Unop (_, (x, _)) -> plain_scalar x
          | Round_read (r, _) -> plain_scalar (scalar_of_read r)
          | Binop (_, (x, _), (y, _)) -> plain_scalar x && plain_scalar y
          | Ternop (_, (x, _), (y, _), (z, _)) -> plain_scalar x && plain_scalar y && plain_scalar z
          | Get_local _ | Get_dynamic _ | Get_merge_buffer _ | Local_scope _ -> false
        in
        (* A guard on a loop coordinate can make a payload access legal. Keep the rewrite to the
           one-hot selector's range tests, which prove no such bound. *)
        let rec selector_guard = function
          | Binop (Ops.And, (a, _), (b, _)) -> selector_guard a && selector_guard b
          | Binop (Ops.Cmple, (Constant zero, _), (id, _)) ->
              Float.equal zero 0. && equal_scalar_t id selector
          | Binop (Ops.Cmplt, (id, _), (Constant bound, _)) ->
              Float.equal bound (Float.of_int rows) && equal_scalar_t id selector
          | _ -> false
        in
        if
          (not (plain_scalar selector))
          || List.mem
               (scalar_value_syms ~locals:(Hashtbl.create (module Int)) selector)
               channel ~equal:Indexing.equal_symbol
          || not (Option.for_all guard ~f:(fun (g, _) -> selector_guard g))
        then raise Decline;
        let self_read = function
          | Get_dynamic { tn = src; idcs = read; dyn_axis = axis; dyn_value = v, p } ->
              Tn.equal tn src && axis = dyn_axis
              && Indexing.Index_vec.equal read idcs
              && Ops.equal_prec p prec && equal_scalar_t v selector
          | _ -> false
        in
        let update =
          match llsc with
          | Binop (Ops.Add, (lhs, p), ((rhs, _) as arg))
            when self_read lhs && plain_scalar rhs && not (mentions_rng_conversion rhs) ->
              fun acc -> Binop (Ops.Add, (acc, p), arg)
          | Binop (Ops.Add, ((lhs, _) as arg), (rhs, p))
            when self_read rhs && plain_scalar lhs && not (mentions_rng_conversion lhs) ->
              fun acc -> Binop (Ops.Add, arg, (acc, p))
          | _ -> raise Decline
        in
        let packets = (positions + scatter_packet_size - 1) / scatter_packet_size in
        let dims = Array.of_list (List.map outer ~f:snd @ [ packets; rows ]) in
        if Int.min (Array.fold dims ~init:1 ~f:( * )) (rows * channels) < min_parallel then
          raise Decline;
        Some
          {
            sp_tn = tn;
            sp_idcs = idcs;
            sp_dyn_axis = dyn_axis;
            sp_selector = selector;
            sp_guard = guard;
            sp_debug = debug;
            sp_channel = channel;
            sp_channels = channels;
            sp_position = position;
            sp_positions = positions;
            sp_outer = outer;
            sp_rows = rows;
            sp_packets = packets;
            sp_mask_dims = dims;
            sp_update = update;
          }
    | _ -> raise Decline
  with Decline -> None

(* The mask-building nest and the per-row, per-channel apply nest replacing [sp]'s statement,
   together with the updated [traced_store] registering the minted On_device mask node. *)
let scatter_packet_nests ~(traced_store : Low_level.traced_store) (sp : scatter_packet_site) :
    Low_level.t list * Low_level.traced_store =
  let open Low_level in
  let {
    sp_tn = tn;
    sp_idcs = idcs;
    sp_dyn_axis = dyn_axis;
    sp_selector = selector;
    sp_guard = guard;
    sp_debug = debug;
    sp_channel = channel;
    sp_channels = channels;
    sp_position = position;
    sp_positions = positions;
    sp_outer = outer;
    sp_rows = rows;
    sp_packets = packets;
    sp_mask_dims = dims;
    sp_update = update;
  } =
    sp
  in
  let compare_prec = Ops.index_prec () in
  let masks =
    new_tile ~role:Minted_device ~site:(Site "2443:scatter-mask") (Tn.Specified Ops.uint32)
      ~label:"scatter_mask" ~owner:tn dims
  in
  (* Scratch placement belongs to this fresh node. If fission or replay declines, nothing in the
     caller's placement table keeps the discarded node alive. *)
  let traced_store =
    Map.add_exn traced_store ~key:masks
      ~data:
        {
          (default_traced_array masks) with
          has_assignment = true;
          read_by_other = true;
          is_accessing = true;
        }
  in
  let it s = Indexing.Iterator s in
  let index s = Embed_index (it s) in
  let loop (index, extent) body =
    For_loop { index; from_ = 0; to_ = extent - 1; axis = Serial; body }
  in
  let nest loops body = List.fold_right loops ~init:body ~f:loop in
  let word = Ops.uint32 in
  let uint n = (Constant (Float.of_int n), word) in
  let bin op a b = Binop (op, (a, word), (b, word)) in
  let zero = fst (uint 0) and one = fst (uint 1) and two = fst (uint 2) in
  let when_ cond body = If { cond = (cond, word); body } in
  let read_word id = Get_local id in
  let declare id = Declare_local { id; needs_init = true } in
  let mask_idcs outer packet row =
    Indexing.Index_vec.of_list (List.map outer ~f:(fun (s, _) -> it s) @ [ it packet; it row ])
  in
  let build_outer = List.map outer ~f:(fun (s, extent) -> (s, (Indexing.get_symbol (), extent))) in
  let build_loops = List.map build_outer ~f:snd in
  let packet = Indexing.get_symbol () and row = Indexing.get_symbol () in
  let bit = Indexing.get_symbol () in
  let back_index =
    subst_axis_index ~sym:position
      ~by:{ terms = [ (scatter_packet_size, packet); (-1, bit) ]; offset = scatter_packet_size - 1 }
  in
  let fidx idx =
    Indexing.rename_symbols idx ~f:(fun s ->
        List.Assoc.find build_outer s ~equal:Indexing.equal_symbol
        |> Option.value_map ~default:s ~f:fst)
    |> back_index
  in
  let match_row =
    Binop (Ops.Cmpeq, (map_scalar ~fidx selector, compare_prec), (index row, compare_prec))
  in
  let hit = Ternop (Ops.Where, (match_row, compare_prec), uint 1, uint 0) in
  let hit =
    Option.value_map guard ~default:hit ~f:(fun (cond, p) ->
        Ternop (Ops.Where, (map_scalar ~fidx cond, p), (hit, word), uint 0))
  in
  let mask = get_scope masks in
  let set_bit = Set_local (mask, bin Ops.Add (bin Ops.Mul (read_word mask) two) hit) in
  let set_bit =
    if positions % scatter_packet_size = 0 then set_bit
    else when_ (range_guard ~iprec:word (back_index (it position)) positions) set_bit
  in
  let idcs_mask = mask_idcs build_loops packet row in
  let build =
    let llsc =
      Local_scope
        {
          id = mask;
          body = Seq (Set_local (mask, zero), loop (bit, scatter_packet_size) set_bit);
          orig_indices = idcs_mask;
          mint = Schedule_minted;
        }
    in
    nest
      (build_loops @ [ (packet, packets); (row, rows) ])
      (Set { tn = masks; idcs = idcs_mask; llsc; debug = "" })
  in
  let packet = Indexing.get_symbol () and row = Indexing.get_symbol () in
  let idcs = Indexing.Index_vec.with_axis idcs dyn_axis (it row) in
  let mask = get_scope masks and seen = get_scope masks and acc = get_scope tn in
  let forward_index =
    subst_axis_index ~sym:position
      ~by:{ terms = [ (scatter_packet_size, packet); (1, position) ]; offset = 0 }
  in
  let hit = Set_local (acc, map_scalar ~fidx:forward_index (update (Get_local acc))) in
  let hit =
    if positions % scatter_packet_size = 0 then hit
    else
      (* The mask excludes tail positions, but the access proof needs the affine bound at the read
         site. *)
      when_ (range_guard ~iprec:word (forward_index (it position)) positions) hit
  in
  let decode =
    loop (position, scatter_packet_size)
      (Seq
         ( when_ (bin Ops.Cmpne (bin Ops.Mod (read_word mask) two) zero) hit,
           Set_local (mask, bin Ops.Div (read_word mask) two) ))
  in
  let apply_packet =
    unflat_lines
      [
        declare mask;
        Set_local (mask, Get (masks, mask_idcs outer packet row));
        when_
          (bin Ops.Cmpne (read_word mask) zero)
          (Seq
             ( when_
                 (bin Ops.Cmpeq (read_word seen) zero)
                 (Seq (Set_local (acc, Get (tn, idcs)), Set_local (seen, one))),
               decode ));
      ]
  in
  let apply =
    nest
      [ (row, rows); (channel, channels) ]
      (unflat_lines
         [
           declare seen;
           declare acc;
           nest (outer @ [ (packet, packets) ]) apply_packet;
           when_
             (bin Ops.Cmpne (read_word seen) zero)
             (Set { tn; idcs; llsc = Get_local acc; debug });
         ])
  in
  ([ build; apply ], traced_store)

(* gh-ocannl-2443: the scatter's selector work is independent of the channel. A word of matches
   computed once per row and packet lets the row's channel workers skip empty packets, while a
   static row gives the usual affine proof of ownership. Packet order and bit order are the original
   position order for each cell. *)
let packetize_scatter (opt : Low_level.optimized) : Low_level.optimized =
  let plc = opt.Low_level.optimize_ctx.placements in
  let min_parallel = Utils.registered_int ~arg_name:"gpu_schedule_min_parallel" in
  let lines_rev, traced_store, matched =
    List.fold (Low_level.flat_lines [ opt.Low_level.llc ])
      ~init:([], opt.Low_level.traced_store, false) ~f:(fun (acc, traced_store, matched) stmt ->
        match scatter_packet_site ~plc ~min_parallel stmt with
        | None -> (stmt :: acc, traced_store, matched)
        | Some sp ->
            let nests, traced_store = scatter_packet_nests ~traced_store sp in
            (List.rev_append nests acc, traced_store, true))
  in
  if matched then { opt with llc = Low_level.unflat_lines (List.rev lines_rev); traced_store }
  else opt

(* What fission starts from. [fs_base] is the routine as given, after the optional scatter
   packetization: the single-kernel outcome compiles it, and the segments' placements are derived
   from it. [fs_opt] additionally has every statement-crossing local promoted ([fs_promoted]): the
   segmentation is decided on that view. *)
type fission_state = {
  fs_base : Low_level.optimized;
  fs_promoted : promotion list;
  fs_opt : Low_level.optimized;
  fs_stmts : Low_level.t list;
}

let fission_state ~scatter_packets ~promote_locals (opt : Low_level.optimized) =
  let open Result_syntax in
  let fs_base = if scatter_packets then packetize_scatter opt else opt in
  let fs_stmts = Low_level.flat_lines [ fs_base.llc ] in
  let fs_promoted =
    if promote_locals then statement_crossing_promotions fs_base.optimize_ctx.placements fs_stmts
    else []
  in
  let+ fs_opt = promote fs_base fs_promoted in
  { fs_base; fs_promoted; fs_opt; fs_stmts }

let schedule_by_kind ~preset ~zero_sched (seg : ('u, 's) segment option) pre =
  match seg with
  | None | Some { g_kind = `Normal; _ } -> preset pre
  | Some { g_kind = `Solo; _ } -> Ok []
  | Some ({ g_kind = `Zeros; _ } as seg) ->
      Ok
        (zero_sched
           (List.filter_map seg.g_units ~f:(fun u -> Option.bind u.f_sum ~f:(fun s -> s.s_top_zero))))

type fission = {
  plan : segmentation;
  tuples : fission_segment list;
  scheduled : Low_level.Scheduled.open_;
}

(* Single-kernel compilation, as before fission: no boundary needs the promotions, and placement
   changes must not leak out of an unfissioned routine. [seg_units] are the single segment's units:
   a zero the fold put at its head (a lone projection folding into one kernel) stays expanded,
   exactly as {!segments_of_plan} rebuilds a replayed [`Normal] segment's head. *)
let fallback_single ~schedule_of ~static_indices ~units ~units_arr { fs_base = opt; _ } seg_units =
  let open Result_syntax in
  let opt =
    if List.for_all seg_units ~f:(fun u -> phys_equal u units_arr.(u.f_index)) then opt
    else
      { opt with llc = Low_level.unflat_lines (List.concat_map seg_units ~f:(fun u -> u.f_stmts)) }
  in
  let* sched = schedule_of 0 None opt in
  (* gh-ocannl-1480: the single segment's record says whether its head zero was folded. A head zero
     left whole although provably foldable is [`Unfolded]; [`Normal] would replay it expanded
     ({!segments_of_plan}), as code the recording compile never ran. *)
  let kind =
    match seg_units with
    | u :: _ when is_zero_unit u && Option.is_some u.f_fold -> `Unfolded
    | _ -> `Normal
  in
  (* Classified like every segment's application below: the single kernel's schedule can be a
     caller's sketch -- the autotuner's per-segment substitution reaches here when a folded zero
     collapses the routine to one segment (gh-ocannl-1175) -- and a transform precondition it
     violates is a declined candidate, never an uncaught [Invalid_argument]. *)
  let+ post = apply_classified ~static_indices sched opt in
  {
    plan = [ (kind, List.length units) ];
    tuples = [ (`Normal, opt, sched, post) ];
    scheduled = Low_level.Scheduled.whole post;
  }

(* The segments' schedules, computed with every crossing promoted, and all the promotions. *)
let promote_and_schedule ~schedule_of { fs_opt; fs_promoted; _ } segs_with_replicas =
  let open Result_syntax in
  let crossing = crossing_promotions fs_opt.Low_level.optimize_ctx.placements segs_with_replicas in
  let* opt = promote fs_opt crossing in
  let+ scheduled =
    result_list_mapi segs_with_replicas ~f:(fun i (seg, replicas) ->
        Result.map
          (schedule_of i (Some seg) (segment_optimized opt (seg_llc replicas seg)))
          ~f:(fun sched -> (seg, replicas, sched)))
  in
  (fs_promoted @ crossing, scheduled)

(* Coalesce adjacent unannotated segments: consecutive serial kernels gain nothing from a launch
   boundary. Merged segments are rebuilt from original units and their replicas recomputed for the
   new boundary (the def..start gap only shrinks under merging, so feasibility is preserved). *)
let coalesce_unscheduled units_arr scheduled =
  List.fold scheduled ~init:[] ~f:(fun acc (seg, replicas, sched) ->
      match acc with
      | (pseg, _, []) :: rest when List.is_empty sched ->
          let merged = merge_segs ~kind:`Solo pseg seg in
          let replicas =
            match
              plan_replicas units_arr ~seg_start:(List.hd_exn merged.g_units).f_index
                (seg_external_ids merged)
            with
            | Some defs -> defs
            | None -> assert false (* Merging only shrinks the validity range. *)
          in
          (merged, replicas, []) :: rest
      | _ -> (seg, replicas, sched) :: acc)
  |> List.rev

let finalize_segments ~static_indices { fs_base; _ } promotions scheduled =
  (* Only the promotions a surviving boundary needs: not a pre-promoted local that stayed inside one
     segment, nor a crossing absorbed by coalescing. Sound in this direction — the segments'
     schedules were computed under the stricter materialized view (see [crossing_promotions]). *)
  let final_swr = List.map scheduled ~f:(fun (seg, replicas, _) -> (seg, replicas)) in
  let open Result_syntax in
  let* opt =
    promote fs_base
      (List.filter promotions ~f:(fun { pr_node; _ } -> crosses_segments final_swr pr_node))
  in
  let plan =
    List.map scheduled ~f:(fun (seg, _, _) ->
        ((seg.g_kind :> segment_kind), List.length seg.g_units))
  in
  let first, rest = match scheduled with [] -> assert false | h :: t -> (h, t) in
  let+ scheduled, metadata =
    Low_level.Scheduled.build opt.optimize_ctx first rest
      ~f:(fun optimize_ctx _ (seg, replicas, sched) ->
        let pre = segment_optimized { opt with optimize_ctx } (seg_llc replicas seg) in
        let+ post = apply_classified ~static_indices sched pre in
        (post, (seg.g_kind, pre, sched)))
  in
  let tuples =
    List.map2_exn metadata (Low_level.Scheduled.segments scheduled)
      ~f:(fun (kind, pre, sched) post -> (kind, pre, sched, post))
  in
  { plan; tuples; scheduled }

type ('u, 's) resolved_segments =
  | Single_segment of 'u funit list
  | Multi_segment of (('u, 's) segment * 'u funit list) list

(* {!resolve_scope_crossings}, and one segment around all the accesses of each node a boundary would
   have to promote but the lineage committed as scratch ({!is_pinned}). Restarts after each merge
   like the former: a merge can make another scope or node cross. *)
let rec resolve_crossings plc units_arr segs =
  let segs, replicas = resolve_scope_crossings units_arr segs in
  let segs_with_replicas = List.zip_exn segs replicas in
  match List.find (crossing_promotions plc segs_with_replicas) ~f:(is_pinned plc) with
  | None -> segs_with_replicas
  | Some { pr_node; _ } ->
      let touching =
        List.filter_mapi (seg_footprints segs_with_replicas) ~f:(fun i (r, w) ->
            Option.some_if (Set.mem r pr_node || Set.mem w pr_node) i)
      in
      let first = List.hd_exn touching and last = List.last_exn touching in
      let before, rest = List.split_n segs first in
      let range, after = List.split_n rest (last - first + 1) in
      resolve_crossings plc units_arr
        (before @ (List.reduce_exn range ~f:(merge_segs ~kind:`Solo) :: after))

let resolve_derived_segments ?max_chain ~arity_cuts ~fold_zeros ?keep_mapping ~zero_sched opt units
    units_arr =
  let open Result_syntax in
  (* The [arity_cuts] mode has its own, stricter merge rule for the sketches' full-arity
     geometry. *)
  let mapping = if arity_cuts then None else keep_mapping in
  let* segs = group_units ?max_chain ~arity_cuts ~fold_zeros ?mapping ~zero_sched opt units in
  let single segs = Ok (Single_segment (List.concat_map segs ~f:(fun g -> g.g_units))) in
  if List.length segs <= 1 then single segs
  else
    match resolve_crossings opt.Low_level.optimize_ctx.placements units_arr segs with
    | exception Unfissionable -> single segs
    | ([] | [ _ ]) as segs' -> single (List.map segs' ~f:fst)
    | segs' -> Ok (Multi_segment segs')

let resolve_replayed_segments units units_arr plan =
  let open Result_syntax in
  (* A recorded plan is applied as it is, or refused: nothing about it is re-derived, so a plan that
     no longer fits the routine must fail loudly rather than degrade to another segmentation. *)
  let* () =
    if List.sum (module Int) plan ~f:snd <> List.length units then
      misfit_segmentation "does not cover the routine's statements"
    else Ok ()
  in
  let* segs = segments_of_plan units plan in
  if List.length plan <= 1 then Ok (Single_segment (List.concat_map segs ~f:(fun g -> g.g_units)))
  else
    let+ segs_with_replicas =
      result_list_map segs ~f:(fun seg ->
          match
            plan_replicas units_arr ~seg_start:(List.hd_exn seg.g_units).f_index
              (seg_external_ids seg)
          with
          | Some defs -> Ok (seg, defs)
          | None | (exception Unfissionable) ->
              misfit_segmentation "cuts a scope-local definition from its use")
    in
    Multi_segment segs_with_replicas

let analyze_derived_unit ?max_chain (opt : Low_level.optimized) f_sum stmt : derived_unit_analysis =
  match f_sum with
  | None -> { fa_kind = `Solo; fa_chains = [] }
  | Some { s_top_zero = Some _; _ } -> { fa_kind = `Zeros; fa_chains = [] }
  | Some _ -> (
      (* Isolate statements the annotator could never share a parallel kernel with: it raises [Bail]
         on them even in isolation (bare materialized writes, materialized writes inside
         [Local_scope] bodies, dynamic accesses or non-injective/uncovered writes). In its own
         segment such a statement runs as a serial 1×1 launch and its neighbors keep their
         parallelism. Read-only statements never bail; their chains are empty. *)
      match analyze_parallel_chains ?max_chain { opt with llc = stmt } with
      | fa_chains -> { fa_kind = `Normal; fa_chains }
      | exception Bail -> { fa_kind = `Solo; fa_chains = [] })

let fission_result ?(scatter_packets = false) ?(promote_locals = false) ?(arity_cuts = false)
    ?(fold_zeros = false) ?keep_mapping
    ~(preset : Low_level.optimized -> (schedule, refusal) Result.t)
    ~(zero_sched : Tn.t list -> schedule) ~static_indices (opt : Low_level.optimized) :
    (fission, refusal) Result.t =
  let open Result_syntax in
  let* state = fission_state ~scatter_packets ~promote_locals opt in
  let opt = state.fs_opt in
  (* The [arity_cuts] mode analyzes chains uncapped: the no-loss guard (and the uniform-shape rule)
     must see each nest's full arity, not the default presets' Grid+Workgroup prefix — under the
     cap, a merge that trims a rank-3 site's minor axis reads as lossless (gh-ocannl-574). *)
  let max_chain = if arity_cuts then Some Int.max_value else None in
  let units =
    collect_units
      ~analyze:(analyze_derived_unit ?max_chain opt)
      ~fold:(reduction_zero_fold ~zero_sched opt)
      opt.optimize_ctx.placements state.fs_stmts
  in
  let units_arr = Array.of_list units in
  let schedule_of _ seg pre = schedule_by_kind ~preset ~zero_sched seg pre in
  let* resolved =
    resolve_derived_segments ?max_chain ~arity_cuts ~fold_zeros ?keep_mapping ~zero_sched opt units
      units_arr
  in
  match resolved with
  | Single_segment seg_units ->
      fallback_single ~schedule_of ~static_indices ~units ~units_arr state seg_units
  | Multi_segment segs_with_replicas ->
      let* promotions, scheduled = promote_and_schedule ~schedule_of state segs_with_replicas in
      let coalesced = coalesce_unscheduled units_arr scheduled in
      if List.length coalesced <= 1 then
        (* Everything merged back: single kernel, exactly as before fission — including placements,
           so without any promotion (an all-serial small routine must not leak observable placement
           changes; zero2hero's virtual-neuron printouts pinned this). *)
        fallback_single ~schedule_of ~static_indices ~units ~units_arr state
          (List.concat_map coalesced ~f:(fun (seg, _, _) -> seg.g_units))
      else finalize_segments ~static_indices state promotions coalesced

let replay_result ?(scatter_packets = false) ?(promote_locals = false) ~(plan : segmentation)
    ~(schedule : int -> Low_level.optimized -> (schedule option, refusal) Result.t)
    ~(preset : Low_level.optimized -> (schedule, refusal) Result.t)
    ~(zero_sched : Tn.t list -> schedule) ~static_indices (opt : Low_level.optimized) :
    (fission, refusal) Result.t =
  let open Result_syntax in
  let* state = fission_state ~scatter_packets ~promote_locals opt in
  let opt = state.fs_opt in
  (* Replay reads only statement summaries, zero runs, and proven fold expansions; passing [unit]
     skips [analyze_parallel_chains] and makes the type system reject any replay read of the derived
     chain analysis. *)
  let units =
    collect_units
      ~analyze:(fun _ _ -> ())
      ~fold:(reduction_zero_fold opt) opt.optimize_ctx.placements state.fs_stmts
  in
  let units_arr = Array.of_list units in
  (* The schedule of the [i]th segment: the replay's own, by position (segments sharing a structural
     digest can differ in placements, hence in kind and schedule), falling back to the caller's
     per-kind ones where the replay leaves the segment to them ([Ok None], gh-ocannl-1243). *)
  let schedule_of i seg pre =
    let* chosen = schedule i pre in
    match chosen with Some s -> Ok s | None -> schedule_by_kind ~preset ~zero_sched seg pre
  in
  let* resolved = resolve_replayed_segments units units_arr plan in
  match resolved with
  | Single_segment seg_units ->
      fallback_single ~schedule_of ~static_indices ~units ~units_arr state seg_units
  | Multi_segment segs_with_replicas ->
      (* A recorded plan was coalesced when it was derived, so replay applies its segments as
         recorded without coalescing. *)
      let* promotions, scheduled = promote_and_schedule ~schedule_of state segs_with_replicas in
      finalize_segments ~static_indices state promotions scheduled

let inspect_fission { plan; tuples; _ } = (plan, tuples)

let fission_segmented ?scatter_packets ?promote_locals ?arity_cuts ?fold_zeros ?keep_mapping ~preset
    ~zero_sched ~static_indices opt =
  Result.map
    (fission_result ?scatter_packets ?promote_locals ?arity_cuts ?fold_zeros ?keep_mapping ~preset
       ~zero_sched ~static_indices opt)
    ~f:inspect_fission

let fission_replay ?scatter_packets ?promote_locals ~plan ~schedule ~preset ~zero_sched
    ~static_indices opt =
  Result.map
    (replay_result ?scatter_packets ?promote_locals ~plan ~schedule ~preset ~zero_sched
       ~static_indices opt)
    ~f:inspect_fission

let fission ?promote_locals ?arity_cuts ?fold_zeros ?keep_mapping ~preset ~zero_sched
    ~static_indices opt =
  or_raise_transform
    (fission_result ?promote_locals ?arity_cuts ?fold_zeros ?keep_mapping
       ~preset:(fun o -> Ok (preset o))
       ~zero_sched ~static_indices opt)

let fission_scheduled ?promote_locals ?arity_cuts ?fold_zeros ?keep_mapping ~preset ~zero_sched
    ~static_indices opt =
  (fission ?promote_locals ?arity_cuts ?fold_zeros ?keep_mapping ~preset ~zero_sched ~static_indices
     opt)
    .tuples

let fission_default_classified ~scatter_packets ?promote_locals ?keep_mapping ~preset ~zero_sched
    ~static_indices (opt : Low_level.optimized) : (Low_level.Scheduled.open_, refusal) Result.t =
  Result.map
    (fission_result ~scatter_packets ?promote_locals ?keep_mapping
       ~preset:(fun o -> Ok (preset o))
       ~zero_sched ~static_indices opt)
    ~f:(fun r -> r.scheduled)
