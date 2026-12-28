open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_interval.For_low_level
open Ll_simplify.For_low_level
open Ll_queries
open Ll_gates.For_low_level
open Ll_routine
open Ll_routine.For_low_level
open Ll_tracing.For_low_level
open Ll_capture.For_low_level
open Ll_virtualize.For_low_level
open Ll_placement
open Ll_placement.For_low_level

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_LOW_LEVEL=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_LOW_LEVEL"]

type recompute_pricer_fn =
  static_indices:Indexing.static_symbol list ->
  (Tnode.t -> (Tnode.Placements.open_ * (Indexing.Index_vec.t option * t) list, string) Result.t) ->
  Tnode.t ->
  int option

(* Purely persistent decision-independent facts of a lowered routine (ahrefs/ocannl#1000 Slice 2 /
   row Y5a): zero mutable fields and zero mutable tables; the bounded recompute-price memo lives
   beside it in {!price_memo} inside the abstract {!analysis} handle. *)
type analysis_facts = {
  an_llc : t;
  an_static_indices : Indexing.static_symbol list;
  an_traced_store : traced_store;
      (** Persistent decision-independent facts. [specialize_proc] starts directly from this map in
          O(1) and returns updated persistent maps per candidate. *)
  an_reverse_node_map : capture_candidate list Map.M(Indexing.Symbol).t;
  an_merge_node : Tnode.t option;
  an_reads_covered :
    (Tn.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]) Lazy.t;
  an_visit_counts : (optimize_ctx -> Tn.t -> int option) Lazy.t;
  an_affine_replay_cap : (cap:int -> Tn.t -> bool) Lazy.t;
  an_footprint : (Tn.t -> footprint_eligibility) Lazy.t;
      (** gh-ocannl-616: decision-independent like the other metrics — which reads the footprint
          form can serve is a property of the raw code's access relations; whether it is chosen is
          [decide_placements]'. *)
  an_live_reads : (Tn.t -> bool) Lazy.t;
  an_live_coverage :
    (Tn.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]) Lazy.t;
      (** gh-ocannl-1620: over {!Ll_interval.For_low_level.live_view} — the code the emit walk
          evaluates — whether a node is read there, and whether this routine's own writes cover
          those reads strictly (a guarded write only where its guards dominate the read, as for
          spliced reads). Consulted only for routine-local scratch an earlier routine placed
          ([Local]), so the extra affine pass is paid only by routines that mention one. *)
}

type price_memo = {
  mutable pm_entries : (string * int option) list;
  mutable pm_pricer : recompute_pricer_fn option;
}

type analysis = { an_facts : analysis_facts; an_price_memo : price_memo }

(* The traversal [trace_node_facts] uses: skip dead loops and discarded operands, but visit both
   [Where] arms, scope bodies and scan initializers. *)
let iter_live_reads code ~read ~opaque =
  let open Access_fold in
  let hooks =
    {
      (hooks ()) with
      statement =
        (fun _ () stmt ->
          (match stmt with Staged_compilation _ -> opaque () | _ -> ());
          Continue ());
      scalar =
        (fun _ () sc ->
          (match sc with Get (tn, _) | Get_dynamic { tn; _ } -> read tn | _ -> ());
          Continue ());
    }
  in
  fold ~policy:live ~hooks ~init:() code

let live_read_query (code : t) : Tn.t -> bool =
  let read = Hash_set.create (module Tnode) in
  iter_live_reads code ~read:(Hash_set.add read) ~opaque:ignore;
  Hash_set.mem read

(* gh-ocannl-2959: a rewrite may bypass a setter that must remain available for replay. Only visits
   discount its reads. In particular, coverage and capture still see every setter. Cache the edges
   with the analysis, never the roots that depend on the incoming lineage. *)
let visit_counts_query static_indices llc ~traced_store ~reads_covered
    (accs : Tn.t Affine.access list) (effs : Tn.t Affine.statement_effect list) =
  let all = lazy (read_multiplicity_query static_indices accs) in
  let opaque =
    List.exists effs ~f:(fun e ->
        match e.Affine.e_kind with
        | Staged -> true
        | Local_write _ | Local_read _ | Local_declare _ | Scope_body | Barrier | Mma | Merge_read _
          ->
            false)
  in
  let inputs = Hashtbl.create (module Tn) in
  let roots = Hash_set.create (module Tn) in
  (* [check_and_store_virtual] refuses guarded and scan-carried setters (142, 148) even when no
     other statement reads their targets. *)
  fold_statement_positions llc ~init:() ~statement:(fun ctx () stmt ->
      if not ctx.live then Prune ()
      else
        match stmt with
        | If { body; _ } | Scan_loop { body; _ } ->
            Set.iter (statement_writers (Set.empty (module Tn)) body) ~f:(Hash_set.add roots);
            Prune ()
        | _ -> Continue ());
  (* [affine_relations] emits the RHS before its write. In reverse, the last outer write therefore
     owns a read exactly when it encloses it, even through an inlined scope. A guard, scan init or
     standalone local assignment has no such owner. *)
  let next_write = ref None in
  let reads =
    List.fold_right accs ~init:[] ~f:(fun (a : Tn.t Affine.access) reads ->
        if Option.is_some a.a_dyn_axis then Hash_set.add roots a.a_tn;
        if a.a_write then (
          if not (Affine.in_scope_body a.a_path) then next_write := Some a;
          reads)
        else
          let owner =
            match !next_write with
            | Some w when Affine.within_statement ~write:w.a_path a.a_path ->
                Hashtbl.add_multi inputs ~key:w.a_tn ~data:a.a_tn;
                Some w.a_tn
            | _ ->
                Hash_set.add roots a.a_tn;
                None
          in
          (owner, a) :: reads)
  in
  (* An unreached writer keeps exactly its own reads in the filter below. If those alone trip the
     visit cap, its buffer will be computed from its inputs after all (gh-ocannl-3059). Share the
     affine bounds, but decide eligibility per lineage. *)
  let self_visits =
    lazy
      (read_multiplicity_query static_indices
         (List.filter_map reads ~f:(function
           | Some tn, a when Tn.equal tn a.a_tn -> Some a
           | _ -> None)))
  in
  fun (ctx : optimize_ctx) ->
    if opaque || Hashtbl.is_empty inputs then Lazy.force all
    else
      let live = Hash_set.create (module Tn) in
      let todo = Queue.create () in
      let mark tn =
        if Hashtbl.mem inputs tn && not (Hash_set.mem live tn) then (
          Hash_set.add live tn;
          Queue.enqueue todo tn)
      in
      Hash_set.iter roots ~f:mark;
      Hashtbl.iteri inputs ~f:(fun ~key:tn ~data:producers ->
          (* Observable outputs such as parameter gradients may still get a buffer after
             specialization starts. Their definitions must count even without a local reader.
             Uncovered state (e.g. an accumulation without an init) is placed on device
             independently of visits by [decide_per_node_caps]. *)
          if
            Tn.Placements.is_observed_open ctx.placements tn
            || Tn.Placements.known_non_virtual ctx.placements tn
            || (not (Tn.Placements.known_virtual ctx.placements tn))
               &&
               match (Lazy.force reads_covered) tn with
               | `Covered ->
                   List.mem producers tn ~equal:Tn.equal
                   && visit_cap_open ctx (Map.find_exn traced_store tn)
                   && exceeds_visit_cap self_visits tn
               | `Covered_rmw_exempt _ | `Unknown _ -> true
          then mark tn);
      let staged = ref false in
      Map.iter ctx.computations
        ~f:
          (List.iter ~f:(fun (_, body) ->
               iter_live_reads body ~read:mark ~opaque:(fun () -> staged := true)));
      while not (Queue.is_empty todo) do
        List.iter (Hashtbl.find_exn inputs (Queue.dequeue_exn todo)) ~f:mark
      done;
      if !staged || Hash_set.length live = Hashtbl.length inputs then Lazy.force all
      else
        read_multiplicity_query static_indices
          (List.filter_map reads ~f:(function
            | None, a -> Some a
            | Some tn, a ->
                (* Discount visits to other producers only. A reduction's own visits decide whether
                   it gets a buffer before a later routine can inherit it. *)
                Option.some_if (Tn.equal tn a.a_tn || Hash_set.mem live tn) a))

(* Decision-independent analysis of a lowered routine (gh-555 step 1): the structural facts pass,
   the lazily-materialized affine metrics, and the written-bounds pinning — everything
   [specialize_proc] consumes that does not depend on the lineage's placement decisions. Computed
   once per routine; per-candidate compiles replay only [specialize_proc]. *)
let%diagn2_sexp analyze_proc (static_indices : Indexing.static_symbol list) (llc : t) : analysis =
  [%log "tracing"];
  pin_device_written_bounds llc;
  let traced_store, reverse_node_map, merge_node = trace_node_facts ~static_indices llc in
  (* The affine metrics are lazily-materialized views over the routine's access relations: only the
     facts the decisions actually consult get computed (gh-554). *)
  let rels = lazy (affine_relations llc) in
  let accs = lazy (drop_dead_loop_accesses (fst (Lazy.force rels))) in
  let effs = lazy (drop_dead_loop_effects (snd (Lazy.force rels))) in
  let reads_covered = lazy (reads_covered_query static_indices (Lazy.force accs)) in
  let live = lazy (live_view static_indices llc) in
  let live_accs = lazy (drop_dead_loop_accesses (affine_accesses (Lazy.force live))) in
  let an_facts =
    {
      an_llc = llc;
      an_static_indices = static_indices;
      an_traced_store = traced_store;
      an_reverse_node_map = reverse_node_map;
      an_merge_node = merge_node;
      an_footprint =
        lazy (footprint_eligibility_query static_indices (Lazy.force accs) (Lazy.force effs));
      an_reads_covered = reads_covered;
      an_visit_counts =
        lazy
          (visit_counts_query static_indices llc ~traced_store ~reads_covered (Lazy.force accs)
             (Lazy.force effs));
      an_affine_replay_cap =
        lazy (affine_replay_cap_query ~static_indices ~live_accesses:live_accs (Lazy.force accs));
      an_live_reads = lazy (live_read_query (Lazy.force live));
      an_live_coverage =
        lazy (reads_covered_query ~guards_dominate:true static_indices (Lazy.force live_accs));
    }
  in
  { an_facts; an_price_memo = { pm_entries = []; pm_pricer = None } }

let operand_read_precisions (opt : _ optimized_over) =
  let add ps p = if List.mem ps p ~equal:Ops.equal_prec then ps else p :: ps in
  let storage =
    Map.fold opt.traced_store ~init:[] ~f:(fun ~key ~data:_ ps ->
        add ps (Lazy.force key.Tn.storage_prec))
  in
  fold_read_roundings opt.llc ~init:storage ~f:(fun ps _ p -> add ps p)

(* gh-ocannl-1646: the replay half of the rule a stored template's scratch reads obey -- covered at
   replay or refused at replay, never silently uninitialized. A node an earlier routine of the
   lineage finalized [Local] ([known_non_virtual && known_not_materialized], the [routine_local] of
   {!Ll_placement.For_low_level.decide_placements}: [Local] is only ever that finalization's
   decision) has no incoming contents, so every read of it the routine's EMITTED code evaluates must
   be strictly covered by the routine's own earlier writes -- however the read got there.
   [decide_placements] judges the raw reads ([live_local]); this judges the final code, which also
   holds the reads no raw position carried: an inherited template spliced at a read site (its
   operands need not be mentioned by the raw code at all, and [reconcile_traced_store] only books
   them), a footprint prologue, and the replays of a template this very routine stored
   ([carried_local_read] admits a covered read into a committed-virtual owner's template, whose
   later replays are judged here, in whichever routine they land).

   The judgment is [live_local]'s, over the final code: the reads
   {!Ll_interval.For_low_level.live_view} keeps (dead loops dropped, a [Where] arm the emit walk
   decides dead elided -- a condition reading a buffer or a scope is never decided, so such an arm
   is judged live: a loud refusal at worst), and coverage strict as for spliced reads (a guarded
   write counts only where its guards dominate the read; the read-modify-write exemption is no
   initialization). Per node, like [live_local]: all the node's live reads are judged together. A
   pre-scan keeps routines that read no such node off the affine pass. *)
let refuse_uncovered_local_reads (plc : Tn.Placements.open_)
    ~(static_indices : Indexing.static_symbol list) (llc : t) : unit =
  (* Collect reads of routine-local tensor nodes. [Ll_scope.local_reads] collects scope IDs. *)
  let local_reads code =
    let found = Hash_set.create (module Tnode) in
    let open Access_fold in
    let hooks =
      {
        (hooks ()) with
        scalar =
          (fun _ () sc ->
            (match sc with
            | (Get (tn, _) | Get_dynamic { tn; _ }) when routine_local plc tn ->
                Hash_set.add found tn
            | _ -> ());
            Continue ());
      }
    in
    fold ~policy:live ~hooks ~init:() code;
    found
  in
  if not (Hash_set.is_empty (local_reads llc)) then
    let live = live_view static_indices llc in
    let read = local_reads live in
    if not (Hash_set.is_empty read) then
      let covered =
        reads_covered_query ~guards_dominate:true static_indices
          (drop_dead_loop_accesses (affine_accesses live))
      in
      (* Report the first uncovered node the live program touches. *)
      let positions = first_access_positions live in
      Hash_set.to_list read
      |> List.sort ~compare:(compare_program_order positions)
      |> List.iter ~f:(fun tn ->
          match covered tn with
          | `Covered -> ()
          | `Covered_rmw_exempt _ | `Unknown _ ->
              raise (Utils.User_error (inherited_local_read_rejection tn)))

(* gh-610: reconcile the traced store with the FINAL optimized code. The traced store is the
   routine's node registry — the kernel parameter list ([C_syntax.compile_proc]), context allocation
   ([Backends.allocate_delta]) and the routine interface ([input_and_output_nodes]) all enumerate it
   — but [analyze_proc] builds it from the RAW code, and cross-routine inlining
   ([inline_computation] splicing a computation an earlier routine of the lineage committed
   [Virtual]) makes the final code diverge from the raw code in both directions. Three
   reconciliations, all against the final code (review round 1 of the gh-610/611 PR):

   - Nodes the raw code never mentions get fresh entries, or C-family codegen emits an identifier no
   parameter declares. A stored computation's setters target the virtual node itself, so splices
   only contribute reads and fresh entries are [read_only]; writes are handled all the same in case
   a future pass splices differently. - A spliced read of an ALREADY-TRACED node can invalidate the
   raw analysis' write-covers-reads conclusion, leaving the node output-only with its incoming value
   silently ignored. A read at a walk position before the node's first write is flipped to
   [read_before_write] directly (a raw pre-write read would already have set it via the coverage
   query); a read AFTER a write is NOT thereby covered — the write may touch only some cells or sit
   under a guard — so such reads are re-judged with the same per-cell machinery the raw pipeline
   uses, [reads_covered_query] over the final code's affine accesses (review round 2: syntactic
   priority is not coverage). The query is built lazily: routines without a
   read-after-write-of-a-traced-node pattern never pay for it. (Raw reads whose coverage is only
   read-modify-write-exempt need nothing here: [decide_placements] already made such nodes
   read-before-write and never virtual, gh-ocannl-793.) - Read-only entries whose node the final
   code never touches are dropped (an all-virtual routine's deferred-computation leaves): they would
   otherwise read back as phantom inputs, parameters, allocations and dependencies of a schedule
   that does not touch them. The prune is deliberately no wider than that genre: an entry recording
   a raw WRITE keeps its place even when no access survives — the vanished write is not splicing's
   doing (out-of-contract scope writes probed at the analysis level per gh-584, optimizer elisions),
   and the raw decision-level facts are the deliverable there. Committed-[Virtual] entries stay too:
   they are not interface material (no parameter, no allocation), but [compute_flip_candidates]
   offers the inline flip of an inherited footprint-scoped node from its entry.

   So afterwards the store holds (gh-ocannl-3011): the nodes whose buffer the final code accesses,
   live or dead; the nodes the raw code writes; and the committed-[Virtual] nodes the raw code
   mentions. A scalar local named after a node ([Local_scope], [Get_local]) is no buffer access, so
   a virtual node only a replayed template mentions has no entry.

   Merge-buffer reads reconcile separately, via the return value: the result says whether the final
   code still reads the merge buffer, so the caller can drop a raw-declared [merge_node] whose read
   was deferred away (keeping it would make linking demand a transfer the schedule never consumes).
   A spliced merge read the routine does NOT declare raises instead: merge buffers hold the payload
   of the transfer preceding THIS routine's run, so deferring a merge read into a later routine
   changes which transfer it observes — that computation must not be shared across routines. *)
let reconcile_traced_store (plc : Tn.Placements.open_) (traced_store : traced_store)
    ~(spliced_reads : Tnode.t Hash_set.t) ~(static_indices : Indexing.static_symbol list)
    ~(merge_node : Tnode.t option) (llc : t) : bool * Set.M(Tnode).t * traced_store =
  let accessed = Hash_set.create (module Tnode) in
  let written_seen = Hash_set.create (module Tnode) in
  let fresh_read = Hash_set.create (module Tnode) in
  let fresh_written = Hash_set.create (module Tnode) in
  let suspects = Hash_set.create (module Tnode) in
  let flipped_rbw = Hash_set.create (module Tnode) in
  let uses_merge = ref false in
  (* [live] is false under a dead loop ([to_ < from_]): a dead access still REGISTERS (renderers
     emit dead-loop bodies, so their identifiers need parameters, and its entry must survive the
     prune) but never executes, so it neither supplies coverage (a dead write does not enter
     [written_seen]) nor demands it (a dead read flips no flag), and a node mentioned only in dead
     code gets a flagless entry — registered for rendering, absent from the interface — mirroring
     the raw analysis and [drop_dead_loop_accesses] (review rounds 3-4). *)
  let read ~live tn =
    Hash_set.add accessed tn;
    match Map.find traced_store tn with
    | None -> if live then Hash_set.add fresh_read tn
    | Some traced ->
        (* Flag flips are gated PER NODE on [spliced_reads] — the nodes read inside inlined bodies
           (review rounds 6-7): splicing is what moves reads to positions the raw analysis never
           judged, so only those nodes get the strict coverage verdicts, while raw-positioned reads
           keep the raw verdicts, whose lenient contracts (rmw exemption, guards-taken) deliberately
           classify patterns whose initialization lives in an earlier routine of the program —
           routine-wide strictness broke real flows across the suite. [zeroed_out] counts as
           written: a [Zero_out]-only node (a [Fetch] of constant 0.) records no [has_assignment],
           yet a spliced read before it still needs the entry value. *)
        if
          live && Hash_set.mem spliced_reads tn
          && (traced.has_assignment || traced.zeroed_out)
          && (not traced.read_before_write)
          && not (Hash_set.mem flipped_rbw tn)
        then
          if not (Hash_set.mem written_seen tn) then Hash_set.add flipped_rbw tn
          else Hash_set.add suspects tn
  in
  let written ~live tn =
    Hash_set.add accessed tn;
    if live then (
      Hash_set.add written_seen tn;
      if not (Map.mem traced_store tn) then Hash_set.add fresh_written tn)
  in
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Track;
      scan_implicit = Skip;
    }
  in
  let hooks =
    {
      (hooks ()) with
      after_statement =
        (fun ctx () stmt ->
          match stmt with
          | Zero_out tn | Set { tn; _ } | Set_dynamic { tn; _ } | Set_from_vec { tn; _ } ->
              written ~live:ctx.live tn
          | _ -> ());
      after_scalar =
        (fun ctx () sc ->
          let live = ctx.live in
          match sc with
          | Get_merge_buffer (source, _) ->
              (* Dead merge reads mirror the raw tracer's dead-body skip (review round 9): the read
                 never executes, so it neither validates against the declared merge node nor keeps
                 the declaration alive. The SOURCE deliberately does not enter [accessed] in either
                 case: the merge buffer is the parameter, and an ordinary traced entry for the
                 source would mint a duplicate buffer through
                 [C_syntax.compile_proc]/[allocate_delta] — the raw tracer records only [merge_node]
                 (review round 5). *)
              if live then (
                (match merge_node with
                | Some m when Tn.equal m source -> ()
                | _ ->
                    raise
                      (Utils.User_error
                         (Stdlib.Format.asprintf
                            "an inlined cross-routine computation reads the merge buffer of %a, \
                             which is not this routine's declared merge node: merge-buffer \
                             contents are transient to the routine receiving the transfer, so a \
                             computation reading them must not be deferred across routines. Store \
                             the node computed from the merge buffer in the receiving routine. %s"
                            Tn.Debug_name.pp (Tn.debug_name source) materialize_remedy)));
                uses_merge := true)
          | Get (tn, _) | Get_dynamic { tn; _ } -> read ~live tn
          | _ -> ());
    }
  in
  fold ~policy ~hooks ~init:() llc;
  let final_accs = lazy (drop_dead_loop_accesses (affine_accesses llc)) in
  (* Reads that follow a write of their node in program order: whether the write actually covers
     them is a per-cell, guard-aware question, answered by the same query that judged the raw reads.
     Lazy so routines without the pattern skip the affine pass over the final code. *)
  (if not (Hash_set.is_empty suspects) then
     (* A guarded write may suppress [read_before_write] only for reads it DOMINATES: when the read
        executes, a same-guard write executed too, but a guard that can be false while the read
        still runs leaves the entry value required (review rounds 4 and 8; the query's own
        guards-taken contract stays for its placement-decision consumers). Guarded READS still
        demand coverage — conservative in the same direction. *)
     let covered =
       reads_covered_query ~guards_dominate:true static_indices (Lazy.force final_accs)
     in
     Hash_set.iter suspects ~f:(fun tn ->
         let traced = Map.find_exn traced_store tn in
         if (not traced.read_before_write) && not (Hash_set.mem flipped_rbw tn) then
           match covered tn with
           | `Covered -> ()
           | `Covered_rmw_exempt _ | `Unknown _ -> Hash_set.add flipped_rbw tn));
  let traced_store =
    Hash_set.fold flipped_rbw ~init:traced_store ~f:(fun store tn ->
        Map.change store tn
          ~f:(Option.map ~f:(fun traced -> { traced with read_before_write = true })))
  in
  let traced_store =
    Hash_set.fold fresh_written ~init:traced_store ~f:(fun store tn ->
        Map.update store tn ~f:(fun prev ->
            { (Option.value prev ~default:(default_traced_array tn)) with has_assignment = true }))
  in
  let traced_store =
    Hash_set.fold fresh_read ~init:traced_store ~f:(fun store tn ->
        Map.update store tn ~f:(fun prev ->
            let traced = Option.value prev ~default:(default_traced_array tn) in
            if traced.has_assignment || traced.zeroed_out then (
              Hash_set.add flipped_rbw tn;
              { traced with read_before_write = true })
            else { traced with read_only = true }))
  in
  (* A node mentioned ONLY in dead code still needs a registry entry (its identifier renders, so a
     parameter must declare it and the prune must not drop it) but no interface flags: it neither
     reads nor writes at runtime, and advertising either would create phantom dependencies for
     schedules that execute nothing (review round 4). *)
  let traced_store =
    Hash_set.fold accessed ~init:traced_store ~f:(fun store tn ->
        if Map.mem store tn then store
        else Map.add_exn store ~key:tn ~data:(default_traced_array tn))
  in
  let traced_store =
    Map.fold traced_store ~init:traced_store ~f:(fun ~key ~data store ->
        if
          (not (Hash_set.mem accessed key))
          && (not data.has_assignment) && (not data.zeroed_out)
          && not (Tn.Placements.known_virtual plc key)
        then Map.remove store key
        else store)
  in
  (!uses_merge, Set.of_list (module Tnode) (Hash_set.to_list flipped_rbw), traced_store)

(* gh-ocannl-633: a small constant's in-kernel initialization (the unrolled [Constant_fill] fetch)
   is the recipe virtualization inlines; once placement materializes the node, the initialization
   belongs to link time — [Host_inits] uploads the same values into each context — not to the
   kernel, where straight-line whole-node writes are rejected beside hardware-annotated loops
   ([validate_parallel]'s coverage rule) and re-execute on every run. Drop the writes and flip the
   traced facts to the read-only-input shape that above-threshold ndarray literals have, so I/O
   classification and buffer pooling treat both regimes identically.

   Conservative bail-outs keep the in-kernel init whenever: the node's placement is not a context
   buffer ([Local] scratch is fresh per launch, link uploads cannot reach it; [Virtual] definitions
   were already dissolved by cleanup), the node is padded (its init includes padding-region loops),
   or any write to the node is not a literal-constant store. Eligibility is the HOST-CONSTANT
   contract, [Tn.known_host_constant] — values declared forever equal to the registered host-init
   data. An explicit [Materialize] request leaves a literal's persistent kind intact (review of
   gh-ocannl-633, P2). The same contract is what makes any literal-constant write form droppable
   regardless of its indexing — every write such a node carries comes from its own fetch lowering
   and stores the registered values — which covers all three forms the lowering emits: unrolled
   fixed-index [Set]s ([Constant_fill]), loop-borne [Set]s (a broadcast [Constant]), and whole-node
   [Zero_out] ([Constant 0.]).

   Only constants the routine also READS convert: in-routine reads are what motivate materializing
   an operand beside its init, and every gh-633 face has them. A write-only constant — a literal
   that IS the routine's root, the [Train.forward_once]-then-print pattern — is an explicit "compute
   this constant into the context" request: converting it would optimize the routine to [Noop] and
   push observation onto the [Host_inits]/for-print-proxy fallbacks, churning behavior for no
   legality gain (no reads, so nothing races the annotated loops... the init alone can, but such a
   routine carries no hardware loops to race with).

   Walker conventions (gh-ocannl-630): the read scan descends operands exhaustively WITHOUT
   [Ops.binop_conditionality] dispatch — counting a projection's discarded read keeps a node
   un-converted, the status-quo direction, and a write-only constant read only by a discarded
   operand is not a real pattern; writes under dead loops need no special-casing — treating a dead
   write as candidate or disqualifier is sound either way (dropping dead code, or keeping live
   init). *)
let hosted_constant_inits_to_link_time (plc : Tn.Placements.open_) (traced_store : traced_store)
    (llc : t) : t * traced_store =
  let candidates : (Tn.t, bool) Hashtbl.t = Hashtbl.create (module Tnode) in
  let reads = Hash_set.create (module Tnode) in
  let eligible tn =
    Tn.known_host_constant tn && Host_inits.mem tn && Option.is_none (Tn.get_padding tn)
  in
  let note_write tn ok =
    if eligible tn then
      Hashtbl.update candidates tn ~f:(function None -> ok | Some prev -> prev && ok)
  in
  let open Access_fold in
  let hooks =
    {
      (hooks ()) with
      after_scalar =
        (fun _ () sc ->
          match sc with Get (tn, _) | Get_dynamic { tn; _ } -> Hash_set.add reads tn | _ -> ());
      after_statement =
        (fun _ () stmt ->
          match stmt with
          | Zero_out tn -> note_write tn true
          | Set { tn; llsc; _ } -> note_write tn (match llsc with Constant _ -> true | _ -> false)
          | stmt -> Option.iter (direct_write stmt) ~f:(fun tn -> note_write tn false));
    }
  in
  fold ~policy:structural ~hooks ~init:() llc;
  let hosted =
    Hashtbl.fold candidates ~init:[] ~f:(fun ~key:tn ~data:ok acc ->
        if
          ok && Hash_set.mem reads tn
          && Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device
        then tn :: acc
        else acc)
  in
  if List.is_empty hosted then (llc, traced_store)
  else
    let hosted = Set.of_list (module Tnode) hosted in
    let rec rewrite (c : t) : t =
      match c with
      | (Set { tn; _ } | Zero_out tn) when Set.mem hosted tn -> Noop
      | Tile_mma _ -> c
      | _ -> (
          (* Scalars only read, so they are kept as they are (a scan's inits too). *)
          match map_stmt_bodies ~stmt:rewrite c with
          | Seq (Noop, c) | Seq (c, Noop) -> c
          | For_loop { body = Noop; _ } | If { body = Noop; _ } -> Noop
          (* gh-ocannl-696: a scan's body loses the hosted writes like any loop body, but an emptied
             body still rotates, so the scan stays. *)
          | c -> c)
    in
    let llc = rewrite llc in
    let traced_store =
      Set.fold hosted ~init:traced_store ~f:(fun store tn ->
          Map.change store tn
            ~f:
              (Option.map ~f:(fun traced ->
                   {
                     traced with
                     has_assignment = false;
                     zeroed_out = false;
                     zero_initialized_by_code = false;
                     read_only = true;
                   })))
    in
    (llc, traced_store)

module For_low_level = struct
  type nonrec recompute_pricer_fn = recompute_pricer_fn

  type nonrec analysis_facts = analysis_facts = {
    an_llc : t;
    an_static_indices : Indexing.static_symbol list;
    an_traced_store : traced_store;
    an_reverse_node_map : capture_candidate list Map.M(Indexing.Symbol).t;
    an_merge_node : Tnode.t option;
    an_reads_covered :
      (Tn.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]) Lazy.t;
    an_visit_counts : (optimize_ctx -> Tn.t -> int option) Lazy.t;
    an_affine_replay_cap : (cap:int -> Tn.t -> bool) Lazy.t;
    an_footprint : (Tn.t -> footprint_eligibility) Lazy.t;
    an_live_reads : (Tn.t -> bool) Lazy.t;
    an_live_coverage :
      (Tn.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]) Lazy.t;
  }

  type nonrec price_memo = price_memo = {
    mutable pm_entries : (string * int option) list;
    mutable pm_pricer : recompute_pricer_fn option;
  }

  type nonrec analysis = analysis = { an_facts : analysis_facts; an_price_memo : price_memo }

  let refuse_uncovered_local_reads = refuse_uncovered_local_reads
  let reconcile_traced_store = reconcile_traced_store
  let hosted_constant_inits_to_link_time = hosted_constant_inits_to_link_time
  let analyze_proc = analyze_proc
end
