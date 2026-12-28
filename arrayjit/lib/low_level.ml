open Base
module Lazy = Utils.Lazy
module Nd = Ndarray
module Tn = Tnode

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_LOW_LEVEL=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_LOW_LEVEL"]

include Ll_ir
open Ll_ir.For_low_level
module Canonical_render = Canonical_render
include Ll_precision
include Ll_interval
include Ll_simplify
include Ll_queries
include Ll_accum
include Ll_parallel
include Ll_scope
include Ll_cse
include Ll_zero
include Ll_one_hot
include Ll_gates
open Ll_gates.For_low_level
include Ll_narrow
open Ll_narrow.For_low_level
include Ll_routine
include Ll_tracing
include Ll_capture
include Ll_replay
include Ll_virtualize
open Ll_virtualize.For_low_level
include Ll_placement
open Ll_placement.For_low_level
include Ll_analysis
include Ll_analysis.For_low_level
include Ll_scatter
include Ll_pricing
open Ll_pricing.For_low_level

(* Re-box the root constructor of [an_facts.an_llc] once per specialization so that [phys_equal
   seg.source into.source] identifies segments projected from the SAME specialization (through
   [Schedule.segment_optimized], etc.) and stays [false] across two distinct [specialize_proc]
   invocations even when both hit [analysis_cache] (where [an_facts.an_llc] is shared while each
   specialization allocates its own reconciled [traced_array] records). *)
let fresh_source_root = function
  | (Noop | Workgroup_barrier) as c -> c
  | Comment s -> Comment s
  | Staged_compilation f -> Staged_compilation f
  | Seq (a, b) -> Seq (a, b)
  | For_loop { index; from_; to_; body; axis } -> For_loop { index; from_; to_; body; axis }
  | Scan_loop { index; from_; to_; direction; carried; body } ->
      Scan_loop { index; from_; to_; direction; carried; body }
  | Zero_out tn -> Zero_out tn
  | Set { tn; idcs; llsc; debug } -> Set { tn; idcs; llsc; debug }
  | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug } ->
      Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug }
  | Set_from_vec { tn; idcs; length; vec_unop; arg; debug } ->
      Set_from_vec { tn; idcs; length; vec_unop; arg; debug }
  | Set_local (id, sc) -> Set_local (id, sc)
  | Declare_local { id; needs_init } -> Declare_local { id; needs_init }
  | If { cond; body } -> If { cond; body }
  | Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback } ->
      Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback }

let%diagn2_sexp specialize_proc ?(blends_value_selects = false) ?(accum_prec = Fn.id)
    (input_ctx : optimize_ctx) ({ an_facts; an_price_memo } : analysis) : optimized =
  let static_indices = an_facts.an_static_indices in
  let llc = an_facts.an_llc in
  let traced_store = an_facts.an_traced_store in
  (* gh-ocannl-616: the footprint decisions of THIS specialization. Per routine rather than per
     lineage — a consumer routine can footprint-scope the reads of a node an earlier routine
     committed [Virtual] — so they live beside the placements table rather than in it; the payload
     is the cap a read the virtualizer cannot serve retracts to ([None]: fall back to inlining), and
     [footprint_retracted] records the nodes that happened to, so the decision surface does not
     offer the flip again. *)
  let footprint_scoped = Hashtbl.create (module Tnode) in
  let footprint_retracted = Hash_set.create (module Tnode) in
  (* gh-ocannl-1735: the scalar constexprs [decide_placements] preferred virtual, committed below
     once [virtual_llc] has asked every store and read site. *)
  let tentative_constexpr = Hash_set.create (module Tnode) in
  (* gh-ocannl-1620: the live reads of routine-local scratch, and whether this routine covers
     them. *)
  let local_read_covered tn =
    match (Lazy.force an_facts.an_live_coverage) tn with
    | `Covered -> true
    | `Covered_rmw_exempt _ | `Unknown _ -> false
  in
  let live_local tn =
    if not ((Lazy.force an_facts.an_live_reads) tn) then `Unread
    else if local_read_covered tn then `Covered
    else `Uncovered
  in
  (* gh-ocannl-1777, gh-ocannl-1877: where the raw lowered code first touches each node -- the order
     of the fan-in pass's traversal, and of equal-cost flip candidates below. *)
  let program_position = lazy (first_access_positions an_facts.an_llc) in
  (* Both the cap and flip pricing use the same pre-decision roots, even if the first demand for the
     query comes after cleanup. *)
  let read_multiplicity = lazy ((Lazy.force an_facts.an_visit_counts) input_ctx) in
  let traced_store, input_ctx =
    decide_placements ~blends_value_selects input_ctx traced_store
      ~reads_covered:an_facts.an_reads_covered ~read_multiplicity
      ~affine_replay_cap:an_facts.an_affine_replay_cap ~footprint:an_facts.an_footprint
      ~footprint_scoped ~tentative_constexpr ~live_local ~program_position
  in
  [%log "optimizing"];
  (* gh-ocannl-681: taken BEFORE virtualization, so cleanup can tell the scopes this pass was handed
     from the ones it mints and only retracts its own. *)
  let input_scopes = input_scope_ids llc in

  let virtual_llc_result, spliced_reads, retractable_observable_scopes, traced_store, optim_ctx =
    virtual_llc ~live_local input_ctx traced_store an_facts.an_reverse_node_map static_indices
      ~footprint_scoped ~footprint_retracted llc
  in
  (* gh-ocannl-1735: the deferred [40:scalar-constexpr] commitment. A preferred constant scalar that
     no site refused -- a refusal committed it [Never_virtual] in the walk, and the coverage rule
     may have placed it [On_device] -- is committed now, ahead of everything that reads the walk's
     placements: the snapshot below, the decision-coverage check and cleanup, which drops its
     setters. They see exactly what the commitment in [decide_placements] used to give them. *)
  let optim_ctx =
    Hash_set.fold tentative_constexpr ~init:optim_ctx ~f:(fun optim_ctx tn ->
        if Option.is_none (Tn.Placements.get optim_ctx.placements tn) then
          place optim_ctx tn Virtual (Site "40:scalar-constexpr")
        else optim_ctx)
  in
  (* gh-ocannl-1011: the placements as the walk left them, before cleanup commits its own reading of
     the surviving candidates — the state a read is instantiated against, in the routine and in the
     flip-candidate pricer's synthetic read alike. *)
  let walked_placements = optim_ctx.placements in
  validate_virtualization_decision_coverage ~retractable_observable_scopes optim_ctx.placements
    virtual_llc_result;
  let llc, traced_store, placements =
    post_virtualization_pipeline ~retractable_observable_scopes optim_ctx.placements traced_store
      ~input_scopes ~static_indices virtual_llc_result
  in
  let optim_ctx = { optim_ctx with placements } in
  let llc, traced_store =
    widen_narrow_scatters ~accum_prec ~static_indices optim_ctx.placements traced_store llc
  in
  refuse_uncovered_local_reads optim_ctx.placements ~static_indices llc;
  let uses_merge, spliced_rbw, traced_store =
    reconcile_traced_store optim_ctx.placements traced_store ~spliced_reads ~static_indices
      ~merge_node:an_facts.an_merge_node llc
  in
  (match llc with
  | Noop -> [%log "routine optimized to an empty schedule: every target virtualized (gh-611)"]
  | _ -> ());
  let flip_candidates =
    compute_flip_candidates ~read_multiplicity ~input_ctx:optim_ctx ~an_facts
      ~price_memo:an_price_memo ~traced_store ~walked_placements ~footprint_scoped
      ~footprint_retracted ~live_local ~program_position
  in
  let optimize_ctx = optim_ctx in
  {
    traced_store;
    optimize_ctx;
    llc;
    (* A raw-declared merge node whose read was deferred away is dropped: keeping it would make
       linking demand a transfer the final schedule never consumes. *)
    merge_node = (if uses_merge then an_facts.an_merge_node else None);
    workgroup_shared = Set.empty (module Tnode);
    simdgroup_fragments = Set.empty (module Tnode);
    masked_fragments = Set.empty (module Tnode);
    swizzled = Map.empty (module Tnode);
    pipelined = Map.empty (module Tnode);
    privatized_tiles = [];
    zero_fringe = Set.empty (module Tnode);
    flip_candidates;
    spliced_rbw;
    source = fresh_source_root an_facts.an_llc;
  }

(* gh-560: the identity of a routine's analysis inputs — a canonical rendering of the raw lowered
   code plus everything else [analyze_proc] (and the lazy queries it closes over) consults,
   digested. The code walk is [Canonical_render.emit]; what follows is its identity policy plus the
   analysis-specific preamble. Opposite identity choices to [Schedule_cache.canonicalize]'s: tensor
   nodes and static symbols enter by IDENTITY ([Tn.uid]; the symbol's unique ident, with the mutable
   range facts that feed coverage universalization) because a cache hit reuses the stored analysis'
   code verbatim — a same-shape routine over different nodes or differently-bound statics must not
   share an entry — while loop binders and local-scope ids (minted fresh on every lowering) are
   alpha-renamed by first occurrence so sibling lowerings of one routine agree. Comment text is
   skipped: identical code under different names shares one analysis. Store [debug] annotations
   enter a companion section because [an.an_llc] preserves them verbatim for routine-log rendering:
   programs with identical annotations (such as blank stores or [reset_padding_regions]) still share
   an entry, while programs differing in store annotations do not alias. [None] = not cacheable: an
   opaque statement ([Staged_compilation]) or a duplicated binder would make the rendering
   unfaithful. *)
let analysis_digest (static_indices : Indexing.static_symbol list) (llc : t) : string option =
  let buf = Buffer.create 4096 in
  let add = Buffer.add_string buf in
  let cacheable = ref true in
  (* The read-modify-write exemption setting changes which reads the coverage and multiplicity
     queries count, so it is part of the analysis identity. *)
  if (virtualize_settings ()).inline_complex_computations then add "icc;";
  List.iter static_indices ~f:(fun ss ->
      add
        (Printf.sprintf "%s=[%s%s];"
           (Indexing.symbol_ident ss.Indexing.static_symbol)
           (Option.value_map ss.static_range ~default:"" ~f:Int.to_string)
           (if ss.used_as_extent then ";ext" else "")));
  Canonical_render.emit ~buf
    {
      (* Tensor nodes enter by identity: the stored analysis' code is reused verbatim. *)
      emit_tn = (fun tn -> add ("t" ^ Int.to_string tn.Tn.uid));
      (* Statics and any other free symbols render by their raw ident — see the preamble above. *)
      emit_free_sym = (fun s -> add (Indexing.symbol_ident s));
      on_bind_loop = (fun _ ~id:_ ~shadowed -> if shadowed then cacheable := false);
      mark_incomplete = (fun () -> cacheable := false);
      (* Schedule transforms construct [Tile_mma] after the optimization pipeline ran; it never
         reaches analysis. Defensive. *)
      mma = Canonical_render.Opaque_mma;
      initial_tokens = [];
    }
    llc;
  let rec emit_store_debug () (c : t) =
    (match c with
    | Set { debug; _ } | Set_dynamic { debug; _ } | Set_from_vec { debug; _ } ->
        add (Printf.sprintf "dbg%d:%s;" (String.length debug) debug)
    | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier
    | Seq _ | For_loop _ | Scan_loop _ | If _ | Set_local _ | Tile_mma _ ->
        ());
    fold_stmt_children ~stmt:emit_store_debug ~scalar:emit_scalar_debug ~init:() c
  and emit_scalar_debug () (sc : scalar_t) =
    fold_scalar_children ~stmt:emit_store_debug ~scalar:emit_scalar_debug ~init:() sc
  in
  add "|dbg:";
  emit_store_debug () llc;
  if not !cacheable then None
  else Some (Stdlib.Digest.to_hex (Stdlib.Digest.string (Buffer.contents buf)))

let alpha_digest ?(syms = []) ?(tn_token = fun tn -> "t" ^ Int.to_string tn.Tn.uid) (llc : t) :
    string =
  let buf = Buffer.create 4096 in
  let add = Buffer.add_string buf in
  let free = Hashtbl.create (module Indexing.Symbol) in
  let free_token s =
    match Hashtbl.find free s with
    | Some tok -> tok
    | None ->
        let tok = "f" ^ Int.to_string (Hashtbl.length free) in
        Hashtbl.set free ~key:s ~data:tok;
        tok
  in
  List.iter syms ~f:(fun s -> ignore (free_token s : string));
  Canonical_render.emit ~buf
    {
      emit_tn = (fun tn -> add (tn_token tn));
      emit_free_sym = (fun s -> add (free_token s));
      on_bind_loop = (fun _ ~id:_ ~shadowed -> if shadowed then add "!shadowed");
      mark_incomplete = (fun () -> add "!incomplete");
      mma = Canonical_render.Structural_mma;
      initial_tokens = [];
    }
    llc;
  Stdlib.Digest.to_hex (Stdlib.Digest.string (Buffer.contents buf))

(* gh-560: sibling candidate compiles of one routine (the placement A/B arms, flip refinements and
   schedule candidates of [Train.tune_placements] / [Autotune.tune] each re-lower the routine from
   the same assignments) share one [analyze_proc] result and replay only [specialize_proc]. Safe by
   the gh-555 hermeticity contract: the analysis facts are immutable and persistent,
   [specialize_proc] starts directly from [an_facts.an_traced_store] in O(1) without copying, and
   the bounded scalar-price memo is the only shared specialization state. Bounded, process-global,
   move-to-front on hit; entries keyed by stale [Tn.uid]s can never alias fresh nodes (uids are
   never reused), they just age out. *)
let analysis_cache_capacity = 8
let analysis_cache : (string * analysis) list ref = ref []
let analysis_cache_hits = ref 0
let analysis_cache_misses = ref 0
let analysis_cache_stats () = (!analysis_cache_hits, !analysis_cache_misses)
let clear_analysis_cache () = analysis_cache := []

(* Entries retain their routines' code, hence their tensor nodes: drop them before an accessibility
   snapshot — the diagnostic reports user-code liveness, not cache retention. *)
let () = Tn.register_before_accessibility_snapshot clear_analysis_cache

let cached_analyze_proc (static_indices : Indexing.static_symbol list) (llc : t) : analysis =
  match analysis_digest static_indices llc with
  | None -> analyze_proc static_indices llc
  | Some key -> (
      match List.Assoc.find !analysis_cache key ~equal:String.equal with
      | Some an ->
          Int.incr analysis_cache_hits;
          analysis_cache := (key, an) :: List.Assoc.remove !analysis_cache key ~equal:String.equal;
          (* Re-run the (cheap) written-bounds pinning: it is idempotent on this routine's nodes,
             but its raising guard — a writer compiled after a reader settled the written node's
             bounds — must fire regardless of the cache (see [pin_device_written_bounds]). *)
          pin_device_written_bounds an.an_facts.an_llc;
          an
      | None ->
          Int.incr analysis_cache_misses;
          let an = analyze_proc static_indices llc in
          analysis_cache := List.take ((key, an) :: !analysis_cache) analysis_cache_capacity;
          an)

let optimize_proc ~blends_value_selects ~accum_prec (input_ctx : optimize_ctx) static_indices llc =
  (* gh-ocannl-584: the pipeline's entry gate for scope purity, ahead of the analysis cache so a
     digest hit cannot skip it. Codegen's gate alone would not do: [hoist_cross_statement_cse] lifts
     a body shared by sibling statements to a top-level [Declare_local] + body, which moves an
     impure body's write out of any [Local_scope] -- past the later check, and executing once
     instead of once per user statement. Catch it while it is still visibly a body. *)
  validate_scope_bodies llc;
  (* gh-ocannl-2258: a read that can leave its node sits under an index guard of its own, same
     two-gate discipline (codegen holds the exit gate). *)
  validate_guarded_reads ~site:"Low_level.optimize_proc" ~inline_single_assignments:true
    ~static_indices llc;
  (* gh-ocannl-696: the scan contract, same two-gate discipline (codegen holds the exit gate). *)
  validate_scan_loops ~is_virtual:(Tn.Placements.known_virtual input_ctx.placements) llc;
  (* gh-ocannl-1402: one binder per loop symbol, no free symbol -- a lowering generator's defect,
     refused where it is still the generator's shape rather than misread downstream. *)
  validate_loop_binders static_indices llc;
  (* gh-ocannl-1485: no access of a bufferless slice-alias view, whoever built the code -- the
     assignments lowering, the rewrite tier, or a hand-built routine. *)
  validate_no_slice_aliases
    ~alias_of:(Tn.Placements.alias_of_open input_ctx.placements)
    ~site:"Low_level.optimize_proc" llc;
  (* gh-ocannl-1709: an operand annotation a homogeneous operator would ignore is a request, not a
     description, refused while it is still the builder's shape. *)
  validate_operand_precisions ~site:"Low_level.optimize_proc" llc;
  let llc = round_selected_reads llc in
  let llc = canonicalize_sub_accumulations llc in
  specialize_proc ~blends_value_selects ~accum_prec input_ctx
    (cached_analyze_proc static_indices llc)

include Ll_print

let%diagn2_sexp optimize ?(blends_value_selects = false) ?(accum_prec = Fn.id)
    (input_ctx : optimize_ctx) ~unoptim_ll_source ~ll_source ~(name : string)
    (static_indices : Indexing.static_symbol list) (llc : t) : optimized =
  Ll_print.For_optimize.dump unoptim_ll_source ~name ~static_indices llc;
  let result = optimize_proc ~blends_value_selects ~accum_prec input_ctx static_indices llc in
  Ll_print.For_optimize.dump ll_source ~name ~static_indices result.llc;
  result

(* The accumulator transfers [Schedule.contract_tensorized_accumulator] synthesizes around a
   persistent fragment's reduction: lane { if lane==0 { fragment <- target } } (the init) and lane {
   if lane==0 { target <- fragment } } (the store). Shared by the renderer's fragment-scope
   recognition ([C_syntax]) and the cost model's operand-load count, so both read the region the
   same way. *)
let is_lane0_guard lane = function
  | Binop (Ops.Cmpeq, (Embed_index (Indexing.Iterator guard_lane), _), (Constant zero, _))
  | Binop (Ops.Cmpeq, (Constant zero, _), (Embed_index (Indexing.Iterator guard_lane), _)) ->
      Indexing.equal_symbol lane guard_lane && Float.equal zero 0.
  | _ -> false

let fragment_transfer ~into_fragment = function
  | For_loop
      { index = lane; from_ = 0; to_; axis = Workgroup; body = If { cond = cond, _; body }; _ }
    when is_lane0_guard lane cond ->
      let rec descend syms = function
        | For_loop { index; axis = Serial; body; _ } -> descend (index :: syms) body
        | Set { tn = fragment; llsc = Get (target, target_idcs); _ } when into_fragment ->
            Some (lane, to_ + 1, fragment, target, target_idcs, syms)
        | Set { tn = target; llsc = Get (fragment, _); idcs = target_idcs; _ }
          when not into_fragment ->
            Some (lane, to_ + 1, fragment, target, target_idcs, syms)
        | _ -> None
      in
      descend [] body
  | _ -> None

let lane_selected_writes ?(shared = Set.empty (module Tn)) (llc : t) : Tn.t list =
  let acc = ref [] in
  let add tn = if not (List.mem !acc tn ~equal:Tn.equal) then acc := tn :: !acc in
  (* A cooperative copy can exchange cells with a differently partitioned companion too
     (gh-ocannl-1598). The fused tail shares its leaf. CSE may insert local bindings before or
     between the two writes. *)
  let handoff c =
    if Set.is_empty shared then false
    else
      let stmts =
        List.filter (nonempty_stmts c) ~f:(function
          | Declare_local _ | Set_local _ -> false
          | _ -> true)
      in
      match stmts with
      | [ Set { llsc = Get (src, _); _ } ] | [ Set { llsc = Get (src, _); _ }; Set _ ] ->
          Set.mem shared src
      | _ -> false
  in
  let rec walk ~lanes ~selected (c : t) =
    match c with
    | For_loop { index; axis = Workgroup; body; _ } ->
        walk ~lanes:(index :: lanes) ~selected:(selected || handoff body) body
    | If { cond = cond, _; body } ->
        walk ~lanes
          ~selected:
            (selected
            || List.exists lanes ~f:(fun l -> is_lane0_guard l cond)
            || ((not (List.is_empty lanes)) && handoff body))
          body
    | Tile_mma { d = tn, _; _ } -> if selected then add tn
    | _ ->
        if selected then Option.iter (direct_write c) ~f:add;
        fold_stmt_children
          ~stmt:(fun () s -> walk ~lanes ~selected s)
          ~scalar:(fun () _ -> ())
          ~init:() c
  in
  walk ~lanes:[] ~selected:false llc;
  List.rev !acc

(* The target's leading-dimension stride: the stride of the axis carrying the transfer nest's
   outermost (row) copy symbol — the minor dim in the plain case, larger when interior batch axes
   sit between the tile roles (gh-ocannl-528). *)
let fragment_target_ld ~(row_sym : Indexing.symbol option) ((tn : Tnode.t), idcs) =
  let dims = Lazy.force tn.Tnode.dims in
  let rank = Indexing.Dims.length dims in
  let default = if rank >= 1 then Indexing.Dims.get dims (rank - 1) else 1 in
  match row_sym with
  | None -> default
  | Some s -> (
      match
        Indexing.Index_vec.findi idcs ~f:(fun _ idx -> Indexing.axis_index_mentions_symbol s idx)
      with
      | Some (p, _) ->
          let ld = ref 1 in
          for x = p + 1 to rank - 1 do
            ld := !ld * Indexing.Dims.get dims x
          done;
          !ld
      | None -> default)

type fragment_region = {
  fr_init : t;
  fr_reduction : t;
  fr_store : t;
  fr_rest : t list;
  fr_fragment : Tnode.t;
  fr_target : Tnode.t;
  fr_target_base : Indexing.Index_vec.t;
  fr_target_ld : int;
  fr_tile : t;
}

(* The whole region: init transfer, reduction, store transfer (any following statements are
   [fr_rest]), the two transfers agreeing on fragment, target, lane, width and indices, and exactly
   one [Tile_mma] accumulating into the fragment inside the reduction. *)
let fragment_region (c : t) =
  let nonempty = nonempty_stmts c in
  let rec collect_fragment_tiles fragment acc = function
    | Tile_mma { d = d, _; _ } as tm when Tnode.equal d fragment -> tm :: acc
    | Seq (a, b) -> collect_fragment_tiles fragment (collect_fragment_tiles fragment acc a) b
    | For_loop { body; _ } | If { body; _ } -> collect_fragment_tiles fragment acc body
    | _ -> acc
  in
  let zero_symbols syms idx =
    let bound s = List.mem syms s ~equal:Indexing.equal_symbol in
    match idx with
    | Indexing.Iterator s when bound s -> Indexing.Fixed_idx 0
    | Indexing.Affine { symbols; offset } ->
        Indexing.affine ~symbols:(List.filter symbols ~f:(fun (_, s) -> not (bound s))) ~offset
    | other -> other
  in
  match nonempty with
  | init :: reduction :: store :: rest -> (
      match
        (fragment_transfer ~into_fragment:true init, fragment_transfer ~into_fragment:false store)
      with
      | ( Some (lane1, width1, fragment, target, init_idcs, init_syms),
          Some (lane2, width2, fragment2, target2, store_idcs, _) )
        when Tnode.equal fragment fragment2
             && same_cell (target, init_idcs) (target2, store_idcs)
             && width1 = width2 && Indexing.equal_symbol lane1 lane2 -> (
          match collect_fragment_tiles fragment [] reduction with
          | [ tile ] ->
              Some
                {
                  fr_init = init;
                  fr_reduction = reduction;
                  fr_store = store;
                  fr_rest = rest;
                  fr_fragment = fragment;
                  fr_target = target;
                  fr_target_base = Indexing.Index_vec.map init_idcs ~f:(zero_symbols init_syms);
                  (* [init_syms] is innermost-first, so its last element is the outermost (row) copy
                     symbol; [init_idcs] still carries it. *)
                  fr_target_ld =
                    fragment_target_ld ~row_sym:(List.last init_syms) (target, init_idcs);
                  fr_tile = tile;
                }
          | _ -> None)
      | _ -> None)
  | _ -> None

let mma_operand_layout (swizzle : swizzle_kind option) ~ld ~idcs ~dims =
  match swizzle with
  | None -> `Plain
  | Some Swizzle_elem -> `Decline "element-granularity swizzle (no intrinsic load form matches it)"
  | Some Swizzle_b128 ->
      if Indexing.Dims.length dims <> 2 then `Decline "b128-swizzled operand of rank <> 2"
      else if ld <> Indexing.Dims.get dims 1 then
        `Decline "b128-swizzled operand whose leading dimension is not its minor dim"
      else if
        not
          (Indexing.Index_vec.for_all idcs ~f:(function Indexing.Fixed_idx 0 -> true | _ -> false))
      then `Decline "b128-swizzled operand not accessed from the tile origin"
      else `Swizzled_b128

(* gh-ocannl-998, gh-ocannl-1457: the accumulation into [d[di]] in the fused form a tile
   multiply-accumulate computes. An [FMA] accumulating into [d[di]] is returned as is and a floating
   plain add of a product as the [FMA]; [None] for an integer accumulation (gh-ocannl-824) or no
   product accumulated into [d[di]]. *)
let fused_accumulation ~(d : Tn.t) ~(di : Indexing.Index_vec.t) (llsc : scalar_t) : scalar_t option
    =
  let is_d_read = is_get_cell ~tn:d ~idcs:di in
  match llsc with
  | Ternop (Ops.FMA, _, _, (acc, _)) when is_d_read acc -> Some llsc
  | _ when not (Ops.is_float (Lazy.force d.Tn.storage_prec)) -> None
  | Binop (Ops.Add, ((acc, _) as acc_arg), (Binop (Ops.Mul, x, y), _)) when is_d_read acc ->
      Some (Ternop (Ops.FMA, x, y, acc_arg))
  | Binop (Ops.Add, (Binop (Ops.Mul, x, y), _), ((acc, _) as acc_arg)) when is_d_read acc ->
      Some (Ternop (Ops.FMA, x, y, acc_arg))
  | _ -> None

let fuse_tile_fallback ~(d : Tn.t) (fallback : t) : t =
  let rec go (c : t) : t =
    match c with
    | Set ({ tn; idcs; llsc; _ } as set) when Tn.equal tn d ->
        Set { set with llsc = Option.value (fused_accumulation ~d ~di:idcs llsc) ~default:llsc }
    | Scan_loop _ | Tile_mma _ -> c
    | _ -> map_stmt_bodies ~stmt:go c
  in
  go fallback
