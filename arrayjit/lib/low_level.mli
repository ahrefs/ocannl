(** {1 A for-loop-based array language and backend-agnostic optimization} *)

open Base

include module type of struct
    include Ll_ir
  end
  with module For_low_level := Ll_ir.For_low_level

include module type of struct
    include Ll_precision
  end
  with module For_low_level := Ll_precision.For_low_level

include module type of struct
    include Ll_interval
  end
  with module For_low_level := Ll_interval.For_low_level

include module type of struct
    include Ll_simplify
  end
  with module For_low_level := Ll_simplify.For_low_level

include module type of struct
    include Ll_queries
  end
  with module For_low_level := Ll_queries.For_low_level

include module type of struct
    include Ll_accum
  end
  with module For_low_level := Ll_accum.For_low_level

include module type of struct
  include Ll_parallel
end

include module type of struct
    include Ll_scope
  end
  with module For_low_level := Ll_scope.For_low_level

include module type of struct
    include Ll_cse
  end
  with module For_low_level := Ll_cse.For_low_level

include module type of struct
    include Ll_zero
  end
  with module For_low_level := Ll_zero.For_low_level

include module type of struct
  include Ll_one_hot
end

include module type of struct
    include Ll_gates
  end
  with module For_low_level := Ll_gates.For_low_level

include module type of struct
    include Ll_narrow
  end
  with module For_low_level := Ll_narrow.For_low_level

include module type of struct
    include Ll_routine
  end
  with module For_low_level := Ll_routine.For_low_level

val read_charge : ?iterated:Set.M(Indexing.Symbol).t -> self:Tnode.t -> scalar_t -> read_charge
(** The one read collector (gh-ocannl-1451): the tensor nodes one evaluation of [llsc], the
    right-hand side of a setter of [self], loads -- the transitive inline-fanin guard's contributors
    (gh-573), shared by [trace_node_facts]' per-setter [setter_groups] and the guard's replay of
    stored computations. [self] and merge-buffer reads are excluded, a gather counts its table,
    projection-discarded operands are not evaluated, and a [Where]'s arms are kept apart as a
    {!select_charge}, with whether {!speculable_select} admits it. Admission is judged at the arms'
    own annotations and ahead of inlining, an over-approximation of the renderer's (which also needs
    a float compute precision, and on HIP no NaN-literal arm) that errs toward the union only. And
    [Local_scope] bodies -- hoisted, unconditional -- charge the statement whichever arm they sit
    in. Dead loops replay nothing; a [Tile_mma] is opaque. *)

val read_charge_of_proc : self:Tnode.t -> t -> read_charge
(** {!val-read_charge} of a statement: one replay of a stored computation of [self]. *)

val resolve_charge :
  blends:bool ->
  expand:(Set.M(Tnode).t -> Tnode.t -> Set.M(Tnode).t) ->
  read_charge ->
  Set.M(Tnode).t list
(** gh-ocannl-1874: a charge's contributors, each load folded in by [expand] (the transitive guard
    expands a virtual dependency into its own fan-in; charging each load as itself is [Set.add]).
    With [blends] (when the backend charges an arm union, gh-ocannl-1775) an admitted select is
    charged the union of its arms: the blend evaluates both. Any other select evaluates one arm per
    visit and is charged one: the arm whose EXPANDED reads, joined with what the evaluation was
    already charged, are the most -- choosing on direct loads under-counts an arm whose few loads
    inline a large virtual computation. A level's loads are charged before its selects.

    gh-ocannl-2098: the result is every tied widest alternative (non-empty, all of one cardinality,
    deduplicated, in [Set.compare_direct] order), never the first arm on a tie, so a select's
    spelling (its predicate inverted, its arms swapped) cannot change it. The widest members of
    {!resolve_alternatives} with [expand] lifted to one set. *)

val max_fanin_alternatives : int
(** gh-ocannl-2128: the most alternatives {!resolve_alternatives} keeps, and the inline-fanin guard
    passes downstream per node -- the bound on the beam's growth (k successive incomparable selects
    otherwise hold up to 2^k). Past it the antichain, ordered by cardinality descending then
    [Set.compare_direct], keeps its first [max_fanin_alternatives - 1] members and unions the rest
    into one: a superset of real paths, so a capped charge can only be higher. *)

val resolve_alternatives :
  blends:bool ->
  expand:(Set.M(Tnode).t -> Tnode.t -> Set.M(Tnode).t list) ->
  read_charge ->
  Set.M(Tnode).t list
(** gh-ocannl-2128: every MAXIMAL alternative of the charge -- the antichain under inclusion, in the
    order {!max_fanin_alternatives} names, at most that many. [expand acc q] folds load [q] into the
    alternative [acc], one result per alternative of [q] (the transitive guard maps [acc] across a
    virtual dependency's own alternatives). Pruning to the antichain is exact, since [A ⊆ B] implies
    [A ∪ X ⊆ B ∪ X]: a narrower path is kept while it may still become the widest once the rest is
    joined. Reading and admission as for {!resolve_charge}. A load at a site an enclosing level
    already read is not expanded again (gh-ocannl-2228): every path entering the arm already carries
    that cell's alternative. A re-read in a sibling select or a sibling arm still is (a path carries
    one arm), the materializing direction. *)

type replay_facts = {
  replay_reads : Set.M(Tnode).t;
      (** Every tensor node one replay may load, [self] excluded — all operands, not the cost
          collector's wider arm ({!resolve_charge} of {!read_charge_of_proc} answers a cost
          question). *)
  replay_merge_reads : bool;
      (** The replay reads a merge buffer (the inliner's own taint predicate, or a merge read in
          [self]'s setters). *)
  replay_free_symbols : Set.M(Indexing.Symbol).t;
      (** Index symbols no loop of the replayed code binds: static (launch) indices of the routine
          that stored the computation. *)
}

val replay_facts : ?placements:Tnode.Placements.open_ -> self:Tnode.t -> t -> replay_facts
(** gh-ocannl-777: what one replay of a stored computation of [self] reads, for
    [Context.observability]. Only the statements the inliner's instantiation keeps are visited —
    loops (a dead one replays nothing), [self]'s own setters, scope-local assignments — so the
    sibling setters a shared-loop body carries cannot contribute a read or a symbol. With placement
    information, a scope cleanup retracts contributes its buffer target and original indices. *)

module Canonical_render = Canonical_render

val select_arm_is_load_free : scalar_t -> bool
(** Whether evaluating the arm can be done using literals, indices and scalar locals
    (gh-ocannl-2427). Inspect evaluated operands and arm-local definitions. A definition in a
    [Where] arm can move outside its guard when the select blends. Opaque or effectful statements
    decline. *)

val speculable_select : cond:scalar_t -> arms:scalar_arg list -> bool
(** Whether a value select — a [Where], or a gated operator ([Relu_gate], [Satur01_gate]) — may
    evaluate every one of its [arms] whatever [cond] says, so that a backend can render it as a
    branchless blend (gh-ocannl-1622; [C_syntax]'s [select_blend_syntax] hook). Pass the arms at the
    select's result precision.

    The invariant it rests on: lowering emits a read that can be out of range only under a guard of
    its own, and every such guard either compares embedded indices — gh-504's clamp conditions,
    virtualization's range and unit-solve conditions, [Schedule]'s tile, fragment and pad masks — or
    protects a [Get_dynamic] (gh-343's gather guard, whose condition is a data value). So:
    - [cond] must not mention an [Embed_index] (read syntactically: a guard is spliced in place,
      never routed through a [Local_scope]); a select over an index comparison stays
      short-circuiting even when it is a user's mask, which is safe and only forgoes the blend;
    - no arm may contain a [Get_dynamic], nor a [Div] / [Mod] that renders at an integer precision
      (which can trap) — judged at the precision [C_syntax] renders each operand at, not at the
      operand's own annotation, which a homogeneous operator overrides;
    - a nested conditional operator is walked whole, arms included: evaluated eagerly, its own
      condition can hold where the enclosing one did not, so everything under it is reachable. (An
      index guard nested inside stays [?:] and still protects its read: its condition says exactly
      whether the read is in range, whatever the enclosing select says.)

    [Local_scope] bodies are hoisted ahead of the statement and run unconditionally already, so a
    scope reference is a plain local read. Admitting an instance evaluates an arm the classifiers
    ({!Ops.val-ternop_conditionality}, {!Ops.val-binop_conditionality}) call conditional: their
    floors stay floors, [Affine]'s [a_gated] stays a conservative over-approximation, and
    [Cost_model]'s upper walk, which charges both arms, stays an upper bound (flagged approximate:
    it reads no backend, and CUDA and Metal still short-circuit). The inline fan-in guard
    ({!resolve_charge}) charges a single arm, chosen after transitive expansion (gh-ocannl-1874),
    only where the backend can skip loaded arms. A backend that eagerly blends loaded arms charges
    an admitted select's arms by their union (gh-ocannl-1775). A load-free blend adds no loads to
    that charge. *)

val fused_accumulation : d:Tnode.t -> di:Indexing.Index_vec.t -> scalar_t -> scalar_t option
(** gh-ocannl-998: the accumulation into [d[di]] in the fused form a tile multiply-accumulate
    computes. An [FMA] accumulating into [d[di]] is returned as is and a floating plain add of a
    product is returned as the [FMA]; [None] for an integer accumulation (gh-ocannl-824) or no
    product accumulated into [d[di]]. The sketch seeding asks it whether the register tile can
    render a site (both forms can be tiled), and {!fuse_tile_fallback} applies it. *)

val fuse_tile_fallback : d:Tnode.t -> t -> t
(** A [Tile_mma] fallback with every accumulation into [d] in its {!fused_accumulation} form: what
    [C_syntax] renders a fallback as unless the backend's compile pins contraction off
    ([C_syntax_config.compiler_contraction_off], gh-ocannl-1457). [Schedule.Tensorize] leaves the
    fallback in the form the contraction licence left it, so under a contraction-off compile the
    tile and its fallback compute the serial loop's two roundings. *)

val footprint_namespace : string
(** gh-ocannl-616: the namespace of the scratch nodes footprint-scoped materialization mints — how a
    test tells them from the program's own nodes in an [optimized] record's traced store. *)

val scatter_accum_namespace : string
(** gh-ocannl-2444: the namespace of the widened accumulator buffers {!widen_narrow_scatters} mints
    for narrow-float [Set_dynamic] add-scatters. *)

(** {2 The placement provenances this module reads back}

    The tags some code interrogates are {!Tnode.provenance} constructors, so both functions below
    are exhaustive matches rather than comparisons that can silently stop matching: adding a cap
    breaks them until its policy is stated. The one-site tags this module mints are [Site] literals
    at their raise sites, where the surrounding comment is the explanation. *)

val is_cap_provenance : Tnode.provenance -> bool
(** Whether the tag is one of [decide_placements]' three heuristic caps: a policy prior, which the
    decision-vector search may flip back to inlining ([`Inline]), rather than a legality rejection
    or an observability pessimization, which it must not flip. *)

val cap_provenance_setting : Tnode.provenance -> string option
(** The configuration key whose cap forced the decision, when a cap did — the setting to raise to
    try to keep the node virtual instead of materializing it, paying recompute instead of memory: a
    remedy a diagnostic advising materialization cannot otherwise mention (gh-ocannl-609). Every cap
    has a key: a policy prior nobody can change is not a prior. *)

val recompute_pricer :
  (static_indices:Indexing.static_symbol list ->
  (Tnode.t -> (Tnode.Placements.open_ * (Indexing.Index_vec.t option * t) list, string) Result.t) ->
  Tnode.t ->
  int option)
  ref
(** gh-ocannl-637, gh-ocannl-1011: the seam through which the cost model prices {!flip_candidate}s'
    alternatives — given the routine's static indices and, per node, the WORLD a read of it is
    instantiated in (placements and the node's computations), the exact op count of ONE read of a
    candidate ([None] when the model's count is only a bound, or the inliner cannot serve the read).
    [specialize_proc] supplies the world: a node's stored computations under the placements as the
    routine's walk left them (before cleanup commits its own reading), or, for a node a heuristic
    cap materialized before the walk, the computations the walk itself stores when it is not
    materialized — the walk re-run over the node's raw setter statements, with the node's own
    decision withdrawn — with the placements that re-run returned. Every reading prices that one
    instantiation, replayed by the inliner at a synthetic read ({!instantiate_at_synthetic_read}),
    so the guards it emits, its binding choices and the pipeline's rewrites are in the priced code.
    Exact for the most general in-bounds reader; what a particular reader folds away (a constant
    substituted for an index, a sub-image collapsing a loop) or shares (sibling readers whose
    instantiations [hoist_cross_statement_cse] merges) only lowers what executes, so the product
    with the per-cell read multiplicity is a bound in the same sense the traced proxy's is.
    [Cost_model] registers it at module initialization; the default prices nothing, so every
    candidate carries the traced proxy. A pricer must be pure and consume only the candidate node's
    world. [specialize_proc] resolves and validates each node's private world once per compile, also
    deciding [fa_refused]. Its scalar price is memoized across specializations sharing an
    [analysis], keyed by the resolved computations, effective placements and node facts, and current
    static domains. Replacing the registered function invalidates its prices. The memo retains no
    worlds. *)

val post_virtualization_pipeline :
  ?retractable_observable_scopes:Set.M(Scope_id).t ->
  Tnode.Placements.open_ ->
  traced_store ->
  input_scopes:Set.M(Scope_id).t ->
  static_indices:Indexing.static_symbol list ->
  t ->
  t * traced_store * Tnode.Placements.open_
(** gh-ocannl-1011: the passes virtualized code receives in [specialize_proc], in order —
    [cleanup_virtual_llc] (placement commitments; a scope over a node committed non-virtual after
    the scope was minted, or listed in [retractable_observable_scopes] for a post-final-write
    observable reader, retracts to a read), {!simplify_llc} under the static indices' interval
    environment, the hosted-constant link-time conversion (returning the updated
    {!type-traced_store}), {!rewrite_one_hot_reductions}, {!sink_narrow_reduction_loops},
    {!eliminate_common_subexpressions} and {!hoist_cross_statement_cse}. One function, so the
    routine and the flip-candidate pricer's synthetic instantiation cannot receive different
    pipelines. Returns the placements with cleanup's own added. *)

val instantiate_at_synthetic_read :
  placements:Tnode.Placements.open_ ->
  static_indices:Indexing.static_symbol list ->
  Tnode.t ->
  (Indexing.Index_vec.t option * t) list ->
  (t, string) Result.t
(** gh-ocannl-1011: the code ONE read of the node executes — the given computations (a stored
    template list, newest first) instantiated by [inline_computation]'s own core at a synthetic read
    site, wrapped as the scope a reader's statement carries ([Set_local] of it), and put through
    {!post_virtualization_pipeline}, all on the [placements] revised to make the node virtual. The
    read site is the most general in-bounds reader: a fresh symbol per axis, ranging over the axis,
    except where every value-carrying computation writes the same position free of non-static
    symbols (a fixed slice, a static index — the only position such a component can serve).
    Side-effect free: nothing is committed, and the symbols and scope ids it mints are negative,
    never from the counters generated code is numbered by. [Error] carries the inliner's rejection
    code (or the pipeline's message) where the read cannot be served. *)

val operand_read_precisions : _ optimized_over -> Ops.prec list
(** Storage and rounded read precisions that a contraction in a segment of this lowering can use. *)

val first_access_positions : t -> (Tnode.t, int) Base.Hashtbl.t
(** gh-ocannl-1777: each node's first buffer access in the code, in [iter_buffer_accesses]' walk
    order (a statement's write before its reads), numbered from 0 -- a key the program fixes, where
    a node's uid is fixed by when it was built. Blind to [Staged_compilation] callbacks. *)

val layout_order : _ optimized_over -> Tnode.t -> Tnode.t -> int
(** gh-ocannl-2051: the order the memory layout planners receive a routine's nodes in
    ([Backends.partition_layout_groups]): by {!first_access_positions} over the routine's raw code
    {!field-source}, which every schedule-transform copy inherits unchanged -- so the footprint
    scorer (over the whole routine and its segments' stores) and the allocator (over one segment, or
    the whole routine with the segments' stores folded back, minus what a context holds) derive one
    order, and the same program built with its nodes created in another order lays out the same.
    Nodes the raw code never touches -- the schedule's own minted nodes (a hoisted packed-constant
    tile), entries reached only inside a [Staged_compilation] -- come after, in uid order: the
    compile mints the former in its own walk; nothing in the program orders the latter. Partially
    apply it once per sort: the positions are computed at the first argument. *)

val optimize :
  ?blends_value_selects:bool ->
  ?accum_prec:(Ops.prec -> Ops.prec) ->
  optimize_ctx ->
  unoptim_ll_source:(PPrint.document -> unit) option ->
  ll_source:(PPrint.document -> unit) option ->
  name:string ->
  Indexing.static_symbol list ->
  t ->
  optimized
(** [blends_value_selects] states whether the backend can eagerly blend loaded arms
    ([Backends.lower_assignments] derives it from the policy). Where true, the inline fan-in guard
    charges a select {!speculable_select} admits by the union of its arms, which the backend's blend
    evaluates (gh-ocannl-1775). Default [false], the short-circuiting reading: hand-built IR
    optimized without a backend in mind.

    [accum_prec] is the backend's accumulator-residency resolver
    ({!Backend_intf.codegen_capabilities.accum_prec}; [Backends.lower_assignments] passes it):
    consumed by {!widen_narrow_scatters} (gh-ocannl-2444) to bracket narrow-float [Set_dynamic]
    add-scatters in an [accum_prec] accumulator buffer when it strictly widens the destination's
    storage. Default [Fn.id] (no widening).

    [optimize] leaves every store's [debug] field untouched. Under routine logging, [C_syntax]
    renders the [# ...] source line for every blank-[debug] store at codegen time through
    {!store_source_printer} (minted once over the batch with trailing ["__"] reserved), while
    keeping any explicit non-blank [debug] text verbatim.

    Updated stored computations and placements are returned functionally on the resulting
    {!routine_over.optimize_ctx} rather than mutated into the incoming [optimize_ctx]. *)

type analysis
(** Decision-independent analysis of a lowered routine (gh-555 step 1): the structural per-node
    facts and the lazily-materialized affine access metrics — everything the optimization pipeline
    consumes that does not depend on the lineage's placement decisions, plus a bounded memo of
    scalar recompute prices keyed by validated placement worlds (gh-ocannl-1113). *)

val analyze_proc : Indexing.static_symbol list -> t -> analysis
(** Compute the analysis once for a routine. [optimize] is [analyze_proc] followed by
    [specialize_proc] (plus the pretty-printing callbacks). *)

val specialize_proc :
  ?blends_value_selects:bool ->
  ?accum_prec:(Ops.prec -> Ops.prec) ->
  optimize_ctx ->
  analysis ->
  optimized
(** The decision-dependent tail of the pipeline: placement decisions ([decide_placements] under the
    given lineage's placements and inline preferences, and the backend's select rendering as in
    {!optimize}: the analysis keeps both charges, so one analysis serves either), virtualization,
    cleanup, simplification and CSE. Cheap to replay per candidate over one shared [analysis]
    (gh-555): sibling calls from one [optimize_ctx] produce independent [optimized] results — the
    persistent traced store, [computations] and [placements] are shared in O(1) and updated
    functionally on the returned {!routine_over.optimize_ctx}. *)

val validate_virtualization_decision_coverage :
  ?retractable_observable_scopes:Set.M(Scope_id).t -> Tnode.Placements.open_ -> t -> unit
(** The gh-ocannl-805 seam assertion run after virtualization and before cleanup: without mutating
    placements, verifies that every tensor-buffer read ([Get] / [Get_dynamic]) in a statement
    cleanup will keep — including reads inside a kept inlined [Local_scope] body — names a node with
    a placement decision, and raises [Invalid_argument] naming any undecided nodes. Mirrors
    cleanup's keep/drop decision: reads in a virtual candidate's [Set] / [Set_from_vec] setter are
    excluded (cleanup drops the whole setter without visiting its right-hand side), an [If] guard's
    condition is inspected only when some statement in its body will survive (cleanup elides an
    empty guard before visiting its condition), and bodies of scopes cleanup will retract (including
    those in [retractable_observable_scopes]) are skipped. [Get_merge_buffer] reads the transient
    merge buffer rather than the node's context buffer and carries no placement obligation.
    [Scan_loop] (carried inits and body), [Set_local], [Set_dynamic] (dynamic index and value), and
    [Tile_mma] ([fallback]) are always checked. Exposed so hand-built-IR tests can inject the
    otherwise-unreachable negative control directly at this boundary. *)

val alpha_digest : ?syms:Indexing.symbol list -> ?tn_token:(Tnode.t -> string) -> t -> string
(** A structural digest of [llc] that two lowerings of one routine agree on (gh-ocannl-1526): tensor
    nodes by identity ([uid]), or by [tn_token] when given (to rename the nodes a compile mints);
    loop binders, local-scope ids and free symbols -- each lowering mints its own -- alpha-renamed
    by first occurrence, [syms] pre-registered in order (to name the free index symbols of a stored
    computation's index tuple). Comments are skipped. *)

val analysis_cache_stats : unit -> int * int
(** gh-560: [(hits, misses)] of the process-global analysis cache consulted by [optimize]: sibling
    candidate compiles of one routine share one [analyze_proc] result — keyed by a canonical digest
    of the raw lowered code and the static indices (tensor nodes and static symbols by identity,
    loop binders and local-scope ids alpha-renamed) — and replay only [specialize_proc]. Cumulative
    counters, for tests and diagnostics. *)

val clear_analysis_cache : unit -> unit
(** Drops the analysis cache's entries (the stats persist). Entries retain their routines' lowered
    code, hence their tensor nodes; the cache clears itself before accessibility snapshots
    ({!Tnode.print_accessible_headers}) and callers that tear down a session
    ([Tensor.unsafe_reinitialize]) clear it to release the nodes promptly. Never needed for
    correctness: entries keyed by stale nodes cannot alias fresh ones ([Tnode.uid] is never reused).
*)

val widen_narrow_scatters :
  accum_prec:(Ops.prec -> Ops.prec) ->
  ?static_indices:Indexing.static_symbol list ->
  Tnode.Placements.open_ ->
  traced_store ->
  t ->
  t * traced_store
(** gh-ocannl-2444: accumulates an eligible multi-hit [Half_prec]/[Bfloat16_prec] [Set_dynamic]
    add-scatter into an [accum_prec] buffer (memoized weakly per target and precision in
    {!scatter_accum_namespace}, declared [On_device] and registered in the returned
    {!type-traced_store}), bracketed by an exact widening load and one narrowing store-back, so the
    target rounds once. Called by {!specialize_proc} directly after {!post_virtualization_pipeline};
    exposed for direct testing. Which statements qualify (the fail-closed allowlist) is the comment
    at the implementation. *)

val alias_eligible : sealed_routine -> Tnode.t -> bool
(** gh-ocannl-489: whether the liveness planner may give the node bytes another node of the routine
    uses too, by the conditions that depend on the node and the whole-routine lowering only, never
    on the kernel sequence. A node failing it gets no live span in any schedule, so the arena keeps
    it apart from every other node and its kernel parameter keeps [restrict]. Shared by the planner,
    the device-memory floor ([Backends.link_floor], gh-ocannl-1554), which counts such nodes in
    full, and the schedule cache's key ([Schedule_cache.canonicalize]).

    Eligible: a node with its own buffer that the routine writes before any read and reads back in
    another statement; neither observable nor a buffer an observable virtual result replays from
    (gh-ocannl-2461), not host-initialized, not the merge node. Partially apply it once per routine:
    the replay walk is shared by the queries. *)

val input_and_output_nodes : sealed_routine -> (Set.M(Tnode).t * Set.M(Tnode).t) * Tnode.t option
(** Inputs are the materialized read-only and read-before-write (within the code) non-constant
    non-merge nodes. They are inputs in a broad sense, as they could be recurrent nodes or
    parameters. Outputs are all the materialized nodes written-to by the code. The last returned
    component is the input merge node, if used in the code. Reads entering the code only through a
    cross-routine inlined computation count: the traced store is completed from the final optimized
    code (gh-610). *)

val reads_covered_query :
  ?guards_dominate:bool ->
  Indexing.static_symbol list ->
  Tnode.t Affine.access list ->
  Tnode.t ->
  [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]
(** The read-before-write fact behind the placement decisions and the routine interface: whether
    every read of a node in [accesses] (typically {!affine_accesses}) is covered by prior writes
    ([`Covered]), covered only thanks to the read-modify-write exemption — a read at its enclosing
    statement's own write position ([`Covered_rmw_exempt]) — or not covered ([`Unknown], with a
    witness). [~guards_dominate:true] lets a guarded write cover a read only where every [If] guard
    enclosing the write also encloses the read (default [false]: any write may). Exposed so
    hand-built IR tests can assert the verdict itself where the pipeline's later passes would mask a
    wrong one (gh-ocannl-1244). *)

include module type of struct
    include Ll_print
  end
  with module For_optimize := Ll_print.For_optimize

val is_lane0_guard : Indexing.symbol -> scalar_t -> bool
(** Whether a scalar condition is [Schedule.lane0_loop]'s lane-0 guard ([lane == 0] or [0 == lane])
    for [lane]. Shared by {!fragment_transfer}, {!lane_selected_writes}, [Schedule]'s fragment
    store-back matcher, and [C_syntax]'s privatization write-dominance check. *)

val fragment_transfer :
  into_fragment:bool ->
  t ->
  (Indexing.symbol * int * Tnode.t * Tnode.t * Indexing.Index_vec.t * Indexing.symbol list) option
(** One of the accumulator transfers [Schedule.contract_tensorized_accumulator] synthesizes around a
    persistent fragment's reduction —
    [lane { if lane == 0 { serial copy loops { fragment <- target } } }] for [into_fragment], the
    store back otherwise — as
    [(lane, lane width, fragment, target, target indices, copy symbols innermost-first)]. The
    renderer's fragment-scope recognition and the cost model's operand-load count (gh-ocannl-1254)
    both read regions through it.

    A pad-masked contraction's guarded transfers (the init's [Where], the store-back's [If]s) are
    not transfers, by design: the intrinsic loads and stores move whole tiles, which a padded target
    does not have. A staged GPU pipeline's masked loop-site contraction instead stages them through
    a padded scratch tile and wraps the reduction in a plain region whose target is that tile
    (gh-ocannl-1736, [Schedule.contract_tensorized_accumulator]); elsewhere the masked tile is never
    marked as a simdgroup fragment. A marked fragment's region that this function does not recognize
    is refused by [Schedule.fragment_scope_violations]. *)

val lane_selected_writes : ?shared:Set.M(Tnode).t -> t -> Tnode.t list
(** The nodes [llc] writes under a lane-selecting guard ([if lane == 0] of an enclosing [Workgroup]
    loop, the form of {!fragment_transfer}'s transfers): one hardware thread writing on behalf of
    its workgroup. Includes a workgroup leaf copying from [shared] and its paired tail, whose cells
    companions may read with a different lane partition after a barrier. Such a node carries values
    between threads within one kernel, which a no-alias kernel parameter rules out (gh-ocannl-1598):
    [C_syntax] leaves it unqualified. In first-write order, deduplicated. *)

type fragment_region = {
  fr_init : t;  (** The init transfer, fragment <- target. *)
  fr_reduction : t;
  fr_store : t;  (** The store transfer, target <- fragment. *)
  fr_rest : t list;  (** Statements following the region in the same body. *)
  fr_fragment : Tnode.t;
  fr_target : Tnode.t;  (** The backing target the transfers read and write. *)
  fr_target_base : Indexing.Index_vec.t;  (** The target's base indices at the tile origin. *)
  fr_target_ld : int;  (** [fragment_target_ld] of the target. *)
  fr_tile : t;  (** The one [Tile_mma] accumulating into the fragment in the reduction. *)
}

val fragment_region : t -> fragment_region option
(** The persistent-fragment region [Schedule.contract_tensorized_accumulator] synthesizes,
    recognized at the head of a statement sequence: init transfer, reduction, store transfer
    agreeing on fragment, target, lane, width and indices, with exactly one [Tile_mma] into the
    fragment. The renderer's recognition ([C_syntax], which also requires the fragment to be marked
    in [optimized.simdgroup_fragments]) and the cost model's operand-load count (gh-ocannl-1254)
    share it. *)

val mma_operand_layout :
  swizzle_kind option ->
  ld:int ->
  idcs:Indexing.Index_vec.t ->
  dims:Indexing.Dims.t ->
  [ `Plain | `Swizzled_b128 | `Decline of string ]
(** A tile-MMA operand's layout as the emission hooks receive it: [`Plain] unswizzled,
    [`Swizzled_b128] for a b128-swizzled rank-2 tile addressed from its origin with its minor dim as
    leading dimension; [`Decline] (with the reason) for any other swizzle, which renders the scalar
    fallback without reaching a hook. Shared by the renderer and the cost model (gh-ocannl-1254). *)
