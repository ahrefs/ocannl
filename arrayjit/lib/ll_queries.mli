open Base
open Ll_ir

(** gh-ocannl-2196: where one evaluation reads a contributor -- a [Get]'s index expression, or a
    gather's static indices with its dynamic axis and spliced value. Equal keys name one cell. *)
module Read_site : sig
  (** Where a [Get] or a gather reads, as {!direct_read} returns it: [Direct] in {!t} unless one
      evaluation iterates the site's index. *)
  type direct =
    | Static of Indexing.Index_vec.t
    | Gather of { idcs : Indexing.Index_vec.t; dyn_axis : int; dyn_value : scalar_arg }
  [@@deriving compare, sexp_of]

  type t =
    | Direct of direct
    | Iterated of direct
        (** The site's index mentions a loop one evaluation iterates -- inside the right-hand side,
            or an enclosing reduction loop absent from the written indices -- so it reads a cell per
            trip, and is charged every alternative. *)
  [@@deriving compare, sexp_of]

  include Comparator.S with type t := t
end

val direct_read : scalar_t -> (Tnode.t * Indexing.Index_vec.t * Read_site.direct) option
(** The tensor node a scalar expression reads itself (not through a sub-expression), with its static
    indices and {!Read_site.direct}, or [None] (gh-ocannl-1628). Exhaustive on {!Ll_ir.scalar_t},
    the scalar twin of {!Ll_ir.direct_write}, and shared by the read collector
    ({!Low_level.val-read_charge}) and the buffer-access walk, so buffer-read classification (such
    as a gather counting its table) cannot drift between them. [Get_merge_buffer] reads the merge
    buffer rather than the node's context buffer and returns [None]. *)

val scalar_mentions_symbol : Indexing.symbol -> scalar_t -> bool
(** Whether the symbol occurs anywhere in the scalar, including merge-buffer indices and
    [Local_scope] bodies. *)

val has_accumulation : t -> bool
(** Whether the tree carries a read-modify-write accumulation: some [Set] (resp. [Set_local]) reads
    its own target — a loop-carried dependency through memory when the written cell does not vary
    with an enclosing loop. Conservative: [Local_scope] contents count as reading anything, and
    [Tile_mma] and (gh-466) [Set_dynamic] accumulate by construction. Used by the autotune menu and
    by codegen fallbacks that must not assert iteration independence (e.g. vectorization pragmas)
    over an accumulating body (gh-ocannl-468). *)

val scalar_mentions_tn : merge_buffer:bool -> Tnode.t -> scalar_t -> bool
(** Whether the scalar reads the node anywhere, descending into scope bodies and dynamic index
    values (gh-ocannl-639, gh-466). [merge_buffer] decides whether a [Get_merge_buffer] read of the
    node counts: it names the node but reads a separate staging buffer, not the node's own cells.
    With [~merge_buffer:false] it certifies that an accumulation's contribution is free of the
    accumulator's storage, which licenses holding the accumulator out of memory across the
    reduction; a caller that must refuse anything naming the node passes [true] (gh-ocannl-2827). *)

val code_mentions_tn : merge_buffer:bool -> Tnode.t -> t -> bool
(** The statement-body counterpart of {!scalar_mentions_tn}: any read or write of the node, a
    [Tile_mma]'s [d], [a] and [b] included, with the same [merge_buffer] choice. Blind to a
    [Staged_compilation] callback's accesses: pair it with {!Low_level.has_staged_compilation}
    wherever a "no" has to mean "never accessed". *)

val scalar_reads_scope : id:scope_id -> scalar_t -> bool
(** Whether the scalar reads the scope local [id], descending into nested scope bodies — the
    scope-local counterpart of {!scalar_mentions_tn} [~merge_buffer:false]. Distinguishes a
    scope-opening init (a [Set_local] whose value is free of the local) from a self-referential
    update. *)

val reads_scope_before_set : scope_id -> t -> bool
(** [reads_scope_before_set id body] returns [false] iff [body] performs a definitely-executed
    [Set_local id] before any [Get_local id], and [true] otherwise (either [id] is read before any
    definite write, or [body] contains no definite write of [id] at all). Use this to decide whether
    a [Local_scope] or hoisted [Declare_local] declaration needs a zero initializer.

    Definiteness rules: a [For_loop] or [Scan_loop] body write counts as definite only when the loop
    bounds guarantee at least one iteration ([from_ <= to_]), while reads inside loop bodies (and in
    a [Scan_loop]'s carried initializers) always count conservatively; an [If]-guarded write is
    never definite (reads in its condition or body count); a [Tile_mma] checks its [fallback] for
    reads only (never a definite write). Read detection is structural over sub-expressions
    (including projection-discarded operands and nested [Local_scope] bodies). Nested [Local_scope]
    binders introduce distinct [scope_id]s, so there is no shadowing to handle. *)

val loop_ranges : t -> Affine.Loop_ranges.t
(** Every [For_loop] and [Scan_loop] binding within the code, ONE inclusive range per symbol: the
    hull of all its bindings. Loop symbols are not unique within a routine: [validate_loop_binders]
    holds only at [optimize]'s entry, and schedule rewrites emit sibling nests sharing a symbol by
    design (staging transfer nests, a materializing unroll's copies), with possibly different
    bounds. A per-binding list would let a first-binding lookup drop the siblings' values, the hole
    gh-ocannl-1282 went through (gh-ocannl-1305). The box environment for {!Affine} queries, and
    what {!Low_level.peel_accum_nest} classifies its guard symbols against: one absent from it is
    bound outside every loop (a static index parameter, a runtime extent) and cannot select among
    any level's iterations. *)

val scope_value_syms : t -> (int, Indexing.symbol list) Base.Hashtbl.t
(** The value-dependence symbols of statement-level scalar scope-locals, whole-code: per scope id,
    the sorted, deduplicated union of the symbols its statement-level [Set_local] assignments (and
    [Scan_loop] implicit init/rotation assignments) depend on, transitively through [Get_local]
    references (such a local may be assigned in one statement and read in another — the
    shared-definition / CSE-hoisted pattern). Assignments inside [Local_scope] bodies are
    deliberately not recorded: a scope id is re-instantiated at every use site with per-site loop
    symbols, so a global union would import foreign statements' symbols into unrelated setters;
    scope-internal flow is covered lexically by {!scalar_value_syms} (over-approximating a
    [Local_scope]'s value by the union of symbols in its body's scalar expressions). Consumed by the
    setter value scans ({!affine_relations} and [Parallel_chains.scan_accesses]) so a value routed
    through a scope-local is not laundered of its symbols (gh-494 per-thread value-variance). *)

val scalar_value_syms :
  locals:(int, Indexing.symbol list) Base.Hashtbl.t -> scalar_t -> Indexing.symbol list
(** Loop symbols a scalar expression's value depends on syntactically — index symbols of reads,
    embedded indices, dynamic-index sub-expressions — resolving scope-locals through [locals] (from
    {!scope_value_syms}). *)

val affine_relations : t -> Tnode.t Affine.access list * Tnode.t Affine.statement_effect list
(** gh-494 waypoint 1: the routine's tensor-node accesses as explicit affine relations
    ({!Affine.access}), extracted from (typically optimized) code, in program order (a statement's
    right-hand-side reads precede its write; [Local_scope] bodies are descended into at their use
    site; [Tile_mma] is traversed through its scalar [fallback] — the statement's access footprint,
    as in the [Parallel_grid] traversal — followed by an [Mma] effect row). Projection-discarded
    operands ({!Ops.Only_first} / {!Ops.Only_second}) contribute no accesses or effects. Scalar
    gatedness ([a_gated] on tensor reads, [e_gated] on [Local_read] — including a [Scan_loop]'s
    synthetic rotation read — and [Merge_read] effects) is a conservative, backend-independent
    syntactic flag following the {!Ll_ir.Access_fold} convention (not actual emission placement: a
    backend may blend a select, and {!Low_level.Scope_order.val-plan} may emit a select-arm scope
    unconditionally when its local is also read outside the arm). Condition operands inherit
    enclosing gatedness without introducing it; the second operand of a binary gate
    ({!Ops.Gated_second}) and the arms of a select ({!Ops.Cond_and_one_arm}) mark their reads gated.
    Entering a [Local_scope] body resets gatedness to whether an enclosing select arm is active: a
    body under a binary gate alone clears gatedness, whereas one under a select arm stays gated
    (gh-ocannl-2145). Beside the accesses, from the same walk (gh-ocannl-1016), the
    {!Affine.statement_effect} rows: everything the code does that no tensor-node access carries —
    scope-local writes, reads and declarations (for [Declare_local], [Local_scope] and [Scan_loop]'s
    carried [prev]/[next], each named by its node and scope id, so both hazard and binder queries
    read the rows; gh-ocannl-2872), [Local_scope] bodies, barriers, opaque [Staged_compilation]
    (whose accesses are not enumerated: callers needing exhaustiveness check for the [Staged] row),
    [Tile_mma] as a construct, and merge-buffer reads. A "between two points, what else runs?"
    question is a query over the pair — never a fresh walk over the raw code. *)

type local_binders
(** Per-local enclosing binder sets extracted from {!Affine.Local_declare} rows of
    {!affine_relations}, shared by {!Low_level.val-parallel_violation} and [Schedule.loop_verdict]
    (gh-ocannl-1463, gh-ocannl-2872). *)

val local_binders_of_effects : Tnode.t Affine.statement_effect list -> local_binders
(** Collects, for each declared scope local in [effects], every enclosing loop symbol in its
    [Affine.Local_declare] row(s). *)

val local_bound_in_loop : local_binders -> loop_index:Indexing.symbol -> scope_id -> bool
(** Whether [id] has a declaration enclosed by [loop_index] in [binders]. *)

val affine_accesses : t -> Tnode.t Affine.access list
(** The access half of {!affine_relations}. *)

val iter_buffer_accesses : touch:(Tnode.t -> unit) -> on_opaque:(unit -> unit) -> t -> unit
(** Calls [touch] on every node whose context buffer the statement reads or writes, [Local_scope]
    bodies included, and [on_opaque] on [Staged_compilation]. Scope locals and the merge buffer own
    no context buffer and are skipped. *)

val touched_tns_in_order : t -> Tnode.t list
(** The nodes {!code_mentions_tn} [~merge_buffer:false] reports, each once, in the order the code
    first touches them (gh-ocannl-1473). A function of the code alone, independent of node uids and
    of any hash-table traversal, so two fresh builds of one program list corresponding nodes at the
    same positions -- the order kernel parameters and local declarations are emitted in. Equally
    blind to [Staged_compilation]. *)

val buffer_access_spans : stmt_serial:bool -> t list -> (Tnode.t, int * int) Base.Hashtbl.t option
(** gh-ocannl-489 liveness-based buffer aliasing: per-tnode access span over the final
    (post-schedule, post-fission) code of a routine, as a closed interval of positions; the input is
    the routine's kernels in execution order (a singleton when not fissioned).

    Position granularity is the soundness crux. With [stmt_serial:true] every top-level statement of
    every segment gets its own position — sound only for backends where consecutive top-level
    statements of one compiled procedure are fully synchronized (the C backends — parallel [Grid]
    dispatches join before the next statement); with [stmt_serial:false] all statements of a segment
    share one position, since on GPU backends a kernel's top-level statements have no grid-wide
    synchronization between them (that lack is exactly where fission cuts), so only segment
    boundaries — device-ordered by the fissioned routine's event chain — separate lifetimes.

    Accesses are collected structurally over context-buffer reads and writes (including inside
    [Local_scope] bodies and [Tile_mma] headers and fallbacks; excluding scope locals and
    [Get_merge_buffer]). Returns [None] when the code contains [Staged_compilation] (opaque
    accesses: no aliasing plan can be trusted). *)

val contains_explicit_barrier : t -> bool
(** Whether [llc] contains an explicit {!Ll_ir.t.Workgroup_barrier} statement (excluding bare
    {!Ll_ir.t.Tile_mma} on CPU register-tiled schedules). *)

val contains_barrier : t -> bool
(** Whether [llc] contains an explicit {!Ll_ir.t.Workgroup_barrier} or a {!Ll_ir.t.Tile_mma}
    statement. *)

val has_staged_compilation : t -> bool
(** Whether the code holds a [Staged_compilation] anywhere, scalar positions included: a callback
    whose emitted code no analysis can inspect, so it may access any node. *)

val contains_if : t -> bool
(** Whether [llc] contains an {!Ll_ir.t.If} conditional statement (including inside nested
    {!Ll_ir.scalar_t.Local_scope} bodies). *)

val loop_trip_count : int -> int -> int option
(** Zero for any reversed bounds, [None] for a live loop too wide for an int. *)

val loop_trip_count_exn : int -> int -> int
(** As {!loop_trip_count}, raising [Invalid_argument] on overflow during rendering. *)

module For_low_level : sig
  val scalar_has_staged : scalar_t -> bool
  val is_embedded_range_iterator : Indexing.symbol -> scalar_t -> bool
  val cond_mentions_index : scalar_t -> bool
  val axis_index_mentions_symbol : Indexing.symbol -> Indexing.axis_index -> bool
  val checked_loop_width : int -> int -> int option

  val alpha_comparators :
    unit ->
    (t -> t -> bool)
    * (scalar_t -> scalar_t -> bool)
    * (Indexing.axis_index -> Indexing.axis_index -> bool)

  val computation_reads_merge : self:Tnode.t -> t -> bool
  val code_reads_scope : id:scope_id -> t -> bool
end
