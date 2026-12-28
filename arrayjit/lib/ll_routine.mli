(** Routine data, placement decisions and scheduled kernels. *)

open Base
open Ll_ir
open Ll_queries

(** {2 Optimization} *)

type virtualize_settings = {
  mutable max_visits : int;
      (** Per-cell read multiplicity cap for inlining: a node with a cell read more than this many
          times (as bounded by the affine access relations, gh-554) is never virtualized unless the
          computation is simple or a one-hot selector producer. *)
  mutable max_inline_reduction : int;
      (** Recompute-cost cap for inlining: a node whose setters have enclosing reduction loops
          (loops not appearing in the setter's indices) with a trip-count product exceeding this
          value is never virtualized. Negative values disable the cap. *)
  mutable max_inline_fanin : int;
      (** Transitive fan-in cap for inlining (gh-573): a node whose fully-inlined computation would
          read more than this many distinct materialized nodes — accumulated through chains of
          virtual producers, per setter — is materialized instead. Bounds the per-consumer
          recomputation of accumulation chains (e.g. a transformer's residual stream), which the
          per-node visit and reduction caps cannot see. Negative values disable the cap. *)
  mutable inline_scalar_constexprs : bool;
  mutable inline_simple_computations : bool;
  mutable inline_complex_computations : bool;
  mutable footprint_materialization : bool;
      (** gh-ocannl-616 ([virtualize_footprint_materialization]): whether a node one of the caps
          above would materialize whole may instead be footprint-scoped when every read of it is an
          affine sub-image read — a fresh routine-private scratch shaped like the reader's iteration
          box, filled by a prologue instantiating the node's stored template over that box, right
          after the producer's last write (ahead of the reader for an inherited template) — and the
          total scratch cell count is below the node's element count. Also gates the [Footprint]
          third of the decision vector ([Context.decide_footprint]) and the consumer-side form for a
          node an earlier routine committed [Virtual]. *)
}

val virtualize_settings : unit -> virtualize_settings
(** The process-wide virtualization settings, resolved from configuration on first call so linking
    [arrayjit.ir] without compiling reads no [virtualize_*] / [inline_*] keys (gh-ocannl-2920). *)

type read_charge = {
  loads : Set.M(Tnode).t;  (** Contributors loaded whichever way the selects below go. *)
  sites : Set.M(Read_site).t Map.M(Tnode).t;
      (** gh-ocannl-2196: per contributor of [loads], the distinct sites this level reads it at
          (this level: the statement, [Local_scope] bodies included, or one select arm). A node read
          at [k] sites evaluates [k] cells, so {!Low_level.resolve_alternatives} charges it [k] of
          its alternatives -- counting only sites no enclosing level of the same evaluation (the
          statement, an arm holding this select) already read: those are the same cells
          (gh-ocannl-2228). *)
  selects : select_charge list;  (** The value selects met at this level, program order. *)
}
[@@deriving sexp_of]
(** One evaluation's fan-in contributors with its value selects left unresolved (gh-ocannl-1874):
    which arm a short-circuiting select is charged depends on what each arm's reads expand to, which
    only the transitive inline-fanin guard knows, so the arms are kept apart and
    {!Low_level.resolve_charge} picks after expansion. The analysis is cached across backends, so
    the backend's reading of a select (gh-ocannl-1775) is applied at resolution too. *)

and select_charge = {
  speculable : bool;
      (** {!Low_level.speculable_select} admits it: a backend that eagerly blends loaded arms
          renders it as a blend evaluating every arm. *)
  arms : read_charge list;  (** One per arm, in order; exactly one runs where it short-circuits. *)
}

type traced_array = {
  tn : Tnode.t;
  has_assignment : bool;
      (** The code contains a [Set] or [Set_from_vec] of the node ([Zero_out] is tracked separately
          as [zeroed_out]). Structural replacement (gh-554) for the retired concrete-index tracer's
          per-cell assignment table; per-cell facts are answered by affine queries over the access
          relations instead. *)
  zero_initialized_by_code : bool;
  zeroed_out : bool;
  read_before_write : bool;
      (** The node is read before it is written (i.e. it is recurrent): its entry values are
          consumed, so it is an input of the routine ([input_and_output_nodes]) and not eligible for
          buffer aliasing. For a node that owns a buffer, the verdict is strict of the
          read-modify-write exemption (gh-ocannl-618): a read at its enclosing statement's write
          position still consumes the entry value unless a prior definite write covers its cells —
          the exemption applies to the visit-counting placement heuristics, not to the interface.
          The strict classification closes over the SETTLED placements (in [reconcile_traced_store],
          since placement and legality decisions after [decide_placements] can still flip a
          candidate non-virtual), and a flipped node is promoted [On_device] — an entry-consuming
          node must own a persistent buffer, not [Local] scratch; a node that stays virtual is
          exempt by construction — it has no interface, and the virtualizer's partial-write
          producers depend on that freedom. *)
  read_only : bool;
      (** Surprisingly, the notions of read-only and of constant memory mode come apart: small
          hosted constants are not read-only because they are initialized on devices by being
          assigned to; and a volatile memory mode is read-only from the devices' perspective. *)
  is_scalar_constexpr : bool;
      (** True only if the tensor node has all axes of dimension 1, is either zeroed-out or assigned
          before accessed, is assigned at most once, and from an expression involving only constants
          or tensor nodes that were at the time is_scalar_constexpr. *)
  is_accessing : bool;
      (** False only if the tensor node is built from index embeddings and scalar constant
          expressions. *)
  is_complex : bool;
      (** True only if the tensor node is built from a genuinely complex scalar computation (one
          that accesses other non-constexpr computations). Sharing a loop symbol with another tensor
          does not, by itself, make a node complex (see #134). *)
  prefers_virtual_one_hot : bool;
      (** True when at least one setter for this tensor is a one-hot selector assignment, i.e. a
          [Cmpeq] between the embedded range iterator and a loop-variable-free expression. When
          [has_non_one_hot_setter] is false this tensor is exempt from the visit-count
          [Never_virtual] rule (task-73617488). *)
  has_non_one_hot_setter : bool;
      (** True when at least one setter is NOT a one-hot selector (including [Set_from_vec]). A
          tensor with [prefers_virtual_one_hot && not has_non_one_hot_setter] is the candidate for
          the one-hot virtualizer exemption. *)
  is_range_producer : bool;
      (** True when at least one [Set] assigns this tensor from a bare [Embed_index] scalar, i.e.
          the tensor is a [Range_over_offsets] producer. Used by the indirect arm of
          [is_one_hot_selector_assignment] to prove that a [Get(rtn, [k])] will inline to
          [Embed_index k] rather than arbitrary values (task-73617488). *)
  inline_reduction_extent : int;
      (** The setter-side lower bound for [virtualize_settings.max_inline_reduction]: the largest
          product of trip counts of loops enclosing a setter without appearing in its indices. The
          replay can also retain loops whose indices the inliner could not bind at the read. *)
  read_by_other : bool;
      (** True when some statement other than the node's own setters reads the node. Unlike the
          read-multiplicity metric, same-cell reads count, while a setter's own read-modify-write
          does not. Gates the recompute-cost guard: a node never read in the routine has no inlining
          cost, so it must stay eligible for virtual dead-code elimination. *)
  setter_groups : read_charge list list;
      (** The node's setter statements ([Set]/[Set_from_vec]) as their right-hand sides' fan-in
          contributors ({!Low_level.val-read_charge}) — including reads inside [Local_scope] bodies,
          excluding the node's own read-modify-write self-reads — grouped by write overlap
          (gh-ocannl-2228): two setters whose writes {!Affine.may_touch_same_cell} cannot prove
          disjoint share a group, transitively, each group in program order; a setter loading
          nothing joins no other. Analysis fact behind the transitive inline-fanin guard (gh-573): a
          read of one cell replays every setter of one group (an init and its updates), so a group
          is charged its setters in sequence and the guard takes the maximum across groups, which
          write disjoint cells — a Block/concat node written by one range-guarded setter per
          component costs one component per read. Grouping is conservative: a broad setter bridging
          disjoint ones, a setter under an [If], or two setters reading the same cell of a
          dependency charge more than one cell runs (the materializing direction). *)
  inline_fanin : int;
      (** The transitive inline fan-in [decide_placements] computed for this node under the current
          placements (at least 1). For a node outside a cycle it is the node's per-read charge: the
          widest alternative set of distinct materialized nodes one read of the fully-inlined node
          would load -- conservative, since the tied-maxima unions and capped alternative lists of
          the nodes it reads can only raise it. The members of a cycle of nodes headed for inlining
          share one count (gh-ocannl-1962): the union of the loads all members' setters expand to
          outside the cycle. Computed only while the fan-in cap is enabled
          ([virtualize_settings.max_inline_fanin >= 0]); with it disabled the field keeps its
          initial [1]. Multiplies into the proxy [fa_recompute_cost] (gh-ocannl-637: the fallback
          where the cost model's count is not exact), so the search and the memory-budget planner
          see the fan-in cost of re-inlining a node the fanin cap materialized. *)
}
[@@deriving sexp_of]

val default_traced_array : Tnode.t -> traced_array
(** Default immutable {!traced_array} record for [tn] (all boolean flags [false],
    [inline_reduction_extent = 1], [inline_fanin = 1], [setter_groups = []]). *)

type traced_store = traced_array Map.M(Tnode).t [@@deriving sexp_of]

type 'plc optimize_ctx_over = {
  computations : (Indexing.Index_vec.t option * t) list Map.M(Tnode).t;
      (** The computations (of the tensor node) are retrieved for optimization just as they are
          populated, so that the inlined code corresponds precisely to the changes to the arrays
          that would happen up till that point. Within the code blocks paired with an index tuple,
          all assignments and accesses must happen via the index tuple; if this is not the case for
          some assignment, the node cannot be virtual. Currently, we only allow for-loop symbols in
          assignment indices of virtual nodes.

          A stored computation is a NAMED COMPUTATION, NOT A SNAPSHOT (gh-617, decided as
          recompute-at-read): inlining evaluates it at the consumption site with whatever its
          materialized inputs hold at that moment, so a write to one of its leaves between the
          deferring routine and a consuming read is observed by the splice — whereas the
          materialized reading of the same program snapshots the leaf at the deferring routine's
          execution point. The recompute-vs-materialize semantics is deliberately not fixed at this
          level; users select the reading via the memory-mode intent and via routine boundaries
          (routine execution is manual). See "Recompute-at-read" in docs/lowering_and_inlining.md.

          Persistent since ahrefs/ocannl#1000 Slice 3 (row Y5b): {!Low_level.optimize} and
          {!Low_level.specialize_proc} never mutate the incoming [computations] map; callers obtain
          successor computations from the returned {!routine_over.optimize_ctx}. *)
  placements : 'plc;
      (** Per-compilation-lineage memory-mode resolution
          (docs/design/context-scoped-memory-modes.md): the pipeline's placement decisions (Virtual
          / Local / On_device) land here. The node kind supplies the default
          ({!Tnode.declared_mode}).

          Persistent since ahrefs/ocannl#1000 Slice 4 (row Y1b): a pass, a schedule transform and
          kernel fission each return the state holding what they decided and leave the one they were
          given as it was, so a candidate that is dropped needs no rollback. A routine that follows
          another in a lineage must be given the state the first one returned.

          The type parameter is the compile's stage (Slice 6, row Y1c): {!Tnode.Placements.open_}
          while lowering, schedule transforms and the tuner may still decide, and
          {!Tnode.Placements.sealed} from the moment a routine is laid out and rendered. *)
  alias_candidates : Tnode.t_set;
      (** gh-ocannl-489 liveness-based buffer aliasing: nodes the memory planner may place at
          overlapping byte ranges within the routine's working pool (decided per compile, before
          codegen). Codegen must not emit the [restrict] qualifier for these parameters — whether a
          candidate pair actually shares bytes is settled only at link time, and an aliased
          [restrict] pair is a miscompile. Persistent since ahrefs/ocannl#1000 Slice 3 (row Y5b). *)
}
[@@deriving sexp_of]

type optimize_ctx = Tnode.Placements.open_ optimize_ctx_over [@@deriving sexp_of]

val empty_optimize_ctx : unit -> optimize_ctx

val decide_materialized :
  ?provenance:Tnode.provenance -> optimize_ctx -> Tnode.t list -> optimize_ctx
(** Records an [On_device] decision for each node this lineage has not already resolved otherwise —
    the "materialize this node" move of the placement lattice, and the [Materialize] half of the
    inlining decision vector. Nodes already resolved to [Virtual] / [Local] / [Effectively_constant]
    keep their resolution: decisions are final within a lineage, since already-compiled routines
    depend on them. The argument is unchanged; the result holds the decisions as revisable
    proposals.

    [Context.decide_materialized] is the context-level form (it also commits the decisions,
    {!Tnode.Placements.commit}) and is what ordinary [Assignments] callers want. This raw form
    serves the paths holding an [optimize_ctx] directly: the analyze-only entry points, and
    hand-built [optimize] calls in tests — for which no context-level form can work, since the
    as-written seam replaces the context's lineage state with the optimized record's own
    [optimize_ctx]. *)

val place : optimize_ctx -> Tnode.t -> Tnode.memory_mode -> Tnode.provenance -> optimize_ctx
(** The context with {!Tnode.Placements.update} applied to its {!field-placements}. *)

val decide_search :
  ?provenance:Tnode.provenance ->
  optimize_ctx ->
  (Tnode.t * Tnode.Search_request.t) list ->
  optimize_ctx
(** Applies a searchable placement decision vector ([Materialize], [Inline], [Footprint]) onto
    [optimize_ctx.placements]. [Materialize] uses soft-skip semantics (skipping nodes already fixed
    [Virtual], [Local], [Effectively_constant], or [Require_virtual]); [Inline] and [Footprint]
    record mutually exclusive soft preferences (later wins). *)

(** Granularity of the XOR remap applied to a swizzled node's minor axis (gh-ocannl-481 item 3, D1).
    Both flavors are per-row bijections of the minor axis, so the IR-level semantics are identical;
    they differ in the unit the XOR permutes and therefore in which access pattern they de-conflict.
*)
type swizzle_kind =
  | Swizzle_elem
      (** Element-granularity XOR: [P*C + col] renders as [P*C + (col lxor (P land (C-1)))]. Spreads
          same-column scalar reads of consecutive rows across banks; the flavor the scalar and
          register-blocktiled staged kernels want. *)
  | Swizzle_b128
      (** 16-byte-unit XOR: the column's 16-byte-unit index is XORed with the low bits of the row
          prefix, leaving the offset within the unit alone. This is the CUTLASS-style layout
          [ldmatrix] wants — its 8 per-phase row addresses are 16-byte-aligned, so only a remap that
          keeps 16-byte units intact can both de-conflict them and stay loadable. Requires the row's
          byte length to be a multiple of 16 and a power of two in 16-byte units. *)
[@@deriving sexp, compare, equal]

type flip_alternative = {
  fa_flip : Tnode.Search_request.t;  (** The search reading the flip moves the node to. *)
  fa_recompute_cost : int;
      (** The recompute cost of the recompute reading the flip involves: the modeled op count of one
          instantiation ({!Low_level.recompute_pricer}, gh-ocannl-637) when [fa_modeled], otherwise
          the traced proxy (reduction extent × transitive inline fan-in), times the number of
          instantiations that reading performs — the per-cell read multiplicity for an inlined
          reading, the scratch cell count for a footprint-scoped one (gh-ocannl-616). Without the
          fan-in factor a node the fanin cap materialized would rank among the cheapest to
          re-inline, and the memory-budget planner would prefer undoing exactly the guard's
          decision. *)
  fa_modeled : bool;
  fa_refused : string option;
      (** gh-ocannl-1093: the virtualizer's rejection code where the world
          {!Low_level.recompute_pricer} is handed already shows the flip refused — the virtualizer's
          own walk refusing to store the node's computation (e.g. [9:sibling-escaping-read-index], a
          scalar reduction captured at its setter), which refuses an [Inline] and a [Footprint] flip
          alike, or a read site the inliner cannot serve (e.g. [13:call-site-index-mismatch]), which
          refuses the [Inline] flip only. A refused flip replays to the materialized placement, so
          it stays on the surface to be inspected but is not a decision:
          [Autotune.rank_flip_candidates] and the memory-budget planner exclude it, and its
          [fa_recompute_cost] is the traced proxy of a reading that cannot happen. [None] is not a
          legality verdict — a flip's legality is settled only when the virtualizer replays — and a
          [Materialize] flip is never refused. *)
}
[@@deriving sexp_of]
(** One reading a search can flip a {!flip_candidate}'s node to. *)

type flip_candidate = {
  fc_tn : Tnode.t;
  fc_default : Tnode.Search_request.t;
      (** The reading the default policy decided for the node: [Inline] for a node it left virtual,
          [Footprint] for one it footprint-scoped (by this routine, over this routine's own producer
          or over a template an earlier routine of the lineage left virtual), [Materialize] for one
          a heuristic cap materialized. *)
  fc_alternatives : flip_alternative list;
      (** The readings a search can flip the node to: non-empty, pairwise distinct, none equal to
          [fc_default], most expensive first. Per default reading: [`Inline] offers [`Materialize];
          [`Footprint] offers [`Materialize] and [`Inline] — [`Inline] alone when no routine of this
          specialization writes the node, since nothing would write the buffer; [`Materialize]
          offers [`Inline], plus [`Footprint] when every read is footprintable onto a footprint
          strictly smaller than the node. *)
}
[@@deriving sexp_of]
(** gh-555, one record per node since gh-ocannl-1017: one searchable inlining decision dimension of
    a compile — a node whose placement the default policy decided, with the reading it decided and
    the readings a search can flip it to. The alternatives are the node's mutually exclusive
    readings, so a consumer decides a candidate as a whole — keep the default, or take exactly one
    alternative — and a top-N cut counts candidates. The default is a field rather than an inference
    from which alternatives exist: an inherited footprint-scoped node and a cap-materialized node
    with no smaller footprint both offer [`Inline] alone, from opposite defaults.

    Applying a flip: [`Materialize] via [Context.decide_materialized], [`Inline] via
    [Context.decide_inline], [`Footprint] via [Context.decide_footprint]. An [`Inline] or
    [`Footprint] flip's legality is settled only when the virtualizer replays: a rejected flip
    reproduces the materialized placement. *)

type pipelined_tile = { pt_depth : int; pt_rotor : Indexing.symbol } [@@deriving sexp_of]
(** gh-487: a software-pipelined (double-buffered) staged tile — codegen allocates [pt_depth]
    rotating copies of the tile and renders every access with a buffer-selection term rotated by the
    [pt_rotor] loop counter: reads select copy [rotor mod depth], writes copy
    [(rotor + 1) mod depth] (the schedule emits the loads one iteration ahead), and writes outside
    the rotor loop (the prologue load) select copy 0. The IR keeps the tile's single-copy dims and
    indices — the rotation is a physical-layout choice like {!type-swizzle_kind}, invisible to
    IR-level semantics — so the pipelined rendering is bitwise identical to the unpipelined one. *)

type ('ctx, 'store) routine_over = {
  traced_store : 'store;
  optimize_ctx : 'ctx;
  llc : t;
  merge_node : Tnode.t option;
  workgroup_shared : Set.M(Tnode).t;
      (** [Local]-memory-mode nodes to be placed in workgroup-shared memory ([__shared__] /
          [threadgroup]) instead of kernel-local arrays. Populated by schedule transforms; empty for
          unscheduled code. See docs/design/axis-types-for-loops.md. *)
  simdgroup_fragments : Set.M(Tnode).t;
      (** [Local]-memory-mode accumulator tiles whose init-load, serial reduction and store-back
          form one per-simdgroup fragment lifetime, synthesized by [Schedule.Tensorize] when it
          contracts an enclosing serial reduction. Backends without a fragment rendering ignore the
          marking and use the ordinary local-array code; Metal maps the marked region to a
          persistent [simdgroup_matrix] array. *)
  masked_fragments : Set.M(Tnode).t;
      (** The pad-masked accumulator tiles [Schedule.Tensorize]'s contraction minted
          (gh-ocannl-485): the tile whose guarded transfers round-trip the valid region of a padded
          block through the accumulator. Such a tile is kept out of [simdgroup_fragments] (renderers
          read that set as persistent simdgroup matrices, which the guarded transfers are not), so
          this set is what identifies it -- [Schedule.Fuse_epilogue] recognizes a fragment
          store-back by membership here or in [simdgroup_fragments], never by the node's label
          (gh-ocannl-1721). On a staged GPU pipeline's loop-site contraction the tile is a
          workgroup-shared padded scratch tile staging an unmasked fragment, which is in
          [simdgroup_fragments] (gh-ocannl-1736). Read by scheduling only: no renderer consults it.
      *)
  swizzled : swizzle_kind Map.M(Tnode).t;
      (** Nodes stored in an XOR-swizzled layout (docs/design/tensorize-mma.md, "Swizzled staging"),
          keyed by the remap's granularity ({!type-swizzle_kind}): codegen remaps every element
          access [flat = P*C + col] (with [C] the minor dim, [P] the linearized prefix) to a per-row
          permutation of [col] — a bijection on the buffer, so the IR-level semantics are unchanged;
          only the physical layout differs, spreading same-column accesses across shared-memory
          banks. Populated by [Schedule.Stage ~swizzle]. Renderings that assume a row-major layout
          (vectorized/contiguous multi-element accesses, the register-tiled path) must decline
          swizzled nodes; the tile-MMA intrinsic arms decline [Swizzle_elem] and may consume
          [Swizzle_b128] through [ldmatrix]-style loads. *)
  pipelined : pipelined_tile Map.M(Tnode).t;
      (** gh-487: workgroup-shared staged tiles rendered as [pt_depth] rotating buffer copies (see
          {!type-pipelined_tile}). Populated by [Schedule.Stage ~pipeline_depth] with depth > 1;
          codegen multiplies the tile's allocation by the depth and rotates a buffer-selection
          offset with the [pt_rotor] loop counter. Renderings that assume single-copy storage
          (vectorized/contiguous multi-element accesses) must decline pipelined nodes. *)
  privatized_tiles : (Tnode.t * Tnode.t) list;
      (** gh-ocannl-1463: [(target, tile)] pairs minted by [Schedule.Privatize] (newest-first),
          persisted on [optimized] alongside [pipelined] and [simdgroup_fragments] so bare
          [Schedule.op_legality], multi-[apply] chains, and [Schedule.Validated.check] enforce every
          privatized tile's per-thread lifetime (gh-ocannl-1467). Registers only the privatized
          accumulator tile itself (never [acc_touched], [Stage] tiles, split-reduce partials, or
          fragments). *)
  zero_fringe : Set.M(Tnode).t;
      (** Schedule-minted staged tiles whose whole index space is safe to read: slots outside the
          staged source region (edge tiles of a non-dividing or padded staging, gh-ocannl-485) hold
          0 — the add-reduce accumulation identity — written by the load nest's [Where]-form edge
          guards or by the host-side constant packing. [Schedule.Tensorize] consults this to
          discharge pad guards on the intrinsic path. *)
  flip_candidates : flip_candidate list;
      (** gh-555: the searchable inlining decision dimensions of this compile, one per node, most
          expensive first by each node's most expensive alternative, equal costs in program order
          (the node's first access in the raw lowered code, gh-ocannl-1777; never node id, which
          follows construction order), as decided at the whole-routine specialization
          (schedule-transform copies inherit the whole-routine list). Excluded: nodes never assigned
          or never read (no decision to make), scalar constexprs and pure one-hot selector producers
          (they must stay virtual for their rewrites), and nodes placed by legality, intent or
          observability rather than the heuristic policy. *)
  spliced_rbw : Set.M(Tnode).t;
      (** gh-610 review round 6: the nodes whose [read_before_write] was set by the FINAL-code
          reconciliation (a spliced read preceding, or not definitely covered by, the routine's own
          writes) — as opposed to the raw analysis' uncovered-read classification, which also flags
          every pure input. [Backends]' prior-context demand keys on this set: a reconcile-flipped
          node's entry value must already live in the linked context, while raw-classified inputs
          keep the assignments layer's curated exclusions. *)
  source : t;
      (** The raw lowered code this specialization was decided over (gh-ocannl-786): the routine as
          [Assignments.lower] handed it to [optimize] — rewrites applied, no placement decided,
          every node still present as the statements that set and read it. Schedule transforms
          inherit it unchanged (they transform the decided program, not the decision problem).
          Together with the lineage's prior decisions it is the identity of the placement DECISION
          PROBLEM, which [Schedule_cache.canonicalize_source] renders: a decision recorded against
          that identity addresses its nodes by their first occurrence here, where a node the
          decision inlined is still visible — in [llc] it is not. *)
}
[@@deriving sexp_of]

type 'plc optimized_over = ('plc optimize_ctx_over, traced_store) routine_over [@@deriving sexp_of]
type kernel = (unit, Tnode.t_set) routine_over

type optimized = Tnode.Placements.open_ optimized_over [@@deriving sexp_of]
(** A routine whose placements are still open: what lowering returns, and what schedule transforms,
    the tuner and the cost model work on. *)

type sealed_routine = Tnode.Placements.sealed optimized_over [@@deriving sexp_of]
(** A routine every one of whose stored nodes has its storage decided (ahrefs/ocannl#1000 Slice 6,
    row Y1c): the only form that layout, code generation and linking take, so none of them can be
    handed a placement that is still being decided, and none of them can decide one. *)

val with_placements : _ optimized_over -> 'plc -> 'plc optimized_over

val store_nodes : _ optimized_over -> Tnode.t_set
(** The nodes of the routine's traced store. *)

val routine_written_nodes : optimized -> Tnode.t_set
(** Nodes written by the routine (live writes in [llc] plus virtual producers retained in
    [computations] whose [source] had a live write): the producing-compile write set passed to
    {!Tnode.Placements.seal}. *)

val settled_by : Tnode.provenance
(** The provenance a seal records for the nodes it decides. *)

val seal : optimized -> sealed_routine
(** {!Tnode.Placements.seal} over the routine's own store. Private to the caller: it changes nothing
    in the argument and publishes nothing, so a check of a candidate, or a cache key, may seal what
    it was given. A compile seals once via {!Scheduled.seal} over the routine and all surviving
    kernels. *)

val reopen : sealed_routine -> optimized
(** The routine as the lineage's next compile would see it ({!Tnode.Placements.start}): every
    decision is inherited, so no transform can revise it. For the search and measurement helpers
    that take an open routine. *)

module Scheduled : sig
  type code = t

  type 'plc t
  (** One persistent state and one registry for a nonempty sequence of kernels. A kernel records
      membership only, so all views of a node use the same decision and record. *)

  type open_ = Tnode.Placements.open_ t
  type sealed = Tnode.Placements.sealed t

  val whole : optimized -> open_

  val build :
    optimize_ctx ->
    'a ->
    'a list ->
    f:(optimize_ctx -> traced_store -> 'a -> (optimized * 'b, 'e) Result.t) ->
    (open_ * 'b list, 'e) Result.t
  (** Apply steps in order, each receiving the preceding state and the records already registered. A
      step must derive its returned [optimize_ctx] from the one it receives, since that result
      becomes the state of the entire routine. It may add records but may not replace one. *)

  val build_exn :
    optimize_ctx -> 'a list -> f:(optimize_ctx -> traced_store -> 'a -> optimized) -> open_
  (** Raising form of {!build} without auxiliary results. Rejects an empty sequence. *)

  val cut : optimized -> code list -> open_
  (** Split code without changing store membership or placement. *)

  val segments : 'plc t -> 'plc optimized_over list
  val kernels : 'plc t -> kernel list

  val filter_map2 : open_ -> 'a list -> f:(kernel -> 'a -> kernel option) -> open_
  (** Rewrite code and narrow membership. Keep the original if all kernels disappear. *)

  val seal : lowered:optimized -> open_ -> sealed_routine * sealed * traced_store
  (** Return the lowering and schedule sealed with the same placement, followed by the lowering's
      store extended with the schedule's additions. The lowering itself keeps its original store. *)
end

type footprint = {
  fp_total : int;  (** [fp_working + fp_constants]: the number a memory budget is compared to. *)
  fp_working : int;
      (** Bytes of the working (non-constant) pool as the arena planner would lay it out. Equals
          [fp_dedicated] when there is no liveness plan (config [buffer_aliasing] off, code opaque
          to the liveness fold, or a layout over the per-pool cap). *)
  fp_constants : int;  (** Bytes of the constant / read-only pool, always bump-packed. *)
  fp_dedicated : int;  (** What [fp_working] would be with every node on its own bytes. *)
  fp_planned : int;  (** How many working nodes carried a live span, i.e. were arena-eligible. *)
  fp_nodes : int;  (** In-context nodes scored (working + constants). *)
}
[@@deriving sexp_of, equal]
(** gh-ocannl-498: the backend-agnostic byte footprint implied by an {!optimized} routine's
    placement vector. The allocator-side scorer lives in [Backends.score_footprint]. *)

module For_low_level : sig
  val body_writers : t -> Tnode.t_set
  val routine_local : Tnode.Placements.open_ -> Tnode.t -> bool
end
