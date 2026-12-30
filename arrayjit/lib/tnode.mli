(** Tensor nodes: identity, precision lifecycle, kind-derived placement defaults, value-bounds
    tracking, and per-lineage placement tables. *)

open Base

(** Concrete per-lineage placement decision (docs/design/gh-ocannl-1000.md §2.1): only these three
    decisions can inhabit {!Placements.sealed}; unresolved non-virtual constraints live solely
    inside {!Placements.open_}. *)
type decision = Virtual | Local | On_device [@@deriving sexp_of, compare, equal]

(** Explicit per-compile placement and observation requests (docs/design/gh-ocannl-1000.md §2.1).
    Replaces the retired [Low_level.reading] vocabulary and mutable node intent setters. *)
type request =
  | Observe
      (** Host-readable: never [Local], never buffer-aliased; leaves [Virtual] open for
          recomputation. *)
  | Materialize  (** Physical [On_device] storage: never [Virtual], never [Local]. *)
  | Inline  (** Soft virtualization preference: exempts from heuristic caps, falls back legally. *)
  | Footprint  (** Footprint-scoped read preference: exempts from caps, falls back to inlining. *)
  | Require_virtual  (** Hard virtualization promise: refuses if uninlinable. *)
[@@deriving sexp, compare, equal]

val request_to_string : request -> string

val requests_phrase : request list -> string
(** OCaml argument for a diagnostic about a single node, written as [tn]. *)

(** The three-valued searchable subset of {!type-request} used by flip candidates, placement search,
    and persisted placement entries so [Observe] and [Require_virtual] are excluded by type. *)
module Search_request : sig
  type t = Materialize | Inline | Footprint [@@deriving sexp, compare, equal]

  val to_request : t -> request
  val to_string : t -> string
end

type seed_proposal = [ `Never_virtual | `Local ] [@@deriving sexp, compare, equal]
type hard_request = Hard_materialize | Hard_virtual [@@deriving sexp, compare, equal]
type soft_preference = Pref_inline | Pref_footprint [@@deriving sexp, compare, equal]

type node_requests = { observe : bool; hard : hard_request option; soft : soft_preference option }
[@@deriving sexp, compare, equal]
(** Per-node normalized requests: at most one hard storage requirement and at most one soft
    preference, making [Materialize]/[Require_virtual] and [Inline]/[Footprint] conflicts
    unrepresentable by type. *)

val merge_seed_proposals : seed_proposal -> seed_proposal -> seed_proposal
(** The one seed that grants both: [`Local] places the node outside [Virtual] too, so it wins over
    [`Never_virtual] in either order. No two seeds contradict each other; a seed that contradicts a
    {!type-request} is refused by {!Placements.admit_computation}. *)

type memory_mode =
  | Effectively_constant  (** A constant, or a subset of [Virtual]. *)
  | Virtual
      (** The tensor node's computations are inlined on a per-scalar basis. The node has no buffer
          in any context; its defining computation is tracked (in [Low_level.optimize_ctx]), so it
          can be recomputed on demand by later routines and by authorized host reads
          ([Context.to_host], gh-ocannl-777). Observability is inductive, not intrinsic:
          recomputation requires the nodes the tracked computation reads to be observable
          themselves, so a [Virtual] node that depends -- directly or transitively through other
          [Virtual] nodes, with no materialized node between -- on a [Local] node inherits its
          unobservability ([Context.observability] reports the path). *)
  | Never_virtual  (** An as-yet-unresolved request; resolves to [Local] or [On_device]. *)
  | Local
      (** Routine-scoped scratch: the tensor node exists only for the duration of a single call to a
          compiled function, stored to whatever degree the optimizer decides on (e.g. a stack
          array), and is not persisted across calls. It is not materialized (owns no context buffer)
          and is not available for merging across devices. [Local] is {b unobservable}. Its
          computation is not tracked, and compiling a later routine that reads it raises a
          [User_error] directing the caller to request storage from its producer. This mode is only
          ever assigned by the compiler (never requested), reserving the freedom to optimize
          placement of nodes whose lifetime is confined to one routine. *)
  | On_device
      (** The tensor node is stored on the devices that compute with it and persisted across
          function calls. It is available for merging across devices (for devices that support
          merging / P2P). Authorized CPU-side access (printing, persistence, inspection) is
          on-demand via context-mediated device-to-host transfers; no host copy is stored on the
          node. *)
[@@deriving sexp_of, equal]

(** Why the virtualizer refused to store a computation for inlining, decided where the computation
    is captured ([Ll_capture.For_low_level.check_and_store_virtual]). *)
type capture_rejection =
  | Lhs_idcs_differ
  | Index_not_groundable
  | Sibling_escaping_write_index
  | Staged_compilation
  | Sibling_escaping_read_index
  | Escaping_index_symbol
  | Already_non_virtual
  | No_setter
  | Declare_local
  | Affine_not_injective
  | Concat_index
  | Workgroup_barrier
  | Guarded_computation
  | Tile_mma
  | Dynamic_write
  | Enclosing_repetition_loop
  | Scan_recurrence
  | Capture_reads_merge
  | Capture_reads_local
  | Capture_read_uninlinable
  | Capture_cyclic_replay
  | Capture_mid_write_read
[@@deriving equal, enumerate]

(** Why a stored computation could not be instantiated at a read site
    ([Ll_replay.For_low_level.instantiate_computations]). *)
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
[@@deriving equal, enumerate]

(** A rejection code, typed by the stage that decides it (gh-ocannl-2665): each stage raises or
    returns its own variant, so neither can report the other's reason. *)
type rejection = At_capture of capture_rejection | At_instantiation of instantiation_rejection
[@@deriving equal, enumerate]

val rejection_to_string : rejection -> string
(** The code's tag, ["<code>:<kebab-case-reason>"] as for {!provenance}. *)

val sexp_of_rejection : rejection -> Sexp.t
(** The atom {!rejection_to_string} spells. *)

(** Why a memory mode was requested or decided (gh-ocannl-609).

    Two kinds of tag, and the split is a layering decision, not a convenience. A decision that only
    ever gets {e recorded} is a {!Site} carrying its own explanation: the ~60 of those are minted
    across nine modules, from the C renderer's storage queries to the scheduler's tile placements,
    and giving each a constructor would make this type -- which sits at the bottom of the dependency
    graph, since {!module-Placements} is here -- enumerate the vocabulary of every module above it.
    A tag that some other code {e reads back} gets a constructor instead, so the reading is an
    exhaustive match rather than a string comparison that can silently stop matching.

    A [Site]'s string is spelled ["<code>:<kebab-case-reason>"], and so is every constructor's
    rendering: the numeric code is the integer this used to be, kept so that issues, comments and
    goldens citing e.g. [Non_virtual 13] or "provenance 39" still resolve. Codes are not unique --
    two sites that were the same integer stay the same integer and are told apart by their reasons.
    Those collisions are pinned by [test/operations/provenance_tag_inventory], which refuses a new
    one: a new tag takes a number that inventory's golden does not list. *)
type provenance =
  | Visit_cap
      (** Per-cell visits above [virtualize_max_visits], or an uncovered read. One of the three
          heuristic caps of [Low_level.decide_placements]: policy priors, which the decision-vector
          search may flip back to inlining, unlike a legality or observability verdict. *)
  | Inline_reduction_cap
      (** Setter-side reduction extent or read-site replay extent above
          [virtualize_max_inline_reduction]. *)
  | Inline_fanin_cap  (** Transitive fan-in above [virtualize_max_inline_fanin]. *)
  | Observed_reader_reads_local
      (** The reader owns an observable buffer and its already-captured lexical scopes still compute
          the values they captured. *)
  | Read_before_write
      (** An uncovered read within the routine: the node is an input, so it owns a device buffer
          whose prior contents are preserved. Minted from two sites -- the lenient verdict of
          [decide_placements] and the strict re-classification in [reconcile_traced_store]. *)
  | Scope_local  (** A scope local the inliner minted, committed [Virtual] by cleanup. *)
  | Surviving_read
      (** A read that survived inlining, so its target must be materialized. Cleanup is the
          commitment point, not a re-assertion: a node read here but written only under a
          virtualized setter is decided right now. *)
  | Rejected of rejection
      (** The virtualizer refused to inline the node, which is therefore [Never_virtual]. Its
          s-expression is that of a {!Site} carrying the code's tag. *)
  | Site of string
      (** A decision no other code reads back, explained by its own tag. Keeping these out of the
          constructor list is what stops this type from growing a case per backend query site. *)
  | Refined of provenance * provenance
      (** A decision that defaulted an earlier one into a concrete placement ({!Placements.seal}):
          the prior decision, then the one that resolved it. Renders as
          ["39:inline-reduction-cap -> 1000:routine-settlement"] -- what the retired
          [1000 * prior + own] arithmetic encoded as the undecodable [39432]. *)
[@@deriving sexp_of, equal]

val provenance_to_string : provenance -> string

val leading_provenance : provenance -> provenance
(** The decision the later ones refined: the leftmost tag of a {!Refined} chain, which
    {!Placements.seal} builds left-nested. *)

(** Initial placement of a compiler-created node. *)
type minted_role =
  | Minted_virtual  (** [Virtual] intermediate. *)
  | Minted_local  (** [Local] tile or replica. Fission may promote it to [On_device]. *)
  | Minted_scratch  (** [Never_virtual] scratch. The placement policy chooses its storage. *)
  | Minted_device  (** [On_device] temporary. *)
  | Minted_packed_constant  (** [Effectively_constant] panel packed from host data. *)
[@@deriving sexp_of, equal]

(** Construction facts that supply the starting mode for subsequent requests. *)
type kind =
  | Computed  (** No initial placement constraint. *)
  | Literal_constant of { persistent : bool }
      (** [Effectively_constant]. A persistent literal retains host constancy after materialization.
          Numbers and bits are constant only while the declaration remains [Effectively_constant].
      *)
  | Host_data of { mutable_ : bool }
      (** [On_device]. Setting [mutable_ = false] promises values equal to the registered host data
          until promotion to a parameter. *)
  | Parameter  (** [On_device]. Only parameters keep a per-context buffer even when read-only. *)
  | Minted of { role : minted_role; by : provenance }
      (** A compiler-created node with the placement and provenance of its minting site. *)
[@@deriving sexp_of, equal]

module Kind_cell : sig
  type t [@@deriving sexp_of]
end

type delayed_prec =
  | Default of Ops.prec
  | Inferred of Ops.prec Utils.Lazy.t
  | Specified of Ops.prec
[@@deriving sexp_of]

val set_prec_write_hook : (unit -> unit) -> unit
(** Installs the session hook the tensor frontend registers (gh-ocannl-1624): called once per write
    that changes a node's delayed precision, so the frontend counts it as a session mutation. Direct
    low-level use with no frontend session sees the no-op default. *)

(** A node's delayed precision, sealed (gh-ocannl-1624) together with the storage precision it
    settles into: read with [get], written only by the guarded [update_prec] / [update_infer_prec]
    -- which {!update_prec} and {!update_infer_prec} wrap -- each write that changes the value
    reported to the hook {!set_prec_write_hook} installs. [storage] is the node's
    {!field-storage_prec}, forced from the value; once it is forced, [update_prec] only validates
    and [update_infer_prec] refuses. The cell owns that lazy, so no caller can hand the guard a
    different one. *)
module Prec_cell : sig
  type t [@@deriving sexp_of]

  val make : ?stated:Ops.prec option Utils.Lazy.t -> delayed_prec -> t
  (** [stated] is, for a node inferred bottom-up, the promotion of what its operands state
      (gh-ocannl-2028): [None] inside the lazy when no operand states a precision. *)

  val get : t -> delayed_prec

  val stated : t -> Ops.prec option
  (** The precision something states for this cell: its specified precision, else what its operands
      state ([make]'s [stated]). [None] for a free cell: a top-down cell nothing specified, or a
      bottom-up cell none of whose operands, transitively, states a precision. *)

  val storage : t -> Ops.prec Utils.Lazy.t
  val update_prec : ?only_if:(Ops.prec -> bool) -> name:(unit -> string) -> t -> Ops.prec -> unit

  val update_infer_prec :
    ?only_if:(Ops.prec -> bool) -> name:(unit -> string) -> t -> Ops.prec Utils.Lazy.t -> unit

  val follow :
    ?only_if:(Ops.prec -> bool) -> name:(unit -> string) -> t -> Ops.prec Utils.Lazy.t -> unit
  (** [update_infer_prec] for a link whose target may itself be inferred from readers of this cell
      (gh-ocannl-1967: an initializer's node following its parameter). The cell keeps the precision
      it would have settled into without the link, which is what {!bottom_up} then answers, so the
      link closes no cycle through a bottom-up reader. *)

  val follow_if_free : name:(unit -> string) -> t -> Ops.prec Utils.Lazy.t -> unit
  (** [follow] of a float cell by a consumer's precision, which the cell takes only if it is free
      ({!stated} is [None]) and the consumer's precision is a float, both decided when the cell
      settles (gh-ocannl-2028); otherwise the link promotes by the cell's own value, changing
      nothing. *)

  val bottom_up : t -> Ops.prec
  (** The precision a consumer promoting from its operands reads: the storage precision, except for
      a cell that {!follow}s another and holds no specified precision, which answers the precision
      it had before the link. Forces what it answers. *)

  type snapshot
  (** The cell's value at a checkpoint, bound to the cell (gh-ocannl-903). *)

  val snapshot : t -> snapshot

  val restore : snapshot -> unit
  (** Puts the recorded value back, as a counted write. *)

  val settling_began_since : snapshot -> bool
  (** Whether forcing the cell's storage began after the snapshot -- returned or raised: either way
      its lazy is memoized, and no rewind can reset it. *)

  val snapshot_changed : snapshot -> bool
  (** Whether the value differs (physically) from the recorded one: a diagnostic. *)
end

(** Per-tensor scalar value bounds: the interprocedural layer of the interval analysis
    (docs/design/interval-analysis-scalar-t.md), the third instance of the {!delayed_prec}
    propose/settle lifecycle. Writers {e propose} bounds (joined, like [Inferred] promotion); a
    reader that discharges a guard against the candidate {e settles} it (like forcing the prec
    lazy); a post-settlement proposal that does not fit the settled interval is an error (like
    {!update_prec} on a settled precision) -- otherwise already-generated code that folded a bounds
    guard away would become unsound.

    Phase B v1 execution anchoring (binding constraint 3): every compiled device write of a node
    proposes [Interval.top] at lowering time (see [Low_level.optimize_proc]), so a candidate can
    only be narrower than [top] for host-initialized, never-device-written tensors; guard folds
    therefore never depend on device-computed values, sidestepping the
    runs-never/runs-later/runs-repeatedly hazards. *)
type bounds_state =
  | Bounds_unknown  (** No proposal yet: readers fall back to the precision's machine range. *)
  | Bounds_proposed of Interval.t  (** Join of all proposals so far. *)
  | Bounds_settled of Interval.t
      (** Consumed by a guard fold; subsequent proposals must fit or raise. *)
[@@deriving sexp_of]

val default_namespace : string

val validate_namespace : string -> unit
(** Namespaces must be legal C-family identifiers so they can prefix generated-code identifiers and
    debug names verbatim (rendered as [ns__n42]); see gh-ocannl-372. *)

val set_current_namespace : string -> unit
val get_current_namespace : unit -> string

(** Display-only tensor label (gh-ocannl-2846). Composes onto new nodes and renders for humans;
    exports no equality, ordering, hashing, or [string]/[string list] projection, so code cannot
    branch on a node's label.

    Residuals that OCaml's abstract type cannot prevent: polymorphic [Stdlib.(=)], capturing
    {!Label.pp} output through [Stdlib.Format.asprintf], inspecting {!Label.sexp_of_t} (needed by
    {!Tnode.sexp_of_t} and checkpoint persistence), and the codegen renderer boundary
    ({!module-Ident_minter}, [Low_level.get_ident_within_code]). *)
module Label : sig
  type t [@@deriving sexp_of]

  val empty : t
  val of_string : string -> t
  val of_list : string list -> t
  val cons : string -> t -> t
  val append : t -> t -> t
  val concat : t list -> t

  val pp : ?sep:string -> Stdlib.Format.formatter -> t -> unit
  (** Renders the raw label components joined by [sep] (default ["_"]). *)
end

(** The namespace a node carries, display-only (gh-ocannl-2665). Any caller can create a node under
    any legal namespace, so it says nothing about which pass made the node: a role is a set the
    minting pass fills, keyed by {!field-uid}. The type therefore has no equality, ordering, hashing
    or [string] projection, and no constructor either: a caller names a namespace as a [string]
    ({!Create.node}, {!find_namespaced}), and there is no value to hold a node's against.

    The residuals are {!Debug_name}'s: polymorphic [Stdlib.(=)] between two nodes' namespaces, a
    polymorphic table keyed by one ([Hashtbl.Poly], [Stdlib.Hashtbl]), and the text captured from
    {!Namespace.pp}, {!Namespace.sexp_of_t} or an identifier such as {!val-id}. *)
module Namespace : sig
  type t [@@deriving sexp_of]

  val pp : Stdlib.Format.formatter -> t -> unit
end

(** Display-only tensor debug name (gh-ocannl-2846). Renders for humans; exports no equality,
    ordering, hashing, [string] projection, or conversion to {!Label.t}, so code cannot branch on a
    node's debug name or minted code name.

    Residuals that OCaml's abstract type cannot prevent: polymorphic [Stdlib.(=)], capturing
    {!Debug_name.pp} output through [Stdlib.Format.asprintf], inspecting {!Debug_name.sexp_of_t},
    and the codegen renderer boundary ({!module-Ident_minter}, [Low_level.get_ident_within_code]).
*)
module Debug_name : sig
  type t [@@deriving sexp_of]

  val pp : Stdlib.Format.formatter -> t -> unit
  (** Renders the debug name onto a [Format] formatter (e.g.
      [Stdlib.Format.asprintf "%a" Debug_name.pp]). *)

  val output : Stdlib.Out_channel.t -> t -> unit
  (** Writes the debug name to an output channel (e.g. [Stdio.printf "%a" Debug_name.output]). *)
end

(** A snapshot of the margins at layout commitment. *)
module Padding : sig
  type t
end

type t = private {
  storage_prec : Ops.prec Utils.Lazy.t;
  dims : Indexing.Dims.t Utils.Lazy.t;
      (** Physical extents including padding. Forcing fixes them independently of the shape's
          arrays. Nodes created from padded data already have their dimensions at construction. *)
  padding : (Padding.t * float) option Utils.Lazy.t;
      (** If the tensor node is pre-padded, this is the pair of (left padding, right padding) per
          axis and the padding/neutral value. Both the margins and the neutral value are part of the
          node's identity: they commit when this lazy is forced (the node's first compilation), the
          margins permanently hold the neutral value, and later conflicting demands — more padding,
          or margin-touching operations expecting a different neutral — are rejected at
          shape-inference time. *)
  precision_from_data : bool;
      (** Storage precision was fixed by an initialization array at construction. An ndarray-backed
          node has no defining fetch and may still infer its layout. *)
  layout_at_creation : bool;
      (** The node keeps an array it was given ({!Create.from_padded}: [wrap], [wrap_padded],
          [wrap_param], a loaded checkpoint), so {!field-padding} committed at creation rather than
          at the node's first compilation or host access. Read by shape inference to say, when a
          padded consumer demands more margins than the committed layout has, which remedy applies
          (gh-ocannl-2041). *)
  id : int;
      (** The within-session id ("s_id" of gh-ocannl-372): consecutive number for nodes created in
          the current session, restarting at 0 on [Tensor.unsafe_reinitialize]. Full node identity
          for presentation and persistence is the pair ({!field-namespace}, [id]); in-memory
          identity is {!field-uid}. *)
  namespace : Namespace.t;
      (** The namespace qualifying {!field-id}, stamped at creation from the ambient namespace
          ({!get_current_namespace}) unless created with an explicit [?namespace] (persistence
          loads, schedule-internal nodes). Grads share their value node's session namespace. Elided
          from sexps and renderings when it is {!default_namespace}. *)
  uid : int;
      (** Process-unique identity, from a counter that {b no} reinitialization ever resets -- unlike
          {!field-id}, which restarts at 0 on [Tensor.unsafe_reinitialize] for deterministic
          printing. All comparison/hashing (hence every tnode-keyed map, set and cache in the
          process) uses [uid], so a stale entry surviving a reinitialization can never alias a fresh
          tnode that reuses its [id]. Excluded from sexps to keep debug output
          reinitialization-deterministic. *)
  label : Label.t;
      (** Display information. It is better if the last element of the list is the most narrow or
          alphanumeric, e.g. an identifier. *)
  delayed_prec_unsafe : Prec_cell.t;
      (** Participates in the computation of {!field-storage_prec}. Sealed (gh-ocannl-1624): read
          with [Prec_cell.get] (or {!get_specified_prec}), written only by {!update_prec} and
          {!update_infer_prec}, which guard it and count each write. *)
  mutable bounds : bounds_state;
      (** Scalar value bounds summary; see {!bounds_state} for the lifecycle. *)
  kind_cell : Kind_cell.t;
      (** Fixed at construction except for promotion of an open frontend initializer. *)
  zero_valid : bool;
      (** Declared accumulator semantics: allocation-time zero is a correct value for this node, so
          [Context.run] may bind it as a READ-ONLY input that nothing has written (gh-ocannl-1462),
          and [debug_fill_fresh_outputs] leaves it at that zero where a routine carrying it as
          embedded state reads it first (gh-ocannl-1966). Set at creation of every gradient node (by
          [Tensor]) and by [~zero_valid:true]. It is permission to consume the zeros a fresh buffer
          holds, not evidence that a buffer was written: it does not excuse an unwritten
          read-before-write input, nor any other node aliasing or slicing this one. *)
  slice_of : (t * Indexing.static_symbol) option;
      (** When [Some (parent, batch_idx)], this node is an [\@|] sub-tensor slice of [parent]. Set
          at construction, even when lowering copies the slice. Direct host writes are refused
          before any placement has decided whether the slice aliases its parent. *)
  mutable code_name : Debug_name.t option;
}
[@@deriving sexp_of]

val compare : t -> t -> int

val set_session_gate : (unit -> unit) -> unit
(** Installs the session gate the tensor frontend registers (gh-ocannl-1301): it raises while the
    frontend's inference session is inconsistent. The default, for low-level use with no frontend
    session, is a no-op. *)

val run_session_gate : unit -> unit
(** Runs the installed session gate: before every compile. *)

val set_validity_check : (t -> unit) option -> unit
(** Installs the frontend's stale-node check (gh-ocannl-1301), or none: it raises on a node the
    frontend discarded. [None], the default, means no node is stale. *)

val get_validity_check : unit -> (t -> unit) option
(** The installed stale-node check, if any: a caller applying it to many nodes skips collecting them
    when there is none. *)

val check_valid : t -> unit
(** Applies the installed stale-node check, if any, to the node: done to every node a compiled
    program references and to host transfers. *)

val num_elems : t -> int

val checked_size_in_bytes_peek : t -> int option
(** Like {!size_in_bytes_peek}, returning [None] for an unrepresentable size so a budget check can
    decline a placement. *)

val size_in_bytes_peek : t -> int
(** [tn]'s size in bytes at its storage precision: its element count times the storage width,
    computed on each call with checked integer arithmetic from the node's [dims] (padded, so its
    [padding] too) and [storage_prec] lazies. Raises [Utils.User_error], naming the node, when the
    byte count overflows [int] (which can occur under [large_models = true], where the padded-numel
    contract bounds only element count). The node caches no separate byte count. Forcing those
    lazies on a node still open has their own effects: it can finish the shape inference its dims
    depend on, and settle the precisions of the operands an inferred precision is computed from.
    {!header} prints it (rendering ["<overflow>"] rather than raising on overflow), so the header
    reports a property of the node rather than whether some code path happened to force a byte-size
    lazy (gh-ocannl-1369). The schedule-time estimates one backend alone runs
    ([Schedule.thread_private_bytes], [Schedule.workgroup_memory_bytes]) read it too, over the nodes
    of a kernel every backend's codegen sizes the same way; and so do the backends' device-to-device
    transfers, of a node both contexts compiled, where there is no byte-size suspension for a second
    domain to be forcing at once ([Lazy.Undefined], gh-ocannl-2791). *)

val dims_array : t -> int array
(** Force the physical dimensions, including padding, and return an independent copy. *)

val dims_without_padding : t -> int array
(** Force the dimensions and return an independent array of semantic extents. *)

val get_padding : t -> (Ops.axis_padding array * float) option
(** Force padding and return an independent copy of the margins with their neutral value. *)

val ndarray_backed : t -> bool
(** An ndarray supplied this node's initial values and storage precision, so its forward has no
    defining fetch. *)

val ident_prefix : string -> string
val id : t -> string

val pp_label_name : Stdlib.Format.formatter -> t -> unit
(** Renders the stable pre-minting identifier of a node: the identifier the default ([heuristic])
    style mints when no other node of its routine carries the same label (identifier components with
    operator labels dropped and numeric components last, a leading ["grad"] as a [.grad] suffix, and
    [n<id>] when no identifier component remains). Computed from the label, id, and namespace alone,
    so unlike {!debug_name} it never changes once a renderer mints a code name (gh-ocannl-1606,
    gh-ocannl-1686). *)

val pp_label_name_of : ?namespace:string -> id:int -> Stdlib.Format.formatter -> Label.t -> unit
(** Like {!pp_label_name}, from the node's parts before the node is constructed (used for shape
    diagnostics in [Tensor.op]). *)

val debug_name : t -> Debug_name.t
(** [debug_name tn] is a display name, not an identity. Before the emitter has minted an identifier
    for [tn] it spells the same name as {!pp_label_name} (gh-ocannl-1686). Once it has
    ({!Ident_minter.finish}[ ~register:true]) it is that code name, and the name can change over the
    process: a node whose label another node of the same routine also carries is minted as
    [n<id>_<label>], and that form sticks. Dumps and printers do not register code names
    (gh-ocannl-2854), so only emitted routines update it (gh-ocannl-1552). *)

val debug_memory_mode : (memory_mode * provenance) option -> string

val most_local_materialized_mode : t -> memory_mode
(** The mode [Never_virtual] resolves to when defaulted: [Local] if the node fits the stack
    threshold, [On_device] otherwise. *)

val is_slice : t -> bool
(** Whether [tn] is an [\@|] sub-tensor slice (see {!field-slice_of}) -- set eagerly at
    construction, independent of alias eligibility. *)

val slice_of : t -> (t * Indexing.static_symbol) option
val kind : t -> kind

val declared_mode : t -> (memory_mode * provenance) option
(** The default mode and provenance derived from the current {!val-kind}, independent of any
    compile. *)

val promote_to_parameter : t -> unit
(** For [Tensor.param] on an open initializer. Raises [Invalid_argument] for a fixed kind. *)

val seal_kind : t -> unit
(** Called by the frontend at successful shape closure. *)

val known_constant : t -> bool

val known_host_constant : t -> bool
(** True for immutable host data, persistent ndarray literals and a declaration still
    [Effectively_constant]. Only the last applies to [number] and [bits]. *)

val is_zero_valid : t -> bool
val known_non_virtual : t -> bool
val known_virtual : t -> bool
val mode_is_unspecified : t -> bool
val update_prec : ?only_if:(Ops.prec -> bool) -> t -> Ops.prec -> unit
val update_infer_prec : ?only_if:(Ops.prec -> bool) -> t -> Ops.prec Utils.Lazy.t -> unit
val follow_prec : ?only_if:(Ops.prec -> bool) -> t -> Ops.prec Utils.Lazy.t -> unit
val follow_prec_if_free : t -> Ops.prec Utils.Lazy.t -> unit
val bottom_up_prec : t -> Ops.prec
val stated_prec : t -> Ops.prec option
val get_specified_prec : t -> Ops.prec option

(** {2 Checkpoint snapshots of open nodes (gh-ocannl-903)}

    A rewind restores the precision links, kind (including promotion by [Tensor.param]), bounds and
    code name of each open node. The lazies are not snapshotted: [dims] and [padding] are forced
    only through shape inference's committed-state reads, which a rewind's validity check watches,
    and [storage_prec] is the precision cell's, whose settling {!open_snapshot_settled} reports. *)

type open_snapshot

val snapshot_open : t -> open_snapshot
val open_snapshot_node : open_snapshot -> t

val open_snapshot_settled : open_snapshot -> bool
(** Whether the node's precision began settling after the snapshot: the rewind cannot reset it. *)

val restore_open : open_snapshot -> unit
(** Raises [Invalid_argument] if the node is fixed. A snapshot cannot undo shape closure. *)

val open_snapshot_differences : open_snapshot -> string list
(** The fields of the node that differ from the snapshot (physically), by name: a diagnostic. *)

(** {2 Value-bounds lifecycle (see {!bounds_state})} *)

val propose_bounds : what:string -> t -> Interval.t -> unit
(** Joins [iv] into the node's candidate bounds. Post-settlement, instead validates that [iv] fits
    the settled interval and raises {!Utils.User_error} otherwise -- a wider write after a reader
    already folded a guard against the bounds would leave compiled code unsound. [what] names the
    proposing write for the error message. *)

val pin_bounds_top : what:string -> t -> unit
(** Pins the candidate to [Interval.top]: Phase B v1 execution anchoring for compiled device writes.
    Post-settlement (of non-top bounds) this raises like any non-fitting proposal. *)

val bounds_candidate : t -> Interval.t option
(** The current candidate (or settled) bounds, if any proposal was made. Readers should intersect
    with the precision's machine range themselves. *)

val settle_bounds : t -> unit
(** Marks the candidate as consumed by a guard fold. Idempotent; raises if nothing was ever proposed
    (folds must only consume existing candidates). *)

val propose_bounds_from_host : t -> Ndarray.t -> unit
(** Scans a host buffer about to initialize [tn]'s device data and proposes the observed bounds
    (pre-settlement) or validates them (post-settlement). Call on every host-write path
    ([Context.from_host]-mediated writes and link-time [Host_inits] uploads). No-op for float and
    opaque precisions, and when the candidate is already pinned to [top]. *)

include Comparator.S with type t := t

val equal : t -> t -> bool
val hash : t -> int
val hash_fold_t : Ppx_hash_lib.Std.Hash.state -> t -> Ppx_hash_lib.Std.Hash.state

module Weak_table : Stdlib.Ephemeron.S with type key = t
(** A table whose entries go with their key node (gh-ocannl-1859): what a pass records about a node
    lasts exactly as long as the node, however long the session, so nothing has to clear it and code
    holding the node keeps the record. The value may refer to the key: that keeps neither alive. Its
    [length] counts entries the GC has not swept out yet, so {!live_entries} is what a census reads.
*)

val live_entries : 'a Weak_table.t -> int

val memo_bucket : 'a Weak_table.t -> t -> create:(unit -> 'a) -> 'a
(** The per-[tn] bucket of a table of memos, made with [create] on first use: a memo keyed by what
    it was minted for, so that the entry goes with that node. *)

type t_set = (t, comparator_witness) Set.t [@@deriving sexp_of]

(** Normalized per-node request map enforcing idempotency, order-independent
    [Footprint]-over-[Inline] resolution on simultaneous soft preferences, and {!Utils.User_error}
    on [Materialize] + [Require_virtual]. *)
module Request_map : sig
  type node
  type t [@@deriving sexp_of]

  val empty : t
  val is_empty : t -> bool
  val equal : t -> t -> bool
  val find : t -> node -> node_requests option
  val add : t -> node -> request -> t
  val of_list : (node * request) list -> t
  val merge : t -> t -> t
  val to_list : t -> (node * request) list
  val filter : t -> f:(node -> request -> bool) -> t
  val nodes : t -> t_set
  val fold : t -> init:'acc -> f:(key:node -> data:node_requests -> 'acc -> 'acc) -> 'acc
end
with type node := t

val normalize_seed_proposals :
  (t * seed_proposal * provenance) list -> (t * seed_proposal * provenance) list
(** One entry per node, in node order, combined by {!merge_seed_proposals}. The provenance is that
    of the last entry asking for the seed kept. *)

(** {2 Per-context placement resolution}

    {!declared_mode} comes from the node kind. Requests and decisions are recorded here, per
    compilation lineage. A persistent {!Placements.open_} rides [Low_level.optimize_ctx]: a pass
    takes it and returns the updated one, so sibling compiles from the same context are hermetic (a
    candidate compile cannot poison another's placement resolution), while child contexts inherit
    the lineage's decisions ({!Placements.commit}).

    Lookups fall back to the node kind when the lineage has not yet decided. *)
module Placements : sig
  (** {3 Two-phase persistent placements (docs/design/gh-ocannl-1000.md §2.1)}

      {!sealed} holds the immutable decisions a lineage's compiled routines depend on; {!open_}
      holds a compile's revisable proposals over an inherited {!sealed} lineage, confining
      [Never_virtual] constraints to {!open_}. {!seal} and {!seal_node} share a single internal
      default-policy resolver reading {!declared_mode} and {!is_observed_open}. *)

  type node
  type sealed [@@deriving sexp_of]
  type open_ [@@deriving sexp_of]

  type refusal =
    | Already_sealed of {
        node : node;
        inherited : decision;
        inherited_by : provenance;
        proposed : [ `Decision of decision | `Never_virtual ];
        proposed_by : provenance;
      }
    | Incompatible_constraint of {
        node : node;
        prior : [ `Never_virtual | `Current_virtual | `Fixed_intent of decision ];
        prior_by : provenance;
        proposed : [ `Decision of decision | `Never_virtual ];
        proposed_by : provenance;
      }
    | Observable_cannot_be_local of { node : node; proposed_by : provenance }
  [@@deriving sexp_of]

  val empty_sealed : sealed

  val start : sealed -> open_
  (** The placement the lineage's next compile starts from: every decision inherited, hence final,
      the constraints {!seal} left undecided still open, and any undecided soft preferences
      preserved. *)

  val start_with : sealed -> ?requests:(node * request) list -> unit -> (open_, refusal) Result.t
  (** {!start} followed by {!apply_requests}. *)

  val apply_requests : open_ -> ?requests:(node * request) list -> unit -> (open_, refusal) Result.t
  (** Applies per-compile requests onto an open placement, normalizing requests through
      {!Request_map} (idempotent duplicates; order-independent [Footprint]-over-[Inline] on
      simultaneous soft preferences; {!Utils.User_error} on [Materialize] with [Require_virtual] on
      one node). Incompatible inherited decisions, or [Materialize] or [Observe] on a node proposed
      [Local], return [Error refusal]. *)

  module For_internal : sig
    val apply_seed_proposals :
      open_ -> (node * seed_proposal * provenance) list -> (open_, refusal) Result.t
    (** Internal to [Assignments.resolve_comp]: applies the test-only scratch seed proposals,
        normalized by {!normalize_seed_proposals}, once per open placement. Raises
        [Invalid_argument] when [seed_proposals] is non-empty and the open placement already carries
        seed proposals. *)
  end

  val admit_computation :
    open_ ->
    requests:(node * request) list ->
    seed_proposals:(node * seed_proposal * provenance) list ->
    resolve_slices:(open_ -> open_) ->
    open_
  (** The admission of one computation: its requests, its seed proposals, its slice views by
      [resolve_slices], then the storage requests on slices, redirected to the nodes that back them.
      Raises [Utils.User_error] on a refusal. *)

  val set_soft_preference : open_ -> node -> soft_preference -> open_
  (** Records an exclusive [Inline]/[Footprint] preference on an open placement (used by sequential
      lineage adapters [Context.decide_inline]/[Context.decide_footprint], where a later explicit
      decision replaces an earlier one). *)

  val empty : open_
  (** [start empty_sealed]: a root lineage, with nothing decided. *)

  val peek : open_ -> node -> decision option
  (** Concrete decision already present in {!open_} (inherited or proposed). Returns [None] for
      unresolved [Never_virtual] constraints and undecided nodes; never defaults and never reads
      {!declared_mode}. *)

  val propose : open_ -> node -> decision -> provenance -> (open_, refusal) Result.t
  (** Proposes a concrete placement for [node] in the current compile. Idempotent on an equal
      inherited or current decision; refuses incompatible inherited decisions ({!Already_sealed}),
      [Local] on an observable node ({!Observable_cannot_be_local}), refusal constraints
      ([Never_virtual -> Virtual], even after intermediate non-virtual revisions), and incompatible
      fixed intents ({!Incompatible_constraint}); revises compatible current concrete proposals
      (including [Local -> On_device]). Never mutates its argument. *)

  val propose_never_virtual : open_ -> node -> provenance -> (open_, refusal) Result.t
  (** Records a non-virtual constraint inside {!open_}. Idempotent on non-virtual inherited
      decisions and preserves any existing non-virtual concrete proposal while recording the
      constraint so later revisions cannot revert to [Virtual]; refuses inherited [Virtual]
      ({!Already_sealed}) and current [Virtual] or fixed [Virtual] intent
      ({!Incompatible_constraint}). *)

  val seal : open_ -> nodes:t_set -> writers:t_set -> provenance:provenance -> sealed
  (** Pure total resolution of {!open_} into {!sealed}, preserving every inherited decision
      (including nodes outside [nodes]) and resolving every proposal in {!open_} and every node in
      [nodes] through the single internal default policy using [provenance] as the defaulting
      refinement tag. A node placed by its declaration alone gets a decision like any other.

      [writers] is the set of nodes written by this compile: an [Observe] request in {!open_} is
      published into {!sealed}'s explicit observation set only for nodes in [writers], so a
      read-only or empty compile cannot retroactively authorize an unobserved computed node.

      A [Never_virtual] constraint on a node outside [nodes] with no concrete placement is not
      resolved: {!decided} answers [None] for it, and {!start} reinstates the constraint. Compiling
      one routine must not fix the storage of a node it does not hold.

      The default policy:
      - An observable node never defaults to [Local]: [Local] is the unobservable class, and unlike
        [Virtual] it cannot be served by recomputation (docs/design/context-scoped-memory-modes.md).
      - An observable node still undecided materializes: a node that stayed undecided through
        optimization has no tracked computation (the virtualizer commits every stored candidate at
        cleanup), so there would be nothing to recompute a [Virtual] one from. Any other undecided
        node is [Virtual].
      - [Effectively_constant] folds to [Virtual], observable or not: observation of constants is
        served by their registered host-init data. *)

  val seal_node : open_ -> node -> decision
  (** Single-node projection of {!seal} through the same internal resolver. *)

  val decided : sealed -> node -> (decision * provenance) option

  val decided_exn : sealed -> node -> decision
  (** Raises [Invalid_argument] naming the node when [node] has no entry in {!sealed}. *)

  val is_observed : sealed -> node -> bool
  (** Whether [node] has a producing-compile [Observe] grant in {!sealed}. *)

  val is_observed_lineage : open_ -> node -> bool
  (** Whether [node] is explicitly observed in {!open_}'s inherited sealed lineage. *)

  val is_observed_open : open_ -> node -> bool
  (** Whether [node] is explicitly observed in {!open_}'s inherited lineage or current requests. *)

  val is_inline_preferred : open_ -> node -> bool
  val is_footprint_preferred : open_ -> node -> bool
  val is_require_virtual : open_ -> node -> bool
  val is_materialize_requested : open_ -> node -> bool
  val is_observed_requested : open_ -> node -> bool
  val seed_proposal_of : open_ -> node -> (seed_proposal * provenance) option
  val seed_proposals : open_ -> (node * (seed_proposal * provenance)) list
  val request_map : open_ -> Request_map.t

  val propose_alias :
    open_ ->
    node ->
    parent:node ->
    batch_idx:Indexing.static_symbol ->
    provenance:provenance ->
    (open_, refusal) Result.t
  (** Secure device storage for the parent and redirect the view atomically. Repeating the proposal
      is harmless. A conflicting parent or batch index raises [Invalid_argument]. *)

  val alias_of_open : open_ -> node -> (node * Indexing.static_symbol) option
  val alias_of : sealed -> node -> (node * Indexing.static_symbol) option

  val is_alias_parent : open_ -> node -> bool
  (** Whether a slice requires this node's definition and device storage. *)

  val in_context : sealed -> node -> bool
  (** Whether the node owns a buffer in the context: it is decided [On_device] and is not a slice
      alias, whose bytes are its parent's whatever its own placement. Raises like {!decided_exn}. *)

  (** {3 Reading and updating an open placement} *)

  val get : open_ -> node -> (memory_mode * provenance) option
  (** The effective placement state: the lineage's decision or this compile's own entry if any,
      otherwise the tnode's declared intent. *)

  val debug : open_ -> node -> string

  val nodes : open_ -> t_set
  (** The nodes this value holds an entry for (inherited, proposed, or constrained), leaving out
      those that only declare an intent. *)

  val equal : open_ -> open_ -> bool
  (** The same entries with the same provenances. *)

  val update : open_ -> node -> memory_mode -> provenance -> open_
  (** Applies a strict lattice transition to {!get}, so a concrete placement is never revised.
      {!propose} reports what this raises, and does revise ([Local -> On_device]). A [Never_virtual]
      entry stays a constraint on {!propose} after a concrete placement. Raises [Invalid_argument]
      where the state would become [Effectively_constant], which is declared intent only. *)

  val commit : open_ -> open_
  (** Makes every concrete proposal an inherited decision, final for whatever compiles next in the
      lineage. A [Never_virtual] entry with no concrete placement stays open. Called by the
      [decide_*] functions of [Context]; linking a compiled routine gives the lineage {!start} of
      the routine's {!sealed} placement instead. *)

  val withdraw : open_ -> node -> open_
  (** For pricing: the world in which this compile had not decided [node] yet. Drops its proposal
      and its [Never_virtual] entry, never an inherited decision or a declared intent. The result
      and everything derived from it is hypothetical: {!commit} and {!seal} refuse it with
      [Invalid_argument], so it cannot reach a compiled routine. *)

  val known_not_materialized : open_ -> node -> bool
  val known_constant : open_ -> node -> bool
  val known_non_virtual : open_ -> node -> bool
  val known_virtual : open_ -> node -> bool
  val mode_is_unspecified : open_ -> node -> bool
end
with type node := t

val dims_to_string : ?with_axis_numbers:bool -> t -> string

(** Code-name minter behind [Assignments.get_ident_within_code] and
    [Low_level.get_ident_within_code] (gh-ocannl-2846). This module and
    [Low_level.get_ident_within_code] form the codegen renderer boundary: callers visit every node
    mentioned by a routine so collisions, reserved names, and (when [reserve_id_namespace = true])
    id-shaped labels and [_grad] clashes are detected before minting per-node C-family identifiers.
*)
module Ident_minter : sig
  type node
  type t

  val create :
    ?blacklist:string list ->
    ?reserved_prefixes:string list ->
    ?reserved:(string -> bool) ->
    ?reserve_id_namespace:bool ->
    [ `Heuristic_ocannl of [ `Dot_grad | `Under_grad ] | `Name_and_label | `Name_only ] ->
    t

  val visit : t -> node -> unit

  val finish : ?register:bool -> t -> node -> string
  (** Finalizes collision tables and returns the per-node identifier minting function. When
      [register = true] (default [false]), each call records the minted identifier on the node's
      {!field-code_name} under the monotonic update rule. *)
end
with type node := t

val default_ident_style : string
(** The default of [ll_ident_style] and [cd_ident_style], the keys {!get_style} reads. *)

val get_style :
  ?arg_name:string ->
  ?no_dots:bool ->
  unit ->
  [ `Heuristic_ocannl of [ `Dot_grad | `Under_grad ] | `Name_and_label | `Name_only ]

val header : t -> string

val clear_registry : unit -> unit
(** Empties the weak registry the creators enter every node in, which {!find} and {!find_namespaced}
    look up: part of the frontend's session reset. *)

(** The creators: every value that creates a node is in this module.

    Each one mints a fresh [uid] and enters the node in the weak registry. The module carries the
    [frontend_unrecorded] alert, so a creator added here carries it too. The frontend library
    [ocannl_tensor] (the only library under [tensor/] that links this one) compiles the alert as an
    error, and every other library silences it (the root [dune]'s [env]; a library outside this
    repository silences it the same way). A node the frontend creates belongs to the open inference
    work, which a rewind discards, and [Tensor]'s recording constructor, the one site of that
    library that waives the alert, enters it there. A node a compiler pass, a persistence load or a
    test creates is no open work and stays valid across a rewind.

    Only the recording constructor passes [~frontend:true] to allow parameter promotion until shape
    closure. Raw nodes default to [Computed] and data-backed creators to mutable host data.
    [~zero_valid:true] declares allocation-time zero a valid initial value. *)
module Create : sig
  val node :
    ?frontend:bool ->
    ?kind:kind ->
    ?zero_valid:bool ->
    ?slice_of:t * Indexing.static_symbol ->
    ?namespace:string ->
    ?stated:Ops.prec option Utils.Lazy.t ->
    delayed_prec ->
    id:int ->
    label:Label.t ->
    unpadded_dims:int array Utils.Lazy.t ->
    padding:(Ops.axis_padding array * float) option Utils.Lazy.t ->
    unit ->
    t

  val from_padded :
    ?frontend:bool ->
    ?mutable_:bool ->
    ?zero_valid:bool ->
    ?namespace:string ->
    id:int ->
    label:Label.t ->
    ndarray:Ndarray.t ->
    padding:(Ops.axis_padding array * float) option ->
    unit ->
    t * Ndarray.t Utils.Lazy.t

  val with_reshape :
    ?frontend:bool ->
    ?mutable_:bool ->
    ?zero_valid:bool ->
    id:int ->
    label:Label.t ->
    base_ndarray:Ndarray.t ->
    unpadded_dims:int array Utils.Lazy.t ->
    padding:(Ops.axis_padding array * float) option Utils.Lazy.t ->
    from_padded:bool ->
    unit ->
    t * Ndarray.t Utils.Lazy.t
end
[@@alert
  frontend_unrecorded
    "OCANNL's frontend (tensor/) creates nodes only through Tensor's recording constructor, so \
     that a rewind discards them; any other caller may silence this alert with -alert \
     -frontend_unrecorded"]

val validate_padded_numel_contract : id:int -> label:Label.t -> Indexing.Dims.t -> unit
(** Refuses with {!Utils.User_error} the padded dimensions that no node can have under the current
    [large_models] setting. The creators check it themselves; a caller creating several nodes can
    check them all before the first is registered. *)

val find_namespaced : namespace:string -> id:int -> t option
val find : id:int -> t option

(** {2 Accessors}

    Host-side value access ([get_value], [set_value], [get_values], [set_values], [points_1d],
    [points_2d]) now lives in [Context]: it requires an explicit context and performs an on-demand
    device-to-host transfer. There is no host copy stored on the tensor node. *)

val register_before_accessibility_snapshot : (unit -> unit) -> unit
(** Registers a cleanup callback to run ahead of {!print_accessible_headers} (gh-560). Caches above
    this module in the dependency order register themselves here so nodes retained only by a
    compiler cache do not report as user-accessible. *)

val print_accessible_headers : ?pred:(t -> bool) -> unit -> unit
