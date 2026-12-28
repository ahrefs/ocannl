(** Placement decisions, access coverage and layout order. *)

open Base
open Ll_ir
open Ll_routine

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

val first_access_positions : t -> (Tnode.t, int) Base.Hashtbl.t
(** gh-ocannl-1777: each node's first buffer access in the code, in [iter_buffer_accesses]' walk
    order (a statement's write before its reads), numbered from 0 -- a key the program fixes, where
    a node's uid is fixed by when it was built. Blind to [Staged_compilation] callbacks. *)

val layout_order : _ optimized_over -> Tnode.t -> Tnode.t -> int
(** gh-ocannl-2051: the order the memory layout planners receive a routine's nodes in
    ([Backends.partition_layout_groups]): by {!first_access_positions} over the routine's raw code
    {!Ll_routine.routine_over.source}, which every schedule-transform copy inherits unchanged -- so
    the footprint scorer (over the whole routine and its segments' stores) and the allocator (over
    one segment, or the whole routine with the segments' stores folded back, minus what a context
    holds) derive one order, and the same program built with its nodes created in another order lays
    out the same. Nodes the raw code never touches -- the schedule's own minted nodes (a hoisted
    packed-constant tile), entries reached only inside a [Staged_compilation] -- come after, in uid
    order: the compile mints the former in its own walk; nothing in the program orders the latter.
    Partially apply it once per sort: the positions are computed at the first argument. *)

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
    every read of a node in [accesses] (typically {!Ll_queries.affine_accesses}) is covered by prior
    writes ([`Covered]), covered only thanks to the read-modify-write exemption — a read at its
    enclosing statement's own write position ([`Covered_rmw_exempt]) — or not covered ([`Unknown],
    with a witness). [~guards_dominate:true] lets a guarded write cover a read only where every [If]
    guard enclosing the write also encloses the read (default [false]: any write may). Exposed so
    hand-built IR tests can assert the verdict itself where the pipeline's later passes would mask a
    wrong one (gh-ocannl-1244). *)

module For_low_level : sig
  type footprint_eligibility =
    | Footprint_cells of { cells : int; per_cell : int; readers : Set.M(Tnode).t }
        (** [cells]: the scratch cells over the read sites — the instantiations the prologues
            perform, what the policy weighs against the node's element count; [per_cell]: those
            instantiations per distinct read cell, the sum over the sites of their read map's fiber
            cardinality (1 for an injective site) — the same per-cell basis the inlined reading's
            multiplicity is on, so the two readings price alike; [readers]: the nodes the readers'
            statements write — what a template must not read, for a form whose prologue runs ahead
            of the reader rather than at the producer. *)
    | Not_footprintable of string

  val pin_device_written_bounds : t -> unit

  val read_multiplicity_query :
    Indexing.static_symbol list -> Tnode.t Affine.access list -> Tnode.t -> int option

  val drop_dead_loop_accesses : Tnode.t Affine.access list -> Tnode.t Affine.access list

  val drop_dead_loop_effects :
    Tnode.t Affine.statement_effect list -> Tnode.t Affine.statement_effect list

  val footprint_eligibility_query :
    Indexing.static_symbol list ->
    Tnode.t Affine.access list ->
    Tnode.t Affine.statement_effect list ->
    Tnode.t ->
    footprint_eligibility

  val compare_program_order : (Tnode.t, int) Hashtbl.t -> Tnode.t -> Tnode.t -> int
  val pricing_symbol : unit -> Indexing.symbol
  val pricing_scope : Tnode.t -> scope_id

  val affine_replay_cap_query :
    static_indices:Indexing.static_symbol list ->
    live_accesses:Tnode.t Affine.access list Utils.Lazy.t ->
    Tnode.t Affine.access list ->
    cap:int ->
    Tnode.t ->
    bool

  val exceeds_visit_cap : ('a -> int option) Utils.Lazy.t -> 'a -> bool
  val visit_cap_open : optimize_ctx -> traced_array -> bool

  val decide_placements :
    blends_value_selects:bool ->
    optimize_ctx ->
    traced_store ->
    reads_covered:
      (Tnode.t -> [< `Covered | `Covered_rmw_exempt of 'a | `Unknown of 'b ]) Utils.Lazy.t ->
    read_multiplicity:(Tnode.t -> int option) Utils.Lazy.t ->
    affine_replay_cap:(cap:int -> Tnode.t -> bool) Utils.Lazy.t ->
    footprint:(Tnode.t -> footprint_eligibility) Utils.Lazy.t ->
    footprint_scoped:(Tnode.t, Tnode.provenance option) Hashtbl.t ->
    tentative_constexpr:Tnode.t Hash_set.t ->
    live_local:(Tnode.t -> [ `Covered | `Uncovered | `Unread ]) ->
    program_position:(Tnode.t, int) Hashtbl.t Utils.Lazy.t ->
    traced_store * optimize_ctx
end
