(** Which loops of a routine may run in parallel: a judgement over lowered code that names no
    schedule transform, consulted by the default annotators, fission and the legality oracle of
    {!Schedule}. The race-freedom argument heads the implementation. *)

open Base

exception Bail
(** The analysis declines: the code is not provably parallelizable. *)

val accesses_by_node : 'a list -> node:('a -> Tnode.t) -> 'a list list
(** The accesses grouped by node, the groups in the order of their first access and each group in
    reverse. *)

(** {1 One nest} *)

type access
(** A read or write of a tensor node's cells, as {!scan_accesses} collects it. *)

val scan_accesses :
  Tnode.Placements.open_ ->
  local_syms:(int, Indexing.symbol list) Hashtbl.t ->
  Low_level.t ->
  access list
(** The tensor-node accesses of a statement. Raises {!Bail} on opaque or clearly unschedulable
    constructs. [local_syms] is the whole kernel's {!Low_level.scope_value_syms}. *)

type nest_info = {
  n_loops : Low_level.t;  (** The nest statement itself ([For_loop] possibly under [If]). *)
  n_accesses : access list;
}

val is_nest : Low_level.t -> bool
(** A [For_loop], possibly under [If]s. *)

val split_nests : Tnode.Placements.open_ -> Low_level.t -> nest_info list * access list
(** The kernel's top-level loop nests, and the accesses of its other top-level statements. Raises
    {!Bail} as {!scan_accesses} does. *)

val path_loops : ?lanes:bool -> ?preamble_reductions:bool -> Low_level.t -> Low_level.t list
(** The single-child chain of [For_loop]s from the top of a nest, outermost first. [~lanes:true]
    also descends past a loop-free scalar preamble ahead of exactly one loop, and
    [~preamble_reductions:true] admits preamble reductions into that preamble: serial loops that
    only accumulate into the fused attention backward's scope local (gh-ocannl-1124). *)

val lane_preamble_reductions : lane:Indexing.symbol -> Low_level.t -> (Indexing.symbol * int) list
(** The symbols and extents of the preamble reductions ({!path_loops}) directly ahead of the loop
    [lane] on the nest's lane path, in program order. *)

type chain_loop = { cl_index : Indexing.symbol; cl_extent : int; cl_stmt : Low_level.t }
(** A loop of a nest's parallel chain ({!nest_chain}): its symbol and extent, and the [For_loop]
    statement itself, which the CPU preset's work gate reads. *)

val chain_loops : chain_loop list -> (Indexing.symbol * int) list

val nest_chain :
  plc:Tnode.Placements.open_ ->
  lanes:bool ->
  preamble_reductions:bool ->
  shared_locals:bool ->
  select_chain:(chain_loop list -> chain_loop list) ->
  max_chain:int ->
  nest_info ->
  chain_loop list * bool
(** One nest's candidate chain before any cross-nest alignment, outermost first, and whether the
    nest writes a materialized node. [shared_locals] also lets a nest writing only scratch have a
    chain (the CPU reading, gh-ocannl-1343). *)

val nest_hazards : plc:Tnode.Placements.open_ -> nest_info -> Indexing.symbol list -> unit
(** Raises {!Bail} unless the nest's concurrent iterations over the symbols are provably free of
    conflicts on every written node. *)

(** {1 A whole kernel} *)

val analyze_parallel_chains :
  ?max_chain:int ->
  ?select_chain:(chain_loop list -> chain_loop list) ->
  ?lanes:bool ->
  ?preamble_reductions:bool ->
  Low_level.optimized ->
  chain_loop list list
(** Per top-level nest, in program order, its chain validated by {!nest_hazards} and trimmed to the
    prefix that aligns across nests linked by a dependency. Raises {!Bail} when any check fails. *)

val crosscheck_scratch_containment : Low_level.optimized -> chain_loop list list -> unit
(** Under [legality_crosscheck], recomputes the per-thread scratch rule of accepted chains as affine
    containment queries and raises on a divergence; otherwise does nothing. The code must be a whole
    kernel, unless under {!probing}. *)

val probing : (unit -> 'a) -> 'a
(** [probing f] runs [f], in which annotators are asked about a FRAGMENT of a kernel whose schedule
    is thrown away: how schedule-aware fission measures the mapping a merge would give. The
    fragment's scratch may be initialized by a statement outside it, so
    {!crosscheck_scratch_containment} does nothing within (gh-ocannl-3166). Never wrap an annotation
    that ships. *)

val max_parallel_size : chain_loop list list -> int
(** The iterations of the largest chain, [Int.max_value] when not representable. *)

val chain_size : chain_loop list -> int option
(** Parallel iterations a chain covers; [None] when the product is not representable. *)

val aligned_chains :
  ?max_chain:int ->
  ?expanded_zeros:Tnode.t list ->
  Low_level.optimized ->
  (Low_level.t * (Indexing.symbol * int) list) list option
(** The cross-nest analysis behind {!Schedule.default_gpu} (the CPU preset proves nests separately),
    as data: per top-level loop nest (paired with the nest statement itself), the outermost loops
    that may carry hardware geometry — already trimmed to the common aligned prefix each dependency
    component admits, so chain position [k] of two linked nests denotes the same hardware thread
    coordinate and the two extents at position [k] are equal. [None] when the analysis bails, i.e.
    when the kernel is not safely parallelizable at all.

    [max_chain] caps each nest's chain length; the default 2 mirrors the presets' one-Grid +
    one-Workgroup shape. A caller supplying its own geometry per chain position passes the arity it
    needs — a batched matmul site's chain is its batch loops plus row plus column, and capping at 2
    made every rank-3+ site's companion coverage decline (gh-ocannl-569). The alignment rule itself
    is arity-independent.

    The presets consume this to emit their own Grid/Workgroup-per-nest geometry. A sketch pipeline
    (autotune) consumes it to cover the nests it does {e not} build — a tensorized accumulation nest
    binds two [Grid] slots and a [Workgroup] lane, geometry no preset emits, and its companion nests
    must be annotated with the matching slot structure or [Low_level.validate_parallel] rejects
    their writes (gh-ocannl-521). Callers supplying their own geometry must keep the positional
    pairing: the alignment argument is exactly that thread [(c0, c1, ...)] covers the same index
    slice in every linked nest.

    [expanded_zeros] names nodes whose whole-node [Zero_out] the caller's schedule will turn into a
    per-element nest ({!Schedule.Expand_zero}) carrying the caller's geometry. Materialized
    [Zero_out] statements for those nodes are skipped for the query instead of bailing it as a bare
    materialized write — the write they stand for is not bare by the time the code is validated.
    Non-materialized [Zero_out] statements are kept in place so per-thread scratch retains its
    initializing write (gh-ocannl-2917). *)
