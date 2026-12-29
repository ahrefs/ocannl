(** {1 A collection of the execution backends} *)

open Base
module Schedulers = Schedulers

module Cc_backend = Cc_backend
(** The cc backend's own module, for a client that must build with its toolchain: the library's
    interface module is this one. *)

val host_capabilities : unit -> (string * string) list
(** What this host offers the backends, as their own probes found it, without opening any device
    (gh-ocannl-1038): {!Cc_backend.host_capabilities}, then those of each GPU backend whose library
    is linked. [Context.host_capabilities] documents the entries. *)

val plan_pool_segments :
  cap:int ->
  what:string ->
  debug_name:(int -> string) ->
  (int * int) list ->
  (int * int) list * int list
(** gh-ocannl-344 pool-allocator planner. Lays out [(size, alignment)] allocations (in order) into
    pools so no pool's bumped extent exceeds [cap] bytes (the uint32 4 GB per-pool ceiling when
    [large_models = false]). Returns each item's [(segment_index, byte_offset)] and the byte size of
    each segment. Uses checked arithmetic for alignment and offset sums so an aligned bump that
    would overflow [int] starts a new segment instead of wrapping. Raises {!Utils.User_error}
    (naming [what] and [debug_name i]) when a single item is negative or exceeds [cap]. Exposed for
    unit testing the segmenting/cap behavior with synthetic sizes. *)

val plan_delta_bytes : working:int list -> shared:int list -> rooted:int list -> int * int
(** Working and new constant bytes from the planned pool sizes. The link floor comparison and the
    link summary both require exact totals and raise [Utils.User_error] on overflow. Exposed for
    testing segmented layouts without allocating the pools. *)

val plan_arena_offsets :
  cap:int -> (int * int * string * (int * int) option) list -> (int list * int) option
(** gh-ocannl-489 liveness-aware pool layout: lays out
    [(size, alignment, precision_class, live_span)] allocations into ONE pool where two allocations
    may overlap iff both carry a live span, the spans are disjoint (closed intervals) and the
    precision classes are equal. A [None] span means always-live (conflicts with everything). Greedy
    by decreasing size, deterministic. Returns per-item byte offsets (in input order) and the pool's
    total size, or [None] when any item is negative or the layout exceeds [cap] or overflows [int]
    (callers fall back to {!plan_pool_segments}). Exposed for unit testing the coloring with
    synthetic sizes. *)

val plan_upload :
  cap:int ->
  ctx_buffers:Ir.Backend_intf.ctx_buffers ->
  Ir.Backend_intf.upload_arena list ->
  int * int ->
  [ `Extend of Ir.Backend_intf.upload_arena * int * int | `Allocate of int ]
(** First fit for an upload [(size, alignment)], returning the arena, offset and new bump, or the
    capacity to allocate. Growth is capped even when the held capacities overflow. *)

val plan_floor_bytes :
  dedicated:Ir.Tnode.t list ->
  eligible:Ir.Tnode.t list ->
  cliques:Ir.Tnode.t list list ->
  kept:Ir.Tnode.t list ->
  int * int * int
(** Working, constant and overlapping bytes of the missing nodes in a link floor. Raises
    {!Utils.User_error} on byte-count overflow. Like {!plan_upload}, exposed for testing synthetic
    layouts without allocating the pools. *)

val score_footprint :
  facts:Ir.Backend_intf.backend_facts ->
  limits:Ir.Backend_intf.hardware_limits ->
  static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  Ir.Low_level.footprint
(** gh-ocannl-498: score the peak footprint of a lowered routine under its own placements, with the
    same machinery the allocator uses — the default schedule and fission, the gh-ocannl-489 live
    spans, and {!plan_arena_offsets} over the working group. This is the cost side
    {!Ir.Low_level.routine_over.flip_candidates} does not carry: the recompute-cost bound says what
    inlining a node costs, this says what it saves. Meaningful only with config [buffer_aliasing]
    on; without it every node is always-live and the score degenerates to bump packing.

    Scored over the routine's whole in-context node set rather than a context's allocation delta, so
    the number depends only on the code and the placements — the precondition for a deterministic
    selector ([Memory_budget.fit]). It is therefore a {e model} of the peak, not a prediction of
    {!Context.get_used_memory}: the real allocator skips nodes a prior context already holds, and
    the driver page-rounds pool bases. Enumeration is in program order
    ({!Ir.Low_level.layout_order}, the allocator's order too), so the greedy coloring and the bump
    padding are reproducible across processes and across builds that create the same program's nodes
    in another order (gh-ocannl-2051). *)

exception Prior_context_lacks of Ir.Tnode.t
(** Raised by a backend's [link] for a node the code needs from a prior context that the linked
    context does not hold. [Context] is [link]'s one caller and turns it into a {!Utils.User_error}
    naming the node, with what its compilation lineage knows about it (gh-ocannl-1724). *)

val store_after_zero_elision :
  before:Ir.Low_level.t -> after:Ir.Low_level.t -> Ir.Tnode.t_set -> Ir.Tnode.t_set
(** Drop only the kernel parameters whose last buffer access disappeared. Exposed for testing with
    hand-built kernels, including staged code whose accesses are opaque. *)

val with_segments_census : (unit -> 'a) -> 'a * Ir.Low_level.sealed_routine list
(** gh-ocannl-1006: runs [f] and returns, beside its result, the kernel segments the backend compile
    inside it shipped — one element per kernel, in launch order, after zero elision and settlement
    of the transformed or default schedule; [[]] when [f] reached no backend compile. Brackets like
    {!Ir.C_syntax.with_census}: the previous reading is restored on exit, exception or not.
    [Context.compile_outcome] is the one caller, and stores the result on the routine as its
    [segments]. *)

val buffer_aliased : Ir.Backend_intf.ctx_buffers -> Ir.Tnode.t -> bool
(** gh-ocannl-777: whether the node's buffer in these context buffers overlaps another node's — the
    liveness planner aliased it ([buffer_aliasing]), so its values are not preserved past its last
    read within the routine computing it, and a host read or a later routine's read of it is refused
    (the [aliased_read_error] of [to_host] and of linking). [false] for a node with no buffer. *)

(** A device location {!finalize} gave up: a whole pool it freed, or one tenant location trimmed
    from the tail of an upload arena whose pool a sibling still holds -- room a later upload is
    handed at the same location (gh-ocannl-1738). *)
type retired_location = Pool of int | Location of Ir.Backend_intf.buffer_loc

val finalize :
  'dev 'runner 'event.
  ?on_retire:(retired_location -> unit) ->
  ?user_hooks:(unit -> unit) list ref ->
  (module Ir.Backend_intf.Backend
     with type dev = 'dev
      and type event = 'event
      and type runner = 'runner) ->
  ('dev, 'runner, 'event) Ir.Backend_intf.context ->
  unit
(** Frees the pools that are specific to the context -- not contained in the parent context, and not
    per-device constants. Idempotent (guarded by the context's [finalized] flag), and freeing is
    per-[pool_id] rather than per-node: one pool holds several nodes. Upload siblings retain shared
    working pools until their last owner releases them. If cleanup raises after a strict prefix of
    pools, retry skips that prefix and frees only the remainder. [on_retire] is called once for
    every location given up, as it is given up (so a cleanup that raises part way has reported
    exactly what it freed): each freed pool, the root constant pools this release was the last
    binder of, and each trimmed arena tenant. Release hooks (e.g. cached graph-exec teardown) run
    after pool cleanup succeeds, serialized by {!Ir.Backend_intf.release_hooks.hooks_mutex} so
    concurrent releases or upload-fork retries neither drop a failed hook nor return while a hook is
    in flight; only hooks that raise remain queued for subsequent retries. The routine releases a
    link left on this release unit ({!Ir.Backend_intf.context.routine_releases}) join the group's
    queue on its first release that reaches them, so each upload fork drops what it recaptured after
    a sibling's release. A repeated release of a released unit contributes no routine release of its
    own and drains the routine releases a failure of any unit left queued, which may drop a
    surviving fork's captures (the fork rebuilds them on its next run). [user_hooks] is the
    releasing unit's own queue of [Context.add_release_hook] registrations (gh-ocannl-2807): it is
    drained beside the group's queue, and a hook of it that raises goes back to it, not to the
    group's, so no release runs a hook a sibling registered through [Context.add_release_hook].
    Every release, first or repeated, still drains the group's queue whatever it holds: routine
    releases, and hooks pushed there directly with [Ir.Backend_intf.add_release_hook], which stay
    lineage-wide. A repeated release is a no-op once both queues are empty.

    This is NOT optional if the memory matters (gh-ocannl-550, correcting the note that used to
    stand here). A pool's backend buffer is never garbage-collected, because the backend's private
    [(device_id, pool_id) -> base] table is a module-level strong root holding every slab it
    allocated; dropping that entry -- which only this function does -- is what makes the buffer
    collectable at all (and eagerly frees it where the backend has a raw deallocator). Measured: a
    schedule search accumulated one unfreed pool per candidate to 12 GB while the OCaml GC ran
    normally throughout, unloading code modules (which sit behind no such table) as it went.

    {!Context.release} is the front-end entry point; prefer it over calling this directly. *)

val maybe_sink_zeros : Ir.Low_level.optimized -> Ir.Low_level.optimized
(** With [buffer_aliasing], sink whole-node initializations toward their first use
    ({!Ir.Low_level.sink_zero_outs}). Otherwise return the lowering unchanged. [compile_lowered]
    applies this before scheduling or [lowered_transform] on ordinary lowerings. As-written
    lowerings bypass it to preserve the supplied order. *)

val lower_assignments :
  facts:Ir.Backend_intf.backend_facts ->
  limits:Ir.Backend_intf.hardware_limits ->
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  Ir.Low_level.optimize_ctx ->
  ?name:string ->
  'a Ir.Indexing.bindings ->
  Ir.Assignments.t ->
  string * Ir.Low_level.optimized
(** The lowering itself, as {!lower} runs it: optimizes from the given lineage state, which is a
    value, so the compile's decisions reach only the code it returns; derives the routine name,
    wires the debug-file callbacks, and runs [Assignments.lower]. Exposed for analyze-only consumers
    (gh-560: {!Context.decision_surface}) that read the optimized code's decision surface without
    backend codegen. [limits], [facts], and [accum_prec] are required so every backend-aware
    lowering resolves device-dependent rewrites, the inline fan-in guard's charge of a value select
    ([select_blend_policy], gh-ocannl-1775), and narrow-scatter accumulation residency
    (gh-ocannl-2444) from the same facts as compilation. *)

val prior_demand : Ir.Assignments.comp -> Ir.Backend_intf.prior_demand option
(** What a program asks of the context its routine is linked on, read off the program alone: the
    node sets {!Ir.Backend_intf.Backend.compile_lowered} narrows once codegen has settled
    placements. [None] for an empty program, which promises nothing. *)

val lower :
  (module Ir.Backend_intf.Backend) ->
  Ir.Low_level.optimize_ctx ->
  ?name:string ->
  Ir.Indexing.unit_bindings ->
  Ir.Assignments.comp ->
  Ir.Backend_intf.lowering
(** The first compile stage, for a backend used without a {!Context}: {!lower_assignments} from the
    backend's own facts, limits and accumulation precision, timed as lowering cost
    ({!Ir.Compile_cost.time_lower}), together with the program's {!prior_demand} -- what
    {!Ir.Backend_intf.Backend.compile_lowered} takes. [name] names the routine; if omitted, it is
    derived via {!Ir.Assignments.get_name_exn}. *)

val lower_resolved_assignments :
  facts:Ir.Backend_intf.backend_facts ->
  limits:Ir.Backend_intf.hardware_limits ->
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  ?name:string ->
  'a Ir.Indexing.bindings ->
  Ir.Assignments.resolved ->
  string * Ir.Low_level.optimized
(** Like {!lower_assignments} with slices already resolved. Optimization uses the context in
    {!Ir.Assignments.resolved}. *)

val lower_resolved :
  (module Ir.Backend_intf.Backend) ->
  Ir.Assignments.resolved ->
  ?name:string ->
  Ir.Indexing.unit_bindings ->
  Ir.Assignments.comp ->
  Ir.Backend_intf.lowering
(** Lower an admitted program using its resolved optimization context. Supply the same program for
    {!prior_demand}. Direct backend clients can use {!lower} to resolve and lower together. *)

val unchecked_lane_bounds_notice :
  facts:Ir.Backend_intf.backend_facts -> requested:bool -> backend:string -> string option
(** The stderr line a compile on [backend] owes when [debug_check_lane_bounds] is [requested] there
    and its dialect renders no such check ([renders_lane_bounds_check] false: the GPU backends), and
    [None] otherwise (gh-ocannl-1990). The pure half of {!warn_unchecked_lane_bounds}. *)

val warn_unchecked_lane_bounds : facts:Ir.Backend_intf.backend_facts -> backend:string -> unit
(** What every backend's [compile] calls first: prints {!unchecked_lane_bounds_notice}'s line to
    stderr the first time it is owed in the process, and nothing after (gh-ocannl-1990). The key is
    read only where [facts] render no check, and only until the line is printed. Exposed so a test
    can drive the once-only guard with another backend's facts on any box. *)

(** {2 The implemented backends}

    Each backend is instantiated once per process, so its context type is nameable and two
    independently-created contexts on the same backend unify -- the precondition for [Context.copy]
    dispatching to the backend's [device_to_device] via {!wrapped_context}. Instantiation touches no
    driver or hardware: device discovery stays lazy inside the backends (see {!get_backend} for the
    process-cached unset-[backend] availability probe), and on platforms without the corresponding
    library the dune-[select]ed missing stub is what gets instantiated -- harmless at init,
    reporting zero devices on discovery and raising on use. Backend caches consequently persist
    across [Tensor.unsafe_reinitialize]; that is safe because tnode identity ([Tnode.uid]) is never
    reused. *)

module Cc_b : Ir.Backend_intf.Backend
module Multidev_cc_b : Ir.Backend_intf.Backend
module Cuda_b : Ir.Backend_intf.Backend
module Hip_b : Ir.Backend_intf.Backend
module Metal_b : Ir.Backend_intf.Backend

(** The implemented backends. Constructors statically imply the corresponding singleton module ([Cc]
    -> {!Cc_b}, ...). *)
type backend = Cc | Multidev_cc | Cuda | Hip | Metal [@@deriving sexp, equal, enumerate]
(** [enumerate] derives [all_of_backend], every backend OCANNL has, so that a check wanting "the set
    of backends" reads it off the type instead of restating it. The vocabulary of the
    [; ocannl-backend:] dune marker is such a check: [test/operations/marker_backend_vocabulary]
    holds it equal to [List.map all_of_backend ~f:backend_name] plus ["none"], which is what stops
    it agreeing with a list that has stopped being this one (gh-ocannl-689). *)

val accepted_names : (string * backend) list
(** Every name {!get_backend} accepts, lowercase, with the backend it names: the canonical
    {!backend_name}s and the deprecated aliases ["sync_cc"] and ["multicore_cc"]. Parsing the
    [backend] setting is the one place a backend name is tested (gh-ocannl-1723); compiler decisions
    ask {!backend_facts}. *)

val advances_to_next_backend : exn -> bool
(** The selection policy of the unset-[backend] probe, shared by {!get_backend} and {!Context.auto}:
    [true] exactly for failures that mean "this backend is not available on this machine"
    ({!Ir.Backend_intf.Backend_unavailable}). *)

val get_backend : ?backend_name:string -> unit -> backend
(** The backend corresponding to [backend_name] (case-insensitively, through {!accepted_names}), or
    if omitted, selected via the global [backend] setting. Raises [Invalid_argument] on a name it
    does not accept (including an explicit [~backend_name:""]).

    When [backend_name] is omitted and the global [backend] setting is unset or empty, probes
    [Metal], [Cuda], [Hip], [Cc] in order and returns the first available backend — the same policy
    and process-cached answer {!Context.auto} uses. Probing asks each candidate's [num_devices ()]
    without opening a device or creating a context: missing backends return [0] without touching any
    driver; Metal runs device enumeration ([MTLCopyAllDevices], no command queue or shared event);
    CUDA and HIP initialize the driver API and query the device count (no primary context or
    stream); [Cc] always reports [1] device. Only {!Ir.Backend_intf.Backend_unavailable} (including
    a [0]-device count) advances to the next candidate; any other failure (such as a broken driver
    initialization, a device-init timeout, or an interrupt) propagates unchanged and is not cached.
    Once a probe succeeds, its answer is kept for the process so repeated calls to {!get_backend}
    and {!Context.auto} cannot disagree and drivers are probed once. An explicit [backend_name] or a
    non-empty [backend] setting bypasses the probe completely; set [backend=cc] for a deterministic
    CPU run.

    Non-generative: the same backend value (hence the same singleton state) each call. *)

val with_backend_probe : (backend -> unit) -> (unit -> 'a) -> 'a
(** Test seam: runs [f] with the given availability probe in place of the default
    [num_devices]-based probe, starting from an empty probe cache and restoring both the previous
    probe and cached answer on exit (even if [f] raises). A probe returns [()] when a candidate
    backend is available and raises {!Ir.Backend_intf.Backend_unavailable} to advance to the next
    candidate; any other exception propagates and is not cached. Process-wide, like
    {!Utils.with_stated_config}: do not scope competing probes concurrently from several domains. *)

val backend_name : backend -> string
(** Inverse of {!get_backend}'s name parsing. *)

val backend_module : backend -> (module Ir.Backend_intf.Backend)
(** The singleton module as an existentially-packed first-class module, for generic consumers that
    thread a single backend through (the raw-API tests, [Parallel]). Code that must re-correlate two
    contexts later (e.g. [Context.copy]) should use {!wrapped_context} instead: this projection
    erases the type components. *)

val backend_facts : backend -> Ir.Backend_intf.backend_facts
(** The capability facts the backend's module states
    ({!Ir.Backend_intf.Backend_device_common.backend_facts}, gh-ocannl-1723). Static: opens no
    device and touches no driver, and answers for a backend whose library is not installed (its
    placeholder states the same facts). *)

(** {2 Contexts wrapped with their backend}

    A backend context together with which backend it comes from. Two wrapped contexts from the same
    backend have equal type components, which is what lets [Context.copy] fall onto the
    backend-specific [device_to_device]: {!unwrap}, {!pair_contexts}, {!query} and {!with_backend}
    recover those components. *)

type ('dev, 'runner, 'event) backend_module =
  (module Ir.Backend_intf.Backend
     with type dev = 'dev
      and type runner = 'runner
      and type event = 'event)
(** A backend singleton's module at known type components -- the package type the generic
    dispatchers here are written against, and the annotation a [ctx_op]/[ctx_query] closure needs to
    unpack its module argument. *)

type wrapped_context
(** A closed disjunction over the backends' context types, one case per backend, kept abstract:
    {!unwrap} and {!pair_contexts} recover what a value holds. *)

type ('dev, 'runner, 'event) backend_impl = {
  bi_backend : backend;
  bi_module : ('dev, 'runner, 'event) backend_module;
  bi_wrap : ('dev, 'runner, 'event) Ir.Backend_intf.context -> wrapped_context;
}
(** Everything a {!wrapped_context}'s backend statically implies: which backend it is, its singleton
    module at that backend's type components, and the wrapping (to rebuild the wrapper around a
    derived context). One record per backend, so the correspondence between a backend, its singleton
    module and its wrapping is written once rather than once per dispatcher. *)

type packed_impl = Packed_impl : ('dev, 'runner, 'event) backend_impl -> packed_impl

(** A wrapped context with its type components recovered as locally abstract types. *)
type unwrapped =
  | Unwrapped :
      ('dev, 'runner, 'event) backend_impl * ('dev, 'runner, 'event) Ir.Backend_intf.context
      -> unwrapped

(** Two wrapped contexts correlated: [Same_backend] recovers the type equality that lets a
    same-backend transfer dispatch to the backend's [device_to_device], while [Cross_backend] is
    every mismatched pair. *)
type paired =
  | Same_backend :
      ('dev, 'runner, 'event) backend_impl
      * ('dev, 'runner, 'event) Ir.Backend_intf.context
      * ('dev, 'runner, 'event) Ir.Backend_intf.context
      -> paired
  | Cross_backend

val impl_of_backend : backend -> packed_impl
(** The {!backend_impl} the backend constructor implies. *)

val unwrap : wrapped_context -> unwrapped
(** The {!backend_impl} and backend context a wrapped context carries. *)

val pair_contexts : wrapped_context -> wrapped_context -> paired
(** Correlate two wrapped contexts, recovering their type equality when they come from the same
    backend. [Context.copy] is the caller: a same-backend pair can dispatch to [device_to_device], a
    cross-backend one must go through a host round-trip. *)

val wrapped_backend : wrapped_context -> backend

val make_context : ?ordinal:int -> backend -> wrapped_context
(** A fresh root context (empty [optimize_ctx]) on the backend's device [ordinal] (default 0).
    Raises when the backend's hardware or library is unavailable. *)

type 'a ctx_op = {
  f :
    'dev 'runner 'event.
    ('dev, 'runner, 'event) backend_module ->
    ('dev, 'runner, 'event) Ir.Backend_intf.context ->
    ('dev, 'runner, 'event) Ir.Backend_intf.context * 'a;
}
(** A context-transforming backend operation, polymorphic over the backend's type components so
    {!with_backend} can rebuild the same {!wrapped_context} constructor around the result. *)

val with_backend : wrapped_context -> 'a ctx_op -> wrapped_context * 'a

type 'a ctx_query = {
  q :
    'dev 'runner 'event.
    ('dev, 'runner, 'event) backend_module -> ('dev, 'runner, 'event) Ir.Backend_intf.context -> 'a;
}
(** A read-only backend operation; like {!ctx_op} but leaves the context untouched. *)

val query : wrapped_context -> 'a ctx_query -> 'a
