(** Simplified context-based interface for backend operations *)

open Base

module Backends = Backends
(** The backend registry and raw backend entry points. This is the supported path for consumers that
    genuinely need backend-level operations, such as [Parallel] and allocator/backend tests.
    Backend-independent interfaces should name their types through {!Ir} instead. *)

module Cc_backend = Cc_backend
(** The cc backend's own module, re-exported because the library's interface module is this one and
    a test outside [arrayjit] can otherwise not name it. What needs naming is
    {!Cc_backend.compiler_command}: the generated-kernel census
    ([test/operations/cc_march_census.ml], gh-ocannl-650) compiles emitted sources under foreign
    [-march] flags, and it must do so with the SAME toolchain that builds them for real -- a census
    against a different compiler would describe guarded arms nothing here selects. The interface is
    [cc_backend.mli]'s, so this exposes no more than that file already publishes. *)

module Builtins_cc = Builtins_cc
(** The cc backend's builtins table, re-exported for the same reason as {!Cc_backend} above: it is
    the enumeration of the whole-vector storage bridges [Vector_spelling.vec_bridge] renders calls
    to ([OCANNL_VEC_WIDEN_BFLOAT16] and its siblings), and the generated-kernel census
    ([test/operations/cc_march_census.ml], gh-ocannl-752) claims that every one of them reaches an
    emitted kernel. Deriving that set from the table is what makes the claim fail when a bridge is
    added and the fixture does not grow to cover it; a list of names in the test would instead be a
    copy asserting that it still says what it says. Each entry is a (key, definition, dependency
    keys) triple. *)

val host_capabilities : unit -> (string * string) list
(** What this host offers the backends, as their own probes found it, without opening any device
    (gh-ocannl-1038): {!Cc_backend.host_capabilities} (CPU, ISA, vector width, fp16 support, the
    parallel-Grid runtime, the compiler and its flags), then the host-side probes of each GPU
    backend whose library is linked. On CUDA and HIP this includes toolkit headers, the hiprtc
    version on HIP, and the running driver or module identity where procfs or sysfs exposes it.
    Metal reports the math API the runtime accepts, the Metal Toolchain's version (or its absence),
    and the macOS build of the bundled driver when available. Key/value pairs, in a fixed order.

    [tools/host_caps.exe] prints it as the host line of every CI build job, and test/config/dune
    records it beside the ambient environment in [ocannl_ambient], which every test's configuration
    carries: a capability that moves -- a header tree appearing at a path already searched, an
    OpenMP runtime installed, a toolkit symlink repointed -- reruns every test, rather than leaving
    dune to serve a verdict computed on the host as it was. Device properties (compute capability,
    device limits, the GPU's architecture) are not here: reading them opens the device, which a
    probe run on every dune invocation must not do. *)

type t [@@deriving sexp_of]
(** Execution context managing device, compilation, and buffers *)

type task_handle
(** The routine's executable schedule (its backend task). Abstract on purpose: dispatch goes through
    {!run}, which validates the lineage and launch bindings before running and records the execution
    in the ledger afterwards — a directly runnable task would be a one-field-access bypass of those
    checks. *)

type routine = private {
  context : t;
      (** The context the routine was compiled from, carrying the compilation frontier advanced past
          this routine (see {!routine.execution_deps}). *)
  task : task_handle;
  bindings : Ir.Indexing.lowered_bindings;
      (** The routine's launch parameters — one cell per bound symbol of the [unit_bindings] it was
          compiled with — which the CALLER assigns before every {!run} that needs a new value:
          [Ir.Indexing.find_exn routine.bindings sym := v]. Linking leaves each one UNASSIGNED, and
          {!run} refuses a routine with an unassigned parameter, naming it (gh-ocannl-940): a caller
          that means 0 writes 0. A value, once written, persists across runs until the caller writes
          another. *)
  name : string;  (** The name of the routine, derived from the backend compilation. *)
  inputs : Set.M(Ir.Tnode).t;
      (** The externally required initialization set — what {!run}'s initialization check requires
          to be initialized: the materialized nodes the routine reads before writing them, if at all
          (read-only nodes included), {i minus} those whose initialization the routine itself
          carries — the computation's embedded outputs, and nodes with registered host
          initialization data, which self-initialize at link time from [Ir.Host_inits]
          (gh-ocannl-333). Not the backend's raw read set: the execution-dependency frontier is
          built from the unfiltered backend inputs before these exclusions. *)
  shared_reads : Set.M(Ir.Tnode).t;
      (** The reads (including embedded read-only nodes) whose buffers are their device's cached
          host literals ({!Ir.Backend_intf.Constant_key}), the one kind of buffer independently
          created contexts on the device share: {!run} refuses one another root wrote since this
          lineage last wrote or copied it (gh-ocannl-1623). Any other constant is cached per root
          (gh-ocannl-1654), so no other root's write can reach it. *)
  outputs : Set.M(Ir.Tnode).t;
      (** The materialized nodes the routine writes — what {!run} marks initialized. *)
  written_first : Set.M(Ir.Tnode).t;
      (** The {!outputs} the routine writes before reading them, if at all: those outside the
          backend's raw read set, so an embedded node the routine reads first is not among them, for
          all that {!inputs} leaves it out, and with no registered host initialization data, whose
          nodes hold a value the routine did not put there. Decided before scheduling: a transform
          that drops a zero leaves the node here, and that is the failure the
          [debug_fill_fresh_outputs] configuration key exists to expose. *)
  read_first_undeclared : Set.M(Ir.Tnode).t;
      (** The embedded {!outputs} in the backend's raw read set that are not
          {!Ir.Tnode.is_zero_valid} as of this compile, not opened by an accumulation from zero
          ({!Ir.Assignments.accumulates_from_zero}), and with no registered host initialization
          data: neither required inputs nor {!field-written_first}. The state a routine starts from
          allocation's zero belongs to the class by default, and declares itself out of it; what
          stays is a routine that lost an init, or a correct one the conservative read set could not
          clear (a vectorized write, a read of a padded margin). So [debug_fill_fresh_outputs] fills
          these rather than {!run} refusing them (gh-ocannl-1966). *)
  routine_id : int;
      (** A unique integer identifying the routine within its root context's lifetime. *)
  execution_deps : Set.M(Int).t;
      (** The routine IDs that must execute before this routine, derived from RAW, WAR, and WAW
          hazards on ordinary tensor-node accesses plus the transfer routine supplying any
          merge-buffer read. An empty set means the routine is independent of all previously
          compiled or transferred routines in its lineage. *)
  requires : Set.M(Ir.Assignments.Fragment).t;
      (** The computation's {!Ir.Assignments.comp.requires}: the backprop fragments its gradient
          writes flow into without carrying them. {!run} refuses the routine unless a routine of its
          lineage owns each one (gh-ocannl-1724). *)
  mma : Ir.C_syntax.mma_summary;
      (** How this routine's [Tile_mma] statements actually rendered (gh-ocannl-626): the
          {!Ir.C_syntax.mma_census} of this compile, collected by {!compile} itself and summarized
          into {!Ir.C_syntax.type-tensorization} — [Not_requested] when codegen emitted no
          [Tile_mma], [Scalar_fallback] when every one of them declined to the lane-0 scalar path,
          [Tensorized] when at least one rendered to a tensor-core / SIMD-register-tile emission.

          It is a field of the routine, and not something a caller collects around the compile,
          because a timing labeled "tensorized" that measured the scalar fallback is a false perf
          number, and the census being opt-in made that the default for every new timing harness
          (the defect this closes). Fissioned segments compile inside the same bracket, so their
          kernels are summarized together. *)
  peel : Ir.C_syntax.peel_summary;
      (** What the reduction peel DECIDED while emitting this routine (gh-ocannl-733): per
          accumulating site, whether [Low_level.peel_accum_nest] localized it — with how many levels
          it peeled and which verdict each peeled guard earned — ceded that width to the
          warp-shuffle tree or the SIMD accumulator grid (gh-ocannl-754), or why it did not.

          A field of the routine, beside {!mma} and collected in the same bracket, because the
          emitted form does not determine the decision: a nest whose accumulated cell is free of the
          enclosing index peels BOTH levels under a confined guard, while one whose cell mentions it
          peels the inner level only, under a lane-private guard the cell separates — and the two
          render the same localized kernel. A test classifying emitted code is therefore green over
          either; this field is what lets it say which code path actually ran. *)
  render : Ir.C_syntax.render_summary;
      (** Which codegen rendering arm emitted each [For_loop] level and each memory store of this
          routine (gh-ocannl-724). Collected beside {!mma} and {!peel} in the same bracket so tests
          check codegen's own per-level report — including kernels that combine two arms, such as a
          localized peel enclosing a local-targeted SIMD reduction — rather than parsing generated
          source text. *)
  volatility : Ir.C_syntax.volatility_summary;
      (** Which of this routine's serial accumulations carry the Metal compiler-bug workaround
          (gh-ocannl-782/820), in which of its two forms, and how many stayed plain because the
          backend did not request it or the accumulating loop emitted no materialized device read.

          A field of the routine, beside {!mma} and {!peel}, because a performance question about a
          Metal reduction starts by asking how many of its accumulation reads carry the workaround,
          and a residency test needs to know what the compile DECIDED rather than re-deriving it
          from the backend's name. On a backend that requests no workaround the accumulator sites
          are still reported, as {!Ir.C_syntax.Plain_accumulator}, with
          {!Ir.C_syntax.volatility_summary.requested} [= false]. *)
  grid : Ir.C_syntax.grid_summary;
      (** Which outermost [Grid] loops of this routine rendered on the CPU pool, and for each one
          that did not, the rule that kept it serial -- the privatized tiles' per-chunk bytes over
          [cc_grid_private_bytes_cap], the launch floor [cc_grid_min_updates], or a sharing rule
          (gh-ocannl-1668). A field of the routine, beside {!mma}, because the serial loop computes
          the same values: a timing labeled parallel that measured a serial loop is a false perf
          number, as {!mma} guards against for tensorization. On a backend with no CPU pool
          {!Ir.C_syntax.grid_summary.pool} is [false] and nothing is recorded. *)
  segments : Ir.Low_level.optimized list;
      (** The kernel segments this compile shipped, one per kernel in launch order — the scheduled
          code each kernel was generated from (gh-ocannl-1006). A field of the routine, beside
          {!mma}, because it cannot be recovered from outside: a tuned routine's segments came out
          of a [lowered_transform] that only the search saw, and re-lowering the computation yields
          the default pipeline instead. What reads it is per-kernel attribution — the benchmark
          report times each segment hermetically to find the kernel that dominates a step. Treat the
          records as read-only: they are the routine's own IR, and a caller that compiles one again
          copies it first. *)
  compiled_kernels : Ir.Compiled_kernels.record list;
      (** What the device compiler made of each kernel this compile linked, in link order: the
          {!Ir.Compiled_kernels} census, collected by {!compile} itself around the link
          (gh-ocannl-1530, gh-ocannl-2515). A field of the routine, beside {!mma}, now that no
          backend's reading costs a second load. Empty on the C backends, which declare no workgroup
          memory: "no answer", never "zero bytes". Every {!link} of one code carries the census of
          its compile and first link. *)
}
(** A compiled computational routine ready for execution. The record is [private]: only {!compile}
    constructs routines — the ledger's identity and dependency tracking rely on that — while every
    field stays readable, so tests can assert on the [inputs]/[outputs] the link actually computed
    instead of re-deriving them (gh-ocannl-590). *)

(** {2 Context creation} *)

val cuda : ?ordinal:int -> unit -> t
(** Create a CUDA context on the backend's device [ordinal] (default 0). *)

val hip : ?ordinal:int -> unit -> t
(** Create an AMD HIP (ROCm) context on the backend's device [ordinal] (default 0). *)

val metal : ?ordinal:int -> unit -> t
(** Create a Metal context on the backend's device [ordinal] (default 0). *)

val cpu : ?threads:int -> unit -> t
(** Create a CPU context. [threads] > 1 selects the [multidev_cc] backend (multiple worker-domain
    CPU devices, for debugging parallel workflows); otherwise the [cc] backend. Kernel-level CPU
    parallelism is automatic either way. *)

val auto : unit -> t
(** Automatically select the best available backend via {!Backends.get_backend}: the [backend]
    setting if configured, otherwise the first of metal, cuda, hip, cc whose availability probe
    succeeds (probed once per process and shared with {!Backends.get_backend}). Only
    {!Ir.Backend_intf.Backend_unavailable} moves on to the next backend — a driver that is present
    but fails to initialize, an interrupt, or an assertion failure propagates rather than silently
    downgrading the run, and is not cached (gh-ocannl-536, gh-ocannl-2801). Set [backend=cc] for a
    deterministic CPU run. *)

val advances_to_next_backend : exn -> bool
(** Re-export of {!Backends.advances_to_next_backend}: [true] exactly for the failures that mean
    "this backend is not available on this machine". *)

(** {2 Core operations} *)

val compile :
  ?name:string ->
  ?lowered_transform:(Ir.Low_level.optimized -> Ir.Low_level.optimized list) ->
  t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  t * routine
(** Compile assignments into an executable routine: the composition of the three stages {!lower},
    {!compile_lowered} and {!link} (see {!section:stages}), admitting the program once. Returns
    updated context and the compiled routine. The returned context carries the updated compilation
    frontier for dependency tracking; the input context is unchanged (see
    {!routine.execution_deps}). [name] names the routine and its compilation artifacts (generated
    source files, kernel functions); if omitted, the name is derived from the comp's
    {!Ir.Assignments.Block_comment} labels via {!Ir.Assignments.get_name_exn}, which raises if the
    comp contains no block comment. [lowered_transform] rewrites the optimized lowered code before
    backend compilation — the seam for schedule transforms and for hand-annotating hardware axis
    types in tests (docs/design/axis-types-for-loops.md). It returns the routine's kernel segments,
    so a whole-routine transform returns a singleton ([fun o -> [ f o ]]) and a transform that
    splits the routine into several kernels (fission) returns one element per segment; the segments
    run back-to-back on the routine's stream with device-side events at the boundaries, like
    {!Ir.Schedule.maybe_default_schedules}' segments. It must return a non-empty list. The traced
    stores of several segments fold back into the one the transform was given, so a segment may
    leave nodes out of its [traced_store] and add nodes it created, but a node that store, or an
    earlier segment's, already holds keeps the very same record ([phys_equal]): a segment with
    another record for it is refused with [Invalid_argument], whatever its [source]
    (gh-ocannl-3012). On a GPU backend the kernel list -- the transform's, or the default schedules'
    without one -- then goes through zero elision ([gpu_elide_covered_zeros], gh-ocannl-1257): a
    covering zero whose node an accumulation next covers is dropped, and the accumulation opens from
    zero itself, with values unchanged.

    Refuses a {!release}d context with {!Utils.User_error}, raised rather than returned as an
    outcome by {!compile_outcome} as well. Likewise refuses, before lowering anything, a [comp]
    owning a tensor fragment ({!Ir.Assignments.comp.owned}) that a routine of this context's
    compilation lineage already owns (gh-ocannl-1724), naming each fragment and that routine: a
    fragment is compiled into one routine of a lineage -- a second copy of a backprop fragment would
    double-count a gradient. Re-running the earlier routine is {!run}'s job; an alternative compile
    (another [lowered_transform], a placement arm) is compiled as a sibling, from a context that
    does not descend from the owner. The lineage records a routine's fragments only once its link
    succeeds. For forward-only duplicates, the refusal also explains that a [%cd] reader embeds a
    forward root's whole computation: run the named owning routine to compute that tensor, or
    rebuild with [Train.forward] compiled before constructing the reader.

    Also refuses, the same way, a [comp] whose tensor-generated backprop accumulates into a gradient
    ({!Ir.Assignments.comp.accumulates}) that the lineage cannot keep correct (gh-ocannl-1744),
    naming the gradient and both routines: [Tensor] gives a shared operand's gradient zeroing (and
    its backprop) to the operand's first-constructed consumer only, while every consumer accumulates
    into it -- so two [Train.grad_update]s over one [Require_grad] input, parameter or trunk give
    neither loss's gradient. Refused when another routine of the lineage accumulates into the
    gradient, unless neither of the two zeroes it ({!Ir.Assignments.comp.zeroes}) and every zeroing
    of it in the lineage -- at least one, accumulating nothing into it -- was compiled before the
    first accumulation; and when an earlier routine of the lineage already carries the backprop
    propagating FROM the gradient (its contribution would never propagate: compile contributors
    first, the propagating routine last). The supported spellings: one routine over the objectives'
    sum, or [Train.zero_params_grads ~params] compiled first and then
    [Train.grad_update ~accum_steps] per objective. Hand-written [%cd] writes to a gradient neither
    contribute nor reset, siblings are alternatives and never collide, and the check is compile-time
    compatibility only: the order of later {!run}s stays the caller's. [Context.join]
    (gh-ocannl-1742) is to lift the refusal by hoisting the zeroing.

    Also refuses, the same way, a [comp] writing a node a forward fetch re-establishes in this
    lineage (gh-ocannl-1876), naming the node and the routines involved: a fetch-defined node -- a
    [Tensor.term_init] or literal with at most [limit_constant_fill_size] values, a range, an
    embedded symbol -- is code, not data, so each run of the routine carrying its forward code
    fetches its value again and silently undoes any other write. The write can be in that routine or
    another one of the lineage, compiled before or after it; [Train.sgd_one] and hand-written [%cd]
    steps are what this catches. The remedy the refusal names: build the node data-backed, with
    [Operation.init ~mutable_:true], or make it a parameter. A forward fetch is a
    {!Ir.Assignments.Fetch} into a node whose forward fragment ({!Ir.Assignments.comp.owned}) the
    comp carries, so a parameter's initializer (which owns no fragment) and a gradient's zeroing do
    not count. A slice takes after its parent: a write through a view of data reaches the parent and
    stays, while over a fetch-defined parent it is undone like any other. Siblings never collide. A
    host write, once the forward is compiled, is refused by the same rule at {!from_host}.

    And refuses a [comp] writing a literal with constant host values ([Tnode.known_host_constant]: a
    [Tensor.ndarray] literal, default [Operation.init] tensor, or a number), directly or through a
    slice view of it, at any size and in any lineage (gh-ocannl-2104): hoisted packing and link-time
    initialization read the literal's registered values, so a routine reading it would silently
    ignore the write. The literal's own forward fetch is not such a write. An ndarray-backed literal
    has its initial values as data, so a fetch into it is refused too. The host-side twin is
    {!from_host}'s gh-ocannl-2021 refusal. *)

(** {2:stages The compile stages}

    A compile is three stages, each a function of its own, and {!compile} is their composition:
    {!lower} turns a program into a {!type-lowering}, {!compile_lowered} turns a lowering into
    {!type-code}, and {!link} turns code into a routine of a new context. No stage is skipped by a
    flag: code that has its own lowering -- hand-built IR -- enters at the second stage, through
    {!lowering_as_written}. *)

type lowering
(** A lowering: the optimized code of one routine, its name and bindings, and what its program asks
    of the context the routine is linked on. {!compile_lowered} consumes it -- codegen settles
    placements in its lineage state while its {!Ir.Low_level.type-traced_store} and [optimize_ctx]'s
    [computations] and [alias_candidates] are persistent -- so each lowering is compiled once;
    compiling one program's lowering several times means compiling {!copy_lowering}s of it. *)

type code
(** Compiled code, not yet linked: the backend's code and the rendering censuses its codegen
    collected, together with the context it was compiled from (gh-ocannl-1440). It holds no working
    pools -- those are allocated by a link -- and its code module is reclaimed with it. *)

val lower : ?name:string -> t -> Ir.Assignments.comp -> Ir.Indexing.unit_bindings -> lowering
(** The first stage: admits the program to the context's compilation lineage -- every refusal
    {!compile} documents, decided before anything is lowered -- and lowers it, forking the lineage
    state so that the compile's decisions stay out of the argument context. [name] as for
    {!compile}. A failure of the lowering itself is raised as {!compile} raises it. *)

val lowering_as_written :
  name:string ->
  ?program:Ir.Assignments.comp ->
  ?bindings:Ir.Indexing.unit_bindings ->
  Ir.Low_level.optimized ->
  lowering
(** A hand-built lowering (gh-ocannl-562, a test seam): the given optimized code stands where
    {!lower}'s would, and then drives codegen AND the analysis layer (I/O classification, liveness
    planning, the context-buffer delta) alike -- so a hand-built {!Ir.Low_level.optimized} can be
    compiled, linked, seeded with {!set_values}, run, and read back with {!get_values}, rather than
    only analyzed. Compiled as written: exempt from the zero elision {!compile} documents, though
    not from the default schedule annotator -- pass {!compile_lowered}
    [~lowered_transform:(fun o -> [ o ])] to keep the code exactly as built. The record's
    [optimize_ctx] becomes the linked context's lineage state, so the caller owns its provenance;
    production code should not use this function.

    [program] is the program the routine stands for, when it has one (gh-ocannl-2598: a rewritten
    lowering of a real computation): its nodes then settle against the prior context as a compile of
    it would have them, and it is admitted to the lineage where the lowering is compiled. Without
    one the routine demands nothing of a prior context and owns no fragment; its inputs are supplied
    through the context after linking. [bindings] defaults to {!Ir.Indexing.Empty}. *)

val lowered : lowering -> Ir.Low_level.optimized
(** The optimized code of a lowering, as {!compile_lowered} receives it (before the zero sinking of
    {!lowered_transform_input}). Shared with the lowering, not a copy. *)

val compile_lowered :
  ?lowered_transform:(Ir.Low_level.optimized -> Ir.Low_level.optimized list) ->
  t ->
  lowering ->
  code
(** The second stage: schedules the lowering ([lowered_transform] as for {!compile}), renders and
    compiles its kernels. A lowering made by {!lower} is compiled on the context it was lowered on
    ([Invalid_argument] on another compilation lineage; admitted again where that lineage has since
    linked other routines); a hand-built one is admitted here, to the context given. Refuses a
    {!release}d context like {!compile}, and passes the frontend gate again. Nothing is allocated on
    the device: that is the link's. *)

val link : code -> t * routine
(** The third stage: links the code on the context it was compiled from. Returns the updated context
    and the routine, as {!compile} does. Each link of one code is a fresh link: a new working-pool
    delta, a new routine id and execution frontier, and the same [mma], [peel], [volatility],
    [segments] and per-kernel figures -- no codegen and no device compile after the first. The
    routines of several links are alternatives, as sibling compiles are; their contexts share the
    lineage state the code was compiled under. Passes the frontend gate again (gh-ocannl-1301: a
    tainted session or a discarded node refuses it), and refuses a {!release}d source context like
    {!compile}.

    Host domains (gh-ocannl-2791): this is not a concurrent interface. Driving contexts from several
    host domains at once is outside it, whichever devices they are on. Contexts on one device share
    its pool-id counter, its writer events, its constant cache and its single runner, none of them
    synchronized: two domains linking on one device -- on Metal, any two contexts of a single-GPU
    Mac -- can mint one pool id twice, and releases race on the runner too. Every context shares
    process-wide first-use settings, node creation, and the [multidev_cc] scheduler's main-domain
    task submission. Below this boundary, the backend state several domains do reach (the
    [multidev_cc] worker domains, and backend operations driven directly) is hardened: device opens
    (gh-ocannl-2635, gh-ocannl-2764), Metal's first-use caches (gh-ocannl-2764), every backend's
    slab table (gh-ocannl-2728 for CUDA and HIP, this issue for Metal), the host timing environment
    and the node sizes a transfer reads. That hardening is no promise of this interface. *)

val compile_lowered_outcome :
  ?lowered_transform:Ir.Backend_intf.lowered_transform ->
  provenance:Ir.Schedule_outcome.provenance ->
  ?candidate:string ->
  t ->
  lowering ->
  code Ir.Schedule_outcome.outcome
(** Containment-aware form of {!compile_lowered}, as {!compile_outcome} is of {!compile}. Its
    transform returns a refusal, which is classified as the same cause raised would be. A failure of
    scheduling, codegen or the device compile is returned classified (phase [Transform] unless
    raised under a later one); the admission refusals are raised. *)

val link_outcome :
  provenance:Ir.Schedule_outcome.provenance ->
  ?candidate:string ->
  code ->
  (t * routine) Ir.Schedule_outcome.outcome
(** Containment-aware form of {!link}: a link the device refuses is returned classified (phase
    [Backend_link]). Linking code again is how a search that validated a cached schedule by
    compiling it, then released the routine, ships it without compiling it twice (gh-ocannl-1440).
*)

val lower_outcome :
  ?name:string ->
  provenance:Ir.Schedule_outcome.provenance ->
  ?candidate:string ->
  t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  lowering Ir.Schedule_outcome.outcome
(** Containment-aware form of {!lower}: a failure of the lowering itself is returned classified
    (phase [Lowering]); the admission refusals are raised. *)

val copy_lowering : lowering -> lowering
(** A private copy of a lowering for one {!compile_lowered}: the same program, admission, name,
    bindings, and shared persistent {!Ir.Low_level.type-traced_store} (O(1)), with a fresh fork of
    the mutable lineage state ({!Ir.Low_level.copy_optimize_ctx}), so that nothing a compile of the
    copy settles reaches the lowering copied from or another copy. How a search compiles its one
    lowering for every candidate (gh-ocannl-1526); the copy is timed as lowering cost
    ({!Ir.Compile_cost.time_lower}). *)

val rebase_lowering : base:Ir.Low_level.optimized -> lowering -> lowering
(** [rebase_lowering ~base lowering] compiles [base]'s code where [lowering] would have compiled its
    own (gh-ocannl-3012): the result has every part of [base] but its lineage state, and the
    program, admission, name, bindings, prior-context demand and lineage state of [lowering], which
    it replaces (the state is moved, not copied). [base] is code as {!lowered} returns it, not as a
    transform receives it: {!compile_lowered} sinks its zeros, and sinking twice can reorder them.

    The caller vouches that both lower the same program, up to what drifts between two lowerings of
    it (node value bounds); nothing here compares them. How a search compiles its base's code into
    another lineage. *)

val compile_outcome :
  ?name:string ->
  ?lowered_transform:Ir.Backend_intf.lowered_transform ->
  provenance:Ir.Schedule_outcome.provenance ->
  ?candidate:string ->
  t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  (t * routine) Ir.Schedule_outcome.outcome
(** Internal containment-aware form of {!compile}. The caller supplies the schedule provenance;
    public user code should continue to use {!compile}. *)

val backend_compiles : unit -> int
(** How many backend compiles have completed on the calling domain (gh-ocannl-1440): each code
    generation a {!compile} or {!compile_outcome} completes -- lowering through codegen, and the
    device compile where the backend does it then (cc, CUDA, HIP) -- and each device compile a
    backend defers to link time (Metal's library compile, done at a code value's first link and
    reused by every later {!link} of it). A compile refused inside its transform, before codegen, is
    not counted. Monotone; read it as a difference around the work in question. *)

val lowered_for_decisions :
  ?name:string ->
  ?materialized:Ir.Tnode.t list ->
  ?inline:Ir.Tnode.t list ->
  ?footprint:Ir.Tnode.t list ->
  ?facts:Ir.Backend_intf.backend_facts ->
  ?limits:Ir.Backend_intf.hardware_limits ->
  ?accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Ir.Low_level.optimized
(** The analyze-only entry point behind {!decision_surface} (gh-560), generalized over placement
    decisions (gh-ocannl-514, the placement-space search): the routine's optimized lowering as
    {!compile} would produce it from this context with [materialized] decided {!decide_materialized}
    and [inline] preferred {!decide_inline} — computed by lowering and optimization alone: no
    backend codegen, no linking, and no effect on the context (the lineage state is forked like a
    compile's, the decisions are recorded in the fork, and the compilation frontier and ledger are
    untouched). Sibling calls for the same routine share the underlying analysis via the analysis
    cache, so each costs only the specialization replay. Used by [Autotune.placement_surface] to
    read the all-materialized specialization of the decision surface, the form
    {!Ir.Cost_model.completion_floor} bounds partial placement vectors on. It passes the compile's
    frontend gate first, as does {!decision_surface}: a tainted session or a program over a node the
    frontend discarded is refused before lowering forces any dims (gh-ocannl-1301, gh-ocannl-1505).
    [facts] and [limits] (default: the context's {!backend_facts} and {!hardware_limits}) are the
    target the lowering decides for: the facts' [select_blend_policy] and the limits'
    [online_softmax_auto_block], as a compile on that target would lower. A decision-only reader
    judging another target than the context's passes its own (gh-ocannl-1780,
    [Autotune.model_target]); the optimize context and its placements stay the context's. *)

val decision_surface :
  ?name:string ->
  t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Ir.Low_level.flip_candidate list
(** gh-560: the analyze-only entry point — the routine's searchable inlining decision dimensions
    ({!Ir.Low_level.optimized.flip_candidates}, one per node, most expensive first) as {!compile}
    would report them from this context, computed by lowering and optimization alone: no backend
    codegen, no linking, and no effect on the context (the lineage state is forked like a compile's,
    and the compilation frontier and ledger are untouched). Sibling compiles of the same routine
    share the underlying analysis via the analysis cache, so after a compile this costs only the
    specialization replay. Used by [Train.tune_placements]' flip refinement to read the decision
    surface. *)

val run : t -> routine -> t
(** Execute a compiled routine. Mutates buffers in-place. Returns updated context with newly
    initialized nodes tracked. Raises [Failure] if execution dependencies are not satisfied, and
    {!Utils.User_error} if [t] was {!release}d (or a lifecycle ancestor of it was), or the routine's
    compile context was and [t] is not a live upload fork of it (a fork reference-counts the
    routine's buffers), or if a required input was never initialized. A {e read-before-write} input
    — one the routine reads and then writes, such as a counter or a running statistic — must have
    been written by something in this lineage (a run, an upload, a device copy): its allocation-time
    zeros do not count (gh-ocannl-1339). State meant to start from zero declares that in its own
    computation (a node embedded in the routine, declared zero-valid) or is seeded with
    {!set_values}. A read-only input must have been written the same way -- the buffer the routine
    binds, not merely the node in some context -- unless allocation-time zero is declared its
    correct value ({!Ir.Tnode.mark_zero_valid}; every gradient is marked at creation, being an
    accumulator), so a forgotten data input is refused rather than read as zeros (gh-ocannl-1462).

    With the [debug_fill_fresh_outputs] configuration key (gh-ocannl-1873, on in the test suite's
    configuration), a {!field-written_first} or {!field-read_first_undeclared} node whose buffer
    nothing has written yet starts from {!Ir.Ops.debug_fill_value} instead of allocation's zero, so
    a write the routine owed and did not do shows in its results. Such a node is no more written, to
    the checks above, than it was. State an embedded node really starts from zero is declared with
    {!Ir.Tnode.mark_zero_valid}, in [%cd] as [{ x; zero_valid = true }].

    Before any of that, the routine's {!field-requires} (gh-ocannl-1724): each backprop fragment its
    gradient writes flow into must be owned by a routine of its lineage, or nothing would ever
    propagate from that gradient (a silent drop: the unread write is dead code). The lineage is
    [t]'s when [t] descends from the routine's compile (same root context, the routine among [t]'s
    compile ancestry), so an owner compiled after the routine counts; otherwise the routine's own
    compile context's -- the routine and its ancestors. A routine compiled in a sibling never
    counts, even one that ran: a sibling is an alternative, not a part of this computation. The
    refusal ({!Utils.User_error}) names the fragment and any owner compiled outside the lineage; the
    fix is to compile one routine from the context the other's compile returned.

    A node every routine of a compile only reads (and that is not made context-owned by
    [Ir.Tnode.set_context_owned]) lives in its device's constant pool, which every independently
    created context on that device shares (the routine's [shared_reads]). Each such context keeps
    its own ledger, so a write one of them makes there would silently change what another's routine
    reads; {!run} therefore also refuses a read of such a buffer that another root wrote after this
    lineage last wrote it, or adopted it by a {!copy} (gh-ocannl-1623). Within one root its compile
    siblings share the buffer as before.

    The routine's static-index bindings are read HERE, not when the device gets to the work: the
    dispatch carries the values they hold at this call, so a caller may rebind them for the next run
    the moment this returns, without syncing, on every backend. That is what makes the bind/run/
    rebind loop — [Train.sequential_loop], and every training loop — mean the same thing under an
    asynchronous scheduler as under a synchronous one. Execution itself may still be asynchronous;
    {!sync}, or a host read, is what waits for it.

    Last, a gradient that accumulates across runs with no reset (gh-ocannl-1781). A routine whose
    computation accumulates into a gradient's context buffer without zeroing it
    ({!Ir.Assignments.comp.accumulates} but not {!Ir.Assignments.comp.zeroes}) is refused, with
    {!Utils.User_error} naming the gradient and any routine of the lineage that zeroes it, once it
    has run as many times as the computation's {!Ir.Assignments.comp.accumulation_runs} allows (one
    by default) since the buffer's last reset: a run of a routine zeroing it, or a write from
    outside a run ({!from_host}, {!set_values}, {!copy}) -- zero or not, a deliberate value. Each
    further run would add another step's gradient to the sum of the previous ones. Counted per
    routine and per concrete buffer, so routines contributing once each per reset stay legal; the
    opt-in for deliberate accumulation over [k] micro-steps is [Train.grad_update ~accum_steps:k].

    And a write meant to last (gh-ocannl-2027, {!Ir.Assignments.comp.persists}: an optimizer step).
    A routine whose forward code re-establishes a node's buffer without reading it
    ({!Ir.Assignments.forward_recomputed}, over a node whose forward fragment it carries) is
    refused, with {!Utils.User_error} naming the node and the stepping routine, while that buffer
    still holds the value a run wrote meaning it to last: the run would silently undo the step. A
    forward run before the steps is legal, so this is decided by the runs; {!compile} refuses the
    one case the runs need not decide, a routine re-establishing a node it itself persists. A host
    write meant to last, {!set_values} [~persist:true] (gh-ocannl-2155), is refused over the same
    way. Only a non-persisting write from outside a run ({!from_host}, {!set_values}, {!copy})
    replaces the value deliberately: whether another routine's write covers the whole buffer is not
    asked. Keyed by concrete buffer, a slice alias by its parent's.

    These last two refusals are {!run}'s own; {!dispatch} is the rest of it. *)

val dispatch : t -> routine -> t
(** {!run} without its two run-history refusals, the gradient reset (gh-ocannl-1781) and the
    persisting write (gh-ocannl-2027): the same validation as {!check_runnable}, the same launch,
    and the same records, so its runs count towards a later {!run}'s refusals. For the autotuner's
    timing loop, which dispatches one routine repeatedly by design and restores the lineage's state
    around its windows ({!save_accumulation_history}, gh-ocannl-1621). *)

val save_accumulation_history : t -> unit -> unit
(** [save_accumulation_history ctx] captures the gradient-accumulation history {!run} keeps for
    [ctx]'s lineage (gh-ocannl-1781), and returns the function setting it back. For a caller that
    restores buffers it saved itself -- the autotuner's timing-state restore (gh-ocannl-1621) -- so
    that the restoring uploads, and the runs they undo, are not taken for a reset. The writes meant
    to last (gh-ocannl-2027), a persisting host write's included (gh-ocannl-2155), are captured with
    it, for the same reason. Records of routines or buffers released since the snapshot are not
    restored. *)

val check_runnable : t -> routine -> unit
(** {!run}'s pre-dispatch validation on its own — poisoned lineage, uninitialized inputs,
    unsatisfied execution dependencies, out-of-range bindings — raising exactly what [run] would,
    short of its gradient-reset (gh-ocannl-1781) and persisting-write (gh-ocannl-2027) refusals,
    which depend on the run history. All of it precedes the dispatch, so a failure here proves
    nothing was executed and no device buffer was written. That is the point (gh-ocannl-550): a
    caller running a routine inside a launch-tagged failure boundary validates through this rather
    than letting an unattributable failure at [Launch] condemn the lineage for a mistake nothing had
    yet acted on (gh-ocannl-564). Equivalent to {!check_lineage_runnable} followed by
    {!check_launch_bindings}; a caller that must treat the two halves differently calls them
    directly. *)

val check_lineage_runnable : t -> routine -> unit
(** The lineage-wide half of {!check_runnable}: poisoned lineage, uninitialized inputs, unsatisfied
    execution dependencies. Every one is a property of the context and the computation rather than
    of any particular compiled form, so a genuine failure here fails every candidate an autotuner
    could compile in this lineage, and is the caller's to fix and retry.

    A search must therefore let this one out (gh-ocannl-569). Contained as a per-candidate decline
    it is silent: on a backend whose serial baseline is not dispatched — every GPU backend,
    gh-ocannl-532 — every candidate declines for this one reason, nothing is timed, and
    [Train.tune_placements] ships the untuned default out of an unusable lineage under a report that
    says the search completed. *)

val check_launch_bindings : routine -> unit
(** The per-candidate half of {!check_runnable}: bind-time validation of the launch parameters the
    caller just wrote (assigned at all — gh-ocannl-940 — non-negative, within the declared static
    range, within the index width). Candidates differ in their static ranges, so one can fail this
    while its siblings time cleanly — which is what makes it the half a search contains as a decline
    (gh-ocannl-564). *)

val sync : t -> unit
(** Blocks until the context's device is idle. Host reads ({!to_host}, {!get_values}) synchronize on
    their own; explicit [sync] is for timing runs (e.g. the autotuner) and for fencing against
    out-of-band observation. Refuses a {!release}d context with {!Utils.User_error}. *)

val await_within : t -> seconds:float -> bool
(** {!sync} bounded by [seconds] of host wall time (gh-ocannl-2134): [true] once the device is idle,
    with {!sync}'s refusals and failures; [false] when the bound passes first, with the device's
    work still outstanding and possibly still writing buffers (a GPU kernel that never ends, which a
    driver need not report). Completion and a reported failure are checked before expiry. After a
    [false] the device is marked for the rest of the process: every later {!sync}, read or
    {!release} on it raises {!Ir.Backend_intf.Device_wedged} at once instead of blocking behind the
    abandoned work, and a release frees nothing. There is no recovery (gh-ocannl-2133).

    Boundary: on [cc] a routine runs on the calling thread inside {!run}, so the device is idle here
    and nothing bounds {!run} itself. *)

val align_timing_queue : t -> await:(unit -> unit) -> Ir.Hip_timing_phase.probe_event option
(** Backend preparation on the selected runner, for [Autotune.time_routine]. [await] must drain the
    runner or raise. Returns [Some probe] when preparation submitted work and decoded a phase probe,
    or [None] when no phase probe is active on this runner. *)

val failure_classifier :
  t -> Ir.Schedule_outcome.phase -> exn -> Ir.Schedule_outcome.classified_cause option
(** The backend's own failure classifier, for callers that wrap {!run} / {!sync} in
    {!Ir.Schedule_outcome.protect}. {!compile_outcome} passes it in itself; launch and sync are
    raising APIs, so the autotuner obtains it here. Passing a classifier that always answers [None]
    (as the timing loop did before gh-ocannl-536) makes every launch failure fatal by phase default,
    with no way for a backend to declare one its candidate's fault. *)

val rollback_execution : t -> int -> unit
(** Undoes {!run}'s execution marking for the given routine id. {!run} marks a routine executed
    before the later {!sync} can report an asynchronous failure, so a contained launch/sync
    rejection has to withdraw that claim — otherwise the next routine compiled in this lineage waits
    on a dependency that never completed. Only sound when the failure is known not to have written
    device buffers; otherwise use {!poison_lineage}. *)

val poison_lineage : t -> routine_name:string -> exn -> unit
(** Marks this execution lineage unusable because a failure may have left device buffers partially
    written. Every subsequent {!run}, {!sync}, {!to_host} and {!from_host} on any context sharing
    the lineage raises, naming the routine and the original failure. There is deliberately no
    restore: recovering would mean rebuilding inputs and parameters, which the current
    [timing_ctx]-shaped API cannot express (gh-ocannl-536). *)

val poisoned_failure : t -> exn option
(** The failure that poisoned this execution lineage, if any — the exception every entrypoint on it
    now raises. Lets a caller that would otherwise start fresh work on the lineage see that it
    cannot run: [Train.tune_placements] checks it before searching the second placement arm, since
    the arms share a lineage and a poisoned one refuses every timing run (gh-ocannl-550). *)

val static_properties : t -> Sexp.t
(** The backend's own dump of the properties of all its devices — names, ordinals, and the queried
    attributes each backend chooses to surface, including the launch-dimension limits
    {!hardware_limits} derives from. Not redundant with {!hardware_limits}: what a gate compares
    against may be a device query on one backend and an architectural constant on another, so the
    raw props do not tell you what the gate uses and the derived limits do not tell you whether the
    underlying query answered. Printed together by [bin/device_props.ml] (gh-ocannl-684).

    One [Sexp.message]-shaped [device] entry per device under a group atom, the same shape on every
    backend: see {!Ir.Backend_intf.parse_static_properties}, which states the contract and is the
    single reader of it (gh-ocannl-710). *)

val timing_identity : t -> Ir.Backend_intf.timing_identity option
(** Concrete per-device capabilities for persistent timing evidence, separately from conservative
    construction limits. CUDA/HIP include model, architecture, compute resources and static memory/
    clock capabilities. CPU includes its model/host and existing compiler fingerprint; Metal adds
    host hardware UUID and device registry identity. Observed toolchain metadata (CPU compiler,
    macOS build, HIP runtime/HIPRTC) is optional and intentionally incomplete: CUDA driver versions,
    selected OpenMP libraries and HIP headers remain provenance gaps. This API does not promise a
    globally complete performance-environment fingerprint. Outer [None] means device discovery
    failed and disables both cache stores; absent toolchain metadata alone preserves persistence. *)

val hardware_limits : t -> Ir.Backend_intf.hardware_limits
(** The backend's conservative per-workgroup device limits (all-[None] on backends that do not bind
    hardware axes). Chiefly for schedule transforms and the autotuner. *)

val thread_scratch_limit : t -> int option
(** The per-work-item private (scratch) memory budget, in bytes, enforced at link time on this
    context's selected device, or [None] when no post-link per-device scratch limit is enforced
    (non-HIP backends, HIP with [ocannl_hip_scratch_validation=false], or a device reporting no
    usable occupancy figures). Unlike {!hardware_limits}, which is conservative across all devices
    of a backend, this queries the context's own device and returns the exact limit the backend's
    post-link validator enforces (gh-ocannl-2404). *)

val codegen_capabilities : t -> Ir.Backend_intf.codegen_capabilities
(** Stable facts from the selected backend's C-syntax configuration. Use the compiled routine's
    censuses for decisions that depend on a particular lowering or rendering. *)

val backend_facts : t -> Ir.Backend_intf.backend_facts
(** The selected backend's capability facts ({!Ir.Backend_intf.backend_facts}, gh-ocannl-1723): what
    the scheduler, the autotuner and the schedule cache ask of a backend instead of testing its
    name. Static; opens nothing. *)

val backend_facts_of_name : string -> Ir.Backend_intf.backend_facts
(** The facts of the backend [Backends.get_backend] parses the name as -- for code that holds a
    backend name rather than a context, such as a test reading the [backend] setting. Raises
    [Invalid_argument] on a name [get_backend] does not accept: a name is parsed, never classified
    by what it contains. *)

val same_backend : t -> t -> bool
(** Whether the two contexts are on the same backend (typed identity, not name or facts equality:
    two backends stating equal facts are still two backends). *)

(** {2 Execution dependency tracking}

    Execution dependencies mirror compilation dependencies: they record which routines must execute
    before which others based on tensor-node read/write hazards (RAW, WAR, WAW). A merge-buffer
    input depends on the transfer routine that filled the transient merge slab, not on a writer of
    the associated node's ordinary context buffer; the slab is not an ordinary input requiring
    initialization.

    Dependencies are scoped to compilation lineage: two routines compiled from the {i same}
    [Context.t] are independent siblings, even if they access the same nodes. Only routines compiled
    from the {i returned} (child) context of a prior [compile] call can depend on that prior
    routine. This matches how [compile] advances backend state only in the returned context.

    The per-routine data — [routine_id], [name], [execution_deps], [inputs], [outputs] — is read
    directly off the {!routine} record. *)

val can_run : t -> routine -> bool
(** Whether all execution dependencies of the routine have been satisfied (i.e., all prerequisite
    routine IDs have been executed). *)

(** {2 Data operations} *)

(** Note: These operations work with backend-specific buffer types hidden behind the context
    abstraction. *)

val copy : ?into_merge_buffer:Ir.Backend_intf.merge_buffer_use -> src:t -> dst:t -> Ir.Tnode.t -> t
(** Copies the node's device buffer from [src] into [dst] (default [~into_merge_buffer:No]), or into
    [dst]'s stream's merge buffer for [~into_merge_buffer:Copy], returning the updated destination
    context. When both contexts come from the same backend the copy stays on-device via the
    backend's [device_to_device] transfer machinery (for [Copy], the source node's latest compiled
    writer must have an effective executed or externally written value, and the returned context
    carries both the merge-buffer node and the completed transfer's execution-ledger entry against
    which the next [compile] of merge-consuming code is verified). A later [Copy] refuses while a
    consumer of the current transfer is pending; after those consumers execute, replacing the slab
    invalidates their old transfer dependency so they cannot silently re-run against new bytes. A
    cross-backend copy falls back to a host round-trip ([Copy] raises). Nodes absent from [src]'s
    device buffers fall back to the host round-trip as well, serving host-init literals and
    recomputable virtual nodes ({!to_host}). For a [Virtual] source with a device buffer, the
    transfer copies the buffer, including a host seed. Use {!to_host} to read the node's value
    according to its placement.

    A copy into a node that a routine of [dst]'s lineage fetch-defines (a [Tensor.term_init] or
    literal with at most [limit_constant_fill_size] values, a range, an embedded symbol: every run
    of that routine fetches it again) raises [Utils.User_error] before anything of the copy happens,
    naming the node and the routine, unless it brings the fetch's own value (gh-ocannl-2022): [src]
    holds no buffer of the node (the round trip reads its literal or recomputes it), or [src]'s
    buffer was last written by a run of the routine of [src]'s own lineage carrying the fetch -- not
    a seed, a host write or another copy. A copy between contexts binding the same buffer, a copy of
    a [host_constant] literal and a merge-buffer fill are never refused this way.

    A copy into a buffer [dst] already holds, and a merge-buffer fill, allocate nothing in [dst], so
    the result is the same release unit as [dst] (as for an upload into an existing buffer):
    releasing either releases both, and repeated copies do not deepen the lifecycle chain
    ({!lifecycle_depth}, gh-ocannl-1623). When [src] and [dst] already bind the same buffer (two
    independently created contexts sharing a device-wide host literal, or two contexts of one root
    sharing its constant), nothing moves: [dst]'s ledger adopts the value -- and its current write
    token -- only if [src]'s ledger vouches for it and no other root has overwritten it since (see
    {!run}). *)

val buffer_written : t -> Ir.Tnode.t -> bool
(** Whether the context's execution ledger (shared by its root) records the context's buffer for the
    node as written -- by a {!run}, an upload or a device copy: what {!run} asks of its inputs that
    are not [Tnode.zero_valid]. [false] for a node with no buffer in the context. Readable on a
    {!release}d context: the release retired the records of the buffers it freed, so a released
    leaf's node reads [false] unless a later write reused its location (gh-ocannl-1738). A
    diagnostic. *)

val ledger_entries : t -> int
(** How many per-id records the context's execution ledger (shared by its root) holds: routine
    names, executed ids, merge-buffer reader registrations and per-run write records. Each compile
    adds its routine's; a merge-buffer fill retires its predecessor's entirely, so repeated fills
    keep the count constant (gh-ocannl-1654). A routine's records retire with its last live release
    unit (gh-ocannl-2063). A diagnostic. *)

val ledger_census : t -> (string * int * int) list
(** Diagnostic snapshot of each root-ledger table: name, entry count and reachable OCaml words.
    Reachable sizes overlap where tables share values; their sum is not a live-heap measurement.
    Tables containing closures (notably minted ancestor holds) include all captured state in their
    reachable size, not just ledger bookkeeping. The snapshot contains only numbers and names, so it
    does not retain table contents. *)

val lifecycle_depth : t -> int
(** How many lifecycle ancestors the context has: the [parent] links {!release}'s refusal of a
    released ancestor walks at every entry point. A root context is at depth 0; {!compile} and the
    [decide_*] recorders add one level, while {!copy}, {!from_host} and {!set_values} add none. A
    diagnostic (gh-ocannl-1623). *)

(** {2 On-demand host access}

    After [gh-ocannl-333] no tensor data is stored on the host side of a tensor node. All CPU-side
    value access is an {b on-demand, context-mediated} device-to-host (or host-to-device) transfer
    through a temporary host buffer. There is no cache: every call performs a fresh transfer, which
    is {b expensive on non-unified-memory backends} — prefer batching over polling.

    Which nodes are observable is determined by the compilation lineage's placement resolution
    ({!placements}; the tnode's {!Ir.Tnode.t.memory_mode_intent} only records declared intent):
    - [On_device] (materialized) nodes have a context buffer; {!to_host}/{!get_values} read it
      directly.
    - [Virtual] nodes have no buffer anywhere, but they remain observable: their defining
      computation is tracked, so {!to_host}/{!get_values} recompute their value on demand, compiling
      a throwaway routine behind the read (gh-ocannl-777). Observability is inductive: it holds only
      when every node the tracked computation reads is itself observable — a [Virtual] node
      depending (even transitively through other [Virtual] nodes) on a [Local] node inherits its
      unobservability, unless a materialized node between them shields it. {!val-observability}
      answers the question up front, without compiling.
    - [Local] nodes are routine-scoped scratch and {b unobservable}: their computation is not
      tracked, and they are stored (to whatever degree the optimizer decides on) only within a
      single routine invocation. This is a deliberate opt-out from the observability guarantee that
      licenses backend optimizations (e.g. stack allocation). The mode is only ever assigned by the
      compiler, to nodes never read outside their defining routine; to prevent it, request
      materialization (e.g. [Train.set_materialized]) before the first routine using the node is
      compiled. Host access to a node this lineage placed [Local] {b raises} ({!Utils.User_error})
      in both directions (gh-ocannl-599): the routines never read the buffer a host write would
      allocate, and never write one for a host read, so a permitted transfer would report the
      uploaded copy back as if it were a computed value. *)

val mem : t -> Ir.Tnode.t -> bool
(** Whether the node has a device buffer allocated in this context. *)

(** Whether a host read of a node can be served from a context, and if not, why (gh-ocannl-777). *)
type observability =
  | Stored  (** A read transfers the node's observable device buffer. *)
  | Host_init  (** A read copies the node's registered host initialization data. *)
  | Recomputable
      (** [Virtual], and every node one replay of its stored computations reads is present
          (materialized with a buffer here, or host-initialized) or itself recomputable; a read
          recomputes it. *)
  | Needs_context of Ir.Tnode.t list
      (** Materialized nodes the read needs — the node itself, or the leaves its recomputation reads
          — that this lineage placed [On_device] but this context holds no buffer for: readable from
          a context that does. Ordered by node, without repetition. *)
  | Unobservable_local of Ir.Tnode.t list
      (** The dependency path from the node to a node this lineage placed [Local] (the node itself
          when the path is a singleton). Recomputation would read routine-scoped scratch, so the
          node is unobservable; a materialized node between them would have shielded it. *)
  | Unobservable_aliased of Ir.Tnode.t list
      (** The dependency path to a materialized node whose buffer the liveness memory planner
          aliased ([buffer_aliasing]; the node itself when the path is a singleton): its values are
          not preserved past its last read in the routine computing it, so neither a host read nor a
          recompute reading it observes them. *)
  | Unobservable_merge of Ir.Tnode.t list
      (** The dependency path to a virtual node whose stored computation reads a merge buffer:
          transient to the routine receiving the transfer, so not replayable from a host read. *)
  | Launch_bound of Ir.Tnode.t list * Ir.Indexing.symbol list
      (** The dependency path to a virtual node whose stored computation mentions static (launch)
          indices of the routine that stored it, and those indices. A host read supplies no
          bindings. Conservative: the inliner could bind such a symbol where it occurs in the
          producer's write index, but the value it stands for is a launch's, not the read's. *)
  | Slice_view of Ir.Tnode.t
      (** An [\@|] slice view of the given parent without its own buffer: read the parent. *)
  | Not_computed
      (** No readable buffer or host initialization data, and no computation stored by any routine
          of this context's lineage (e.g. the context does not descend from the compile that
          computes it). *)

val observability : t -> Ir.Tnode.t -> observability
(** Classifies a host read of the node from this context without compiling, from the lineage's
    {!placements}, the context's buffers, the host initialization registry and the stored
    computations. An [\@|] slice returns [Slice_view] when it aliases its parent
    ({!Ir.Tnode.is_alias}) or has no buffer in this context; a materialized copying slice owning its
    own buffer falls through to the usual placement, aliasing, and buffer checks and reads back as
    [Stored] (gh-ocannl-2955). A [Virtual] node is classified from its stored computations or its
    immutable host-init data, even when a host upload allocated a device buffer for it. For a
    mutable [Virtual] node, the query returns [Not_computed] until the context inherits its
    computation. The walk follows each stored computation exactly as a replay would read it — the
    statements the inliner keeps, every operand — into other virtual nodes, and stops at
    materialized ones. A path ends at the first offending node in program order; when several
    reasons apply, [Unobservable_local] is reported over [Unobservable_aliased], over
    [Unobservable_merge], over [Launch_bound], over [Needs_context]. Pure: no placement is decided,
    nothing is compiled. A [Recomputable] answer describes structure and availability; the
    recompute's own compile and run keep their checks (e.g. an input no routine of the lineage wrote
    is refused by {!run}). Refuses a {!release}d context and a discarded node like {!to_host}.
    Raises [Failure] (an internal error) if a stored computation reads a node this lineage left
    undecided. *)

val observability_tag : observability -> string option
(** A short placeholder for printers, such as [<unobservable: reads Local #7 h>]; [None] for the
    three readable answers. *)

val explain_observability : t -> Ir.Tnode.t -> observability -> string option
(** The full reason a read of the node from this context is refused, naming the dependency path, the
    [Local] node's placement provenance, and the remedy; [None] for the readable answers. *)

val to_host : t -> Ir.Tnode.t -> Ir.Ndarray.t
(** Returns the node's value in a fresh host [Ndarray], classified first by {!val-observability}:
    - [Stored]: its device buffer is transferred;
    - [Host_init]: a private copy of its host initialization data;
    - [Recomputable]: it is recomputed (gh-ocannl-777). A throwaway routine copying the node into a
      fresh materialized node is compiled from this context, so its lowering inlines the node's
      stored computation; it is run, the copy transferred, and its context released (with its ledger
      records), so the context's buffers, frontier and placements are as they were. A release that
      fails before freeing raises from the read, and the next recompute retries it. Every such read
      compiles: no routine is cached ({!to_host_all} shares one routine across nodes). The value is
      recompute-at-read (gh-617): the stored computation evaluated over its leaves as they are now,
      which differs from the value the producing routine computed if a leaf was written since. The
      array has the node's layout; a padded node's fringe holds its committed padding value. The
      recompute's compile and run keep their own checks: a leaf no routine of the lineage wrote is
      refused by {!run}, and such a failure propagates, as does any failure after a [Recomputable]
      answer.
    - any other answer: {!Utils.User_error} with {!explain_observability}'s reason (a node whose
      buffer the liveness planner aliased; a [Local] node, including its placement provenance and
      whether raising a heuristic cap could keep it virtual instead; a node not present in the
      context; an [\@|] slice view, whose parent is read instead).

    Refuses a {!release}d context with {!Utils.User_error}, as do {!from_host}, {!copy} (either
    side) and the accessors built on them; and, before forcing anything of the node, a node the
    frontend discarded (a [Tensor.rewind_to_last_closure] stale handle; gh-ocannl-1301,
    gh-ocannl-1505), as do the same entry points. *)

val to_host_all : t -> Ir.Tnode.t list -> Ir.Ndarray.t list
(** {!to_host} of each node, in order, with every [Recomputable] one recomputed by a single
    throwaway routine -- one copy per node, each inlining that node's stored computation over the
    leaves as they are now -- so reading [n] virtual nodes compiles once, not [n] times
    (gh-ocannl-1737; [Tensor.print_tree] reads a tree this way). The values, the layouts and the
    context left behind are those of the separate reads. Every node is classified before anything is
    read or compiled, and the first one (in list order) that {!to_host} would refuse raises that
    refusal. A failure of the shared recompute propagates, as in {!to_host}. A node listed twice is
    read once: both positions hold the same array. *)

val from_host : t -> Ir.Tnode.t -> Ir.Ndarray.t -> t
(** Uploads the host buffer into the node's device buffer (allocating it if needed) and returns a
    context in which the node is marked initialized and this explicit write supersedes any compiled
    reader/writer frontier entry for the node. Raises if this lineage placed the node [Local]: no
    routine reads the uploaded buffer.

    Also raises {!Utils.User_error}, naming the node and the routine, if a routine of this lineage
    carries the node's forward code as a fetch (gh-ocannl-1959): a run of that routine fetches the
    node again, silently undoing the write, as in {!compile}'s refusal. That covers a literal at
    most [limit_constant_fill_size] values long even where lowering moved its fetch to link time:
    its values are declared constant, so an inlined or hoisted read never sees a write. Marked
    ndarray literals and default [Operation.init] tensors are also refused before compilation and
    above that limit (gh-ocannl-2021): hoisted packing reads their registered values, independent of
    a fetch. The remedy is the same: a node the host writes is built data-backed, with
    [Operation.init ~mutable_:true] or [Train.host_scalar], with [TDSL.wrap] or [TDSL.rebatch] for
    ndarray data, or is a parameter. For other fetch-defined nodes, only a write after the forward
    is compiled is refused: one from a context that does not descend from the forward's routine is a
    sibling's, or a seed, which a routine reading the node runs on until the forward first runs.
    This host-write rule does not govern {!copy}, which moves a node's value between contexts rather
    than a value of the host's, and has its own rule for fetch-defined nodes. *)

val get_values : t -> Ir.Tnode.t -> float array
(** Retrieves all (unpadded) values of the node via an on-demand device-to-host transfer. The host
    side of the read allocates the result array and a constant number of heap words more
    ({!Ir.Ndarray.retrieve_flat_values}). *)

val set_values : ?persist:bool -> t -> Ir.Tnode.t -> float array -> t
(** Sets all (unpadded) values of the node via an on-demand host-to-device transfer, returning a
    context in which the node is marked initialized. Refuses what {!from_host} refuses, with or
    without [~persist].

    [~persist:true] (gh-ocannl-2155; default [false]) means the value to last, as an optimizer step
    does (gh-ocannl-2027): from then on {!run} refuses, before launch, every routine of the lineage
    whose forward code re-establishes the node's buffer without reading it -- compiled before the
    write or after -- instead of letting it silently overwrite the seed. Nothing else is refused: a
    routine reading the node, or building on it, runs. Like any write from outside a run, it resets
    the buffer's gradient accumulation (gh-ocannl-1781) and supersedes its compiled access history.
    The protection is the buffer's, and lasts until a non-persisting write from outside a run
    replaces the value: [set_values] without [~persist:true], {!from_host}, {!set_value} or {!copy}
    -- and so a checkpoint restore, which uploads through {!from_host} and carries no such intent --
    or the buffer is released. A later persisting write keeps it, and a run of a routine persisting
    the node (an optimizer step on the seed) takes it over. A routine's run never clears it,
    whatever it writes. {!save_accumulation_history}'s restorer restores it. Only this entry point
    takes the flag. *)

val get_value : t -> Ir.Tnode.t -> int array -> float
(** Retrieves a single value at the given index via an on-demand device-to-host transfer. *)

val set_value : t -> Ir.Tnode.t -> int array -> float -> t
(** Sets a single value at the given index, preserving the other elements. Returns a context in
    which the node is marked initialized. Refuses what {!from_host} refuses. *)

val points_1d : ?from_axis:int -> xdim:int -> t -> Ir.Tnode.t -> float array
(** Like {!get_values} but extracts a 1d slice of points for plotting. *)

val points_2d : ?from_axis:int -> xdim:int -> ydim:int -> t -> Ir.Tnode.t -> (float * float) array
(** Like {!get_values} but extracts a 2d slice of points for plotting. *)

(** {2 Node tracking operations} *)

val is_initialized : t -> Ir.Tnode.t -> bool
(** Check if a node is initialized. *)

(** {2 Debug operations} *)

val backend_name : t -> string
(** Get the name of the backend. *)

val ordinal : t -> int
(** The backend's device ordinal this context runs on -- what {!cuda}/{!hip}/{!metal} was given.
    This is NOT {!Ir.Backend_intf.device.device_id}, which counts device instances process-globally
    across all backends; two contexts on different backends share ordinal 0. *)

val buffer_location : t -> Ir.Tnode.t -> (int * int) option
(** The [(pool_id, byte offset)] of the node's buffer in the context, or [None] when the context
    holds no buffer for it. Pool ids count per device across contexts, so compare two contexts'
    layouts by each pool's rank among the pools a context uses, not by the raw id (gh-ocannl-2051).
*)

val get_used_memory : t -> int
(** (An upper bound of) the memory used for arrays on the context's device, in bytes. Device-wide:
    covers all contexts sharing the device. Useful for asserting the footprint effect of the
    liveness memory planner (config [buffer_aliasing], gh-ocannl-489).

    A CURRENT gauge, so it answers "what is held now" and not "what did this cost": on [metal] and
    [cc] the bytes come back from a GC finalizer, so a reading taken after some work has finished
    depends on when a collection happened to run. For the footprint of a window of work, bracket it
    with {!Ir.Alloc_census.reset_peak} and read [peak_pool_bytes] — a high-water counter raised at
    the shared allocator seam and never lowered by a free, hence backend-uniform (gh-ocannl-1006).
*)

val get_free_and_total_memory : t -> (int * int) option
(** The driver's [(free, total)] bytes of the context's device, read now, or [None] where the
    backend has no such reading (cc, multidev_cc, metal). Unlike {!get_used_memory} it is
    device-global: it also counts other processes, the driver's own allocations (contexts, loaded
    code, kernel local memory, instantiated graphs), and moves in allocation granules -- which is
    what makes it the instrument for memory OCANNL's pool tables do not see (gh-ocannl-1424). *)

type link_delta = Ir.Backend_intf.link_delta = {
  ld_working_bytes : int;
  ld_constant_bytes : int;
  ld_pools : int;
  ld_liveness_planned : bool;
}
[@@deriving sexp_of, equal]
(** {!type:Ir.Backend_intf.link_delta}, restated with its fields so the [ld_*] labels are
    [Context]'s own: a caller of {!val:link_delta} reads, builds and matches the record without
    naming [Ir.Backend_intf] (e.g. [d.Context.ld_working_bytes]). A bare abbreviation would drop
    those labels; keeping them outweighs de-duplicating the field list (gh-ocannl-2828). [equal] is
    derived here, not at the definition, because only [Context]'s callers compare these records.
    {!type:link_floor} is restated the same way. *)

val link_delta :
  ?name:string ->
  ?as_written:bool ->
  t ->
  Ir.Low_level.optimized ->
  Ir.Low_level.optimized list ->
  link_delta
(** gh-ocannl-1493: [link_delta ctx lowered segments] is the device allocation linking a {!compile}
    from [ctx] would make, where the compile's [lowered_transform] received [lowered] and returned
    [segments] -- [lowered] is the lowering as a transform receives it (zeros already sunk),
    [segments] the kernel list (pass [[ lowered ]] for the unscheduled form). The delta, not the
    routine's footprint: nodes [ctx] already holds and constants the device already caches are left
    out, exactly as the link's own allocator leaves them out, by the same plan. Link-free and
    hermetic: no codegen, no allocation, no pool id minted, and no effect on [lowered], [segments]
    or [ctx] (placement forcing and store fold-back run on copies). Pass [~as_written:true] for a
    lowering made by {!lowering_as_written}, whose zeros are compiled as written.

    It predicts the bytes the link REQUESTS, pool by pool; the driver's page rounding, and memory
    the driver allocates for itself (loaded code, kernel local memory), come on top. Contrast
    [Memory_budget.footprint], the whole routine's default-schedule footprint, context-free. *)

val probe_link_delta :
  ?name:string ->
  ?as_written:bool ->
  t ->
  Ir.Low_level.optimized ->
  Ir.Low_level.optimized list ->
  link_delta
(** gh-ocannl-1493: {!val-link_delta}, then a trial allocation of exactly the pools it planned, in
    the order and through the seam the link allocates them (the {!Ir.Alloc_census} records them and
    [Resource_fault_injection.Delta_pool_allocated] fires per pool), all freed again before
    returning, on every path. No memset, upload, constant-cache insert, codegen or link. A device
    that would refuse the link's allocation refuses this one alike, raising
    {!Ir.Schedule_outcome.Device_memory_exhausted} -- the driver's own verdict, which no comparison
    with {!get_free_and_total_memory} reproduces on a unified-memory part. Raises [Invalid_argument]
    on a backend that cannot free a pool. *)

type link_floor = Ir.Backend_intf.link_floor = {
  lf_working_bytes : int;
  lf_constant_bytes : int;
  lf_pools : int;
  lf_off_device_bytes : int;
  lf_replaceable_bytes : int;
  lf_overlap_bytes : int;
}
[@@deriving sexp_of, equal]

val link_floor :
  ?name:string ->
  ?as_written:bool ->
  ?domain:Ir.Backend_intf.link_floor_domain ->
  t ->
  Ir.Low_level.optimized ->
  link_floor
(** gh-ocannl-1554: a floor under {!val-link_delta} for EVERY schedule of [lowered] (the lowering as
    a [lowered_transform] receives it) compiled from [ctx]: the bytes any candidate, cache replay or
    untuned compile of it must allocate on the device, where {!val-link_delta} of the unscheduled
    form bounds none of them from below under [buffer_aliasing] (one kernel overlaps nothing a
    fissioned schedule can) or on-chip fusion (a shared epilogue placement keeps its target off the
    device). Raw node bytes over the nodes of the delta the lowering's code touches, leaving out
    what some schedule can keep off the device ({!field-lf_off_device_bytes}) or replace by a packed
    tile ({!field-lf_replaceable_bytes}), and under the liveness planner counting the nodes no
    kernel sequence can overlap plus a certified clique of overlap-eligible nodes of each precision
    class ({!field-lf_overlap_bytes} is what that leaves out). The default [Every_schedule] includes
    explicit shared placements. [Seeded_search] additionally charges targets for which no GPU tile
    can be seeded at the routine’s operand precisions. Use this only for generated schedules.
    Link-free and hermetic, like {!val-link_delta}. *)

val lowered_transform_input : Ir.Low_level.optimized -> Ir.Low_level.optimized
(** The form of a {!lowered_for_decisions} lowering that a compile hands its [lowered_transform]:
    the compile's preparation before scheduling (zeros sunk under [buffer_aliasing]), which moves
    statements and so fission boundaries. A decision-only reader that runs a compile's transform on
    a hermetic lowering applies it first, to see what the compile's transform would
    ([Autotune.model_pick], gh-ocannl-1780; the placement pre-search's leaves, gh-ocannl-1878). *)

val probe_link_floor :
  ?name:string ->
  ?as_written:bool ->
  ?domain:Ir.Backend_intf.link_floor_domain ->
  t ->
  Ir.Low_level.optimized ->
  link_floor
(** gh-ocannl-1554: {!val-link_floor}, then a trial allocation of its pools -- each group's bytes in
    one request, cut only at the per-pool cap -- through the seam the link allocates through
    (census, [Resource_fault_injection.Delta_pool_allocated] per pool), all freed again before
    returning, on every path. Its refusal, {!Ir.Schedule_outcome.Device_memory_exhausted}, answers
    for every schedule under a page-granular allocator that admits by the total of page-rounded
    requests -- the floor's requests round to no more than any candidate's pools -- and not against
    a contiguous-block or fragmentation limit. Raises [Invalid_argument] on a backend that cannot
    free a pool. *)

val global_debug_info : t -> Sexp.t
(** The context's backend's process-wide debug information ([Sexp.message]-shaped, backend-specific:
    e.g. the CUDA and HIP backends' [live_streams] and [live_graph_execs]). *)

type merge_slab_state = { has_slab : bool; has_location : bool; capacity : int; has_writer : bool }
[@@deriving sexp_of, equal]

val merge_slab_state : t -> merge_slab_state
(** Inspects the four ownership claims of the context's device's reserved merge slab: private table
    claim, published location, recorded byte capacity, and active writer marker. *)

val release : t -> unit
(** Eagerly frees the device buffers this context owns — the pools holding nodes it allocated that
    its parent does not have, and that are not per-device constants. Idempotent (a second call is a
    no-op), and safe to call on a context derived from a still-live parent. Compile siblings own
    separate working pools; upload siblings reference-count their shared pools, freeing each after
    its last sibling releases it. A linear chain of uploads supersedes its intermediate values:
    release its latest value, after releasing any compiled descendants. Releasing it also retires
    the merge-buffer consumers compiled into the chain before the uploads, so they no longer block a
    refill of the merge buffer; an upload fork keeps them pending until every leaf holding their
    buffers is released (gh-ocannl-1203). It also retires the ledger's written records (see
    {!buffer_written}) for every location it gives up -- each pool it frees, and each upload-arena
    tail it trims, which a surviving sibling's next upload reuses at the same location -- so a
    reused buffer never inherits a value nobody wrote there (gh-ocannl-1738); records of buffers a
    sibling still holds stay.

    {b Ownership discipline}: release leaves, not interior nodes. A context compiled {e from} this
    one inherits its buffer locations while keeping it as their backend parent, so releasing an
    ancestor frees pools the descendant still binds. This is the pre-existing contract of the
    underlying {!Backends.finalize}. Upload siblings retain their shared pools independently;
    descendants made by compile or decision recording require their ancestor to remain live (a
    transfer creates no lifecycle child: see {!copy}). {!Autotune.tune} releases only leaf siblings
    of one search context.

    A context whose buffers were released is a dead handle: {!compile}, {!run}, {!sync}, the
    transfers and the [decide_*] recorders refuse it with {!Utils.User_error} naming the context
    (gh-ocannl-1329), by the release flag it shares with exactly the values that share its pools (a
    linear upload chain). A compile sibling or an upload fork has its own flag and keeps working.
    The same entry points refuse a context one of whose lifecycle ancestors was released
    (gh-ocannl-1462), naming how many levels up: detecting the misuse does not retain or resurrect
    the freed pools, so the descendant cannot be used for buffers again, but [release] itself still
    accepts it, so it can free its own. An upload fork's lifecycle ancestors are those of the value
    it forked, not that value, so a fork outliving the chain it forked from is not refused. A
    descendant of an earlier value of a released linear upload chain is refused even when an upload
    fork still holds that value's pools, as that value itself is. Nothing in the context is
    invalidated for {e reading metadata} (placements, names, the ledger, the backend's static
    queries), only for touching buffers. The check walks the lifecycle chain, one atomic read per
    ancestor.

    Constants ({!Ir.Backend_intf.device.constant_buffer_cache} entries) outlive the context that
    allocated them and are shared: a root's own with its compile siblings and descendants
    (gh-ocannl-1654), a host literal with every root on the device. Each constant pool is freed, and
    its cache entries dropped, by the release of the last release unit binding it, whatever its root
    (gh-ocannl-1762) -- so a loop that builds a fresh graph per step and releases what it ran holds
    memory flat, and a dropped literal's node, and through {!Ir.Host_inits} its host array, can be
    collected. A unit nobody releases keeps its constant pools, as it keeps its working ones.
    Constants are bump-packed, so one live binder of any entry keeps the whole pool.

    It frees no ancestor of its own accord, with one exception: the ancestors a wrapper minted on
    the caller's behalf and handed to the release unit of the context it returns
    ({!adopt_ancestor}), such as the initialization context of [Train.forward_once], are released
    after the unit's own buffers, by the release of the last release unit holding them (the unit, or
    the last of its upload forks). A [release] that fails releasing one of them is resumed by the
    next [release] of a value of the unit.

    This exists because releasing is otherwise not something a finalizer can be relied on to do
    (gh-ocannl-550): the backends' pool tables hold a strong reference to every slab they allocated,
    so device memory is invisible to the OCaml GC and a process under no host-heap pressure never
    reclaims it. Callers that know an exact lifetime should say so — [Autotune.tune] does, per
    candidate. Everyone else can keep ignoring this: nothing regresses by not calling it, the
    process just holds more device memory. *)

val same_release_unit : t -> t -> bool
(** Whether the two values share a release unit: the same pools and release flag, as the values of a
    linear upload chain do, or a context and what {!run} returned from it. *)

val is_lifecycle_ancestor : t -> ancestor:t -> bool
(** Whether [ancestor]'s release unit is on [t]'s lifecycle chain: a context [t] was compiled or
    decided from, directly or not. A context is not its own ancestor. *)

val adopt_ancestor : t -> ancestor:t -> unit
(** [adopt_ancestor ctx ~ancestor] makes [ctx]'s release unit responsible for [ancestor]: a
    lifecycle ancestor of [ctx] (a context it was compiled or decided from, directly or not) that a
    wrapper minted on its caller's behalf and does not return, so that no caller could release it
    (gh-ocannl-1762). {!release} of any value of the unit -- [ctx], what {!run} returns from it, a
    linear upload continuing it -- then releases [ancestor] after the unit's own buffers, once no
    release unit holds it: an upload fork of the unit binds [ancestor]'s buffers too and holds it as
    well, while a context compiled from the unit does not (release leaves first). Several ancestors
    are released deepest first. Use it only for a context nobody else holds or derives from:
    releasing it frees the pools every descendant of it binds. [Train.run_once], [Train.to_routine],
    [Train.tune_placements] and {!Autotune.model_default} adopt the contexts they mint on the path
    to what they return, and release the others. Raises [Invalid_argument] if [ancestor] is not on
    [ctx]'s lifecycle chain, and refuses a {!release}d [ctx] like {!compile}. *)

val add_release_hook : t -> (unit -> unit) -> unit
(** [add_release_hook ctx hook] registers [hook] on [ctx]'s release unit (gh-ocannl-2807): it runs
    once, after pool cleanup commits in the first {!release} of a value of that unit (one
    {!same_release_unit} holds for with [ctx]). The release of a sibling upload fork never runs it,
    first or repeated, and neither does that of an upload fork taken from the unit after the
    registration: a fork starts with none. A [hook] that raises stays with its unit, and only a
    later {!release} of a value of that unit retries it; so [hook] must be idempotent, since one
    that acts and then raises acts again. Hooks run serialized by
    {!Ir.Backend_intf.release_hooks.hooks_mutex}, which the whole upload lineage (a linear upload
    chain and its upload forks, gh-ocannl-2547) shares, so [hook] must not re-enter {!release} or
    {!add_release_hook} on any context of that lineage (including a surviving upload fork). Refuses
    a {!release}d or finalizing [ctx] like {!adopt_ancestor}. *)

val placements : t -> Ir.Tnode.Placements.open_
(** The context's compilation lineage's memory-mode resolution
    (docs/design/context-scoped-memory-modes.md): which nodes this lineage decided to inline
    ([Virtual]), keep as routine-scoped scratch ([Local]), or give a device buffer ([On_device]).
    Reads are side-effect free; chiefly for tests and diagnostics. *)

val inherits_computation : t -> Ir.Tnode.t -> bool
(** Whether an earlier routine of the context's compilation lineage stored a computation for the
    node (gh-ocannl-1274): a later compile that reads or updates it replays that inherited prefix,
    which the routine's own code does not show. Side-effect free. *)

val stored_components : t -> Ir.Tnode.t -> int
(** How many components the lineage's stored template for the node holds: what a later read of it
    replays, one component per stored setter (gh-ocannl-1653). [0] when none is stored. A
    diagnostic; side-effect free. *)

val stored_component_total : t -> int
(** {!stored_components} summed over every node of the lineage's computations table. A diagnostic
    (gh-ocannl-1653); side-effect free. *)

val decide_materialized : t -> Ir.Tnode.t list -> t
(** A child context whose compilation lineage additionally decides [On_device] placement for the
    given nodes: subsequent compiles from the returned context materialize them. This is the
    functional, context-scoped counterpart of strengthening tnode-level intent
    ([Train.set_materialized]) — the nodes' declared intent is untouched and the argument context
    (with its other descendants) is unaffected, so a default-placement sibling and a materialize-all
    sibling can coexist (e.g. the placement-A/B arms of [Train.tune_placements]). Nodes the lineage
    or intent already constrains away from plain materialization ([Virtual], [Local], or constant)
    are skipped. *)

val decide_inline : t -> Ir.Tnode.t list -> t
(** A child context whose compilation lineage additionally prefers the given nodes inline (gh-555):
    subsequent compiles exempt them from the heuristic virtualization caps ([virtualize_max_visits],
    [virtualize_max_inline_reduction], [virtualize_max_inline_fanin]) — the caps are priors of the
    default placement policy, not legality. Legality still applies: a preferred node the virtualizer
    rejects (escaping symbols, non-injective producer indices, opaque effects, ...) materializes as
    before, and the observability pessimizations (read-only, read-before-write) are unaffected. The
    preference steers placements the lineage has {e not yet decided}: a node already materialized by
    an earlier compile in this lineage keeps that decision (decisions are final within a lineage —
    compiled routines depend on them), so apply the preference to a pre-compile sibling of the
    routines that set the node, as [Train.tune_placements] does. Together with
    {!decide_materialized} this spans the per-node inlining decision vector: [Inline] here,
    [Materialize] there, the default heuristics elsewhere. Hermetic like {!decide_materialized}: the
    argument context and its other descendants are unaffected. *)

val decide_footprint : t -> Ir.Tnode.t list -> t
(** A child context whose compilation lineage additionally prefers the given nodes footprint-scoped
    (gh-ocannl-616), the middle of the placement lattice between {!decide_inline} and
    {!decide_materialized}: subsequent compiles exempt them from the heuristic caps like an inline
    preference, and serve their reads from routine-private scratch shaped like each reader's
    iteration box, filled by a prologue instantiating the node's stored computation over that box
    right after the producer's last write — the snapshot its materialized buffer would have held;
    ahead of the reader for a node an earlier routine left virtual — an [n]-sized scratch and [n]
    instantiations for a diagonal reader of an [n×n] node, against [n×n] of either for a full
    materialization or for recompute at [n] repeated read sites. The default policy lands a node
    there by itself when a cap would materialize it and the footprint form is strictly smaller; the
    preference asks for it regardless. Per read site, not a placement: a read the virtualizer cannot
    serve that way (a guarded read, a read in a shared loop or inside another candidate's template)
    is inlined instead, legality rejections still materialize, and the node stays [Virtual] in the
    lineage with its stored computation. Exclusive with {!decide_inline} per node — each withdraws
    the other's preference, so the later request wins. Honored only under
    [virtualize_footprint_materialization]; same hermeticity and same pre-compile-sibling rule as
    {!decide_inline}. *)

val decide_reading : t -> Ir.Low_level.reading -> Ir.Tnode.t list -> t
(** Dispatches a reading to its decision: [`Materialize] to {!decide_materialized}, [`Inline] to
    {!decide_inline}, [`Footprint] to {!decide_footprint} — how a flip of an
    {!Ir.Low_level.flip_candidate} is applied. *)

val decide_readings :
  ?skip_empty:bool -> t -> Ir.Tnode.t list * Ir.Tnode.t list * Ir.Tnode.t list -> t
(** Applies a whole decision vector in the [(materialized, inline, footprint)] form
    {!Ir.Low_level.partition_readings} produces and {!lowered_for_decisions} takes, recording the
    three in one child context, in the order [`Materialize], [`Inline], [`Footprint], so a wrapper
    that minted it holds the whole decision by adopting that one ({!adopt_ancestor},
    gh-ocannl-1859). With [skip_empty] (the default) an all-empty vector returns the context itself;
    without it, it still derives a child: the two differ only in context identity, not in the
    decisions recorded. *)
