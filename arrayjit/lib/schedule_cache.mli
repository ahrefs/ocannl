(** {1 Process-independent schedule identities and the schedule disk cache}

    Support for persisting and replaying {!Schedule.schedule} values (the autotune companion of
    docs/design/schedule-ir-optops.md). Schedules embed {!Indexing.type-symbol}s and {!Tnode.t}s
    whose identities are process-local (global counters), so a schedule value is only meaningful
    against the one lowering it was built for — and every backend [compile] lowers afresh. This
    module gives both a {e canonical}, structural identity:

    - loop symbols are numbered by the preorder position of their binding [For_loop] in the
      optimized code ([Base]),
    - static-index symbols by their position in the [static_indices] list ([Static]) — they occur
      free in the code, so the traversal cannot discover them and they are pre-seeded,
    - symbols minted by schedule ops themselves (e.g. [Split]'s fresh loops) by the index of the op
      that mints them ([Minted]) — replay re-mints them through the {!Schedule} builders,
    - tensor nodes by first occurrence in the same traversal.

    The same traversal renders the code into a canonical string and digests it. The digest is the
    safety guarantee: a schedule saved against a digest is only ever replayed onto code with an
    equal digest, which makes the canonical numbering total and unambiguous by construction —
    nondeterministic lowering degrades to cache misses, never to a schedule applied to the wrong
    loop.

    Schedule identity pins numerics (gh-ocannl-484): ops holding the reduction-reassociation license
    ([Split_reduce] — whose fixed combine tree is a function of [num_blocks] — [Swap] and
    [Vectorized] retypes over accumulations, [Tensorize]) make the computed values a function of the
    schedule. Replaying a cached schedule reproduces results bitwise; retuning, clearing the cache,
    or a digest change may select a different schedule and change low-order bits of reduction
    results. *)

open Base

(** Which fresh symbol of a schedule op a [Minted] reference names. *)
type mint_role =
  | Split_outer
  | Split_inner
  | Expand_axis of int  (** The [i]-th fresh symbol of an [Expand_zero]. *)
  | Tensorize_lane
  | Partition_seg of int  (** The [i]-th segment symbol of a [Partition]. *)
  | Split_reduce_block
  | Split_reduce_inner
  | Split_reduce_combine of int  (** The [i]-th combine symbol of a [Split_reduce]. *)
  | Fold_mma_lane
  | Fold_mma_block
  | Coalesce_merged
[@@deriving sexp, compare, equal]

(** A process-independent name for a symbol occurring in a schedule. [Base i] is the [i]-th
    [For_loop] binder in preorder of the optimized code the schedule applies to; [Static k] the
    [k]-th static index; [Minted (op, role)] the fresh symbol in [role] of the [op]-th (0-based) op
    of the same saved schedule. *)
type sym_ref = Base of int | Static of int | Minted of int * mint_role
[@@deriving sexp, compare, equal]

(** {!Schedule.optop} with symbols replaced by {!sym_ref}s and tensor nodes by their canonical
    first-occurrence index. *)
type saved_optop =
  | Split of {
      axis : sym_ref;
      factor : int;
      outer : Low_level.axis_type;
      inner : Low_level.axis_type;
    }
  | Swap of { outer : sym_ref; inner : sym_ref }
  | Retype of { axis : sym_ref; ty : Low_level.axis_type }
  | Unroll of { axis : sym_ref; materialize : bool }
  | Partition of { axis : sym_ref; breakpoints : int list }
  | Pad of { axis : sym_ref; to_multiple_of : int }
  | Coalesce of { outer : sym_ref; inner : sym_ref }
  | Stage of {
      source : int;
      tile_loops : sym_ref list;
      shared : bool;
      cooperative : int option;
      hoisted : bool;
      swizzle : Low_level.swizzle_kind option; [@sexp.option]
          (** Serialized only when set ([@sexp.option]), so pre-swizzle cache files parse. *)
      pad_stride : int option; [@sexp.option]
          (** Likewise omitted when unset, so pre-gh-481 cache files parse. *)
      pipeline_depth : int option; [@sexp.option]
          (** [None] encodes depth 1 and is omitted, so pre-gh-487 cache files parse. *)
      tile_prec : Ops.prec option; [@sexp.option]
          (** The staged tile's storage precision override (gh-ocannl-575); omitted when unset, so
              pre-gh-575 cache files parse. *)
    }
  | Privatize of { target : int; over : sym_ref; acc_prec : Ops.prec }
      (** [acc_prec] is REQUIRED, unlike the optional fields above, and that is the schedule-cache
          generation bump of gh-ocannl-1116: an entry saved before it minted its accumulator tile at
          storage precision and was timed under that narrowing rendering, so there is no default to
          parse it into. Such an entry fails to decode and its lookup misses, so the routine
          re-tunes; entries carrying no [Privatize] stay valid. *)
  | Expand_zero of { tn : int }
  | Tensorize of {
      i : sym_ref;
      j : sym_ref;
      k : sym_ref;
      simd_width : int;
      tile : Register_tile.t option; [@sexp.option]
          (** The requested C-tile geometry (gh-ocannl-619); omitted when the renderer chooses, so
              pre-geometry entries stay readable without an [entry_version] bump. *)
    }
  | Fuse_epilogue of { target : int; shared : bool }
  | Split_reduce of { axis : sym_ref; target : int; num_blocks : int }
  | Fold_mma of { query : sym_ref; width : int }
[@@deriving sexp, compare, equal]

type saved_schedule = saved_optop list [@@deriving sexp, compare, equal]

type canonical
(** The canonical identity of one [Low_level.optimized] value: the digest, the loop-binder and
    static-symbol numbering, and the tensor-node numbering. *)

val canonicalize :
  ?static_indices:Indexing.static_symbol list ->
  ?with_placements:bool ->
  Low_level.optimized ->
  canonical
(** Walks the optimized code once in preorder, numbering [For_loop] binders, first-occurrence tensor
    nodes (their dims, precision, hoisted-packing eligibility [Schedule.hoistable_constant] —
    schedule validity depends on operand constancy, gh-ocannl-470 — and placement class — all enter
    the digest), and rendering the canonical form. The placement class is what the compile's seal
    decides for the node ({!Tnode.Placements.seal_node}), so two spellings of one layout share a
    digest and a [stack_threshold_in_bytes] that moves a node changes it: identical code over
    [Local] scratch vs an [On_device] buffer generates different kernels. An on-device node is also
    marked when a schedule could still move it to workgroup memory, and when the liveness planner
    could alias its buffer ([buffer_aliasing]), since both change the kernel; a [Local] one when an
    earlier routine committed it, since fission can no longer promote it. Nothing is settled in the
    argument. The nodes of the store that the code never names and the seal stores somewhere are
    listed by content, unnumbered, since the renderer declares them and the hardware gate counts
    them. [with_placements = false] omits the placement classes and that list, giving the
    {e structural} identity: byte-identical segments can be placed differently across compilation
    lineages, so per-segment schedule matching in fissioned replays keys on structure only. The
    binder/tensor-node numbering is identical either way. [static_indices] must be the same list the
    code was lowered with ({!Indexing.bound_symbols} of the compile's bindings). *)

(** {2 The final identity}

    A cache key is computed before the winner is known, and a winner's fission can promote scratch
    to the device: which nodes, and so which buffers the liveness planner may then alias, depends on
    where it cuts. Two programs with one key can end in different kernels, and the key does not
    predict it ([docs/design/gh-ocannl-1000.md] §4). An entry records instead what its winner's
    schedule made of the program. Both a cache replay and the shipment of a fresh search's winner
    check the recompiled kernels against the measured ones before linking. *)

type final_identity = private
  | Recorded of string list  (** One digest per shipped kernel, in launch order. *)
  | Unrecorded
      (** Only {!unrecorded} makes it: an entry written for a schedule nobody has compiled. No
          replay accepts it. *)
[@@deriving sexp, equal]

val final_identity :
  static_indices:Indexing.static_symbol list -> Low_level.sealed_routine list -> final_identity
(** The identity of a compiled routine's kernels, read off the segments the backend recorded for
    code generation ([Context.code_segments]): their code, where the compile's one seal put each
    node, and which of them the liveness planner registered as alias candidates, so that their
    pointers drop [restrict]. It decides nothing itself. Marks of {!canonicalize} that say what a
    schedule could still do are left out, so lineages that seal the same layout agree. *)

val unrecorded : final_identity
(** For an entry written by hand: by a test, or by the splice-segments A/B until its hybrid is
    compiled (gh-ocannl-1277). *)

val check_final_identity :
  recorded:final_identity -> found:final_identity -> (unit, Schedule_outcome.cause) Result.t
(** [recorded] comes from the timed winner or a cache entry. Returns [Error] if the recompiled
    kernels differ or either identity is {!Unrecorded}, each with its own detail. *)

val lineage_tag : Tnode.Placements.open_ -> Low_level.optimize_ctx -> Tnode.t -> string
(** What one compilation lineage brings to a node's placement decision, as {!canonicalize_source}
    renders it for its own [lineage]: the node's effective placement (including required backing
    storage for slice aliases resolved before specialization, a prior decision, or the declared
    intent {!Tnode.Placements.get} falls back to), what an undecided one would be sealed as, whether
    that placement is a heuristic cap's — flippable back by [Context.decide_inline], where the same
    mode imposed by legality or intent is not, so two lineages agreeing on the mode can still pose
    different refinement surfaces — and the inline / footprint preferences recorded in the lineage's
    [optimize_ctx]. Exposed so a caller can tag a further lineage that shapes its decision through
    [node_tag]: [Train.tune_placements] tags the timing context's, whose lineage the arms are
    measured in. *)

val canonicalize_source :
  ?static_indices:Indexing.static_symbol list ->
  ?node_tag:(Tnode.t -> string) ->
  lineage:Tnode.Placements.open_ ->
  Low_level.optimized ->
  canonical
(** The identity of the placement {e decision problem} the lowering answered (gh-ocannl-786): the
    same walk as {!canonicalize}, over the raw program the specialization was decided over
    ({!Ir.Low_level.routine_over.source}) rather than the decided code, with each node tagged by
    what the lineage brought to the decision ({!lineage_tag}: effective placement, cap flippability,
    and the inline / footprint preferences of [opt]'s [optimize_ctx]). [lineage] is the placements
    of the CONTEXT the lowering was decided from ([Context.placements]) — [opt]'s own table holds
    this specialization's decisions too, which are exactly what a decision recorded against this
    identity is. Every node the raw code sets or reads is numbered, so a decision can address a node
    the default policy inlines away from the decided code; {!tn_of_ref} resolves the number back.
    [node_tag] adds what the caller's own decision space distinguishes per node — for
    [Train.tune_placements], whether the node is in the loss's embedded set arm B materializes,
    since two calls over one computation with different losses pose different problems. Used as the
    key of the placement-decision store. *)

val canonicalize_code :
  ?static_indices:Indexing.static_symbol list ->
  node_tag:(Tnode.t -> string) ->
  Low_level.t ->
  canonical
(** The same walk over an arbitrary code fragment, each first-occurrence node rendered with its
    dims, precision, hoisted-packing eligibility and [node_tag] — no placement class of its own and
    no companion sections, since a fragment carries neither an [optimize_ctx] nor codegen
    companions. Fresh-name normalization makes two fragments over different nodes, loop binders and
    scopes equal exactly when they are isomorphic and the tags agree. Used by the flip chain's
    structural-twin rule (gh-ocannl-1274) to render a flipped node's producer/consumer
    neighbourhood. *)

val digest : canonical -> string
(** Hex digest of the canonical rendering. Equal digests mean structurally identical code, hence
    interchangeable canonical numberings. *)

val complete : canonical -> bool
(** [false] when the code contains constructs the canonical rendering cannot capture
    ([Staged_compilation] closures, unbound symbols, a loop symbol bound by more than one loop --
    nested or sibling: a schedule's reference to it would be ambiguous). Incomplete canonical forms
    must not be used as {b disk}-cache keys (distinct programs could collide); within one process a
    schedule can still round-trip through {!to_saved}/{!of_saved} when all its references resolve. A
    multiply bound loop symbol has no canonical reference. *)

val incomplete_reason : canonical -> string option
(** Why {!complete} is [false] ([None] exactly when it is [true]): how many loop binders re-bind an
    already-bound symbol, how many symbol references are free, how many constructs are opaque,
    naming the first few re-bound symbols. For the diagnostic a caller prints when it declines the
    disk cache on that ground (gh-ocannl-1384: a silent decline hid that every padded conv was
    uncacheable). *)

val tn_of_ref : canonical -> int -> Tnode.t
(** The tensor node at a canonical index. On out-of-range raises
    [Schedule_outcome.Cause_at (Transform, Illegal_schedule { check = "Schedule_cache.tn_of_ref"; _
     })]: the index comes from a saved schedule or a recorded placement decision, so it is a stale
    or corrupt entry's refusal, not an invariant violation (gh-ocannl-1242). *)

(** {2 Symbol resolution registries}

    A [registry] resolves the symbols of a particular compile's code to [sym_ref]s: base and static
    symbols through its {!canonical}, schedule-minted symbols through entries recorded by
    {!to_saved} / {!of_saved}. Use it to translate loops of {e transformed} code (base code with a
    schedule prefix applied) into references a schedule extension can persist. *)

type registry

val base_registry : canonical -> registry
val resolve : registry -> Indexing.symbol -> sym_ref option
val resolve_tn : registry -> Tnode.t -> int option

val to_saved :
  registry -> Schedule.schedule -> (saved_schedule * registry, Schedule.refusal) Result.t
(** Serializes a schedule built against the registry's compile (e.g. by {!Schedule.default_gpu}),
    recording each op's minted symbols in the returned registry (op indices continue from the number
    of ops already recorded in the input registry, so extensions of replayed prefixes stay
    consistent). An unresolved symbol or tensor node returns
    [Error (Illegal_schedule { check = "Schedule_cache.to_saved"; _ })] naming the reference. Raises
    [Invalid_argument] if a malformed op mints the wrong number of symbols. *)

val of_saved :
  canonical -> saved_schedule -> (Schedule.schedule * registry, Schedule.refusal) Result.t
(** Replays a saved schedule against a (fresh) compile's canonical form: base and static references
    resolve through [canonical], minting ops go through the {!Schedule} builders and their fresh
    symbols are recorded for later references. A dangling reference (canonical mismatch — always
    guard with {!digest} equality first — or a corrupt entry) is
    [Error (Illegal_schedule { check = "Schedule_cache.of_saved"; _ })]
    ([check = "Schedule_cache.tn_of_ref"] for a tensor-node index, as {!tn_of_ref}): a typed
    refusal, so a cache replay declines into a re-search instead of ending [Autotune.tune] under
    strict failure classification (gh-ocannl-1242). Only these two lookups give an [Error]; an
    exception escapes to the caller's boundary, which judges it as any other (gh-ocannl-3027). *)

val with_decode_fault : (saved_optop -> unit) -> (unit -> 'a) -> 'a
(** Test seam, as {!Schedule.with_transform_fault}: runs the body with the fault called on each op
    {!of_saved} is about to decode on this domain; raising from it injects a decoder bug, which no
    input can trigger. The previous fault is restored on return or exception. *)

val minted_roles_of_op : canonical -> saved_optop -> mint_role list
(** The {!mint_role}s minted by a single saved op against [canonical], in the order {!of_saved} and
    {!to_saved} record them (empty for ops that mint no symbols). Shared with {!of_saved} and
    {!to_saved} so pre-replay validators read one source of truth rather than mirroring the table.
    For tensor-node-indexed ops ([Expand_zero], [Split_reduce]), resolves the node through
    {!tn_of_ref} to read its rank, raising the same typed [Illegal_schedule] refusal on an
    out-of-range index. *)

(** {2 The disk cache} *)

val numerics_tag : unit -> string
(** A filename-safe short digest of the current {!Ir.Numerics} policy ({!Ir.Numerics.get}, so it
    tracks {!Ir.Numerics.set_policy}). The policy is not a property of the code — it is consulted at
    codegen and by the autotune tile-shape choice — so it cannot enter {!digest}, yet a schedule
    tuned under one policy must never replay under another (gh-ocannl-568: a default-flags run
    replaying a tf32-tuned tensorized winner measured 5.9x slower than not tuning at all, its mma
    rendering degraded to the scalar fallback). Hence it enters {!resolve_regime}, {!cache_key} and
    {!entry}. *)

val codegen_tag :
  facts:Device_description.backend_facts ->
  limits:Device_description.hardware_limits ->
  capabilities:Device_description.codegen_capabilities ->
  unit ->
  string
(** A filename-safe short digest of the codegen environment (gh-ocannl-572): everything consulted
    when a kernel is {e rendered, compiled or dispatched}, which happens after the lowered code that
    {!digest} names — so, exactly like {!numerics_tag}, these are invisible to the digest while
    changing the kernel or what a timing measures, and a winner crowned under one such regime must
    not replay under another. Four layers: the process-wide gates (the index and pool-slot width
    [large_models], [buffer_aliasing]'s [restrict] suppression, and the {e effective}
    routine-logging predicate ([debug_log_from_routines] with [log_level > 1], not the raw flag nor
    [log_level] itself: with routine logging on, a verbosity change moves keys exactly when it
    crosses that threshold; on CUDA and HIP the backend's own tag below hashes
    {!Utils.with_runtime_debug}, the same threshold under [output_debug_files_in_build_directory]) —
    together with the settings that only matter once logging reaches the kernel
    ([prefer_backend_uniformity]'s logging spelling, the stream-log routing); the [limits] record's
    key projection ({!Ir.Device_description.limits_key}, gh-ocannl-1253), which describes the device
    candidates are generated, rendered and timed against, leaving out the fields only the untimed
    choosers read; and, inside it, the backend's own
    {!Ir.Device_description.hardware_limits.codegen_tag}; and the [capabilities] record, whose
    precision-resolution functions are tabulated over every precision and whose mma arm table over
    every storage triple and emission scope
    ({!Ir.Device_description.codegen_capabilities_fingerprint}), so what a numerics mode RESOLVES to
    on this backend — including which tensor-unit arm it selects — is identity by derivation rather
    than by a hand-named component (gh-ocannl-1117, gh-ocannl-1153). Pass the compiling context's
    [Context.codegen_capabilities]: a required argument, so no key-minting site can default to a
    resolution codegen does not use.

    Beyond the four layers, three regime markers enter the tag only away from the regime the keys
    predating them were minted under, so those keys are unchanged:
    - [zero-elision], on a backend whose [facts] bind a hardware grid
      ({!Ir.Device_description.binds_hardware_grid}) with [gpu_elide_covered_zeros] on: the elision
      rewrites a GPU routine's timed kernel list after its transform (gh-ocannl-1257); a CPU
      backend's kernels never depend on it.
    - [no-model-default-tensorize], on a backend that seeds its untuned default
      ([Ir.Device_description.backend_facts.seeds_untuned_default]) with [model_default_tensorize]
      off (gh-ocannl-1663).
    - [forced-tile-mma-decline], on any backend while the test-only forced decline
      ({!Utils.tile_mma_decline_forced}) holds: every tensorized candidate then renders as its
      scalar fallback (gh-ocannl-1308).

    Whether an entry stored before a marker existed still replays is {!entry_version}'s question,
    not the tag's. *)

type trajectory = {
  search_shape : string;
      (** The storing search's candidate-shaping inputs the key does not carry, rendered by
          [Autotune.tune]: every [Search_shaping] configuration key whose resolved value is not its
          default ([Utils.config_class_fingerprint]) and the arguments overriding the ones it reads.
          A trajectory is an equal-depth record only for a search that times the same candidates in
          the same order, so a replay under another shape reads it as absent. *)
  steps : (int * float) list;
}
[@@deriving sexp]
(** A search's timed record (gh-ocannl-1110), as a cache entry keeps it. *)

type saved_segment = {
  seg_kind : Schedule.segment_kind;
  seg_units : int;  (** The segment's length in units ({!Schedule.segmentation}). *)
  seg_digest : string;
      (** The {e pre-schedule} segment's structural canonical digest ([with_placements:false]): what
          a replay checks the segment it cut against before applying [seg_saved]. *)
  seg_saved : saved_schedule;
      (** The segment's schedule, resolved against that canonical form — [`Zeros] expansions and the
          empty schedule of a [`Solo] segment included, so replay derives none of them. *)
}
[@@deriving sexp]
(** One segment of a fissioned winner, in segment order (gh-ocannl-1164). *)

val save_segments :
  ?static_indices:Indexing.static_symbol list ->
  Schedule.segmentation ->
  ([ `Normal | `Zeros | `Solo ] * Low_level.optimized * Schedule.schedule * Low_level.optimized)
  list ->
  ((saved_segment * registry) list, Schedule.refusal) Result.t
(** The saved form of {!Schedule.fission_segmented}'s result, one segment per tuple: each tuple's
    pre-schedule segment canonicalized structurally, and its schedule saved against that form (the
    registry is for extending it). Propagates {!to_saved} refusals and invariant failures. Raises
    [Invalid_argument] also when the two lists differ in length. *)

val segmentation_of : saved_segment list -> Schedule.segmentation
(** The segmentation saved segments record: what a replay passes to {!Schedule.fission_replay}. *)

(** How the beam finals decided a crown (gh-ocannl-1635): defined here so that a cache entry can
    carry it (gh-ocannl-1725), and re-exported as [Autotune.finals_outcome], whose documentation
    owns its meaning. *)
type finals_outcome = Finals_not_run | Finals_kept | Finals_swapped | Finals_inconclusive
[@@deriving sexp, equal]

type finals_contender = {
  contender_label : string;  (** The label the contender was timed under in the search. *)
  contender_search_ms : float;  (** Its reading in the search, the one the beam ranked it by. *)
  contender_finals_ms : float option; [@sexp.option]
      (** The least of its admitted finals readings; [None] when none was admitted. *)
}
[@@deriving sexp, equal]
(** One beam-finals contender (gh-ocannl-1635), re-exported as [Autotune.finals_contender]. *)

type finals_record = {
  outcome : finals_outcome;
  contenders : finals_contender list;
  playoff_extra : bool; [@sexp.bool]
      (** The last contender used the composite playoff's extra place. Older searches had none. *)
}
[@@deriving sexp, equal]
(** A search's beam finals as its cache entry keeps them (gh-ocannl-1725): the outcome and the
    contenders, in the order [Autotune.report.finals] lists them. *)

type refusals = {
  refused : int;  (** Every refused window: the report's [timings_contended]. *)
  unbatched : int;  (** Of [refused], those whose queued calibration measured no batch. *)
  unreadable : int;  (** Of [refused], those whose clock reading was degenerate. *)
}
[@@deriving sexp]
(** A storing search's refused timing windows, by cause, as its report counted them
    (gh-ocannl-2797); the rest of [refused] is host contention. *)

type entry = {
  version : int;
  backend : string;
  numerics : string;
      (** {!numerics_tag} of the policy the search ran under; redundant with the key, which carries
          the same tag, so it is a self-description of the file and a guard for a hand-moved entry.
      *)
  codegen : string;
      (** {!codegen_tag} of the codegen configuration the search ran under (gh-ocannl-572): the same
          self-description as [numerics]. *)
  objective : string;
      (** The autotuner's timing objective ([autotune_timing]) the search ran under (gh-ocannl-755):
          the same self-description as [numerics] and [codegen], beside the key's own ["timing"]
          component. *)
  source_digest : string;
  saved : saved_schedule;
  segments : saved_segment list option; [@sexp.option]
      (** A fissioned winner: every segment of its fission, in order — the segmentation itself and
          each segment's schedule (gh-ocannl-1164). Replay cuts the routine where these segments say
          ({!Schedule.fission_replay}) and applies each segment's own schedule, by position, after
          checking the segment's digest, so nothing about the segmentation is re-derived under the
          replaying process's policy and none of that policy's inputs needs to be in the key. [None]
          for whole-routine schedules. With [segments] present, [saved] is empty except for a
          split-reduce winner (gh-ocannl-484 task 3), where it holds the whole-routine prelude —
          resolved against the {e base} canonical form and applied before fission, the segments then
          describing the {e post-prelude} routine. *)
  final_identity : final_identity;
      (** The kernels the times below were measured on ({!val-final_identity}). A replay reads its
          own compiled code the same way and refuses the entry where they differ, before the link.
          Not optional: a file without the field does not decode, and is a miss. *)
  best_ms : float;  (** The winning candidate's measured time, for diagnostics. *)
  baseline_ms : float;
      (** The unscheduled baseline's measured time, for diagnostics; [infinity] on GPU backends,
          where the unparallelized baseline is not dispatched (gh-ocannl-532). *)
  default_ms : float option; [@sexp.option]
      (** The untuned default pipeline's measured time from the search that wrote the entry, for
          diagnostics (gh-ocannl-552). [None] when the default seed was not timed, or for entries
          written before this field existed — optional so such entries stay readable without an
          [entry_version] bump. *)
  mma_best_ms : float option; [@sexp.option]
      (** The best TIMED tensorized candidate of the search that wrote the entry (gh-ocannl-579),
          structural rather than label-keyed, and absent when it timed none — or for entries written
          before this field existed, which therefore replay as "nothing is known". A measurement of
          the PROGRAM, like [best_ms] and [baseline_ms] and under the same key regime, which is what
          makes it replayable: the flip chain's profitability term reads it, so without it a warm
          cache would rank the decision surface differently from the cold run that measured it. *)
  best_spread : float option; [@sexp.option]
      (** The storing search's winning window's spread ([Autotune.report.best_spread],
          gh-ocannl-1558): its median raw batch wall over its fastest, so a warm-cache report shows
          how noisy the measurement behind [best_ms] was. Absent when unknown, and for entries
          written before the field. *)
  default_fingerprint : string option; [@sexp.option]
      (** {!Schedule.default_schedule_fingerprint} at store time, present iff [default_ms] is: the
          untuned default pipeline's own settings ([gpu_schedule_block_size],
          [gpu_schedule_min_parallel], …) are [Search_shaping], outside the key, so a config change
          can redefine what "the default pipeline" means without missing the cache. A replaying
          process compares fingerprints and drops a stale [default_ms] (the schedule itself stays
          valid — only this diagnostic is config-relative). *)
  best_steps : trajectory option; [@sexp.option]
      (** The storing search's best-so-far as a step function of its admitted timings
          ([Autotune.report.best_steps], gh-ocannl-1110): a measurement of the program like
          [mma_best_ms], replayed for the same reason — the flip chain abandons a hopeless flip
          against the incumbent's timed record, so without it an incumbent that replayed would leave
          every flip to run its full search. Absent for entries written before the field, which
          replay as "no record". *)
  budget_cut : bool; [@sexp.bool]
      (** The storing search was cut by its wall-clock budget ([autotune_budget_seconds],
          gh-ocannl-1409): [saved] is the best of the candidates it reached, not of its menu.
          [Autotune.tune] replays such an entry only for a call that has a budget too; a call
          without one searches in full and overwrites it. Serialized only when set ([@sexp.bool]),
          so entries written before the field read as uncut, which they are. *)
  finals : finals_record option; [@sexp.option]
      (** The storing search's beam finals (gh-ocannl-1725): its [Autotune.report.finals_outcome]
          and [finals], which [Autotune.tune] replays beside [best_ms], so a replayed report
          explains its own times -- a [best_ms] above another entry's stored reading -- as the
          storing search's report did ([Autotune.finals_outranked]). Every entry stores one,
          [Finals_not_run] with no contenders included, so [None] means only an entry written before
          the field, which reads as "no finals record" and replays as finals that did not run.
          Unlike the optional measurements above, its arrival bumped {!entry_version}: an entry
          without it would replay a crown whose times nothing explains. *)
  refusals : refusals option; [@sexp.option]
      (** The storing search's refused timing windows by cause, [None] for none (gh-ocannl-2797). An
          ordinary cache stores only searches with none, so only a pinned-crown store
          ([Autotune.pin_dir_setting]) holds [Some _]; a replay reports them as its own
          [timings_contended], [timings_unbatched] and [timings_unreadable], so every caller
          deciding by them -- the placement store, the flip twins and the family profitability of
          [Train.tune_placements], and [Autotune.contention_refusals]' attribution -- reads on a
          replay what it read on the recording. No {!entry_version} bump: entries written before the
          field had none. *)
}
[@@deriving sexp]

(** A version of the on-disk cache, which IS the list of changes that set it (gh-ocannl-2665): there
    is no number to write, so none can be written without its reason. *)
module Version : sig
  (** The issue [gh-ocannl-<N>] or the PR [staging#<N>] of a change, and what it changed. *)
  type change = Gh of int * string | Staging of int * string

  type t

  val set_by : change -> change list -> t
  (** [set_by first later]: the changes that set values 1, 2, ..., oldest first. A bump appends one.
      Two branches that bump in parallel conflict in git, and keeping both entries gives each its
      own value. Never remove or reorder an entry: what was stored under a later value would read as
      another's. A retired change, or a value that never landed, keeps its place and says so.
      [test/operations/cache_versions] prints the numbering. *)

  val number : t -> int
  (** The current value, which the stores stamp and the keys spell. *)

  val changes : t -> change list
  (** Oldest first: the [n]-th change set value [n]. *)
end

val entry_version : Version.t
(** Bumped on a decode-incompatible change to the stored payload, and on a search-menu change: a
    stored crown is the best of the menu that searched it, so once the menu offers a candidate the
    search never timed, the entry no longer answers its key. Non-current entries read as misses in
    {!lookup}; the next successful store for that key replaces them. *)

val timing_objective_expected : string
(** Description of the accepted [autotune_timing] modes, shared by {!configured_timing_objective}
    and {!Autotune_core.timing_of_setting} in {!Utils.Invalid_config_value}. *)

val parse_timing_objective : string -> [ `Isolated | `Queued ] option
(** Parses an [autotune_timing] spelling ([isolated] / [queued], case- and space-insensitive);
    [None] on anything else. *)

val configured_timing_objective : unit -> [ `Isolated | `Queued ]
(** The autotuner's configured timing objective ([autotune_timing]), read through
    {!Utils.registered_keyword}; raises {!Utils.Invalid_config_value} naming [autotune_timing] and
    its accepted modes on any other spelling. *)

val objective_tag : unit -> string
(** The autotuner's configured timing objective ([autotune_timing]), normalized to the spelling a
    cache key carries (gh-ocannl-755). What {!resolve_regime} uses when its caller supplies none —
    so a caller with no resolved mode of its own keys against the one a search in this process would
    use, rather than restating a default that could drift. Reads through
    {!configured_timing_objective}, so a malformed setting raises {!Utils.Invalid_config_value}. *)

type regime
(** One resolved cache regime for a single cache operation (gh-ocannl-2875): the backend name,
    {!numerics_tag}, {!codegen_tag} and timing objective, plus the worker-pool signature and the
    key-spelling of the queued timing policy. Resolved once by {!resolve_regime} and passed to
    {!cache_key}, {!cache_key_components}, {!placement_key}, the stored entry and the replay check
    ({!entry_matches_regime}, {!placement_matches_regime}), so a configuration or numerics change
    between resolution and store cannot split a filename key from its stored entry or replay guard.
    Abstract so callers cannot forge a regime or pair a key with a tag resolved elsewhere.

    Boundary: [regime] freezes cache metadata, not the process-wide settings read live by backend
    codegen ([Utils.get_global_flag], backend [hardware_limits], and {!Ir.Numerics.get}); threading
    a frozen compilation snapshot into backend codegen is deferred to row Y5's persistent compile
    context (ahrefs/ocannl#2666). Instead, tuning and placement operations guard their execution
    with a {!settings_guard} backed by {!Utils.settings_generation} (gh-ocannl-2919): any tracked
    mutation — {!Ir.Numerics.set_policy}, or {!Utils.state_config} / {!Utils.unstate_config} /
    {!Utils.with_stated_config} changing the stored binding of a {!Utils.key_affects_regime}
    ([Code_borne | Keyed _]) key — including a change made and restored ([A -> B -> A]), causes the
    operation to refuse with {!Utils.Settings_changed} before publishing, replaying, or shipping.

    Untracked (outside {!settings_guard}'s contract): direct assignments to mutable fields of
    {!Utils.val-settings} (including the keyed fields [large_models], [debug_log_from_routines],
    [output_debug_files_in_build_directory], [log_level], and [default_prng_variant]),
    {!Utils.set_log_level}, {!Utils.restore_settings}, {!Utils.force_tile_mma_decline},
    [Unix.putenv], mutations to [Search_shaping] / [Execution_neutral] / [Placement_shaping] /
    [Untimed_model] keys, and bare [Context.compile] calls. *)

type settings_guard
(** A process-local settings generation captured at the entry of a tuning or placement operation
    (gh-ocannl-2919). Kept separate from {!regime} (never part of cache keys, serialized entries,
    metadata equality, or directory stamps) because operations read settings before
    {!resolve_regime} and some paths never construct a {!regime}. *)

val capture_settings_guard : operation:string -> unit -> settings_guard
(** Captures {!Utils.settings_generation} at the start of [operation] (one name per public entry
    point, e.g. ["Autotune.tune"], ["Autotune.tune_deferred"], ["Train.tune_placements"]). *)

val check_settings_guard : settings_guard -> unit
(** Compares the current {!Utils.settings_generation} against the generation captured in the guard,
    raising {!Utils.Settings_changed} on any mismatch. *)

val resolve_regime :
  ?objective:string ->
  facts:Device_description.backend_facts ->
  limits:Device_description.hardware_limits ->
  capabilities:Device_description.codegen_capabilities ->
  backend:string ->
  unit ->
  regime
(** Resolves {!numerics_tag}, {!codegen_tag} and the timing objective ([objective], sanitized,
    defaulting to {!objective_tag}) once against [facts], [limits], [capabilities] and [backend].
    [objective] is for the caller that resolved a mode explicitly rather than from configuration
    ({!Autotune_core.Make.tune}'s [?timing]); everyone else wants the default. The backend-supplied
    components arrive as the whole [limits] record rather than one optional argument each, so a
    component added there reaches every call site instead of defaulting to absent at the ones that
    were not updated (gh-ocannl-572). *)

val regime_backend : regime -> string
(** The backend name captured by [regime], for {!entry}'s and {!placement_entry}'s [backend] field.
*)

val regime_numerics : regime -> string
(** The {!numerics_tag} captured by [regime]. *)

val regime_codegen : regime -> string
(** The {!codegen_tag} captured by [regime]. *)

val regime_objective : regime -> string
(** The normalized timing objective captured by [regime], without the CUDA/HIP queued key-version
    suffix: what {!entry} and {!placement_entry} record in [objective]. *)

val entry_matches_regime : regime -> digest:string -> entry -> bool
(** Whether [entry]'s self-description ([source_digest], [backend], [numerics], [codegen],
    [objective]) matches [digest] and [regime]. Belt-and-braces beside the filename key, which
    carries the same resolved tags from [regime]: catches a hand-moved or hand-written entry. *)

val key_components : Utils.key_component list
(** The components a {!cache_key} is built from, in order: [Utils.all_of_key_component] -- [Digest],
    [Backend], [Numerics], [Codegen], [Pool], [Device], [Timing]. {!cache_key} renders each by an
    exhaustive match, so a configuration key's [Utils.Keyed] class names a component that exists by
    construction (gh-ocannl-572). *)

val cache_key :
  timing_identity:Device_description.timing_identity option ->
  regime:regime ->
  canonical ->
  string option
(** [None] if the concrete timing identity is unavailable; all cache I/O with [None] is a no-op,
    including directory creation, locking and regime changes. Otherwise a cache key (its entry's
    filename is a digest of it, {!cache_file}): the digest and the components captured in [regime] —
    the backend name, {!numerics_tag}, {!codegen_tag} (including [limits.codegen_tag] and the
    [capabilities]' precision resolution), the worker-pool signature ([limits.worker_pool_tag],
    gh-ocannl-530: CPU crowns do not transfer across pools), and the autotuner's timing objective.

    The objective is a key component because the two objectives crown DIFFERENT candidates
    (gh-ocannl-755, measured): an entry crowned under isolated timing is not the answer to a search
    asking about queued timing, and the times it stores are readings of a different quantity, which
    a replay would copy into the reading process's report under its own label. [queued] keys on a
    backend whose [facts] state [Queued_deep] (CUDA, HIP) carry the queued policy's generation
    (gh-ocannl-892, gh-ocannl-1144), invalidating winners measured under the old
    depth-200/short-batch regime without invalidating the unchanged cc/Metal regimes. The mandatory
    [timing_identity] separately identifies concrete device capabilities and optional observed
    toolchain metadata; it does not change construction limits or promise complete runtime/driver
    provenance. *)

val cache_key_components :
  timing_identity:Device_description.timing_identity option ->
  regime:regime ->
  canonical ->
  (Utils.key_component * string) list option
(** {!cache_key}'s components, each under its {!key_components} constructor and in that order, an
    empty rendering (the [pool] component on a GPU backend) included: what {!cache_key} joins. For a
    check that a configuration flip moves the component its classification names
    ([test/operations/cache_key_agreement], gh-ocannl-596). *)

val queued_objective_version : Version.t
(** The generation of the CUDA/HIP queued timing policy, which {!cache_key} spells into the timing
    component as [queued-v<N>], so that a winner timed under an older policy is not found. *)

val cache_regime_version : Version.t
(** Version of the filename-key regime recorded once per cache directory (gh-ocannl-835). Bump it
    when the schema of {!key_components} changes, how a digest renders a program ({!canonicalize},
    {!canonicalize_source}), or how a key becomes a filename ({!cache_file}). This is independent of
    {!entry_version}, which versions the payload stored at one key. *)

val regime_stamp_filename : string
(** The directory-local file containing {!cache_regime_version}. Exposed as part of the on-disk
    cache format, including for tools and synthetic cache-directory tests; callers should not edit a
    live cache's stamp. *)

val regime_lock_filename : string
(** The permanent record-lock file shared by cache-opening processes, created by the first {!store}
    (a {!lookup} never creates it, gh-ocannl-1492). Exposed as part of the on-disk cache format for
    synthetic cache-directory tests; callers must never unlink a live cache's lock file. *)

val cache_file : dir:string -> key:string -> string
(** The path of [key]'s entry in [dir]: a fixed-length digest of the key plus [.sexp], whatever the
    key's length (gh-ocannl-1228). A filename that spelled the key out grew with every key component
    and was refused past Windows' MAX_PATH, and for a long enough key past every filesystem's
    component limit. The full key is stored inside the entry and compared on {!lookup}, so another
    key's entry under the same digest is a miss, never a wrong replay. Exposed so tests and tools
    derive an entry's path rather than restating the naming. *)

val entry_keys : dir:string -> string list
(** The keys of the entries in [dir], read from inside the entry files (namespace prefixes such as
    ["placements-"] and ["abandonment-"] included), in filename order. Best-effort and lock-free:
    what a test or a person inspecting a cache wants, since the filenames are digests. A missing
    directory, and a file that is not a readable entry of this format, contribute nothing. *)

type regime_stamp = Unstamped | Stamped of int | Unreadable_stamp

val entry_inventory : dir:string -> (regime_stamp * string list, string) Result.t
(** Read the directory's regime stamp and its physical keys together under the cache's read lock.
    Compare a [Stamped] version with {!cache_regime_version} to tell which key regime minted the
    population. Key enumeration considers readable regular files, using {!entry_keys}'s best-effort
    semantics even under a superseded, newer, missing or unreadable stamp. Payload compatibility is
    checked by {!lookup}. Inventory is read-only and lock failures return [Error]. *)

val store : dir:string -> key:string option -> entry -> unit
(** Writes the entry, together with its key, to {!cache_file}[ ~dir ~key], creating [dir] (and
    parents) if missing. Publication goes through {!Utils.Atomic_file}, so concurrent writers
    tolerate each other (last write wins) and a failed write or commit removes its own staging
    artifact and leaves an earlier complete entry intact. Before writing, cache-open serializes
    participating processes on a permanent lock file: an older or absent regime stamp sweeps every
    [.sexp] entry and is atomically replaced by the current stamp; a malformed or newer stamp
    refuses the operation without changing its stamp or entries. A store is the only operation that
    sweeps a superseded generation ({!lookup} never deletes, gh-ocannl-1439), and it also sweeps the
    directory's crash-stale staging files ({!Utils.Atomic_file.cleanup_stale_once}) once per
    directory per process. Holding that lock through the write prevents a concurrent regime
    transition from deleting the new entry. A filesystem refusal is not propagated: the cache is an
    optimization, and an entry that could not be written is a future miss rather than a failed run.
    It is noted, with its reason, to {!recording_cache_io}. *)

type 'a publication =
  | Published  (** The entry was committed. *)
  | Kept_existing of 'a
      (** A current entry [keep] accepts was already there, and stays; returned so a losing
          concurrent recorder can replay it without a second lookup (gh-ocannl-2874). *)
  | Not_published of string option
      (** Nothing was committed: [None] without a key, [Some reason] where the filesystem refused
          the read of the existing entry, the cache-open or the write. *)

val publish : dir:string -> key:string option -> keep:(entry -> bool) -> entry -> entry publication
(** {!store}, except that the commit is decided under the same write lock as a read of the entry
    already under [key] (gh-ocannl-2797, the pinned-crown store): a current entry that [keep]
    accepts is kept rather than replaced and returned in [Kept_existing], so of two writers that
    both missed, the first to publish stays every reader's answer -- including the losing recorder
    (gh-ocannl-2874); and an existing entry the filesystem refuses to read publishes nothing, rather
    than being assumed absent. Noted to {!recording_cache_io} as a [Store] where it committed or was
    refused, and as an admitted [Lookup] where it kept the existing entry. *)

val lookup : dir:string -> key:string option -> entry option
(** [None] on missing file, unparsable content, an entry stored under a different key (a digest
    collision), version/digest mismatch, or a refused cache-open. Process-level failures
    ([Out_of_memory], [Sys.Break], [Stack_overflow]) propagate rather than reading as a miss
    (gh-ocannl-786): an interrupt during a lookup must not start the search the lookup was about to
    spare.

    Together with {!store} this participates in the same permanent record lock and regime-stamp
    protocol described there, but a lookup never deletes (gh-ocannl-1439): a directory whose regime
    stamp is older or absent reads as a miss for every key -- not a refusal -- and keeps its entries
    and its stamp until the next {!store} sweeps them, so reading a cache another binary wrote
    cannot destroy what it came to read. Nor does a lookup sweep staging files; the writers do. A
    newer or malformed stamp refuses the lookup, as it refuses a store. Every participating writer
    holds the lock exclusively, and every reader shared, through its entry I/O, so same-version
    processes race benignly and an older participating binary refuses after a newer one advances the
    stamp. A lookup creates and writes nothing, the lock file included (gh-ocannl-1492): it opens an
    existing lock file read-only, and a missing one reads as unlocked -- every writer creates it
    before touching the stamp or an entry -- so a lookup in a directory it cannot write (a read-only
    mount, a cache another account owns) still hits. The OS releases the record lock on process
    death; the lock file is never unlinked, avoiding an inode-replacement race. A binary predating
    this protocol does not participate and must not share a live directory during an upgrade. *)

val read_entry_file : string -> (string * Sexp.t) option
(** The key and undecoded payload stored in one entry file of a cache directory (any kind: a
    schedule {!entry}, or one under the ["placements-"] or ["abandonment-"] prefix), [None] when the
    file is not a readable entry of this format. Unlike {!lookup} it takes no lock, and it applies
    neither the regime check -- {!lookup} reads a directory whose regime stamp is older as all
    misses -- nor a version check: what a tool reading a cache another binary wrote needs (the
    splice-segments A/B, gh-ocannl-1277, [benchmarks/runners/ocannl/bench_splice.ml]). Best-effort
    like {!entry_keys}: run it over a cache no process is writing. *)

(** {2 The cache-I/O record}

    gh-ocannl-1040. The refusals {!store} and {!lookup} absorb are invisible by design, which is
    right for a tuning run and wrong for a test claiming that a store happened: on Windows a commit
    can outlive {!Utils.Atomic_file}'s bounded retry, or the lock can refuse, and such a claim then
    fails for a reason its own predicates never observe. Every store and lookup of this module
    ({!store}, {!store_abandonment}, {!store_placements} and their lookups) therefore notes what it
    came to, to whoever is recording. *)

type cache_op = Store | Lookup [@@deriving sexp_of]

type cache_io = {
  op : cache_op;
  dir : string;  (** As passed by the caller, not normalized. *)
  key : string;  (** The full key, namespace prefix included (["placements-"], ["abandonment-"]). *)
  refusal : string option;
      (** [Some reason] when the filesystem refused the operation: a store that left no entry (the
          lock, the regime stamp, an uncreatable directory, the write or the bounded commit), or a
          lookup whose cache-open, or whose read of an existing entry, the filesystem refused.
          [None] for a store that committed and for a lookup that was admitted, hit or miss -- a
          missing directory, and one whose regime stamp is older or absent, are a lookup's ordinary
          miss, not a refusal. *)
}
[@@deriving sexp_of]

val recording_cache_io : (unit -> 'a) -> 'a * cache_io list
(** [recording_cache_io f] runs [f] and returns, beside its result, every store and lookup with a
    key that this process made while [f] ran, from any domain, in the order they were noted: oldest
    first within a domain, while two domains' concurrent operations may appear in either order. A
    call with [key = None] performs no I/O and is not recorded. Recordings nest; with none active
    nothing is kept. If [f] raises, the recording is dropped and the exception propagates. *)

val active_io_recorders_for_test : unit -> int
(** How many {!recording_cache_io} scopes are currently attached. Exposed for tests. *)

(** {2 Abandoned searches} *)

type abandonment_entry = { version : int; source_digest : string; trajectory : trajectory }
[@@deriving sexp]
(** The measured prefix of an abandoned search. [version] follows {!entry_version}, so a search-menu
    change invalidates this evidence along with its winners. Replay checks the digest and search
    shape, then re-evaluates the caller's current abandonment rule. *)

val store_abandonment : dir:string -> key:string option -> abandonment_entry -> unit
(** {!store}'s protocol, under ["abandonment-" ^ key]. The supplied key is the unchanged schedule
    key; this namespace keeps the evidence separate from any crowned schedule. *)

val lookup_abandonment : dir:string -> key:string option -> abandonment_entry option
(** {!lookup}'s protocol and version check, for an abandoned search. *)

(** {2 The placement-decision store}

    The durable record of what [Train.tune_placements] decided (gh-ocannl-786), beside the schedule
    entries in the same directory: same lock, same regime stamp, same atomic commit, and the same
    key components — the decision was made by timing kernels under the numerics, codegen, pool and
    objective regime the schedule entries key on. The key's digest is {!canonicalize_source}'s: the
    decision problem, with the decision itself deliberately outside it. Placement stays outside the
    schedule value (a schedule is keyed by the placement-aware digest, so folding placements into it
    would be circular); this store is the other half of the persistence the schedule cache gives
    schedules. *)

type placement_flip = { node : int; flip : Tnode.Search_request.t }
[@@deriving sexp, compare, equal]
(** One accepted flip of the greedy inline refinement: the node by its {!canonicalize_source} index,
    and the direction ([Context.decide_materialized] / [Context.decide_inline] /
    [Context.decide_footprint]). *)

(** What shipped: arm A as the default policy decided it, arm B with every embedded node of the loss
    materialized (re-derived from the loss at replay, so the nodes need no structural address), or
    arm A refined by the accepted flips in chain order. *)
type placement_decision = Default | Materialize_all | Refined of placement_flip list
[@@deriving sexp, compare, equal]

type placement_entry = {
  version : int;
  backend : string;
  numerics : string;  (** {!numerics_tag} at store time: self-description, like {!entry}'s. *)
  codegen : string;  (** {!codegen_tag} at store time. *)
  objective : string;  (** The timing objective the arms were compared under. *)
  problem_digest : string;  (** The key's digest, for a hand-moved file. *)
  decision : placement_decision;
  outcome_digest : string;
      (** {!digest} of {!canonicalize} (placement-aware, the schedule cache's own digest) over the
          lowering the decision produces — the replay guard: an entry whose decision no longer
          reproduces the program it was measured on (a lineage that inherits differently, a
          virtualization cap that moved, a flip naming a node the fresh lowering treats otherwise)
          is stale and re-tuned rather than applied. *)
  shipped_ms : float;  (** The shipped search's [best_ms], for diagnostics. *)
  arm_a_ms : float;  (** Arm A's [best_ms]; [infinity] for a failed arm. *)
  arm_b_ms : float;  (** Arm B's. *)
  call_budget_stopped_flips : bool;
      (** Whether [tune_call_budget_seconds] stopped the flip refinement before it finished
          (gh-ocannl-2874). Only recorded under a pin directory ([autotune_pin_dir]), where later
          pinned calls replay it regardless of their call clock; an ordinary cache ignores entries
          with this flag set. *)
}
[@@deriving sexp]

val placement_entry_version : Version.t
(** Bumped when {!placement_entry}'s sexp changes (a change of {!canonicalize_source}'s rendering
    moves the keys, which is {!cache_regime_version}'s to retire), or when the searches a recorded
    decision compared lacked a candidate that can change which arm wins. Stale entries are ignored
    by {!lookup_placements}. *)

val placement_matches_regime : regime -> problem_digest:string -> placement_entry -> bool
(** Whether [placement_entry]'s self-description ([problem_digest], [backend], [numerics],
    [codegen], [objective]) matches [problem_digest] and [regime]. *)

val placement_key :
  timing_identity:Device_description.timing_identity option ->
  regime:regime ->
  canonical ->
  string option
(** {!cache_key} over a {!canonicalize_source} identity, in the placement store's own key space (the
    ["placements-"] prefix). *)

val store_placements : dir:string -> key:string option -> placement_entry -> unit
(** {!store}'s protocol, for a placement entry. *)

val publish_placements :
  dir:string ->
  key:string option ->
  keep:(placement_entry -> bool) ->
  placement_entry ->
  placement_entry publication
(** {!publish}'s keep-first write-lock protocol, for a placement entry (gh-ocannl-2874). *)

val lookup_placements : dir:string -> key:string option -> placement_entry option
(** {!lookup}'s protocol, for a placement entry. *)

val shipped_label : placement_decision -> string
(** The [on_ship] label of a decision: ["A"], ["B"] or ["flip"]. *)
