open Ll_ir

val accum_update_parts :
  tn:Tnode.t -> idcs:Indexing.Index_vec.t -> scalar_t -> (Ops.binop * scalar_t) option
(** The accumulation-update statement shape [tn[idcs] = op(tn[idcs], contrib)] (or its FMA form)
    over an associative-commutative [op], with [contrib] free of [tn]; returns [(op, contrib)]. The
    single source of truth shared by [C_syntax]'s widened renderings and
    [Schedule.Unroll ~materialize:true]'s scope-form unrolling (gh-ocannl-639), so "what counts as
    an accumulation" cannot drift between the schedule transform and the emission. *)

val subst_accum_read :
  tn:Tnode.t -> idcs:Indexing.Index_vec.t -> id:scope_id -> scalar_t -> scalar_t
(** Retarget an {!accum_update_parts}-shaped update's read of [tn[idcs]] to the scope local [id].
    Raises on any other shape. *)

val accum_local_update_op : id:scope_id -> scalar_t -> Ops.binop option
(** The reduction operator of a scope-local update in either spelling: the plain
    {!accum_local_update_parts} form, or virtualization's guarded-read form
    [Where (index-only cond, update, Get_local id)] (possibly nested per guard condition). The
    residency classifier's recognizer (gh-ocannl-663): the guarded form is a reduction for
    accumulator-width purposes but does NOT decompose into an unguarded [(op, contrib)], so it is
    deliberately not part of {!accum_local_update_parts} or of [scope_updates_reduce_op]'s hoist
    license. *)

val accum_update_widens : tn:Tnode.t -> idcs:Indexing.Index_vec.t -> scalar_t -> bool
(** Whether code generation holds this update's accumulator at the backend's accumulator residency:
    an {!accum_update_parts} accumulation, free of RNG conversions
    ({!Ll_precision.mentions_rng_conversion}), with routine logging off. Any other update — a
    non-reduction recurrence, a mixed-operator update, an RNG-bearing one — narrows to storage at
    every step in the serial rendering, and a [Schedule.Privatize] tile taking it over stays at
    storage precision too (gh-ocannl-1116). *)

val accum_base_widens :
  tn:Tnode.t ->
  idcs:Indexing.Index_vec.t ->
  [ `Update of scalar_t | `Scope of scope_id * t list ] ->
  bool
(** For a base {!peel_accum_nest} reached: whether code generation holds it at the accumulator
    residency — {!accum_update_widens} for a raw update; for a scope-form base, routine logging off
    and no RNG conversion in its scope local's assignments. *)

val accum_local_update_parts : id:scope_id -> scalar_t -> (Ops.binop * scalar_t) option
(** The reduce-shaped update of a scope LOCAL, [local = op(local, contrib)] (or its FMA form) with
    [contrib] free of the local — [subst_accum_read]'s output shape; returns [(op, contrib)]. The
    SIMD reduction rendering uses it to fold vector chains into a widened accumulator's scope local
    (gh-ocannl-639), and {!peel_accum_nest}'s scope-form validation is built on it. *)

type thread_storage = [ `Device | `Shared | `Thread ]
(** How a node's storage is shared across the threads a hardware binding creates: device-resident
    (every thread of the launch), workgroup-shared (the threads of one block), or thread-private (a
    per-thread local array, which no binding can race). The tags are spelled as the tile-MMA address
    space [C_syntax.mma_space] spells them, so the fragment-operand sites answer the same question
    by coercing this classifier rather than repeating it. *)

type thread_slot = [ `Grid | `Workgroup ] * int [@@deriving sexp_of, equal]
(** One coordinate of thread identity: the hardware dimension a bound loop occupies
    ({!hardware_axis_info}'s kind and slot). *)

val unseparated_thread_write :
  active:thread_slot list ->
  thread:(Indexing.symbol -> thread_slot option) ->
  deferred:(Indexing.symbol -> bool) ->
  storage:(Tnode.t -> thread_storage) ->
  t ->
  (Tnode.t * Indexing.Index_vec.t * string) option
(** The legality of a hardware binding, as a query on the written cell (gh-ocannl-959). [active] is
    the launch's thread identity, one coordinate per slot some register-bound loop of extent above
    one occupies; [thread] names every bound loop and its slot — the register-bound ones and cc's
    pool-parallel outermost [Grid] loops, a per-loop binding; [deferred] the bound loops whose
    separation another call judges (a reduce lane left to its own rendering: it still covers its
    slot). The first store in the kernel to storage the threads share that two threads may own, with
    the reason: an active slot with no bound loop enclosing the store (every coordinate of the slot
    executes it), or a cell whose index map does not {!Affine.separates} the enclosing thread
    symbols over every loop symbol in scope — mentioning a bound axis is not separating it
    ([acc[i + j]] under two bound axes, [acc[i + k]] under a bound [i] and a serial [k]). Guards
    narrow the environment as gh-ocannl-566's simplifier narrows it: [If (i < 16)] shrinks the range
    the radix argument sees and [If (i == 0)] pins [i] to one thread along that axis alone. A [Grid]
    axis is not a thread of workgroup-shared storage (one block, one copy). What is judged is the
    store's own threads: whether other statements' threads touch the cell across a barrier is
    dependence analysis, the obligation of whoever mints the pin or the binding, as it was for every
    store before this rule. Reads play no part: a store every thread performs to one cell is a
    write-write race whatever the values. A dead level and a false guard execute nothing; a
    [Set_dynamic] is judged by its static slots, a [Set_from_vec] by its aligned run blocks, a
    [Zero_out] as a store of every cell, a [Tile_mma] through its [fallback] with its own [lane]
    excused (gh-ocannl-960). The whole kernel is walked. The renderer asks this at every binding it
    emits: for the kernel's [Grid]/[Workgroup] axes before rendering, and for a [Workgroup_reduce]
    lane the warp shuffle cannot own, before falling through to the plain binding. *)

val has_accumulating_cell : t -> bool
(** Whether the tree holds a SELF-RECURRENCE: some [Set] whose value reads the very cell it writes
    (gh-ocannl-733). This is what makes the localizing peel a live question at a level, and it is
    the predicate the peel census gates on. Narrower than {!Ll_queries.has_accumulation} in two
    ways, both deliberate: the recurrence is on the CELL rather than on the node, and a
    [Local_scope] counts only when its body actually reads that cell —
    {!Ll_queries.has_accumulation} must count every scope conservatively, being the predicate that
    decides whether iteration independence may be asserted, and censusing on it recorded every
    non-reduction virtualized scope as a declined reduction site. A dynamic gather may recur unless
    unequal fixed indices outside its runtime axis prove the cells disjoint; symbolic slots remain
    potentially aliasing. The selector's reads count too. *)

(** What {!peel_accum_nest} decided about one [If] it peeled through (gh-ocannl-733). Two shapes
    that render identically can earn different verdicts here, which is the whole point of reporting
    them: a test pinning the rendered FORM cannot tell "the guard was confined to the peeled levels"
    from "the guard mentioned an enclosing lane and the cell separated it". *)
type peel_guard_verdict =
  | Guard_confined  (** [Affine.Confined_to_peel]: the guard mentions no enclosing loop symbol. *)
  | Guard_lane_private
      (** [Affine.Lane_private_if_separated], ADMITTED: the guard mentions enclosing loop symbols
          and the accumulated cell was shown to separate them (gh-ocannl-721). Appears only in a
          report that reached a base — separation is checked there, so nothing before it can earn
          this. *)
  | Guard_lane_private_unresolved
      (** The same guard in a report that REFUSED: the peel stopped before the base could settle
          whether the cell separates the enclosing symbols — because the cell shares them
          ([Refused_cell_shared]) or because the peel never reached a base at all. Distinct from
          {!Guard_lane_private} so that a refusing report cannot read as an admitted guard beside
          its own refusal. *)
[@@deriving sexp, equal, compare]

(** Why {!peel_accum_nest} stopped, when it did (gh-ocannl-733). *)
type peel_refusal =
  | Refused_not_a_nest
      (** The level's body is neither a single peelable loop, nor a pure-index-guarded [If], nor an
          accumulation base: a sibling statement, a data-dependent guard, a non-accumulating [Set].
      *)
  | Refused_dead_level  (** A level with [to_ < from_], which performs no accesses. *)
  | Refused_guard_fixed of string
      (** [Affine.Not_peelable] with its reason: the guard's truth is fixed for the whole nest. *)
  | Refused_cell_varies
      (** The accumulation base's cell mentions a peeled level, so it is not one cell across them.
      *)
  | Refused_cell_shared
      (** An admitted [Affine.Lane_private_if_separated] guard whose cell does not separate the
          enclosing symbols, or does not stay inside the node's box over their full ranges. *)
[@@deriving sexp, equal, compare]

type peel_report = {
  levels : int;  (** Loop levels peeled before the outcome. *)
  guards : peel_guard_verdict list;
      (** The verdict of each peeled [If], outermost first. A report carrying a [refusal] never
          carries an ADMITTED lane-private verdict: those resolve to
          {!Guard_lane_private_unresolved}, since separation is decided at the base the peel did not
          reach. *)
  refusal : peel_refusal option;
      (** [None] exactly when the peel reached an accumulation base, i.e. when {!peel_accum_nest}
          returned [Some]. *)
}
[@@deriving sexp_of]
(** What one {!peel_accum_nest} call decided, beyond whether it succeeded (gh-ocannl-733).
    {!peel_accum_nest_reported} returns it beside the result, success or refusal; [C_syntax] turns
    it (through {!decide_accum_width}) into the per-routine peel census, so that a test can pin
    which DECISION produced a kernel and not only which form was rendered. *)

val peel_accum_nest :
  ?extra_level:(Indexing.symbol -> axis_type -> bool) ->
  ?dominating_guards:scalar_arg list ->
  loop_ranges:Affine.Loop_ranges.t ->
  free_of:Indexing.symbol list ->
  t ->
  (Tnode.t
  * Indexing.Index_vec.t
  * [ `Update of scalar_t | `Scope of scope_id * t list ]
  * string
  * (t -> t))
  option
(** Peel a single-statement reduction nest down to its accumulation base (gh-ocannl-639). Levels are
    Serial/[Unrolled]/[Vectorized] loops, loops [extra_level] vouches for (codegen passes a
    predicate accepting hardware-annotated reduction loops its backend serializes — the schedule
    mints pass nothing, since wrapping a hardware-annotated loop in a scope at transform time would
    break the schedule on backends that do bind the hardware dimension), and pure-index-guarded
    [If]s (the gh-490 [If (i < s)] shape and its constant-bound sibling — data-dependent guards stay
    opaque), each containing nothing else; the base is a raw {!accum_update_parts}-shaped update
    ([`Update]) or the scope form a previous rewrite minted ([`Scope]: the scope id and the update
    statements after the opening init, validated to carry ONE reduction operator — mixed-operator
    sequences are not reductions and keep their per-iteration narrowing), with the accumulated cell
    invariant across the peeled levels ([free_of] seeds the invariance check with the caller's own
    loop). [dominating_guards] enclose the caller's entire level, including the localized transfers.
    Signed affine conditions there can prove those transfers in bounds on padded iterations.
    [rebuild] re-wraps a replacement base statement in the peeled levels. The ONE definition shared
    by [C_syntax]'s localizing serial fallback and the schedule mints, so transform and emission
    cannot drift.

    A DEAD level ([to_ < from_]) is never peeled, and that refusal is load-bearing rather than
    tidiness: the body of a dead loop performs no accesses at all — the routine-interface walk
    propagates liveness as [live && to_ >= from_], so a node reached only under one is absent from
    the parameters and need not be allocated — while every form this peel licenses reads and writes
    the accumulated cell OUTSIDE the levels, unconditionally. Peeling a dead level would invent
    accesses the program does not make, possibly on an identifier the interface never declared.

    Whether a GUARD may join the peeled levels is [Affine.peel_guard]'s and [Affine.separates]'s
    answer, not this function's (gh-ocannl-722) — [rebuild] keeps the guard around the accumulating
    update only, so the localized form loads and stores outside it, and the engine is where the two
    hazards that creates are stated: a guard mentioning no peeled symbol is fixed for the whole
    nest, so the hoist invents both accesses, and one mentioning an enclosing loop symbol selects
    among that level's iterations, so lanes the guard excludes would write their unchanged local
    back over the accumulating lane's result. The second is admitted when the accumulated cell
    SEPARATES those enclosing symbols — each instance then owning a distinct cell makes the invented
    load/store pair private and idempotent (gh-ocannl-721) — which is why the cell reaches the
    decision and the peel defers it to the base.

    [loop_ranges] is {!Ll_queries.loop_ranges} of the enclosing program, and supplies both the
    classification and the ranges: a guard symbol in it that is not peeled is an enclosing level's
    index, while one outside it is a static index parameter or a runtime extent and is harmless —
    which is what keeps gh-490's runtime-extent guard ([Assignments.extent_guard]'s [i < s], whose
    bound is a static symbol rather than a constant) peelable. Required rather than defaulted, and
    derived from the program rather than certified by the caller, so that no call site can forget
    it: the mints of [Schedule] need it as much as codegen does, since a refused mint there turns
    segment seams into narrowing points instead of merely declining an optimization.

    {!peel_accum_nest_reported} also returns what was decided. *)

val peel_accum_nest_reported :
  ?extra_level:(Indexing.symbol -> axis_type -> bool) ->
  ?dominating_guards:scalar_arg list ->
  loop_ranges:Affine.Loop_ranges.t ->
  free_of:Indexing.symbol list ->
  t ->
  (Tnode.t
  * Indexing.Index_vec.t
  * [ `Update of scalar_t | `Scope of scope_id * t list ]
  * string
  * (t -> t))
  option
  * peel_report
(** {!peel_accum_nest}, with the {!peel_report} of what it decided beside the result — how many
    levels were peeled, which verdict each peeled guard earned, and the refusal where there was one
    (gh-ocannl-733). The result alone cannot answer that: two nests differing only in whether the
    accumulated cell mentions the enclosing index peel a different number of levels under a
    different guard verdict and render the same localized kernel. {!decide_accum_width} carries it
    to codegen's per-routine peel census. *)

(** Why {!decide_accum_width} declined a base {!peel_accum_nest} reached. *)
type accum_skip =
  | Skip_debug_logging
      (** [debug_log_from_routines]: the per-step [Set] form is kept so the trace stays
          node-addressed — each step logs the source assignment and the node's cell, where a
          localized scope's steps log a codegen-minted local (gh-ocannl-2111). *)
  | Skip_dead_level  (** The level being decided is dead ([to_ < from_]). *)
  | Skip_accum_pinned
      (** The base is an update mentioning an RNG conversion
          ({!Ll_precision.mentions_rng_conversion}): it renders at storage precision, so localizing
          it would change the draw rather than move it (gh-ocannl-517, gh-ocannl-682). *)

(** How the accumulator of one reduction level is held: {!decide_accum_width}'s answer. *)
type accum_decision =
  | Accum_not_a_nest of peel_refusal
      (** {!peel_accum_nest} reached no accumulation base under the level. *)
  | Accum_base of {
      tn : Tnode.t;
      idcs : Indexing.Index_vec.t;
      base : [ `Update of scalar_t | `Scope of scope_id * t list ];
      debug : string;
      rebuild : t -> t;  (** {!peel_accum_nest}'s rebuild of the peeled levels. *)
      report : peel_report;  (** What the peel reported. *)
      pinned : accum_skip option;
          (** [None]: the serial rendering localizes the accumulator at this level, at the backend's
              accumulator residency. [Some]: every rendering of the level keeps the storage cell's
              width, for this reason. *)
    }

val decide_accum_width :
  ?dominating_guards:scalar_arg list ->
  extra_level:(Indexing.symbol -> axis_type -> bool) ->
  loop_ranges:Affine.Loop_ranges.t ->
  index:Indexing.symbol ->
  from_:int ->
  to_:int ->
  t ->
  accum_decision
(** The accumulator-width decision of the reduction level binding [index] over [from_..to_] with
    body [t] — {!peel_accum_nest} over the body, then the declines the serial rendering applies to
    the base it reaches ({!accum_skip}). The ONE owner of that decision (gh-ocannl-1151): code
    generation asks it at every level that can localize ([decide_accum_width], in the [pp_ll] group
    in [c_syntax.ml], whose warp-shuffle, SIMD-grid and localizing-serial renderings all consume the
    answer, gh-ocannl-754), and [Schedule.Privatize] asks it of the program it was handed to choose
    its tile's width. [extra_level] is the serialized-slot predicate: a hardware-annotated loop the
    backend renders serially (no hardware index for its slot) is a peelable level like any other —
    code generation passes its own ([serialized_hardware], in the [pp_ll] group in [c_syntax.ml]);
    [loop_ranges] is {!Ll_queries.loop_ranges} of the enclosing program, as for {!peel_accum_nest}.
    Pure but for the routine-logging flag it reads. *)

val accumulating_writes : tn:Tnode.t -> t -> t list
(** The accumulating writes of [tn] in program order — a [Set] reading its own cell (raw or
    scope-form, {!has_accumulating_cell}), a [Set_dynamic] reading its node — through the statement
    positions {!serial_accum_widths} walks (loops, guards, sequences; never a [Tile_mma] or a scope
    body), so the two lists align entry by entry. *)

type serial_accum = {
  sa_level : Indexing.symbol option;
      (** The loop at which the serial rendering localizes the write's accumulator, if any. *)
  sa_widens : bool;
      (** Whether it holds the accumulator at the backend's residency (a localized base that
          [accum_decision_widens], or a scope-form write codegen's census types wide). *)
}

val serial_accum_widths :
  serialized:(Indexing.symbol -> axis_type -> bool) -> tn:Tnode.t -> t -> serial_accum list
(** For each of {!accumulating_writes} of [tn], in the same order, what the program's SERIAL
    rendering does with its accumulator — {!decide_accum_width} asked at exactly the levels
    [C_syntax.pp_ll] asks it at, top-down, with [serialized] as the serialized-slot predicate:
    Serial, [Unrolled] and [Vectorized] levels always, [Workgroup] / [Workgroup_reduce] levels where
    [serialized] says the backend renders them serially, [Grid] levels never. The first level whose
    decision localizes a base of [tn] answers for that base; a raw write no level localizes narrows
    per step, a scope-form one is typed at the residency by codegen's census all the same.
    [Schedule.Privatize] reads its tile width off this, asked of the program its schedule was
    applied to (gh-ocannl-1151). *)

(** {2 Hardware axis analyses}

    Phase B of docs/design/axis-types-for-loops.md: pure analyses of hardware-annotated loops.
    Hardware slot assignment is positional, not stored in the IR: among a kernel's annotated loops
    of one kind, the innermost binds [.x] (slot 0), the next [.y], then [.z] — a loop's slot is the
    maximum nesting depth of same-kind annotated loops strictly inside it, so sibling nests align
    positionally. [Grid] occupies the grid dimensions; [Workgroup] and [Workgroup_reduce] share the
    block/threadgroup slot space.

    [Grid] slots beyond the three hardware dimensions are legal (gh-ocannl-643: a rank-4 batched
    matmul's chain is two batch loops + row + column, four grid-annotated loops): slots [>= 2] all
    share the hardware [.z] dimension by folding. The launch's [.z] extent is their per-slot maxima
    multiplied out ({!val-launch_dims}), and each such loop binds [(z / stride) % cap]
    ({!grid_fold}; rendered by [C_syntax.hardware_binding]). The decode is a bijection between [.z]
    values and slot coordinate tuples, so thread identity and the coverage rule are unchanged; a
    nest whose extent at a slot is below the slot maximum keeps the ordinary [If] guard
    ({!guard_annotated_extents}). [Workgroup] slots stay capped at 3: threadgroup shape interacts
    with barriers and thread-id semantics, and no annotator emits deeper workgroup nests. *)

type launch_dims = { grid : int array; block : int array } [@@deriving sexp_of, equal]
(** Arrays of length 3 ([.x], [.y], [.z]); all-1s for all-[Serial] code. *)

type hardware_axis_info = {
  ha_index : Indexing.symbol;
  ha_kind : [ `Grid | `Workgroup ];
  ha_axis : axis_type;
      (** The loop's own annotation: [Workgroup] and [Workgroup_reduce] share the kind (and the slot
          space) but not the rendering, and the binding-legality check reads the difference. *)
  ha_slot : int;  (** Positional: the innermost same-kind loop binds [.x] = slot 0. *)
  ha_from_ : int;
  ha_extent : int;  (** [to_ - from_ + 1]. *)
}

val hardware_kind_of_axis : axis_type -> [ `Grid | `Workgroup ] option
(** The launch slot space a loop annotation binds: [Grid] the blocks, [Workgroup] and
    [Workgroup_reduce] the threads of a block, the rest none (iterated inside one work item). *)

val hardware_axes : t -> hardware_axis_info list
(** All hardware-annotated loops in pre-order, with their positional slots. *)

val hardware_depth : [ `Grid | `Workgroup ] -> t -> int
(** Maximum nesting depth of [kind]-annotated loops in statement position: the slot a loop of that
    kind around the code binds. *)

val slot_max_extent : hardware_axis_info list -> [ `Grid | `Workgroup ] -> int -> int
(** Maximum extent among axes matching [kind] and [slot], or [1] when none match. Shared by launch
    dimension derivation, [Schedule.decide_warp_reduce], and [C_syntax.try_lane_all_reduce]. *)

val scope_hardware_loop : t -> (Indexing.symbol * axis_type * scope_id) option
(** The first hardware-annotated ([Grid], [Workgroup], [Workgroup_reduce]) loop inside a
    [Local_scope] body anywhere in [llc] — a scope body is hoisted out of its position and is in no
    kernel's hardware-axis table — with the scope whose body holds it. The one predicate behind
    {!Low_level.validate_parallel}'s rejection and [Schedule]'s refusal of the op that puts such a
    loop there (gh-ocannl-1467). *)

type lane_all_reduce_site = {
  lar_index : Indexing.symbol;  (** The [Workgroup_reduce] loop's symbol. *)
  lar_extent : int;
  lar_local : scope_id;  (** The scope local the reduction accumulates into. *)
  lar_cross_simdgroup : bool;
      (** Whether every lane of the workgroup is sure to reach the site, so it may stage
          per-simdgroup partials between barriers: the loop starts at 0, covers the whole [.x]
          dimension, the workgroup is one-dimensional, no workgroup loop encloses it, and every
          enclosing [If] condition reads only constants and index symbols no workgroup loop binds (a
          scope local or a memory read could carry a lane-dependent value, so either disqualifies
          the site). Decided per loop SYMBOL: copies of one body (a materializing [Unroll], a
          [Partition]) share their nested symbols, and a copy failing the check disqualifies every
          copy, since the renderer meets each loop by its symbol. *)
}

val checked_launch_dims : t -> (launch_dims * int) option
(** Dimensions and threads per block for admission. [None] if any annotated extent, folded grid
    dimension or block product overflows. Every decode stride divides the fold. *)

val launch_dims : t -> launch_dims
(** Saturating per-slot maximum extents over the kernel's annotated loops; [grid.(2)] is the product
    of the per-slot maxima of grid slots [>= 2] (the [.z] fold, see the section comment). *)

val launch_block_threads : launch_dims -> int
(** Total threads per workgroup of a launch ([block.(0) * block.(1) * block.(2)]). *)

val grid_fold : hardware_axis_info list -> slot:int -> int * int option
(** The binding arithmetic of a [Grid] loop at [slot >= 2] under the [.z] fold: [(stride, cap)] such
    that the loop binds [(z / stride) % cap] — [stride] the product of the per-slot maxima of grid
    slots in [\[2, slot)], [cap = Some m] with [m] the loop's own slot maximum when a higher grid
    slot exists in the kernel, [None] (no modulo) when this is the topmost folded slot, since then
    [z / stride < m] already. [(1, None)] — the bare [.z] register — for the common single-slot-2
    case. *)

val guard_annotated_extents : should_guard:([ `Grid | `Workgroup ] -> bool) -> t -> t
(** Wraps the body of each hardware-annotated loop whose extent is below its slot's launch dimension
    in an [If (index < extent)] guard at {!Ops.index_prec}, for the kinds [should_guard] selects
    ([Grid] maps to [`Grid]; [Workgroup] and [Workgroup_reduce] map to [`Workgroup] — backends
    binding the axis in hardware; a kind emitted as a serial loop iterates the true extent and needs
    no guard). Assumes [from_ = 0] per the annotated-loop contract ([extent = to_ + 1]); a loop
    whose extent equals its slot's launch dimension is left unguarded (no-op). Walks statement
    positions only (leaves [Tile_mma] fallbacks and [Local_scope] bodies untouched). *)

val strip_launch_guard : index:Indexing.symbol -> extent:int -> t -> t list
(** Flattens [body] to its non-empty statements ({!Ll_ir.nonempty_stmts}) and, when that is a single
    vacuous launch guard [If (index < extent)] matching {!guard_annotated_extents}, returns the
    non-empty statements of the guarded body instead. Shared by [workgroup_reduce_sites],
    [Serial_workgroup], [C_syntax.try_lane_all_reduce] and [C_syntax.try_warp_reduce] so the four
    cannot drift apart. *)

module For_low_level : sig
  val hardware_kind_label : [ `Grid | `Workgroup ] -> string
  val scalar_scopes_have_annotated : t -> bool

  val accum_parts :
    is_acc:(scalar_t -> bool) ->
    op_ok:(Ops.binop -> bool) ->
    contrib_ok:(scalar_t -> bool) ->
    scalar_t ->
    (Ops.binop * scalar_t) option

  val pure_index_guard : scalar_t -> bool
end
