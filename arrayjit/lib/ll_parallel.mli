open Ll_ir
open Ll_accum

val lane_all_reduce_sites : reassociable:(Tnode.t -> bool) -> t -> lane_all_reduce_site list
(** The lane all-reduce sites of a kernel (gh-ocannl-1168), in pre-order: [Workgroup_reduce] loops
    whose body (past their own launch guard) is ONE reduce-shaped update of a scope local
    [reassociable] admits ([Online_softmax.reassociable_local]). [C_syntax.try_lane_all_reduce]
    renders a site across simdgroups only where [lar_cross_simdgroup] holds, and
    [Schedule.workgroup_memory_bytes] counts the partials of exactly those sites, so the estimate
    and the kernel read one predicate. *)

type inserted_collective_form =
  | Lane_all_reduce_partials
      (** [C_syntax.try_lane_all_reduce]'s cross-simdgroup form: partials of a reassociable scope
          local between two barriers. *)
  | Warp_reduce_partials
      (** [C_syntax.try_warp_reduce]'s multi-warp form: per-warp partials of an accumulation into a
          cell, a barrier, the first warp's combine, a barrier. *)
  | Lane_all_reduce_butterfly
      (** [C_syntax.try_lane_all_reduce]'s single-simdgroup form: an [ocannl_shfl_xor] butterfly, no
          barrier (gh-ocannl-1334). *)
  | Warp_reduce_shuffle
      (** [C_syntax.try_warp_reduce]'s single-warp form: an [ocannl_shfl_xor] tree, no barrier
          (gh-ocannl-1334). *)
[@@deriving sexp_of, equal]

type inserted_collective = {
  ic_index : Indexing.symbol;  (** The [Workgroup_reduce] loop's symbol. *)
  ic_extent : int;
  ic_form : inserted_collective_form;
  ic_uniform : bool;
      (** Whether control uniform across the lanes the collective spans reaches every copy of the
          loop. For a barrier form, the workgroup: no enclosing workgroup loop, and every enclosing
          [If] condition built from constants and index symbols no workgroup loop binds (the
          judgement [lar_cross_simdgroup] asks for, gh-ocannl-1168). For a shuffle-only form, the
          warp: the same rule, except that workgroup loops and symbols at slots above 0 are uniform
          within a warp, since both renderings span the whole [.x] dimension in whole warps
          (gh-ocannl-1334). *)
}

val inserted_collectives :
  reassociable:(Tnode.t -> bool) -> warp_size:int -> t -> inserted_collective list
(** gh-ocannl-1238 / gh-ocannl-1334: the statements of a kernel whose rendering emits a lane
    collective the IR does not contain -- a workgroup barrier, or warp shuffles -- on a backend
    whose warp shuffles span [warp_size] lanes ([[]] when [warp_size <= 0]: the C backends render
    neither). The ONE notion of "this statement renders a lane collective" shared by
    {!validate_parallel}, which refuses a non-uniform entry before anything renders, and by the
    renderers: [C_syntax.try_warp_reduce] and [C_syntax.try_lane_all_reduce] render their collective
    forms only for listed, uniform entries (computed once per kernel in [create_render_ctx]).

    Lane-form entries are listed where the admission holds: the butterfly at exactly one warp under
    warp-uniform control, the partials where [lar_cross_simdgroup] holds past one simdgroup. Both
    admissions ask for uniformity themselves, so the form declines to the serial loop under
    divergent control and the validator refuses none of its entries. Cell-form entries are every
    [Workgroup_reduce] loop whose body (past its own launch guard) is ONE accumulation statement
    into a cell invariant in the loop -- [C_syntax]'s shared accumulator decision at a single
    statement, asked of the same {!Ll_accum.peel_accum_nest} -- uniform or not: that form has
    neither a barrier-free nor a shuffle-free rendering. Past one warp they are
    [Warp_reduce_partials], within one [Warp_reduce_shuffle]. An entry the renderer refuses for
    other reasons (partial warps, a narrow residency, ...) is listed too, so the list
    over-approximates only by statements that never render. *)

type warp_reduce_cell_site = {
  wrc_index : Indexing.symbol;  (** The [Workgroup_reduce] loop's symbol. *)
  wrc_extent : int;
  wrc_cell : Tnode.t;  (** The node whose cell the reduction accumulates into. *)
}

val warp_reduce_cell_sites : reassociable:(Tnode.t -> bool) -> t -> warp_reduce_cell_site list
(** gh-ocannl-1452: the cell-form statements of {!inserted_collectives}, in pre-order and at every
    extent, with the node each accumulates into: the [Workgroup_reduce] loops
    [C_syntax.try_warp_reduce] renders as a warp-shuffle tree (a duplicated copy is its own site).
    Past one warp each declares its per-warp partials in workgroup-shared memory, at the accumulator
    residency of the cell's storage precision; [Schedule.workgroup_memory_bytes] charges each
    through the backend's [warp_reduce_workgroup_bytes], which is 0 within one warp and wherever the
    renderer refuses the site. *)

(** Structured violation returned by {!val-parallel_violation}, one constructor per
    hardware-annotation rule (gh-ocannl-1463, row Y3 of gh-ocannl-2666). *)
type parallel_violation =
  | Nonzero_start of { index : Indexing.symbol; from_ : int }
  | Too_many_workgroup_slots of { index : Indexing.symbol; slot : int }
  | Annotated_loop_in_local_scope
  | Barrier_workgroup_extent_mismatch of { slot : int; extent : int; max_extent : int }
  | Barrier_under_guard
  | Non_uniform_inserted_collective of {
      index : Indexing.symbol;
      form : inserted_collective_form;
      extent : int;
      warp_size : int;
    }
  | Outer_local_write_in_hardware_loop of {
      loop : Indexing.symbol;
      axis : axis_type;
      local : scope_id;
    }
  | Uncovered_materialized_write of {
      tn : Tnode.t;
      missing : thread_slot list;
      is_host_constant : bool;
    }
  | Zero_out_in_parallel of { tn : Tnode.t }
  | Tile_mma_lane_not_enclosing_workgroup of { lane : Indexing.symbol }
  | Tile_mma_base_mentions_lane of { lane : Indexing.symbol }
[@@deriving sexp_of, equal, variants]

val parallel_violation_message : parallel_violation -> string
(** The single exhaustive diagnostic renderer for {!type-parallel_violation}, shared by
    {!validate_parallel} and {!validate_parallel_classified}. *)

val parallel_violation :
  ?warp_size:int ->
  ?reassociable:(Tnode.t -> bool) ->
  ?fork_join:bool ->
  Tnode.Placements.sealed ->
  t ->
  parallel_violation option
(** The predicate form of {!validate_parallel}: [None] when the code passes every rule listed there,
    else the first structured {!type-parallel_violation} found. Only a violation is returned: an
    exception raised beneath the check (a broken internal invariant, a Base [_exn] in an analysis it
    calls) propagates. *)

val validate_parallel :
  ?warp_size:int ->
  ?reassociable:(Tnode.t -> bool) ->
  ?fork_join:bool ->
  Tnode.Placements.sealed ->
  t ->
  unit
(** Backend-independent well-formedness of hardware annotations (axis-types proposal §2); a no-op
    for all-[Serial] code. Raises [Invalid_argument], prefixed [Low_level.validate_parallel: ], on
    the first violation {!val-parallel_violation} finds: nonzero [from_], more than 3 [Workgroup]
    slots (any number of [Grid] slots is legal: slots [>= 2] fold onto [.z], see the hardware-axis
    section), annotated loops inside [Local_scope] bodies, a kernel containing a barrier anywhere (a
    [Workgroup_barrier], or a [Tile_mma], which is barrier-strength) whose [Workgroup] loops sharing
    a slot differ in extent (wherever the barrier sits relative to them: a barrier under divergent
    control flow is UB), a barrier under an [If] guard, a [Tile_mma] whose [lane] is not an
    enclosing [Workgroup] loop or whose base indices mention it, writes to materialized nodes not
    nested under annotated loops covering {e every} active (non-unit) hardware dimension — launch
    dimensions are global to the kernel, so an uncovered dimension executes the write once per
    hardware index — and whole-node [Zero_out] of materialized nodes in multi-threaded kernels
    (nesting never distributes it). With [warp_size] (and the lane all-reduce's [reassociable],
    [Online_softmax.reassociable_local]) it also refuses a lane collective the renderer inserts
    ({!inserted_collectives}) under control flow that is not uniform across the lanes it spans
    (gh-ocannl-1238 for barriers, gh-ocannl-1334 for warp shuffles); the default [warp_size] of 0 is
    a backend rendering no warp shuffles. Under hardware-thread mode ([fork_join = false]) it also
    refuses any active ([slot_max_extent > 1]), live ([to_ >= from_]) hardware-annotated loop whose
    body writes a scope local ({!Affine.Local_write}) bound outside that loop, except for a
    [Workgroup_reduce] loop recognized as a licensed reassociable lane all-reduce
    ([reassociable id.tn] and {!Ll_accum.accum_local_update_parts}, gh-ocannl-1463). [fork_join]
    (default [false], hardware-thread semantics) states the C backends' execution model
    (gh-ocannl-1458): each pool-parallel [Grid] loop is one synchronous dispatch joined before the
    next statement ([Parallel_grid.parallel_grid_safe] declines escaping locals to serial), and code
    outside every [Grid] loop runs once, on the calling thread. Every other annotated loop renders
    serially, so no write can execute once per index of an uncovered dimension: the coverage rule
    and the outer-local hardware-loop rule count nothing, and of the write rules only a whole-node
    [Zero_out] of a materialized node under a [Grid] loop stays refused (every iteration zeroes the
    whole node). Does not prove iteration independence: an annotating pass proves it for the
    annotations it mints, and the renderer asks {!Ll_accum.unseparated_thread_write} of every
    binding it actually emits. *)

val validate_parallel_classified :
  warp_size:int ->
  reassociable:(Tnode.t -> bool) ->
  fork_join:bool ->
  Tnode.Placements.sealed ->
  t ->
  unit
(** Internal backend-facing variant of {!validate_parallel}: raises the violation
    {!val-parallel_violation} finds as a typed {!Schedule_outcome.Illegal_schedule} under
    [Backend_codegen]. Any other exception from beneath the check, an [Invalid_argument] included,
    propagates unclassified: it is a bug, not a schedule to decline. [warp_size] and [reassociable]
    are required here: the callers are the ones about to render, or to rank candidates for a
    backend, and know its shuffle width. *)

val lane_all_reduce_local_stmts : reassociable:(Tnode.t -> bool) -> t list -> scope_id option
(** The scope local that a [Workgroup_reduce] body, given as {!Ll_accum.strip_launch_guard} returns
    it, accumulates into, when it is one statement accumulating into a [reassociable] one: the
    licensed lane all-reduce. *)

val warp_reduce_cell_statement : index:Indexing.symbol -> t list -> Tnode.t option
(** The node that a [Workgroup_reduce] body, given as {!Ll_accum.strip_launch_guard} returns it,
    accumulates into, when it is one [Set] accumulating into a cell free of [index]: the shape a
    warp shuffle or workgroup collective renders. *)

val outer_local_write_in_hardware_loop :
  reassociable:(Tnode.t -> bool) ->
  active_loop:
    (index:Indexing.symbol -> axis:axis_type -> from_:int -> to_:int -> body:t -> axis_type option) ->
  t ->
  (Indexing.symbol * axis_type * scope_id) option
(** Shared single-pass outer-local write analysis (gh-ocannl-1463): returns the first live
    [(loop_symbol, axis, scope_id)] where a live [For_loop] selected by [active_loop] (returning
    [Some effective_axis]) contains a live [Set_local] to a scope local [id] not bound inside that
    loop ({!Ll_queries.local_bound_in_loop}), exempting only [Workgroup_reduce] loops recognized by
    {!lane_all_reduce_local} for [id]. Extracts {!Ll_queries.affine_relations} at most once, and
    only when [has_set_local] finds a candidate. Shared by {!val-parallel_violation} (which passes
    kernel-wide slot-maximum activity) and [Schedule.op_legality ?facts] (which gates strictly on
    the moved loop's own live extent [> 1]). *)

val has_set_local : t -> bool
(** Fast check whether [t] contains any [Set_local] statement (including inside [Local_scope]
    bodies), used to gate {!Ll_queries.affine_relations} extraction in {!val-parallel_violation} and
    [Parallel_chains.nest_hazards]. *)

val lane_all_reduce_local :
  reassociable:(Tnode.t -> bool) -> index:Indexing.symbol -> extent:int -> t -> scope_id option
(** Recognizes a [Workgroup_reduce] body whose single statement (after stripping any synthetic
    launch guard) accumulates into a reassociable scope local. Shared by {!val-parallel_violation}
    and [Schedule.decide_warp_reduce]. *)
