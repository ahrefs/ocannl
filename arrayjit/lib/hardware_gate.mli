(** What a lowered kernel asks of a device, and whether the device's limits permit it: the launch
    geometry, the workgroup-shared and per-work-item bytes, and the pre-driver gate over them. It
    judges a kernel and transforms none; {!Schedule} includes it. *)

open Base

type launch_geometry = {
  lg_grid_x : int option;
  lg_grid_y : int option;
  lg_grid_z : int option;
  lg_block_x : int option;
  lg_block_y : int option;
  lg_block_z : int option;
}
(** As much of a candidate's launch geometry as its caller knows (gh-ocannl-709): the three grid and
    three workgroup dimensions. [None] exempts an unpredicted dimension.
    {!check_hardware_limits_classified} fills all six from the lowered code
    ({!launch_geometry_of_dims}); autotune's seeding pre-filter predicts what it can from the
    parameters it is about to commit to. A prediction is a {e lower bound} — it describes the site's
    own nest, while {!Low_level.val-launch_dims} maxes over the kernel's zeroing and companion nests
    too — so an under-prediction costs a compile the gate then declines, and only an over-prediction
    could withhold a legal candidate. *)

val unknown_launch_geometry : launch_geometry
(** All-[None]: predicts nothing, refuses nothing. The base a family builds its prediction on. *)

val launch_geometry_of_dims : Low_level.launch_dims -> launch_geometry
(** The geometry a lowered kernel will actually launch with — every field [Some]. *)

val launch_geometry_of_nests : (int list * int list) list -> launch_geometry option
(** The geometry a kernel launches with when its nests' hardware loops have these extents — per
    nest, its [Grid] and its [Workgroup] loop extents in nest order, outermost first
    (gh-ocannl-1133). The one encoding of the positional slot rule outside
    {!Low_level.val-launch_dims}, which reads the same rule off lowered code: among loops of one
    kind the innermost binds [.x], the next [.y], the next [.z]; the maximum is taken per slot
    across nests, and [Grid] slots [>= 2] fold the product of their per-slot maxima onto [.z]. Every
    field is [Some]; [None] when that product overflows. The default annotators' lane plans and the
    sketch families' predictions ({!Autotune.matmul_launch_geometry} /
    {!Autotune.conv_launch_geometry}) both read it. *)

val slot_max : int list list -> int -> int
(** One launch slot's size across nests: the maximum of the [k]-th innermost entry of each extent
    list, 1 where none has one. *)

type launch_excess = {
  lx_resource : Schedule_outcome.resource;
  lx_requested : int;
  lx_limit : int;
  lx_phrase : string;
}
(** The first dimension of a geometry the device refuses. [lx_phrase] is the verb phrase both
    callers render — e.g.
    ["requests a .z workgroup extent of 128, exceeding the device limit of 64"] — so a gate [detail]
    and a seeding refutation witness say the same thing about the same candidate. *)

val launch_geometry_excess :
  limits:Device_description.hardware_limits -> launch_geometry -> launch_excess option
(** The one static reading of a device's per-dimension launch caps (gh-ocannl-709), consulted both
    by {!check_hardware_limits_classified} (on the lowered code's geometry) and by autotune's
    seeding pre-filter (on a candidate's predicted geometry), so the two cannot disagree about what
    a device permits and a cap is never encoded twice. [None] = every predicted dimension fits. Rows
    are tested in the order [.x]/[.y]/[.z] workgroup, then grid, then work items per axis (reported
    in groups at the predicted workgroup extent). A [None] cap
    ({!field:Device_description.max_workgroup_dims} on the C backends,
    {!field:Device_description.max_grid_yz} on Metal) exempts its dimensions. The workgroup thread
    PRODUCT is deliberately not a row: it is not a per-dimension geometry question, and only the
    gate checks it. *)

val checked_align_up : align:int -> int -> int option
(** Smallest multiple of [align] at least [bytes] in [[0, Int.max_value]], or [None] if [bytes < 0]
    or rounding up would overflow [int]. Shared by {!kernel_workgroup_bytes} and the pool/arena
    planners in [Backends], leaving fallback versus refusal to each caller. *)

val checked_pipelined_tile_bytes :
  pipelined:Low_level.pipelined_tile Map.M(Tnode).t -> Tnode.t -> (int, int * int) Result.t
(** Byte size of a staged tile multiplied by its software-pipeline depth ([1] when unpipelined):
    [Ok bytes] when the product fits in non-negative [int], or [Error (copies, single_bytes)] on
    overflow. Per-node byte overflow refuses via {!Tnode.size_in_bytes_peek}. Shared by
    {!workgroup_memory_bytes} and {!C_syntax.C_syntax.local_decl_bytes}. *)

val kernel_workgroup_bytes :
  capabilities:Device_description.codegen_capabilities ->
  workgroup_threads:int ->
  arrays:int list ->
  mma_triples:(Ops.prec * Ops.prec * Ops.prec) list ->
  int
(** The workgroup-shared charge of a kernel launching [workgroup_threads] threads per workgroup,
    declaring [arrays] (each one array's declared bytes) and tile-MMA emission scopes of the
    [(d, a, b)] storage triples [mma_triples]. The allocations include the backend's per-kernel
    {!field:Device_description.mma_kernel_workgroup_bytes} over [workgroup_threads] and the triples
    (gh-ocannl-1255, gh-ocannl-2372). Each size is rounded up to
    {!field:Device_description.workgroup_allocation_alignment} (gh-ocannl-1330), with
    {!field:Device_description.workgroup_start_alignment} padding between arrays, charged for the
    largest possible footprint across array orders (gh-ocannl-2465). Raises {!Utils.User_error} if
    any allocation size is negative or rounding or summing overflows [int].
    {!workgroup_memory_bytes} and the seeding predictions ([Sketch_families]) use the same charge.
*)

val workgroup_memory_bytes :
  capabilities:Device_description.codegen_capabilities -> Low_level.optimized -> int
(** The static workgroup-shared bytes the kernel will declare, charged by {!kernel_workgroup_bytes}
    (Metal rounds every [threadgroup] array up to 4 bytes, gh-ocannl-1330): its [workgroup_shared]
    tiles (a pipelined tile, one array of rotating copies, counted once per copy) plus, once for the
    kernel, the rendering backend's {!field:Device_description.mma_kernel_workgroup_bytes} over the
    launch's workgroup thread count and the storage triples of its tile-MMA emission scopes — Metal
    declares one 64-float staging scratch slot per simdgroup when any of them converts its
    destination boundary (gh-ocannl-1205, gh-ocannl-1255, gh-ocannl-2372). A scope is one [Tile_mma]
    statement, each copy listed where a loop transform duplicated it; a simdgroup-fragment scope is
    rendered only around exactly one [Tile_mma], so it is the same list. Plus, per lane all-reduce
    site that stages per-simdgroup partials ([Low_level.lane_all_reduce_sites]'
    [lar_cross_simdgroup], gh-ocannl-1168), the backend's
    {!field:Device_description.lane_all_reduce_workgroup_bytes} for its extent at the larger of its
    local's compute and accumulator precisions. Plus, per warp-shuffle reduction into a cell
    ([Low_level.warp_reduce_cell_sites], gh-ocannl-1452), the backend's
    {!field:Device_description.warp_reduce_workgroup_bytes} for its extent at the accumulator
    residency of the cell's storage precision: the per-warp partials its multi-warp form declares.
    Pass the compiling context's [Context.codegen_capabilities]; the capability-free
    {!Device_description.no_codegen_capabilities} counts the tiles alone. Sizes a node by
    {!Tnode.size_in_bytes_peek}, and raises {!Utils.User_error} (naming the node) if a pipelined
    tile's byte size or the running total overflows [int]. *)

val thread_private_bytes : Low_level.optimized -> int
(** The per-work-item scratch bytes the kernel will declare (gh-ocannl-1313): one function-scope
    array per node of its traced store that resolves to [Local] ({!Tnode.Placements.seal_node}),
    sized at its storage precision, workgroup-shared tiles excepted. Settles no placement; sizes a
    node by {!Tnode.size_in_bytes_peek}, from the dims and storage precision every backend's codegen
    of the kernel reads too, and raises {!Utils.User_error} (naming the node) if the running total
    overflows [int]. An upper estimate of what codegen declares — the CPU backends' per-chunk
    privatization and Metal's simdgroup fragments are rendering decisions that can drop arrays from
    the function scope — and of the device compiler's frame, which may drop an array it proves dead;
    checked by {!check_hardware_limits_classified} against {!Device_description.hardware_limits}'
    [max_thread_private_bytes]. *)

val check_hardware_limits :
  name:string ->
  limits:Device_description.hardware_limits ->
  capabilities:Device_description.codegen_capabilities ->
  Low_level.optimized ->
  unit
(** Validates the scheduled kernel [name] against the device limits, raising [Utils.User_error] on
    violation: the launch's workgroup size (the product of {!Low_level.val-launch_dims}' block
    dimensions) against {!field:Device_description.max_threads_per_workgroup}, the
    {!workgroup_memory_bytes} estimate against
    {!field:Device_description.max_workgroup_memory_bytes}, the {!thread_private_bytes} estimate
    against {!field:Device_description.max_thread_private_bytes}, and then the launch geometry
    dimension by dimension through the shared {!launch_geometry_excess} — the workgroup's
    [.x]/[.y]/[.z] extents against {!field:Device_description.max_workgroup_dims} (a separate
    hardware fact from the thread product: CUDA caps [maxThreadsDim.z] at 64 while the product cap
    is 1024 — gh-ocannl-679), and both smaller grid dimensions, the [.y] extent ([grid.(1)], a
    blocktiled matmul's row-block count) and the folded [.z] extent ([grid.(2)], the product of the
    Grid slots [>= 2] — gh-ocannl-643), against {!field:Device_description.max_grid_yz}. [grid.(0)]
    is checked against {!field:Device_description.max_grid_x} before narrowing to a driver argument.
    {!field:Device_description.max_work_items_per_dim} additionally bounds the product of grid and
    workgroup extents on each axis. Backend [compile] calls this after any [?lowered_transform] (or
    the default annotator, which already respects the limits), turning driver-level launch failures
    into early, named errors. A no-op for all-[None] limits. *)

val with_gate_capabilities :
  (Device_description.codegen_capabilities -> Device_description.codegen_capabilities) ->
  f:(unit -> 'a) ->
  'a
(** Test seam (gh-ocannl-1330): runs [f] with {!check_hardware_limits_classified} judging by
    [adjust capabilities] instead of the capabilities it is handed, in the calling domain only,
    restoring the previous adjustment on return or exception. The default is the identity and no
    configuration selects another. What it is for: reaching a refusal downstream of the gate (the
    driver's own) with a kernel the exact gate would refuse first —
    [test/operations/metal_threadgroup_overflow] removes the per-allocation rounding. Not a
    production seam: a schedule the gate misjudges is a defect of the estimate. *)

val check_hardware_limits_classified :
  name:string ->
  limits:Device_description.hardware_limits ->
  capabilities:Device_description.codegen_capabilities ->
  Low_level.optimized ->
  unit
(** Internal candidate-facing variant of {!check_hardware_limits}. Unrepresentable launch sizes are
    an [Illegal_schedule] at [Hardware_limits] even without device caps. Transports excess thread,
    workgroup-memory, per-work-item scratch ({!Schedule_outcome.Thread_scratch} at phase
    [Hardware_limits], before any codegen — the post-link HIP budget check reports the same resource
    at [Backend_link]), per-workgroup-dimension, [.y]-grid or folded-[.z]-grid requests as typed
    {!Schedule_outcome.Resource_exceeded} causes, one variant per launch dimension
    ({!Schedule_outcome.Workgroup_x_extent} .. {!Schedule_outcome.Grid_z_extent}) so an autotune
    search's declines group by the dimension that asked too much. *)
