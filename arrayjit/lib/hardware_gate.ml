open Base
module Tn = Tnode

(** {2 The launch-geometry predicate (gh-ocannl-709)}

    Contract in hardware_gate.mli ([launch_geometry_excess]). Before it the pre-driver gate and
    autotune's seeding pre-filter ({!Autotune_core.Sketch_families}) encoded the caps independently:
    the gate covered five dimensions and the seeder pre-filtered exactly one of them, so a search
    could only learn the other four one wasted compile at a time. *)

type launch_geometry = {
  lg_grid_x : int option;
  lg_grid_y : int option;
  lg_grid_z : int option;
  lg_block_x : int option;
  lg_block_y : int option;
  lg_block_z : int option;
}

let unknown_launch_geometry =
  {
    lg_grid_x = None;
    lg_grid_y = None;
    lg_grid_z = None;
    lg_block_x = None;
    lg_block_y = None;
    lg_block_z = None;
  }

let launch_geometry_of_dims (dims : Low_level.launch_dims) =
  {
    lg_grid_x = Some dims.grid.(0);
    lg_grid_y = Some dims.grid.(1);
    lg_grid_z = Some dims.grid.(2);
    lg_block_x = Some dims.block.(0);
    lg_block_y = Some dims.block.(1);
    lg_block_z = Some dims.block.(2);
  }

type launch_excess = {
  lx_resource : Schedule_outcome.resource;
  lx_requested : int;
  lx_limit : int;
  lx_phrase : string;
}

let launch_geometry_excess ~(limits : Device_description.hardware_limits) (geom : launch_geometry) :
    launch_excess option =
  let wg f = Option.map limits.max_workgroup_dims ~f in
  let requests what requested limit =
    [%string "requests a %{what} of %{requested#Int}, exceeding the device limit of %{limit#Int}"]
  in
  (* Express the work-item bound in groups so even an unrepresentable product has an exact requested
     size and limit. An unknown block extent cannot refute a prediction. *)
  let work_items axis grid block resource =
    let bound, phrase =
      match (limits.max_work_items_per_dim, block) with
      | Some items, Some threads when threads > 0 ->
          ( Some (items / threads),
            fun requested limit ->
              let extent = requests (axis ^ " grid extent") requested limit in
              [%string
                "%{extent} groups at %{threads#Int} threads per group (%{items#Int} work items on \
                 %{axis})"] )
      | _ -> (None, requests axis)
    in
    (bound, grid, resource, phrase)
  in
  (* One row per hardware dimension, enumerated rather than hand-written per bound: an ungated
     dimension is a missing ROW, visible beside its neighbours, instead of an absence. That is how
     [gridDim.y] came to be ungated for a release (gh-ocannl-643 gated the fold,
     lukstafi/ocannl-staging#397 added the row blocks) and how the workgroup's per-dimension caps
     came to be missing entirely (gh-ocannl-679). *)
  let rows =
    [
      (* The workgroup's own dimensions: a separate hardware fact from the thread PRODUCT cap
         ([max_threads_per_workgroup], checked by the gate alone since it is not a geometry
         question), and CUDA's [.z] cap of 64 sits 16x below its product cap, so a legal-product
         workgroup with a deep [.z] passes every other check and dies at the driver. [Workgroup]
         slots are capped at 3, so these three rows are exhaustive. *)
      ( wg (fun (x, _, _) -> x),
        geom.lg_block_x,
        Schedule_outcome.Workgroup_x_extent,
        requests ".x workgroup extent" );
      ( wg (fun (_, y, _) -> y),
        geom.lg_block_y,
        Schedule_outcome.Workgroup_y_extent,
        requests ".y workgroup extent" );
      ( wg (fun (_, _, z) -> z),
        geom.lg_block_z,
        Schedule_outcome.Workgroup_z_extent,
        requests ".z workgroup extent" );
      (limits.max_grid_x, geom.lg_grid_x, Schedule_outcome.Grid_x_extent, requests ".x grid extent");
      (* [.y] is the grid slot-1 extent — the row-block count of a blocktiled matmul, which grows
         with the site's m-extent rather than with any fold: at [bm = 16] an m-extent past ~1M rows
         is already over the cap. *)
      (limits.max_grid_yz, geom.lg_grid_y, Schedule_outcome.Grid_y_extent, requests ".y grid extent");
      (* The [.z] grid fold (gh-ocannl-643) multiplies every Grid slot [>= 2] into [grid.(2)]. *)
      ( limits.max_grid_yz,
        geom.lg_grid_z,
        Schedule_outcome.Grid_z_extent,
        fun requested limit ->
          [%string
            "folds grid slots >= 2 to a .z extent of %{requested#Int}, exceeding the device limit \
             of %{limit#Int}"] );
      work_items ".x" geom.lg_grid_x geom.lg_block_x Schedule_outcome.Grid_x_extent;
      work_items ".y" geom.lg_grid_y geom.lg_block_y Schedule_outcome.Grid_y_extent;
      work_items ".z" geom.lg_grid_z geom.lg_block_z Schedule_outcome.Grid_z_extent;
    ]
  in
  List.find_map rows ~f:(fun (cap, requested, resource, phrase) ->
      match (cap, requested) with
      | Some limit, Some requested when requested > limit ->
          Some
            {
              lx_resource = resource;
              lx_requested = requested;
              lx_limit = limit;
              lx_phrase = phrase requested limit;
            }
      | _ -> None)

let slot_max (extents : int list list) k =
  List.fold extents ~init:1 ~f:(fun m l ->
      match List.nth (List.rev l) k with Some n -> max m n | None -> m)

(* The ONE encoding of the positional slot rule for a kernel whose nests' hardware loops have these
   extents (gh-ocannl-1133): per nest, its [Grid] and its [Workgroup] loop extents in NEST order,
   outermost first. Among a kernel's loops of one kind the innermost binds [.x], the next [.y], the
   next [.z], and [Grid] slots [>= 2] fold their PRODUCT onto [.z] — the seeding-side mirror of
   [Low_level.launch_dims], and like it, the maximum is taken PER SLOT across nests BEFORE the fold:
   the product of per-slot maxima, not the maximum of per-nest products, which differ as soon as two
   nests peak at different slots. [None] when that product overflows — no device launches it, and a
   wrapped product could read as a small one. The default annotators and the sketch families'
   predictions ([Autotune.matmul_launch_geometry] and [Autotune.conv_launch_geometry]) both read
   it. *)
let launch_geometry_of_nests (nests : (int list * int list) list) : launch_geometry option =
  let slot_max sel k = slot_max (List.map nests ~f:sel) k in
  let grid_slots = List.fold nests ~init:0 ~f:(fun m (grid, _) -> max m (List.length grid)) in
  Option.map
    (Indexing.Checked.Int.product (List.map (List.range 2 grid_slots) ~f:(slot_max fst)))
    ~f:(fun fold ->
      {
        lg_grid_x = Some (slot_max fst 0);
        lg_grid_y = Some (slot_max fst 1);
        lg_grid_z = Some fold;
        lg_block_x = Some (slot_max snd 0);
        lg_block_y = Some (slot_max snd 1);
        lg_block_z = Some (slot_max snd 2);
      })

(** {2 The hardware gate} *)

(* The emission scopes of [opt]'s [Tile_mma] statements, as [(d, a, b)] operand triples: one per
   statement, wherever it sits — duplicated by a materializing [Unroll] or [Partition], each copy is
   its own lexical scope (the kernel-scope scratch they share is the backend's per-kernel term over
   the whole list, gh-ocannl-1255). A recognized simdgroup-fragment scope is no exception:
   [C_syntax]'s fragment rendering accepts a reduction holding exactly ONE [Tile_mma] into the
   fragment, so its scope and that statement are one-to-one (and the fragment carries its target's
   storage precision, the [d] precision the hook is asked about). Fallbacks are not entered: they
   render instead of, not beside, the intrinsic. *)
let mma_emission_scopes (opt : Low_level.optimized) : (Tn.t * Tn.t * Tn.t) list =
  let open Low_level in
  let rec go acc = function
    | Tile_mma { d = d, _; a = a, _; b = b, _; _ } -> (d, a, b) :: acc
    | llc -> fold_stmt_children ~stmt:go ~scalar:(fun acc _ -> acc) ~init:acc llc
  in
  List.rev (go [] opt.llc)

(* Smallest multiple of [align] at least [bytes] in [[0, Int.max_value]], or [None] if [bytes < 0]
   or rounding up would overflow [int]. Computed via remainder rather than [(bytes + align - 1)] so
   an already-aligned value near [Int.max_value] never overflows spuriously. *)
let checked_align_up ~align bytes =
  Option.bind (Indexing.Checked.Int.in_range ~lo:0 bytes) ~f:(fun bytes ->
      if align <= 1 then Some bytes
      else
        let rem = bytes % align in
        if rem = 0 then Some bytes else Indexing.Checked.Int.add ~lo:0 bytes (align - rem))

(* Byte size of a staged tile multiplied by its software-pipeline depth (1 when unpipelined),
   leaving overflow handling to the caller. Per-node byte overflow still refuses through
   {!Tnode.size_in_bytes_peek}. *)
let checked_pipelined_tile_bytes ~pipelined (tn : Tn.t) : (int, int * int) Result.t =
  let single_bytes = Tn.size_in_bytes_peek tn in
  let copies =
    match Map.find pipelined tn with Some { Low_level.pt_depth; _ } -> pt_depth | None -> 1
  in
  match Indexing.Checked.Int.mul ~lo:0 copies single_bytes with
  | Some bytes -> Ok bytes
  | None -> Error (copies, single_bytes)

let checked_align_up_bytes ~what ~align bytes =
  match checked_align_up ~align bytes with
  | Some aligned -> aligned
  | None ->
      raise
      @@ Utils.User_error
           [%string
             "%{what}: byte size %{bytes#Int} aligned to %{align#Int} overflows int or is negative"]

let checked_add_bytes ~what a b =
  match Indexing.Checked.Int.add ~lo:0 a b with
  | Some sum -> sum
  | None ->
      raise
      @@ Utils.User_error
           [%string "%{what}: byte sum (%{a#Int} + %{b#Int}) overflows int or is negative"]

(* gh-ocannl-1330: one workgroup-shared array's charge, its declared bytes rounded up to the
   backend's allocation granule — Metal allocates each [threadgroup] array in 4-byte units, so exact
   sizes summed under-count odd-length [half] tiles. An empty allocation declares nothing. *)
let workgroup_allocation_bytes ~(capabilities : Device_description.codegen_capabilities) ~what bytes
    =
  let align = max 1 capabilities.Device_description.workgroup_allocation_alignment in
  checked_align_up_bytes ~what ~align bytes

(* The gate and the seeding predictions lay out the same allocations, including the backend's
   tile-MMA scratch once per kernel (gh-ocannl-1255, gh-ocannl-2372). Each array may carry a node
   label so refusals inside {!workgroup_memory_bytes} name the offending node even when overflow
   happens during allocation rounding or start-alignment padding. *)
let kernel_workgroup_bytes_labeled ~(capabilities : Device_description.codegen_capabilities)
    ~workgroup_threads ~arrays ~mma_triples =
  let alloc_what = function
    | None -> "Schedule.workgroup_allocation_bytes"
    | Some node_name -> Printf.sprintf "Schedule.workgroup_memory_bytes: tensor node %s" node_name
  in
  let sum_what = function
    | None -> "Schedule.kernel_workgroup_bytes"
    | Some node_name -> Printf.sprintf "Schedule.workgroup_memory_bytes: tensor node %s" node_name
  in
  let alloc ~label bytes =
    workgroup_allocation_bytes ~capabilities ~what:(alloc_what label) bytes
  in
  let scratch =
    capabilities.Device_description.mma_kernel_workgroup_bytes ~workgroup_threads
      ~triples:mma_triples
  in
  let align = capabilities.Device_description.workgroup_start_alignment in
  if align <= 1 then
    List.fold arrays ~init:(alloc ~label:None scratch) ~f:(fun acc (label, bytes) ->
        checked_add_bytes ~what:(sum_what label) acc (alloc ~label bytes))
  else
    (* The compiler chooses the order of the arrays. Charging each array through the aligned start
       of its successor and removing the least possible final padding gives the largest footprint
       over those orders (gh-ocannl-2465). Zero bytes contribute no array. *)
    let padded, trailing =
      List.fold ((None, scratch) :: arrays)
        ~init:(0, align - 1)
        ~f:(fun (total, trailing) (label, bytes) ->
          let bytes = alloc ~label bytes in
          if bytes = 0 then (total, trailing)
          else
            let what = sum_what label in
            let padded = checked_align_up_bytes ~what ~align bytes in
            let total = checked_add_bytes ~what total padded in
            (total, Int.min trailing (padded - bytes)))
    in
    Int.max 0 (padded - trailing)

let kernel_workgroup_bytes ~(capabilities : Device_description.codegen_capabilities)
    ~workgroup_threads ~arrays ~mma_triples =
  kernel_workgroup_bytes_labeled ~capabilities ~workgroup_threads
    ~arrays:(List.map arrays ~f:(fun bytes -> (None, bytes)))
    ~mma_triples

let workgroup_memory_bytes ~(capabilities : Device_description.codegen_capabilities)
    (opt : Low_level.optimized) : int =
  let node_name tn = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn) in
  let staged =
    Set.fold opt.workgroup_shared ~init:[] ~f:(fun acc tn ->
        (* A pipelined tile is allocated as [pt_depth] rotating copies (gh-ocannl-487): the IR-level
           dims stay single-copy, so the accounting multiplies here, matching the codegen
           declaration — one array of [pt_depth] copies. *)
        let name = node_name tn in
        let tile_bytes =
          match checked_pipelined_tile_bytes ~pipelined:opt.Low_level.pipelined tn with
          | Ok bytes -> bytes
          | Error (copies, single_bytes) ->
              raise
              @@ Utils.User_error
                   [%string
                     "Schedule.workgroup_memory_bytes: tensor node %{name}: pipelined \
                      workgroup-shared byte size (%{copies#Int} copies * %{single_bytes#Int} \
                      bytes) overflows int"]
        in
        (Some name, tile_bytes) :: acc)
    |> List.rev
  in
  let prec (tn : Tn.t) = Lazy.force tn.Tn.storage_prec in
  (* gh-ocannl-1168: the per-simdgroup partials of each lane all-reduce site that may stage them,
     one declaration per site (a duplicated copy is its own site). The local resides at its compute
     or its accumulator precision, whichever the renderer's census decides; counting the larger
     keeps the estimate an upper bound (at f32 the two coincide on every GPU backend). *)
  let partials =
    List.filter_map
      (Low_level.lane_all_reduce_sites ~reassociable:Online_softmax.reassociable_local opt.llc)
      ~f:(fun site ->
        if not site.Low_level.lar_cross_simdgroup then None
        else
          let bytes p =
            capabilities.Device_description.lane_all_reduce_workgroup_bytes ~extent:site.lar_extent
              ~prec:p
          in
          let tn = site.lar_local.Low_level.tn in
          let p = prec tn in
          Some
            ( Some (node_name tn),
              max (bytes (capabilities.compute_prec p)) (bytes (capabilities.accum_prec p)) ))
  in
  (* gh-ocannl-1452: the per-warp partials of each warp-shuffle reduction into a cell, one
     declaration per site, at the accumulator residency of the cell's storage precision — the
     precision [C_syntax.try_warp_reduce] stages them at. *)
  let warp_partials =
    List.map
      (Low_level.warp_reduce_cell_sites ~reassociable:Online_softmax.reassociable_local opt.llc)
      ~f:(fun site ->
        let tn = site.Low_level.wrc_cell in
        ( Some (node_name tn),
          capabilities.Device_description.warp_reduce_workgroup_bytes
            ~extent:site.Low_level.wrc_extent
            ~prec:(capabilities.accum_prec (prec tn)) ))
  in
  let workgroup_threads = Low_level.launch_block_threads (Low_level.launch_dims opt.llc) in
  kernel_workgroup_bytes_labeled ~capabilities ~workgroup_threads
    ~arrays:(staged @ partials @ warp_partials)
    ~mma_triples:(List.map (mma_emission_scopes opt) ~f:(fun (d, a, b) -> (prec d, prec a, prec b)))

(* gh-ocannl-1313: the per-work-item scratch the kernel declares — the function-scope arrays
   [C_syntax]'s [local_decls] emits, one per [Local]-settling node of the kernel's traced store,
   sized [num_elems] at its storage precision — less the workgroup-shared tiles, which it declares
   once per workgroup instead. Read with [Tnode.Placements.seal_node] and {!Tn.size_in_bytes_peek},
   so asking settles no placement; the size comes from the node's dims and storage precision, which
   every backend's codegen of the kernel reads too: HIP is the only backend running this check, and
   it leaves the node as every other backend's compile does. An upper estimate of the arrays: on the
   CPU backends a pool-parallel [Grid] loop declares its privatized locals per chunk instead, and on
   Metal a rendered simdgroup fragment suppresses its array, both rendering decisions taken after
   this point. A device compiler may still drop an array it can prove dead; the GPT-2 step that
   motivated this declared 360452 bytes against hiprtc's measured frame of 360544. *)
let thread_private_bytes (opt : Low_level.optimized) : int =
  let plc = opt.optimize_ctx.placements in
  Map.fold opt.traced_store ~init:0 ~f:(fun ~key:tn ~data:_ acc ->
      if
        Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.Local
        && not (Set.mem opt.workgroup_shared tn)
      then
        let tn_bytes = Tn.size_in_bytes_peek tn in
        match Indexing.Checked.Int.add ~lo:0 acc tn_bytes with
        | Some total -> total
        | None ->
            let node_name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn) in
            raise
            @@ Utils.User_error
                 [%string
                   "Schedule.thread_private_bytes: total per-work-item scratch byte size overflows \
                    int when adding tensor node %{node_name} (%{acc#Int} + %{tn_bytes#Int})"]
      else acc)

(* gh-ocannl-1330: the test seam over the capabilities the gate judges by, one value per domain like
   [Autotune.Seam] (which this module cannot reuse: [Autotune] depends on it). The default is the
   identity and no configuration selects anything else. *)
let gate_capabilities_seam :
    (Device_description.codegen_capabilities -> Device_description.codegen_capabilities)
    Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () -> Fn.id)

let with_gate_capabilities adjust ~f =
  let prior = Stdlib.Domain.DLS.get gate_capabilities_seam in
  Stdlib.Domain.DLS.set gate_capabilities_seam adjust;
  Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set gate_capabilities_seam prior)

let check_hardware_limits_classified ~name ~(limits : Device_description.hardware_limits)
    ~capabilities (opt : Low_level.optimized) : unit =
  let capabilities = (Stdlib.Domain.DLS.get gate_capabilities_seam) capabilities in
  (* Even cc may turn a Grid extent into a host-pool chunk count. Refuse before scratch sizing,
     independently of the optional device limits. *)
  let dims, block_product =
    match Low_level.checked_launch_dims opt.llc with
    | Some launch -> launch
    | None ->
        raise
          (Schedule_outcome.Cause_at
             ( Hardware_limits,
               Illegal_schedule
                 {
                   check = "launch_size_overflow";
                   detail =
                     [%string "Schedule: kernel %{name} launch size exceeds the integer range"];
                 } ))
  in
  let exceeded resource ~requested ~limit detail =
    raise
      (Schedule_outcome.Cause_at
         ( Schedule_outcome.Hardware_limits,
           Schedule_outcome.Resource_exceeded { resource; requested; limit = Some limit; detail } ))
  in
  Option.iter limits.max_threads_per_workgroup ~f:(fun max_threads ->
      if block_product > max_threads then
        let detail =
          [%string
            "Schedule: kernel %{name} requests a workgroup of %{block_product#Int} threads, \
             exceeding the device limit of %{max_threads#Int} threads per workgroup"]
        in
        exceeded Schedule_outcome.Workgroup_threads ~requested:block_product ~limit:max_threads
          detail);
  Option.iter limits.max_workgroup_memory_bytes ~f:(fun max_bytes ->
      let shared_bytes = workgroup_memory_bytes ~capabilities opt in
      if shared_bytes > max_bytes then
        let detail =
          [%string
            "Schedule: kernel %{name} stages %{shared_bytes#Int} bytes of workgroup-shared tiles, \
             tile-MMA scope scratch, lane all-reduce and warp-reduce partials, exceeding the \
             device limit of %{max_bytes#Int} bytes"]
        in
        exceeded Schedule_outcome.Workgroup_memory ~requested:shared_bytes ~limit:max_bytes detail);
  (* gh-ocannl-1313: past this the device compiler refuses the kernel, untyped and only after
     compiling all of it — 52 s for hiprtc on a GPT-2 training step's serial base form. *)
  Option.iter limits.max_thread_private_bytes ~f:(fun max_bytes ->
      let private_bytes = thread_private_bytes opt in
      if private_bytes > max_bytes then
        let detail =
          [%string
            "Schedule: kernel %{name} declares %{private_bytes#Int} bytes of per-work-item scratch \
             (its Local arrays), exceeding the %{max_bytes#Int} bytes the device compiler's frame \
             limit leaves for them"]
        in
        exceeded Schedule_outcome.Thread_scratch ~requested:private_bytes ~limit:max_bytes detail);
  (* {3 The launch geometry}

     Delegated to {!launch_geometry_excess} — the one static reading of the device's per-dimension
     caps, which autotune's seeding pre-filter consults on its predicted geometry (gh-ocannl-709) so
     the two cannot disagree about what a device permits. What is local to the gate is only where
     the geometry comes from: the lowered code.

     [validate_parallel] deliberately accepts any launch geometry (it is backend-independent), so
     this is where an over-cap launch is refused before it reaches the driver — covering hand-built
     schedules and future annotators, not only the autotune seeds (which pre-filter against the same
     predicate, and whose block extents the annotators clamp against the same
     [max_workgroup_dims]). *)
  Option.iter
    (launch_geometry_excess ~limits (launch_geometry_of_dims dims))
    ~f:(fun { lx_resource; lx_requested; lx_limit; lx_phrase } ->
      exceeded lx_resource ~requested:lx_requested ~limit:lx_limit
        [%string "Schedule: kernel %{name} %{lx_phrase}"])

let check_hardware_limits ~name ~limits ~capabilities opt =
  match check_hardware_limits_classified ~name ~limits ~capabilities opt with
  | () -> ()
  | exception Schedule_outcome.Cause_at (_, cause) -> Schedule_outcome.raise_cause cause
