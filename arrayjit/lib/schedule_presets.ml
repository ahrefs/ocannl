(** The default annotators. The race-freedom argument heads [Parallel_chains]. *)

open Base
open Schedule_transforms
open Parallel_chains
open Hardware_gate

(* The configured block size is a target; the device's capacity is a hard cap. Two hardware facts,
   not one (gh-ocannl-679): the workgroup's thread PRODUCT ([max_threads_per_workgroup]) and its
   per-dimension bound ([max_workgroup_dims]) — on CUDA the latter's [.z] entry is 16x below the
   former. The lane loop the annotators below choose lands on [.x], so clamping here covers that
   entry; a workgroup widened past one loop ({!plan_nest}) checks the [.y]/[.z] entries it reaches
   itself. That is what keeps [check_hardware_limits_classified] a backstop rather than the first
   line of defence. *)
let clamp_block_size ~(limits : Device_description.hardware_limits) block_size =
  let clamp cap n = Option.value_map cap ~default:n ~f:(min n) in
  clamp limits.max_threads_per_workgroup block_size
  |> clamp (Option.map limits.max_workgroup_dims ~f:(fun (x, _, _) -> x))

(* A short leading batch axis can strand an otherwise large GPU kernel on a handful of threadgroups.
   Look farther down the parallel path when a suffix supplies at least as many groups and more
   active lanes. Keep the Grid/Workgroup shape: the skipped loops remain serial. This selection MUST
   precede the ownership analysis, which proves the selected symbols rather than a larger tuple
   containing them. The same choice applies to expanded whole-node zeros. *)
let gpu_parallel_suffix ~block_size ~min_parallel ~extent chain =
  let score = function a :: b :: _ -> extent a * min block_size (extent b) | _ -> 0 in
  match chain with
  | first :: _ :: _ when extent first < min_parallel ->
      let rec choose best = function
        | _ :: _ :: _ as rest ->
            let best =
              if extent (List.hd_exn rest) >= extent (List.hd_exn best) && score rest > score best
              then rest
              else best
            in
            choose best (List.tl_exn rest)
        | _ -> best
      in
      choose chain chain
  | _ -> chain

(* Config [gpu_schedule_workgroup_fill]: the thread count below which a lane plan widens its
   workgroup with the loops just above the lane ({!plan_nest}). Default 256, from the gh-ocannl-1133
   measurement (lukstafi/ocannl-staging#909, ahrefs/ocannl#1133): on HIP (gfx1151) a one-dimensional
   32-lane workgroup over a (b, s, h, d) projection runs at half the speed of a (h, d) = 8 x 32 one,
   while CUDA measures the two within 0.5% of each other. *)
let gpu_schedule_workgroup_fill () = Utils.registered_int ~arg_name:"gpu_schedule_workgroup_fill"

(** {2 The parallel-prefix launch plan (gh-ocannl-1133)}

    The presets above map exactly two loops of a nest, one [Grid] and one [Workgroup], whatever the
    proved chain offers: the q/k/v projections of a [(b, s, h, d)] output ran on 1024 threads, and a
    second loop longer than the block size kept its outer part [Serial]. A {e lane plan} maps every
    loop of a proved chain instead: the leading loops [Grid] (slots [>= 2] fold onto [.z]), the
    trailing one the [Workgroup] lane — split [Grid] outer x [Workgroup] inner past the block size,
    never [Serial] outer — and, while the workgroup holds fewer than [fill] threads, the loops just
    above the lane join it as further [Workgroup] slots (at most three, the product within the block
    size and each extent within its dimension's cap).

    A plan is chosen for ALREADY PROVED chains: the ownership analysis proves the exact tuple of
    chain symbols, which is the thread identity whichever hardware slot each symbol lands on, so
    mapping more of a proved chain asks nothing further of it. What the plan must add is the
    kernel-global COVERAGE rule of [Low_level.validate_parallel]: every chain-carrying nest of the
    kernel needs the same number of [Grid] and of [Workgroup] loops (one common topology), or some
    nest's writes miss a slot another nest activates. {!unify_candidates} finds that topology or
    declines. *)

type lane_plan = {
  lp_grid : (Indexing.symbol * int) list;  (** Retyped [Grid], outermost first. *)
  lp_block : (Indexing.symbol * int) list;
      (** Retyped [Workgroup], outermost first; with [lp_split], the one loop that is split. *)
  lp_split : int option;
      (** [Some factor]: the single [lp_block] loop is split [Grid] outer x [Workgroup] inner. *)
}

let plan_grid_extents p =
  List.map p.lp_grid ~f:snd
  @ match (p.lp_split, p.lp_block) with Some f, [ (_, n) ] -> [ (n + f - 1) / f ] | _ -> []

let plan_block_extents p =
  match (p.lp_split, p.lp_block) with Some f, [ _ ] -> [ f ] | _ -> List.map p.lp_block ~f:snd

let plan_topology p = (List.length (plan_grid_extents p), List.length (plan_block_extents p))

let plan_ops p =
  List.map p.lp_grid ~f:(fun (axis, _) -> Retype { axis; ty = Low_level.Grid })
  @
  match (p.lp_split, p.lp_block) with
  | Some factor, [ (axis, _) ] ->
      let op, _, _ = split ~axis ~factor ~outer:Low_level.Grid ~inner:Low_level.Workgroup in
      [ op ]
  | _ -> List.map p.lp_block ~f:(fun (axis, _) -> Retype { axis; ty = Low_level.Workgroup })

(* The allocated threads of a plan's launch for this nest alone: groups times workgroup size. *)
let plan_threads p =
  Option.value ~default:Int.max_value
    (Indexing.Checked.Int.product (plan_grid_extents p @ plan_block_extents p))

(* One nest's plan over its proved [chain] ((symbol, extent), outermost first, non-empty).
   [max_block] caps the workgroup's loop count; [force_split] splits a lane that fits the block size
   anyway (factor = its extent, a one-block [Grid] outer), the one extra [Grid] slot a nest can grow
   to meet a common topology. A one-loop chain is always split, as the presets do. *)
let plan_nest ~block_size ~fill ~(limits : Device_description.hardware_limits) ~max_block
    ~force_split chain =
  let wg_cap k =
    Option.value_map limits.max_workgroup_dims ~default:Int.max_value ~f:(fun (x, y, z) ->
        match k with 0 -> x | 1 -> y | _ -> z)
  in
  match List.rev chain with
  (* invariant: [plan_chains] passes only nonempty chains to [unify_candidates]. *)
  | [] -> invalid_arg "Schedule.plan_nest: empty chain"
  | ((_, n) as lane) :: rev_rest ->
      if List.is_empty rev_rest || n > block_size || force_split then
        { lp_grid = List.rev rev_rest; lp_block = [ lane ]; lp_split = Some (min block_size n) }
      else
        (* Widen from the lane outwards; keep at least one loop on the grid. *)
        let rec widen block threads = function
          | ((_, e) as l) :: (_ :: _ as rest)
            when List.length block < max_block
                 && threads < fill
                 && threads * e <= block_size
                 && e <= wg_cap (List.length block) ->
              widen (l :: block) (threads * e) rest
          | rest -> { lp_grid = List.rev rest; lp_block = block; lp_split = None }
        in
        widen [ lane ] n rev_rest

(* Plan sets for every chain-carrying nest under ONE common hardware topology, in order of
   preference: each nest's own plan; every workgroup capped at the narrowest one (a nest that cannot
   reach a width keeps a narrower, mismatching one); one-loop workgroups; and one-loop workgroups
   where a nest one [Grid] slot short splits its lane ([force_split]). Only sets with a common
   topology are returned; {!plan_chains} takes the first whose union launch passes its checks. Nests
   of one dependency component have pointwise-equal chains (the alignment rule) and so receive
   identical plans in every set, which is what keeps chain position [k] the same thread coordinate
   in all of them. *)
let unify_candidates ~block_size ~fill ~limits (chains : (Indexing.symbol * int) list list) :
    lane_plan list list =
  let plan ~max_block ~force_split = plan_nest ~block_size ~fill ~limits ~max_block ~force_split in
  let uniform plans =
    match plans with
    | [] -> true
    | p0 :: rest -> List.for_all rest ~f:(fun p -> Poly.equal (plan_topology p) (plan_topology p0))
  in
  let at max_block = List.map chains ~f:(plan ~max_block ~force_split:false) in
  let own = at 3 in
  let narrowest = List.fold own ~init:3 ~f:(fun m p -> min m (snd (plan_topology p))) in
  let one = at 1 in
  let grids = List.fold one ~init:0 ~f:(fun m p -> max m (fst (plan_topology p))) in
  let split_short =
    List.map2_exn chains one ~f:(fun chain p ->
        if fst (plan_topology p) < grids then plan ~max_block:1 ~force_split:true chain else p)
  in
  List.filter ~f:uniform [ own; at narrowest; one; split_short ]

(* The presets' block size (config [gpu_schedule_block_size] unless given, clamped to the device's
   caps) and parallelism threshold (config [gpu_schedule_min_parallel] unless given), shared by
   {!default_gpu} and {!zero_expansion}.

   The threshold's default is 64 (was 1024): a kernel launches either way, so on GPU any real
   parallelism beats the serial 1x1 fallback — a single GPU thread is 1-2 orders of magnitude slower
   than a CPU core, and the "too small to pay for a launch" reasoning of the CPU preset's fan-out
   threshold does not transfer (there is no cheaper non-launching alternative). The remaining small
   threshold keeps sub-simdgroup-scale programs (tutorials, scalar tails) fully serial: their
   segments then coalesce back to a single kernel and fission's placement promotions are undone, so
   tiny programs keep byte-identical artifacts and context contents. *)
let preset_sizes ~limits ?block_size ?min_parallel () =
  let block_size =
    Option.value_or_thunk block_size ~default:(fun () ->
        Utils.registered_int ~arg_name:"gpu_schedule_block_size")
  in
  let block_size = clamp_block_size ~limits block_size in
  let min_parallel =
    Option.value_or_thunk min_parallel ~default:(fun () ->
        Utils.registered_int ~arg_name:"gpu_schedule_min_parallel")
  in
  (block_size, min_parallel)

(* The presets' two-loop mapping of a (possibly suffix-selected) chain of loop extents, as [(groups,
   lanes)] per launch: a lone loop is split into [Grid] blocks of at most [block_size] [Workgroup]
   lanes; a pair maps its first loop to groups and at most [block_size] of its second to lanes, a
   longer second loop's outer part staying [Serial]. {!two_loop_ops} states the mapping as ops. *)
let two_loop_geometry ~block_size = function
  | [] -> (0, 0)
  | [ n ] -> ((n + block_size - 1) / block_size, min block_size n)
  | n0 :: n1 :: _ -> (n0, min block_size n1)

let two_loop_ops ~block_size : (Indexing.symbol * int) list -> optop list = function
  | [] -> []
  | [ (s0, n0) ] ->
      let op, _, _ = split ~axis:s0 ~factor:(min block_size n0) ~outer:Grid ~inner:Workgroup in
      [ op ]
  | (s0, _) :: (s1, n1) :: _ ->
      if n1 <= block_size then
        [ Retype { axis = s0; ty = Grid }; Retype { axis = s1; ty = Workgroup } ]
      else
        let op, _, _ = split ~axis:s1 ~factor:block_size ~outer:Serial ~inner:Workgroup in
        [ Retype { axis = s0; ty = Grid }; op ]

(* The useful work a nest's mapping exposes: [(groups, active)] — [Grid] groups launched, and
   iterations executed by distinct threads (padding threads of a split tail are not work). *)
let plan_work p =
  ( Option.value ~default:Int.max_value (Indexing.Checked.Int.product (plan_grid_extents p)),
    Option.value ~default:Int.max_value
      (Indexing.Checked.Int.product (List.map (p.lp_grid @ p.lp_block) ~f:snd)) )

(* The same pair for the presets' two-loop mapping ({!two_loop_geometry}) of a chain: a lone loop's
   split tail pads lanes that are not work, and a longer second loop's outer [Serial] part does not
   count. *)
let preset_work ~block_size extents =
  let groups, lanes = two_loop_geometry ~block_size extents in
  match extents with [ n ] -> (groups, n) | _ -> (groups, groups * lanes)

(* Whether the lane plans are worth taking over the presets' proved plan: per participating nest no
   fewer groups and no fewer active threads, and more active threads somewhere. A construction
   heuristic, not a performance theorem — what it rules out is a wider plan that the alignment trim
   or the topology left doing LESS than the presets for some nest (the presets may have chosen a
   better-populated suffix pair, gh-ocannl-995), and a wider plan that is only a relabelling. *)
let lane_plans_gain ~block_size ~(preset : int list list) (plans : lane_plan option list) =
  let pairs = List.zip_exn preset plans in
  List.for_all pairs ~f:(fun (chain, p) ->
      let pg, pa = preset_work ~block_size chain in
      match p with
      | None -> pa = 0
      | Some p ->
          let g, a = plan_work p in
          g >= pg && a >= pa)
  && List.exists pairs ~f:(fun (chain, p) ->
      Option.exists p ~f:(fun p -> snd (plan_work p) > snd (preset_work ~block_size chain)))

(* The per-slot maxima of the plans' [Grid] and [Workgroup] extents, innermost slot first: what the
   kernel's launch allocates, before the [.z] fold. *)
let slot_maxima plans =
  let slots sel =
    let extents = List.map plans ~f:sel in
    let n = List.fold extents ~init:0 ~f:(fun m l -> max m (List.length l)) in
    List.init n ~f:(Hardware_gate.slot_max extents)
  in
  (slots plan_grid_extents, slots plan_block_extents)

(* The lane plans for per-nest chains (empty = a nest carrying none), when a common topology exists
   and the launch it asks for is one the kernel can use: per-nest [Some plan] / [None], aligned with
   [chains]. The launch takes each slot's maximum across nests, so three things are checked on that
   union rather than per nest: the device's per-dimension caps; the workgroup's thread PRODUCT,
   which per-slot maxima of differently shaped workgroups can push past the block size though no
   nest's own workgroup exceeds it ([32 x 8] beside [256 x 1] launches [256 x 8]); and the waste of
   a union of differently shaped grids -- a launch over twice the largest nest's own allocation
   spends most of its threads failing the guards of [Low_level.guard_annotated_extents] (a [(v, d)]
   weight gradient beside a [(b, s, d)] one: [1024 x 128] groups where each nest uses one row or one
   column of them). *)
let plan_chains ~block_size ~fill ~limits (chains : (Indexing.symbol * int) list list) :
    lane_plan option list option =
  let carrying = List.filter chains ~f:(Fn.non List.is_empty) in
  let usable plans =
    let* geometry =
      launch_geometry_of_nests
        (List.map plans ~f:(fun p -> (plan_grid_extents p, plan_block_extents p)))
    in
    let* () = Option.some_if (Option.is_none (launch_geometry_excess ~limits geometry)) () in
    let grid_slots, block_slots = slot_maxima plans in
    let* block_threads = Indexing.Checked.Int.product block_slots in
    let* grid_groups = Indexing.Checked.Int.product grid_slots in
    let* launched = Indexing.Checked.Int.mul grid_groups block_threads in
    let largest = List.fold plans ~init:0 ~f:(fun m p -> max m (plan_threads p)) in
    Option.some_if (block_threads <= block_size && launched / 2 <= largest) plans
  in
  let* plans = List.find_map (unify_candidates ~block_size ~fill ~limits carrying) ~f:usable in
  let rec zip chains plans =
    match (chains, plans) with
    | [], _ -> []
    | [] :: chains, plans -> None :: zip chains plans
    | _ :: chains, p :: plans -> Some p :: zip chains plans
    | _ :: _, [] -> assert false
  in
  Some (zip chains plans)

(* How the lane geometry treats a preamble reduction ({!path_loops}) -- config
   [gpu_lane_preamble_reduction] (gh-ocannl-1124): refused, the nest keeps its plain plan (the
   stage-1 rule); duplicated, every lane recomputes it serially (summation order unchanged);
   cooperative, the lanes compute it together where it spans their workgroup. *)
type lane_preamble_reduction = Preamble_refused | Preamble_duplicated | Preamble_cooperative
[@@deriving sexp_of, equal, enumerate]

(* A lane mode's config keyword, read by its parse, the cache key's resolution
   ({!resolve_search_shaping_value}) and {!default_schedule_fingerprint}. *)
let lane_preamble_reduction_name = function
  | Preamble_refused -> "refused"
  | Preamble_duplicated -> "duplicated"
  | Preamble_cooperative -> "cooperative"

(* A lane-mode keyword's parse over the modes [all] and their keywords [name]: [Some None] is
   [auto]; [None] is no mode. The value is canonical: stripped and lowercased. *)
let lane_mode_of_string all name = function
  | "auto" -> Some None
  | value ->
      Option.map (List.find all ~f:(fun mode -> String.equal (name mode) value)) ~f:Option.some

(* The keyword of a lane-mode setting, [auto] being [None]. *)
let lane_mode_keyword name = function None -> "auto" | Some mode -> name mode

let lane_preamble_reduction_of_string =
  lane_mode_of_string all_of_lane_preamble_reduction lane_preamble_reduction_name

let gpu_lane_preamble_reduction () =
  Utils.registered_keyword ~arg_name:"gpu_lane_preamble_reduction"
    ~expected:"auto, refused, duplicated or cooperative" ~parse:lane_preamble_reduction_of_string

(* [auto] resolves from the device's economics ({!Device_description.hardware_limits}'s
   [lane_scalar_recompute_cheap]): the lanes recompute each pair's scalar preamble ([p], [ds]) once
   per lane, which Metal and CUDA absorb and HIP does not (gh-ocannl-1124). *)
let resolve_lane_preamble_reduction (limits : Device_description.hardware_limits) = function
  | Some mode -> mode
  | None ->
      if limits.Device_description.lane_scalar_recompute_cheap then Preamble_cooperative
      else Preamble_refused

let lane_preamble_reduction_for limits =
  resolve_lane_preamble_reduction limits (gpu_lane_preamble_reduction ())

(* The most simdgroups a cooperative lane reduction may span -- config
   [gpu_lane_all_reduce_simdgroups] (gh-ocannl-1168): [auto] ([None]) or a positive count. At one
   simdgroup the all-reduce is a register butterfly; past it, each simdgroup's partial goes through
   workgroup-shared memory between two barriers per pair ([C_syntax.try_lane_all_reduce]). *)
let lane_all_reduce_simdgroups_of_string = function
  | "auto" -> Some None
  | other -> ( match Int.of_string_opt other with Some k when k >= 1 -> Some (Some k) | _ -> None)

let gpu_lane_all_reduce_simdgroups () =
  Utils.registered_keyword ~arg_name:"gpu_lane_all_reduce_simdgroups"
    ~expected:"auto or a positive integer" ~parse:lane_all_reduce_simdgroups_of_string

(* [auto] resolves from the device's measured economics ({!Device_description.hardware_limits}'s
   [lane_all_reduce_simdgroups]): one simdgroup wherever the barriers' cost was not measured to be
   repaid. *)
let resolve_lane_all_reduce_simdgroups (limits : Device_description.hardware_limits) = function
  | Some k -> k
  | None -> limits.Device_description.lane_all_reduce_simdgroups

let lane_all_reduce_simdgroups_for limits =
  resolve_lane_all_reduce_simdgroups limits (gpu_lane_all_reduce_simdgroups ())

(* How the default GPU schedule weighs its lane geometry -- config [gpu_serial_lanes]
   (gh-ocannl-1167): taken where a kernel admits it, and a reason for fission to cut a kernel
   ([cut]); taken where a kernel admits it, but no reason to cut ([admitted]); never taken
   ([off]). *)
type serial_lanes = Lanes_cut | Lanes_admitted | Lanes_off [@@deriving sexp_of, equal, enumerate]

let serial_lanes_name = function
  | Lanes_cut -> "cut"
  | Lanes_admitted -> "admitted"
  | Lanes_off -> "off"

let serial_lanes_of_string = lane_mode_of_string all_of_serial_lanes serial_lanes_name

let gpu_serial_lanes () =
  Utils.registered_keyword ~arg_name:"gpu_serial_lanes" ~expected:"auto, cut, admitted or off"
    ~parse:serial_lanes_of_string

(* [auto] resolves from the same economics as {!lane_preamble_reduction_for}. Every lane recomputes
   its nest's per-pair scalar preamble, which the plain plan pays once per thread over its channel
   loop. Where that is cheap (Metal, CUDA) lanes are worth a kernel boundary. Where it is not (HIP,
   gfx1151) the forward value pass still wins on lanes in its own kernel -- its plain plan walks the
   whole row in one thread -- but the fused backward's dV loses: cut from dK to keep its lanes, it
   took 2.30 ms beside dK's 1.03 ms, where the two merged on the plain plan take 1.72 ms
   (gh-ocannl-1167). *)
let resolve_serial_lanes (limits : Device_description.hardware_limits) = function
  | Some mode -> mode
  | None ->
      if limits.Device_description.lane_scalar_recompute_cheap then Lanes_cut else Lanes_admitted

let serial_lanes_for limits = resolve_serial_lanes limits (gpu_serial_lanes ())

(* gh-ocannl-1272: what a [Search_shaping] key's canonical value ([Utils.canonical_config_value])
   resolves to on the device [limits] describes, for [Utils.config_class_fingerprint ~resolve]. The
   [auto] lane modes resolve per device (above), so [cooperative] stated where [auto] resolves to it
   is the default; a block size is clamped to the device's caps before any schedule reads it. The
   keys are matched by name because the fingerprint walks the class's keys by name; any other key,
   and a value its parser rejects, passes through unchanged, which renders it (never under-keys). *)
let resolve_search_shaping_value (limits : Device_description.hardware_limits) ~key value =
  let resolved parse resolve render =
    Option.value_map (parse value) ~default:value ~f:(fun mode -> render (resolve limits mode))
  in
  match key with
  | "gpu_lane_preamble_reduction" ->
      resolved lane_preamble_reduction_of_string resolve_lane_preamble_reduction
        lane_preamble_reduction_name
  | "gpu_lane_all_reduce_simdgroups" ->
      resolved lane_all_reduce_simdgroups_of_string resolve_lane_all_reduce_simdgroups Int.to_string
  | "gpu_serial_lanes" -> resolved serial_lanes_of_string resolve_serial_lanes serial_lanes_name
  | "gpu_schedule_block_size" ->
      resolved Int.of_string_opt (fun limits n -> clamp_block_size ~limits n) Int.to_string
  | _ -> value

(* Lane geometry (gh-ocannl-1003 stage 1). A nest whose parallel loop sits under a serial loop past
   a lane-uniform preamble -- the online-softmax hoist's value pass, [for (b, s, h) { for t { p :=
   P[s, t]; for e { O[s, e] += p * V[t, e] } } }] -- has a plain path that stops at the preamble, so
   the presets' chain is two of the loops above [t] and the [e] loop runs serially inside every
   thread, a read-modify-write of [O] per key step. Here the chain extends through the preamble
   ({!path_loops}' [~lanes]) and uncapped: every chain loop above the serial loop becomes a [Grid]
   loop (slots [>= 2] fold onto [.z]) and the loop past the preamble a [Workgroup] lane, [Grid (b,
   s, h) -> Serial t -> Workgroup e]. A lane recomputes the uniform [p] into its own register and
   owns its [O] cells, which the same race analysis proves as for any chain: thread identity is the
   tuple of chain symbols, the serial loop runs whole and in program order inside every thread, and
   a cell two lanes could both touch is a cross-thread conflict that bails the analysis. So nothing
   new is asked of [Low_level.validate_parallel], which already takes a hardware loop under a serial
   one (its obligation is coverage: every materialized write sits under a loop of every active slot,
   which each lane nest's writes do by construction).

   The geometry is the shared lane planner's ({!plan_chains}) at a one-loop workgroup, so a lane
   past the block size is split [Grid] outer x [Workgroup] inner like any other plan's. Declines
   ([None], the other plans stand) unless every nest carrying a chain is such a lane nest and the
   planner finds them one common topology -- the slots must line up positionally for the coverage
   rule, and a kernel mixing a lane nest with a nest whose chain ends above its serial loop would
   leave that nest's writes uncovered on the lane's slot -- the launch fits the device's caps, the
   parallel size reaches [min_parallel], and the launch has strictly more threads than the plain
   plan's [standard_threads]. Cheap to ask of every kernel: without a nest whose lane path is longer
   than its plain path, it runs no analysis. GPU only: the CPU preset parallelizes one outermost
   loop across pool chunks, where a lane loop would only add structure that runs serially inside a
   chunk. Not taken at all unless [enabled] ({!serial_lanes_for}, gh-ocannl-1167). *)
let lane_geometry ~block_size ~min_parallel ~(limits : Device_description.hardware_limits)
    ~standard_threads ~(enabled : bool Lazy.t)
    ~(preamble_reduction : lane_preamble_reduction Lazy.t) ~(all_reduce_simdgroups : int Lazy.t)
    (opt : Low_level.optimized) : schedule option =
  let open Low_level in
  (* Here both treatments are asked for only where they can matter -- the gate where some statement
     has a lane path at all, the preamble treatment where that path holds a preamble reduction (only
     the fused backward mints one, gh-ocannl-1124). [gpu_serial_lanes] is also read by
     {!fission_keep_mapping} on the first merge probe of every fissioned GPU routine. *)
  let lane_path_beyond shorter =
    List.exists (flat_lines [ opt.llc ]) ~f:(fun stmt ->
        List.length (path_loops ~lanes:true ~preamble_reductions:true stmt)
        > List.length (shorter stmt))
  in
  let enabled = lane_path_beyond (fun stmt -> path_loops stmt) && Lazy.force enabled in
  let preamble_reduction =
    if enabled && lane_path_beyond (fun stmt -> path_loops ~lanes:true stmt) then
      Lazy.force preamble_reduction
    else Preamble_refused
  in
  let preamble_reductions =
    match preamble_reduction with
    | Preamble_refused -> false
    | Preamble_duplicated | Preamble_cooperative -> true
  in
  (* A path loop as its symbol and extent. *)
  let loop = function For_loop fc -> Some (fc.index, fc.to_ + 1) | _ -> None in
  if
    not
      (enabled
      && List.exists (flat_lines [ opt.llc ]) ~f:(fun stmt ->
          List.length (path_loops ~lanes:true ~preamble_reductions stmt)
          > List.length (path_loops stmt)))
  then None
  else
    match
      let chains =
        analyze_parallel_chains ~lanes:true ~preamble_reductions ~max_chain:Int.max_value opt
      in
      (fst (split_nests opt.optimize_ctx.placements opt.llc), chains)
    with
    | exception Bail -> None
    | nests, chains -> (
        (* A lane chain ends in a loop the plain path does not reach, with a grid loop above it. *)
        let lane_of nest chain =
          match List.rev (chain_loops chain) with
          | ((lane, _) as lane_loop) :: (_ :: _ as rev_grid)
            when not
                   (List.exists (path_loops nest) ~f:(fun l ->
                        Option.exists (loop l) ~f:(fun (s, _) -> Indexing.equal_symbol s lane))) ->
              Some (List.rev rev_grid, lane_loop)
          | _ -> None
        in
        let carrying =
          List.filter (List.zip_exn nests chains) ~f:(fun (_, c) -> not (List.is_empty c))
        in
        let lanes = List.map carrying ~f:(fun (n, chain) -> lane_of n.n_loops chain) in
        match Option.all lanes with
        | None | Some [] -> None
        | Some lanes -> (
            (* The shared lane planner at a one-loop workgroup: the loops above the serial loop on
               the grid, the lane on the workgroup (split, [Grid] outer, past the block size), one
               common topology across the lane nests and a launch within the device's caps. *)
            match
              plan_chains ~block_size ~fill:1 ~limits
                (List.map lanes ~f:(fun (grid, lane) -> grid @ [ lane ]))
            with
            | None -> None
            | Some plans ->
                let plans = List.filter_opt plans in
                let threads = List.fold plans ~init:0 ~f:(fun m p -> max m (plan_threads p)) in
                if max_parallel_size chains < min_parallel || threads <= standard_threads then None
                else (
                  crosscheck_scratch_containment opt chains;
                  (* The cooperative preamble reductions (gh-ocannl-1124): a reduction whose extent
                     is the lane's whole workgroup (the lane unsplit) is retyped [Workgroup_reduce],
                     so it shares the lane's workgroup slot -- the output lanes' physical layout, no
                     lane axis of its own -- and the renderer computes it as an all-reduce leaving the
                     sum in every lane ([C_syntax.try_lane_all_reduce]: a butterfly per simdgroup,
                     past one the partials through shared memory), or, where the
                     renderer still cannot shuffle, as the serial loop every lane runs whole. *)
                  (* Under [cooperative] every admitted reduction is retyped or the lanes are
                     declined: a reduction the renderer could not all-reduce -- not exactly the
                     lane's unsplit extent, or that extent not [k] whole simdgroups
                     ({!Device_description.hardware_limits}' [simdgroup_width]) for [k] up to
                     [all_reduce_simdgroups] (gh-ocannl-1168: past one simdgroup the all-reduce
                     pays two barriers per pair, so a device takes it only where measured) --
                     would run serially in every lane, the duplicated arm measured as a regression,
                     and the plain plan is today's behaviour. *)
                  let cooperative =
                    match preamble_reduction with
                    | Preamble_refused | Preamble_duplicated -> Some []
                    | Preamble_cooperative ->
                        let spans width =
                          match limits.simdgroup_width with
                          | Some simd when simd > 0 && width % simd = 0 ->
                              let k = width / simd in
                              k >= 1 && k <= Lazy.force all_reduce_simdgroups
                          | _ -> false
                        in
                        Option.all
                          (List.concat
                             (List.map2_exn (List.zip_exn carrying lanes) plans
                                ~f:(fun ((n, _), (_, (lane, _))) p ->
                                  let width =
                                    match (p.lp_split, p.lp_block) with
                                    | None, [ (_, width) ] when spans width -> Some width
                                    | _ -> None
                                  in
                                  List.map (lane_preamble_reductions ~lane n.n_loops)
                                    ~f:(fun (axis, extent) ->
                                      Option.some_if
                                        (Option.equal Int.equal width (Some extent))
                                        (Retype { axis; ty = Workgroup_reduce })))))
                  in
                  Option.map cooperative ~f:(fun cooperative ->
                      List.concat_map plans ~f:plan_ops @ cooperative))))

(* The default GPU preset's cooperative fold: [Some] schedule when [opt] is one fold nest the
   backend's MMA units can take (the conditions in the [Fold_mma] section comment above
   [apply_fold_mma]), and the transform itself, dry-run here, accepts it. *)
let fold_mma_schedule ~(limits : Device_description.hardware_limits) (opt : Low_level.optimized) :
    schedule option =
  let* mma = limits.Device_description.mma in
  let width = mma.Device_description.mma_simd_width in
  let* tm, tn, tk =
    List.Assoc.find mma.Device_description.mma_format_tiles
      (Device_description.Mma_f32, Device_description.Mma_f32, Device_description.Mma_f32)
      ~equal:Device_description.equal_mma_format_triple
  in
  let* site =
    match Low_level.nonempty_stmts opt.Low_level.llc with
    | [ stmt ] -> find_fold_site stmt
    | _ -> None
  in
  let q_loop =
    List.find_exn site.fs_rows ~f:(fun r -> Indexing.equal_symbol r.index site.fs_query)
  in
  let f32 (tn : Tn.t) = Ops.equal_prec (Lazy.force tn.Tn.storage_prec) Ops.single in
  let scan_stmts =
    List.concat_map site.fs_body ~f:(function
      | Low_level.Scan_loop sc -> Low_level.nonempty_stmts sc.body
      | _ -> [])
  in
  let* _, j_to, _, d_to, (x_tn, _), (y_tn, _), _ =
    List.find_map scan_stmts ~f:(fold_score_nest ~s_tile:site.fs_s)
  in
  let* _, e_to, _, _, (v_tn, _) =
    List.find_map scan_stmts ~f:(fold_value_nest ~s_tile:site.fs_s ~u_tile:site.fs_u)
  in
  let bk = j_to + 1 and dq = d_to + 1 and dv = e_to + 1 in
  let divides t n = n % t = 0 in
  let shared_bytes = 4 * width * (bk + dv) in
  let ok =
    List.for_all [ x_tn; y_tn; v_tn; site.fs_s; site.fs_u ] ~f:f32
    && (q_loop.to_ + 1) % width = 0
    && divides tm width && divides tn bk && divides tk dq && divides tn dv && divides tk bk
    && Option.for_all limits.Device_description.max_workgroup_memory_bytes ~f:(fun m ->
        shared_bytes <= m)
  in
  let* () = Option.some_if ok () in
  let op, lane, block = fold_mma ~query:site.fs_query ~width in
  (* The conditions above are predictions; the verdict is the transform's own. The op is applied and
     a refusal -- [tensorize_llc] declining a micro-kernel whose value operand the query
     substitution makes lane-dependent, say -- keeps the scalar presets rather than failing the
     compile. The launch the rewritten nest requests (every row loop a [Grid] axis) is read against
     the device's caps here, for the same reason: a fold the driver would refuse is not a schedule
     to select. *)
  match apply_fold_mma ~query:site.fs_query ~lane ~block ~width opt with
  | Error _ -> None
  | Ok folded ->
      Option.some_if
        (Option.is_none
           (launch_geometry_excess ~limits
              (launch_geometry_of_dims (Low_level.launch_dims folded.Low_level.llc))))
        [ op ]

(* The presets' proved two-loop schedule, the thread count of its launch (1 when it stays serial)
   and its per-nest chains ([None] when it stays serial): the fallback of the lane plans below. *)
let two_loop_plan ~block_size ~min_parallel (opt : Low_level.optimized) =
  try
    let selection_changed = ref false in
    let select_chain chain =
      let selected =
        gpu_parallel_suffix ~block_size ~min_parallel ~extent:(fun l -> l.cl_extent) chain
      in
      (* The selector returns the original list or one of its tails. Preserve that fact so ordinary
         rank-two/large-leading nests do not pay for the same affine proof twice. *)
      if not (phys_equal selected chain) then selection_changed := true;
      selected
    in
    let original = lazy (analyze_parallel_chains opt) in
    let selected =
      try analyze_parallel_chains ~select_chain opt
      with Bail -> if !selection_changed then Lazy.force original else raise Bail
    in
    (* Alignment can remove the axis which made a suffix attractive. Compare the proved geometry,
       not the proposal: retaining a short singleton can otherwise turn a parallel original into a
       serial kernel, or reduce its group count even above the threshold. *)
    let geometry chain = two_loop_geometry ~block_size (List.map (chain_loops chain) ~f:snd) in
    let chains =
      if not !selection_changed then selected
      else
        try
          let original = Lazy.force original in
          if
            (max_parallel_size selected < min_parallel && max_parallel_size original >= min_parallel)
            || List.exists2_exn selected original ~f:(fun selected original ->
                let sg, sb = geometry selected and og, ob = geometry original in
                sg < og || sg * sb < og * ob)
          then original
          else selected
        with Bail -> selected
    in
    crosscheck_scratch_containment opt chains;
    if max_parallel_size chains < min_parallel then ([], 1, None)
    else
      (* Emit per-nest ops. Every annotated nest contributes exactly one Grid and one Workgroup
         loop, so hardware slots are uniform ([.x] of each kind) across nests and every materialized
         write covers all active dimensions ([validate_parallel]'s requirement). *)
      ( List.concat_map chains ~f:(fun chain -> two_loop_ops ~block_size (chain_loops chain)),
        List.fold chains ~init:1 ~f:(fun m chain ->
            let g, b = geometry chain in
            max m (g * b)),
        Some chains )
  with Bail -> ([], 1, None)

(* The lane plans over the uncapped proved chains (gh-ocannl-1133). The chains are proposed whole
   BEFORE the ownership and alignment analysis, which proves exactly the tuples it returns; the
   plans then map every loop of those, never a subset of a proved tuple. Declines to the two-loop
   plan on a failed proof, no common topology, a launch over the device's caps, or no gain in useful
   parallel work for some nest ({!lane_plans_gain}). *)
let lane_plans ~block_size ~min_parallel ~fill ~limits ~two_loop_chains (opt : Low_level.optimized)
    =
  match analyze_parallel_chains ~max_chain:Int.max_value opt with
  | exception Bail -> None
  | chains ->
      let* () = Option.some_if (max_parallel_size chains >= min_parallel) () in
      let* plans = plan_chains ~block_size ~fill ~limits (List.map chains ~f:chain_loops) in
      let gain =
        match two_loop_chains with
        | None -> true
        | Some preset ->
            lane_plans_gain ~block_size
              ~preset:(List.map preset ~f:(fun c -> List.map (chain_loops c) ~f:snd))
              plans
      in
      Option.some_if gain (chains, List.filter_opt plans)

let default_gpu_presets ?block_size ?min_parallel ?workgroup_fill ?preamble_reduction
    ?all_reduce_simdgroups ?lanes ?(limits = Device_description.no_hardware_limits)
    (opt : Low_level.optimized) : schedule =
  let block_size, min_parallel = preset_sizes ~limits ?block_size ?min_parallel () in
  let fill = Option.value workgroup_fill ~default:(gpu_schedule_workgroup_fill ()) in
  let two_loop, two_loop_threads, two_loop_chains = two_loop_plan ~block_size ~min_parallel opt in
  let standard, standard_threads =
    match lane_plans ~block_size ~min_parallel ~fill ~limits ~two_loop_chains opt with
    | None -> (two_loop, two_loop_threads)
    | Some (chains, plans) ->
        crosscheck_scratch_containment opt chains;
        ( List.concat_map plans ~f:plan_ops,
          List.fold plans ~init:1 ~f:(fun m p -> max m (plan_threads p)) )
  in
  Option.value ~default:standard
    (lane_geometry ~block_size ~min_parallel ~limits ~standard_threads
       ~enabled:
         (match lanes with
         | Some lanes -> Lazy.from_val lanes
         | None -> lazy (not (equal_serial_lanes (serial_lanes_for limits) Lanes_off)))
       ~preamble_reduction:
         (match preamble_reduction with
         | Some p -> Lazy.from_val p
         | None -> lazy (lane_preamble_reduction_for limits))
       ~all_reduce_simdgroups:
         (match all_reduce_simdgroups with
         | Some k -> Lazy.from_val k
         | None -> lazy (lane_all_reduce_simdgroups_for limits))
       opt)

let default_gpu ?block_size ?min_parallel ?workgroup_fill ?preamble_reduction ?all_reduce_simdgroups
    ?lanes ?(limits = Device_description.no_hardware_limits) (opt : Low_level.optimized) : schedule
    =
  (* The block fold on matrix units comes first: its kernel is one fold nest the presets would give
     scalar geometry. *)
  match fold_mma_schedule ~limits opt with
  | Some schedule -> schedule
  | None ->
      default_gpu_presets ?block_size ?min_parallel ?workgroup_fill ?preamble_reduction
        ?all_reduce_simdgroups ?lanes ~limits opt

(* The CPU fork-join chains (gh-ocannl-1458): per top-level nest, at most one loop -- the nest's
   first qualifying path loop ({!nest_chain} with [shared_locals], gh-ocannl-1343) -- proven free of
   hazards among its OWN concurrent iterations ({!nest_hazards} over that one symbol), with at least
   two iterations. No cross-nest rule: the C renderer runs each pool-parallel [Grid] loop as one
   synchronous dispatch that joins before the next statement, and everything outside those loops on
   the calling thread in program order, so accesses in different top-level statements are ordered by
   the join whatever their geometry (the soundness argument is in {!default_cpu}'s doc). A statement
   the access scan cannot model, or a nest with no candidate or a failed proof, stays serial without
   affecting the others. Returns the candidate loops in program order. *)
let cpu_fork_join_loops (opt : Low_level.optimized) : Low_level.t list =
  let open Low_level in
  let plc = opt.optimize_ctx.placements in
  (* Scope-local value symbols are a whole-kernel fact: a local may be assigned in another top-level
     statement. *)
  let local_syms = Low_level.scope_value_syms opt.llc in
  List.filter_map (flat_lines [ opt.llc ]) ~f:(fun stmt ->
      if not (is_nest stmt) then None
      else
        match scan_accesses plc ~local_syms stmt with
        | exception Bail -> None
        | n_accesses -> (
            let n = { n_loops = stmt; n_accesses } in
            match
              nest_chain ~plc ~lanes:false ~preamble_reductions:false ~shared_locals:true
                ~select_chain:Fn.id ~max_chain:1 n
            with
            | [ { cl_stmt = For_loop fc as loop; _ } ], _ when fc.to_ >= 1 -> (
                match nest_hazards ~plc n [ fc.index ] with
                | exception Bail -> None
                | () -> Some loop)
            | _ -> None))

let default_cpu ?min_work (opt : Low_level.optimized) : schedule =
  let min_work =
    Option.value_or_thunk min_work ~default:(fun () ->
        Utils.registered_int ~arg_name:"cpu_schedule_min_work")
  in
  (* Per dispatch: the work of ONE run of the candidate loop -- enclosing serial iterations and
     sibling nests do not count, since each run forks and joins on its own -- in the renderer's own
     launch-floor units ({!Cost_model.fork_join_updates}), so at equal thresholds no loop is retyped
     only to be declined at render time. A non-positive threshold disables the gate (the tuner's
     ungated presets). *)
  let pays loop = min_work <= 0 || Cost_model.fork_join_updates ~cap:min_work loop >= min_work in
  (* Retype the candidate loop to [Grid], nothing else: pool-backed Grid rendering (gh-ocannl-164)
     partitions that loop into contiguous chunks, and a [Workgroup] split would only add loop
     structure that executes serially inside a chunk. *)
  List.filter_map (cpu_fork_join_loops opt) ~f:(function
    | Low_level.For_loop fc as loop when pays loop ->
        Some (Retype { axis = fc.index; ty = Low_level.Grid })
    | _ -> None)

(* gh-ocannl-1630: per-channel vector accumulators for a direct conv nest. Lowering leaves a conv as
   the perfect materialized nest [for w.., oc, r..: d[w.., oc] := d[w.., oc] + contrib], which the
   serial rendering localizes into one scalar chain per output cell -- latency-bound, since without
   reassociation no C compiler vectorizes the reduction. Sinking [oc] below every reduction loop
   keeps each cell's terms in their order, and gives the innermost loop independent cells. The ops:
   the [Swap] chain; a packing [Stage] of the one operand that reads [oc] (the kernel, stored
   [oc]-major), at the segment root since every symbol it mentions is a tile loop, so the channel
   loads are unit-stride under every contraction mode; a [Privatize] of [d] over the outermost
   reduction loop at [d]'s storage precision (the site requires that to be its residency), the
   per-channel accumulators; and [Vectorized] on [oc], which the C backends render as explicit SIMD
   whose arithmetic keeps the scalar chain's expression shape. All of it is bitwise-preserving. The
   site, per top-level statement: a perfect [Serial] nest from 0 of write loops then reduction
   loops, ending in one accumulating [Set] whose destination is indexed by exactly the write loops
   as plain iterators, the innermost write loop its minor axis; that loop mentioned by exactly one
   operand, as a plain iterator on one axis, the operand mentioning nothing but it and reduction
   loops and written nowhere in the routine; some operand reading a sliding window (a write loop and
   a reduction loop in one affine index: a direct conv, not a matmul); single or double storage
   throughout. *)
let channel_vector_site ~written (stmt : Low_level.t) : schedule option =
  let open Low_level in
  let module S = Indexing in
  let rec descend loops = function
    | For_loop { index; from_ = 0; to_; body; axis = Serial } when to_ >= 0 ->
        descend ((index, to_ + 1) :: loops) body
    | Set { tn; idcs; llsc; _ } -> Some (List.rev loops, tn, idcs, llsc)
    | _ -> None
  in
  let syms_of = function
    | S.Iterator s -> Some [ s ]
    | Affine { symbols; _ } -> Some (List.map symbols ~f:snd)
    | Fixed_idx _ -> Some []
    | Sub_axis | Concat _ -> None
  in
  let float_prec p = Ops.equal_prec p Ops.single || Ops.equal_prec p Ops.double in
  let* loops, d, idcs, llsc = descend [] stmt in
  let is_self = function
    | Get (tn, i) -> Tn.equal tn d && Indexing.Index_vec.equal i idcs
    | _ -> false
  in
  let* contrib =
    match llsc with
    | Binop (Ops.Add, (a, _), (b, _)) when is_self a -> Some [ b ]
    | Binop (Ops.Add, (a, _), (b, _)) when is_self b -> Some [ a ]
    | Ternop (Ops.FMA, (a, _), (b, _), (c, _)) when is_self c -> Some [ a; b ]
    | _ -> None
  in
  (* The operand reads, refusing anything but plain loads and arithmetic. *)
  let rec gets acc = function
    | Get (tn, i) -> Some ((tn, i) :: acc)
    | Binop (_, (a, _), (b, _)) -> Option.bind (gets acc a) ~f:(fun acc -> gets acc b)
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        let* acc = gets acc a in
        let* acc = gets acc b in
        gets acc c
    | Unop (_, (a, _)) -> gets acc a
    | Round_read (r, _) -> gets acc (scalar_of_read r)
    | Constant _ | Constant_bits _ -> Some acc
    | Local_scope _ | Get_local _ | Get_dynamic _ | Get_merge_buffer _ | Embed_index _ -> None
  in
  let* reads =
    List.fold contrib ~init:(Some []) ~f:(fun acc e -> Option.bind acc ~f:(fun a -> gets a e))
  in
  (* A singleton axis lowering removed the loop of (batch 1) reads a fixed index. *)
  let* write_syms =
    Indexing.Index_vec.to_list idcs
    |> List.filter_map ~f:(function
      | S.Iterator s -> Some (Some s)
      | Fixed_idx _ -> None
      | _ -> Some None)
    |> Option.all
  in
  let mem l s = List.mem l s ~equal:S.equal_symbol in
  let nw = List.length write_syms in
  let w_loops = List.take loops nw and r_loops = List.drop loops nw in
  let* () =
    Option.some_if
      (List.length loops > nw
      && List.length (List.dedup_and_sort write_syms ~compare:S.compare_symbol) = nw
      && List.for_all w_loops ~f:(fun (s, _) -> mem write_syms s)
      && List.for_all r_loops ~f:(fun (s, _) -> not (mem write_syms s)))
      ()
  in
  let* oc, n_oc = List.last w_loops in
  let r_syms = List.map r_loops ~f:fst in
  let red_extent = List.fold r_loops ~init:1 ~f:(fun a (_, n) -> a * n) in
  let* last =
    if Indexing.Index_vec.is_empty idcs then None else Some (Indexing.Index_vec.last idcs)
  in
  let* () =
    Option.some_if
      (S.equal_axis_index last (S.Iterator oc)
      && n_oc >= 4 && red_extent >= 16
      && float_prec (Lazy.force d.Tn.storage_prec)
      && List.for_all reads ~f:(fun (tn, _) ->
          (not (Tn.equal tn d))
          && Ops.equal_prec (Lazy.force tn.Tn.storage_prec) (Lazy.force d.Tn.storage_prec)))
      ()
  in
  let* read_syms =
    List.map reads ~f:(fun (tn, i) ->
        Option.map
          (Indexing.Index_vec.to_list i |> List.map ~f:syms_of |> Option.all)
          ~f:(fun l -> (tn, i, l)))
    |> Option.all
  in
  (* The channel operand. *)
  let* k, k_idcs =
    match List.filter read_syms ~f:(fun (_, _, l) -> List.exists l ~f:(fun ss -> mem ss oc)) with
    | [ (k, i, l) ] ->
        let all = List.concat l in
        let oc_axes =
          Indexing.Index_vec.count i ~f:(fun ix -> S.equal_axis_index ix (S.Iterator oc))
        in
        Option.some_if
          (oc_axes = 1
          && List.count all ~f:(S.equal_symbol oc) = 1
          && List.for_all all ~f:(fun s -> S.equal_symbol s oc || mem r_syms s)
          && not (Set.mem written k))
          (k, i)
    | _ -> None
  in
  let window =
    List.exists read_syms ~f:(fun (_, i, _) ->
        Indexing.Index_vec.exists i ~f:(function
          | S.Affine { symbols; _ } ->
              List.exists symbols ~f:(fun (_, s) -> mem write_syms s)
              && List.exists symbols ~f:(fun (_, s) -> mem r_syms s)
          | _ -> false))
  in
  let* () = Option.some_if window () in
  let* r1, _ = List.hd r_loops in
  let swaps = List.map r_syms ~f:(fun r -> Swap { outer = oc; inner = r }) in
  (* Already channel-minor (its last index is [oc], no other index mentions it): nothing to pack. *)
  let contiguous =
    match
      if Indexing.Index_vec.is_empty k_idcs then None else Some (Indexing.Index_vec.last k_idcs)
    with
    | Some (S.Iterator s) -> S.equal_symbol s oc
    | _ -> false
  in
  let stage =
    if contiguous then []
    else
      let k_r =
        List.filter r_syms ~f:(fun r ->
            Indexing.Index_vec.exists k_idcs ~f:(S.axis_index_mentions_symbol r))
      in
      [
        Stage
          {
            source = k;
            tile_loops = k_r @ [ oc ];
            shared = false;
            cooperative = None;
            hoisted = false;
            swizzle = None;
            pad_stride = None;
            pipeline_depth = 1;
            tile_prec = None;
          };
      ]
  in
  Some
    (swaps @ stage
    @ [
        privatize ~accum_prec:Fn.id ~target:d ~over:r1;
        Retype { axis = oc; ty = Low_level.Vectorized };
      ])

(* The ops {!channel_vector_site} proposes over every top-level statement of [opt], each site's kept
   only where applying it after [base] succeeds -- a site the ops cannot take keeps the plain
   preset's code -- and the whole kept only where the sites apply together. A site is declined only
   by an op's typed refusal. *)
let channel_vectors ~(base : schedule) (opt : Low_level.optimized) : schedule =
  let written = written_nodes opt.llc in
  let applies sched =
    (* Only an op's typed refusal is a decline; anything else a transform raises is a bug and
       propagates (gh-ocannl-1323). *)
    match apply_classified sched opt with
    | Ok _ -> true
    | Error _ -> false
  in
  let sites =
    List.filter_map (Low_level.flat_lines [ opt.llc ]) ~f:(channel_vector_site ~written)
    |> List.filter ~f:(fun ops -> applies (base @ ops))
  in
  match sites with
  | [] -> []
  | _ ->
      let all = List.concat sites in
      if applies (base @ all) then all else []

let cpu_preset ?min_work (opt : Low_level.optimized) : schedule =
  let base = default_cpu ?min_work opt in
  if Utils.registered_flag ~arg_name:"cpu_schedule_channel_vectors" then
    base @ channel_vectors ~base opt
  else base

(* Expand-and-annotate schedule for a segment of materialized whole-node [Zero_out]s (GPU): the
   expanded nests get the same geometry policy as {!default_gpu}'s chains. Below [min_parallel]
   (largest node) the zeros stay whole-node — a serial kernel renders them as [memset]. *)
let zero_expansion ?block_size ?min_parallel ?workgroup_fill
    ~(limits : Device_description.hardware_limits) (tns : Tn.t list) : schedule =
  let block_size, min_parallel = preset_sizes ~limits ?block_size ?min_parallel () in
  let dims tn = Lazy.force tn.Tn.dims in
  let numel tn = Indexing.Dims.fold (dims tn) ~init:1 ~f:( * ) in
  if
    List.exists tns ~f:(fun tn -> Indexing.Dims.is_empty (dims tn))
    (* A rank-0 expansion is a bare write: uncoverable in a multi-threaded kernel. *)
    || List.fold tns ~init:0 ~f:(fun m tn -> max m (numel tn)) < min_parallel
  then []
  else
    let fill = Option.value workgroup_fill ~default:(gpu_schedule_workgroup_fill ()) in
    let expanded =
      List.map tns ~f:(fun tn ->
          let op, syms = expand_zero ~tn in
          let loops = List.zip_exn syms (Indexing.Dims.to_list (dims tn)) in
          (op, loops, gpu_parallel_suffix ~block_size ~min_parallel ~extent:snd loops))
    in
    (* The lane plans, over each node's non-singleton loops (a singleton stays a serial loop outside
       them): an expanded zero writes every cell of its own node exactly once, so its whole loop set
       is a proved chain, and the nodes are independent. The same common-topology rule, device caps
       and no-loss test against the two-loop plan as {!default_gpu}'s. *)
    let lane_plans =
      let chains =
        List.map expanded ~f:(fun (_, loops, _) -> List.filter loops ~f:(fun (_, n) -> n > 1))
      in
      if List.exists chains ~f:List.is_empty then None
      else
        let* plans = plan_chains ~block_size ~fill ~limits chains in
        Option.some_if
          (lane_plans_gain ~block_size
             ~preset:(List.map expanded ~f:(fun (_, _, selected) -> List.map selected ~f:snd))
             plans)
          (List.filter_opt plans)
    in
    match lane_plans with
    | Some plans ->
        List.concat (List.map2_exn expanded plans ~f:(fun (op, _, _) p -> op :: plan_ops p))
    | None ->
        List.concat_map expanded ~f:(fun (op, _, selected) ->
            if List.is_empty selected then assert false;
            op :: two_loop_ops ~block_size selected)
