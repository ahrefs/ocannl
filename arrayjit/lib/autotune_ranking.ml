open Base
open Autotune_types
module CM = Ir.Cost_model
module LL = Ir.Low_level
module Sched = Ir.Schedule

(* gh-ocannl-2832: every ranking-score override has an abstract type whose only constructor
   registers its parse at module initialization, so every reader ([envelope_legs], [resolve],
   [ranking_workgroup_capacity], and [seeded_default_gate]'s [stated]) refuses an unregistered lazy
   at compile time, and {!ranking_config_refusal} folds over the registry instead of hand-listing
   each binding. Call sites pass a module-level [lazy (...)] carrying their own literal
   [~arg_name:"model_..."] so [test_config_consistency] (literal-key check and
   [process_lifetime_reads]) and [digest_completeness] (static reach through each binding) keep
   seeing every key at its definition. *)
module Ranking_override : sig
  type 'a t

  val register : key:string -> 'a Lazy.t -> 'a t
  val force : 'a t -> 'a
  val fold : init:'acc -> f:('acc -> (unit -> unit) -> 'acc) -> 'acc
  val keys : unit -> string list
end = struct
  type 'a t = 'a Lazy.t

  let registry : (string * (unit -> unit)) list ref = ref []

  let register ~key value =
    if List.Assoc.mem !registry key ~equal:String.equal then
      invalid_arg (Printf.sprintf "Autotune.Ranking_override: duplicate key %S" key);
    registry := (key, fun () -> ignore (Lazy.force value : _)) :: !registry;
    value

  let force = Lazy.force
  let fold ~init ~f = List.fold (List.rev !registry) ~init ~f:(fun acc (_, check) -> f acc check)
  let keys () = List.map (List.rev !registry) ~f:fst
end

(* Per-machine calibrated envelope constants from the config beat the backend's class-level advisory
   constants ([Backend_intf.hardware_limits]'s [peak_flops] / [peak_memory_bandwidth]) — fitting
   them from [autotune_calibration_file] data is the intended workflow. Empty and non-positive
   values leave the advisory in place; text that is no number is refused
   ([Utils.Positive_float_or_unset]). *)
let peak_flops_override =
  Ranking_override.register ~key:"model_peak_flops"
    (lazy (Utils.registered_positive_float_or_unset ~arg_name:"model_peak_flops"))

let peak_bandwidth_override =
  Ranking_override.register ~key:"model_peak_memory_bandwidth"
    (lazy (Utils.registered_positive_float_or_unset ~arg_name:"model_peak_memory_bandwidth"))

let envelope_legs ~(limits : Ir.Backend_intf.hardware_limits) =
  let leg override advisory =
    match Ranking_override.force override with
    | Some v -> Some (v, `Config)
    | None -> Option.map advisory ~f:(fun v -> (v, `Backend))
  in
  ( leg peak_flops_override limits.Ir.Backend_intf.peak_flops,
    leg peak_bandwidth_override limits.Ir.Backend_intf.peak_memory_bandwidth )

(* The same constants without their provenance: one resolution, so the report's column and the model
   cannot read different envelopes. *)
let envelope ~limits =
  let flops, bandwidth = envelope_legs ~limits in
  (Option.map flops ~f:fst, Option.map bandwidth ~f:fst)

(* gh-ocannl-1092: advisory per-format matrix-unit peaks for the benchmark report's kernel %peak
   column (reporting-only). These are [Execution_neutral] (not [Search_shaping], so outside
   [Utils.config_key_defaults]). Only [Ranking_reporting] reads the sealed device peaks.

   Deliberately NOT registered in [Ranking_override] / {!ranking_config_refusal} (gh-ocannl-2832):
   nothing in ranking, seeding, or calibration reads them, and [parse_mma_peak_override] is total —
   a malformed override fails closed to [Mma_peak_unavailable] ([no-ceiling], pinned by
   [test/operations/dominant_kernel_mma_ceiling]) rather than raising. *)
let parse_mma_peak_override ~key raw =
  let raw = String.strip raw in
  if String.is_empty raw then Ok None
  else
    (* An option, not a handler: a handler around the parse would also turn an interrupt into an
       invalid-override reason for a valid value. *)
    match Stdlib.float_of_string_opt raw with
    | Some v when Float.is_finite v && Float.(v > 0.) -> Ok (Some v)
    | Some v -> Error (Printf.sprintf "%s is not a finite positive number (%g)" key v)
    | None ->
        Error (Printf.sprintf "invalid %s override (%S: expected a finite positive float)" key raw)

let peak_mma_f16_override =
  lazy
    (parse_mma_peak_override ~key:"model_peak_mma_f16"
       (Utils.get_global_arg ~arg_name:"model_peak_mma_f16" ~default:""))

let peak_mma_bf16_override =
  lazy
    (parse_mma_peak_override ~key:"model_peak_mma_bf16"
       (Utils.get_global_arg ~arg_name:"model_peak_mma_bf16" ~default:""))

let peak_mma_tf32_override =
  lazy
    (parse_mma_peak_override ~key:"model_peak_mma_tf32"
       (Utils.get_global_arg ~arg_name:"model_peak_mma_tf32" ~default:""))

let peak_mma_fp8_override =
  lazy
    (parse_mma_peak_override ~key:"model_peak_mma_fp8"
       (Utils.get_global_arg ~arg_name:"model_peak_mma_fp8" ~default:""))

(* The roofline lower bound summed over a candidate's kernels; [None] — no model coverage — when any
   kernel is opaque (its counts may UNDER-estimate, so ranking on them could prune the true winner)
   or when no envelope constant is present. The kernels run sequentially, so the bound is per-kernel
   max-of-legs, summed — aggregating flops/bytes first and applying the roofline once would
   under-price a compute-bound + bandwidth-bound mix to roughly its larger leg. *)
let summaries_roofline ~peak_flops ~peak_memory_bandwidth (summaries : CM.summary list) :
    float option =
  if List.exists summaries ~f:(fun s -> s.CM.opaque) then None
  else
    (* [roofline_seconds] is [None] exactly when no envelope constant is given, uniformly across the
       folds — the [~flops:0 ~bytes:0] seed keeps that contract for the empty list. *)
    List.fold summaries
      ~init:(CM.roofline_seconds ?peak_flops ?peak_memory_bandwidth ~flops:0 ~bytes:0 ())
      ~f:(fun acc s ->
        Option.both acc
          (CM.roofline_seconds ?peak_flops ?peak_memory_bandwidth ~flops:s.CM.flops
             ~bytes:(CM.total_bytes s) ())
        |> Option.map ~f:(fun (a, b) -> a +. b))

(* A rate override's grammar: empty defers to the backend's advisory figure, [none] switches the
   term off, anything else must be a positive finite rate. *)
let parse_rate ~key ~what raw =
  let raw = String.strip raw in
  match String.lowercase raw with
  | "" -> `Advisory
  | "none" -> `Off
  | _ -> (
      (* An option, not a handler, as in [flip_profit_margin_of_string]. *)
      match Stdlib.float_of_string_opt raw with
      | Some f when Float.is_finite f && Float.(f > 0.) -> `Value f
      | Some _ | None ->
          raise
          @@ Utils.User_error
               (Printf.sprintf "Autotune: ocannl_%s should be a positive %s, or none; found: %s" key
                  what raw))

let register_rate ~key ~what raw =
  Ranking_override.register ~key (lazy (parse_rate ~key ~what (Lazy.force raw)))

(* gh-ocannl-1253: the ranking score's cache capacity — config [model_cache_capacity] (bytes;
   [none]: no capacity, so no DRAM tier) beats the backend's advisory [cache_capacity_bytes], and
   its cache bandwidth — config [model_cache_bandwidth] (bytes/s; [none]: re-reads within capacity
   uncharged) beats the advisory [cache_bandwidth]. Both readings belong in [Ranking_untimed]. *)
let cache_capacity_of_string raw =
  let raw = String.strip raw in
  match String.lowercase raw with
  | "" -> `Advisory
  | "none" -> `Off
  | _ -> (
      match Stdlib.float_of_string_opt raw with
      | Some f when Float.is_finite f && Float.(f >= 0.) && Float.(f < of_int Int.max_value) ->
          `Value (Int.of_float f)
      | Some _ | None ->
          raise
          @@ Utils.User_error
               ("Autotune: ocannl_model_cache_capacity should be a non-negative byte count, or \
                 none; found: " ^ raw))

let cache_capacity_override =
  Ranking_override.register ~key:"model_cache_capacity"
    (lazy
      (cache_capacity_of_string (Utils.get_global_arg ~arg_name:"model_cache_capacity" ~default:"")))

let cache_bandwidth_override =
  register_rate ~key:"model_cache_bandwidth" ~what:"rate in bytes/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_cache_bandwidth" ~default:""))

(* gh-ocannl-1442: the ranking score's own rates -- config [model_issue_rate] (operations/s) and
   [model_dram_bandwidth] (bytes/s), each [none]: priced at the envelope's ceiling -- beat the
   backend's advisory [issue_rate] / [dram_bandwidth]. Same readers and class as the two above. *)
let issue_rate_override =
  register_rate ~key:"model_issue_rate" ~what:"rate in operations/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_issue_rate" ~default:""))

let dram_bandwidth_override =
  register_rate ~key:"model_dram_bandwidth" ~what:"rate in bytes/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_dram_bandwidth" ~default:""))

(* gh-ocannl-1495: the tile-MMA rate (operations/s; [none]: accepted tile-MMA work priced at the
   envelope's [peak_flops]) and the device-gather rate (per-lane gathers/s; [none]: no gather term)
   beat the backend's advisory [mma_rate] / [device_gather_rate]. Same readers and class. *)
let mma_rate_override =
  register_rate ~key:"model_mma_rate" ~what:"rate in operations/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_mma_rate" ~default:""))

let device_gather_rate_override =
  register_rate ~key:"model_device_gather_rate" ~what:"rate in gathers/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_device_gather_rate" ~default:""))

(* gh-ocannl-1600: the memory-transaction rate (excess 32-byte sectors/s; [none]: no transaction
   term, and no coalesced leaves in [model_default]) beats the backend's advisory
   [transaction_rate]. Same readers and class as the rates above. *)
let transaction_rate_override =
  register_rate ~key:"model_transaction_rate" ~what:"rate in sectors/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_transaction_rate" ~default:""))

(* gh-ocannl-1821: the staged-copy rate (bytes/s; [none]: no staged-copy term, a continuous launch
   fill, and no coalesced layouts admitted through it) beats the backend's advisory
   [staged_copy_rate]. Same readers and class as the rates above. *)
let staged_copy_rate_override =
  register_rate ~key:"model_staged_copy_rate" ~what:"rate in bytes/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_staged_copy_rate" ~default:""))

(* gh-ocannl-2280: the staged-idle rate (refused bytes/s from Workgroup partition guards on staged
   copies; [none]: no staged-idle term) beats the backend's advisory [staged_idle_rate]. Read by the
   leaf ranking only, like [shared_load_rate_override]. *)
let staged_idle_rate_override =
  register_rate ~key:"model_staged_idle_rate" ~what:"rate in bytes/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_staged_idle_rate" ~default:""))

(* gh-ocannl-2262: the shared-load rate (cells/s beyond the calibration tile's reuse; [none]: no
   register-reuse term) beats the backend's advisory [shared_load_rate]. Same readers and class as
   the rates above. *)
let shared_load_rate_override =
  register_rate ~key:"model_shared_load_rate" ~what:"rate in loads/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_shared_load_rate" ~default:""))

(* gh-ocannl-2516: the workgroup-barrier rate (explicit thread-barriers/s; [none]: no barrier term)
   beats the backend's advisory [barrier_rate]. Read by the leaf ranking and model-ordered seeding,
   not the [auto] seeding gate's preset comparison. *)
let barrier_rate_override =
  register_rate ~key:"model_barrier_rate" ~what:"rate in barriers/s"
    (lazy (Utils.get_global_arg ~arg_name:"model_barrier_rate" ~default:""))

let resolve override advisory =
  match Ranking_override.force override with
  | `Advisory -> advisory
  | `Off -> None
  | `Value v -> Some v

(* gh-ocannl-1479: the launch fill's two constants -- config [model_multiprocessors] and
   [model_fill_threads] (positive integers; [none]: no launch fill) -- beat the backend's advisory
   [multiprocessors] / [fill_threads]. Same readers and class as the rates above. *)
let parse_count ~key ~what raw =
  let raw = String.strip raw in
  match String.lowercase raw with
  | "" -> `Advisory
  | "none" -> `Off
  | _ -> (
      match Int.of_string_opt raw with
      | Some n when n > 0 -> `Value n
      | _ ->
          raise
          @@ Utils.User_error
               (Printf.sprintf "Autotune: ocannl_%s should be a positive %s, or none; found: %s" key
                  what raw))

let register_count ~key ~what raw =
  Ranking_override.register ~key (lazy (parse_count ~key ~what (Lazy.force raw)))

let multiprocessors_override =
  register_count ~key:"model_multiprocessors" ~what:"multiprocessor count"
    (lazy (Utils.get_global_arg ~arg_name:"model_multiprocessors" ~default:""))

let fill_threads_override =
  register_count ~key:"model_fill_threads" ~what:"thread count per multiprocessor"
    (lazy (Utils.get_global_arg ~arg_name:"model_fill_threads" ~default:""))

(* gh-ocannl-1639: the launch fill's per-thread ILP cap -- config [model_fill_chains] (a positive
   integer; [none]: 1, the thread-only fill) -- beats the backend's advisory [fill_chains]. Same
   readers and class as the rates above. *)
let fill_chains_override =
  register_count ~key:"model_fill_chains" ~what:"accumulation chain count per thread"
    (lazy (Utils.get_global_arg ~arg_name:"model_fill_chains" ~default:""))

(* gh-ocannl-1600: the occupancy factor's workgroup capacity per multiprocessor (bytes; [none]: no
   occupancy factor, and no coalesced layouts in [model_default]) beats the backend's advisory
   [workgroup_bytes_per_multiprocessor]. Same readers and class as the rates above. *)
(* gh-ocannl-2262: the launch fill's lane group -- config [model_fill_lane_width] (a positive
   integer; [none]: 1, the thread-only fill) -- beats the backend's advisory [fill_lane_width]. Same
   readers and class as the rates above. *)
let fill_lane_width_override =
  register_count ~key:"model_fill_lane_width" ~what:"lane count per issue group"
    (lazy (Utils.get_global_arg ~arg_name:"model_fill_lane_width" ~default:""))

let workgroup_capacity_override =
  register_count ~key:"model_workgroup_bytes_per_multiprocessor"
    ~what:"workgroup byte count per multiprocessor"
    (lazy (Utils.get_global_arg ~arg_name:"model_workgroup_bytes_per_multiprocessor" ~default:""))

(* Every registered ranking-score override's parse, forced in registration order: each is a lazy
   that a malformed value makes raise on first use, deep inside a sweep. *)
let ranking_config_refusal () =
  Ranking_override.fold ~init:None ~f:(fun acc force ->
      match acc with
      | Some _ -> acc
      | None -> (
          match force () with
          | () -> None
          | exception Utils.User_error message -> Some message
          | exception Utils.Invalid_config_value { key; value; expected } ->
              Some (Printf.sprintf "Autotune: ocannl_%s should be %s; found: %s" key expected value)
          ))

let ranking_override_keys () = Ranking_override.keys ()

(* gh-ocannl-2516 / gh-ocannl-2873: single owner for the [auto] seeding gate's preset-admission
   defaults. The preset comparison prices a sketch against its preset without the leaf-only
   candidate-ranking readings (ocannl_config.reference: staged_idle_rate, shared_load_rate,
   barrier_rate, and fill_lane_width govern geometry and candidate ranking, not preset admission).
   gh-ocannl-2349: thread-only fill ([lane_width = 1]) -- both schedules launched whole warps in all
   five gh-1479 CUDA cells, and warp fill gave the same scores there. Listed in
   [arrayjit/lib/dune]'s [seeded-plan] marker so changes to what preset admission carries route to
   the CUDA/HIP readers. *)
let admission_rates (preset : CM.preset_rates) : CM.rates =
  { CM.preset; idle_rate = None; shared_rate = None; sync_rate = None; lane_width = 1 }

type kernel_legs = {
  kl_legs : CM.legs;
  kl_spilled : bool;
  kl_fill : float;
      (** gh-ocannl-1479: the kernel's scalar launch fill ({!Ir.Cost_model.launch_fill}), 1 without
          a fill model. A diagnostic: the compute leg sums per context. *)
  kl_mma_work : float;
  kl_device_gathers : float;
      (** gh-ocannl-1495: the accepted tile-MMA work and the device gathers as the compute leg
          divides them by their rates ({!Ir.Cost_model.ranking_mma_terms}). *)
  kl_transactions : float;
  kl_transactions_uncovered : int;
      (** gh-ocannl-1600: the excess memory transactions as the compute leg divides them by the
          transaction rate ({!Ir.Cost_model.filled} over its [tx_excess]), and how many global
          accesses were estimated rather than counted; 0 where they were not counted (no rate and no
          request, or no lane width). *)
  kl_transactions_by_sector : (int * float) list;
      (** The same fill-weighted excess at the 64- and 128-byte sector sizes, on request only: a
          diagnostic for whether the counting unit changes the ordering. *)
  kl_staged_bytes : float;
  kl_idle_bytes : float;
  kl_shared_loads : float;
  kl_barriers : float;
      (** gh-ocannl-1821/2280/2262/2516: the operand staging copies' bytes ({!Ir.Cost_model.filled},
          0 where no copy rate prices them), the partition-guarded workgroup idle bytes, excess
          shared loads, and explicit workgroup thread-barriers (each counted where priced or
          requested). *)
  kl_workgroup_bytes : int;
  kl_block_threads : int;
      (** The kernel's static workgroup-shared bytes ({!Sched.workgroup_memory_bytes}; 0 without
          capabilities) and its launch block's threads: what its occupancy reads. *)
  kl_occupancy : float;
      (** gh-ocannl-1600: the kernel's occupancy ({!Ir.Cost_model.occupancy}) where the score reads
          one (a workgroup capacity, the device residency and a multiprocessor count resolved), 1
          otherwise. *)
}

(* A kernel's ranking score: the larger leg ({!Ir.Cost_model.ranking_seconds_of}). *)
let kernel_rank { kl_legs; _ } = Option.value ~default:0. (CM.ranking_seconds_of kl_legs)

module Ranking_untimed = struct
  (* Register these with the other overrides in diagnostic order, but expose them only here. Whether
     either was stated affects the seeded gate even when its value is [none]. *)
  let cache_capacity_override = cache_capacity_override
  let cache_bandwidth_override = cache_bandwidth_override

  (* The module's one reading of the sealed component. *)
  let untimed_limits (limits : Ir.Backend_intf.hardware_limits) =
    (Ir.Backend_intf.untimed_limits [@alert "-untimed_limits"]) limits.untimed

  let ranking_capacity ~limits =
    let u = untimed_limits limits in
    (resolve cache_capacity_override u.cache_capacity_bytes, u.max_resident_threads)

  let ranking_cache_bandwidth ~limits =
    let u = untimed_limits limits in
    resolve cache_bandwidth_override u.cache_bandwidth

  let ranking_issue_rate ~limits =
    let u = untimed_limits limits in
    resolve issue_rate_override u.issue_rate

  let ranking_dram_bandwidth ~limits =
    let u = untimed_limits limits in
    resolve dram_bandwidth_override u.dram_bandwidth

  (* The ranking score's tile-MMA rate, in operations/s (gh-ocannl-1495): config [model_mma_rate]
     ([none]: accepted tile-MMA work priced at the envelope's [peak_flops]) over the backend's
     advisory [mma_rate]. An [Untimed] reading, like {!ranking_capacity}. *)
  let ranking_mma_rate ~limits =
    let u = untimed_limits limits in
    resolve mma_rate_override u.mma_rate

  (* The ranking score's device-gather rate, in per-lane gathers/s (gh-ocannl-1495,
     {!Ir.Cost_model.device_operand_gathers}): config [model_device_gather_rate] ([none]: no gather
     term) over the backend's advisory [device_gather_rate]. An [Untimed] reading, like
     {!ranking_capacity}. *)
  let ranking_device_gather_rate ~limits =
    let u = untimed_limits limits in
    resolve device_gather_rate_override u.device_gather_rate

  (* The ranking score's memory-transaction rate, in excess 32-byte sectors/s (gh-ocannl-1600,
     {!Ir.Cost_model.memory_transactions}): config [model_transaction_rate] ([none]: no transaction
     term, and no coalesced leaves in {!model_default}) over the backend's advisory
     [transaction_rate]. An [Untimed] reading, like {!ranking_capacity}. *)
  let ranking_transaction_rate ~limits =
    let u = untimed_limits limits in
    resolve transaction_rate_override u.transaction_rate

  (* The ranking score's occupancy policy (gh-ocannl-1600, {!Ir.Cost_model.occupancy}): config
     [model_workgroup_bytes_per_multiprocessor] -- workgroup bytes per multiprocessor, or [none]: no
     occupancy factor, the residency fallback included, and so no occupancy route to coalesced
     leaves in {!model_default} ({!ranks_coalesced_with}'s staged-copy route stays) -- over the
     backend's advisory [workgroup_bytes_per_multiprocessor]; a backend that publishes no table
     (CUDA) leaves the residency fallback ([Auto], gh-ocannl-2516). An [Untimed] reading, like
     {!ranking_capacity}. *)
  let ranking_workgroup_capacity ~limits : CM.occupancy_policy =
    let u = untimed_limits limits in
    match Ranking_override.force workgroup_capacity_override with
    | `Off -> Disabled
    | `Value n -> Capacity n
    | `Advisory ->
        Option.value_map u.workgroup_bytes_per_multiprocessor ~default:CM.Auto ~f:(fun n ->
            CM.Capacity n)

  (* The ranking score's staged-copy rate, in bytes/s (gh-ocannl-1821,
     {!Ir.Cost_model.operand_census}'s [oc_staged]): config [model_staged_copy_rate] ([none]: no
     staged-copy term, a continuous launch fill, and no coalesced leaves admitted through it in
     {!model_default}) over the backend's advisory [staged_copy_rate]. An [Untimed] reading, like
     {!ranking_capacity}. *)
  let ranking_staged_copy_rate ~limits =
    let u = untimed_limits limits in
    resolve staged_copy_rate_override u.staged_copy_rate

  let ranking_staged_idle_rate ~limits =
    let u = untimed_limits limits in
    resolve staged_idle_rate_override u.staged_idle_rate

  let ranking_shared_load_rate ~limits =
    let u = untimed_limits limits in
    resolve shared_load_rate_override u.shared_load_rate

  let ranking_barrier_rate ~limits =
    let u = untimed_limits limits in
    resolve barrier_rate_override u.barrier_rate

  (* gh-ocannl-2262: the launch fill's lane group as resolved, 1 (the thread-only fill) where
     neither the config nor the backend states one. *)
  let ranking_fill_lane_width ~limits =
    let u = untimed_limits limits in
    Option.value ~default:1 (resolve fill_lane_width_override u.fill_lane_width)

  (* gh-ocannl-1639: the launch fill's ILP cap as resolved, 1 (the thread-only fill) where neither
     the config nor the backend states one -- read on its own, so a calibration whose fill model
     does not resolve yet still fits under the cap the score will read. *)
  let ranking_fill_chains ~limits =
    let u = untimed_limits limits in
    Option.value ~default:1 (resolve fill_chains_override u.fill_chains)

  (* The launch fill as resolved. The ILP cap (gh-ocannl-1639) is 1 -- the thread-only fill --
     unless [fill_chains] resolves. The launch tail and the lane group are the score's to apply
     (gh-ocannl-2796): the tail where it prices a staged-copy rate
     ({!Ir.Cost_model.ranking_filled}), and [ranking_fill_lane_width] in the rates. *)
  let ranking_fill_model ~limits : CM.fill_model option =
    let u = untimed_limits limits in
    match
      ( resolve multiprocessors_override u.multiprocessors,
        resolve fill_threads_override u.fill_threads )
    with
    | Some fm_multiprocessors, Some fm_fill_threads ->
        Some { CM.fm_multiprocessors; fm_fill_threads; fm_chains = ranking_fill_chains ~limits }
    | _ -> None

  (* gh-ocannl-2873: single owner for resolving the leaf-only ranking readings from [~limits] onto a
     [CM.preset_rates], shared by {!ranking_rates}, {!selection_tag}, and
     {!seeded_segment_judgment}'s delivery branch so a fifth leaf-only reading cannot reach one path
     and miss another. The [seeded-plan] marker names [Ranking_untimed] so changes here route to the
     CUDA/HIP readers. *)
  let leaf_rates ~limits (preset : CM.preset_rates) : CM.rates =
    {
      CM.preset;
      idle_rate = ranking_staged_idle_rate ~limits;
      shared_rate = ranking_shared_load_rate ~limits;
      sync_rate = ranking_barrier_rate ~limits;
      lane_width = ranking_fill_lane_width ~limits;
    }

  let ranking_rates ~limits : CM.rates =
    let capacity = fst (ranking_capacity ~limits) in
    let cache_rate = ranking_cache_bandwidth ~limits in
    let scalar_rate = ranking_issue_rate ~limits in
    let dram_rate = ranking_dram_bandwidth ~limits in
    let matrix_rate = ranking_mma_rate ~limits in
    let gather_rate = ranking_device_gather_rate ~limits in
    let copy_rate = ranking_staged_copy_rate ~limits in
    let fill = ranking_fill_model ~limits in
    let sector_rate = ranking_transaction_rate ~limits in
    let wg_capacity = ranking_workgroup_capacity ~limits in
    leaf_rates ~limits
      {
        CM.capacity;
        cache_rate;
        scalar_rate;
        dram_rate;
        matrix_rate;
        gather_rate;
        fill;
        sector_rate;
        wg_capacity;
        copy_rate;
      }

  (* gh-ocannl-2567 / gh-ocannl-2864: the lane group the memory-transaction count takes a global
     access's lanes in -- the hardware wavefront, which can be wider than the codegen's shuffle
     width [simdgroup_width]: HIP states 32 there on a wave64 CDNA part too, since its shuffles pass
     an explicit width of 32 and reduce each half of the wavefront on its own, so
     [validate_segments_for_model] keeps reading [simdgroup_width]. The wavefront is read from
     [device_wavefronts] (every queried device's warp size, whether or not its LDS residency is
     classified): one common positive width when all queried devices agree, otherwise (no queried
     widths, a missing width, or devices that disagree, such as an unclassified wave32 gfx10 beside
     a wave64 CDNA part) the shuffle width. Residency ([Backend_intf.resident_blocks_per_mp]) keeps
     rounding by its own [mp_warp_size]. [None] where the backend renders no shuffles (the C
     backends): no lane groups to count. *)
  let pricing_wavefront ~(limits : Ir.Backend_intf.hardware_limits) =
    Option.map limits.simdgroup_width ~f:(fun simd ->
        match
          List.dedup_and_sort ~compare:(Option.compare Int.compare)
            (untimed_limits limits).device_wavefronts
        with
        | [ Some w ] when w > 0 -> w
        | _ -> simd)

  (* Per kernel, the ranking score's two legs and whether its working set left the cache, beside the
     candidate's roofline lower bound ([summaries_roofline]'s). [None] exactly where
     [summaries_roofline] is. *)
  let kernel_occupancy ~(limits : Ir.Backend_intf.hardware_limits) ~(rates : CM.rates)
      ~threads_per_mp ~workgroup_bytes ~grid_blocks ~block_threads =
    match (rates.CM.preset.wg_capacity, threads_per_mp) with
    | Capacity bytes_per_mp, Some threads_per_mp ->
        Some (CM.occupancy ~workgroup_bytes ~block_threads ~threads_per_mp ~bytes_per_mp)
    | Disabled, _ -> None
    | _ when workgroup_bytes <= 0 -> None
    | _ -> (
        (* gh-ocannl-2516: even where a backend leaves full-table occupancy unset (CUDA), a kernel
           whose shared memory caps an SM below [fill_threads] active threads (e.g. 32x32x128/4x4
           coal-k at 35 KiB and 64 threads: 2 blocks = 128 < 256 threads/SM) or splits a small grid
           into an extra residency wave (e.g. 32x32x64/4x4 on outproj b8: 6 blocks/SM with 5-block
           residency -> 2 waves, avg 3 blocks = 192 < 256 threads/SM) cannot saturate scalar
           issue. *)
        match (rates.CM.preset.fill, limits.workgroup_residency) with
        | Some fm, (_ :: _ as residency) ->
            let blocks_per_mp =
              (grid_blocks + max 1 fm.CM.fm_multiprocessors - 1) / max 1 fm.CM.fm_multiprocessors
            in
            let o =
              List.fold residency ~init:1. ~f:(fun acc r ->
                  match
                    Ir.Backend_intf.resident_blocks_per_mp ?simdgroup_width:limits.simdgroup_width
                      ~workgroup_bytes ~wg_threads:(max 1 block_threads) r
                  with
                  | None -> acc
                  | Some blocks ->
                      let cap_blocks = max 1 blocks in
                      let eff_blocks =
                        if blocks_per_mp > cap_blocks then
                          let waves = (blocks_per_mp + cap_blocks - 1) / cap_blocks in
                          Float.of_int blocks_per_mp /. Float.of_int waves
                        else Float.of_int cap_blocks
                      in
                      let sat =
                        Float.min 1.
                          (eff_blocks
                          *. Float.of_int (max 1 block_threads)
                          /. Float.of_int (max 1 fm.CM.fm_fill_threads))
                      in
                      Float.min acc sat)
            in
            if Float.(o < 1.) then Some o else None
        | _ -> None)

  let kernel_counts ?capabilities ~(limits : Ir.Backend_intf.hardware_limits) ~(rates : CM.rates)
      ~max_resident_threads ~lane_width ~threads_per_mp ~count_transactions ~price_direct_loads
      (o : LL.optimized) (dims, block_threads) (s : CM.summary) =
    let reuse = CM.priced_reuse ?max_resident_threads ~is_global:(CM.global_in o) rates o.LL.llc in
    (* gh-ocannl-1479: the compute nests' own launches, whether or not the cache tiers are on. *)
    let contexts = lazy (CM.launch_contexts ~is_private:(CM.private_in o) o.LL.llc) in
    let launch_contexts = if Option.is_some rates.CM.preset.fill then Lazy.force contexts else [] in
    (* gh-ocannl-1442: tile-MMA work runs on the matrix units only where the backend's own hook
       accepts it; without the capabilities to ask, all of it is priced as scalar work.
       gh-ocannl-1495: the per-lane gathers its operands issue from device memory, under the
       backend's own description of its arms. *)
    let mma_flops, device_gathers =
      Option.value_map capabilities ~default:(0, 0)
        ~f:(fun (c : Ir.Backend_intf.codegen_capabilities) ->
          (CM.accepted_tile_mma_flops ~capabilities:c o, CM.device_operand_gathers ~capabilities:c o))
    in
    let workgroup_bytes =
      Option.value_map capabilities ~default:0 ~f:(fun capabilities ->
          Sched.workgroup_memory_bytes ~capabilities o)
    in
    (* Only the separate dimensions launch. Their total is an occupancy estimate. *)
    let grid_blocks =
      Option.value
        (Ir.Indexing.Checked.Int.product (Array.to_list dims.LL.grid))
        ~default:Int.max_value
    in
    let occupancy =
      kernel_occupancy ~limits ~rates ~threads_per_mp ~workgroup_bytes ~grid_blocks ~block_threads
    in
    let count sector =
      Option.value_map lane_width ~default:CM.no_transactions ~f:(fun lane_width ->
          CM.memory_transactions ?sector ~lane_width ~is_global:(CM.global_in o) o.LL.llc)
    in
    let transactions = count None in
    (* gh-ocannl-1821: the operand staging copies, where a copy rate prices them: into a
       workgroup-shared node that is not a fragment. gh-ocannl-2280: and the refused workgroup idle
       bytes of partition-guarded copies, where an idle rate prices them or a report asks for them.
       gh-ocannl-2262: and the shared loads beyond the calibration tile's reuse, where a shared-load
       rate prices them or a report asks for them -- one traversal for all. *)
    let count_shared = Option.is_some rates.CM.shared_rate || count_transactions in
    let count_idle = Option.is_some rates.CM.idle_rate || count_transactions in
    let count_barriers = Option.is_some rates.CM.sync_rate || count_transactions in
    let staged_copies, idle_copies, direct_loads, shared_loads, barriers =
      match rates.CM.preset.copy_rate with
      | None when (not count_shared) && (not count_idle) && not count_barriers ->
          ([], [], [], [], [])
      | _ ->
          let is_global =
            if price_direct_loads && Option.is_some rates.CM.preset.copy_rate then
              Some (CM.global_in o)
            else None
          in
          let census =
            CM.operand_census ?is_global ~shared:count_shared ~barriers:count_barriers
              ~is_staged:(CM.staged_in o) o.LL.llc
          in
          let shared_loads =
            if List.is_empty census.oc_shared then []
            else CM.excess_shared_loads (Lazy.force contexts) census.oc_shared
          in
          ( (if Option.is_some rates.CM.preset.copy_rate then census.oc_staged else []),
            (if count_idle then census.oc_idle else []),
            census.oc_direct,
            shared_loads,
            if count_barriers then census.oc_barriers else [] )
    in
    let counts : CM.counts =
      {
        summary = s;
        reuse;
        contexts = launch_contexts;
        mma_flops;
        device_gathers;
        transactions;
        staged_copies;
        idle_copies;
        direct_loads;
        shared_loads;
        barriers;
        occupancy;
      }
    in
    let transactions_by_sector =
      if count_transactions && Option.is_some lane_width then
        List.map [ 64; 128 ] ~f:(fun b ->
            (b, CM.ranking_filled rates (count (Some b)).CM.tx_excess))
      else []
    in
    (counts, workgroup_bytes, block_threads, transactions_by_sector)

  let segments_legs ?capabilities ?rates ?(count_transactions = false) ?(price_direct_loads = false)
      ~peak_flops ~peak_memory_bandwidth ~limits (segs : LL.optimized list) :
      (float * kernel_legs list) option =
    (* An explicit [rates] isolates the score from config overrides for all 13 readings, a malformed
       override included. *)
    let max_resident_threads = (untimed_limits limits).max_resident_threads in
    let rates = Option.value_or_thunk rates ~default:(fun () -> ranking_rates ~limits) in
    (* gh-ocannl-1600: the transactions are counted where they are priced, or where a report asks
       for them, and only where the backend states the lane group's width -- its wavefront
       ([pricing_wavefront], gh-ocannl-2567). *)
    let lane_width =
      if Option.is_some rates.CM.preset.sector_rate || count_transactions then
        pricing_wavefront ~limits
      else None
    in
    (* gh-ocannl-1600: the occupancy factor, where a capacity, the residency and a multiprocessor
       count all resolve: each multiprocessor's thread slots are the device's resident threads over
       the fill model's multiprocessors. *)
    let threads_per_mp =
      match (rates.CM.preset.wg_capacity, max_resident_threads, rates.CM.preset.fill) with
      | Capacity _, Some resident, Some fm -> Some (resident / max 1 fm.CM.fm_multiprocessors)
      | _ -> None
    in
    (* Check every segment before scoring any. Transaction pricing can enumerate the block, so a
       saturated width is unsafe even for an estimate. *)
    let ( let* ) o f = Option.bind o ~f in
    let* launches = Option.all (List.map segs ~f:(fun o -> LL.checked_launch_dims o.LL.llc)) in
    let summaries =
      List.map2_exn segs launches ~f:(fun o launch -> ((o, launch), CM.analyze o.LL.llc))
    in
    match summaries_roofline ~peak_flops ~peak_memory_bandwidth (List.map summaries ~f:snd) with
    | None -> None
    | Some bound ->
        Some
          ( bound,
            List.map summaries ~f:(fun ((o, launch), s) ->
                let counts, workgroup_bytes, block_threads, kl_transactions_by_sector =
                  kernel_counts ?capabilities ~limits ~rates ~max_resident_threads ~lane_width
                    ~threads_per_mp ~count_transactions ~price_direct_loads o launch s
                in
                let kl_legs = CM.ranking_legs_of ?peak_flops ?peak_memory_bandwidth rates counts in
                let kl_mma_work, kl_device_gathers = CM.ranking_mma_terms rates counts in
                {
                  kl_mma_work;
                  kl_device_gathers;
                  kl_transactions = CM.ranking_filled rates counts.CM.transactions.tx_excess;
                  kl_transactions_uncovered = counts.CM.transactions.tx_uncovered;
                  kl_transactions_by_sector;
                  kl_staged_bytes = CM.ranking_filled rates counts.CM.staged_copies;
                  kl_idle_bytes = CM.ranking_filled rates counts.CM.idle_copies;
                  kl_shared_loads = CM.ranking_filled rates counts.CM.shared_loads;
                  kl_barriers = CM.ranking_filled rates counts.CM.barriers;
                  kl_workgroup_bytes = workgroup_bytes;
                  kl_block_threads = block_threads;
                  kl_occupancy = Option.value counts.CM.occupancy ~default:1.;
                  kl_legs;
                  kl_spilled =
                    Option.exists counts.CM.reuse
                      ~f:(CM.spills ?cache_capacity_bytes:rates.CM.preset.capacity);
                  kl_fill = CM.ranking_launch_fill rates counts.CM.contexts;
                }) )

  (* The ranking score summed over a candidate's kernels, beside the roofline lower bound of the
     same kernels ([summaries_roofline]'s): [(rank, bound)], [rank >= bound] by
     {!Ir.Cost_model.ranking_seconds_of}' contract. [None] on launch overflow or where
     [summaries_roofline] is. Read by the untimed choosers only — [model_default], [model_explain]
     and the [auto] seeding gate. An explicit [capacity] / [cache_bandwidth] (the gate's own, or a
     test's) overrides the readings. *)
  let segments_ranking ?capabilities ?rates ?price_direct_loads ~peak_flops ~peak_memory_bandwidth
      ~limits (segs : LL.optimized list) : (float * float) option =
    Option.map
      (segments_legs ?capabilities ?rates ?price_direct_loads ~peak_flops ~peak_memory_bandwidth
         ~limits segs) ~f:(fun (bound, legs) ->
        (List.fold legs ~init:0. ~f:(fun acc l -> acc +. kernel_rank l), bound))

  let ranking_ms ?capabilities ~limits segs =
    let peak_flops, peak_memory_bandwidth = envelope ~limits in
    Option.map (segments_ranking ?capabilities ~peak_flops ~peak_memory_bandwidth ~limits segs)
      ~f:(fun (rank, bound) -> (rank *. 1e3, bound *. 1e3))

  let ranking_legs_ms ?capabilities ~limits segs =
    let peak_flops, peak_memory_bandwidth = envelope ~limits in
    Option.map (segments_legs ?capabilities ~peak_flops ~peak_memory_bandwidth ~limits segs)
      ~f:(fun (_, legs) ->
        let sum f =
          List.fold legs ~init:(Some 0.) ~f:(fun acc l ->
              Option.map2 acc (f l) ~f:(fun a b -> a +. (b *. 1e3)))
        in
        (sum (fun l -> l.kl_legs.CM.compute), sum (fun l -> l.kl_legs.CM.memory)))

  let ranking_multiprocessors ~limits =
    let u = untimed_limits limits in
    resolve multiprocessors_override u.multiprocessors
end
[@@alert untimed_limits "Untimed readings must not guide a timed search"]

module Ranking_reporting = struct
  let mma_peak_leg ~(limits : Ir.Backend_intf.hardware_limits) ~(accum_prec : Ir.Ops.prec)
      (format : Ir.Backend_intf.mma_input_format) =
    let rep = (Ir.Backend_intf.reporting_limits [@alert "-reporting_limits"]) limits.reporting in
    let fmt_name = Ir.Backend_intf.mma_input_format_name format in
    let check_finite ~label v =
      if Float.is_finite v && Float.(v > 0.) then Ok v
      else Error (Printf.sprintf "%s is not a finite positive number (%g)" label v)
    in
    let override, advisory =
      match format with
      | Mma_f16 -> (Some ("model_peak_mma_f16", peak_mma_f16_override), rep.mma_peak_f16)
      | Mma_bf16 -> (Some ("model_peak_mma_bf16", peak_mma_bf16_override), rep.mma_peak_bf16)
      | Mma_tf32 -> (Some ("model_peak_mma_tf32", peak_mma_tf32_override), rep.mma_peak_tf32)
      | Mma_fp8_e5m2 -> (Some ("model_peak_mma_fp8", peak_mma_fp8_override), rep.mma_peak_fp8)
      | Mma_f32 -> (None, None)
    in
    let from_config =
      match override with
      | None -> Ok None
      | Some (key, ov) -> (
          match Lazy.force ov with
          | Ok None -> Ok None
          | Ok (Some v) -> Ok (Some (v, Mma_peak_config key))
          | Error msg -> Error msg)
    in
    match from_config with
    | Error msg -> Mma_peak_unavailable msg
    | Ok (Some (v, src)) -> Mma_peak_found (v, src)
    | Ok None -> (
        match advisory with
        | Some { Ir.Backend_intf.mma_peak_flops; mma_peak_provenance; mma_peak_accum } -> (
            let accum_matches =
              match (mma_peak_accum, accum_prec) with
              | Ir.Backend_intf.Any_accum, _ -> true
              | Ir.Backend_intf.F32_accum_only, Ir.Ops.Single_prec _ -> true
              | Ir.Backend_intf.F32_accum_only, _ -> false
            in
            if not accum_matches then
              Mma_peak_unavailable
                (Printf.sprintf
                   "emitted %s with %s accumulator has no matching advisory peak (advisory peak \
                    describes f32 accumulation; set model_peak_mma_%s to override)"
                   fmt_name (Ir.Ops.prec_string accum_prec) fmt_name)
            else
              match check_finite ~label:("mma_peak_" ^ fmt_name) mma_peak_flops with
              | Ok v -> Mma_peak_found (v, Mma_peak_backend mma_peak_provenance)
              | Error msg -> Mma_peak_unavailable msg)
        | None when rep.mma_uses_scalar_peak -> (
            match fst (envelope_legs ~limits) with
            | None ->
                Mma_peak_unavailable
                  (Printf.sprintf
                     "no scalar peak_flops for mma-%s under scalar-ALU rule (set model_peak_flops)"
                     fmt_name)
            | Some (v, src) -> (
                match check_finite ~label:"peak_flops" v with
                | Ok v -> Mma_peak_found (v, Mma_peak_scalar_alu src)
                | Error msg -> Mma_peak_unavailable msg)
            | exception (Utils.Invalid_config_value _ as exn) ->
                (* [envelope_legs] resolves both overrides, so the key is the exception's to
                   name. *)
                Mma_peak_unavailable
                  (Printf.sprintf "invalid envelope override (%s)" (Stdlib.Printexc.to_string exn)))
        | None ->
            Mma_peak_unavailable
              (Printf.sprintf "no mma peak for format %s (set model_peak_mma_%s or backend limits)"
                 fmt_name fmt_name))
end
[@@alert reporting_limits "MMA peaks are for reports only"]
