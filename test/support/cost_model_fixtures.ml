(* Test-only conveniences over [Ir.Cost_model]'s exported extractions (audit CM-9 remainder,
   ahrefs/ocannl#2685): each is a pure wrapper over the library's own entry points, kept here so the
   library ships only what it runs. *)

open Base
module CM = Ir.Cost_model
module LL = Ir.Low_level
module Tn = Ir.Tnode

(* FLOPs per byte moved, [flops / max 1 (total_bytes)]. *)
let arithmetic_intensity (s : CM.summary) =
  Float.of_int s.flops /. Float.of_int (max 1 (CM.total_bytes s))

(* Single-list and pair wrappers over [CM.operand_census]: each runs the census traversal for the
   requested subset of lists. *)
let operand_deliveries ?is_global ~is_staged code =
  let c = CM.operand_census ?is_global ~is_staged code in
  (c.oc_staged, c.oc_direct)

let staged_copies ~is_staged code = (CM.operand_census ~is_staged code).oc_staged
let staged_idle_copies ~is_staged code = (CM.operand_census ~is_staged code).oc_idle
let shared_loads ~is_staged code = (CM.operand_census ~shared:true ~is_staged code).oc_shared

let workgroup_barriers code =
  (CM.operand_census ~barriers:true ~is_staged:(fun _ -> false) code).oc_barriers

(* [CM.ranking_seconds_of] over [CM.analyze], [CM.priced_reuse], and [CM.ranking_legs_of]. This
   fixture gathers only [summary] and [reuse] (plus caller-supplied [mma_flops] / [device_gathers]),
   so it rejects any [rates] setting [fill], [sector_rate], a [wg_capacity] table, [copy_rate],
   [idle_rate], [shared_rate], or [sync_rate] rather than silently pricing them against empty count
   lists. *)
let ranking_seconds ?peak_flops ?peak_memory_bandwidth ?(rates = CM.no_rates) ?(mma_flops = 0)
    ?(device_gathers = 0) ?max_resident_threads ~is_global (code : LL.t) : float option =
  let {
    CM.preset =
      {
        capacity = _;
        cache_rate = _;
        scalar_rate = _;
        dram_rate = _;
        matrix_rate = _;
        gather_rate = _;
        fill;
        sector_rate;
        wg_capacity;
        copy_rate;
      };
    idle_rate;
    shared_rate;
    sync_rate;
    (* Prices nothing without the [fill] refused below. *)
    lane_width = _;
  } =
    rates
  in
  let unsupported =
    List.filter_opt
      [
        Option.map fill ~f:(fun _ -> "fill");
        Option.map sector_rate ~f:(fun _ -> "sector_rate");
        (match wg_capacity with Capacity _ -> Some "wg_capacity" | Auto | Disabled -> None);
        Option.map copy_rate ~f:(fun _ -> "copy_rate");
        Option.map idle_rate ~f:(fun _ -> "idle_rate");
        Option.map shared_rate ~f:(fun _ -> "shared_rate");
        Option.map sync_rate ~f:(fun _ -> "sync_rate");
      ]
  in
  if not (List.is_empty unsupported) then
    invalid_arg
      ("Cost_model_fixtures.ranking_seconds does not gather counts for rates field(s): "
      ^ String.concat ~sep:", " unsupported);
  let summary = CM.analyze code in
  let reuse = CM.priced_reuse ?max_resident_threads ~is_global rates code in
  CM.ranking_seconds_of
    (CM.ranking_legs_of ?peak_flops ?peak_memory_bandwidth rates
       { (CM.counts_of summary) with reuse; mma_flops; device_gathers })

(* One read of a node the lineage stored computations for, through [CM.instantiation_cost] under the
   lineage's placements; [None] for a node with none. Nested virtual producers need no expansion: a
   stored computation carries every producer inlined when it was stored as a nested scope, exactly
   what a read replays, and a producer read that stayed a read is a read in the emitted code too.
   Memoized per lineage: partially apply to the context once per compile (passing both [ctx] and
   [tn] at each lookup allocates a fresh table). *)
let recompute_cost ?(static_indices = []) (ctx : LL.optimize_ctx) : Tn.t -> CM.recompute option =
  let memo = Hashtbl.create (module Tn) in
  fun tn ->
    Hashtbl.find_or_add memo tn ~default:(fun () ->
        Option.bind (Map.find ctx.LL.computations tn) ~f:(fun computations ->
            CM.instantiation_cost ~static_indices ~placements:ctx.placements ~self:tn computations))
