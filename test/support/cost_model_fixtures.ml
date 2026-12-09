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

(* [CM.ranking_seconds_of] over [CM.analyze], [CM.launch_contexts] (with [is_private]) when a fill
   model is given, [CM.reuse_traffic] when a capacity or cache bandwidth is given,
   [CM.memory_transactions] with both a transaction rate and a lane width, [CM.operand_census] for
   staged / idle copies / barriers / shared loads. *)
let ranking_seconds ?peak_flops ?peak_memory_bandwidth ?cache_capacity_bytes ?cache_bandwidth
    ?issue_rate ?dram_bandwidth ?mma_rate ?mma_flops ?device_gathers ?device_gather_rate ?fill_model
    ?transaction_rate ?lane_width ?max_resident_threads ?staged_copy_rate ?staged_idle_rate
    ?shared_load_rate ?barrier_rate ?is_staged ?is_private ~is_global (code : LL.t) : float option =
  let s = CM.analyze code in
  let staged_copies, idle_copies =
    match is_staged with
    | Some is_staged when Option.is_some staged_copy_rate || Option.is_some staged_idle_rate ->
        let c = CM.operand_census ~is_staged code in
        ( (if Option.is_some staged_copy_rate then c.oc_staged else []),
          if Option.is_some staged_idle_rate then c.oc_idle else [] )
    | _ -> ([], [])
  in
  let barriers = if Option.is_some barrier_rate then workgroup_barriers code else [] in
  let contexts = lazy (CM.launch_contexts ?is_private code) in
  let launch = Option.map fill_model ~f:(fun fm -> (fm, Lazy.force contexts)) in
  let shared_loads =
    match (shared_load_rate, is_staged) with
    | Some _, Some is_staged ->
        CM.excess_shared_loads (Lazy.force contexts) (shared_loads ~is_staged code)
    | _ -> []
  in
  let transactions =
    match (transaction_rate, lane_width) with
    | Some _, Some lane_width -> CM.memory_transactions ~lane_width ~is_global code
    | _ -> []
  in
  let r =
    match (cache_capacity_bytes, cache_bandwidth) with
    | None, None -> None
    | _ -> Some (CM.reuse_traffic ?cache_capacity_bytes ?max_resident_threads ~is_global code)
  in
  CM.ranking_seconds_of ?peak_flops ?peak_memory_bandwidth ?cache_capacity_bytes ?cache_bandwidth
    ?issue_rate ?dram_bandwidth ?mma_rate ?mma_flops ?device_gathers ?device_gather_rate ?launch
    ~transactions ?transaction_rate ~staged_copies ~idle_copies ?staged_copy_rate ?staged_idle_rate
    ~shared_loads ?shared_load_rate ~barriers ?barrier_rate s r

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
        Option.bind (Hashtbl.find ctx.LL.computations tn) ~f:(fun computations ->
            CM.instantiation_cost ~static_indices ~placements:ctx.placements ~self:tn computations))
