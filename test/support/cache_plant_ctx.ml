(** Context-reading single-identity helpers over {!Test_utils.Cache_plant} (gh-ocannl-2927).

    Reads a {!Context.t}'s timing identity once so eligibility, key derivation, and planting all
    agree on that single read. Lives in its own support library rather than [test_utils] because
    [test_utils] deliberately links no backend ([test/support/dune]), while reading a {!Context.t}
    requires [arrayjit.context] (and keeping it separate avoids pulling every [test_utils] dependant
    into edits here). *)

open Base
module Cache_plant = Test_utils.Cache_plant

type snapshot = {
  backend : string;
  facts : Ir.Backend_intf.backend_facts;
  timing_identity : Ir.Backend_intf.timing_identity option;
  limits : Ir.Backend_intf.hardware_limits;
  capabilities : Ir.Backend_intf.codegen_capabilities;
}

(** [snapshot ?timing_identity ctx] unpacks [ctx]'s backend name, facts, hardware limits, and
    codegen capabilities, and reads [timing_identity ctx] (default {!Context.timing_identity}) once.
*)
let snapshot ?(timing_identity = Context.timing_identity) ctx : snapshot =
  {
    backend = Context.backend_name ctx;
    facts = Context.backend_facts ctx;
    timing_identity = timing_identity ctx;
    limits = Context.hardware_limits ctx;
    capabilities = Context.codegen_capabilities ctx;
  }

let keyed s = Option.is_some s.timing_identity

let key s canon =
  Cache_plant.key ~backend:s.backend ~facts:s.facts ~timing_identity:s.timing_identity
    ~limits:s.limits ~capabilities:s.capabilities canon

(** [plant ... ~cache_dir s canon] plants an entry for [canon] under [s]'s single [timing_identity]
    read and returns a {!Cache_plant.producer} ready for {!Cache_plant.charge} and
    {!Cache_plant.rests_on}. *)
let plant ?saved ?segments ?best_ms ?baseline_ms ?refusals ~cache_dir s canon : Cache_plant.producer
    =
  let ios =
    Cache_plant.plant ?saved ?segments ?best_ms ?baseline_ms ?refusals ~cache_dir ~backend:s.backend
      ~facts:s.facts ~timing_identity:s.timing_identity ~limits:s.limits
      ~capabilities:s.capabilities canon
  in
  { Cache_plant.keyed = Option.is_some s.timing_identity; ios }

(** [producer_of_ctx ?timing_identity ... ~cache_dir ctx canon] reads [timing_identity ctx] once,
    derives eligibility and key from that single value, plants the entry into [cache_dir], and
    returns a {!Cache_plant.producer} ready for {!Cache_plant.charge} and {!Cache_plant.rests_on}.
*)
let producer_of_ctx ?(timing_identity = Context.timing_identity) ?saved ?segments ?best_ms
    ?baseline_ms ?refusals ~cache_dir ctx canon : Cache_plant.producer =
  let snap = snapshot ~timing_identity ctx in
  plant ?saved ?segments ?best_ms ?baseline_ms ?refusals ~cache_dir snap canon

(** [placement_keyed ios] is whether a [Train.tune_placements] call keyed its placement store: when
    the placement store is enabled, [Train.tune_placements] unconditionally performs a placement
    lookup whenever its single [Context.timing_identity] read succeeds, before any arm search or
    store, so checking for a placement [Lookup] derives eligibility from that read independently of
    whether any store was attempted or committed (gh-ocannl-2927). *)
let placement_keyed ios =
  List.exists ios ~f:(fun (io : Ir.Schedule_cache.cache_io) ->
      (match io.op with Ir.Schedule_cache.Lookup -> true | Ir.Schedule_cache.Store -> false)
      && String.equal (Cache_plant.store_kind io) "placement")

(** [schedule_keyed ios] is whether a search recorded a schedule [Lookup], independent of any store
    attempt (for [Train.tune_placements] calls with the placement store disabled that still tune arm
    schedules). *)
let schedule_keyed ios =
  List.exists ios ~f:(fun (io : Ir.Schedule_cache.cache_io) ->
      (match io.op with Ir.Schedule_cache.Lookup -> true | Ir.Schedule_cache.Store -> false)
      && String.equal (Cache_plant.store_kind io) "schedule")
