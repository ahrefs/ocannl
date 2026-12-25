open Base
open Schedule_transforms
include Schedule_fission_intf.S with type schedule := schedule and type refusal := refusal

val gpu_fission_keep_mapping : bool Lazy.t

val fission_default_classified :
  scatter_packets:bool ->
  ?promote_locals:bool ->
  ?keep_mapping:mapping_probe ->
  preset:(Low_level.optimized -> schedule) ->
  zero_sched:(Tnode.t list -> schedule) ->
  static_indices:Indexing.static_symbol list ->
  Low_level.optimized ->
  (Low_level.Scheduled.open_, refusal) Result.t
