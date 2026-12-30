(** The search audits the roofline bound against admitted timings and records calibration rows for
    both admitted and refused candidates. *)

val bound_pruning_enabled : bool Lazy.t
val bound_prunable : Autotune_spec.spec -> bool

val emit_calibration :
  backend:Ir.Backend_intf.Backend_name.t ->
  device:int ->
  limits:Ir.Backend_intf.hardware_limits ->
  routine:string ->
  label:string ->
  digest:string ->
  settle:Autotune_types.batch_settle ->
  timing_result:Autotune_types.timing_result ->
  Ir.Low_level.optimized list ->
  unit
