(** Candidate transforms and conversions between saved schedules and search specs. *)

open Base
open Autotune_spec

val flat_schedule : form -> Ir.Schedule_cache.saved_schedule
val is_fissioned : form -> bool
val spec_of_form : form -> spec
val saved_is_tensorized : Ir.Schedule_cache.saved_schedule -> bool
val has_shared : Ir.Schedule_cache.saved_schedule -> bool

val extend_spec :
  digest_after:string -> form -> unit_gen -> Ir.Schedule_cache.saved_optop -> spec option

type captured = {
  cap_form : form;
  cap_units : unit_gen list;
  cap_opts : Ir.Low_level.optimized list;
  cap_digest_after : string;
}

type candidate_transform_plan = {
  ct_transform : Ir.Backend_intf.lowered_transform;
  ct_duplicate : string option ref;
  ct_captured : captured option ref;
  ct_pristine : Ir.Low_level.optimized option ref;
}

val candidate_transform :
  ?seen:string Hash_set.Poly.t ->
  ?on_privatize_drops:(Autotune_types.privatize_drop list -> unit) ->
  static_indices:Ir.Indexing.static_symbol list ->
  canon:Ir.Schedule_cache.canonical ->
  limits:Ir.Backend_intf.hardware_limits ->
  scatter_packets:bool ->
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  is_gpu:bool ->
  is_cpu:bool ->
  provenance:Ir.Schedule_outcome.provenance ->
  strict_replay:bool ->
  candidate:string ->
  spec ->
  candidate_transform_plan

val spec_of_saved :
  saved:Ir.Schedule_cache.saved_schedule ->
  segments:Ir.Schedule_cache.saved_segment list option ->
  spec
