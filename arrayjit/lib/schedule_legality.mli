(** Schedule legality queries. Public contracts are in [Schedule]. *)

open Base
open Schedule_transforms

type op_verdict = Op_legal | Op_illegal of string | Op_unknown of string
[@@deriving sexp_of, equal]

type pipeline_violation =
  | Read_outside_rotor of { tile : Tnode.t; rotor : Indexing.symbol }
  | Rotor_not_serial of { tile : Tnode.t; rotor : Indexing.symbol; axis : Low_level.axis_type }
[@@deriving sexp_of, variants]

val pipeline_violation : _ Low_level.optimized_over -> pipeline_violation option
val pipeline_violation_message : pipeline_violation -> string
val pipeline_violation_feature : pipeline_violation -> string
val pipeline_violation_cause : site:string -> pipeline_violation -> Schedule_outcome.cause

type fragment_scope_violation =
  | Tile_replicated of { fragment : Tnode.t; tiles : int }
  | Scope_not_leading of { fragment : Tnode.t }
  | Tile_unbracketed of { fragment : Tnode.t }
[@@deriving sexp_of, variants]

val fragment_scope_violations : Low_level.optimized -> fragment_scope_violation list
val fragment_scope_violation_message : fragment_scope_violation -> string
val loop_iterations_independent : decision:(Tnode.t -> Tnode.decision) -> Low_level.t -> op_verdict

val op_legality :
  ?facts:Device_description.legality_facts ->
  ?static_indices:Indexing.static_symbol list ->
  Low_level.optimized ->
  optop ->
  op_verdict

val schedule_legality :
  ?facts:Device_description.legality_facts ->
  ?static_indices:Indexing.static_symbol list ->
  Low_level.optimized ->
  schedule ->
  (optop * op_verdict) list

val thread_storage :
  workgroup_shared:Set.M(Tnode).t ->
  decision:(Tnode.t -> Tnode.decision) ->
  Tnode.t ->
  Low_level.thread_storage

val format_binding_race :
  site:string -> tn:Tnode.t -> idcs:Indexing.Index_vec.t -> reason:string -> string
