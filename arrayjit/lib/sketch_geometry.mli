(** Private batch, companion, zero and launch geometry interface behind {!Sketch_families}. *)

open Base
open Sketch_sites

val zero_expansion_witness : matmul_site -> string option

type batch_layout = [ `Serial | `Grid | `Grid_inner ]

val batch_layout_of : sketch_params -> batch_layout
val batch_grid_of : batch_layout -> bool
val batch_inner_of : batch_layout -> bool

type row_parts = {
  rp_block : Ir.Schedule.schedule;
  rp_inner : Ir.Indexing.symbol;
  rp_rest : Ir.Schedule.schedule;
}

val hoist_above : outer:Ir.Indexing.symbol -> Ir.Indexing.symbol list -> Ir.Schedule.schedule
val epilogue_shared : sketch_params -> bool

val shared_folded_zero :
  p:sketch_params ->
  target:Ir.Tnode.t ->
  Ir.Low_level.optimized ->
  ((Ir.Indexing.symbol list * Ir.Indexing.symbol list) option, Ir.Schedule.refusal) Result.t

val zero_geometry :
  ?layout:batch_layout ->
  ?folded:Ir.Indexing.symbol list * Ir.Indexing.symbol list ->
  matmul_site ->
  mk_zops:
    (zi:Ir.Indexing.symbol ->
    zj:Ir.Indexing.symbol ->
    interior:Ir.Indexing.symbol list ->
    Ir.Schedule.schedule) ->
  (Ir.Schedule.schedule, Ir.Schedule.refusal) Result.t

val epilogue_tail_loop_syms : target:Ir.Tnode.t -> Ir.Low_level.optimized -> Ir.Indexing.symbol list

val companion_geometry :
  site_syms:(Ir.Indexing.symbol * int) list ->
  skip:Ir.Indexing.symbol list ->
  expanded_zeros:Ir.Tnode.t list ->
  annotate:((Ir.Indexing.symbol * int) list -> Ir.Schedule.schedule) ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.schedule, string) Result.t

val companion_coverage_unsupported : tensorized:bool -> string -> ('a, Ir.Schedule.refusal) Result.t
val matmul_site_chain : matmul_site -> (Ir.Indexing.symbol * int) list

val matmul_coverage_view :
  ?fused_opt:Ir.Low_level.optimized ->
  coalesced:coalesce_layout option ->
  fused:bool ->
  opt:Ir.Low_level.optimized ->
  matmul_site ->
  (Ir.Low_level.optimized * Ir.Indexing.symbol list, string) Result.t

val matmul_coverage_witness :
  ?fused_opt:Ir.Low_level.optimized ->
  ?coalesced:coalesce_layout ->
  opt:Ir.Low_level.optimized ->
  fused:bool ->
  matmul_site ->
  string option

val cpu_companion_writes :
  site_syms:(Ir.Indexing.symbol * int) list ->
  skip:Ir.Indexing.symbol list ->
  expanded_zeros:Ir.Tnode.t list ->
  Ir.Low_level.optimized ->
  string option

val cpu_companion_geometry :
  site_syms:(Ir.Indexing.symbol * int) list ->
  skip:Ir.Indexing.symbol list ->
  expanded_zeros:Ir.Tnode.t list ->
  Ir.Low_level.optimized ->
  Ir.Schedule.schedule

val cpu_mma_companion_writes :
  opt:Ir.Low_level.optimized -> fused:bool -> matmul_site -> string option

val cpu_mma_companion_geometry :
  opt:Ir.Low_level.optimized -> fused:bool -> matmul_site -> Ir.Schedule.schedule

val cpu_companion_exclusion :
  what:string ->
  string option ->
  (unit -> ('l, exclusion_policy, 'a) Ir.Schedule_space.child) ->
  ('l, exclusion_policy, 'a) Ir.Schedule_space.child

val matmul_chain_roles : matmul_site -> [ `Batch | `Row | `Col ] list

val companion_role_ops :
  roles:[ `Batch | `Row | `Col ] array ->
  annotate_role:([ `Batch | `Row | `Col ] -> Ir.Indexing.symbol -> Ir.Schedule.schedule) ->
  row_parts:(?extent:int -> Ir.Indexing.symbol -> row_parts) ->
  layout:batch_layout ->
  (Ir.Indexing.symbol * int) list ->
  Ir.Schedule.schedule

val matmul_batch_loops : matmul_site -> (Ir.Indexing.symbol * int) list

val launch_geometry_refutation :
  limits:Ir.Device_description.hardware_limits -> Ir.Schedule.launch_geometry -> string option

val batch_grid_twin_ok : matmul_site -> bool
val gpu_stage_bank_pad_stride : prec:Ir.Ops.prec -> int -> int option
val gpu_stage_padded_minor : prec:Ir.Ops.prec -> no_bank_pad:bool -> int -> int

val bank_pad_drops_residency_tier :
  limits:Ir.Device_description.hardware_limits ->
  grid_blocks:int ->
  wg_threads:int ->
  unpadded_bytes:int ->
  padded_bytes:int ->
  min_gain:float ->
  bool

val gpu_blocktile_split_wg_x : bm:int -> bn:int -> bk:int -> tm:int -> tn:int -> bool
val matmul_launch_geometry : matmul_site -> sketch_params -> Ir.Schedule.launch_geometry
val conv_launch_geometry : conv_site -> sketch_params -> Ir.Schedule.launch_geometry
val site_batch_ops : layout:batch_layout -> matmul_site -> Ir.Schedule.schedule
val batch_hoist_swaps : matmul_site -> Ir.Schedule.schedule

val row_hoists :
  layout:batch_layout ->
  matmul_site ->
  i_i:Ir.Indexing.symbol ->
  Ir.Schedule.schedule * Ir.Schedule.schedule

val k_blocks : matmul_site -> Ir.Indexing.symbol list -> Ir.Indexing.symbol list
val k_extent_label : matmul_site -> string
