(** Private schedule builders and packing predicates interface behind {!Sketch_families}. *)

open Base
open Sketch_sites

val hoistable : Ir.Tnode.t -> bool
val site_hoistable : matmul_site -> Ir.Tnode.t -> bool
val strided_row_link_time_witness : matmul_site -> string
val strided_row_in_place_witness : matmul_site -> what:string -> string

val with_packing_shape :
  [ `Serial | `Hoisted | `Hoisted_grid | `Hoisted_grid_pack_rest | `Grid_pack_rest | `Grid ] ->
  sketch_params ->
  sketch_params

val cpu_pack_grid_outermost : sk_grid:bool -> sk_hoist:bool -> sk_pack_rest:bool -> bool
val reduction_blocks_repeat : matmul_site -> bk:int -> bool
val gpu_mma_fragment : matmul_site -> bm:int -> bn:int -> bk:int -> bool
val gpu_mma_pad_scratch : matmul_site -> bm:int -> bn:int -> bk:int -> bool
val inner_k_blocks_repeat : matmul_site -> bk:int -> bool
val gpu_mma_padded : matmul_site -> bm:int -> bn:int -> bk:int -> bool
val whole_triple_fragment : matmul_site -> bool
val matmul_fragment_certain : Ir.Low_level.optimized -> sketch_params -> bool
val matmul_pad_scratch_certain : Ir.Low_level.optimized -> sketch_params -> bool
val matmul_fragment_bytes : matmul_site -> bm:int -> bn:int -> int

val cpu_pack_fragment_bytes :
  matmul_site ->
  shape:[ `Serial | `Hoisted | `Hoisted_grid | `Hoisted_grid_pack_rest | `Grid_pack_rest | `Grid ] ->
  bm:int ->
  bn:int ->
  bk:int ->
  int

val cpu_pack_grid_chunk_tiles :
  matmul_site ->
  shape:[ `Serial | `Hoisted | `Hoisted_grid | `Hoisted_grid_pack_rest | `Grid_pack_rest | `Grid ] ->
  prec_bytes:int ->
  sketch_params ->
  int

val cpu_pack_grid_chunk_bytes :
  matmul_site ->
  shape:[ `Serial | `Hoisted | `Hoisted_grid | `Hoisted_grid_pack_rest | `Grid_pack_rest | `Grid ] ->
  prec_bytes:int ->
  sketch_params ->
  int

val cpu_mma_epilogue_cell_updates : matmul_site -> Ir.Low_level.optimized -> int option

val cpu_mma_grid_updates_bound :
  ?epilogue_cell_updates:int -> matmul_site -> sketch_params -> cap:int -> int

val cpu_pack_fused_partial_witness : matmul_site -> sketch_params -> string option
val conv_real_stmts : conv_site -> Ir.Low_level.optimized -> Ir.Low_level.t list
val conv_coverage_witness : opt:Ir.Low_level.optimized -> fused:bool -> conv_site -> string option

val conv_direct_companion_writes :
  opt:Ir.Low_level.optimized -> fused:bool -> conv_site -> string option

val conv_aligned_grid : conv_site -> Ir.Low_level.optimized -> Ir.Schedule.schedule option

val coalesce_reduction_pair :
  ?static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  outer:Ir.Indexing.symbol ->
  inner:Ir.Indexing.symbol ->
  (Ir.Indexing.symbol * Ir.Low_level.optimized) option

val coalesced_at_site :
  layout:coalesce_layout ->
  matmul_site option ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.schedule * Ir.Low_level.optimized * matmul_site option) option

val coalesced :
  layout:coalesce_layout ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.schedule * Ir.Low_level.optimized) option

val coalesce_prefix :
  layout:coalesce_layout -> Ir.Low_level.optimized -> Ir.Schedule.schedule option

val with_sketch_builder_fault :
  (sketch_params -> (unit, Ir.Schedule.refusal) Result.t) -> (unit -> 'a) -> 'a

val sketch_schedule :
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  p:sketch_params ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.schedule, Ir.Schedule.refusal) Result.t
