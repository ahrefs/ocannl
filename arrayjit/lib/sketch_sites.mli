(** Private site-detection and capability-gate interface behind {!Sketch_families}. *)

open Base

module Result_syntax : sig
  val ( let* ) : ('a, 'e) Result.t -> ('a -> ('b, 'e) Result.t) -> ('b, 'e) Result.t
  val ( let+ ) : ('a, 'e) Result.t -> ('a -> 'b) -> ('b, 'e) Result.t
end

val refuse : string -> ('a, Ir.Schedule.refusal) Result.t

type coalesce_layout = Coalesce_columns | Coalesce_contraction [@@deriving sexp]

type sketch_params = {
  sk_gpu : bool;
  sk_mma : bool;
  sk_simd : int;
  sk_warps : int;
  sk_bm : int;
  sk_bn : int;
  sk_bk : int;
  sk_tm : int;
  sk_tn : int;
  sk_hoist : bool;
  sk_grid : bool;
  sk_pack_rest : bool;
  sk_conv : bool;
  sk_epilogue : bool;
  sk_batch_grid : bool;
  sk_batch_inner : bool;
  sk_coalesce : coalesce_layout option;
  sk_swizzle : Ir.Low_level.swizzle_kind option;
  sk_depth : int;
  sk_pack_prec : Ir.Ops.prec option;
  sk_tile : Ir.Register_tile.t option;
  sk_no_bank_pad : bool;
}
[@@deriving sexp]

val mma_format_triples :
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  (Ir.Device_description.mma_input_format
  * Ir.Device_description.mma_input_format
  * Ir.Device_description.mma_input_format)
  list

val mma_tile_for_precisions :
  Ir.Device_description.mma_capability ->
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  (int * int * int) option

val wide_acc_withholding :
  Ir.Device_description.mma_capability ->
  scope:Ir.Device_description.mma_emission_scope ->
  d_prec:Ir.Ops.prec ->
  string option

val wide_acc_withholds :
  Ir.Device_description.mma_capability ->
  scope:Ir.Device_description.mma_emission_scope ->
  d_prec:Ir.Ops.prec ->
  bool

val mma_tile_for_precisions_in_scope :
  Ir.Device_description.mma_capability ->
  scope:Ir.Device_description.mma_emission_scope ->
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  (int * int * int) option

val cpu_register_tile_prec :
  limits:Ir.Device_description.hardware_limits -> Ir.Ops.prec -> Ir.Ops.prec

val cpu_uniform_vec_capable :
  limits:Ir.Device_description.hardware_limits ->
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  bool

val tensorized_capability_refutation :
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  string option

val mma_staged_layout_for_precisions :
  Ir.Device_description.mma_capability ->
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  Ir.Low_level.swizzle_kind option

type matmul_site = {
  m_i : Ir.Indexing.symbol;
  m_j : Ir.Indexing.symbol;
  m_k : Ir.Indexing.symbol;
  m_ni : int;
  m_nj : int;
  m_nk : int;
  m_ko : (Ir.Indexing.symbol * int) list;
  m_bo : (Ir.Indexing.symbol * int) list;
  m_bi : (Ir.Indexing.symbol * int) list;
  m_row_axis : int;
  m_row_stride : int;
  m_d : Ir.Tnode.t;
  m_a : Ir.Tnode.t;
  m_b : Ir.Tnode.t;
  m_a_round : Ir.Ops.prec option;
  m_b_round : Ir.Ops.prec option;
  m_zeroed : bool;
  m_tb : bool option;
  m_fma : bool;
  m_guarded : bool;
}

val strip_stmts : Ir.Low_level.t list -> Ir.Low_level.t list
val serial_nest_of : Ir.Low_level.t -> (Ir.Indexing.symbol * int) list * Ir.Low_level.t
val collect_gets : Ir.Low_level.scalar_t -> (Ir.Tnode.t * Ir.Indexing.Index_vec.t) list
val count_matmul_detections : (unit -> 'a) -> 'a * int
val detect_matmul : Ir.Low_level.t -> matmul_site option

val read_prec :
  a:Ir.Tnode.t ->
  a_round:Ir.Ops.prec option ->
  b_round:Ir.Ops.prec option ->
  Ir.Tnode.t ->
  Ir.Ops.prec

val operand_prec : matmul_site -> Ir.Tnode.t -> Ir.Ops.prec
val reads_rounded : matmul_site -> bool
val sink : Ir.Indexing.symbol -> Ir.Indexing.symbol list -> Ir.Schedule.schedule
val pad_to : axis:Ir.Indexing.symbol -> extent:int -> int -> Ir.Schedule.schedule
val pad_composition_ok : n_staged:int -> n_operands:int -> bool
val blocks_of : int -> int -> int
val pad_waste_max : unit -> float

type exclusion_policy =
  | Pad_waste
  | Cpu_companions
  | Geometry_lattice
  | No_prefetch_iteration
  | Async_element_width
  | Packed_footprint
  | Nothing_to_pack
  | Hoisted_alternative
[@@deriving sexp]

val equal_exclusion_policy : exclusion_policy -> exclusion_policy -> bool

val judge_pad_waste :
  ('d * (string * int * int) list * ('l, exclusion_policy, 'a) Ir.Schedule_space.child) list ->
  ('d * ('l, exclusion_policy, 'a) Ir.Schedule_space.child) list

val matmul_mma_scope : matmul_site -> bk:int -> Ir.Device_description.mma_emission_scope

type conv_axis = {
  cx_o : Ir.Indexing.symbol;
  cx_no : int;
  cx_k : Ir.Indexing.symbol;
  cx_nk : int;
  cx_stride : int;
  cx_dilation : int;
  cx_offset : int;
}

module Conv_window : sig
  type t = private Repeats
end

type conv_site = private {
  c_loops : Ir.Indexing.symbol list;
  c_outer : (Ir.Indexing.symbol * int) list;
  c_kernel : Ir.Indexing.symbol list;
  c_axes : conv_axis list;
  c_window : Conv_window.t;
  c_row : Ir.Indexing.symbol;
  c_nrow : int;
  c_oc : Ir.Indexing.symbol;
  c_noc : int;
  c_red : Ir.Indexing.symbol;
  c_nred : int;
  c_d : Ir.Tnode.t;
  c_d_syms : Ir.Indexing.symbol list;
  c_a : Ir.Tnode.t;
  c_b : Ir.Tnode.t;
  c_a_round : Ir.Ops.prec option;
  c_b_round : Ir.Ops.prec option;
  c_zeroed : bool;
  c_fma : bool;
}

val conv_mma_scope : conv_site -> Ir.Device_description.mma_emission_scope

type pad_role = Ir.Schedule.pad_role = Pad_row | Pad_column | Pad_reduction
type seed_pad = { pad_role : pad_role; pad_extent : int; pad_block : int }

val pad_masks_accumulator : pad_role -> bool
val seed_pads_mask_accumulator : seed_pad list -> bool
val block_divides : int -> int -> bool
val matmul_acc_masked : matmul_site -> bm:int -> bn:int -> bool
val matmul_seed_pads : matmul_site -> sketch_params -> seed_pad list option
val conv_pads : conv_site -> sketch_params -> seed_pad list
val conv_gpu_pad_multiples : conv_site -> int * int * int -> int * int * int
val cpu_conv_acc_masked : conv_site -> bm:int -> bool
val gpu_conv_acc_masked : conv_site -> bm:int -> tm:int -> bn:int -> bk:int -> bool
val conv_acc_masked : conv_site -> sketch_params -> bool
val conv_fragment_certain : conv_site -> bool
val conv_pad_scratch_certain : conv_site -> gpu:bool -> masked:bool -> bool
val conv_seed_pads : conv_site -> sketch_params -> seed_pad list option
val detect_conv : Ir.Low_level.t -> conv_site option
val conv_operand_prec : conv_site -> Ir.Tnode.t -> Ir.Ops.prec

val detect_matmul_canonical :
  Ir.Low_level.optimized -> (matmul_site * Ir.Schedule.schedule * Ir.Low_level.optimized) option

val reduction_sink :
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) -> Ir.Low_level.optimized -> Ir.Schedule.schedule
