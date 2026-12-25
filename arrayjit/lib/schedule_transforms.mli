(** Private transform driver. [Schedule] exposes the checked operations and their contracts. *)

open Base
module Tn = Tnode

type pad_role = Pad_row | Pad_column | Pad_reduction

val acc_masked : pad_role -> bool

type optop =
  | Split of {
      axis : Indexing.symbol;
      factor : int;
      outer : Low_level.axis_type;
      inner : Low_level.axis_type;
      outer_index : Indexing.symbol;
      inner_index : Indexing.symbol;
    }
  | Swap of { outer : Indexing.symbol; inner : Indexing.symbol }
  | Retype of { axis : Indexing.symbol; ty : Low_level.axis_type }
  | Unroll of { axis : Indexing.symbol; materialize : bool }
  | Partition of {
      axis : Indexing.symbol;
      breakpoints : int list;
      segment_indices : Indexing.symbol list;
    }
  | Pad of { axis : Indexing.symbol; to_multiple_of : int }
  | Coalesce of { outer : Indexing.symbol; inner : Indexing.symbol; merged : Indexing.symbol }
  | Stage of {
      source : Tnode.t;
      tile_loops : Indexing.symbol list;
      shared : bool;
      cooperative : int option;
      hoisted : bool;
      swizzle : Low_level.swizzle_kind option;
      pad_stride : int option;
      pipeline_depth : int;
      tile_prec : Ops.prec option;
    }
  | Privatize of { target : Tnode.t; over : Indexing.symbol; acc_prec : Ops.prec }
  | Expand_zero of { tn : Tnode.t; indices : Indexing.symbol list }
  | Tensorize of {
      i : Indexing.symbol;
      j : Indexing.symbol;
      k : Indexing.symbol;
      lane : Indexing.symbol;
      simd_width : int;
      tile : Register_tile.t option;
    }
  | Fold_mma of {
      query : Indexing.symbol;
      lane : Indexing.symbol;
      block : Indexing.symbol;
      width : int;
    }
  | Fuse_epilogue of { target : Tnode.t; shared : bool }
  | Split_reduce of {
      axis : Indexing.symbol;
      target : Tnode.t;
      num_blocks : int;
      block_index : Indexing.symbol;
      inner_index : Indexing.symbol;
      combine_indices : Indexing.symbol list;
    }
[@@deriving sexp_of]

val optop_constructors : string list
val optop_name : optop -> string

type schedule = optop list [@@deriving sexp_of]

val tile_namespace : string
val max_unroll_copies : int
val max_pipeline_depth : int

val split :
  axis:Indexing.symbol ->
  factor:int ->
  outer:Low_level.axis_type ->
  inner:Low_level.axis_type ->
  optop * Indexing.symbol * Indexing.symbol

val partition : axis:Indexing.symbol -> breakpoints:int list -> optop * Indexing.symbol list
val pad_edge_breakpoint : extent:int -> block:int -> int option
val pad_edge_partition : block_loop:Indexing.symbol -> extent:int -> block:int -> optop list
val partition_breakpoints : axis:Indexing.symbol -> Low_level.t -> int list
val fold_mma : query:Indexing.symbol -> width:int -> optop * Indexing.symbol * Indexing.symbol
val coalesce : outer:Indexing.symbol -> inner:Indexing.symbol -> optop * Indexing.symbol
val expand_zero : tn:Tnode.t -> optop * Indexing.symbol list
val privatize : accum_prec:(Ops.prec -> Ops.prec) -> target:Tnode.t -> over:Indexing.symbol -> optop
val is_privatize_index_vectors_refusal : Schedule_outcome.rejection_key -> bool
val privatize_index_vectors_refusal : Tnode.t -> string

val split_reduce :
  axis:Indexing.symbol ->
  target:Tnode.t ->
  num_blocks:int ->
  optop * Indexing.symbol * Indexing.symbol * Indexing.symbol list

val stage :
  ?shared:bool ->
  ?cooperative:int ->
  ?hoisted:bool ->
  ?swizzle:Low_level.swizzle_kind ->
  ?pad_stride:int ->
  ?pipeline_depth:int ->
  ?tile_prec:Ops.prec ->
  source:Tnode.t ->
  tile_loops:Indexing.symbol list ->
  unit ->
  optop

val tensorize :
  ?tile:Register_tile.t ->
  i:Indexing.symbol ->
  j:Indexing.symbol ->
  k:Indexing.symbol ->
  simd_width:int ->
  unit ->
  optop * Indexing.symbol

val add_symbol : Indexing.axis_index -> Indexing.symbol -> Indexing.axis_index option
val split_reduce_hoist : Low_level.optimized -> optop -> Indexing.symbol list

val fuse_epilogue_result :
  target:Tnode.t -> Low_level.optimized -> (Low_level.optimized, string) Result.t

val fuse_epilogue_witness : target:Tnode.t -> Low_level.optimized -> string option
val can_fuse_epilogue : target:Tnode.t -> Low_level.optimized -> bool
val hoisted_read_rounding : source:Tnode.t -> round_prec:Ops.prec -> (float -> float) option
val hoistable_constant : Tnode.t -> bool
val may_replace_by_packed_tile : Tnode.Placements.open_ -> Tnode.t -> bool
val settled_on_device : Tnode.Placements.open_ -> Tnode.t -> bool

val apply :
  ?static_indices:Indexing.static_symbol list ->
  schedule ->
  Low_level.optimized ->
  Low_level.optimized

type refusal = Schedule_outcome.cause

val or_raise_transform : ('a, refusal) Result.t -> 'a

val apply_classified :
  ?static_indices:Indexing.static_symbol list ->
  schedule ->
  Low_level.optimized ->
  (Low_level.optimized, refusal) Result.t

val privatized_tile_widens : tile:Tnode.t -> Low_level.t -> bool
val rekey_scope_ids : base_ids:Low_level.scope_id list -> tile:Tnode.t -> Low_level.t -> Low_level.t
val with_transform_fault : (optop -> (unit, refusal) Result.t) -> (unit -> 'a) -> 'a

type privatize_tile_violation =
  | Privatize_tile_split of {
      target : Tnode.t;
      tile : Tnode.t;
      loop : Indexing.symbol;
      axis : Low_level.axis_type;
    }
[@@deriving sexp_of, variants, equal]

val privatize_tile_violation : _ Low_level.optimized_over -> privatize_tile_violation option
val privatize_tile_violation_message : ?op:optop -> privatize_tile_violation -> string

val privatize_tile_violation_cause :
  site:string -> privatize_tile_violation -> Schedule_outcome.cause

val written_nodes : Low_level.t -> Set.M(Tnode).t

(* The oracle probes the same application state and checks as the driver. *)
type application
type scope_grammar_violation
type pad_mask

val start_application : static_indices:Indexing.static_symbol list -> Low_level.t -> application

val apply_opt_op_unchecked :
  app:application -> Low_level.optimized -> optop -> (Low_level.optimized, refusal) Result.t

val apply_opt_op :
  app:application -> Low_level.optimized -> optop -> (Low_level.optimized, refusal) Result.t

val probe_opt_op : Low_level.optimized -> optop -> (Low_level.optimized, refusal) Result.t
val scope_grammar_added : before:Low_level.t -> after:Low_level.t -> scope_grammar_violation option
val scope_grammar_message : op:optop -> scope_grammar_violation -> string
val check_entry_scope_purity : caller:string -> Low_level.t -> unit
val transform_fault : (optop -> (unit, refusal) Result.t) Stdlib.Domain.DLS.key
val find_loops : ?in_scopes:bool -> Indexing.symbol -> Low_level.t -> Low_level.t list

val tensorize_llc :
  zero_fringe:(Tn.t -> bool) ->
  i:Indexing.symbol ->
  j:Indexing.symbol ->
  k:Indexing.symbol ->
  lane:Indexing.symbol ->
  simd_width:int ->
  tile:Register_tile.t option ->
  Low_level.t ->
  (Low_level.t * pad_mask list, refusal) Result.t

val apply_split :
  axis:Indexing.symbol ->
  factor:int ->
  outer:Low_level.axis_type ->
  inner:Low_level.axis_type ->
  outer_index:Indexing.symbol ->
  inner_index:Indexing.symbol ->
  Low_level.t ->
  (Low_level.t, refusal) Result.t

(* Fold recognition and the dry run used by the presets. *)
val ( let* ) : 'a option -> ('a -> 'b option) -> 'b option

type floop = {
  index : Indexing.symbol;
  from_ : int;
  to_ : int;
  body : Low_level.t;
  axis : Low_level.axis_type;
}

type fold_site = {
  fs_rows : floop list;
  fs_query : Indexing.symbol;
  fs_s : Tn.t;
  fs_u : Tn.t;
  fs_body : Low_level.t list;
}

val find_fold_site : Low_level.t -> fold_site option

val fold_score_nest :
  s_tile:Tn.t ->
  Low_level.t ->
  (Indexing.symbol
  * int
  * Indexing.symbol
  * int
  * (Tnode.t * Indexing.Index_vec.t)
  * (Tnode.t * Indexing.Index_vec.t)
  * Low_level.scalar_t)
  option

val fold_value_nest :
  s_tile:Tn.t ->
  u_tile:Tn.t ->
  Low_level.t ->
  (Indexing.symbol * int * Indexing.symbol * int * (Tn.t * Indexing.Index_vec.t)) option

val apply_fold_mma :
  query:Indexing.symbol ->
  lane:Indexing.symbol ->
  block:Indexing.symbol ->
  width:int ->
  Low_level.optimized ->
  (Low_level.optimized, refusal) Result.t

(* Fission and scatter packetization. *)
module Result_syntax : sig
  val ( let* ) : ('a, 'b) Result.t -> ('a -> ('c, 'b) Result.t) -> ('c, 'b) Result.t
  val ( let+ ) : ('a, 'b) Result.t -> ('a -> 'c) -> ('c, 'b) Result.t
end

val result_list_map : 'a list -> f:('a -> ('b, 'c) Result.t) -> ('b list, 'c) Result.t
val result_list_mapi : 'a list -> f:(int -> 'a -> ('b, 'c) Result.t) -> ('b list, 'c) Result.t
val refuse : ?check:string -> string -> ('a, refusal) Result.t

type affine_subst = { terms : (int * Indexing.symbol) list; offset : int }

val subst_axis_index :
  sym:Indexing.symbol -> by:affine_subst -> Indexing.axis_index -> Indexing.axis_index

val map_scalar :
  fidx:(Indexing.axis_index -> Indexing.axis_index) -> Low_level.scalar_t -> Low_level.scalar_t

val range_guard : iprec:Ops.prec -> Indexing.axis_index -> int -> Low_level.scalar_t

val new_tile :
  role:Tn.minted_role ->
  site:Tn.provenance ->
  Tn.delayed_prec ->
  label:string ->
  owner:Tn.t ->
  int array ->
  Tn.t
