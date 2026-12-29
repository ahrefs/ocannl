(** Loop nests from projections: what lowers one assignment's product space, below any assignments
    IR.

    A frontend that has settled {!Indexing.projections} for a statement builds its loops, its index
    substitution, and its padding, clamp and slice-view rewrites here. [Assignments.to_low_level] is
    the client. Nothing here names a type of its. *)

module Tn = Tnode

(** {1 Access indices} *)

val bound_extent :
  static_indices:Indexing.static_symbol list ->
  projections:Indexing.projections ->
  Indexing.symbol ->
  Indexing.static_symbol option
(** The runtime extent of the axis this product iterator loops over, when it is among the routine's
    bindings; an unbound extent keeps the maximum-extent loop. *)

val guard_below_extent :
  index:Indexing.symbol -> Indexing.static_symbol -> Low_level.t -> Low_level.t
(** [if index < extent] around the statement. *)

val apply_padding_offset : Tn.t -> Indexing.Index_vec.t -> Indexing.Index_vec.t
(** From semantic to buffer indices: adds the node's left padding. *)

val is_padded : Tn.t -> bool

val clamp_conds :
  ?covered_write:bool ref ->
  accum:Ops.binop ->
  sizes:int Base.Map.M(Indexing.Symbol).t ->
  Tn.t ->
  Indexing.Index_vec.t ->
  Low_level.scalar_arg list
(** The range guards an access at these semantic indices needs, for the axes that can leave the
    node's valid region and are not covered by margins holding [accum]'s neutral element. A covered
    write is unguarded and sets [covered_write]. *)

val resolve_alias :
  placements:Tn.Placements.open_ -> Tn.t -> Indexing.Index_vec.t -> Tn.t * Indexing.Index_vec.t
(** Redirects an access of a slice-alias view to its parent, at [batch_idx :: idcs]. *)

val conform_rank : Tn.t -> Indexing.Index_vec.t -> Indexing.Index_vec.t
(** Spells a scalar projection with the rank of the buffer it indexes. *)

val resolve_view :
  placements:Tn.Placements.open_ -> Tn.t -> Indexing.Index_vec.t -> Tn.t * Indexing.Index_vec.t
(** {!conform_rank} at the view, then {!resolve_alias}. *)

(** {1 Stores} *)

val set :
  placements:Tn.Placements.open_ ->
  ?clamp:Ops.binop * int Base.Map.M(Indexing.Symbol).t * Low_level.scalar_arg list ref ->
  ?margin_writes:Tn.t list ref ->
  Tn.t ->
  Indexing.Index_vec.t ->
  Low_level.scalar_t ->
  Low_level.t
(** A store through any slice view, at buffer indices. [clamp] is the accumulation, the loop widths
    and the guards collected so far, to which this access's are added; [margin_writes] collects the
    nodes whose margins a covered window write lands in. *)

val reset_padding_regions : Tn.t -> float -> Low_level.t list
(** Stores the value into the margins of a padded node, with loop symbols of its own. *)

val margin_fill : Tn.t -> Low_level.t list
(** The fill of a padded node's margins with its committed value; nothing for an unpadded node. *)

val with_margin_fills :
  padding_resets:Low_level.t list -> margin_writes:Tn.t list ref -> Low_level.t -> Low_level.t
(** An accumulation's nest between the margin fills of the nodes it writes and the restores of the
    margins its window writes landed in. *)

val default_padding_before : Tn.t -> Low_level.t -> Low_level.t
(** The statement after the node's {!margin_fill}. *)

val fill :
  placements:Tn.Placements.open_ ->
  Tn.t ->
  int array ->
  (Indexing.Index_vec.t -> Low_level.scalar_t) ->
  Low_level.t
(** Stores a value of the indices at every cell, after the node's margin fill. *)

val accumulate :
  placements:Tn.Placements.open_ ->
  accum:Ops.binop ->
  fresh_sizes:int Base.Map.M(Indexing.Symbol).t ->
  lhs_conds:Low_level.scalar_arg list ref ->
  rhs_conds:Low_level.scalar_arg list ref ->
  margin_writes:Tn.t list ref ->
  store_only:bool ->
  Tn.t ->
  Indexing.Index_vec.t ->
  current:(unit -> Low_level.scalar_t) ->
  Low_level.scalar_t ->
  Low_level.t
(** One accumulation statement: a read clamped out of range contributes the accumulation's identity,
    an out-of-range target skips the statement, and [store_only] stores the value alone. *)

(** {1 Product-space nests} *)

exception Empty_block
(** The block being lowered selects no segment that an index needs: it contributes no statement. *)

val block_subst :
  iter_sizes:int Base.Map.M(Indexing.Symbol).t ->
  all_prod_iters:Base.Set.M(Indexing.Symbol).t ->
  on_concat:[ `Reject of string | `Resolve of string * Indexing.component array ] ->
  block_iters:Indexing.symbol array ->
  rev_iters:Indexing.symbol list ->
  (Indexing.axis_index -> Indexing.axis_index) * int Base.Map.M(Indexing.Symbol).t
(** The substitution from product iterators to one block's fresh loop symbols, which raises
    {!Empty_block}, and the loop widths of those symbols. [on_concat] says whether a concatenated
    index is resolved to the active segment or refused; the string names the caller in a refusal. *)

val segment_width : Indexing.projections -> Indexing.symbol -> int option
(** The width of the component segment this symbol iterates. *)

val block_selector : arity:int -> Indexing.projections -> Indexing.symbol array option
(** The operand each segment of a single LHS concatenation selects, when there is one per operand
    and every operand agrees with its position. *)

val with_product_loops :
  static_indices:Indexing.static_symbol list ->
  projections:Indexing.projections ->
  lhs:Tn.t ->
  arity:int ->
  role:string ->
  f:
    (subst_index:(Indexing.axis_index -> Indexing.axis_index) ->
    fresh_sizes:int Base.Map.M(Indexing.Symbol).t ->
    is_allowed:(int -> bool) ->
    describe_block:(unit -> string) ->
    Low_level.t) ->
  Low_level.t
(** The product-space loop nest of one assignment into [lhs]: a loop per segment of each component,
    extent-guarded, calling [f] once per choice of segments. [is_allowed i] says whether the block
    selects operand [i] of the [arity] operands; [describe_block] names the block for a refusal,
    [role] the lowering. *)
