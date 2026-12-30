(** Capture checks and lexical dependencies of stored computations. *)

open Base
open Ll_ir
open Ll_routine

module For_low_level : sig
  type capture_hit =
    | Capture_reads_merge of Tnode.t
    | Capture_reads_local of Tnode.t
    | Capture_read_uninlinable of Tnode.t * Tnode.rejection
    | Capture_cyclic_replay of Tnode.t * string
    | Capture_mid_write_read of Tnode.t * string

  val cross_routine_merge_splice_rejection : Tnode.t -> string
  val inherited_local_read_rejection : Tnode.t -> string

  val missing_computation_rejection :
    Tnode.Placements.open_ -> written_here:bool -> Tnode.t -> string

  val inherited_uninlinable_rejection : Tnode.t -> code:Tnode.rejection -> string
  val declared_uninlinable_rejection : Tnode.t -> code:Tnode.instantiation_rejection -> string

  val virtual_unstorable_rejection :
    Tnode.t -> decided_by:Tnode.provenance -> code:Tnode.capture_rejection -> string

  val cyclic_virtual_replay_rejection : Tnode.t -> placement:string -> string
  val shared_loop_mid_write_rejection : Tnode.t -> placement:string -> string
  val keeps_observable_scope : Tnode.Placements.open_ -> Tnode.t -> bool
  val scope_retracts_to_buffer : Tnode.Placements.open_ -> Tnode.t -> bool

  val scope_id_retracts_to_buffer :
    ?retractable_observable_scopes:Set.M(Scope_id).t -> Tnode.Placements.open_ -> scope_id -> bool

  val scalar_sibling_scope_binders :
    ?scope_retracts:(Tnode.t -> bool) ->
    ?init:Set.M(Scope_id).t ->
    decided:(scalar_arg -> bool option) ->
    prec:Ops.prec ->
    scalar_t ->
    Set.M(Scope_id).t

  val computation_free_locals_and_reads :
    ?scope_retracts:(Tnode.t -> bool) ->
    ?decide_where:(loops:(Indexing.symbol * (int * int)) list -> scalar_arg -> bool option) ->
    ?init_bound:Set.M(Scope_id).t ->
    ?init_loops:(Indexing.symbol * (int * int)) list ->
    self:Tnode.t ->
    t ->
    Set.M(Scope_id).t
    * (Tnode.t
      * Indexing.Index_vec.t option
      * (Indexing.symbol * (int * int)) list
      * Set.M(Scope_id).t)
      list

  val computation_free_locals :
    ?scope_retracts:(Tnode.t -> bool) ->
    ?decide_where:(loops:(Indexing.symbol * (int * int)) list -> scalar_arg -> bool option) ->
    ?init_loops:(Indexing.symbol * (int * int)) list ->
    self:Tnode.t ->
    t ->
    Set.M(Scope_id).t

  val check_and_store_virtual :
    optimize_ctx ->
    capture_hit:capture_hit option ->
    guarded:bool ->
    in_scan:bool ->
    enclosing:(Indexing.symbol * (int * int)) list ->
    enclosing_locals:Set.M(Scope_id).t ->
    Tnode.t ->
    Indexing.static_symbol list ->
    t ->
    optimize_ctx
end
