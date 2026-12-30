(** Replay of stored computations at a read site. *)

open Base
open Ll_ir
open Ll_routine

type replay_facts = {
  replay_reads : Set.M(Tnode).t;
      (** Every tensor node one replay may load, [self] excluded — all operands, not the cost
          collector's wider arm ({!Ll_tracing.resolve_charge} of {!Ll_tracing.read_charge_of_proc}
          answers a cost question). *)
  replay_merge_reads : bool;
      (** The replay reads a merge buffer (the inliner's own taint predicate, or a merge read in
          [self]'s setters). *)
  replay_free_symbols : Set.M(Indexing.Symbol).t;
      (** Index symbols no loop of the replayed code binds: static (launch) indices of the routine
          that stored the computation. *)
}

val replay_facts : ?placements:Tnode.Placements.open_ -> self:Tnode.t -> t -> replay_facts
(** gh-ocannl-777: what one replay of a stored computation of [self] reads, for
    [Context.observability]. Only the statements the inliner's instantiation keeps are visited —
    loops (a dead one replays nothing), [self]'s own setters, scope-local assignments — so the
    sibling setters a shared-loop body carries cannot contribute a read or a symbol. With placement
    information, a scope cleanup retracts contributes its buffer target and original indices. *)

module For_low_level : sig
  type instantiation = { body : t; counter : Tnode.t option; active : Set.M(Int).t }

  val instantiate_computations :
    fresh_symbol:(unit -> Indexing.symbol) ->
    placements:Tnode.Placements.open_ ->
    call_range:(Indexing.symbol -> (int * int) option) ->
    coverage_exempt:bool ->
    id:scope_id ->
    Tnode.t ->
    (Indexing.Index_vec.t option * t) list ->
    Indexing.static_symbol list ->
    Indexing.Index_vec.t ->
    (instantiation, Tnode.instantiation_rejection) Result.t

  val pin_lane_extract_counter : Tnode.t option -> Tnode.Placements.open_ -> Tnode.Placements.open_

  val inline_computation :
    fresh_symbol:(unit -> Indexing.symbol) ->
    ?on_inherited_unservable:(Tnode.instantiation_rejection -> unit) ->
    call_range:(Indexing.symbol -> (int * int) option) ->
    id:scope_id ->
    inherited_merge_tainted:Tnode.t Hash_set.t ->
    inherited_tns:Tnode.t Hash_set.t ->
    written_here:bool ->
    optimize_ctx ->
    Tnode.t ->
    Indexing.static_symbol list ->
    Indexing.Index_vec.t ->
    (t * Set.M(Int).t) option * optimize_ctx

  val observable_replay_reads_local :
    ?static_indices:Indexing.static_symbol list ->
    ?decide_where:(loops:(Indexing.symbol * (int * int)) list -> scalar_arg -> bool option) ->
    Tnode.Placements.open_ ->
    (Indexing.Index_vec.t option * t) list Map.M(Tnode).t ->
    Tnode.t ->
    (Indexing.Index_vec.t option * t) list ->
    bool

  val materialize_observable_readers :
    stores:(Tnode.t -> bool) ->
    static_indices:Indexing.static_symbol list ->
    optimize_ctx ->
    traced_store ->
    Tnode.t list * optimize_ctx

  val proc_contains_set_from_vec : Tnode.t -> t -> bool
  val virtualized_gather_table_rejection : Tnode.t -> decided_by:string -> string
end
