(** Routine analysis and traced store reconciliation. *)

open Base
open Ll_ir
open Ll_routine
open Ll_tracing.For_low_level
open Ll_placement.For_low_level

val operand_read_precisions : _ optimized_over -> Ops.prec list
(** Storage and rounded read precisions that a contraction in a segment of this lowering can use. *)

module For_low_level : sig
  type recompute_pricer_fn =
    static_indices:Indexing.static_symbol list ->
    (Tnode.t -> (Tnode.Placements.open_ * (Indexing.Index_vec.t option * t) list, string) Result.t) ->
    Tnode.t ->
    int option

  type analysis_facts = {
    an_llc : t;
    an_static_indices : Indexing.static_symbol list;
    an_traced_store : traced_store;
    an_reverse_node_map : capture_candidate list Map.M(Indexing.Symbol).t;
    an_merge_node : Tnode.t option;
    an_reads_covered :
      (Tnode.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]) Utils.Lazy.t;
    an_visit_counts : (optimize_ctx -> Tnode.t -> int option) Utils.Lazy.t;
    an_affine_replay_cap : (cap:int -> Tnode.t -> bool) Utils.Lazy.t;
    an_footprint : (Tnode.t -> footprint_eligibility) Utils.Lazy.t;
    an_live_reads : (Tnode.t -> bool) Utils.Lazy.t;
    an_live_coverage :
      (Tnode.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]) Utils.Lazy.t;
  }

  type price_memo = {
    mutable pm_entries : (string * int option) list;
    mutable pm_pricer : recompute_pricer_fn option;
  }

  type analysis = { an_facts : analysis_facts; an_price_memo : price_memo }

  val refuse_uncovered_local_reads :
    Tnode.Placements.open_ -> static_indices:Indexing.static_symbol list -> t -> unit

  val reconcile_traced_store :
    Tnode.Placements.open_ ->
    traced_store ->
    spliced_reads:Tnode.t Hash_set.t ->
    static_indices:Indexing.static_symbol list ->
    merge_node:Tnode.t option ->
    t ->
    bool * Set.M(Tnode).t * traced_store

  val hosted_constant_inits_to_link_time :
    Tnode.Placements.open_ -> traced_store -> t -> t * traced_store

  val analyze_proc : Indexing.static_symbol list -> t -> analysis
end
