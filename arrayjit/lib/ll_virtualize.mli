(** Virtualization, footprint-scoped materialization and cleanup. *)

open Base
open Ll_ir
open Ll_routine

val footprint_namespace : string
(** gh-ocannl-616: the namespace of the scratch nodes footprint-scoped materialization mints — how a
    test tells them from the program's own nodes in an [optimized] record's traced store. *)

val validate_virtualization_decision_coverage :
  ?retractable_observable_scopes:Set.M(Scope_id).t -> Tnode.Placements.open_ -> t -> unit
(** The gh-ocannl-805 seam assertion run after virtualization and before cleanup: without mutating
    placements, verifies that every tensor-buffer read ([Get] / [Get_dynamic]) in a statement
    cleanup will keep — including reads inside a kept inlined [Local_scope] body — names a node with
    a placement decision, and raises [Invalid_argument] naming any undecided nodes. Mirrors
    cleanup's keep/drop decision: reads in a virtual candidate's [Set] / [Set_from_vec] setter are
    excluded (cleanup drops the whole setter without visiting its right-hand side), an [If] guard's
    condition is inspected only when some statement in its body will survive (cleanup elides an
    empty guard before visiting its condition), and bodies of scopes cleanup will retract (including
    those in [retractable_observable_scopes]) are skipped. [Get_merge_buffer] reads the transient
    merge buffer rather than the node's context buffer and carries no placement obligation.
    [Scan_loop] (carried inits and body), [Set_local], [Set_dynamic] (dynamic index and value), and
    [Tile_mma] ([fallback]) are always checked. Exposed so hand-built-IR tests can inject the
    otherwise-unreachable negative control directly at this boundary. *)

module For_low_level : sig
  val statement_writers : Set.M(Tnode).t -> t -> Set.M(Tnode).t

  val virtual_llc :
    ?fresh_symbol:(unit -> Indexing.symbol) ->
    ?fresh_scope:(Tnode.t -> scope_id) ->
    ?only_store:Tnode.t ->
    live_local:(Tnode.t -> [ `Covered | `Uncovered | `Unread ]) ->
    optimize_ctx ->
    traced_store ->
    Ll_tracing.For_low_level.capture_candidate list Map.M(Indexing.Symbol).t ->
    Indexing.static_symbol list ->
    footprint_scoped:(Tnode.t, Tnode.provenance option) Hashtbl.t ->
    footprint_retracted:Tnode.t Hash_set.t ->
    t ->
    t * Tnode.t Hash_set.t * Set.M(Scope_id).t * traced_store * optimize_ctx

  val input_scope_ids : t -> Set.M(Scope_id).t
  val is_standalone_observed_zero : Tnode.Placements.open_ -> traced_array -> bool

  val cleanup_virtual_llc :
    ?retractable_observable_scopes:Set.M(Scope_id).t ->
    traced_store:traced_store ->
    Tnode.Placements.open_ ->
    input_scopes:Set.M(Scope_id).t ->
    static_indices:Indexing.static_symbol list ->
    t ->
    t * Tnode.Placements.open_
end
