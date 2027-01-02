open Autotune_types

module Model_untimed : sig
  val model_selection_of :
    admit:(Sketch_families.sketch_params -> bool) ->
    target:model_target ->
    static_indices:Ir.Indexing.static_symbol list ->
    placement_surface:(unit -> placement_surface) ->
    selection_input:
      (decisions:(Ir.Tnode.t * Ir.Tnode.Search_request.t) list -> Ir.Low_level.optimized) ->
    Autotune_seeded.model_selection option
  (** Shared by [Make.model_default] and [Make.model_pick]. The placement search runs here, and the
      returned transform selects a schedule on the lowering supplied by the caller. [admit] narrows
      the sketch leaves that compete, of the routine and of its segments. *)

  val model_explain_of :
    coalesced:bool ->
    target:model_target ->
    static_indices:Ir.Indexing.static_symbol list ->
    selection_input:(unit -> Ir.Low_level.optimized) ->
    explanation
  (** Describe the routine and segment candidates without choosing or compiling a schedule. *)
end
[@@alert untimed_limits "Untimed readings must not guide a timed search"]
