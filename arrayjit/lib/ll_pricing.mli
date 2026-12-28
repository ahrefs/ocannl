(** Post-virtualization passes and flip candidate pricing. *)

open Base
open Ll_ir
open Ll_routine
open Ll_analysis.For_low_level

val recompute_pricer :
  (static_indices:Indexing.static_symbol list ->
  (Tnode.t -> (Tnode.Placements.open_ * (Indexing.Index_vec.t option * t) list, string) Result.t) ->
  Tnode.t ->
  int option)
  ref
(** gh-ocannl-637, gh-ocannl-1011: the seam through which the cost model prices
    {!Ll_routine.flip_candidate}s' alternatives — given the routine's static indices and, per node,
    the WORLD a read of it is instantiated in (placements and the node's computations), the exact op
    count of ONE read of a candidate ([None] when the model's count is only a bound, or the inliner
    cannot serve the read). [specialize_proc] supplies the world: a node's stored computations under
    the placements as the routine's walk left them (before cleanup commits its own reading), or, for
    a node a heuristic cap materialized before the walk, the computations the walk itself stores
    when it is not materialized — the walk re-run over the node's raw setter statements, with the
    node's own decision withdrawn — with the placements that re-run returned. Every reading prices
    that one instantiation, replayed by the inliner at a synthetic read
    ({!instantiate_at_synthetic_read}), so the guards it emits, its binding choices and the
    pipeline's rewrites are in the priced code. Exact for the most general in-bounds reader; what a
    particular reader folds away (a constant substituted for an index, a sub-image collapsing a
    loop) or shares (sibling readers whose instantiations [hoist_cross_statement_cse] merges) only
    lowers what executes, so the product with the per-cell read multiplicity is a bound in the same
    sense the traced proxy's is. [Cost_model] registers it at module initialization; the default
    prices nothing, so every candidate carries the traced proxy. A pricer must be pure and consume
    only the candidate node's world. [specialize_proc] resolves and validates each node's private
    world once per compile, also deciding [fa_refused]. Its scalar price is memoized across
    specializations sharing an [analysis], keyed by the resolved computations, effective placements
    and node facts, and current static domains. Replacing the registered function invalidates its
    prices. The memo retains no worlds. *)

val post_virtualization_pipeline :
  ?retractable_observable_scopes:Set.M(Scope_id).t ->
  Tnode.Placements.open_ ->
  traced_store ->
  input_scopes:Set.M(Scope_id).t ->
  static_indices:Indexing.static_symbol list ->
  t ->
  t * traced_store * Tnode.Placements.open_
(** gh-ocannl-1011: the passes virtualized code receives in [specialize_proc], in order —
    [cleanup_virtual_llc] (placement commitments; a scope over a node committed non-virtual after
    the scope was minted, or listed in [retractable_observable_scopes] for a post-final-write
    observable reader, retracts to a read), {!Ll_simplify.simplify_llc} under the static indices'
    interval environment, the hosted-constant link-time conversion (returning the updated
    {!Ll_routine.type-traced_store}), {!Ll_one_hot.rewrite_one_hot_reductions},
    {!Ll_narrow.sink_narrow_reduction_loops}, {!Ll_cse.eliminate_common_subexpressions} and
    {!Ll_cse.hoist_cross_statement_cse}. One function, so the routine and the flip-candidate
    pricer's synthetic instantiation cannot receive different pipelines. Returns the placements with
    cleanup's own added. *)

val instantiate_at_synthetic_read :
  placements:Tnode.Placements.open_ ->
  static_indices:Indexing.static_symbol list ->
  Tnode.t ->
  (Indexing.Index_vec.t option * t) list ->
  (t, string) Result.t
(** gh-ocannl-1011: the code ONE read of the node executes — the given computations (a stored
    template list, newest first) instantiated by [inline_computation]'s own core at a synthetic read
    site, wrapped as the scope a reader's statement carries ([Set_local] of it), and put through
    {!post_virtualization_pipeline}, all on the [placements] revised to make the node virtual. The
    read site is the most general in-bounds reader: a fresh symbol per axis, ranging over the axis,
    except where every value-carrying computation writes the same position free of non-static
    symbols (a fixed slice, a static index — the only position such a component can serve).
    Side-effect free: nothing is committed, and the symbols and scope ids it mints are negative,
    never from the counters generated code is numbered by. [Error] carries the inliner's rejection
    code (or the pipeline's message) where the read cannot be served. *)

module For_low_level : sig
  val compute_flip_candidates :
    read_multiplicity:(Tnode.t -> int option) Utils.Lazy.t ->
    input_ctx:optimize_ctx ->
    an_facts:analysis_facts ->
    price_memo:price_memo ->
    traced_store:traced_store ->
    walked_placements:Tnode.Placements.open_ ->
    footprint_scoped:(Tnode.t, Tnode.provenance option) Hashtbl.t ->
    footprint_retracted:Tnode.t Hash_set.t ->
    live_local:(Tnode.t -> [ `Covered | `Uncovered | `Unread ]) ->
    program_position:(Tnode.t, int) Hashtbl.t Utils.Lazy.t ->
    flip_candidate list
end
