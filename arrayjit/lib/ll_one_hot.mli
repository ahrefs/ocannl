open Ll_ir

val rewrite_one_hot_reductions : ?static_indices:Indexing.static_symbol list -> t -> t
(** gh-343: rewrites the narrow one-hot embedding pattern -- an [Add] reduction over a loop variable
    [k] whose body selects an embedding-table row via [k == index_expr] (a logical one-hot) -- into
    a guarded dynamic gather ({!Ll_ir.scalar_t.Get_dynamic}) that reads the table row at
    [index_expr] directly, with an in-range guard returning 0 out of [\[0, vocab_size)] to preserve
    the one-hot semantics. The guard is constructed generically and interval analysis
    (docs/design/interval-analysis-scalar-t.md) erases the conjuncts it can prove -- from the index
    precision's machine range, loop extents seeded from [static_indices], and settled per-tensor
    bounds ({!Tnode.bounds_state}).

    gh-466: also rewrites the {e transposed} one-hot pattern -- the embedding-table gradient
    [for k in \[0, V): tn[.., k, ..] += (k == index_expr) * g] where the loop variable indexes the
    written tensor itself -- into a guarded dynamic scatter-accumulate ({!Ll_ir.t.Set_dynamic}):
    [if in_range(index_expr): tn[.., index_expr, ..] += g], dropping the O(V) per-position work
    (llm.c's deterministic encoder backward, docs/research/llmc-lessons.md B5). The enclosing
    position loops keep their original serial order and the schedule analyses never parallelize over
    a dynamically-written node, preserving determinism without atomics.

    Unmatched or unsupported reductions are left unchanged. Called internally by [optimize] between
    [simplify_llc] and [eliminate_common_subexpressions]; exposed for testing. *)
