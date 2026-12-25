val share_cap : cap:int -> (string * 'a list) list -> 'a list * (string * int) list
(** gh-ocannl-685: spend a cap round-robin across named categories instead of as a prefix over their
    concatenation, returning the survivors (in the original category order, so an under-cap input
    comes back unchanged) and the per-category drop counts. One proposal per category per round, a
    category that runs out stops taking turns: every non-empty category is represented before any
    gets a second, and unused share spills to the others without imposing a ranking. Used for
    {!menu}'s per-unit action cap, whose list is a category-ordered concatenation and NOT ranked --
    a plain prefix there starved every category after the first outright. Exposed for tests. *)

val menu :
  ?admits:(Ir.Schedule_cache.saved_optop -> bool) ->
  is_cpu:bool ->
  is_gpu:bool ->
  limits:Ir.Backend_intf.hardware_limits ->
  registry:Ir.Schedule_cache.registry ->
  Ir.Low_level.optimized ->
  Ir.Schedule_cache.saved_optop list
(** The beam-round action menu over one unit's transformed code — [registry] must resolve its loop
    binders, including symbols minted by the schedule applied so far (the search harness builds it
    with {!Ir.Schedule_cache.to_saved} over that schedule): dividing serial [Split]s, [Swap]s of
    perfect serial pairs, [Unroll]s, [Retype]-[Vectorized] on innermost loops, and [Tensorize] role
    permutations, each proposal vetted by {!Ir.Schedule.op_legality} (proven-illegal ones are pruned
    before they cost a candidate compile; [Op_unknown] proceeds to compile-and-time). The loop
    enumeration descends into accumulation-minted [Local_scope] bodies and treats binder-sharing
    mint copies as one decision (gh-ocannl-666). It descends virtualization's inlined computations
    too, but a loop reached through one draws the [Retype]-[Vectorized] proposal ALONE
    ([Ir.Low_level.scope_mint], gh-ocannl-687): that is the one category with a renderer built for
    the shape (an inlined reduction's [Set_local] accumulation is what
    [C_syntax.try_vectorize_reduce] recognizes, and the enclosing loop -- whose body holds a
    [Local_scope] -- cannot be explicitly vectorized at all), while [Split]s, [Swap]s and [Unroll]s
    there are up to eight descriptors per loop that nothing proposed before gh-666 and that displace
    proposals for the main nest.

    The per-unit action cap is shared across the categories by {!share_cap} rather than spent in
    category order (gh-ocannl-685). [admits] filters proposals BEFORE that cap, so the budget is
    shared over moves the caller can use rather than over moves it is about to discard -- the beam
    passes its GPU dispatchability rule here, since an incumbent binding no hardware dimension can
    only be expanded through a move that binds one. It may record its refusals. Exposed for tests.
*)
