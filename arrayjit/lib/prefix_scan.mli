(** The prefix-scan rewrite (gh-ocannl-1758): a member of the algebraic-rewrite tier over lowered
    code ({!Rewrites}), gated by the config key [prefix_scan] (default off, on in the [approximate]
    profile, pinned off in [reproducible]).

    A cumulative sum written as the triangular-selector contraction -- a lower-triangular 0/1 mask
    times the input, [a +* "i; i o => o" tri] (tensor puzzle 7) -- lowers to an O(n^2) reduction
    nest [y[.., o] += v(.., i) * tri[i, o]]. This pass replaces such a nest with one
    {!Ir.Low_level.t.Scan_loop} per row over [o], carrying the running reduction, O(n):

    - inclusive ([r <= q]): [s' = s ⊕ v[r := q]; y[.., q] = y[.., q] ⊕ s'];
    - exclusive ([r < q]): [y[.., q] = y[.., q] ⊕ s; s' = s ⊕ v[r := q]], the step at the scan's
      last position folding the neutral element instead behind an index guard: no output reads that
      state, and the composed form never read that payload (a [where]-selected one may be out of
      range there);

    [Forward] for a prefix ([r <= q], [r < q]), [Backward] for a suffix ([r >= q], [r > q]), where
    [r] is the nest's one reduced loop and [q] an output loop over the same range. Writing [y ⊕ s]
    keeps what the target held: the zero (or [-inf]) fill of a forward, the earlier contributions of
    a gradient. The cumsum's backward [a.grad[i] += g[o] * tri[i, o]] is the same shape with the
    roles exchanged -- a suffix -- so it becomes a [Backward] scan with no gradient written by hand.

    {b Recognition}, on one perfect serial nest [y[..] := y[..] ⊕ rhs] (either operand order), [⊕]
    one of [Add], [Max], [Min], with [rhs] not reading [y] and [y] a float (an integer target
    declines: the state would round its sums):
    - exactly one reduced loop [r], and an output iterator [q] of [y] whose loop has [r]'s range;
      every other loop indexes [y] (a row, wrapped around the scan);
    - [rhs] splits into a payload [v] and an index-only mask [M(r, q)]: for [Add], a product whose
      index-only factors multiply to an exact 0/1 mask, or [where M v 0] (or its complement
      [where M 0 v]); for [Max] / [Min], [where M v (∓inf)] (or the complement), or the tropical
      [v + L] with [L] in [{0, ∓inf}]. What the mask rejects is exactly the neutral element of [⊕]
      (a rejected arm read through stored definitions is held to the masks' exactness standard); a
      max over a multiplicative 0/1 mask is declined (its zeros are not neutral);
    - the mask is proven a triangle by evaluating it symbolically, following the definitions of the
      nodes it reads (range grids, broadcasts, comparisons, [not], [where]) back to [Embed_index]: a
      node followed has exactly one writer, an elementwise nest covering it whole ahead of the read,
      unpadded; the mask must be a function of [r - q] alone matching one of the four triangles over
      the whole range of [r - q]. Every intermediate integer must be exactly representable in every
      precision the mask was computed or stored at (an f16 range of more than 2048 cells declines);
    - a node the routine never writes is followed only when it is a host constant
      ({!Tnode.known_host_constant}, unpadded, with {!Host_inits} data, such as an [ndarray] literal
      or a default [Operation.init] tensor): its cells over the whole [(r, q)] square -- O(extent^2)
      once, past [2^24] cells declined -- must be a function of [r - q] alone, bit for bit, held to
      the same exactness standard, the data's and the node's precisions included.
      [Operation.init ~mutable_:true] permits writes after compilation, so its registered data
      cannot prove the values an executing routine reads;
    - [v] does not depend on [q] and does not read [y]. When [rhs] is a single read of a node at
      [y]'s precision, that node's elementwise definition stands in for it (the masked operand of a
      max is stored before it is reduced), provided nothing the definition reads is written between
      it and the reduction; affine subscripts in the read and definition body are substituted via
      {!Indexing.subst_affine} (gh-ocannl-2959). For a target narrower than its state (f16, bf16,
      fp8) the scan keeps the rounding that definition's store performed (gh-ocannl-2730,
      gh-ocannl-2809, gh-ocannl-2810): a payload exact at [y]'s precision stays as it is; a read
      (including a virtual or undecided source, which the optimizer inlines as a [Read_local_scope])
      or f32-exact literal widening into f32 is read rounded to [y]'s precision
      ({!Low_level.Round_read}); an already-rounded {!Low_level.Round_read} at [y]'s precision over
      such a read stays as it is (gh-ocannl-2811); and for f16/bf16 targets an intact computed
      payload whose read leaves all widen into f32 is emitted inside a minted virtual
      {!Low_level.Read_local_scope} at [y]'s precision wrapped in {!Low_level.Round_read} so
      native-narrow backends compute at [y]'s precision and wide-compute cc rounds once at the store
      boundary. f64 sources, fp8 computed payloads, [Constant_bits], wide integer leaves, mismatched
      rounding targets, and reassociated multi-factor products decline.

    Everything else -- a band, a shifted or anti-diagonal triangle, a mask varying with a row, two
    reduced loops, ranges that differ, a guard or clamp, a mask in mutable host data or computed by
    an earlier routine -- is left alone. The mask's definitions are not removed: they stay as their
    nodes' definitions, and the optimizer drops them when nothing else reads them. Unfolded stored
    operand definitions (and bypassed gradient-gate intermediates) that are unobserved (neither
    {!Tnode.known_non_virtual} nor {!Tnode.is_observable}) and have no remaining live reader in a
    routine without opaque statements are dropped by the pass before {!Low_level.optimize} counts
    visits (gh-ocannl-2959).

    {b Numerics.} The carried state is at the target's precision widened to f32 (f64 stays f64). A
    forward cumsum adds in the composed form's order, so it agrees bitwise on finite inputs; cummax
    and cummin agree exactly. A suffix scan regroups the sum (the composed form adds ascending from
    [q], the scan descending from the end). The composed product form also multiplies the rejected
    payloads by 0, so an infinite payload outside the triangle makes it NaN where the scan -- the
    cumulative sum the selector encodes -- stays finite. Hence an [approximate]-tier gate.

    {b The extremum's gradient gate} (gh-ocannl-1858). The cummax backward is not this shape: its
    operand depends on the output position through [einmax1]'s product-space gate. Its raw lowering
    is [P[i, o] = where(M(i, o), v[i], -inf)], [Y] the forward above over [P] (its fill the neutral
    element), [C[o, i] = (Y[o] = P[i, o])], [A[i, o] = 0 + where(C[o, i], g[o], 0)], and
    [T[i] += where(M'(i, o), A[i, o], 0)] reducing over [o]: O(n^2). The composed tie rule is
    {e duplication}: [T[i] += sum of g[o] over the outputs [o] selecting [i] with Y[o] == v[i]], so
    every position attaining an output's extremum takes that output's whole upstream gradient. [Y]
    reduces over nested selections, so it is monotone along the forward's direction, and with [o*]
    the first output selecting [i], [Y[o] == v[i]] iff [v[i] == Y[o*]] and [Y[o] == Y[o*]]: the
    gradient [i] takes is the sum of [g] over the run of outputs equal to [Y[o*]], gated by
    [v[i] == Y[o*]]. That is one scan per row in the reverse direction, carrying the run's sum and
    the previous extremum, restarting the sum where the extremum changes; a strict selection reads
    the state before the step, the scan's first position (which selects nothing) behind an index
    guard. Max and Min, all four triangles. Recognized at [T]'s nest, by node identity and an index
    substitution: [A] a zero fill and exactly one accumulation covering it, [C] a single-writer
    equality of [Y] and the same [P] the forward reduces, read at the cells the substitution maps,
    [M'] the forward's relation read from the other side, the forward's rows mapped to indices free
    of both triangular coordinates (so the scan stays in one row), [A] at [T]'s precision and [C],
    [P] and [Y] at it too (the equality computes at its node's precision, the scan's at [T]'s), the
    payload either a plain read of a node stored at [P]'s precision, a {!Low_level.Round_read} at
    [P]'s precision over an f32-widening read, or an f16/bf16 computed payload wrapped in its narrow
    scope (gh-ocannl-2810), and the gradient a plain read at [A]'s precision (the composed form
    compares and sums their stored, rounded values; a backend may compute an expression wider),
    nothing writing what the scan reads between its readers and [T]. [T]'s nest is replaced, and
    now-dead, unobserved [A], [C] and [P] definitions are dropped when the routine holds no opaque
    statements; observed or otherwise-read definitions stay in place, and unread masks go with the
    optimizer. The tropical [@^+] backward gates differently -- with no [where] filter, an output
    whose extremum is [-inf] gates its rejected positions too -- and the [nonoverlapping] gate is
    another shape: both stay composed.

    The gate's comparisons are the composed form's own, at its precisions; its sum is regrouped
    (from a run's end, as the suffix scan's), so it agrees bitwise on exact data and within rounding
    otherwise. The monotonicity it rests on is that of a NaN-ignoring max ([fmax]); inputs with a
    NaN are outside the agreement claim, as the tier's other licences are. *)

val retained : unit -> int
(** What the module's tables hold now, memo buckets and markers alike: a diagnostic. Their entries
    go with their nodes (gh-ocannl-1859). *)

val enabled : unit -> bool
(** Whether the rewrite applies: the programmatic override if one is set, else the config key
    [prefix_scan]. *)

val set_enabled : bool option -> unit
(** Programmatic override of the config key, for experiments and tests; [None] restores the key.
    Takes effect at the next lowering. *)

val state_owner : Tnode.t -> int option
(** The uid of the target node a carried state accumulates into, when the node is a state this
    module minted. *)

val reset : unit -> unit
(** Drops the memoized state nodes (the tier's session-reset hook; also run ahead of an
    accessibility snapshot). Sibling lowerings of one program mint the same nodes, keyed by the
    matched site -- the target, the match's ordinal among the scans into it, the precision -- which
    keeps them on one analysis-cache key. *)

val rewrite : Low_level.t -> Low_level.t
(** The pass over raw lowered code (no gate: the tier consults {!enabled}). Every eligible nest is
    rewritten in place; a routine without one is returned as is. Idempotent: a scan is not a nest.
*)
