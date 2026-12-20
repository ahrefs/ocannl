# Which row bounds can travel through an intermediate?

[Issue #2982](https://github.com/ahrefs/ocannl/issues/2982) separates a
rank consequence from a comparison of axes. Write `c ≼ e` when the result
word `c` accepts the operand `e`. The result ignores its marker. The
operand inserts broadcast tops at its marker to match the result rank.
A top accepts any axis. Every other operand axis demands an equal atom,
which can include the basis and an exact singleton.

Take `c = [2,9]`, `e = [2]◇` and `w = ◇[2]`. The edge `c ≼ e`
checks the first axis. The edge `e ≼ w` compares the two singletons.
Forwarding directly to `c ≼ w` would check the last axis and reject
the store. The rank consequence `rank w ≤ rank c` still follows.

The following are checked in
[Shape.Forwarding](../../lean/shape/Shape/Forwarding.lean).
Build with `cd lean/shape && lake build Shape.Forwarding`.

## A sharp criterion for adding the direct comparison

Fix ground rows `e` and `w`. For every result that accepts `e` to accept
`w`, it is necessary and sufficient that

1. `rank w ≤ rank e`, and
2. the word obtained by inserting `rank e` tops at the marker of `e`
   accepts `w` (`sound_iff`).

If `e ≼ w` is known, the equivalent test is especially simple.
Count inward from each end of `w`. Every explicit axis past the length
of the corresponding flank of `e` must be top (`crossing_iff`).
For example, changing `w` in the example to `◇[⊤]` licenses forwarding.
The probe works because its gap exposes every crossing simultaneously.
A shorter gap could accidentally align a crossing with another copy of
the same atom. The criterion is uniform over incoming words. Extra
information about a particular word may justify a more local shortcut.

## What reciprocal edges imply

Two opposite comparisons hold exactly when the flat words agree
(`mutual_iff`). Thus even adding `w ≼ e` to the failing example does
not license aliasing. Moving the marker across a block preserves the
set of incoming comparisons exactly when the entire block is top
(`shift_iff`). This is about ground comparison contexts. A context
that explicitly asks for marked identity can still tell the difference.
A symbolic solver would need evidence valid in every remaining
valuation before using the shortcut.

## Elimination with shared witnesses

Let a fresh hidden middle `e` have a nonempty family of incoming
ground words and any finite family of outgoing ground marked rows.
These comparisons must be its only uses. At a chosen split `(k, m)`,
compute the summary `(P, S)` from [Caps](../../lean/shape/Shape/Caps.lean)
by joining from both ends. The first `k` entries of `P` followed by
the first `m` entries of `S` in reverse are the most informative
possible flat middle. Any other admissible middle at that split
only weakens axes to top. This candidate accepts every outgoing edge
that any other such middle can accept (`fixed_split`).

Consequently one can eliminate the middle exactly by enumerating
`k + m` up to the shortest input rank and testing all outgoing rows
against **the same** candidate (`project`). For a single input this
deletes the contiguous gap between a prefix and a suffix. There is no
assumption about a preferred closing policy. Binding the middle visibly,
or adding other uses, changes the projection problem.

The rank search cannot be bounded from the outgoing rank alone.
For distinct exact atoms `a,b`, take input `bⁿ a b` and the single
outgoing row `◇a`. The sole possible split is `(n+1, 0)` (`forced_rank`).
Every nonempty suffix ends in `b`, and the prefix ending in `a` is
unique. The smallest instance with `n=0` gives the essential shape of
#2982. The property for all `n` precludes truncating the search
at the rank of the outgoing operand.
