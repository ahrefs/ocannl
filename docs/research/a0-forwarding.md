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
