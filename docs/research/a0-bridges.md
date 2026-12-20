# A0 — pumping across one-way comparisons

A single long result can have a very short operand. Any cut in the
operand's broadcast gap can leave that operand intact. This observation
lets us propagate cuts down a directed tree of comparisons even when a
fixed store admits arbitrarily large differences in rank. The result is
a sufficient condition for a **bounded joint witness**. It complements
[bounded skew](a0-small-model.md).

## A chain that tests the marker

Use exact atoms a and b. The left side of ≼ is the result. On its right
the operand expands at ◇, inserting as many broadcast axes ⊤ as needed.
Flat equality ≈ forgets the position of ◇.

    Z ≼ X          X ≼ [b]◇[b]          Y ≈ ◇[a]
    [a]X ≼ Y       X[a] ≼ Y

The middle constraint puts b at both ends of X. If a differs from b, the
first comparison with Y requires [a]◇ and the second requires ◇[a].
Each comparison in isolation can succeed. Taken together they need the
same marker. The chain is satisfiable exactly when a = b.

When a = b, take X = [b]◇[⊤ … ⊤,b] with k copies of ⊤, Y = [a]◇,
and Z the expansion of X with ℓ additional copies of ⊤. The differences
|Z| − |X| = ℓ and |X| − |Y| = k + 1 can grow independently. There is
also a short witness with k = ℓ = 0.

[Shape.Bridges](../../lean/shape/Shape/Bridges.lean) proves these
claims. Under `Shape.Bridges.Control`, `separate`, `unbounded` and
`joint` treat the two-hole star obtained by omitting Z.
`chain_certificate`, `chain_unbounded` and `chain_joint` cover the
three-hole case. Both solver verdicts follow from proofs, avoiding
exhaustive runs over the cutoffs.

## The fragment

Use a positive F bounding the total number of explicit axes on each
side of every row constraint. Each term has at most one hole. We
require `SmallModel.Within`, which excludes solver bindings
(`.marked`). Scalar variables can be shared anywhere.

* Local constraints (`Own`) mention at most one distinct row variable.
  They may include rotations, shifted comparisons, and closed terms.
* Every other constraint is a comparison t ≼ u from a parent hole in t
  to a child hole in u. Every child has exactly one parent and at least
  one such comparison. Parent pointers lead to a common root.
* Multiple comparisons on the same edge must have the same signed
  difference width(t) − width(u). The distribution of those explicit
  axes across the two flanks may vary. The natural number `bias` stores
  F plus this difference, with F itself at the root.

Theorems take a certificate (`Star` or `Tree.Valid`) and a list rs
covering the row sort. For an infinite ambient sort, first restrict to
the finitely many mentioned names, e.g. via
[`Compact.restrict_iff`](../../lean/shape/Shape/Compact.lean). Certify
the restricted store and use the attached support list. The tree needs
a root, so a store with no row holes can use rank zero directly.

Let h be rs.length and a be the length of `Decision.alphabet cs`, the
deduplicated list of literal atoms including ⊤. For decidable equality
on atoms and variable names the following imply success of finite search
if and only if a model exists.

| Theorem under Shape.Bridges | Number S of candidate colors | Rank cutoff |
| --- | --- | --- |
| `solve_iff` for a star | (1 + 2a^F + 3F)^h | S + 4F everywhere |
| `Tree.solve_iff` | (2 + 2a^F + 4F)^h | S + 2F + kF at depth k |

The finite search is the general `Decision.solve` or `solveWith`.
Large negative instances can still be prohibitively expensive.

## Why the cut can travel

Reduce the model to the finite alphabet once. For each edge, the gap d
equals the parent's rank minus the child's rank plus the signed width
difference. The edge condition makes d common across parallel uses. In
the expanded child, classify candidate positions p relative to the marker
m and the end m + d of the gap.

| Position | Record | Propagate to the child as a result |
| --- | --- | --- |
| p + 2F ≤ m | left window of F atoms | p |
| m ≤ p and p + F ≤ m + d | gap | inactive subtree |
| p ≥ m + d | right window of F atoms | p − d |
| otherwise | exact distance to the next boundary | cannot repeat at distinct positions |

The root uses gap zero. Tree colors add an inactive code and F codes
for starts with room for F but fewer than 2F axes to the end. A parent
with 2F room guarantees at least F in the expanded child. Equal colors
at distinct incoming positions therefore give the full 2F room whenever
propagation continues. The star proof can reserve a larger margin at
the root and omit the extra codes.

Among S + 1 starts on a sufficiently long root, two starts i < j have
identical vectors of colors. Delete [i + F, j + F) on both sides of
each active comparison, using the incoming starts at that edge. Equal
windows let the deletion commute with all explicit flanks and with
expansion at the marker. In the gap case only d decreases. In the
other cases the shortened child serves in turn as the next result,
with its own local constraints preserved. The root strictly shortens
and all scalar assignments survive. Iterate, then use the fact that
a child can be at most F axes longer than its parent.

The proof gives no rule for a child with two parents, differing
offsets on one edge, or arbitrary cycles. In particular it does not
compose comparisons by transitivity. See the [related work](a0-related-work.md)
for the wider decision landscape.

Run `lake build Shape.Bridges` from `lean/shape`.
