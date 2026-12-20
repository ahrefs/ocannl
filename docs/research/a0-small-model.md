# A0 · Deciding satisfiability without an absolute rank limit

A single shared row hole may have arbitrarily large rank. Nevertheless,
for the source constraints below, one finite search decides whether a
solution exists. The same argument works for several holes whose rank
*differences* are bounded. It preserves every use of each hole during
shortening, including uses as an operand with a visible marker.

## Why a rank witness and a flat word are both insufficient

Let juxtaposition mean word concatenation. Start with the equation
`x[5,3] ≈ [3,5]x` from the report's RE-same-rot rule. Its ranks balance
even at zero. Its actual solutions have flat word `[3,5]ⁿ[3]` for
nonnegative n. To see this, peel off the forced `[3,5]` prefix from
any solution of length at least two. Cancellation gives the same
equation again. Only `[3]` solves the remaining cases of length zero
or one.

Now add `x ≼ [3]◇[3]`. The two explicit ends require at least two axes,
so the first possible word is `[3,5,3]`. Each of these two further uses
separately preserves **every** remaining flat word.

| Additional use | Forced marker in x |
|---|---|
| `x[5] ≼ x` | After all axes. Any trailing 3 would face 5. |
| `[5]x ≼ x` | Before all axes. Any leading 3 would face 5. |

Together the uses are unsatisfiable. There is no shared placement.
This example is a store of constraints. The pointwise addition example
in §9.1 of the [technical report](../ocannl-formal-core-technical-report.latex)
generates two inequalities, so the rotation equation itself needs a
separate justification before applying this argument to that program.

## Fragment and bound

In [Shape.SmallModel](../../lean/shape/Shape/SmallModel.lean),
`small_model_path` applies to [Binding.Store](../../lean/shape/Shape/Binding.lean)
with dimension equality and order, flat equations and directional row
comparisons. Each row term is closed or contains one hole between two
explicit flanks. Hole names, scalar variables and exact atoms can repeat
arbitrarily. A source equation ignores markers. A comparison inserts
broadcast tops at the operand's marker to match the result's rank.
Marked solver bindings are outside the fragment.

Write |t|ₑ for the number of explicit axes on both flanks of term t.
For `t ≼ u` with holes x and y respectively, the rank test gives

    rank(y) ≤ rank(x) + max(0, |t|ₑ − |u|ₑ).

Draw a directed edge from x to y with that cost. For an equation use
both orientations. A closed result can give the same edge to y from
any vertex because all ranks are nonnegative. A closed operand gives
no edge. Compose these inequalities by adding costs (`Path.sound`).
Only the rank implications compose this way. Forwarding dimension
obligations along these edges can be [unsound](https://github.com/ahrefs/ocannl/issues/2982).

Take K to bound the cost of one path for every ordered pair of holes.
For example, use the greatest shortest-path cost. A single hole always
has K = 0 by reflexivity (`one_hole`). Let h be the number of holes, F
the maximum of 1 and all explicit widths, and a the number of different
exact atoms plus one for broadcast top. Define

    W = F + K
    S = (h + 1) · a^(W·h) + h · (W − 1)
    N = K + S + W + F

**The store has a model iff it has one with every hole of rank at most N.**
The more general `small_model` accepts a proof of bounded differences
from another source. The result decides existence. It neither enumerates
all unbounded solutions nor establishes a principal substitution.

## Why cutting works

1. [Decision.reduce](../../lean/shape/Shape/Decision.lean) maps any
   unseen exact atom to top throughout a model. This preserves both
   flank lengths and leaves the input literals untouched.
2. Suppose a hole is longer than N. Then every hole is longer than
   S + W + F. At each position p from 0 to S, record in every hole
   the next W axes and the clipped distance
   `min(W, max(0, marker − p))`. Each distance strictly between 0 and W
   occurs at most once for its hole, giving at most h(W − 1) exceptional
   positions in all. Elsewhere, each distance is 0 or W. These vectors
   decrease coordinatewise as p advances. If two vectors have equally
   many W entries, they coincide. Thus there are at most h + 1 ordinary
   vectors and at most a^(W·h) axis windows for each. Among the S + 1
   positions, two ordinary positions i < j have identical records.
3. Delete the interval [i,j) in every hole. Equality of the recorded
   distances implies that each marker lies at or before i, or at or
   beyond j + W. Thus the whole interval and both windows lie on one
   side of that marker. The deletion shortens that flank only.
4. Why do corresponding positions still match in two different terms?
   In the flat result or expanded operand the hole's cut is offset by
   the explicit prefix, plus any inserted gap before the cut. This
   offset is between zero and W. Indeed, for two open terms the
   operand's prefix plus gap equals the result's explicit width plus
   the rank difference minus the operand's suffix length. Identical
   windows let the cut slide right by any distance up to W within
   the hole. Consequently every expanded word can be read as losing
   the **same absolute interval** [i+W,j+W). Open ranks shrink equally,
   so the expansion gap between two open terms stays fixed.
5. A closed operand against an open result loses only inserted tops
   in that absolute interval. The F-axis margin protects its suffix.
   A closed result cannot cover a hole this long. Wholly closed checks
   and scalar assignments are unchanged. The resulting shorter model
   still has the same rank differences (`pump`). Iteration ends since
   the maximum rank strictly decreases.

## Executable checks

From the repository root run

```sh
(cd lean/shape && lake build Shape.SmallModel)
python3 -B docs/research/a0_small_model.py
```

[The Python check](a0_small_model.py) computes the path costs and feeds
the derived bound into [the bounded reference](a0_bounded.py). For the
rotation example F = 2, K = 0, a = 3, h = 1. The bound is 23, so the
joint negative control examines 300 rank and marker choices. The Lean
theorem supplies the cutoff. These runs independently exercise the
Python implementation. They do not verify its translation to Lean.

The path test is sufficient. For `[3]x ≼ y` alone there is no path from
y to x. The script returns `None` for the missing certificate even though
both holes can be empty. The theorem also gives no bound on the compiler's
sequence of rewrites. Enumeration can be very expensive even within the
certified fragment.

## Independent ellipses can share dimensions

Suppose two layer uses constrain different ellipses, with no bound on
the difference of their ranks. A shared dimension name can still couple
the answers. In `x[d] ≈ x[a]` and `y[d] ≈ y[b]`, each equation alone
admits every row rank. The joint store has a solution exactly when
a = b.

[Shape.Components](../../lean/shape/Shape/Components.lean) derives a
cutoff for this situation. Partition the row holes into groups. Whenever
two holes occur together in one constraint they must belong to the
same group. Require paths of cost at most K between each ordered pair
**within** a group. The Python check uses the strongly connected
components of the directed rank graph, rejecting the certificate if
any constraint crosses components. Repeated dimension names alone
never require a path.

For a hole in a group of size h, use that h in the exponent of S and
keep F, K and the alphabet global. Start from a single model of the whole
store and reduce its alphabet once. A group's constraints mention only
its own row names. Fill all other rows temporarily with a copy of one
representative in the group. Since shortening preserves identical rows,
only the group's representatives count towards its window bound.
`SmallModel.compress` gives a smaller model with the exact same reduced
dimension assignment. Pick one such model per group and read each row
from its group's model. All uses in any constraint agree on a single
group's rows and the same scalar assignment. This gives the joint
bounded witness in `Components.small_model_path`.

`Components.solve_iff` connects the cutoffs to `Decision.solveWith`.
It proves that **one joint bounded search** is equivalent to satisfiability
without absolute bounds. `Components.Control.pair_iff` proves the
shared-dimension example for arbitrary exact atoms. Solving each group
independently and forgetting the shared d would accept even when a ≠ b.
