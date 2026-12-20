# A0 · Symbolic decision for marked stores

A branch chooses only two lengths for each row hole. The scalar solver
then determines whether *any* assignment of dimensions and row contents
can realize that placement. Exact atoms may include a basis and width.
The only broadcast top is `none`.

From the repository root, run

```sh
(cd lean/shape && lake --wfail build Shape.SymbolicGraph)
```

This builds the four modules below, including the proofs, axiom reports
and executable controls. All declaration names except those in
`Shape.Scalar` are relative to `Shape.Symbolic`.

## A conflict that needs the rotation

Write ◇ for the marker, ⊤ for broadcast top, and use a single hole x.

```text
x[5,3] ≈ [3,5]x
x      ≼ [⊤]◇[⊤]
x[5]   ≼ x
[5]x   ≼ x
```

The second constraint requires rank at least two. Its two axes accept
any dimensions. Requiring exact threes at those endpoints would make
the shifts conflict even without the rotation.

The rotation forces any nonempty word to start and end with 3. If the
left flank of x is nonempty, the last constraint compares the prepended
5 to the initial 3. If the right flank is nonempty, the third constraint
compares the appended 5 to the final 3. The empty word already fails
the rotation. Thus the rank guard serves to raise the least rank of
the two positive rotation controls from one to three.

| Omitted constraint | Replayed witness for x |
| --- | --- |
| Rotation | [5]◇[5] |
| Prepending 5 | [3,5,3]◇ |
| Appending 5 | ◇[3,5,3] |

[SymbolicSearch.lean](../../lean/shape/Shape/SymbolicSearch.lean)
proves the contradiction directly in `Rotation.joint_conflict` and
checks the three witnesses in `Rotation.deletions`. The
[small-model theorem](a0-small-model.md) gives cutoff 23 for one hole,
three alphabet entries, flank budget two and zero skew.
`Rotation.joint_iff` checks that cutoff against the unbounded question.
`Rotation.joint_result` deduces the negative answer from the two proofs.
A separate compiled `#guard` runs the traversal through all 300 placements.
Both rank-three controls also run through search and ground replay.

## What is checked

1. [Scalar.lean](../../lean/shape/Shape/Scalar.lean) starts all variables
   at top. If an edge fails, its right endpoint is exact. Every solution
   must agree there, hence also at its predecessor. An unassigned variable
   can be fixed once. An incompatible fixed value or literal refutes the
   store. `greatest_spec` proves satisfaction and pointwise domination.
   `greatest_iff` proves completeness, even for infinite atom types with
   decidable equality.
2. [Symbolic.lean](../../lean/shape/Shape/Symbolic.lean) uses simultaneous
   substitution to replace each row by slots indexed by name, side and
   position. Every use shares them. Equality emits two directed edges
   per aligned pair. Flat row equality compares the concatenated words,
   marked equality compares the flanks separately, and a directional
   comparison checks the rank and aligns both outer edges. `lower_iff`
   relates the resulting guards and inequalities to `Binding.Models`.
   `branch_iff` decides existence at a fixed placement and `branch_spec`
   proves the returned witness greatest there.
3. [SymbolicSearch.lean](../../lean/shape/Shape/SymbolicSearch.lean)
   scans rank and split in increasing order, sharing each decision across
   the store. `solveWith_iff` is exact for per-hole limits. `agrees`
   equates the success bit with ground enumeration, which may choose a
   different witness. `unbounded_iff` transfers the synchronized cutoff.
   The bounded solver covers all five constraint kinds. The cutoff
   theorem excludes marked equations and requires its path hypotheses.
4. [SymbolicGraph.lean](../../lean/shape/Shape/SymbolicGraph.lean)
   transfers both routes to [parsed graphs](a0-generation.md).
   `infer_iff` uses visible rank limits and derives a safe local label
   budget. The two consumers of the shared identity work separately at
   different splits. `shared_rejects` excludes a joint answer at any
   budget. `groups_iff` uses certified groups and relative rank paths.
   `Pair.pair_iff` applies this route to two independent holes that share
   a scalar. The executable controls accept when both groups require 2 and
   reject when one requires 3.

A greatest scalar witness belongs to a single placement. For a flat
pin x ≈ [3] and [z,w] ≼ x, the two maxima for (z,w) are (3,⊤) and
(⊤,3). Their common upper bound (⊤,⊤) fails at either marker.
`Maxima.incomparable` checks this distinction. Retain the scalar
constraints if clients need the other solutions of the branch.

## Search cost and scope

For a limit n, `choices_length` proves there are (n+1)(n+2)/2
placements per hole. The traversal streams these choices and stops on
success. The worst-case number of branches multiplies across distinct
holes. At cutoff 23, the ground reference has 3,318,547,053,652 marked
words over three symbols. These counts compare candidate spaces. Runtime also
depends on the work per candidate.

For m lowered scalar edges the solver permits at most m repairs and
one last scan. Each repair strictly decreases the count of edges with a
top left endpoint. The executable Lean version rescans the list, hence
at most m(m+1) edge inspections before accounting for lookup costs.
A lookup can traverse a chain of prior updates. The Lean proofs establish
correctness and the repair bound. They give no machine-time bound for
the indexed Python implementation in [a0_bounded.py](a0_bounded.py)
or for the OCaml solver.

## Passing from a tree certificate to graph acceptance

[SymbolicTree](../../lean/shape/Shape/SymbolicTree.lean) combines this
search with the [directed tree bound](a0-bridges.md). A dictionary
can allocate fresh names from an infinite type. Restrict the generated
store to the names that occur, ask for a tree layout there, and give each
hole the cutoff at its own depth. Pull the answer back to all names.

* `tree_sound` validates every successful answer, even without a proof
  that the proposed layout is valid.
* `tree_iff` uses the certificate for completeness. A rejected search
  with arbitrary depth estimates has no such interpretation.
* `tree_graph_iff` relates success on the restricted generated store to
  acceptance of the original operations under one shared assignment.
  The user supplies the certificate. There is no assumption that all
  operation graphs have one.

Run `(cd lean/shape && lake --wfail build Shape.SymbolicTree)` to check
all three results. The [forest procedure](a0-forest.md) has wider coverage
and a separate argument outside Lean.
