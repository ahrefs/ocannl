# A0 · Removing shared outer axes from a deferred comparison

[Issue 2986](https://github.com/ahrefs/ocannl/issues/2986) records a
satisfiable Stage1 comparison that repeatedly creates a scalar check.
A rank argument misses this growth. The number of row variables, the
ranks and even the row comparison stay unchanged.

Consider `[2]⟨v⟩[4] ≼ ⟨v⟩[Concat(x,y)]`. The last two explicit axes
always meet. Keep the scalar obligation `4 ⊑ Concat(x,y)` and wait on
`[2]⟨v⟩ ≼ ⟨v⟩`. Both obligations matter. Choosing the empty row and
`x = y = 2` succeeds. Changing the sum to five breaks the scalar check.
Keeping the sum at four but giving `v` a leading axis of width three
breaks the residual comparison, since the result starts with two.

## Why the split is exact

Take the smaller of the two explicit prefix lengths and call it p.
Do the same for suffixes to get q. Remove p axes from the left and
q from the right of both terms. Pair the removed axes in order, with
the result axis below the operand axis. Keep all those scalar checks
alongside the comparison of the remaining rows.

Substituting a row into a hole adds axes inside the two removed blocks.
Removing the blocks subtracts p + q from each rank, so a rank mismatch
still fails and otherwise the operand inserts exactly the same number
of broadcast axes. Its expansion splits into the removed prefix, the
expanded residual operand and the removed suffix. The flat result
splits at the same positions. This argument uses neither equality of
the holes nor agreement of the two markers.

[Shape.Peeling](../../lean/shape/Shape/Peeling.lean) proves the split on
ground words (`fits_split`), lifts it to arbitrary explicit flank pairs
(`factor`) and checks the maximal removal above (`peel_iff`). The theorem
`replay` applies simultaneous substitution to the whole store on both
sides. All old constraints and the scalar checks survive, including
checks whose dimensions are learned later.

The dimension language has variables, exact atoms and broadcast top.
One can give a dimension variable the value of a composite axis in a
ground assignment. These theorems do not interpret `Concat`, decide
when it can reduce, or verify the OCaml scalar solver.

## Keeping ordinary pairs visible

Removing every pair can affect which minima the solver chooses. The
selective rule emits all the scalar checks, then keeps ordinary pairs in
the deferred row comparison and removes Concat pairs where at least
one axis cannot become a variable. A positive literal summand prevents
a sum from collapsing to a variable. If zero erasure might expose a
variable pair later, OCaml keeps the pair and coalesces repeated
identical pending sum checks at the end of the pass. That worklist
operation is outside the Lean proof. In the example above there is only the composite pair.
With aligned leading axes `[a,b,c]` and `[u,v,w]`, removing the middle
pair leaves `[a,c]` against `[u,w]`. The scalar store still contains
`a ⊑ u`, `b ⊑ v` and `c ⊑ w`.

The theorem `selective_iff` permits any ordered subsequence of the
aligned pairs on each flank, independently. Apply `factor` again to the
retained pairs. Their scalar checks already occur in the full store,
so the extra tests impose no new restriction. The theorem
`selective_replay` carries this equivalence through simultaneous
substitution. These are solution-set statements. They do not predict
which solution a closing policy picks.

An immediate retry sees exactly the retained pairs (`next_pairs`).
The removed composite pair cannot be emitted again by that unchanged
comparison. A retained pair can be emitted again, so the following
bound on total emissions applies **only to maximal removal**.

## How many scalar checks maximal removal can emit

The theorem `controls` checks all three assignments above with a single
variable for the eventual scalar value. The first peel emits one check.
An immediate retry emits none and leaves the row unchanged (`stable`).

For a comparison with the same row hole on both sides, the stronger
invariant in `budget` is

```text
checks emitted so far + remaining overlap
    = initial overlap + axes exposed by row substitutions.
```

Overlap is `p + q`. A retry emits exactly this many checks and leaves
zero overlap. A substitution that inserts a row with `a` leading axes and
`b` trailing axes at the common hole adds `a + b` to the overlap. Each
minimum increases by the corresponding flank length because both sides
gain the same amount. This counts the inserted axes once even though
the variable occurs twice. Scalar substitutions and bare row aliases
add nothing.

Consequently a single comparison can emit only finitely many checks
while the total exposed material is bounded. This rules out repeated
emission from the same unchanged overlap in the model. It places no
limit on empty retries, on independently generated rows, or on the
work produced by a scalar solver. Those still matter for
[termination of the whole driver](a0-termination.md).
