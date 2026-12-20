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
