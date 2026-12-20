# Checking the alignment proofs

This is a standalone Lean 4.36.0 project. It uses the standard library.
With Elan and Lake available, run the following commands from the directory
containing this file. The first run may download the pinned Lean toolchain.

```sh
lake check-build
lake build
```

A successful build checks the theorems, runs the examples and prints the
axioms of the main results. Warnings are errors. For a fresh run after
editing the sources, run `lake clean` first.

## A short reading path

Start with `Shape/Data.lean`. Its last example is a small test of source
identity. Two different arrays have the same shape and a third binding
refers to the first array. Executing the three uses must give 2, 6 and 6.
Then follow the dependencies of the statement of interest.

| Question | File in `Shape/` | Declarations or checks |
| --- | --- | --- |
| Which placement does an identity produce? | `Identity.lean` | `permute_eq`, `declare_split`, `policy_independent` |
| What can a literal consumer distinguish? | `Surface.lean` | `observable_iff`, `shift_iff`, `eight_probes` |
| What is preserved under further declarations? | `Sharing.lean` | `permute_congr`, `contextual`, `clients` |
| Which addresses are enumerated and in what order? | `Projection.lean`, `Alignment.lean`, `Contraction.lean` | `generate_correct`, `event_iff`, `ordered`, `bounded`, `stream` |
| Can scalar results recover the reads? | `Values.lean`, `Stripe.lean` | `value_iff`, `all_consumers`, `one_probe`, `two_probes`, `one_can_miss` |
| Does closing justify local reconstruction? | `Program.lean` | `close_iff`, `reconstruct`, `execution` |
| How are shared widths chosen? | `Solve.lean` | `solve_spec`, `least_spec`, `order_independent`, `prepare_spec` |
| Do the correct arrays reach each contraction? | `Data.lean` | `routes`, `numerical`, `end_to_end` |

Bindings are listed newest first. A reference counts back from the most
recent earlier definition. Literal inputs are numbered in declaration
order. A consumer reads weights supplied separately for that use.

## Boundaries

`clients` fixes a width substitution and observes new client results after
closing. It does not compare the original tensors' contents or re-solve the
libraries for a new client. `end_to_end` executes exact integer contractions
in the specified fragment. Only the generic fold equality assumes an
arbitrary accumulator. No theorem permits arbitrary reordering of the fold.
The package contains the proof dependencies for these results. The OCaml
implementation and the separate worklist termination developments are
outside this package.
