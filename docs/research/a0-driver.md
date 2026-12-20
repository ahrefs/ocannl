# A0 · Repeated work with no new row variables

[Issue 2978](https://github.com/ahrefs/ocannl/issues/2978) includes
termination of the ordered Stage1 worklist. [Issue 2986](https://github.com/ahrefs/ocannl/issues/2986)
isolates a different obstacle from [rank growth](a0-termination.md).
One deferred row can emit another **occurrence** of an already pending
axis equation on every pass. Counting fresh heads or distinct constraints
misses that growth.

## Three one-job examples

Write `<v>` for an unknown row, `[2]` for one ordinary axis of width two,
and `[x+y]` for a single concatenated axis. Each line below is a separate
call to `Row.solve_inequalities` with an empty environment, Stage1, and
one `Row_ineq` job. All the variables start open.

| Case | Result | Operand |
| --- | --- | --- |
| sum | `[2]<v>[4]` | `<v>[x+y]` |
| shift | `[2]<v>[4]` | `<w>[2][x+y]` |
| cap | `[2]<v>[x+2]` | `<v>[y]` |

All three admit finite solutions. Take empty rows and `x=2`, with `y=2`
in the first two cases and `y=4` in the last. The first and last operands
pad on the left. These examples concern composite dimensions, outside
an atomic-axis fragment.

In the [archived solver](https://github.com/lukstafi/ocannl-staging/blob/066d80828b6bcfe527c3c1b8591422ec0d87b602/tensor/row.ml),
`solve_row_ineq` compares the common trailing axes. It also retains the
whole row job `R` because the result has a leading surplus. After the
driver reverses the accumulated list, the row therefore emits `i R`.
For **sum** and **shift**, `solve_dim_ineq` turns overlap `i` into
`e = (4 = x+y)`. Then `unify_dim` emits the normalised equation
`p = (x+y = 4)`. Both variables remain open. The ordered words are

```
R → i R → e i R → p e i R → p p e i R → …
```

In **cap**, the first overlap installs a dimension bound and disappears.
This changes the bindings although the word stays `i R`, so the solver
retries. The next overlap meets that bound. At Stage1,
`merge_by_equality` postpones the comparison as an inequality `d` with
an empty `from_` field. The driver's comparison distinguishes `d` from
`i`. This gives

```
R → i R → i R → d i R → d d i R → …
```

## What the proof covers

[Shape.Epoch](../../lean/shape/Shape/Epoch.lean) models an interval
during which each job always emits the same ordered word. A job label
may ignore provenance if the emission rule respects that equality.
`fold_order` accounts for the left accumulation and final reversal in
`solve_inequalities`.

After two passes take the suffix `q = e i R` and job `p`, or `q = i R`
and job `d` for **cap**. The stationary substitution sends `q` to
`p q` and `p` to itself (replace `p` with `d` for **cap**).
`growing` proves that after another `n` passes the word is exactly
`n` copies followed by `q`. `never_stable` rules out an ordered fixed
point for this substitution.

There is also a positive criterion. At depth `n`, a job may retain
itself if the words on both sides of that occurrence die out within
`n` passes. Alternatively, a replaced job at depth `n+1` can emit any
list of depth-`n` jobs. By `certified`, a word of depth-`n` jobs has
equal outputs at passes `n` and `n+1`. In particular a row can keep
emitting an overlap that always disappears. An overlap that becomes
a persistent equation needs different treatment.

The repair emits matched pairs once and retries just the unmatched
middle `M`. On **sum** and **shift** the stationary rules now give

```
R → i M → e M → p M → p M
```

`factored` proves the last equality from those five per-job rules.
The remaining comparison and equation can await further bindings.
In **cap** the overlap installs its bound once and leaves the queue.

## Replay

From a checkout with the project's OCaml dependencies and Lean toolchain,
run the following on trusted local commits. The second probe targets
the separate retry repair for issue 2986. Fetch its branch first or
supply any local commit containing that repair. On the unmodified
base `acd672c03`, use `--expect growth`.

```sh
(cd lean/shape && lake build Shape.Epoch)
python3 docs/research/a0_driver.py --rev 066d80828
python3 docs/research/a0_driver.py --rev 2d123a292 --expect factored
```

[The probe](a0_driver.py) clones the selected revision locally, replaces
the `test_row_glb_reach` fixture in that temporary clone, and runs its
Dune alias through `tools/test-run.sh` on cc. It instruments the ordinary
pass and each call to `process_constraint`. It observes up to 24 passes
per case by default. This observation limit is confined to the temporary
probe. `--passes` varies it. `--expect growth` selects the historical
prediction for other affected revisions. The default for revisions other
than the archived commit is to require actual return on every case.
`--expect factored` also checks all three repaired words and the five
emission premises of `factored` for **sum** and **shift**.

Each case uses fresh variables. The 134 controls cover a pinned sum,
a rigid overlap, a variable bound, and all pairs of two-flank lengths
from zero through two with literal axes of width two. The latter give
81 distinct-head and 50 shared-head comparisons, omitting shared heads
with strictly more operand axes than result axes.

The probe labels jobs with the solver's `equal_constraint_up_to_origin`.
Python checks every call against the input order, concatenates the
reversed per-job batches, and compares them with both the observed
output and the next input. A quiet call passes `bindings_unchanged`,
`var_mark` and `Session.mutated_since` checks. For each returning run
with a quiet suffix of complete passes, the replay constructs one
closed, consistent rule table for that suffix. It computes dying and
certified job sets by increasing depth to saturation and checks the
observed suffix length against the certificate. For each growing trace
it checks both stationary substitution premises and every word from
pass two onward.

On `066d80828`, 137 cases produced 370 passes and 1,382 calls. At pass
24, **sum** and **shift** each had 25 pending jobs and **cap** had 24.
All controls returned. Of the 72 empty returns, 36 ended with a measured
change. The other 36 and all 62 nonempty returns admitted quiet suffix
certificates, with 20 at depth zero, 77 at depth one and one at depth two.

With the unpaired-middle repair, the same 137 cases returned in
346 passes and 544 calls. **Sum** and **shift** each returned after
four passes with two pending jobs. **Cap** returned after three
passes with one. There were 72 empty and 65 nonempty returns. The
101 quiet suffixes gave 26 depth-zero, 37 depth-one, 36 depth-two
and two depth-three certificates.

The rule tables are reconstructed after observation. These checks
compare dimension and row bindings up to origins, the variable mark
and the session fingerprint. They do not cover every environment field
or temporary flag. The infinite growth result and the stability bound
hold for fixed substitutions. Extending them to OCaml requires showing
that the relevant emissions stay fixed until progress, that every quiet
interval has an appropriate certificate, and that state changes themselves
cannot continue indefinitely. Stage changes and closing searches are
outside this probe.
