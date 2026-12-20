# A0 · What the rank guard can see

[Issue 2978](https://github.com/ahrefs/ocannl/issues/2978) asks for
termination of the production solver. The new counterexample
[2985](https://github.com/ahrefs/ocannl/issues/2985) has just two
**equalities**, no inequality templates, dimensions to infer or closing
choices. It separates two questions. Does the guard detect every
contradiction in the graph? Does the graph record enough of the run?

## A missing cycle

Write `2` for one ordinary axis of width two. At the start of Stage1 give
the solver the following equations, in this order.

```
2 a = b 2 2
2 b = a 2 2
```

Each variable would have to be one axis longer than the other. The
asymmetric crossing in `unify_row` first binds `a = c 2`, leaving
`2 c = b 2`. The second equation now reads `2 b = c 2 2 2`, so the
solver binds `b = d 2 2`, leaving `2 d = c 2`. Retrying the first
residual gives `2 c = d 2 2 2`. The process repeats up to fresh names.

In [the archived implementation](https://github.com/lukstafi/ocannl-staging/blob/066d80828b6bcfe527c3c1b8591422ec0d87b602/tensor/row.ml),
the balanced equations are deferred. Only the bindings reach the graph.
Number the two original heads 0 and 1 and then number the fresh heads
in order. Binding `i` gives an edge from `i` to `i+2`, of weight 1
initially and 2 thereafter. Every prefix of length `n` has a rank model
`r(i) = max(0, n+1−i)`. The two chains never meet.

[Shape.Production.Crossing](../../lean/shape/Shape/Production.lean)
projects this particular alternating schedule to pairs of equations with
trailing excesses `s,t`. The step consumes `s` and produces `t+s,0` after
swapping the equations. `dispatched` checks both rank equations under the
binding. `impossible`, `keeps_growing` and `accepts_all` prove that the
input has no rank solution, the projected schedule keeps taking steps
and every finite prefix passes the guard. The experiment below checks a
finite OCaml prefix. The infinite execution is proved for the projection
only.

A balanced crossing entails equal middle ranks even when no axis pairing
can yet be chosen. Recording both zero edges between the heads preserves
this fact (`balanced_iff`). The first balanced pair gives `rank(c) = rank(b)`.
The second gives `rank(d) = rank(c)`, contradicting the binding
`rank(b) ≥ rank(d) + 2`.
`balanced_prefix` accepts the first four edges.
`balanced_refuses` rejects the fifth, the first zero edge of the second pair. A distinct variant with
an immediate deficit edge instead of waiting for the second binding
already fails with one anchor (`with_anchor`).

## What incremental checking proves

In `Shape.Production`, an edge `u → v` with weight `k` requires
`p(u) ≥ p(v) + k`. Insert an edge whose shortfall is positive. Decrease its
target by the shortfall and propagate the required decreases along old
edges, subtracting their slack. Settle the greatest outstanding decrease
first. Old slacks are nonnegative, so new proposals cannot increase the
amount required at a settled vertex. A positive decrease reaching the
source is impossible in any solution after translating that solution
to agree at the source.

* `exact_insert` proves that a successful repair gives the **pointwise
  greatest** feasible potential below the old one. It preserves the
  source. A refusal excludes every integer potential.
* `exact_replay` and `rank_iff` give acceptance exactly when a finite
  stream admits natural ranks. A uniform shift on the finite graph
  handles negative potentials.
* `accepted_bound` applies to a fixed-chain trace with the heights and
  offsets of [Lemma 5.5](../../lean/shape/Shape/Rank.lean). The final
  accepted graph must contain a path from the old head to the new one
  paying the growth, and a zero-weight path from the new head to the
  operand at the time of growth. These paths can include aliases. The
  two obligations imply the deficit inequality, regardless of the
  order of insertion. This recovers the bound `m(H+Bm)` on growths.

The Lean guard scans remaining targets instead of maintaining the OCaml
priority set. It models the largest live decrease, omits stale entries
and uses mathematical integers. A replay starts with zero potentials.
Production places a previously unseen endpoint next to the other before
repair. The insertion theorem accepts any valid starting potential. The
proof does not establish heap or machine-integer correctness.

## Executable evidence

From a full checkout with the OCaml test dependencies and Lean installed,
run the following commands.

```sh
(cd lean/shape && lake build Shape.Production)
python3 docs/research/a0_trace.py --rev 066d80828 --steps 20
python3 docs/research/a0_trace.py --rev bb14b2599 --steps 3
python3 docs/research/a0_trace.py --rev 797b04abb --steps 20
```

Use a trusted Git revision available locally. [The observer](a0_trace.py) builds a temporary
local clone, wraps `add_rank_edge` and runs the repository test harness on
cc. It preserves the two fixture sources below. For the separate two-equation
probe it borrows the `test_row_glb_reach` stanza in the temporary clone,
replacing its body and golden. The observer stops **before** the next edge
after the requested prefix. The archived run matched all 20 bindings.
The run on the repaired revision `bb14b2599` rejected the fifth edge.
The requested length applies only to the observer. The solver uses no
cutoff. At the archived revision the observer expects a growing chain.
Every other revision defaults to the repaired trace. It checks the first
four edges against `Crossing.four` up to renaming, even on a short prefix,
and requires refusal on the fifth if reached. Use `--expect growing` to
probe another pre-repair commit, including a checkout without the guard
patch. Use `--rev HEAD` to test the current checkout's committed revision.

The observer compares every attempted edge with a path search for a
positive cycle. It checks all changes to the potential map against
ordinary repeated relaxation without a priority queue. It requires an
immediate anchor on the same operand after each accepted open deficit
in these fixtures. It rejects discontinuities in the persistent graph
or potential map between observations. It does not trace reads through
`rank_edge_refuted`, speculative branches with rollback or failed
comparisons that never attempt an insertion.

| Existing fixture on 066d80828 | Attempts | Refused | Existing potentials lowered | Accepted deficit/anchor pairs | Pairs without binding path at end |
| --- | ---: | ---: | ---: | ---: | ---: |
| `test_row_crossed_templates` | 552 | 0 | 0 | 150 | 4 |
| `test_row_rank_cycle` | 8,880 | 127 | 592 | 2,289 | 556 |

The last column counts requests with no path from parent to template of
at least the requested weight, including requests from runs that later
failed. Even among successful runs each request need not become a
binding. For example, two differently split requests from the same
parent introduce distinct residuals. The first binds the parent and the
second leaves a crossing. `sibling_missing` gives a graph potential
violating the second binding inequality. Pinning a witness still solves
the original comparisons. In the revised run on `bb14b2599`, the
crossed-template fixture attempted 590 edges. All 150 request pairs
now had binding paths. The cycle fixture attempted 9,460 edges with
131 refusals and 604 decreases. Of its 2,275 request pairs, 494 still
lacked a path. The revised cycle fixture includes new regression cases.

At `797b04abb` the same checks again matched all 10,050 attempts, the
same counts of decreases, refusals and missing paths, and the fifth-edge
refusal. This revision separates a rank fact for cycle checking from
permission to guess a closing. Pending shifted equalities constrain
committed bindings. A speculative query for choosing a closing follows
only aligned edges. Including both in that query at `bb14b2599` made
[a statistic](../../test/operations/self_contraction_occurs.ml) take
the entire spatial shape [3,4,5] instead of [5]. The insertion observer
passes the edge source through to production. The speculative query
is compared separately against a reference walk in the OCaml tests.

## What forces progress

For [open row equations](a0-progress.md), the rank projection now
accounts for a whole pass, including substitutions made by siblings.
The proof tracks the surviving head. Two weighted paths to one fresh
head do not give the original rank inequality by subtraction. Each
path supplies only a lower bound.

For [fixed emissions](a0-driver.md), even a pass that allocates
nothing can keep adding copies of an unresolved scalar job.
A trace from [issue 2986](https://github.com/ahrefs/ocannl/issues/2986)
distinguishes growth in multiplicity from growth in rank. The finite
trace checks the recurrence on the observed prefix. Extending it
indefinitely requires the emission hypotheses in the Lean result.

## Remaining work

The equality example rules out deriving whole-solver termination from
guard exactness alone. A proof for a repaired driver must still extract
a bounded family of growth chains or account for deferred siblings
another way, bound offsets through re-emission and show that work
between growths ends. The [scheduler theorem](a0-solver.md) handles
dimension work in its own signed-preflight machine. A simulation of
OCaml retries, closing and rollback is still open.
