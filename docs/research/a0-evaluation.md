# A0 · Closing a shared attention graph in OCANNL

The [executable](../../test/operations/attention_inference.ml) builds
the two contractions in [Figure 1 of the workshop manuscript](../ocannl_workshop_article_human.md)
and adds a residual connection. One tensor supplies all three learned
projections and the residual. The next block uses that same residual four
times while its rows are still open. Each block has four fresh parameters
with unspecified input and output rows. Only the last result forces
closure, once for the entire graph.

## What closes together

Let B be [3], [2,3] or [2,5,3]. The last coordinate of B is the
sequence axis. The external input specifies B, an empty input row and
eight features. The score contraction pins two heads and key width four.
The context contraction pins value width three. The raw version feeds
scores directly into the second contraction. The full version divides
by the square root of the captured key width and expands the default
softmax computation so that every intermediate can be inspected.

| Tensor | Batch | Input | Output |
|---|---|---|---|
| x, projected context, residual | B | [] | [8] |
| Query and key matrices | [] | [8] | [2,4] |
| Value matrix | [] | [8] | [2,3] |
| Output matrix | [] | [2,3] | [8] |
| Queries and keys | B | [] | [2,4] |
| Values and context | B | [] | [2,3] |
| Scores, scaled scores, centered scores, exponentials, attention weights | B | [3] | [2] |
| Embedded key width and square root | [] | [] | [⊤] |
| Row maximum and sum | B | [⊤] | [2] |

The test checks all three rows, including marker positions and bases,
at each block. On x, queries, keys, values and residual, the batch
marker follows B. On the scores, the softmax path through the weights,
the context and the projected context it precedes the sequence axis.
For example, `...s` leaves [2,5]◇[3] on the scores when x has
[2,5,3]◇. This is an interior marker in a real graph. Equal batch
ranks here mean that these positive cases alone do not require it.
Input and output markers are leading. Every ⊤ is a broadcast singleton
and all other axes have the default basis. Both versions closed at
depths 1, 2, 4 and 8 for all three batch shapes. At depth one, the
independent replay of all 99 named observations (297 ports) succeeded.
The raw version gives the scores and attention weights two names for the
same tensor. Replay checks a hand translation of the forward constraints.
It leaves parameter initialization, gradient construction, solver policy,
projection indices and numerical execution outside the certificate.

## Change only the value source

Keep x at batch [2,3]. Feed a separate tensor with eight features to the
value projection. The two versions agree on all four compiler outcomes.
Their declarative answers differ.

| Value batch | First reported failure | Raw satisfiable? | Full satisfiable? |
|---|---|---|---|
| [2,3] | None. Both close to [2,3,8]. | Yes | Yes |
| [2,4] | Closing after successful registration, 3 vs 4 | No | Yes |
| [7,3] | Registering the context contraction, 2 vs 7 | No | Yes |
| [2,5,3] | Registering the residual addition, 3 vs 5 | No | Yes |

In the raw graph the two contractions share the scores. K and V must
have the same batch word, including the last axis through the score
input. Their declared prefixes disagree at every possible rank in the
three negative cases. With softmax, pointwise operations between the
contractions allow growth. See the [prefix witnesses](a0-coverage.md)
and the [rank separation](a0-coverage.md#how-much-rank-does-an-interior-marker-save).
The older all-leading witnesses in the coverage study cannot in general
be reused with the current literal convention.

### Where a solution is lost

These runs use the explicit two-contraction graph, with shape schemes
disabled. They include parameter initialization and gradient construction.
They never call `multi_head_attention`, which shares x with V and requires
the output batch to equal x's. That wrapper would rule out these enlarged
results independently.

Write L〈u〉R for an open batch with prefix L, unknown middle u and
suffix R. The following rules are in [row.ml](../../tensor/row.ml).
During inline registration (`Stage1`), the rank-expansion template in
`solve_row_ineq` grows an open result to cover its operand's explicit
rank. It allocates missing suffix axes first, then prefix axes, anchoring
them around a fresh middle. It does not enumerate alternative positions
for this middle. When the outer flanks overlap, those dimensions must
already compare. In particular, a second prefix axis cannot later become
a suffix simply by filling in the middle.

* **[2,5,3].** Before the second contraction, the weights have batch
  [2]〈a〉[s] and V has [2,5,3]〈v〉. The slots share everything except
  the last label. After removing the common 2, the shared part must
  absorb 5. The unequal-flank rule of `unify_row` exposes that axis.
  Context now has [2,5]〈b〉[s]. The output projection is a composition,
  so its batch is inferred by broadcast inequalities. The template
  gives it [2,5]〈c〉[q]. This **projection** choice excludes the
  rank-three witness, which needs [2]◇[5,3] there. The residual must
  start with x's [2,3] and the projection's [2,5] at once. Even an
  arbitrarily long middle cannot help. This failure precedes closure.
* **[7,3].** The same template has already propagated a leading 2
  from x through the score prefix and the softmax operations to the
  weights. V starts with 7. At rank at least two the context slots
  must agree on their first axis. Registration fails before the output
  projection exists. A declarative solution would put [7,3] *before*
  the [2,3] carried by the exponential and the sum.
* **[2,4].** This time the leading axes agree. The competing final
  axes can still shift because the projected rows are open. In the
  full graph, `solve_closing_stages` tries two balanced crossings,
  first V against its context slot, then Q against its score slot.
  Each can overlap the last explicit axis or leave it before a new
  final axis. The first `Stage6a` attempt overlaps both and reports
  4 against 3 along the score-to-weight input path. Growing Q alone
  makes the operand too long. Both trials that grow V expose 4 in
  the projection prefix against the residual's 3. The solver returns
  the first error after three replays. It does try the longer rank,
  but replay only varies balanced equalities. It never revisits the
  projection's broadcast split. The [2,4] case thus illustrates why
  the reported conflict alone is an incomplete diagnosis.

The test checks the two inline failure sites and the open operand
flanks, the retry at closure and the actual conflicting sizes. The
per-trial account above comes from tracing `unify_row`'s balanced
commits and the driver's failing constraints at the tested revision.
The verdict does not depend on that trial order.

### Changing one commitment at a time

For [2,5,3], stop after the output projection and supply its otherwise
unconstrained feature width 8. The full graph closes. The weights and
projection both have [2,5]◇[3]. Keep the residual and vary two choices
instead. An identity einsum `but|... => b~ut|...` puts the projection's
marker after b, preserving axes and order. The second choice is whether
to give the sum `x + projected` an explicit batch [2,3,5,3].

| Projection at the addition | Inferred residual | Declared [2,3,5,3] |
|---|---|---|
| Original | Conflict at registration | Conflict at registration |
| Identity with `b~ut` | Conflict at closure | Closes |
| Identity with `bu~t` | — | Conflict at registration |

The last row controls for fixing the projection rank with an identity
while keeping the original split. With `b~ut` alone the first closing
attempt instead reaches `Stage6b`. The template supplies one extra suffix
axis to the two-axis residual prefix. Closing the remaining middle empty
leaves [2,3,3]. The projection's right flank [5,3] cannot match its
last two positions. Replaying the query overlap does not help. Giving
the result room for one more axis permits the intended insertion. Raw
attention with both changes still fails at closure.

The full experiment records three successful variants. Only the final
addition takes a declared batch. V and the weights are inferred in all
three. The views are identity einsums on the indicated tensors.

| Case | Source | Exponential view before sum and division | Projection view | Inferred V and weight batch | Declared residual batch |
|---|---|---|---|---|---|
| insert | [2,5,3] | unchanged | `b~ut` | [2,5,3] | [2,3,5,3] |
| extend | [2,4] | unchanged | `b~ut` | [2,4,3] | [2,3,4,3] |
| prepend | [7,3] | `~bt` | `~butr` | [7,3,2,3] | [2,3,7,3,2,3] |

For **extend** the solver uses two replays and the 4 becomes a batch
axis before the sequence axis.
For **prepend** the exponential and sum now admit insertion before the
whole [2,3]. These are shape experiments. The extra axes change what a
network computes. A repair to the compiler would need to justify when
such growth is intended.

The [independent replay](a0_observed.py) checks 201 additional ports,
including the sources and both sides of each identity. It verifies
that only the batch split changes across a view, then gives the view's
rows to the original producer. Each resulting assignment satisfies the
original 83 forward constraints with the separate source, **without**
the additional nodes or the annotation on the residual. Restoring any
one producer's previous split, with all other ports fixed, makes recovery
fail. This establishes the gap between existence and the inference
policy for these graphs. It makes no claim of numerical equivalence.

## What the compiler carries into closure

For B = [2,3], the following counts come from the running OCaml solver.
The store column counts active constraints on entry to closure, before
filtering. It includes terminal obligations and says nothing by itself
about the number of unresolved comparisons. The edges column counts
global rank edges just before that call. The last three counters cover
the complete inference, including closure.

| Variant | Depth | Store | Edges | Rank potential updates | Row inequalities emitted by solution visits | Substitution visits |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 1 | 229 | 114 | 3 | 3 | 798 |
| Raw | 2 | 452 | 248 | 3 | 9 | 1,672 |
| Raw | 4 | 898 | 516 | 3 | 34 | 3,416 |
| Raw | 8 | 1,790 | 1,052 | 3 | 94 | 6,912 |
| Full | 1 | 297 | 184 | 9 | 6 | 1,407 |
| Full | 2 | 588 | 388 | 12 | 15 | 2,895 |
| Full | 4 | 1,170 | 796 | 18 | 46 | 5,871 |
| Full | 8 | 2,334 | 1,612 | 30 | 118 | 11,831 |

At each measured depth n the store had 6 + 223n entries for raw
attention and 6 + 291n for the full version. Changing the prefix rank preserved those counts. For example,
eight full blocks took 11,343, 11,831 and 12,160 substitution visits as
the batch rank grew from one to three. The 24 checked graphs needed no closing
trial replays. These examples exercise shared inference with
many retained constraints and give no stress test of backtracking.

## Historical cost before compilation (all-leading literals)

The measurements used the combined solver changes through `d44a88adc`,
`797b04abb` and `464fd99b1` on Minix (AMD Ryzen AI Max+ 395, Linux,
OCaml 5.5.1, Dune 3.24.2). Shape schemes were off. Each test process
checked one graph per cell, then measured seven fresh inference sessions
for B = [2,3]. Both processes used shared correctness slots. The table
reports medians in milliseconds. The two runs illustrate variation
between processes on this machine.

* R measures inline shape registrations plus the three explicit
  dimension pins. Tensor construction outside these phases is excluded.
* P runs from forcing dimensions to publication of the solved shapes,
  before local projections are derived.
* C measures the entire closure, including the work in P, local
  projection derivation and session commit. Each total below is formed
  per repetition before taking the median. The test never compiles
  tensor code, requests a backend or executes an attention kernel.

| Variant | Depth | R + P, first run | R + P, fresh build | R + C, first run | R + C, fresh build |
|---|---:|---:|---:|---:|---:|
| Raw | 1 | 1.82 | 1.76 | 2.33 | 2.28 |
| Raw | 2 | 3.89 | 3.73 | 5.38 | 5.09 |
| Raw | 4 | 9.57 | 8.45 | 13.80 | 12.10 |
| Raw | 8 | 21.81 | 18.34 | 29.72 | 25.37 |
| Full | 1 | 3.44 | 2.87 | 4.22 | 3.93 |
| Full | 2 | 6.53 | 6.34 | 9.04 | 8.48 |
| Full | 4 | 15.95 | 14.36 | 21.10 | 19.04 |
| Full | 8 | 36.06 | 30.46 | 46.84 | 40.13 |

These observations describe the compiler's staged policy. They do
not measure exhaustive decision, establish a complexity bound or
attribute a speedup to a particular solver change.

## Reproduce

Run one fresh test from the repository root. Pass its reported log path
to the independent replay.

```sh
OCANNL_BACKEND=cc tools/test-run.sh fresh --expect-backend cc @test/operations/runtest-attention_inference -j 3
python3 -B docs/research/a0_observed.py /path/to/harness/log
```

* `A0_PORT` gives the variant, batch rank, tensor name and the three
  observed rows in table order. The rank is that of x, including in
  the insert, extend and prepend cases. A row starts with its marker offset,
  followed by the list of widths with basis tags.
* `A0_WITNESS` gives the successful control and its closing replay count.
* `A0_REFUSAL` reports the first failing registration or closure, the
  replay count and the compiler diagnostic.
* `A0_COST` gives variant, batch rank, depth, inline registrations,
  inline constraints, store, edges, potential updates, row emissions,
  substitution visits and closing replays. These counts and all
  exported rows agreed between the runs.
* `A0_MS` gives variant, depth, repetition, R, P and C. Times and work
  counters are diagnostics on stderr. Only the semantic checks and
  graph structure determine the test verdict.
