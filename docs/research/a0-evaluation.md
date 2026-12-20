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
at each block. All markers are leading. Every ⊤ is a broadcast singleton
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

| Value batch | Compiler verdict | Declarative question |
|---|---|---|
| [2,3] | Closes to the original result | Sharing the input object is unnecessary. |
| [2,4] | 3 conflicts with 4 | The sequence lengths disagree in either graph. |
| [7,3] | 2 conflicts with 7 | Can the prefix grow between the two contractions? |
| [2,5,3] | 2 conflicts with 5 | Can the marker move to allow an insertion? |

The refusals are checked against the actual conflicting sizes. The last
two cases separate policy from impossibility. The raw graph cannot
reconcile the two batch demands. In the full graph the intervening
pointwise operations can admit wider results under different marker
choices. For example, the coverage study in `a0-coverage.md` gives a
declarative witness ending at batch [2,5,2,3] for the last case. The
compiler does not choose that expansion.

## What the compiler carries into closure

For B = [2,3], the following counts come from the running OCaml solver.
The store column counts active constraints on entry to closure, before
filtering. It includes terminal obligations and says nothing by itself
about the number of unresolved comparisons. The edges column counts
global rank edges just before that call. The last three counters cover
the complete inference, including closure.

| Variant | Depth | Store | Edges | Rank potential updates | Row inequalities emitted by solution visits | Substitution visits |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 1 | 229 | 108 | 3 | 3 | 788 |
| Raw | 2 | 452 | 236 | 3 | 9 | 1,651 |
| Raw | 4 | 898 | 492 | 3 | 28 | 3,374 |
| Raw | 8 | 1,790 | 1,004 | 3 | 72 | 6,822 |
| Full | 1 | 297 | 179 | 7 | 5 | 1,259 |
| Full | 2 | 588 | 378 | 9 | 16 | 2,588 |
| Full | 4 | 1,170 | 776 | 13 | 43 | 5,247 |
| Full | 8 | 2,334 | 1,572 | 21 | 103 | 10,567 |

At each measured depth n the store had 6 + 223n entries for raw
attention and 6 + 291n for the full version. Changing the prefix rank preserved those counts. For example,
eight full blocks took 10,239, 10,567 and 10,895 substitution visits as
the batch rank grew from one to three. The 24 checked graphs needed no closing
trial replays. These examples exercise shared inference with
many retained constraints and give no stress test of backtracking.

## Cost before compilation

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
  observed rows in table order. A row starts with its marker offset,
  followed by the list of widths with basis tags.
* `A0_COST` gives variant, batch rank, depth, inline registrations,
  inline constraints, store, edges, potential updates, row emissions,
  substitution visits and closing replays. These counts and all
  exported rows agreed between the runs.
* `A0_MS` gives variant, depth, repetition, R, P and C. Times and work
  counters are diagnostics on stderr. Only the semantic checks and
  graph structure determine the test verdict.
