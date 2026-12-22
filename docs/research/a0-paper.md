# A0 paper plan · Global shape inference with shared row variables

**Working title** — *Where Can the Missing Axes Go? Global Shape Inference with Shared Row Variables*

**Question.** When a tensor has several uses, what information must an
inference algorithm retain so that a solution for one use is still a
solution for the entire program?

## Motivation from reduction

Start with `x` of shape `bth|c` and subtract a statistic that reduces one
batch axis. In `x ++ "bth|c => bt|c"` the default batch marker restores
the missing head axis when the statistic is subtracted from x. Reducing
examples instead calls for `~th|c`. Reducing time needs `b~h|c`.
The [executed examples](../../test/einsum/test_marker_composition.ml)
check actual reads, including the silent failure mode of confusing equal
extents.

Hold the batch role, axis order and direct pointwise use fixed. With
distinct exact extents, a single missing axis must occur at the shorter
row's marker. Even allowing either endpoint per operand, only two of
the three statistics can broadcast back in any one common ordering.
For n axes, n−2 of the n single-axis reductions need interior positions.
This is a claim about implicit alignment under shared layout. An explicit
einsum can always name the desired coordinates. Use the shared consumer
example below to turn this local observation into an inference question.

Follow with the [attention rank separation](a0-coverage.md#how-much-rank-does-an-interior-marker-save).
Here even unlimited intermediate ranks and a fresh endpoint choice on
each inferred row cost n additional batch axes on the weights. Keep the
distinction between declarative witnesses and compiler policy visible.

## Opening page

Start with the [workshop manuscript](../ocannl_workshop_article_human.md)'s
OCaml notation. Give the reader a tensor x of shape [3,5] and two weights
w and v. Suppress the empty batch and input rows of x. Both weights
produce [2]. Show just the three relevant expressions.

```ocaml
let%op y = x ++ "..r.. => ..r.." in
let%op a = w * y in     (* w expects [3,9,5] *)
let%op b = v * y in     (* v expects [9,3,5] *)
...
```

The identity specifies the word [3,5]. If y keeps its gap before the 3,
it can supply b. If its gap sits between 3 and 5, it can supply a. The
same y cannot supply both. A rank checker gives 2 for y and its local
label, satisfying every rank requirement. Checking each use with a fresh
copy of y would incorrectly accept the graph.

Put the [three placements](a0-generation.md)
beside the code. Then take b away. The remaining graph has a solution,
yet inheriting the leading gap from x loses it. Writing
`"i,..r..,j => i,..r..,j"` makes the successful middle placement
available in the implementation. Show the executed coordinates for
that control once. The paper's question is which assignments the solver
has preserved on the way there.

Return to running code at the first forwarding theorem. The
[two-ReLU probe](../../test/einsum/test_row_marker_chain.ml) builds
`e = relu w` and `v = relu e`. Give w offsets zero and one. Pin
v to ◇[2,9], e to [2]◇ and w to ◇[2]. The pins arrive in six orders.
The expected output is nine zeros followed by nine ones. A scalar broadcast of either offset fails on half the cells. Show the results of the cc runs side by side.

| Compiler | v pinned last (ewv, wev) | Other four orders |
|---|---|---|
| `b836df50b` | Both rejected on 9 versus 2 | All 18 cells correct in each run |
| `82a5a4376` | All 18 cells correct in each run | All 18 cells correct in each run |

Reproduce with `OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc build @test/einsum/runtest-test_row_marker_chain`.
On the baseline, inspect the two rejection lines in the harness log.
Its golden deliberately permits either outcome for those two orders.
The new golden requires the shapes, marker positions and actual values.
The direct comparison of v with w is still a rejection control. This
experiment covers the stated pins and graph only.

## Proposed main argument

1. **One graph, one valuation.** Explain the three ports on one
   composition. Contrast pointwise directional checks with flat matching
   of spec words. Give exact width one and the claim-free singleton
   different symbols from the start. Derive the scope of labels,
   including reuse within one operation and freshness across operations.
   Prove generation by projection onto the shared names
   ([Generation](../../lean/shape/Shape/Generation.lean)). Here and
   throughout, a graph is already parsed and has a symbolic layout.
2. **What can be merged?** Return to one shared operand. The results
   [2,3,9] and [2,3] agree at the left edge, but only the shorter one
   accepts ◇[3]. Develop the shortest rank and the two arrays of joins.
   Prove their canonicity, the exact criterion for a single ordinary
   bound, and why two always suffice with sharp maximum rank 2m.
   [Caps](a0-solver.md) is about ground incoming results.
   The implementation retains comparisons when axes remain unresolved.
3. **What can be forwarded?** Show [2,9] ≼ [2]◇ ≼ ◇[2]. The shortcut
   compares 9 with 2. Derive the [criterion for a direct shortcut](a0-forwarding.md)
   and characterize a path with free intermediate rows by contiguous
   deletions and the last marker check. At arbitrary positive distance
   the answer is subsequence followed by pointwise weakening. The
   worst-case number of hidden rows needed equals the rank deficit.
   Give the alternating-top family as the lower bound.
4. **Why sharing matters again.** Fork the path. From [2,3], a free
   middle can supply [3]◇ via ◇[3], or ◇[2] via [2]◇. No common
   middle works. Its rank is at most two. A one-axis middle would have
   to equal both 3 and 2, while at rank two it must supply [3,2],
   contradicting [2,3]. [Fork](../../lean/shape/Shape/Fork.lean)
   replays both paths and checks the joint refutation. Present
   `Forwarding.project` here. At each split use the strongest middle
   admitted by all incoming bounds, and test **all** outgoing uses on it.
   This eliminates one isolated ground neighborhood. Extra constraints
   on the middle change the problem.
5. **When can search stop?** A supplied rank box first gives a
   [decision procedure](a0-solver.md). Now ask where a
   box comes from. Show the periodic word equation x[5,3] ≈ [3,5]x.
   Rank zero passes the length equation and fails the word equation.
   Prove the [finite witness bound](a0-small-model.md) by deleting
   repeated windows while preserving a common placement, then handle
   independent groups under one dimension assignment. One repeated
   hole needs no absolute bound. For several holes state exactly which
   directed rank paths certify the argument. Then drop the return
   path. Two [successive gaps](a0-bridges.md) can grow independently,
   yet the shared middle marker still forces two constants to agree.
   Show how to pass a cut down a directed tree. Separate the broader
   [forest procedure](a0-forest.md) and leave unrestricted skew open.
6. **What does a compiler answer mean?** Separate impossible ranks,
   impossible joint constraints, and a failed commitment under a particular
   closing policy. Prove acceptance from replay against every original
   constraint. Show the [shifted-equality cycle](a0-termination.md) to
   explain why a correct rank guard alone cannot certify the driver.
   Put the full scheduler analysis, residual principality criterion,
   and axiom audit in the supplement.

## Evidence to put next to the claims

| Question | Existing evidence | Needed for submission |
|---|---|---|
| Does a real use observe the difference? | [OCaml placement probes](../../test/einsum/test_marker_composition.ml), including executed reads | Walk through one larger shared model. Use the workshop attention example with the shapes captured at each use. Identify each excluded feature. |
| What goes wrong if a bound is forgotten? | [Replay corpus](../../test/einsum/test_row_cap_replay.ml) with 120,938 generated cases across overlapping alphabets. Before the repair, 1,440 invalid bindings and 11,850 rejected valid witnesses. After it, zero of either. | Report the rank domains, registration orders, controls and oracle. Include retained obligations and solve cost on actual models. |
| Can direct forwarding change an answer? | [Marker chain](../../test/einsum/test_row_marker_chain.ml) and the formal fork | Repeat on the eventual release revision and distinguish a rejected program from a published but invalid shape. |
| Does finite decision settle a truly unbounded instance? | The periodic family has a proved rank cutoff of 23. [Symbolic search](a0-symbolic.md) checks 300 placements on a joint negative case where dropping the rotation restores feasibility. | The corresponding ground space has 3,318,547,053,652 marked words. Contrast this with the immediate positive control in Lean, which stops at the first witness. Report [measured costs](a0-cost.md) separately from the proofs. |
| How far does termination correspondence go? | The rank observer compares insertions and potential changes with independent graph algorithms. | Report the missing binding paths as well as the matches. A failed run and a successful one with a deferred sibling have different interpretations. |

## How to use the two seed documents

The workshop article and [report](../ocannl-formal-core-technical-report.latex)
are unpublished source material. Keep the article's short OCaml examples,
the motivation from minibatch slicing, and the distinction between basis
and axis name. Reuse the report's definitions where their hypotheses fit
the new results. Replace the workshop's broad claims about order and
termination with the theorems above. Drop the framework tour, SGD,
backend API and throughput tables. Affine windows and concatenation
belong in the limitations unless the correspondence covers them.

A0 ends at a shared assignment and its checkable consequences. A1 asks
which distinctions in a closed assignment clients can observe and how
to obtain local iteration maps. A3 studies what survives abstraction
across calls. Include only enough of those questions to explain the
boundary. Use the [A0 literature review](a0-related-work.md) to
state the novelty precisely. Word alignment and finite-state
decidability have strong precedents. The sharper claims concern the
canonical summary and its representation cost, the exact conditions
for forgetting a shared intermediate, and the explicit finite witness
bound proved for the generated fragment. The proposed extension to
forests of groups remains a separate conjecture for formalization.
