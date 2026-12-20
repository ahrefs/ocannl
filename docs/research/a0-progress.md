# A0 · Why balanced equations stop growing

The [alternating pair](a0-termination.md) exposed a gap in the
production argument for [#2978](https://github.com/ahrefs/ocannl/issues/2978).
Recording the rank equality of a balanced crossing repairs that example.
How far does this repair go for arbitrary systems of equations?

**Result.** Every run of the Lean projection of Stage1 on finitely many
open row equations terminates under the repaired guard. The equations may
share heads, have arbitrary flanks and have no rank solution. The
projection uses a single literal axis so that matching two letters
generates no further work. It can reach a fixed point with unresolved
rotations. The theorem concerns termination, including refusal.

[Shape.EqualityPass](../../lean/shape/Shape/EqualityPass.lean) proves
`terminates` for a transition relation.
[Shape.EqualityRun](../../lean/shape/Shape/EqualityRun.lean) implements
the dispatcher. Every continuation carries a proof that it is a step
of that relation. The recursive interpreter uses this proof to run
without fuel. [Shape.EqualityPaths](../../lean/shape/Shape/EqualityPaths.lean)
tracks siblings through an arbitrary successful prefix of a pass.
All three use the namespace `Shape.Rank.Production.EqualityPass`.

## A pending request can change targets

Use x, a, g for row variables. Read each 2 as a separate letter. Dispatch
the equations from left to right.

```text
x = 2 2 a
x = g 2
```

The first binds x and contributes x → a of weight 2. The second now
reads `2 2 a = g 2`. It binds g to `2 h` with fresh h, adding g → h
of weight 1. Cancellation leaves `2 a = h 2`. Recording the two zero
edges a ↔ h still leaves **no positive path x → g**. Assigning 2 to
both x and g and 0 to a and h satisfies every graph edge. Yet x reaches
h with weight 2, one more than the path from g to h.
`stale_target` checks this dispatch and proves both path statements.

The [OCaml observer](a0_trace.py) on two local integration trees
(`ef887044b` and `6acf76278`) returned one residual. Both included the
repaired guard. The observer saw the
two bindings, then the zero pair twice, six accepted edge attempts in
all. The Lean interpreter can spend an extra pass refreshing names and
records duplicate edges in its log. It checks the two zero edges together
with the binding as one dispatch. Only completed dispatches contribute to
the returned graph, so failure within a dispatch can leave a shorter log
than the instrumented compiler.

**General form.** Suppose a pending equation has k more explicit axes
on the right than on the left. Call the initial heads x and g. Allow
an arbitrary list of open equations ahead of it. Upon completing the
prefix through this equation, there are a current head z and a natural d
with graph paths

```text
x ── k+d ──▶ z
g ─── d ───▶ z
```

This is `through_siblings`. Its only execution premise is success through
that dispatch. Each earlier substitution transports both pending sides
along paths weighted by the number of newly exposed axes. Their turn
makes the two extended widths agree at a common representative
(`dispatch_paths`, `common`). Neither the order of the earlier bindings nor
a binding path to the original g is assumed. The two paths are lower
bounds. They do not imply x ≥ g + k in every graph potential.

## Why the number of crossings is finite

1. **Track each slot through fresh names.** Each original head occupies a
   slot. A nested binding consumes an equation and substitutes into the
   rest. Start a new accounting interval at each such removal. Between
   removals a crossing replaces one slot's head with a fresh id. For
   unbalanced flanks the shorter side gains exactly the width difference
   on the appropriate flank. The other side retains its head. The
   immediate retry is balanced (`balanced`), producing a zero edge from
   the new head to the other head and its reverse. Together with the
   binding edge these imply the deficit edge required by the
   [anchored worklist](../../lean/shape/Shape/Worklist.lean).
2. **Bound offsets through cancellation.** Let h(i) count the axes added
   to slot i in this interval. An equation with explicit widths L and R
   on slots i and j has adjusted difference
   `(L + h(j)) − (R + h(i))`. When a slot grows, each of its occurrences
   and its height gain the same amount. Trimming common flanks subtracts
   equal amounts on both sides. Exchanging the sides only changes the
   sign. Thus the absolute difference stays within the initial sum B of
   all explicit widths (`grow_bound`, `park_bound`). A new binding may
   change B, but the number of equations then falls.
3. **Derive the growth trace.** A proof-only table contains all pairs
   of slots with fixed offsets in 0 through B. Cancel the common part
   of L + h(j) and R + h(i) to find a pair whose deficit is exactly the
   current gap (`lookup`). Each accepted crossing simulates a strict
   expansion on that finite table (`cross_step`). The actual guard
   supplies consistency via `rank_iff`. The earlier worklist theorem
   gives well-foundedness. The table never runs in the interpreter.
4. **Count even inert retries.** Each parked equation shortens the
   pending queue. A sweep with no bindings puts the residuals in an
   idempotent orientation and retains same-head rotations verbatim.
   Predicting the eventual list by normalizing the remaining queue
   leaves this prediction unchanged on a park. Comparing the actual
   entry list to the result decreases a three-valued measure at a retry
   (`park_phase`, `retry_phase`). A changed pass can require a refresh
   and a comparison pass. No bound on the number of passes is imposed
   by the transition rules.

## Correspondence and limits

The reference here is
[the repaired row solver at 797b04abb](https://github.com/lukstafi/ocannl-staging/blob/797b04abbc10b2c9ff3e0ca10a562278caccf598/tensor/row.ml).
The older guard lacks a required edge.

| OCaml site in that revision | Lean projection |
| --- | --- |
| `unify_row` around 5021–5067 | Substitute before comparing. Handle same-head rotations separately. For distinct heads, orient by width, then use containment or a crossing. The compiler orients by trailing length first. Both choose the shorter side for an asymmetric binding. |
| 5222, 5265–5305, 5353 | Emit the binding edge, immediately solve the substituted residual, retain a balanced crossing with both zero edges. The projection substitutes into parked and pending occurrences eagerly. |
| 8481, 8697, 8724 | Iterate in order until the bindings and list stabilize. An initial input or a list touched by a binding may need a refresh even with unchanged widths. Row provenance is compared and the merged provenance is a sorted union. The model conservatively permits that refresh. |

This is a hand-mapped rank projection, with no verified extraction from
OCaml. The open equality fragment starts without stored bounds or other
jobs. In particular a binding cannot recursively trigger unrelated
row work before the balanced retry. The proof allows any update that
strictly reduces the job count, which covers the nested bindings in
this fragment. It does not cover arbitrary interleaved inequality
requests, closed operands, dimension computations, speculative
closing or rollback. A common descendant of two siblings alone need
not anchor that descendant to the original operand. That is still a
gap for mixed worklists.

## Reproduction

Run the Lean checks from the repository root. The observer command needs
a trusted checkout containing both the repaired guard and the observer.

```sh
(cd lean/shape && lake --wfail build Shape.EqualityPaths)
python3 docs/research/a0_trace.py --bridge --rev HEAD
```
