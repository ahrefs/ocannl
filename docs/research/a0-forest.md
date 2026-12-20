# A0 · When two rows can differ in rank without limit

The [bounded-difference argument](a0-small-model.md) supplies a cutoff
when each pair of coupled holes has directed rank paths both ways.
What happens if `x ≼ y` is their only connection? The result x can
have arbitrarily many extra axes. A solver that reads both rows at the
same speed can accumulate an arbitrary backlog at y's marker.

[The Python reference](a0_forest.py) lets the reader of y wait. For
a forest of connections, the waits needed by the individual edges fit
together. This gives a finite-state decision procedure and a rank bound
even when the original rank differences are unbounded. The argument
below is on paper. The Python program is independently executable.
Neither the automaton construction nor its implementation is verified
in Lean. The [Lean pumping proof](a0-bridges.md) for a directed tree
with a common length offset per parent-child pair has different
hypotheses. The program below also handles mixed edge orientations,
groups of synchronized holes and parallel comparisons with unequal
offsets.

## A decision beyond the rank-path test

Use two distinct exact atoms a and b. Take the following store.

    x b a ≈ a b x       x ≼ a ◇ a
    y a   ≈ a y         y ≼ a ◇

The equalities ignore markers. The flat solutions are x = (ab)ⁿa and
y = aᵏ with n,k ≥ 1. This follows by cancelling the forced prefix ab or
a until a shorter word remains. The comparisons require the indicated
minimum lengths. Now add either or both of these uses.

| Use | Necessary placement | Smallest witness |
| --- | --- | --- |
| x b b ≼ y | All of y before its marker. A final a would face b. | x = aba, y = a◇ |
| b x ≼ y | All of y after its marker. An initial a would face b. | x = aba, y = ◇a |

Each use alone admits unlimited skew, taking k = 1 and increasing n.
Together they have no solution at **any** ranks because k is positive.
Both rank arcs go from x to y. The [earlier path test](a0_small_model.py)
returns `None` for all three problems. The new check returns concrete
witnesses for the two positive cases and exhausts 172 states in the
joint case. Even the two gap lengths differ. The common clock schedule
below handles both comparisons.

## Input and contract

From the repository root run

```sh
python3 -B docs/research/a0_forest.py
```

Use `solve(store)` with [the bounded reference's](a0_bounded.py)
`Row` and `Constraint`. A term is closed or has one row name between
fixed flanks. A string in a flank denotes a shared scalar, an `Atom`
an exact width with a basis, and `TOP` the broadcast singleton. A
one-axis row suffices for scalar equality or order. A flat equality
compares like letters. In `t ≼ u` ignore the result marker and insert
any number of tops at the operand marker. Each aligned operand axis
must match the result exactly or be top. There are no marked bindings,
arithmetic operations or guesses about a production closing policy.

* `classify(store)` returns a `Plan` based solely on the structure.
  `OutsideForest` means the sufficient test failed. `solve` raises
  that same exception before searching outside the fragment.
* `solve` returns `(holes, scalars)` with one concrete marked `Row`
  for every hole and one ground dimension per scalar. It replays the
  answer with `a0_bounded.lower` and checks the resulting scalar edges.
* `None` from `solve` is an exhaustive negative answer in this model.
  An optional `stats` dictionary counts scalar assignments tried and
  states removed from the search queue. Resource exhaustion interrupts
  the search and supplies no answer.

## Which stores are admitted?

Write f(t) for the total number of explicit axes in t. With holes x
and y, `t ≼ u` implies

    rank(y) ≤ rank(x) + f(t) − f(u).

Draw the arc x → y and use both directions for equality. Start with
the strongly connected components of this graph. Inside each group
a path bounds each rank difference. For a convenient upper bound K,
sum the absolute explicit-width differences of the internal constraints
and closed anchors, skipping self-comparisons. Every ordered pair has
a simple path, so this overestimate suffices.

For each remaining **ordered pair of hole names** (x,y), bundle all its
comparisons into one edge between the groups. Require this undirected
multigraph to be a forest. Distinct pairs between the same groups
constitute a cycle. Multiple comparisons of the very same pair are
allowed, including different prefixes, suffixes and gap lengths.

If this fails, try one further partition. A closed result bounds the
operand absolutely. Propagate these bounds along arcs and merge adjacent
absolutely bounded groups. Every row in such a merged group has a simple
path from a closed anchor, so the same sum bounds each rank absolutely
and hence all pairwise differences. Retry the forest test. Failure
leaves the store outside this method. For example, `x ≼ y`, `x ≼ z`,
`y ≼ z` form an unsupported triangle, even though all rows may be empty.
Adding `[a] ≼ x` makes a synchronized group possible.

## The machine

As in [Decision.reduce](../../lean/shape/Shape/Decision.lean), send
unmentioned exact atoms to top everywhere. The map fixes literals and
top, preserves the comparisons and leaves ranks and markers unchanged.
Enumerate global scalar assignments over the remaining finite alphabet.
Every component sees the same assignment. The rest of the argument
fixes one such assignment.

A row emits its leading axes, a delimiter, its trailing axes and an
end event. Its three phases permit exactly one delimiter and one end.
A tick advances every unfinished row in **one** group by one event.
A finished row stays put. An accepting path must finish every row.

A comparison has a left and a right queue. Emit explicit prefixes at
initialization, and suffixes when their hole ends. A closed term emits
its whole word at initialization. Ignore delimiters except on the
operand of a directional comparison. Cancel matching head letters.
At that operand delimiter choose how much of the available result to
absorb. Either stop before one of the available letters, stop at end
of input, or absorb everything available and keep the delimiter for
the next tick. Reject mismatches and any residual needing more letters
from a finished side. Once cancellation stops, at most one queue is
nonempty. On termination both must be empty.

Let F = max(f(t), f(u)) for each comparison. Limit its residual length,
including a waiting delimiter, **after** cancellation as follows.

| Endpoints | Residual limit |
| --- | ---: |
| Closed endpoint, one repeated hole, or separate groups | F + 2 |
| Distinct holes in one group with rank difference at most K | F + K + 2 |

Search all enabled ticks, letters and gap choices, remembering one path
to each state. No state mentions the absolute clock readings. A path
through the machine spells one marked word per hole. Cancellation
certifies each equality or comparison on exactly these words. Hence an
accepting path suffices. For necessity, fix any satisfying assignment
over the reduced alphabet and follow its intended gaps. It remains to
justify the finite queues and find one schedule respecting all of them.

## Why the limits suffice

Write A,B for the two final word lengths and a,b for the numbers of axes
emitted so far, excluding delimiters. For equality the residual length
is |a − b|. For a comparison the intended gap is g = A − B ≥ 0.

* Before the operand delimiter, the residual length is |a − b|.
* Once the delimiter has appeared it is at most
  `|(A − a) − (B − b)| + 1`. To see this, let P be the operand prefix
  length, so b ≥ P. If a < P, the waiting queue has b − a letters and
  the delimiter. While P ≤ a ≤ P + g it has b − P letters and at most
  the delimiter. Thereafter the remaining mismatch is |a − g − b|.

A closed result has A ≤ F and the operand is no longer. For a closed
operand the delimiter appears initially and both queues stay bounded
by B + 1 after cancellation. For synchronized open holes, after s ticks
a rank n hole has emitted between min(n, max(0, s − 1)) and min(n, s)
axes. The two emitted counts therefore differ by at most K + 1, as do
the two remaining counts. Explicit flanks add at most F to either
difference. This proves the internal limits, including K = 0 for two
uses of the same hole.

### One edge with several comparisons

Suppose x and y have ranks m and n and y has p axes before its delimiter.
Within each group the sequence of ticks is already fixed by its words.
Order the two groups' ticks using these two particular tracks. Ignore
x's delimiter in the description, inserting its silent tick where the
word requires it. Finish both selected tracks before appending any
remaining ticks of their groups.

1. Read the first p axes of y. After each read, read one axis of x if
   available. Emit y's delimiter.
2. Pause y while reading max(0, m − n) more axes of x.
3. Finish the remaining axes in pairs, y first, continuing with y alone
   if x runs out. Then emit both end events.

This schedule is independent of the explicit flanks. Fix any comparison
in the bundle. Let i,j count the hole axes read from x,y. In step 1,
`0 ≤ j − i ≤ max(1, n − m)`. Since `n − m ≤ f(t) − f(u)`, adding the
explicit prefixes gives |a − b| ≤ F + 1. In step 3, before either end
event, `−max(0, n − m) ≤ (m − i) − (n − j) ≤ 1`. Adding the suffixes
gives `|(A − a) − (B − b)| ≤ F + 1` by the same rank inequality.
During the end events only explicit suffixes remain.

During the pause, b = P. As a increases, any waiting prefix of the
operand only shrinks, then the delimiter absorbs the gap, then any
waiting result suffix only grows. The two ends of the pause therefore
bound all intermediate residuals. At its start the delimiter costs at
most one extra symbol beyond the step 1 bound. At its end the step 3
bound applies. Thus F + 2 suffices throughout for every comparison.

### Putting schedules together

Each edge specifies a shuffle of two fixed clock sequences. Remove a
leaf, schedule the rest inductively and insert the leaf ticks in the
intervals before, between and after its neighbor's ticks required by
the edge shuffle. The neighbor's sequence is identical in both schedules.
No prior edge sees the inserted ticks. Repeat for each tree. This
is where acyclicity matters. The argument is related to [acyclic
intersection of rational relations](a0-related-work.md), specialized
here to a concrete queue bound and a shared schedule for parallel uses.

## Reducing the search

The implementation makes several existence-preserving choices. They
affect state counts and which solution is returned.

1. Check closed terms with `lower`. For a comparison whose result is a
   bare hole, record the necessary upper requirements from both explicit
   operand flanks. Use offsets from the left for the prefix and negative
   offsets from the right for the suffix. Equality gives both directions
   and also works when the operand is the bare hole. Every real solution
   supplies these positions. Treating offsets that might later coincide
   as separate variables only weakens this test. Propagate constraints
   with `greatest`. A conflict rules out the store. An exact scalar
   propagated backwards from an exact requirement is forced. A remaining
   top in this relaxation leaves the scalar free during enumeration.
2. Reverse every term, swapping flanks, if this puts more explicit axes
   first. Reversal commutes with splicing and turns an inserted interval
   into its reflection. Reverse the returned rows again. A row that
   never occurs as a directional operand can emit its delimiter first
   since only its flat word is inspected.
3. Once scalar values are fixed, solve disconnected row components
   separately. Cache each verdict or witness by the component's scalar
   values. Reapply alphabet reduction locally, fixing the assigned
   scalars that occur there. A scalar appearing in multiple pieces still
   gets **one** value. Within a tick, enumerate adjacent tracks first
   and check a comparison as soon as both events are known. Failure at
   this point excludes every completion of that partial tick.

## Independent checks

The script exercises the [shared identity](a0-generation.md), the
periodic example above and the positive and negative instances of
`Shape.Bridges.Control.chain_joint`. The last pair has an independent
Lean proof. The forest search also checks a tree with orientations
u → {x,y} → z ← v. A flat equation x ≈ a y gives the middle group
unequal ranks. The two incoming edges at z must agree on its marker.
Swapping the two pinned axes of v changes the verdict. Pinning the
flat words supplies exact bounds for a separate check with
`a0_bounded.branches`.

Two systematic comparisons run with every invocation.

| Inputs | Independent verdict | Stores | Accepted |
| --- | --- | ---: | ---: |
| Both words pinned, markers free | All placements and ground values | 3,969 | 1,085 |
| Words and markers free under two rank-two caps | Bounded symbolic search | 729 | 601 |

The first test enumerates 21 words per hole through rank two over
top, two exact singletons with different bases and a shared scalar.
For each pair it tries nine constraint lists including flat equations,
opposing comparisons and parallel uses with unequal explicit offsets.
The direct oracle reads both ends of the actual result without
`lower`, `greatest` or the queue machine. It tries all splits and all
three ground symbols plus a fresh atom for the scalar. The second
test replaces the pins by all nine two-letter ground results per
hole. Each closed result bounds its operand's rank by two, making the
bounded solver conclusive. This second oracle shares scalar propagation
and replay code with the forest program. Neither experiment proves
correctness beyond the tested inputs.

### Generated attention example

This optional check uses `a0_coverage.py` from the attention PR.
Set `ATTENTION_CHECKOUT` to that checkout's root. Run from the forest
checkout root. The first directory on `PYTHONPATH` supplies the forest
solver, and the second supplies the attention generator. Once both are
present in the same checkout, use `PYTHONPATH=docs/research` alone.

```sh
PYTHONPATH="docs/research:$ATTENTION_CHECKOUT/docs/research" python3 -B - <<'PY'
from a0_coverage import attention, replay
from a0_forest import solve

for source in (None, (2, 4), (7, 3)):
    store = attention((2, 3), 1, False, source)
    stats = {}
    answer = solve(store, stats=stats)
    assert (answer is not None) == (source is None)
    if answer is not None:
        assert replay(store, *answer)
    print(source, stats)
PY
```

The raw one-block store has 47 constraints and 33 holes. The forest
test finds 23 groups, the largest with seven holes, and ten bridges.
At the expected input the solver visits 48,541 states across the
independent pieces and one scalar assignment. The changed last axis
(2, 4) fails the scalar precheck. The changed first axis (7, 3) needs
111,577 states for the refutation. These are counts for this traversal,
including cached reuse. The full one-block graph and a stack of eight
raw blocks fail the structural test. These results concern the generated
store and say nothing about which assignment the OCaml compiler picks.

## Cost and limits

For h holes, s scalars, alphabet size q including top and queue limits
Dₑ, a coarse upper bound on states per scalar assignment is

    Q = 3^h · ∏ₑ (1 + 2 ∑ᵢ₌₁ᴰᵉ (q + 1)^i).

The factor for each comparison counts one empty residual and all possible
nonempty words on either side. Any shortest accepting path has fewer
than Q ticks since revisiting a state allows deletion of the intervening
path. Thus each hole also has rank below Q in some model if a solution
exists. The program searches the state graph directly. It does not
enumerate all words up to Q.

There are up to q^s scalar assignments. A group with r live holes has
(q + 1)^r possible event tuples before checking constraints. A waiting
gap can branch on every available letter. Search stores predecessor
links, tick labels and residuals for all reached states. This can be
expensive even on small forests. Structural membership alone says
little about the cost of a negative answer. The purpose is a complete
reference on a wider fragment, with explicit witnesses and a separate
way to detect unsupported instances.
