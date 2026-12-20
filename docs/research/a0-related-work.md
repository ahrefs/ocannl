# A0 · How much information must a shared shape solver keep?

Priority assessment for the [ICFP plan](a0-paper.md), 20 December 2026.

## Recommendation

**Lead with the consequences of sharing one placement across operations.**
A flat equation can leave a choice of where to insert axes. Each later
operation can constrain that choice. The [two consumers](a0-generation.md)
show how committing too early can lose a solution. The
[periodic store](a0-small-model.md) shows how choosing afresh can invent
one even when every use permits exactly the same flat words.

The strongest case for a paper combines three results.

1. For ground incoming uses, the shortest rank and the two tables of
   axis joins capture exactly the possible shared operands. There is a
   sharp cost to expressing this summary in the original language.
2. For forwarding, a test characterizes safe shortcuts. The semantics
   of a path explains when free intermediate placements recover
   subsequence matching. At a fork the witnesses must agree. One
   isolated intermediate can be eliminated exactly even then.
3. For open constraints with bounded differences between coupled ranks,
   a simultaneous shortening argument gives an explicit search limit.
   The proof preserves the common scalar assignment after alphabet
   reduction, allowing groups of rows with unrelated ranks. It connects
   to checked generation and executable search.

I found close precedents for the individual techniques, especially for
the last result's **decidability**. I did not find this combination of
representation, elimination and finite witness theorems for shared
tensor placements. The best priority claims concern the precise
hypotheses and sharp bounds below. A broad claim about inventing
rank inference, wildcard matching or word-equation solving would fail.

## Compare the languages on one program

Take the identity `..r.. => ..r..` on `[3,5]` and two weights expecting
`[3,9,5]` and `[9,3,5]`. A0 asks whether a **single** placement on the
identity's result works. The first requires `[3]◇[5]`, the second
`◇[3,5]`. There is no joint solution. Remove the second use. The
remaining problem is satisfiable, but inheriting the leading marker
loses its solution. The explicit `i,..r..,j => i,..r..,j` declaration
is the [executed control](../../test/einsum/test_marker_composition.ml).
A0 quantifies over placements in a supplied symbolic layout.
[A1](a1-related-work.md) studies observations once a placement has
been selected. This distinction matters even if the runtime never
materializes a marker.

**Rank polymorphism already has semantics and a sequence solver.**
Slepak, Shivers and Manolios compare frames by prefix, select a principal
frame and explain lifting and mapping in
[The Semantics of Rank Polymorphism, §2 and Theorem 2.5](https://arxiv.org/pdf/1907.00509#page=16).
Their [constraint formulation, §§4–5](https://www.khoury.northeastern.edu/~jrslepak/array18.pdf#page=5)
treats unknown shapes as sequences. The most important citation for A0
is [Slepak's dissertation, §§7.2.2–7.2.3 and pp. 111–112](https://www.khoury.northeastern.edu/~jrslepak/Dissertation.pdf#page=125).
Its Makanin(T) construction separates alignment of word components from
a theory check on the resulting element constraints, including
Presburger arithmetic for dimensions. Remora already reasons about
unknown sequences and shared indices. The extra obligation in A0 is
that a split invisible to flat equality later determines which *two
ends* must line up, in a directional check. A0's exact atoms and top
give a much smaller scalar theory. Matviichuk and Shivers describe
SMT-checked extensions in [Refined Remora, ARRAY 2026](https://pldi26.sigplan.org/details/ARRAY-2026-papers/8/Refined-Remora-Constraining-Array-Shapes).
Only the conference abstract was verified for that extension. Check the
[full text](https://doi.org/10.1145/3815001.3815004) before attributing
any limitation to it.

**Graph constraints and ambiguous lifts are both established.**
Collins and Grover's [Axon, §§4.1–5](https://arxiv.org/pdf/2210.02374#page=5)
infers shapes in deep learning graphs with symbolic shape appends and
arithmetic dimensions. Its Append Unpacking and Append Dimensionality rules
can peel known axes from both ends and detect impossible lengths. Having
two flanks around an unknown sequence provides little separation. The
original
[PEP 646, Type Variable Tuple Equality and surrounding sections](https://peps.python.org/pep-0646/#type-variable-tuple-equality)
also specifies exact agreement on a repeated tuple variable and permits
fixed prefixes and suffixes around one variadic sequence.

Schenck et al.'s
[AUTOMAP, §§2.2–2.3 and Propositions 7.1–7.4](https://elsman.com/pdf/oopslab24main-p607-final.pdf#page=18)
infers map and replication insertions, minimizes them and addresses
ambiguity, well-typedness and backwards consistency. A0 asks which
witnesses survive *before* committing to an elaboration. Its
[generation equivalence](a0-generation.md) holds at each fixed visible
valuation, with fresh local dictionaries per operation. Such projection
is standard. Its value here is to state exactly which names and splits
must agree when replaying separate operations.

**Ellipses already participate in constraint solving.**
Fervers et al.'s [einx, §4.1 and Appendix D, step 1](https://arxiv.org/pdf/2607.27987#page=16)
allows named ellipses and repeated composite expressions. The compiler
uses input shapes and shared names to determine unique expansion counts,
then solves for axis lengths. On the example, even knowing that the
expansion has exactly two axes leaves the placement question unanswered.
The einx procedure describes compiling an operation. I found no rule
there retaining an existential split from an earlier identity for use
by all later consumers. For a lower-level comparison,
[StableHLO broadcast_in_dim, semantics and C2–C5](https://openxla.org/stablehlo/spec#broadcast_in_dim)
can explicitly map the operand axes to `[0,2]` in the first use and
`[1,2]` in the second. Each map works separately. The shared restriction
comes from the source language. An exact singleton in A0 also requires
a separate check since only the claim-free singleton ⊤ accepts any axis.

## The closest objections come from string patterns

For ground `c ≼ e`, read the flattened result c as data. Read the operand
e as a pattern, with ◇ matching any string and ⊤ matching one symbol.
A top in the *data* is an ordinary symbol that fails every exact test.
One can group unmentioned exact atoms into one fresh symbol for any
fixed finite collection of ground tests. This elementary encoding
makes three adjacent literatures directly relevant.

**Pattern containment.** [Petersen, LIKE Patterns and Complexity,
Proposition 1 and Lemma 1](https://arxiv.org/pdf/1903.06195#page=4)
already normalizes runs of arbitrary-length and single-letter wildcards.
Moving a marker past tops is expected. A uniform shortcut from e to w
is exactly inclusion of their languages of incoming results.
[Staworko and Wieczorek, Learning Twig and Path Queries, §§3.1–3.2,
P2 and Lemma 3.1](https://openproceedings.org/2012/conf/icdt/StaworkoW12.pdf#page=5)
construct a short and a stretched example to test containment for
anchored paths. Their restrictions on wildcards near descendant edges
matter. A0 has a single gap and allows tops next to it. The
[shortcut test](a0-forwarding.md) checks the rank inequality and just
one stretched word, inserting as many tops as e has axes. With `e ≼ w`
already known, each axis of w crossing the corresponding flank boundary
of e must be top. Give this as a precise rule for a compiler.

**Summarizing examples reverses the question.** The path-query result
starts from a query and constructs examples to test its containment in
other queries. [Caps](a0-solver.md) starts from an arbitrary nonempty
finite set of results and preserves **all** common marked operands.
For shortest rank m, joining symbols separately from each end gives
tables P and S of length m. Equality of the accepted operand sets forces
equality of these summaries. One ordinary result suffices exactly when
P equals reversed S. Otherwise keep one shortest input and synthesize
P followed by reversed S. This second word may contain tops and need
never have appeared in the input. For distinct exact a and b and m > 0,
the pair `aᵐ` and `aᵐ b aᵐ⁻¹` forces maximum rank at least 2m in **any**
equivalent family of ordinary results. Any candidate shorter than 2m
must start with m copies of a to pass the required prefix test. Hence
it accepts ◇ followed by a and m − 1 tops, which the longer input
rejects. This sharp bound concerns maximum rank in that representation.
It says nothing
about the bit complexity of arbitrary summaries or selecting a subfamily
of two original inputs. Compare also [Kutsia, Levy and Villaret,
Anti-Unification for Unranked Terms and Hedges, Definitions 4.1 and 4.3](https://drops.dagstuhl.de/storage/00lipics/lipics-vol010-rta2011/LIPIcs.RTA.2011.219/LIPIcs.RTA.2011.219.pdf#page=7),
which constrains common generalizations through selected alignments.
A0 preserves the entire set of admissible operands over all splits.

**Paths and forks.** The unlimited-distance relation in
[Forwarding](a0-forwarding.md) is generalized subword order with the
alphabet order reversed in [McNamara and Sagan, equation (1.1)](https://arxiv.org/pdf/1107.5070#page=2).
A retained letter may weaken to top. [Yonemoto et al., Subsequence
Matching and LCS with Segment Number Constraints, §2](https://arxiv.org/pdf/2407.19796#page=2)
bound the number of contiguous retained segments. A0 counts contiguous
*deletions*, including possible end deletions, then requires a final
gap at the endpoint's prescribed marker. Each of n free hidden rows
permits one possibly empty deletion. For `(⊤ a)ⁿ` to `aⁿ◇` all n are
necessary, attaining the rank-deficit upper bound. This is a bound on
path length, independent of solver runtime.

The [fork](../../lean/shape/Shape/Fork.lean) best illustrates the
consequence for inference.
From `[2,3]` each of `[3]◇` and `◇[2]` can be reached via a free
middle, but no common middle works. Independent existential projections
generally lose correlations. The positive result is more interesting.
For a nonempty set of ground inputs and ground outgoing uses, the
two tables give a strongest middle at each permitted split. Testing
**every** outgoing edge on that candidate eliminates one otherwise
unconstrained middle exactly. A symbolic neighbor or an additional
equation on the middle requires another argument.

## What the small-model theorem adds to word solving

**Equality alone has much stronger precedents.** Jeż's
[One-Variable Word Equations in Linear Time, abstract and §1.1](https://arxiv.org/pdf/1302.3481)
handles arbitrarily many occurrences of a single variable on a RAM and
reviews Makanin's general decision result. [Kutsia, Solving Equations
with Sequence Variables and Sequence Functions, Lemma 33](https://www.risc.jku.at/people/tkutsia/papers/Kutsia_JSC_2007.pdf#page=20)
combines word equations and ordinary unification in a decision step.
[Lin and Majumdar, Theorem 5.4 and Remark 5.7](https://arxiv.org/pdf/2007.15478#page=14)
decide regular-oriented word equations with length constraints and
specifically caution that combining a system of individually
regular-oriented equations can lose the restriction. A0 allows repeated
hole names across constraints. Also, after splitting each hole into two
word variables, flat equations become ordinary word equations but
directional comparisons still involve pointwise weakening and a gap.

The rotation `x[5,3] ≈ [3,5]x` is an elementary periodic equation.
The interesting test adds `x ≼ [3]◇[3]`, then `x[5] ≼ x` and
`[5]x ≼ x`. Every remaining flat solution extends to a marked solution
with either last constraint alone. Together they force opposite
placements on the same nonempty word. Present this as a **store**
unless a source graph generating those constraints is supplied.

**A finite-state objection to novelty.** The following is an independent
argument for decidability, outside the Lean proof. It adapts
[Figueira and Libkin, Synchronizing Relations on Words, Theorem 1(III)](https://homepages.inf.ed.ac.uk/libkin/papers/stacs14.pdf#page=6)
on finite lag and [Khoussainov and Minnes, Three Lectures on Automatic
Structures, §1.3 and Theorem 7](https://arxiv.org/pdf/0809.3430#page=14)
on padded words and closure under Boolean operations and projection.
A bound on the *final* difference of lengths alone would leave the
reader asking how far apart the two reading heads get during a check.
Here is a schedule.

1. Use `Decision.reduce` once. Enumerate assignments of the finitely many
   scalar names over the reduced alphabet, sharing one assignment across
   all groups. Encode each row hole by one word with one delimiter at
   its marker. Require legal encodings and pad shorter tracks at the end.
2. Fix a group with hole rank differences bounded by K and at most F
   explicit axes per term. For a comparison between open terms, guess
   the number of inserted tops between zero and K + F. Scan the two
   expanded words in pairs, testing the axis order and requiring
   simultaneous exhaustion. The result delimiter costs one input step.
   The operand delimiter triggers the guessed block of tops in finite
   control. Explicit flanks are also supplied by finite control. For
   flat equality skip both delimiters and compare without expansion.
   Each track contributes at most F explicit letters, one delimiter and
   at most K + F inserted letters, so the head lag stays bounded. A
   bounded buffer therefore suffices on synchronously padded input.
3. A closed result bounds an open operand's length. A closed operand
   against an open result is a fixed one-gap pattern. Both give regular
   unary checks, as does equality against a closed term. Intersect all
   checks over the same tracks, reusing a track for repeated occurrences.
   Test group nonemptiness for one common choice of the scalars.

This argument already yields some finite witness bound by deleting
loops on a shortest accepting run. A0's [direct proof](a0-small-model.md)
gives a formula without first constructing a product automaton. With
alphabet size a, group size h and W = K + F, the checked count is

    S = (h + 1) · a^(W·h) + h · max(0, W − 1)
    N = K + S + W + F.

The first term counts ordinary windows, using the monotone order in
which the h markers pass the window. The second counts exceptional
starts with a marker strictly inside. Counting each clipped distance
independently instead gives the looser bound `((W + 1) · a^W)^h`.

The key local fact is that equal windows permit sliding a cut past each
term's different prefix and inserted gap to **one absolute interval**.
Clipped distances to the marker keep that cut on a single flank of each
hole. A path certificate supplies K within each group. A single repeated
hole has K = 0. Cross-group scalar names are allowed. This proves an
existence cutoff for the source fragment, excluding marked solver
bindings. [Compact](../../lean/shape/Shape/Compact.lean) connects it
to generated stores with finite support. Report the explicit bound and
its proof, without a minimality or practical complexity claim.

### From single bridges to forests

[Barceló, Figueira and Libkin,
Graph Logics with Rational Relations, Theorem 6.7](https://arxiv.org/pdf/1304.4150#page=27)
treats acyclic generalized intersection with a binary rational
relation. A related argument suggests a further A0 fragment. Represent
each internally bounded group by its regular language of padded
tuples for a fixed scalar assignment. Allow one constraint per pair
of groups forming an undirected forest. A bridge between groups is
rational. Project the two tracks, supply their flanks, erase the
result marker and allow an arbitrary run of result letters at the
operand marker. For equality erase both markers and compare in pairs.
At a leaf, the image of its regular language through this transducer
is regular. Intersect it with the parent's language and remove the
leaf. Induction preserves existence because that edge is the only
remaining use of the leaf outside its group. This argument allows
different transducers on different edges. It gives no general rule
for parallel constraints or cycles and imports no complexity bound
for the original syntax.

The [forest procedure](a0-forest.md) handles parallel comparisons
by tracking the still active pairs in one common traversal. The
[directed tree theorem](a0-bridges.md) gives a separate Lean argument
for a narrower class. It allows one signed width offset per child.

## What still needs evidence

* Give one larger graph with declared layouts, fresh dictionaries,
  generated constraints, rank paths and **all** uses of a shared row.
  Count which real graphs satisfy the cutoff hypotheses. A failed path
  certificate leaves satisfiability open. The opening example alone
  tests placement even when every rank is fixed.
* Keep the [symbolic theorem](a0-symbolic.md) separate from the
  [measurements](a0-cost.md). The Lean algorithm proves the verdict,
  whereas Python compares costs against ground enumeration on small
  instances. At cutoff 23 only the symbolic run was timed. A single
  family cannot establish scalability.
* Incremental difference constraints have a long history, including
  [Ramalingam et al., Solving Systems of Difference Constraints
  Incrementally, Theorem 7 and Figure 1](https://citeseerx.ist.psu.edu/document?doi=0acc55f00d25949cf13812dab4acd8ad34e008b3&repid=rep1&type=pdf#page=8)
  ([IBM record](https://research.ibm.com/publications/solving-systems-of-difference-constraints-incrementally)).
  Their Dijkstra update on reweighted affected edges already gives
  the basic repair method. A0's edge of weight k from u to v is their
  constraint v − u ≤ −k. The [shifted-equality example](a0-termination.md)
  isolates which facts must reach the guard. The archived finite trace
  and infinite projected schedule establish different claims. A proof
  of the entire production driver, including retries and rollback,
  remains open.
  Likewise the [principality criterion](a0-solver.md) concerns a
  restricted scalar residual language with all names visible.

## Scope of this review

I followed the [earlier survey](https://lukstafi.github.io/notes/ocannl-shape-inference-literature-survey.html)
and [A1 review](a1-related-work.md) into primary papers, then searched
by mathematical operation as well as by tensor terminology. Search
families included shape appending, rank inference, ellipsis expansion,
sequence unification, wildcard containment, characteristic samples,
segmental subsequences, length-constrained equations, synchronized
relations and acyclic rational constraints. The Refined Remora abstract
supports only the broad comparison stated above. This is a focused
search. A priority claim about minimal examples in pattern learning
or general string-constraint decidability would require a separate
review.
