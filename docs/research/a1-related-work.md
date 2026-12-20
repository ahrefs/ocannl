# A1 · What must a tensor shape remember?

Research and priority assessment, 20 December 2026. This note concerns the
[mechanized fragment](../../lean/shape/README.md) of the
[formal core](../ocannl-formal-core-technical-report.latex), especially §§6.1
and 7. It revisits the [earlier OCANNL survey](https://lukstafi.github.io/notes/ocannl-shape-inference-literature-survey.html)
with a narrower question about what an implementation may forget after
closing shapes.

## Assessment

**Lead with a criterion for erasing alignment information.** A shape can
determine the storage needed by a tensor yet underdetermine how a later
operation will read it. In this language even a permutation that is the
identity on the tensor's values can change that later read. The strongest
result in this review is the combination of three facts.

1. There is a complete description of the information future programs in
   the fragment can observe about a closed environment of rows.
2. A small set of ordinary literal consumers can separate inequivalent
   rows. The criterion changes if the consumer has already been chosen.
3. This information has a computational interpretation. A solver for a
   shared program produces local plans that agree with an independent
   interpreter, including the order of address pairs.

I found substantial precedents for each ingredient. I did not find this
combination for an inherited, movable broadcast position. That is a
plausible contribution to array language design. The evidence for a
priority claim about tensor shape inference, formal einsum semantics,
or verified iteration in general is poor.

## The examples that determine the claim

Write the insertion point as a dot. An ordinary width, even 1, must
match exactly. A broadcast top occupies one physical axis of width 1,
accepts any positive width and reads coordinate zero. The dot can absorb
any number of additional consumer axes without consuming operand axes.

| Experiment | Observation | What it rules out |
| --- | --- | --- |
| Pass a left-marked literal `[3,5]` through `..r.. => ..r..` or `i,..r..,j => i,..r..,j` | The first retains `·[3,5]`. The second gives `[3]·[5]`. Only the second accepts `[3,9,5]`. | Treating every identity as a contextually silent rewrite |
| Keep those two placements and use `[3,3,5]` | Both accept. At `(i,j,k)` the operand reads are `(j,k)` and `(i,k)`. The [fixture](../../test/einsum/test_marker_composition.ml) gives 7770 and 9270 for the first dot product. | Using a successful fit, total rank or extent equality to identify a loop |
| Compare `·[1]` and `[1]·` | On `[1,1]` both read coordinate zero. On `[2,1]` only the first accepts. With a broadcast top in place of 1 they agree for every literal consumer. | Confusing equality of reads at a common use with substitutability for future uses |
| Give the same `[3,5]` binding both `[3,9,5]` and `[9,3,5]` | Each admits a placement separately. No single placement works for both. | Choosing a different witness per use of one retained operand |

For the second row, a simpler scalar witness puts one nonzero weight at
`(0,1,0)` and one nonzero operand entry at `(1,0)`, both equal to 1.
The first contraction yields 1 and the second 0. This avoids dependence on
the layout of the range fixture or visibility of internal traces.

There is a concrete translation of the two reads into the
[StableHLO `broadcast_in_dim` specification, semantics and C2–C5](https://openxla.org/stablehlo/spec#broadcast_in_dim).
To expand the `[3,5]` operand to `[3,3,5]`, set
`broadcast_dimensions` to `[1,2]` or `[0,2]`, respectively. Both pass the
shape conditions. Multiplying the expanded array by the weights and
summing gives the two scalar interpretations. This comparison makes the
question precise even for a reader who does not use OCANNL. Which of two
well-formed lowerings does the source select? StableHLO already specifies
how to read given the map. An exact singleton's capacity to reject a
different consumer must be checked before translating it as a
size-one broadcast dimension.

## Where the inference result begins

**Remora and AUTOMAP already connect shapes, alignment and evaluation.**
Slepak, Shivers and Manolios give a typed higher-order account of rank
polymorphism. Frame comparison by prefix, selection of a principal frame
and the lift/map reductions explain which cells are paired. Their
[semantics, §2, especially pp. 16 and 21 and Theorem 2.5](https://arxiv.org/pdf/1907.00509#page=16)
and [constraint account, §§4–5](https://www.khoury.northeastern.edu/~jrslepak/array18.pdf#page=5)
also anticipate using sequence equations and separating compatibility
from witness construction. Matviichuk and Shivers extend the shape
language with SMT-checked refinements, according to the
[Refined Remora abstract](https://pldi26.sigplan.org/details/ARRAY-2026-papers/8/Refined-Remora-Constraining-Array-Shapes).
A1's present grammar is appreciably smaller. Its additional question is
what happens when two ways of dividing the *same* sequence into a prefix
and suffix survive a binding and a later use aligns both ends.

Schenck et al. infer lifts and replications, minimize insertions and
address ambiguity. [AUTOMAP, §§2.2–2.3 and 7, Propositions 7.1, 7.2 and 7.4](https://elsman.com/pdf/oopslab24main-p607-final.pdf#page=18)
is an especially close comparison for a language paper. It gives a
well-typed elaboration and a consistency result for removing an explicit
map or replication under an unambiguity condition. A1 instead lets two
explicit declarations with identical value effects induce different
later behavior. It characterizes exactly when forgetting that difference
is sound for every continuation in its grammar. The common-acceptance
example above avoids equating this question with how to break an
inference tie.

**einx is the closest surface comparison.** Fervers et al. allow named
and anonymous ellipses, expand repeated subexpressions through constraints
on their multiplicities, solve axis lengths, then build a computational
graph. Their language includes more complex decompositions than the
identity fragment studied here. See [einx, §4.1 and Appendix D](https://arxiv.org/pdf/2607.27987#page=16).
Their compiler description uses the input shapes and the expression at
the operation being compiled. I found no rule there retaining a split
from an earlier identity. Either read can be requested explicitly. The sharp example holds the
*later* expression fixed and varies only the earlier identity.

**Names and typed indices already separate extent from identity.**
[Chiang, Rush and Barak, Definitions 5–6 and §3.2](https://arxiv.org/pdf/2102.13196#page=4)
use compatible named shapes to define lifting and broadcasting.
[Bachurski, Mycroft and Orchard, Figure 10 and Theorems 4.1–4.2](https://api.repository.cam.ac.uk/server/api/core/bitstreams/10e04214-f165-483e-a59d-c868d6febf00/content#page=7)
derive an index type from an algebraic shape and prove preservation and
progress for Star, whose semantics allows an index error.
In A1 the name of a global width can recur across operations.
A loop coordinate at one use has no such global identity. Local
alignment determines which occurrence to read after all widths have
been fixed. The mathematical issue is deriving those correspondences
from a declaration that can omit individual axis names.

## How novel is the finite observation test?

The strongest objections to novelty here come from outside array languages.

* **Wildcard languages.** Encode each positive width as a symbol, a top as
  the single-symbol wildcard and the dot as the arbitrary-string wildcard.
  Then literal acceptance is a one-gap SQL LIKE language over width
  symbols. For any pair of patterns the alphabet can be made finite
  by grouping all unmentioned widths into one fresh symbol.
  [Petersen, Proposition 1 and Lemma 1](https://arxiv.org/pdf/1903.06195#page=4)
  already normalize a run of
  wildcards by moving the arbitrary-length wildcard to one end. This
  gives the easy direction of moving a dot over tops. For this
  single-gap case the converse is elementary too. Shortest words recover
  the flat pattern. Words just one symbol longer recover the pattern
  with a wildcard inserted. A changed split that crosses a literal
  changes that second pattern. Do not sell this as a breakthrough in
  pattern equivalence.
* **Characteristic examples.** [Staworko and Wieczorek, §§3.1–3.2,
  property P2 and Lemma 3.1](https://openproceedings.org/2012/conf/icdt/StaworkoW12.pdf#page=5)
  use two example trees to test containment of anchored path queries.
  Their short and stretched paths with different fillings are a close
  methodological precedent. On a chain with fixed end sentinels an
  exact marked row is naturally encoded by child edges with one
  descendant edge spanning the gap. The anchored condition excludes
  inner wildcard nodes incident to that edge, precisely a situation
  that matters when the dot moves over a broadcast top. Their result
  concerns selection and containment. A1 also asks which coordinates
  move and whether values can detect the change.
* **Arbitrary rank from bounded cases.** [Arora et al., TensorRight,
  §6.3, Theorem 2 and Algorithm 1](https://arxiv.org/pdf/2511.17838#page=22)
  infer sufficient rank bounds for classes of aggregated axes in a
  rewrite DSL, leaving symbolic checks at bounded ranks. A1's claim
  concerns two given row patterns. Fill the wildcards in each of two
  patterns per row uniformly with 2, then 3. Mutual acceptance of these
  at most eight concrete rows decides agreement under all literal
  consumers. Their ranks grow with the operands. There is no claim
  that eight is optimal or that the method verifies arbitrary rewrites.

What gives the test force here is [`contextual`](../../lean/shape/Shape/Sharing.lean).
At a fixed substitution, the list of pairs (flat pattern, one-insertion
pattern) characterizes agreement of closed stores for every continuation
allowed by the model. [`clients`](../../lean/shape/Shape/Sharing.lean)
specializes this to the exported bindings of successfully closed programs.
Further identity declarations clamp inherited positions, and this
operation respects the signature. Repeated uses of any retained binding
therefore preserve the same observations. Conversely one use suffices
to detect a differing binding. Failure is observable. Eight is a
bound per row comparison, independent of the number of possible future
uses, and does not bound the number of bindings in a store.

## When both placements already fit

The observation now is a scalar. Use the same pair of independently
assignable integer arrays as total functions on addresses, restricted to
the appropriate boxes, with exact accumulation. A unit spike on each
side tests one entry of a bilinear map. This is the elementary basis
argument behind [`value_iff`](../../lean/shape/Shape/Values.lean).
Agreement on every pair of arrays recovers the operand address at every
consumer address. For a strictly wider common consumer, moving the gap
across a block of the same flat row preserves this observation exactly
when **every crossed width is one**, including exact singletons.

The generic trick of labelling coordinates by distinct binary words and
reading their bit planes is classical. It is an instance of a separating
system. [Bollobás and Scott, §1, pp. 1–2](https://people.maths.ox.ac.uk/~scott/Papers/separating.pdf)
recall the logarithmic bound for separating every pair. A1's
`tests_iff` reserves code zero for constant coordinates. There is a
stronger reason to use the actual alignment rule here.

For gap length `g > 0`, operand position `j` has only two possible
nonconstant sources, `j` and `j+g`. The graph joining these alternatives
is a disjoint union of paths. Assign each nonsingleton consumer axis
`i` the bit `floor(i/g) mod 2` and every singleton zero. Adjacent
alternatives differ whenever both can vary. Put a unit spike at this
consumer coordinate and another at its image under the reference
alignment. The [stripe theorems](../../lean/shape/Shape/Stripe.lean)
give the following precise experiment.

* Given common physical operand extents, a single scalar test decides
  equality for all data. Singleton coordinates already have known reads.
* Without common extents, complement the bits on nonsingleton axes for
  a second test. The two possible copied coordinates now have codes 01
  and 10, distinct from a forced zero's 00. Different address lengths
  fail the first equality. At zero excess there is no displacement.
* Two are necessary in the worst case for **one chosen consumer spike
  per trial against an unknown candidate**, with physical widths allowed
  to vary. With consumer `[2,2,2]` and reference `[2,top]·`, one address
  always misses an alternative. If its first bit is zero, replace 2 by
  top. If its second bit is zero, replace top by 2. If both are one,
  move the dot to the start. In each case the alternative agrees at the
  queried address but differs elsewhere.

The tests depend on the reference and consumer. This is a bound on the
number of scalar contractions, with no lower bound for arbitrary dense
weights or a pair of already known candidates. A challenger can
reasonably call the coloring elementary. The defensible statement is
the exact observational result in a specified test model, including
its link to real alignment alternatives.

## What remains after accounting for existing semantics and compilers?

| Precedent | Established overlap | Distinction worth keeping |
| --- | --- | --- |
| [Wenig et al., Definitions 4.1–4.2](https://arxiv.org/pdf/2509.20020#page=5) | Global positions are a product over index symbols. Projections pick input and output tuples, including repeated symbols. A commutative semiring defines the result. | The index strings there supply the sharing. A1 derives the reads from a retained placement and proves equality of ordered address lists before choosing a fold. |
| [Yang and Shan, §§3–6, Theorems 6.1–6.2](https://arxiv.org/pdf/2611.19505) | Lean formalization of named einsum and expand, including fusion and commutation results. The unnamed presentation explicitly discusses local index scopes and first occurrences. | Mechanization and local scoping already have precedent. A1's problem is when an ordered positional declaration permits the same later reads after closing. |
| [Vasilache et al., Tensor Comprehensions §3.1](https://arxiv.org/pdf/1802.04730#page=7) and [MLIR Linalg, Properties 1–2](https://mlir.llvm.org/docs/Dialects/Linalg/#property-1-input-and-output-operands-define-the-iteration-space) | Inferring legal ranges from accesses and representing the relation between iteration and data spaces are established compiler techniques. | For the same extents the two maps in the example are both legal. A1 must explain which map follows from the source. |
| [Kovach et al., Indexed Streams §6, Theorem 6.1](https://fredrikbk.com/publications/indexed-streams.pdf#page=13) | A Lean proof relates stream operations on lawful, strictly monotone streams to a functional semantics, including contraction. | A1 derives a specific dense trace. Its agreement for arbitrary state transitions depends on retaining that order. It grants no permission to change schedules. |
| [Liu et al., ATL §6.5.5, Theorems 6.2–6.3](https://adam.chlipala.net/papers/AtlPLDI24/AtlPLDI24.pdf#page=17) | A machine-checked lowering theorem reaches the target heap under typing and representation conditions. | A1 stops at mathematical local loops. Its contribution lies earlier, in which loops the surface program determines. |

The unifier itself is modest. Even idempotent most-general unifiers of
lists of equations have long had mechanized accounts, for example
[Kothari and Caldwell](https://arxiv.org/pdf/1012.4892). Once inherited
positions fix alignment, this grammar needs only equalities between
positive width variables and constants. The useful guarantee combines
the following facts.

* [`solve_spec`, `least_spec` and `order_independent`](../../lean/shape/Shape/Solve.lean)
  justify closing free representatives at one. Permuting uses preserves
  the least substitution. It need not preserve the order of returned
  results or the names of representatives.
* [`reconstruct` and `execution`](../../lean/shape/Shape/Program.lean)
  compare two routes. One clamps symbolic splits, collects constraints
  across uses and constructs fresh local plans. The other splices
  actual rows and [filters a Cartesian product of physical addresses](../../lean/shape/Shape/Contraction.lean).
  It needs no inferred loop labels. Both agree on rejection and on
  results for order-sensitive folds.
* [`end_to_end`](../../lean/shape/Shape/Data.lean) also resolves which
  input a shared name denotes. Equal shapes alone cannot distinguish
  distinct input arrays. The theorem starts with declarations, data and
  weights, with neither a width witness nor a projection map supplied.

## Limits and publication advice

State the language restriction on the first page. Literal and consumer
ranks are fixed. Positive widths can be shared. Identities repeat distinct
explicit names around one ellipsis. Each use contracts a pair of rows at
one outer position. There is no feeding contraction results into later
contractions here. A future client observes *already closed* metadata,
under a fixed substitution. Adding constraints before closing can
distinguish a free variable defaulted to 1 from a literal 1. Comparing
the metadata of stores also does not establish equality of their tensor
contents.

The strongest likely objection is that the test is an easy fact about
wildcards in a language designed to exhibit it. Answer with the two
successful reads, the scalar lower bound, and the source-to-execution
result for shared programs. Show why representing everything by explicit
names could solve the ambiguity but would change what programmers have
to supply. Treat the separate worklist bounds as supporting work.
Neither completeness for arbitrary row equations nor a proof of the
OCaml implementation's termination follows here.

**Search scope.** The search covered the web and arXiv's full-text index for
rank polymorphism and frame agreement, ellipsis expansion and axis
inference, named tensors, einsum semantics, verified contraction and
arbitrary-rank rewrite verification. The earlier survey and Yang and Shan's
related work led to further papers.
Separate searches for LIKE normalization, anchored XPath containment,
characteristic examples and separating systems tested the mathematical
ingredients outside array programming. The comparisons above use primary
texts, with the Refined Remora comparison limited to its conference
abstract. Preprints and documentation can change.
This targeted review does not establish priority over all work
on array agreement, pattern languages or test generation. Before
submission, compare the final theorem statements with any revised
versions and distinguish this work from OCANNL's own public report.
