# A2 · What must a backward pass remember about a maximum?

Literature and novelty assessment for
[the A2 research question](https://github.com/ahrefs/ocannl/issues/2977), 20 December 2026. The
[formalization and experiments](../../lean/adjoint/README.md) give the local definitions and
measurements.

**Lead with a change in the laws of safe sharing under rounding.** In an exact max-plus contraction, a
competitor can be logically redundant even when its address pair is new. Rounding can make that same
competitor decisive. For a class of comparisons that includes a model of rounded addition, one can
recover *every* nonconstant winning predicate from the incidences of the input addresses, prove the
converse with small separating inputs, and obtain the same minimum direct storage even if the observer
sees only the two accumulated backward results.

The most serious priority objections come from compiler work on equal contributing sets, graph theory
on edge polytopes, and discrete tomography. Each explains a substantial part of this story. The link
between these results and the effect of rounding on the exact sharing criterion is the strongest
candidate for a distinct contribution.

## One example that separates the claims

An active occurrence reads a pair of addresses and belongs to one output. It wins if its score is at
least every score for that output. **Every tie wins.** Consider two outputs, both with a distinguished
occurrence at `(a,b)`. The first compares it to `(i,b)` and `(a,j)`. The second adds `(i,j)`. Assume
distinct rows and distinct columns.

* With exact scores `x[u] + y[v]`, beating or tying the two cross terms gives `x[a] ≥ x[i]` and
  `y[b] ≥ y[j]`. Adding the inequalities proves the last comparison. Both occurrences may share a bit
  for all inputs.
* Let `H = 2²³`, set `x[a] = y[b] = H` and `x[i] = y[j] = H+1`. With 24 significant binary digits and
  nearest-even rounding, the scores are `2H`, `2H`, `2H` and `2H+2`. The first gate wins and the second
  loses. All inputs and rounded outputs lie within the normal binary32 range.

Thus an optimizer identifying identical sets of participating pairs misses valid exact-arithmetic
sharing. Applying the cancellation rule blindly to rounded scores is unsound. Both facts matter even if
every address calculation and every actual store is implemented perfectly.

### How much of the exact result is already known?

Associate each participating pair `(i,j)` with the vertex `eᵢ + fⱼ` of the edge polytope of the
bipartite incidence graph. A linear objective `(x,y)` scores these vertices. The selected pair wins on
its (closed) normal cone, the set of objectives maximized there. Testing incident edges suffices for
optimality. [Ohsugi and Hibi, Lemma 1.4(iv–v)](https://arxiv.org/pdf/0804.4287#page=2) characterize
adjacency. In a simple bipartite graph, pairs sharing an endpoint are adjacent. Two disjoint pairs are
adjacent exactly when they do not sit opposite one another on a four-cycle. This accounts for the
missing comparison in the example. One can add a proposed rival to the graph to ask whether its
comparison is redundant.

This is a strong mathematical precedent for the corner rule.
[The exact implication procedure](../../lean/adjoint/Adjoint/Tropical.lean) also compares gates with
different selections, cancels common coordinates and supplies binary counterexamples to failed
implications. Binary separating assignments themselves have precedent.
[Jukna, Lemma 11 and its proof](https://web.vu.lt/mif/s.jukna/ftp/tropical-manuscript.pdf#page=8)
detects missing maximal multilinear monomials in max-plus polynomials by setting just the chosen
variables to one. Distinguish equality of the **maximum value** from equality of the **predicate that
one term attains it**. In the example above the two exact maxima can differ while the selected
predicates agree. For instance, give the distinguished row and column zero and the other two one.

## What the rounded result adds

For an occurrence selecting pair `p`, let `R` be the **set** of other distinct pairs at the same
output. Duplicates disappear from the comparison while remaining in the accumulation. The winning
predicate is a conjunction of comparisons. Reflexivity removes self-comparisons. Associativity,
commutativity and idempotence of conjunction justify the set representation. That gives a simple sound
analysis. Why should it be *complete* when the scores share operands?

[Incidence.lean](../../lean/adjoint/Adjoint/Incidence.lean) asks for two small comparison tables. For
the rounded instance, mark one row and one column with `H+1`. With all other inputs at `H`, only the
marked pair is high. With the background at `H+2`, only that pair is low. The halfway sums `2H+1` and
`2H+3` round in opposite directions, a standard feature of
[nearest-even rounding, Goldberg §D.3.5](https://docs.oracle.com/cd/E19422-01/819-3693/ncg_goldberg.html).
The first probe detects membership in the rival set. The second identifies the selected pair whenever
there is a rival.

Consequently gate 1 implies gate 2 on every input iff gate 2 has no rivals, or the selections agree and
`R₂ ⊆ R₁`. For equality the key is `(p,R)`, with a single constant key for every empty rival set. This
works across different outputs and arbitrary finite lists of active occurrences. The argument needs
independent assignment of the two arrays and their distinct addresses. Its completeness can fail with
aliased operands, range restrictions or an arithmetic rule lacking the separating tables. The Lean
rounding instance works on integer sums with unbounded exponents. NaNs, exceptional values and a proof
of backend floating-point behavior are outside it.

### How many probes, and which values?

[IncidenceBinary.lean](../../lean/adjoint/Adjoint/IncidenceBinary.lean) sharpens the test for
*sharing*. With only `H` and `H+1`, scores follow the Boolean AND table up to order. Isolate each
active pair as a peak, then lower each single active address against a high background. This uses at
most `P + L + R` tests for `P` distinct pairs, `L` left and `R` right addresses. These tests decide
layout safety. A classical precedent for reduction to two values is
[Goodstein’s theorem as stated by Couceiro and Marichal, Lemma 2 and (8)](https://arxiv.org/pdf/0901.4888#page=3).
It applies to lattice polynomials. The winning bit can *decrease* when a rival input increases, so the
lattice-polynomial result does not directly give this test.

[IncidenceSharp.lean](../../lean/adjoint/Adjoint/IncidenceSharp.lean) gives a useful separation. On one
four-output assignment, **every fixed monotone two-by-two score table** admits a false one-way
implication relative to the full rounding model. The table needed to distinguish the three-corner and
four-corner predicates above must collapse its bottom three entries. It then misses a different
implication failure between selections with one common rival. A fixed two-by-three table suffices
universally. The restriction to one common table for all addresses and tests matters.

The two-probe construction costs at most `2P` inputs. The
[lower-bound family](../../lean/adjoint/Adjoint/ProbeBound.lean) needs at least `P−1` even for equality
by a common suite of gate evaluations. Fix a selection, include all rivals in one output, and omit each
rival in turn in the others. A probe distinguishes the full set from an omission only when the omitted
rival alone beats the selection. This is a familiar separability argument from
[nonadaptive group testing, Aldridge, Johnson and Scarlett, definitions 1.9–1.11](https://arxiv.org/pdf/1902.06002#page=23).
A probe reports a loss exactly when the rival set intersects the set of pairs beating the selection.
The application here realizes the separating tests despite shared operands. The lower bound concerns
the number of test inputs in this observation model. It places no lower bound on the runtime of a
symbolic analysis using the addresses directly.

Compare [TASO §2.2](https://theory.stanford.edu/~aiken/publications/papers/sosp19.pdf#page=4), where
integer fingerprints and randomized floating-point tests screen candidate graph substitutions. Here the
choice of inputs carries a proof of completeness for a specified class of predicates.

## The storage lower bound and its closest precedents

Assign each active occurrence a slot before seeing the data. A slot contains one Boolean, used directly
by both backward scatters, with contents allowed to depend on the inputs. With unrestricted slot
addressing, the minimum number of cells is

```
sum of |S| over distinct output neighborhoods S of size at least two
+ one if any singleton neighborhood occurs, zero otherwise.
```

A neighborhood is the set of distinct participating address pairs. Each nontrivial key recovers its
neighborhood by adjoining the selected pair to its rivals. The
[count](../../lean/adjoint/Adjoint/IncidenceCapacity.lean) follows by counting equivalence classes once
the key is exact. An empty event list needs zero cells. A lower bound on bits in a general encoding, or
on memory in a running program, would be a different result.

| Prior work | What a reviewer could reasonably count as known |
| --- | --- |
| [Liu and Stoller, *Loop optimization for aggregate array computations*, Examples 4.3–4.4](https://www3.cs.stonybrook.edu/~stoller/papers/TR477.pdf#page=10) | Equal contributing sets justify canonical subscripts for auxiliary arrays. The report even derives an `i+k` subscript. A2's anti-diagonal example is a particularly close replication of this idea. |
| [Briggs, Cooper and Simpson, *Value Numbering*, pp. 1–2](https://www.cs.tufts.edu/~nr/cs257/archive/keith-cooper/value-numbering.pdf) and [Rajopadhye, *Simplifying Dependent Reductions*, p. 2](https://acohen.gitlabpages.inria.fr/impact/impact2021/papers/IMPACT_2021_paper_4.pdf#page=2) | Expression equivalence classes and reuse along null spaces of affine access maps explain much of the easy sharing. Identical reads of the selected pair alone do not imply identical winning predicates. |
| [StructTensor, §§3 and 5.1, especially “Sound Reasoning”](https://www.pure.ed.ac.uk/ws/portalfiles/portal/459636902/GhorbaniEtalACMPL2023CompilingStructuredTensorAlgebra.pdf#page=13) and [DASTAC, §§2–3](https://www.pure.ed.ac.uk/ws/files/590068632/GhorbaniEtalACMProgramLang9CompressedandParallelizedStructuredTensorAlgebra.pdf#page=4) | Unique sets, redundancy maps, structure propagation and compiled compressed layouts are established. A2 supplies a complete inference rule for one particular predicate family. The rule could inform such a representation. General layout generation is already further developed in this work. |
| [Darte, Schreiber and Villard, *Lattice-Based Memory Allocation*, §2.2](https://perso.ens-lyon.fr/gilles.villard/BIBLIOGRAPHIE/PDF/DarteSchreiberVillard.pdf#page=3) | Storage maps that avoid conflicts under a schedule have their own optimality results. A2 can merge equal values while simultaneously live. It leaves physical addressing, conflicting writes and lifetime reuse to the compiler. |

### What if the caller only sees the two sums?

A one-hot output cotangent exposes the row and column counts of the winning occurrences at that output.
Generally those margins lose information. Swapping the two diagonals of a two-by-two permutation matrix
preserves all margins. The special structure of winners matters.

[Discrete tomography, Kuba and Herman, Theorem 1.6 and equations (1.21–1.22)](https://tovabbkepzes.unideb.hu/pluginfile.php/100100/mod_resource/content/3/Discrete%2BTomography-23-54.pdf#page=15)
gives an explicit antecedent. A binary matrix is uniquely determined by its margins iff its entries are
cut out by a threshold on the sum of row and column potentials. Such matrices have the familiar Ferrers
form after sorting rows and columns.
[Kuba, Theorem 3.1](https://acta.bibl.u-szeged.hu/12542/1/cybernetica_012_numb_001_057-070.pdf#page=5)
treats prescribed entries via switching chains.

The weighted-sum proof extends directly to active occurrences with holes and multiplicities. Choose
potentials whose sum is strictly positive on winners and strictly negative on losers. The true mask
uniquely maximizes the total selected weight. Matching both margins fixes that total.
[Margins.lean](../../lean/adjoint/Adjoint/Margins.lean) uses this argument on the separating probes. It
also proves separation for a nondecreasing transformation of an integer sum, by thresholding the
untransformed sums at the least winning sum. The distinctive conclusion is that **the same layout lower
bound survives observing only both integer scatters**, even if the candidate can fill its slots with
arbitrary Booleans for each input. It must use the same bits for each cotangent and for both sides. The
converse does not follow here for floating-point accumulation, one observed side, or a single fixed
cotangent.

## Backward semantics and competing ways to store less

* **Transposition and accumulation.**
  [Bernstein et al., Fig. 3 and §5.4](https://arxiv.org/pdf/2008.11256#page=12) give tensor indicator
  expressions and tensor SSA. [Dex, pp. 15–16](https://arxiv.org/pdf/2104.05372#page=15) transposes
  repeated reads to additive accumulation.
  [Differentiable Halide §4.2.1](https://people.csail.mit.edu/tzumao/gradient_halide/gradient_halide.pdf#page=5)
  treats scatter-to-gather conversion. Use A2's bilinear identity as supporting machinery. Once the
  bits agree, replay of the same ordered stream is straightforward, including repeated taps.
* **Tropical masks.** [Liu, Wang and Zhang §IV](https://arxiv.org/pdf/2008.06888#page=3) already
  differentiate tropical contractions and discuss checkpointing.
  [Liu et al., Appendix C, equations C.1–C.4](https://arxiv.org/pdf/2205.03718#page=29) backpropagate
  Boolean support masks over cached tensors to enumerate optimal configurations.
  [Roa-Villescas et al., Theorem II.2](https://arxiv.org/pdf/2405.14060#page=7) use Boolean masks in
  most-probable-explanation inference. Knowing that a tensor element participates somewhere loses which
  occurrences contribute with which incoming weights. In overlapping width-two windows on `[3,2,1]`,
  the middle element loses then wins. Replaying its win twice with incoming weights 7 and 11 gives 18
  instead of 11.
* **Tie policy.** [Boustany §2.4, definitions 4–6](https://arxiv.org/pdf/2401.02736#page=5)
  distinguishes selecting one maximum from averaging tied maxima and studies the numerical
  consequences. A2 passes the full cotangent to every tied occurrence. At a tie between two independent
  arguments this gives `(1,1)` for unit cotangent, outside the convex hull of `(1,0)` and `(0,1)`. Say
  “preserves the specified backward rule.” Claiming a Clarke subgradient or the derivative of rounded
  arithmetic would be incorrect.
* **Saved data and recomputation.**
  [Gist, Fig. 4 and §IV-A](https://www.microsoft.com/en-us/research/uploads/prod/2018/04/fiddle-gist-isca18.pdf#page=4)
  uses one-bit ReLU state in a pooling context.
  [MONeT, Appendix D](https://www.cs.utexas.edu/~vijay/papers/iclr21-monet.pdf#page=14) offers an
  output-shaped eight-bit MaxPool index tensor and jointly schedules checkpointing and operator
  choices. A single index cannot reproduce every tied winner. A bitset decoder or a recomputed
  comparison can fall outside the direct-cell model.
  [Checkmate §4.7](https://arxiv.org/pdf/1910.02653#page=6) and
  [Moses on Enzyme, p. 205](https://c.wsmoses.com/theses/Supercharging%20Programming%20through%20Compiler%20Technology.pdf#page=205)
  address scheduling and caching dependencies. [Peng et al., abstract](https://doi.org/10.1145/3763125)
  analyze whether instructions contribute to the derivatives of interest. A2 asks which still-needed
  predicate values must agree before deciding how to realize them.

## What would make the paper convincing?

1. Report a precision comparison with identical selected addresses, syntactically repeated dimensions,
   and canonical sets of contributing pairs. Include the four-cycle with and without rounding. On
   rounded nontrivial neighborhoods the canonical-set baseline should match A2. The theorem explains
   why that simple baseline cannot be improved within the model. Treat the
   [anti-diagonal, repeated-tap, constant and rival controls](../../test/operations/gate_layouts.ml) as
   evidence of scope. Separate replay on extracted traces from executing a compiler-generated
   compressed layout.
2. Retain recomputation as a serious alternative. In the
   [replicated CPU study](../../lean/adjoint/README.md#measuring-saved-masks-and-recomputation-on-the-cpu)
   it wins at every tested size. One replica already changes time at equal mask capacity. Distinguish
   logical cells, actual representation, address-map overhead, pool peak and synchronized execution
   time. A broader systems claim needs automatic selection and costs across additional operations. This
   remains open.
3. State the storage interface prominently. Even a constant gate costs a cell here. As a deduction on
   paper, allow each event to return a literal or decode one Boolean slot with a fixed function.
   Literals remove the constant cost. On a nonconstant gate the decoder must be identity or negation.
   Uniform inputs make all gates true together, ruling
   out complementary pairs. Such decoders therefore cannot merge distinct nonconstant classes. This
   reasoning does not extend to multiple reads, event-dependent arithmetic on wider cells or
   rematerialization.

## Search scope and uncertainty

I searched the web and arXiv across tensor AD and tropical backpropagation, MaxPool tie policies and
stored indices, activity analysis and rematerialization, equivalent array subscripts, structured tensor
compression, max-plus circuit equivalence, bipartite edge polytopes, lattice polynomials, separating
tests and binary matrix reconstruction. I followed the tropical mask derivation back from Theorem II.2
to Appendix C and checked the adjacency and additivity arguments against the cited texts. The Peng
comparison uses the authors' abstract. I found no exact antecedent among these sources for deriving a
complete rounded implication criterion from address incidence and proving the corresponding direct-cell
minimum under observation of both scatters. This is a bounded search. It does not establish priority
across all work on compiler value analysis, semiring optimization or floating-point verification.
