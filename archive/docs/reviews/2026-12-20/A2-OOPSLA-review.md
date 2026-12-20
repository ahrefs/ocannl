# Referee report for OOPSLA 2027

## Which Winners Can Share a Bit? Optimal Direct Masks for Rounded Max-Plus Contractions

**Recommendation — Major Revision, leaning positive on the technical contribution. Confidence — 4/5.** I found no counterexample to the central theorems under the printed contracts. I would support publication if the paper made a stronger case for the importance of its completeness result and gave readers a way to check the link from compiled programs to that result. My reservation concerns the gap between what the paper can prove and what its most prominent experiment requires.

I used the [OOPSLA 2027 call and evaluation criteria](https://2027.splashcon.org/track/splashoopsla2027). Theoretical results qualify in their own right. A production compiler pass, GPU results and an extensive benchmark collection are unnecessary for a paper that earns its importance through a useful new principle of program analysis. The draft uses 17 main-text pages of the 23 allowed for an initial submission. There is room for a sharper theorem, a useful client of the analysis and a more informative account of its validation.

## Summary and case for the committee

The semantic question is unusually precise. A reduction chooses all occurrences tying for the maximum of a score computed from two operand reads. Each such occurrence routes a full incoming weight to both operand addresses. A direct layout assigns each occurrence to a fixed Boolean slot. Sharing is allowed, while decoding and input-dependent addressing are excluded. When can two occurrences always read the same value?

The surprise is the converse to an obvious safe optimization. Equality of the selected pair and the set of rival pairs suffices, with all rival-free events in a single class. For exact addition this can miss sharing. With nearest-even rounding one can make one address pair uniquely high and tie every other pair, including pairs sharing one endpoint. Another assignment reverses the pattern. These inputs recover the entire implication order. They also make a wrong Boolean mask observable in the two exact accumulated results, despite ambiguity of general matrices from their margins.

**Best argument for acceptance.** Figure 1 and Theorem 3.4 identify a numerical phenomenon with a clean compiler consequence. A standard argument for reusing a computation becomes a complete decision procedure, even when scores are correlated by shared reads. The separation between equality and implication is particularly attractive. The paper treats duplicates, ties, unchanged replay order, finite test alphabets and the scope of the lower bound carefully. I would defend the work on those grounds even if every measurement favored recomputation.

**Best argument against acceptance.** Once the two tables are given, the implication proof is very short. Packing equivalent predicates is routine. The key comes from familiar reasoning about contributing references, and the recognition that rounding makes this key necessary delivers no new positive rewrite over a compiler that conservatively uses that same key. The timed optimization drops a coordinate absent from both operands. One does not need this paper's analysis to do that. It is therefore important to show what a compiler can now *decide*, which silently wrong rewrite it can reject with a witness, or how broadly the new theorem applies. The draft hints at all three and develops none sufficiently.

I would favor revision over rejection because the ingredients for a substantial answer are already present in §§3–6 and the supplement.

## What I checked

- I read the complete PDF and inspected the anonymous proof project and process data independently of the development repository. From a fresh extraction, `lake check-build` and `lake build` succeeded with Lean 4.36.0. The build printed 77 axiom reports. I found only the standard `propext`, `Classical.choice` and `Quot.sound` in the reports and no proof holes or custom axioms in the supplied sources.
- I reconstructed the ten occurrence lists from the formulas in Table 2 and evaluated both probes at every distinct active pair using binary32 rounding of the exact small integer sums. The numbers of distinct signatures were **4, 4, 4, 12, 12, 10, 10, 12, 1, 8**, in table order. The left and right projections give the advertised successful and unsuccessful cases. This checks the mathematical fixtures. The ZIP does not let me check what the compiler actually emitted or what the analyzer recovered.
- Running `python3 data/summarize.py` reproduced Table 3, including the ranges and byte counts, from both 96-row files. I also grouped process medians by window, replica count and order. In **all 48 blocks** the medians satisfy `R < C < min(P,Q)`. That is convincing descriptive evidence for the implementations on these inputs. The files contain process summaries only. I could not rerun the kernels, validate the recorded checks or audit individual synchronized updates.

## Major concerns

### 1. Distinguish the value of a complete analysis from the value of an easy rewrite

**Pages 1–2, 6–8 and 13–15, especially lines 634–641 and 663–726.** The two parts of the evaluation answer different questions, as the authors acknowledge. The extra step needed is an experiment in which the *decision* depends on the new result. Three examples show the problem.

- In the timed family the address expressions literally omit the replica coordinate. The logical reduction by a factor of 16 follows immediately from invariant accesses. The interesting claim is that **no further direct reduction** is possible across columns. The experiment gives the former result top billing.
- Across the ten fixtures, ordinary grouping by neighborhood and selection with a singleton exception obtains exactly the same answer by construction. This is a sound baseline. There is no point measuring whether the theorem finds more classes to merge than that baseline. Its benefit is certifying the bound, explaining refusals and providing concrete counterexamples.
- The anti-diagonal case is better than a pure replica example because no single axis can be dropped. But the subscript can already be obtained by ordinary affine reuse. It is useful evidence of transfer only if an actual compiler choice follows from it.

**Requested revision.** Make a proposed layout the input to a compiler check. A success should produce a representative writer and a replay map or a verifiable certificate. A failure should return colliding occurrences and an executable separating input. Different rival sets give a peak at a pair in their symmetric difference. Equal nonempty rival sets with different selections give a pit at one selection. A mixed singleton collision is already covered by the rival difference. An out-of-bounds candidate needs a separate diagnostic.

Run this on one positive case with no removable axis and one adversarial case. For the latter I would use the tempting exact layout that drops the column offset under binary32 or the changing-rivals layout indexed by the selected pair. Show the **executed** wrong gate or wrong unit-weight scatter and the corrected version. Include an example where order or multiplicity changes between equal neighborhoods. Report occurrence count, number of distinct neighborhoods, capacity, candidate storage including maps, and analysis time for at least one scaled instance. A successful result could be a justified decision to recompute.

### 2. Make the connection to a real backward program convincing

**Pages 3–4, 9 and 17, equations (2)–(4).** Full credit to every tied occurrence is well specified. The paper is right to avoid interpreting this as an ordinary subgradient. What is missing is the client for whom the distinction from one winner, normalized ties and Boolean support affects the result. Readers of a tensor-compiler paper will reasonably ask how frequently this exact contract occurs. Saying that the testbed implements it establishes existence and leaves the motivation thin.

A short worked client could do more than extra timings. Consider a layered dynamic program that retains all locally optimal predecessor edges. Send unit mass back from a terminal state and add the entire accumulated count on every retained edge. By induction this counts optimal suffixes through the retained graph, including distinct parallel edges. A first-winner rule loses paths, normalization changes counts, and Boolean support loses multiplicity. Explain what each operand scatter records. For rounded scores, specify paths in the locally retained graph carefully. Global optimality of a path under repeated rounding is a separate question. Also state when the two arrays are independently variable at the analysis boundary. Upstream restrictions can turn the bound into a conservative allocation.

**Requested revision.** Give one concrete client or trace with a reason to keep both weighted results and show why a direct load is attractive for that client. Clarify that other tie conventions may reuse the gate-preserving result when using the same indicators plus extra information. Their observable lower bounds require their own arguments.

### 3. The evidence stops at the compiler boundary

**Pages 12–15 and 18, lines 571–575, 608–624 and 844–849.** The multiset join across backward readers and its independent comparison with forward triples are excellent ideas. They are also the most failure-prone unverified part of the paper. Neither the extracted streams, the join code, the host analyzer, the expected results nor the emitted code are present. Proofs about triples cannot establish that those triples describe a particular program.

A small anonymous package would suffice. For each fixture include the two backward reader streams with slot and cotangent addresses, the independently enumerated forward stream, the inputs, product-mask reads and expected arrays. Supply an executable join, inference and replay check. Include a negative control deleting one copy of a repeated tap, another breaking cotangent agreement, and a rejected candidate with its separating input. At least one example should use different reader orders. This is considerably more informative than a CSV containing final class counts.

For §8.2 provide the benchmark source or generated C and a minimal driver, with the compiler flags, thread count, scheduling and synchronization choices, and an explanation of which values are still materialized in R. If redistribution is infeasible, explain why and narrow the claims to what can be checked. The [CFP's data-availability section and FAQ](https://2027.splashcon.org/track/splashoopsla2027) request an artifact evaluation intention and an explanation for missing expected artifacts. Page 18 lists omissions and leaves the decision pending. State the actual plan. A full public compiler release is unnecessary for this request.

### 4. Interpret timing and validation at the right level

**Pages 14–15, Table 3.** The strongest control is the single-replica comparison. In the checked window P takes 59.8 μs and C takes 43.4 μs with identical mask and peak-pool bytes. C already saves about 27% of the time. The measured change includes specialized sum construction and validity handling. P versus Q tests process variability. It does not isolate the storage optimization. The paper acknowledges this and should maintain that restraint in the introduction and any talk.

If the authors want a performance claim about sharing itself, add a specialized unshared variant with C's sum expression and validity treatment, differing only in mask materialization and indexing, then compare it to C at each replication count. Show generated loop structure or dynamic counts of sums, comparisons, loads and writes. Otherwise keep §8.2 as a case study of the limits of the cost model and devote the space to the compiler check above.

The timed inputs have hidden symmetries. A faulty lookup using only column parity for the gate would pass because every even column has the same offset and every odd column has the same offset. Rows also repeat after 32 positions. Weights cycle through only three values. In an untimed validation run, permute and vary offsets to break parity, use rows with different tie patterns, and exercise one-hot or independently varied weights. Deliberately introducing the parity bug should make a control fail. A four-byte Boolean also makes the measured memory benefit representation-specific. Report the implied bit-packed size alongside the measured size if discussing portability, without extrapolating timings.

## Technical assessment of the proofs

**Pages 4–6.** The binary countermodels in Proposition 3.1 work even when the target selection is different. In the last case both pairs that could exceed the selected score are absent. In the rounded example the even-quotient choice flips between the two adjacent midpoints. The unbounded-exponent integer model suffices for these witnesses. Their representability in ordinary binary32 and preservation of the comparison tables are what transfer the result. Avoid any suggestion of a verified IEEE implementation. Theorem 3.4 uses the pit at the *target* selection and peaks at *target* rivals. This direction is correct. Equations (7)–(8) then follow, including the singleton and empty cases.

**Pages 8–10.** Lemma 5.1 and Theorem 5.2 respect the order of quantifiers, duplicate occurrences and the common bit used for both scatters. The proof establishes a statement about layouts. It does not require every correct scatter writer to return true gates on every off-probe input for an arbitrary comparator. The distinction at lines 436–440 is important. A useful intuitive proof for peaks is that every unmarked vertex has zero winning degree when the marked pair occurs. That leaves only copies of the marked pair, all forced by the remaining degrees. Apply the same argument to the complement at a pit. The general potential lemma earns its place through the stronger pointwise result.

**Pages 10–12, proof crosswalk.** The lower bound of Theorem 6.1 is for a common suite of observations, with no lower bound on symbolic analysis. The 2-by-3 table of Theorem 6.3 is correct, including the spacing change at the power of two. I found two small presentation gaps in Table 1.

- `ProbeBound.upper` constructs a length-`2m` list and proves `Complete` for **equality**. The implication claim is supported by `Incidence.tests_iff` on the indexed probes. Point to both or add a short wrapper theorem for the list formulation.
- `IncidenceBinary.checked_iff` expresses layout universality for a family of tests. The signature interpretation and the `3m` count require the elementary translation and address count in the paper. Point also to `binary_iff` and `binary_margins`. The latter quantifies over all assignments of the two levels. The sparse suite version follows by applying its separation argument on the selected inputs.

The Lean storage contract bounds slots only on active events, as intended. Distinct list positions can serve as identifiers when equal triples have different candidate bits. `IncidenceCapacity.capacity_eq` is a semantic counting result. The global canonical lists and the quadratic collision checker in Lean do not establish Figure 2's hash-table complexity. Section 7 is appropriately candid about this. The example in `RoundedReplica.lean` has 36 events and power-of-two weights. Identify which compiled example its comment refers to, since these are not the sizes or weights of §8.2.

## How to strengthen the theory, if that is the intended center of the paper

The following are proposed deductions, outside my assessment of what the submitted Lean project proves. I would prioritize the first one. It turns the contrast hypothesis into a classification of arithmetic semantics that a compiler could apply to a new score table.

### A sharper boundary for monotone scores

Assume totally ordered input domains, a totally ordered score and coordinatewise monotonicity. Quantify over **all finite projection programs** on independently assignable inputs. A subtable uses two increasing levels on each side. Different subtables may use different levels.

**Equality and direct storage.** The key in (6) is complete for gate equality on all such programs **if and only if a peak subtable exists**. One direction is essentially §6.2. A peak realizes conjunction, so the peak probes recover the rival set and the single-address lowering tests recover the selection when that set is nonempty. The same probes are separated, so the scatter lower bound follows too. This sufficiency uses only the peak comparisons.

For necessity, compare the selected 00 in the three-corner and four-corner outputs of Figure 1. Their keys differ and adding a rival can only turn a win into a loss. Completeness therefore requires an assignment with

```text
S10, S01 ≤ S00 < S11.
```

Monotonicity forces both coordinate increases and then forces equality among the first three scores. This is precisely a peak, as already observed in the proof of Theorem 6.3. Without a peak, merging these two gates always works, even for gate preservation. Thus (8) also fails as a universal minimum in that case.

**Implication.** Formula (5) is complete for all such programs if and only if there is a peak and there are subtables of both shapes below. Each table uses its own values satisfying `a < b ≤ c`.

```text
a c       a b
b c       c c
```

To force the first shape, require failure of the implication from 01 winning the full square to 00 winning against 10. This implication is absent in (5). A counterexample has `S01 ≥ S11` and `S01 ≥ S10 > S00`. Both coordinates must increase, hence `S01 = S11`. Transpose to force the other shape. The peak is necessary by the same three-corner argument.

Conversely, a missing target rival for equal selections is exposed by a peak. If the selections differ and the target has a rival, assign low levels to both target endpoints and high levels everywhere else. Every rival beats 00. Choose the first table to put a source at 01 on top, the second for 10, and either for 11. This disproves exactly the missing implications.

This distinction is strict even for **restricted rounded addition**. Let `M = 2^24`, take left levels `M−2, M` and right levels `0, 1, 5, 6`. Nearest-even binary32 sums minus M are

```text
−2  −1   4   4
 0   0   4   6
```

The last two columns form a peak. Columns one and three give the first shape and columns one and two give the second. No two columns form a pit. Consequently the current two-table contrast condition is stronger than needed even for full implication. Keep it as a clean sufficient condition for arbitrary reflexive comparisons and the simple `2m` suite. The new boundary would explain exactly what equality, implication and direct layout need for monotone scores. The abstract's “must tie” should clearly refer to the definition of the probes.

### Two short connections to actual numerical programs

1. **Exact margins for unit inputs suffice.** In a zero-initialized binary32 scatter adding gated weights, if each output has at most `2^24` incident occurrences at each left and each right vertex, every partial sum under a unit cotangent is an exactly representable integer. The bound must cover the candidate mask as well as the true one, so count all occurrences. The necessity argument then applies to a contract demanding matching binary32 results on every cotangent, including those unit inputs. Equal gates preserve arbitrary weights when the same updates and order are replayed. State the arithmetic assumptions explicitly, including no changed intermediate precision or divergent scoring between passes. This connects Theorem 5.2 to §8 without proving arbitrary floating-point accumulation exact.
2. **Pointwise forcing extends past transformed sums.** For one output, sort distinct active left values by rank `i` starting at zero. For each right address `b`, let `t_b` be the first rank whose score with that right value reaches or exceeds the output maximum, or the number of ranks if none does. Monotonicity in the left input suffices. On present edges the winners are exactly those with `i ≥ t_b`. Potentials `2i` and `1−2t_b` separate them, even with holes and duplicate edges. This gives the pointwise result for a broader class of ordered scores.

Neither extension is a correction to a false theorem.

## Prior work and originality

I checked the most relevant claims against primary sources. The draft generally gives fair credit. The response to an originality objection should be more explicit about how much of the *positive* optimization the predecessors already provide.

- [Liu and Stoller, Examples 4.3–4.4](https://www3.cs.stonybrook.edu/~stoller/papers/TR477.pdf#page=10) really do group by contributing set and derive an auxiliary subscript `i+k`. [Rajopadhye](https://acohen.gitlabpages.inria.fr/impact/impact2021/papers/IMPACT_2021_paper_4.pdf) addresses affine reuse in reductions. Neither result establishes necessity of the selected-pair and rival-set key for these rounded Boolean predicates.
- [StructTensor, §6](https://arxiv.org/pdf/2211.10482) presents unique sets, redundancy maps and sound inference. [DASTAC](https://doi.org/10.1145/3720506) goes on to compression and parallel code generation. Figure 2 fits this tradition. Describe the new result as a complete inference rule for one operator under explicit hypotheses. Avoid claiming general advances in physical compression or schedule generation.
- [Ohsugi and Hibi, Lemma 1.4(iv)–(v)](https://arxiv.org/pdf/0804.4287#page=2) supports the bipartite four-cycle explanation. [Jukna, Lemma 3](https://arxiv.org/pdf/1406.3065#page=5) uses binary assignments to expose differences of multilinear max-plus expressions. The distinction between equality of forward values and equality of selected winning predicates is substantive. Figure 1 earns its prominent place.
- [Kuba and Herman, Theorem 1.6](https://tovabbkepzes.unideb.hu/pluginfile.php/100100/mod_resource/content/3/Discrete%2BTomography-23-54.pdf#page=15) gives the uniqueness and additivity connection. [Kuba, §3](https://acta.bibl.u-szeged.hu/12542/1/cybernetica_012_numb_001_057-070.pdf#page=4) discusses prescribed entries and switching chains. The new step is to use a complete family of program inputs on which the masks are forced. The underlying separation argument should remain credited to tomography.
- [Liu et al., Appendix C, especially (C.4)](https://arxiv.org/pdf/2205.03718#page=29) propagate Boolean support in tropical tensor contraction. [Boustany, Definition 6](https://arxiv.org/pdf/2401.02736#page=6) distinguishes first and averaged active indices. [MONeT, Appendix C](https://openreview.net/pdf?id=bnY0jm4l59) includes an eight-bit MaxPool intermediate. These are close enough to warrant a small example comparing their observations with equation (2). They do not themselves justify full, unnormalized multiplicity in the proposed client.
- The 2026 [Aldridge, Johnson and Scarlett edition](https://research-information.bris.ac.uk/ws/portalfiles/portal/487999618/1902.06002v4_1_.pdf) is real. Group testing provides an analogy for a fixed selection. Realizability with shared inputs is the crucial extra restriction here.

I did not find an earlier statement of the rounded implication theorem or its scatter-only consequence in these sources. This targeted search leaves open the possibility of other precedents.

## Smaller issues and response questions

- **Page 3, lines 107–123.** State whether binary32 comparisons equate signed zeros and exclude NaNs, and what restrictions apply to overflow or reassociated expressions. A sentence stating the assumptions for instantiating the abstract comparator would suffice.
- **Page 7, lines 315–321.** Dense output indexing costs space in the output domain unless that domain has size linear in active occurrences or the implementation initializes lazily. Qualify the linear space bound for sparse activity. Say whether hashing a long common prefix of a neighborhood list inspects the entire key in the OCaml implementation.
- **Page 8, lines 364–377.** With repeated tap identifiers, use a dense number per distinct tap identifier, keeping all original occurrences in replay. Distinguish this from numbering tap positions.
- **Page 14, lines 656–660.** All-ones is an insufficient single observation. In exact unbounded integers a carefully chosen single cotangent can encode every margin. Number outputs from zero and use `z_c = B^c` with `B` larger than the largest fiber size. Base-B digits recover the separate counts. This does not undermine (4), and its cost in bit width makes unit cotangents preferable in practice.
- **Page 15, lines 709–714.** Do the untimed checks also compare the materialized forward result and mask contents, or only the two backward arrays and the existence of a buffer? The latter are all the text currently establishes for the timed family.

The questions that would most affect my recommendation are these.

1. Which real consumer requires all tied occurrences to receive full weight, and where does the independent-input contract hold for it?
2. Can the authors show a compiler decision that depends on completeness, including a rejected smaller candidate with a separating execution?
3. Can reviewers replay the extraction and independent validation without access to the whole compiler? What evidence establishes which comparisons and temporaries R actually executes?
4. Are the authors willing to make the arithmetic boundary the central result, distinguishing the weaker requirements for equality from those for implication?

## Ranked revision plan

| Priority | Change | What would satisfy me |
|---|---|---|
| 1 — essential | Establish why this contract and decision matter | One credible weighted all-ties client, one nontrivial accepted map and one failed rewrite with a checkable witness and observable error |
| 2 — essential | Make the compiler evidence auditable | Anonymous stream-level fixtures and executable checks, including multiplicity and order controls, plus sufficient implementation evidence for the retained CPU claims |
| 3 — strongest theoretical improvement | Classify monotone score tables | State the quantifiers and prove both directions, give a strict separation and map the new statements to Lean or mark the additional paper proofs explicitly |
| 4 — conditional | Isolate the performance effect | Add the matched specialized baseline if claiming a speed benefit from sharing itself. Otherwise retain the restrained case-study interpretation |
| 5 — optional | Connect exact proofs to realistic arithmetic | Include the unit-cotangent binary32 corollary, rank-based separation or both, and repair the proof crosswalk |

I would spend the extra pages first on the new decision and the boundaries of the theorem. More replica counts on the same synthetic family would have little effect on my vote.
