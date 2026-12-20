# A0 · Global shape inference with row variables

**Independent mathematical review, 20 December 2026**
OCANNL `8c45729dc9999403ba029132654748adb94063a9` · [A0 tracking issue](https://github.com/ahrefs/ocannl/issues/2983)

**Recommendation for ICFP — reject in its current form, pursue a substantially revised paper.** High confidence in the local counterexamples and the two tested implementation paths. Moderate confidence in the scope of the repair across the whole solver. I have no general divergence witness and make no implementation-wide verdict on termination or execution safety.

I treat the technical report (TR, `docs/ocannl-formal-core-technical-report.latex`), the workshop manuscript (WA, `docs/ocannl_workshop_article_human.md`) and `docs/shape-constraint-generation.md` as unpublished sources. Line references use that revision. My assessment concerns the solver, including its interface to shape generation and projection. I used the source, existing tests, a clean Lean build and additional OCaml probes in a temporary source archive.

The strongest result to develop is a precise account of **what a solver may forget when one inferred row has several uses**. The distinction between flat matching and insertion at a declared marker is real, observable and mathematically productive. It changes which substitutions, propagated inequalities and compressed bounds are valid. A proof can explain both needless rejection and premature acceptance. The current preservation argument fails at exactly this boundary.

| Claim | Assessment | Priority |
|---|---|---|
| TR §§1–2, dimension and marked-row orders, two-sorted order, exact-axis forwarding | Sound on the stated domains | Retain |
| TR 4.5 and 5.1, exact steps and sound restriction through policy | False with flat binding equations. Deficit growth also commits placement | Blocking |
| TR 4.7, 5.4a, 5.5, 5.5a, 6.2a | Valuable, with distinct rank-only hypotheses | Retain with clear boundaries |
| TR 5.3–5.4 for a whole solver | Credible for a narrower transition system. Progress and scheduling underdefined | Major |
| TR 5.7 and 6.4 | Useful residual witness. Transfer needs every placement and branch commitment | Major |
| TR 5.8–5.10 | Decision and symbolic generality claims fail independently | Blocking |
| TR 6.2 | Repairable conditional soundness and termination. No proof for the deployed pipeline | Major |
| TR §10 and WA's order-independence claim | Material discrepancies, including an impossible store accepted by Stage1 | Blocking for implementation claims |

I write `⊤` for the claim-free broadcast unit, `◇` for a closed insertion point and `⟨x⟩` for a row hole. Numerals denote ordinary atoms of one basis. In `C ≼ U` the flat result C must be at least as long as U. U inserts ⊤ at its marker until ranks match, then every result dimension must be below the corresponding operand dimension. An atom lies below itself and ⊤. Only ⊤ lies above two distinct atoms.

## 1. A new failure of bound compression

Consider a single variable v with two closed results and a late flat pin.

```text
A = [2,3,9]◇       A ≼ v
B = [2,3]◇         B ≼ v
                    v ≈ ◇[3]
```

**There is no solution.** The pin allows exactly two placements. At the leading placement A would have to start with 3. At the trailing placement A would have to end with 3. It starts with 2 and ends with 9. This example needs no inference about unnamed bases, zero, arithmetic, periodic words or an unbounded rank. The rank abstraction is satisfiable.

Stage1 returns `v = ◇[3]` with zero pending jobs. Replaying A and B directly at this solution rejects it. The relevant path in `tensor/row.ml` stores a first bound (6002–6007), takes independent flank minima on a merge (6143–6168), updates the single stored row and conditionally retains comparisons (6170–6187). The equal literal prefix triggers neither hold flag. On binding, lines 5124–5133 re-emit the stored bound. The merge has kept B alone. B ends in 3.

This is a different failure from opposite splits losing rank (#2981) or forwarding along a chain rejecting a valid placement (#2982). **Both result markers here are on the same side. The merged rank is exact.** Comparing only rank or testing only opposite splits misses the error.

| Stage1 input schedule | Observed outcome |
|---|---|
| A, B, pin | Accepted, replay failed |
| B, A, pin | Accepted, replay failed |
| A and B in one call, pin in a second call | Accepted, replay failed |
| Pin, A, B | Rejected |
| A, pin, omitting B | Rejected |
| A, B, leading pin `[3]◇` | Rejected |
| Replace 9 by 3, A, B, trailing pin | Accepted, replay passed |

The abstract set of caps in WA §4 does retain both constraints. This example refutes the equivalence of that set with the implementation's compressed store. The formal problem with TR 5.1 below persists even if the store retains every cap.

### Public API boundary

Reverse the rows. Let an open range leaf W be constrained to the output of the identity spec `i,..r.. => i,..r..` on a literal vector of width 3. Register this equality first, then two ReLUs consuming W with output dimensions `[9,3,2]` and `[3,2]`. The first ReLU is impossible at either placement of the operand. In `tensor/shape.ml`, `infer_equal` prepends the equations (2765–2784), eager registration handles the current operation (4250–4265), and closure reprocesses the active list (4569–4594).

The probe reached the publication hook at line 4600 with W leading and no trailing axes. **The public call to `Shape.to_dims` rejected the program** with a dimension comparison mismatch during local projection derivation (4602–4605, see also 3690–3700). Closure had provisionally accepted the global shapes. The session had yet to commit. Moving the pin last or removing the shorter ReLU rejects before the hook. Replacing 9 with 3 reaches the hook and succeeds. A separate variant with captured output rows and three `Shape.set_equal` calls rejected the incompatible case at all six pin orders.

This is evidence against a soundness theorem for the intermediate global solution. It gives no evidence of execution with invalid addresses or an incorrect numerical result. A local projection recheck caught this example. General protection would require a coverage proof for every original constraint, including user-supplied constraints absent from any one operation.

## 2. A precise replacement for closed caps

Here is a proposed theorem for A0. For a finite **nonempty** family of ground results with flat words $C_j$, consider the set of all common marked operands $U=u\diamond v$. Write $n_j=|C_j|$ and define, at zero-based positions,

$$
m=\min_j n_j,\qquad
P_i=\bigvee_j C_j[i],\qquad
S_i=\bigvee_j C_j[n_j-1-i]\quad (0\le i<m).
$$

**Exact summary.** All comparisons $C_j\preceq U$ hold if and only if

$$
|u|+|v|\le m,\quad
P_i\sqsubseteq u[i]\ (i<|u|),\quad
S_i\sqsubseteq v[|v|-1-i]\ (i<|v|).
$$

**Proof.** The length condition exactly states that every expansion is possible. For a particular result, the explicit left axes compare from the left and the right axes from the right. The gap imposes no conditions. Conjoining the inequalities at a fixed offset is equivalent to comparing the join to that operand dimension. These steps reverse. This also covers empty flanks and $m=0$. The summary merges by taking the smaller rank limit, truncating both pairs of arrays to that limit and joining corresponding entries. Thus merging is associative, commutative and idempotent.

**Canonicity and the single-cap criterion.** The largest feasible operand rank is m, witnessed by m tops. At any offset $i<m$, use an all-leading operand of rank m with all positions top except position i. The acceptable test values form exactly the principal upper set of $P_i$, which determines $P_i$ by antisymmetry. All-trailing tests recover $S_i$ in reverse position order. Hence two summaries represent the same common operands exactly when they coincide. A single ordinary ground result cap represents the conjunction **if and only if**

$$
P_i=S_{m-1-i} \quad\text{for every } i<m.
$$

Necessity follows because one result of rank m has those identical entries. For sufficiency take the flat word P with any marker. In §1, $P=[2,3]$ and $S=[\top,\top]$. The two rank-two tests `[⊤,3]◇` and `◇[⊤,3]` give different verdicts. Any single result of rank two answers them identically. Even the best choice of a marker on the merged result cannot fix the loss.

This is a semantic distinction over all marked operands, including explicit tops. The summary applies after extracting the result residue for a bare operand variable, with the explicit comparisons kept separately. For unresolved ranks or symbolic axes, retain the original comparisons until an exact symbolic treatment is proved. The summary still needs a separate policy for choosing an operand. It gives a compact specification for that decision and a reference oracle for testing it.

## 3. Binding requires marked identity

TR 2.3–2.11 is a good algebra for marked rows. TR 2.12 then uses a different comparison, rigidifying the result only. As TR 2.13 observes, `[2,9] ≼ [2]◇ ≼ ◇[2]` does not imply the direct comparison. There are two independent consequences.

* An equality of flat words cannot justify substitution into operand position. This is true even when the equality itself is indispensable for template matching.
* An adjacency between row variables cannot license arbitrary forwarding of row caps. The dimension rule DI-adj remains valid by transitivity. The analogous row step at `tensor/row.ml` 5861–5866, 5923 and 5998–6007 needs extra hypotheses. `Shape/Forward.lean` 18–49 proves the exact-literal prefix/suffix criterion for all incoming consumers. Its `cap_iff` and `lost` at 52–60 concern rank loss. Section 2 above concerns full operand languages.

### TR 5.1 fails even in its one-way direction

TR lines 994–1000 choose flat equations for the substitution component. Start with

```text
ρ ≈ [2]◇            [2,9] ≼ ρ
```

RE-open-closed takes `ρ ↦ [2]◇`. Substituting in the pending comparison makes it true. Afterward the valuation `ρ = ◇[2]` satisfies both the flat binding equation and the substituted comparison. Its restriction to the old variable fails the original comparison. No fresh variables are involved. This refutes “every new solution is an old solution” at lines 1013–1014. Reconstructing ρ from the substitution repairs this example. It changes the theorem's denotation.

For an explicit repair let the meaning of a configuration be the ground valuations satisfying pending, parked and stored constraints, and satisfying

$$
\gamma(x)=\llbracket\sigma(x)\rrbracket_\gamma\qquad (x\in\operatorname{dom}\sigma)
$$

by **marked identity** at row sort. Keep flat equality in source constraints. Normalize occurrences through the substitution and prove substitution commutes with evaluation, including the two insertion flanks. Define a policy event as a predicate on valuations at the instant of commitment. Include fresh witnesses in its scope. For each transition prove

$$
\pi_{V}\,\mathcal M(C')=\{\gamma\in\mathcal M(C)\mid P_{\rm step}(\gamma)\}
$$

where $V$ is the old variable set, $P$ is true for exact steps, and any hidden witnesses of $P$ are existentially bound. For example, matching a closed word with inherited placement requires the old row to have that split. For actual decisions that introduce correlated fresh choices, thread witnesses through the trace and project once at the end. A factual failure proves emptiness of the current branch. To infer original unsatisfiability one must cover all unexamined branches or have made only exact moves.

### RI-deficit needs a placement event too

TR 4.5 lines 892–897 infers a unique marked decomposition from a total length. WA §4 makes the template explicit. For `ρ ≼ [2]◇`, a prefix exposure binds `ρ ↦ [α]⟨f⟩`. The valid old assignment `ρ = ◇[2]` has no leading axis. Under marked identity it has no extension. Under flat binding equations the original substitution problem returns. Add `[9,2] ≼ ρ` to see an actual lost solution. A prefix exposure forces α to 2, while every admissible second comparison with that prefix requires 9 below 2. The original trailing assignment satisfies both constraints. Suffix exposure has the symmetric counterexample.

The exact decomposition condition is that the two flank lengths separately cover the requested prefix and suffix. One can branch over splits of the deficit, or classify the selected split as policy. Every sufficiently long marked row admits at least one split of the required total, so the union is exact if each branch retains its original comparison. The queued template equality of the OCaml code (5924–5977) should be distinguished from the immediate binding in WA.

### Missing cases and smaller proof errors

* TR 4.4 lacks an explicit residual rule for `[2]⟨x⟩ ≼ ◇[3]`. The total deficit is zero. The empty x fails and `x = [3]◇` succeeds. Comparing just exposed overlaps accepts too much. Treating the current flanks as a closed word rejects too much. Open-open shifted comparisons, e.g. `[2]⟨x⟩ ≼ ⟨y⟩[3]`, also need a rule. The implementation retains residuals (5835–5857, 6189–6227). A literal unsplit cap suffices for RI-cap when both structural flanks fit. Closed results can also be sliced flat if all outer comparisons are retained.
* The length condition in TR 4.5 lines 855–864 characterizes the existence of a middle segment. `[2]⟨x⟩ ≈ ◇[3]` satisfies it and has no solution. The outer equalities are also necessary. RE-same-empty discards only the residual after emitting overlaps.
* The placement outside a captured interval is described inconsistently. In `⟨x⟩[5] ≈ [3,5]◇`, lines 790–792 suggest the left edge, while §6.1 and `tensor/row.ml` 5080–5106 give `[3]◇`. Use the clamping formula throughout.
* Separate arbitrary finite substitution maps from the invariant on normalized environments. Two idempotent maps $\tau=[x\mapsto y]$ and $\sigma=[z\mapsto x]$ need not have idempotent composite $\sigma\circ\tau$, which sends z to x and x to y. TR 3.3 works as an application law. Closure of the solver invariant needs a freshness and normalization argument.

## 4. Representation, principal models and the residual witness

There are **three different quantifiers** in TR 5.9 (1376–1416). Ground extension can hold while both ordinary entailment and uniform symbolic factorization fail.

1. For an exact step, the useful conclusion is that each ground answer has some extension to the new variables and the reverse projection is sound. For a chosen branch it is relative to the recorded branch predicates. Strong equality in $\hat\gamma=\hat\gamma\circ\sigma_*$ is compatible with the repaired denotation.
2. The input cannot entail an equation mentioning arbitrary new names as free variables. For `ρ ≼ [⊤]◇` one can choose ρ to have rank one and the new f also to have rank one, falsifying `ρ ≈ [α]⟨f⟩`. Require existential extension shared across all bindings and residual constraints. WA's “every solution extends” is preferable to TR's “entailed”.
3. Even modulo flat content the same input admits the symbolic model `ρ ↦ ⟨x⟩[2]`, for a fresh x. Every grounding has at least one axis. A prefix template `ρ ↦ [α]⟨f⟩` cannot factor this model. Its first dimension would be the term $u(\alpha)$, a constant or dimension variable. Fix all dimensions, ground x first to empty and then to `[3]◇`. The model's head changes from 2 to 3. No dimension term does. Thus the proposed factorization fails for RI-deficit classified as semantic, even on a problem insensitive to ρ's marker. If growth becomes policy, the model can lie outside that branch. A new branch-relative symbolic theorem would require its own proof. Even for a compatible ground model the specific witness $u=\sigma$ in WA leaves the new names unassigned.

### TR 5.10 is false without rows

Use the single dimension adjacency $\alpha\sqsubseteq\beta$. DI-adj leaves an idempotent identity substitution, one adjacency and no cap. This meets Definition 5.6. Ground α to 2 and β to 3. Identity is no universal model. Moreover any candidate general enough to represent both `(2,2)` and `(3,3)` must leave each coordinate variable. Independent variables violate the comparison at some grounding, and identifying them cannot represent `(2,⊤)`. No principal substitution exists. TR 3.6 reaches the correct negative conclusion for an atom cap, but incomparability alone is insufficient. Any variable image there would admit a third, invalid atom.

A useful **dimension-only replacement** is available. After equality elimination and propagation to fixpoint, collapse strongly connected adjacency components, propagate all lower caps, discharge top or atom pins and remove reflexive edges. Assume the remaining variables are representatives of original dimensions, with no hidden existential variables. In a satisfiable normalized store a principal model exists exactly when neither caps nor nontrivial edges remain.

To see the hard direction, each remaining x admits ⊤ and an atom d. Put d on its predecessor cone including x and ⊤ elsewhere. Choose the common propagated cap of x if present, otherwise any atom. Distinct caps reaching x would already have forced top. This assignment satisfies every edge and cap. Thus a principal model must give every representative a variable image. A cap rules this out. A remaining edge x to y forces identical variable images for universal validity, but the predecessor-cone solution separates x from y since the graph is acyclic. Conversely with no restrictions left, the equality substitution suffices and every model factors through the representatives. This small theorem yields a clean base case for the row paper.

### TR 5.7 and 6.4

The upward assignment works for a genuinely solved residual grammar of atom-to-variable caps, dimension adjacencies, row-to-bare-variable caps and bare row adjacencies. All right sides then evaluate to tops. This excludes parked word equations, shifted comparisons and arbitrary residual row terms in operand position. An empty runnable queue is insufficient.

TR 5.7's pointwise domination statement for that grammar works under its flat equations. Call it domination, since ≼ is nontransitive. With marked bindings the stronger statement actually holds over the repaired final configuration. The substitution is monotone in the marked order because splicing fixed-length flanks preserves their fit and every aligned comparison. Unsolved variables are below their tops, so solved terms are below their upward evaluations by structural induction.

Transfer to the original problem under rank commitments alone fails (TR 6.4, lines 1514–1543). Take `ρ ≈ [2]◇` and `[α,β] ≼ ρ`. Inherited leading placement yields upward `α=2, β=⊤`. The assignment `ρ=◇[2], α=3, β=2` satisfies the same ranks and the original problem. Its α is incomparable with 2. If “rank-policy-strengthened” is intended to include every placement, specify that and prove transfer by projection from the repaired denotation. The downward leaf policy in TR 6.3 remains a genuine source of incompleteness even for dimensions, as `test/einsum/test_closing_order.expected` records.

## 5. Termination, rejection and what the rank proofs buy

**TR 4.7** is correct. The guard is exact for the persistent nonnegative graph. Arbitrary upper bounds and negative offsets belong to the full signed problem. TR 5.4a reverses the arrow convention from §4.6. Name the two conventions or reverse one of them throughout.

**TR 5.3** has a sound numeric core. For one atomic deficit of k, assign the new head the old hidden rank minus k. Substitution preserves full ranks and the anchor at weight zero follows by subtraction. This uses no marker congruence. The statement needs a phase boundary. Closing an unconstrained residual to empty cannot preserve a rank model that gave it rank one. For example `x[2] ≈ [2]x` admits every rank and empty closing succeeds, changing all nonzero assignments. Restrict the lemma to pre-commitment rules and require fresh feasibility checks after new rank commitments. Do not extend it to production cap compression. The rank-one witness lost by opposing splits in `test/einsum/test_row_crossed_templates.ml` 214 onward illustrates why.

**TR 5.4** offers a plausible termination proof for a carefully scheduled abstract solver. The potential over unique inequality occurrences covers atomic deficit growth when no rule duplicates those occurrences. Three details are still needed.

1. The asserted strict decrease at lines 1110–1115 is false. DI-pin replaces one job by one equality, DI-adj can enqueue a forwarded cap, and WA's DI-cap can fan out along many edges. Use finite additions of new cap/edge facts between binding events, suppress duplicate emissions, and order pins before the corresponding equality processing. Equivalently, with finitely many variables and constants there are finitely many genuinely new facts per epoch, each producing finitely many jobs. A pin can generate one more equality and that equality cannot restart the chain without a binding.
2. Specify a parked queue and wakeup events. A deferred rotation repeatedly selected unchanged would make the sole job fairly visited forever under a retry interpretation. With parking it can instead leave no runnable job and no solved form. The report needs a progress theorem distinguishing solved, blocked, failed and ready for a policy choice. TR 5.6 and 6.1 otherwise leave a gap between deferral into closing and closing from solved form only.
3. Define a simulation from every binding, emission and wakeup to its counted occurrence, or explicitly exclude extra forwarding and speculative retries. A single arithmetic witness can bound growth per lineage and still leave the number of lineages unbounded.

These are missing premises or proof repairs. I have no counterexample to the narrower terminating calculus with those premises. They differ from the production question tracked by [#2978](https://github.com/ahrefs/ocannl/issues/2978).

**TR 5.8** also needs a separate completeness restriction. Consider the sole equality

```text
x [5,3] ≈ [3,5] x
```

No inequality observes a marker. The row `[3]` works, but closing x to empty compares distinct words and fails. If this closing is excluded from solving, the equation remains blocked, which also does not establish positive decision. A final semantic dimension clash after a policy move proves only branch impossibility. TR 6.1's own placement witness exhibits this. Restrict positive completeness to a fragment proved to discharge all obligations exactly, or to an exhaustive search with coverage. WA lines 605–615 additionally state an unconditional detection lemma absent from the current report.

**TR 6.2.** A rank precheck after each new collection of pins makes the two scheduled re-solves eligible for a corrected pre-closing termination theorem. It does not establish that residual obligations are discharged. Require closure to check all original comparisons at the final marked assignment. This gives an independent one-line soundness argument by the definition of satisfaction, even if heuristic search remains untrusted. A single such validation pass is finite over a finite ground answer. For an efficient implementation one could instead produce a certificate identifying the local comparisons and stored constraints discharged. Prove that it covers the complete input. TR 6.2a's pairwise pin test is elegant for rank differences. Dimension failure in Example 6.3 remains possible even if every rank check passes.

### Lean audit

I ran `lake build` in `lean/shape` in the clean source archive. All 46 jobs passed. The printed axiom reports I inspected use only standard logical axioms. The following distinctions matter when describing this as mechanized.

| File under `lean/shape/Shape/` | Scope of the checked result |
|---|---|
| `RankCheck.lean` 134–164, `Preflight.lean` 53–91 | Exact signed rank precheck with zero vertex, least witness and bounds for a particular deferred queue |
| `Rank.lean`, `Worklist.lean` 175–188, 235–254, 300 onward | Anchored fixed-chain bound and well-founded atomic slot machine, with finite passes |
| `Deferred.lean`, `DeferredQueue.lean` 59–85, 188–235 | Pending equality and retry, caching, asymmetric crossing work and inequality exposure. `Action.drop` is unrestricted. This is a scheduling overapproximation, so its termination cannot imply solution preservation |
| `Closing.lean` 36–95 | Exact rank commitments and pairwise feasibility |
| `Forward.lean` 18–60 | Exact literal forwarding and independent flank-minimum rank loss |
| `Solve.lean` 36–77, 116–181 | Width equality unification under fixed alignments. Its least positive widths and order independence do not establish principal open-row models |

The report correctly records the crossed-template obstruction in lines 1282–1295. Several simultaneously live template equalities do fit the deferred rank model. The additional work is to close the gap from the store to that model, including cache lifetime, pass stabilization, extra emissions, search and rollback. The production driver at `tensor/row.ml` 8712–8760 replays balanced-flank choices, while the Lean precheck is separate. The existence of an independent checked algorithm is a useful positive result even if the production refinement remains open.

## 6. Editorial and experimental priorities

1. **Put the multi-use counterexample and exact summary first.** Give the reader two judgments, one for flat matching and one for operand use. Explain the chain of #2982 and the fanout in §1 as different temptations to reuse an order law. Prove the two-table characterization and single-cap criterion in Lean, including explicit tops and tagged atoms. The companion finite experiment in `docs/research/a0_cap_checks.py`, added during review, checked 3,655 unordered pairs of ground words of rank 0–3 over exact 1, 2, 3 and ⊤ against 313 marked operands. I reran it. Direct expansion and the summary agreed, and exactly 582 pairs lacked any equivalent single cap. This checks the mathematics on that finite domain. It measures neither workload frequency nor OCaml behavior.
2. **Mechanize one complete path.** Define typed valuations, full marked binding identity, splice evaluation, store interpretation, projection of witnesses and transition-specific policy predicates. Prove replay soundness before optimizing retention. Then prove the dimension residual result and connect exact cap elimination to an executable inference procedure. Keep unhandled shifted rows and periodic equations as explicit obligations.
3. **Offer a complete reference procedure for a useful bounded fragment.** Given justified finite upper bounds on every row rank, enumerate admissible ranks and splits, expand each shared row into one common vector of fresh dimensions, and translate each comparison to scalar equalities and inequalities. Use saturated dimension solving as above. Every solution chooses exactly one rank/split tuple and yields a solution of that scalar branch. Conversely a scalar solution rebuilds its marked rows. This is a terminating decision procedure and an exact disjunctive representation on that fragment. The least rank model is not an upper bound on all solutions. Bounds can come from declared closed uses or a path to an absolute upper bound. Leave unbounded variables outside this theorem. This reference would let the evaluation distinguish missing solutions from genuine ambiguity and wrong acceptances.
4. **Scope implementation evidence.** Differentially compare original-store replay, compressed inference and the reference on shared variables with mixed splits, varying rank and order. Record successful assignments as well as rejection. Keep the publication hook and projection controls. Count additional retained constraints and solver work on real models. A sound validated heuristic with precise incompleteness boundaries would be a substantial improvement over unsupported confluence.
5. **Reconcile the seed documents.** TR lines 164–168 leave general surface observability open while §6.1 already supplies a witness in a specified fragment. TR §9.3 calls a mirror crossing rejected, but `test/einsum/test_row_self_reference.ml` 132–139, 182–183 and its golden explicitly accept it. TR §9.1's test is a valid behavioral comparison. Pointwise addition itself generates two ≼ constraints on a common result (`docs/shape-constraint-generation.md` §3.3). Derive any resulting word equality explicitly before attributing failure solely to RE-same-rot. The pure rotation counterexample in §5 above needs no surface assumption. Update WA line 93 and its appendix to match the narrower claims, or retire them as evidence.

A paper that proves exactly what a shared cap must retain, links the representation to binding and replay, and demonstrates the cost of exactness would have a coherent research question independent of a full termination theorem for OCANNL. The rank precheck provides a strong supporting tool. The compiler's unchecked search and the extensions in TR §8 should remain separately named obligations.

## Appendix · Reproducing the probes

Use a temporary source archive of the revision above with the usual OCANNL switch. Append the following two blocks to `test/einsum/test_row_marker_chain.ml` after its existing opens and tests. They use the existing module imports and no other test helpers. Run

```sh
OCANNL_BACKEND=cc tools/test-run.sh run build @test/einsum/runtest-test_row_marker_chain
```

Read stderr from the harness log. The added blocks are diagnostics, so the original stdout golden still passes. The first block isolates raw solving. It printed `pending=0 leading=0 trailing=3 replay=dimension comparison for axis: mismatch`. Here trailing is the size of the first trailing axis.

```ocaml
let () =
  let v = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
  let dims = List.map ~f:(fun d -> Row.get_default_dim ~d ()) in
  let row l r = { v with bcast = Broadcastable; beg_dims = dims l; dims = dims r } in
  let a = row [2;3;9] [] and b = row [2;3] [] in
  let le res opnd = Row.Row_ineq { res; opnd; origin = [] } in
  let pin = Row.Row_eq { r1 = v; r2 = row [] [3]; origin = [] } in
  let run jobs = Row.solve_inequalities ~stage:Stage1 jobs Row.empty_env in
  let pending, env = run [le a v; le b v; pin] in
  let w = Row.subst_row env v in
  let verdict =
    match run [le a w; le b w] with
    | exception Row.Shape_error (msg, _) -> msg
    | _ -> "no mismatch"
  in
  Stdlib.Printf.eprintf "pending=%d leading=%d trailing=%d replay=%s\n%!"
    (List.length pending) (List.length w.beg_dims)
    (Row.dim_to_int_exn (List.hd_exn w.dims)) verdict
```

For the first table in §1, swap the first two jobs, move pin first, drop the second job, change `row [] [3]` to `row [3] []`, or change 9 to 3. For an incremental run call `run [le a v; le b v]` first, then pass the returned pending list followed by pin and the returned environment to Stage1. The rejection controls raise at the initial solve. Use separate runs or catch `Row.Shape_error` around each control. I exercised those variants in a separate diagnostic block in `test_row_crossed_templates.ml` using the corresponding harness alias.

The public probe printed `published with leading=1`, then `dimension comparison for axis: mismatch`. “Published” means the pre-commit test hook fired. The only attempted observation is the shape query.

```ocaml
let () =
  Tensor.unsafe_reinitialize ();
  let w = NTDSL.term ~label:["w"] ~batch_dims:[] ~input_dims:[]
            ~fetch_op:Range_over_offsets () in
  let v = NTDSL.range_of_shape ~output_dims:[3] () in
  let u = NTDSL.einsum1 "i,..r.. => i,..r.." v () in
  Shape.infer_equal w.Tensor.shape u.Tensor.shape;
  let a = NTDSL.relu w ~output_dims:[9;3;2] () in
  let _b = NTDSL.relu w ~output_dims:[3;2] () in
  let hook () =
    Stdlib.Printf.eprintf "published with leading=%d\n%!"
      (List.length w.Tensor.shape.output.beg_dims)
  in
  match Shape.For_testing.with_closure_publication_hook hook
          (fun () -> Shape.to_dims a.Tensor.shape) with
  | exception Row.Shape_error (msg, _) -> Stdlib.Printf.eprintf "%s\n%!" msg
  | _ -> Stdlib.Printf.eprintf "accepted\n%!"
```

For the public controls move `Shape.infer_equal` after both ReLUs, omit the second ReLU, or replace 9 with 3. The first two changes give the same mismatch without the hook. The third gives the hook followed by acceptance.
