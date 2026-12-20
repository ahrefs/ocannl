# Paper artifacts

The [ICFP 2027 working draft](papers/icfp-a1/README.md) asks when a later contraction can distinguish two identity views. The author notes include build instructions, a guide to the Lean results and a recipe for the review supplement. This is a draft, with no submission implied.

## Global inference with row variables

The [A0 proof guide](research/a0-solver.md) maps the revised solver claims
to Lean and an executable reference. In particular, the historical workshop
appendix and earlier formal-core notes overstate what follows from flat
row equality and an empty worklist. Use the revised technical report for
the current assumptions on binding, termination and closing.

## Background on shape inference

The technical report and constraint-generation notes remain live. The earlier workshop submission was not accepted, and IFL 2026 was considered and ruled out. The workshop article and original outline are retained for historical context.

The paper-facing material, first assembled for the v0.7/v0.8 workshop submission:

- Workshop article: [docs/ocannl_workshop_article_human.md](ocannl_workshop_article_human.md) — **historical artifact**, kept as-is; it describes the project as of the [0.8 release](https://github.com/ahrefs/ocannl/releases/tag/0.8) and was written for the OCaml Workshop / FProPer submission, which was not accepted.
- Workshop article PDF: [docs/html/pdfs/ocannl_workshop_article_human.pdf](html/pdfs/ocannl_workshop_article_human.pdf) — likewise archival, rendered from the v0.8-era source.
- Formal core technical report: [rendered PDF](https://ahrefs.github.io/ocannl/docs/pdfs/ocannl-formal-core-technical-report.pdf), LaTeX source in [docs/](ocannl-formal-core-technical-report.latex) — live, still developing.
- Shape constraint generation notes: [docs/shape-constraint-generation.md](shape-constraint-generation.md) — live.

The original proposal covered a wider range of language features.

### Proposed Title
*"Generalized Einsum with Row Variables: Shape Inference for Deep Learning in OCaml"*

### Key Contributions
1. **Generalized einsum notation** with convolutions, strided iteration, and concatenation
2. **Row variables** for flexible axis handling ("principle of least commitment")
3. **Constraint-based shape inference** with provenance tracking for error messages
4. **Dimension basis** design rationale (vs. axis labels)
5. **Integration with OCaml's type system** via syntax extensions

### Related Work to Address
- einops (#413)
- torchdim / DumPy (#316)
- Named tensors in PyTorch/JAX
- Dependent types for tensor shapes

### Why v0.7 Was the Prerequisite
Any such paper needs working examples on OCANNL's mature frontend, all delivered by v0.7:
- Clean context-based API (no hosted tensors)
- Shape concatenation syntax (`^`)
- Complete transformer example with RoPE
- Consistent, documented API surface

The deep semantic groundwork (the two-sorted ground algebra, the rank-fact graph and rank-cycle check, ≈-semantics for row equality) now lives in the formal core technical report and its appendix.

## Storage in the backward pass

The [OOPSLA 2027 working draft](papers/oopsla-a2/README.md) takes the iteration maps as input. It asks which winning predicates can share a stored Boolean under rounded arithmetic. The proof guide and measurement summaries distinguish the logical minimum from memory use in the compiled experiments.
