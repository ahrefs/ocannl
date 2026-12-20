# Research notes

Deep dives, feasibility studies, and lessons memos — documents whose content *is*
the research, as opposed to `docs/design/`, which records how the code was designed.

Two kinds of entries:

- **Regular files**: notes authored directly in this directory
  (e.g. `superoptimizers.md`, the #261 evidence base).
- **Stub files**: two older deep dives live at the `docs/` root and are indexed here
  by pointer stubs that link to them, without moving them (git symlinks break under
  Git for Windows' default `core.symlinks=false`).

| Entry | Points to | Topic |
|---|---|---|
| [A0 paper plan](a0-paper.md) | (regular file) | How shared uses constrain global solutions, with a proposed argument and evaluation |
| [A0 literature review](a0-related-work.md) | (regular file) | Prior work on shared shapes, pattern containment and finite-state methods |
| [A0 solver results](a0-solver.md) | (regular file) | Checked theorems and a [bounded decision procedure](a0_bounded.py) for global shape inference |
| [A0 attention experiment](a0-evaluation.md) | (regular file) | [Replay](a0_observed.py) of OCaml ports, [coverage and a decision procedure for leading markers](a0-coverage.md) |
| [a0_cap_checks.py](a0_cap_checks.py) | (regular file) | Finite checks of closed row bounds and the counterexamples in the [A0 solver review](../../archive/docs/reviews/2026-12-20/A0-solver-metatheory-review.md) |
| [a1-a2-revision-plan.md](a1-a2-revision-plan.md) | (regular file) | Proposed theorems and [executable checks](review_checks.py) following the [first manuscript reviews](../../archive/docs/reviews/README.md) |
| [a2-related-work.md](a2-related-work.md) | (regular file) | Rounded tropical predicates and direct backward storage |
| `tinygrad-deep-dive.md` | (regular file) | tinygrad architecture comparison; article at `docs/blog/a-range-is-not-its-shape.md` |
| `distro-feasibility-study.md` | (regular file) | DisTrO/DeMo distributed training feasibility (#278) |
| `lean-attention-feasibility.md` | (regular file) | Lean Attention / Flash Attention as softmax-reduce (#263) |
| [a1-related-work.md](a1-related-work.md) | (regular file) | Alignment, marker observability and local reconstruction |
| `dumpy-torchdim-deep-dive.md` | (regular file) | DumPy & torchdim dimension-naming comparison (#316; findings comment in `gh-ocannl-316-comment.md`) |
| `imbue-infrastructure-lessons.md` | `../imbue-infrastructure-lessons.md` | Imbue 70B infrastructure lessons (#270) |
| `megakernel-deep-dive.md` | `../megakernel-deep-dive.md` | Megakernel patterns (Hazy Research, Mirage MPK) (#318) |
| `ggml-lessons.md` | (regular file) | Efficiency lessons from ggml for CPU inference (#163) |
| `llmc-lessons.md` | (regular file) | llm.c lessons for GPU training/inference of the GPT-2 driver workload (#253) |
| `gh-1099-register-tile-c-traffic.md` | (regular file) | Register-tile C-traffic invariant, AVX2 A/B and the remaining tail-bearing tie question (gh-ocannl-1099, gh-ocannl-1180) |
