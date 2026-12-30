# Agent notes: distilled cross-session knowledge

Promoted from coding agents' local session memory so that fresh clones inherit the design history
and trap knowledge that is not derivable from the code alone. Scope discipline: machine-specific
facts (which backends are installed, local paths, remote-benchmarking setups) deliberately stay out
— each machine's agents keep those locally. When a note disagrees with the code, the interfaces, or
the primary docs, those win; treat entries as leads, and verify the named symbols still exist.
Workflow rules live in AGENTS.md; these files are subsystem lore.

Cross-subsystem review checklist: release, cleanup and decline code is accepted by fault-injected
error paths, with a negative control and exact ownership assertions; happy-path evidence is only
supporting evidence. Labels and reports must be derived from the artifacts actually emitted,
timed, shipped or released, never from the transform or branch that intended to create them.

**This file is an index.** The notes live in `docs/agent-notes/`, one file per subsystem, so that
looking one trap up costs one file rather than all of them. Read the line below that matches what
you are about to touch, then look your topic up in that file rather than reading it whole, since
most are too long for that: `grep -n '^##'` lists its sections, and a search for the modules,
functions and config keys you are about to change finds the bullets outside the obvious section.
When promoting new knowledge, add it to the matching file (2–6 lines, with file pointers) rather
than here — the index only needs a new line if a file
grows a topic its hooks do not already name. Place it by topic: extend the bullet that already owns
the subject, or put a new bullet directly after the one it is closest to, under the heading it
belongs to. Never add it as the last bullet of a file or a section merely because that is the end:
the end is where every concurrent branch writes, so two unrelated notes there conflict textually
and one of the two PRs pays a rebase and a verification cycle (gh-ocannl-2193). A fact another entry already owns gets a pointer to
it, not a second statement (the one-owner rule, in conventions.md). The structure below is checked, by
`agent_notes_structure` (gh-ocannl-691): a bullet ends in punctuation and its continuations sit two
spaces in, every row of the table is one physical line, every backticked hook occurs in the file its
row links, and every file under `docs/agent-notes/` is linked from exactly one row — so a new file
does need its row the day it appears. It also reads AGENTS.md and the `tools/*.sh` scripts: each
`<note>.md#<anchor>` pointer there must name a heading of that note, so renaming a heading means
re-pointing the rules and script messages that cite it. The
dialect it reads is deliberately small: headings, prose paragraphs, `- ` bullets one level deep, and
the table above. Anything else — a fenced block, an
ordered or `*` item, a block quote whether or not its marker carries a space, an HTML comment, a
heading underlined instead of written with hashes, a heading whose text carries a link, HTML, an
entity, `_` emphasis or a non-ASCII character (its anchor is slugged from the source, GitHub's from
the rendering) — is REPORTED rather than guessed at, because a construct the scan cannot read is
text no rule checks. Two of those readings are Markdown's rather
than the obvious one, so write around them: a quote marker does not need its space, so a line whose
first visible column is `>=` is a quote however arithmetic it reads — rewrap the comparison to keep
its operator off the first column, or write it inside a code span; and a line of nothing but `-` or
`=` directly below a paragraph underlines it into a heading, however short the run. That is the contract to argue
with if you want one of them: teach the scan what its lines mean, and it becomes part of the
dialect.

| File | What it covers |
| --- | --- |
| [shape-inference.md](agent-notes/shape-inference.md) | The row/dim solver and its staging: einsum operators and specs, fixed-index axes, `Row.Concat` arithmetic, `Shape_row` finalization, deferral and livelock rules, safe-to-guess / `resolve_at_use`, symbolic extents, padded (`=`-mode) windows. |
| [syntax-extensions.md](agent-notes/syntax-extensions.md) | `%op` / `%cd` scoping: block-tensor delimiters, inline-record init expressions and generativity, comp splicing, reading `p.grad`. |
| [graph-and-autodiff.md](agent-notes/graph-and-autodiff.md) | Forward-code ownership and `consume_forward_code`, fragment ordering, `*_pspace` product-space gradients, the numpy-oracle recipe for silent numeric divergence. |
| [lowering-and-analysis.md](agent-notes/lowering-and-analysis.md) | What `analyze_proc` establishes and what `specialize_proc` reconciles: operand conditionality, the canonical render shared by both digests, the analysis cache, the traced store as node registry, config-key classification, typed `Affine` paths, signed `index_prec`, hosted constant inits, slice aliases, `promote_prec`, the algebraic-rewrite tier over raw lowered code (`Rewrites`, `Online_softmax`, `Prefix_scan`). |
| [virtualization-and-inlining.md](agent-notes/virtualization-and-inlining.md) | Where a candidate is refused and by which phase (provenance codes), guard- and loop-context capture, `Local_scope` purity, the visit / reduction / fan-in caps and their footprint-scoped landing spot (`footprint_scoped`), which operands a stored template keeps (`elide_unevaluated_operands`), and how to test a value-rewriting pass on hand-built IR (`ll_test`, `lowering_as_written`). |
| [scheduling-and-autotune.md](agent-notes/scheduling-and-autotune.md) | Companion coverage and `aligned_chains`, fission, batch-`Grid` folding, `Tile_mma` barriers and `cp.async`, asynchronous dispatch and where launch parameters are read, the host-side tensor-core capability gate (`mma_supported`), failure classification and arm containment, per-compile cost records, the finished-kernel judgment a kernel is rendered from (`Schedule.legality_violation`, `C_syntax.check_kernel`), the four things a search result is not: seeded ≠ timed ≠ tensorized ≠ crowned ≠ shipped, and the context-driver boundary (`Autotune.Make` over `Autotune.Driver`). |
| [backend-memory.md](agent-notes/backend-memory.md) | Pool tables and why device buffers are not GC-reclaimable, `Context.release` and what it cannot reach, allocation seams, GPU graph capture, HIP scratch budgets, the HIP kernel code cache, `get_used_memory`, rematerialization and footprint scoring, and why host transfers are not staged through pinned buffers (`gh170_transfer_probe`). |
| [backend-precision-and-simd.md](agent-notes/backend-precision-and-simd.md) | Storage vs compute precision, accumulator residency and narrowing points, the fp8/fp16/bf16 software codecs and vendor disagreements, fast math and device-side finiteness tests, `_Float16` probing, FMA rounding, vector splats and signed zero, SIMD width ranking, the fp16-not-bf16 traffic verdict, and the arity rule for `builtins.c`'s OCaml-facing stubs. |
| [backend-dialects-and-idents.md](agent-notes/backend-dialects-and-idents.md) | Per-dialect hazards (MSL `select`, `bfloat` builtins, untyped literals, CUDA/HIP half literals and overloads), the Metal RMW miscompile and pooled binding, the macOS `dispatch_apply` trap behind pool-backed `Grid` rendering, the `ident_blacklist`, `C_syntax_config`'s include-time binding, and the backend capability facts compiler decisions read instead of backend names. |
| [training-and-performance.md](agent-notes/training-and-performance.md) | `params` vs `trainable_params`, training-loop utilities, resumable checkpoints, the Metal training recipe, cost-model calibration and envelope fitting, the cross-framework benchmark suite, and A/B measurement protocol. |
| [build-and-test.md](agent-notes/build-and-test.md) | Dune mechanics behind the workflow rules: the `@fmt` gate and the format-test-promote order, scanning checks, `PIN THE RELATIONSHIP, NOT THE RESTATEMENT`, `agent_notes_structure` over these very files, `tools/test-run.sh`, `copy_files` and env-var tracking, `Process-lifetime settings` a test cannot state in-process, `@check` not linking, worktree roots, plus what CI actually covers and `How far back a dispatch reaches` with `expected_sha`. |
| [conventions.md](agent-notes/conventions.md) | Release tags, the editorial changelog pass and its `tools/api-drift.sh` reading aid, `ocannl_config.reference` and configuration spellings, `bin/` argument parsing, stdout-belongs-to-the-program, git worktree and `gh pr merge` mechanics, stacked-PR retargeting, atomic file publication through `Utils.Atomic_file`, one owner per fact in code and in prose, which clock a remote timestamp belongs to, and the honesty rules for skipped legs, references and reports. |
