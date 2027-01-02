# OCANNL release history

What each release set out to do, what it delivered and how the schedule moved along the way. This is a record, not a plan: [GitHub milestones](https://github.com/ahrefs/ocannl/milestones) state what comes next, [concerns.md](concerns.md) maps the work by concern, and [CHANGES.md](../CHANGES.md) lists each release's changes.

Release outcomes distinguish delivered work from unfinished goals; they do not imply that every issue in a released milestone is closed. Dates are **end of period** targets. Through v1.0 they were pinned to conference deadlines; after that they are project-internal and aspirational.

The version sequence so far is `0.7 → 0.8 → 0.9 → 1.0 → 1.0.1 → 1.0.2 → 1.1 → 1.1.1 → 1.1.2 → 1.1.3 → 1.2 → 1.2.1 → 1.3`.

---

## Summary

| Version | Target | Status | Key Deliverables |
|---------|--------|--------|------------------|
| 0.6.2  | Nov 2025 | released | Menhir parser, hidden-dimension errors |
| 0.6.3  | Dec 2025 | released | Padding inference, toy CNN |
| ~~0.6.4~~ | — | **skipped** (folds into 0.7) | Concatenation, RoPE, transformer toy |
| **0.7** | Jul 3, 2026 | **released** | **Frontend finalization + compiler optimizations** (consolidates 0.7.2) |
| ~~0.7.1~~ | — | **dissolved** | AMD HIP backend → 0.8; completed examples and tokenizers landed subsequently |
| **0.8** | Jul 13, 2026 | **released** | **Parallel schedules (GPU + CPU), autotuning, SIMD/`Tile_mma`, AMD HIP backend, benchmark suite** |
| **0.9** | Aug 3, 2026 | **released** | **Schedule quality, deterministic parallelism, mixed precision, convolution performance, and search survivability** |
| **1.0** | Aug 13, 2026 | **released** | **Branch-and-bound schedule inference, inlining as a searchable decision, graph capture, software pipelining, rematerialization, CPU reduced precision, and the 2x `gpt2_mini` step** |
| **1.0.1** | Aug 26, 2026 | **released** | **Consolidation after v1.0** (planned as "v1.1"): search follow-through, inlining and reduction soundness, test and benchmark seams that cannot report a false pass, and the training-loop mechanics |
| **1.0.2** | Sep 16, 2026 | **released** | **Robustness pulled forward, plus compiler elegance through shared structure**: the landed robustness fixes and eight compiler-structure/coverage issues |
| **1.1** | Oct 4, 2026 | **released** | **Fused attention and better transformer scheduling**; tuned f32 inference improves over the same-night August anchor, while approximate performance remains workload-dependent |
| **1.1.1** | Oct 15, 2026 | **released** (bounded set) | **Consolidation after the transformer work**: the release gate met (CI green, three soundness fixes, the full-step training comparison), backward-contraction sketches for training, and broad search and diagnostics follow-through |
| **1.1.2** | Oct 25, 2026 | **released** | **Performance beyond transformers**: a reduced ResNet-style leg, Winograd under `approximate`, CPU sketch economy, and a 5× faster untuned GPU training step at batch 256 |
| **1.1.3** | Oct 29, 2026 | **released** | **The training experience a newcomer meets**: resumable checkpoints, persistent state declared by its update, virtual nodes readable by recomputation, plot legends, lineage composition checks, and a 2.2–3.65× faster untuned cc `cifar_resnet` step |
| **1.2** | Nov 15, 2026 | **released** | **Shape inference: reusable, checked tensor programs**: shape schemes with checkpoint rollback, row-solver correctness and 8–34× faster inference on deep stacks, shape-error reporting, reclamation of dropped graphs, and refusals of silently wrong gradients |
| **1.2.1** | Nov 30, 2026 | **released** (Dec 4; beta Dec 2) | **Soundness and evidence**: silently wrong results fixed or refused across the shape solver, lowering, numerics and host writes; stated rounding points for narrow precision; GPU failures reported as errors; an exhaustive inliner oracle and a random shape-inference sweep; untuned Metal training 1.4× (GPT-2) to 6.5× (ResNet) faster |
| **1.3** | Dec 31, 2026 | **released** (Jan 2, 2027) | **Compiler architecture and consolidation**: silently wrong results fixed in gradients, accumulations and broadcasting; placement and host reads requested per compile; `arrayjit` separated from the context layer; the largest source files split into layered modules |

---

## How the schedule moved
### July 2026: the catch-up release

The roadmap drifted from its original dating because of a slowdown between January and May 2026. v0.7 is the catch-up release. Three structural changes follow from that:

- **v0.6.4 is skipped as a release.** Its scope — axis concatenation/block tensors (#49), RoPE and non-learned position embeddings (#398), the decoder-only transformer toy (#57) — is complete (the GitHub milestone is closed), but it ships inside **v0.7** rather than as a separate tagged release. The last tagged release before v0.7 was **0.6.3**.
- **v0.7.2 is consolidated into v0.7.** The compiler-optimization and memory-management work that was scheduled separately (loop hoisting, CSE, the universal pool allocator) is part of the single **v0.7** milestone.
- **v0.7.1 was dissolved.** Its two tracks were redistributed: the **AMD HIP backend (#411)** shipped in **v0.8**; completed examples and tokenizer work landed subsequently, while remaining examples now follow their current GitHub milestone assignments. The GitHub milestone has been deleted.

### August 2026: the v0.9 close

The v0.9 milestone closed on schedule, and two rebalances came with that: CUDA/HIP graph capture (#488) moved from v0.9 to v1.0, and the training/deployment utilities plus the `lib/` design study moved out of v1.0, in favor of the compiler-tier and diagnostics work the v0.9 sweep exposed. (Their current homes are v1.0.1 and v1.1.2 — see the rebalance and renumbering notes below.)

### August 2026: venue history

The OCaml Workshop submission was not accepted — the article was written as a research report rather than as an introductory demonstration, which put it outside that audience's scope. IFL 2026 was then considered as the next target and **decided against as a poor fit**. No conference submission is currently scheduled; the paper-facing artifacts below stay in the repository and the formal core technical report continues as live work. The workshop article and its PDF are kept unchanged, as a historical artifact capturing the state of the project at v0.8.

### August 13, 2026: v1.0 ships

**v1.0 shipped August 13, 2026**, with its milestone fully closed (49 issues). Three consequences for what follows: the release dates are no longer pinned to paper deadlines, **v1.1's soft target moves to August 24, 2026** (the OCaml Workshop date, used as an anchor rather than as a submission), and v1.1/v1.2 were rebalanced along a different seam than the original split — **v1.1 is the compiler work plus the training-loop mechanics it needs**, and **v1.2 is the consumers and explorations**: models, reproductions, demos, integrations, the training experience a user sees, and performance items gated on hardware or on evidence not yet in hand.

### Late August 2026: the performance seam

v1.2 was split along the performance seam. **v1.2 is now performance-chasing in the `approximate` profile, demonstrated on benchmarks** — the numerics-changing tier (fused attention, Winograd, tf32/fp16 arithmetic) behind a third preset, the exact-numerics performance residue, and the benchmark legs that expose where OCANNL wins and loses; the Winograd and zero-nest conv tiers (#505, #503) moved into it from v1.1. Everything else that was in v1.2 — the consumers, explorations, training experience, engineering hygiene, and hardware-gated items — is **v1.3**. With its numerics-changing carry-overs gone, **v1.1 reads as consolidation after v1.0**: the search follow-ups v1.0's evaluation filed, inlining and reduction soundness, the test and benchmark seams that cannot report a false pass, and the training-loop mechanics.

### August 26, 2026: renumbering

The ladder was renumbered so that version-number depth tracks release *scope*, as it did through the 0.6.x line (0.6.1 shipped features; this project does not follow semver, and 0.x releases never did). Consolidation and robustness releases take a third component; feature releases take a second. Concretely: the release planned as v1.1 shipped as **v1.0.1**; a new **v1.0.2** pulls the robustness and engineering-hygiene backlog forward out of the feature milestones, so refactoring issues are worked while they still describe the code they were filed against; the performance milestone (formerly v1.2) is now **v1.1**; the consumers/demos milestone (formerly v1.3) is now **v1.1.1**; and a new **v1.2** holds the ambitious feature-grade work (shape schemes #404, CDNA MFMA #477, PoPE #444, mmap zero-copy #585, CUDA pinned host buffers #170 and `__constant__` arrays #195).

### September 7, 2026: dating

The post-1.0.1 ladder is dated again, aspirationally. v1.2 targets **October 28, 2026**, and the milestones before it split the interval from September 7 by the scope their version depth signals (a feature release counts twice a third-component release, so 1 : 2 : 1 : 2 — issue counts were rejected as the weight, since v1.0.2's are review-filed follow-ups and the later milestones' are design spaces): **v1.0.2 September 16, v1.1 October 3, v1.1.1 October 11**. These are end-of-period targets rather than commitments; the GitHub milestone due dates then carried the same values.

### September 14, 2026: rebalance

Finish v1.0.2 with a bounded compiler-deduplication set, then start performance work promptly. The deferred consolidation becomes **v1.1.1**, and the former consumers milestone becomes **v1.1.2**. Working backward from **November 3** for v1.2 gives **October 18** for consumers, **October 10** for consolidation and **October 2** for v1.1, after **September 16** for v1.0.2. The 48 days after that cut split 16 : 8 : 8 : 16 (feature : consolidation : consumers : feature), preserving the scope weighting used in September. These are soft end-of-period targets, not requirements to empty each milestone; protect the early-November anchor by reducing scope when necessary.

### October 4, 2026: the September 29 split

The September 29 split keeps **v1.1 focused on transformer workloads**. Convolution and CPU kernel/sketch economy now have their own **v1.1.2** milestone; consumers moved to **v1.1.3**. **v1.1 released October 4** with fused attention and better transformer scheduling, ahead of its October 5 GitHub due date. Later GitHub targets remain October 16, 24 and 31, then November 15 for v1.2. Undated v1.2.1/v1.2.2 placeholders allow consolidation and consumers to continue if scope moves again. These dates supersede the September schedule above.

### October 13, 2026: rebalance

The ladder was re-fit to keep **November 15** for v1.2 by cutting scope rather than moving the date. **v1.1.1** (October 20; it shipped October 15) is released as a bounded set against a release gate — CI green, three soundness finds, a full-step training comparison — since its queue grows about as fast as waves close it; leftovers move to v1.2.1. **v1.1.2** moves to October 27 (it shipped October 25). **v1.1.3** (October 31) is cut to the training experience a newcomer meets, with models and explorations moved to v1.2.2. **v1.2** is cut to reusable tensor programs: shape schemes (#404) with checkpoint rollback (#903) as their first work package, beside an end-to-end newcomer path; the package split (#852) is optional and the other feature-grade work moved to a new, undated **v1.3**. #903 was rescoped from session-owned persistent shapes to a rollback over open inference state, and its coarse level split out as #1301 in v1.1.3. These dates supersede the October 4 targets above.

### October 29, 2026: rebalance

The re-layering (#852) and the semiring recurrence (#952) moved from v1.2 to v1.3. **v1.3** was redefined as compiler architecture and feature-grade design, undated, and **v1.4** opened for what lies beyond the single box. Hardware-gated work moved to v1.4 and models to v1.2.2.

### November 3, 2026: rebalance

v1.2 was refilled with eighteen shape-inference issues and renamed **"Shape inference: reusable, checked tensor programs"**: the row solver's correctness, scheme cost and coverage, shape-error reporting, and the edges around inference. Networked consumer hardware joined v1.4. A `dormant` milestone followed on November 4 for issues with no next step until a named trigger fires; it is not a release.

### November 7, 2026: the post-1.2 ladder

After v1.2 shipped, the patch-level ladder was re-cut to repeat the 1.1 order of consolidation, then performance, then consumers. **v1.2.1** became "Soundness and evidence": a compiled result, a green test and a measured number each mean what they claim. A new **v1.2.2** took performance, as a descendant of v1.1.2, and the consumers milestone was renamed **v1.2.3**. Two non-release buckets sit beside the ladder: `process` (November 6) for repository tooling that users of a release could not observe, and `nitpick` (November 13) for polish with no behaviour change.

### November 28, 2026: a date for v1.2.1

v1.2.1 was dated **November 30**, leaving room for one more issue wave before the satellite packages (cudajit, ocaml-metal and the others OCANNL pins) took the remaining time. A new **v1.3.1** milestone was opened as v1.2.1's spillover, with the same soundness-and-evidence charter, to receive what the cut left open.

### December 2, 2026: the v1.2.1 beta

v1.2.1 ships first as a beta and feature freeze: the final 1.2.1 waits for its satellite packages to reach the opam repository, and takes only dependency changes and regression fixes. The regressions are the ones the fleet's newest boxes found on December 2, an older NVIDIA GPU (an RTX 3050 Ti, sm_86) and native Windows: #2609, #2612, #2613 and #2614 joined v1.2.1 as the final release's gate. Seven open issues moved to v1.3.1. None of them was a silent-wrong-result defect in shipped code: two IR-hygiene refactors, a CUDA/HIP retry test leg, a module-initialization cleanup, toolchain provenance in the timing cache, a barrier-region legality analysis parked until a schedule needs it, and an `Assignments` leaf type. The pin-resolution issue (#1672) stays in v1.2.1 with them: its last step drops the `metal.dev` pin once ocaml-metal 0.1.2 is in opam.

### December 4, 2026: v1.3 brought forward

With the v1.2.1 milestone closed on December 3, **v1.3** was moved up to follow it directly, ahead of performance and consumers. The library sources had grown by accretion through the autumn's issue waves (`low_level.ml` from 2,043 lines at the end of May to 18,357; `schedule.ml` and `autotune.ml`, which did not exist in May, to 11,111 and 13,582), and a read-only audit of them was started on December 3 to plan a behaviour-preserving refactoring arc. v1.3 takes that arc beside its architecture work, for two reasons: performance issues land in the files the arc restructures, and timings taken before the pipeline design (#1000) changes the generated code would be taken again. The patch-level ladder was re-cut under it in the usual order: **v1.3.1** soundness and evidence (already open), a new **v1.3.2** for performance and a new **v1.3.3** for consumers and explorations. **v1.2.2** and **v1.2.3** were closed with no release of those numbers: their 57 and 26 open issues moved on, and the 68 and 19 issues closed under them ship with 1.2.1. Three scheduling moves that wait on the pipeline design (#1461, #1306, #1123) went from v1.3 to v1.3.2 as performance work. The standalone ArrayJIT arc (#1755) came from consumers into v1.3, as what users see of the re-layering (#852). The two IR-hygiene refactors and the `Assignments` leaf type that had moved to v1.3.1 on December 2 (#2572, #2573, #818) joined v1.3 as the refactoring arc's first members.

The audit landed the same day as [design/codebase-audit-2026-12.md](design/codebase-audit-2026-12.md): 358 classified findings and 45 suspected defects found by reading, filed as #2621 to #2664. It found no part that needs a rewrite, and its plan became the consolidation arc (#2666). Two decisions re-ordered that plan. Algorithmic invariants are to be carried by types, with no repository scan policing one (#2665), so the type work precedes the file splits, which no longer have path-keyed scans to re-point. And placement decisions become an open value within a compile and a sealed one on the lineage, with no reader that decides (the design comment of December 4 on #1000). To keep v1.3 bounded by that arc and the architecture work, its four feature-grade design issues moved to a new **v1.4**: the semiring recurrence (#952) with its associative-combine licence (#1122), the algebra of concatenation bases (#2095) and Context.join (#1742). The milestone for work beyond the single box, v1.4 since October 29, was renamed **v1.5**.

### December 4, 2026: v1.2.1 ships on git pins

The final 1.2.1 was to wait for its satellite packages to reach the opam repository. On December 4 it shipped without them. Its `pin-depends` now name fixed revisions instead of branches: cudajit 0.9.0.1, hipjit 0.3.0.3, dataprep 0.1.0 (tagged that day) and a notty-community fork commit. ppx_minidebug and ocaml-metal come from opam. OCANNL itself is not submitted to opam at 1.2.1: **v1.3** is planned as the first release published there, and its satellites are to be on opam by then. The README's Usage section gives the `opam pin add` command that installs a release tag.

### December 29, 2026: v1.3 does not wait for opam

Publishing in the opam repository is no longer a condition for v1.3. This replaces the plan of December 4: v1.3 ships on exact git pins, as 1.2.1 did, and no later release is named as the first one on opam. To keep v1.3 to the architecture and consolidation work, two issues moved on. Typed configuration (#3180), split from the types issue (#2665), went to v1.3.1, and the standalone ArrayJIT arc (#1755) went to v1.3.3.

---

## Released: Foundation (through 0.6.3)

The 0.6.x line stabilized the frontend: the Menhir einsum parser and "missing hidden dimensions" error detection (0.6.2), then padding inference for convolutions with a toy CNN (0.6.3). See [CHANGES.md](../CHANGES.md) for details.

---

## v0.7 — July 3, 2026
**Theme: Frontend finalization and compiler optimizations (paper-ready)**

This is the consolidated "paper-ready" release. It absorbs the frontend-finalization work originally split across v0.6.4/v0.6.5/v0.7.0 and the compiler-optimization work originally planned as v0.7.2. GitHub milestone scope: *"inlining- and simplification-related optimizations, memory management, session management."*

**Frontend finalization (done):**
- **Remove the hosted tensor mode** (#333) — got rid of the `array` field of `Tnode.t` and the "hosted" memory mode; value access and printing are now context-mediated.
- **Tensor persistence** (#373) — tensor saving, loading, and restoring.
- **Axis concatenation / block tensors** (#49) — `a^b` einsum syntax for stacking/concatenation, with shifting (`1^i=>i`) and padding (`i=>1^i`) as fixed-index special cases; n-ary block-tensor specs.
- **RoPE and non-learned position embeddings** (#398).
- **Decoder-only autoregressive transformer toy example** (#57).
- **Ternary einsum notation** (#305) and ternary projection inference.
- **Sasha Rush Tensor Puzzles** (#308) in extended einsum notation.
- **uint32/uint64 indexing precisions** (#349, #177) driven by the `big_models` setting.
- Identifier hygiene: blacklist primitive-operator/reserved names (#383); collapse repeated label components in `debug_name` (#281).
- Configuration: relax the required `ocannl_` CLI prefix and validate config keys (#409).
- `-march=native` C-compiler flag (#311); restore CUDA pre-loaded builtins via a cudajit helper (#353); remove remaining unnecessary buffer zeroing (#382); rename routine/kernel params to `kparam`/`kparams` (#356).

**Compiler optimizations (done):**
- **Loop-invariant code motion** (#350), prior to visit counting.
- **Common subexpression elimination** after inlining (#351).
- Extend virtual-node inlining to non-scalar constants and ranges (#142).
- **Universal pool allocator across backends** (#344) — tensors are addressed through pooled locations; working tensors are bump-packed per context delta, constants live in per-device pools, merge buffers stay reserved, and Metal uses pool slabs plus a slot table to avoid binding-limit pressure.
- **Sharding and minimal-copy slicing foundation** (#293) — `shard_along` / `gather`, data-parallel training with merge-buffer all-reduce, and zero-copy leading-axis slice views.

**Documentation and paper artifacts (done):**
- **`lowering_and_inlining.md` audit** (#296) — the lowering/optimization docs were fleshed out alongside a `low_level.ml` audit.
- **Workshop article:** `docs/ocannl_workshop_article_human.md`, LaTeX source, and rendered PDF.
- **Formal core technical report:** `docs/ocannl-formal-core-technical-report.latex` (the authoritative source) and its rendered PDF, covering the core shape/projection inference proof effort.
- **Shape constraint generation notes:** `docs/shape-constraint-generation.md`, documenting the front-end elaboration boundary from `shape.ml` into core constraints.

**Deferred after v0.7:**
- **Tensor-node ID namespaces** (#372).
- **`Local_scope` initialization tracking** (#340).
- Remaining sharding/slicing extensions beyond the v0.7 data-parallel and zero-copy leading-axis foundation (#293 follow-ups).
- Inlining stretch goals: share one `for` loop across virtual tensors (#134); inline virtual nodes with non-linear index symbols (#133).

This release is the basis for the workshop paper examples: a clean context-based API (no hosted tensors), shape concatenation, a complete transformer with RoPE, and a written formal account of the core shape/projection inference machinery.

---

## v0.8 — July 13, 2026
**Theme: Parallel schedules and autotuning; AMD HIP backend**

GitHub milestone scope: *"GPU tiling and related optimizations in the polyhedral style, with heuristic syntactic metrics for now. HIP backend (AMD hardware)."*

> **Outcome vs. the original plan:** measured schedule search was pulled in one release early, and the matmul track continued through generated tensor-core instructions (#412). Follow-up schedule-quality work is assigned according to the current GitHub milestones below.

**Parallel schedules (done):**
- **Automatic GPU schedules** — CUDA and Metal kernels now parallelize by default (`automatic_gpu_schedule`): hardware axis types render to grid/block/thread loops with launch dimensions, barriers, and shared-memory tiles; per-backend `hardware_limits` validate block sizes, thread counts, and shared-memory use of every kernel.
- **Kernel fission** — routines split into multiple kernels at materialized cross-nest edges, with aligned cross-nest parallelism merging equal-geometry nests losslessly; Metal encodes fissioned steps as fused command-buffer segments.
- **CPU kernel-level parallelism** — the `cc` backend renders parallel loops through a thread pool by default; backends renamed to `cc` / `multidev_cc` (`sync_cc` / `multicore_cc` remain as deprecated aliases).
- **Matmul tiling and tensor cores** (#412) — register-tiled `Tile_mma` microkernels, SIMD vector-extension codegen with reduction chains (#468, #469), shared/packed staging, warp shuffles, CUDA WMMA/inline PTX, Metal simdgroup matrices, and HIP rocWMMA. The first tranche shipped here; the issue itself continued into v0.9 and was closed there.

**Autotuning (done — pulled into v0.8):**
- **Measured schedule search** — `Autotune.tune` searches canonical schedule candidates with execution-based timing: a digest-guarded schedule cache, per-segment schedules for fissioned routines, sketch seeding (e.g. matmul), and placement A/B tuning.

**AMD HIP backend (done)** (#411) — implemented via the standalone `hipjit` bindings (independent GitHub project and opam package, following the `cudajit`/`metal` pattern), mirroring the CUDA backend's code generation, memory management, and synchronization.

**Benchmarks and platforms (done):**
- **Cross-framework benchmark suite** — `benchmarks/` compares OCANNL against PyTorch (including `torch.compile`) and tinygrad (including BEAM search), gated on loss-parity; checked-in example reports for Metal, CUDA, and Windows/HIP feed the workshop article's benchmark appendix.
- **Windows** — the full test suite is green on the `cc` and `hip` backends; the CUDA backend was restored on Windows (NVRTC arch floors for half/bf16 intrinsics).
- **Megakernel exploration** (#318, done as a study); **Metal private mode** (#320, done).

**Deferred after v0.8:**
- **MSVC on the native-Windows C backend** (#313, closed as not planned) — Windows remains supported through mingw-w64.
- **AVX/AVX2 intrinsics** (#164, done) — the delivered CPU bundle uses pool-backed `Grid` rendering, probed SIMD compiler flags, and portable compiler vector extensions rather than architecture-specific intrinsic calls.
- Stretch / study items not taken up: `ggml` efficiency lessons (#163); restore CUDA `__constant__` arrays (#195); small-Transformer digit-addition reproduction (#427).

---

## v0.9 — August 3, 2026
**Theme: Schedule quality, deterministic parallelism, and convolution performance**

A research-heavy milestone, closed with all 44 assigned issues resolved. GitHub milestone scope: *"Program search with execution-based per-backend or aggregate-of-backends cost functions; broadening code-graph rewriting rules."*

**Search quality and schedule legality (done):**
- **Constraint-based schedule legality** (#494) — `Ir.Affine` and `Low_level.affine_accesses` expose loop boxes and access relations; conflict, coverage, fiber-cardinality and read-before-write queries drive shared-memory safety, fission, scratch validation, and a `Schedule.op_legality` oracle that prunes proven-illegal proposals.
- **Analytic cost model** (#491) — footprint/FLOP extraction, roofline lower bounds, per-backend envelopes, model-picked untuned defaults (`model_default_schedule`) and a keep-fraction pre-filter over sketch seeds, with calibration logging. Advisory throughout: candidates without model coverage are never dropped.
- **Cross-machine benchmark and tuning sweep** (#476), re-measured under #538 after the search changes — full Metal, CUDA and HIP columns from a wiped autotune cache, plus paired A/B legs. The checked-in reports under `benchmarks/` are the record.
- **Pad-to-tile scheduling** (#485), **static partitioning** (#508), and the **tf32 numerics policy** (#478); CUDA 13 / cudajit fixes (#482).

**Parallel execution and numerics (done):**
- **Deterministic split reductions** (#484) — two-pass tree combines with autotune seeding, extended by `Swap`-hoist composition (#537) so conv-gradient accumulations became reachable.
- **Mixed-precision training recipe** (#492) — precision-assignment policy, master weights with cast twins, dynamic loss scaling with a fused on-device gate, and forward-only reduced precision by load-time conversion.
- **Packed-uniform retirement** (#509) — the packed `uniform` became total over shapes, took over default parameter initialization, and gained lane-extract virtualization.
- Correct overlapping-window gradients for tropical/einmax1 reductions (#512), with the non-overlapping fast path restored (#527).

**Convolution performance (done):**
- Implicit-GEMM sketch families (#493), blocked tile flavors (#500), epilogue twins (#501), compact strided-row staging (#502), and clamped-window lowering for padded max-family pooling (#504).

**Search survivability (done — scope that emerged from the sweep):**
- **Typed candidate-failure containment** (#536) with the Metal, CUDA and HIP arms; **HIP scratch pre-validation** (#533); unparallelized GPU candidates refused rather than dispatched (#532); the decline census made complete (#541, #543); advisory-fallback and model-ranking fixes (#519, #522); GPU mma candidates made reachable (#521); benchmark matrix and parity-gate corrections (#523, #529, #538, #539); HIP tensor-core and memory-accounting fixes (#540, #542).
- Frontend and backend defects surfaced along the way: unary einsum specs with convolution indices (#515), CUDA's clang-only `0.0h` half literal (#518), and Metal bf16 uniform builtins writing raw bit patterns (#520).

**Examples, research, and dispositions:**
- CNN classifiers (#54), GPT-2 inference (#377), and the matmul-to-tensor-cores track (#412) closed here.
- Research: TVM (#242), [Tiramisu/Telamon](blog/tiramisu-telamon-optimization-space-pruning.md) (#267), [superoptimizers](research/superoptimizers.md) (#261), and Lean Attention (#263).
- Candle (#265), Petalisp/Caten (#306), and MSVC (#313) were evaluated and closed as not planned.

**Deferred out of v0.9:**
- CUDA/HIP graph capture (#488) moved to v1.0.

---

## v1.0 — August 13, 2026 (released)
**Theme: Advanced compiler tiers and schedule-quality follow-through**

Closed with all 49 assigned issues resolved. GitHub milestone scope: *"Branch-and-bound on the analytic cost model. Better performance: better tensor cores, algebraic rewrites (non-numeric-preserving), better beam search."* The completeness, ergonomics and safety goals originally under v1.0 moved to v1.1 and v1.2: v1.0 marks the compilation side reaching the shape argued for in [the compilation manifesto](compilation_manifesto.md).

**Advanced compiler tiers (done):**
- **Branch-and-bound schedule inference** (#514) — `Ir.Schedule_space` as a refinement tree over partial schedules, legality verdicts with witnesses deciding subtrees before any member is built, `Cost_model.completion_floor` as an admissible downward bound, the placement-space search with its enablement prior, and the staged tile lattice as corner-judged interval boxes. Delivered in phases 0–6, with a three-machine evaluation as its research output ([report](../benchmarks/report-gh514-eval.md)).
- **Inlining as a first-class, searchable schedule decision** (#555), on top of retiring the concrete-index tracer in favor of the affine access relations (#554); the analysis is shared across sibling candidate compiles (#560).
- CUDA tensor-core profile completeness (#481), software-pipelined double-buffered staging (#487), CUDA/HIP graph capture of the fissioned step (#488), and budget-driven rematerialization on top of the liveness planner (#498).
- CPU reduced precision: 16-bit storage with f32 compute (#517) and native fp16 arithmetic (#516).

**Schedule quality — the `gpt2_mini` arc (done):**
- The v0.9 sweep left `gpt2_mini` 72x off torch CUDA and unmoved by tuning or materialization (#531). Attributing the step (#531, [report](../benchmarks/report-gh531-profile.md)) put 70.2% of it in five kernels declined by one companion-coverage rule; judging that rule at the site's arity (#569) took the tuned step 107.4 → 52.4 ms on CUDA and 45.6 → 25.4 ms on HIP. Batched/rank-3 matmul sites are seeded (#528), so tensor cores are reachable on transformer workloads at all.
- CUDA bf16 mma timed scalar-fallback code under an mma label, because capability was keyed on the multiplicand pair rather than the accumulator format (#545); the tuner reports the untuned default's measured time as its honest reference point (#552); the search report names the winning candidate, and Metal's placement A/B was measured and found sound (#546, [report](../benchmarks/report-gh546-metal.md)).
- Conv-sketch tuning wins did not port across CPUs; the cause was pool heterogeneity rather than the seeds, and `cc` now restricts its worker pool to one core class on hybrid machines (#530, [proposal](design/gh-ocannl-530-pool-uniformity.md)). Device-memory accumulation during tuning and the placement-arm containment around it (#550), `bench_gpt` gate-cost legs (#551).
- Search-plumbing consolidation: intra-statement order in affine access paths (#561), a shared canonical-llc emission core (#563), pre-dispatch validation as its own contained phase (#564), interval narrowing from `If` conditions in `simplify_llc` (#566), barrier elision for same-anchor shared stages (#567), and the numerics policy entering the schedule cache key (#568).

**Frontend, configuration and diagnostics (done):**
- Shape inference: "close down when known" narrowed to the leaf-tensor rule it always was, with `stretch` requesting use-site resolution by name (#544).
- Config profiles `reproducible` / `performance` with picker-inherited precedence (#559); config startup chatter moved off stdout (#581).
- Routine name-clash policy established — status quo adequate, the correctness hazard being structurally solved and the residue debugging-quality only (#513).
- Site-targeted materialization: the capability exists twice over and ships nowhere measured (#558).

**Infrastructure:**
- CI moved to OCaml 5.5, Windows off the per-PR path onto a twice-weekly schedule, and the GPU backends onto a daily cross-machine sweep (`tools/sweep.sh`) — CI's runners have no GPU, so Metal, CUDA and HIP had never been covered there at all.

**Not taken up in v1.0, and where it went:**
- Fused attention via online softmax (#483) and the remaining convolution tiers — zero-nest workgroup geometry (#503) and Winograd (#505) — moved to v1.1, and from there to v1.2 in the late-August split. The `gpt2_mini` attribution retargeted #483 at 5.4% of the step at seq 128 (a plurality at native context), which is the trigger it now waits on.
- Roadmap-only ergonomics — concise merge-buffer transfer composition, execution-dependency tracking — remain unscheduled proposals.

Work that landed in this milestone before the v0.9 cutoff and shipped inside v0.9: safety, determinism and `%cd` simplification (#288, #247, #341, #348, #209), the tracing design (#160), `%op` inline-initializer scoping (#511), the mixed-precision cost diagnosis (#535), and the f16/bf16 defects — the reduction-identity cutoff (#547), the causal mask's sentinel (#548), and the GPU bfloat16 math builtins (#549).

---

## v1.0.1 — August 26, 2026 (released)
**Theme: Consolidation after v1.0 — search follow-through, inlining and reduction soundness, honest test and benchmark seams, and training-loop mechanics**

Planned and worked as "v1.1" until the August 26 renumbering. GitHub milestone scope: *"Consolidation after v1.0: the search follow-ups its evaluation filed, soundness of inlining and of reduction accumulators under every schedule, test and benchmark seams that cannot report a false pass, and the training-loop mechanics."* v1.0 brought the compiler's search to the shape [the manifesto](compilation_manifesto.md) argued for; v1.0.1 is where its claims became trustworthy. The milestone was first scoped as "performance carry-overs and algebraic rewrites", but the carry-overs that change numerics or close on a benchmark cell moved to the performance milestone (now v1.1) in the late-August split, and what the milestone actually filled with — 135 issues, most filed by PR review cycles — is the work of making a green result mean what it says: a pass that cannot be promoted into a golden, an environment variable that cannot be mistyped silently, an inlined computation that cannot lose its guard, a reduction whose width cannot depend on which schedule won.

**Search follow-through from the v1.0 evaluation (done)** — the deliberate consequence of v1.0 recording its nulls rather than shipping them as wins:
- Statically-decidable builder preconditions lifted into tree verdicts (#577), with the epilogue-fusion level factored into the family tree (#613); the envelope's memory leg made fittable (#578); a profitability term weighing enablement promotion (#579); the sketch-family trees extracted from `autotune.ml` (#580); family-tree decision labels as a typed protocol (#591).
- `Tile_mma` register tiling for narrow 16-bit operands (#575), and the cc SIMD residue it exposed: gcc `-O3` spilling the register tile (#614), the `-0.0`-normalizing A-splat (#615), FMA builtins above AVX2 width (#621), `cc_vector_bytes` capped at 32 (#648).
- The `gpt2_mini` residue: the `lm_head` segment fissioned apart from its `max_logits` reduction (#574), the Virtual residual stream's quadratic re-summation (#573), rank-4 q/k/v projection sites getting geometry on two axes (#643), the attention out projection matched as a matmul site (#683) with precision-neutral accumulator localization behind it (#693, −74% on the Metal `gpt2_mini` forward step), the HIP leg measured on the Radeon 8060S (#612).
- The autotuner's loop enumeration sees through accumulation mints (#666, #687); `Autotune.report` as a typed five-state outcome (#677); a chosen placement arm can be shipped and output-verified (#638).

**Soundness of inlining and of reductions (done):**
- Inlining: a guarded setter is rejected for virtualization rather than replayed without its `If` (#651), and a looped one rather than replayed without its repetition loop (#674), with which candidate shapes reject at store time pinned by a characterization test (#658); cross-routine inlined virtuals declare their leaf reads (#610), and a routine that optimizes to nothing is a legal empty result (#611); recompute-at-read semantics of deferred computations documented and guarded (#617, #618); a `Local_scope` over a materialized node no longer collapses silently (#681) nor races sibling reads (#584).
- Reductions: accumulator width no longer depends on which schedule was chosen (#639), the last schedule-dependent width at narrow storage resolved (#663), f32 accumulators localized without a widening request (#693); the pre-driver launch gate checks per-dimension block caps (#679).

**Seams that cannot report a false pass (done):**
- Verdicts: a test that decides its own verdict reports it through `Verdict` and exits nonzero (#601), with a ratchet against bare `printf "<claim>: %b"` (#668); generated-kernel assertions establish the artifact's provenance (#655); executed legs for the hand-built-IR virtualization tests (#589) over a shared `ll_test` library (#600), `Context.get_values` honest on Local placements (#599), access sets exposed for assertion (#590), and a compile-and-link seam for hand-built `Low_level.optimized` (#562).
- Configuration: one uppercase environment spelling, tracked by every dune rule (#628, #652, #605), a mistyped variable warns (#629), backend-pinned single-test probes are sound (#622), a backend-sensitive stanza cannot go undeclared (#659), `ocannl_config` deps are complete and git-tracked (#586, #597, #602), the consistency scan globs rather than lists (#592), startup stdout pinned clean (#593, #595); digest completeness over every codegen-affecting knob (#572); operand-evaluation conditionality encoded once (#582).
- Benchmarks and CI: result JSON records which pass produced `step_ms` (#644), fixtures are digested (#645), a diverged cell reports its divergence rather than a runner failure (#676); Windows CI runs under the Git Bash it was verified on (#661, #662); a non-compiling master cannot survive a merge (#694); one argv convention across `bin/` (#634); the Metal ops suite baseline green (#632); an `Ir.Ops` startup SIGBUS (#688).

**Training-loop mechanics (done):**
- LR schedules, global-norm clipping and gradient accumulation (#465); mmap-backed checkpoint loading with aligned payloads and zero-copy hosted arrays (#467, #587), its Windows arm verified (#588); `trainable_params` derived as distinct from "needs initialization" (#673), and params-driven helpers refusing a paramless loss rather than compiling empty routines (#670). The user-facing training *experience* — resumable checkpoints, tracking, plots — is v1.1.2.

**Closed in the final stretch:** whether the tinygrad BEAM and torch.compile cells need the two-pass protocol — measured, they do not (#675); post-finalization placement seams in `ll_test` (#631); the fault-injection inventory for resource-owning seams (#571); and the accumulator-width and reduction-forms arc (#639, #663, #664, #682, #693, #721, #722, #735).

**Moved out in the late-August split:** fused attention via online softmax (#483), zero-nest workgroup geometry (#503) and the Winograd conv rewrite (#505) are numerics-changing or benchmark-demonstrated work, which defines the performance milestone (now v1.1).

Quantization (#137, #271), the WebGPU/WASM target (#123), the LLVM backend (#200), the fork-based backend (#161), `strict` axis naming (#190), local let-bindings in `%cd` (#80), the DumPy/torchdim deep dive (#316), the Imbue training-in-the-large study (#270), and the Fleuret lecture examples (#216) were completed or dispositioned in this milestone.

---

## v1.0.2 — September 16, 2026 (released)
**Theme: Robustness and compiler elegance through shared structure**

Created in the August 26 renumbering to pull the robustness and engineering-hygiene backlog out
of the feature milestones, so refactoring issues were worked while they still described the code
they were filed against. The milestone closed with **175 issues**, all of them closed after the
1.0.1 tag; it had 55 open before the September 14 rebalance, which bounded the remainder to eight
compiler-structure and coverage issues and moved the rest past v1.1. See
[CHANGES.md](../CHANGES.md) for the release's entries.

**Robustness, landed through the milestone:**

- Reduction-width unification (#754), hardware-write cell separation (#950/#959), Metal's
  device-memory barrier fence (the fence half of #963), matching CPU/GPU half initialization
  (#951), and avoiding tiny repeated CPU pool dispatch (#933).
- Explicit C renderer state (#769), replayable tensor code (#955), wide-index routine logging
  (#953), and partial autotune reports that preserve admitted work (#962/#972).
- The earlier cache, merge-buffer dependency, optimizer, API and precision fixes are recorded
  in [CHANGES.md](../CHANGES.md); they are no longer future-work checklists.
- Test-run launch consolidation and supported queries (#606/#671), verdict provenance
  (#908/#931/#968/#973), shared IR builders (#954), and restored Windows CI setup (#935).
  These improve release verification; they do not close the remaining analysis gaps.

**The eight compiler-structure and coverage issues shipped, and v1.1 starts.**

Compiler-side deduplication was kept in the milestone for its own sake: one expression of a
shared idea, with differences made explicit. All eight closed on September 14 (#604, #917, #630, #656, #875, #774, #770, #794): one
configuration resolver, one `Ops`-owned precision enumeration, one ordered `Low_level` access
traversal, one C builtins table compiled by host stubs and cc kernels alike, one warp-shuffle
stage description its own simulator consumes, one normalizing `Indexing.affine` construction with
a coverage proof behind initialization elision, and shared CUDA/HIP scalar semantics behind one
compilation driver for all four backends, with #794 supplying the vendor-arm compile coverage.

**Closed after that set, on the way to the tag:** emulated half narrowing rounding the interval
just above half of the smallest subnormal instead of flushing it (#981); the sweep's
machine-readable per-run record (#977); the dxg bridge's own kernel evidence as an
environment-red trigger (#979); and the `/dev/dxg` `-j` cap as a single source that manual GPU
suites get automatically (#983). The conflict-free einsum grammar landed alongside them
(`lukstafi/ocannl-staging` PR #712).

Testing-side refactorings and the wider consolidation backlog follow v1.1, in v1.1.1.

| Retain | Structural improvement |
|--------|------------------------|
| #770 + #794 | Express the common CUDA/HIP syntax and backend compilation structure once, with backend differences explicit; #794 supplies actual vendor-arm compile coverage for that refactoring. |
| #630 | Express evaluated-operand, guard and dead-code traversal semantics in a shared IR fold rather than reconstructing them in each walker. |
| #656 + #917 | Give shared C builtins and the renderer/test precision enumeration one source of truth. |
| #774 | Centralize affine normalization and enforce its invariant; put the issue's surjectivity reasoning on a principled footing. |
| #604 | Express configuration precedence through one resolver, with bootstrap differences represented as arguments. |
| #875 | Give the shuffle-stage sequence one renderer-owned description, also consumed by its simulator. Like #917, this spans implementation and tests rather than refactoring test infrastructure alone. |

The Assignments leaf-type split (#818) stays deferred until a new leaf constructor needs it;
its issue explicitly names that trigger. Scanner resolution, harness deduplication and report
plumbing remain after v1.1 unless an experiment exposes an immediate need.

**September 14 disposition of all 55 remaining issues:**

| Destination | Issues | Why / when to work them |
|-------------|--------|------------------------|
| v1.0.2, compiler elegance and coverage (8) | #770, #794, #630, #656, #917, #774, #604, #875 | The bounded deduplication and compile-coverage set above. |
| v1.1, alongside affected experiments (5) | #963, #975, #833, #834, #922 | Scheduling legality, candidate ownership, timing-objective evidence and calibration accounting support the work v1.1 will exercise. They are not a five-issue entrance exam: take each with the feature or measurement that needs it. |
| v1.1, lower-priority performance evidence (2) | #594, #819 | Per-device cache identity and cache-hit benefit measurement fit the performance theme. Neither blocks the single-GPU fleet's initial experiments. |
| v1.1.2 (2) | #793, #777 | Explicit persistent optimizer state and computed-value observability support the training/debugging experience. The current SGD materialization fix is already landed. |
| v1.1.1, trigger-gated (2) | #695, #966 | PPX migration depends on the upstream AST release; legacy-lock deletion follows its retirement trigger, with October 10 the sequencing plan's proposed date. |
| v1.1.1, post-performance consolidation (24) | #603, #607, #609, #625, #641, #642, #660, #672, #678, #705, #707, #778, #797, #798, #799, #818, #907, #910, #911, #913, #914, #915, #916, #920 | Scanner and harness refactoring, diagnostics and remaining IR/API work. Renderer/backend deduplication itself is retained in v1.0.2. |
| v1.1.1 (12 more) | #928, #929, #940, #596, #926, #919, #921, #932, #942, #946, #918, #934 | Symbolic-extent/API guard work, evidence meta-checks, historical report provenance and tooling/docs improvements. Pull a bounded fix forward only if a chosen v1.1 workload actually depends on it. |

The concrete boundary matters. #928 → #929 concerns symbolic-extent semantics and gradients;
start the performance comparisons at fixed extents unless an experiment needs dynamic ones.
#940 concerns forgotten launch assignments; explicitly initialize bindings in those experiments
while the stronger production API waits. #919 concerns historical Metal fixtures: use newly
recorded fixture provenance for v1.1 measurements, without presenting old numbers as matched
controls. #596 and #926 improve verification machinery, but no current defect requires making
their generalization a prerequisite to a measured compiler improvement.

Within v1.1, #963's Metal device-memory fence is already fixed; the remaining barrier-region
analysis matters when new schedules cross its boundary. Establish legality for the schedules a
feature proposes, using a conservative refusal where necessary, instead of front-loading a
general analysis. #975 is a suspected callback-cleanup gap, not a measured leak: investigate it
when exercising tuning callbacks. #794's real select-arm compile checks accompany #770 in
v1.0.2; hosted Metal CI evaluation (#942) need not precede them. #833/#834 should share
measurement sessions with the performance work, and #922 belongs with calibration consumers.

The redistribution leaves **eight open issues in v1.0.2, 37 in v1.1, 38 in the new v1.1.1,
17 in the renamed v1.1.2 and seven in v1.2**. The new consolidation milestone is a queue to
prioritize after performance work, not a promise to clear all 38 issues.
This rebalance does not cut a release or close the v1.0.2 milestone; tagging remains separate.

**At the September 16 tag** those counts read **none open in v1.0.2, 37 in v1.1, 46 in v1.1.1,
17 in v1.1.2 and seven in v1.2**: the eight retained issues closed, and v1.1.1 grew by the
follow-ups the v1.0.2 review cycles filed against it.

---

## v1.1 — October 4, 2026 (released)
**Theme: Fused attention and better transformer scheduling**

The release delivers online-softmax attention, fused backward, block-tiled matrix-unit rendering,
improved GPU scheduling and fission, and more reliable tuning and benchmark evidence.
Convolutional workloads and CPU kernel and sketch economy continue in v1.1.2.

The milestone's original goal — performance-chasing in the `approximate` profile on transformer
workloads — remains unfinished. The completed measurements support a release of the compiler
features with bounded speed and memory wins, rather than a universal approximate-profile speedup.
The profile remains an opt-in numerics regime with workload-dependent tradeoffs. Passing a parity
envelope establishes acceptance of a configuration; it does not establish that it is faster.
The benchmark's `exact` label is a comparison regime, not a bitwise floating-point guarantee:
#998's separation of rounding-changing simplifications remains open, as does #720's broader
benchmark coverage. Release scope does not close or reassign those issues.

**Delivered since the September 15 roadmap edit:**

- **Online-softmax forward, fused backward and block-tiled attention** (#483, #1002, #1003;
  staging PRs [#737](https://github.com/lukstafi/ocannl-staging/pull/737),
  [#885](https://github.com/lukstafi/ocannl-staging/pull/885),
  [#892](https://github.com/lukstafi/ocannl-staging/pull/892),
  [#905](https://github.com/lukstafi/ocannl-staging/pull/905)). The forward fold renders both
  contractions on supported GPU matrix units; fused backward removes quadratic gradient buffers.
  Its portable implementation can trade latency for memory. High-level cumulative/top-k operations
  (#952) remain consumer work; general scan licences and schedule-chosen block geometry
  (#1122/#1123) remain in v1.2.
- **GPU launch geometry and fission** (#995, #728, #1133, #1126, #1124): map longer parallel chains,
  preserve each statement's mapping when deciding whether to merge kernels, and reach channel
  lanes through the fused-backward reduction. The cooperative reduction policy is enabled by
  device capability on Metal/CUDA and conservatively refused on HIP. These improvements also
  benefit composed attention in the exact regime.
- **Placement and register-tile follow-through**: footprint-scoped scratch materialization
  (#616, [PR #750](https://github.com/lukstafi/ocannl-staging/pull/750)), persistent placement
  decisions (#786), vectorized register-tile remainders (#620), model-ranked register geometry
  and emitted-geometry census (#947/#948). The #1099 measurement rejected an unhelpful C-traffic
  ranking term; [PR #933](https://github.com/lukstafi/ocannl-staging/pull/933) changes research
  documentation, and the tail tie rule remains #1180.
- **Backend precision and execution**: Metal f16 inputs with f32 storage (#923), CUDA
  persistent-fragment wide-f16 destinations (#925), HIP wide bf16 accumulation (#838), native
  HIP matrix-unit support and pool addressing corrections (#1032, #344), plus scoped inline-PTX
  temporaries (#1073). These are supported rendering paths, not a claim that every benchmark
  schedule uses matrix units.
- **Tuning and benchmark evidence**: concrete per-device cache identity (#594), cache-hit benefit
  measurement (#819), completed timing-objective/session-cost studies (#833/#834), bounded
  calibration and failed-candidate cleanup, a census of the shipped training step (#1170), timed
  allocation peaks (#1006), regime/parity provenance and explicit skipped cells. The development
  `simplify_fp_algebra` selector landed in [PR #935](https://github.com/lukstafi/ocannl-staging/pull/935)
  for #998's ablation; its default and the production profile policies retain current behavior.

**What the measurements establish:**

The completed [cross-framework comparison with a same-night August anchor](../benchmarks/report-tagline-gpt2.md)
(#1181) measured tuned f32 `gpt2_mini` inference at one geometry: batch 8, sequence 128,
four layers, d_model 256. The October 3/4 campaign rebuilt and re-measured August commit
`7014dc44` alongside master `a723dc5b` on each box; this is **not a v1.0.2-to-v1.1 comparison**.

| Backend and device | Exact latency | Approximate latency | Approximate vs exact | Exact speedup over same-night August anchor |
|---|---|---|---|---|
| CUDA, RTX 5070 Ti Laptop (discrete) | 3.504 ms | 4.493 ms | 28% slower | 2.02× |
| Metal, M4 Max (unified) | 8.334 ms | 7.457 ms | 11% lower latency | 1.31× |
| HIP, Radeon 8060S/gfx1151 (unified) | 4.757 ms | 4.692 ms | Effectively neutral | 1.66× |
| HIP, RX 7700S/gfx1102 (discrete) | Not quotable | Not quotable | Not established | Not established |

With OCANNL exact and PyTorch exact-pinned, CUDA remains 3.41× slower than `torch.compile`
and 2.18× slower than tinygrad BEAM=2 (which has no exact pin); Metal remains 4.40× and 4.04× slower respectively. Unified-memory HIP is
1.54× slower than tinygrad BEAM=2, with no PyTorch ratio because that box's ROCm wheel
segfaulted. Discrete-HIP master timing processes kept searching uncached arms, so none passed
the clean-replay provenance gate. The report retains those diagnostics without quoting a
master result. Training was smoke-only, with no controlled training comparison. These are
whole-profile measurements, not an isolated attribution to fused attention or TF32.

- **Approximate CUDA acceptance is complete** (#719). The September 27 native RTX 5070 Ti
  tuned row passed both the approximate and exact envelopes, but took **6.900 ms versus
  6.271 ms exact**. These whole-profile searches differ in program and search settings;
  the result does not isolate TF32. The [issue's acceptance report](https://github.com/ahrefs/ocannl/issues/719)
  records the search cost and deliberately skipped CPU tuning cells.
- **The attention features have useful bounded wins.** The
  [block-fold ablation](../benchmarks/report-gh1003-block-fold.md), on a September 28 M4 Max build,
  measured seq1024 inference at **0.483× composed latency**, with requested memory **91–96 MiB
  across the sequence endpoints versus 124–353 MiB composed**. The
  [fused-backward report](../benchmarks/report-gh1002-fused-backward.md) records seq1024 training
  memory falling from **689 to 305 MiB** with scores stored, alongside a Metal latency regression
  on that build. Later scheduling fixes and whole-profile sweeps have their own baselines.
- **The latest transformer sweep is mixed** ([#720 report](../benchmarks/report-gh720-transformer.md),
  October 3). Default f32 approximate is slower on all eight HIP endpoints; base inference is
  **20.024 versus 17.695 ms exact**. Metal inference improves at the three sequence endpoints,
  including **22.572 versus 28.784 ms at seq1024**, while base training is **70.631 versus
  70.162 ms**. These are untuned whole-profile comparisons on separately stamped HIP/Metal
  revisions, not isolated rewrite effects or a controlled cross-backend ranking.
- **HIP block-fold policy now uses a measured fallback** (#1171,
  [PR #939](https://github.com/lukstafi/ocannl-staging/pull/939)). `online_softmax_block=auto`
  resolves to two-pass on HIP and unmeasured targets, keeping block 16 on CUDA, Metal and CPU.
  Cached gfx1151 confirmation measured **4.812 ms resolved approximate, 6.937 ms forced block 16,
  4.552 ms exact**. That evidence is from unified memory; discrete gfx1102 confirmation remains
  #1184. The fallback avoids the measured regression without promising a profile-wide win.

**Release boundary and remaining work:**

The October 3 sweep found exact HIP f16 failures at base training and seq1024 inference/training
(#1182), and falling per-token training throughput at batch256 on HIP and Metal (#1183).
Ten requested CPU f32 cells timed out and 28 reduced-format cells were deliberately skipped;
#720 remains partially reported. The completed #1181 report adds the controlled inference
comparison above, while CUDA approximate performance (#1194), discrete-HIP fallback confirmation
(#1184), HIP f16 failures (#1182), and large-batch scaling (#1183) remain follow-ups. A complete
cross-framework matrix or a universal approximate speedup is therefore not a release claim.

For #998, measurements support separating optional float algebra from integer-power lowering:
the latter is currently required for finite CUDA GPT training under NVRTC fast math. The compiler
split is still outstanding. Q/K/V zero-init folding (#1175, PR #934) was **reverted by
[PR #941](https://github.com/lukstafi/ocannl-staging/pull/941)** after doubling tuned CUDA forward
latency; it is excluded from the delivered feature list. The release includes the completed measurements
and carries the remaining limitations explicitly; the original approximate-performance goal
and the pending compiler split are not presented as complete.

---

## v1.1.1 — October 15, 2026 (released)
**Theme: Consolidation after the transformer work**

GitHub scope was testing-side refactorings, scanner maintenance, diagnostics, stable goldens,
test tooling and remaining IR/API work. The milestone did not converge by count: the waves that
closed its issues filed follow-ups about as fast (46 open at the v1.0.2 tag, 127 on October 13 after
178 closures). The October 13 rebalance therefore released it as a **bounded set**, against a
release gate rather than an empty queue; 131 issues closed between the v1.1 tag and this one.
The gate was met:

- **CI green on master**: the scheduled-run reds (#1271; the Windows cluster #1228, #1195, #1223)
  are fixed, and an OCaml 5.3 leg runs at PR time (#1267).
- **The soundness finds** are fixed: aligned-chain dependence checks across nests (#1282),
  `Sub_axis` in `Schedule.terms_of_index` (#1293), and executed tensorized seeds that decline to
  scalar code (#1283).
- **The full-step training comparison** for #1183 was re-run. The backward-contraction sketches
  (staging PR [#1041](https://github.com/lukstafi/ocannl-staging/pull/1041)) take the tuned
  `gpt2_mini_train` batch-8 step on CUDA from 23.48 to 15.51 ms, narrowing torch CUDA eager's lead
  from 4.35× to 2.88×. Untuned, torch remains about 9× faster on CUDA at batch 8 and 256, and
  5.1–6.4× faster on HIP at batch 256. A tuned batch-256 step cannot be searched on a 12 GiB card,
  because the search keeps the incumbent's buffers resident beside each challenger.

Every leftover moved to v1.2.1 at release prep, beside the D3 items moved there on October 13:
the rounding-changing algebra split (#998), earlier composite formation (#1138), codegen-chosen
privatize width (#1151), the out-projection coalesce (#1279), half pack loads on the GPU packed
path (#1295), and cross-statement conflicts on a pinned device cell (#963, from v1.2). The
training-gap follow-ups from #1183 are there too: a reuse-tiled untuned default for contractions
(#1324, with the cost-model route #1253), the remaining non-matmul gradient reductions (#1325), the
search's device-memory wall (#1326) and whole-step HIP compile cost (#1314). The PPX migration
(#695) remains upstream-release-gated; legacy-lock retirement (#966) remains tied to its
documented trigger.

---

## v1.1.2 — October 25, 2026 (released)
**Theme: Performance beyond transformers**

Created in the September 29 split. Each compiler improvement closed with a before/after benchmark
cell, and several of those cells are measured nulls. All of the milestone's issues closed except
per-site flip-chain profitability (#717), which moved to v1.2.2 to wait for a workload whose
tensorization sites disagree. The release went through the CI gate: scheduled Windows and OCaml 5.3
floor runs green, and a forced cross-machine `@slow` sweep passing on all six units (cc and Metal
on M4 Max, CUDA, HIP on two boxes, multidev_cc). Windows had been red since October 17 for six
unrelated Windows-only causes, found and fixed on a box rebooted into Windows (#1411, #1589). The
floor job needed a ceiling sized for its unsharded suite and a fixture readable by 5.3 (#1588).
Over 220 issues closed between the v1.1.1 tag and this one.

- **Reduced ResNet-style benchmark** (#1161): `cifar_resnet` at batch 64 and 1, with padded 3×3
  convolution, residual adds and strided 1×1 shortcuts. Second-reader staging (#1147) puts the tuned
  cc step at 67.4 ms against torch CPU eager's 99.4 ms on an M4 Max. On GPUs, untuned, torch is
  22–141× faster; tuned GPU cells remain to be taken.
- **Convolution compiler work**: Winograd F(2×2, 3×3) (#505) makes the untuned cc step 2.22×
  faster under `approximate`, at about twice the peak memory, and is neutral on Metal. The conv
  family tree (#697), zeroed-site seeds (#503) and batch-1 strided 1×1 seeds (#1148) widened
  coverage and measured neutral.
- **CPU kernel and sketch economy**: non-dividing packed GEBP (#627), pad-waste pruning (#740)
  cutting conv search time by 17–45%, and hermetic `bin/` benchmark drivers (#743). CPU blocktile
  padding (#741) was measured as sound but never winning, and was not landed.
- **Beyond the milestone**: the untuned GPU training default now seeds a register-tiled plan and
  splits narrow reductions (#1324, #1325, #1412, #1413, #1414). This takes the untuned CUDA
  `gpt2_mini_train` batch-256 step from 1720.6 to about 313 ms. Tuned search gained wall-clock
  budgets (#1409, #1440), refuses arms that cannot fit before codegen (#1487, #1493), and ships the
  crown it timed (#1480). Rounding-changing float algebra became opt-in (#998), and a self-operand
  bug that computed only the diagonal of `m * m` was fixed (#1476).

---

## v1.1.3 — October 29, 2026 (released)
**Theme: The training experience a newcomer meets**

Renamed from v1.1.2 in the September 29 split, and cut on October 13 to what the v1.2
demonstration's newcomer path needs. Every issue the milestone held at the tag closed. Experiment
tracking (#122) moved to v1.2.2 on October 29, and cumulative/top-k operations (#952) moved to v1.2
on October 28. The lineage composition check (#1724) joined during the release wave. About 137
issues closed between the v1.1.2 tag and this one, most of them in v1.2.1.

- [x] Resumable checkpoints (#96): `Ocannl.Checkpoint` stops and resumes a training loop in a
  fresh process with a bit-identical continuation. Plot legends and axis ticks (#103).
- [x] Explicit persistent optimizer state (#793): read-before-write is declared by the update
  operator, not a label match. Computed-value observability (#777): a context reads a virtual
  node by recomputing it, `Context.observability` classifies an unreadable one up front, and the
  for-print proxies retired.
- [x] Routine composition checked per lineage (#1724): a duplicate compile is refused, and so is
  a backprop whose upstream gradient no routine owns, so `forward_once` no longer drops gradient
  silently.
- [x] Interfaces for `lib/` (#1010), so the user-facing surface is stated rather than arguable
  (shipped in v1.1.2).
- [x] **Recovery for REPL and notebook use** (#1301): a failed tensor construction taints the
  session instead of silently corrupting the next one, and `rewind_to_last_closure` discards the
  open state. It relies on closure being a commit: `finish_inference` is global and empties the
  solver, and a closed tensor cannot be spoiled by a later failed inference. A guard on writes to
  closed shapes makes that premise enforced rather than assumed. (Shipped in v1.1.2.)
- [x] MobileNet width multiplier (#880), shipped in v1.1.2.
- **Beyond the milestone**: per-nest cc parallelism (#1458) makes the untuned `cifar_resnet` cc
  step 2.2–3.65× faster on three CPUs. Kernel code caches on cc, CUDA and Metal (#1525, #1529,
  #1605) roughly halve a tuning candidate's compile. Launch parameters start unassigned and
  are refused rather than run at 0 (#940, #1629).

**Moved to v1.2.2 on October 13**: model surgery (#33), LSTM (#60), Bonsai RNN (#182), digit
addition (#427), BERT/ModernBERT (#297), DisTrO (#278), Gemma 3 with real weights (#570), the
Simply/NanoDO study (#435), inference plugins/binaries (#97), Polars (#219), krnl/autograph
(#277), mmap-backed checkpoint zero-copy (#585), async-copy staging (#576), and pressure-aware
memory policy (#565).

---

## v1.3 — December 31, 2026 (released January 2, 2027)
**Theme: Compiler architecture and consolidation**

This section compares v1.3 with 1.2.1. [CHANGES.md](../CHANGES.md) lists the changes one by one.

### What you gain

- **Fewer silently wrong results.** Each of these computed without an error in 1.2.1: the gradient
  of `/.` with a broadcast numerator (#3119), `x =:- w` storing `w` (#3245), `tanh` in double
  precision on the CPU (#3120), tensors whose specs have axes before the row variable
  (lukstafi/ocannl-staging#2906), a value copied on Metal right after it was written (#3175), and
  comparisons inlined into half-precision sums on CUDA (#2808).
- **You say what you need from a compile, not from a tensor.** A list of requests, passed to the
  compile, says which values to store and which to read from the host (#1000). Two compiles of one
  graph can ask for different things, and neither changes the other.
- **Per-example statistics broadcast the way they read.** `x - (x ++ "bt|h => b|h")` subtracts each
  example's own sum, and `~` in a spec says where later broadcasting may add axes (#2983).
- **A tuned schedule can be pinned.** With `autotune_pin_dir=<dir>`, a search stores its winner and
  later processes replay it without timing anything (#2797).
- **Clearer refusals.** An unsized parameter is named (#2680), about 20 settings refuse a malformed
  value by name (#2626, #2648, #2957), and a bad einsum capture or stride is reported at its string
  (#2714, #2756).
- **A compiler that is easier to read and extend.** Placement decisions are values of one compile
  (#1000), legality is judged on one path (#1463), `arrayjit` no longer contains the context layer
  (#852), and the largest source files are split into layered modules (#2666).

Nobody has measured v1.3 against 1.2.1 as a whole, so expect no general speed-up. Changes that were
measured one at a time are under *Measured* below.

### Upgrading from 1.2.1

Read the first table even if your program compiles: these changes give no error, and the table lists
only the cases we know of. Each row of it, and each message quoted below, was checked by running the
same program on 1.2.1 and on `master`, on the `cc` backend.

**1. Programs that still compile and give different numbers**

| You wrote | 1.2.1 | 1.3 | To keep the 1.2.1 result |
|---|---|---|---|
| A tensor with fewer batch axes, broadcast into more: `x - (x ++ "bt\|h => b\|h")` | its batch axes match the last ones | they match the first ones | `"bt\|h => ~b\|h"` |
| A statistic over the first batch axis: `x - (x ++ "bt\|h => t\|h")` | subtracted at its own position `t`, as meant | subtracted along the other axis | `"bt\|h => ~t\|h"` |
| A causal mask or position table: `NTDSL.init ~b:[ seq ] ...` | varies with the last batch axis | varies with the first | `` NTDSL.init ~batch_alignment:`Suffix ~b:[ seq ] ... `` |
| `x =:+ x * y ~logic:"."`, or another initializing accumulation that reads its target, on axes of fixed size with one value per cell | the product of the old contents | the target is cleared first, so `x` reads as 0 (as 1 for `=:*`, as minus infinity for `=:@^`) | `x =: x * y ~logic:"."` |
| `x =:- w`, and `=:/`, `=:**`, `=:\|\|`, `=:&&`, with each cell written once | `w` | `-w`; `1 / w`; 1; 0 or 1 | `x =: w` |
| Two `_` in an einsum spec: `"i _ => _ i"` | one axis, so a transpose | two axes: a sum over the first | a letter: `"ij => ji"` |
| `NTDSL.O.(x **. 2.0)` inside `%op`, or `NTDSL.O.( ... )` around a result in `[%%extend_dsls]` | the gradient goes through | no gradient | drop the `NTDSL.O` |
| `TDSL.O.( ... )` around a result in `[%%extend_dsls]`, used through the extended `NTDSL` | no gradient | the gradient goes through | drop the `TDSL.O` |
| An operator such as `**.`, bound inside your own `%op` definition | the DSL's operator was called | yours is called | rename or remove your binding |

The first three rows matter most. Where the two batch sizes differ, the program is refused with a
shape error. Where they are equal, for example a batch of 8 sequences of length 8, it runs and reads
other cells.

- The position encodings of `Nn_blocks` are already adjusted. A causal mask that you build and pass to
  its attention or decoder blocks is not: add `` ~batch_alignment:`Suffix `` to it.
- For a literal, or any tensor you already have, write `m ++ "b|h => ~b|h"`.
- A spec that names the batch axis sets the alignment again, so `"t|h => t|h"` undoes a
  `` `Suffix ``. Put the `~` in that spec too.

For the notation, see [Syntax of the generalized einsum notation](syntax_extensions.md#syntax-of-the-generalized-einsum-notation).

Rewrite `x =:+ x * y` to `=:` only where 1.2.1 gave you the product. On an axis with a symbolic size, or
where several values are added into one cell, 1.2.1 cleared `x` first as well, so nothing changes there.

Results also change where 1.2.1 was wrong (the list under *What you gain*). If your model divides
`1.0` or another broadcast value by a parameter or by something computed from one, its gradients
were wrong, and it is worth training it again. One side effect: for a quotient with an explicit
`~spec` in single precision, the gradient now overflows to infinity when the denominator is below about
2^-64 (5e-20) in magnitude. Plain `/.` is not affected.

`Parallel.data_parallel` without `~backend_name` used the CPU when no `backend` was set. It now takes
the first of Metal, CUDA, HIP and CPU that is present (#2801). To stay on the CPU, run with
`OCANNL_BACKEND=cc` or name `cc` as the backend in `ocannl_config`.

**2. Programs that stop with a new error when they run**

*Reading a computed value.* `Context.get_values`, `to_host`, `Persistence.save` and the like refuse an
intermediate value unless the compile that produces it asked for it:

```
Context.to_host: node h was not requested as observable in its producing compile. Pass ~requests:[ (tn, Observe) ] to that compile, or copy from an authorized source.
```

You need no request for parameters, literals, host data and values you uploaded. The `Train` helpers add
the request for you for the loss and the parameter gradients (`Train.grad_update`), for the tensor given
to `Train.forward` or `forward_once`, and for the final results of a `Train.to_routine`, meaning those
that nothing later in the routine reads. For the rest, also when you write the computation yourself and
call `Context.compile`, pass one:

```ocaml
open Base
open Ocannl
open Nn_blocks.DSL_modules

let () =
  let x = TDSL.init ~l:"x" ~prec:Ir.Ops.single ~o:[ 2 ] ~f:(fun i -> Float.of_int (i.(0) + 1)) () in
  let%op h = x *. x in
  let%op loss = h ++ "i => 0" in
  let ctx = Train.forward_once ~requests:[ (h.value, Observe) ] (Context.auto ()) loss in
  Array.iter (Context.get_values ctx h.value) ~f:(Stdio.printf "%g\n")
```

`Context.compile`, `Train.to_routine` and `Train.run_once` take the same argument.
`Ir.Assignments.with_requests` attaches requests to a computation that someone else compiles.
Printing does not raise; it shows `<not-observed>`. If you wrote an optimizer by hand and save its
moments with `Checkpoint.save`, ask for `Observe` on each moment; the SGD and Adam examples of the
[migration guide](migration_guide.md) show how.

*An optimizer step beside an initializing accumulation.* If one routine both steps a tensor and
rebuilds it with `=:+` or a similar operator, the compile may now be refused. The message begins:

```
Context.compile (step): this computation writes nodes meaning the write to last (an optimizer step, gh-ocannl-2027) and also re-establishes them without reading them, so each run undoes the step: p.
```

Write `p =: p * y ~logic:"."` in place of `p =:+ p * y ~logic:"."`. **Do not just move the accumulation
behind the gradient computation.** With some losses that is refused too. With others, such as
`p *. p`, it is accepted, the step is lost, and `p` is 0 after every run. The rewrites for slices are
in [#3244](https://github.com/ahrefs/ocannl/issues/3244#issuecomment-8249348029).

*Other refusals:*

- An output dimension that disagrees with the array given to `TDSL.wrap` (#2633), and an unpadded
  window whose kernel size is zero or less (#2914).
- An attention mask that has a batch axis its input lacks (#2983). Give the input that axis.
- A malformed setting: `OCANNL: invalid setting ocannl_<key>="<value>": expected <kind>`. Zero for
  `cc_grid_private_bytes_cap`, which 1.2.1 read as the default, is refused too; remove the line.

**3. Programs that no longer compile**

Start with the `dune` file. The three libraries `arrayjit.context`, `arrayjit.autotune` and
`arrayjit.memory_budget` are now one. Name it once, even if you used several of them:

```
(executable
 (name train)
 (libraries neural_nets_lib neural_nets_lib.context base stdio)
 (preprocess
  (pps neural_nets_lib.ppx_ocannl)))
```

`Assignments` moved with them. In a file that opens `DSL_modules`, `Ir.Assignments` still works. In
other files write `Assignments`.

Then the common changes in code:

| 1.2.1 | 1.3 |
|---|---|
| `Train.set_materialized t.value` | `~requests:[ (t.value, Materialize) ]` on the compile; add `(t.value, Observe)` to read it from the host |
| `Train.set_virtual t.value` | `~requests:[ (t.value, Require_virtual) ]`; add `(t.value, Observe)` to read it from the host |
| `Train.every_non_literal_materialized t` | `~requests:(Train.materialize_non_literals t)`; add `Observe` for each value you read |
| `Train.CDSL.single`, `double`, `half` | `Ir.Ops.single`, `double`, `half` |
| `Train.CDSL.virtualize_settings.f <- v` | `(Train.CDSL.virtualize_settings ()).f <- v` |
| `Tensor.debug_name t` used as a string | print it with `%a` and `Ir.Tnode.Debug_name.pp` |
| `Lazy.force tn.dims` used as an array | `Ir.Tnode.dims_array tn` |
| A hand-written initializer or other `Tensor.op_fun` | accept `?node_label` right after `?label`, and pass it on |
| `Tensor.print ~force:...` | drop the argument; it did nothing |
| `~fetch_op:(Ir.Assignments.Constant v)` in `NTDSL.term` and the like | `~fetch_op:(Constant v)` |
| A local function named like a DSL one (`relu`, `add`) that heads the result of a `%op` function | accept `?node_label` too |
| `["A"]` or `["in"]` as an einsum capture | a lowercase name that is not an OCaml keyword |
| In `[%%extend_dsls]`, a result under the `O` of a DSL that lacks the function it calls (`Unbound value`): `Plain.NTDSL.O.(dbl x)`, with `dbl` from your own earlier extension and `Plain` for `Operation.DSL_modules` | open your extension and write `dbl x`, or `NTDSL.O.(dbl x)` to cut the gradient (#3272) |

A file that opened `Base` only to make `%op` compile now gets an unused-open warning. Delete the
open.

If you use the compiler directly (`Ir.Low_level`, `Ir.Schedule`, `Autotune`, `Row`, `Shape`), expect
more: index vectors, node records and placements are immutable, and schedule builders return a
`Result.t`. *Changed* and *Retired API* in [CHANGES.md](../CHANGES.md) give the new names. Backends
outside the repository need the same care.

**4. Installation, caches and settings**

- Run `opam update` first. With a package list older than December, the installation ends with
  "Missing dependency: `ppx_minidebug >= 3.2.0`, no matching version".
- v1.3 is installed from git, as 1.2.1 was, and brings its own pins. On CUDA and HIP the pinned
  `cudajit` and `hipjit` are required: the backends call a function that no tagged version has yet.
- The first tuned run searches again, because 1.2.1's caches are not reused.
- `build_files/` and `log_files/` are emptied at the first write, not at start-up (#2570). A script
  that relied on the start of a program to empty them must do it itself.
- Remove `enable_device_only` and `gpu_default_seed_narrow_storage` from `ocannl_config`. They had no
  effect, and now print a warning.

### The rest

- [x] The pipeline question (#1000): a placement is an open value during a compile and a sealed one
  afterwards, and reading it no longer decides it. Each context keeps its own decisions, so an older
  context can be used again without copying anything.
- [x] Legality (#1463): refusals are typed values, and a kernel is rendered only after one check has
  judged it. The older analysis remains as an optional cross-check (`legality_crosscheck`).
- [x] The re-layering (#852): `Assignments`, `Context` and the tuner's driver live above `arrayjit`.
- [x] The consolidation arc (#2666): every row of the December audit's plan is done or struck. CUDA
  and HIP now share their driver layer: memory slabs, graph capture, launches and transfers.
- [x] The names a definition binds itself are the ones `%op` and `%%extend_dsls` call, where they
  silently called the DSL's (#3200, #3212, #3226).
- [x] The tuner checks that the kernel it ships is the one it timed (#3096), and its timings on
  discrete AMD GPUs use the queue alignment they were meant to have (#3095).
- [x] Errors and interrupts: Ctrl-C and out-of-memory end a search (#2793), and memory that a GPU
  driver refused to free is freed later (#2792).

627 issues were completed between the 1.2.1 tag and January 1, 124 of them in the v1.3 milestone.

### Measured

No benchmark report was made for v1.3, and no figure compares it with 1.2.1 as a whole. The README's
comparison with PyTorch and tinygrad is still the one made at the 1.2 tag. Each figure below compares
one change with its absence, without tuning: the code just before it, or the setting turned off.

| What was timed | Machine | Before | After | Applies when |
|---|---|---|---|---|
| One `gpt2_mini` inference step, batch 8x128, f16 (#1663) | RTX 5070 Ti Laptop (CUDA) | 4.20 ms | 2.25 ms | `model_default_schedule` and `model_default_tensorize` are on |
| The same, one training step | the same | 8.24 ms | 8.22 ms | the same |
| One kernel: an attention `q`/`k`/`v` projection with its bias and activation (#3209) | RTX 5070 Ti Laptop (CUDA) | 1 | 0.64 to 0.74, at three of five sizes | `performance` or `approximate` profile |
| The same kernel | RX 7700S (HIP) | 1 | 0.39 to 0.70, at four of five sizes | the same |
| One kernel: an fp8 matrix multiply, 8192x32x4096 (#2543) | RTX 5070 Ti Laptop (CUDA) | 1 | 0.36 | `model_default_tensorize` is on |

The first row removes a slowdown rather than adding speed: with `model_default_tensorize` off, that step
already took 2.25 ms. For the attention kernel, the sizes not counted keep the schedule they had. On a Radeon 8060S the
choice changes at one of the five sizes, and its speed was not measured.

Winograd convolution (on under `approximate`) now needs about as much memory as direct convolution.
One untuned `cifar_resnet` training step at batch 64 takes 0.85 of the direct form's time on the RTX
5070 Ti Laptop and 0.84 on the RX 7700S. It takes the same time on an AVX2 CPU, and 4% more on the
GPU of an M4 Max (#1548, #3211).

### Known limits

- An initializing accumulation clears its target first, but this does not protect an operand that is
  itself computed from the target and inlined: `let%op prod = w *. x`, then
  `x =:+ id prod ~logic:"ji => i"`, gives zeros, and nothing reports it. Store the operand:
  `~requests:[ (prod.value, Materialize) ]` on the compile gives the sums (#3264).
- As in 1.2.1, assigning a permutation of a tensor to itself gives a partly overwritten result:
  `m =: id m ~logic:"ij => ji"` is not a transpose of a square `m`. Assign to another tensor (#3246).
- On a GPU, an untuned training step of a convolutional network at batch 1 computes some gradients on
  one thread. On the RTX 5070 Ti Laptop that step took three times as long as one at batch 64. Tuning
  avoids it (#3278).
- On HIP, a Ctrl-C that arrives while freed memory is being reclaimed can be lost. Press it again
  (#3302).

### What did not land

- **Publication on opam.** v1.3 does not wait for it (see December 29 above).
- **Typed configuration** (#3180) moved to v1.3.1, and **the standalone `arrayjit` package** (#1755)
  to v1.3.3.
- **The repository scans** that types were to replace (#2665) are not all gone.
- Several shape-solver fixes are pinned only on hand-built constraints, not on programs.

## v1.2.1 — November 30, 2026 (released December 4; beta December 2)
**Theme: Soundness and evidence**

A compiled result, a green test and a measured number each mean what they claim. The beta shipped
December 2 as a feature freeze, and the release followed on December 4 with only regression fixes
and dependency pins added: the sm_86 and native-Windows regressions found on December 2 (#2609,
#2612, #2613, #2614) and a value setter that wrote the gradient (#2650). It did not wait for its
satellite packages to reach opam, and it is not submitted there itself (see December 4 above).
ocaml-metal 0.1.2 reached opam on December 2, and the `metal.dev` pin was dropped (#1672). 637
issues were completed between the v1.2 tag and the beta, 345 of them in v1.2.1 and 208 in
`process`.

- [x] Silently wrong results in the shape solver and the syntax extensions: concatenations that
  wrote zeros or the wrong operand (#2017, #2087), random draws that repeated values along axes
  they should fill (#1961, #2180), and a gradient-free helper building gradients (#2363). Meaningless
  concatenations, underspecified parameters and unsized padded kernels are refused when built.
- [x] Writes a later run would undo are refused everywhere, not only in `sgd_update`: host writes,
  copies and routine writes into fetch-defined nodes or literals, and steps on computed nodes
  (#2022, #2027); `Context.set_values ~persist` opts a seed in (#2155).
- [x] Lowering soundness: an exhaustive inliner oracle (#1964), compile gates for binders, guarded
  reads and lane bounds (#1973, #2050, #2412), and compilation independent of evaluation and
  creation order (#1974, #2052).
- [x] Numerics: stated rounding points for narrow values in every placement (#1956, #1958, #2076),
  wide accumulation of narrow gradients (#2362, #2423), the f16/bf16 `auto` policies resolved per
  backend (#2195, #2233), a contraction pin on Metal (#1836, #2406), a family of integer
  miscomputes (#2018, #2081, #2084, #2085), and a CUDA TF32 schedule the tuner could crown with
  wrong cells (#2347).
- [x] GPU failures are errors: failed Metal command buffers raise, tuner waits are bounded and a
  device past its bound is `Device_wedged` (#2083, #2134, #2192); CUDA moves to cudajit 0.9.0
  (#1048, #2515).
- [x] Measurement honesty: a search that shipped the untuned default says so (#2365, #2416), HIP
  timings lose a queue-phase bias on discrete RDNA3 (#2509), and the 1.2 tag was re-measured
  (#2008).
- [x] After the beta: the CUDA test claims that failed on sm_86 are scoped to the devices and
  toolchains they hold on (#2609); native-Windows test tooling, the libcurl DLL chain and cc's
  `sin`/`cos` at huge arguments are fixed (#2612, #2613, #2614); and `At.( .@[]<- )` writes the
  value rather than the gradient (#2650, found by the December 3 audit).
- **Beyond the milestone**: untuned Metal training sinks and splits its reductions, taking an M4
  Max's `cifar_resnet` step from 356 to 54 ms over two paired windows and `gpt2_mini_train` f32
  from 67 to 48 ms (#2505, #2506, #2507). Embedding backward scatters run with parallel owners on
  CUDA and HIP (#2443).
- **What did not land**: tensorized untuned seeding regressed every GPU and is not adopted (#2360).
  Several solver fixes are pinned only on hand-built row stores. No benchmark was re-run at the
  release's head. Master's nightly CI has been red since November 16 (#2300), on test tooling and
  an `explicit_library_deps` scan, with no diagnosed defect in the library; the Cygwin packaging
  mismatch behind part of it (#2613) was worked around on December 3. Seven issues moved to v1.3.1 at the cut, listed under December 2 above.

## v1.2 — November 15, 2026 (released)
**Theme: Shape inference: reusable, checked tensor programs**

It shipped November 6, ahead of its November 15 target. The October 13 rebalance cut the release to
one architectural track, chosen because it tests the project's founding bet, constraint-based shape
inference with row variables, in its most demanding form, plus the user path that makes it
reachable. The November 3 rebalance refilled the milestone with eighteen shape-inference issues.
All 30 issues in it closed, 27 completed and 3 not planned (#1800, #1892, #1912). About 183 issues
were completed between the v1.1.3 tag and this one, most of them in v1.2.1.

- [x] Reusable tensor functions (#404, #1751, #1813): a `%op` function's constraint scheme is traced
  once and checked at every application, and a contradictory application is refused before the
  body runs, naming the function and the argument. Generalization follows the Hindley–Milner level
  discipline: the function's own variables generalize, parameters captured in its closure stay
  shared. Schemes settled as a check, on by default, and never as a registration path: guided
  registration (#1761) landed and was removed.
- [x] Checkpoint rollback (#903, #1624, #1789): `Tensor.checkpoint` and `rewind` snapshot the open
  frontier. Completeness is over field types, checked by exhaustive record patterns.
- [x] Scheme coverage: option-valued parameters per presence pattern (#1792), external capture
  references and random draws (#1791, #1890), nested applications (#1814), whole-model schemes for
  the transformer stacks and CNNs (#1891), and every benchmark model under `check` with `off`'s
  shapes (#1820, #1908).
- [x] Row-solver correctness: window, stride and capture fixes (#1689, #1692, #1823, #1824, #1734,
  #1790, #1889, #1955), and the inferred-shape default initializer (#1868).
- [x] Row-solver cost (#1802, #1904, #1891): a solution visits only the entries it can change, and a rank potential replaces most cycle
  searches, so inference of a 16-block `decoder` with schemes off went from 9.4 s to 275 ms (paired,
  shared slot, cc, M4 Max).
- [x] Shape-error reporting: readable at a toplevel (#1799), origins by relevance (#1903), and errors
  at the definition (#1803). Of the 14 refused programs in the error catalogue, 6 report in an
  earlier phase under `check` and none later.
- [x] Syntax-extension edges: `%cd` and `%op` source order (#1770, #1869), and parameter handling
  (#1787, #1885).
- [x] Newcomer path (#1753): the tutorial shows one function at two shapes, its printed scheme, a
  contradictory application reported at the application, and a session recovered with a rewind.
  The demonstration spans two files (`test/operations/reusable_tensor_programs.ml` and
  `test/training/resume_checkpoint.ml`), joined by `docs/tensors_and_contexts.md` and the README's
  learning route rather than one program, and its inference runs an untrained model. "At the call
  site" holds as naming the function and argument: the error carries no source location.
- **Beyond the milestone**: dropped graphs reclaim their memory (#1745, #1747, #1762, #1796).
  Silently wrong gradient composition is refused (#1744, #1746, #1781), and so are writes the next
  forward pass would undo (#1776, #1876). Inlining, mixed-precision and integer miscomputes are
  fixed (#1795, #1866, #1884, #1896, #1897, #1953, #1954). Untuned cc direct convs take per-channel
  vector accumulators, 92.35 to 69.59 ms on `cifar_resnet` on an M4 Max (#1630). Prefix scans lower
  cumsum to a `Scan_loop` under `approximate` (#1758).
- **What did not land**: schemes do not make inference cheaper, the second benefit #404 claimed
  (#1752), so `check` costs about 2× on block stacks and 5× on a decoder. A closer reading of the row solver raised suspected
  defects, tracked in v1.2.1 and not all confirmed by execution (#1960, #1961, #1963, #1968). The
  standalone ArrayJIT split (#852) and cumulative/top-k operations (#952) moved to v1.3 on October
  29. Winograd's backward data gradient was built and reverted (#1548), and a pinned staging pool
  did not pay (#170). No GPT or ResNet benchmark was re-run at this release's head.

The release went through the daily gates: the last cross-machine sweep before the tag passed on cc,
Metal, CUDA, HIP on two boxes and multidev_cc, and the full CI matrix passed on master. The
`cc-outlined` sweep unit's red was #1819, fixed after that sweep ran.

Session-owned persistent shapes and reentrance (one inference session per domain) were considered
for #903 and dropped: they would make the solver harder to change, and nothing asks for concurrent
graph construction.

**Moved to v1.3 on October 13** (undated): CDNA MFMA (#477, which needs CDNA hardware), CUDA
pinned host buffers and `__constant__` arrays (#170, #195), PoPE (#444), the design question of a
compilation pipeline that can loop (#1000), and the scan licence and attention block geometry
postponed from #1003 (#1122, #1123). The undated v1.2.1 and v1.2.2 milestones hold the
consolidation and consumer work deferred from v1.1.1 and v1.1.3.
