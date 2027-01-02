# ocannl

OCANNL is sponsored by [Ahrefs](https://ocaml.org/success-stories/peta-byte-scale-web-crawler)! [Visit the Ahrefs website.](https://ahrefs.com/)

## OCANNL -- OCaml Compiles Algorithms for Neural Networks Learning

* A from-scratch, compiled Deep Learning framework.
* Implements backpropagation (i.e. first-order reverse mode autodiff) and shape inference.
* The long-term goal is to provide several "low-level" backends, aiming to seek inspiration from projects such as [tinygrad](https://github.com/tinygrad/tinygrad), [TVM](https://github.com/apache/tvm), [Luminal](https://github.com/jafioti/luminal).
  * OCANNL starts with a high-level representation, but can compile everything down to `for` loops.
* The library users can compile any amount of code into a routine (i.e. a compilation unit). The user decides explicitly what the scope of a compilation unit is, by putting together the corresponding code. Depending on the use case:
  * the whole training update step can be a single routine,
  * or the step can be composed of a gradient update routine (a forward pass and a backprop pass) and a params update routine (e.g. SGD with momentum, ADAM, etc.),
  * or the user can compile parts of a model separately, manually composing the corresponding forward pass code and the backprop code.
* Tensor axes are split into kinds: batch, input and output. Tensor dimensions have an optional basis.
  * The basis (aka dimension units) ensures a more precise semantics for dimension matching. It's **not** an axis selection mechanism.
* OCANNL has full support for a significantly extended `einsum` notation, integrated with shape inference. See [comparison with einops](docs/einops_comparison.md) for how this relates to the popular [einops](https://einops.rocks/) library. Supports static indexing, with a built-in operation to take a slice of the batch axes, integrated with shape inference. Extensible to more static indexing patterns as needs arise.
  * OCANNL does not have dynamic indexing (using the last axis of one tensor as indices into another tensor). If it's needed, it can be added (we had a prototype once, removed to reduce complexity). Then it would also be integrated with shape inference.
* OCANNL offers two main levels of abstraction.
  * Tensor expressions as differentiable computations, centered around the [`%op`](tensor/ppx_op.ml) syntax extension.
    * `%op` stands for "operation", it's meant to express tensors: `Tensor.t`, and tensor functions.
  * Plain computations, centered around the [`%cd`](tensor/ppx_cd.ml) syntax extension. It integrates the `arrayjit` backend library with shape inference.
    * `%cd` stands for "code", it's meant to express assignment computations: `Assignments.comp`.
* Fully supports mixed-precision computations, with bidirectional precision inference.
  * E.g. higher-precision network components, or gradients at a higher precision than values.
* Should be easily extensible.
* Model surgery should be straightforward (not sure if we are there yet).

## Usage

OCANNL is not in the opam repository. Run `opam update`, pin a release from its tag without installing anything, then install `neural_nets_lib`. The newest tag is 1.3. The pin covers `arrayjit` and `neural_nets_lib` together and, through their `pin-depends`, the satellite packages opam does not carry yet. Pinning with `-n` keeps the GPU bindings (`cudajit`, `hipjit`) optional: installing on pin would try to build them too.

```bash
opam pin add -n git+https://github.com/ahrefs/ocannl.git#1.3
opam install neural_nets_lib
```

For now OCANNL needs Dune below 3.26. If your switch has a newer one, opam offers to downgrade it, and to remove packages that need the newer one: read the plan before you confirm, or install in a new switch.

Use `#master` instead of a tag to follow development. The libraries to name in a `dune` file are `neural_nets_lib` and, for the preprocessor, `neural_nets_lib.ppx_ocannl`; also name the library of `Context`, which is `arrayjit.context` in 1.2.1 and `neural_nets_lib.context` from 1.3 on.

The CUDA backend requires at least CUDA version 12.8. The Metal backend requires at least MSL version 3.1. The HIP backend (AMD GPUs) requires ROCm / the AMD HIP SDK, via the [hipjit](https://github.com/lukstafi/ocaml-hipjit) bindings (use the pinned revision below for retryable device frees). Until opam-repository carries hipjit 0.3.0 and its SDK-discovery packages `conf-hip-config` and `conf-hip`, pin all three (installing `arrayjit` from this repository pins hipjit itself through its `pin-depends`), then `opam install hipjit`:

```bash
opam pin add -n --subpath packages/conf-hip-config/conf-hip-config.1 conf-hip-config.1 "git+https://github.com/lukstafi/opam-repository.git#hipjit-0.3.0"
opam pin add -n --subpath packages/conf-hip/conf-hip.1 conf-hip.1 "git+https://github.com/lukstafi/opam-repository.git#hipjit-0.3.0"
opam pin add -n hipjit.dev "git+https://github.com/lukstafi/ocaml-hipjit.git#c1f17947307f78d3da3bb8974637d6f498d4d2c9"
```

[API documentation entry point](https://ahrefs.github.io/ocannl/dev/).

A possible route to learning OCANNL:

1. Read [the introductory slides](https://ahrefs.github.io/ocannl/docs/basics_backprop_training_codegen.html).
2. Read: [shapes and the generalized einsum beginner-to-advanced slides](https://ahrefs.github.io/ocannl/docs/shapes_and_einsum.html).
3. Read [Tensors and Contexts](docs/tensors_and_contexts.md) and, for the runtime API, [`Context`](context/context.mli).
4. Read [the migration guide](docs/migration_guide.md).
5. Read the syntax extensions documentation [docs/syntax_extensions.md](docs/syntax_extensions.md).
6. Read the NN building blocks file [lib/nn_blocks.ml](lib/nn_blocks.ml) and the training recipes [lib/train.ml](lib/train.ml).
  * Work through the [makemore tutorial](docs/makemore_tutorial.md) — a character-level language-model progression mirroring Andrej Karpathy's *Neural Networks: Zero to Hero* lectures.
  * Work through [reusable tensor programs](docs/tensors_and_contexts.md#reusable-tensor-programs) — a tensor function's shape scheme printed, a shape mistake reported naming the function, and a REPL session rewound after a failed construction; the checked tutorial is [test/operations/reusable_tensor_programs.ml](test/operations/reusable_tensor_programs.ml).
7. Read the introductory part of the shape inference documentation [docs/shape_inference.md](docs/shape_inference.md).
8. For the paper-facing account, read the workshop article [docs/ocannl_workshop_article_human.md](docs/ocannl_workshop_article_human.md) (an archival artifact: it was written for the OCaml Workshop / FProPer submission and describes the project as of the 0.8 release; no conference submission is currently scheduled), the formal core technical report [ocannl-formal-core-technical-report.pdf](https://ahrefs.github.io/ocannl/docs/pdfs/ocannl-formal-core-technical-report.pdf) (LaTeX source in [docs/](docs/ocannl-formal-core-technical-report.latex)), and the constraint-generation notes [docs/shape-constraint-generation.md](docs/shape-constraint-generation.md).
9. Skim the configuration documentation [ocannl_config.reference](ocannl_config.reference).
10. Improve your understanding by reading or skimming the framework internals: [tensor/shape.mli](tensor/shape.mli), [tensor/tensor.mli](tensor/tensor.mli), [tensor/operation.ml](tensor/operation.ml), [context/context.mli](context/context.mli).
11. Read the implementation overview:
   1. The various tests.
   2. The end-to-end compilation walkthrough [docs/life_of_a_training_step.md](docs/life_of_a_training_step.md) -- one small program traced through every stage from `%op` code to device execution; the map to the deeper documents below.
   3. Shape inference details [docs/shape_inference.md](docs/shape_inference.md).
   4. Backend-independent optimizations [docs/lowering_and_inlining.md](docs/lowering_and_inlining.md) -- _lowering_ means translating (compiling) from the high-level representation (as assignments) to the low-level representation.
   5. Schedules and autotuning [docs/schedules_and_autotuning.md](docs/schedules_and_autotuning.md) -- the loop-nest transform layer (parallelization, tiling, staging, tensor cores) and the empirical search over it.

### Configuration profiles and performance

Choose the `reproducible`, `performance` or `approximate` preset, for example with
`OCANNL_PROFILE=approximate` or `--ocannl_profile=approximate`; see
[ocannl_config.reference](ocannl_config.reference) for the payloads and override precedence.
`reproducible` limits machine-dependent schedule choices; `performance` enables a wider
autotune search and native fp16 arithmetic where supported. `approximate` adds numerics-changing
options, including TF32 on supported CUDA hardware, fast math on CPU, and attention rewrites
that reduce intermediate storage. Check the resulting accuracy and speed on your workload.

Start with the default numerics; the approximate profile is opt-in and has no general speedup
guarantee. The [1.2 tag's tuned inference comparison](benchmarks/report-tagline-gpt2-20261120.md)
(2026-11-20, each box in its own exclusive window) measured `gpt2_mini` f32 inference at:

| backend | exact | approximate | approximate vs exact |
|---|---|---|---|
| CUDA | 2.151 ms | 2.089 ms | 3% lower latency |
| Metal | 6.739 ms | 5.913 ms | 12% lower latency |
| unified-memory HIP | 4.082 ms | 5.697 ms | 40% slower |

Measured in the same windows, the tag's tuned exact step is 1.52x faster than the October 30
commit's on CUDA, 1.06x on unified-memory HIP and 1.02x on Metal. The exact step's gains closed
most of CUDA's earlier approximate advantage (28% in the
[October 30 comparison](benchmarks/report-tagline-gpt2-20261030.md)). On unified-memory HIP the
approximate step reads 1.29x slower than on October 30, a cross-window reading the report
details. Discrete-memory HIP was not re-measured at 1.2; its October 30 figures describe 1.1.3.
Since the tag, value selects that load nothing in their arms blend on HIP, which took the
unified-memory approximate step from 5.674 to 4.595 ms in a paired run: most of that regression,
though not yet re-measured as a tagline at a later head
([gh-ocannl-2427](https://github.com/ahrefs/ocannl/issues/2427)).

OCANNL remains slower than `torch.compile` and tinygrad BEAM=2 in both regimes. Exact pairs
OCANNL's default numerics with exact-pinned PyTorch; approximate pairs
`--ocannl_profile=approximate` with PyTorch's defaults (tf32, SDPA). tinygrad has no exact pin
and runs its defaults in both columns.

| backend | exact: slower than `torch.compile` / tinygrad | approximate: slower than `torch.compile` / tinygrad |
|---|---|---|
| CUDA | 2.18× / 1.37× | 3.74× / 1.33× |
| Metal | 2.73× / 3.30× | 2.75× / 2.89× |
| unified-memory HIP | 1.29× / 1.27× | 1.74× / 1.78× |

The campaign did not produce controlled training measurements.

The separate [October 3 default-schedule sweep](benchmarks/report-gh720-transformer.md)
measured approximate f32 slower at all eight HIP endpoints, with Metal inference improvements
but neutral or slower training. Both reports retain failures and missing cells. These are
whole-profile comparisons, not isolated rewrite effects.

### Using the tracing debugger with CUDA and HIP computations

To use debugging as provided by configuring `Utils.settings.debug_log_from_routines <- true` with the `cuda` or `hip` backend, either set `debug_log_to_stream_files=true`, in which case the backend captures each logged launch's output into the stream files itself, or wrap the code that schedules work and synchronizes the GPU with `Utils.capture_stdout_logs`. Both GPU APIs expose device-side `printf`, but not `fprintf`; the runtime drains the device printing buffer to process `stdout` around synchronization. Synchronize the context inside the capture window so all device output is available before stdout is restored. On every backend, reading the lines in a default build takes `debug_log_to_stream_files=true`: without it they are dropped (the debug trace they would join is compiled out unless the build set `OCANNL_LOG_LEVEL_UTILS`), and a one-time notice on stderr says so.

NOTE: debug logging from CUDA or HIP in complex settings is a bit tricky, as it involves another thread (domain) intercepting and filtering `stdout`. If facing issues, try the setting `never_capture_stdout=true` (see [ocannl_config.reference](ocannl_config.reference)).

## Milestones

[GitHub milestones](https://github.com/ahrefs/ocannl/milestones) state what comes next and are the source of truth for release scope. [docs/concerns.md](docs/concerns.md) maps the work by concern rather than by release, [docs/release-history.md](docs/release-history.md) records what each release set out to do and how the schedule moved, and [docs/paper-artifacts.md](docs/paper-artifacts.md) collects the paper-facing material. The newest release is **1.3** (January 2, 2027), compiler architecture and a consolidation of the library sources. The milestones after it are undated: **v1.3.1** soundness and evidence, including typed configuration, **v1.3.2** performance, **v1.3.3** consumers and explorations, **v1.4** feature-grade design, and **v1.5** beyond the single box. Release dates are project-internal and aspirational — through v1.0 they were pinned to conference deadlines. The version sequence is `0.7 → 0.8 → 0.9 → 1.0 → 1.0.1 → 1.0.2 → 1.1 → 1.1.1 → 1.1.2 → 1.1.3 → 1.2 → 1.2.1 → 1.3 → 1.3.1 → 1.3.2 → 1.3.3 → 1.4 → 1.5`: version-number depth tracks release *scope* (feature releases take a second component, consolidation/robustness releases a third), not semver.

### Releases

For more details, see [CHANGES](CHANGES.md).

* **1.3 (released January 2, 2027): Compiler architecture and consolidation.**
  * Results that were silently wrong are right: gradients of `/.` with a broadcast numerator ([gh-ocannl-3119](https://github.com/ahrefs/ocannl/issues/3119)), `x =:- w` ([gh-ocannl-3245](https://github.com/ahrefs/ocannl/issues/3245)), double `tanh` on the CPU ([gh-ocannl-3120](https://github.com/ahrefs/ocannl/issues/3120)), and values copied on Metal right after they were written ([gh-ocannl-3175](https://github.com/ahrefs/ocannl/issues/3175)).
  * **Read the [upgrade notes](docs/release-history.md#upgrading-from-121) even if your program compiles.** Batch axes now align from the left when broadcasting ([gh-ocannl-2983](https://github.com/ahrefs/ocannl/issues/2983)), and an initializing accumulation always clears its target ([gh-ocannl-3244](https://github.com/ahrefs/ocannl/issues/3244)): both can change results without an error. What to store and what to read from the host is now requested from a compile ([gh-ocannl-1000](https://github.com/ahrefs/ocannl/issues/1000)), and `Context` is in the library `neural_nets_lib.context` ([gh-ocannl-852](https://github.com/ahrefs/ocannl/issues/852)).
  * A tuned schedule can be pinned and replayed without timing ([gh-ocannl-2797](https://github.com/ahrefs/ocannl/issues/2797)). No benchmark report was made for this release, so its speed against 1.2.1 is not known. It installs from git pins and does not wait for opam.

* **1.2.1 (released December 4, 2026; beta December 2): Soundness and evidence.**
  * Results that were silently wrong now compute or are refused: concatenations that wrote zeros or the wrong operand ([gh-ocannl-2017](https://github.com/ahrefs/ocannl/issues/2017)), random draws that repeated values along axes they should fill ([gh-ocannl-1961](https://github.com/ahrefs/ocannl/issues/1961)), host writes and optimizer steps a later run would undo ([gh-ocannl-2022](https://github.com/ahrefs/ocannl/issues/2022), [gh-ocannl-2027](https://github.com/ahrefs/ocannl/issues/2027)), a CUDA TF32 schedule the tuner could crown with wrong cells ([gh-ocannl-2347](https://github.com/ahrefs/ocannl/issues/2347)), and narrow-precision roundings that moved with placement ([gh-ocannl-1956](https://github.com/ahrefs/ocannl/issues/1956)). Shape errors name the `%op` application line and quote the spec as written ([gh-ocannl-2164](https://github.com/ahrefs/ocannl/issues/2164), [gh-ocannl-2163](https://github.com/ahrefs/ocannl/issues/2163)).
  * Every narrow value rounds at a stated point: f16 accumulates wide under `auto` on CUDA and HIP and bf16 on Metal, narrow gradients accumulate wide and round once, and the `reproducible` profile pins floating-point contraction off on all four backends ([gh-ocannl-2195](https://github.com/ahrefs/ocannl/issues/2195), [gh-ocannl-2362](https://github.com/ahrefs/ocannl/issues/2362), [gh-ocannl-1836](https://github.com/ahrefs/ocannl/issues/1836)). On every GPU backend a failure is an error rather than a hang or a silent success ([gh-ocannl-2083](https://github.com/ahrefs/ocannl/issues/2083), [gh-ocannl-2134](https://github.com/ahrefs/ocannl/issues/2134)).
  * The untuned Metal training step got much faster on an M4 Max: `cifar_resnet` from 356 to 54 ms over two paired windows, `gpt2_mini_train` f32 from 67 to 48 ms ([gh-ocannl-2507](https://github.com/ahrefs/ocannl/issues/2507), [gh-ocannl-2506](https://github.com/ahrefs/ocannl/issues/2506)). A search that shipped the untuned default now says so ([gh-ocannl-2365](https://github.com/ahrefs/ocannl/issues/2365), [gh-ocannl-2416](https://github.com/ahrefs/ocannl/issues/2416)).
  * Since the beta: the regressions an sm_86 GPU and native Windows turned up are fixed ([gh-ocannl-2609](https://github.com/ahrefs/ocannl/issues/2609), [gh-ocannl-2614](https://github.com/ahrefs/ocannl/issues/2614)), and `At.( .@[]<- )` writes the value rather than the gradient ([gh-ocannl-2650](https://github.com/ahrefs/ocannl/issues/2650)). Not on opam: OCANNL and its satellite packages install from pinned git tags (see Usage). No benchmark was re-run at the release's head.

* **1.2 (released November 6, 2026): Reusable, checked tensor programs.**
  * A `%op` function gets a shape scheme, traced once and checked at every application: a contradictory application is refused before the body runs, naming the function and the argument (and, for an application written in `%op` code, its file and line: [gh-ocannl-2007](https://github.com/ahrefs/ocannl/issues/2007)), and an error no argument can fix is refused at the definition ([gh-ocannl-404](https://github.com/ahrefs/ocannl/issues/404), [gh-ocannl-1751](https://github.com/ahrefs/ocannl/issues/1751)). `Tensor.checkpoint` and `rewind` put back the open inference session, so a failed construction rewinds in a live session ([gh-ocannl-903](https://github.com/ahrefs/ocannl/issues/903)). Of the 14 refused programs in the error catalogue, 6 report earlier and none later.
  * Shape inference is 8–34× faster on depth-16 stacks, schemes or not ([gh-ocannl-1802](https://github.com/ahrefs/ocannl/issues/1802), [gh-ocannl-1904](https://github.com/ahrefs/ocannl/issues/1904), [gh-ocannl-1891](https://github.com/ahrefs/ocannl/issues/1891)). Schemes only check: they cost about 2× on block stacks and 5× on a decoder, and did not make inference cheaper ([gh-ocannl-1752](https://github.com/ahrefs/ocannl/issues/1752)).
  * Dropped graphs give their memory back ([gh-ocannl-1745](https://github.com/ahrefs/ocannl/issues/1745), [gh-ocannl-1747](https://github.com/ahrefs/ocannl/issues/1747), [gh-ocannl-1762](https://github.com/ahrefs/ocannl/issues/1762)). Gradient compositions and writes that were silently wrong are refused ([gh-ocannl-1744](https://github.com/ahrefs/ocannl/issues/1744), [gh-ocannl-1781](https://github.com/ahrefs/ocannl/issues/1781), [gh-ocannl-1876](https://github.com/ahrefs/ocannl/issues/1876)), and a family of silent inlining, mixed-precision and integer miscomputes is fixed ([gh-ocannl-1953](https://github.com/ahrefs/ocannl/issues/1953), [gh-ocannl-1866](https://github.com/ahrefs/ocannl/issues/1866), [gh-ocannl-1884](https://github.com/ahrefs/ocannl/issues/1884)).
  * `%cd` statements now run in source order ([gh-ocannl-1770](https://github.com/ahrefs/ocannl/issues/1770)), and `Nn_blocks`' `~train_step` is a `Tensor.t option` ([gh-ocannl-1792](https://github.com/ahrefs/ocannl/issues/1792)). The untuned `cifar_resnet` cc step is about 25% cheaper with bitwise-identical results ([gh-ocannl-1630](https://github.com/ahrefs/ocannl/issues/1630)). Winograd's data gradient was tried and reverted, and pinned staging did not pay.

* **1.1.3 (released October 29, 2026): The training experience a newcomer meets.**
  * `Ocannl.Checkpoint` stops and resumes a training loop in a fresh process with a bit-identical continuation: it derives what each routine carries between runs from the lowered code and saves it atomically with the loop's progress ([gh-ocannl-96](https://github.com/ahrefs/ocannl/issues/96)).
  * Persistent state is declared by the update that carries it, so optimizer moments need no naming convention ([gh-ocannl-793](https://github.com/ahrefs/ocannl/issues/793)). A context reads a virtual node by recomputing it, and `Context.observability` classifies an unreadable one up front; the for-print proxies are retired, and printing never runs forward code as a side effect ([gh-ocannl-777](https://github.com/ahrefs/ocannl/issues/777)).
  * Compiling a tensor's code twice in one lineage, and a backprop whose upstream gradient no routine owns, are refused instead of silently dropping gradient; `Tensor.discard_backprop_code` is removed ([gh-ocannl-1724](https://github.com/ahrefs/ocannl/issues/1724)). Launch parameters left unassigned are refused rather than run at 0 ([gh-ocannl-940](https://github.com/ahrefs/ocannl/issues/940)).
  * Plots get intermediate axis ticks and legends ([gh-ocannl-103](https://github.com/ahrefs/ocannl/issues/103)).
  * Per-nest cc parallelism makes the untuned `cifar_resnet` cc step 2.2–3.65× faster on three CPUs ([gh-ocannl-1458](https://github.com/ahrefs/ocannl/issues/1458)), and kernel code caches on cc, CUDA and Metal roughly halve a tuning candidate's compile. The new ranking-score terms moved no measured pick under the seeded default.

* **1.1.2 (released October 25, 2026): Performance beyond transformers.**
  * A reduced ResNet-style benchmark leg (`cifar_resnet`, batch 64 and 1) with OCANNL, PyTorch and tinygrad runners ([gh-ocannl-1161](https://github.com/ahrefs/ocannl/issues/1161)). Winograd F(2×2, 3×3) under the `approximate` profile makes its untuned cc step 2.22× faster, and the tuned cc step (67.4 ms) beats torch CPU eager (99.4 ms) on an M4 Max. On GPUs, torch remains 22–141× faster untuned ([gh-ocannl-505](https://github.com/ahrefs/ocannl/issues/505), [gh-ocannl-1147](https://github.com/ahrefs/ocannl/issues/1147)).
  * The untuned GPU training default seeds a register-tiled plan, recognizes more matmul sites and splits narrow reductions on CUDA and HIP. This takes the untuned CUDA `gpt2_mini_train` batch-256 step from 1720.6 to about 313 ms; torch CUDA eager runs 186.7 ms ([gh-ocannl-1324](https://github.com/ahrefs/ocannl/issues/1324), [gh-ocannl-1412](https://github.com/ahrefs/ocannl/issues/1412)).
  * Tuned search gets wall-clock budgets per search and per call. It refuses a placement arm that cannot fit before codegen, starts from the seeded untuned plan and ships the crown it timed, so whole-step tuning at batch 256 fits a 12 GiB card.
  * Rounding-changing float algebra is opt-in (`fp_contract`, `fp_reassociate`, `fp_finite_math`, on under `approximate`). `Tensor.rewind_to_last_closure` recovers a REPL session from a failed construction. Misuse of contexts, closed shapes and config values is a typed refusal.
  * Correctness fixes: `m * m` and other self-operand einsums no longer compute only the diagonal ([gh-ocannl-1476](https://github.com/ahrefs/ocannl/issues/1476)). Also fixed: padded gradient margins, slice-alias zero fills, placement-independent random draws and fp8 `uniform`, and Metal fast-math `tanh`/`sin`/`cos`.

* **1.1.1 (released October 15, 2026): Consolidation after the transformer work.**
  * Released against a gate rather than an empty queue: CI green on master, Windows and a PR-time OCaml 5.3 leg included; soundness fixes for cross-nest dependence, flattened-index scheduling and tensorized test claims; and a re-run of the full-step training comparison ([gh-ocannl-1183](https://github.com/ahrefs/ocannl/issues/1183)).
  * Backward-contraction sketches let tuned training search its weight and data gradients: the tuned CUDA `gpt2_mini_train` batch-8 step goes from 23.48 to 15.51 ms. Torch CUDA eager remains 2.88× faster tuned and about 9× faster untuned, and a tuned batch-256 step does not fit the search on a 12 GiB card ([PR #1041](https://github.com/lukstafi/ocannl-staging/pull/1041)).
  * Multi-simdgroup lane reductions cut default fused-attention training step times at head widths 64 and 128 by 16–63% on CUDA and up to 31% on Metal. On CUDA, the approximate profile's attention fallback turns 1.1's 28% inference slowdown into 29% lower latency (2.48 vs 3.50 ms), at about 3× the allocator high-water mark ([PR #1126](https://github.com/lukstafi/ocannl-staging/pull/1126), [PR #1028](https://github.com/lukstafi/ocannl-staging/pull/1028), [PR #952](https://github.com/lukstafi/ocannl-staging/pull/952)).
  * Search follow-through: zero initialization folded into tuned reductions, warm placement chains that replay instead of re-searching, schedule-cache entries that work on Windows and refuse stale entries with a type, and per-call timing records.
  * Resource limits become typed refusals rather than fatal errors (Metal threadgroup memory, HIP thread-private frames, routine-name collisions), and batch-norm keeps running statistics.

* **1.1 (released October 4, 2026): Fused attention and better transformer scheduling.**
  * Same-machine reruns of the August commit show tuned exact `gpt2_mini` f32 inference **2.02× faster on CUDA, 1.31× on Metal and 1.66× on unified-memory HIP**. These measure progress since August, not solely since v1.0.2. CUDA remains 3.41× slower than exact-pinned `torch.compile` and 2.18× slower than tinygrad BEAM=2; Metal remains 4.40× and 4.04× slower respectively ([completed comparison](benchmarks/report-tagline-gpt2.md), [PR #944](https://github.com/lukstafi/ocannl-staging/pull/944)).
  * Default GPU schedules map more of each proved parallel loop chain to hardware; kernel fission preserves a statement's parallel mapping when merging would reduce it. The autotuner also searches an interior-batch grid layout for attention projections ([PR #909](https://github.com/lukstafi/ocannl-staging/pull/909), [PR #913](https://github.com/lukstafi/ocannl-staging/pull/913), [PR #915](https://github.com/lukstafi/ocannl-staging/pull/915)).
  * Opt-in fused attention backward removes quadratic probability-gradient and score-gradient buffers. A block-tiled online forward can run both contractions on GPU matrix units; automatic block selection keeps the two-pass rewrite on HIP after a measured regression ([PR #885](https://github.com/lukstafi/ocannl-staging/pull/885), [PR #905](https://github.com/lukstafi/ocannl-staging/pull/905), [PR #939](https://github.com/lukstafi/ocannl-staging/pull/939)). These paths trade recomputation and reassociation for storage, with workload-dependent throughput.
  * CPU SIMD keeps narrow-storage conversions and partial-vector tails in registers; HIP's default bf16 policy uses f32 accumulation, and privatized register tiles follow each backend's accumulator precision ([PR #840](https://github.com/lukstafi/ocannl-staging/pull/840), [PR #845](https://github.com/lukstafi/ocannl-staging/pull/845), [PR #882](https://github.com/lukstafi/ocannl-staging/pull/882), [PR #860](https://github.com/lukstafi/ocannl-staging/pull/860), [PR #880](https://github.com/lukstafi/ocannl-staging/pull/880)).
  * Host-uploaded parameters share context-owned arenas, allowing larger parameter sets to link within Metal's buffer-binding budget; CPU library-loading and signing failures surface as fatal toolchain errors, and overlapping configuration key names resolve independently ([PR #911](https://github.com/lukstafi/ocannl-staging/pull/911), [PR #928](https://github.com/lukstafi/ocannl-staging/pull/928), [PR #927](https://github.com/lukstafi/ocannl-staging/pull/927)).
  * A broader transformer benchmark report covers exact/approximate regimes, sequence and batch scaling, and bf16/f16 storage on HIP and Metal, with completed CPU cells and outstanding caps recorded ([PR #940](https://github.com/lukstafi/ocannl-staging/pull/940), [report](benchmarks/report-gh720-transformer.md)). Memory reductions, throughput regressions and accuracy limits are reported together.

* **1.0.2: Robustness pulled forward, plus compiler elegance through shared structure.**
  * One expression of each shared idea, with the differences made explicit: configuration precedence is one resolver, scalar precisions one `Ops`-owned enumeration, `Low_level`'s analyses one ordered access traversal, the C builtins one table that host stubs and cc kernels both compile, the warp-shuffle stages one description its own simulator consumes, and CUDA/HIP scalar semantics one table behind a compilation driver all four backends share.
  * `Indexing.affine` is the single normalizing construction for affine indices, and neutral initialization before an affine assignment is elided only under a bounded coverage proof — shifted iterators, strided holes and sparse blocks keep it.
  * Robustness landed across the milestone: one accumulator-width decision across serial, SIMD and shuffle reductions, hardware-bound stores that must separate threads by destination cell, merge-buffer reads as execution dependencies, schedule-cache directories that refuse a foreign regime, and replayable tensor forward and backprop code.
  * A conflict-free einsum grammar (no Menhir warnings, the same accepted language), and emulated half narrowing that rounds the interval just above half of the smallest subnormal instead of flushing it.

* **1.0.1: Consolidation after v1.0 — making a green result mean what it says.**
  * Soundness of inlining: a guarded or looped setter is rejected for virtualization rather than replayed without its `If` or its repetition loop; cross-routine splices declare their leaf reads and are reconciled into the routine interface; `Local_scope` has an enforced purity contract, and a scope over a materialized node is an error rather than a silent collapse.
  * Reduction accumulator width is policy, not schedule, on every backend — with precision-neutral localization worth −74% on the Metal `gpt2_mini` forward step, and batch-grid twins worth 1.72x on the HIP step.
  * Test seams that cannot report a false pass: `Verdict` with its ratchet and quantified claims, generated-kernel provenance, per-test aliases with the `@scans` family, one tracked environment spelling with reserved namespaces, complete and floor-checked repository scans.
  * Benchmark trust: result rows carry search provenance and fixture digests, diverged cells report divergence, and the measurement path has a fixture-free smoke test.
  * Training-loop mechanics: LR schedules, global-norm clipping, gradient accumulation, mmap-backed checkpoint loading (Windows arm measured, not asserted), and `trainable_params`.
  * CPU SIMD: whole-vector FMA (packed f32 GEBP 12.6 → 127.2 GFLOP/s at the default flags), the auto-resolved AVX-512 width (130.5 → 225.7 GFLOP/s on a Zen 5), `Max`/`Min` reductions off the per-lane libm calls, and fp8 codecs exhaustively verified — the host sweep and the CUDA/HIP soak arms in-tree, the Metal codec's bit-identity to `builtins.c` established off-tree.
* **1.0: Advanced compiler tiers and schedule-quality follow-through.**
  * Schedule inference as branch-and-bound: a refinement tree over *partial* schedules, legality verdicts carrying their witnesses, and admissible cost floors, so a subtree is refuted or priced before any of its members is built.
  * Inlining joined scheduling as a searchable decision surface, once the concrete-index tracer was retired in favor of the affine access relations.
  * CUDA/HIP graph capture of the fissioned step, software-pipelined double-buffered staging (`cp.async` on CUDA), budget-driven rematerialization, and the CUDA tensor-core profile's remaining shapes (fp8, `ldmatrix` over swizzled staging).
  * Reduced precision on CPU: 16-bit storage with f32 compute, and native fp16 arithmetic where the hardware has it (~2x on an M-series).
  * The `gpt2_mini` step roughly halved on both GPU backends by judging companion coverage at the site's arity, after a time-attribution profile located 70% of the step in five declined kernels.
  * Config profiles (`reproducible` / `performance`), `cc` worker-pool uniformity on hybrid CPUs, and use-site row resolution narrowed to the leaf-tensor rule it always was.
* **0.9: Program search and optimization.**
  * Native affine program analysis and a `Schedule.op_legality` oracle; an analytic roofline cost model that picks untuned defaults and pre-filters the autotune beam (advisory throughout).
  * Deterministic split reductions, pad-to-tile scheduling (PADTO), static partitioning, epilogue fusion, and launch-time symbolic extents.
  * Convolution schedule families: implicit GEMM via packing `Stage`, blocked tile flavors, epilogue twins, compacting strided-row staging, and clamped-window pooling.
  * Mixed precision: a precision-assignment policy, master weights with cast twins, dynamic loss scaling with a fused on-device gate, tf32 matmuls, and forward-only reduced precision by load-time conversion.
  * Liveness-based buffer aliasing; a packed `uniform` that is total over shapes and now backs default parameter initialization.
  * Search survivability: typed candidate-failure containment across Metal/CUDA/HIP, HIP scratch pre-validation, no unparallelized GPU dispatches, and a decline census that accounts for every refusal.
  * A cross-machine benchmark sweep on Metal, CUDA and HIP, with the reports checked in under `benchmarks/`.
* **0.8: Parallel schedules, autotuning, tensor cores, and the AMD HIP backend.**
  * Automatic GPU schedules: hardware axis types render to grid/block/thread loops with launch dimensions, barriers, and shared-memory tiles, validated against per-backend hardware limits.
  * Kernel fission with aligned cross-nest parallelism; CPU kernel-level parallelism through a thread pool; backends renamed to `cc` / `multidev_cc`.
  * Register-tiled `Tile_mma` microkernels, SIMD vector-extension codegen, and CUDA WMMA / Metal simdgroup-matrix / HIP rocWMMA tensor-core paths.
  * Measured schedule search (`Autotune.tune`) with a digest-guarded cache, per-segment schedules, sketch seeding, and placement A/B tuning.
  * The AMD HIP backend via the independent [hipjit](https://github.com/lukstafi/ocaml-hipjit) bindings, and a cross-framework benchmark suite gated on loss parity.
* **0.7: Frontend finalization, compiler optimizations, and paper-ready formal docs.**
  * Removed hosted tensors in favor of explicit context-mediated access.
  * Added axis concatenation/block tensors, RoPE, the decoder-only transformer toy, ternary einsum, sharding primitives, and zero-copy leading-axis slice views.
  * Added loop hoisting, CSE, broader virtual-node inlining, and the universal pool allocator across backends.
  * Added the workshop article, formal core technical report, and shape-constraint-generation notes.
* **0.6.3: Padding inference for convolutions.**
  * Padding inference during shape inference.
  * Toy CNN example: circle counting.
* **0.6.2: "you forgot to specify a hidden dimension".**
  * Menhir einsum parser.
  * Detection of user errors where there is missing information about a hidden dimension: disables guessing "no axes" or "dimension 1" for shapes of parameters.
* **0.6.1: Syntax extension improvements, transformer building blocks.**
  * Heterogeneous precision operations.
  * Counter-based randomness via threefry, second pass (pointwise and weak-but-efficient variants); normal distribution operation.
  * New syntax for inline parameter definitions; record-based syntax instead of string-based.
  * Add transformer and convnet building blocks.
  * Better shape error messages.
* **0.6: more precisions, initialization, counter-based randomness, strided iteration.**
  * BF16, FP8.
  * Extended expressivity of projections and the generalized einsum notation to cover strided iteration and convolution.
  * Parameter initialization on devices.
  * Counter-based randomness via threefry, first pass (vectorized and cryptographic strength).
  * Better precision inference, including top-down propagation.
* **0.5.3: Apple Metal backend.**
  * Also, CUDA backend works on native Windows.
* **0.5.2: More primitive operations.**
  * Supports a lot of primitive operations (including ternary ops), and ternary tensor operations.
  * `%cd` and `%op` support both curried and uncurried operator application syntax.
  * More flexible gradient construction via the `%cd` syntax (better projections inference).
  * Works on Native Windows with the C compiler backend (but CUDA backend blocked by cudajit still).
* **0.5.1: Automatic synchronization and transfers between host and devices.**
* **0.5.0: Stream-to-stream synchronization at the buffer level.**
  * Support for CUDA events, and `Condition`-based events for CPU backends.
  * Overhaul of the backend interfaces, both user-facing but especially internal: full code sharing.
  * Automatic stream-to-stream synchronization on a per-tensor-node basis.
* **0.4.1 Half precision, mixed precision, CUDA virtual devices** (virtual devices renamed to streams in 0.5.0)
  * Half precision. Maybe improvements for mixed-precision computations.
  * Resolve remaining issues with the new scheduler.
  * Initial version of [lib/nn_blocks.ml](lib/nn_blocks.ml).
* **v0.4 Merge buffers, C-syntax backend builder**: a significant refactoring of the API.
* **v0.3 Shape inference, jitted routines**: a major rewrite of the whole project.
  * **v0.3.3**: continuous integration and opam release.
  * **v0.3.2**: new shape inference feature: tracking leftmost axes -- complete inference for splicing, ellipsis-in-the-middle allowed in einsum notation.
  * **v0.3.1**: sanitizing code inclusion (rootness checks).
  * **v0.3.0**: declarative shape inference; replaced the session interface with a "jitted code routines" API. Cuda defunct.
* **v0.2 Inching toward GPU**:
  * **v0.2.1 naive-cuda**: a Cuda backend where blocks and threads are exposed via dedicated axis types.
  * **v0.2.0 stack-as-device**: treating the C function stack as the "device memory".
* **v0.1 GCCJIT backend**:
  * **v0.1.2**: multicore computations using a thread-local "task id" index.
  * **v0.1.1**: inlining scalar constants, improved inlining for virtual nodes.
  * **v0.1.0**: a `Gccjit` backend, single and double precision floats, code compiled as a monolithic update step function.
* **v0.0 Untagged**: basic design around shape inference, high-level and low-level code representation. Now-abandoned Meta-OCaml and OCaml backends.

## Why not just use OWL?

OCANNL follows different design choices than [OWL](https://ocaml.xyz/). For example:

* OCANNL is not functorized, except that it uses first-class modules for backends.
* OCANNL has fewer abstraction layers.
* OCANNL has a more powerful shape inference.
* OCANNL only supports backpropagation, while OWL supports full forward and backward auto-diff.
* Some aspects are more centralized in OCANNL than in OWL and form the "infrastructure":
  * Tensor indexing mechanisms are not extensible, other than changing OCANNL code.
  * Shape inference is fully handled by OCANNL and not extensible, other than changing OCANNL code.
  * [`Tensor`](tensor/tensor.ml) implements "putting pieces together".
  * [`Train`](lib/train.ml) has the optimization "frontend" and utilities.
  * [`arrayjit`](arrayjit), which may one day become a standalone library: generates the code, performs backend-agnostic optimizations (_virtual nodes_ whose computation is inlined), implements the backends.
* Some aspects that are more core to OWL are less encapsulated in OCANNL, so it should be more natural to extend them.
  * Specifically, [`Operation`](tensor/operation.ml) and [`Train`](lib/train.ml) are just collections of functions.
* OCANNL provides lower-level compilation backends than OWL, it is more self-contained in this sense.

## Installation

Although the project is called `ocannl`, the main package is called `neural_nets_lib`, to avoid the (opam linter's) complaint that the name can be confused with other packages. This also clarifies that `ocannl` is composed of `arrayjit` and `neural_nets_lib`.

The dependency on `cudajit` is optional so you have to install it first to enable the CUDA backend. The dependency on `metal` is MacOS-specific but automatic.

### Code Organization

The codebase is organized to separate user-facing recipes from framework internals:

- **`lib/`**: User-facing recipes and utilities
  - `train.ml` - Training utilities and optimizers
  - `placement_tuning.ml` - Placement autotuning (used as `Train.tune_placements`)
  - `nn_blocks.ml` - Neural network building blocks (transformers, attention, convolution, etc.)
  - `ocannl.ml` - Re-exports for backward compatibility
  
- **`tensor/`**: Framework internals (separate library `ocannl_tensor`)
  - `tensor.ml/mli` - Core tensor type and operations
  - `shape.ml/mli` - Shape inference system  
  - `operation.ml` - Tensor operations and DSL modules
  - `ppx_*.ml` - Syntax extensions implementation
  
- **`context/`**: From assignment programs to running code (library `neural_nets_lib.context`)
  - `assignments.ml/mli` - Assignment computations and their lowering
  - `context.ml/mli` - The context-based runtime API
  - `comp_lowering.ml/mli`, `memory_budget.ml/mli`, `autotune.ml/mli` - Program lowering, memory planning, schedule search
  
- **`arrayjit/`**: Low-level optimizing compiler with multiple backends

## Development

NOTE TO POTENTIAL CONTRIBUTORS: while I ~~am~~ might be slowly starting to work with PRs in separate branches rather than just a stream of commits on the main branch, design migrations will be broken into small PRs to avoid main (master) branch staleness; and many changes will still be commits on the main branch. We allow for failing tests on the main branch, although going forward this would hopefully be happening less. Tagged i.e. released versions of the code are guaranteed to work as well as the given stage of the project permitted, the policy is that all tests must pass for releases with the backend `cc` and must have the behavior expected of a backend with all other backends. We try to minimize discrepancy across backends but prefer more stringent tests even if some backends only pass them "in spirit" rather than with exact expectations of the `cc` backend.

**API stability**: none is promised. OCANNL moves fast, and exported surface that is dead,
superseded, or in the way is removed outright in whatever release finds it — version-number depth
tracks release *scope*, not semver (see [Milestones](#milestones)), so a third-component release
retires API too; `CHANGES.md`'s 1.0.2 `### Changed` section is the going rate. There are no
deprecation cycles and no `[@@deprecated]` shims. Removal is the default, not a rule: some
source-level surface is deliberately retained where keeping it costs nothing or serves something
other than caller convenience, and says why in its doc comment. What is kept as a matter of
course is a compatibility alias for a *string a user types* — a backend name, a configuration
key — because a renamed key in a stale `ocannl_config` draws a warning and then falls back to the
default, silently changing what the run does, where a renamed OCaml name fails at your compiler
with the old name in the message. If you need stability, pin a released version.

**Developing on macOS**: the `cc` backend links each compiled kernel as a fresh shared
library and `dlopen`s it, and macOS scans every freshly created binary the first time it is
mapped for execution (Gatekeeper/XProtect). On a default setup this dominates test and
autotune wall time — one autotune test measured 12x slower than on comparable Linux hardware,
almost all of it the scanner. The fix is one setting: add your terminal (and any app that runs
builds for you, e.g. an AI-agent desktop app) to System Settings → Privacy & Security →
**Developer Tools** ("Allow the apps below to run software locally that does not meet the
system's security policy"). The exemption covers every process those apps spawn; nothing in
OCANNL needs configuring. The Metal backend is unaffected either way — its kernels compile
in-process, not through dylibs.

OCANNL uses [`ppx_minidebug`](https://github.com/lukstafi/ppx_minidebug) for debugging. Currently, we migrated to a per-file opt-in scheme for enabling ppx_minidebug at compile time (via environment variables, see the top of `.ml` files in question), and then a unified log level configuration (`ocannl_log_level`) for tuning logging at runtime. Due to the compile-time nature of the per-file settings, run `dune clean` after setting/exporting one of these environment variables.
