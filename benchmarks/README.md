# Cross-framework benchmark suite: OCANNL vs PyTorch vs tinygrad

Apples-to-apples training-step benchmarks built on two pillars:

1. **Identical math, verified.** Every runner loads the same initial weights and data from a
   shared safetensors fixture and trains the same model (n-layer relu MLP, softmax
   cross-entropy, plain SGD). A **parity gate** compares the loss trajectory of the first
   `parity_steps` steps against the PyTorch CPU reference; timing numbers are only comparable
   when the gate passes (fp32 tolerance, `PARITY_TOL` in `orchestrate.py`).
2. **Identical measurement.** Each runner syncs the device around timed regions, does
   `warmup_steps` untimed steps, then reports per-step wall times two ways: `step_ms`
   percentiles (sync after every step) and `queued_step_ms` (enqueue `timed_steps` steps, one
   final sync). One-time cost (graph build / codegen / JIT capture) is reported separately as
   `compile_s`, never amortized into step time. The protocol is written down twice, once per
   language: `Bench_harness.measure_and_emit` for OCANNL, and `run_protocol` in
   `runners/bench_common.py` for both Python runners, which supply only a `step`, a device `sync`
   and their framework's memory counter (gh-ocannl-1008). A protocol change is made in those two
   places, never in an individual runner.

The parity gate doubles as a cross-framework correctness oracle for OCANNL: on its first run
it caught two real backward-pass optimizer bugs (wrong gradients with a correct forward), both
since fixed — CSE alpha-equivalence renaming free loop symbols, and the simplifier's
nested-division rewrite; regression test `test/training/virtual_grads_parity.ml`.

## Workloads

- **mlp_small / mlp_wide** (`model: mlp`, training): n-layer relu MLPs; overhead- vs
  GEMM-dominated.
- **lenet** (`model: conv`, training): LeNet-5 with *valid* convolutions on random 32×32×1
  images, built from the idiomatic nn_blocks pieces (`conv2d ~use_padding:false`,
  `max_pool2d`, `mlp_layer`). Fixture weights are injected into the block-created inline
  params by debug-name token matching (`Bench_harness.inject`). Conv biases are the
  conventional per-channel `[oc]` (the `conv2d` block pins its inline bias to the channel
  row); the Python runners pass them as the conv's own bias argument.
- **cifar_conv** (`model: conv`, training): a cifar-scale two-conv classifier — 3-channel
  44×44 images, *valid* 5×5 convs (the classic LeNet kernels) into 32 then 64 channels
  (gh-ocannl-500). Both conv GEMM rows are 8-row-block eligible: `conv1`'s output row is 40
  and `conv2`'s is 16; `conv2` additionally has out-channels 64 and reduction 32, so its
  row/oc/red are all multiples of the GPU intrinsic 8×8×8 tile and the GPU row-block staged
  leg is proposable alongside the CPU cache-panel leg. The 5×5/44 geometry is deliberate:
  with valid 3×3 convs and 2×2 pooling the deep conv's row is always ≡ 2 (mod 4), never
  divisible by 8. Same builder as `lenet` (channel count, kernel, padding, and input
  channels are all spec-driven).
- **cifar_stride** (`model: conv`, training): the stride-2-stem sibling of `cifar_conv`
  (gh-ocannl-502): 3-channel 51×51 images, `conv1` a *valid* 5×5 conv at **stride 2** (the
  strided downsampling site the compacting Stage targets), `conv2` a valid 5×5 at stride 1,
  into 32 then 64 channels. The geometry keeps both conv GEMM rows multiples of 8 (24 and
  8), so once the seeding wave admits compacting-eligible strided sites the same
  blocked/staged legs are proposable here as on `cifar_conv`. Until then the strided conv
  exercises only the reorder-serial and default-fissioned paths — recorded as the baseline
  the compacting-Stage seeding is measured against. Strides are spec-driven
  (`stride1`/`stride2`, default 1, valid-only) through the same builder as `lenet`.
- **cifar_resnet** / **cifar_resnet_b1** / **cifar_resnet_b8** (`model: conv`, `arch: resnet`,
  training): a reduced ResNet-style classifier (gh-ocannl-1161) at batch 64, 1 and 8. Batch 8
  exercises both sides of the strided shortcut rule (gh-ocannl-1397): the stage-2 width of 16
  beats the batch row, and the stage-3 width of 8 ties it. The batch-8 spec can generate a local
  fixture for smoke runs. A measured publication needs its own digest and records from the boxes
  holding those bytes. The model uses 3-channel 32×32 images, a padded 3×3 stem into 16 channels, and
  one residual block per stage at 16, 32 and 64 channels: two **padded 3×3 stride-1 convs**
  (`s<i>c1`, `s<i>c2`), the **residual add** (`s<i>res`, then its relu `s<i>out`), and from
  stage 2 on, downsampling by a 2×2 max pool on the main path with a **stride-2 1×1 conv** on
  the shortcut (`s<i>sc`); a final 2×2 pool feeds the `cifar_conv` head (fc 128, fc 84, 10
  classes). Every conv has a per-channel bias. These are the shapes the earlier conv workloads
  lack: a 3×3 stride-1 site (gh-ocannl-505's Winograd), an operand with a second reader (each
  block input feeds both the 3×3 conv and the add, or both the pool and the shortcut;
  gh-ocannl-1147), a 1×1 conv, and batch 1 (gh-ocannl-1148: the strided 1×1 conv's GEMM row is
  the batch axis). Deliberately left out: batch norm (running statistics are unimplemented,
  gh-ocannl-879, and its epsilon and variance conventions would test the parity gate rather than
  the convs), padded stride-2 3×3 convs (frameworks disagree on their output size) and
  `Nn_blocks.resnet_block` (which needs batch norm). The shortcut is spelled `conv2d
  ~kernel_size:1 ~stride:2 ~use_padding:true`, like `resnet_block`'s downsample conv: a 1×1
  window has a zero margin, while OCANNL's valid mode at stride 2 would need an odd input
  extent. It reads `x` at `(2*oh, 2*ow)`, exactly as the Python runners' unpadded stride-2 1×1
  conv does. The model is `Bench_conv_model.resnet` (`runners/ocannl/bench_conv_model.ml`),
  shared with `bench_conv_diag`; the site names above are debug names its kernels write, which
  is how the [cell names](#cifar_resnet-cell-names) attribute a kernel to a site.
- **gpt2_mini** (`model: gpt`, `mode: infer`): pre-LN GPT-2-style decoder (4 layers, d=256,
  8 heads, seq 128, vocab 1024, tanh-gelu, learned positional embeddings, tied lm_head,
  causal mask filled with `-inf` since gh-ocannl-548; the Python runners keep `-1e9`, which
  is the same number after `exp` at every precision they run), forward-only. The parity
  metric is softmax-CE of the
  logits against fixture target ids, recorded per batch with no updates; the report shows
  tokens/s. Token embedding uses the logical one-hot gather (gh-343); LayerNorm is the
  idiomatic `Nn_blocks.layer_norm` (gammas/betas injected by name like the attention
  weights).
- **gpt2_mini_train** (`model: gpt`, `mode: train`): the same architecture and fixture
  layouts trained with plain SGD (gh-ocannl-551) — every weight (including `wte`, tied to
  the lm_head, and the positional table `wpe`) is a parameter, and the step is backprop plus
  `p -= lr * grad` in all three frameworks. This is the matmul-dominated *training* cell:
  the mixed-precision recipe (master weights, storage policy, f16 dynamic loss scaling) and
  the task-5 gate-cost legs need an optimizer, so on `gpt2_mini` they do not exist at all —
  only here. Fewer steps than the inference workload, since a step is ~3x the work. In
  OCANNL a parameter has no batch axes, so the trained `wpe` is a `[seq]x[d_model]`
  output-axis table added by an einsum that places its seq axis onto the sequence batch axis
  (inference keeps the plain broadcast add over a `[seq]`-batched constant).
- **gpt2_mini_s512** / **gpt2_mini_s1024** (`model: gpt`, `mode: infer`): the long-context legs
  of gh-ocannl-483 — the `gpt2_mini` architecture at seq 512 and 1024 (GPT-2's native context),
  with the batch shrunk to keep a step near 1024 tokens (2 and 1 sequences per batch). The
  `[seq, seq]` attention intermediates grow 16x and 64x over `gpt2_mini`'s while the matmul
  work grows 4x and 8x, which is what makes these the workloads the online-softmax rewrite
  (`online_softmax=true`, in the `approximate` profile) exists for; `gpt2_mini` at seq 128 is
  matmul-dominated and the rewrite's prize there is a few percent of the step. These are
  gh-ocannl-720 leg 2's constant-token inference curve: batch 8/2/1 at seq128/512/1024,
  with total attention-score storage growing 4x/8x; changing batch also changes scheduling.
  Seq1024 reuses the bounded v1.1 endpoint rather than adding seq2048.
- **gpt2_mini_train_s512** / **gpt2_mini_train_s1024** (`model: gpt`, `mode: train`): the
  training recipe of `gpt2_mini_train` at the long-context legs' shapes (seq 512 at batch 2, seq
  1024 at batch 1; 1024 tokens per step), for the fused attention backward of gh-ocannl-1002
  (`online_softmax_backward=true`), whose prize is the `[seq, seq]` gradient buffers the composed
  backward keeps; with the seq128 baseline these form gh-ocannl-720 leg 2's training curve
  for attention/memory pressure and narrow reductions (gh-ocannl-565/682).
  **gpt2_mini_train_b1_s128** / **_b1_s256** / **_b1_s512** are the same recipe at
  batch 1: with `gpt2_mini_train_s1024` they are a sequence sweep at fixed batch, which separates
  quadratic buffers from linear saved state (the constant-token fixtures above conflate batch and
  sequence scaling). `gh1002_cells.py` runs the gh-ocannl-1002 matrix over all of them
  ([report-gh1002-fused-backward.md](report-gh1002-fused-backward.md)). `gh1003_fold_cells.sh` runs the
  gh-ocannl-1003 block-fold matrix (the composed, two-pass and fold-B attention forms on the
  inference fixtures, per-segment attribution, cc, and the two training fixtures under the fused
  backward; [report-gh1003-block-fold.md](report-gh1003-block-fold.md)); like `gh1133_cells.sh`,
  its cells print the per-kernel table (`BENCH_KERNEL_TABLE=1`) unless `KERNEL_TABLE=0`.
- **gpt2_mini_b1** (`model: gpt`, `mode: infer`) / **gpt2_mini_train_b256**
  (`model: gpt`, `mode: train`): the same decoder at seq128 with batch1 (128 tokens/step)
  or batch256 (32768 tokens/step), gh-ocannl-720 leg 4. Against the batch8 workload in the
  same mode they expose latency and submission overhead (gh-ocannl-488), versus GEMM
  throughput and memory pressure (gh-ocannl-565). Batch1 cycles four input batches;
  batch256 training uses one batch repeatedly to keep its fixture under 15 MB, with SGD
  lr 0.01 and six parity steps. Small fixtures do not imply small activations; the large
  batch must fit the backend's discrete or unified memory. An eager torch comparison
  includes framework overhead and does not establish kernel-only efficiency.

`orchestrate.py --precision bf16 f16` over the sequence and batch workloads adds
OCANNL's reduced-storage cells against the f32 torch CPU oracle (gh-ocannl-720 leg 7,
for gh-ocannl-680/682), with precision/regime-specific envelopes and untuned versus tuned
scheduling kept distinct.

The v1.1 transformer [report](report-gh720-transformer.md) analyzes each leg and embeds the
suite driver's generated tables. HIP gfx1102 (discrete memory) and Metal (M4 Max unified memory)
are reported, along with ten passing cc cells. Ten cc cells exceeded their protocol time caps;
28 reduced-format cc cells were skipped and remain outstanding. Metal exact f16 passes every
endpoint, whereas HIP's invalid exact-f16 and beyond-exact approximate rows are retained.

### cifar_resnet cell names

The v1.1.2 conv issues each close against a named cell of the `cifar_resnet` leg, before and
after, on one box; the untuned baseline cells on rog-nv (CUDA), m4-max (Metal) and minix (HIP) are
in [report-gh1161-resnet.md](report-gh1161-resnet.md), re-measured with the tuned cells on 2026-10-30 in
[report-gh1161-resnet-20261030.md](report-gh1161-resnet-20261030.md), and at the 1.2 tag, with
`1fc57811`'s untuned cells as a same-window anchor, on 2026-11-20 in
[report-gh1161-resnet-20261120.md](report-gh1161-resnet-20261120.md). A **step cell** is `<workload>/<backend>/<variant>/<regime>` (the regime
`exact` or `approximate`), e.g. `cifar_resnet_b1/cuda/tuned/exact`: the step p50 of that
`orchestrate.py` row. A **site cell** is a step cell plus a site family, e.g.
`cifar_resnet_b1/cuda/tuned/exact · sc1x1s2`: the summed kernel times (each the median of its
timing calls since gh-ocannl-1694, a min-of-20 before) of the kernels the
step shipped that write the family's names, as `gh1161_sites.py <cell-log-dir>` prints them from
a sweep run with `BENCH_KERNEL_TABLE=1 BENCH_CELL_LOG_DIR=<cell-log-dir>`. The families:
`pad3x3` (the padded 3×3 stride-1 convs: `stem`, `s<i>c1`, `s<i>c2`), `resadd` (the residual
adds, `s<i>res`) and `sc1x1s2` (the stride-2 1×1 shortcuts, `s<i>sc`); `--per-site` adds one
column per site. A kernel counts toward every family it writes names of, so a fused kernel is in
several columns and the columns do not sum to the step; a kernel writing only unnamed nodes (a
conv's raw output) is `unattributed`. On `cc` cite the step cell: its site cells are only
as fine as the step's segmentation. A diagnostic per-site split on `cc` is still possible:
`bench_conv_diag` with `BENCH_SEG_TIMES=1` under `OCANNL_CC_PARALLEL_GRID=none` (lower
`OCANNL_CPU_SCHEDULE_MIN_WORK` if a nest stays unannotated and its segment coalesces) times
single-threaded segments that sum to the serial step
(gh-ocannl-1549; [agent note](../docs/agent-notes/training-and-performance.md)). Each issue's cell:

| issue | cell |
|---|---|
| gh-ocannl-505 (Winograd F(2×2, 3×3)) | `cifar_resnet/<gpu>/default/approximate · pad3x3`, beside the same cell in `exact` |
| gh-ocannl-1148 (strided 1×1 at batch 1) | `cifar_resnet_b1/<gpu>/tuned/exact · sc1x1s2`, and its step cell |
| gh-ocannl-1397 (strided 1×1 at batch 8) | `cifar_resnet_b8/<gpu>/tuned/exact · sc1x1s2`, and its step cell |
| gh-ocannl-1147 (staged operand with a second reader) | `cifar_resnet/cc/tuned/exact` (step) |
| gh-ocannl-697 (the conv family tree) | `cifar_resnet/<backend>/tuned/exact` and `cifar_resnet_b1/<backend>/tuned/exact`, with `· pad3x3` on a GPU |
| gh-ocannl-503 (whole-routine zeroed GPU conv sites) | `cifar_resnet/<gpu>/tuned/exact` under `--cell-flag '*/<gpu>/tuned:schedule_fission=false'` |

For a GPT memory preflight, set `BENCH_FOOTPRINT_ONLY=1` with `BENCH_FIXTURE` when running
`bench_gpt.exe` directly. It prints modeled working and constant pool bytes for both placement
arms and compares the total with the backend's free and total device bytes when available.
The model counts the whole work-carrying routine, including nodes already resident after
parameter initialization. The free-memory comparison is conservative when those nodes are
reused. The runner exits before tuning, compiling the benchmark step, or timing it.

## Layout

- `workloads/*.json` — workload specs; `gen_fixtures.py` generates
  `fixtures/<name>.safetensors` with initial weights in OCANNL's axis conventions (output
  axes then input axes; channels-last images — layouts documented per model in the
  generator), dataset, and all hyperparameters in the safetensors `__metadata__` map, so
  fixtures are self-describing and runners need only the fixture path.
- `fixtures/DIGESTS.txt` + `fixture_digest.py` — **which content a published number is on, and
  whose** (gh-ocannl-645, gh-ocannl-759). The fixtures are gitignored regenerable artifacts, so
  this file is the only checked-in statement of what one contains. Its header's
  `# measurement-boxes: <origin>...` field declares the complete set of boxes that publish
  measurements (gh-ocannl-850), independently of the entry rows; that is what lets regeneration
  and reports identify a declared box whose entry is missing instead of mistaking the silence for
  a box that never measures there. `gen_fixtures.py` records
  `<sha256>  <bytes>  <name>  <origin>  <digest-kind>` as it generates (announcing a *changed* or missing digest loudly,
  and leaving a reviewable git diff), `orchestrate.py` refuses to measure a fixture whose bytes
  match no recorded entry (`--no-fixture-digest-check` opts out, for a deliberate regeneration
  you are about to re-record), and every result row and report section states the digest *and
  the origin* it ran on. The SHA-256 is over a canonical stream: sorted metadata followed by
  tensors in name order, including every tensor's name, dtype, shape, and payload. Safetensors'
  process-random metadata serialization therefore does not change it, while any content consumed
  by a runner does. Fixture content depends on the spec, on the generator, *and* on the numpy
  version that drew the random streams — numpy promises no `Generator` stream stability across
  releases — so a mismatch is real information even when `workloads/` is untouched. A fixture
  row keeps physical `<bytes>` for diagnostics, but `content-v1` identity is the canonical digest
  alone; valid header padding and layout can change file size without changing content. A fixture
  regenerated at a different spec revision is otherwise invisible: it is consumed **uniformly**
  by every cell, and the cross-cell parity gate compares cells with each other, not with the
  workload the report names, so it certifies exactly as it certifies the intended one.
  Origins are portable IDs: they start with an ASCII letter or digit and contain only ASCII
  letters, digits, dots, underscores, and hyphens. The same IDs key cross-box sweep log paths, so
  path separators and platform-specific filename punctuation are refused before a file is written.
  Rows without `<digest-kind>` predate gh-ocannl-1007 and are read as `raw-v1`: they still verify
  the original file bytes, and `--record` migrates only the named box's available files to
  `content-v1`. They are kept visibly legacy until their original files are available; relabelling
  an old raw digest as canonical would invent evidence the digest cannot contain.
  The current declaration names `m4-max` (the Apple M4 Max/macOS measurement host, `mac-studio`),
  `m4-pro` (the 14-inch Apple M4 Pro/macOS measurement host, `macbook-pro`), `minix`, and
  `rog-nv`, plus `tuf` (HIP gfx1102 with discrete VRAM). Historical Metal reports have [unverifiable fixture provenance](#historical-metal-fixture-provenance):
  later m4-max records establish new baselines, not recovered historical measurements.
  Absent records mean missing attribution, not an omitted measurement host. `m4-pro` records
  copies unchanged from `m4-max` for the 17 fixtures in its store (every `m4-max` fixture except
  `gpt2_mini_b1`). TUF has
  transformer records only, copied unchanged from m4-max, including the two new batch
  endpoints generated with the mac-studio bench venv; its non-transformer absences are
  likewise explicit missing-record warnings.
  - **Entries are per box, and a different `raw-v1` row was never evidence of a different
    stream.** Two rows under one name are two boxes' records; a fixture MATCHes if it is *some*
    recorded box's bytes, and the report names which. Before gh-ocannl-1007 a row hashed the file,
    whose bytes change with safetensors' per-process metadata key order, so rog-nv and minix
    recorded different rows for one content: their recovered originals of `cifar_conv`,
    `cifar_stride`, `mlp_small` and `mlp_wide` differ in key order alone and share one
    `content-v1` digest per fixture (gh-ocannl-2004, which migrated those rows). `gpt2_mini`'s
    two `raw-v1` files, the ones `report-hip.md` (minix) and `report-gh675-cuda.md` (rog-nv) ran
    on, are gone -- both boxes have held m4-max's bytes since gh-ocannl-1357 -- and with fifteen
    metadata keys no key-order search can rebuild them, so whether those two differed in content
    is unknown: their sizes were equal, and every pair whose bytes survived differed in key order
    only. Today every fixture's rows agree across the boxes that record it. Within-box
    session-to-session comparisons stand either way.
  - **Pin fixtures you already have, without regenerating**: `python3 benchmarks/fixture_digest.py
    --record` (add `--origin <box>` when the hostname is not the name the reports use). It is
    stdlib-only — no venv needed — and it leaves every other origin's entry alone.
    `python3 benchmarks/fixture_digest.py --check` reports what is on disk against what is recorded, and
    exits non-zero on anything that is not a MATCH; with `--expect-origin <box>` also on a MATCH
    that is not `<box>`'s bytes, which is how a driver pinned to one box's records asks (the
    report's origin field joins every agreeing box, so it is no thing to grep). `--check` also
    prints, per fixture, the declared measurement boxes with no entry (the reports' MISSING DIGEST
    RECORD line); `--expect-recorded <box>` (repeatable) makes "the record is complete for
    `<box>`" an exit status, whether or not that box's entry is the bytes on disk.
    `--check-names` asks the same per fixture NAME and reads no bytes (gh-ocannl-1356): positional
    arguments are names (`gpt2_mini_b1`, `gpt2_mini_b1.safetensors` or a path to one, which need
    not exist), and by default every name with a row or a workload spec in `workloads/` — so
    `python3 benchmarks/fixture_digest.py --check-names --expect-recorded rog-nv` confirms from
    any checkout that rog-nv's rows landed, fixtures held there or not. A name with no row and no
    spec is refused as the misspelling it most likely is. Both tools refuse an origin they cannot
    trust rather than inventing one: an explicitly empty `--origin` (how `--origin "$BOX"`
    fails when `$BOX` is unset) and a host that reports no name at all, since a shared
    placeholder would let the next such box overwrite this one's entry under it.
  - **Recording a box's copy of bytes already on record**: `python3 benchmarks/fixture_digest.py
    --record-matching --origin <box> <copies>` records each copy as `<box>`'s bytes only when its
    canonical digest equals an existing `content-v1` row, so the row says this box measures a
    workload some box already measures and nothing more. It refuses bytes that match no
    `content-v1` row (an unrecorded name, a regenerated copy, a match against a `raw-v1` row
    alone), a fixture `<box>` already has a different row for (a content change or a new content
    baseline, which redefine what the box's past reports were on, or a raw-v1 migration — plain
    `--record` performs and announces each), and a `<box>` the header does not declare. It
    judges every fixture before writing, so one refusal records nothing; a copy `<box>` already
    has this row for is reported as already recorded. Run it on the box against the bytes it
    holds, and `--check --expect-origin <box>` the copies afterwards.
  - **Regeneration is a cross-box event.** `gen_fixtures.py` draws from *this* box's numpy, so
    regenerating here does not give the other measuring boxes the same workload — it gives this
    box a new one and leaves theirs behind. Coordinate it across every origin in the header's
    `measurement-boxes` field in one go, or the boxes diverge again; the generator names boxes
    with a different entry and boxes with no entry, and generated reports carry the same missing-record
    warning. Recording is not the same act: `--record` pins what exists and changes no
    number's meaning. `gen_fixtures.py` reads `DIGESTS.txt` *before* it builds anything, so a
    file it could not record into (a pre-gh-ocannl-759 unattributed line, a malformed row) stops
    the run while the bytes your published numbers are on are still on disk. It then builds
    every spec into a staging directory and replaces fixtures only once all of them built, so a
    spec that fails to build exits nonzero, naming the spec, with every fixture and `DIGESTS.txt`
    unchanged (gh-ocannl-1059). A symlinked fixture keeps its link: the new bytes land in the
    shared target, so every tree linking it moves to them together.
- `runners/ocannl/bench_{mlp,conv,gpt}.ml` + `bench_harness.ml` — OCANNL runners
  (`dune build benchmarks/runners/ocannl/bench_mlp.exe` etc.). Env: `BENCH_FIXTURE` (path),
  `BENCH_TUNE=1` (`Train.tune_placements`: autotunes both the default placements graph and
  the materialize-all graph, keeping the measured winner), `BENCH_MATERIALIZE=1` (materialize
  intermediates without tuning), `BENCH_PRECISION=bf16|f16` (mlp and gpt, gh-ocannl-492);
  backend via the usual `--ocannl_backend=cc|metal|cuda|hip`. `bench_gpt` dispatches its step
  shape on the fixture's `mode`, like the Python runners: forward-only for `gpt2_mini`,
  backprop plus SGD for `gpt2_mini_train`; `bench_conv` dispatches its model on the fixture's
  `arch` (`Bench_conv_model.build`: the two-conv classifiers, or `resnet`).

  `bench_mlp --self-test` (gh-ocannl-702) runs the measurement path with **no fixture and no
  Python**: `Bench_harness.run_self_test` fabricates a tiny model in memory, drives the whole
  protocol -- parity window, warmup, per-step-synced percentiles, queued mean -- and prints a real
  result line, on whatever backend the usual `--ocannl_backend=` selects. It is deliberately *not*
  a comparable cell: its bytes are not the byte-identical fixture the parity gate is built on, and
  the emitted record says so (`"workload":"selftest-tiny"`, `"variant":"self-test"`). Use it to
  smoke a fresh checkout or a new backend before provisioning `benchmarks/.venv`, and to see what a
  result line looks like. `test/operations/bench_self_test` runs the same mode in CI and asserts
  that the emitted record is well-formed, so the emitter every benchmark number flows through has
  an executable guard that needs no fixtures. The mode lives in `Bench_harness`, so a second runner
  can offer it in one line.

  **Which precision legs a workload has is a property of the workload, not of the flag**
  (gh-ocannl-551), and the shared flag parsing lives in `Bench_harness` so a new flag cannot
  quietly apply to one runner only:

  | leg | conv | gpt (`mode: infer`) | mlp / gpt (`mode: train`) |
  |---|---|---|---|
  | `BENCH_PRECISION=bf16\|f16` | — (refused: f32 only) | load-time weight conversion | master weights + cast twins |
  | `BENCH_STATIC_SCALE=1`, `BENCH_GATE_INTERVAL=N` | — (refused: f32 only) | — (refused: no optimizer) | yes |

  Under a training fixture `BENCH_PRECISION` is the mixed-precision recipe: f32 master weights
  with reduced-precision cast twins, storage policy over the model body with the loss head (and,
  for gpt, the layer norms) kept f32, and for f16 dynamic loss scaling, whose per-step host-read
  inf/nan gate is included in the reported step times. Under the forward-only gpt fixture it
  re-precisions by load-time conversion instead — data-backed weights convert at wrap
  (`TDSL.wrap ~prec`), attention params through the storage policy (no optimizer, so no master
  copies and no loss scaling). Parity is gated at the looser `PARITY_TOL_PRECISION` envelopes.
  In the gpt graph the attention softmax computes in the reduced precision with the rest of the
  body, f16 included: gh-ocannl-548 made the causal mask's fill `-inf` (representable, unlike the
  `-1e9` that the fp16 constant guard rejected) and gh-ocannl-547 took reduction identities out of
  that guard's scope. Before those two the f16 gpt cells could not compile at all.

  The gh-ocannl-492 task-5 gate-cost legs (f16 and a training workload only):
  `BENCH_STATIC_SCALE=1` fixes the loss scale with no gate and no host read — the
  discriminating experiment for how much of f16's step cost is the dynamic gate;
  `BENCH_GATE_INTERVAL=N` uses the fused on-device gate with the host sampling a sticky window
  checksum every N steps (reported precision `f16-static` / `f16-gatedN`; orchestrate flag
  `--precision f16-static f16-gated16`). On a forward-only fixture the runner *refuses* them
  with a message naming why, rather than ignoring them.

  The f16 legs start from the fixture's `loss_scale` metadata (a workload spec field, defaulting
  to torch's 65536), overridable with `BENCH_LOSS_SCALE=<float>`. It matters most to the static
  leg, which never adapts: a scale whose first step already overflows diverges it outright, while
  the dynamic legs would merely spend backoff steps inside the parity window. Both current
  workloads run at the default.

  Debug helpers: `BENCH_DEBUG=1` prints param names/dims (conv/gpt) or bias gradients (mlp) and
  exits; `BENCH_NO_SGD=1` compiles the gradient update without the SGD step (mlp);
  `BENCH_NO_SLICE=1` skips `@|` batch slicing (mlp, single-batch fixture);
  `BENCH_KERNEL_TABLE=1` (all three runners, gh-ocannl-1002) prints on stderr every kernel the
  dominant-kernel instrument timed -- per shipped segment its median time with its range
  (gh-ocannl-1694; *Per-kernel tables* under Methodology notes), launch geometry, tensorization census and
  written nodes -- the per-kernel attribution of the step as shipped, after the timed steps and
  the memory reading (off with `BENCH_DOMINANT_KERNEL=0`);
  `BENCH_TWIN_PLACEMENT=materialized|virtual` (mlp, reduced precision) pins the master weights'
  cast twins instead of leaving them to the virtualization heuristics
  (`Mixed_prec.Twin_materialized`). The twins' placement decides whether a tensorized candidate is
  *seeded at all* on a uniform-format backend (gh-ocannl-546): with virtual twins the matmul site
  reads each f32 master through a scope that rounds it (gh-ocannl-1866), a read the recognizers
  do not see through, so the default-placement arm proposes no tensorized candidate for that site
  — materializing three small weight casts is enough to make them reachable at that arm's cost.
  `BENCH_PRESEED_TWINS=1` (mlp, reduced precision) reaches the same placement through
  `Context.decide_materialized` instead: a context-level *decision* rather than a tnode-level
  intent, so unlike `BENCH_TWIN_PLACEMENT` it is visible to the placement A/B and composes with the
  gh-555 flip chain. The two are refused together: declaring the intent as well either nullifies
  the pre-seed (`virtual` — `decide_materialized` skips declared-virtual nodes by contract) or
  applies it to both arms (`materialized`), and neither shows up in the result line. `BENCH_TUNE_REPORT=1` (mlp) prints each search's report fields on stderr —
  both placement arms under `tune arm:` and each `tune_inline_flips` refinement search under
  `tune flip:`; `BENCH_FLIP_DUMP=1` (mlp) prints the default-placement compile's whole
  `flip_candidates` list, which is how "this node is not a searchable decision" is told apart from
  "it ranked below `tune_inline_flips`" (gh-ocannl-558,
  [report-gh558-hip-flips.md](report-gh558-hip-flips.md)).
  `BENCH_TUNE_CUT_AFTER=N` (all three runners, gh-ocannl-1388) keeps the readings of each
  search's first N admitted timing windows and refuses every later one through the measurement
  seam, so a search still compiles and attempts its candidates but crowns among the first N timed:
  the search a budget or a contended box cuts short. With N=1 it measures the floor a search's
  first candidate sets -- on CUDA and HIP the seeded untuned plan, which the tuner seeds first --
  so a tuned cell under it should match the untuned cell, in a regime without
  `model_default_schedule=true` (the `approximate` and `performance` profiles set it, and their
  untuned cell ships the model's pick, which no candidate reproduces). Each `tune` arm's `timings_contended`
  in the result line counts the refused windows, which is how a cut cell reads apart from a full
  search. A cut search is never cached: its refused windows make its measurement set incomplete
  (`Autotune.search_measurements_cacheable`), so the tuned cell's replay pass finds nothing to
  replay, searches (cut) again, and `orchestrate.py`'s provenance gate exits 1 on its search-pass
  step times. Those times are still usable for the cut's question -- a searching process only
  inflates its launches, so a cut cell that matches the untuned cell there matches it a fortiori --
  and the search runs its full compile cost, about 50 min per pass for gpt2_mini_train on rog.
  To bound a cell's search instead, set the config key `autotune_budget_seconds`
  (`OCANNL_AUTOTUNE_BUDGET_SECONDS=S`, gh-ocannl-1409): once S seconds have passed since a
  search started, it compiles nothing more beyond the untuned floors and crowns its incumbent. It
  stores that crown, marked as cut, when its timings were clean, so the tuned cell's replay pass
  under the same setting replays it. The result line says so: the arm's `budget_cut` is true on the
  search pass and on the replay, and its `budget_s` is the budget that arm's call resolved
  (gh-ocannl-1438; `null` for none). Each placement arm is its own search, so a two-arm search pass
  takes about twice S, plus the overrun: the excess of the compile in flight, or of the winner's
  recompile (reserved at the projected compile cost, gh-ocannl-1604), over that projection: the
  costliest compile before it, the cold compiles that filled the kernel code cache aside once a
  compile reused a kernel (gh-ocannl-1667), one timing batch, and the floors -- the base compile and the baseline's timing window
  among them, charged but ahead of the first check. To bound the whole
  `Train.tune_placements` call instead, set `tune_call_budget_seconds`
  (`OCANNL_TUNE_CALL_BUDGET_SECONDS=T`, gh-ocannl-1440): one clock for the call, each search cut at
  its share of what is left (divided among the searches still planned), and the flip refinement
  stopped once T is spent. Each arm then carries `call_budget_s` (T) and `call_share_s` (its share)
  beside `budget_s`; the overrun is each search's own, plus arm B's floors when arm A spent T, plus
  the shipped routine's compile.
  A tuned cell searches on a scratch lineage holding the fixture's weights (conv and gpt, through
  `Bench_harness.tuning_scratch`; mlp's parameters are built from the fixture), so each arm's
  `best_ms` is a time on the data its timed steps train (gh-ocannl-1557).
  `BENCH_TUNE_SCRATCH_WEIGHTS=init` (conv, gpt) searches on the `Train.init_params` draw instead,
  which is how the runners searched before: the default-placements arm's code branches on its
  activations, and on cifar_resnet/cc its shipped step then ran 18–28% above its crown, against
  about 5% for the materialize-all arm; on the fixture the gap was 4% on minix (Zen 5) and 9% on
  a shared M4 Max, the rest being the search's own training steps drifting the scratch weights.
  The search now restores its lineage's state before every timing window (gh-ocannl-1621): on
  mac-studio (M4 Max, a measurement window, 200 s per arm) arm A's replay p10 is 0.4% over its
  crown (99.99 vs 99.61 ms; p50 101.19) and arm B's 1.1%, each within its replay's p10-p50 spread.
  `benchmarks/gh1557_cells.sh` runs that A/B.
  `BENCH_WEIGHT_SWAP=<blocks>` (conv) asks the values question directly: it times the SAME compiled
  step in one process on the init draw and on the fixture, in alternating blocks of
  `BENCH_WEIGHT_SWAP_STEPS` steps (default 20) with the params restored before each, prints
  `weight-swap:` per-set p10/p50 and their ratio, and exits instead of running the protocol
  (gh-ocannl-1622; `BENCH_MATERIALIZE=1` gives the materialize-all arm).
  `BENCH_TIMING_TRACE=1` (all three runners) splits a searching process's wall between candidate
  timing and the rest (gh-ocannl-834). Every `Autotune.time_routine` call reports one record as it
  returns (gh-ocannl-1263), printed as its calibration probes, one call line (the batch depth it
  settled on, its launches -- a discarded contention window's included -- how many of its window's
  batches it `reused` from the calibration (a depth-1 settle, gh-ocannl-1074), its
  warmup-plus-calibration and timed-loop walls, and running totals, so a cell killed at its cap
  still leaves a lower bound) and one `timing-trace: decision` line; plus one line per candidate
  attempt (a compile, unless `autotune_bound_pruning` prunes it first) and a closing summary with
  the depth histogram. Each search's `baseline` is an attempt too -- it is compiled, though a GPU
  backend never dispatches it (gh-ocannl-532) -- so the trace's attempt count runs one per search
  ahead of `autotune_progress`'s `attempts`, which leaves the baseline out. An untagged call (the
  untuned control `autotune_log=true` times) is marked as such and counted apart. A tagged call
  that raised after its pre-dispatch validation returns no record; the trace prints a
  `timing-trace: raised` line naming its kind, its candidate (`baseline` for the baseline), the
  phase tag it left under and its exception (gh-ocannl-2246). The kind is read off the exception
  (gh-ocannl-2330): a window cut as hopeless or stopped by the budget (`Timing_hopeless`,
  `Timing_stopped`) is `unranked` -- the search working, not a failure -- and the summary tallies
  those as `N unranked timing windows`, with their wall (no other total holds it: the session's
  timing side is calib plus timed plus that), still complete; any other exception is `failed`, and the
  summary then says INCOMPLETE with their count. `bench_output.trace_raised` reads those lines, and
  `trace_summary` the two tallies (`raised`, `unranked`, with `unranked_s`); a capture from before gh-ocannl-2330 names
  no kind and counts its unranked windows in INCOMPLETE. A call that raised in its timed window had finished
  its calibration, so its `raised` line is followed by that calibration's probes and decision, as
  `timing-trace: calibration probe of raised <n>` and `timing-trace: decision of raised <n>` lines
  (gh-ocannl-2600), the decision ending `window raised` where a returned call's names its admission;
  a `raised` line without them raised before its calibration settled. A `timing-trace: search done` line marks where the measured
  compile (`compile_s`) ended, so a cell cut off later is not read as a search still running. The
  decision line (gh-ocannl-1199) carries the search phase (`playoff` for the composite playoff),
  the calibration exit that chose the depth (`measured_batch`, `affine_projection`,
  `cap_measured`, `budget_exhausted`, ...), its latest affine fit with the fitted fixed and
  marginal costs and the fit's verdict (`boundary_floor` is the gh-ocannl-1184 depth-2 retention),
  the cap-directed probes, what the projection bound, wall-bounded fallback or rescue changed, the
  probe budget used, and the admission verdict (`admitted`, `refused_unbatched`, ...). It only
  observes the tuner, so the searched schedules are the ones an untraced run crowns. The same
  settle and admission reach `results.jsonl` without the trace: each `tune` arm carries
  `timing_decisions`, its search's counts keyed by settle and then admission (e.g.
  `{"singles_reach_target":{"admitted":40},"measured_batch":{"admitted":12,"refused_contended":1}}`),
  so a sweep compares calibration behaviour across boxes without scraping stderr.
- `runners/pytorch/run.py` — flags: `--device cpu|mps|cuda`, `--regime exact|approximate`
  (exact, the default and the parity reference: `highest` matmul precision, cudnn tf32 off,
  hand-composed attention; approximate: torch's own defaults — `high` matmul precision,
  `cudnn.benchmark`, `scaled_dot_product_attention` — recorded per result line as
  `regime_settings`, gh-ocannl-719), `--compile` (torch.compile
  variant, which reports whether inductor's codegen ran here or came from its cache),
  `--compile-mode MODE` (a `torch.compile` mode such as `max-autotune` — the honest analogue of a
  tuned cell, since it benchmarks kernels; measured for gh-ocannl-675 but not a matrix cell) and
  `--retime` (time a second block of `timed_steps` in the same process, which is what separates
  "a process that searched is slower per launch" from first-block warmup). Beside the matmul
  policy, every result line says what the run's tensors were (gh-ocannl-1208), read back from the
  run rather than from a flag: `param_dtypes` (every model weight, after the steps),
  `input_dtypes` (the batch the first step handed the model), `autocast` (`{"enabled", "dtype"}`
  as torch's per-device getters answer inside that step; null where torch cannot say) and
  `effective_precision`, the label the floating tensors share (`f32`, `bf16`, ... or
  `mixed(...)`). The sweep stamps every torch cell `precision: f32` and fails a row the run
  contradicts — a weight cast on load, an enclosing autocast, a requested precision the runner did
  not apply — as **`PRECISION MISMATCH`** (`precision_check`); each workload section names what its
  parity reference computed in.
- `runners/tinygrad/run.py` — flags: `--device CPU|METAL|CUDA|AMD|CL|HIP`, `--jit 0|1`, `--beam N`
  (BEAM=N kernel search, implies jit; the search cost lands in `compile_s`, and the result line
  reports whether the beam actually searched or replayed `~/.cache/tinygrad`), `--retime` (as
  above). Redirect the kernel cache per run with `CACHEDB=<path>` when its warmth is the
  experiment. On every device whose beam search parallelises, the search runs its candidate
  compiles in a `spawn` pool whose workers re-execute this module top-level, so the runner drops
  `runners/` from `sys.path` again right after importing `bench_common`: left there, the worker's
  own `import tinygrad` resolves `runners/tinygrad/` as a namespace package, every worker dies,
  the pool respawns them forever, and the search hangs rather than failing (gh-ocannl-675).
  Every result line carries the torch runner's `param_dtypes`, `input_dtypes` and
  `effective_precision` (tinygrad dtypes under torch's names) and, in place of autocast, the
  `default_float` in force (`DEFAULT_FLOAT`; gh-ocannl-1262); the sweep stamps every tinygrad cell
  `precision: f32` and fails a row whose tensors or default float contradict it, as for torch.
- OCANNL result lines carry `storage_precision` beside the requested `precision`: the storage
  precision the model body (its logits node) was compiled at, read back from the graph rather than
  echoed from the parsed `BENCH_PRECISION` leg (gh-ocannl-1262). The sweep fails a row whose
  read-back contradicts the precision it dispatched, so a precision request the runner ignored is
  a **`PRECISION MISMATCH`** rather than a quoted number.
- `orchestrate.py` — runs the matrix (dispatching the OCANNL executable on the fixture's
  `model`), enforces the parity gate, writes `results/results.jsonl` and
  `results/report.md` (`BENCH_RESULTS_DIR=<dir>` writes them, and the `partial*.jsonl`
  checkpoints, there instead -- for a sweep in a checkout that will not outlive it, such as
  `tools/machine-verify.sh`'s worktree; the OCANNL cells' `autotune_cache/` moves with
  `OCANNL_AUTOTUNE_CACHE_DIR`). Flags: `--workloads mlp_small ...`, `--tuned`, `--materialized`,
  `--precision bf16 f16 f16-static f16-gatedN`, `--profile exact approximate` (the numerics
  regimes to run the matrix in, see below), `--nojit` (tinygrad nojit), `--torch-compile`
  (pytorch compiled variant), `--beam N`
  (tinygrad BEAM=N variant; wipe tinygrad's kernel cache for from-scratch search costs),
  `--only ocannl pytorch tinygrad`, `--skip-build`, `--no-skip-cells` (run the `SKIP_CELLS`
  entries too — each was observed pathological on a single machine/backend/OS, so use this to
  retest whether an entry still applies in your environment),
  `--skip-cell WORKLOAD/BACKEND/VARIANT[/PRECISION]` (repeatable: leave one OCANNL cell out in
  every regime, e.g. `gpt2_mini/cc/tuned` to reach a GPU tuned row without first sitting through
  an uncapped CPU search; the report lists it under "Cells skipped", and an entry naming no cell
  of the sweep is refused),
  `--cell-flag [WORKLOAD/BACKEND/VARIANT[/PRECISION]:]KEY=VALUE` (repeatable: pass
  `--ocannl_<key>=<value>` on the OCANNL cells' command lines in every regime, all of them or the ones
  the selector names, `*` matching anything — e.g. `*/*/tuned:tune_inline_flips=16`; a commandline
  key outranks the regime's profile, so this is the way to change a key the approximate payload
  sets. The row records it as `ocannl_flags`, the cell label and the report's variant column show
  `+KEY=VALUE`, and the regime gate accepts it as declared where the runner reports that value
  from the commandline. The key must be one `ocannl_config.reference` documents and not one the
  sweep sets itself — `backend`, `profile`, `autotune_progress` — and a selector naming no cell, or
  two entries setting one key on one cell, are refused; gh-ocannl-1273).
  `orchestrate.py` also carries built-in per-cell search budgets (`CELL_SEARCH_BUDGETS_S`,
  `tune_call_budget_seconds`), currently `cifar_resnet/metal/tuned/approximate` at 1,800 s
  (gh-ocannl-2430: uncapped, its four approximate searches — two placement arms plus two inline
  flips over Winograd's transformed sites — missed the 3,600 s cap on m4-max; like uncapped
  `exact`, it is sized for `--cell-timeout 3600` rather than the 1,800 s default cap, leaving
  headroom for timed steps and the 600 s dominant-kernel instrument). Because the budget stops
  each of the four searches before the `F_split` seeds at the end of `phase=seeds` (160.6 ms on
  m4-max against uncapped `exact`'s 79.8 ms in 3,155 s), this row is **budget-bounded** and is
  not directly comparable with uncapped `exact`; `report.md` notes this whenever any tuned row
  reports `budget_cut: true`. Built-in budgets are applied
  only when the measured checkout's `ocannl_config.reference` supports `tune_call_budget_seconds`,
  travel as `ocannl_flags`, appear as `+tune_call_budget_seconds=1800` in cell labels and report
  rows (and `+call_budget=1800s` in `gh1161_sites.py`), and yield to an explicit `--cell-flag`
  setting `tune_call_budget_seconds` for that cell (pass `=0` to run uncapped),
  `--gpu metal|cuda|hip|none` (the GPU column of the matrix — OCANNL backend, PyTorch device,
  tinygrad device together; defaults to metal on macOS and cuda elsewhere, `none` runs a
  CPU-only matrix), `--no-fixture-digest-check` (measure fixtures that do not match
  `fixtures/DIGESTS.txt`),
  `--cell-timeout SECONDS` / `--beam-parallel N` / `--no-cache-quarantine` (the wedged-cell
  mitigations below). Env: `BENCH_OCANNL_TREE=<checkout>` measures another OCANNL checkout's
  runners with this checkout's harness, e.g. a release tag built in a second worktree
  (gh-ocannl-2008). The sweep builds and runs that tree's `bench_*.exe`, checks `--cell-flag`
  keys against its `ocannl_config.reference`, and stamps its HEAD as `ocannl commit` (the report
  header adds `harness commit`, marked `modified` when this checkout has tracked changes). The
  fixtures, `DIGESTS.txt`, the venv and the cells' working directory, and so the `ocannl_config`
  the cells read, stay this checkout's. The tree must be the root of its own git worktree, or the
  sweep refuses at import. `gh1181_cells.py` takes its master tree from the same variable and
  pins it with `--master-commit`. `BENCH_CELL_LOG_DIR=<dir>` keeps every cell's raw combined
  output, one file per cell label (the label sanitized, then a digest of it, so no two labels
  share a file), written as the cell runs (gh-ocannl-1061) — so it can be
  tailed live, and a cell killed at its cap, or a sweep that is itself killed, leaves everything
  printed up to then. A successful cell's output is otherwise discarded, which throws away the
  candidate-level evidence a measurement sweep has to report. Tuned OCANNL cells run with
  `--ocannl_autotune_progress=true`: the tuner writes `autotune-progress:` lines (search and
  phase starts, the arms and flips of the placement search, and a line as each candidate attempt
  starts naming it, with its ordinal of the phase's total, compile vs timing seconds so far and
  the best time so far; format at `Autotune.progressf` in `arrayjit/lib/autotune_timing.mli`), which is how a search
  pass that timed out still states its cost. Combined with
  `OCANNL_AUTOTUNE_LOG=true` it makes the seeded-vs-timed mma and split-reduce counts, the
  `FAILED` blocker breakdown and the split-reduce evictions fall out of the sweep's own search
  passes instead of costing a second round of searches (it does inflate a tuned cell's reported
  `compile_s` a little; step times come from the pass-2 replay and are unaffected).

  **A wedged cell costs the cell, not the sweep** (gh-ocannl-760). tinygrad's parallel beam
  search deadlocks intermittently — the same search that takes 53–115 s in its other repeats
  sits at ~1% CPU with the GPU idle indefinitely, seen on both the CUDA and the HIP box — so
  every child the sweep starts runs through `cell_group.py`, in an isolated process group under a
  wall-clock cap, `--cell-timeout SECONDS`
  (default 1800; `0` disables). Over the cap, the whole group is killed — the runner *and*
  whatever it spawned, tinygrad's candidate-compile pool included, which is also why the kill is
  a group kill: those workers hold the cell's stdout pipe, so killing the direct child alone
  would move the hang into the sweep's own read — and the cell is recorded as a runner failure,
  in the run log and in the report's **Runner failures** section. Raise the cap for a box whose
  legitimate cells run longer; the failure names it either way. The kill escalates on the *group*
  still having members rather than on the cell's pipe closing, so a descendant that ignores
  SIGTERM without holding stdout is still reached; if one somehow outlives SIGKILL — it would have
  to be stuck in a driver ioctl — the failure says so, because every later cell of that run was
  then measured against it. A SIGTERM to the sweep itself (a job cancellation, a scheduler's time
  limit) and a Ctrl-C both take the running cell's group with them: the cell is in its own session
  precisely so the sweep's signals do *not* reach it by default. The supervisor returns one of
  `GONE`, `SURVIVORS`, or `UNKNOWN` after reaping, leaving policy to the driver: the matrix records
  a failed cell, while the paired gh-675 experiment aborts rather than contaminate its next pair.
  On **Windows**, the child is created suspended, assigned to a kill-on-close Job Object, and then
  resumed. The Job retains descendants after the leader exits, provides the liveness count, and
  makes the force step a whole-job termination rather than a best-effort `taskkill /T` tree walk.

  A killed beam search leaves a **partial `cache.db`**: the next run over it neither replays a
  complete result nor searches from scratch, while `searched` reports one of the two, so a retry
  over that cache is not the pass it claims to be. tinygrad's cache is a single sqlite file, so
  the kill path renames it to `cache.db.wedged-<timestamp>`, its `-wal`/`-shm` siblings following
  it *under that name* (sqlite looks for a write-ahead log only at `<database>-wal`, so parking
  them under their own names would leave a quarantined database that opens without the killed
  search's uncheckpointed writes) — the retry starts cold and the torn cache is still there to
  inspect. `--no-cache-quarantine` leaves it in place and still names the risk in the failure. A
  cell interrupted with Ctrl-C takes the same path: it was killed midway just as surely.

  OCANNL's `autotune_cache/` needs no equivalent — entries are committed by rename
  (`Utils.Atomic_file`), so a killed search leaves complete entries and nothing torn — but the
  failure still says what a retry over it costs, because that is not a from-scratch search either:
  the arms that finished replay and the rest are searched again, and since a pass reports
  `SEARCHED` whenever *any* arm searched, the mixed retry's compile cost wears a from-scratch
  label. Wipe `autotune_cache/` for a search timing comparable with the others.

  `--beam-parallel N` passes tinygrad's own `PARALLEL` knob through to the beam cells. Its
  default is one candidate-compile worker per logical core on a GPU device — 24 on the box the
  wedges were seen on, and measured as exactly that many spawned children during a search.
  `--beam-parallel 0` is the value that disables the pool outright and compiles the candidates
  in-process, which is the configuration a pool deadlock cannot occur in; `1` still means a
  one-worker pool, not no pool. It costs search wall time — `mlp_small` beam 2 on the RTX
  5070 Ti searches in 15.6 s at the upstream default and 56.4 s at `--beam-parallel 0`.

  The benchmark fleet nevertheless pins **`PARALLEL` to `0` by default** (gh-ocannl-843): `minix`,
  `rog-nv`, and `m4-max` all take the reliable in-process search unless the invocation explicitly
  passes `--beam-parallel N` with `N>0`. The identical per-box choice is one global orchestrator
  default on purpose, so a hostname alias or a newly provisioned measurement box cannot silently
  fall back to the failure-prone pool. The cell timeout remains the backstop when an operator opts
  into a pool. This is not only a tinygrad 0.13.0 workaround: on minix (WSL2, gfx1151), tinygrad
  0.14.0 cold-cache `gpt2_mini` BEAM=2 still wedged in 1 of 5 repeats, timing out at 300 s against
  three healthy 37–51 s searches; a fifth search completed only after 157 s.

  Two facts about that default worth knowing before picking an `N`. It applies to the **GPU
  column only**: tinygrad sizes the pool as `cpu_count()` for its CUDA/AMD/NV/METAL/HIP devices
  and as `0` for `CPU`, so the CPU column's beam cell compiles its candidates in-process and
  cannot meet this deadlock at all. And `cpu_count()` ignores the **affinity mask**, so a sweep
  pinned with `taskset -c 0-15` on a 32-thread box still spawns 32 candidate-compile workers onto
  16 cores — the oversubscribed shape, on the machine class where the wedges were seen. If you
  opt into parallel search, pass `--beam-parallel <mask size>`; a wedge is bounded by the cap
  either way.

  The tagline driver `gh1181_cells.py` caps CUDA tinygrad BEAM=2 cells on rog at 600 s
  (gh-ocannl-2431). A lower `--cell-timeout` or a shorter remaining sweep budget still applies.
  `--cell-timeout 0` disables the cell caps and leaves the sweep budget in force.
  The driver records the arm caps before the sweep budget is applied in `env.json` as
  `arm_timeout_s`.

  **An OCANNL cell is a (scheduling variant, storage precision) pair** (gh-ocannl-539). The two
  are independent axes and the matrix is their product: `--tuned --precision bf16` measures
  *tuned bf16*, which on RDNA3/3.5 is the only route to a tensor-core candidate at all (WMMA has
  no f32-input shape), and which the earlier single-variant-string model could not express. In
  the report, `variant` and `precision` are separate columns and rows are ordered
  precision-major (f32 first), p50-ascending within each precision group; a cell's label
  elsewhere is `variant/precision`, abbreviated to just `variant` at f32. Budget accordingly —
  each requested precision multiplies an mlp/gpt workload's OCANNL cell count by the number of
  variants, and each tuned cell is a two-pass search. `SKIP_CELLS` entries are
  `(workload, backend, variant, precision)` with `None` meaning "at every precision", which is
  what both current scheduling-pathology entries use.

  A requested cell the workload **cannot express** — a reduced precision on the conv runner
  (no `BENCH_PRECISION` support), an f16 gate-cost leg on the forward-only `gpt2_mini` (no
  optimizer, hence no loss scale to gate) — is printed as `NOT APPLICABLE` with its reason and
  listed in a *Cells not applicable* section of the report, so a missing row is distinguishable
  from an unrun one (gh-ocannl-551). Use `gpt2_mini_train` for the gpt gate-cost row.

  With `--gpu hip`, the PyTorch/tinygrad GPU cells run only on Linux (ROCm
  PyTorch presents HIP as its `cuda` device, tinygrad as `AMD`); on Windows neither framework
  reaches an AMD GPU, so OCANNL alone populates the GPU column while the CPU parity
  reference still runs. **Under WSL** both frameworks do reach an AMD GPU, with two caveats:
  there is no `/dev/kfd`, so tinygrad's `AMD` device cannot open and orchestrate falls back to
  its `HIP` device automatically; and torch's bundled `libhsa-runtime64.so` (the KFD build) must
  be replaced with `/opt/rocm/lib/libhsa-runtime64.so.1.21.0`, with
  `/opt/rocm/lib/rocm_sysdeps/lib` on `LD_LIBRARY_PATH`. See
  [example-report.md](example-report.md) (macOS/Metal — the gh-ocannl-538 sweep: tensorized
  candidates now compile and time on Metal, and win a search arm once, but none reaches a shipping
  artifact; split reduction is worth 46-82% on the default-placement arm; f16's cost is the
  loss-scaling gate, not f16 arithmetic),
  [example-report-cuda.md](example-report-cuda.md) (Linux/CUDA),
  [report-hip.md](report-hip.md) (WSL2/HIP on gfx1151, all three frameworks — the gh-ocannl-538
  re-measurement leg, and the first report in which a rocWMMA candidate is seeded, timed and
  crowned),
  [report-gh558-hip-flips.md](report-gh558-hip-flips.md) (WSL2/HIP on gfx1151 — gh-ocannl-558's
  reduced scope: the reduced-precision cast twins *are* on gh-555's inlining decision surface, so
  the flip chain reaches the tensorized candidate family from the default-placement arm unaided,
  worth −37.0% inside that arm on `mlp_wide`/bf16 — −33.7% for the `decide_materialized` control
  that materializes the twins and nothing else; it still loses to materialize-all, which reaches
  two tensorized sites where site-targeted materialization reaches one),
  [report-gh528-hip.md](report-gh528-hip.md) (WSL2/HIP on gfx1151, the hardware validation of
  gh-ocannl-528's interior-batch `Tensorize` and gh-ocannl-481's HIP declines, plus the `gpt2_mini`
  tensor-core probe: three tensorized sites reached and verified in the emitted source, landing
  within noise of an f32 schedule with none — and the reference for two facts that outlive it,
  that gfx1151's WMMA is not exactly-rounded in any format combination, and that `taskset -c 0-15`
  on that box is 8 SMT-shared cores rather than 16 private ones),
  [report-gh675-cuda.md](report-gh675-cuda.md) (WSL2/CUDA on an RTX 5070 Ti — gh-ocannl-675's
  NVIDIA leg: what a searching process actually costs per launch, per cell, against non-searching
  controls and a sign test over paired repeats; the reference for why every non-OCANNL searching
  cell stays single-pass, for the fact that the 2.5–3.5x this file used to quote does not
  reproduce, and for two tinygrad traps — the `sys.path` leak that wedges a parallel beam search
  and the driver JIT cache that makes a second "from-scratch" CUDA search several times cheaper),
  [report-gh569-hip.md](report-gh569-hip.md) (WSL2/HIP on gfx1151 — the cross-backend test of
  gh-ocannl-569's companion-coverage blocker: the same rule declines the same sites at the same
  `8x128x1024` geometry, and the same five kernels dominate in the same naive scalar form at the
  same 1024-thread launch, but they are 47.2% of the step rather than CUDA's 70.2% and run at
  5.6%/2.5% of a measured local peak rather than 1.3%; also the reference for the fact that
  `rocprofv3` collects nothing under WSL2 for want of `/dev/kfd`, and for the profiler-free
  per-kernel reconstruction that replaces it),
  [report-gh612-hip.md](report-gh612-hip.md) (WSL2/HIP on gfx1151 — its successor, and the
  measurement of gh-ocannl-573's fanin guard and gh-ocannl-574's `arity_cuts` finer fission in one
  session against a re-established denominator: both predicted line items reproduce to ~1% in
  absolute terms while neither share survives, 1.30x and 1.31x on the default-placement arm, kernel
  time 32.33 → 18.88 ms — also the reference for why a share is a share of a placement and a tree,
  for the fact that equal kernel counts can absorb a changed materialization decision (on the
  `gpt2_mini` graph `virtualize_max_inline_fanin` 16 shows one node's worth of placement difference
  behind an unchanged 135-kernel arm A, and cap 32 is the only measured cap matching cap −1's
  placement — equality there does not extrapolate, since a zero placement diff cannot show whether
  the guard fired), and for
  the three-instrument discipline (per-kernel profile 0.08–1.6%, untuned-default 0.2–0.7%, shipped
  tuned p50 2.6–19.1%) that a tuned-cell A/B on that box needs),
  [report-cifar-cuda.md](report-cifar-cuda.md) (Linux/CUDA, the cifar-scale conv baseline
  for gh-ocannl-500/502 with a per-layer breakdown),
  [report-gh1006-kernel-peak.md](report-gh1006-kernel-peak.md) (the `kernel %peak` column
  populated on Metal, cc and CUDA, its no-value cases in place — a rendering exhibit on a smoke
  fixture, not a measurement) and
  [report-gh537-metal.md](report-gh537-metal.md) (macOS/Metal, the paired before/after A/B of
  gh-ocannl-537's `Swap` ∘ `Split_reduce` seeding — the Metal leg of the CUDA measurement in
  `report-gh537-cuda.md`, replicating it),
  [report-gh484-cuda.md](report-gh484-cuda.md) (Linux/CUDA, the paired before/after A/B of
  gh-ocannl-484 task 3's split-reduce seeding — also the reference for why only same-session
  paired runs are trustworthy on that machine),
  [report-gh481-cuda.md](report-gh481-cuda.md) (Linux/CUDA, gh-ocannl-481's `ldmatrix` over
  swizzled staged tiles: a neutral result, and the reference for two measurement traps a tuned-cell
  A/B has to control for — the schedule disk cache silently replaying the other arm's winner, and a
  ~20-40% cell-level spread from the beam not always crowning the same family, which its own
  identical-code negative control exposes) and
  [report-gh537-cuda.md](report-gh537-cuda.md) (Linux/CUDA, its successor: the paired A/B of
  gh-ocannl-537's `Swap` ∘ `Split_reduce` seeding, which removes ~90% of the segment gh-484 was
  filed against — and the reference for why a segment share must name the placement it is a share
  of) for checked-in example output (`results/` itself is gitignored).
  [RESULTS-484-532.md](RESULTS-484-532.md) is the raw extracted dataset behind the gh-ocannl-527
  and gh-ocannl-532 subsections of `report-hip.md`'s **pre-gh-538 revision** (per-segment
  attribution, the split-reduce `op_legality` verdicts, and the nine variant cells) — kept because
  that session's logs were lost to GPU-driver crashes and reboots, so it is the only surviving
  primary source for a state the current report no longer describes.
- `runners/ocannl/bench_{gpt,conv}_diag.ml` — schedule diagnostics for gpt2_mini / the conv
  workloads (the measured runners' own models, `Bench_gpt_model` / `Bench_conv_model`):
  GPT prints the compiled segment census (launch geometry, statement counts and written nodes).
  Conv prints the reconstructed fission census, including per-nest loop extents and materialization
  markers. `BENCH_STEPS=1` adds full-step controls; conv also offers value dumps (`BENCH_PROBE=1`,
  `BENCH_DUMP=1`) and `BENCH_FWD=1` for forward-only compilation. `BENCH_PROMOTE=0` reconstructs
  the census with fission's Local promotion disabled.
  `BENCH_SEG_TIMES=1` (**both runners**) adds per-segment (≈ per-layer) wall times: each fission
  segment is compiled as its own routine (hermetic substitution through the `lowered_transform`
  seam) and timed as the median of its timing calls with their range (gh-ocannl-1694), labeled by
  the nodes it writes — the per-layer
  breakdown that identifies which conv sites dominate a step, diffable across schedule
  changes (the acceptance instrument for the gh-500 blocking decision). On `bench_gpt_diag` the
  same instrument attributes the transformer blocks: it is what showed gpt2_mini's step to be
  concentrated in the per-layer FFN projections and the lm_head rather than spread evenly, despite
  every segment sharing identical launch geometry (gh-ocannl-531). Each segment line carries two
  censuses of what produced its kernel: `mma:` (did it tensorize, or render the scalar fallback) and
  `vol:` (how many of its serial accumulations the Metal compiler-bug workaround pinned to memory,
  gh-ocannl-782 — on the shapes where the accumulator is the critical path that is worth up to 4x,
  so a surprising segment time is read together with this).
  A training fixture (`mode: train`, e.g. `gpt2_mini_train`) selects the real backprop + SGD
  step in `bench_gpt_diag`, sharing model construction and fixture injection with `bench_gpt`.
  Both GPT modes enumerate `Context.routine.segments` as shipped; training includes gradient zeroing
  and optimizer work. Census and timing use identical segment IDs and geometry. `BENCH_STEPS=1`
  prints three full-step controls and losses **before** isolated timings: timing a backward or
  optimizer segment repeatedly changes gradients and weights. Each kernel is timed alone, so the
  sum of their medians is not a step latency. Classified standalone compilation refusals retain a
  `DECLINED` row, a kernel none of whose timing calls was admitted an `UNTIMED` one, and the total
  states how many segments were timed.
  The row format and timing loop are shared with `BENCH_KERNEL_TABLE=1`; `BENCH_PROMOTE=0`
  retains the inference-only reconstructed census experiment. The diagnostic includes both compiled
  host-gated routines even before a step runs, while benchmark reporting includes conditional SGD
  only when the measured window ran it.
  `gh1133_cells.sh ... build provenance step trainseg summary` puts the training census/timing
  tables beside its step-time matrix; every selected treatment's runner must support training
  diagnostics (an older forward-only BASE is refused). The driver records a cell's exit status;
  both `trainseg` and `summary` use one validator, so forward-only, capped and crashed outputs are
  refused explicitly and never published as training tables. An invocation without `step` (a prep
  or dry run such as `build provenance trainseg summary`) owes no step-time matrix and exits 0 when
  its steps pass; a `step` whose cells produced no result line still fails it
  (`benchmarks/test-gh1133-cells.sh` pins both). Its cells print the per-kernel table
  (`BENCH_KERNEL_TABLE=1`) by default -- a lane or fission A/B moves kernels, and a step-time line
  alone hid gh-ocannl-1167's wrong premise -- and `KERNEL_TABLE=0` turns it off. **Size a
  measurement's deadline for the table**: it re-times every shipped kernel of each `step` and
  `kprof` cell (four calibrated timing calls a kernel, about half a second each), up to the runner's
  600 s instrument budget a cell, and a many-kernel training step on a GPU reaches that budget
  (gfx1151, minix-amd-linux: 624-630 s a `gpt2_mini_train` cell, so a one-hour window stopped a
  12-cell run after six; gh-ocannl-2362). Allow up to ten minutes a cell beyond the steps, or run a
  step-only A/B as `KERNEL_TABLE=0 benchmarks/gh1133_cells.sh ...`; the driver states the estimate
  on stderr at startup when the table is on for more than three such cells. `kprof` reads the table,
  so keep it on there.
  Its `kprof` step (CUDA, `nsys` on PATH; gh-ocannl-1347) is the per-kernel attribution of step
  time: each cell is a step cell run under `nsys profile --trace=cuda --cuda-graph-trace=node`,
  so every segment of the replayed graph is a trace record, and
  `benchmarks/kernel_attribution.py` joins each segment's median device time over the timed steps
  with the same compile's isolated minimum (a kprof cell re-times its isolated kernels as
  synchronized singles, `--ocannl_autotune_timing=isolated`, so the trace holds a few hundred of
  them per kernel; gh-ocannl-1694). A cell whose kernel-table legend does not state
  `autotune_timing=isolated` -- queued, or no legend at all, as in a cell recorded before
  gh-ocannl-1694 -- is refused (gh-ocannl-1797). Rows are flagged `ISO` (isolated more than 10% off
  in-step) or `SPREAD` (in-step p90/p10 above 1.10), and cells of one kernel list get a cross-cell
  repeatability table. Each cell also states its common in-step/isolated factor F, the median ratio
  over its kernels of at least 0.5 ms with the per-step factor's p10..p90, and flags `OWN` a
  kernel whose isolated minimum times F still misses in-step by more than 10% (gh-ocannl-1391): on
  rog's power-capped GPU a b256 step runs every sizeable kernel a common ~6.5% slower than alone,
  so `ISO` there marks the clock and `OWN` the kernel. Read per-kernel step shares from the
  in-step column only: on rog's gpt2_mini_train_b256 the in-step medians sum to the traced step
  p50 within 0.2%. Tracing costs about 2-3% of step time, so a kprof cell's step time enters no
  matrix.
  On HIP (`BACKEND=hip`, gh-ocannl-1392) the tracer is `rocprofv3 --kernel-trace`, which records
  every dispatch at the HSA queue, the replayed graph's nodes included, and the same join runs on
  its `CELL_kernel_trace.csv`. Before the first cell the driver probes the device
  (`bin/device_props`, the backend's own `integrated` query) and every cell states its memory model
  -- `unified` on minix's gfx1151, `discrete` on tuf's gfx1102 -- on a `kprof: memory model` line
  the attribution prints; a HIP cell without one, a probe that sees more than one device, or a
  trace whose kernels ran on more than one agent is refused. Ubuntu's ROCm on those boxes ships no
  rocprofv3 and an HSA runtime that no rocprofiler-sdk can hook, so
  `benchmarks/rocprofv3-install.sh` unpacks AMD's profiler and HSA runtime (7.2.4) into
  `~/.local/opt` without root and prints the path to pass as `ROCPROFV3=`: the traced step keeps
  the system's HIP runtime and kernel compiler and runs over AMD's HSA runtime alone. Where the box
  has one amdgpu card, an amdgpu sysfs sampler (`CELL.clk.csv`: shader clock, power, temperature,
  busy %, every 250 ms) runs beside the tracer and the attribution prints the clock of its busy,
  ungated samples -- a coarse reading, a handful of samples over a short window. CUDA cells state
  their memory model too (gh-ocannl-1444; the CUDA backend's own `integrated` query).
  Every cell also says how its in-step durations add up (gh-ocannl-1444): per timed step the
  durations summed, their union (the device's busy time) and their span, beside the host's step
  p50 and queued step time. A step's segments run one after another, so stamped intervals that
  overlap are flagged `STAMPS` (the stamps do not place the kernels in time), and a device span
  longer than the host wall time enclosing it `CLOCK` (a time-base error). On rog (CUDA) and tuf
  (discrete gfx1102) the union equals the sum and the device span sits just under the step; on
  minix (unified gfx1151) rocprofv3 stamps batches of dispatches with one start, with or without
  graph capture, so every minix cell reads `STAMPS` and only its per-kernel durations stand. In
  an exclusive tuf window the in-step medians sum to 90-92% of the traced step, so gh-ocannl-1392's
  108% does not reproduce (the agent note's HIP entry has the numbers). Each row carries the cost model's global-memory MB read/written (the
  kernel table's `io:` field, staging tiles and scratch left out; `~` an upper bound, `?` code the model cannot see) and the in-step
  bandwidth they imply. Repeats of one build trace identical kernel names and are compared in the
  repeatability table; cells whose kernel lists differ (another treatment or revision, where every
  segment index after a change shifts) get a **kernel join** against the `base` list: the two
  lists are paired in step order by the nodes each kernel writes, schedule-minted staging nodes
  (`tile__n<id>_...`) set aside and anonymous ids (`n<id>`) masked, then by position between paired
  kernels, which lists what moved, appeared or went. A pair whose nodes agree exactly is joined; one
  paired by step order alone is marked `~` -- a build that creates tensors first, such as
  `BENCH_PRECISION`'s cast twins (the driver's `mixbf16<T>` treatment, gh-ocannl-2328), renumbers
  every anonymous node after them. A kprof cell runs with the HIP and CUDA kernel code caches off:
  they dispatch identical segments (a model's repeated layers) under one segment's name, which the
  trace cannot map. Every cell also records the box's GPU co-tenants just before
  it starts and just after it ends (gh-ocannl-1521): `benchmarks/gpu_cotenants.py` lists
  nvidia-smi's compute apps and the DRM clients' fdinfo (the AMD boxes' path), in the fleet's
  co-tenant vocabulary, into `CELL.cotenants.jsonl`, and the attribution prints a `GPU co-tenants`
  line per cell -- `UNREAD` where no probe ran, never an idle GPU. It is presence at two instants:
  a co-tenant that comes and goes inside the cell is not seen.
  **Without a tracer** -- Metal, cc, a WSL2 box, or a quick look before a kprof window --
  `BENCH_KERNEL_TABLE=1` on any of the three runners is the per-kernel recipe: run the runner as a
  step cell does (from `benchmarks/`, so it finds the suite's `ocannl_config`), e.g.
  `BENCH_FIXTURE=fixtures/gpt2_mini_train_b256.safetensors BENCH_TUNE=0 BENCH_KERNEL_TABLE=1
  ../_build/default/benchmarks/runners/ocannl/bench_gpt.exe --ocannl_backend=hip 2>cell.err`,
  or take the `.err` of any `gh1133_cells.sh` step cell, where the table is on by default. Each
  `bench: kernel i/n <ms> ms ms_lo=.. ms_hi=.. ms_retimed=a/c grid=[..] block=[..]
  io:<read>/<written> mma:.. vol:.. w: <nodes>`
  row is one shipped segment in step order: its isolated time -- the median of its timing calls,
  with their range and how many the admission gate kept (*Per-kernel tables* under Methodology notes) --
  geometry, cost-model bytes, tensorization and written nodes. Sort by the time to find the
  dominant kernels (`benchmarks/gh1002_cells.py`'s `kernels()` reads a complete table), and compare
  two builds by written nodes, not by index. It is what found gh-ocannl-1412's 197 ms split first
  pass on minix. What it cannot give is a share of the step: isolated times run 0.6x-2.3x off
  in-step on rog (gh-ocannl-1347) and move up to 3.5x between repeats on a shared tuf, and only a
  kprof cell's in-step column adds up to the step.
  `BENCH_CANON=1` (`bench_conv_diag`) prints whether the schedule cache can key the step's
  lowering (`Schedule_cache.complete` of its canonical form) and, when it cannot, why: the free
  symbols, the loop symbols bound twice (each with the first node its loop body reads) and the
  opaque constructs. A lowering that is not complete is never stored (`Autotune.tune` says so on
  stderr, `autotune: WARNING: schedule cache not used`), so a tuned cell's pass 2 searches again
  and fails the provenance gate (gh-ocannl-1161).
  `BENCH_CENSUS_ONLY=1` (`bench_conv_diag`) prints the autotuner's seeding census for the step —
  the `autotune-seeding:` lines of every lowering a search seeds, the whole routine and each keyed
  coarse and fine fission segment, from `Autotune.search_seeding`, the enumeration `tune` runs —
  and exits without starting a search (it used to take `BENCH_TUNE=1 autotune_budget_seconds=1
  autotune_log_seeding=true` on `bench_conv`). With `autotune_log_seeding` enabled, plan derivation
  also prints `autotune-seeding: gate` and `autotune-seeding: plan`. A timed search prints
  `autotune-seeding: preset-digest` when it resolves the configured preset's schedule
  (gh-ocannl-2335). `BENCH_PARITY=1` executes each conv seed
  (`BENCH_PARITY_SEEDS=all`: every seed) of each keyed segment, compiled as the search's
  per-segment candidate, for one step against the default pipeline's step from the same state, and
  prints a verdict per seed: the worst normalized difference over every materialized node both
  routines write, parameters after the update and the loss included, against `BENCH_PARITY_TOL`
  (default 1e-3). Before each run the parameters are restored and every other written node is
  filled with NaN, so a seed that misses cells cannot pass on values another routine left.
  `BENCH_PARITY_PERTURB=1` is its negative control: every seeded segment's code is perturbed after
  scheduling, and each perturbed seed must come back a mismatch. The perturbation keeps a
  persistent fragment's transfers plain copies, perturbing the target after the store-back
  instead, and each seed is also compiled unperturbed: a perturbed seed whose tensor-core
  statements render otherwise (its mma census differs, persistent-fragment scopes included) is
  `RERENDERED`, a failure, since it was
  caught on a path the seed does not take (gh-ocannl-1677: perturbing the transfers dissolved the
  fragment region, and most of cifar_resnet's CUDA tf32 seeds rendered as the scalar fallback). Exit 4 when a seed fails, 5 when no
  seed executed (gh-ocannl-1490; `test/operations/bench_seed_parity_smoke` runs both modes on an
  in-memory convnet). Candidates are timed, not value-checked, so this is how a seed's soundness
  on a real graph is checked: on `cifar_resnet` materialize-all, Metal, all 52 conv seeds match
  (worst 2.5e-6) and all 52 perturbed seeds are caught. Under `tf32_matmuls` (CUDA's only regime
  with f32 conv seeds) a seed whose contraction renders on the tf32 arm is compared with the
  default pipeline over a lowering whose matching accumulations round their multiplicands to tf32
  (gh-ocannl-1602): against the plain f32 reference a pool window's argmax flips and the routed
  gradient moves, so every conv seed of a training step used to mismatch, and only `BENCH_FWD=1`
  could judge them. The verdict line names the rounded nodes; the summary counts the rounded
  seeds, the rounded reference compiles (one per distinct node set in a row) and masked cells
  (always 0). `BENCH_PARITY_ROUND=0` keeps the plain reference, the control that shows the rounding
  is load-bearing. Equal rounding leaves the order of the f32 accumulation, which tensor cores do
  not keep: a seed whose decisions -- max-pool selections, relu gates -- flipped on such a tie is
  judged against the reference replaying its decisions (the forward nodes they are taken on --
  comparison operands, gate thresholds -- preloaded with the seed's values, once they are within
  the tolerance), every other node at the tolerance, selections included, the flipped cells bounded
  by 1e-5 of the decision cells and printed per seed; `BENCH_PARITY_REPLAY=0` turns the replay off, and
  `BENCH_PARITY_DETAIL=1` prints a mismatch's anatomy (its nodes worst first, and the same-sized
  nodes' values at its first cells). On CUDA (rog-nv-linux) all 32 cifar_resnet conv seeds of a
  training step match, worst 3.3e-6, four of them (segment u31) after replaying 4 flipped decision
  cells; against the plain reference 28 of 32 fail even with the replay (21 to 645 flips per seed,
  over the bound) and all 32 without it. A seed whose rounding cannot be established (some of its tensor-core statements
  fell back, or its accumulator matches no single reference accumulation) is `UNJUDGED`, a
  failure. Before gh-ocannl-1598 the unfused pad-masked seeds `conv-mma-gpu 0x0x0/16x0 simd32` of
  segments u45 and u50 computed a wrong conv output (0.74 and 0.60) while their fused-epilogue
  twins matched, and the loss alone moved 3e-5, which is why every written node is compared rather
  than the step's outcome.
  `BENCH_SR_SITES=1` (`bench_conv_diag`, and `bench_gpt_diag` on the GPT step) prints what `Autotune.split_reduce_sites` proposes on the
  same graph — the gh-ocannl-484 task-3 seeding can only reach the accumulations listed there, so
  it is the companion to the census above when asking why a seeded split-reduce family did or did
  not move a workload (it is what showed the detector finding only the classifier head on all three
  conv benchmarks; see [report-gh484-cuda.md](report-gh484-cuda.md)). It then prints, for every
  low-output write, the enclosing loop nest and the `Ir.Schedule.op_legality` verdict of splitting
  each enclosing serial loop — the site listing says a segment was not proposed, these verdicts say
  which rule rejected it (the extent floor and the `Split_reduce` recognizer's own preconditions are
  indistinguishable from the listing alone). That is what attributed lenet's `bias_conv1.grad`
  segment; see [report-hip.md](report-hip.md). Since gh-ocannl-537 a listed site also names the
  enabling loop interchange it was reached through (`via N swaps: inner^outer`, absent when the site
  was splittable as lowered), and a rejection verdict is tagged `[hoistable: …]` when the
  interchange would remove it — so the listing distinguishes "not reachable" from "reached by
  composition". Compile-time only, off the timing path, so it composes with `BENCH_SEG_TIMES=1` and
  with `BENCH_MATERIALIZE=1`.
- `runners/ocannl/bench_metal_bug.ml` — standalone (no OCANNL) repro of an Apple Metal
  shader-compiler miscompilation: a serial `acc[0] = acc[0] + f(i)` loop over
  slot-table-derived pool pointers keeps only the last iteration's contribution. OCANNL works
  around it via `volatile_serial_accumulation` in `arrayjit/lib/c_syntax.ml`; this repro documents the
  raw bug (prints the wrong value as long as the toolchain is affected) and
  `test/operations/scalar_rmw_accumulation.ml` guards the workaround end to end.
- `runners/ocannl/bench_metal_bug_local.ml` — the same defect in the spelling the serial-reduction
  localizer produces (a scope-local accumulator stored once), which is what OCANNL emits today.
  Also standalone, and it answers two questions rather than one. Its matrix renders the emitted
  kernel with one factor changed at a time — the qualifier, `__restrict`, how the pointers are
  formed, where the preceding device store lands, what the loop reads — each checked against a host
  oracle, so it says what the defect keys on rather than only that it exists; every row is its own
  single-kernel library. Its tax table then times three localized-reduction shapes with and without
  the qualifier on the GPU's own clock, interleaved with a rotating arm order, best of 30, which
  is the measurement behind
  keeping the predicate wide (gh-ocannl-782). Run it whenever the toolchain moves: a matrix that
  comes up all-`ok` means the defect is gone and the workaround can be retired.
- `bin_cells.py` — the driver for the `bin/` microbenchmarks (`schedule_bench`,
  `narrow_gebp_bench`, `narrow_storage_bench`, `cpu_vectorization_bench`,
  `projection_shape_bench`: the ones reporting through `Bench_out.result`) when a number from one is meant to be published or reproduced
  (gh-ocannl-743). Those executables read the ambient `OCANNL_*` environment and the nearest
  `ocannl_config`, so the same command line could measure different treatments; the driver clears
  `OCANNL_*`/`BENCH_*`/`OMP_*`/`GOMP_*`/`KMP_*`, runs each cell with
  `--ocannl_no_config_file=true` from a directory of its own, and reads back the library's
  resolved-configuration records (`--ocannl_log_config_json=true`, one JSON line per setting on
  stderr, read by `benchmarks/config_records.py`; gh-ocannl-1566): a cell fails if any setting came
  from the environment or a config file, the run fails on within-arm configuration drift (see
  `cells.py` below), and the report lists
  every resolved setting and what the arms differ by. Arms are named argument sets
  (`--arm rn6=--rn=6`), visited as whole processes round by round in `Bench_design`'s spread
  mirrored rotation, each cell a supervised process group under `--cell-timeout`; the report pairs
  each arm with the first one round by round (median ratio, range, rounds faster, exact sign-test
  p) off the benches' `bench-result:` lines. Each such line states the variant's output check
  (`passed`/`failed`/`unchecked`, `Bench_out.check`): a failed check fails the cell, an unchecked
  variant is listed as such. An arm whose cells fall into two modes (a device or process state)
  is named BIMODAL under the report's Modes section, which states the rule and pairs the rounds
  within each mode beside the pooled table (gh-ocannl-2308); `bin_cells.py report DIR` re-renders
  a finished run's report from its `manifest.json` and `cells.jsonl`, so a run saved before a
  report change is read under the current one. For a measurement window of fixed length
  (gh-ocannl-3185), `--budget SECONDS` ends the run at a whole pair of rounds: a pair is started
  only when the longest one so far would still fit, `--rounds` becomes the most it runs, and the
  report says how many rounds were run and how long the run took. The budget bounds the start of
  pairs only. Its time counts from the driver's start, but the box gate and the build run under their
  own caps, so build before the window opens. A last pair slower than every earlier one, or a first
  pair longer than the budget, ends late: leave a margin. `ab.py` does not take it. To combine
  two windows, `bin_cells.py report DIR DIR...` pools their runs into one report, each pair of
  cells still from one round. It exits 2, naming the difference, unless the runs agree in everything
  their manifests record: executables by sha256, arms, arguments, environments, stated files,
  box, runtime controls, toolchain and kernel compiler. Only the rounds run, the commit, name and
  path of an executable with the same sha256, and the names of cleared or unrecorded variables
  may differ (`POOL_FREE` in the driver). A run that was cut off is pooled as a fault (exit 1), once
  every arm had its first clean cell. What no manifest records, such as the GPU driver's
  version, is yours to check. Device and loader runtime controls (`CUDA_*`, `HSA_*`, `MTL_*`,
  `DYLD_*`, ...) and the toolchain variables pass through and are recorded with their values (every
  other variable by name only), the kernel compiler a cc cell runs is fingerprinted per arm, and
  the build is pinned to the checkout with `dune build --root --build-dir`. Example, the gh-ocannl-755 geometry A/B:
  `python3 benchmarks/bin_cells.py --bench narrow_gebp_bench --backend cc --out ~/cells-rn
  --rounds 12 --arm rn4=--rn=4 --arm rn6=--rn=6 -- f16 512 20`. Its control is
  `test/operations/bin_cells.py`, against a stand-in bench that prints the library's own trace.
  For non-`bin/` targets passed through `--exe` or `--arm-exe`, the cell argv is the executable,
  the driver's `--ocannl_*` pins, the common arguments after `--`, then the arm's arguments.
  The target's parser must accept configuration flags before its positional arguments;
  `bin/` targets use `Bench_args` to filter those flags. Put any additional `--ocannl_*` pins
  before positional arguments too when the target's parser stops reading options at the first
  positional argument.
- `cells.py` — the shared cell runner under `bin_cells.py` and `ab.py` (gh-ocannl-1565): the
  hermetic environment, the resolved-configuration check, `cell_group` supervision, `Bench_design`'s
  visiting order, the cell loop and the paired sign test, so a new driver imports them rather than
  re-deriving them (`gh834_cells.sh` took ten review rounds of exactly that machinery). Within an
  arm, `consistency_check` compares resolved values wherever cells read a key (two different values
  always fail the run) and splits one-sided reads -- read in some cells of the arm and not others,
  every reading cell agreeing on one value -- by `Utils.config_key_classification` (read from
  `test/operations/digest_completeness.expected`, gh-ocannl-2408): `execution-neutral` keys (such as
  `ocannl_autotune_log`) are listed in the report as informational (`consistency_notes`), while
  result-changing classes and unclassified keys (fail-closed) stay refusals naming the key's class
  and fix.
- `ab.py` — the two-revision A/B driver (gh-ocannl-1443): `python3 benchmarks/ab.py BASE HEAD
  --target bin/narrow_gebp_bench.exe --backend cc --out DIR --rounds 12 -- f16 512 20` builds the
  dune target once per revision, each in a detached worktree of its own under DIR (removed once its
  executable is copied out), and measures the two executables as the arms `a` and `b` of one
  `bin_cells.py` run, so the cells are hermetic, configuration-checked, supervised, visited AB BA ... and
  paired with the exact sign test, the report naming each arm's commit beside its sha256. bin_cells'
  shared options pass through (`--reader record --metric step_ms.p50`, `--env`, `--box`), and
  `--args-a`/`--args-b` give an arm arguments of its own. A treatment that is not yet a commit is
  committed first: `gh1343_ab.sh` writes its "HEAD with BASE's scheduler sources" as a commit with
  git plumbing, touching no branch, and hands ab.py the two commits; `gh1180_tie_ab.sh` runs one
  bin_cells run per case with two geometries of one build and a third arm that repeats the first.
  Use a multiple of six rounds for balanced positions. The summary checks the census and header,
  compares the control's paired spread with the geometry effect, and flags modes and timings
  below 100 µs per routine run. Parallel readings require actual pool rendering and longer
  timings. The direction is reported only when the paired range excludes 1.
  Every driver runs its cells on this machinery (gh-ocannl-1607). Those whose cells are a design of
  arms are bin_cells runs: `gh1051_bf16_ab.sh` (the bf16_arithmetic arms on HIP or Metal,
  gh-ocannl-2150; per size, four arms -- the two arms at bf16 and at the f32 control -- its source
  proofs run as single cells: the f32 control identical across the arms, the bf16 sources different,
  and which arm `auto` matches; plus an optional training row, bench_gpt's untuned step on a
  recorded fixture under `--reader record`, source-proven the same way), its
  f16 twin `gh2195_f16_ab.sh` (the fp16_arithmetic arms on CUDA or HIP, validated by the same
  `gh1051_cells.py` at `half`, plus an optional untuned-default row read by that file's `untuned`
  mode, which the bf16 driver's training row shares) and `gh1253_flip_cells.sh` (per fixture, the two seeding gates over `--reader record`, its census read
  back from each cell's stderr). Those whose cells are a sequence -- a calibration pipeline whose
  fits feed later cells (`gh1253_cells.sh`), a search then two replays of its cache
  (`gh1557_cells.sh`), a dump then a search (`gh1529_nvrtc_cost.sh`), legs that are whole
  searches in an operator-given order (`gh740_cells.sh`), a bench that interleaves its own variants
  (`gh1279_cells.sh`) -- run each one through `cells.py cell`, below.
  `gh1002_cells.py` keeps its resumable matrix and reads each cell's records with
  `cells.treatment_problems`; `gh834_cells.sh` keeps its supervisor and checks its pins with
  `config_records.py expect`. One driver still hand-rolls its cells, for a reason that holds:
  `gh1051_boundary_split.sh` measures the two revisions around gh-ocannl-1064, which predate both
  the configuration stream (gh-ocannl-1566) and the `bench-result:` line, so neither the treatment
  check nor bin_cells' reader has anything to read there. No driver reads the prose
  `log_config_sourcing` trace: `test_cells.py` refuses one that does.
- `cells.py cell` — one cell from a shell driver (gh-ocannl-1607): `python3 benchmarks/cells.py
  cell --backend B --dir DIR [--stdout F] [--stderr F] [--timeout S] [--expect KEY=VALUE]... --
  [NAME=VALUE]... EXE [ARGS...]` runs EXE with the pins ahead of ARGS from DIR (created, refused
  unless empty), in the hermetic environment plus the leading stated NAME=VALUE runner modes (an
  OCANNL_* one is refused), as a supervised group under the cap, and writes DIR/cell.json: argv,
  stated environment, runtime controls, exit, wall, resolved configuration and problems. Each
  `--expect` is a setting the cell must have resolved from its command line. Exit 0 clean, the
  cell's own status when it failed, 3 for a refused measurement, 124 at the cap, 1 when its
  configuration is not its command line (whatever else held), 125 when its group was not proven
  gone -- the driver stops there. `config_records.py expect FILE KEY=VALUE...` is the same check
  over a stderr a driver kept itself.
- `cells.py progress RUN_DIR` — where a run is, read-only (gh-ocannl-2378): under a driver's
  `$OUT`, a `bin_cells`/`ab` run or one cell directory, it names the newest unfinished cell (no
  completion record: no `cell.json`, or no complete `cells.jsonl` line yet; of those, the one whose
  `stderr` was written last), its stderr's line count and age, and its last progress line -- a
  line opening with one of `bench_output.PROGRESS_PREFIXES` (`autotune-progress:`,
  `autotune-crown:`, `autotune:`, `tune_placements:`, `bench:`). Exit 0 with an unfinished cell, 1
  when every cell has its record (the newest is shown) or none exists. Unfinished is not proven
  alive: a cell interrupted or killed with its driver keeps no record either, and the stderr's age
  tells the two apart. A cold search (`gh1051_bf16_ab.sh`'s `search_<arm>`, about 39
  minutes on Metal, quiet in its driver's own output) writes `autotune:` lines as each candidate
  compiles and times under `autotune_log=true`; under `--ocannl_autotune_progress=true` the
  `autotune-progress:` lines also number each candidate of its phase.
- `bench_output.py` — the one reader of what OCANNL's benches print (gh-ocannl-1443): `bench-result:`
  lines, the runners' result line (the last stdout line opening a JSON object, read strictly;
  `strict_json.py field` asks it for one field from a shell driver), `bench: checkpoint` lines, the
  `timing-trace:` records, and the text lines listed in its `FORMATS` (gh-ocannl-1767): the GEBP
  benches' timing line and header, kernel-table rows, `rank-site:` lines, the launch-geometry trace
  and the seeded-default census. A shell driver asks through its command line (`trace-has`,
  `trace-digest`, `rank-site-field`, `schedule-segs`, `schedule-geometry`). A driver that needs a
  new format adds its reader and its `FORMATS` entry here; `test/operations/bench_line_readers`
  holds the readers to lines the producers print, and `test/test_bench_line_scan.py` refuses a
  bench-line pattern anywhere else.

## Historical Metal fixture provenance

The gh-ocannl-919 audit retires the fixture provenance of the historical Apple reports below as
**unverifiable**. Their numbers remain a record of the reported sessions; they cannot establish
comparisons with a later session or another box without proof of the measured fixture identity.
Parity within a session does not supply that proof.

| Historical report | Fixture provenance outcome |
| --- | --- |
| [example-report.md](example-report.md) (gh-ocannl-538) | No original M4 fixture identities were recorded; no historically attributable files recovered. |
| [report-gh537-metal.md](report-gh537-metal.md) | No original M4 fixture identities were recorded; no historically attributable files recovered. |
| [report-gh546-metal.md](report-gh546-metal.md) | Original `mlp_small` identity unrecorded; original file not recovered. |
| [report-gh514-eval.md](report-gh514-eval.md), Metal leg | Original `mlp_wide` and `gpt2_mini` identities unrecorded; no historically attributable files recovered. Other backend legs are outside this audit. |
| [report-gh483-online-softmax.md](report-gh483-online-softmax.md), cc and Metal | Its three M4 `raw-v1` associations remain historical evidence in Git; original matching serializations not recovered. |

The [2026-09-16 investigation](https://github.com/ahrefs/ocannl/issues/919#issuecomment-5700798546)
found only `DIGESTS.txt` in the Apple host's fixture directory, so regenerating files could not
recover the older sessions. A read-only follow-up on mac-studio on 2026-10-04 checked the current
primary checkout's fixture directory, the separate retained benchmark-fixture directory, the
cleanup archive, and sweep artifacts. Available GPT and lenet files establish no link to those
older sessions. Neither retained `gpt2_mini` serialization nor the current long-context files
matches the three raw associations preserved immediately before
[staging#760](https://github.com/lukstafi/ocannl-staging/pull/760) (parent of `21f1d495c`):

| Fixture | Historical `raw-v1` SHA-256 |
| --- | --- |
| `gpt2_mini` | `41c53309c21f4fe4bd3ccef17043cd817a9a9002208c2cf2d39d8e12cde98c28` |
| `gpt2_mini_s512` | `4cc9fe298b6f0a29798803eb06bf9fd91b195a88021d8ba37a63a9fc98cb0e1c` |
| `gpt2_mini_s1024` | `f37a58392a970f12af7162c1d53f282be9c4d7a0de4958bfde08bdf37c49f8d1` |

Safetensors metadata order can change a raw hash even when payloads agree (gh-ocannl-1007).
That explains why a raw mismatch alone cannot prove a content change; it also cannot recover an
unknown historical canonical digest. These associations must not be relabelled `content-v1`.
Staging#760 instead established **fresh** reproducible `content-v1` M4 baselines for those three
GPT fixtures. The later ledger entries, including lenet and training fixtures, likewise certify
only the runs that explicitly matched them; they do not backfill earlier report provenance.
[report-gh995-metal.md](report-gh995-metal.md) explicitly uses those fresh GPT baselines.

For any M4 workload still missing a row, its first future measurement must record and report a
`content-v1` identity before it becomes a provenance baseline. Do not regenerate fixtures to
complete this historical audit or call new bytes historical. The deliberately unrecorded
[gh-ocannl-1006 rendering smoke](report-gh1006-kernel-peak.md) already disclaims comparison with
other runs and is not a provenance baseline.

## Setup

```bash
python3 -m venv benchmarks/.venv
benchmarks/.venv/bin/pip install numpy safetensors torch tinygrad
benchmarks/.venv/bin/python benchmarks/gen_fixtures.py
benchmarks/.venv/bin/python benchmarks/orchestrate.py --box <box> --gpu <backend>
```

`--box` names the measurement box (see [Measurement boxes](#measurement-boxes)). Set `--gpu cuda`
for rog-nv, `--gpu hip` for minix or tuf, or `--gpu metal` for m4-max or m4-pro. For measurements outside
a declared measurement box, use `--skip-box-check` in place of `--box <box>`.

For the launch command above, `benchmarks/.venv` can be a symlink to the box's shared venv
(`~/.venvs/ocannl-bench`). To launch framework runners, each driver (`orchestrate.py`,
`gh675_cells.py`, ...) resolves its interpreter through `bench_venv.py`, which takes a non-empty
`BENCH_VENV_PY`, else `benchmarks/.venv` (a symlink to the shared venv, or a venv of the checkout's own), else
`~/.venvs/ocannl-bench` itself -- so a fresh worktree, which has neither of the first two, reaches
the box's venv unprompted (gh-ocannl-1433). A Windows venv's `Scripts/python.exe` is found at
either place. `python3 benchmarks/bench_venv.py` prints what it resolved and by which route, as
`check-box.sh`'s driver-path line does.

`test_orchestrate.py`'s legs that run the real torch runner use only the first two routes (the
dune rule running it declares no venv in the home directory), skip where that venv has no torch;
`BENCH_TORCH_REQUIRED=1` makes them fail instead. CI's `torch-runner` job runs the file that way
in a CPU-only venv built from `requirements-ci-torch.txt`, which is also the quickest way to give a
dev checkout those legs.

`gen_fixtures.py` rewrites `fixtures/DIGESTS.txt` for whatever it regenerates, under this box's
origin. Review that diff before publishing numbers: a changed digest means the workload changed,
and reports measured on either side of it are not comparable.

**A smoke run that only needs *a* fixture** (checking that a runner or an autotune pass works,
such as gh-ocannl-1020's warm-pass A/B) generates it with `--out-dir DIR`: the fixtures go into
`DIR` and nothing is recorded — `fixtures/DIGESTS.txt` and the fixtures it pins are left alone,
and no origin is needed. Such fixtures are **for smoke runs only**: `orchestrate.py` reads only
`fixtures/`, so hand one to a runner directly (`BENCH_FIXTURE=DIR/<name>.safetensors`,
`--fixture`), and never publish a number measured on it — its bytes are recorded nowhere, so
nothing could say which workload the number is on. `--out-dir` refuses `fixtures/` itself.

**Do not run `gen_fixtures.py` to make an existing fixture pass the digest gate.** If your copies
are simply not recorded yet, pin them with `python3 benchmarks/fixture_digest.py --record` — that states what
the bytes are and changes no number's meaning. Regenerating instead draws a *new* workload from
this box's numpy, silently retires every published number on the old bytes, and, because it is
per-box, leaves the other measuring boxes on a workload that is now different from yours.
Regeneration is a cross-box event: coordinate it across every origin in `DIGESTS.txt`'s
`measurement-boxes` header field at once (gh-ocannl-759, gh-ocannl-850).

**Rebuilding a fixture that vanished is not regeneration**, provided the bytes come back as
recorded. When a tree has lost a fixture that this box's `DIGESTS.txt` entry still names (a fresh
checkout or worktree, a cleaned `fixtures/`), get a candidate OUTSIDE `fixtures/` and check it
before it goes in. The candidate is a copy from another tree on the same box or, failing that, a
rebuild: `benchmarks/.venv/bin/python benchmarks/gen_fixtures.py --out-dir <scratch> benchmarks/workloads/<name>.json`.
Either way run `python3 benchmarks/fixture_digest.py --check --expect-origin <box> <scratch>/<name>.safetensors`,
which looks the file name up in `fixtures/DIGESTS.txt` (another tree may sit at another revision, or
have regenerated, so a copy is checked as a rebuild is). Copy the file into `fixtures/` only when it
exits 0 -- decide by the exit status, never by grepping the report, whose origin field joins every
agreeing box; from then on it is the recorded workload, not a smoke fixture.
A `content-v1` row covers the canonicalized tensors and metadata, so a faithful rebuild matches
it. A `raw-v1` row hashes the file bytes, which vary with safetensors' metadata order: a `MATCH`
against one still certifies the candidate, but a `MISMATCH` against one is inconclusive rather
than a loss. A `MISMATCH` against a `content-v1` row says the canonical content differs, in the
metadata or in the tensors, and only a tensor difference means this venv no longer reproduces the
recorded stream (a numpy upgrade, a changed spec or generator). The generator's metadata moves on
its own: it writes metadata keys added since older files were recorded (e.g. `loss_scale`), so a
rebuild of `lenet`, `cifar_conv`,
`cifar_stride` or `mlp_small` MISMATCHes its row while every tensor's dtype, shape and payload
equal the recorded file's (gh-ocannl-2004, on mac-studio's numpy 2.5.1 venv). To tell the two
apart, run `python3 benchmarks/fixture_digest.py --compare <recorded copy> <candidate>`: it lists the
metadata keys added, removed or changed, then each tensor's dtype, shape and payload verdict, and
exits 0 only when every tensor is identical (1 when one differs, 2 when a file is unreadable). So a
`content-v1` MISMATCH alone does not say the bytes are lost; either way the candidate stays out
of `fixtures/`. Get the recorded bytes back from where they are kept (next paragraph); only when
no copy survives is replacing them the cross-box regeneration above. What the rule forbids is
replacing recorded bytes, never reproducing them.

**Where each box's fixture bytes are kept.** A box's store is its main checkout's
`~/ocannl-staging/benchmarks/fixtures`, which `orchestrate.py` and the box check read. The
anchor's store (mac-studio's, `mac-studio:~/ocannl-staging/benchmarks/fixtures`) is the fleet's
backup: m4-max's bytes at its top level, which every box whose rows agree with m4-max's measures
on too, and under `by-origin/<box>/<name>.safetensors` the recorded file of a box whose bytes
the top level does not hold -- today rog-nv's and minix's `cifar_conv`, `cifar_stride`, `mlp_small`
and `mlp_wide`, the originals gh-ocannl-2004 recovered (their names collide across boxes, hence
one directory per box). `by-origin/` is below every reader's glob, so neither m4-max's box check
nor provisioning sees it. lukstafi/ludics-lite's `install-linux.sh --bench-venv` copies only the
top level, so it cannot supply a `by-origin/` fixture: copy one back by hand and check it as
above (`fixture_digest.py --check --expect-origin <box>`) before it goes in. A box that records
bytes the anchor does not hold copies them into `by-origin/<box>/` in the same session, or the
next re-provisioning loses them.

tinygrad's CPU device JIT-compiles kernels with `clang`; on a machine without clang, point
`CC` at a substitute (a `zig cc` wrapper script from `pip install ziglang` works — translate
`--target=x86_64-none-unknown-elf` to `--target=x86_64-freestanding-none` and add `-g0`).
tinygrad's CUDA device compiles through the system nvrtc; when the CUDA toolkit is newer
than the driver (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION` at module load), run it with
`LD_LIBRARY_PATH` pointing at torch's bundled nvrtc
(`.venv/lib/python*/site-packages/nvidia/cu*/lib`) and wipe `~/.cache/tinygrad` once
(compiled PTX is cached by source hash, so a stale-toolkit artifact survives the switch).

### Isolated virtual-twin GPU matmul

`dune exec bin/twin_tile_bench.exe -- 256 --dry-run --ocannl_backend=metal` compiles and checks
all whole-site sketch seeds and the default pipeline's fissioned GPU presets (configured
thresholds, and block sizes 64-512 at the search's thresholds: the tuner's `F_preset` seeds) for
a matmul whose two f16 operands are virtual casts of f32 masters (gh-ocannl-2080). Each seed
prints the launch geometry of every kernel it ships and fails when one launches a single
thread: `Schedule.default_gpu` on the whole unsegmented routine is that serial fallback
(gh-ocannl-2114). It also exercises
the recipe's `Train.tune_placements` search; its dry-run readings are diagnostics. The fixture is generated
in memory; no external fixture is loaded. Sizes must be multiples of 32. Run the dry
leg before requesting an exclusive measurement window.

Inside that window, first run
`benchmarks/check-box.sh --box <box> --box-only --fixture-dir <recorded-store>`.
Use the main checkout's `benchmarks/fixtures` directory as the recorded store,
even though this probe loads no external fixture: `--box-only` still checks the
recorded bytes.
Then run the same binary without `--dry-run`, selecting `metal`, `cuda` or `hip`.
It reports the actual zero-beam-round autotuner crown separately from a seed comparison:
the fastest emitted tensor seed versus the fastest non-tensor seed, with the fastest
fissioned default preset beside both. Seven fresh queued timing triples cycle through every
visiting order of the three; `preset_tile_ratio` and `preset_non_tile_ratio` are the preset over
each seed finalist.
This comparison does not claim that the non-tensor seed is the best possible fissioned
schedule. The census comes from the compiled routines, and every candidate and all three
finalists must pass an analytical value check before timing is accepted. Do not use
correctness-slot dry runs as performance evidence; identify the hardware and memory
architecture alongside measurements.

### CUDA value-select benchmark

`bench_cuda_select` checks and times short-circuiting and local-value blending at two distinct
PTX targets: first on fixed kernel segments, which isolate the renderer, then on a whole training
step (the `cifar_conv` geometry at batch 64 by default, `--step-batch=N`; ReLU and 2×2 max
pooling, forward, backward and SGD) compiled under each rendering, the choice reaching the fan-in
guard as well as the renderer, beside a second short-circuiting compile whose source must equal
the first's (up to the names each lowering mints) as its control. The step's values are compared
across the arms within a stated tolerance, since placements may differ; `BENCH_SELECT_SOURCES=<dir>`
writes each arm's step source there.

Each segment rendering has its own byte-identical, separately linked repeat. All four routines
bind the same device buffers by default. A timed row reports the widest admitted repeat ratio in
either direction as `control_factor`. The range from `effect_lo` to `effect_hi` spans the four
blend/short link pairings. The row resolves when that whole range lies below `1/control_factor`
or above `control_factor` and the admitted rounds balance the positions and pair orders.
Segments default to eight rounds. Use a multiple of four rounds to balance the
planned order when overriding the default. A refused timing drops its entire round and can leave
the row unbalanced. The step retains its own control.

On `rog-nv-linux` (RTX 5070 Ti Laptop, `sm_75` and `sm_120`, 4,194,304 elements, eight
rounds), the `where_masked` controls gave `control_factor` values of 1.241–1.383 with separate
outputs and 1.047–1.097 with a shared output across both mask densities and link orders. With
separate outputs the short repeat stayed faster and the blend repeat stayed slower in both
timing orders, even after reversing the links. Sharing the output narrowed the gap. Use about
1.10 (0.91 in the faster direction) as a planning floor for those shared-output rows, then use
the row's own control range when reading a run. The fixed-kernel placement replay below has its
results in the [timing objectives note](../docs/agent-notes/scheduling-and-autotune.md#timing-objectives-and-calibration).
[#2385](https://github.com/ahrefs/ocannl/issues/2385)

The benchmark generates its inputs in memory. Build the executable and verify the emitted forms,
targets, buffer placement and host parity with a dry run before requesting a measurement window.
From the checkout, give the cell driver an empty scratch directory in `RUN_DIR`.

```sh
dune build benchmarks/runners/ocannl/bench_cuda_select.exe
python3 -B benchmarks/cells.py cell --backend cuda --dir "$RUN_DIR" --timeout 900 \
  --expect cuda_fast_math=true --expect cuda_kernel_cache_mib=0 \
  --expect output_debug_files_in_build_directory=false -- \
  _build/default/benchmarks/runners/ocannl/bench_cuda_select.exe \
  --ocannl_cuda_fast_math=true --ocannl_cuda_kernel_cache_mib=0 \
  --ocannl_output_debug_files_in_build_directory=false --dry-run
```

Start the exclusive window with the generated-input readiness check and proceed only on exit 0.

```sh
benchmarks/check-box.sh --box rog-nv --generated-inputs --box-only
```

Use a fresh scratch directory for the timed run and omit `--dry-run`. The cell driver clears
ambient settings, verifies the resolved configuration, and captures the paired medians and ranges
in `$RUN_DIR/stdout`. Accept results from a successful cell whose recorded floor and native targets
are distinct.

For the masked segment alone, add `--where-masked-only` to both the dry and timed runs. It emits
each round's arm timings in visit order. To investigate link and buffer effects, repeat in fresh
cells with `--reverse-segment-link-order` and with `--separate-segment-outputs`, individually and
together. Reversing the links preserves the timing order. The separate-output case still shares
the inputs, as sibling links do when the root caches their read-only inputs. A failed dry run or
readiness check stops measurement until the failing check passes. A timed cell that fails or
exhausts its cap needs a fresh directory after the failure is addressed.

Add `--output-placement-probe` to the masked-only dry and timed cells to isolate the output
pointer. For each target and rendering, the probe replays one emitted kernel on one stream with
the original launch geometry and seed values. It writes at byte displacements 0, 4 and 128
after a payload-sized prefix in each of two equal-sized slabs. One prefix holds the payload,
and the two slabs exchange roles between cells so every output address serves both
roles. The probe checks the addresses and the full output, including the untouched tail. CUDA
events measure a fixed 128 launches after 128 warmup launches per reading. Eight balanced rounds
include same-address repeats at the two undisplaced addresses. Read the aligned allocation
comparison against its repeat envelope and the displaced ratios against the same-address controls.
Use a fresh cell with `--reverse-probe-payload-order` to cross the slab roles with session order.

### Metal value-select benchmark

`bench_metal_select` is the Metal counterpart of `bench_cuda_select` (gh-ocannl-2400). It checks
and times short-circuiting `[?:]` against local-value blending (`C_syntax.Blend_over_locals` with
`` `Stmt_expr ``, via `Metal_backend.with_select_rendering_policy`) across fixed parallel pointwise
segments (`where_zero`, `relu_gate`, `where_eq`, `where_masked`) over five densities
(`uniform_zero`, `uniform_half`, `sparse`, `half_div`, `dense`), a causal-mask score-load segment
(`causal_mask`), a register-only arm (`reg_arm`), a single-threaded serial accumulation loop
(`serial_relu_accum`), the realistic `pool_backward` kernel, and the `cifar_conv` training step
(batch 64, comparing `No_blend`, `Blend_serial_loop`, `Blend_speculable`, and a `No_blend` control
with the parameter snapshot restored before every synchronized step, plus a split-disabled
positive serial-blend control pinning the one-thread `bias_sel_conv1` writer, its emitted blend
site, and step values; `--step-segments` also gives isolated per-segment leads, and `--step-only`
runs only the step). It generates its inputs in memory; `BENCH_SELECT_SOURCES=<dir>` writes each
arm's emitted `.metal` sources. Build and verify with a dry run before requesting an exclusive
`mac-studio` (M4 Max) measurement window:

```sh
dune build benchmarks/runners/ocannl/bench_metal_select.exe
python3 -B benchmarks/cells.py cell --backend metal --dir "$DRY_DIR" --timeout 600 \
  --expect metal_kernel_cache_mib=0 --expect output_debug_files_in_build_directory=false -- \
  BENCH_RETIME_CALLS=8 _build/default/benchmarks/runners/ocannl/bench_metal_select.exe \
  --ocannl_metal_kernel_cache_mib=0 --ocannl_output_debug_files_in_build_directory=false --dry-run
```

Start the exclusive window on `mac-studio` with `benchmarks/check-box.sh --box m4-max
--generated-inputs --box-only` and proceed only on exit 0; then point `--dir` at a fresh empty
directory (`"$RUN_DIR"`) — `cells.py` rejects a nonempty directory left by the dry run — and run
without `--dry-run` (use a multiple of 4 for `BENCH_RETIME_CALLS` so the four-arm comparisons
have equal position histograms; add `--step-segments` for isolated per-segment leads). Every Mac
reading names its Mac (`mac-studio` M4 Max vs `macbook-pro` M4 Pro).

## Measurement boxes

**Start every measurement session with `benchmarks/check-box.sh`** (gh-ocannl-1062), from the
checkout you will measure in, and measure only on exit 0:

```bash
benchmarks/check-box.sh --box rog-nv --fixture gpt2_mini_train --fixture gpt2_mini_train_s512
```

`--box` is the box's ID in `fixtures/DIGESTS.txt`'s `measurement-boxes` field, or the fleet's
name for it (`mac-studio` m4-max, `macbook-pro` m4-pro, `rog-nv-linux` rog-nv, `minix-amd-linux`
minix, `tuf-amd-linux` tuf; `check-box.sh --fleet-names` prints the table, the check says which
box a fleet name resolved to before its items, and a driver given one records the box's ID;
gh-ocannl-1433, gh-ocannl-1832). Any fleet box mapped to `-` in `fleet_row` is a non-measuring box
refused by name (exit 2). The script's `box_profile` names what that box's torch must reach (cuda
on rog-nv, hip on minix and tuf, mps on m4-max and m4-pro) and the toolchain its drivers compile
with (`nvcc`, `hipcc`, the macOS SDK). **An `m4-pro` (M4 Pro) reading never stands in for an
`m4-max` (M4 Max) one**: every published Mac reading must name its Mac and chip (`orchestrate.py`
does not yet stamp `--box` or chip identity into `results.jsonl` or `report.md`), and the two Macs
are distinct measurement boxes. `check-box.sh` checks box environment readiness only and does not judge host
idle load or sleep assertions: `macbook-pro` wakes over Wi-Fi and sleeps on request, so idle
exclusivity and sleep prevention (`caffeinate -i -s`, held by `fleet-worker.sh execution slot` /
`hold`) belong to the measurement window rather than `check-box.sh`, and `default-kernel` skips on
macOS as on `m4-max`. It prints one
`ok`/`GAP`/`skip` line per item -- the venv (`~/.venvs/ocannl-bench`, `--venv` moves it), its
packages, `pip freeze` against the `~/.venvs/ocannl-bench.requirements.txt` provisioning recorded,
one tensor round-tripped through the device (minix's rocm7.1 torch passed `is_available()` and
segfaulted on that copy), `Python.h` for torch.compile, the interpreter this checkout's drivers
resolve through `bench_venv.py`, the toolchain, the kernel the box boots next (`default-kernel`,
native Linux only, `skip` elsewhere and in a WSL guest: the kernel image `/boot/vmlinuz` links to
has its `initrd.img-<version>`,
and `dpkg -l` lists no package a maintainer script left half-configured or half-installed --
rog's failed nvidia DKMS build on 2026-11-03 left its new default kernel without an initrd, and
the box panicked at its next reboot with nothing reporting it beforehand), the box's rows by
name (`fixture-records`:
`fixture_digest.py --check-names --expect-recorded <box>`, below), and each fixture against this
checkout's `DIGESTS.txt` -- then `READY`, or `GAP (<n> of <m> items)` with exit 1; usage errors
exit 2. `--fixture` (a workload stem, repeatable) narrows the fixtures to the session's; without
it, every fixture `DIGESTS.txt` records under the box's origin is required. A fixture that
MATCHes another box's row is measurable and its line says so, as the report's origin field will,
as long as the box has a row of its own under that name: `fixture-records` reads GAP for a
fixture name the box has no row for -- a named one, or, without `--fixture`, a workload's fixture
the store holds (a copy that landed and was never recorded) -- and its repair is
`fixture_digest.py --record-matching --origin <box>`, which records a copy of bytes already on
record and refuses anything else.

For drivers that generate every input in memory, pass `--generated-inputs`. The check still
requires a declared box and runs its environment checks, including the device round trip and the
toolchain check. It uses `DIGESTS.txt` for the box roster, skips fixture verification, and
refuses combinations with `--fixture` or `--fixture-dir`. Use the readiness check's GAP lines
to resolve any environment failures before measuring.

It checks and never provisions. Each GAP line is followed by its repair: on a Linux box
lukstafi/ludics-lite's `scripts/install-linux.sh --bench-venv [nvidia|amd]` (the venv, its
recorded freeze, the `benchmarks/.venv` link and the anchor's top-level fixtures copied into
`~/ocannl-staging/benchmarks/fixtures`, never its `by-origin/` copies: an absent fixture's repair
names where the box's own bytes are kept, per *Where each box's fixture bytes are kept* under
[Setup](#setup)); on m4-max and m4-pro the venv is built by hand per [Setup](#setup).
A fresh worktree's `fixtures/` holds only `DIGESTS.txt`, so copy or link the session's fixtures
in from the box's store and re-run the check, or pass `--fixture-dir` to check the store a driver
reads (`gh1133_cells.sh`'s `FIXTURE_DIR`) -- never regenerate one to get past a GAP (see above).

The device item puts one tensor on the GPU, so on a fleet box run it under a GPU slot
(`fleet-worker.sh execution slot` without `--cpu`); a `--cpu` slot is a promise it breaks.

**The drivers run it themselves.** Every driver that loads fixtures -- `orchestrate.py` and the
`gh*_cells` drivers, shell and Python -- takes `--box <box>` and, before its first measurement,
runs the check on that box and on exactly the fixtures its requested steps load, from the
directory it reads them from; a GAP refuses the run with the check's output above the refusal
(exit 1), a check that judged nothing exits 2, and a measuring run that names no box is refused.
`--skip-box-check` measures without it, for a deliberate partial run (a box with a known gap the
run does not touch), and says so on the run's output. Shell drivers take both options ahead of
their own arguments (`gh1133_cells.sh --box m4-max OUT BASE CAP ...`); a run of steps that load
no fixture (build, provenance, summary) needs neither. The mechanism is `box-gate.sh` and its
Python twin `box_gate.py`; `test-box-gate.sh` drives every driver against a stand-in check, and
`test_orchestrate.py` holds the inventory that every fixture-loading driver calls the gate. The
gate runs inside whatever slot the driver runs in, so a measurement's GPU slot or hold covers it,
in the driver's own process group discipline (a cancelled driver takes the check's device probe
with it), and it sees `BENCH_VENV_PY` even where a driver scrubs `BENCH_*` from its cells.

`tools/sweep.sh` runs it once per box (`--box-only`, which skips the checkout-relative
interpreter, against `<main checkout>/benchmarks/fixtures`) and reports
`<box>: box check: ready` or `ENVIRONMENT GAP (not a test failure)` with the GAP lines, logging
the full output to `logs/<stamp>-<box>-box-check.log`; no unit's row changes, since no sweep unit
measures.

Per-box state from `check-box.sh` against each box's store (`~/ocannl-staging/benchmarks/fixtures`).
The October 15 rows come from the `--box-only` audit at 47fb8940 on 2026-10-15; a dated row says
when it was checked since. Every box passed venv, packages, recorded freeze, device round trip,
`Python.h` and toolchain.

| Box | torch (device) | Toolchain | Fixture gaps (recorded for the box, absent from its store) | Rows the bytes on disk no longer match |
| --- | --- | --- | --- | --- |
| m4-max (mac-studio; M4 Max, readings do not stand in for m4-pro) | 2.13.0 (mps) | macOS SDK (CommandLineTools) | `gpt2_mini_b1`, `gpt2_mini_train_b256` | none |
| m4-pro (macbook-pro, 2026-11-26, c007df83, READY: 26 items; 14-inch M4 Pro, readings never stand in for m4-max) | 2.13.0 (mps) | macOS SDK (Xcode MacOSX27.2.sdk) | none (17 recorded fixtures present; `gpt2_mini_b1` unrecorded) | none |
| rog-nv (2026-11-19, ace31a22, READY: 31 items) | 2.14.0+cu130 (RTX 5070 Ti Laptop) | nvcc 13.5 | none | none |
| minix (2026-11-19, ace31a22, READY: 31 items) | 2.14.1+rocm7.2 (Radeon 8060S, gfx1151) | hipcc (HIP 7.1) | none | none |
| tuf (2026-11-19) | 2.13.0+rocm7.1 (RX 7700S, gfx1102) | hipcc (HIP 7.1) | none | none |

In the October 15 audit, the anchor's store (m4-max's, which provisioning copies from) lacked
`gpt2_mini_b1` and `gpt2_mini_train_b256`. minix and tuf compare different torch builds.

On 2026-11-19 rog-nv and minix held every fixture they record, all 22 rows `content-v1`, on
kernel 7.0.0-43 with its initrd (`default-kernel`). Since gh-ocannl-1357 (2026-10-30) their
`gpt2_mini` and `lenet` rows record the m4-max bytes on their disks (reports measured on the
replaced `raw-v1` files say so at their top), and since gh-ocannl-2004 their `cifar_conv`,
`cifar_stride`, `mlp_small` and `mlp_wide` rows record their own recovered originals, whose
copies the anchor keeps under `by-origin/` (above).

The November 19 tuf audit found all recorded fixtures present, including `gpt2_mini_b1` and
`gpt2_mini_train_b256`. Its `lenet` copy matches tuf's recorded digest. The targeted check found
both `cifar_resnet` and `cifar_resnet_b1` absent from the store (gh-ocannl-1825).

## Methodology notes / fairness pitfalls

- **The regime column: exact vs `approximate`** (gh-ocannl-719, the first leg of the
  gh-ocannl-720 expansion plan). `--profile approximate` runs every OCANNL cell under
  `--ocannl_profile=approximate` — the `performance` preset plus every numerics-changing knob:
  `tf32_matmuls`, `fp16_arithmetic`, `cc_backend_fast_math`, `cc_backend_fp_contract=fast`,
  `tune_inline_flips`, and the algebraic-rewrite gates (online-softmax attention, Winograd) as they
  land — and gates it at `PARITY_TOL_APPROX` (1e-2, looser than every exact envelope, tighter than
  "did the loss move"). **The torch counterpart runs under torch's own defaults** (`high` matmul
  precision, `scaled_dot_product_attention`, `cudnn.benchmark`): the exact matrix pins torch to
  `highest` with hand-composed attention, which the parity oracle needs and which handicaps
  torch against what its users actually run — an exact-pinned torch arm would flatter OCANNL,
  so the headline numbers compare against torch's defaults (the maintainer's decision on the
  issue). tinygrad has no exact pin (its default reassociates freely), so its one cell stands in
  the approximate regime whenever the sweep has one. Every result row carries `regime`, the
  report grows a `regime` column once any row is non-exact (exact rows first within a
  precision), and an approximate row's `parity` cell says whether it *also* passed the exact
  envelope — reported, not assumed: a rewrite that changes nothing measurable is a finding too,
  and the envelope is calibrated from those verdicts. The exact `pytorch/cpu/eager` cell is the
  reference in every regime and is run whatever `--profile` selects; `--profile exact
  approximate` puts the before/after in one report. Each runner reports what its process ran
  under (`profile` and `regime_knobs` — where each key of the approximate payload resolved from —
  for OCANNL; for torch `runner_regime`, derived from the settings torch reports as effective
  rather than echoed from `--regime`, so an ambient `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` makes an
  exact cell report `approximate`, and `regime_settings`), and the sweep
  fails a row whose runner contradicts the regime it was dispatched in (an ambient
  `OCANNL_PROFILE` or `OCANNL_TF32_MATMULS` reaching the exact cells, say: the regime is the
  resolution of the profile's keys, not the profile's name — exact owns only built-in defaults,
  approximate only the profile), rendering it as **`REGIME MISMATCH`** in the
  report rather than under the dispatched label — a mislabelled number is worse than a missing
  one, and no parity gate can catch it, since an exact trajectory passes the approximate envelope
  too.
  That gate covers the keys the approximate payload owns; every *other* `OCANNL_*` variable the
  sweep inherited — `narrow_compute_f32`, `cc_vector_bytes`, `cc_backend_arch_flags`, an
  `autotune_*` outside the payload, and whatever key is added next — is **recorded** rather than
  pinned (gh-ocannl-720): the sweep reads the environment once, stamps it onto every OCANNL row as
  `ambient_ocannl_env`, and prints it in the report header beside the measurement boxes, as a JSON
  object (`none` for a clean shell, `not recorded` where no OCANNL row carried the stamp), so a
  number is read against the configuration it was taken in rather than an assumed-clean one. The
  environment is a fact about the *sweep*: the report says it even when every OCANNL cell failed
  and no row survives to carry it, the failure records carry it too, and a set of rows that does
  not agree on it is refused rather than rendered — two header lines could say only that two
  environments exist somewhere in the tables, never which row ran under which. Nothing is stripped or refused:
  the sweep dispatches `OCANNL_BACKEND` itself, and `OCANNL_AUTOTUNE_LOG` /
  `OCANNL_AUTOTUNE_CACHE_DIR` are documented ways to run one, so a filter would have to guess —
  and the keys worth catching are the ones nobody has enumerated yet.
  What is inherited is not always what applied, though (gh-ocannl-1273): OCANNL resolves a key from
  the commandline, then from a commandline-picked profile's payload, and only then from the
  environment, so under `--profile approximate` an ambient `OCANNL_TUNE_INLINE_FLIPS=16` loses to
  the payload's `tune_inline_flips=2`, and `OCANNL_BACKEND` always loses to the cell's own
  `--ocannl_backend`. Each OCANNL row therefore also carries `ambient_ocannl_shadowed`, mapping
  every inherited variable its cell's command line outranks to the argument that does (the
  payload's key list is read from `ocannl_config.reference`'s checked quote of it); the failure
  records carry it too, the sweep warns once before the first cell runs, and the report header
  adds a line naming each outranked variable and in how many OCANNL rows. To give the cells such a
  key, use `--cell-flag`. That stamp is the sweep's *prediction* from the argv it built; the runner
  reports the *observation* beside it (gh-ocannl-1337): `ambient_ocannl_resolved`, on the result
  line and on every checkpoint, maps each inherited variable OCANNL reads as a key to the value and
  source it resolved from (`environment` when it applied). The sweep compares the two per variable
  — `commandline` expected for one outranked by its own argument, `profile '<name>' via the
  commandline` for one the profile's payload outranks, `environment` otherwise — and a row the
  runner contradicts fails the **SHADOWING GATE**, carries `shadowing_mismatch`, and is named on a
  report header line; a failure record checks its stamp against its checkpoint the same way.
  A variable OCANNL does not read as a key (`OCANNL_TOOL_*`, an unknown name) makes no claim.
- **The peak-memory column** (gh-ocannl-1006, the report side of gh-ocannl-616). `peak MiB` is the
  peak device footprint over a cell's **timed steps**, and the column appears in a workload's
  table once any row in it measured one. Three things make it easy to misread, and the report
  states each of them where the numbers are:
  - *When.* The counter is bracketed around the timed steps, not read at process exit. A tuned
    cell's schedule search allocates a candidate buffer per arm, so an exit reading reports the
    search's high water rather than the workload's. OCANNL brackets with
    `Ir.Alloc_census.reset_peak` in `measure_and_emit`; the Python runners' shared `run_protocol`
    opens its probe's window after the warmup sync and **closes** it (`peak_memory_fields` reads
    the probe) before the optional `--retime` block, so the window is the steps `step_ms` and
    `queued_step_ms` report on whatever the counter's kind — read later, a high-water counter would
    take the retimed block in and a sampled one, which takes no samples there, would not.
  - *What.* The counters are not one quantity, so each row **names** the one it read, on the row
    itself: the cell reads `123.7 ocannl-seam`, and the section's legend expands that tag. Three
    keys carry it — `peak_memory_bytes`, `peak_memory_counter` (the short tag) and
    `peak_memory_source` (the long description) — because a list of which counters occur somewhere
    in a section cannot say which produced any individual number, and two numbers an order of
    magnitude apart for reasons of counter kind are exactly what the column must not let a reader
    rank. A *high-water* counter — OCANNL's shared
    allocator seam (`Ir.Alloc_census.peak_pool_bytes`) and `torch.cuda.max_memory_allocated` — is
    the allocator's own maximum over the window, in requested bytes, and those two are the same
    quantity and compare honestly. A *sampled* gauge — `torch.mps.driver_allocated_memory`,
    tinygrad's `GlobalCounters.mem_used` — is a current reading, so the runner takes the maximum
    over the step boundaries, which is a lower bound on the window: an allocation made and given
    back inside one step is invisible to it. A high-water counter is what OCANNL needed on its own
    side too: `Context.get_used_memory` is a current gauge, and on `metal` and `cc` the bytes come
    back from a GC finalizer, so the same run would report different numbers depending on when a
    collection happened to run.
  - *No value.* A cell whose framework exposes no device counter on its backend — a pytorch `cpu`
    row — prints `—`, never a zero, and nothing substitutes a host-RSS figure for it: RSS is a
    different quantity, and a column mixing the two would be read as if it were one number. `cc`
    rows do carry a number, because the shared allocator seam counts a `cc` pool exactly as it
    counts a CUDA one; what it covers is that seam's coverage, so a device's reserved merge-buffer
    slab, the loaded code modules and the host-side `Ndarray` arrays are outside it.
- **The dominant kernel's %-of-peak column** (gh-ocannl-1006, what gh-ocannl-620/627 close against;
  its definition shares the envelope constants gh-ocannl-636 settled). `kernel %peak` scores ONE
  kernel per cell: after the timed steps (so none of it is in the step times or the memory
  column), `Bench_harness.dominant_kernel` compiles every kernel the step **shipped** — the
  routine's own `Context.routine.segments`, so a tuned cell's searched winner is what gets timed,
  not the default pipeline a re-lowering would produce — as a routine of its own through the
  as-written seam, screens each with one `isolated` timing call (no batch-depth calibration;
  gh-ocannl-1818) and re-screens the 24 slowest with one call each under the configured
  `autotune_timing`, re-times the candidates -- those within 2x of the slowest admitted
  re-screened reading, at most eight, plus any with no reading -- together as
  the median of their timing calls (*Per-kernel tables* under Methodology notes; gh-ocannl-1763),
  and takes the slowest by median; the result line carries that kernel's range beside it
  (`seg_ms_lo`, `seg_ms_hi`; `null` below four admitted readings), `timing`, the
  `autotune_timing` mode those times were measured under as the re-timing reports it (gh-ocannl-1860;
  `null` with no kernel), its untruncated renderer-independent `written_tensors` and parallel
  per-run `written_tensor_ids` (`Tnode.uid`, preserving every distinct writer even when two nodes
  share a label) and IR `launch_geometry` (`grid`/`block` from `Ir.Low_level.launch_dims`: hardware
  launch dimensions on GPU, annotated `Grid`/`Workgroup` loop extents on CPU), and `kernels`, the
  full launch-ordered list of isolated kernel timings with each kernel's `written_tensors`,
  `written_tensor_ids`, `scratch_tensors`, `ambiguous_tensors`, `launch_geometry`, `timing`,
  `stage`, and `admitted` verdict (`null` when the instrument ran over budget or failed, `[]` only
  for a zero-kernel step) so comparisons join by trusted written tensor rather than launch ordinal
  and keep scratch-only or anonymous-ID-only launches unattributed
  (`bench_output.compare_isolated_kernels`, gh-ocannl-2538). The
  cell reads `41.3% f32 memory · k3/12 0.412 ms (queued) w1.grad`: the attainment, its ceiling, the
  roofline leg that binds, then the kernel's launch position, its own median time, its mode and the
  nodes it writes. `orchestrate.py` refuses to put rows whose modes differ in one column (an
  isolated time carries a round trip a queued one amortizes, and can name a different kernel), and
  a line from before the field reads `not recorded`, which matches no recorded mode. Four
  decisions, each stated in the section header where the numbers are read:
  - *Which kernel.* By **measured** time, not by the cost model's own roofline bound — the column
    exists partly to check the model's counts, and choosing by its prediction would be circular.
    A kernel the backend refuses to compile on its own (the gh-ocannl-533 scratch validator on a
    hermetic segment), or none of whose timing calls the admission gate kept, is counted as `+N
    untimed`, and the dominant one is dominant among the rest. Two kernels whose ranges overlap
    are not resolved apart: which of them is named can change between processes.
  - *What number.* The roofline lower bound over the measured time — `max(ops / peak FLOP/s, bytes
    / peak bandwidth)` on `Ir.Cost_model.analyze`'s counts — so a memory-bound kernel is scored
    against bandwidth and a compute-bound one against arithmetic. The bytes are global memory's
    only, the kernel table's `io:` count (gh-ocannl-1520): a staged kernel's workgroup tiles and
    thread-private scratch never cross the bus the bandwidth ceiling describes. Printed **only on an exact
    count**, per leg as the calibration fit reads exactness: `approx` when the leg that binds has
    an upper-bound count (`flops_approx` / `footprint_approximate`), `opaque` for code the model
    cannot see. An upper bound on the leg that does *not* bind is harmless — it can only shrink,
    so it cannot overtake the exact leg — and the number stays exact.
  - *Which ceiling.* Matched to the kernel: `f32` is the backend's single-precision scalar
    `peak_flops` with `peak_memory_bandwidth`; `f16-native` doubles the flops leg for a kernel whose
    arithmetic is all 16-bit on a target where that is native (gh-ocannl-575). A **GPU tensor-core
    kernel** uses `mma-<fmt>` (`mma-f16`, `mma-bf16`, `mma-tf32`, `mma-fp8`, `mma-f32`,
    gh-ocannl-1092) matched to the intrinsic `Tile_mma` format actually emitted: CUDA and HIP supply
    per-format datasheet peaks in `hardware_limits` (overridable via `model_peak_mma_*`), and Apple
    Silicon Metal maps `simdgroup_matrix` kernels to the scalar `peak_flops` ceiling
    (`mma_uses_scalar_peak = true`, following any `model_peak_flops` override). Unconfigured,
    mixed-format, partially tensorized (`scalar_fallbacks > 0`), or narrow-accumulator CUDA
    (`Wmma_f16_f16`, whose 2x rate differs from the f32-accum advisory peak) GPU tensor-core
    kernels fail closed to `no ceiling`. These per-format MMA
    peaks are reporting-only (`Autotune.mma_peak_leg`) and never feed autotune ranking or bound
    pruning. The C backends' `Tile_mma` register tile runs on the SIMD units `peak_flops` describes
    and keeps the scalar ceiling. Both legs or nothing: the C backends carry no class constant, so a
    `cc` row prints `no ceiling` unless `model_peak_flops` and `model_peak_memory_bandwidth` are set
    (fit them with `tools/fit_envelope.exe` / `tools/calibrate_bandwidth.exe`); the scalar envelope
    is `Autotune.envelope_legs`, the one the model ranks with, and the header names each ceiling's
    constants and provenance.
  - *Whose ceiling.* These are CLASS constants (or one machine's override), not this device's
    peak: the column ranks before/after on one box and certifies nothing about the hardware. A
    number above 100% says the constant is below this card. A small kernel's per-launch dispatch
    cost counts against it, since the kernel is timed with its launches.
  The Python runners carry `"dominant_kernel": null` (they expose no per-kernel counts), printed
  `—`. `BENCH_DOMINANT_KERNEL=0` turns the instrument off for an OCANNL cell — it costs one compile
  and one timing call per kernel of the step, then four calls per candidate — and its row then
  prints `—` too. The instrument has a wall-clock budget
  of its own, `BENCH_DOMINANT_KERNEL_BUDGET_S` (default 600 s; gh-ocannl-1260): past it the column
  is `no-kernel`, "instrument over budget", and the cell keeps its result line instead of losing it
  to the cell's cap. On POSIX a kernel still compiling or timing is interrupted at the budget; on
  Windows the instrument stops between kernels (a last kernel that started inside the budget runs
  to its end, and the then-complete column is reported). A sweep with a cell cap near the workload's own
  time sets the budget below the cap's slack.
- Losses are recorded per step *before* that step's SGD update (forward runs first in every
  framework's step). The first step doubles as the compile probe in the Python runners; for
  OCANNL, `compile_s` wraps `Context.compile` (or `Autotune.tune`).
- SGD is plain `p -= lr * grad` in all three (OCANNL's `Train.sgd_one` and tinygrad's
  `nn.optim.SGD` share the same reference semantics). Don't switch parity workloads to Adam:
  epsilon-placement differs across frameworks and fails the gate for uninteresting reasons.
- The OCANNL runner keeps intermediates Virtual (recomputed in backward) in the untimed
  parity configuration; the tuned variant tunes both that graph and the materialize-all
  graph (placement A/B) and keeps the faster one.
- A tuned OCANNL cell's result line carries a `tune` object (gh-ocannl-546): `shipped` names the
  arm whose artifact was kept, `placement_replay` whether that placement was the placement store's
  recorded decision, and `shipped_digest` the `source_digest` of the search whose compile shipped --
  the schedule-cache entry a splice A/B matches (gh-ocannl-1438). `ship_substituted` says no
  measured schedule shipped (gh-ocannl-1559): the shipping compile substituted the untuned default
  for the crown with nothing left to fall back to, or the last resort shipped the caller's own
  untuned compile. Every other field still names the search whose crown was discarded, so this one
  is the only record that the row's step times are untuned; `substituted_from` names the discarded
  crown (`null` on the last resort, which discards none), and both are `null` when the harness
  recorded no ship. `orchestrate.py` marks such a row's variant **`SHIPPED UNTUNED`** in the
  report and fails the sweep with a `SUBSTITUTION GATE` naming the cells (gh-ocannl-1613) — unlike
  the tensorization notice below, a substituted ship is never an expected optimizer decision on a
  healthy run, and `gh728_protocol.py` / `gh834_session.py` reject it too. A tuned cell any of
  whose placement arms, in the search pass or the timed pass, died (`terminal_failure`, or a
  `search-died` / `pre-search-failure` state) or had refused timing windows (`timings_contended` /
  `timings_unbatched` / `timings_unreadable`) fails the sweep the same way, with a
  `SEARCH-HEALTH GATE` naming the cells and arms, and its report row is kept under a
  **`SEARCH-HEALTH FAILURE`** note (gh-ocannl-2514): the search comparison was incomplete even
  when pass 2 replayed cleanly. A search arm that hit its wall-clock budget (`budget_cut: true`
  or `state: "searched-budget-fallback"`) is not a failure but a stated bound: the sweep prints a
  `BUDGET NOTICE` naming the cells, and the report calls the row **budget-bounded**, not directly
  comparable with an uncapped tuned row. Each arm reports its crowned candidate's label, whether that
  schedule tensorizes, how many of its `Tile_mma` statements were emitted and how many of those
  rendered as the lane-0 scalar fallback, the seeded/timed tensorized counts, and the best *timed*
  tensorized candidate's time.
  A tensorized win in the arm that loses the A/B reaches no artifact and shows up in no step time,
  so without this the sweep can only find it by grepping `OCANNL_AUTOTUNE_LOG` output that a
  successful cell discards. Each arm also names its `Autotune.outcome` in `state` (gh-ocannl-677),
  so a *mixed* cell can show which arm replayed and which searched. An arm reporting
  `searched-budget-fallback` admitted timings before its budget cut and shipped the untuned
  default unmeasured (`searched-replay-fallback` is the direct `Autotune.tune` counterpart when
  winner replay substitutes the default; `Train.tune_placements` runners use `tune_deferred` and
  report replay substitution in `tune.ship_substituted` instead). An arm reporting
  `searched-untimed` admitted zero timings. Read `mma_best_ms` against `best_ms` for the margin: tensorization
  losing by 1% and by 40% are different findings.
- **A warm pass reports one arm unless the placement store is bypassed** (gh-ocannl-786,
  gh-ocannl-1020). The search pass records which placement shipped beside the schedule entries,
  and a later process over the same problem replays that decision as ONE search — so the pass-2
  replay's `tune.arms` holds a single report, named by what shipped. To measure the placement A/B
  on a warm schedule cache (both arms reporting, each replaying its own crowned schedule, the
  measured winner shipping), run the sweep with `OCANNL_TUNE_PLACEMENT_STORE=false`; the schedule
  cache replays as before, and the ambient-environment stamp records the setting on every OCANNL
  row.
- **`tensorized` is what the schedule asked for; `tensorization` is what the emission did**
  (gh-ocannl-626). Each arm carries both: `tensorization` is `"tensorized"`, `"scalar-fallback"`
  (every emitted `Tile_mma` declined to the lane-0 scalar loop) or `"not-requested"` (codegen
  emitted no `Tile_mma` at all), read off the compiled routine's census rather than re-derived by
  a harness, and `null` when there was no crowned candidate to consult — so an arm that consulted
  no census can never read as tensorized. Every OCANNL result carries top-level `shipped_mma`,
  including untuned cells: it merges every compiled step routine, including conditional host-gated
  SGD, without extra timing. The `tune` object retains the same census as `tune.shipped_mma` —
  the census of the routine whose steps were TIMED — and that is what `orchestrate.py` reads, not
  the arm named as shipped: a gh-555 flip refinement that wins ships under `shipped: "flip"` and is
  not an arm at all, and on the `timing_ctx` path the tuner recompiles the winner in the production
  context and falls back to the untuned default when that replay is rejected, so in both cases the
  arm describes a schedule that was discarded. A `Tile_mma` declines for a column extent below the
  compute vector width, a narrow `vector_bytes`, mixed operand precisions, transposed-B storage or
  `debug_log_from_routines`, and the resulting scalar kernel compiles, runs and times perfectly
  well under an `mma-*` label — so `tensorized: true` with any other `tensorization` means the
  row's number is a *scalar* timing. `orchestrate.py` reads that pair into the
  report's `mma` column (**`SCALAR FALLBACK`** / **`NO MMA EMITTED`** are shouted; `tensorized`
  and `—` are not) and prints a `TENSORIZATION NOTICE` naming the mismatched cells. It is a notice
  rather than a gate: declining is sometimes the correct codegen decision, and the defect is
  quoting the row as a tensor-core measurement, not the decline itself. The per-segment table
  `bench_*_diag` prints carries the same label per kernel.
- A non-finite number never reaches a result line: a diverged loss, a time that was never
  measured, an arm that timed nothing are emitted as JSON `null` (gh-ocannl-676). OCaml's `%g`
  spells those `nan` / `inf` / `-inf` and Python's `json.dumps` writes `NaN`, none of which is
  JSON — so a diverged cell, the exact thing the parity gate exists to catch, used to be reported
  as a *broken runner* with its loss trajectory discarded after the whole measurement had been
  paid for. `test/operations/bench_result_line` pins the OCANNL line by re-parsing it with
  fabricated values, and `test_orchestrate.py` re-parses that golden with the reader that has to
  accept it. A `null` in a loss vector is read as **DIVERGED**: a parity-gate failure naming the
  step the trajectory left the finite numbers, with the trajectory itself kept in
  `results/results.jsonl` — not a runner failure, and not a stationary loss.
- tinygrad's loss must be realized before `opt.step()` (in-place assigns; a later realize
  would recompute the loss from updated weights). tinygrad JIT capture happens during the
  first parity steps; loss values are unaffected.
- Tuned-vs-untuned must be paired within a comparison: OCANNL `BENCH_TUNE=1` corresponds to
  tinygrad `BEAM=...` search and `torch.compile` — one-time search cost for better kernels.
- OCANNL tuned cells run a two-pass protocol: pass 1 runs the search and populates
  `autotune_cache/` (its `compile_s` — the search cost — is what gets reported), then a fresh
  pass-2 process replays the cached winner and provides the step timings. Rationale: the search
  leaves its own process measurably slower (extra per-launch overhead from accumulated
  modules/buffers), which would penalize the tuned artifact for the one-time search it already
  paid for in `compile_s`. Wipe `autotune_cache/` before a run whose `compile_s` should reflect a
  from-scratch search — and note that on CUDA the driver's own JIT cache (`~/.nv/ComputeCache`)
  survives that wipe, so a second from-scratch search on the same box is several times cheaper
  than the first.

  **How large that penalty is, per cell and per box, is measured** (gh-ocannl-675;
  [report-gh675-cuda.md](report-gh675-cuda.md) and the ROCm table in the issue). Each searching
  cell was timed twice — once in the process that searched, once in a fresh process replaying its
  cache — with the non-searching cells run as the same pair for a spread control. Reading X as
  (pass-1 step p50)/(pass-2 step p50) − 1, median over paired repeats, on `mlp_small` /
  `gpt2_mini`:

  | cell | RTX 5070 Ti (CUDA 13.3) | Radeon 8060S / gfx1151 (ROCm 7.14) |
  |---|---|---|
  | OCANNL `tuned` | +10.3% behind a 16 s search, ≈0% behind a 4 s one; +0.5% on gpt2_mini | −0.2% / −0.1% |
  | tinygrad `--beam 2` | +6.4% / +2.3% (positive in 9/9 and 4/4 paired repeats) | +14.9% / +9.0% |
  | `torch.compile` (default) | **−12.0% / −4.0%** — the searching process is the *faster* one | +7.2% / +21.2% |
  | `torch.compile mode="max-autotune"` | −2.0% / −1.1% | +12.3% / +33.9% |
  | *controls* (eager, warm jit, cold-compile jit) | \|X\| ≤ 2.5%, sign a coin flip | \|X\| ≤ 1.7% |

  Three things follow, and the matrix is built on them. **(a)** The 2.5–3.5x this file used to
  quote for small CUDA kernels does not reproduce on either box: the largest OCANNL residue
  measured — which is what that figure was about — is +10.3%, so the protocol is kept for a
  measured ≤10.3% rather than for a factor of three. (Two *other* cells do exceed it on ROCm,
  +21.2% and +33.9%; that is the asymmetry this table exists to state, and it is handled in (c),
  not by the OCANNL bound.) **(b)** No mechanism is
  established, and the table should not be read as offering one — both obvious readings die on
  measured rows. "An expensive search leaves a residue" fails on OCANNL/`gpt2_mini`, which searched
  206–613 s (the costliest search in either leg) for +0.5%; "…and only where steps are short enough
  for a per-launch cost to show" fits every CUDA cell and fails on ROCm, where the two torch cells
  are *larger* on `gpt2_mini` (+21.2%, +33.9%) than on `mlp_small`. Explaining why a given
  framework's process carries a cost would need per-framework instrumentation neither leg ran; the
  rule below rests on the measured X per cell per box, which is what the issue asked for. **(c)** No searching
  cell clears a ~10% line on both boxes, and `torch.compile`'s residue does not even keep its
  sign across them, so **the other cells stay single pass** — at ≤6.4% (beam) and a *negative*
  −12.0% (`torch.compile`) on the box whose hardware this rationale names. "On both boxes" is a
  decision the measurement brief did not specify and the two legs forced: the protocol is a
  property of this MATRIX rather than of a machine, and a cell that is two-pass on one box and
  single-pass on another yields two numbers that cannot be compared with each other — the exact
  harm it exists to prevent. Applied per box instead, the beam cell and `max-autotune` would split
  on ROCm (+14.9%, +12.3%) and neither on CUDA; the numbers are the same either way. Splitting them would
  double their wall clock, break comparability with every published report, and — for the torch
  cells here — move the number the wrong way.

  **The result line says which pass produced it** (gh-ocannl-644): `"searched": true|false` is
  whether *this process* ran a search, and the `tune` object breaks it down per arm (each arm's
  `state`) and in total (`searches` / `replays` / `no_searches`, counting the gh-555 flip
  refinements too, which are searches this process ran even though they are not arms). A tuned cell
  under `autotune_search=false` — the `reproducible` profile — lands in `no_searches`: it shipped
  the untuned default, having neither searched nor replayed, and the report says `no search` rather
  than crediting the row with a tuned artifact it does not have. That third case is *stated* by the
  runner rather than derived from two counters that are both zero (gh-ocannl-677); the legacy
  per-arm `searched` / `cache_hit` booleans stay in the wire format for older readers. `orchestrate.py` gates on
  it — a tuned cell whose step times came from a searching process fails the **PROVENANCE
  GATE** and is marked `SEARCH PASS` in the report's `pass` column — and stamps the search
  pass's own verdict as `search_pass`, so a `compile_s` carried over from a process that
  replayed the cache reads as `(cached)`, and one from a process that searched nothing at all as
  `(no search)`, rather than either passing as a from-scratch search cost. One classifier
  (`search_provenance`) reads `searched` for all three consumers: the fact is three-valued, and
  every boolean spelling of it has been wrong somewhere. Before this, both passes emitted an
  identical `framework`/`backend`/`variant`/`precision`, and the only trace of the difference was
  a `cache hit:` line on the stderr of a run whose output a successful cell discards:
  `report-gh612-hip.md` quoted pass-1 step times for fifteen revisions, and it took a reviewer
  noticing that the driver never started a second process to find it.
  A checked-in driver should assert `searched == false` rather than infer a replay from
  `compile_s` being small.

  **Every runner reports it, but only the OCANNL tuned cell is gated on it.** tinygrad's
  `--beam N` cell and `torch.compile` search or codegen *in the timing process* by protocol, so
  their rows read `same-process` — or `cached`, when the beam result came from
  `~/.cache/tinygrad` or the graph from inductor's cache, in which case their `compile_s` is a
  replay cost too. Whether those frameworks pay for searching in the timing process the way
  OCANNL does is **measured, and the answer is per-box** (gh-ocannl-675 — the table above);
  reporting it is the point, since silence there reads as though the question applied to OCANNL
  alone. The two probes read
  framework internals (tinygrad's beam disk cache, torch's FX-graph cache counters) and answer
  `null` — reported as `?` — when they cannot tell, rather than guessing a `false` that would be
  exactly the silent claim this field exists to prevent.
- **Splice-segments A/B: the default for an effect below the search variance** (gh-ocannl-1277).
  Two independently searched step schedules differ in far more than the treatment: on `gpt2_mini`
  (HIP, gfx1151) gh-ocannl-1165's q/k/v saving of ~1% of the step read +1.3% under the exact
  profile and -1.8% under the approximate one, because the rest of the two searches crowned other
  winners for 6-9 unrelated segments (replay noise was under 0.5%, so both readings were real
  properties of the two schedules, and neither was the treatment's). The splice removes that
  variance by construction: **both arms replay the control's schedule for every segment except the
  target ones**, which the treatment arm takes from the treatment's own crowned winner. Run every
  arm on the treatment's build, each a fresh process, alternating the arm order round by round:

  ```
  BENCH_TUNE=1 BENCH_SPLICE_CONTROL=<control cache dir> BENCH_SPLICE_TREATMENT=<treatment cache dir> \
    BENCH_SPLICE_TARGET=<targets> BENCH_SPLICE_ARM=control|treatment BENCH_FIXTURE=... \
    bench_gpt.exe --ocannl_backend=... --ocannl_autotune_search=false \
    --ocannl_autotune_cache_dir=<a fresh directory per run> [--ocannl_profile=...]
  ```

  `BENCH_SPLICE_LIST=1` (with the two directories, before any fixture is read) prints every entry
  both caches hold, a row per fissioned segment: position, kind, units, structural digest, how many
  segments of the routine share that digest (`x12` is the twelve q/k/v kernels), whether the two
  winners' schedules agree, and both schedules' operations with a short hash. Pick the targets from
  it: `BENCH_SPLICE_TARGET` takes comma-separated digest prefixes (at least 6 hex digits; every
  segment with that pre-schedule code, in every routine) and `[<entry>]#<index>` positions (the
  entry is a source-digest prefix, needed when more than one routine is fissioned in both caches,
  as the two placement arms are). A run writes its arm's cache into the configured
  `autotune_cache_dir` (which must be set, and absent or empty), prints the same listing on stderr
  with the targeted rows marked `T`, replays it, and exits 1 unless the step came entirely from that
  cache (`searched=false`, no untuned fallback). The two input caches are only read, never opened
  as caches: a cache-open sweeps a directory an older regime stamped. What each arm holds:
  every schedule entry of the control (the targeted ones spliced in the treatment arm) and the
  control's placement decisions, so both arms ship the control's placement; entries only the
  treatment has are in neither arm. The splice **refuses**, rather than repairs, a routine holding a
  target whose two winners cut it differently anywhere (segment count, kind, units or code), whose
  split-reduce preludes differ, or which one arm won whole-routine -- when that routine ships under
  the control's placement decision (its source digest is the decision's `outcome_digest`; with no
  decision recorded, every routine counts). The other placement arm's winner replays only with the
  placement store bypassed, so there such a target is left as the control's and reported (`NOT
  spliced). It also refuses a target that
  selects nothing, targets that splice no shipping routine, and an ambiguous index. Entries pair
  by cache key, which carries the routine's source digest, so the method measures a treatment that changes what the search finds, not one that changes the program
  it searches (that leaves no pair). A treatment that adds a search branch bumps `entry_version`,
  which makes the control's entries a miss on the treatment's build: `BENCH_SPLICE_ADOPT_VERSION=<n>`
  adopts them, re-stamped, which is sound across a bump that changed the search menu, not the
  saved format or the canonical rendering. Measured on gh-ocannl-1165's own
  caches (minix, gfx1151, 6 alternating rounds per profile, the q/k/v group `32d26aa17118` as the
  target, both arms on the treatment's build): the treatment arm was faster in all 12 rounds, by
  -0.051 ms (-1.12%) exact and -0.065 ms (-1.39%) approximate, per-arm round-to-round stdev
  0.006-0.012 ms -- against the q/k/v kernels' isolated saving of -0.050 / -0.040 ms, where the two
  independently searched schedules had read +1.3% / -1.8%.
  Which routine is timed must be the control's placement decision, replayed: the mode refuses a
  control cache with no decision, `tune_placement_store=false` and a forced `tune_ship_arm`, and the
  run fails when its compile looked up no decision, replayed no spliced routine (caches of another
  workload or profile than the run) or one where a target was left unspliced. A spliced entry was
  never timed, so it carries no measurement: its `best_ms` reads as never measured (`null` on the
  result line), its tensorized best and trajectory as absent. Nor was it compiled, so before the
  tuning call the treatment arm compiles it once to record which kernels it gives, and the replay
  checks them. A
  runner adopts the mode with three calls, `Bench_splice.from_env` before compiling,
  `Bench_splice.replay_guarded` around the compile and, inside it, `Bench_splice.identify` before
  the tuning call;
  `test/operations/bench_splice_dirs` pins the arms' contents and every refusal.
- **Save ranked kernel sources from `bench_rank_site`** (gh-ocannl-1848). Run with
  `BENCH_TUNE=1 OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY=true` to save the full generated
  source for each candidate admitted to the timing ranking, including a dispatched baseline. The
  files go under `build_files/bench_rank_site/rank_site_*/` in a fresh directory for the run.
  The generated routine and its symbols carry the run suffix so simultaneous runs can use the
  same debug tree. Set a distinct `OCANNL_BUILD_FILES_PREFIX` for each run you want to compare,
  so every run gets its own debug tree and startup cleanup.
  Each filename uses the cleaned candidate label, a digest of the original label and the
  backend's source extension. Stderr maps the exact calibration label to its file with a
  `rank-site: source` line. Candidates listed only by the cost model have no compiled source.
- **What admitting a family of leaves gains at one site** (gh-ocannl-3209). `BENCH_SITE=qkv_tail
  BENCH_TUNE=1 BENCH_FUSED_COLUMNS=1` with `--ocannl_autotune_keep_fraction=1` and
  `--ocannl_autotune_calibration_file=PATH` re-times, after the search, `model_default`'s pick
  (`lifted`), its pick with the fused `coal-n` leaves refused (`kept`), and the fused and
  the uncoalesced leaf the search read as fastest, each linked twice. PATH must be a new file: the
  run stops where its rows are not the search's own, complete and without a tie, or where the
  model's pick changes between links. A `rank-site: duel` line's `verdict` is `faster` or `slower`
  only when every cross pairing of the copies clears the spread of the identical pairs, and a
  `rank-site: rounds` line lists each link's readings. Without `BENCH_TUNE=1` there is no search:
  `lifted` and `kept` are timed alone, and PATH is not needed. `BENCH_SITE=gpt2` searches a GPT-2 graph; with
  `--ocannl_autotune_log_seeding=true` its census shows which segments get which seeds.
- **Re-timing a shipped routine reports a spread, not one minimum** (gh-ocannl-1524). The site
  runners that time what a compile shipped -- `bench_strided_1x1`'s arms, `bench_rank_site`'s
  pick against its untuned plan, `bench_wgrad`'s whole routine -- used to take one min-of-N
  synchronized reading per routine. Below ~50 us that number is noise-dominated on cc:
  gh-ocannl-1397's unchanged control site read 0.69x between two builds and a changed site 1.44x
  the wrong way, while the search's `best_ms` agreed with itself. They now re-time through
  `Bench_retime` (`benchmarks/runners/ocannl/bench_retime.ml`): each reading is one
  `Autotune.time_routine` call under the configured `autotune_timing` and `autotune_repeats`, the
  tuner's own protocol (on cc and Metal a fast kernel runs up to 200 launches per synchronization);
  each routine is read `BENCH_RETIME_CALLS` times (default 6), the routines of one line interleaved
  in `Bench_design`'s mirrored rotation; a time prints as the median with its range (`ms`, `ms_lo`,
  `ms_hi`, and `ms_retimed`, the readings the admission gate kept), and a ratio between two
  routines as the median of the call-by-call paired ratios with their range, `resolved` only when
  every pair falls on one side of 1 (six of six: sign-test p = 0.031). Fewer than four admitted
  readings state no range (NaN), and no ratio over them is resolved. The spread is the process's;
  a base-against-head A/B of `bench_strided_1x1` crosses processes, so run it through `ab.py`
  (each arm prints a `bench-result:` line, variant `<site>/<arm>`, the median), whose paired
  rounds carry the between-process variance, and read each process's own range beside it.
  `test/operations/bench_retime_spread` pins the summaries on scripted readings.
- **Per-kernel tables report a median and range too** (gh-ocannl-1694). Every per-kernel time the
  harness prints -- the dominant-kernel instrument and its `BENCH_KERNEL_TABLE=1` rows
  (`Bench_harness.time_shipped_kernels`), `BENCH_SEG_TIMES=1`'s tables (`time_segments`,
  `time_shipped_segments`), `bench_wgrad`'s shipped kernels -- was one min-of-20 of synchronized
  launches, a launch-and-sync floor plus noise on the many kernels under ~50 us. Each kernel alone
  is now re-timed by `Bench_retime` as a shipped routine is above: `BENCH_RETIME_CALLS` independent
  `Autotune.time_routine` calls (default 4 for a kernel, the fewest that state a range -- see *The
  cost*) under the configured `autotune_timing`, at
  `Autotune.set_test_bindings`' representative values, as the tuner times. What changed for a
  driver or a reader:
  - *The quantity.* Under the default `queued` timing a row is a per-launch time with the
    submit/sync round trip amortized over a calibrated batch -- the number a search ranks
    candidates by -- not a host wall time with one launch and sync in it, so small kernels read
    lower than they did, and a number on either side of the change is not comparable with the
    other. Every table's header states the count and the timing mode.
  - *Metal isolated timing* (gh-ocannl-2409). With `autotune_timing=isolated`, the tracer-free
    per-kernel table is labelled `screening-grade on Metal`. Each sample includes the synchronized
    submission's host wall time. Dispersion can leave many kernels without a reading even in an
    exclusive fleet window. Use the queued table to compare per-launch times under sustained
    dispatch.
  - *The row.* `bench: kernel i/n <median> ms ms_lo=<ms> ms_hi=<ms> ms_retimed=<admitted>/<calls>
    grid=..` (`Bench_retime.bounds_fields`' spelling; `nan` bounds below four admitted readings),
    and a kernel that compiled and ran but none of whose calls the admission gate kept (host
    contention, an unbatched CUDA/HIP calibration) prints `UNTIMED (..)` where a refused compile
    prints `DECLINED (..)`. The diagnostics' totals sum medians.
  - *The result line.* `dominant_kernel`'s `seg_ms` is the dominant kernel's median, chosen by
    median, with `seg_ms_lo`/`seg_ms_hi` and their `timing` mode beside it (gh-ocannl-1860);
    `segments_ms` sums the medians.
  - *The readers.* `gh1002_cells.KERNEL` (and through it `kernel_attribution.py`) and
    `gh1161_sites.py` parse both the new row and the old one, an old row carrying no range;
    an `UNTIMED` row leaves a table incomplete exactly as a `DECLINED` one does.
  - *The cost.* Each call is a warmup, a calibration and a window of at least 16 batches (up to 64
    of ~10 ms on a fast kernel), about half a second whatever the kernel's size, against 21 runs
    before. At six calls a kernel, `gpt2_mini_train` on Metal (178 kernels) took the instrument 3 s
    per kernel, about 545 s of its 600 s `BENCH_DOMINANT_KERNEL_BUDGET_S`, hence the kernel default
    of four. Four calls a kernel still cost 371-381 s of a 377-386 s cell, so since gh-ocannl-1763
    the dominant-kernel instrument screens every kernel with ONE call and re-times only the
    candidates its screen leaves (the column's passage above); since gh-ocannl-1818 that one call
    is `isolated`, and only the 24 slowest get one more under the configured objective, since a
    queued call costs over a second on CUDA/HIP. Its closing `bench: dominant kernel: screened ..`
    stderr line states the three stages' wall times (286-kernel steps: minix HIP about 106 s
    against 465-480 s for the one-queued-call screen, rog CUDA about 44 s against 354-357 s; Metal,
    195 kernels: about 20 s -- the agent note has the numbers); with the table on, every
    kernel is still re-timed, so a table costs what it did. With the table on, its
    closing `bench: per-kernel table:` line states the instrument's wall time. A kprof cell pins
    `--ocannl_autotune_timing=isolated`, whose synchronized singles keep its trace to a few hundred
    isolated records per kernel.
  - *Retired.* `bench_wgrad`'s `BENCH_REPEATS` (the per-kernel min-of-N) is refused.
  - *The spread is the process's.* An A/A of three processes (Metal, `gpt2_mini_train`) spread a
    row's medians 5.5% at p50 and up to 29%, more than a row's own range in a quarter of the rows
    (the agent note has the numbers): compare per-kernel times across builds over repeated
    processes, as `ab.py` pairs a routine's.
- **A report states the fixture digest its numbers are on, whose bytes those are, and the declared
  measurement-box set.**
  `orchestrate.py` puts both in each workload section of `results/report.md` and in every
  `results.jsonl` row (`fixture`, `fixture_sha256`, `fixture_origin`). The origin is not implied
  by the report's own platform line — fixtures get copied between boxes, which is fine as long as
  the report says so — and it is what keeps a cross-box comparison honest now that the boxes are
  known to hold different bytes for `mlp_small` and `gpt2_mini` (gh-ocannl-759). It reads the
  `measurement-boxes` header and names any declared box with no entry for the reported fixture,
  so an unrecorded measuring box cannot look like a box outside that workload (gh-ocannl-850).
  Every raw row, including the incremental `partial.jsonl` checkpoint, carries the declaration
  and its per-fixture missing origins as `measurement_boxes` and `fixture_missing_origins`; a
  later edit to `DIGESTS.txt` therefore cannot rewrite what the measurement knew.
  A hand-written report quotes the same `fixtures/DIGESTS.txt` line, and a
  hand-written driver pins it (`gh612_cells.sh` refuses to run a cell whose fixture does not
  match a pinned digest, with an env opt-out for deliberate re-generation). Cross-session
  comparisons depend on it entirely: `report-gh569-hip.md`'s 46.65 ms denominator and
  `report-gh612-hip.md`'s 32.33 ms are comparable only if both ran the same bytes, and until
  gh-ocannl-645 that was an assumption no artifact recorded.
- Timing on a laptop: prefer the p50 of the per-step synced times; rerun and compare rounds
  if thermals are suspect. Keep timing out of CI; the parity gate is the CI-worthy part.
- Untuned-default before/after (gh-ocannl-491): the model-picked default is config-gated, so
  the comparison is the same untuned benchmark run twice — once as-is (the ordinary default
  pipeline) and once with `--ocannl_model_default_schedule=true` (the analytic cost model
  scores the default pipeline and the sketch families inside the compile and applies the
  argmin; zero timing runs, so `compile_s` stays a compile cost). Both runs are untuned in the
  tuned-vs-untuned sense above — do not mix them into a `BENCH_TUNE=1` comparison cell. On
  backends without advisory envelope constants (the C backends), set `--ocannl_model_peak_flops`
  / `--ocannl_model_peak_memory_bandwidth` or the gate falls back to the ordinary default.

## Debugging a parity failure

Write a numpy oracle against the fixture (contiguous batches, fp64) and bisect: forward-only
losses with `lr=0` isolate batch contents; bias gradients after one step isolate backprop
(biases start at zero, so `b == -lr * db`); `BENCH_DEBUG=1`/`BENCH_NO_SGD=1`/`BENCH_NO_SLICE=1`
plus `--ocannl_output_debug_files_in_build_directory=true` (then read `build_files/*.cd`/`.c`)
localize OCANNL-side miscompiles.
