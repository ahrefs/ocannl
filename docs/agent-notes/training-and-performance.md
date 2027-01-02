# Training and performance

Parameter sets, training-loop utilities, calibration, and benchmark methodology.

Part of the agent notes; the [index](../agent-notes.md) carries the scope discipline and the other
files.

## Parameters and host writes

- `t.params` contains only `Tensor.param`-registered tensors (`{ w }` in `%op`, `TDSL.param`,
  `reshape_param`/`wrap_param`) — a leaf built with `Operation.init ~grad_spec:Require_grad` (the
  deterministic-values test idiom) gets a gradient but does NOT join it; for deterministic real
  params use `TDSL.reshape_param ~l ~i ~o ndarray ()` / `TDSL.param ~values l ()`. `params` is the
  *state* set (what `init_params` initializes and `Persistence` saves — a frozen backbone behind
  `stop_gradient` included), NOT the trained set: the optimizer-side helpers (`Train.sgd_update`,
  `grad_l2_norm`/`clip_by_global_norm`, `grad_checksum`) operate on
  `Train.trainable_params` — the params whose gradient the backprop writes
  (gh-ocannl-673: a frozen parameter takes no step, in particular no weight decay) — and raise
  `Session_error` when that set is empty rather than silently compiling empty routines
  (gh-ocannl-670: the gh-465 test initially "passed" parameter parity because no optimizer step
  ran on either side). `?params` on each helper overrides the derivation.
- `Mixed_prec.with_master_weights ~master_prec` sets the precision of raw parameter values
  before host ndarray allocation (gh-ocannl-2445). The cast hook runs after allocation, by which
  point the ndarray has fixed the node's precision and may already have rounded its values.
  The override is scoped to differentiable DSL parameter literals. A parameter with a conflicting
  specified precision, such as a wrapped ndarray, is refused when the scope names a master
  precision. Nested scopes share the explicit precision so the first hook pins the original
  master. Conflicting explicit requests are refused before the inner callback.
  `mixed_prec_twin_rounding` checks the stored values and the twin on cc and Metal.
  `one_hot_cast_twin` exercises the f64-to-f32 gather on backends that support f64.
- Being a parameter is a property of INITIALIZATION, not of trainability (gh-ocannl-1743): what keys
  on `params` is who sets the value (`init_params`, the forward-consumption refusal, the shape
  solver's `is_param` terminal rows, `Precision_policy`'s `param_prec`, `Parallel`'s replication,
  the checkpoint's base state set) and the optimizer's default stepped set. A gradient's life cycle
  keys on the leaf instead: `grad_update ~accum_steps` keeps, and the default `zero_params_grads`
  resets, every terminal gradient the backprop writes (`trained_leaves` in `lib/train.ml`, terminals
  recognized by owning no `(grad, Bprop)` fragment), and a differentiable term's value and gradient
  carry observation intent like a parameter's. Optimizing an input therefore takes `?params` on the
  step and needs a writable data-backed leaf (`Operation.init ~mutable_:true`): a `term_init` below
  `limit_constant_fill_size` is a fetch op its forward code re-establishes every run, undoing the
  step. `sgd_update` refuses a stepped node the loss's forward re-establishes, naming
  that constructor (gh-ocannl-1776); `Context.compile` refuses what never reaches it, `sgd_one` and
  hand-written `%cd` steps: any routine of a lineage writing such a node, in either compile order
  (gh-ocannl-1876, `check_no_fetch_overwrite`). One rule, `Assignments.forward_fetched`: a `Fetch`
  into a node whose `(node, Fwd)` fragment the comp owns, which tells it from a parameter's
  initializer (`Tensor.init_params` owns no fragment) and a gradient's zeroing. `?params` can name a
  view, and a `Slice` counts unless a write through it lasts, an alias over data (`test_slice_alias`).
  A copy counts, its parent read again every run, but only `Context.compile` can tell one, as
  `sgd_update` precedes settled shapes. Executed: `require_grad_leaves.ml` section 3; the saliency
  host read, `observable_grads.ml` leg 4.
- A host write obeys the same rule (gh-ocannl-1959): `from_host`, `set_values` and `set_value`
  refuse a node the lineage's `fetch_defined` holds, O(1), before anything of the write happens
  (`Context.check_host_write_lasts`; `host_write_fetch_defined.ml`). Only after the forward is
  compiled: a seed before that is legal, and is what a routine that does not carry the fetch runs
  on until the forward's first run (`shared_grad_refusal`'s `upload`, `require_grad_leaves`
  section 3). A routine carries the fetch when it is the first to embed the leaf: in a `%cd` too, so
  construct the forward's consumer first if a reader is to go without it. A materialized literal
  the routine reads has lost the fetch (lowering-and-analysis.md) and a write would stay in its
  buffer, yet it is refused, hoisting reading the registered values; a test exercising host writes
  needs a data-backed leaf at any size (`recompute_on_read`). A `copy` into the node is refused
  unless it brings the fetch's own value (gh-ocannl-2022, `Context.check_copy_lasts`), decided by
  provenance, not lineage ancestry: the source holds no buffer of it (the round trip reads the
  literal or recomputes it), or the source ledger's `current_writers` names, for that buffer, the
  routine of the source's own lineage carrying the fetch. A source compiled with the forward but not
  yet run still holds its seed. A copy that moves nothing (one buffer), a host-constant literal
  (its link-time upload is no run) and a merge fill are let through. The autotuner's timing restore
  reaches no such node: a hosted constant has no written code and a view
  of a fetched parent no assignment (`timing_state_nodes`).
- A computed node is the same trap by another route (gh-ocannl-1998): a step on a node, or a view
  of one, that a forward recomputes (`Assignments.forward_recomputed`: an ordered fold of which
  incoming values each written node is built from, so a statistic keeps its step through
  temporaries while a delay line, `y =: s; s =: x`, does not; "has a forward" would refuse a `=+`
  node, whose step lasts; an initializing accumulation that reads its
  target's buffer enters the fold as a clear and then an accumulation, so it gets the verdict of
  the program with the clear written out, gh-ocannl-3244; the buffer is asked of the resolved
  placements, as a slice may be a copy; the record is one per parent, so some steps that last are
  refused, gh-ocannl-3265). The write's intent rides on the comp (gh-ocannl-2027): `Asgns.persists`,
  set by `Train.sgd_one` (so `sgd_update`) and by `Asgns.persisting` for a hand-written step. Two
  refusals. `Context.compile` refuses a computation re-establishing a node it persists
  (`Asgns.persists_undone`, over the WHOLE comp, so member grouping is irrelevant and a value
  carried through a temporary is kept): the fused forward-plus-step, a step sequenced before its
  forward, a write sequenced into the forward. Across routines the refusal is at RUN time: a
  forward run once before the steps is legal and its routine is the same one, so no compile-time
  fact tells it from a re-run. `Context.run` refuses, before launch, a routine whose forward code
  (it owns the node's `Fwd` fragment) re-establishes a buffer holding a persisting write's value
  (the ledger's `persisted`, keyed by concrete buffer, a slice alias by its parent's via
  the linked placement). Only a write from outside a run (`set_values`, `from_host`, `copy`) clears the mark:
  a routine's write may cover only a part of the buffer (a view, a concat projection), so a run
  never supersedes it; `rollback_execution` undoes a run's marks, and the autotuner's timing
  restore restores them with the accumulation history. Host writes and copies are NOT persisting
  by default: a checkpoint restore of computed intermediates, then training, is legal. The opt-in
  is `Context.set_values ~persist:true` (gh-ocannl-2155, that entry point only): a host-origin mark
  (`Host_mark`, no routine id, so a rollback never matches it) under the same run refusal, cleared
  like a run's by any non-persisting outside write, a checkpoint restore included. An unmarked hand-written
  step is not refused. Executed, with negative controls: `sgd_computed_node.ml`.

## Training loops, optimizer state and checkpoints

- Training-loop utilities (gh-465, `lib/train.ml`): `Lr_schedule` (host floats; feed via
  `scheduled_learning_rate`'s data-backed `host_scalar` — `set_values` refuses a fetch-defined
  constant, re-fetched each step), `grad_l2_norm`/`clip_by_global_norm` +
  `sgd_update ~grad_scale` (scale folded into the gradient read; buffers untouched — the norm
  can be recomputed on the host from the buffers to cross-check), `grad_update ~accum_steps` +
  `zero_params_grads` (leaf-gradient zeroing is filtered OUT of the micro-step's `zero_grads` tree
  by matching the leaves' grad `Fetch`es; intermediate grads must keep their per-micro-step zeroing
  since backprop `=+` relies on it; the micro-step states its span, so the caller's cycle reset is
  still owed and `Context.run` refuses run k+1 without it, gh-ocannl-1781), `Outlier_detector` (z-score vs sliding window; nan during
  warmup, and a constant window gives std 0 → infinite z). Executed parity: `loop_utils.ml`.
- Plots (`PrintBox_utils.plot`, gh-ocannl-103) draw their tick labels and legend AROUND the upstream
  `printbox-ext-plot` canvas (its `axes = false` rendering, through an extension of our own with a
  text, Markdown and HTML handler), because 0.12 labels only the axis ends and exports neither its
  data window nor its cell mapping. `data_window` and `cell_of` restate them, so a printbox upgrade
  that changes either moves labels off their markers with no compile error: `plot_axes` is the pin
  (markers at round values must sit on the rows and columns labeled with them), and its negative
  control is an off-by-one in `cell_of`. The text layout reads the canvas's frame lines, so a
  canvas that stops rendering as `dimy + 2` framed lines is refused loudly rather than mislabeled.
- Optimizer state that survives across invocations of a routine is declared by its update: an
  assignment reading its own lhs without the clearing `=:` prefix (`=:` naming its lhs, `=+`, ...)
  is read-before-write, which `decide_placements` keeps `On_device` and never virtual
  (gh-ocannl-793) — `sgd_one`'s `sgd_momentum` needs no materialization call, nor will Adam's
  moments. In the lowered code this is an uncovered read of the statement's own store position (a
  `Covered_rmw_exempt` verdict); the clearing `=:+` family never emits one, lowering to a plain
  store when injective and behind a neutral fill otherwise. `test/operations/persistent_state.ml`
  pins it on a plain accumulator, with the refusal a forced `Virtual` placement gets. The
  option matrix has executed coverage in `test/operations/sgd_variants.ml`, which compares a
  multi-step trajectory against a host simulation and sends non-default momentum through all four
  construction paths (`sgd_one`, `sgd_update`, `Mixed_prec.scaled_sgd_update`,
  `Mixed_prec.gated_scaled_update`) on `cc`; each wrapper's non-default result must also differ from
  its own zero-momentum run. The higher-level `Parallel.data_parallel` forwarder is exercised in
  `test/training/data_parallel.ml`: two-step `cc` trajectories separately send non-default momentum
  and weight decay through the wrapper, match an independent closed-form host recurrence, and
  differ from the same default trajectory. Reach for that shape rather than a structural check,
  since `~momentum` had been dead on arrival with a green suite behind it.
- Resumable checkpoints (gh-ocannl-96, `lib/checkpoint.ml`): the device state is derived, never
  labeled — `Checkpoint.carried_state` is the routine interface's read-before-write set intersected
  with its written set, unioned over `routine.segments` (their traced stores are slices of the
  routine's one store, so the flags are routine-wide). Discovery grants no host read. Request
  `Observe` on the producer of each hand-written moment for `Checkpoint.save`, as `Train.sgd_one`
  does for momentum. The unseeded moment in `resume_checkpoint` pins both paths.
  The host progress rides in the
  `Persistence` header's `metadata` field, published in the same atomic write; restore refuses a
  state set differing from the recorded one, and a program whose `Tensor.random_seeds` differ from
  the recorded ones (gh-ocannl-1727). Every seed the session created, not the current singleton: a
  graph built under `with_saved_random_seed` (`Parallel.data_parallel`'s shards) keeps its scoped
  seed after the singleton is restored. A format-1 checkpoint, which predates the seeds, restores
  with a stderr warning instead. Host helpers carry their own state in `progress.extra`, the format
  unchanged (gh-ocannl-1726): `Mixed_prec.Loss_scaler.save_state`/`restore_state` (the scale's
  device copies are read-only inputs, so `carried_state` never holds them and `restore_state`
  rewrites them) and `Train.Outlier_detector`'s pair; each refuses a state saved under other
  schedule parameters or window size. Executed oracle: `test/training/resume_checkpoint.ml`
  (fresh-process resume, bit for bit within each backend, with momentum-, RNG-, scaler- and
  detector-dropping controls). The f32 GPU step materializes intermediates and uses
  `Context.compile` with the tuner's fixed fission transform. The ordinary cc step uses
  `Train.to_routine`. The untuned GPU preset coalesces this small graph into one kernel
  (gh-ocannl-1741). The f16 leg needs a growth interval short enough for the scale to overflow
  after the stop step, or a re-created scaler's power-of-two scale changes no bits.
- `Train.to_routine` returns `Context.t * Context.routine` (gh-ocannl-772), like `Context.compile`
  and `Train.run_once`. `routine.Context.context` is the same value, so both spellings work; prefer
  chaining the returned context.
  Doc-check `note_training_context`: `let compile ctx bindings comp = let open Ocannl.Nn_blocks.DSL_modules in let ctx, routine = Ocannl.Train.to_routine ctx bindings comp in ctx, routine.Context.context`.
- Metal training recipe: `~requests:(Train.materialize_non_literals ~comp loss)` (kernel fission then cuts
  every cross-nest edge) + `Autotune.tune ~rounds:0 ~timing_ctx:scratch`. `~rounds:0` keeps
  .expected files schedule-invariant (preset seeds preserve reduction order); `?timing_ctx` on a
  scratch lineage is MANDATORY for training comps fed via `set_values` — timing on all-zero
  inputs poisons params through log(0)→NaN, and reinit-after-tune is not airtight (ledger trips,
  Metal device-side races).

## Calibration records and cost-model rates

- `Autotune.report.candidates_timed` is NOT comparable across a CPU and a GPU backend, so an
  assertion on it recorded from `cc` is a portability trap (gh-ocannl-543 —
  `autotune_fission_sketch` timed 19 candidates on cc and 1 on HIP for the same chain). The GPU
  rule of gh-ocannl-532 refuses every candidate that binds no hardware dimension, and on a
  two-nest chain that is most of the space: the whole-routine presets dedup to the unscheduled
  base, and the beam's `Split`/`Swap`/`Retype-Vectorized` moves off that base cannot introduce a
  `Grid`/`Workgroup` loop (only `Tensorize` and placement retypes can), so the fissioned preset is
  the only thing left to measure. The refusals now carry a typed census key,
  `Not_dispatched_key of origin` (`baseline` | `candidate` | `beam_move`) — read it (or
  `BENCH_TUNE_REPORT=1`) before concluding a GPU search "found nothing".
- The calibration TSV schema (`autotune_calibration_file`) is owned by
  `Ir.Cost_model.Calibration` — writer (`Autotune.emit_calibration`) and reader
  (`tools/fit_envelope.exe`) share `to_line`/`of_line`, so change it in one place only. A row
  names both the tuned computation (the routine name derived from its block comment, as the
  candidate's generated sources are named) and the candidate, and every report quotes them as
  `routine/label (digest)` — a fitted constant has to say which kernel demonstrated it. Evolving
  the schema means keeping the older column counts parseable: rows accumulate in one file across
  builds, so `of_line` still accepts the 12-column rows that predate `admission`/`settle`
  (gh-ocannl-2523) and the 11-column rows that predate the routine column (they fit,
  unnamed), while the 9-column rows predating the approx flags cannot prove exactness and the
  fitter skips them with a warning. Since gh-ocannl-2523 the 14-column schema appends
  `admission` (`Autotune.batch_admission_name`) and `settle` (`Autotune.batch_settle_name`) and
  emits rows for refused timings with an empty `measured_ms` cell so offline readers
  (`benchmarks/gh1253_gate_compare.py`) can distinguish a refused candidate from one never timed;
  `Calibration.fit` and the Python timing/fit readers skip refused rows. The
  fitter's constants are the tightest envelope respecting every row a leg can be audited on:
  per-leg max achieved counts/time (per backend), where each leg uses the rows whose counts are
  exact FOR THAT LEG (flops-approx and bytes-approx are independent flags — a multi-read
  footprint doesn't disqualify an exact op count; approx legs and opaque rows are excluded, or
  one mostly-failing-guards candidate's fake throughput would inflate the envelope
  machine-wide), then a uniform "fission slack" on both legs so the aggregate sufficient
  condition (flops/pf + bytes/pb <= t) holds on fully-exact multi-kernel rows — per-leg maxima
  alone are necessary but NOT sufficient there (the bound sums per-kernel max-of-legs).
  Serialized milliseconds are FLOORED at the 6th decimal (round-to-nearest could store a 5 us
  kernel's time high by 1e-4 relative and break file-fit conservatism). Fitted peaks are
  demonstrated floors, not certified maxima; under autotune_keep_fraction < 1 a
  faster-than-observed candidate can be pre-filtered before the agreement check can see it
  (fit_envelope's --margin is the headroom knob). The bound-agreement invariant (gh-ocannl-514
  phase 0) runs on EVERY candidate `Autotune.tune` times whenever envelope constants are
  present — not gated by `autotune_log` or the calibration file — warning unconditionally on
  stderr only for exact-count candidates (approx exceedances log under autotune_log as possible
  over-counting). The class-level `hardware_limits` bandwidth advisories are class CEILINGS for
  exactly this reason (gh-ocannl-578): a machine sustaining more than its backend's advisory
  would otherwise print `BOUND VIOLATION` on every exact streaming row. If such warnings appear
  anyway, that is the invariant working — a new hardware tier has outgrown the ceiling, or a
  configured `model_peak_*` override is stale: refit from calibration data rather than silencing
  the check. The warning prints once per (backend, device, digest) per process —
  a candidate timed again (two tuning arms, a re-tune) warns once — but every timing still writes
  its own calibration row, so the fitter sees all of them.
- The envelope's memory leg is unfittable from matmul-family tuning data alone (gh-ocannl-578):
  those rows are compute-bound — even exactly counted, their bytes/time understates achievable
  bandwidth, and an understated `model_peak_memory_bandwidth` is the unsound direction (a
  bound-driven search over-prunes) — and they usually carry approximate byte counts anyway.
  `Ocannl.Calibrate.stream` (CLI: `tools/calibrate_bandwidth.exe`) is the STREAM-style calibration
  pass whose kernels are bytes-exact by construction: one access site per node and direction, no
  guards, tuned through `Autotune.tune ~rounds:0 ~cache_dir:""` so rows go through the ordinary
  emission path. It verifies after the fact that exact rows actually appeared (a failure means the
  schedule introduced guards — keep `--elems` a power of two so every workgroup size divides the
  extent) and refits the whole file. Cost-model exactness is correspondingly wider (same issue):
  same-direction accesses that are individually exact, unconditionally evaluated (no `Where` arm
  or gated-operand reads — `Cost_model.access_uncertainty`, shared with the floor), and pairwise
  provably disjoint (`Affine.may_touch_same_cell`) sum exactly instead of tripping the
  multi-access union bound, and
  a vectorized run whose minor-axis base spacing is at least the run length
  (`Affine.vec_runs_disjoint`, coefficient-gcd argument) counts exactly — so scheduled streaming
  candidates stay fit-eligible, and the floor agrees with the upper extraction on disjoint unions.
- The cost model keeps TWO scores apart (gh-ocannl-1253). `Cost_model.analyze`'s distinct-cell,
  perfect-cache roofline is the lower bound that `tune`'s bound pruning, the keep-fraction
  pre-filter, the agreement warning and the calibration rows read; it scores an untiled contraction
  exactly at its floor however often blocks re-read the operands, so on it no reuse-tiled sketch
  can ever win. `Cost_model.ranking_seconds_of` is the untimed choosers' score: global reads
  requested per block (`reuse_traffic`: `access_cells ~fixed` over the non-`Grid` loop box, times
  the blocks), charged in two tiers — at DRAM bandwidth once per-block bytes times resident blocks
  exceed the cache capacity, at the cache bandwidth within it (free re-reads tied the untiled and
  seeded plans at batch 8 on the HIP boxes, where seeded measured faster) — and every memory leg
  at least `analyze`'s distinct bytes at DRAM bandwidth, so it is never below any bound, which
  `test/operations/cost_model_reuse` claims over every leaf of a sketch tree. Never feed the
  ranking score to a bound: a kernel that hits in cache would then trip `BOUND VIOLATION`.
- A one-block nest (no `Grid` loop) is priced for its serial re-reads too (gh-ocannl-1633): the
  per-block charge alone requests a single block's distinct cells, so a serial kernel scored at
  its floor and its sketches could only tie it. Given a capacity, and only where the nest's bytes
  exceed it, a read is re-requested once per iteration of each enclosing `Serial` loop it is
  invariant along whose one iteration (that loop and the loops outside it held) reads more than
  the capacity (`Cost_model.reuse_traffic ~cache_capacity_bytes`). The fit test is the point: a
  rule without it (every invariant loop above a varying one) charges an inner tile once per outer
  tile and gives a tiled sketch back its untiled count. A serial kernel and its `Grid` twin then
  charge the same re-reads along the loops they tile (68190 ms both on `cost_model_selection`'s
  below-threshold matmul). Boundaries: one cache level, invariant loops only (a window's overlap is kept), a
  multi-block nest's within-block serial loops uncharged, and no capacity (Metal as shipped, the
  capacity calibration) means no change. `cost_model_reuse`'s serial leg pins the
  exact counts.
- Exact ranking ties go to fewer tile-MMA operand loads (gh-ocannl-1254), never a priced term.
  The count describes emitted code only through the backend's own arm description, never a
  cost-model copy of it (the count is `tile_mma_loads.ml`, which `Cost_model` includes):
  `mma_operand_loads` (each operand's load form — `ldmatrix` with its bytes per lane, a whole
  fragment as wmma's `load_matrix_sync` loads it, or gathers; CUDA's `Cuda_mma.operand_loads`,
  which the census reads too) and `mma_operand_fragments` (the arm's own tile, not the
  descriptor's, and whether its loop nest reloads each operand per tile of the other's free axis —
  inline-PTX yes, wmma no), both per emission scope; operand layouts go through
  `Low_level.mma_operand_layout`, the renderer's own decline; and `mma_accepts`, the
  backend's own `mma_syntax` hook probed without addresses, decides both whether a statement counts
  at all and in which scope, in the renderer's order: a fragment-marked statement through its
  region (`Low_level.fragment_region`, the renderer's own recognition, finds the backing target), in the
  fragment scope where `mma_fragment_syntax` accepts the target and the update-only call, else as
  statements against the target; an unmarked one per statement. CUDA, Metal and HIP describe
  every arm (Metal's and HIP's since gh-ocannl-1456: their whole-fragment loads, once per reduction
  step, and no `ldmatrix`), pinned device-free by `mma_format_arm_tables`, which counts the loads of
  each pure-module reduction loop against `Cost_model.statement_operand_loads` — CUDA's inline-PTX
  arms too since gh-ocannl-1511 moved their bodies into `Cuda_mma.inline_ptx_statement_lines`, with
  plain and swizzled staged operands, so the `ldmatrix` load sizes are counted as well. A
  backend that describes no arm (the CPU register tiles) gets `Undescribed`, code with no
  `Tile_mma` `No_tile_mma` (`Cost_model.load_count`), and a keyless leaf neither wins nor loses a tie: each review round of staging#1216 that restated an
  emission detail in the cost model found the next arm it got wrong. `Schedule_space.search
  ~tie_break` lets a tied keyed leaf displace a keyed best, never the incumbent, and enters a
  subtree bounded at the threshold only under a keyed best. `Autotune.model_family_search` is the
  walk `model_default` runs, exposed so `test/operations/model_load_tiebreak` drives it on cc with a
  CUDA-shaped record and capability; `Autotune.model_explain` lists what the model sees of each
  whole-routine candidate and, since gh-ocannl-1438, of each segment of its per-segment
  substitution (`x_segments`: the preset first, then the leaves labeled as `F_sketch` entries). The swizzled staged fp8 twin beats its plain twin
  on the tie-break; since gh-ocannl-1495 the device-gather term (below) also puts every staged leaf
  of the gh-ocannl-1190 site below the unstaged ones, so the whole-site walk picks a swizzled twin
  wherever the device prices gathers (`model_load_tiebreak`'s `gather-priced` and CUDA
  `backend record` claims). Without a gather rate an unstaged leaf is the argmin there.
- The ranking score's `cache_capacity_bytes` and `cache_bandwidth` are calibrated, not looked up
  (gh-ocannl-1253): the working set sums per-block footprints that co-resident blocks share, so
  the boundary sits above any L2. `tools/calibrate_cache_capacity.exe`
  (`Ocannl.Calibrate.working_set`/`fit_capacity`) sweeps the untiled weight-gradient contraction
  over reduction extents on the plain default pipeline and splits the requested-bytes rate against
  the STREAM-calibrated DRAM bandwidth (pass it: the advisory is a class ceiling): the boundary is
  the capacity, the cached plateau's median the cache bandwidth. Drop launch-bound points first
  (the fit does: below the fastest point's working set), and print no capacity rather than invent
  one when no point reaches DRAM — a lower bound is neither `none` (unlimited) nor a value; minix's
  unified gfx1151 stayed at 1.7 TB/s requested to 10.8 GB, and its class constant is a separate,
  documented per-class decision. On cc (gh-ocannl-1687, `CAPACITY_ONLY=1 gh1253_cells.sh cc`) the
  untiled contraction is issue-bound: requested 5-20 GB/s on both sides of the knee against a
  119 GB/s STREAM rate on minix's Zen 5, so a DRAM-rate split reads everything spilled; the cc
  cell splits on the sweep's own contrast (13 GB/s through a 24 MiB `x`, 5-10 GB/s from 32 MiB)
  and cc's advisory is that fit, pinned to its recorded rows in `capacity_calibration`. An ARM
  cross-check on mac-studio (M4 Max, exclusive window, gh-ocannl-1910) is likewise issue-bound
  against 339 GB/s STREAM, with rates falling gradually from 2.15 GB (23.9 to 5.1 GB/s) rather
  than holding Zen 5's plateau; its contrast split lands in the same 6.45 to 8.60 GB bracket
  (7447425761 bytes, to within the sweep's 1.33x grid step and well inside 3x), confirming one cc
  advisory without a per-architecture constant. The proxy
  reads a cc `Grid` iteration as a resident block (ahrefs/ocannl#1610), so a change there is a
  re-fit. `bench_wgrad`'s `wgrad-model:` lines print each plan's per-kernel rank beside its
  distinct-cell bound; `benchmarks/gh1253_cells.sh` runs the whole calibration on one box. Its
  `EXPLAIN_ONLY=<run dir>` re-scores a past run's sites at the checkout's revision against that
  run's `rank_<site>.tsv` rows, timing no candidate: a ranking-score change's before/after agreement
  check is two such runs (base, head) on one run dir, a correctness batch, not a measurement.
  To check that a code change or refit preserves candidate listing order, admission and scored
  status even if the ranking changes, use `gh1442_agreement.py --compare BEFORE AFTER`, adding
  `--winner LABEL` for each winner to retain or `--scores` to compare printed scores too.
  When a profile needs its own timing cell, the driver saves the stock rows as
  `rank_<site>.tsv.stock` and marks the main TSV before the profile can append. Keep both files
  for replay. `EXPLAIN_ONLY` takes the snapshot from the archive and names the missing
  `.tsv.stock` path before building when a marked TSV lacks it. Direct `gh1442_agreement.py`
  replays take the snapshot via `--stock-tsv` and read stock arms (and `--fit-mma`) from it
  alone; a missing census-selected `F_seeded[...]` incumbent is diagnosed as `seeded_plan_unmatched`
  (exit 1, matching `preset_unmatched`), and an empty snapshot exits 2. Stock fits use the
  snapshot too: `gh1253_cells.sh` passes `.tsv.stock` and `--census` to `gh1600_txn_fit.py`,
  `gh1821_geometry_fit.py` reads `.tsv.stock` and the stock timing censuses (`<cell>_time.err` /
  `<cell>_time_r<N>.err`) when present, and both refuse a marked mixed TSV without its snapshot
  with `stock_snapshot_missing` (gh-ocannl-2397, gh-ocannl-2456) and attribute configured preset
  (`F_preset[...]`) and census-selected `F_seeded[...]` incumbents via `stock_attribution` /
  `preset-digest`, failing closed on `preset_unmatched` / `seeded_plan_unmatched` (exit 2;
  gh-ocannl-2476). Older mixed TSVs require the snapshot to be supplied explicitly for direct
  replay and `gh1600_txn_fit.py`. Turning transactions off can change which plan the
  `notxn` listing scores. `seeded_plan_mismatch` (gh-ocannl-3039, exit 2, no stdout in
  `gh1600_txn_fit.py`) means that its `rank-site: seed` identity is missing or differs from
  the timing census (or the unique seeded row without a census). The listing says `none` for
  the configured `F_preset[...]` fallback. `gh1442_agreement.py` and `gh1821_geometry_fit.py`
  share the same check via `gh1442_agreement.listing_seed` and `check_listing_seed`
  (gh-ocannl-3075): `gh1442_agreement.py` omits a mismatching arm's `seeded` row from that
  arm's figures and from `--fit-mma`, reports `seeded_plan_mismatch` with both labels, and
  leaves other arms untouched; `gh1821_geometry_fit.py` refuses a recorded mismatch with exit
  2 and no stdout; both omit `seeded` with `seeded_plan_unverified` when a pre-staging#3085
  listing carries no `rank-site: seed` record or the stock side has no census and no unique
  `F_seeded[...]` row, and refuse duplicate or malformed seed records
  (exit 2, no stdout). Regenerate old listings and pair the transaction-off listing
  with stock timings for the same plan. The driver counts a failed fit and keeps the
  site's other reports.
- The ranking score divides by its own rates, never the bound's ceilings (gh-ocannl-1442):
  `issue_rate` (scalar operations, the effective rate of a register-blocktiled kernel with its
  staging) and `dram_bandwidth` (the STREAM rate), `Untimed` fields overridden by
  `model_issue_rate` / `model_dram_bandwidth`, each read as at most its ceiling and as the ceiling
  when unset. Before them the two tiers were inert under default config: the DRAM tier divided by
  the advisory class ceiling (8e12 on CUDA, 6e12 on HIP), and a cache bandwidth below it reads as
  it. The two rates land together or not at all: an issue rate under the ceiling's DRAM makes the
  untiled preset compute-bound and the `auto` gate stops seeding (`cost_model_reuse` pins it).
  `Tile_mma` work runs on the matrix units (at `mma_rate`, gh-ocannl-1495) only where the
  backend's own `mma_accepts` hook accepts it (`Cost_model.accepted_tile_mma_flops`, the operand-load count's walk); declined or unreached
  tile-MMA work runs its scalar fallback and is priced as scalar. Under the per-block model the
  chip-resident nodes (`ru_scratch`) leave the DRAM leg, their cost carried by the fitted issue
  rate for the geometry it was fitted on: an approximation, not a model of copies, barriers or
  shared gathers. The staffed start's gate tag names both rates, since its per-segment decisions
  rest on them.
- **Tile-MMA rate and device gathers** (gh-ocannl-1495): `mma_rate` (`model_mma_rate`) prices
  the work `mma_accepts` accepts, read as at most `peak_flops`; `device_gather_rate`
  (`model_device_gather_rate`) prices `Cost_model.device_operand_gathers` -- the operand-load
  count's per-lane `Gather` instructions from a `Device` place, the same walk and unit (executions
  per lane group times per-lane instructions) -- added to the compute leg at the `Tile_mma`
  contexts' fill. Unset, the score is bit-identical. Shared gathers, `ldmatrix` and whole-fragment
  loads (wmma, `simdgroup_load`, rocWMMA) are never priced, so the term exists only on CUDA's
  inline-PTX arms. HIP and Metal ship no constants.
- **Matrix tile reuse** (gh-ocannl-1663). With a matrix rate, fill and reuse,
  `Cost_model.ranking_mma_terms` prices the larger of accepted operations and 32 times
  the kernel's requested global read bytes, both at the matrix contexts' fill. The
  reference 32x32 fp8 tile gets 32 operations per input byte. A 16-row tile reads
  more per operation and f16 doubles the input bytes. The proxy includes companion
  reads. Scalar copy, shared-load and barrier terms skip matrix kernels. At fp8mm on
  rog the 32-row staged tile now beats the 16-row one despite 0.696 vs 0.928 fill.
  Plain and swizzled still tie on price and the load tie-break can miss the faster twin.
- Fit `benchmarks/gh1442_agreement.py --fit-mma` over fp8mm (8192x32x4096,
  `gh1253_cells.sh`) and b8 QKV (8x128x8x32x256, change both `bench_rank_site`
  projection inputs to half). Use each timing cell's transaction-enabled listing and
  seeding census. Pool leaves before taking the geometric mean of filled work over time
  for zero gathers, then of gathers over positive time residuals at that pooled rate.
  On rog-nv's RTX 5070 Ti Laptop this gives 1.38e13 and 4.1e10 per second. Only fp8
  contributes positive gather residuals. The f16 scalar anchor now beats the staged
  16x32x32 pick (`model_load_tiebreak`) without changing which leaves are admitted.
  `model_default_tensorize` defaults on and the `reproducible` payload pins it off.
- What the rates do and do not fix, measured (`benchmarks/gh1253_cells.sh`, 2026-10-21, rog CUDA,
  minix HIP unified, tuf HIP discrete). The seeded weight-gradient kernel is predicted within
  0.69-1.35x at b8 and b256 on all three (3-12x too fast at the class peak), and at b1 everywhere
  but tuf, whose small kernels sit on an erratic 0.1-0.4 ms floor; the issue-rate sweep's
  intercept does not capture that floor, so a latency term fitted from it would not either. Two
  orderings it does NOT fix, read off `bench_rank_site` + `benchmarks/gh1442_agreement.py`: among
  scalar sketches of one site the compute leg ties geometries that measure up to 2x apart (an
  occupancy effect no leg models; the argmin was a 2x-slower 16x16x8/4x4 on rog and tuf), and at
  the gh-ocannl-1190 fp8 site every tensorized leaf ties at `peak_flops` while staged leaves ran
  2.3x faster than unstaged and the fastest was the plain 32x32x32 twin, not a swizzled one. The
  operand-load count orders that top pair wrongly, so pricing all of it is not the staging term
  either; pricing its device-gather part is (gh-ocannl-1495, above).

- **Unified HIP after partitioned copies** (gh-ocannl-2351, gh-ocannl-2574).
  On minix-amd-linux (gfx1151, unified memory, wave32), the exclusive calibration at
  `a4e3ec139bca24607b41367fcf53128f9a0283aa` gave 4.164461e12 scalar ops/s over eight
  extents. The same four desktop clients were visible at open and close (gnome-shell,
  Xwayland, mutter-x11-frames and ibus-x11). The largest relative residual was 0.387 (limit 0.10).
  The launch sweep gave 512 threads/MP with residual 0.172. Keep 2.8e12 and 384.
  Issue alone at 4.2e12 left the pair counts below unchanged but changed the compiled
  fp8mm choice.

  Fit only `shared_load_rate` on integrated RDNA wave32. With the transaction rate
  fixed at 1e11, all seven grid points from 10^13.6 through 10^14.2 shared loads/s
  gave identical agreement counts and admitted picks. The rounded log midpoint is
  7.9e13. One step lower lost a decided fp8mm pair against the old rates. One step
  higher lost two correct pairs at each wgrad against the plateau. This weight ranks
  excess loads beyond 4x4 register reuse.
  Leave `fill_lane_width` unset. At this rate 64 lanes beat 32 at qkv b8 (91 vs 88
  median pairs) but lost at b256 (104 vs 113). The transaction group stays wave32.

  Both samples used seven repeats per site with `gh1253_cells.sh hip` in ranking-only
  mode. The table compares old and fitted rates on the same rows, counting model ties
  wrong for pairs separated by more than 10%. Each sample joined 136 candidates.
  For fp8mm use the transaction-enabled listing without charging the term twice.
  The transaction-off listing names seed `8396df18` while the stock cell timed `cdae2b28`.

  | minix-amd-linux, gfx1151 unified HIP, fill_lane_width unset | Fit median | Fit fastest | Holdout median | Holdout fastest |
  |---|---:|---:|---:|---:|
  | wgrad b8 | 5→9/11 | 5→9/11 | 5→9/12 | 5→9/11 |
  | wgrad b256 | 4→10/10 | 4→10/11 | 4→10/10 | 4→10/10 |
  | qkv b8 | 66→88/127 | 66→88/127 | 66→88/128 | 66→88/128 |
  | qkv b256 | 90→113/142 | 88→111/141 | 90→113/142 | 89→110/137 |
  | outproj b8 | 438→455/716 | 441→459/718 | 438→456/719 | 441→459/720 |
  | outproj b256 | 467→490/733 | 469→492/738 | 468→491/734 | 469→492/737 |
  | fp8mm | 5→5/7 | 5→5/7 | 5→5/7 | 5→5/7 |

Both outproj admitted argmins moved from 32x32x16/2x2 to 64x64x8/4x4 bgrid.
This did not change the compiled `auto` choices, so there is no speedup claim.
At qkv b256 the 64x64x8/4x4 bgrid coal-n leaf still ties its 32x32x8/4x4 twin
at 1.533917 ms in the model despite running faster in both samples (median
1.144487 vs 1.421362 ms and 1.161263 vs 1.436592 ms). Neither incurs excess
shared loads. The copy/idle and barrier sweeps found no stable interior half-decade
for every fitted rate. For example, 5e11 B/s copy alone fixed the qkv order but
picked 4.004584 ms instead of 3.737752 ms at wgrad b256 against 1.0112× spread.

- **Metal after partitioned copies** (gh-ocannl-2351, 2026-12-28, mac-studio,
  Apple M4 Max, 40 GPU cores, unified memory, `89346153870283a8dc0955be92ecd5f434449d57`).
  Keep shared load, fill lane width, staged copy, staged idle and barrier pricing
  unset. The widest qualifying plateau improved on stock, but adding
  the fill model's 32-lane simdgroup width lost two median pairs against the
  same shared-load rate with width unset in the outproj b8 holdout. Neither
  the admitted+coalesced argmins nor the compiled `auto` picks changed.

  With fill width 32, the widest stable interior interval was 10^12.3 through
  10^13.5 loads/s. Its rounded log midpoint was frozen before the holdout.
  With width unset, only 10^14.8 through the grid edge at 10^15 passed. The
  grid shows 0.2 decades of that interval and leaves its upper end unknown.
  At 10^15 the term mostly broke ties. Of 143 changes in the printed model
  order on decided fit-median pairs, 141 separated ties and two reversed
  strict orders.

  Every copy rate tried (10^10–10^14 B/s) picked the fp8mm
  default at 9.869 ms over 7.511 ms (spread 1.0073×). Its idle bytes were zero
  throughout, so joint idle pricing could not rescue it. Idle alone lost a
  wgrad b8 pair. Barriers (10^9–10^14 thread-barriers/s) lost at wgrad b256.
  Metal disables untuned sketch seeding. Use `BENCH_PICK=1` for missing
  whole-routine picks at qkv and outproj b256, never a per-segment timing.
  At qkv b256 the 16×32×0 and 32×32×0 simd32 bgrid leaves both scored
  0.858993 ms in the listing. Compiled `auto` chose the slower 32×32×0.
  Their respective medians were 0.536923 and 2.668708 ms in the fit,
  0.573506 and 2.662125 ms in the holdout.

  The separate six-point launch fit gave 2.554649e12 ops/s at 192 threads
  per core (maximum relative residual 0.133). The ranking comparison kept
  the shipped 2.21e12 ops/s and 320 threads per core throughout.

  Run `gh1253_cells.sh metal` with `RANK_ONLY=1 TIME_REPEATS=7` at the seven
  sites below. CPU work overlapped three holdout sites. All seven repeats of
  wgrad b256 and both qkv sites were replaced before reading the holdout.
  Count pairs more than 10% apart on the same admitted timings
  within each sample, with model ties wrong. Each entry gives correct pairs
  for stock → 7.9e12 shared loads/s → that rate with fill width 32, then the
  decided count. At the same rate the 32-lane arm had to hold or improve both
  counts everywhere against the unset width as well as stock.

  | mac-studio M4 Max Metal · fill_lane_width unset → unset → 32 | Fit median | Fit fastest | Holdout median | Holdout fastest |
  |---|---:|---:|---:|---:|
  | wgrad b8 | 47→47→50/71 | 46→46→49/71 | 40→38→41/66 | 43→40→43/67 |
  | wgrad b256 | 22→23→26/31 | 22→23→26/31 | 22→23→26/31 | 23→24→27/32 |
  | qkv b8 | 388→390→399/565 | 393→401→413/583 | 446→444→462/639 | 440→444→463/631 |
  | qkv b256 | 163→181→208/220 | 162→180→207/218 | 163→181→208/218 | 163→181→208/222 |
  | outproj b8 | 801→822→825/1168 | 800→819→824/1181 | 802→819→817/1207 | 804→821→826/1216 |
  | outproj b256 | 326→351→356/457 | 326→349→354/455 | 324→347→354/453 | 326→349→354/458 |
  | fp8mm | 3→1→5/7 | 3→1→5/7 | 3→1→5/7 | 3→1→5/7 |

- **CUDA joint refit after partitioned copies** (gh-ocannl-2574, 2026-12-23, rog-nv RTX 5070
  Ti Laptop, discrete, `346e40179f97216f93bcdd45467026879d954f55`). The eight-point 512²
  fitting sweep gave 8.193e12 ops/s (max relative residual 0.048) with the same 256 threads/SM.
  At 8.2e12 alone outproj b256 loses a pair (198 to 197 of 203). Fit staged bytes, excess
  shared loads and thread-barriers together at 1.6e12, 2.5e12 and 2.5e11 per second.
  The 32-byte transaction term moves only fp8mm here, where 1e12 stays on the best plateau.
  Keep STREAM at 6e11 B/s (604 GB/s measured). These are ranking rates: the scalar sweep
  already includes staging, so adding delivery costs can overpredict absolute kernel time.

  Replay `gh1253_cells.sh cuda` with `RANK_ONLY=1 TIME_REPEATS=7`, wgrad, qkv and outproj
  at b8 and b256 and fp8mm. On the fitting sample, over pairs separated by more than
  10%, the median-time score
  (`gh1600_txn_fit.py`) gains 3 pairs at qkv b8 (110/113), 3 at outproj b8 (389/412) and
  1 at fp8mm (46/50). The other four counts and all seven admitted+coalesced picks hold.
  The fastest-reading check (`gh1442_agreement.py`) gains 3, 3 and 2 respectively. A stable
  pick can still miss the fastest leaf: at outproj b8, 32x32x32 coal-k trails 64x64x32
  coal-k by 9.9% against 0.5% spread. This fails the transaction tool's absolute coalesced
  check even with zero excess transactions. Disabling the rate can also change the anchor
  by removing coalesced candidates. Check the seeded plan before reusing its timing.

**Independent verification** on the same discrete GPU, clean
`1430e693001823f847ea53c36a53f150d468872a`, with the fitted rates frozen. The sweep
gave 8.311e12 ops/s (max relative residual 0.041) and 256 threads/SM (0.194).
Each of 107 joined candidates had seven readings. Correctly ordered pairs below use
the same timings for master, issue alone and the joint fit, in that order. Ties lose.
Spread is p90/p10 for the fastest admitted candidate, including coalesced leaves.

| Site | Median | Fastest reading | Spread |
|---|---:|---:|---:|
| wgrad b8 | 12 / 12 / 12 of 12 | 12 / 12 / 12 of 12 | 1.006 |
| wgrad b256 | 13 / 13 / 13 of 14 | 13 / 13 / 13 of 14 | 1.008 |
| qkv b8 | 107 / 107 / 110 of 113 | 109 / 109 / 112 of 115 | 1.013 |
| qkv b256 | 73 / 73 / 73 of 74 | 78 / 78 / 78 of 78 | 1.013 |
| outproj b8 | 384 / — / 387 of 411 | 384 / — / 387 of 411 | 1.003 |
| outproj b256 | 197 / 196 / 197 of 202 | 199 / 198 / 199 of 205 | 1.032 |
| fp8mm | 45 / 45 / 46 of 50 | 45 / 45 / 46 of 50 | 1.002 |

Issue alone changes the outproj b8 seed. Excluding the incumbent from all three
arms gives 361 / 361 / 363 of 385 for both statistics. The joint fit preserves all
seven admitted+coalesced picks and compiled `auto` decisions. Both master
and the joint fit fail the absolute coalesced check at outproj b8
(10.1% behind the fastest against 0.3% spread) and, unexpectedly,
b256 (3.6% against 3.2%). At b256 both choose 64x64x64 coal-k over 64x64x32.
Keep transaction pricing on for agreement. The driver's `notxn` listing changes
the seed to a non-coalesced leaf before rescoring, so its seeded score can describe
a different plan from the timed incumbent.

All three exclusive runs passed `check-box.sh --box rog-nv-linux --generated-inputs`
(READY, 9 items). The ranking runs exited 1 on the absolute checks above.

| Sample | Request | Record |
|---|---|---|
| Fit, calibration | `wave-20261222p-ocannl-t2574-rog-nv-linux-1` | `/home/lukstafi/wave-scratch/wave-20261222p-ocannl/t2574/runs/calibration-1` |
| Fit, ranking | `wave-20261222p-ocannl-t2574-rog-nv-linux-2` | `/home/lukstafi/wave-scratch/wave-20261222p-ocannl/t2574/runs/ranking-1` |
| Verification | `wave-20261222p-ocannl-t2574-rog-nv-linux-6` | `/home/lukstafi/wave-scratch/wave-20261222p-ocannl/t2574/runs/acceptance-1` |

## Launch, layout and occupancy terms

- **The score prices how a scalar blocktile's work is LAUNCHED, not how it is laid out**
  (gh-ocannl-1278, gh-ocannl-1479). Before the launch fill every scalar leaf of a site scored the
  same compute leg: a plain leaf (batch loops serial in the kernel) tied its `bgrid` twin and
  measured 3-36x slower at gpt2_mini's q/k/v and out projections (b8/b256, rog CUDA, minix HIP
  unified). Now `Cost_model.launch_contexts` attributes each op-carrying statement's work (the
  `analyze` census, one walk) to its `B` blocks (enclosing `Grid` loops) of `T` threads (enclosing
  `Workgroup` loops), and the scalar part is priced at the issue rate times
  `min 1 (B·min(T,t)/(P·t))` per context, summed. Keep it per context: a kernel-wide
  `launch_dims` reading lets a wide zero nest make a one-block contraction look full
  (`cost_model_fill` pins that). Tile-MMA work takes its `Tile_mma` contexts' fill too (unfilled, a plain tensorized leaf tied its `bgrid` twin on Metal and was the gate-0 pick, measured 12x slower). `P` is
  the queried multiprocessor count, `t` a FITTED saturating thread count (not residency:
  normalizing 512²'s 16K threads by rog's 107K resident threads would put the issue rate above the
  class ceiling); `tools/calibrate_issue_rate.exe`'s launch sweep fits `t` with the full-fill rate
  on pinned geometries at two block widths (the seeding's size-dependent choice would mix rates).
  Metal publishes no core count: the backend reads the IORegistry's `gpu-core-count` by the
  device's registry ID (an IOKit stub, gh-ocannl-1638; a non-AGX GPU, as in a paravirtual VM, has
  none and so no fill), and the Apple-silicon class ships `t` WITH its jointly fitted issue rate
  (one calibration: a fill under the unmeasured rate's `peak_flops` stand-in would not be the
  fill that was fitted). Fit per geometry
  (a wider tile runs at its own rate) and drop latency-starved points (below 1/8 of the geometry's
  best throughput): fitted on all points, rog's `t` came out 512, a 16K-thread launch read as 70%
  full, and the performance-profile pick at outproj b8 moved off the anchor to a 2x2 leaf measured
  5% slower (a 4x4 register tile's ILP is not threads). Measured 2026-10-25 (`ffeac5f8`): t=256 on
  rog (46 SMs), 384 on minix (20 CUs); the 512² calibration kernel is full on both, so the issue
  rates stand; agreement 33-56% -> 52-79% at the batched cells; picks under seeding unchanged;
  later (gh-ocannl-1638) t=320 on the M4 Max (40 cores, `20d048c3`) and t=512 on tuf (HIP
  DISCRETE, 16 multiprocessors as reported, `03369cfe`, residual 0.164; agreement 30-52% -> 63-79%
  at the batched cells, gate-0 picks a bgrid leaf, 0.46-0.59x of the untuned default's time);
  gate-0 picks a bgrid leaf, 2.9-37x faster than the plain one it picked before. What the fill does
  NOT do: order the 64x64 vs 32x32 bgrid geometries at outproj b8 (64 blocks of 256 threads fill
  64/70 under the cap, while the 64-block leaf measured fastest: its tile reuse is not a
  compute-leg effect), nor the deep-K coalesced leaves (below). Trap for tests: the fill made the
  `auto` gate's picks DEVICE-dependent (every CUDA and HIP class now ships fill constants, each its
  own), so a small test workload the gate seeded before
  may now seed nothing, or leave a site to the reduction sink, on one box only. A test whose claim
  needs the rule to seed a site pins `gpu_default_sketch_min_reduction` to a threshold for that
  call (`autotune_staffed_fine`, `seeded_narrow_storage`'s model leg; gh-ocannl-1599's triage);
  its PR's CUDA leg before the fill landed proves nothing after. A test that runs `auto` on
  purpose asserts the seeding unskipped, so a declining device fails it (`model_seeded_anchor`);
  one whose claim is about something else pins the seeded plan off (`memory_budget_planner`'s
  parity, gh-ocannl-1641). On `gpt2_mini_train` (b1_s128, b8, b256) the fill flips nothing: the
  untuned census is identical with and without it on rog and minix, and equal to tuf's. The
  `autotune_log` line `seeded_default: gate ...` names the gate and fill that decided a census.
- **Coalesced layouts, transactions and occupancy (gh-ocannl-1600).** "Coalesced" in the tuner's
  sense (`coal-n`, `coal-k`, `Sched.Coalesce`) MERGES LOOPS; it does not change which lanes read
  contiguous memory. At every gh-1479 cell a coalesced leaf measured as its uncoalesced twin
  (rog qkv b8 `32x32x8/4x4 bgrid` 0.0534 vs `coal-n` 0.0537 ms) with equal transaction counts;
  its wins come from geometry merging makes reachable -- the 64-wide `coal-n` tile at qkv, deep
  K tiles (32-256) at outproj. The slow coal-k argmins came from the compute leg being 0.5-0.8%
  LOWER for deeper K (fewer K steps' overhead counted) while physically deeper K was 1.2-3.6x
  slower. Two terms, both Untimed and unset-means-unchanged: `Cost_model.memory_transactions`
  (excess 32-byte sectors per lane group over the compact count, priced at `transaction_rate`
  in the compute leg; a lane's innermost serial run within 8 KiB is ONE footprint -- counted per
  instruction, the 4x4 register tiles' 16-byte lane strides and the staging copies' row walks
  looked uncoalesced and flipped outproj's admitted argmin to a slower 32x32 leaf), and the
  occupancy factor (`Cost_model.occupancy`: theoretical occupancy from
  `workgroup_bytes_per_multiprocessor`, the compute leg over it). `model_default` ranks the
  coalesced menu (inside `model_family_search`, after the tree, strict improvement only) only
  where the transaction rate resolves beside a geometry term: the occupancy capacity, or the
  staged-copy rate (below). HIP RDNA ships the physical 131072 (LDS per WGP; HIP counts WGPs) and
  the coalesced argmin at minix outproj b8/b256 is the fastest leaf (`64x64x32 coal-k`, 1.41x
  faster than the uncoalesced pick); CUDA ships no capacity: physical 100 KiB leaves `64x64x32
  coal-k` 1.21-1.23x slow, with or without the copy term. Once the per-lane run is one
  footprint, qkv and outproj carry no excess at all; only the weight gradient's transposed
  operand does (rates fitted there: CUDA 1e12, HIP 1e11, `benchmarks/gh1600_txn_fit.py`, which
  re-scores per kernel from `bench_rank_site`'s `rank-site: kernels` lines -- the routine's summed
  legs cannot rebuild a multi-kernel score). Their scalar leaves are numerics-preserving
  (`coalesce_numerics`), so admission is a score question only; `model_explain`'s coalesced rows
  judge each leaf by its uncoalesced form. The count is per LAUNCH BLOCK, its lane groups
  together (gh-ocannl-1600 after gh-ocannl-1661): the partitioned staging copy puts `.x` on rows
  and `.y` along them, so each warp of an 8x8 block reads half of eight sectors whose other halves
  its sibling warp reads. Counted per lane group, that was 2.6e5 excess sectors on every staged
  8x8-thread tile at qkv/outproj and none on 16-thread tiles, and at any rate the argmin moved to
  `16x16x8/4x4 bgrid`, 1.8-2.6x slower (tuf, discrete RX 7700S, `ecb13bb8`). Block-level, no
  candidate at the gh-1479 cells carries excess (wgrad's transposed operand included), so the
  fitted rates are inert there.
- **The staged-copy term orders a site's block tiles; the k-step count does not (gh-ocannl-1821).**
  After gh-ocannl-1661 the compute leg was flat across the staged blocktile leaves (`c=1.263` ms
  for every fill-1 leaf at rog's outproj b256) while they measured 1.3-2x apart by BLOCK tile: 64x64
  0.50-0.61 ms, 32x32 0.66-0.74, 16x16/2x2 1.10-1.31. Within one block tile the k-block depth
  barely moves the time and not monotonically (16x16/2x2: BK8 fastest), and a within-cell
  regression over the five cells' staged leaves (rog M1, `b36a8d66`; `benchmarks/gh1821_geometry_fit.py
  --regress`) gives log k-steps R^2 0.007 and a zero coefficient beside the others, against 0.71
  for the copy volume per FMA `(BM+BN)/(BM*BN)`; a per-step cost, however small, picks 2x2 leaves
  1.27-1.37x slow at b8. The memory leg's cache term already counted that volume -- `max` hid it
  under the too-high compute leg. So `Cost_model.operand_census`'s `oc_staged` counts the bytes the operand
  staging copies write into workgroup memory (a `Set` into a non-fragment workgroup-shared node
  from a plain read; an `i < c` partition guard on a loop index counts what it admits, since
  gh-1661's restrict fallback guards half the rows of threads), priced at `staged_copy_rate` in
  the compute leg. Three traps: (1) the b8 cells reverse the order (64 blocks of a 64-wide tile over
  46 SMs leave 18 SMs doing two blocks), so the rate also switches on the launch TAIL in
  `context_fill` (`~tail`: `(B/P) * u(n) / n`, `n = ceil(B/P)`) -- and the tail alone, without
  the copy term, picks 16-thread tiles 3-4x slow: they are one calibration; (2) tensorized
  (`Tile_mma`) kernels are excluded, `mma_rate` already prices their staging; (3) the `auto`
  seeding gate prices direct global operand reads at the same rate (gh-ocannl-2279), using
  raw per-thread source bytes filled in their own launch context. The copy-only score stopped seeding
  `model_seeded_anchor`'s two-matmul chain on CUDA; its CUDA claim pins both seeds now
  (gh-ocannl-2306).
  The leaf ranker still uses the staged volume from the fit. CUDA ships 1.6e12 B/s
  (gh-ocannl-2574). At M1 any of 5e11-8e12 gave the fastest leaf at outproj and qkv b256
  and an uncoalesced leaf at b8. On discrete RDNA wave32 HIP (tuf, RX 7700S,
  2026-11-27 exclusive 5-rep window; gh-ocannl-2280), `Cost_model.operand_census`
  also reports `oc_idle`: the
  bytes refused by `Workgroup` `i < c` partition guards enclosing staged copies (`Serial` and `Grid`
  guards shrink both admitted and workgroup counts and emit 0 idle bytes). In `64x64x8/4x4`,
  `if (ty < 8)` / `if (tx < 8)` leaves half the block idle across `__syncthreads()`, so `64x64x8`
  trails `32x32x8` on every discrete-HIP cell (1.29x at wgrad b8 with 0 VGPR spills; 2.55x at
  outproj b8 and 2.88x vs `32x32x8` / 4.51x vs fastest at uncoalesced outproj b256 where hiprtc
  additionally spills 110 VGPRs). Discrete RDNA wave32 HIP
  ships `transaction_rate = 1e11`, `workgroup_bytes_per_multiprocessor = 131072` (physical LDS/WGP),
  `staged_copy_rate = 5e11`, and `staged_idle_rate = 3e11` (leaf-ranking only, unset in the auto
  seeding gate; CUDA and unified HIP keep `staged_idle_rate = None`, and unified HIP keeps
  `staged_copy_rate = None`), putting `outproj` b8/b256 argmin at `64x64x32/4x4 bgrid coal-k`
  (1.001x/1.000x of fastest; model pick 0.56x/0.20x of seeded). BK order within one block tile is
  modeled by `oc_barriers` / `barrier_rate` (below, gh-ocannl-2516); the register-tile and
  sub-warp gaps at one block tile are gh-ocannl-2262's terms (below). Re-fit with
  `gh1600_txn_fit.py --staged-rate sweep --listed-staged-rate L [--idle-rate sweep --listed-idle-rate I]`
  on listings carrying `stg=` and `idl=`, judged against the cell's `nostg` arm (`gh1253_cells.sh`,
  which also emits `noidl`).
- **Explicit workgroup-barrier term and model-ordered untuned seeding (gh-ocannl-2516).**
  `Cost_model.operand_census` also counts explicit `Workgroup_barrier` executions (`oc_barriers`),
  skipping dead loops and `Tile_mma` kernels and weighting each barrier by
  enclosing non-`Workgroup` (`Grid`, `Serial`, `Scan_loop`) trips times launch `block_threads`,
  divided by `context_fill` (`filled`) and priced at `barrier_rate` (`model_barrier_rate`,
  `Untimed`, outside the schedule-cache key). This separates `64x64x8/4x4` from larger-`bk`
  `coal-k` leaves even after lifting the single-axis restriction in
  `Sketch_families.gpu_blocktile_split_wg_x` (giving multi-axis `outproj 64x64x8/4x4` the guard-free
  3D `(8, 2, 16)` workgroup). CUDA ships `barrier_rate = 2.5e11` alongside a shared-memory
  saturation occupancy cap (both steady-state and wave-tail quantization across resident waves) when
  `workgroup_bytes_per_multiprocessor = None` (preventing low-occupancy `32x32x128/4x4` and 2-wave
  `32x32x64/4x4` from beating 1-wave `32x32x32/4x4` at `outproj b8`), and discrete RDNA wave32 HIP
  ships
  `barrier_rate = 2.0e10` (gated on `discrete_rdna_wave32`; unified/mixed HIP and Metal keep `None`).
  `seeded_params` / `seeded_segment_judgment` (autotune.ml) rank eligible `seeded_geometries`
  (plus numerics-preserving coalesced scalar blocktiles when `model_ranks_coalesced` holds) through
  `segments_ranking` under `Indexing.discarding_symbols`, falling back to `seeded_geometries` order
  on exact ties or unrated limits. Re-fit with `gh1600_txn_fit.py --barrier-rate sweep` on listings
  carrying `bar=` (`gh1253_cells.sh`, which also emits `nobar` and takes `BARRIER_RATE`).
- **Compare ranked seeding on one build (gh-ocannl-2335).** `COMPARE_AUTO_GATE=1` in
  `gh1253_cells.sh` runs `auto` and `auto-legacy` at each site. Both select the ranked gate on
  CUDA and HIP. The legacy gate omits the operand-delivery rate and its launch tail, as before
  gh-ocannl-2279. Both leaf rankers keep the shipped rates. The gate selector is the existing
  search-shaping `gpu_default_sketch_min_reduction` key. A pair's join checks both cells' resolved
  configuration, ignoring only that selector and the separate TSV paths. The seeding-census
  plan label identifies a seeded plan's timing row within its arm. A preset joins through the
  tuner's resolved schedule digest because deduplication can leave it timed under another label.
  At `wgrad:1,16,32,32` on rog CUDA, `auto` joined its seeded plan while `auto-legacy` joined the
  configured fission preset. The tuner's serial `baseline` has no timing row on CUDA. The stock
  threshold-32 arms and `nostg` answer different questions about leaf ranking.
- **The launch fill can credit per-thread ILP, but no backend advises a cap (gh-ocannl-1639).**
  `Cost_model.launch_contexts ~is_private` counts each scalar context's independent accumulation
  chains per thread: the distinct private accumulator cells one step of a reduction
  read-modify-writes (the blocktile's unrolled `rm*rn` register tile; a one-accumulator reduction
  is 1). `context_fill` then counts `T*c/L` threads where `c < L = fm_chains`, else `T`. Three
  things to keep: (1) the credit is NORMALIZED, not `T*c` -- `fill_threads` was fitted on 4x4
  tiles (16 chains a thread), so any cap up to 16 leaves every calibration kernel's fill, and with
  it `fill_threads`/`issue_rate`, bitwise; a `T*c` credit at the shipped `t` would call a 16-thread
  4x4 block a full multiprocessor and silently reinterpret `t`; (2) what the census cannot prove
  (no carrier loop, a shared or global accumulator, a guard, updates reading each other,
  elementwise work, copies, transactions, `Tile_mma`) is `None`, the thread-only fill, so the cap
  debits only proven low-ILP reductions; (3) a plain leaf's serial batch loop is outside the
  carrier and never credited (gh-1479's fix stands). The fit (rog, gh-1821's window rows,
  `FILL_CHAINS=L EXPLAIN_ONLY=... gh1253_cells.sh`) moved no pairwise order and no argmin at the
  five gh-1479 cells for any L <= 12, and L = 16 lowered outproj b8's agreement: the only leaves
  the cap moves are the under-filled plain ones, far from every argmin, though it fits their
  2x2/4x4 ratios (mean |log| error 0.54 -> 0.31 at L = 12). So `fill_chains` is `None` on CUDA,
  HIP and Metal; a cap needs a site where an under-filled one-accumulator candidate competes near
  the argmin (a small-batch site against the untuned preset). The `noilp` arm is its reference.
- **Register reuse and sub-warp blocks are one mechanism seen at two thread counts
  (gh-ocannl-2262).** At one block tile, 2x2 and 4x4 register tiles tie in every older term (same
  copies, same work, both saturated), while their measured ratio 2x2/4x4 is 1.16-1.28 at 32x32
  (256 against 64 threads) and 0.50-0.53 at 16x16 (64 against 16) on rog, 1.45-1.86 and 0.74-1.0
  on tuf (discrete). Two terms account for both, and neither alone does (the reuse term alone
  orders rog's 16x16 pair backwards): (1) `Cost_model.operand_census`'s `oc_shared` counts the distinct staged
  cells a thread reads per straight-line body -- a materialized register tile's `rm + rn` a
  k-step; raw reads count two a multiply-add at every tile, so the dedupe is the term -- and the
  compute leg prices only the loads beyond the calibration tile's reuse (`reference_loads_per_op`,
  1/4 cell per scalar op at `calibration_register_tile` 4x4, which
  `Calibrate.default_launch_geometries` reads): `issue_rate` already carries 4x4's loads, so 4x4
  pays nothing and the calibration stays bitwise; (2) `context_fill`'s `~lane_width` counts a
  block's issue in lane groups: saturated, a 16-thread block on 32-lane groups does half a full
  group's work; an unsaturated launch fills as before. Fitted from EXPLAIN_ONLY listings over the
  gh-1821 window rows (rog) and gh-1600's M3 rows (tuf, ecb13bb8) with `gh1600_txn_fit.py
  --shared-rate sweep --pairs`: CUDA 2.5e12 loads/s, HIP discrete wave32 6.3e11 (lane width 32 on
  both), the pairs then 1.24/0.59 (rog) and 1.75/0.88 (tuf). The agreement is flat over a wide
  plateau (rog 1.3e12-3.2e12, tuf 5e11-5e12), so the rate inside it is where the saturated pairs'
  ratios fit best -- an edge of the plateau is fine when it is that minimum. On rog no argmin of the five cells
  moves and agreement rises at every cell; on tuf the outproj argmins leave the plain
  `32x32x16/2x2` leaf (2.3x/3.3x slow, tied with the 4x4 bgrid leaf and first in listing order)
  for `32x32x8/4x4 bgrid`. The copy rate's plateau in that fit included 1e12 (5e11-6.3e12
  at the CUDA rate). At the five timed gh-1479 CUDA sketch/preset pairs, all eight
  combinations of direct deduplication, shared-load pricing at the leaf rate, and lane widths 1
  and 32 gave the same scores. The sketches use the 4x4 calibration tile, both schedules launch
  whole warps, and deduplication saves zero bytes. Seeding won all
  [five pairs](https://github.com/ahrefs/ocannl/issues/2349#issuecomment-6989388436).
  [gh-ocannl-2375](https://github.com/ahrefs/ocannl/issues/2375) held each sketch and preset
  fixed and varied only admission on rog CUDA (RTX 5070 Ti Laptop,
  `cfdb57d0aa926ced817e8f66531bfdcce28827e4`). Shared pricing raised both 2x2 chain sketch
  scores but kept both seeds. Neither timing cleared the spread of two identical preset arms.
  Seven larger FP32 cases computing `D = C *. C` then `D += A * B` did clear that spread.
  Dimensions below are M×N×K.

  Warp fill corrected thread-only fill's two misses at 6144×2×256 and 8192×2×256. The preset
  launches two threads per block. At 4608×2×256 the sketch already won. Charging shared loads
  at 2.5e12 cells/s with thread-only fill lost that win but fixed the reverse shape 2×4608×256.
  Counting the repeated read of C once brought the 1024×1024×3 preset down to a tie with the
  sketch. Strict admission then kept the faster preset. Raw pricing seeded.
  All eight variants seeded slower sketches at 2×4096×256 and 1024×1024×4. Enabling all three
  terms got five of seven right against one for the shipped gate. No combination ordered every
  resolved pair correctly, so admission retains raw direct reads, shared pricing off and
  thread-only fill. These comparisons leave leaf ranking and HIP untested.

- **CUDA preset admission.** [gh-ocannl-3066](https://github.com/ahrefs/ocannl/issues/3066) repeated the
  comparison on the RTX 5070 Ti Laptop at `208fcdf446d922ca1e8cfa7550d9a5a567ae24c0`.
  R raises the rate for raw direct reads on both arms from 1.6e12 to 2.5e12 bytes/s, leaving
  staged copies at 1.6e12. W counts fill in 32-lane warps. **W+R cut misses from nine to two
  without introducing any new miss.** It got all seven original shapes right and missed two
  of the four held-out shapes, down from three. Admission stays unchanged because we required
  agreement with the faster arm on every resolved holdout.

  At K=3 and 4, R brings both square schedules down to the same memory score, so strict
  admission keeps the preset. At K=8 the model gives both 256-thread blocks full occupancy.
  No positive direct-read rate can correct this choice with the other terms fixed.
  The preset's memory floor alone (28.03 µs) exceeds the sketch's entire score (21.08 µs)
  at the shipped rate or higher. Below that rate the sketch stays ahead on both legs. The preset
  starts at 49.89 µs against 11.54 µs on the compute leg and pays for 76,308,480 filled direct
  bytes against 13,565,952, so its compute cost grows faster.

  At 4×4096×256 the preset's filled direct bytes double relative to 2×4096×256 while the
  sketch's stay flat. R scores the preset at 20.84 µs against 12.91 µs. Replaying the recorded
  legs after timing puts the crossover at about 4.286e12 bytes/s. Choosing a rate from this
  row would require fresh held-out shapes.

  All four variants seeded the five gh-1479 cells and both chain products. In two mirrored
  processes per pair, all 12 queued sketch/preset ratios cleared the spread of the identical
  preset controls and its reciprocal in the same direction for every row below and all five
  calibration cells. Neither chain product cleared that test. The table gives median times
  in µs for the same FP32 computation as above, with leaf ranking unchanged. S admits the
  sketch and P keeps the preset. The last four rows were held out.

  | M×N×K | Sketch | Preset | Shipped | R | W | W+R | Faster |
  |---|---:|---:|:---:|:---:|:---:|:---:|:---:|
  | 4608×2×256 | 22.34 | 40.07 | S | P | S | S | S |
  | 6144×2×256 | 27.68 | 52.44 | P | P | S | S | S |
  | 8192×2×256 | 35.20 | 68.95 | P | P | S | S | S |
  | 2×4096×256 | 23.86 | 6.38 | S | P | S | P | P |
  | 2×4608×256 | 27.39 | 5.93 | S | P | S | P | P |
  | 1024×1024×3 | 19.23 | 6.98 | S | P | S | P | P |
  | 1024×1024×4 | 18.70 | 7.80 | S | P | S | P | P |
  | 2×8192×256 | 44.66 | 8.80 | S | P | S | P | P |
  | 4×4096×256 | 24.01 | 8.79 | S | S | S | S | P |
  | 1024×1024×2 | 19.19 | 6.54 | P | P | P | P | P |
  | 1024×1024×8 | 19.26 | 12.21 | S | S | S | S | P |

- **Reading the register-reuse fit (gh-ocannl-2262).** The `kernels` line's `shl=` lists the
  excess whether or not a rate priced it, so one listing re-scores at any rate, but the lane
  width moves the fill and needs a listing per width (`FILL_LANE_WIDTH=W`). Unified RDNA wave32
  HIP uses the shared-load rate alone (gh-ocannl-2351 above). Mixed integrated+discrete
  HIP hosts and Metal keep both terms unset.
  Residuals: rog's 16-thread blocks measure 0.49-0.52 against 0.59 on `outproj`/`qkv`, and
  0.86 on `wgrad_b8`. The per-multiprocessor resident-block cap is NOT the cause (gh-ocannl-2350,
  exclusive rog RTX 5070 Ti sm_120 window, `max_blocks_per_mp = 24`, `max_threads_per_mp = 1536`):
  the verbatim `outproj_b256` `16x16x8/4x4 bgrid` kernel is flat from 24 down to 11 blocks/SM
  (2.099 -> 2.112 ms, +0.6%), slowing only below 8 warps/SM (`fill_threads = 256`), and adding
  physical `max_blocks_per_mp = 24` to `Cost_model.occupancy` fails in every arm
  (`shipped`+thread-cap 0.148, `outproj_b256` 90.3% -> 88.6%, `qkv_b8` 100.0% -> 97.5%;
  `shipped`+warp-cap or `nolane`+thread-cap 0.296, `outproj_b256` -> 89.9%; `nolane`+warp-cap
  0.592, no closure, while mispricing unsaturated 16-thread blocks). The actual gap was
  `Schedule.Stage`'s non-cooperative copy folding (`divide`: `List.last` of unfolded loops
  divisible by `w`): before gh-ocannl-1842, `16x16x8/4x4` (`w = 4`) partitioned `j_t(4)` rather
  than `k_i(8)` across `i_w`, giving 16-row strided reads on `w[N, K]` (`outproj`/`qkv`; coalescing
  only that copy at the same 16 threads and 24-block cap cut runtime 2.099 -> 1.401 ms, 1.50x,
  moving `2x2/4x4` to 0.781) while making `x[K, N]` contiguous on `wgrad_b8` (0.859);
  `memory_transactions` reports 0 excess sectors because contiguous serial-run folding collapses
  each thread's 8 serial `K` reads into one 32-byte sector span, matching the compact baseline and
  hiding the per-instruction coalescing cost. gh-ocannl-1842 resolved the `16x16x8/4x4` gap via
  `+16 B` bank padding and `dense_copy` (gh-ocannl-2552, exclusive rog RTX 5070 Ti sm_120
  re-measurement at `2b22592a` and repeated on the PR head): `outproj_b256` `16x16x8/4x4 bgrid`
  (`wg = 1408 B`, slot 0 unit-stride on `e`) measures 1.237 ms (`2x2/4x4 = 0.810`), `qkv_b256`
  1.229 ms (`2x2/4x4 = 0.813`), and `wgrad_b8` 0.156 ms (`2x2/4x4 = 0.783`); in the same window an
  ABBA control forcing `sk_no_bank_pad = true` (`wg = 1024 B`, non-dense `List.last -> j_t(4)`)
  still runs 1.964 vs 1.291 ms (1.521x slower, `max_diff = 0`), and every weight read across
  unfused, non-MMA whole-routine `outproj_b256`/`qkv_b256` seeds under `rog` and `tuf` limits
  carries a workgroup axis with coefficient 1 on `w`'s minor dimension (`stage_copy_partition`
  Section 6). The plain, under-filled pairs stay gh-ocannl-1639's. The `noshl`/`nolane` arms of
  `gh1253_cells.sh` are the references.
- **Compare a plan and its rivals in ONE kernel decomposition** (gh-ocannl-1477). The ranking score
  sums `max(compute, memory)` per kernel, so a memory-bound kernel run on its own (the seeded plan's
  zero-fill, the default segmentation having no zero fold) is charged in full, while the same writes
  inside a compute-bound kernel (a family leaf keeps its zero nest in its one kernel; the
  per-segment substitution folds zeros) vanish under the max. Against the seeded plan as scored,
  every tied leaf "strictly" won, and `model_default` under seeding (the `performance`/`approximate`
  profiles) shipped the walk's first leaf, a plain one, 2.6-35x slower. Each walk is now anchored at
  the seeded plan's own sketch on the searched program (`Autotune.model_seeded_anchors`: the
  parameters the plan's record says it applied there, applied as a leaf; `model_explain` marks it
  `ex_anchor`), so only a leaf the score separates displaces the plan. Read the record, never the
  gate re-run: under `auto` the ranked judgment of the whole routine (zero nest inside) declined a
  site whose own segment the plan seeded, and a fix pinned at threshold 32 passed every check while
  both profiles still shipped the slow leaves. The launch fill (above) does not displace the anchor: a leaf
  must still rank strictly below it, and the anchor's own sketch is a full-fill `bgrid` leaf, so
  under seeding the fill reorders the leaves the anchor already beats. Counting blocks against
  `seeded_min_blocks` instead would mis-order outproj b8 (its fastest leaf launches 64 blocks).
  `test/operations/model_seeded_anchor` pins the anchor on CUDA and HIP.

## The benchmark suite and its parity policy

- benchmarks/ is the cross-framework parity+timing suite (self-describing safetensors fixtures,
  one-JSON-line runners, loss-trajectory parity gate ~1e-7 fp32 vs pytorch/cpu). The gate
  doubles as a gradient oracle. tinygrad: realize the loss BEFORE `opt.step()` or it recomputes
  from updated weights. The autotune schedule cache persists across processes; compiler changes
  invalidate it by digest.
- A torch row's matmul policy (`regime_settings`, torch's tf32 getters) says nothing about what its
  tensors ARE: a weight cast on load or an autocast context leaves every policy getter unchanged.
  The runner therefore reads `param_dtypes`/`input_dtypes` from the tensors and `autocast` from
  torch's per-device getters INSIDE the step (an autocast entered around the runner is invisible
  from `main`), and `precision_check` fails a row whose label they contradict (gh-ocannl-1208).
  Note that `torch.get_autocast_dtype` answers a default dtype even when autocast is off, so the
  dtype only means something beside `enabled`.
- **Every Metal number recorded before gh-ocannl-693 carries a ~4x accumulator tax and must not be
  compared against one taken after.** Until then a serial reduction at f32 accumulated in the output
  node's global memory, and `volatile_serial_accumulation` shadowed each step's read-modify-write with a
  `device volatile` alias — which defeats every cache and every reassociation, on every unmatched
  contraction, not merely on loss reductions. Localizing the accumulator took gpt2_mini forward on
  Metal (M4 Max, default schedule) from a step p50 of 367.1 ms to 93.9 ms, -74.4%, with the emitted
  fused kernel's volatile shadow count going 124 -> 0 and the batch losses bitwise identical in 7 of
  8 batches (the eighth differs by 5e-7 relative: the qualifier had also been blocking FMA
  contraction). Per segment the win is in the CONTRACTIONS -- lm_head 33.0 -> 6.5 ms, each FFN
  matmul 24.6 -> 5.5 ms, each attention projection 6.2 -> 1.5 ms -- while the cross-entropy loss
  reduction, only 0.21 ms to begin with, moved -5.4%. Two consequences: the published Metal cells in
  `benchmarks/example-report.md` are stale by that factor, and any tuned-vs-default gap measured on
  Metal before this was partly the search buying its way out of the tax (`Privatize` "sidesteps the
  volatile-RMW workaround tax", `autotune.ml`), so those gaps should be expected to shrink.
  gh-ocannl-820 later changed the remaining workaround's form from a volatile accumulator to
  expression-level volatile device reads inside the accumulating loop: on the standalone
  scalar-loss shape the ratio fell from 4.08x to 1.03x while its reproducer matrix stayed green
  row-for-row.
- GPT segment diagnostics follow the fixture's mode (gh-ocannl-1170): `gpt2_mini_train` in
  `bench_gpt_diag` uses `Bench_gpt_model` and `Bench_harness.compile_step`, the same model,
  injected parameters and backprop + SGD as `bench_gpt`. Census/timing in both modes walks the compiled
  `Context.routine.segments`, through the same shipped-IR compilation seam as `dominant_kernel`;
  rebuilding fission from a forward graph omits the very gradient segment the table is for.
  `BENCH_STEPS=1` runs BEFORE `BENCH_SEG_TIMES=1`: isolated backward/SGD runs mutate gradients and
  weights, so controls taken afterwards do not follow the fixture trajectory. Each isolated time
  is the median of its `Bench_retime` timing calls (gh-ocannl-1694; see the next entries), and
  their sum is not step latency. `gh1133_cells.sh`'s `trainseg`
  step appends those tables to `summary` beside the step matrix and refuses an older forward-only
  diagnostic. The driver records per-cell exit statuses; its shared validator excludes forward-only
  and failed/partial cells from the report. A census inventories both compiled host-gated routines
  before any execution; the benchmark-window filter is only for the dominant-kernel column.
  `BENCH_PROMOTE=0` is still a forward-only reconstructed census experiment.

## Attributing step time to kernels

- **An isolated per-kernel time is repeatable but is no attribution of step time** (gh-ocannl-1347).
  At a fixed revision a kernel's isolated min-of-20 repeated within about 1% across processes on
  rog (the protocol before gh-ocannl-1694's medians). What
  moves it between rows and runs is code: per-layer kernels with identical geometry inline
  different-length recomputations of the Virtual residual stream (`l0_ffn_b2.grad` re-derives
  every later layer's layer-norm backward), so 4.4 ms vs 18.5 ms between layers is work, and a
  change between two revisions is a code change. Do not read "same grid, different time" as noise,
  and diff `build_files/` kernels before blaming the instrument. What it does NOT give is a
  kernel's share of the step. The in-step device durations (`gh1133_cells.sh ... kprof`,
  `--cuda-graph-trace=node`: the step replays one CUDA graph, so without it nsys sees no
  segments) sum to the step; read step shares from them only. A shared-box co-tenant can double a
  whole isolated window, since one fits in well under a second; GPU counters (`ncu`)
  need admin on rog. The laptop clock hops between 1.8 and 2.8 GHz under the power cap, so b8
  kernels below 1 ms carry about 10% step-to-step spread, and a per-kernel difference below the
  `SPREAD` it shows is not one.
- **A per-kernel median's own range does not bound another process's** (gh-ocannl-1694). The A/A
  at `53850274` (Metal, mac-studio M4 Max, `gpt2_mini_train`, 178 kernels, three processes of four
  timing calls a kernel): the three medians of a row spread 5.5% at p50, 12.9% at p90 and 29% at
  worst, against a within-process range of 9.2% at p50; 48 of 178 rows spread wider than their
  own typical range, and in only 36 do all three medians sit inside every process's range. The dominant kernel (`l0_ffn_b2.grad`) stayed k138 in all three
  but read 7.33, 8.32 and 8.86 ms, with the third process's whole step 11% slower too. Compare
  kernels across builds through repeated processes, never one table each. The instrument cost
  371-381 s of the cell's 377-386 s (about 2.1 s a kernel; the 21-run protocol cost an estimated
  0.15 s, mostly the compile).
- **The dominant-kernel instrument screens in two stages, then re-times** (gh-ocannl-1763,
  gh-ocannl-1818). Every kernel gets ONE `isolated` timing call (no batch-depth calibration); the
  24 slowest of those readings (`Bench_retime.screen_keep_wide`, no ratio) get one call each under
  the configured `autotune_timing`; the kernels within 2x of the slowest ADMITTED second-stage
  reading, at most 8 (`Bench_retime.rescreen`), are re-timed together at the full call count, so
  the dominant kernel keeps its median and range. Why each piece:
  - One QUEUED call costs ~1.1-1.5 s on CUDA/HIP (calibration probes, then up to 64 ~10 ms
    batches) and ~0.5 s on Metal; an isolated one costs ~0.15 s with the compile. At one queued
    call a kernel, minix's HIP step spent 431-433 s of the 600 s budget on the screen alone.
  - The isolated reading carries a ~40-90 us launch-and-sync round trip that differs between
    kernels, so on a step whose dominant kernel is a few round trips long it does not order the
    top kernels: kprof's all-`isolated` table names a different kernel than queued timing does
    (k248 `wte.grad` vs k198 at `53c2ba0b`), and two kernels of 8 and 7 us queued can read 48 and
    97 us isolated. Hence a wide cap with no ratio in stage one, and the final cap ranked by
    configured-objective readings: the cell's answer stays the queued one. The closing line's
    `isolated reading ranked R of 24` is the margin -- 1 of 24 on every measured backend.
  - A screen reading the admission gate refuses is ranked by its minimum (it only over-states).
    The old rule kept every refused reading as a candidate, outside the cap; isolated Metal
    windows are mostly refused (121-127 of 195 even on a quiet box), and a loaded mac-studio made
    the base re-time 37-46 candidates. Refused second-stage readings do not set the cut while an
    admitted one exists: an `unbatched` CUDA/HIP refusal is a depth-1, round-trip-inclusive time.
  - Measured base `00dc0c42` vs head `b944d18d` (`gpt2_mini_train`, `BENCH_TUNE=0`, two
    processes per arm, exclusive windows): minix HIP (unified, 286 kernels) instrument 465-480 s
    -> 106 s (isolated screen 45.5-45.7 s, re-screen 25.8-25.9 s, re-timing 34.1-34.2 s), cells
    484-499 s -> 111 s, all four naming k207 (0.337 ms; 1.15x over k127, resolved); rog CUDA
    (RTX 5070 Ti, 286 kernels) 354-357 s -> 43.5-43.7 s (12.1-12.2 + 27.1-27.5 + 4.1-4.2 s),
    cells 358-361 s -> 47 s, all four naming k264 `wte.grad wpe.grad` (0.311-0.314 ms, the only
    candidate). On rog the isolated screen is ~0.04 s a kernel and a queued call ~1.1 s.
    mac-studio (a shared correctness slot, head only at the final screen): Metal (195 kernels)
    112-197 s at base -> 18.8-22.9 s, all naming k81; cc (133 kernels) 159-199 s -> 96-123 s,
    all naming k89 `wte.grad`, whose re-timing of one ~400 ms kernel dominates. The isolated
    rank was 1 of 24 everywhere at the final screen. `segments_ms` sums these screening
    estimates in two objectives.
  - `BENCH_KERNEL_TABLE=1` still re-times every kernel on its own (kprof needs them), and the
    two timing modes measure different quantities: never compare a kprof table's dominant kernel
    with a cell's. The record says which (gh-ocannl-1860): `dominant_kernel.timing` is the mode
    the timing calls behind `seg_ms` reported -- a kprof cell, pinned `isolated`, reads
    `isolated` -- and `orchestrate.py` refuses a column or ceiling mixing modes, through
    `bench_output.dominant_kernel_timing`, the field's one reader. Rows from before the field read
    `not recorded`: alone they render, beside a recorded mode they are refused.
- **What separates an isolated time from the in-step one on rog, and what does not**
  (gh-ocannl-1391). Not the buffers: the isolated compile is a child of the step's context and
  links against the step's own buffers (a probe of every kernel of gpt2_mini_train_b256 found
  none fresh and no non-finite input; a node new to a context is zero-filled at link anyway). Not
  state drift: running each kernel 21 times in census order (the protocol then) compounds the
  accumulators later
  kernels read (gradients reach ~1e5), yet restoring every kernel's outputs after its window moved
  no row, including gh-ocannl-1347's 2.3x `gamma_ln2_l1.grad` at its own revision `d90f69c2b`.
  That row belonged to the single-kernel layer-norm parameter gradient that gh-ocannl-1325's split
  retired; since then the same gradient's kernel reads within 10% of in-step (0.98 at `3985d045`,
  1.08 at `d061aeb59`). What remains is the clock: a b256 step runs at the SW power cap (reason
  0x4, ~114 W) and in-step every kernel of >= 0.5 ms runs a common factor slower than its isolated
  minimum (F = 1.064-1.066 in the exclusive A/A, per-step 1.05-1.08); the per-step slowdowns of
  kernels adjacent in time correlate (median 0.84-0.96, random pairs about 0-0.27),
  and re-running the whole step right before each isolated window leaves the factor in place, so
  it is the step's aggregate draw, not a warm-up state. `kernel_attribution.py` prints that factor
  per cell and flags `OWN` only what isolated times the factor still misses (18 b256 kernels, 6.6%
  of the step, `wte.grad` at 0.62 the largest). A row that declines
  to compile alone empties the attribution: a kernel declares only the store entries its code
  touches (`C_syntax.derive_kparams`), because parameter names are disambiguated over the code and
  an untouched entry -- a node whose zero `gpu_elide_covered_zeros` dropped -- otherwise shared
  its name with another (ahrefs/ocannl#1387; `shipped_kernels_alone` pins it).
- **cc attribution: time the fissioned segments single-threaded** (gh-ocannl-1549). A cc step
  whose nests all stay serial coalesces into one kernel, and `BENCH_SEG_TIMES` or
  `BENCH_KERNEL_TABLE` show one row, the step. With nests retyped (the default per-dispatch work
  gate retypes cifar_resnet's convs; lower `OCANNL_CPU_SCHEDULE_MIN_WORK` where a nest stays
  unannotated), run with `OCANNL_CC_PARALLEL_GRID=none`: the step is fissioned, but each Grid loop
  renders serially. The per-segment times are single-threaded and their sum tracks the serial step
  (429 vs 410 ms on the cifar_resnet step), so on cc they are a step attribution.
- **The scalar cc direct-conv forward is latency-bound** (gh-ocannl-1549).
  Lowering leaves `for b,h,w,oc { acc = 0; for ic,kh,kw: acc += x*w; y = acc }` with a scalar
  local accumulator, each conv computed once. Without reassociation clang vectorizes neither the
  reduction nor, behind a 144-576-long body it does not unroll, the `oc` loop: one scalar `fmadd`
  chain per output, 2-3 GMAC/s on M4 Max. A body short enough to unroll fully leaves `oc`
  innermost, and clang then vectorizes it by lane (`fmla.4s`, no reassociation): the stem's
  27-long body and Winograd's 16-long contractions run at 9-12 GMAC/s. The backward nests write
  a different cell on every innermost iteration and vectorize too. On mac-studio, serial
  segments: forward convs 295 of 429 ms (s3c2 alone 75), the whole backward plus SGD 126 ms on
  twice the MACs. In that pre-channel-vector comparison, Winograd ran the forward 5.5x faster
  (276 to 50 ms, with a 2.2x speedup for the step in staging#1355). It cut the multiply count by a
  factor of 2.25 and the cost per multiply by about 4, with transform costs on top. In standalone C
  for the s1c1 nest, `ic` innermost buys 8% (48 to 45 ms). The `oc`-innermost vector accumulator
  ran in 16 ms (3x faster) under the default contraction. It lost under `cc_backend_fp_contract=off`
  because the `[oc,kh,kw,ic]` layout made its loads strided. The
  untuned default now takes that form with the kernel packed channel-minor, which wins under `off`
  too (gh-ocannl-1630; `cpu_preset` in the scheduling note). On a diagnostic mac-studio probe
  (serial, b64, conv-relu-conv forward) it ran 2.7-5x faster under both contraction modes, bitwise
  equal. For the untuned batch-64 cc `cifar_resnet` cell on rog-nv-linux (AVX2), the direct schedule
  with channel vectors ran faster than Winograd. [Channel-vector measurement](scheduling-and-autotune.md#gpu-mapping-and-companion-coverage).
- **HIP in-step attribution: `BACKEND=hip gh1133_cells.sh ... kprof`** (gh-ocannl-1392) traces
  with `rocprofv3 --kernel-trace`, which sees the replayed hipGraph's nodes without a flag, and
  states each cell's memory model (unified on minix's gfx1151, discrete on tuf's gfx1102) from the
  backend's own `integrated` query -- `unified_addressing` reads false on both, so it says nothing
  about the memory model. The boxes' Ubuntu ROCm ships no rocprofv3, and its HSA runtime is built
  without rocprofiler-register, so no rocprofiler-sdk loaded into it sees a kernel (a run under
  `HSA_TOOLS_LIB` exits 0 with no trace). `benchmarks/rocprofv3-install.sh` unpacks AMD's
  profiler plus AMD's HSA runtime alone, rootless; rocprofv3 puts that lib/ on LD_LIBRARY_PATH,
  so the step keeps the system's HIP and hiprtc. AMD's 7.1.0 HSA runtime segfaults in the first
  `hipStreamCreateWithPriority` under Ubuntu's 7.1 HIP (also under AMD's own 7.1 HIP); 7.2.4's
  works. gh-ocannl-1392's first non-exclusive runs read in-step medians summing to 77-108% of the
  training step, 108% on tuf's. That does not reproduce (gh-ocannl-1444): in an exclusive tuf
  window (discrete gfx1102, request `wave-20261021-1444-tuf-amd-linux-1`, 3 repeats) gh-1392's
  own revision `db06f2b6` summed to 23.87-24.16 ms against a traced step p50 of 26.20-26.43 ms
  (91-92%; untraced p50 25.70 ms) and the then-current head to 18.22-18.33 of 20.28-20.35 ms (90%;
  untraced 19.56), with no stamped intervals overlapping and every synced step's device span just
  under its host time -- tracing costs about 2-3% of the step there, as on rog. Quote tuf's
  in-step shares, then. The 108% stays unexplained -- the cell is gone, and it recorded neither
  stamps' composition nor co-tenants; a shared-box co-tenant is the likeliest reading, not a
  finding -- and every kprof cell now prints the composition that would expose it, and the GPU
  co-tenants seen at its start and end (gh-ocannl-1521; `UNREAD` when no probe ran). **minix is the opposite case**: on its unified gfx1151 rocprofv3 stamps
  whole batches of a step's dispatches (up to 128) with one start, with graph capture and without
  (`--ocannl_gpu_graph_capture=false`), so a 16 ms step's segments span 0.4-2.3 ms of trace and
  overlap by 85-97% of their summed durations. The durations themselves hold up -- graph on and
  off sum to 14.95 and 14.87 ms, under the 15.8-16.9 ms step -- so per-kernel times and their sum
  are usable there and positions are not; `kernel_attribution.py` flags such a step `STAMPS`. On
  tuf the inference cell's isolated minima summed to 1.63x their in-step medians in one run (56
  kernels ISO, single kernels 2.7-3.1x off identical twins) and 1.02x in the next (none ISO),
  while the in-step medians moved under 5%: on a shared box an isolated HIP window is as exposed
  to a co-tenant as CUDA's (above).
- **kprof joins across builds by written nodes, not trace names** (gh-ocannl-1444). Repeats of one
  build trace identical `<routine>__seg<j>` names (every repeat pair of staging#1202's,
  staging#1206's and staging#1229's rog traces), but `j` shifts at every segment a change adds or
  merges before it: on gh-ocannl-1413's base/keep tables 223 of 231 joined kernels had moved index.
  `stable_key` keys a kernel on the nodes it writes minus the `<namespace>__n<id>` staging nodes the
  schedule mints (their ids drift with any earlier site's staging); that joined 231 of 235 kernels,
  the four left over being exactly gh-ocannl-1413's score chain. The `amdgpu` sysfs clock reads 0
  MHz at 99% busy on tuf (gfxoff between bursts) and samples only every 250 ms, so its line is a
  coarse reading, not a per-kernel clock.
- That digest covers the compiled result, NOT the diagnostics. When re-measuring a search's
  decline census after changing only an error message or a log line, `rm benchmarks/autotune_cache/*.sexp`
  first — otherwise the second run reports `state=cache-replay`, `timed=0`, `declines=[]` and every
  counter reads zero, which looks exactly like "the problem went away". Fixtures are also not in a
  fresh checkout (`benchmarks/fixtures/*.safetensors` is gitignored and generated), and they are
  only valid while `gen_fixtures.py`, `benchmarks/workloads/` **and the generating numpy** are
  unchanged.

## Measurement sessions and fixtures

- **Take a GPU schedule verdict at the workload's size, never at a test model's.** A probe of
  the `online_softmax` test's seq-7 model saw the whole fused attention backward in one all-serial
  Metal kernel (gh-ocannl-1124 point 1), but that is `gpu_schedule_min_parallel` (64) declining
  a kernel whose largest chain is 32 threads; at gpt2_mini's sizes every nest carries geometry
  (`gpu_serial_lanes` leg 6 pins it at seq 64). The per-kernel table of the step as shipped
  (`BENCH_KERNEL_TABLE=1`) answers the question directly, geometry included. Two more traps from
  the same measurement (`report-gh1002-fused-backward.md`): **the online-softmax forward alone
  saves no training memory** -- the composed backward still reads `P` and writes `dP`/`dS`, so
  only the fused backward (or a raised recompute cap, for the scores and `P`) moves the peak; and
  `--ocannl_build_files_prefix` names a SUBDIRECTORY of `./build_files` -- an absolute path is
  mangled into one name there, not written to.
- **Do not run `gen_fixtures.py` to get past the digest gate.** It is the reflex the refusal
  message used to invite, and it is wrong: regenerating draws a NEW workload from this box's
  numpy, which retires every published number on the old bytes and does nothing for the other
  measuring boxes. If your copies are merely unrecorded, `python3 benchmarks/fixture_digest.py
  --record` pins them as they are (stdlib-only, no venv, and it leaves other origins alone);
  `--check` reports disk against record, and `--check --expect-origin <box>` answers a driver
  pinned to one box's records by its exit status -- never grep the report for the box, since its
  origin field joins every agreeing box (`m4-max,tuf's bytes`). `--check` names each fixture's
  declared boxes with no entry, and `--expect-recorded <box>` fails on any, so confirming a
  newly recorded box needs no `python -c` over `missing_origins`; `--check-names --expect-recorded
  <box>` asks it by NAME, reading no bytes, so any checkout confirms rows for fixtures it does not
  hold (gh-ocannl-1356). Recording a box's COPY of another box's bytes is `--record-matching
  --origin <box> <copies>`, never plain `--record`: it records only bytes equal to an existing
  `content-v1` row and refuses, all or nothing, anything else -- unmatched bytes, a match against a
  `raw-v1` row only, a box's own different row (a new baseline is plain `--record`'s announced
  act and the user's call) and an undeclared origin. Regeneration is a cross-box
  event to be coordinated across every origin in `DIGESTS.txt`'s `# measurement-boxes:` header
  field at once (gh-ocannl-759, gh-ocannl-850). That list is independent of the entry rows, so
  `divergent_origins` and generated reports name a declared box even when its fixture entry is
  absent; deriving the box set from rows would recreate the silence the field exists to remove.
  Rebuilding a fixture that VANISHED is not that regeneration when the rebuild reproduces this
  box's recorded digest: `gen_fixtures.py --out-dir` into scratch (or copy from another tree),
  `fixture_digest.py --check --expect-origin <box>` the candidate, and copy it in only when that
  exits 0 (recipe, the `raw-v1` caveat, and where each box's bytes are kept -- the anchor's
  `fixtures/by-origin/<box>/` -- in `benchmarks/README.md`).
- **A different `raw-v1` row, or a `content-v1` MISMATCH, is not by itself a different numpy
  stream.** What is known per fixture, and how to tell metadata from tensors, is owned by
  `benchmarks/README.md` (the per-box entries bullet under Layout, and the vanished-fixture
  recipe). Before quoting one box's number against another's, compare canonical content, not the
  printed strings: a report's `raw-v1` digest that a migration verified maps to its row's `content-v1` digest in
  `DIGESTS.txt`'s history (gh-ocannl-2004's commit for the four recovered fixtures), and where
  the original files are gone (`gpt2_mini`'s two) the comparison stays unresolved.
- **A measurement session starts with `benchmarks/check-box.sh --box <id> --fixture <name>...`**
  from the checkout it measures in, and measures only on exit 0 (gh-ocannl-1062). Five waves found
  the gap only once a session had begun: a native boot with no venv, fresh worktrees with no
  fixtures, a ROCm torch that passed `is_available()` and segfaulted on its first copy, drivers in
  a new worktree finding no `benchmarks/.venv` beside a perfectly good shared venv. It checks and
  never provisions; its items, repairs and the per-box state table are in `benchmarks/README.md`
  (Measurement boxes), and the sweep runs it per box without letting a gap touch a unit's row.
  The drivers enforce it: every fixture-loading driver takes `--box <id>` and refuses to start on
  a GAP (`benchmarks/box-gate.sh`, `box_gate.py`); `--skip-box-check` is the deliberate partial
  run, and a new driver that loads a fixture without the gate fails `test_orchestrate.py`'s
  inventory.
  Generated-input drivers such as `bench_cuda_select` select `--generated-inputs` in the
  session preflight. It keeps the box roster, device round trip and toolchain checks and
  skips fixture verification. The CUDA value-select recipe is in `benchmarks/README.md`.
- Because of that, no *comparable* cell runs without a Python ML venv -- but the MEASUREMENT path
  does: `bench_mlp --self-test` / `Bench_harness.run_self_test` fabricates a tiny model in memory
  and drives the whole protocol and emitter (gh-ocannl-702), and `test/operations/bench_self_test`
  runs it in CI on `OCANNL_BACKEND`'s backend. Reach for it when changing `measure_and_emit`,
  `Bench_json.result_line` or the step machinery in `Bench_harness`, and when bringing up a new
  backend -- the alternative first signal is a wrong number in a report from a GPU box, days later.
  It sidesteps the fixture contract rather than weakening it: `selftest-tiny` is not a workload,
  its numbers compare to nothing, and the emitted record's `workload`/`variant` say so.

## Benchmark cells and reports

- The `kernel %peak` column scores GPU tensor-core kernels against per-format advisory matrix-unit
  peaks (`reporting_limits.mma_peak_f16`/`_bf16`/`_tf32`/`_fp8`, each with `mma_peak_provenance`,
  overridable via `model_peak_mma_*`; gh-ocannl-1092). Apple Silicon Metal sets
  `mma_uses_scalar_peak = true`, mapping `simdgroup_matrix` kernels to the scalar `peak_flops`
  ceiling (and any `model_peak_flops` override). The emitted format comes from `C_syntax`'s
  `emitted_formats` census on the compiled routine, not from `BENCH_PRECISION`; mixed or
  unconfigured formats fail closed to `no-ceiling`. These five fields are `Reporting`-class
  (`Backend_intf.reporting_limits`, `Autotune.mma_peak_leg`): outside `Limits_key`, sealed in
  `hardware_limits` behind a reader whose alert `mma_peak_leg` waives. Its module
  `Ranking_reporting` carries that same fatal alert for search and untimed choosers alike
  (gh-ocannl-3235).
- A benchmark cell reports what it measured through ONE JSON line, so anything that line cannot
  express is a measurement thrown away (gh-ocannl-676). Non-finite numbers are the whole class:
  OCaml's `%g` spells them `nan`/`inf`, `json.dumps` writes `NaN`, JSON has neither, and
  `orchestrate.py` drops a cell whose line does not parse — so a DIVERGED run, the thing the parity
  gate exists to catch, was reported as a broken runner. All three runners emit `null` there
  (`Bench_json.num`/`fixed`/`nums`, `bench_common.json_safe`) and the orchestrator reads it as the
  DIVERGED verdict. The general trap: `json.loads` accepts `NaN` and `Infinity` (and reads `1e999`
  as infinity), so the Python runners' cells survived while OCANNL's vanished, and the report read
  as an OCANNL runner bug rather than a numerics one — when a sweep loses only one framework's rows,
  suspect the emitter's spelling before the framework. Every Python reader of a runner's result or
  checkpoint line therefore parses it with `benchmarks/strict_json.py`'s `loads`, which refuses all
  three spellings (`NonFinite`, a `ValueError`), so a regressed emitter fails its cell by name instead
  of reaching only the Python consumers. A new reader uses it too — a module a driver runs by path
  finds it beside itself, and a script run under `python3 -I` puts its own directory on `sys.path`
  first (`gh834_session.py`) — and test_orchestrate's inventory scan fails any other `json.loads`
  in the drivers that is not exempted with a reason.
- A shell driver reads that line by PARSING it (stdlib `python3`), never with a `sed`/`grep`
  pattern over its text: a scan from `"arm":"A"` to the first `}` read a nested object placed
  before `best_ms` as an arm that timed nothing, and pinned the runner's field order to suit it --
  and `step_ms` is a `{p10,p50,p90}` object, not a number. For one field,
  `python3 benchmarks/strict_json.py field CELL.out step_ms.p50` (or `tune.shipped`) prints it off
  the parsed last result line and exits 1 naming why there is none; `ShellFieldGrepInventoryTest`
  fails a driver line that greps a quoted JSON key (gh-ocannl-1355). For a whole verdict,
  `benchmarks/gh834_session.py` is the shape; its harness `benchmarks/test-gh834-cells.sh` renders
  `Bench_json`'s own templates, so a renamed field fails there rather than in a box's session.
  A shell driver's result reader -- a summary matrix, a gate, a protocol check -- lives in a module
  the driver runs by path, not in an inline `python3 -` heredoc that a test can reach only by
  extracting it from the script's text (gh-ocannl-1365: `gh612_parity.py`, `gh728_protocol.py`,
  `gh1003_summary.py`): the test imports or runs it directly, and drives the driver's step where it
  needs no device. `gh1133_summary.py` owns reading the numbered cells (`read_cells`), which
  `gh1003_summary.py` shares, so a change to how a result line is read or refused lands once.
  `gh1003_fold_cells.sh OUT CAP summary` over an earlier OUT re-renders its matrix under the fold
  blocks its driver.log recorded -- the one invocation a non-empty OUT is accepted for.
- Every report-writing script in `benchmarks/` -- `orchestrate.py`, the `gh*_cells.py`/`_summary.py`
  drivers, `gpt2_bucket.py`, `kernel_attribution.py`, and the shell drivers' inline Python --
  writes each Markdown table row through `benchmarks/display_safe.py`'s `table_row`/`table_lines`,
  which refuse (`UnsafeTableRow`) a cell holding a raw `|` or line break when the row is rendered,
  and each run-log line naming an outside value through `log_line`/`log_lines`, which refuse
  (`UnsafeLogLine`) a raw line break (gh-ocannl-1355). A string the operator or the environment
  supplies -- a fixture's file name, a cache path, a knob value, a driver's label or treatment
  argument -- reaches a cell or a line through `display_value` (`code_span` inside backticks),
  which escapes exactly what the builders refuse; the records keep the raw value. Text a runner or
  the host printed and the script's own regex matched (a census, a kernel's writes, a CPU name)
  stays raw: the render-time refusal is its guard, and quoting it would only make every report
  noisier. `TableRowTest` scans every shipped `*.py` and every `*.sh` heredoc fed to `python3` for a
  row literal (`| ...`, `|---`, `| ---`) written outside the builders, so a new table cannot bypass
  them. orchestrate's `!!!` lines print inside a cell's failure handling, where a refusal would
  lose the sweep, and stay unchecked; the end-of-run RUNNER FAILURES lines check the same notes.

- Before its later stages a cell CHECKPOINTS what it completed (gh-ocannl-1209):
  `measure_and_emit` writes a `bench: checkpoint {...}` line to stderr, flushed, after every
  parity step and again after the timed steps, before the dominant-kernel instrument -- which
  compiles and times every shipped kernel alone and can outlast the workload (a TUF
  `gpt2_mini_train_s1024` cell lost six finite losses to a 90 s cap expiring inside it). The
  instrument's own wall-clock budget, `BENCH_DOMINANT_KERNEL_BUDGET_S`, bounds that stage: past it
  the column is `no-kernel` and the cell keeps its result (gh-ocannl-1260,
  `Bench_harness.with_deadline`); the checkpoint covers a cap shorter than the budget. A
  checkpoint carries the losses so far, stage statuses, the step count and the cell's identity, and
  NO timing: its `result` stage is always `pending` and `accepted` is `false`. `orchestrate.run_cell`
  folds the last one into a failed cell's note and hands it to `on_checkpoint`;
  `orchestrate.run_cell_kept` returns it beside the note, and `orchestrate.failure_record` is the
  one record every sweep driver writes of a failed cell (gh-ocannl-1234: orchestrate's
  `partial-failures.jsonl`, gh1181's `failures.jsonl`, gh675's failed passes in `records.jsonl`,
  and gh1002's `failures.jsonl`, which reads the checkpoint off the cell's own `.err`). It keeps
  the losses -- beside the failure, never among the rows -- with the dispatched `regime`, the
  inherited OCANNL_* environment, and under `provenance` the fixture stamp, the source revision
  and the runner binary's sha256, since the checkpoint names its fixture and runner only by paths
  a later sweep reuses. An interrupted cell's checkpoint is recorded before the cancellation
  propagates.
  The report's "Runner failures" table shows those saved losses' drift from the reference beside
  the envelope the cell would have been gated at (`saved_loss_parity`) -- a DIAGNOSTIC of whether
  the work before the failure was on course, worded outside the parity column's vocabulary; the
  cell still fails the sweep. The envelope's regime comes from the checkpoint's own `profile`
  (the one its process resolved, as on the result line), not from what the sweep threads down
  from the dispatch site: a forgotten argument there used to fall back to the exact envelope. The
  `partial-failures.jsonl` record carries the dispatched `regime` beside it, and the diagnostic
  names a disagreement between the two. A profile name cannot show an ambient knob with no profile
  behind it (`OCANNL_TF32_MATMULS` on an exact cell reads `profile: null`), so the checkpoint also
  carries the result line's `regime_knobs`, and the diagnostic names a knob outside the envelope's
  regime in `regime_knob_leaks`' words, a declared `--cell-flag` excepted (gh-ocannl-1297).
  Do not give the line a `{` prefix or move it to stdout: drivers take a cell's result from the
  last `{`-line of its combined output, and the checkpoint must never be one.

## Wedged cells and process groups

- A benchmark cell can WEDGE, and a wedged cell is a failure rather than a slow one
  (gh-ocannl-760). tinygrad's parallel beam search deadlocks intermittently — its candidate-compile
  pool is `spawn`-based with `maxtasksperchild`, and a worker lost between `imap_unordered` chunks
  leaves the parent in `futex_do_wait` forever, at ~1% CPU with the GPU idle, on searches that take
  under two minutes in their other repeats. Seen on both the CUDA and the HIP box; the root cause is
  upstream and unchased. It remains in tinygrad 0.14.0: on minix, one of five cold-cache
  `gpt2_mini` BEAM=2 repeats exceeded a 300 s cap against three healthy 37–51 s searches (the
  fifth completed after 157 s). Therefore `orchestrate.py` defaults `--beam-parallel` to `0` on
  every measurement box — the only setting that removes the spawn pool — while an explicit
  positive value opts back into the pool with the cap as backstop (gh-ocannl-843).
  `cell_group.py` gives benchmark cells in `orchestrate.py` (whose `run_cell` gh675 and gh1181
  run theirs through), `gh998_cells.py` and `gh1002_cells.py` (and the latter's preflight Dune
  build, which forks compilers; gh-ocannl-1200) one shared group/job, TERM-to-KILL,
  output-preserving reap discipline — the drivers start no other child but short `git`/`ps`/`sysctl`
  probes (`test_sweep_drivers_have_no_unmanaged_spawn_site`, over every `benchmarks/*.py` that
  imports `cell_group` directly or through another script, so a new driver is scanned unlisted);
  `orchestrate.py` puts cells under `--cell-timeout` (default 1800 s) and kills the GROUP on expiry:
  the pool workers hold the cell's
  stdout pipe, so killing the direct child alone moves the hang into the sweep's own
  `communicate()` — the trap to remember whenever a runner is bounded from outside. Two facts
  outlive the fix: `timeout(1)` cannot be the mechanism here (uutils' `-k` misses the process
  group), and a search killed midway leaves tinygrad's single `cache.db` partial, so the next run
  over it reports a `searched` verdict nobody wrote — the kill renames it aside (with the sqlite
  sidecars UNDER the quarantined name, since `<database>-wal` is the only place sqlite looks for
  them), and any hand-killed wedge must have the same done to it before its retry means anything.
  OCANNL's `autotune_cache/` is not torn by a kill — `Utils.Atomic_file` commits entries by rename —
  but a retry over it is still not a from-scratch search: the finished arms replay and the rest are
  searched, and a pass reports SEARCHED whenever ANY arm searched, so the mixed retry's compile cost
  wears a from-scratch label. Wipe it before quoting a search timing.

- Serial BEAM can also stall. The November 2026 tagline window on rog left a CUDA BEAM=2 cell
  with an empty log at the cap, with successful cold searches taking up to 334 s
  (`benchmarks/report-tagline-gpt2-20261120.md`). The tagline driver bounds the loss with the
  arm cap documented in `benchmarks/README.md` (gh-ocannl-2431).

- A direct TERM to a gh1002 cell's group does not reach the driver, which owns a separate
  session (`gh1002_cells.run_in_own_group`; gh-ocannl-2001). After the cell exits its wait returns;
  cleanup has two grace phases, a final reap and group observations, with no wait on the cell's
  original timeout or cancellation signal. This is not a wall-clock bound on scheduling or the
  process census. The rare 10 s test timeout did not reproduce in 200 repetitions beside eight
  busy CPU workers on minix-amd-linux. Keep its response deadline: `communicate_direct_term` in
  `benchmarks/test/test_cell_group.py` snapshots the marker and cell liveness on expiry, requests
  a SIGUSR1 Python stack on driver stderr, then kills/reaps the driver; its extra diagnostic
  second cannot turn the failed deadline into a pass. A deliberately waiting driver pins this
  evidence; removing its traceback handler fails the pin.

- Killing a runner from outside: the escalation to SIGKILL is owed to the process GROUP, never to
  the child's pipes (`cell_group.terminate`; gh-ocannl-842 unified the two hand-written versions
  in `gh675_cells.py` and `orchestrate.py`). A descendant that ignores SIGTERM but does not hold the
  cell's stdout lets `communicate` return promptly, so a kill path that escalates only when its
  read blocks skips the SIGKILL exactly where it was needed — and the survivor keeps the GPU while
  the sweep stamps every later cell valid. The reverse trap is in the same function: a descendant
  that DOES hold the pipe makes the parent's read the new hang. Both are answered by
  `os.killpg(pgid, 0)` polled while reaping, and by carrying the pgid rather than looking it up
  after the leader is gone. The escalation must also be spelled as a boolean rather than a signal
  number if the code runs on Windows: `signal.SIGKILL` does not exist there, so a
  "SIGKILL if posix else SIGTERM" argument silently picks the CTRL_BREAK branch again instead of
  a Windows Job Object. The child is born suspended, assigned to a kill-on-close Job, and only
  then resumed; the Job retains descendants after their leader exits and supplies the active
  process count that `taskkill /F /T` could not. And `start_new_session` cuts both ways — it is
  what lets a cap reach the
  descendants, and it is why a SIGTERM to the DRIVER no longer reaches them, so a driver that
  spawns cells this way owes itself a SIGTERM handler that takes the running cell with it.

- On Linux, the shared `cells.py` driver turns launcher death into SIGTERM. Inherited
  ignored SIGHUP keeps a detached launch, such as `nohup`, independent of its launcher. To close
  the early-exit race before Python registers cancellation, launchers carry their identity through
  driver startup (gh-ocannl-2521): `cell_group.launch_driver` / `launcher_handoff` passes an
  inherited process pidfd in `BENCH_LAUNCHER_FD` (or `<pid>:<starttime>` in `BENCH_LAUNCHER_ID`
  when pidfds are unavailable), and `benchmarks/launcher-identity.sh` passes `BENCH_LAUNCHER_ID`
  from shell drivers. On Linux, failure to capture a launcher handoff refuses to launch rather
  than silently falling back to the live parent PID. Malformed or uninherited handoff variables
  fail closed with `ValueError`. An explicit `BENCH_LAUNCHER_ID` always watches the launcher
  process (falling back to the polling process-identity guard rather than `PR_SET_PDEATHSIG` when
  pidfds are unavailable), and guard pidfds are relocated above stdio slots before spawning the
  monitor. When neither variable is set, an attached driver falls back to watching its live direct
  parent with a pidfd (or `PR_SET_PDEATHSIG` on kernels without pidfds). The cell guard keeps the
  inherited fleet slot and inhibitor alive after a driver SIGKILL until the cell group is observed
  gone (gh-ocannl-2497). The child registers before exec so driver death during spawn is covered.
  Processes that leave the managed group, loss of the guard itself and kernel waits SIGKILL
  cannot complete require operator recovery.

- A shell driver's `driver.log` is evidence only if it is complete when the driver returns, and
  `exec > >(tee -a "$out/driver.log")` does not give that: nothing waits for the `tee`, and Bash
  3.2 has no pid to wait for (gh-ocannl-3169). Source `benchmarks/driver-log.sh`: the log is
  written synchronously and replayed on exit, and `driver_relay` forwards a signal to the running
  cell and waits for its last words. What the driver prints from `driver_log` on reaches
  the caller's stdout only at the end, so follow a live run with `tail -f OUT/driver.log`. The
  helper keeps that stdout on a free descriptor: an inherited one may be a fleet slot's lock, which
  a fixed `exec 3>&1` would take from every cell (gh-ocannl-3184). A driver with traps of its own
  takes that part alone, `driver_redirect`.

- Two traps in that handler, both paid for in gh-ocannl-760's review. A cancellation must be
  DEFERRED across the spawn and across the kill — between `_execute_child` and `Popen` returning
  there is no name for the new process, and a signal raised inside an `except` clause that is
  doing the killing cannot be caught by a sibling `except BaseException`, so the escalation stops
  halfway — but deferring must not be spelled `pthread_sigmask`: the mask is INHERITED across
  fork/exec, so every child starts with SIGTERM blocked, its graceful phase does nothing, and
  every kill costs the full grace before SIGKILL (measured here: 1.0 s → 11.5 s per killed cell).
  Deliver a held cancellation from the deferral's `finally`, not after it: the latter is skipped
  when cleanup is already unwinding with another exception, leaving SIGTERM pending until a later
  child or forever when this was the last one (gh-ocannl-842).
  Defer with a flag the handler checks, and re-raise on the way out. The other one is about what
  a survivor means: a cell that ran to completion while something it spawned outlived SIGKILL is
  a FAILED cell, not a successful one with a warning — the survivor holds the device, so the
  row's own timing and every later row of that run were measured against it.

- A detached Windows supervisor can give even a trivial Python cell a live `conhost.exe` after
  the Python leader exits (gh-ocannl-974). The Job accounting is correct: killing that member
  means `on_incomplete(killed=True)`. A test requiring an ordinary exit with no remaining member
  must suppress its console with `DETACHED_PROCESS`, as `test_orchestrate.py` does; changing the
  production observer or adding a settling sleep would change the cleanup policy to fit a fixture.

## Correctness guards for kernel benches

- A `bin/` bench's correctness guard is a position-weighted checksum of the WHOLE output, and its
  position dependence is the whole of it: a residue of the FLATTENED offset `t = i*n + j` loses its
  row dependence exactly when the modulus divides the row stride, so `1 + (t mod 251)` gives every
  row the identical weight at n = 251, 502, 753 — a row permutation, which is what a misplaced edge
  peel produces, then leaves the checksum unchanged while the interior spot cell is blind to other
  rows at the same time. The same collapse hits operand data drawn as `(t mod p)`: at `p | stride`
  every row is identical and a schedule substituting the wrong row computes the right answer. Key on
  the (row, column) PAIR through `Bench_checksum` (`bin/bench_checksum.ml`, gh-ocannl-711) — shared
  by `schedule_bench` and `narrow_gebp_bench` precisely because the fixed copy and the degenerate one
  had sat one file apart. Keep the weights capped below 256 so the products of exact-in-binary
  operands stay exact in the accumulator and variants summing in different orders compare BITWISE;
  and keep the checksum outside the timed region. But do not let the checksum be the ASSERTION: it is
  a linear functional of the output, so a row swap survives it whenever the value difference is
  orthogonal to the weight difference — by the weights colliding (a capped weight puts a row's
  weight vector in `cap ^ row_stride` values, so at stride 2 rows 9 and 363 share one) or by plain
  cancellation (at n = 2 the generated rows 355 and 2891 cancel in BOTH streams). No
  bounded-weight scalar escapes that class, and more streams only shrink it. What decides is
  `Bench_checksum.first_difference`, an elementwise comparison against the first variant to
  complete; the checksum is what the line PRINTS, a fingerprint for reading a table and comparing
  runs. Make that reference the UNSCHEDULED computation rather than "whichever variant ran first":
  the two coincide while the naive leg runs and diverge exactly where it matters — under
  `schedule_bench`'s `naive_repeats = 0` the naive leg is skipped, and the first scheduled variant
  would then be labelled the oracle without anything having validated it. Skipping an expensive
  reference TIMING should cost the timing only; materialize the oracle with one untimed run. And
  make a failed comparison EXIT NONZERO once every variant has been reported: a guard that only
  prints leaves an automated run free to keep the speedup of a kernel already known to be wrong —
  the same hazard `Verdict` exists for on the test side. Where a bench has legs that may
  legitimately round differently, put the predicate saying so in ONE binding used by both the
  runtime note and the exit status, and point the comparisons that stay required at each other
  rather than at the leg the note excuses (in `narrow_gebp_bench`, `packmma_par` is compared against
  `packmma` — they narrow at the same k-block boundaries, so nothing the note excuses can separate
  them, and comparing both against naive would bury a par-only defect in expected rounding).
- Two data-side blindnesses sit behind that guard, where no output check can help. A producer value
  that can BE the accumulator's init hides a dropped producer: a mixed operand row is all-zero with
  probability `levels ^ -row_stride`, likely at narrow extents, which a flat form's marching values
  could not do — so the multiplicand whose row spans the reduction is minted strictly positive
  (`Bench_checksum.positive_level`). And two identical operand rows make a wrong-row schedule
  compute the right answer: how many rows a generator keeps distinct is bounded by
  `levels ^ row_stride` whatever it does, and keying on the (row, column) pair does not move that
  bound — only the LEVEL COUNT does. `schedule_bench`'s `ma` is 48 levels of 1/16 over (0, 3] since
  gh-ocannl-738, up from 12 of 1/4, which at the narrowest reduction it accepts (k = 2) takes the
  bound from 144 to 2304 and the measured first repeat from row 11 to row 33; the table over k is
  the golden of `test/operations/bench_checksum_discrimination`, and it is the point of that test
  rather than noise in it.
- What caps that level count is the MMA OPERAND FORMAT, not f32. A bench whose legs tensorize
  compares them against an unscheduled oracle that carries no `Tile_mma` and so rounds nothing,
  while the tensorized legs round both operands to the mma input format — so `= reference` on an
  mma line is a claim that the operands survive that rounding exactly, and the operand generator's
  granularity is the thing that has to fit. CUDA's uniform-f32 arm is gated on `tf32_matmuls`
  (which `schedule_bench` sets), and tf32 carries an 11-bit significand, as does f16; a multiple of
  1/16 below 3 needs six significant bits and mb's integers in -8..8 need four, so the budget has
  about five bits of headroom. Measured on an RTX 5070 Ti under CUDA 13.3 at 256³, 512³, 128x128x1024
  and 320x192x64: `= reference` on every leg, `mma_pd1`/`mma_pd2` confirmed `Mma_intrinsics` by the
  census. The check is not vacuous — reminting `ma` at 1/4096 (twelve significant bits) turns
  exactly the two mma legs red and leaves `parallel`/`smem`/`regtile` green, which is the negative
  control to re-run before raising the granularity again.
- A mixing function that folds its state DOWN to its output width must not do it linearly. The
  aperiodic mix here folded a 40-bit product into 24 bits with one xor-shift, which is GF(2)-linear,
  so two rows' outputs differed by a value depending on neither the column nor the salt: row pairs
  existed (5977 and 10232 the first of eight below 20000) that were identical in EVERY derived
  stream at EVERY salt, which no number of streams could repair. Masking the state to the output
  width FIRST fixes it structurally rather than statistically — the multiplier is odd so the state
  is injective in each index, and every later step (xor-shift, multiply by an odd constant) is a
  bijection on that width, so distinct indices below the width differ at every column. Check a hash
  meant to separate indices for this before trusting a sweep of it.

## A/B protocol and selection bias

- A benchmark leg belongs to a WORKLOAD, not to a runner (gh-ocannl-551). `BENCH_STATIC_SCALE` /
  `BENCH_GATE_INTERVAL` lived in `bench_mlp` alone, so the gate-cost contract silently had no
  answer for `gpt2_mini` — and a forward-only workload has no loss scale to gate in the first
  place. The resolution to copy when adding a leg: put the flag parsing and step shapes in
  `Bench_harness` (shared), dispatch the step shape on the fixture's `mode` (as the Python
  runners do), add a training workload when the question needs one (`gpt2_mini_train`), and make
  orchestrate report an inexpressible cell as NOT APPLICABLE with its reason instead of omitting
  it. In OCANNL specifics: a parameter has `batch_dims = []` pinned by `Tensor.param`, so a
  positional-embedding table must be output-axis-shaped and placed with an einsum-add. The gpt
  f16 cells additionally needed gh-ocannl-548 (`-inf` mask fill) and gh-ocannl-547 (reduction
  identities out of the fp16 constant guard's scope); the runner-side workaround they replaced —
  pinning the softmax at f32 and materializing the masked scores — is gone, so do not
  reintroduce a pin for a constant the library now keeps representable.
- To measure a past revision (a release tag) with today's gates, build it in a second worktree and
  name it in `BENCH_OCANNL_TREE` for `orchestrate.py` or `gh1181_cells.py` (gh-ocannl-2008). The
  runners, the configuration reference and the stamped HEAD are that tree's; the fixtures, venv,
  gates and the cells' `ocannl_config` stay the driver's. Pin it with `--master-commit`, and keep a
  same-window anchor (`--aug`, or a second sweep with the anchor's tree named): across a box-stack
  change, such as the 2026-11-06 kernel and driver move, nothing else compares. Two costs to plan
  windows around:
  - The per-kernel table (`BENCH_KERNEL_TABLE=1`) is the measured tree's own instrument. At the
    1.2 tag it made each OCANNL ResNet cell 8-25x longer than at `1fc57811`. A minix window took
    about 3.7 h for the tagline plus ResNet.
  - Metal's tuned batch-64 `cifar_resnet` searches need about 3,200 s exact and more than the
    3,600 s cap approximate. The approximate cell has been missing in both recorded windows.
- Before comparing two vector renderings, check that neither is measuring its SCALAR PEEL
  (gh-ocannl-575; the peel is gone since gh-ocannl-620 — the remainder is a vector tile now — but the
  reading trap stands). `try_register_tile` covered `n - (n mod bw)` columns and peeled the rest to scalar
  code, and a peeled column costs roughly a whole vector slot — so at a width that does not divide
  the extent, the peel can be most of the runtime. This bit the pure-fp16 vs f32-compute comparison
  exactly backwards: doubling the lane count doubles `bw` too, and at n = 512 the wider tile peeled
  32 columns where the f32 one peeled 8, reading as "fp16 arithmetic is 1.5x slower" when it is
  1.6-1.8x faster. The tile width now adapts to the extent, but the general trap outlives the fix:
  when a change moves lane counts, tile widths, or blocking factors, benchmark at extents ALL arms
  divide evenly (or sweep the geometry) before attributing a difference to arithmetic. Power-of-two
  extents are not automatically safe — they are multiples of no odd width.
- Single-threaded microbenchmarks on Apple Silicon read ~40% high on the first run of a cold
  machine and settle once runs are back-to-back (core-cluster placement and clock behavior). Take
  the median of several warm repetitions; a lone run after an idle gap is not comparable to one
  taken mid-sweep.

- The A/B protocol that makes a small effect legible: alternate the arms RUN BY RUN (a fixed order
  confounds the treatment with position in the session — worth ~1.4pp of an apparent 7.1% once),
  wipe the schedule cache between arms (it is keyed by base-code digest and shared across binaries,
  so one arm otherwise replays the other's winner), and keep as a drift control a variant whose
  EMITTED kernel is byte-identical across the arms in the same process. Diff the generated
  `.metal`/`.cu` per variant before trusting a control: gh-ocannl-567 learned that way that two of
  its intended controls had also changed, and that the surviving control's own spread (±3–7% on
  Metal kernel timings) was larger than the effect under test. After `Train.tune_placements` the
  debug source left on disk is arm B's — the returned already-compiled arm — so grep the artifact you
  actually mean.
- For the gh-ocannl-1180 geometry comparison, `gh1180_tie_ab.sh` repeats A as a third arm in
  every round (gh-ocannl-1261). Use a multiple of six rounds to balance positions. The largest
  absolute deviation of control/A from 1 must be below the absolute median B/A effect. In the
  exclusive mac-studio M4 Max replay the control cleared this bar for five of fourteen serial
  sites. Four also had a paired range excluding 1. Seven of the fourteen `packmma_par` sites
  rendered on the pool and all their samples took under 100 µs per routine run. The threshold
  applies to the reported per-run average because each pool repeat pays dispatch again. A four-site
  `taskpolicy -a -l 0 -t 0` probe gave mixed results, so the driver uses the same scheduling
  policy for all arms and flags drift and modes in the report.
- For gh-ocannl-1741, one-operand max pooling removed the zero add before each LeNet pool tap.
  Six exclusive CUDA training-step pairs on rog-nv-linux gave a median queued ratio of
  0.99712 [0.99564, 0.99785] and identical parity losses. The unchanged launch control varied
  by 10–19% between arms. The signed-zero reason for retaining binary pooling is in the
  source note at `Nn_blocks.max_pool2d`. `test/einsum/test_max_pool2d` checks it on cc when
  the math settings preserve signed zero.
- Picking the best of many candidates timed in DIFFERENT rounds is a winner's-curse selection: each
  reading carries its round's offset (drift, or contention that only ever slows a round down), so
  the round-best is often the luckiest round, not the fastest candidate. Re-timing the round-best
  does not repair that: it sharpens the number reported for the wrong pick. Re-time a SHORTLIST
  in one interleaved round instead, and pick by that round alone (`Bench_select`, which
  `projection_shape_bench` applies, gh-ocannl-1531). The gain comes from the shared round, not from
  the second draw: under scripted noise, when round offsets dominate, the shortlist round recovers
  the true best every time the shortlist holds it. With i.i.d. noise only, the two rules tie
  (`test/operations/bench_select`).
- A post-compile re-timing of a kernel under ~50 us is a spread, never one minimum (gh-ocannl-1524):
  a single min-of-200 synchronized reading on cc moved an unchanged control 0.69x between two
  builds. Re-time through `Bench_retime` -- several independent `Autotune.time_routine` calls (the
  tuner's queued protocol, which amortizes the sync), routines interleaved, ratios PAIRED call by
  call -- and claim a difference only where the paired range excludes 1. Across builds, pair whole
  processes (`ab.py`); the in-process range does not include the between-process variance. Measured
  (gh-ocannl-1524, mac-studio cc, 12-process A/A of one build): the s3b8 default arm's in-process
  range was ~1-2% of its median, while its medians moved 1.12x between processes; paired over six
  rounds the A/A read 1.016 [0.895, 1.080]. A tuned arm also carries its crown: one process
  crowned a different schedule, 15% slower, and its in-process ratio rightly resolved -- a real
  difference between two programs, not instrument noise.
- An effect smaller than the variance between two independent searches (on `gpt2_mini` that
  variance is several percent of a step, gh-ocannl-1165) is measured by SPLICING, not by comparing
  two searched schedules: both arms replay the control's winner except at the target segments
  (`bench_gpt`'s `BENCH_SPLICE_*` mode, `benchmarks/runners/ocannl/bench_splice.ml`, gh-ocannl-1277;
  the benchmarks README has the recipe). Pick the targets from its `BENCH_SPLICE_LIST=1` digest
  groups, and run both arms on the treatment's build.

## Hermetic benchmark drivers

- Benchmark drivers should START hermetic rather than be hardened into it: unset ambient
  `OCANNL_*`/`BENCH_*` wholesale, pin every treatment on argv (the command line outranks every other
  config source), content-stamp the fixtures, fail loudly per cell — and name the DRIVER, not a
  hand-typed command, as the reproduction. `benchmarks/gh514_cells.sh` is the model, and it looks
  like that because a ten-round review was a long tail of "pin one more ambient knob". Note that
  `Utils.config_file_args`' `find_up` takes the NEAREST `ocannl_config`, so running from
  `benchmarks/` shadows a personal root config — a feature to rely on, and a trap when reproducing
  someone else's numbers from a different cwd.
- For the `bin/` benches that shape is built once: `benchmarks/bin_cells.py` (gh-ocannl-743). Two
  things it does that a hand-rolled driver tends not to. It pins the config FILE away rather than
  relying on cwd (`--ocannl_no_config_file=true`), so no `ocannl_config` on any path reaches a
  cell. And it verifies hermeticity instead of asserting it: every cell runs under
  `--ocannl_log_config_json=true` and the driver reads the records back through
  `benchmarks/config_records.py` (every key the process read: value, source, layer, origin;
  gh-ocannl-1566), failing a cell with any environment or config-file source and a run whose
  arm resolved a key two ways -- the knobs a bench has no parameter for (bound pruning, the
  roofline constants, `gpu_graph_capture`) are then recorded rather than merely unpinned. A bench
  reports to it through `Bench_out.result` (`bench-result:` lines), each stating its output check
  -- a timing of a kernel that failed its check is no measurement, so the cell fails, and an
  unchecked variant is listed as such; the human table can change freely. For a narrow-precision
  elementwise bench the oracle that stays tight is `narrow_storage_bench`'s (gh-ocannl-1567): a
  double twin evaluated over the inputs READ BACK from storage (so input rounding is not slack),
  within Higham's gamma_K at the compute precision for the kernel's rounding count K, times one
  storage rounding where storage is narrower; its err/tol column shows the bound's margin (~1 where
  the output rounding dominates). Its arms are whole processes in `Bench_design`'s order, paired round by round.
- That machinery is one module now, `benchmarks/cells.py` (gh-ocannl-1565), with two front ends:
  `bin_cells.py` (named arms over one build, `--arm-exe` for two builds, `--reader record` for a
  runner such as bench_gpt) and `ab.py` (two revisions, each built once in its own worktree).
  Before reading a wide identical control as noise, read the report's Modes section
  (gh-ocannl-2308): an arm whose times split at a gap more than twice its two groups' ranges, with
  a step larger than its own paired difference, is BIMODAL, and the rounds are re-paired within
  each mode. On unified gfx1151 (`gpt2_mini_train` f32) every arm's processes fell ~1.3 ms apart,
  so the pooled control read [0.913, 1.090] around an effect that was 1.051x/1.060x within the
  modes (lukstafi/ocannl-staging#2103, re-rendered by `bin_cells.py report DIR`); gh-ocannl-2327
  (lukstafi/ocannl-staging#2152) saw the same per-process modes there, with its byte-identical
  control spanning [0.908, 1.098] (median 0.996x) pooled and same-mode pairing yielding 1.055x
  [1.039, 1.069] across 10 pairs for `exact / narrow` and 1.000x [0.990, 1.009] across 7 pairs for
  `exact_new / exact`. The rule allows one cell per mode only once another arm has shown the mode
  recurs; a lone stray cell is an outlier. A new
  driver imports them rather than re-deriving env scrubbing, supervision, the visiting order or the
  sign test, and reads bench output only through `benchmarks/bench_output.py` (gh-ocannl-1443): five
  private result-line readers had drifted apart (first vs last `{` line, a substring filter, a
  lenient fallback) before they were folded. The text lines are its too (gh-ocannl-1767): the GEBP
  timing line and header, kernel-table rows, `timing-trace:`, `rank-site:`, `schedule: ... seg`
  launch lines and `seeded_default:`, each listed in its `FORMATS` with the producer that prints it;
  a shell driver asks through `python3 bench_output.py <command> FILE` instead of grepping. The
  failure this closed: when gh-ocannl-1668 appended `[grid: ...]` to the timing line, the two
  last-bracket readers took the grid census for the mma census (gh1051 until gh-ocannl-1607,
  gh1180_tie_ab.sh until gh-ocannl-1767, which then failed every real cell), and their tests fed
  hand-written one-bracket lines. So the timing reader takes censuses left to right and requires
  exactly the two the producers print, refusing a third rather than guessing;
  `test/operations/bench_line_readers` runs every reader, and the drivers' functions over it, on
  lines the producers print on cc (a new format adds a capture there, or says in `FORMATS` why no
  CPU run prints it). Its `trace-has incomplete` predicate is pinned on fixed complete and
  incomplete summaries (gh-ocannl-1992), never on the live search's success under load: CLI exit 0
  means the predicate HOLDS, so an all-zero exit-status dict includes an incomplete summary,
  not an empty trace. The live summary goes to stderr `(not part of the golden)` and trace-claim
  failure details, preserving its `INCOMPLETE:` count, beside each raised call's `timing-trace:
  raised` record (gh-ocannl-2246): its kind, candidate's label, phase tag and exception. What is
  pinned is that the summary's two tallies (INCOMPLETE's failed count, and the unranked windows,
  gh-ocannl-2330) equal the records of each kind, plus a second capture (`bench_line_samples
  trace-raise`) that raises one candidate's call from `Autotune.on_batch_wall` and finds that
  candidate and exception in exactly one `failed` record, and two (`trace-cut`, `trace-stop`) that
  each make one window unranked -- cut as hopeless on a scripted clock, stopped by the budget on a
  virtual `Autotune.budget_elapsed` clock -- and read complete with one `unranked` record and its
  wall. A live
  search's whole-routine seed over four times the beam head is cut the same way, so before
  gh-ocannl-2330 a loaded host's live trace could read INCOMPLETE with no failure at all. `benchmarks/test/test_bench_line_scan.py` refuses a bench-line pattern in
  any other script. A stub bench in `test_cells.py` prints the real format, trailing census
  included. A bench that refuses its measurement for host
  contention exits 3, and the drivers keep that apart from a failure (a 1 outranks a 3).
  A driver whose cells are a SEQUENCE rather than a design of arms (fits feeding later cells, a
  search then replays of its cache) runs each through `cells.py cell` (gh-ocannl-1607): the same
  pins, hermetic environment, supervision and records check, one process per call, exit 125 when a
  group survives its cleanup. No driver reads the prose `log_config_sourcing` trace any more --
  `config_records.py expect FILE KEY=VALUE...` is the check over a stderr a driver kept itself, and
  `test_cells.py` refuses a driver that names the prose trace. The reader refuses a key resolved
  two ways in one process, which an unset key read under two defaults would be:
  `test_config_consistency` holds every key's literal defaults to one value (gh-ocannl-1766), and
  the runtime refuses the second default (conventions.md, gh-ocannl-1861). A
  driver that measures revisions older than the stream (gh-ocannl-1566) cannot use it at all
  (`gh1051_boundary_split.sh`, README).

## HIP timing phases and interleaving

- **HIP timing on discrete gfx1102: per-hardware-queue WGP/SIMD-pair phase toggle**
  (gh-ocannl-2384, OCANNL probe on `gemini/w1126o-2384-probe` at `465910cc` extending
  `claude/w1118o-2308-probe` `9b9ce2ef`, paired with
  [standalone HIP `HW_ID1`, period-sweep, and stream-pool witnesses](https://github.com/ahrefs/ocannl/issues/2384#issuecomment-7191082207)).
  On discrete gfx1102 (RX 7700S, 16 WGPs / 32 CUs), each HSA
  AQL hardware compute queue (HQD) carries a persistent per-WGP starting-SIMD-pair phase
  (`(simd0, simd2)`-first versus `(simd1, simd3)`-first, observed directly via `s_getreg_b32`
  `HW_ID1` in the standalone HIP witness) that advances round-robin across the 16 WGPs with period
  32 workgroups per HQD. Scratch is not involved (both `seed1` and `seed4` have
  `.private_segment_fixed_size = 0`, and `HSA_SCRATCH_SINGLE_LIMIT` with
  `HSA_NO_SCRATCH_RECLAIM=1` leaves the toggle intact), nor are HIP events (plain wall-timed
  batches toggle identically). A kernel whose grid is a multiple of 32 workgroups (`seed4`:
  `16x12 = 192` WGs, `8x8` block, 1024 B LDS) preserves every WGP's phase across launches and
  locks into whichever phase the HQD was left in, while any interleaved kernel whose grid is not a
  multiple of 32 (`seed1` or `seed3`: `8x6 = 48` WGs, period 2; `seed0`: `4x3 = 12` WGs, period 8;
  even a 1-WG dummy launch flips one WGP's `HW_ID1` phase with period 32 and slows the whole
  192-WG kernel) moves the HQD off `0 mod 32`. In `rocprofv3` traces on discrete gfx1102 across
  flips, the inter-dispatch gap (`9.16-9.20 us`), `SQ_WAVES` (384), `SQ_INST_CYCLES_VMEM`
  (138,240), `GL2C_HIT` (4,867) and `GL2C_MISS` (3,329) stay identical, while `SQ_WAIT_INST_LDS`
  jumps 4.7x (`261k-267k` to `1,249k-1,254k` cycles) and kernel duration (`rocprofv3 --kernel-trace`)
  rises ~42-43% (fast median `8.12 us`, range `7.88-8.60 us`, to slow median `11.52-11.56 us`,
  range `11.24-11.84 us` in runs 3/7 and run 11 median `11.52 us`, shifting batched per-launch
  wall time from `13.9-14.6` to `16.9-17.7` us).
  Unified gfx1151 (20 WGPs / 40 CUs) showed no modes on this pair in gh-ocannl-2308; a consistent
  hypothesis (not directly traced with `HW_ID1` on gfx1151) is that `192 mod 40 = 32` rotates
  across WGPs within every batch rather than locking into one phase. **Surviving reading
  methods:** (1) process-per-arm measurement (`bin_cells.py`, including via `ab.py`, and
  `orchestrate.py` pass-2 replay) removes cross-candidate *interleaving* toggles, but does NOT by
  itself equalize starting phase across arms whose earlier workgroup dispatches in that process
  (init kernels, warm-up, or an in-process `Autotune` search inside the arm) differ modulo 32: a
  32-WG-multiple timed kernel locks into whatever phase those earlier dispatches left, so two arms
  can sit in opposite deterministic modes across every cell without tripping `bin_cells.py`'s Modes
  detector (a ~20% apparent treatment effect); clean arm-to-arm comparison therefore requires
  matching pre-timing workgroup totals modulo 32 (e.g., identical preamble, or isolating the timed
  kernel on its own fresh live stream within `GPU_MAX_HW_QUEUES` before any non-32-WG-multiple work
  runs on that queue). Note also that only `bin_cells.py` (and `ab.py` through it) runs the Modes
  detector for residual per-process modes, while `orchestrate.py` pass-2 replay does not and needs
  a separate mode check if per-process bimodality is suspected; (2) in-process, a dedicated
  simultaneously live HIP stream per candidate within `GPU_MAX_HW_QUEUES` (default 4), which
  assigns distinct AQL hardware queues (`Queue_Id` 2 vs 3) and removes the toggle (0/15 parity
  flips and 0/11 full-tuner flips at odd `seed1` depths `1` and `617`, while `GPU_MAX_HW_QUEUES=1`
  forces both streams onto one HQD and restores 15/15 and 11/11 flips). Destroying and recreating a
  HIP stream does NOT reset the HQD phase: ROCclr recycles the persistent hardware queue with its
  dirty phase intact. Since gh-ocannl-2509, `Autotune.time_routine` aligns the queue before its
  warmup on the measured discrete gfx1102 topology when the probe is available and recognizes the
  rotation. From the 2 December hipjit loader change until gh-ocannl-3095, ordinary processes could
  miss the mapped-memory symbols and time unaligned. Treat the discrete HIP wgrad penalties of
  +4.85% and +3.74% in [staging#3024](https://github.com/lukstafi/ocannl-staging/pull/3024) as
  provisional. A phase difference could outweigh either margin. The workgroup-phase controls
  above still apply to custom measurement loops which submit directly to HIP.
- **Interleaved timing visits arms in `Bench_design`'s spread mirrored rotation** (`bin/bench_design.ml`,
  gh-ocannl-743). Mirroring each batch cancels LINEAR drift (every pair exchanged, equal mean
  positions); it does not equalize each arm's position histogram, which is what a nonlinear effect
  (first-launch warm-up, a round's edges) needs. Spreading the pairs' rotations over the arm count
  equalizes it at `n` batches for an even arm count (`2n` for odd), the least any design can, where
  rotating by one per pair needed `2n` everywhere; below that, no arm of an even count visits one
  position class (a position and its mirror) in two different pairs. No design balances every
  histogram below `n` batches, so read the bench's design line before trusting a small nonlinear
  position effect. A seeded random order is unbiased only in expectation and balances nothing
  exactly; it was not taken.

## Acceptance of cleanup paths and golden waves

- Cleanup, release and decline paths are acceptance-tested by fault INJECTION, not by the happy path:
  of the review findings on the gh-ocannl-550 release work, 14 of 14 lived on error paths
  (decline / raise / abort / cache-hit / callback-failure), where a flattened memory curve over three
  clean replicates is almost no evidence — the code exists for the error moments.
  `Autotune.on_candidate_attempt` / `on_candidate_preflight` are the injection seams.
- When a change re-promotes a WAVE of goldens (an init-stream change, a reduction-order change), grep
  the full new outputs for `nan`/`inf`, not just the loss lines. A promoted golden records whatever it
  is given: a trailing dim-1 projection bug once filled conv kernels with NaN behind numbers that
  still looked plausible line by line.
