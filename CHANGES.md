# Changelog

These notes record each release's outward-facing key achievements — features, architectural
choices, important bug fixes — not ongoing progress. Finer-grained history lives in merge
commits, PR pages (development happens in `lukstafi/ocannl-staging`), and issue threads
(`ahrefs/ocannl`, cited as gh-ocannl-NNN).

## [Unreleased]

### Dependencies

- Installed through `pin-depends` at exact revisions: `cudajit` b7e543d (was 0.9.0.1), `hipjit`
  c1f1794 (was 0.3.0.3), `dataprep` tag 0.1.2 (was 0.1.0), `notty-community` unchanged
  (lukstafi/ocannl-staging#3328, lukstafi/ocannl-staging#3292).
- The CUDA and HIP backends call `Deviceptr.is_freed`, which no tagged `cudajit` or `hipjit` has
  yet: they build against the pinned revisions, not against 0.9.0.1 or 0.3.0.3, though the stated
  lower bounds are still 0.9.0 and 0.3.0 (gh-ocannl-2792).
- `dataprep` 0.1.2 corrects the noise of `Half_moons`, which was skewed to one side: the same seed
  gives other points (lukstafi/ocannl-staging#3238).

### Added

- Requests on a compile: `~requests` of `Context.compile`, `Train.to_routine`, `run_once` and
  `forward_once`, or `Assignments.with_requests` on a computation, say what to store, inline or make
  readable. Two compiles of one graph can ask for different things (gh-ocannl-1000).
- `Context.compile` is also available in stages: `Context.lower`, `compile_lowered` and `link`. One
  compiled `code` can be linked many times (gh-ocannl-852).
- `Context.compile ?kernels_transform` applies a hand-written schedule that splits a routine into
  several kernels; `?lowered_transform` rewrites one kernel into one kernel (gh-ocannl-3043).
- Einsum rows accept `~`, which marks where later broadcasting may insert axes: `x ++ "bth|c =>
  b~h|c"` sums over time and broadcasts back over it. It takes no axis and keeps the row closed
  (gh-ocannl-2983).
- `?batch_alignment` on `init`, `wrap`, `wrap_padded`, `reshape` and `Tensor.ndarray` says whether
  declared batch axes align from the left (`` `Prefix``, the default) or the right (`` `Suffix``)
  (gh-ocannl-2983).
- `autotune_pin_dir=<dir>` keeps a tuned schedule fixed across processes: the winner is stored
  there, and later runs replay it without timing. A pin that no longer replays is an error, not a
  new search (gh-ocannl-2797, gh-ocannl-2874).
- `Context.read_for_diagnostics` reads a value no compile asked to expose, for tools that list a
  routine's outputs (lukstafi/ocannl-staging#3149).
- `exp2` is a differentiable operation of `TDSL`, `NTDSL`, `%op` and `%%extend_dsls`, beside `log2`
  (gh-ocannl-2758).
- `%op` functions accept `~binding_label`, so several functions can share one core and keep their
  own labels (gh-ocannl-2802).
- `%op` accepts the number embeddings `!.`, `!..` and `!%` in prefix form, at the end of a pipeline
  and under a DSL's `O`, and initializers with type constraints, `match` and `try` (gh-ocannl-2820,
  gh-ocannl-2819, gh-ocannl-3167).
- `mul`, `div`, `<=` and `@|` work as the outermost operation of an inline initializer (`{ w = mul a
  b }`) and in `%%extend_dsls` (gh-ocannl-2758, gh-ocannl-2757).
- `Context.slice_alias ctx node` tells whether a slice is a view of its parent in this context
  (lukstafi/ocannl-staging#3107).
- `Persistence.Tensor_read_failed` carries the device failure that stopped `Persistence.save` from
  reading a tensor (gh-ocannl-2655).
- `Ocannl.Placement_tuning` holds the placement search. `Train.tune_placements` and the names beside
  it still work (lukstafi/ocannl-staging#2997).
- On Metal, `not`, `relu`, `satur01`, `recip` and the two gates compile at a scalar `double` and
  compute in `float`. Stored `double` data is still refused (gh-ocannl-3049).
- The tuner tries more GPU layouts: an elementwise tail fused into the combined q/k/v projection
  (gh-ocannl-1306), tiles of 64 threads (gh-ocannl-3107), and double-buffered tiles for shapes that
  need padding (gh-ocannl-1786).

### Changed

- Reading a computed value from the host, or an ordinary `Context.copy` of it, needs an `Observe`
  request on the compile that produces it. Parameters, host data, uploads, the loss, parameter
  gradients and the outputs of `Train.to_routine` need none (gh-ocannl-1000).
- Closed batch rows align from the left when broadcasting; input and output rows still align from
  the right. `x ++ "bt|h => b|h"` now broadcasts back per example. Write `~b|h` for the old reading
  (gh-ocannl-2983).
- An initializing accumulation (`=:+`, `=:*`, `=:@^`, ...) always clears its target first, also when
  the right-hand side reads the target: `x =:+ x * y ~logic:"."` gives zeros. For an update, write
  `x =: x * y ~logic:"."` (gh-ocannl-3244).
- An optimizer step beside such an accumulation in one routine may now be refused at compile,
  because each run would undo the step. The release history lists the rewrites (gh-ocannl-3244).
- The library `neural_nets_lib.context` replaces `arrayjit.context`, `arrayjit.autotune` and
  `arrayjit.memory_budget`. `arrayjit` is now the compiler and the backends alone (gh-ocannl-852).
- `Parallel.data_parallel` without `~backend_name`, with `backend` unset, picks the first of metal,
  cuda, hip and cc that is present, as `Context.auto` does. It took cc before. Run with
  `OCANNL_BACKEND=cc` for a fixed CPU run (gh-ocannl-2801).
- Each `_` in an einsum spec is an axis of its own, as documented. In 1.2.1 all `_` were one axis,
  so `"i _ => _ i"` was a transpose; it now sums over the first `_` (gh-ocannl-2637).
- In `[%%extend_dsls]` and `%op`, an `open` of a DSL's `O` around an expression or a definition's
  result chooses the DSL: `NTDSL.O` cuts the gradient, also of `**.`. In 1.2.1 it was ignored there
  (gh-ocannl-3253, gh-ocannl-3272).
- `%op` and `%%extend_dsls` call the function or operator that a definition binds itself, where they
  silently called the DSL's of the same name. Where the two cannot be told apart, the name is
  refused (gh-ocannl-3200, gh-ocannl-3212, gh-ocannl-3219).
- `%cd` refuses an operand that needs one projection but mixes slots, such as `g2 =+ g * (-1 *. t1
  /. (t2 **. 2))`. It picked one silently, which could be wrong (gh-ocannl-3131, gh-ocannl-3142).
- `%cd` refuses an assignment or a sequence used as an operand, and says to assign in an earlier
  statement (gh-ocannl-2892).
- Labels and debug names of tensors are display-only types, no longer strings, and a hand-written
  `Tensor.op_fun`, such as a custom initializer, must accept `?node_label` (gh-ocannl-2846).
- Malformed or meaningless values of about 20 configuration keys are refused by name
  (`Utils.Invalid_config_value`). Some were ignored: a malformed `check_half_prec_constants_cutoff`
  switched its check off (gh-ocannl-2626, gh-ocannl-2648, gh-ocannl-2957).
- Tuned schedules and placements cached by 1.2.1 are not reused: a tuned program searches again
  once. The caches also depend on the driver, compiler and OpenMP versions that ran them
  (gh-ocannl-1000, gh-ocannl-1026).
- A tuning search checks that the kernel it ships is the one it timed. If not, it warns and ships
  the untuned default (gh-ocannl-3096). It refuses to finish if a setting that affects results
  changed while it ran (gh-ocannl-2919).
- A parameter axis that nothing sizes is refused whatever the order of constraints, and the message
  names the parameter and the bounds it has. Some orders used to close it to size 1 (gh-ocannl-2634,
  gh-ocannl-2680).
- A convolution or pooling window without padding is refused when its kernel size is zero or less.
  Before, such a program was accepted and could leave cells out (gh-ocannl-2914, gh-ocannl-2950).
- `multi_head_attention` requires its result to have exactly the batch axes of its input, so a mask
  of the wrong length, or with an extra batch axis, is refused (gh-ocannl-2983).
- A slice (`@|`) can be a view of its parent in one context and a copy in another; two inconsistent
  uses in one lineage are refused (lukstafi/ocannl-staging#3107). `Operation.slice` is the only way
  to build one (gh-ocannl-2853).
- An f16, bf16 or fp8 value that only selects among stored values with `where` rounds the same way
  whether it is stored or inlined (gh-ocannl-2811, gh-ocannl-2849).
- `winograd_conv`, on only under `approximate`, holds one output tile at a time instead of the whole
  transformed image, so its peak memory is near the direct form's (gh-ocannl-1548).
- On CUDA and HIP, the `performance` and `approximate` profiles (`model_default_schedule=true`) may
  compile an attention `q`/`k`/`v` projection, untuned, as one wide tile across heads, fused with
  its bias and activation (gh-ocannl-3209).
- Untuned CUDA compiles use the matrix instructions in more places, fp8 included, where
  `model_default_tensorize` is on. This can change rounding (gh-ocannl-2543).
- With `prefix_scan` on (it is under `approximate`), more running sums and maxima are computed in
  one pass: masked, shifted, exclusive and narrow-precision ones (gh-ocannl-2810, gh-ocannl-2959).
- `build_files/` and `log_files/` are emptied just before a process first writes there, no longer
  when it starts (gh-ocannl-2570).
- `Persistence.save` and `load` say why a tensor or file is refused, and the message starts with the
  file's path. A refusal to read a node is a `Utils.User_error`, no longer a `Failure`
  (gh-ocannl-2655, gh-ocannl-2835).
- Schedule builders and transforms return their refusals as values: `Schedule.apply_classified`,
  `Autotune.sketch_schedule` and fission give a `Result.t`; `Schedule.or_raise_transform` turns it
  back into an exception (gh-ocannl-1463).
- The compiler's state is made of immutable values: placements, the traced store, index vectors and
  a node's `dims`. Each compile holds its own decisions, and keeping an old context needs no copy
  (gh-ocannl-1000, gh-ocannl-2923, gh-ocannl-3026).
- The large source files are split into layered modules behind their old names: `low_level.ml` went
  from 18,357 lines to 526, `schedule.ml` from 11,111 to 763. Names kept by these facades need no
  change (gh-ocannl-2666).
- `Assignments` programs hold their statements as `Leaf` of a type of their own (gh-ocannl-818).

### Retired API

- `Train.set_materialized`, `Train.set_virtual` and `Tnode.set_observable`: state a request on the
  compile. For `Train.every_non_literal_materialized t`, pass
  `~requests:(Train.materialize_non_literals t)` (gh-ocannl-1000).
- `Context.decide_reading` and `decide_readings`: use `Context.decide_search`,
  `decide_materialized`, `decide_inline` or `decide_footprint` (lukstafi/ocannl-staging#3149).
- `Context.compile`'s `?prelowered`, `?reuse` and `?retain`, `Context.retained` and
  `Ir.Lowering_reuse`: keep the `code` of `Context.compile_lowered` and link it again
  (gh-ocannl-852).
- `Context.run ?timing`: use `Context.dispatch` in a timing loop (lukstafi/ocannl-staging#2724).
  `Context.Builtins_cc`: link `arrayjit.builtins_cc` (lukstafi/ocannl-staging#3100).
- `Tensor.print`'s ignored arguments `?force`, `?with_backend_info`, `?single_node` and
  `?embedded_only`, the print style `` `N5_layout ``, and `Tensor.header`, `to_doc` and
  `log_debug_info` (lukstafi/ocannl-staging#2531, gh-ocannl-2701).
- `Train.CDSL.single`, `double` and `half`: use `Ir.Ops`. `Train.CDSL.virtualize_settings` is a
  function of `()` (lukstafi/ocannl-staging#2541, gh-ocannl-2920). `Numerics.policy`: use
  `Numerics.get` and `set_policy` (gh-ocannl-2919).
- The helpers `grad`, `mul`, `log_2` and `is_prohibit_grad` of `Operation`, and `init`'s
  `?fetch_op`, which could only raise (lukstafi/ocannl-staging#2541).
- `Tnode.create`, `create_from_padded` and `create_with_reshape` are `Tnode.Create.node`,
  `from_padded` and `with_reshape`. `Tnode.t` is private: a node's kind and padding are set when it
  is created (lukstafi/ocannl-staging#3313, gh-ocannl-1000).
- `Tnode.label_name`, `styled_ident` and `get_debug_name`: print with `Tnode.pp_label_name` and
  `Debug_name.pp` (gh-ocannl-2846). `Tnode.alias_of` and `is_alias`: use `Context.slice_alias`
  (lukstafi/ocannl-staging#3107).
- The projection solver's functions are in `Row_proj`, no longer in `Row`. `Shape.propagate_shapes`
  returns the step that `Shape.get_projections` takes (gh-ocannl-2717, gh-ocannl-3042).
- `Low_level.copy_optimize_ctx` and `copy_traced_store`: keep the old value. `scalar_touches_tn` and
  `code_touches_tn` are `scalar_mentions_tn` and `code_mentions_tn` with `~merge_buffer:false`
  (gh-ocannl-1000, gh-ocannl-2827).
- `?replay` of `Schedule.fission_segmented` and `Autotune.tuner_fission`: use `fission_replay` and
  `tuner_fission_replay` (gh-ocannl-2896). `Ops.Round_prec` is `Low_level.Round_read`
  (gh-ocannl-2871).
- The configuration keys `enable_device_only` and `gpu_default_seed_narrow_storage`. Neither had an
  effect any more, and a leftover one prints an "unknown config key" warning
  (lukstafi/ocannl-staging#2539, gh-ocannl-1634).

### Fixed

- The gradient of `/.` was wrong when the numerator is broadcast: every element of the denominator
  got the first one's gradient. `sum (1 / x)` at `[2; 4]` gave `-0.25` twice and now gives `-0.25`
  and `-0.0625` (gh-ocannl-3119).
- `=:-`, `=:/`, `=:**`, `=:||` and `=:&&` stored the bare operand when each cell was written once:
  `x =:- w` gave `w`, and `x =:|| w` could store 3 for true. They now give their documented values
  (gh-ocannl-3245).
- Byte arithmetic under an initializing minimum or maximum saturates as elsewhere: with bytes 200
  and 100, `t =:@- a + b` gives 255, where the sum wrapped to 44 (gh-ocannl-3245).
- Wrong values, with no error, when a tensor built by a spec with axes before the row variable
  (`"i,..r..,j => i,..r..,j"`) was broadcast into a longer row whose sizes coincide
  (lukstafi/ocannl-staging#2906).
- `tanh` of a double tensor on the CPU backends was computed in single precision, losing about eight
  digits (gh-ocannl-3120).
- `TDSL.wrap ~o:[7]` of a 2x5 array, batch axes left out, silently gave a tensor of shape 2x7. An
  output dimension that disagrees with the data is now refused (gh-ocannl-2633).
- On Metal, a value copied with `Context.copy` or into a merge buffer right after the run that
  writes it could be read back stale, with no error (gh-ocannl-3175).
- On CUDA, a comparison, `&&` or `||` inlined into a half or bf16 addition gave wrong values. On
  CUDA and HIP, one inlined into a narrow or double `max` or `min` failed to compile
  (gh-ocannl-2808).
- A bf16 or fp8 `where` on cc with `narrow_compute_f32=false` read a condition of 0.5 as false. On
  CUDA, an fp8 `where` turned a stored infinity into 57344 (gh-ocannl-2868).
- On Metal, `max` or `min` of two comparisons failed to compile when the comparisons were inlined
  (gh-ocannl-2729).
- A guard or `where` decided at compile time could use another precision than the device's and pick
  the wrong branch, as for `double` code on Metal or half literals that round to zero
  (lukstafi/ocannl-staging#3008, lukstafi/ocannl-staging#3052, lukstafi/ocannl-staging#3069).
- `%cd` dropped an `if`, `match`, `let open` or `let module` around a `.value`, `.grad` or `.merge`
  operand, and its temporaries could capture a user's variable of the same name (gh-ocannl-2918,
  gh-ocannl-2956).
- Compiled code with `%op` and `%cd` type-checks without `open Base`, and when the program shadows
  `String`, `Int` or `Float` (gh-ocannl-3028, gh-ocannl-3108).
- `Train.to_routine` and `Train.init_params` crashed on a slice of a virtual tensor
  (gh-ocannl-2921). Reading back a slice that has its own buffer works (gh-ocannl-2955).
- Shape inference could run without end on some contradictory programs, and refuse a valid one, when
  a tensor was broadcast into rows of different lengths (gh-ocannl-2981, gh-ocannl-2982,
  gh-ocannl-2985, gh-ocannl-2986).
- Shape inference depends less on the order of constraints: element totals, minimum sizes,
  concatenations and size-1 axes. Most cases were reproduced only on hand-built constraints
  (gh-ocannl-2916, gh-ocannl-3000, gh-ocannl-3001, gh-ocannl-3053).
- Loops scheduled `Vectorized` without a proof that iterations are independent run serially. With
  GCC 15.2 on x86 a hand-built one gave 15 of 16 cells wrong (gh-ocannl-2762, gh-ocannl-2720).
- Hand-written schedules that computed wrong values are refused: several uses of `Fuse_epilogue`,
  `Split_reduce` after an unroll, and `Stage` of a tile that other threads move (gh-ocannl-2915,
  gh-ocannl-2851, gh-ocannl-3220).
- An appending `Persistence.save` refuses a damaged checkpoint whenever `load` would; it could
  silently rewrite one. After a refused load, loading a good file with the same ids works
  (gh-ocannl-2682, gh-ocannl-3217).
- Two domains opening a GPU device at the same time could raise `Lazy.Undefined` or corrupt the
  memory tables. One context is still not to be driven from several domains (gh-ocannl-2746,
  gh-ocannl-2693, gh-ocannl-2791).
- On CUDA and HIP, a buffer the driver refused to free was lost until exit; a later release now
  frees it (gh-ocannl-2792). Captured graphs are destroyed before their stream at exit
  (gh-ocannl-3073, gh-ocannl-3100).
- An upload near the device's memory limit no longer fails for asking a larger shared buffer than
  the tensor needs (gh-ocannl-2749).
- On discrete AMD GPUs the tuner timed kernels without the queue alignment it was meant to have, so
  timings could be off by about 40%. Schedules cached that way are searched again (gh-ocannl-3095).
- On AMD, `hip_printf_fifo_size` made the device fail to open. It now warns once and keeps ROCm's
  size (gh-ocannl-2747).
- Ctrl-C, out-of-memory and stack overflow end a tuning search or a compile, where they could be
  taken for a failed candidate. An interrupted cc compile removes its temporary files
  (gh-ocannl-2793, gh-ocannl-2760, gh-ocannl-2850).
- Loops near the 32-bit index limit, and cell or byte counts past the integer range, are refused or
  computed correctly. They could wrap around or skip a chunk (gh-ocannl-3157, gh-ocannl-3204,
  gh-ocannl-2931).
- Routine logs (`debug_log_from_routines`) show the source line of every store, and tell apart nodes
  that share a label (gh-ocannl-2660, gh-ocannl-2855).

### Measured performance and limitations

- No benchmark report was made for this release: the README's comparison with PyTorch and tinygrad
  is still the 1.2 tag's, of November 20. The figures below compare one change with the code just
  before it (gh-ocannl-3249).
- Untuned `gpt2_mini` inference step, batch 8x128, RTX 5070 Ti Laptop, with `model_default_schedule`
  and `model_default_tensorize` on: f16 4.20 to 2.25 ms, bf16 4.17 to 2.25 ms. The training step did
  not change (gh-ocannl-1663).
- One kernel, the fused q/k/v projection, untuned, `model_default_schedule` on: 0.64 to 0.74 of its
  former time at three of five sizes on an RTX 5070 Ti Laptop, 0.39 to 0.70 at four of five on an RX
  7700S. No whole step was timed (gh-ocannl-3209).
- Winograd under `approximate`, untuned `cifar_resnet` training step at batch 64, over direct
  convolution: 0.85 on an RTX 5070 Ti Laptop, 0.84 on an RX 7700S, level on an AVX2 CPU, 1.04
  (slower) on the GPU of an M4 Max (gh-ocannl-1548, gh-ocannl-3211).
- One fp8 matrix multiply (8192x32x4096), untuned, RTX 5070 Ti Laptop: 0.471 to 0.169 ms. On an RX
  7700S the kernel is the same as before (gh-ocannl-2543).
- Tuning one `gpt2_mini` kernel, compilation included, takes 6 to 8% less time on an RTX 5070 Ti
  Laptop and 18 to 19% less on an RX 7700S, with the same winners (gh-ocannl-2576).
- An appending `Persistence.save` that keeps 16.8 MB of tensors allocates 1.18 MB, where it loaded
  them all: 16.9 MB (gh-ocannl-2761).
- Known limit: an initializing accumulation is not protected when its operand is itself computed
  from the target and inlined. Nothing reports it; request `Materialize` for that operand
  (gh-ocannl-3264).
- Known limit, as in 1.2.1: assigning a permutation of a tensor to itself with `=:` (`m =: id m
  ~logic:"ij => ji"`) gives a partly overwritten result, with no error (gh-ocannl-3246).
- Known limit: on a GPU, an untuned training step of a convolutional network at batch 1 runs the
  gradients of its convolutions on one thread. Tuning avoids it (gh-ocannl-3278).
- Known limit: on HIP, a Ctrl-C that arrives while memory is being reclaimed can be lost; press it
  again (gh-ocannl-3302).

## [1.2.1] -- 2026-12-04

> Soundness and evidence. The December 2 beta (tag `1.2.1-beta`) was a feature freeze, and the final
> release adds only dependency pins and regression fixes: the regressions an older NVIDIA GPU
> (sm_86) and native Windows turned up on December 2 (gh-ocannl-2609, gh-ocannl-2612,
> gh-ocannl-2613, gh-ocannl-2614), and a value setter that wrote the gradient (gh-ocannl-2650).
> 1.2.1 does not wait for opam and is not submitted there: its satellite packages come from pinned
> git tags, and v1.3 is planned as the first release in the opam repository. 637 issues were
> completed between 1.2 and the beta, 208 of them in repository tooling. Results that were silently
> wrong now compute or are refused: concatenations that wrote zeros or the wrong operand, random
> draws that repeated values along axes they should fill, host writes and optimizer steps a later
> run would silently undo, a CUDA TF32 schedule the tuner could crown with 393 of 6,144 cells wrong,
> Metal miscompiling thread-private bf16 arrays, and a family of integer and narrow-precision
> roundings that moved with placement. Every narrow value now rounds at a stated point that
> placement, schedule and backend cannot move, and on every GPU backend a failure is an error rather
> than a hang or a silent success. Behind the compiler stand an exhaustive inliner oracle (823,764
> programs by default, no findings since its first run) and a 2,000-program random sweep of shape
> inference against an independent oracle. On an M4 Max, the untuned Metal `cifar_resnet` step went
> from 356 to 54 ms over two paired windows and `gpt2_mini_train` f32 from 67 to 48 ms, bitwise;
> bf16 `gpt2_mini_train` on CUDA went from 8.86 to 6.93 ms. The nulls: no benchmark was re-run at
> this head (the 1.2 tag was re-measured on November 20), tensorized untuned seeding regressed every
> GPU and is not adopted, several solver fixes are pinned only on hand-built row stores, and
> master's nightly CI has been red since November 16, on test tooling with no diagnosed library
> defect (gh-ocannl-2300). Existing code should expect new refusals (see `### Changed`), wide f16
> accumulation on CUDA and HIP and wide bf16 on Metal under `auto`, tuned-schedule caches searched
> again, and `cudajit >= 0.9.0`, `hipjit >= 0.3.0` and `metal >= 0.1.2`.

### Dependencies

- `cudajit` (CUDA backend): floor, `conflicts` bound and pin move from 0.8.0 to 0.9.0, whose new
  APIs replace four private bindings and let CUDA destroy its streams at exit (gh-ocannl-1048,
  gh-ocannl-2515). The pin is its tag 0.9.0.1, which no longer releases a context a stream still
  uses on OCaml < 5.5, and links each Windows CUDA toolkit through its own junction.
- `hipjit` (HIP backend): the depopt floor and `conflicts` bound move from 0.2.0 to 0.3.0, pinned to
  its tag 0.3.0.3, which also builds against ROCm 6.3 and older and the Windows HIP SDK 6.4. hipjit
  0.3.0 loads `libamdhip64` and `libhiprtc` at first use instead of linking them, so an executable
  linking it starts on a machine without them (gh-ocannl-1349). It depends on `conf-hip` and
  `conf-hip-config`, which are not in opam-repository yet; the README's Usage section gives the
  commands that pin them (`lukstafi/ocannl-staging` PR #2504).
- `metal` (macOS): a new floor of 0.1.2, released on opam on December 2 and no longer pinned;
  0.1.2 releases the runtime lock while waiting and reports command-buffer errors (gh-ocannl-2090,
  gh-ocannl-1672).
- `ppxlib`: the ceiling moves from `< 0.39.0` to `< 0.40.0`, with no source change (gh-ocannl-695).
- Installed through `pin-depends` on fixed git revisions, because opam does not carry them at
  these versions: `cudajit` 0.9.0.1 (0.9.0 is submitted as ocaml/opam-repository#31375), `hipjit`
  0.3.0.3 (0.3.0 with `conf-hip` and `conf-hip-config` is submitted as
  ocaml/opam-repository#31376), `dataprep` at its new tag 0.1.0, and `notty-community` at a fork
  commit carrying Windows console support (ocaml-community/notty-community#12).
- `ppx_minidebug` is no longer pinned: its floor moves from 3.0.0 to 3.2.0, released on opam.
  `notty-community`'s floor is corrected from 2.4.0, which no release has, to 0.2.4.
- OCANNL itself is not on opam at 1.2.1. The README's Usage section gives the `opam pin add`
  command that installs a release tag.

### Added

#### Shape inference and the syntax extensions

- `%op` and `%cd` spell more of the DSL:
  - `TDSL.O`/`NTDSL.O` bind the alphabetic binary names `add`, `sub`, `mul`, `div`, `lt`, `le`,
    `eq` and `ne` (`mul` and `div` are pointwise), curried or uncurried, each taking `?label` like
    its infix twin. Other alphabetic names stay ordinary OCaml calls, so a local integer `max` is
    no longer handed a `?label` (gh-ocannl-2057).
  - The ternary einsum is a named form: `TDSL.einsum3`, `NTDSL.einsum3` and their `O` forms, so
    `einsum3 "ij; jk; km => im" a b c` works in `%op` and `%cd` (`lukstafi/ocannl-staging`
    PR #1909).
  - A `%cd` assignment takes a trailing capture list on a literal `~logic` einsum spec, at every
    arity (gh-ocannl-2168).
  - `{ w = !. x }` and `{ w = !.. n }` are constant inline declarations of inferred shape, as
    `{ w = 5.0 }` is (`lukstafi/ocannl-staging` PR #2140).
- `Tensor.ndarray`, `TDSL.ndarray`, `NTDSL.ndarray` and `Tensor.term_init` take `?prec`, fixing the
  value precision at construction, so a `double` source above `limit_constant_fill_size` is no
  longer ingested through single precision. A precision conflict on such a node names its
  initialization data and the constructor remedy (gh-ocannl-2173).
- `test/operations/shape_program_sweep`, a program-level random test of shape inference: 2000
  seeded expression DAGs, most of them branching, over constants, literals, draws, parameters,
  pointwise, unary, compose, `stretch` and `einsum1` specs, plus fixed programs, each node's shape
  judged against an oracle sharing no code with `Row` or `Shape`. A sample of accepted programs is
  executed on cc, and each draw must hold as many distinct values as its oracle shape has cells.
  Known discrepancies are a named list, and an entry that stops occurring fails the test
  (gh-ocannl-2181, gh-ocannl-2270). `test/operations/dropout_mask_varies` pins that
  `Nn_blocks.dropout`'s mask and draws behind `+ 1`, `- 0.5` or `2 *.` vary per element
  (gh-ocannl-2185).

#### Lowering, lifetimes and host writes

- `Context.set_values ~persist:true` declares that a host write should last. From then on
  `Context.run` refuses, before launch, any routine of the lineage whose forward code would
  recompute that buffer without reading it, whether that routine was compiled before or after the
  write. The protection ends at the next non-persisting write from outside a run (`set_values`
  without the flag, `from_host`, `set_value`, `copy`, and so a checkpoint restore) or when the
  buffer is released (gh-ocannl-2155).
- `Assignments.comp` has a `persists` field: the nodes whose writes are meant to last across runs.
  `Train.sgd_one`, and so `sgd_update`, sets it. `Assignments.persisting nodes comp` marks a
  hand-written `%cd` step (gh-ocannl-2027). The queries behind the new refusals are public too:
  `Assignments.forward_recomputed`, `persists_undone`, `accumulates_from_zero` and
  `collect_value_reads`, which lists a program's source-value reads, slice parents included
  (gh-ocannl-1998, gh-ocannl-2013, gh-ocannl-2205).
- `%cd` `{ x; zero_valid = true }` declares that allocation's zero is a correct starting value for
  state a routine reads before writing it. Under `debug_fill_fresh_outputs`, which the test suite
  turns on, an undeclared embedded node read before it is written now starts from the fill (NaN),
  so a reduction that lost its init shows. The same goes for a liveness-aliased buffer. An
  accumulation that opens with `=+`, `=-` or `=||` needs no declaration (gh-ocannl-1966,
  gh-ocannl-2013).
- Debug and soak keys:
  - `debug_gc_backprop_roots` forces a full major GC where a reclaimed consumer can hand back
    gradient zeroing (gh-ocannl-2062).
  - `debug_check_retired_solver_vars` refuses any read of a row-solver variable older than the
    last closure. It is on across the test suite (gh-ocannl-1859).
- Inspection accessors:
  - `Context.buffer_location` gives a node's `(pool_id, offset)` (gh-ocannl-2051).
  - `Context.ledger_census` gives the per-table sizes of the execution ledger (gh-ocannl-2063).
  - `Row.solver_census` gives the size of each solver table (gh-ocannl-1859).
  - `Context.routine.render` is a per-routine census of how each loop and store rendered
    (`C_syntax.render_summary`; gh-ocannl-724).
- `Context.add_release_hook` checks that the context is live and registers the hook atomically
  (gh-ocannl-2547).
- One constructor for routine artifact names, `Utils.routine_artifact_path` /
  `routine_artifact_name`, used by every `build_files/` writer and reader. There is also a CLI,
  `tools/routine_artifact.exe`, that resolves or copies a routine's artifact without triggering
  startup cleanup (gh-ocannl-2549).
- Evidence for the inliner and the renderer:
  - `test/operations/virtual_inliner_oracle` is an exhaustive parity oracle over small hand-built
    programs. Each program runs through both arms of the real `optimize`. The results go to a
    test-side IR interpreter and to an independent integer replay. Its strict mode bounds-checks
    every address a discarded `Where` arm's scopes would touch. Its grammar now covers nested
    virtual producers, read-initialized sources and initializer chains of depth 1 and 2. A
    stratified set of compiled anchors also catches a planted transpose fault (gh-ocannl-1964,
    gh-ocannl-2077, gh-ocannl-2146, gh-ocannl-2202, gh-ocannl-2249, gh-ocannl-2259).
  - `test/operations/where_scope_generator` is a property-based `Where`/scope generator. It checks
    the order in which scope definitions are emitted against the kernel text, and checks values
    against a strict-interpreter twin (gh-ocannl-2250).

#### Numerics and precision

- `metal_fp_contract` (`auto` | `off`, default `auto`): `off` puts `#pragma STDC FP_CONTRACT OFF`
  in the Metal kernel header, so `a * b + c` keeps two roundings and a `Tile_mma` scalar fallback
  computes as the serial loop does. An explicit `fma` stays fused. `profile=reproducible` pins it
  `off`, `approximate` states `auto`, and the `off` regime is part of Metal's schedule-cache
  identity. With it, the reproducible profile pins contraction off on all four backends
  (gh-ocannl-1836, gh-ocannl-2406). `fp_licence_values` now checks placement neutrality and
  single rounding on cc, CUDA, HIP and Metal under those pins (gh-ocannl-2459).
- CUDA tensorizes uniform-f16 contractions under the wide f16 policy on sm_70–79. Fragment
  (`wmma`) kernels need sm_70, and per-statement code on sm_75–79 uses a new
  `mma.sync…m16n8k8…f32.f16.f16.f32` arm (`Cuda_mma.M16n8k8_f16`), not scalar code. bf16, tf32
  and m16n8k16 still need sm_80. Only rog's sm_120 executed the arm, through
  `Cuda_mma.with_resolution_ceiling`, where it equals m16n8k16 and the serial loop bit for bit.
  The floors come from the driver's PTX assembler, and no sm_70–79 device ran anything
  (gh-ocannl-2251, gh-ocannl-2284).
- Test ratchets for numeric claims, so a green numerics test means what it says (developer-facing):
  - `exact_partials_ratchet` also recognizes any-order and short exactness premises
    ("exact partials", "exact in any order", …). `premise_ratchet` (`Test_scan.Premise_scan`)
    counts each `Ll_test.exact_partials` application and requires it to be checked against the
    operands' own data and an executed reference. The 20 premises recorded before the rule, and
    the 12 any-order premises the new reader found, are now derived (gh-ocannl-1826,
    gh-ocannl-2227, gh-ocannl-2272, gh-ocannl-2194).
  - `fp_contract_pin_scan` reads bitwise comparisons from code, including through claim-helper
    parameters and `List`/`Array` callbacks, not only from claim wording. The 10 subjects it newly
    found are pinned or marked (gh-ocannl-1851, gh-ocannl-2230).
  - `verdict_ratchet` catches hand-rolled tolerances in loop-carried refs, piped or applied
    `max_elt`/`reduce`/`fold_*` reductions, and `Ll_test.close`/`same`, which now report the
    worst cell through `Verdict` (gh-ocannl-1837, gh-ocannl-2122).
  - The `@policy-invariance` alias holds every test that names `Ir.Numerics` or a `Test_utils`
    policy wrapper, and `env_var_deps` keeps the alias in step with that set. The daily sweep runs
    it on cc and Metal under each non-default `fp16_arithmetic`/`bf16_arithmetic` mode. The first
    run found three legs that did not pin the default policy, now fixed, and `reduction_forms`
    joined the alias once its reference modelled narrow SIMD folds (gh-ocannl-1104,
    gh-ocannl-2403, gh-ocannl-2457).
  - Exact claims replace unmeasured rounding allowances. `coalesce_numerics` and
    `schedule_strided_1x1` are bitwise on HIP with contraction off. Strided-1x1 segmentations are
    bitwise on CUDA (RTX 5070 Ti Laptop), HIP and Metal (M4 Max). CUDA and Metal whole-routine
    seeds keep the allowance (gh-ocannl-1835, gh-ocannl-2273).

#### Backends and devices

- A host-side bound on GPU waits, and a device that ran past it refuses further work
  (gh-ocannl-2134, gh-ocannl-2192):
  - `Context.await_within ctx ~seconds` is `sync` with a wall-time bound. It returns `false` when
    the bound passes first. The device is then marked for the rest of the process: every later
    `sync`, read or `release` on it raises `Ir.Backend_intf.Device_wedged` at once instead of
    blocking behind the abandoned work.
  - The mark sits below the transfer helpers, so device awaits, event syncs and queued cross-device
    waits refuse too. Cleanup stops before freeing pools that the abandoned work may still write,
    and leaks them on purpose.
  - The autotuner bounds every timing wait at max(60 s, 20 × depth × the per-launch reference time).
    An expiry is a typed decline (`Schedule_outcome.Wait_bound_expired`, stage `wait_bound`). As
    with a reported GPU hang, the search counts it once and then ends. There is no device recovery
    (gh-ocannl-2133, open). On cc a routine runs inside `run`, so cc has no wait to bound.
- `Autotune.outcome` gains `Searched_untimed` (printed `searched-untimed`) for a search that
  completed but timed nothing because every candidate and the serial baseline were refused. This
  happened on Metal. The report no longer reads as an ordinary `Searched` with `best_ms = inf`. The
  routine returned is still the plain untuned default (gh-ocannl-2310).
- CUDA page-locks recurring host uploads. On its second host-to-device transfer, a caller-owned host
  array of at least `cuda_host_register_min_bytes` (default 4 MiB, `0` disables) is registered with
  the driver. It is unregistered by its GC finalizer, or at exit once every stream is torn down.
  This applies only to discrete devices, never to one-shot uploads, and adds nothing to the schedule
  cache's identity (gh-ocannl-1854; through cudajit's `Cu.Host_memory` since gh-ocannl-2515).
- cc runs schedules that use workgroup-shared staging and `Workgroup_barrier` by fissioning them
  serially at the barriers, instead of refusing them at compile. A hand-applied GPU schedule can now
  be checked by value on a CPU-only box. Production cc schedules never emit these, so their code is
  unchanged. The executed parity legs of about 20 GPU-sketch and staging tests now run on cc
  (gh-ocannl-678, gh-ocannl-2524).

#### Performance, search and measurement

- Reporting-only matrix-unit ceilings for the benchmark report's `kernel %peak` column:
  `hardware_limits` carries `mma_peak_f16`, `mma_peak_bf16`, `mma_peak_tf32` and `mma_peak_fp8`
  with their provenance, overridable by `model_peak_mma_{f16,bf16,tf32,fp8}`. A partially
  tensorized or mixed-format kernel reports no ceiling, and Metal's tensorized kernels use the
  scalar `model_peak_flops`. They never feed ranking, pruning or the schedule cache (gh-ocannl-1092).
- A routine's `compiled_kernels` field holds each linked kernel's static workgroup-shared bytes as
  the Metal, CUDA or HIP driver reports them, rounded to the backend's
  `workgroup_reporting_granule` (16 B on Metal, 1 B on CUDA and HIP).
  `test/operations/compiled_workgroup_bytes` holds every proposed seed's compiled figure to at most
  the schedule's charge: all 164 Metal and 84 CUDA kernels matched it exactly (gh-ocannl-1530,
  gh-ocannl-2426, gh-ocannl-2515).
- CUDA's `get_global_debug_info` reports `stream_pool_reserved_bytes` and
  `graph_pool_reserved_bytes`, the driver's retained pool backing beside the slab bytes
  `Context.get_used_memory` reports (gh-ocannl-2323).
- Under `prefix_scan` (on in `approximate`), the cummax/cummin backward is one O(n) reverse scan
  per row, keeping the tie rule (every position attaining an extremum takes its whole gradient),
  and a triangular mask given as an `ndarray` literal is recognized. A mask built by `NTDSL.init`
  stays declined, since its host data can change under the compiled routine (gh-ocannl-1858).
- Measurement tools: `BENCH_OCANNL_TREE` lets the current benchmark driver time another tree's
  runners in the same window (gh-ocannl-2008); a drift-control arm repeating geometry A in the
  register-tile A/B (gh-ocannl-1261); whole-step select benchmarks `bench_cuda_select` and
  `bench_metal_select` (gh-ocannl-2281, gh-ocannl-2326, gh-ocannl-2400, gh-ocannl-2499); and a
  standalone Metal MMA tile probe, `metal_bf16_tile_probe` (gh-ocannl-2322, gh-ocannl-2373).
- `OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE=1` makes every `Tile_mma` decline to the scalar
  fallback, so each tensorization-census claim has a reproducible negative control. The schedule
  cache's codegen tag changes only while it is on (gh-ocannl-1308).

#### Testing and evidence

- `Utils.state_config` (with `unstate_config`, `stated_config`, `with_stated_config`): a program
  states a configuration key for its own process above the config file, the environment and any
  profile, so a test that sets the key it tests can no longer be silently outranked by an ambient
  `OCANNL_<KEY>`. It raises `Invalid_argument` when the command line sets the key to a different
  value, and for keys read only while the library initializes, where a statement would change
  nothing (gh-ocannl-2354, gh-ocannl-2395). `config_statement_scan` refuses the old
  `Hashtbl.set Utils.config_file_args` idiom under the test trees.

### Changed

#### Shape inference and the syntax extensions

- A concatenation spec with no meaning is refused when the operation is built, at any size and
  before inference writes anything, so the session stays usable. Some of these computed silently
  wrong values (see `### Fixed`); `docs/syntax_extensions.md` § "What a concatenated axis cannot
  say" lists the forms (gh-ocannl-2017, gh-ocannl-2087, gh-ocannl-2167, gh-ocannl-2198):
  - one tensor's axes needing two components of one concatenation (`p^q => p, q`, `a, b => a^b`),
    also through a shared label (`a^b; a^c => b, c`);
  - a result concatenation none of whose components an operand names (`a => 2^3`). To broadcast
    the reduced operand, write a plain axis and size it: `x ++ "a => b" ["b"]`;
  - `++^` operands out of segment order (`(x, y) ++^ "b; a => a^b"`);
  - a concatenation listing one component twice (`a => a^a`): pass the tensor once per copy,
    `(x, x) ++^ "a; b => a^b"`. Integer components may repeat;
  - one tensor's concatenated axes sharing a component unless they are the same concatenation
    (`a^b, a^c => a`, which computed an undocumented block diagonal). `a^b, a^b => a^b` stays
    legal, as that axis's diagonal.
- A block that cannot be filled from the operands it has gets its own refusal, naming the spec,
  result, segment and missing operands and suggesting `(x, y) ++^` or `+* "a^b; a^b => a^b"`;
  "Ambiguous indices in concatenation" now means only that two blocks fill one position
  (gh-ocannl-2088).
- Underspecified parameter shapes are refused whatever the initializer: an initializer fills a
  parameter, it does not size one. Refused now: a parameter axis that only a fixed index sizes
  (also under `uniform1`); a lone `{ p }` (it closed to `|1`), `neg { p }`, or a parameter beside a
  constant; `[1;2] + ({ w } * { x })`, as a forgotten hidden dimension (it gave `w` two outputs and
  `x` none); an unused parameter of unspecified shape, at closure. State the axes (`o = [1]` for a
  one-value parameter) or add a use that sizes them; omitted batch and input rows may still close
  empty (gh-ocannl-2236, gh-ocannl-2126).
- A draw whose use site has a symbolic extent is refused, also through a chain, as a draw on a
  symbolic axis already was. Before, a draw with a batch axis of 4 could fill a 6-extent axis by
  repetition with no error. Use `uniform1` for such an axis (gh-ocannl-1961).
- A padded window whose kernel nothing sizes is refused, naming the kernel and the spec: when the
  spec and captures alone condemn it, at construction (at the definition under a scheme); when only
  the result carries the kernel, at closure, at any stride. At stride 1 such a program used to run
  as a 1-tap window. An explicit `Shape.set_dim k 1` stays a size (gh-ocannl-1983).
- Further refusals that replaced crashes or silent drops: a concatenation with a symbolic-extent
  component, by name at projection inference (it hit `assert false`; gh-ocannl-1971); an unsized
  concatenation component at closing, "closure does not guess one" (gh-ocannl-2159,
  gh-ocannl-2418); a row lower bound still joining a dimension variable with a symbolic dimension,
  window or concatenation when rows close, "Row GLB cannot join a dimension variable with a ...",
  where the solver kept the variable and dropped the bound (no test program reaches it;
  gh-ocannl-2269); `set_equal` on two closed row capture references decides at the call, naming
  both and writing nothing (gh-ocannl-1969).
- New ppx-time refusals, each naming its fix:
  - a literal capture label absent from its spec (`x ++ "ab => a" ["ab"]`), at the capture,
    quoting the spec and the multichar repair; direct `Operation` calls keep the runtime check
    (gh-ocannl-2163);
  - an inline declaration field or initializer naming a binder of the `%op` body (`let`,
    `match`/`function` case, `for`, exception or `let*` pattern), since the declaration is lifted
    above it; and a body binder shadowing a parameter bound before `()`, which used to read the
    parameter silently (gh-ocannl-2058, gh-ocannl-2166);
  - an unlabelled parameter read by a named form's literal spec, or passed to `Float.of_int`,
    `float_of_int` or `Int.to_float`: "Label it (~x)", joining 1.2's stride, `!.` and `**.` cases
    (gh-ocannl-2060);
  - `%cd ~logic` shortcuts: a capture list on `"."`, `"T"` or `"@"`, a unary `"@"`, and a binary or
    ternary `"T"` (gh-ocannl-2168).
- Rows close by role, not by hop count. A row's lower bound travels along every variable-to-variable
  bound; a row that resolves at its use sites (a draw, a parameter, a `stretch`, a leaf) closes to
  that bound with axes of its own, an operation result closes after its arguments, and a row solved
  by an equation passes the role to the axes it absorbs. The guesses that fired only on a
  re-processed bound are gone, so a solve no longer depends on whether a bound was stated twice.
  Draws and parameters can take more axes than before, and printed schemes show relations the old
  join dropped (gh-ocannl-2126, gh-ocannl-2141, gh-ocannl-2142, gh-ocannl-2180, gh-ocannl-2247).
- Concatenation semantics:
  - Segments correspond by label, so an assignment's slots may list them in other orders and
    subsets: `a^b^c => a^c` drops a segment (zero gradient), `a^c => a^b^c` leaves one unwritten
    (zero under `++`, prior contents under `%cd` `=:`). These died at lowering (gh-ocannl-2087).
  - An operand-side concatenation no result component names is a reduction over all its cells
    (`2^3 =>`, `p^q =>`), and every other access sees a plain axis of the summed size
    (gh-ocannl-2017, gh-ocannl-2019).
  - A concatenated axis takes its components' one named basis, else `default`; integer components
    carry `default`, so `x_rgb ++ "2^3 => "` is refused while `2^a => a` is accepted with `a`
    taking `rgb` (a documented short-term rule). The solver had dropped one side's claim in several
    arms, so verdicts depended on constraint order; some hand-built stores it accepted are now
    refused, no test-suite program changed outcome (gh-ocannl-2093, gh-ocannl-2191).
  - A component may be sized 0 only where the spec lets it be empty: arithmetic and the
    variables-only pairing never size another component to 0, a stated 0 for one is refused, and
    closure guesses 0 only for `++^`/block components (gh-ocannl-2316, gh-ocannl-2368,
    gh-ocannl-2418).
- Shape errors say where, and quote what was written:
  - a scheme refusal names its `%op` application site, `applying the shape scheme <f> to <args>
    in the %op application at <file>:<line>: ...`, and so do trace, definition-check and
    failed-rewind errors; `Tensor.Scheme.instantiate ?here` names a site too. An application in
    plain OCaml, outside any `%op` application, still names none (gh-ocannl-2007, gh-ocannl-2164);
  - refusals quote the einsum spec as written, not the ppx's re-rendering; a spec rebuilt at run
    time is quoted as `"<source>" (evaluated as: "<exec>")` (gh-ocannl-2163);
  - a size clash between differently tagged dimensions reports `different sizes`, not
    `different bases` (gh-ocannl-2132); a multi-letter capture label meeting a single-char spec
    gets a multichar hint (gh-ocannl-2092); the one-variable occurs check explains that einsum
    does not broadcast an operand into its own slot (gh-ocannl-2036);
  - two windows over one input whose strides divide neither way, with nothing sizing either, name
    both windows and the widths that fit both, not a bare `mismatch` (gh-ocannl-2040); "exceeds
    resolved padding" names the operand and the remedy for how its layout was committed, such as
    `Nn_blocks.max_pool2d_copy` for a padded max-pool (gh-ocannl-2041); an undecidable total over a
    concatenated or unpadded-window axis asks for its parts to be captured and sized
    (gh-ocannl-2127); a fixed-index hidden-dimension refusal names its spec at any
    `max_shape_error_origins` (gh-ocannl-2044), and that key no longer affects how the solver runs,
    only error text (gh-ocannl-2000).
- Held capture sizes are checked against each other before any basis is committed, so a numeric
  contradiction through a capture is refused at the checked application (at the definition for a
  fixed-width `set_dim`), not at closure (gh-ocannl-2204). `Shape.set_dim` claims a size only, so a
  captured axis keeps its basis, and `Shape.set_equal` carries a solved dimension's basis
  (gh-ocannl-2131).
- `%op` labels: `~label` without `()` now reaches the result's label (it was accepted and ignored),
  and with `()` the result takes the binding's name then the application's label (gh-ocannl-1987,
  gh-ocannl-2059).
- Printed schemes relate arguments that only an eliminated intermediate relates, print the
  relations a lower bound's variables carry, and order relations on name-independent keys;
  `cross_entropy_loss` and `cross_attention` print relations they lost, and printed schemes in
  goldens move (gh-ocannl-1988).
- An `init` leaf's node `dims` and `padding` are lazy over its shape, so forcing them on an open
  `init` leaf closes the session, as for any other leaf (gh-ocannl-1982).

#### Lowering, lifetimes and host writes

- More writes that a later run would silently undo are refused. Each refusal names the node and
  the routine before anything is written:
  - `Context.from_host`, `set_values` and `set_value` refuse a node whose forward `Fetch` a routine
    of the lineage carries. A seed written before the forward is compiled stays legal (gh-ocannl-1959).
  - Host writes to a marked literal are refused at any size, including before compilation. Above
    `limit_constant_fill_size`, a hoisted schedule used to keep reading the registered values: all
    32 cells were wrong after an accepted write. For values a host or routine updates, build the
    node data-backed or make it a parameter (gh-ocannl-2021).
  - `Context.compile` refuses a computation whose non-`Fetch` writes reach a host-constant literal,
    directly or through a slice view, in either compile order (gh-ocannl-2104).
  - `Context.copy` into a node that the destination lineage fetch-defines is refused unless the
    copy brings the fetch's own value: the source holds no buffer of the node, or its buffer was
    last written by the source lineage's fetching routine (gh-ocannl-2022).
  - An optimizer step on a computed node (or a view of one) that a forward recomputes is refused
    everywhere, not only in `Train.sgd_update`:
    - `Context.compile` refuses a routine that both steps and recomputes the node.
    - `Context.run` refuses re-running a separate forward over a buffer that still holds a
      persisting step's value.

    A value the forward builds on keeps its steps: a running statistic, a `=+` node, or a node
    computed once before the steps. Bare `sgd_one` steps and hand-written steps are covered
    through `persists` (gh-ocannl-1998, gh-ocannl-2027).
- An embedded node that a routine only reads and nothing wrote used to read allocation's zero. It
  is now refused like any uninitialized input. The library's own random seed is the exception:
  every forward handout and `Tensor.init_params` prepend the fetch of each registered seed literal
  they read and do not write. This works whichever seed singleton is current, including seeds
  captured under `with_saved_random_seed` or replaced by `set_random_seed`. Replaying an immutable
  seed changes no draw (gh-ocannl-2023, gh-ocannl-2119, gh-ocannl-2157).
- A reclaimed backprop root hands its leaves' gradient zeroing back, so a loss built after a
  dropped forward-only consumer zeroes `w.grad` itself. The gh-ocannl-1744 rule now reads "the
  first-constructed consumer that can still run". The outcome depends on GC timing: a consumer
  dropped but not yet collected still causes the old refusal. `Gc.full_major ()` before building
  the next loss settles it, and `Train.zero_params_grads` works in both states (gh-ocannl-1804).
- New compile gates name a malformed program instead of failing in the backend compiler or reading
  out of range:
  - `Low_level.validate_local_binders` refuses access to a scope local that nothing binds, that
    is not lexically visible, or that comes before its `Declare_local` in the same block. It runs
    a second time after `collapse_exact_scopes`, which closes two false acceptances
    (gh-ocannl-1973, gh-ocannl-2050, gh-ocannl-2100, gh-ocannl-2213).
  - `Low_level.unbound_local_violation` refuses a scope local read outside its defining body.
    `Low_level.validate_guarded_reads` refuses a read that provably leaves its buffer when only a
    gate or a value condition protects it. It runs at `optimize_proc` entry and at the compile
    exit (gh-ocannl-2258).
  - `Low_level.validate_lane_bounds` (static, every backend, no key) refuses a packed-uniform
    lane extract `Mod (_, K)` whose fixed `K` exceeds the rendered precision's lane count. Dynamic
    lane operands stay with `debug_check_lane_bounds`, which is cc-only and now says so on stderr
    once per process on CUDA, HIP and Metal (gh-ocannl-1990, gh-ocannl-2412).
  - A materializing `Schedule.Unroll` treats a dead loop as a no-op. A live trip count above
    `Schedule.max_unroll_copies` (4096) is refused with a typed error before any body is copied
    (gh-ocannl-2031, gh-ocannl-2099).
- Schedules over hand-built or `?prelowered` routines check scope purity:
  - `Schedule.apply` and `schedule_legality` refuse a non-empty schedule whose entry program
    hides a tensor write in a scope body, before the first op runs. On the base,
    `[Privatize; Retype Grid]` applied cleanly to such a program and split its accumulation across
    threads (gh-ocannl-2314).
  - `Fuse_epilogue` refuses an impure scope body. The post-op gate now exempts only the kinds of
    violation already present in the input, so a pre-existing hardware loop no longer masks a
    hidden write added later (gh-ocannl-2266, gh-ocannl-2417).
  - The single-op probes keep their exemption by decision (gh-ocannl-2367). No shipped schedule
    chain reaches these shapes (gh-ocannl-2366).
- Compilation no longer depends on OCaml evaluation order or node creation order:
  - The passes that mint or deduplicate scopes walk operands left to right, conditions before
    bodies. Scope numbering, the order of definitions and which CSE copy survives can change in
    emitted text and in `.ll` logs. No logged value moved (gh-ocannl-1974, gh-ocannl-2052).
  - Padding resets and schedule-cache digest companions follow program order (gh-ocannl-1974).
  - The layout planners order each group by first access in the routine's raw code
    (`Low_level.layout_order`) (gh-ocannl-2051).
  - `Tensor.init_params` orders initializers by dependency, so parameter pool offsets match
    across creation orders (gh-ocannl-2158).
  - The inline fan-in guard condenses cycles and charges each one as a unit, so its result no
    longer depends on traversal order (gh-ocannl-1962).
- The inline fan-in guard charges what a cell can actually load, so some consumers that used to
  be inlined are now materialized:
  - every tied select arm is kept, so respelling a `where` no longer moves the charge
    (gh-ocannl-2098);
  - a consumer is charged the maximum over a dependency's alternatives, not just the widest tie.
    The alternatives are kept as an antichain capped at `Low_level.max_fanin_alternatives` (8)
    (gh-ocannl-2128);
  - a read at k distinct sites pays for k alternatives (gh-ocannl-2196);
  - a cell written by an init setter plus a read-modify-write chain counts the whole chain, and a
    re-read already paid at an enclosing level is not charged again (gh-ocannl-2228);
  - a footprint-scoped producer is charged as one load (gh-ocannl-2325).

  With `log_level > 1` the guard prints a `fan-in alternatives:` line for each node.
- `Tensor.random_seeds` now returns the distinct seeds in first-seen order: one integer per seed,
  not one per call (gh-ocannl-1859).
- Startup-only settings (`debug_backend`, the build/log cleanup flags, `device_init_deadline`,
  ...) are refused by name when stated late with `Utils.state_config`, instead of being silently
  ignored (gh-ocannl-2455).
- `Fuse_epilogue` checks dependences over the enclosing loops before fusing, and fuses batched
  k-splits at their last `Partition` segment. `Affine.pair_conflict` now chains equalities
  across axes, so the inner loop of a transposed nested epilogue fuses; a real outer-loop
  dependence is still refused (gh-ocannl-1844, gh-ocannl-2277).
- Conv sites seed and pack at the rounded read's precision, not the master's storage precision.
  An f32 master rounded to f16 packs the rounded values. GPU tile, memory and traffic judgments
  now match the tiles that `Stage` actually builds. Unstaged GPU tiles at rounded virtual-twin
  sites, which `Tensorize` could not compile, are no longer proposed (gh-ocannl-2078,
  gh-ocannl-2080, gh-ocannl-2105).
- Clearer diagnostics:
  - A declared-virtual node refused at store time reports the store-time code and its virtual
    provenance, not a placement collision (gh-ocannl-2048).
  - `Train.to_routine` and `run_once` refuse a nameless computation up front, naming
    `Train.forward t` or a `%cd` `~~("name"; ...)` comment as the fix (gh-ocannl-2314).
  - A forward that a `%cd` reader compiled first has already embedded leads with the replay
    remedy and names the embedding routine (gh-ocannl-2188).
- Source compatibility: `Context.set_values` takes an optional argument now. A bare
  `Context.set_values` passed as a function value needs eta-expansion (gh-ocannl-2155).

#### Numerics and precision

- Narrow accumulation is wide by default wherever a tensor unit would otherwise round at
  different points than the serial loop. Each default now rounds a reduction once, at its store,
  so a tuned schedule no longer changes its value:
  - `fp16_arithmetic=auto` resolves wide on CUDA and HIP: f32 accumulators and the f32-accumulate
    f16 arms. Their f16-accumulate units measured as rounding once per 16-deep block (sm_120) or
    per ordered pair (gfx1151), where the serial loop rounds every step. Metal and cc are
    unchanged. Seeding now takes sites whose accumulator is wider than their storage in every
    profile, as their result stays bitwise. So the untuned f16 `gpt2_mini_train` step stays
    within 1.5% of the narrow arm (10.55 against 10.39 ms on sm_120, 10.00 against 9.91 ms on
    gfx1151). bf16 on CUDA and fp8 on CUDA and HIP are now seeded by default too.
    `gpu_default_seed_narrow_storage` governs only the value-changing reduction sink
    (`lukstafi/ocannl-staging` PR #2010, gh-ocannl-2151, gh-ocannl-2195).
  - `bf16_arithmetic=auto` resolves wide on Metal: f32 serial accumulators, and an f32-accumulator
    `simdgroup_matrix` tile over bfloat operands. On an M4 Max the bfloat-accumulator tile rounds
    once per 8-deep k block, while the serial loop rounds every step. Every seeded bf16 tile now
    equals the serial rendering bit for bit. `bf16_arithmetic=true`, which `approximate` sets,
    keeps the narrow pair, and on Metal it is documented as changing values (gh-ocannl-2029,
    gh-ocannl-2150).
  - `fp16_arithmetic` gains the value `prefer_narrow`, which `performance` and `approximate` now
    set instead of `true`. It resolves as `true` on CUDA, Metal and the CPU backends. HIP floors it
    to its own wide `auto`, because there the f16-accumulate WMMA missed a whole-output checksum by
    7.2% and 82% (gfx1151) and ran 3–5× slower (gfx1102). An explicit `fp16_arithmetic=true` still
    selects HIP's narrow arm (gh-ocannl-2233).
  - A gradient stored at bf16, or at f16 or fp8 where their policy resolves wide, accumulates at
    the backend's accumulator precision across its whole reduction and narrows once, as the
    `auto` policies promised. Before, it rounded every batch row. This covers the plain rendering
    and privatized or seeded schedules. A new optimizer stage, `Low_level.sink_narrow_reduction_loops`,
    moves the cell's loops above the reductions and keeps each cell's contribution order. Values move
    towards the exact sum (gh-ocannl-2362).
    - Convolution input gradients are covered too: one or more independent positive affine axes,
      overlapping or disjoint windows, 1-D and 2-D, and single-term strided or padded axes (`a*i + c`,
      `a > 0`). Each input cell visits its windows and channels in their original order and rounds
      once. Coupled pairs, unproven bounds and more than 64 residue nests still round per step
      (gh-ocannl-2423, gh-ocannl-2464, gh-ocannl-2479).
    - A multi-hit f16/bf16 embedding scatter (`Set_dynamic`) accumulates in an `accum_prec` copy of
      its table and stores back once, so repeated token hits round once. This costs one table-sized
      buffer (about 154 MB for a 50257×768 f32 copy) and two full-table passes per step. fp8 tables,
      and runs with `debug_log_from_routines`, keep per-hit rounding (gh-ocannl-2444).
  - Coverage: the f16/bf16 policy and gradient-sink legs ran on cc, Metal (M4 Max), CUDA (sm_120)
    and HIP (gfx1151, plus gfx1102 for the profile floor). The convolution legs ran on cc, Metal
    and HIP, and on CUDA only for gh-ocannl-2423's first fixtures. The scatter legs ran on all
    four backends.
- HIP's default (`hip_fast_math=true`, also `performance` and `approximate`) adds
  `-fno-reciprocal-math -fno-approx-func -ffp-contract=on -fhonor-nans` to `-ffast-math
  -fno-associative-math -fhonor-infinities`. f32 and half division is now correctly rounded,
  selections honor NaN, and f64 `pow` stays within 2 ulps on the tested grid. Both `fmod` wrappers
  return NaN for a NaN divisor. The switches are part of HIP's schedule-cache identity, so old
  default crowns are searched again (gh-ocannl-1909). The cost is in Measured below.
- Integer constants a slot cannot hold are refused, not stored as an undefined conversion:
  - `simplify_llc` raises the typed `Low_level.Unrepresentable_integer_constant { tn; scope; prec;
    value }` for a non-finite constant, or one whose truncation falls outside the precision's range,
    whatever `check_half_prec_constants_cutoff` says. This refuses, for example, a `where` filled
    with `Nn_blocks.default_mask_fill` (`-inf`) at an integer precision (gh-ocannl-2085).
  - Host fills, point writes, bulk writes and padding of integer nodes raise
    `Ndarray.Unrepresentable_integer_value { prec; value }` under the same rule. Before, uint32
    wrapped silently, int32 was unspecified and byte raised an untyped `Char.of_int_exn`.
    Fractions in range still truncate toward zero (gh-ocannl-2144).
- A narrow-float constant (f16, bf16, fp8) is rounded to its slot's precision once, from f64, while
  lowering, so a literal reads the same on every backend and placement at no run-time cost. On cc
  an off-grid narrow literal now computes with its rounded value, and one too small underflows,
  as on the GPUs: an `eps` of `1e-8` at f16 is 0. The fp16 cutoff judges the literal and its
  rounded value, so `16380`, which rounds onto 2^14, is refused (gh-ocannl-2046).
- Precision inference promotes, and never narrows, to what a value feeds:
  - An initializer's float nodes are at least as precise as their parameter. A `double` parameter
    over the `single` default used to start from f32-representable values, whether its precision
    was explicit, set by `Mixed_prec.with_master_weights ~master_prec`, or inferred from a consumer
    (gh-ocannl-1967).
  - A node no operand states a precision for (a free node) follows its float consumers. In
    `x_double + (uniform () - 0.5)` the `sub` and the draw now compute at double, while
    `x_half + noise` stays single. `Tensor.number` and `ndarray` drop their fp16-cutoff bump. Under
    a half default the bump had turned the lowering check off, so `x_half - 70000.` gave a silent
    `-inf`. Now such a literal at a ≤fp16 slot is refused under every default (gh-ocannl-2028,
    gh-ocannl-2026).
  - `Precision_policy.apply` no longer assigns a parameter's initializer. Under
    `param_prec = Some half` the draw stays at the session default and rounds once. The initial
    values equal those of a parameter made half by hand, all 4,096 cells compared, where they used
    to be a different, coarser draw. Runs with `param_prec = None` (f32 masters) do not change
    (gh-ocannl-2055).
- At f32, cc spells the literals of `Recip`, `Recip_sqrt`, `Not` and the gates as floats, as Metal,
  CUDA and HIP do. A one-statement composition such as `y * (1.0 / x)` now computes in f32, not
  double, so raw cc f32 bits of such compositions can move. A relu-backward kernel timed neutral.
  Metal's floating `Not` is numeric, and CUDA/HIP `Not` use f32 literals (gh-ocannl-2045).
- A narrowing read of a plain load, a cast twin included, renders in-expression as an internal
  `Ops.Round_prec` unop, not a kept scope, so the loop holding it vectorizes and seeds. On a tile
  the pack rounds once per cell. Values are bitwise equal to a materialized twin on cc (arm64 and
  x86), Metal, CUDA and HIP. Tuned cc f16 `mlp_wide` with virtual twins gets its matmul candidates
  back (10 to 57–59), but its shipped step did not move on the two boxes measured (gh-ocannl-1975).
  A link-time-packed panel can also round a NaN-free f32 master to half itself (gh-ocannl-2079).
- `Operation.init` (and `TDSL.init`, `NTDSL.init`) marks its value host-constant by default, so
  init-built masks qualify for constant-data proofs such as `prefix_scan`. A value that a host write
  or routine updates needs `~mutable_:true`, or the write is refused. Parameters clear the mark, and
  gradients stay writable (gh-ocannl-2283).
- When two setters of a node tie on the inline fan-in charge, consumers are charged the union of
  the tied sets, so swapping two setters no longer moves a consumer across
  `virtualize_max_inline_fanin`. The node's own charge is unchanged (gh-ocannl-2047).

#### Backends and devices

- CUDA bounds its launch-time local-memory reservation (gh-ocannl-1872, gh-ocannl-2263,
  gh-ocannl-2515):
  - The driver backs a kernel's per-thread local frame for every resident thread, and keeps that
    reservation afterwards. After a successful launch whose frame × resident threads passes 1/16 of
    device memory, the backend now resets the stack limit. The resets are counted as
    `local_memory_resets`.
  - When a one-thread kernel's private `Local` arrays add up to more than 16 KiB, they move to a
    stream-ordered device scratch buffer. That includes graph capture and replay. This needs
    memory-pool support. Multi-thread launches keep their old placement.
  - The frame size is read at link (`LOCAL_SIZE_BYTES`, JIT spills included), not parsed from the
    PTX. Every CUDA link checks block size, static shared bytes and local bytes against the device.
    A frame no device memory can back is now declined at link (`Thread_scratch`) instead of failing
    as a launch `CUDA_ERROR_OUT_OF_MEMORY`.
  - Graph instantiation goes through the out-of-memory back-off, on CUDA and HIP, and so does HIP's
    kernel launch. A graph launch refused for memory is never retried on its cached exec: retrying
    it faulted on CUDA. Its segments run plainly that once (`graph_launch_memory_drops`).
- CUDA destroys its device streams, and their cached graph execs, at process exit, under the same
  `exit_stream_teardown_timeout` bound HIP has used since gh-ocannl-1036. The CUDA driver reported
  no leak, so this brings CUDA to parity with HIP rather than fixing one (gh-ocannl-1048).
- No private CUDA driver bindings remain: kernel attributes, pool accounting and host registration
  go through cudajit 0.9.0. `Context.compile` keeps each link's kernel census in a new routine
  field, `compiled_kernels`. The census used to be armed only on request (gh-ocannl-2515).
- HIP: an extra compile option that hiprtc rejects (`hip_extra_compile_options`, gh-ocannl-2344) is
  now a fatal `Configuration` error at the first compile, found by compiling a trivial kernel with
  and without the extra options. Before, the tuner declined every candidate as a compiler bug: 16
  attempts in one search on ROCm 7.1 (gh-ocannl-2503).
- Routine-derived file names (sources and IR dumps under `build_files/<exe>/`, cc translation units
  and libraries) use a stem of at most 64 bytes: a readable UTF-8 prefix plus a digest of the full
  name, separated by the reserved `~`. The mapping is the same on every OS. Files of long routines
  are renamed accordingly. Read them through `Utils.routine_artifact_path` or
  `Test_utils.Generated`, which take the full routine name (gh-ocannl-1307).
- The host-capability record behind test reruns now includes the GPU driver identity: the NVIDIA
  procfs version line, and the amdgpu module `version` and `srcversion`. It also includes the macOS
  build and the Metal Toolchain version, so a driver, OS or toolchain update reruns the tests that
  depend on it. No probe opens a GPU device (gh-ocannl-1471, gh-ocannl-1828).
- Dependency bounds (details under Dependencies): cudajit ≥ 0.9.0 for the CUDA backend
  (gh-ocannl-1048, gh-ocannl-2515), hipjit ≥ 0.3.0 for the HIP backend, metal ≥ 0.1.2 on macOS,
  and ppxlib < 0.40.0. ppxlib 0.39.0
  still selects `Ast_502`, so it needed no migration (gh-ocannl-695).

#### Performance, search and measurement

- The untuned Metal backward pass reduces in registers and in parallel:
  - Metal sinks plain-cell reductions below their write loops, as CUDA and HIP do, independently
    of sketch seeding. Overlapping-window writes keep their preset. Results are bitwise unchanged
    (gh-ocannl-2507).
  - Long, narrow reductions, such as bias and LayerNorm parameter gradients, split into a 32-block
    partials pass and a combine on Metal, as on CUDA and HIP (`gpu_default_split_reduce_min_serial`,
    default 1024). This reassociates the sum: bf16 `gpt2_mini_train` losses moved by up to 1.9e-4
    over 6 steps. `profile=reproducible` sets the key to 0 and keeps them serial and bitwise
    (gh-ocannl-2506, gh-ocannl-2505).
  - Placement prices the replay loops an affine scatter would re-run at each read. A virtual
    `relu.grad` that each one-thread bias-gradient kernel recomputed as a masked max-pool scan is
    now materialized (gh-ocannl-2371).
  - Single-threaded serial-loop kernels blend speculable float selects. Parallel kernels keep the
    short-circuiting `?:` (gh-ocannl-2400).
- Subtractive self-accumulations (`acc := acc - b`, as in `Operation.sub`'s backward and so in
  LayerNorm's `mean.grad`) become `acc := acc + (-b)` before analysis, so they localize like sums.
  Where storage is narrower than the accumulator they now accumulate wide. On Metal, bf16
  `gpt2_mini_train` volatile read-modify-writes dropped from 11 to 1, and losses moved by up to
  2.1e-4 over 6 steps (gh-ocannl-2542).
- Metal's converted MMA result is staged through per-simdgroup threadgroup scratch instead of an
  elementwise loop, with the same bits. Wide bf16 and f16 tiles no longer run at the f32 tile's
  speed. With that, `Bf16_auto` stays wide and `Fp16_auto` stays narrow
  (gh-ocannl-2322, gh-ocannl-2372, gh-ocannl-2321).
- The ranking score's compute leg prices what the GPU tiles actually cost. Each term has a config
  override, is `Untimed` and stays out of the schedule-cache key:
  - staged-copy volume, with the launch tail (`model_staged_copy_rate`; 1e12 B/s on CUDA,
    5e11 on discrete RDNA3 HIP) (gh-ocannl-1821);
  - register reuse beyond a 4x4 tile (`model_shared_load_rate`; 2.5e12 loads/s on CUDA, 6.3e11
    on discrete HIP) and sub-warp block fill (`model_fill_lane_width`) (gh-ocannl-2262);
  - the idle half of a partition-guarded staged copy (`model_staged_idle_rate`; 3e11 B/s on
    discrete HIP) (gh-ocannl-2280);
  - explicit workgroup barriers (`model_barrier_rate`; 1.5e11 on CUDA, 2e10 on discrete HIP)
    (gh-ocannl-2516).

  Unified-memory HIP and Metal ship none of these rates, so their scores are unchanged. With them,
  `model_default` admits coalesced layouts on CUDA and on discrete RDNA3 HIP (gh-ocannl-1821,
  gh-ocannl-2280). The `auto` seeding gate prices both staged copies and direct global operand
  loads (gh-ocannl-2279).
- The untuned CUDA and HIP default ranks its eligible seed geometries, coalesced scalar
  blocktiles included, by that score, instead of taking the first that passes. Multi-axis
  contractions get a guard-free 3D workgroup copy partition (gh-ocannl-2516).
- GPU staging copies walk the source's minor axis with the fastest lanes. They pad shared rows by
  16 B with 16-byte alignment, and split shallow single-k blocktiles over a 3D workgroup
  (gh-ocannl-1842). Where padding would cost a resident-workgroup tier, an unpadded `nopad` twin
  competes, read from the per-device `workgroup_residency` (gh-ocannl-2518).
- HIP marks a loop that carries both a workgroup barrier and an `If` guard `#pragma nounroll`.
  hiprtc's unrolling of such a loop spilled 110 VGPRs at `gpt2_mini`'s batch-256 output
  projection (gh-ocannl-2535).
- Embedding gradients:
  - CUDA and HIP parallelize an eligible embedding backward scatter by row. One kernel records
    selector hits in 16-position masks, and the next gives each row and channel an owner that
    applies the f32 updates in token order, so results are unchanged. Metal keeps one workgroup by
    measurement (gh-ocannl-2443, gh-ocannl-2494).
  - The one-hot gather and scatter are recognized through a precision cast. bf16
    `gpt2_mini_train` no longer runs a dense 1024-term lookup and a dense backward contraction
    (gh-ocannl-2374).
- Value selects: HIP blends a speculable select only when its value arms load nothing (the
  condition may load). CUDA keeps short-circuiting at every PTX target (gh-ocannl-2427,
  gh-ocannl-2281, gh-ocannl-2326).
- CPU seeds: every flavor's companions take the default preset's per-nest `Grid` geometry, gated
  at `cpu_schedule_min_work`, and fork-join validation counts only a write's own dispatch slot
  (gh-ocannl-1843). A plain packed `Grid` seed whose k has a full and an edge segment gives each
  its own packed A tile and runs on the pool (gh-ocannl-2324).
- The device-memory link floor charges buffers that aliasing makes live together. It also charges
  the f32 GPU search's own tile sizes, and checks its premise before transforms move placement
  (gh-ocannl-1615).
- Timing:
  - On discrete HIP gfx1102, `Autotune.time_routine` aligns the hardware queue's SIMD-pair phase
    before each candidate. Winners timed on that device re-measure (gh-ocannl-2509,
    gh-ocannl-2533).
  - Queued calibration's rescue probe aims at 80% of the batch target, so a mild overshoot no
    longer refuses a production window. A strictly superlinear confirmation keeps its measured
    batch instead of settling unresolved (gh-ocannl-2061, gh-ocannl-2376).
  - The benchmark's dominant-kernel instrument screens every kernel with one `isolated` call,
    then re-screens the 24 slowest under the configured objective (gh-ocannl-1818). Metal
    per-kernel tables from `autotune_timing=isolated` are labelled `screening-grade on Metal`
    (gh-ocannl-2409).
- `Autotune.outcome` has two new states, so exhaustive matches need new arms. See `### Fixed`
  (gh-ocannl-2365, gh-ocannl-2416).

#### Testing and evidence

- **A self-judging test cannot pass vacuously because its gate is what it tests.** Every hand-kept
  backend skip list became a `Verdict` leg (`Verdict.leg`, `in_leg`), and `verdict_ratchet` now
  refuses a leg gated on the module under test or on the ambient numerics policy. It also follows
  legs passed as parameters or built in another source; the remaining cases are counted
  exemptions (`exempt_leg_gate_calls`) (gh-ocannl-1893, gh-ocannl-2434, gh-ocannl-2286,
  gh-ocannl-2336, gh-ocannl-2435). With `OCANNL_TOOL_VERDICT_POPULATION` set, a passing quantified
  claim reports on stderr how many items it covered, so a control can tell a full population from
  a partial one (gh-ocannl-2390).
- **Skipped and bypassed claims have an owner and a watcher.** An `Outside_sweep` claim names the
  alias or CI step that evaluates it, and a scan checks that owner against the tree
  (gh-ocannl-926). A claim skipped through its contention hatch leaves a BYPASS record, and the
  sweep lists a hatched claim that no unit checked as `UNVERIFIED` (gh-ocannl-996). As a result,
  a night on which every box was too loaded to judge `placement_store` is no longer a
  skip-coverage FAIL. `tools/aggregate-skips.sh --summary` and `tools/aggregate-bypasses.sh
  --summary` write versioned `.tsv` summaries. From those, `tools/sweep-streaks.sh` flags a claim
  skipped on every box, or `UNVERIFIED`, and a unit at 100% bypass, once the same result has held
  for three consecutive reports (gh-ocannl-2424, gh-ocannl-2553, gh-ocannl-2554).
- **The merge gate demands a record of the runs it does not make itself.** Since 2026-11-13 a PR
  is gated by a local build of the merged tree (`tools/merge-build-check.sh`: format, compile and
  scans, the tests and shell harnesses the change reaches), and the full CI matrix runs nightly on
  master. Some runs are owed before the merge: a CROSS-CUTTING change's full CPU suite, and every
  `train-` alias a change reaches. The merge build refuses the change until
  `tools/owed-run.sh record` publishes a clean run of that exact head as `refs/owed-runs/<sha>`.
  Fleet legs can publish the record themselves (gh-ocannl-2218, gh-ocannl-2253, gh-ocannl-2359).
  `tools/merge-build-check.sh --plan --base origin/master` tells a branch, before review, whether
  it is cross-cutting and what it owes (gh-ocannl-2255, gh-ocannl-2358). A comment-only library
  edit no longer reads as cross-cutting (gh-ocannl-2407, gh-ocannl-1996).
- **Platform-specific reds are judged on the platform.** Shell harnesses are exercised under macOS's Bash 3.2, and
  awk-reading ones under mawk (Debian and Ubuntu's awk) on macOS too (gh-ocannl-2110, gh-ocannl-2414). `tools/linux-shell-leg.sh` writes a receipt for a Linux run of
  the reached harnesses, which the merge gate admits as an owed record. `tools/windows-leg.sh SHA
  @ALIAS...` runs named aliases at an exact commit on a native-Windows host, replacing a prose
  checklist (gh-ocannl-1315).
- **A green harness or test run means its checks ran.** These now fail where they used to pass: a
  shell harness that aborts on a syntax error, a leg that calls an undefined command, and a check
  expecting a failure that gets an unrelated one (gh-ocannl-2116, gh-ocannl-2331, gh-ocannl-2071,
  gh-ocannl-2109). Timeouts and cancellations kill the whole process group, so a benchmark cell no
  longer outlives its launcher holding the GPU (gh-ocannl-2481, gh-ocannl-2497). `tools/test-run.sh`
  refuses a tree with unmerged paths (`OCANNL_TOOL_TEST_UNMERGED=allow` for promotion), records
  which test executables ran and for how long, and `prepush` reports scan reds before the long
  tiers (gh-ocannl-1991, gh-ocannl-2305, gh-ocannl-2329). About a dozen flaky tests and harness
  legs were fixed at the cause, not retried (e.g. gh-ocannl-2066, gh-ocannl-2140, gh-ocannl-2208,
  gh-ocannl-2299, gh-ocannl-2529).
- **New repository scans for how tests declare things.** `explicit_library_deps` refuses a
  library a test uses only through a transitive dependency, and `unused_compiler_deps` refuses a
  compiler-reaching library it never references (gh-ocannl-2234, gh-ocannl-2118). `markdown_links`
  checks every relative Markdown link (gh-ocannl-2006, gh-ocannl-2107). `stanza_order` keeps
  `test/operations/dune` sorted by test name, so independent test additions stop colliding
  (gh-ocannl-2193). Tests take backend predicates from `Backend_intf.backend_facts` instead of
  restating backend names (gh-ocannl-2448, gh-ocannl-2386). `cache_key_agreement` now also traces
  GPU-only configuration keys from a cc run (gh-ocannl-2440).
- **Benchmark tooling refuses rather than misreports.** `gh1600_txn_fit.py` and
  `gh1821_geometry_fit.py` exit 2 on a cell with no admitted timing instead of counting it a pass
  (gh-ocannl-2528). `bench_conv` refuses a non-f32 `BENCH_PRECISION` outside `orchestrate.py`
  instead of silently running f32 (gh-ocannl-2519). The tf32 parity leg checks its fixture
  against `benchmarks/fixtures/DIGESTS.txt` before judging (gh-ocannl-1855).
  `benchmarks/test_orchestrate.py` discovers every test class, so none is silently skipped
  (gh-ocannl-2555).

### Retired API

#### Shape inference and the syntax extensions

- `Shape.Einsum`, `Shape.Permute`, `Shape.Einsum_tern` and `Block`'s `spec` carry a private
  `Shape.einsum_spec`, not a `string`: build one with `Shape.einsum_spec ?source exec`, render it
  with `Shape.spec_text`. The einsum operations, their `O` forms and `Tensor.blockop` gain
  `?spec_source`; a local function shadowing a named form must accept and forward it, as
  `Nn_blocks.max_pool2d`'s `tropical` does (gh-ocannl-2163).
- `Assignments.Rev_sides`' `lhses` is a `buffer option array`: `None` keeps a segment's position
  and writes no gradient. Hand-built scatters wrap their targets in `Some` (gh-ocannl-2190).

#### Lowering, lifetimes and host writes

- `Tnode.with_reserved_uids` is removed. Shape-scheme traces now take node uids from the session
  counter. Printed tensor ids and shape variables still do not move, but node uids do. No compiler
  decision reads uid gaps (gh-ocannl-2053).

#### Numerics and precision

- `Numerics.fp16_accum_wide` and `fp16_mode_accum_wide` take `~auto_wide` and `~narrow_floored`,
  fed by each backend's `fp16_auto_wide` and `fp16_narrow_floored` constants. `Numerics.fp16_mode`
  gains `Fp16_prefer_narrow` (`lukstafi/ocannl-staging` PR #2010, gh-ocannl-2233).
- `Backends.lower_assignments` takes `~accum_prec`, and `Low_level.optimize`/`specialize_proc` take
  `?accum_prec` (gh-ocannl-2444). `Cuda_mma.resolve_arm`, `mma_arm`, `operand_loads` and
  `operand_fragments` take `~cc` (gh-ocannl-2284).

#### Performance, search and measurement

- Tuned schedules and placement decisions saved by 1.2 no longer replay:
  `Schedule_cache.entry_version` went from 23 to 32 and the placement store's version from 2 to 4.
  The first tuned run after upgrading searches again.

### Fixed

#### Shape inference and the syntax extensions

- Concatenations that computed silently wrong values now compute or are refused (gh-ocannl-2017,
  gh-ocannl-2087): a target with no iterated component wrote all zeros (`a +* "p^q; 2*p => p, q"
  c`) or the reduced operand in every cell (`x ++ "a => 2^3"`); `(x, y) ++^ "a^b; c => a^b"`
  filled a segment from the wrong operand; a component listed twice read or wrote one copy
  (`a => a^a` gave `[0 0 1 2]`).
- Random draws fill the axes their use sites size. Each of these had the right shape but repeated
  one value, or one random block, along axes it should fill (gh-ocannl-1961, gh-ocannl-2180,
  gh-ocannl-2224, gh-ocannl-2229, gh-ocannl-2247, gh-ocannl-2257, gh-ocannl-2271, gh-ocannl-2318,
  gh-ocannl-2319, gh-ocannl-2370, gh-ocannl-2420, gh-ocannl-2463):
  - a draw behind a literal: `(u + 1) *. c[5|3]` closes `u = 5|3` with 15 distinct values, not
    `5|1`; `x *. normal ()` over an unbatched vector draws per element;
  - a draw sized by a fixed index through a chain: `(u *. 2) *. 2` read through
    `++ "...|3 => ...|0"` closes `u = 4|4`, not `4|1`, also behind a stretch or pointwise join;
  - a draw read through an einsum spec, a transpose or a window: `(u ++ "ab => ba") *. c[|5,3]`
    draws 15 values where it drew 1, and a draw behind a stride-2 window draws one per cell;
  - two conversions of the same random bits whose use sites need the same number of blocks (9 and
    12 cells) both fill, where each broadcast one value.
- A non-tail pointwise power in an `NTDSL` `%extend_dsls` helper (`relu (x **. 2)`) used `TDSL`'s
  head, so a gradient-free helper built gradients; `**.` now follows the active DSL, also as a
  record-initializer or `%extend_dsls` tail (qualifying to `pointpow` exponent first), and a
  whole-exponent `[%oc ...]` is unwrapped (gh-ocannl-2363, gh-ocannl-2274, gh-ocannl-2320).
- Closed capture references mean what they say: a later row binding to a closed row reference was
  only product-tied, so a `1x5` reuse passed after a `2^3` axis closed, and `Shape.set_scale`
  accepted a closed row (gh-ocannl-1969).
- Row-solver state that was dropped between calls, accepting a wrong total with no error. Each was
  reproduced on hand-built row stores split as per-operation inference splits them, not through a
  tensor program: a not-yet-factorable total over a concatenated or unpadded-window axis was
  discarded (gh-ocannl-2127); a repeated divided-out variable made the constraint `Unconstrained`
  (gh-ocannl-2034); a refused trial solve kept its inference marks (gh-ocannl-2129); chained
  windows indexed a stale projection environment (gh-ocannl-1971).
- Window shapes no longer depend on constraint order: a window's input basis has one forward rule
  that reverse and kernel inference follow (gh-ocannl-1968), a non-identity stride derives
  `default` from a claim-free extent (gh-ocannl-2245), and two windows over one input wait for one
  solved output instead of equating their outputs at once (gh-ocannl-2038). Concatenation stores
  likewise: a window whose kernel is a concatenation residual (gh-ocannl-2254) and shared-claim
  concatenations with a zero residual, waiting-side use-site bounds, `default` or named closing
  bounds now solve in every registration order (gh-ocannl-2223, gh-ocannl-2268, gh-ocannl-2317,
  gh-ocannl-2369, gh-ocannl-2419).
- Crashes: `++^` of a constant and a trainable operand raised "No-gradient tensor" (the constant
  now gets no gradient; gh-ocannl-2190); an integer-only concatenated operand axis hit
  `Assert_failure` in `Row.get_dim_padding` (gh-ocannl-2019); a product tie over a `Concat` or
  `Affine` dimension died with `Failure "NOT IMPLEMENTED YET"` (gh-ocannl-2086, gh-ocannl-2159);
  `Shape.of_spec ~deduced:Input_equals_output` hit `Assert_failure` on a deferred window
  (gh-ocannl-2030, gh-ocannl-2156); a packed `uniform ()` draw closing to no axes crashed cc
  codegen with `index out of bounds` (gh-ocannl-2153); the solver spun at stage 2 on a round-up
  total (gh-ocannl-2032).
- False refusals of satisfiable programs: strides 2 and 3 over one input under `check`
  (gh-ocannl-1972); a capture product tie that closed `n` to 1 so a later size 5 was refused
  (gh-ocannl-1960); a padded conv on an `NTDSL.init`/`TDSL.init` leaf, which now copies into a
  padded buffer, while `wrap`, `wrap_param` and loaded nodes stay refused (gh-ocannl-1982); a
  free or named captured dimension refused with `different bases` (gh-ocannl-2033); a
  self-contraction then a pointwise use, "Number of axes mismatch" (gh-ocannl-2154); a broadcast
  result with more axes than its operand's row, by the occurs check (gh-ocannl-2036); branching
  draws `(u + v) *. c[5|3]` and `[1;2] + (({ w } + { v }) * [3;4;5])` (gh-ocannl-2024,
  gh-ocannl-2126); a reshape total bounded by a smaller closed use site (gh-ocannl-2025);
  row-level stores with a balanced mixed flank, a repeated bound or a rank-refuted lower bound
  (gh-ocannl-1963, gh-ocannl-2037, gh-ocannl-2039, gh-ocannl-2035).
- A refused operation no longer taints the session: spec-only einsum errors (operand count, name
  clashes, missing capture labels, affine coefficients, unspecified padding, an empty concat
  component) and the result-side padded-window refusal run before any write (gh-ocannl-2162,
  gh-ocannl-2206, gh-ocannl-2042). A shape error names the held relation that failed, with its own
  backtrace (gh-ocannl-2243).
- `%op`/`%cd` translation gaps that failed to compile or left code untranslated:
  - uncurried primitive forms `op (a, b)`, `op (a, b, c)` (gh-ocannl-1986);
  - inline declarations under `try`, `lazy`, constructor payloads, binding operators and a type
    constraint `(e : t)`, which classification now sees through (gh-ocannl-2166, gh-ocannl-2175,
    gh-ocannl-2200);
  - a named einsum form's capture list and `concat` operand array, translated as block tensors
    (gh-ocannl-2172), and its spec identifiers (stride, dilation), never read, so the spec died
    with `Invalid stride value` (gh-ocannl-2060);
  - record initializers with unary `~-` (it named the nonexistent `NTDSL.num_neg`), binary
    operators and named `add`/`relu`/`fma` (gh-ocannl-2201, gh-ocannl-2237); the initializer guard
    follows object scope, `val`s and `inherit ... as parent` (gh-ocannl-2377, gh-ocannl-2421);
  - DSL operators, named forms and piped heads are no longer wrapped in the application-site
    frame, so `x |> relu` expands as `relu x` (gh-ocannl-2174);
  - `%cd`: `{ x } =: x + 1` reads the tensor it declares, not `Unbound value x` (gh-ocannl-2056).

#### Lowering, lifetimes and host writes

- Silent wrong values and reads past a buffer:
  - `Affine.common_layout` returned a multi-coordinate frame reversed. A zeroed node written at
    `x[0; Sub_axis]` and read at `x[0; u]` then took no guard and replayed the write into cell 1.
    The new inliner oracle found this on its first run (gh-ocannl-1964).
  - A `Local_scope` in a `Where` arm the select discards ran unconditionally ahead of the
    statement. An inlined reduction under a range guard read past its node: SIGBUS on cc at
    `-O0`/`-O1`, and a silent read 128 MB past the buffer on Metal. Codegen now renders an arm's
    scope definitions under the arm's condition, on every backend and for hand-built IR too
    (gh-ocannl-2077, gh-ocannl-2145).
  - A node labelled like a cc register-tile local (`tmma_b__`) read garbage: 111 of 114 cells
    wrong. Labels spelled like a scope local, a vector temporary, an `n<id>` minted name, a loop
    index (`i<n>`, `i<n>_chunk`) or a logging temporary failed compilation. The name minter
    reserves all of them, and such a label takes the `n<id>_<label>` form (gh-ocannl-2012,
    gh-ocannl-2102, gh-ocannl-2103).
  - A slice reader whose parent is computed by a later-id sibling fragment copied the parent
    before it was computed. It now runs after that fragment. Handing out a slice reader whose
    parent's code an unconsumed root owns is refused (gh-ocannl-2205).
  - `Context.get_values` on a virtual node that had been uploaded returned the uploaded bytes.
    `Context.observability` follows the lineage's virtual placement now, so the read replays the
    value. An immutable virtual literal stays `Host_init`. A mutable one with registered init data
    reads `Not_computed` until its computation is stored (gh-ocannl-2475).
  - A host read of an online-softmax intermediate kept non-virtual for inspection could return
    values the block fold or backward fusion never wrote. Observed row state (row max, row sum,
    probabilities) and observed gradient intermediates now keep their attention site composed.
    An observed cleanup producer stays in place while the fold still applies. With
    `log_level > 1` the decline names the node (gh-ocannl-1129, gh-ocannl-2545).
  - In `%op`, an inline declaration's initializer that rebinds a late-bound name, as in
    `{ w = uniform_at (let n = Int.succ n in n) }`, silently read the function's parameter. It is
    now refused like any late-bound name (gh-ocannl-2355).
  - `Fuse_epilogue` could relocate a fusion site past an earlier accumulator write inside a
    multi-trip enclosing loop (pinned on hand-built IR) (gh-ocannl-1844).
- Host readback of observable nodes in more placements:
  - A virtual reader that is observable and depends on a visit-capped intermediate (which defaults
    to `Local`) is now materialized. Before, `Context.observability` refused it as
    `Unobservable_local` at default settings, with the fan-in cap off, and under an explicit
    `Inline` (gh-ocannl-2364, gh-ocannl-2415).
  - With `buffer_aliasing=true`, buffers that an observable virtual readback replays through are
    no longer aliased, which removes the `Unobservable_aliased` refusal (gh-ocannl-2461).
  - Host replay through a separately stored virtual component now works on cc and Metal, where
    `Context.get_values` used to fail (gh-ocannl-2493).
  - A shared-loop read of a virtual value fed by `Local` storage no longer aborts cc
    (gh-ocannl-2510).
  - Inner-loop candidates of a shared-loop capture are no longer committed `Never_virtual`
    early. Locals cannot escape their blocks (`19:declare-local`), and an observable reader that
    would need a free local is materialized (`Observed_reader_reads_local`) (gh-ocannl-2551).
- Virtualization that used to be refused or lost:
  - An extent-1 init-then-accumulate node virtualizes under forced intent. It used to be refused
    as `9:sibling-escaping-read-index` (gh-ocannl-2149).
  - A fully written vectorized `uint4x32_to_prec_uniform` initializer is no longer flagged
    read-first, so it no longer forces the node on-device (gh-ocannl-2049).
- Compile failures fixed:
  - a gather whose static axis is indexed by a width-1 enclosing loop inlined an unbound loop
    variable (gh-ocannl-1628);
  - a `Get_merge_buffer` indexed by a hardware-loop symbol that barrier fission eliminated
    (gh-ocannl-2536);
  - a false "already forced" refusal from `Prec_cell.update_infer_prec` on `init` and `reshape`
    leaves on GPU backends (gh-ocannl-2011);
  - valid hand-built `Where` conditions that render alike were refused by the scope-order
    consistency check (gh-ocannl-2241).
- Routine logs: a `Local_scope` nested in a kept scope's value, or in a `Set`, `Set_dynamic`,
  `Set_from_vec` value, dynamic row or `If` condition, ran but logged nothing. 96 lines are
  restored across the four active logging goldens (gh-ocannl-2065, gh-ocannl-2111).
  `debug_log_from_routines` now prints a one-time stderr notice when its lines go nowhere:
  dropped because `debug_log_to_stream_files` is off (`Utils.routine_logs_dropped_notice`), or
  inactive because `log_level <= 1` (gh-ocannl-1999, gh-ocannl-2064).
- Memory retention:
  - At closure, a session retires the row solver's per-variable tables, so live heap per
    fresh-graph cycle no longer grows with every graph built (gh-ocannl-1859).
  - Rewrite-tier tables are keyed weakly by their nodes (`Tnode.Weak_table`) (gh-ocannl-1859).
  - Wrappers release every context they mint, on the raising path too. This covers
    `tune_placements`, `Autotune.model_default`, and `Train.run_once`, `init_params` and
    `compile_within_budget` (gh-ocannl-1859).
  - A long-lived root's routine records retire with their last live release unit
    (gh-ocannl-2063).
  - A dropped consumer no longer keeps a shared unsettled operand's other nodes alive through
    precision inference. A settled node keeps no dead ancestors (gh-ocannl-2169, gh-ocannl-2170).
- `Backends.finalize`: concurrent `Context.release` retries no longer race on a context's release
  hooks (gh-ocannl-2547).
- Metal: `volatile_serial_accumulation` now also covers `Set_dynamic` read-modify-writes and the
  `If` guards of serial RMWs, so embedding-backward scatters are protected from the AGX RMW
  miscompile. This is preventive and pinned by emitted text (gh-ocannl-2474).
- cc: SIMD no longer splats an RNG lane extract at the widened precision for a narrow store. This
  was latent (gh-ocannl-2412).
- `At.((ctx, t).@[i] <- v)` wrote the gradient instead of the value: it raised `No-gradient tensor`
  on a gradient-free tensor and overwrote a parameter's gradient. It now writes the value, as
  `.@{}<-` does (gh-ocannl-2650).

#### Numerics and precision

- Wrong values with no error:
  - CUDA with `tf32_matmuls=true`: the tuner could crown a fissioned matmul + ReLU schedule whose
    second kernel loaded its WMMA accumulator from uninitialized workgroup-shared memory: 393 of
    6,144 cells were wrong on master. Fission now keeps a written node that crosses launches on the
    device, and the saved schedule matches the unscheduled reference in all 6,144 cells
    (gh-ocannl-2347).
  - Metal (M4 Max and M4 Pro) miscompiled thread-private `bfloat[N]` arrays as fp16 bits, so a
    scatter that stored 258 read back 2^57. Thread-private bf16 cells are now two-byte structs with
    explicit bit casts. Device and threadgroup bf16 keep the native type (gh-ocannl-2473).
  - A guarded accumulator, whether a reduction sink's peeled scope or a widened `Schedule.Privatize`
    tile, stored back cells that no iteration updated. On cc this turned an untouched E5M2 NaN byte
    `0x7d` into `0x7f`. The store-back is now conditional on a touched flag. A `Privatize` that
    cannot place the flag is refused with `privatize_guarded_scope` (apply `Privatize` before a
    materializing `Unroll`/`Partition`). Executed on cc, and on Metal for `Privatize`
    (gh-ocannl-2500, gh-ocannl-2546).
  - cc's `Satur01_gate` passed the gradient at exactly 0, and its integer form leaked an int64
    multiple of 2^32. It is now the strict `0 < x < 1` of the interpreter and the GPU dialects, so
    `sat01`'s gradient is zero at both endpoints (gh-ocannl-1647).
- Placement no longer changes a value at a conversion point:
  - A virtual f64-to-fp8 cast rounded twice on cc's default (`1.125 + 2^-40` read 1.0 where the
    materialized node holds 1.25). A virtual narrowing cast now renders at its storage precision
    (gh-ocannl-1956).
  - A narrowing initialization of an accumulator from a wider source started a virtual
    accumulator unrounded. On every backend whose compute precision is wider than storage, fp8
    everywhere included, a half sum from `1 + 2^-11 + 2^-40` read `0x1.002p+0` virtual against
    `0x1.004p+0` materialized (gh-ocannl-2076).
  - On cc at f32, a virtual `Recip`, `Recip_sqrt`, `Not` or gate read in arithmetic made that
    arithmetic run in double, and two truths under `/` divided as C integers (gh-ocannl-1958).
- Conversions agree across backends:
  - f64 to half and f64 to bf16 round once on the host, cc and HIP, as CUDA did. Round-to-odd into
    f32 then the f32 codec, `double_to_single_round_odd`. The old path misrounded 95,232 (half) and
    98,256 (bf16) of 17.2e9 swept doubles (gh-ocannl-2075).
  - Integer sources wider than 2^24 narrow to bf16 in one rounding on cc and HIP, 64-bit extremes
    included (gh-ocannl-2147).
  - HIP's bf16-to-fp8 conversion skipped the tiny-value guard, and 10 of 16 boundary inputs
    disagreed with the host codec (gh-ocannl-2297).
  - The byte uniform lane returned a signed byte for unsigned byte storage on every backend, so a
    draw of 128 or more read negative inside an expression (gh-ocannl-2136).
  - A half `Trunc` read in arithmetic rendered as a float `truncf` on CUDA and HIP, and failed to
    compile on CUDA once collapsed. It is now bridged exactly (gh-ocannl-2117).
- Integer values:
  - A constant fold at an integer precision stored a value C leaves undefined. `0. - a` over an
    unsigned node left the prefill on cc and Metal, `a + 3. - 5.` at uint32/uint64 did the same,
    and uint32 `Neg 3 < 0` folded to 1. Constant arms now fire only where the result fits the slot
    (`Ops.integer_leaf_holds`), and integer `Div` folds only on exact divisibility
    (gh-ocannl-2018).
  - Integer `Max`/`Min` reductions initialized at `∓inf`, which an integer slot cannot hold. On cc
    clang dropped the accumulation at every integer precision. They now start from the ends of the
    precision's range (`Ops.neutral_elem_at`) (gh-ocannl-2081).
  - Metal parsed an integer constant as f32, so a value past 2^24 lost its low bits. Fractional
    constants now truncate on the host, so `0.99999999` converts to 0 (gh-ocannl-2084).
  - Unary `~-` over an unsigned tensor wraps, as `0 - t` does. It used to render an undefined
    `-1.0` conversion. Metal parenthesizes the operand, so a nested negation no longer becomes a
    pre-decrement (gh-ocannl-2143).
  - Same-precision host relayouts (`Context.to_host`'s padded recompute, `Parallel` shard and
    gather) copied integer nodes through float. int64/uint64 values above 2^53 lost bits, and
    uint64 near the top was refused as 2^64. They now copy typed values, and a gather of mismatched
    shapes or precisions is refused (gh-ocannl-2199).
  - Interval analysis bounded an operator's result at storage width, not the width C computes in,
    and the one-hot gather took an integer annotation as proof about a float index. Only
    hand-built IR reached this (gh-ocannl-1957).
- Refusals that were wrong, and precisions that were lost:
  - A half node's index bound past 2^14, such as a `Stage` edge guard, was refused as an FP16
    constant. The cutoff now reads each constant at the precision its slot evaluates
    (gh-ocannl-2112).
  - `Mixed_prec.with_master_weights ~master_prec` was ignored by `TDSL.param ~value`/`~values`, so
    the master took the session default and its cast twin did nothing. A conflicting specified
    precision, or conflicting nested requests, now raise `Utils.User_error` (gh-ocannl-2445).

#### Backends and devices

- Metal: a failed command buffer now raises instead of passing silently or hanging
  (gh-ocannl-2083, gh-ocannl-2089, gh-ocannl-2209, gh-ocannl-2090):
  - Before, `sync` ignored buffer status. The first GPU hang in a process returned success over
    stale cells. From about the second, Metal ignored submissions and the wait never ended.
  - Now every buffer is tracked to a final status. The failure raises with Metal's error text as a
    typed `Ir.Metal_failure.Command_buffer_failed`, on the wait that covers it and on every later
    use of the device in that process. One hang therefore ends Metal use for that process.
  - A bounded wait raises an already-failed buffer at once, not at its deadline.
  - The first report of a kernel buffer carrying the driver's `kIOGPUCommandBufferCallbackErrorHang`
    code is a tuner decline (`gpu_hang`) attributed to that candidate. CUDA's launch timeout is
    classified the same way. The search still ends.
  - Waiting on Metal's shared event no longer holds the OCaml runtime lock (ocaml-metal 0.1.2).
- Metal raises `Device_memory_exhausted` when a buffer allocation fails. The resource fault-injection
  seams now reach Metal, CUDA and HIP: merge-slab growth, partial link batches, graph capture and
  replay. A graph exec whose destruction failed is retried by a later `Context.release`
  (gh-ocannl-778).
- HIP under-charged workgroup memory for kernels with several `__shared__` arrays, because LLVM
  aligns each array's start to 16 bytes. 17+15 and 17+17-byte pairs were charged 32 and 34 bytes but
  compiled to 47 and 49. The charge is now the worst case over array orders. CUDA's odd-byte charges
  are pinned exact (gh-ocannl-2465).
- `debug_log_from_routines` no longer breaks nvrtc/hiprtc compiles of kernels that log `half`,
  `bfloat16` or `fp8` values. Narrow logged values are widened to `float` on every backend
  (gh-ocannl-2472).
- HIP gated two ranking rates on "not every device is integrated". A host with both integrated and
  discrete GPUs therefore got discrete-only rates. They now require every device to be discrete
  RDNA wave32 (gh-ocannl-2532).
- A routine named like one of the six enumerators CUDA 13.5 added failed to compile on 13.5. It now
  gets a mangled name (`lukstafi/ocannl-staging` PR #1979).
- On Windows, long routine names exceeded MAX_PATH (`File name too long` at the first lowering dump).
  The bounded stem above fixes it. This was checked natively in Git Bash with
  `LongPathsEnabled=0`, on routine labels of 313 and 714 bytes (gh-ocannl-1307).
- On native Windows with a mingw-w64 toolchain on the MSVCRT runtime, cc kernels and host
  constant folding computed `sin` and `cos` wrongly from about 2^22 on (f32 and bf16 results off by
  up to 10^11 ulps), because that runtime does not reduce huge arguments accurately. Both now use a
  Payne-Hanek reduction there. Other platforms keep direct libm calls and byte-identical generated
  code (gh-ocannl-2614).

#### Performance, search and measurement

- A search that shipped the untuned default says so:
  - A budget cut after a timing reports `Searched_budget_fallback` (`searched-budget-fallback`)
    (gh-ocannl-2365). A winner whose replay failed and was replaced by the default reports
    `Searched_replay_fallback` to direct `Autotune.tune` callers (gh-ocannl-2416). Both clear the
    crown's time and label and keep the census. Before, both read `Searched`.
  - Finals count every classified recompile or run failure, a contained one included, and record a
    `Writes_may_have_occurred` decline before poisoning the lineage (gh-ocannl-2135,
    gh-ocannl-2197).
  - A benchmark sweep fails on a substituted ship (`SUBSTITUTION GATE`) (gh-ocannl-1613). It also
    fails on a placement arm that died, or on refused timing windows, in a two-pass sweep's
    search pass (`SEARCH-HEALTH GATE`), which pass 2's replay used to hide. A budget cut gets a
    `BUDGET NOTICE`, and the report marks the row budget-bounded (gh-ocannl-2514).
- The ranking-archive readers (`gh1600_txn_fit.py`, `gh1821_geometry_fit.py`,
  `gh1442_agreement.py`) no longer read profile rows as stock rows by label, or drop the
  incumbent on preset sites. They refuse a truncated stock snapshot, and refuse a cell with fewer
  than two candidates instead of passing it at 0% agreement (gh-ocannl-2456, gh-ocannl-2476,
  gh-ocannl-2502).
- CPU `Grid` seeds the gate admitted could render their loop serially and still be timed under a
  `Grid` label. The work bound now matches the renderer for padded k segments (gh-ocannl-2275),
  for the launch floor `cc_grid_min_updates` (gh-ocannl-1857), for fused sites (gh-ocannl-2285) and
  for repeated-K fragment transfers (gh-ocannl-2352). Pad-masked fragments and `pad_scratch` tiles
  are priced too (gh-ocannl-1856).
- Seeding under-charged workgroup memory for unstaged tensorized geometries and for a fused
  tensorized twin's fusion target (gh-ocannl-1530).
- On x86, a second compile of the same graph missed the cc kernel cache when it numbered a loop
  symbol 386: `i386` is a predefined C macro and escaped canonicalization. It is now spelled
  `i0386` (gh-ocannl-1932).
- clang 21 on aarch64 spilled vector accumulators in the k loop of f16 register tiles. Four fp16
  A values now share one widened vector (gh-ocannl-1934). Not timed.
- Autotune and cost-model claims that could not fail now can: the gh-533 scratch decline has a
  fixture that reaches it (gh-ocannl-1494). `cost_model_fill`'s launch-fill leg runs wherever the
  backend advertises its inputs (gh-ocannl-2477). `cache_key_agreement` compiles cold and so
  reaches four `cc_backend` keys it missed (gh-ocannl-2478). A new gate at its default is pinned
  to keep existing cache keys (gh-ocannl-2522). Windows-only claims get a CI-job owner instead of
  a skip on every sweep box (gh-ocannl-2525). Timing-dependent search claims no longer flip under
  load (gh-ocannl-1995). CPU conv seed counts derive from the vector file (gh-ocannl-1894).

### Measured performance and limitations

#### Shape inference and the syntax extensions

**Row-constraint growth** (`scheme_payoff --stacks`, resnet build; shared box, allocation is the
deterministic figure). At depth 32 a build went from 3,306 M words and 7.9 s to 145 M words and
0.27 s; growth per doubling from 7.0× to 2.3× up to depth 32, then 2.5× and 2.9× to depth 128, so
inference is not near-linear yet (gh-ocannl-1977). Later removals cut row-visit emissions at resnet
depths 4/8/16 from 60/124/252 to 12/24/48 with no outcome changed; the remaining `value ⊑ operand`
emission stays for allocation, not correctness (gh-ocannl-2182).

**`shape_program_sweep`** (stderr counts from the PR records, cc, not re-run here). Of 2,030
programs the solver accepts 1,362 and refuses 668; 1,579 agree with the oracle, 6 are known and
none disagree, the rest fall outside the oracle's claims; about 150 are executed. When it landed
the known list had 140 programs. The 6 left: 5 where a `stretch` above a fixed index takes the
index's size-1 axis, and one repeated `normal` draw. By design it generates no concatenation,
strides, windows, symbolic extents, captures, binary einsum, gradients or multiple roots.

**Concatenation order independence** (`test/einsum/test_concat_order_independence`, exhaustive
small hand-built stores solved in every order and in one batch). Only two stores' verdicts still
depend on order, left to the open basis-algebra issue (gh-ocannl-2095, v1.3); no accepted answer is
refused when stated up front, and no accepted run sizes a component to 0. These are hand-built
stores, not real programs.

**Schemes leave code unchanged on one step** (`test/operations/scheme_codegen`): a shared
affine/ReLU layer applied twice, as a whole forward, backprop and SGD step on untuned cc, gives
equal normalized source, placements and provenance under `op_shape_schemes=check` and `off`. One
step, not a sweep (gh-ocannl-2165).

**What remains open.** The four suspected row-solver defects 1.2 listed as open (gh-ocannl-1960,
gh-ocannl-1961, gh-ocannl-1963, gh-ocannl-1968) are all closed. Still open:
- Two conversions of one random-bits tensor needing different block counts (8 and 12 cells) still
  each broadcast one value; `row_glb_reach_executed.expected` prints this rather than claiming it
  (gh-ocannl-2370).
- Several solver fixes are pinned only on hand-built row stores, with no tensor-program witness:
  most row-level soundness and false-refusal fixes above, a draw's late open tail
  (gh-ocannl-2224), the mixed-join refusal (gh-ocannl-2269), and the Stage 6b total re-emission
  (gh-ocannl-2491 found a witness for Stage 6a only).
- When only closure sizes the outputs of a window pair, they still close to matching sizes and
  tags (gh-ocannl-2038). Of 25 stride-basis search stores, 5 holding both a `default` and a
  `bcast_if_1` atom stay refused (gh-ocannl-2245).
- `Tensor.Scheme.instantiate` derives no body projections, so projection-time refusals can be
  missing from an explicit instance; automatic `%op` schemes are unaffected (gh-ocannl-2020).
- An application in plain OCaml names no site; other non-tensor uses of an unlabelled `%op`
  parameter remain plain type errors; scheme variables with identical relations are ordered by
  pre-trace id, so a solver change can still rename them (gh-ocannl-2007, gh-ocannl-2060,
  gh-ocannl-1988).

#### Lowering, lifetimes and host writes

**Inliner oracle** (`virtual_inliner_oracle`; cc, Metal, CUDA, HIP). The default census is
823,764 programs. The widened census is 10,307,080 programs in four shards of 2,576,770, at
290–326 s per shard on cc (mac-studio). Every run so far found nothing. A planted transpose fault
in the virtual initializer links gives 60,308 findings. The `Where`/scope generator runs 5,196
programs by default and 19,922 widened (217 s on cc), with no findings.

**Session growth** (cc, mac-studio). Live words per fresh-graph build/run/release cycle fell from
1,640–2,000 to 214–218 (257 on Metal), against a claimed bound of 400. The `Row` solver tables
were about 96% of the growth (gh-ocannl-1859).

**Materializing observable readers** (gh-ocannl-2415; M4 Max). Of 14 recorded training fixtures,
only CIFAR ResNet at batch 1 changed emitted code. Its median paired step-time ratio was 0.995 on
cc (0.968–1.036) and 1.000 on Metal, and all 24 parity losses matched.

**GPU tiles at a rounded twin site** (gh-ocannl-2080). This is a 256³ f16 matmul over virtual f16
twins of f32 masters, with seven alternating pairs. CUDA's tile wins every pair (median ratio
0.900) and ships. HIP on minix unified memory is tied (1.006) and ships non-tile. On Metal the
direction is not established, since the sweep reverses the paired order.

**Batched epilogue fusion** (gh-ocannl-1844; `transformer_names`, cc, 5 alternating rounds). The
fused twin is now offered and was crowned in 3 of 5 runs, at 1.170 vs 1.179 ms, within the
search's spread. This is speed-neutral: gh-ocannl-1733's ~1.04× does not reproduce on cc.

Limitations that remain:
- The gradient-zeroing hand-back depends on GC timing (gh-ocannl-1804).
- `debug_fill_fresh_outputs` fills only a liveness range's first occupant. A gradient that lost its
  zero before the analysis stays unfilled (gh-ocannl-1966).
- `Context.copy` refuses a source whose buffer a descendant's fetch run wrote, which is loud. It
  does not check an aliased view whose parent is fetch-defined (gh-ocannl-2022).
- Nested materializing unrolls multiply past the per-op budget, and there is no per-schedule
  budget (gh-ocannl-2099).
- The fan-in guard still over-charges a bridged setter group, setters under `If` guards and
  sibling re-reads. All of these err toward materializing (gh-ocannl-2228).
- `__mma_fragment_<uid>` and `recompute_<uid>` identifiers still spell node uids (gh-ocannl-2053).
- A conv lowered with materialized twins seeds no conv tile through
  `Autotune.sketch_seed_params` (gh-ocannl-2105).
- Metal's manual `default_gpu` presets took 233–235 ms on the twin site, against about 0.09 ms
  for the seeds. This is undiagnosed; see gh-ocannl-1404 (gh-ocannl-2080).
- Two suspected renderer hazards turned out to be unreachable from user-level lowering, so
  `validate_guarded_reads` is their backstop: a non-anywhere index guard dropped under a
  local-reading condition, and a blended select over a mask-guarded shifted read
  (gh-ocannl-2311, gh-ocannl-2312).

#### Numerics and precision

**HIP's exact default** (untuned `gpt2_mini_train`, 12 paired rounds, exclusive windows). f32 costs
1.057× on gfx1102 (discrete) and gfx1151 (unified). The bf16 mixed-precision step on gfx1151 reads
0.987×, no cost. The whole f32 cost is correctly rounded division: without `-fno-approx-func` it
reads 1.006×, and with division rendered exactly in source that flag adds nothing (0.995×).
`-fhip-fp32-correctly-rounded-divide-sqrt` alone did not make division exact. The explicit
division rendering is an experiment and is not shipped. On gfx1151 every arm runs in a fast or a
slow mode per process (gh-ocannl-2298, gh-ocannl-2327, gh-ocannl-1909).

**Metal contraction pin** (M4 Max, GPU-clock medians of 21). `metal_fp_contract=off` costs 1.02×
on a naive 1024³ f32 matmul and 1.69× on an ALU-bound multiply-add chain (gh-ocannl-1836).

**Wide accumulation on Metal and HIP.** Metal bf16 stays wide by default (M4 Max, 16 rounds). The
untuned bf16 `gpt2_mini_train` step pays nothing (0.990×), and the checksum error is 18–125×
smaller than the narrow arm's. A crowned wide tile paid about 1.24× at n = 2048 until
the destination boundary was staged (see the Metal MMA tiles under Performance below), and
`bf16_arithmetic=true` restores the narrow tile (gh-ocannl-2150). On HIP gfx1151, sinking narrow
gradients took the untuned bf16 `gpt2_mini_train` step from 31.66 to **13.37 ms**, one pass per arm,
with 61 bf16 accumulator tiles removed. The f32 step held (16.13 to 16.31 ms, losses bitwise). On
Metal an indicative bf16 step went from 75.2 to 48.8 ms (gh-ocannl-2362).

**Tensor-unit narrowing points** (`mma_bf16_seed_parity`, f16 operands). CUDA sm_120 rounds once
per 16-deep block. HIP gfx1151 rounds per ordered pair, with odd output rows exchanging the two
8-term halves. Metal M4 Max rounds every k step, like the serial FMA. One unregistered M4 Pro run
matched the per-step model. M1–M3 and gfx12 are unmeasured (gh-ocannl-2151).

**Nulls.** Removing the narrow-only gate, so that f32 gradients are sunk too, cannot be one rule.
On untuned cc it made the backward 1.24× slower on `gpt2_mini_train` and 1.91× on `cifar_resnet`.
On Metal it made both faster, 0.71× and 0.64×. The overlapping-window part alone cost Metal
`lenet` 1.29× over plain sinking. So f32 keeps the gate (M4 Max, 6 paired rounds,
gh-ocannl-2422). Rendering narrowing reads in-expression recovered the tuner's candidates but
moved no shipped step (gh-ocannl-1975). Freezing a half-rounded master into a hoisted panel has
no timing at all (gh-ocannl-2079). Touched-flag store-backs read neutral on cc bf16 conv cells
(`lenet` 0.974×, `cifar_resnet` b1 1.026×, p = 0.688, M4 Pro, gh-ocannl-2500).

**Limits.** Placement still decides a value where nothing rounds. Virtual narrow arithmetic stays at
its compute precision and a virtual accumulation at its accumulator precision, while a stored
node rounds. `docs/precision_inference.md` § *Storage, compute and placement* states the
contract, and `narrow_placement_contract` pins it per backend. On cc `mlp_small`/`mlp_wide`
losses, the default and the materialized placement differ in 21–23 of 24 steps, by at most
1.5e-4 (bf16). Neither is the more accurate one, and `narrow_compute_f32=false` removed the
difference on those cells (gh-ocannl-1965).

Unhandled cases:
- Several narrow accumulations still round per step: concatenated cells, fp8 or multi-scatter
  writes, nests that read another target cell, and fp8 embedding tables.
- `gpu_default_seed_narrow_storage` no longer reaches any known site and is a candidate for
  retirement (gh-ocannl-2362).
- A user's non-finite literal at an integer precision outside these checks is still undefined
  (gh-ocannl-2081).
- The 2-D f16 conv-gradient legs and the conditional store-back have not run on CUDA.
- A native AVX-512 FP16 host never ran the half SIMD FMA fixture; minix lacks `avx512_fp16`
  (gh-ocannl-2457).
- GCC 15.2 on x86 evaluates `_Float16` with excess precision. cc's explicit casts keep one rounding
  per operator, which `cc_half_excess_precision` pins (gh-ocannl-2137).
- `premise_ratchet` still records 44 unchecked `exact_partials` applications in 30 files, against 35
  checked.

#### Backends and devices

**Host registration** (`bench_host_feed_step`, four reusable 24 MiB batches, RTX 5070 Ti Laptop GPU,
12 interleaved rounds). The upload went from 1.477 to **0.694 ms** (paired median ratio 0.462, 12 of
12 faster) and the whole step from 2.225 to **1.418 ms** (ratio 0.631, 12 of 12). Registration costs
about 19 µs per MiB, once.

**CUDA local memory** (same GPU, the `s11d_ref` one-thread kernel, 48 KiB frame). One launch took
about 3.2–3.3 GiB of device memory and kept it. Resetting the stack limit gives it all back, for 1.5
ms on an idle device, and the next large launch regrows it in about 4 ms. With the frame in device
scratch, sampled process peaks fell from 3516 to 192 MiB (`schedule_strided_1x1`) and from 1468 to
608 MiB (`tile_mma_narrow`). Large multi-thread frames are not covered. HIP's out-of-memory retry
path ships unexercised: on a discrete RX 7700S, ROCm backed scratch on demand and never refused.

**Metal hangs.** On macOS 27.2 and 27.2.1 the GPU watchdog did not kill a never-ending kernel on
either test Mac (M4 Max, M4 Pro) within 120 s. It killed one once, on 2026-11-07. So a real hang
usually goes unreported, and only the host bound ends it. On the M4 Max the tuner's first wait
expired after 60.0 s, the search ended `Search_died` with one `wait_bound` decline, and the GPU was
healthy for the next process. The path for a killed kernel is pinned by injecting a failed status
into the real buffer reaping, but has not run on a real kill since 2026-11-07. Status tracking adds
roughly 70 µs per `sync` on a loop of empty kernels. This was a rough reading on a shared GPU.

**Metal LeNet runs are slow, not stalled.** `slow-mnist_conv` and `slow-cifar_conv` pass on an M4
Pro, in 5272 s and 4101 s. A step takes 1.32 s and 2.05 s, the same on the M4 Max, against 12 ms on
cc. The cost is a one-thread bias-gradient reduction that recomputes a virtual max-pool gradient
for every cell. These are readings at the 2026-11-18 master; materializing that gradient later
took the default MNIST and CIFAR LeNet steps to 56.7 and 75.1 ms (gh-ocannl-2371, under Performance
below).

**Branchless selects** (assembly censuses, floor vs native targets). At the native `sm_120` target,
ptxas 13.4 emits a conditional branch in all four hand-built value-select kernels, so CUDA's
branch-free claims are scoped to the floor PTX target. On Metal, AIR from Metal Toolchain 32023.922
keeps one `br i1` on each select's line. These are AIR readings, not GPU machine code
(gh-ocannl-1822, gh-ocannl-1828).

**Hardware coverage of this theme.** Each claim above was run only on the hardware it names:
- CUDA: an RTX 5070 Ti Laptop GPU (`sm_120`).
- HIP: a discrete RX 7700S (gfx1102) and a unified-memory Radeon 8060S (gfx1151).
- Metal: an M4 Max and an M4 Pro.
- Native Windows: one box.
- Extra fleet runs:
  - the full Metal `@runtest` on the M4 Pro at `ulimit -n 256` (1099 s, no descriptor growth);
  - every GPU route of `codegen_text_inventory`, 241 aliases, on CUDA and both HIP memory models;
  - a full `-j 8` suite at CUDA's native PTX target;
  - GPU tests under device-memory churn on CUDA and on discrete HIP;
  - executed checks of the unfused `Tile_mma` scalar fallback under precise math, and of the
    concurrent HIP metadata discovery under the device-init watchdog (gh-ocannl-1910,
    gh-ocannl-2402, gh-ocannl-2438, gh-ocannl-1825, gh-ocannl-1834, gh-ocannl-2561).

#### Performance, search and measurement

**Untuned Metal training** (mac-studio, M4 Max; each step a paired same-window A/B, identical
binary where noted). Reduction sinking alone, 6 paired rounds, f32 default profile, bitwise
results: `gpt2_mini_train` 67.15 to **47.62 ms** (0.709×), LeNet 33.59 to 14.60 ms (0.435×),
`cifar_resnet` 356.3 to 176.9 ms (0.497×). Under `performance` with model scheduling, GPT-2 is
unchanged (1.004×) and LeNet gains as before (0.436×) (gh-ocannl-2507). Adding the split in the
next window: untuned `cifar_resnet` 176.20 to **54.42 ms** (3.24×). bf16 `gpt2_mini_train` went
47.49 (before the sink) to 45.58 to **39.83 ms** in one window (gh-ocannl-2506). The final-head
check agrees: untuned `cifar_resnet` 174.85 to 54.37 ms, tuned 80.59 to 53.30 ms, and
`cifar_conv` 202.07 to 59.82 ms with the split off and on in one binary. CUDA and unified HIP
stayed within 0.31% (gh-ocannl-2505). Earlier, materializing the scanned `relu.grad` took the
default MNIST LeNet step from 1323.1 to 56.7 ms and CIFAR LeNet from 2059.3 to 75.1 ms; forced
materialization reads 38.9 and 48.9 ms (gh-ocannl-2371). The `cifar_resnet` figures chain two
paired windows, not one end-to-end pair. At the 1.2 tag the benchmark harness read this cell at
397 ms, 5.8× cc's, which is unpaired against today's.

**Untuned CUDA and HIP.** Model-ordered seeding, exclusive ABBA, identical losses: untuned
`gpt2_mini_train` 6.49 to 6.34 ms on CUDA (RTX 5070 Ti Laptop, −3.2%) and 16.09 to 14.48 ms on
discrete HIP (RX 7700S, −9.9%), at 8–10% more compile time (gh-ocannl-2516). `#pragma nounroll`
made the untuned plan at the batch-256 output projection 3.85× faster on discrete HIP and 1.59×
on unified HIP, a site measurement (gh-ocannl-2535). Source-minor staging took CUDA's best `qkv`
batch-8 leaf from 0.0230 to 0.0199 ms (gh-ocannl-1842). The `nopad` twin moved discrete HIP's
batch-256 output-projection crown 0.981× (gh-ocannl-2518).

**bf16 `gpt2_mini_train` on GPUs.** Recognizing the one-hot ops through the cast took the step
from 8.86 to **6.93 ms** on CUDA (0.781×) and 13.57 to 12.20 ms on unified HIP (0.899×). Losses
moved by at most 3.4e-5 (gh-ocannl-2374). The parallel scatter cut its region from 0.335 to
0.045 ms on CUDA and 0.254 to 0.055 ms on unified HIP. The step gained 4.5% on CUDA (6.82 to
6.51 ms) and nothing measurable on HIP (12.08 to 12.06 ms, inside the spread) (gh-ocannl-2443).
On Metal the same partitioning cut the scatter region from 0.83 to 0.46 ms but moved the step
0.995×, inside the spread, so Metal keeps one workgroup (gh-ocannl-2494). Before gh-ocannl-2362's
f32 gradient accumulators, bf16 ran 2.0–2.1× f32 on unified HIP and 2.4–2.5× on discrete HIP, a reading taken with co-tenants
(gh-ocannl-2328). No bf16-against-f32 pair was re-run afterwards.

**Select policies.** HIP's load-free rule took approximate `gpt2_mini` inference on unified HIP
from 5.674 to **4.595 ms** over six pairs with identical losses. That removes most of the 1.2
tag's 1.29× regression; the step still reads 4.2% above October 30's, across windows. Its
training control spans 0.932–1.049, unresolved (gh-ocannl-2427). On Metal, `?:` beats eager
blending by 15.6–35.1% in parallel loaded-arm kernels, and blending wins 29.4–47.3% in serial
loops. Untuned `cifar_conv` went from 533.30 to 430.08 ms (0.807×) (gh-ocannl-2400). On CUDA,
blending cut max-pool backward by 34% (`sm_75`) and 22% (`sm_120`) but slowed sparse equality by
about 4%. A whole `cifar_conv` step read 0.994× and 1.016× of short-circuiting, so nothing ships
(gh-ocannl-2281, gh-ocannl-2326). With the kernel held fixed, moving its output buffer alone
changes the select benchmark's ratio from 0.98–1.00 to 1.30–1.47. Select timings carry that
placement confound (gh-ocannl-2499).

**Metal MMA tiles** (M4 Max). With the scratch boundary, a wide bf16 tile at n = 2048 runs 0.924×
narrow, where it was about 3.7× before. Wide f16 runs 0.238× narrow at `mma_pd1`. Tuned f16
`gpt2_mini_train` reads 1.011× wide against narrow, inside the spread, so `Fp16_auto` stays narrow
(gh-ocannl-2372). An f32 `simdgroup` fragment takes 12.70 ms at 2048³ with looped fragment
indices against 1.71 ms with literal ones, because the loop spills. Production is unchanged and
the specialization is open (gh-ocannl-2373).

**Timing honesty.** On discrete HIP gfx1102, a candidate timed right after another read +21.5%
slower without phase alignment and −0.04% with it, at queue depth 640. Its kernel medians read
+41.0% against +0.5%. Alignment costs about 43–52 µs a call after a 200 ms first call
(gh-ocannl-2509). Over six `gpt2_mini` sites the decoder recognized 276 of 284 probes. The 8 it
declined were cross-engine skews at batch 256 (gh-ocannl-2533). Metal's isolated screen refused
44 and 111 of 195 windows as dispersed, while queued timing admitted all 780 calls
(gh-ocannl-2409). The two-stage screen cut the dominant-kernel instrument on `gpt2_mini_train`
from 465–480 s to about 106 s on unified HIP, and from 354–357 s to about 44 s on CUDA, naming
the same kernel (gh-ocannl-1818).

**Baselines at the 1.2 tag** (`benchmarks/report-tagline-gpt2-20261120.md`,
`benchmarks/report-gh1161-resnet-20261120.md`; each box exclusive, with the October 30 tree as a
same-window anchor). Tuned `gpt2_mini` f32 inference, exact: CUDA 3.279 to **2.151 ms** (1.52×;
2.18× slower than `torch.compile`, 1.37× than tinygrad BEAM=2). Unified HIP 4.311 to 4.082 ms
(1.06×; 1.29×, 1.27×). Metal 6.905 to 6.739 ms (1.02×; 2.73×, 3.30×). Discrete HIP was not run.
gh-ocannl-1630 made the untuned exact cc `cifar_resnet` cells 1.25–1.84× faster on three boxes.
Untuned GPU cells were flat on CUDA and Metal, and tuned cells flat everywhere (gh-ocannl-2008).
The batch-8 `gpt2_mini_train` base move from 15.64 to 13.48 ms is three merges, gh-ocannl-1661
(0.929), gh-ocannl-1777 (0.972) and gh-ocannl-1695 (0.977). Their product, 0.882, matches the
observed 0.884 (gh-ocannl-2428). No tagline or ResNet benchmark was re-run at this release's
head.

**Nulls.** Tensorized seeding of the untuned default at f32-accumulating narrow sites regressed
`gpt2_mini_train` on every GPU, 1.07–1.10× on CUDA and 1.51× for f16 on unified HIP, though an
fp8 matmul ran 0.342×, so it is not adopted (gh-ocannl-2360). The sub-accumulation rewrite left
Metal's bf16 step at 0.996×, within the spread (gh-ocannl-2542). A CUDA resident-block cap was
refuted: going from 24 to 14 blocks per SM costs 1.002× (gh-ocannl-2350). The `auto` gate needs
no register-reuse price: the staged sketch was 5.2–32× faster than the unstaged preset in all five
CUDA cells (gh-ocannl-2349). Skipping the rescue probe after a depth-one fit would never have
fired: 0 of 13 recorded rescues had a usable earlier batch (gh-ocannl-2548). On HIP, stream
synchronize against the bounded poll moved readings −1.4% to +1.8%, so the bounded poll stays
(gh-ocannl-2215). No GPU parallel scan was built: on CUDA the serial scan beats the composed form
18× to 8000×, and a row-less n = 4096 scan takes 47 µs (gh-ocannl-1858). The NEON 4×5-against-4×6
A/B resolved 3 of 84 comparisons, all for 4×5; 77 failed their A/A control on a quiet box, for
reasons still unknown (gh-ocannl-1261). The twin-tile bench's presets, 2,400× slower than seeds,
were an empty schedule in the bench, not a production path (gh-ocannl-2114).

**Regressions and limits.** Fork-join companions gain 1.35–1.8× on x86 (Ryzen 7 7435HS) but cost
2–6.5% on an M4 Max, where a 65,536-cell tail clears the 16384 floor without paying for its
fork-join. Crowns did not move on either box (gh-ocannl-1843). Under `approximate`, untuned cc
`cifar_resnet` on an AVX2 box reads 141.5–142.6 ms against 108.7–109.8 ms exact. Winograd's
transformed contractions lose the sliding-window access that channel vectors need;
`--ocannl_winograd_conv=false` restores 107.4–112.2 ms (gh-ocannl-2429). CUDA's graph allocator
keeps 32 MiB of backing after every graph exec is released (gh-ocannl-2323). Metal still seeds
no untuned matmul (`seeds_untuned_default=false`), and unified HIP and Metal have no fitted copy,
reuse or barrier rates. Phase alignment covers only the measured 16-WGP gfx1102 topology. OCANNL
remains slower than `torch.compile` and tinygrad BEAM=2 on every box measured.

## [1.2] -- 2026-11-06

> Reusable, checked tensor programs. A `%op` function now gets a shape scheme, traced once and
> checked at every application: a contradictory application is refused before its body runs,
> naming the function and the argument, an error no argument can fix is refused at the
> definition, and a failed construction rewinds in a live session. Of the 14 refused programs in
> the error catalogue, 6 report in an earlier phase and none later. Shape inference itself got
> 8–34× faster on depth-16 stacks, schemes or not (one shared-box session, cc, M4 Max). Beyond the
> milestone, among 183 issues completed: dropped graphs give their memory back, gradient
> compositions and writes that were silently wrong are refused, a family of silent inlining,
> mixed-precision and integer miscomputes is fixed, and the untuned `cifar_resnet` cc step is
> about 25% cheaper with bitwise-identical results. The nulls: schemes only check, so they cost
> time rather than save it, about 2× on block stacks and 5× on a decoder, and the row solver
> still has open suspected defects. Winograd's data gradient was built and reverted, a pinned
> staging pool for host transfers did not pay, and no GPT or ResNet benchmark was re-run at this
> release's head. Existing code should expect new refusals (see `### Changed`), `%cd` statements
> that now run in source order, and `~train_step` as a `Tensor.t option`.

### Added

- Shape schemes: a `%op` tensor function gets a scheme, the shape constraints its body imposes,
  traced once and checked at every application (gh-ocannl-404, gh-ocannl-1751, gh-ocannl-1813):
  - On by default: `op_shape_schemes` is `check`, and `off` switches it off for the process. The
    closure built at `()` traces the function it returns; a function without `()` traces at its
    first application. Each outermost application checks the scheme against its arguments, in a
    window that is always rewound, then the body registers as it always has. Graph, tensor ids,
    node uids, generated code and values are the same in both modes.
  - Errors are named and early. One no argument can fix raises when the closure is built, as
    `tracing the shape scheme <f>: ...`, and one that depends on the arguments at the application,
    before the body runs, as `applying the shape scheme <f> to <args>: ...`. A window kernel
    nothing can size is refused at the definition too (gh-ocannl-1803).
  - A function qualifies when the function it returns takes only tensors. `[@@ocannl.no_scheme]`
    on the binding, or `[@ocannl.no_scheme]` on a `fun`, opts one out. A trace a scheme cannot
    carry leaves the function unschemed, with one stderr warning per function and reason
    (gh-ocannl-1791).
  - Option-valued tensor parameters, annotated `~(p : Tensor.t option)` or
    `?(p : Tensor.t option)`, get one scheme per presence pattern, so training and evaluation are
    traced and refused separately: 2^k traces per closure for k such parameters (gh-ocannl-1792).
  - Random draws, a capture reference made outside the function, and one reference bound both as
    a dimension and as a row all trace; such a reference is checked against its state at each
    application (gh-ocannl-1791, gh-ocannl-1890).
  - A checked application vouches for the applications in its body, so a whole model is one check
    and one signature. The `Nn_blocks` blocks built at `()` carry schemes, the transformer stacks
    included, as do `Demo_models.sokoban_cnn` and `mobile_cnn` (gh-ocannl-1792, gh-ocannl-1814,
    gh-ocannl-1891). `test/operations/nn_blocks_definitions.expected` lists their signatures.
  - The explicit layer is `Tensor.Scheme`: `trace`, `instantiate`, `to_string` (prints a scheme
    like a type), `check_definition`, and `traced_by`, which returns the schemes a construction's
    closures traced (gh-ocannl-404, gh-ocannl-1753, gh-ocannl-1801). `instantiate` refuses a
    scheme with random draws, which only a body's own application can size.

  Guides: `docs/syntax_extensions.md` § Automatic shape schemes, `docs/shape_inference.md`
  § Shape schemes.
- Explicit checkpoints of the open inference session (gh-ocannl-903): `Tensor.checkpoint`,
  `rewind`, `with_checkpoint` (rewinds only if its body raises) and `with_rewind` (always rewinds)
  put back a REPL phrase or notebook cell, and clear a failed construction's taint. A closure
  still commits and nothing executed is undone. This is not `Ocannl.Checkpoint`, which saves
  trained state to files.
- Tutorial `test/operations/reusable_tensor_programs.ml`, excerpted verbatim in
  `docs/tensors_and_contexts.md` § Reusable Tensor Programs: one function at two shapes, its
  scheme printed, named shape errors, and a session recovered with a rewind (gh-ocannl-1753). The
  same guide gains § Shared Gradients (gh-ocannl-1744, gh-ocannl-1781).
- Shape errors print readably at a toplevel: the message, conflicting sizes, failed constraint and
  the tensors it relates, with no raw ids (`Shape.error_to_string_hum`). Both `Printexc.to_string`
  and the exception's sexp use it; `shape_error_full_sexp` (default `false`) restores the raw
  constraints (gh-ocannl-1799).
- `prefix_scan` runs a triangular-mask reduction as one O(n) `Scan_loop` per row: the cumsum
  `a +* "i; i o => o" tri` and its backward, and forward cummax/cummin (their backward stays
  composed). Off by default, on under `approximate`, pinned off under `reproducible`
  (gh-ocannl-1758).
- `cuda_fast_math` and `hip_fast_math` (both default `true`; `profile=reproducible` sets both
  `false`, `approximate` states them `true`, `performance` leaves them): off, the GPU compilers use
  IEEE switches with contraction off, and CUDA's half functions are the precise f32 function
  narrowed once (gh-ocannl-1710, gh-ocannl-1779).
- `Context.to_host_all` reads a list of nodes through one recompute routine, so
  `Tensor.print_tree`, `to_printbox`, `print` and `Train.printf_tree` compile once per printed
  tree, not once per virtual node (gh-ocannl-1737). `depth` shapes the layout only
  (`lukstafi/ocannl-staging` PR #1590).
- `Mixed_prec.Loss_scaler` and `Train.Outlier_detector` gain `save_state` and `restore_state`, a
  line for `Checkpoint.progress`'s `extra`, so a resumed mixed-precision run continues bit for bit.
  Each refuses a state saved under other schedule parameters or window size (gh-ocannl-1726).
- Lifecycle helpers:
  - `Context.buffer_written` reads the ledger's written record for a node's buffer, also on a
    released context (gh-ocannl-1738).
  - `Context.adopt_ancestor` makes a returned context responsible for one a wrapper minted, and
    `Context.same_release_unit` compares release units (gh-ocannl-1762).
  - `Tensor.random_seeds` lists the seeds the session created (gh-ocannl-1727).
  - `Assignments.fold_leaves` and `iter_leaves` are exported (`lukstafi/ocannl-staging` PR #1577).
- Tuning reports:
  - `autotune_log=crown` prints one `autotune-crown:` stderr line per `Autotune.tune` call:
    outcome, crowned candidate and time, and how the beam finals decided it. It adds no search
    work, and `Autotune.crown_fields` / `finals_fields` render the same text (gh-ocannl-1718).
  - `Autotune.report` gains `best_grid` and `grid_serial_timed`, flagging a ranked candidate whose
    Grid loop rendered serially (gh-ocannl-1702). A cache replay carries the storing search's
    beam-finals record, so `Autotune.finals_outranked` explains its times too (gh-ocannl-1725).
  - `Autotune.model_pick` reports `model_default`'s choice without compiling it. It,
    `model_explain` and `placement_surface` take `?target` (`Autotune.model_target`) to judge for
    another backend's facts and limits, so a GPU target's pick can be checked on cc
    (gh-ocannl-1780).
- Debugging switches, default off, set by no profile:
  - `debug_fill_fresh_outputs`: `Context.run` starts a buffer a routine writes before reading, and
    nothing has written yet, from NaN (a byte pattern at integer storage), so a missing write
    shows in the results. Emitted code is unchanged (gh-ocannl-1873).
  - `debug_check_lane_bounds` (cc and multidev_cc only) aborts a kernel on a packed-uniform lane
    extract past its block, naming the lane, the lane count and the precision (gh-ocannl-1867).
  - `debug_check_forward_root_owners` fails `Tensor.consume_forward_code` on a live forward root
    that a scan finds and the owner cells miss (gh-ocannl-1899).
  - `shape_substitution_cross_check` checks the indexed solver against whole-environment
    substitution (gh-ocannl-1904). `Tensor.Scheme.registration_counts` and `registration_times`
    split shape inference's work and wall time by source (gh-ocannl-1752,
    `lukstafi/ocannl-staging` PR #1598).
- `cuda_ptx_target` (default `floor`, set by no profile): `native` compiles every CUDA kernel at
  the device's own arch, a diagnostic for code that only one target exposes (gh-ocannl-1705).

### Changed

- Gradient composition that used to compute a wrong gradient silently is refused:
  - `Context.compile` refuses a second routine of a lineage accumulating into a shared gradient,
    or contributing after the routine propagating from it. Use one routine over the objectives'
    sum, or compile `Train.zero_params_grads ~params` first (gh-ocannl-1744).
  - `Context.run` refuses a routine that accumulates into a gradient without zeroing it once it
    has run its allowance since the last reset: once, or `k` times under
    `Train.grad_update ~accum_steps:k`. A hand-written `%cd` zeroing does not count
    (gh-ocannl-1781).
  - `Assignments.sequence` refuses members owning the same fragment, naming it, instead of running
    it twice (gh-ocannl-1746).
- A write the next forward pass would undo is refused. Build the node with `Operation.init`, or
  make it a parameter:
  - `Train.sgd_update` raises `Session_error` on a stepped tensor the loss's forward code fetches,
    such as a `Tensor.term_init` or literal of at most `limit_constant_fill_size` values
    (gh-ocannl-1776).
  - `Context.compile` refuses any routine writing a node a forward fetch re-establishes in its
    lineage, in either compile order, which covers `Train.sgd_one` and hand-written `%cd` steps
    (gh-ocannl-1876).
  - Slices follow one rule, `Assignments.forward_fetched`: a view of data can be stepped, while a
    view of a fetch-defined parent or a slice lowering to a copy is refused
    (`lukstafi/ocannl-staging` PR #1732).
- `%cd` builds a statement sequence in source order, so the first statement naming a forward root
  embeds its code and later ones read the computed value. `a.forward; { q } =: a + 1` is accepted
  with one copy, and `{ q } =: a + 1; a.forward` is refused as a second copy. An existing sequence
  that relied on the old order computes differently (gh-ocannl-1770).
- `%op` evaluates block-tensor components, concatenation operands and capture lists in source
  order, so their ids ascend as written. Applications keep OCaml's order: `f x + g y` creates
  `g y` first, as it does outside `%op` (gh-ocannl-1869).
- `%op` bodies run once more per closure, or once per presence pattern, for the trace: their
  OCaml side effects happen again unless opted out. An unlabelled parameter after `()` that is not
  a tensor, against the documented convention, is now a compile error (gh-ocannl-1751).
- `Nn_blocks`' `~train_step` takes a `Tensor.t option`, not a static symbol option, on the dropout,
  attention, batch-norm and transformer blocks: write `~train_step:(Some !@step_n)` inside `%op`,
  or `Some (NTDSL.embed_symbol step_n)` outside. The extra tensor shifts later ids, and so
  self-id-seeded draws (gh-ocannl-1792).
- A padded window of even span puts its extra tap on the right, matching PyTorch's
  `padding='same'`: `o=+k` over a kernel of 4 reads `o-1 .. o+2`. `conv2d` with an even
  `kernel_size` and `max_pool2d ~use_padding:true` shift by one tap; odd spans do not move
  (gh-ocannl-1692).
- A row capture reference keeps its row's axes across a closure, not only their product. A later
  row capture must match those axes, so `3x2` no longer passes for `2x3`, and a row with a
  symbolic extent can be reused. `Shape.set_equal` on two row references works across a closure
  (gh-ocannl-1689).
- Shape inference is faster, with schemes on or off. A solution visits only the environment
  entries it can change, provenance is built on demand, and a rank potential replaces most
  rank-cycle searches (gh-ocannl-1802, gh-ocannl-1904, gh-ocannl-1891).
- Shape errors list the failing scheme's own origins first, and `max_shape_error_origins` keeps
  those. The key is now read once per process, so setting it after the first inference has no
  effect (gh-ocannl-1903, `lukstafi/ocannl-staging` PR #1729).
- `~grad_spec:Require_grad` leaves follow the same gradient life cycle as parameters
  (gh-ocannl-1743):
  - `Train.grad_update ~accum_steps` accumulates every leaf gradient the backprop writes, and
    `Train.zero_params_grads` zeroes that set by default. Such a leaf used to keep only its last
    micro-step's share.
  - Reading a differentiable term's gradient, as a saliency map does, works from a plain
    `Context.compile`, where it used to be refused as reading a `Local`.
  - `Train.sgd_update`, `grad_l2_norm`, `clip_by_global_norm` and `grad_checksum` still default to
    the trained parameters; pass such a leaf in `?params`.
- `Checkpoint.save` writes format version 2 with the session's random seeds, and
  `Checkpoint.restore` refuses a program built under others, naming both sides. A version 1
  checkpoint restores with a warning on stderr (gh-ocannl-1727).
- One configuration key is read under one default per process: another default raises
  `Invalid_argument`, naming both. A site meaning something else by an unset key reads the common
  default and maps it, as `Backends.get_backend` maps `backend`'s `""` to `cc` (gh-ocannl-1861).
  With `autotune_cache_dir` unset, the configuration log carries one record for it, not two
  (gh-ocannl-1766).
- A compile that pins contraction off (`cc_backend_fp_contract=off`, `cuda_fast_math=false`,
  `hip_fast_math=false`, so all of `profile=reproducible`) computes a tensorized accumulation as
  the serial loop does, not as a fused FMA. Metal has no such switch (gh-ocannl-1457).
- A plain conversion from `uint4x32` to a scalar is refused on every backend with one message;
  Metal read it as a uniform draw and CUDA/HIP as lane 0's bits. Use `Uint4x32_to_prec_uniform1`,
  `Uint4x32_to_prec_uniform` or `Uint4x32_to_prec_uniform_lane` (gh-ocannl-1785).
- Placements, the flip surface, the memory-budget plan and emitted cc source no longer depend on
  how many nodes the session minted earlier or on build order; equal-cost flip candidates rank in
  program order (gh-ocannl-1777, gh-ocannl-1877, `lukstafi/ocannl-staging` PR #1626).
- The untuned cc default gives each direct conv per-channel vector accumulators, with bitwise
  identical results; `cpu_schedule_channel_vectors` (default `true`) is the switch. Narrow storage,
  inlined and depthwise convs and matmuls keep the scalar chain (gh-ocannl-1630).
- `Schedule_cache.entry_version` goes from 21 to 23, so entries stored by 1.1.3 are searched again
  (gh-ocannl-1725, gh-ocannl-1697).
- On CUDA and HIP, split-reduce singles are timed inside the seeded plan, re-deriving it over each
  other split choice, and seeded singles calibrate at the plan's settled depth instead of probing.
  cc and Metal searches are unchanged (gh-ocannl-1697).
- A shared `Stage` partitions its copy across the workgroup axis its tile does not use, instead of
  having one row of threads copy the whole tile (gh-ocannl-1661).
- Staged GPU seeds with a pad-masked accumulator hold it in registers across the reduction, on
  CUDA, Metal and HIP; f16 outputs there narrow once per tile. The seeding census names the axis
  that forced each pad (gh-ocannl-1736).
- HIP renders value selects as branch-free blends, the branch counts now read from compiled code.
  CUDA keeps `?:`, which its compiler predicates; Metal's census is skipped for lack of an offline
  compiler (gh-ocannl-1695).
- Cost model and ranking:
  - `model_default` prices a per-segment sketch against the lower of the segment's search and
    configured presets (gh-ocannl-1687).
  - cc and multidev_cc publish an advisory `cache_capacity_bytes` of 7447425761, one constant
    fitted on one Zen 5 box. It acts only where `model_peak_*` give cc an envelope, and
    `model_cache_capacity` overrides it (gh-ocannl-1687).
  - `Cost_model.memory_transactions` counts a global access's sectors per launch block, not per
    lane group, so a partitioned staging copy no longer reads as uncoalesced (gh-ocannl-1600).
  - The traffic floor prices every certain accumulator fragment, and `analyze` bounds strided runs
    by sumset (gh-ocannl-1706).
- The inline fan-in guard (`virtualize_max_inline_fanin`) charges a value select as it renders: the
  union of its arms on cc and HIP, the arm wider after expansion on CUDA and Metal. Inlining
  decisions move; values do not (gh-ocannl-1775, gh-ocannl-1874).
- A mixed-precision scope kept in lowered code is removed at render time where compute precision
  makes that exact, so cc `Vectorized` loops render vector code again, bitwise equal. A kernel's
  source and its `.ll` artifact can now differ on this (gh-ocannl-1887).
- A compile whose kernels all hit the kernel cache no longer re-scans each kernel's source, and on
  Metal no longer waits a GPU round trip per zeroed node (gh-ocannl-1675).
- A node's debug name before minting equals `Tnode.label_name`: repeated components stay, numeric
  ones go last (`2_scale` becomes `scale_2`), and a leading digit gets a `_` (gh-ocannl-1686).
  Stored names in `lib/` and `tensor/` follow it (`lukstafi/ocannl-staging` PR #1584).
- `ROADMAP.md`, `docs/proposals/` and `docs/in-progress/` are gone. GitHub milestones state what is
  next, `docs/concerns.md` maps the work, `docs/release-history.md` keeps the history, and the old
  records moved to `docs/design/` or `archive/docs/proposals/` (`lukstafi/ocannl-staging` PR #1739).

### Retired API

- `Tensor.print_forward_roots`: unused, and its output depended on GC timing (gh-ocannl-1899).
- `Backend.sync_device`: uncalled; `Context.sync` is unchanged (`lukstafi/ocannl-staging` PR #1589).
- `Shape.rewind_open_state`: rewinds go through `Shape.checkpoint` and `Shape.Checkpoint.rewind`
  (gh-ocannl-903).
- `Utils`, `C_syntax` and the four ppx modules have hand-written interfaces exporting what the
  repository references, so the rest is hidden, such as `Utils.clean_filename` and
  `filename_concat` (gh-ocannl-1450).
- Deleted from `Utils`: `enable_runtime_debug`, `parallel_merge`, `(!@)`, `sexp_deep_mem`,
  `doc_of_sexp`, `default_indent` (gh-ocannl-1450), and `get_debug_output_channel`
  (gh-ocannl-1784).
- `Tnode.collapse_consecutive`; `Tnode.no_grad_ident_label` takes the label, not the node
  (gh-ocannl-1686).
- `Tnode.prec_of_dalayed`; `delayed_prec_unsafe` holds a sealed `Tnode.Prec_cell.t`, written only
  by `update_prec` and `update_infer_prec` (gh-ocannl-1624).
- `Ir.Indexing.static_symbol` is private: build it with `make_static_symbol` or
  `get_static_symbol`, and change its range with `set_static_range`. `set_solved_dim`,
  `set_solved_sym` and `commit_role` take the one `Indexing.shape_writer`, which `Shape` claims,
  and `Row.commit_symbol_roles` takes `~commit` (gh-ocannl-1624).
- `Assignments.comp` gains `zeroes`, `accumulates` and `accumulation_runs`: build one with the
  `Assignments.comp` function, not a record literal (gh-ocannl-1744, gh-ocannl-1781).
- Backend facts replace backend-name strings (gh-ocannl-1723):
  - `Schedule.backend_is_cpu`, `backend_is_gpu`, `backend_seeds_untuned_default` and `C_syntax`'s
    `node_ident_prefix_for_backend` are gone, for `Context.backend_facts`.
  - `Schedule`, `Schedule_cache`, `Autotune` and `Backends` planning functions take `~facts`,
    mostly in place of a backend name.
- Compiler internals:
  - `Backend.memset_zero` becomes `Backend.zero_ranges` (gh-ocannl-1675).
  - `Affine.image_cardinality_range_ub` becomes `image_cardinality_ub`, and
    `Autotune.cpu_pack_contracts` is private (gh-ocannl-1706).
  - `Low_level.hooks.branches` and `in_order` take `~select`, and `evaluation_reads` and
    `evaluation_reads_of_proc` take `~blends` (gh-ocannl-1775, gh-ocannl-1874).
  - `Compiler_options.nvrtc` and `hiprtc` take `~fast_math` and end in `unit` (gh-ocannl-1710,
    gh-ocannl-1779).

### Fixed

- Inlining a virtual node no longer changes what it computes. Each of these gave wrong values with
  no error; the read now materializes the node, inlines under a guard, or is refused at compile:
  - a node zeroed and written over part of its range, read past that part, replayed the producer
    beyond its loop: `[1;2;3;4]` where the materialized run gives `[1;2;0;0]` (gh-ocannl-1953);
  - a node written in several parts, one of them over a loop starting above 0, served the wrong
    part at the loop's edges (gh-ocannl-1795);
  - a flattened read of a node written per axis, or the reverse, used mismatched coordinates, in
    guards and in plain transposed reads (gh-ocannl-1795, gh-ocannl-1898);
  - a producer `x[2s + t]` read at `x[2u + v]` with `v` past `t`'s loop computed the wrong iteration
    (gh-ocannl-1896);
  - a declared-virtual or inherited node read where no write reaches, or accumulating over no
    init, took an invented zero instead of its entry value; now a compile-time `User_error`
    (gh-ocannl-1897, gh-ocannl-1953, gh-ocannl-1954).
- A cast rounds at its own precision wherever it is placed. On cc a virtual cast twin of f32
  masters (`Twin_auto`, `Twin_virtual`) was read unrounded, so losses changed with twin placement;
  fp8 did this on every backend. Slices round too, so cc mixed-precision losses move
  (gh-ocannl-1866).
- f32 masters with narrow activations: a virtualized `uniform` draw read past its random block,
  giving an infinite loss from step 0 on x86/gcc and a finite wrong one on arm64/clang. An
  initializer now takes its parameter's precision, not `activation_prec` (gh-ocannl-1769,
  gh-ocannl-1865).
- Scope collapse keeps a value's rounding: a bf16 scope over an f32 product read in an f32 sum lost
  it on Metal, CUDA and HIP, and on cc under `narrow_compute_f32=false`; an f32 scope collapsed
  into a bf16 slot computed narrow (gh-ocannl-1739, gh-ocannl-1788).
- Integer values no longer depend on placement or on float detours:
  - a virtual byte `a + b` read as 300 where the materialized node holds 44, a byte `a / b` in a
    float slot gave 3.5, and two uint32 ids above 2^24 compared equal (gh-ocannl-1884);
  - int64 `Max`/`Relu` above 2^53 and int32 `Trunc` above 2^24 rounded through float; integer
    table arms are now integer-typed, and `Mod(Max(a, b), c)` compiles on cc (gh-ocannl-1883);
  - a float-valued subexpression at an integer compute precision computes in float and converts
    once, at its store, scope or `Mod` operand, on every backend (gh-ocannl-1785).
- On cc and Metal a `half` tensor cast into a `uint4x32` counter was converted by value (1.5 became
  1), so its draws differed from CUDA's, HIP's and the host's; it now converts its bits
  (gh-ocannl-1704).
- A parameter under the default packed `uniform` init gets one independent draw per cell when a
  row's bound arrives late. bigram's `{ w }` held 28 values repeated along an axis
  (gh-ocannl-1868).
- HIP's default fast math: every f64 `x / 0`, `x / inf` and `inf / y` was NaN, and f64 `rsqrt` at
  ±0 and +inf too; these are IEEE now. f64 `fmod` of zeros or infinities returns NaN, not a signed
  zero (gh-ocannl-1782, gh-ocannl-1730).
- Compiler decisions read node identity and stated backend facts, never labels, namespaces or
  backend names: a user tensor labelled `fragment`, or a look-alike of an online-softmax tile, no
  longer takes that role (gh-ocannl-1721, gh-ocannl-1722, gh-ocannl-1723, gh-ocannl-1783).
- Graphs give their memory back (gh-ocannl-1745, gh-ocannl-1796, gh-ocannl-1747, gh-ocannl-1762):
  - The session holds backprop and forward roots weakly, checkpoints included, so the GC reclaims
    a dropped graph, evaluated or not. A root dropped unconsumed still refuses its readers,
    whatever the GC has done, and they must be rebuilt.
  - Done entries leave a device's writer-event table, which pinned every graph, so nodes and
    host-init data are collected once the graph's contexts are released, leaves first.
  - Releasing the context `Train.run_once`, `forward_once`, `update_once` or `to_routine` returned
    also frees the initialization or budget context they minted. A fresh graph's host-literal
    constant pool goes with its last binder, across roots.
- `Context.release` retires the ledger's written records for every location it frees or trims, so
  a reused upload-arena tail cannot inherit one (gh-ocannl-1738).
- What a rewind records of discarded work is bounded by what is still reachable, so a long session
  of rewinds does not grow. A stale handle stays refused, naming its rewind, after any number of
  closures and across `Tensor.unsafe_reinitialize` (gh-ocannl-1789).
- Downsampling residual networks solve symbolically as they do concretely: a padded shortcut
  against a valid pool, at equal or different strides. Every benchmark conv and GPT model builds
  under `check` with the dims of `off` (gh-ocannl-1820, gh-ocannl-1823, gh-ocannl-1908).
- Two strided windows over one extent with no integer solution are refused, not truncated onto a
  wrong helper (gh-ocannl-1823).
- A stride-1 valid window of span 1 passes its extent's size and basis through, so acceptance no
  longer depends on constraint order. A named kernel still converts the basis (gh-ocannl-1824).
- `batch_norm2d ~train_step:(Some _)` closes in a fresh session, so conv models with batch norm
  run a training step without compiling an evaluation pass first (gh-ocannl-1955).
- The projection solver refuses what it used to accept or hang on: a window missing the index it
  is equated to, two strides over one axis, a cyclic set of equations and an unsized variable
  kernel each raise a `Shape_error` (gh-ocannl-1889, gh-ocannl-1790, gh-ocannl-1734).
- `%op` parameters: `let%op f ?(stride = 2) x` and a labelled non-tensor parameter of a function
  without `()` type-check, and `?label` before `()` labels inline declarations as `~label` does.
  A labelled tensor only passed on needs `~(p : Tensor.t)` to contribute its label
  (gh-ocannl-1787, gh-ocannl-1885).
- A constant scalar whose store or read cannot inline materializes, where compile raised "already
  virtual"; a cell written at a fixed index and read at a loop index inlines under a guard
  (gh-ocannl-1735).
- Kernels that failed in the backend's compiler now compile: a scope body reading a sibling's local
  (gh-ocannl-1895), integer-precision math on Metal, and byte `Relu`/`Satur01` and half `Not` on
  CUDA and HIP. Integer `Tanh_approx` is refused on CUDA and HIP, as in C (gh-ocannl-1731).
- CUDA: a launch refused device memory for its local-memory reservation retries with a back-off of
  up to 15.5 s, and one that can never fit fails at once with its arithmetic on stderr, where the
  first refusal killed the process (gh-ocannl-1773).
- Metal: a compiler-service crash (`XPC_ERROR_CONNECTION_INTERRUPTED`) is a typed decline of that
  kernel, so a tuning search skips the candidate (gh-ocannl-1436).
- cc on macOS: a code-signing refusal at `dlopen` is retried once after 0.5 s, and a failing
  `cc_backend_verify_codesign` step is a user error naming the key (gh-ocannl-1728).
- `output_debug_files_in_build_directory=true` leaked three file descriptors per compiled routine,
  enough to exhaust a 256-descriptor limit (gh-ocannl-1784).
- With `debug_log_from_routines=true` at `log_level=2`, a default-initialized parameter's init
  routine compiles and logs, where it failed on cc. `uint4x32` values log lane by lane and format
  text is escaped (`lukstafi/ocannl-staging` PR #1583).
- The "lacks node" link refusal over a gradient no routine of the lineage resets names the cause
  and the fix, compiling `Train.zero_params_grads ~params` first
  (`lukstafi/ocannl-staging` PR #1580).
- Tuning:
  - `model_default`'s placement pre-search ranks the lowering a compile prepares, not the bare
    one. The two differed under `buffer_aliasing=true`; `model_explain` is corrected too, and
    `model_choice.mc_placement_rank_ms` reports the rank (gh-ocannl-1878, gh-ocannl-1780).
  - The seeding pre-filter weighs the contracted accumulator fragment against
    `cc_grid_private_bytes_cap`, so the search stops timing packed Grid seeds that cap keeps
    serial (gh-ocannl-1793).
  - Tuned cc matmul search no longer offers k-blocked packed twins `Fuse_epilogue` always refuses,
    and an unbatched k-split fuses at its last segment (gh-ocannl-1612, gh-ocannl-1733).
  - CPU sketch flavors that bind a hardware dimension beside a materialized companion are
    `Excluded` rather than refuted by a witness claiming a rejection cc never makes, and their
    companions take fork-join geometry. `Autotune.lift_cpu_companions` re-proposes them
    (gh-ocannl-1609).

### Measured performance and limitations

**Error locality** (`test/operations/scheme_error_locality.expected`, a shape-only golden). The
catalogue restates 15 shape-error classes from the test suite, one of them an accepted control. Of
the 14 refused programs, 6 report in an earlier phase under `check` than under `off`: 5 at the
definition, 1 moved from the closure to the application. Another 4 stay at the application but
report before the body runs, naming the function. The last 4 stay at the closure by design, and
none reports later. These are classes, not a sample of real mistakes.

**Shape inference time** (`scheme_payoff --bench 5`, total per build with nothing compiled, median
of 5, before the solver work vs this release; cc, M4 Max, one session in a shared slot, so
indicative). Schemes off: `shared` 16 from 434 to 54 ms, `distinct` 16 from 653 to 61 ms, `decoder`
8 from 2,393 to 121 ms and `decoder` 16 from 9,368 to 275 ms. Under `check`: `distinct` 16 from
1,402 to 126 ms and `decoder` 16 from 13,084 to 1,451 ms. Depth 1 gains 2–3×.

**What `check` costs** (same runs, depths 4 to 16): 1.9–2.1× `off` on `distinct`, 1.5–1.8× on
`shared` and 4.6–5.3× on `decoder`, whose scheme traces the whole stack: tracing takes 0.67 of
its `check` time at depth 16.

**Whole-model traces** (`docs/shape_inference.md`; cc, M4 Max). One trace of a depth-64 decoder
takes 1.5 s and 0.84 of one build's allocation; a depth-32 resnet takes 6.4 s and 0.86. Total trace
time is not near-linear: it grows 2.2–2.8× per depth doubling.

**Untuned cc convs** (`cifar_resnet` batch-64 training step p50, channel vectors off vs on, parity
losses identical): 92.35 to **69.59 ms** on an M4 Max (ratio 0.753, faster in 8 of 8 rounds), and
139.2 to 107.8 ms on a Zen 5 box (0.778, 7 of 8; a noisy run, not timing-grade). Only the whole
step was timed at this grade. As a diagnostic, a serial conv-relu-conv forward ran 2.7–5× faster
on a loaded M4 Max. Every measured conv has at least 16 output channels, so sites below the
vector width are unmeasured.

**Tuned search** (`gpt2_mini_train` batch 8, unified-memory HIP, 600 s budget, cold cache, 4
rounds). Calibrating at the plan's depth attempts about 26% more seeded singles (560–566 against
444–447 per cell), and the tuned step p50 goes from 13.48 to 13.17 ms (median paired ratio 0.978,
faster in 4 of 4, sign-test p 0.125). Timing split singles inside the plan held the step (15.64 to
15.53 ms, 0.988, p 0.625) at about 25 fewer singles per budget.

**GPU staging.** At `gpt2_mini`'s output-projection site alone, batch 8, on CUDA (RTX 5070 Ti
Laptop), the partitioned copy takes the best timed leaf from 0.0474 to 0.0215 ms, read by the
tuner's timer in a shared slot. In an exclusive run after it, a deep-K coalesced leaf reads 0.0213
ms against 0.0230 ms for the best uncoalesced one (1.08×). No whole-step before-and-after was run.

**Compile cost** (M4 Max, Metal, `gpt2_mini_train` batch 8 untuned step, 8 paired rounds). An
all-hit link goes from 110.4 to 69.7 ms, a fresh process's first link from 166 to 95.7 ms, and
rendering from 88.6 to 47.2 ms. A whole recompile gains less, 1463 to 1365 ms, because lowering
dominates it.

**Baselines for this release.** The newest benchmark reports
(`benchmarks/report-tagline-gpt2-20261030.md`, `benchmarks/report-gh1161-resnet-20261030.md`) were
measured one test-only merge past the 1.1.3 tag, so they describe 1.1.3, not this release's
compiler work. Tuned `gpt2_mini` f32 inference, exact: 3.28 ms on CUDA (3.31× slower than
`torch.compile`, 2.17× than tinygrad BEAM=2), 7.00 ms on Metal (2.82×, 3.39×), 4.31 ms on unified
HIP (1.36×, 1.39×) and 5.49 ms on discrete HIP (1.11×, 1.36×). On Metal, PyTorch itself read
1.2–1.3× slower after an OS update, which flatters that ratio. Tuned `cifar_resnet` batch 64,
exact, the first tuned cells: 19.85 ms on CUDA, 30.72 on HIP, 80.69 on Metal and 65.39–103.87 on
cc. At batch 1 the tuned GPU step is still 2.6–20× slower than the same box's cc (gh-ocannl-1401,
gh-ocannl-1357). Metal's untuned column remains the old default (gh-ocannl-1404).

**Nulls.** Schemes do not make inference cheaper, the second benefit gh-ocannl-404 claimed:
instantiating a block costs 2.7 ms against 2.3 ms to register its body inline, 127 + 29 constraints
against 183, so schemes only check (gh-ocannl-1752, gh-ocannl-1813). A Winograd rewrite of the conv
data gradient was built and reverted: on untuned `cifar_resnet` under `approximate` it made the cc
step 1.20× slower (84.96 to 102.2 ms, M4 Pro) and raised peak memory 57%, against a Metal step
0.93× at 1.59× compile time, so `winograd_conv` stays forward-only (gh-ocannl-1548). A pinned
staging pool for host transfers never beat today's pageable path on any of three boxes; page-locked
memory gains bandwidth only on CUDA (16.4 to 50.7 GB/s host to device, RTX 5070 Ti Laptop) and is
not built (gh-ocannl-170). An `MTLBinaryArchive` could save only milliseconds: a fresh process
creates about 106 pipelines in 5.5 ms of a 96 ms link (gh-ocannl-1675). The hopeless-window cut for
seeded singles lost to base in 5 of 6 pairs at ratio 1.05, and at 1.10 it bought 3–5% more singles
with no better step, so it stays off with no key (gh-ocannl-1697). No recovered CPU companion flavor
beat the production seeds; the best conv one read 8% slower, 0.994 against 0.920 ms on an M4 Pro
(gh-ocannl-1609). CUDA still admits no coalesced layouts: the score's argmin stays uncoalesced at
all five sites, missing wins of up to 1.48× (gh-ocannl-1821). The default-cap seeding pre-filter
refused no `gpt2_mini_train` seed, the fan-in guard moved no `gpt2_mini_train` decision on cc or
HIP, and the pad-masked register path has no timing at all, so none of them claims a speedup.

**Regressions and limits.** Rounding a cast at its own precision costs cc f16 runs, on an indicative
shared-box reading: 1.12× on the default `mlp_small` step, up to 1.20× on `mlp_wide` with virtual
twins, whose tuned search also loses most matmul candidates because a kept scope blocks tiling
(gh-ocannl-1866, gh-ocannl-1975). The readings it replaces computed unrounded weights. The
partitioned copy moved HIP's 2×2 register-tile rounding under `-ffast-math`, by at most 2.4e-4 at
`qkv` (gh-ocannl-1661). Placement can still change a virtual narrow node with arithmetic in its body
(gh-ocannl-1965), and a virtual f64-to-fp8 cast double-rounds on cc's default (gh-ocannl-1956).
`Context.set_values` on a fetch-defined node is still undone silently by the next run
(gh-ocannl-1959). The row solver's closer reading raised suspected defects, open and not all
confirmed by execution (gh-ocannl-1960, gh-ocannl-1961, gh-ocannl-1963, gh-ocannl-1968). OCANNL
remains slower than `torch.compile` and tinygrad BEAM=2 on every box in both regimes.

## [1.1.3] -- 2026-10-29

> The training experience a newcomer meets. A training loop can stop and resume in a fresh
> process with a bit-identical continuation (`Ocannl.Checkpoint`). Optimizer state is recognized
> from the update that carries it, not from a naming convention. A context reads a virtual node by
> recomputing it, and refuses an unreadable one with a classified reason. Plots gain tick labels
> and legends. Compiling a tensor's code twice in one lineage, and a backprop whose upstream
> gradient no routine computes, are refused instead of silently dropping gradient. The headline
> number comes from beyond the milestone: per-nest cc parallelism makes the untuned
> `cifar_resnet` cc step 2.2–3.65× faster on three CPUs. The nulls: the small `mlp_bn` step
> regressed about 15% on an M4 Max, the new cost-model terms moved no measured pick under the
> seeded default, and seeded singles bought about 2.6% on one HIP cell. Experiment tracking
> (gh-ocannl-122) moved to v1.2.2, and cumulative/top-k operations (gh-ocannl-952) to v1.2.

### Added

- `Ocannl.Checkpoint` resumes training (gh-ocannl-96):
  - `training_state ~routines loss` collects the loss's parameters plus everything a compiled
    routine carries between runs, such as optimizer moments, derived from the lowered code.
  - `save` writes that state and a `progress` record (step, epoch, data position, an optional
    `Stdlib.Random.State.t`, free-form `extra` pairs) to one atomic `Persistence` file.
  - `restore` refuses a state set different from the one saved. Device randomness is
    counter-based, so a resumed run keeps its seed and derives counters from the restored step.

  Guide: `docs/tensors_and_contexts.md` § Stopping and Resuming Training.
- Virtual nodes are readable from a `Context` by recomputation (gh-ocannl-777). `Context.to_host`
  and `get_values` compile and run a throwaway routine that recomputes the node from the reading
  context. `Context.observability` answers in advance, without compiling: stored, host-initialized,
  recomputable, or refused as needing another context, reading routine-local scratch, an aliased
  buffer, a merge buffer or a launch index, or not computed by any routine of the lineage. A
  refused read raises a `User_error` with that reason; `Tensor.print` and `Train.printf` show it
  as a placeholder such as `<unobservable: reads Local h>` or `<not-computed>`.
- `PrintBox_utils.plot` labels intermediate ticks on both axes, takes
  `~legend:[(marker, description); ...]`, and puts the y-axis label above the plot
  (gh-ocannl-103).
- Launch values: `?launch_values` on `Train.run_once`, `forward_once`, `update_once` and
  `Parallel.data_parallel`, whose handle gains `set_launch_value` (gh-ocannl-1629).
- Einsum concatenation works on the operand side, for extraction (`p^o => o`) and replacement
  (`a => a^b`), and integer components such as `3^o => o` parse (gh-ocannl-1656).
- Kernel code caches, so a tuning candidate recompiles only the kernels it changed:
  - CUDA (`cuda_kernel_cache_mib`, default 64) and cc (`cc_kernel_cache_mib`, default 256) join
    HIP's, and cache keys ignore the names a kernel binds and a segment's position
    (gh-ocannl-1529, gh-ocannl-1525).
  - Metal keeps compiled libraries and pipeline states (`metal_kernel_cache_mib`, default 64)
    (gh-ocannl-1605).
  - Large first compiles run concurrently: CUDA splits them into up to `cuda_compile_programs`
    nvrtc programs, and cc into up to `cc_compile_jobs` translation units (gh-ocannl-1603).
- `gpu_default_seed_narrow_storage` (default `false`; on under `approximate`, pinned off under
  `reproducible`) seeds the untuned CUDA/HIP default into contractions whose accumulator is wider
  than their storage, such as bf16 gradients (gh-ocannl-1405).
- Tuning search:
  - Beam finals re-time near-tie contenders together before crowning
    (`autotune_finals_margin`, default 0.1), and the composite playoff swaps an alternate only if
    it wins a shared finals (gh-ocannl-1635, gh-ocannl-1665).
  - `autotune_seeded_singles` (default `true`): on CUDA and HIP, per-segment singles are timed
    inside the seeded untuned plan. Stored schedules re-tune once (gh-ocannl-1664).
  - `autotune_strict_replay` (default `false`) rebuilds each fissioned candidate from its saved
    form after linking and fails the search on a difference (gh-ocannl-1560).
- `Context.link_floor` and `Context.probe_link_floor` plan and trial-allocate the device memory
  every schedule of a lowering needs. `Autotune.tune` refuses a whole search only when that floor
  does not fit, including under `buffer_aliasing` (gh-ocannl-1554).
- Ranking-score terms for launch fill (`model_multiprocessors`, read from IOKit on Apple silicon;
  `model_fill_threads`), tile-MMA and device-gather rates (`model_mma_rate`,
  `model_device_gather_rate`), and a serial kernel's operand re-reads past a configured cache
  capacity. Search bounds price overlapping convolution windows, so conv searches prune more
  (gh-ocannl-1479, gh-ocannl-1495, gh-ocannl-1638, gh-ocannl-1633, gh-ocannl-1601).
- Diagnostics:
  - `log_config_json` (default `false`) prints each resolved setting to stderr as one JSON line;
    `Utils.resolved_config ()` returns the same records (gh-ocannl-1566).
  - `Context.routine.grid` records whether each outermost cc `Grid` loop rendered pool-parallel
    or serial, and why (gh-ocannl-1668).
  - Under `autotune_log`, an untuned compile names the gate that decided seeding
    (gh-ocannl-1641). `Autotune.report` gains finals, re-timed, hopeless-window and dispersion
    fields (gh-ocannl-1632, gh-ocannl-1527, gh-ocannl-1558).
  - `Tnode.label_name` names a node from its label alone, stable where `debug_name` is not
    (gh-ocannl-1606).
- Benchmark drivers: a shared hermetic cell runner (`benchmarks/cells.py`) and a two-revision A/B
  driver (`benchmarks/ab.py`), one result reader (`bench_output.py`), cells that record a
  shipped-untuned substitution and their GPU co-tenants, and median-with-range re-timing
  (gh-ocannl-1565, gh-ocannl-1443, gh-ocannl-1559, gh-ocannl-1521, gh-ocannl-1520,
  gh-ocannl-1524, gh-ocannl-1490, gh-ocannl-1557).

### Changed

- Persistent state is declared by its update (gh-ocannl-793). A node a routine reads at its own
  store position before writing it, as `=:` reading its own left-hand side or a non-clearing `=+`
  does, is read-before-write `On_device`, never virtual. Optimizer moments and momentum need no
  naming convention, and `Train.sgd_one`'s label match is gone. A virtual node with no stored
  computation is refused with its cause and remedy, not as "Stale optimize_ctx".
- Printing a tensor no routine computed shows `<not-computed>`. It used to run the tensor's
  forward code, and parameter initialization, as a side effect of printing (gh-ocannl-777).
- Routine composition is checked per compilation lineage (gh-ocannl-1724):
  - Compiling a tensor's code twice along one threaded context, forward code included, is
    refused, naming the fragment and the earlier routine. `Context.run` the first routine again,
    or compile from an older context; siblings never collide.
  - A routine whose backprop needs an upstream gradient that no routine of its own lineage
    computes is refused at run, naming any sibling that does and the fix; a sibling never
    satisfies it. Terms, parameters included, create no such requirement.
  - `Train.forward_once` no longer discards backprop code, and `*_once` now simply means compile
    and run one time. A later loss whose backprop reads a leaf the once-run left routine-local is
    refused with a named fix instead of silently training nothing; with the leaf materialized it
    trains like a fresh graph.
- A launch parameter (a static index, batch-slice index or symbolic extent) starts unassigned, and
  a routine with one unassigned is refused before it compiles or runs, naming each. It used to run
  at index 0; code that means 0 must say so (gh-ocannl-940, gh-ocannl-1629).
- The default cc schedule parallelizes each top-level nest on its own, when one fork-join does at
  least `cpu_schedule_min_work` scalar updates (default 16384). That key replaces the element-count
  `cpu_schedule_min_parallel`. Below `cc_grid_min_updates` (default 16384) a top-level `Grid`
  launch renders serially, so a small kernel no longer pays a fork-join per call (gh-ocannl-1458,
  gh-ocannl-1564).
- cc renders value-dependent selects (`where`, and the ReLU, max-pool and saturation gates of
  backward passes) without branches when both arms are safe, so step time no longer follows
  activation sparsity; values are bitwise unchanged. On x86 gcc, every `cc_backend_fp_contract`
  mode but `off` makes packed matmul seeds round like the serial loop (gh-ocannl-1622,
  gh-ocannl-1660, gh-ocannl-1682).
- Capture references and row equations:
  - A capture reference shared by two operations, or a pair of row references passed to
    `Shape.set_equal`, equates them as rows with the same axes, whatever the solver resolved
    first (gh-ocannl-1545, gh-ocannl-1617).
  - A capture solved to a symbolic extent records the symbol at closure, and a capture a closed
    inference left without a value is refused with a `Row.Shape_error` when later related, instead
    of the constraint being dropped (gh-ocannl-1616, gh-ocannl-1655).
- A padded (`=+`) window in an einsum result slot, a padded transposed convolution, is refused at
  shape inference. The message and `docs/syntax_extensions.md` give the two-step recipe: the full
  transposed convolution, then a crop (gh-ocannl-1550, gh-ocannl-1619).
- Tuning budgets: `autotune_budget_seconds` counts the base compile, reserves the winner's
  recompile, uses a cache-aware compile estimate, and stops timing once the budget is spent. On
  slow HIP candidates it used to overshoot badly (gh-ocannl-1556, gh-ocannl-1604, gh-ocannl-1667).
- Tuning spends less per candidate: a search lowers its routine once, a timing window is cut early
  once it is hopeless, a slow GPU single skips the depth-2 probe, and on cc a slow serial baseline
  stops sampling after about 3 s (gh-ocannl-1526, gh-ocannl-1527, gh-ocannl-1627, gh-ocannl-1666).
- On CPU backends, a timing window dispersed by a many-core routine's own variance is admitted
  unless a host-load reading shows a co-tenant, so such searches cache again (gh-ocannl-1558).
- `model_default` ranks per segment on the search's own segmentation (gh-ocannl-1512).
- Generated kernels name tensor nodes so that labels like `linux`, `unix` or `uint4`, or labels
  in C's reserved namespace, compile on every backend (gh-ocannl-1338).
- Host reads and writes allocate a constant amount whatever the cell count. The callbacks of
  `Ndarray.init_array` and `fold_bigarray` receive one reused index array: copy it to keep it
  (gh-ocannl-1333).
- `Low_level.optimize` refuses an operand precision annotation it cannot honor, naming the node;
  it used to ignore it silently (gh-ocannl-1709).
- A host refusal of a library the cc backend just built (code signing, system policy) is reported
  as an environment refusal quoting the loader, not as an OCANNL symbol bug (gh-ocannl-1717).
- `Context` refuses more lifecycle misuse with a `Utils.User_error`: an entry point on a context
  whose ancestor was released, and a read-only input never written in its lineage
  (`Ir.Tnode.mark_zero_valid` marks a validly zero one) (gh-ocannl-1462).

### Retired API

- `Train.ensure_printable`, `Context.register_for_print` and the global `for_print_proxies` table:
  reads recompute instead (gh-ocannl-777).
- `Tensor.discard_backprop_code` and the `Discarded` handout (gh-ocannl-1724).
- `Shape.update_step`, `Shape.delayed_var_ref` and the `Ir.Indexing.variable_ref` record are
  private: build them with `Shape.make_update_step`, `Shape.get_variable_ref` and
  `Ir.Indexing.variable_ref`, and solve the last with `Ir.Indexing.set_solved_dim` or
  `set_solved_sym` (gh-ocannl-1573).

### Fixed

- Tuning trains nothing it should not: a search restores its lineage's parameters, optimizer
  buffers and counters before every timing window and at the end. Candidates used to be timed on
  drifting weights, and a search without `timing_ctx` trained the caller's context
  (gh-ocannl-1621).
- A second `Autotune.tune` of a routine replays the stored winner even when a link in between
  proposed node value bounds (gh-ocannl-1614).
- `Fuse_epilogue` no longer fuses a k-split matmul whose accumulator is written again after the
  fused site; a tuned `transformer_names` embedding used to drop tokens (gh-ocannl-1670).
- Pad-masked tensor-core sites on CUDA compute the right forward, fixing wrong tf32 conv seeds on
  `cifar_resnet` (gh-ocannl-1598).
- Routine-local scratch across a lineage: capture walks refuse only the consumer of an inherited
  `Local` or uninlinable read and no longer replay an accumulation twice; reads covered by the
  routine's own writes, or only in a dead arm, compile; a training step recompiled in its own
  lineage compiles; a stored template over uninitialized scratch is refused instead of computing
  NaN (gh-ocannl-1551, gh-ocannl-1620, gh-ocannl-1645, gh-ocannl-1646).
- Recompiles in one lineage no longer stack copies of each virtual node's computation, and long
  merge loops and copy chains keep the ledger and lifecycle chain bounded. Independently created
  contexts share read-only constants safely: a read of one another root overwrote is refused
  (gh-ocannl-1653, gh-ocannl-1654, gh-ocannl-1623).
- Einsum windows: affine offsets past the extent, where result writes were silently dropped, are
  refused, and offset specs parse; dilated padded windows are centered on the dilated kernel span;
  a one-operand padded max window with a captured kernel differentiates (gh-ocannl-1618,
  gh-ocannl-1657, gh-ocannl-1691).
- A scalar node written at a fixed index and read through a one-iteration loop no longer raises in
  `update_memory_mode` (gh-ocannl-1690).
- cc puts large `Local` arrays on the heap past a stack budget instead of segfaulting a worker's
  stack (gh-ocannl-1669). Tuned cc matmul search no longer offers `mma-cpu` sketches that fail
  validation (gh-ocannl-1561).
- Float special values under fast math:
  - HIP `sin`/`cos` of ±inf return NaN, `sqrt`/`rsqrt` keep subnormals, and `fmod` of zeros or
    infinities returns NaN (gh-ocannl-1336, gh-ocannl-1684);
  - CUDA `pow` returns C's results at ±1, ±inf and NaN; Metal `fmod` is the precise one
    (gh-ocannl-1684, gh-ocannl-1515);
  - Metal bf16 storage, copies and widening loads keep subnormals; arithmetic flushes them
    (gh-ocannl-1516);
  - float `Mod` compiles on cc and at half precision on CUDA and HIP (gh-ocannl-1684).
- On Metal, byte counters from 0x80 up are no longer sign-extended into RNG counters, so their
  draws match other backends (gh-ocannl-1580).
- Metal routine logging no longer crashes the host: messages are buffered natively and drained at
  `await` (gh-ocannl-1594).
- With `debug_log_to_stream_files=true`, CUDA and HIP device `printf` reaches the stream files and
  never stdout (gh-ocannl-1636).
- The device-init watchdog covers HIP's driver init when a compile forces it first, and a region
  inherited across `fork` no longer disarms the child's (gh-ocannl-1446). A failed device
  allocation's unwind frees every pool (gh-ocannl-1555). A tensor node header's `mem in bytes`
  prints whenever the dims are resolved (gh-ocannl-1369).

### Measured performance and limitations

**cc parallelism** (untuned step p50, base vs per-nest schedule): `cifar_resnet` goes from 403.6
to **110.5 ms (3.65×)** on an M4 Max, 339.6 to 153.3 ms on the x86 RTX box and 338.1 to 149.9 ms
on a Zen 5 box; `gpt2_mini_train` gains 2.4× on the M4 Max. The small `mlp_bn` step's median
regressed about 15% on the M4 Max. Branch-free selects then made the `cifar_resnet` cc step
independent of the weights' activation sparsity. A padded serial packed GEBP now costs 4% over a
dividing size at m = k = 500, down from 18% (cc, AVX2; gh-ocannl-1563). Each untuned cc direct
conv is a scalar multiply-add chain the C compiler cannot vectorize without reassociation, which
is why Winograd's fewer, vectorizable multiplies gave 1.1.2's 2.22× step; tuning or
`winograd_conv` remains the cure (gh-ocannl-1549).

**Search cost.** Kernel caches cut a candidate's compile: on an M4 Max cc from 7.45 to 4.11 s,
on CUDA (`gpt2_mini_train` batch 8) from 3.46 to 1.73 s, and on Metal from 1.6–2.1 s to 0.6 s, so
the same budgets time far more candidates. The tuned steps did not get faster from it.

**Nulls.** Under the seeded untuned default, the launch-fill, MMA-rate and re-read terms of the
ranking score left every measured pick unchanged; they help `model_default` only with seeding
off. Seeded singles measured a tuned HIP `gpt2_mini_train` batch-8 step about 2.6% faster. Under
the GPU backends' fast math, the saturation gate and HIP's NaN-condition select still disagree
with cc on special values; the tests gate that divergence (gh-ocannl-1647).

## [1.1.2] -- 2026-10-25

> Performance beyond transformers, plus a much faster untuned GPU training step. A reduced
> ResNet-style benchmark (`cifar_resnet`, batch 64 and 1) gives convolutions a measured cell. On
> it, Winograd F(2×2, 3×3) under the `approximate` profile makes the untuned cc step 2.22× faster,
> and the tuned cc step (67.4 ms) beats torch CPU eager (99.4 ms) on an M4 Max. On GPUs, torch
> runs that leg's untuned step 22–141× faster. Most of the conv search work measured neutral. A
> seeded register-tiled default, split reductions on CUDA and HIP, and more recognized matmul
> sites take the untuned CUDA `gpt2_mini_train` batch-256 step from 1720.6 to about 313 ms. Tuned
> search gets wall-clock budgets, refuses an arm that cannot fit before codegen, and always ships
> something at least as fast as the untuned plan. Rounding-changing float algebra is now opt-in.
> A self-operand bug that silently computed only the diagonal of `m * m` is fixed.

### Added

- `cifar_resnet` and `cifar_resnet_b1` benchmark workloads: reduced ResNet-style classifiers
  with padded 3×3 convs, residual adds and strided 1×1 shortcuts. They have OCANNL, PyTorch and
  tinygrad runners and per-site attribution (gh-ocannl-1161).
- `winograd_conv` rewrites eligible 2-D 3×3 stride-1 f32 convolutions with Winograd F(2×2, 3×3),
  with the 16 per-position contractions tuned as matmuls. It is off by default, on under
  `approximate` and pinned off under `reproducible`. It covers the forward pass only
  (gh-ocannl-505).
- `fp_contract`, `fp_reassociate` and `fp_finite_math` license rounding-changing float algebra. All
  three are off by default, on under `approximate` and pinned off under `reproducible`. They
  replace the retired `simplify_fp_algebra` key (gh-ocannl-998).
- Wall-clock budgets for tuning:
  - `autotune_budget_seconds` bounds one `Autotune.tune` search; a budget-cut crown is stored as
    such and replayed (gh-ocannl-1409).
  - `tune_call_budget_seconds` (per call: `?call_budget`) bounds a whole
    `Train.tune_placements` call, dividing what is left among the searches still planned
    (gh-ocannl-1440).
- `Tensor.rewind_to_last_closure` discards everything opened since the last successful
  `finish_inference`. A construction that fails after changing solver state taints the session:
  later constructions and compiles raise with the first failure's provenance instead of silently
  building on it (gh-ocannl-1301, gh-ocannl-1505).
- `Context.link_delta` and `Context.probe_link_delta` plan and trial-allocate a compile's device
  memory without codegen. `Context.get_free_and_total_memory` reports device memory, and tuning
  progress lines show each arm's working bytes and free device memory (gh-ocannl-1493,
  gh-ocannl-1487, gh-ocannl-1424).
- `device_init_deadline` (default 120 s, `0` disables; not on Windows): GPU device discovery and
  opening on CUDA, HIP and Metal run under a watchdog. A wedged driver ends the process with a
  named line instead of hanging it (gh-ocannl-1281).
- HIP keeps a per-process kernel code cache (`hip_kernel_cache_mib`, default 256), so a search
  candidate recompiles only kernels no earlier compile produced. Every autotune compile reports
  its cost (gh-ocannl-1314).
- `autotune_pad_waste_max` (default `2`) drops sketch geometries whose padded work is that many
  times the least-padded geometry's in the same menu (gh-ocannl-740, gh-ocannl-1393).
- `model_cache_capacity`/`model_cache_bandwidth` and `model_issue_rate`/`model_dram_bandwidth`
  calibrate the ranking score behind `model_default` and seeding, with per-class advisories for
  CUDA and HIP. `tools/calibrate_cache_capacity.exe` and `tools/calibrate_issue_rate.exe` fit
  them on a box (gh-ocannl-1253, gh-ocannl-1442).
- `autotune_staffed_singles` (default `false`) times each per-segment single against the running
  composite instead of untuned presets (gh-ocannl-1138, `lukstafi/ocannl-staging` PR #1215).
- Diagnostics:
  - `autotune_log_seeding` prints which sketch family claimed each lowering and which gates
    refused it (gh-ocannl-1407).
  - `Train.tune_placements ?on_ship` receives a `Train.shipped` record that says what shipped,
    whether it was replayed and whether an untuned plan was substituted (gh-ocannl-1438,
    gh-ocannl-1513).
  - `Autotune.report` gains budget, privatize-drop, per-round move and compile-cost fields, and
    tells a degenerate clock from contention (gh-ocannl-1423, gh-ocannl-1360, gh-ocannl-1517).
- `?out_channels` on `Nn_blocks.conv_bn_relu` and `depthwise_separable_conv2d`, and a
  `?width_mult` for `Demo_models.mobile_cnn` (gh-ocannl-880).
- Benchmark drivers: hermetic `bin/` cells with paired whole-process arms and a sign test
  (`benchmarks/bin_cells.py`, gh-ocannl-743). `kprof` per-kernel attribution from traces of the
  step itself works on CUDA and HIP, with per-kernel memory traffic (gh-ocannl-1347,
  gh-ocannl-1392, gh-ocannl-1444).

### Changed

- Untuned CUDA and HIP compiles behind `Train.to_routine` and `Train.run_once` seed a
  register-blocktiled matmul plan, ranked by the cost model
  (`gpu_default_sketch_min_reduction=auto`). They also recognize more matmul sites: tied
  `lm_head` and attention's `v.grad` gradients, and QKᵀ score products. Losses stay bitwise
  identical. Metal is excluded (gh-ocannl-1324, gh-ocannl-1253, gh-ocannl-1413).
- The untuned default splits long, narrow reductions on CUDA and HIP, such as bias and layer-norm
  parameter gradients and the loss sum (`gpu_default_split_reduce_min_serial`, default 1024;
  `reproducible` pins 0). The split reassociates those sums, by up to 2.4e-6 relative. Reduction
  loops sink below write loops so accumulators stay in registers (`gpu_default_reduction_sink`)
  (gh-ocannl-1325, gh-ocannl-1412, gh-ocannl-1414, gh-ocannl-1348).
- Tuned search on CUDA and HIP starts from the seeded untuned plan, so a tuned step is not slower
  than the untuned one even when the search is cut short. Search-less paths compile that plan as
  well. `model_default` keeps it under `performance` and `approximate`, where it used to pick a
  scalar leaf 2.6–35× slower (gh-ocannl-1388, gh-ocannl-1441, gh-ocannl-1477).
- Whole-step tuning fits on smaller devices:
  - `Autotune.tune` releases each candidate after its timing window.
  - `Train.tune_placements` compiles only the placement that ships.
  - A placement arm whose allocation cannot fit is refused before codegen, and the other arm
    ships.
  - Device-memory exhaustion is a typed decline.
  
  (gh-ocannl-1326, gh-ocannl-1408, gh-ocannl-1487, gh-ocannl-1493)
- A warm schedule-cache hit relinks its validated code instead of compiling twice, and a lookup
  works in a read-only cache directory without deleting other regimes' entries (gh-ocannl-1440,
  gh-ocannl-1492, gh-ocannl-1439).
- Convolution search:
  - The conv sketch family is a refinement tree.
  - Staged conv seeds cover zeroed whole-routine sites and merged conv+relu segments.
  - Matmul sketches run when the staged operand has a second reader.
  - Strided 1×1 convs are seeded matmul sites at small batch.

  Stored schedules re-tune once (gh-ocannl-697, gh-ocannl-503, gh-ocannl-1406, gh-ocannl-1147,
  gh-ocannl-1148, gh-ocannl-1397).
- A backend compiler's rejection of a generated kernel is a typed decline on every backend, so a
  search continues past it. A schedule transform's unexpected exception is fatal under
  `strict_failure_classification` instead of being read as a declined candidate
  (gh-ocannl-1387, gh-ocannl-1390, gh-ocannl-1323).
- Typed refusals of misuse, each with a `Utils.User_error` or typed exception:
  - a released `Context`;
  - `Context.run` on an input never written;
  - a write to a closed shape;
  - an unparsable config value (`Utils.Invalid_config_value`, where `autotune_rounds=two` used to
    run as 2);
  - a second domain starting a search (`Autotune.Concurrent_search`);
  - a cc toolchain misconfiguration, naming the command or flag.

  (gh-ocannl-1329, gh-ocannl-1339, gh-ocannl-1301, gh-ocannl-1332, gh-ocannl-1352, gh-ocannl-1350)
- `%op` and `%cd` bind a dimension capture once per call. In a `let%op` function without a unit
  parameter, every call used to share one binding (gh-ocannl-1507).
- An einsum spec that separates multichar axes with whitespace fails with a hint giving the comma
  spelling (gh-ocannl-1454).
- Half and bf16 vectorized loops use 128-bit packed loads and stores on Metal, CUDA and HIP. On
  Metal, half transcendentals compute in f32 and narrow once (gh-ocannl-1295, gh-ocannl-1288).
- Generated kernels list parameters and locals in first-touch order, so fresh builds of one
  program emit identical kernel text (gh-ocannl-1473).
- `lib/` has declared interfaces (`Train`, `Parallel`, `Calibrate`, `Mixed_prec`,
  `Precision_policy`), which hide their helpers. The complete demo architectures move from
  `Nn_blocks` to a new `Demo_models`, re-exported from `Ocannl` (gh-ocannl-1010).
- Retired API:
  - the `simplify_fp_algebra` key (gh-ocannl-998);
  - `Shape.t_of_sexp`; `Shape.t` is a private record and `Shape.on_closure` becomes
    `Shape.set_on_closure` (gh-ocannl-1506);
  - `Low_level.loop_bounds` becomes `loop_ranges`, and `Affine.bounds_range` is gone
    (gh-ocannl-1305);
  - `Cc_backend.vector_registers_setting` becomes `vector_file_setting` (gh-ocannl-1399);
  - unused derived `sexp`, `compare`, `equal` and hash functions (gh-ocannl-915, gh-ocannl-913).

### Fixed

- One tensor used twice as an operand gets distinct projections. `m * m` used to compute only the
  diagonal, and self-concatenation failed with "Ambiguous indices" (gh-ocannl-1476).
- Gradient margins keep the padding value after backward, through concatenation scatters and
  padded windows (gh-ocannl-1474, gh-ocannl-1496).
- A zero fill of a slice-alias view writes the view's slice of its parent; it used to write
  nothing. Statements that address a view's buffer directly are refused (gh-ocannl-1475,
  gh-ocannl-1485).
- Random draws no longer depend on placement:
  - a materialized RNG counter draws the same bits as an inlined one (gh-ocannl-1468,
    gh-ocannl-1498);
  - fp8 `uniform` draws lie in [0, 1) instead of returning raw bit patterns (gh-ocannl-1486);
  - half and bf16 draws stay below 1.0 (gh-ocannl-1434).
- Metal fast math returns IEEE special values and accurate results for `sin`, `cos` and `tanh`.
  Fast `tanh` used to return 0, then NaN, from x ≈ 43.7 (gh-ocannl-1435).
- Warp-shuffle and lane all-reduce forms check warp uniformity under divergent control. This
  fixes wrong values on Metal. The Metal packed path no longer stores `float4` packs into fp8
  buffers (gh-ocannl-1334, gh-ocannl-1295).
- `batch_norm1d`/`batch_norm2d` accept any batch size on one instance (gh-ocannl-1507).
  `Nn_blocks.global_avg_pool2d` averages instead of summing and drops the spatial axes, so
  `mobile_cnn` and `sokoban_cnn` run (gh-ocannl-880).
- A parameter axis sized only by a fixed-index einsum output fails with "Unresolved parameter
  dimension", naming the spec (gh-ocannl-1508).
- Tuning shipped what it timed:
  - Arm A's crown replays after arm B searches; it used to ship the untuned default and re-search
    on every warm call (gh-ocannl-1480).
  - A winner is not compiled into a context that lowers differently (gh-ocannl-1421).
  - Padded convolutions key the schedule cache, so their winners replay (gh-ocannl-1384).
  - Searches with a footprint-default node, or with a model pre-filter that hits a builder
    refusal, no longer abort (gh-ocannl-1481, gh-ocannl-1437).
- Merge-buffer reads under a routine's own constant `Where`, and capture walks meeting a
  merge-reading inherited value, compile (gh-ocannl-1469, gh-ocannl-1514).
- GPU shared-memory accounting charges what kernels declare. Kernels with fragment scopes, fused
  conv and MMA twins, and `Scan_loop` beside a matmul compile (gh-ocannl-1452, gh-ocannl-1255,
  gh-ocannl-1330, gh-ocannl-1342, gh-ocannl-1453, gh-ocannl-1134).
- cc kernels:
  - A scratch-product matmul is parallelized (gh-ocannl-1343).
  - Register tiles survive wider vectors and derive from the target's register file, so SSE no
    longer spills (gh-ocannl-1317, gh-ocannl-1285).
  - aarch64 gcc 13/14 no longer spills or scalarizes (gh-ocannl-1158).
  - Long routine names and concurrent processes no longer break build artifacts
    (gh-ocannl-1335). On Windows, debug files of a routine named past about 150 characters
    still exceed `MAX_PATH` (gh-ocannl-1411).
- CUDA and HIP graph execs are destroyed at context finalization and exit (gh-ocannl-1445). A
  use-after-free on releasing a forked context that shares an upload arena is fixed
  (gh-ocannl-1328). ROCr's repeated time-stamp warnings are collapsed into one line plus a count
  (`collapse_foreign_stderr_noise`, gh-ocannl-1370).
- Under `gpu_serial_lanes=admitted`, fission no longer costs a lane nest its lanes
  (gh-ocannl-1239). Every shipped kernel compiles in isolation again (gh-ocannl-1391).
- `Calibrate`'s working-set and issue-rate sweeps time kernels on the monotonic clock. On Windows
  they used to time microsecond kernels as 0 ms (gh-ocannl-1411).

### Measured performance and limitations

**Convolutions** (`cifar_resnet`, M4 Max unless noted):
- Winograd under `approximate` takes the untuned cc step from 407.4 to **183.2 ms (2.22×)**.
  - Peak memory rises from 102 to 228 MiB.
  - It is neutral on Metal, where backward kernels the rewrite leaves direct dominate.
- Second-reader staging puts the tuned cc step at **67.4 ms**, against torch CPU eager's 99.4 ms.
- The other conv search changes measured neutral or null: the family tree, strided 1×1 seeds at
  batch 1, and CPU blocktile padding (gh-ocannl-741, measured and not landed).
- Untuned, the leg is far behind torch. When it was added, torch's step was 106× faster on CUDA,
  141× on Metal and 22× on HIP. On the x86 RTX box it was 47× faster than untuned cc (520.7 vs
  11.2 ms). Tuned GPU cells are not yet taken.
- Pad-waste pruning cuts conv search wall time by 45% on cc and 17–42% on Metal, with the same
  crowns.

**Untuned GPU training.** For `gpt2_mini_train` on an RTX 5070 Ti, the seeded default takes the
untuned step from 48.30 to 15.41 ms at batch 8, and from 1720.6 to 562.6 ms at batch 256. Split
reductions take batch 256 further, to **313.4 ms**; torch CUDA eager ran 186.67 ms. The HIP
discrete box goes from 4067.0 to 587.4 ms at batch 256. These numbers come from successive PRs
measured in separate windows.

**Tuned GPU training.**
- A tuned batch-256 step now runs on a 12 GiB card, at 530.5 ms (gh-ocannl-1326).
- Under a 900 s budget, the replayed crown is 311.4 ms against an untuned 314.6 ms: the search
  now finds little beyond the seeded default.
- The two-arm A/B is still impossible at batch 256, because materialize-all needs 28.2 GB; that
  arm is now refused in 0.3 s.

**Model.** The ranking score orders only 25–40% of measured-apart pairs correctly, so the
fastest leaves still beat the seeded plan by 7–42% at the cells where `model_default` was
measured. Per-site flip-chain profitability (gh-ocannl-717) moved to v1.2.2 pending a workload
with mixed sites.

## [1.1.1] -- 2026-10-15

> Consolidation after the transformer work, released as a bounded set against a release gate:
> CI green on master, including Windows and a PR-time OCaml 5.3 leg; three soundness fixes in
> cross-nest dependence, flattened-index scheduling and tensorized test claims; and a re-run of
> the full-step training comparison. Backward-contraction sketches make the tuned CUDA
> `gpt2_mini_train` batch-8 step 1.51× faster, but torch eager remains 2.88× faster tuned and about
> 9× faster untuned. Most of the remaining work is search follow-through, typed resource refusals
> and diagnostics.

### Added

- Backprop's weight and data gradients are recognized as matrix-multiplication sites, so tuned
  searches seed tiled, register-tiled and tensorized sketches for training's backward
  contractions; untuned defaults are unchanged (gh-ocannl-1183).
- `Schedule.Coalesce` merges two nested loops into one; a coalesced tuner branch lets attention
  projections use a column tile wider than one head (gh-ocannl-1165).
- `batch_norm1d` and `batch_norm2d` keep channel-wise running statistics under `?momentum`:
  training normalizes with batch moments and updates them, inference reads them (gh-ocannl-879).
- `gpu_lane_all_reduce_simdgroups=auto|<n>` lets fused attention backward's cooperative lane
  reduction span several simdgroups, so heads of width 64 and 128 take lanes; `auto` selects four
  on Metal and CUDA (gh-ocannl-1168, gh-ocannl-1256).
- `gpu_serial_lanes=auto|cut|admitted|off` decides whether lane geometry is worth a kernel
  boundary; `auto` keeps `cut` on Metal and CUDA and selects `admitted` on HIP (gh-ocannl-1167).
- `gpu_elide_covered_zeros` (default `true`) skips a GPU zeroing kernel when the next access is an
  accumulation covering every cell; results are unchanged (gh-ocannl-1257).
- `autotune_round_expansion` chooses how a search round expands the beam; the default `differing`
  expands non-head entries only where they differ from the head (gh-ocannl-1229).
- `autotune_composite_playoff_width` and `autotune_composite_playoff_margin` configure the
  composite playoff; width `0` turns it off (gh-ocannl-1259, `lukstafi/ocannl-staging` PR #1143).
- `Autotune.tune` and `Train.tune_placements` take per-call `?log` and `?progress` overrides of
  `autotune_log` and `autotune_progress` (`lukstafi/ocannl-staging` PR #1053, PR #1072).
- Autotune reports one `Autotune.timing_call` record per timing call, per call or through
  `with_timing_call_observer`; reports tally settle and admission decisions and count retried
  timing windows (gh-ocannl-1263, gh-ocannl-1199, gh-ocannl-1191).
- An einsum parse error from the `...name..` misspelling of a row variable suggests `..name..`, at
  PPX time and at run time; `tools/einsum_check.exe` checks specs from the command line
  (`lukstafi/ocannl-staging` PR #1068).
- Benchmark rows record per-cell settings, ambient `OCANNL_*` knobs, tuned search extent and
  PyTorch's effective precision, and late-killed cells keep completed losses as unaccepted
  checkpoints (gh-ocannl-1273, gh-ocannl-1297, gh-ocannl-1137, gh-ocannl-1208, gh-ocannl-1209).

### Changed

- Tuned sketch candidates fold a reduction's zero initialization into the reduction's kernel,
  cutting tuned `gpt2_mini` forward latency by 4–8% on CUDA and HIP; untuned pipelines keep the
  separate zero kernel (gh-ocannl-1175).
- Fission splits large gradient-zeroing segments into per-shape kernels that keep each node's lane
  plan, making zeroing 4–5× faster on CUDA (gh-ocannl-1169).
- On CUDA, `online_softmax_block=auto` selects the two-pass online rewrite, so the `approximate`
  profile keeps its tf32 gain instead of slowing tuned `gpt2_mini` down (gh-ocannl-1194).
- Step-level tuning re-times near-tie per-segment candidates inside the composite they ship in, and
  fissioned winners store their segmentation and replay it as saved (gh-ocannl-1166,
  gh-ocannl-1164).
- Warm placement-flip chains replay abandoned flips across placement-level and default-valued
  settings, and skip structural twins of a flip that already lost without spending a
  `tune_inline_flips` slot (gh-ocannl-1192, gh-ocannl-1241, gh-ocannl-1272, gh-ocannl-1274).
- Schedule-cache identity includes the tensor-unit arm a numerics mode selects, such as CUDA's
  tf32 gate; CUDA, HIP and Metal caches re-key once (gh-ocannl-1153).
- Placement and cost analyses read dynamic gathers and scatters per coordinate and price provably
  total range guards exactly, instead of refusing or approximating them (gh-ocannl-1174,
  gh-ocannl-1094).
- `Schedule.op_legality` refuses moves that break a pipelined tile's staging scope, so autotune
  prunes candidates the renderer would decline, and both report the same reason (gh-ocannl-1231).
- Each autotune candidate label names exactly one candidate, and a rebuilt winner keeps the label
  it was timed under (gh-ocannl-1230, `lukstafi/ocannl-staging` PR #1139).
- `Context.set_values`, multi-value host initialization and broadcast scalar fills write in place
  with constant allocation; one-element literals honor `limit_constant_fill_size` (gh-ocannl-1258,
  gh-ocannl-1218, gh-ocannl-641).
- Autotune's test and fault-injection seams are per-domain `Autotune.Seam.t` values rather than
  process-wide refs (`lukstafi/ocannl-staging` PR #1142, PR #1152).
- Public surface retired or reshaped: `Autotune`'s `on_batch_depth`, `on_timed_window`,
  `on_timing_retry`, `on_calibration_probe` and `on_batch_decision` give way to `timing_call`
  (gh-ocannl-1263); `Sketch_families.idcs_mention` to `Indexing.axis_index_mentions_symbol`
  (gh-ocannl-1187); `Utils.parse_config_token` returns a structured result (gh-ocannl-916).
- `Numerics` and `Ir.Cuda_mma` have documented interfaces, with their exports unchanged
  (gh-ocannl-915, `lukstafi/ocannl-staging` PR #1057).
- Selected documentation examples compile against the library and its PPX, and the einops and
  slide layer-norm examples match `Nn_blocks.layer_norm` (gh-ocannl-660, gh-ocannl-1219).

### Fixed

- Aligned cross-nest parallelism ranges each side of a dependence by its own loop bounds, so nests
  that rebind one symbol with different bounds can no longer race (gh-ocannl-1282).
- Schedule transforms read a flattened `Sub_axis` index explicitly instead of as coordinate 0
  (gh-ocannl-1293).
- The parallel validator sees barriers the renderer inserts, refusing a multi-warp shuffle
  reduction under lane-divergent control instead of emitting a barrier some lanes skip
  (gh-ocannl-1238).
- Vector-store disjointness proofs range a symbol bound on both sides over the hull of its bounds,
  closing an unsound proof (`lukstafi/ocannl-staging` PR #1051).
- Known and run-time integer powers keep a negative base's sign under fast math on every backend,
  fixing NaNs in GELU backward on CUDA (gh-ocannl-1185, gh-ocannl-1240).
- Fractional and run-time half-precision powers compile on CUDA and HIP and round once from f32, as
  Metal now does too (gh-ocannl-1198).
- HIP f16 attention on gfx1102 produces correct losses and finite gradients, with `__constant__`
  reads intact (gh-ocannl-1182, gh-ocannl-1222).
- HIP refuses kernels whose thread-private arrays exceed the frame limit before codegen, so the
  default-placements arm of `tune_placements` compiles and is searched (gh-ocannl-1313).
- Metal threadgroup-memory overruns are typed hardware-limit declines in autotune and a
  `User_error` from `Context.compile`, rather than fatal pipeline failures (gh-ocannl-1205,
  gh-ocannl-1226).
- Metal wide half/bfloat matrix destinations read coordinates from the float accumulator's layout
  (gh-ocannl-1075).
- Device copies share arenas with host uploads, keeping routines within Metal's binding budget;
  failed copies release their allocation (gh-ocannl-1172).
- Upload arenas size to the arenas a value holds, sibling contexts release independently, and
  releasing an upload chain retires its merge-buffer readers (gh-ocannl-1173, gh-ocannl-1203,
  gh-ocannl-1204).
- Schedule-cache entries are named by a fixed-length key digest, so stores work on Windows without
  long paths; stale or corrupt entries are a typed refusal and a re-search (gh-ocannl-1228,
  gh-ocannl-1242).
- Per-segment sketch candidates find their segments by position, scheduling exactly the segments
  their seeds were enumerated on (gh-ocannl-1243).
- Queued calibration on CUDA and HIP times very short and very slow kernels over valid windows, so
  slow gfx1102 candidates no longer veto the cache (gh-ocannl-1144, gh-ocannl-1184).
- Autotune no longer offers inline flips the virtualizer would reject (gh-ocannl-1152).
- `Train.init_params ~reinit_all:true` restores host-backed parameter defaults before dependent
  initializers run, and fresh contexts keep independent parameter buffers (gh-ocannl-641).
- `resnet_block` compiles without downstream shape constraints, with an optional `out_channels`
  (gh-ocannl-1146).
- The cc backend removes temporary sources and libraries after every compile unless debug output
  asks to keep them, including leftovers of exited processes on Windows (gh-ocannl-1189,
  gh-ocannl-1197, gh-ocannl-1247, gh-ocannl-1268).
- Routine names that collide with GPU header identifiers or C's reserved namespace compile under a
  mangled symbol; a remaining collision is a `User_error` naming the routine (gh-ocannl-707).
- Half- and bf16-storage Max/Min reductions stay vectorized under clang 18 at x86-64-v3/v4
  (gh-ocannl-1157).

### Measured performance and limitations

The release gate's [full-step training comparison](https://github.com/ahrefs/ocannl/issues/1183)
measured tuned `gpt2_mini_train` at batch 8 on CUDA: the backward-contraction sketches take the
step from 23.48 to **15.51 ms** (1.51×), narrowing torch CUDA eager's lead from 4.35× to **2.88×**.
Untuned, torch is about 9× faster on CUDA at batch 8 and 256, and 5.1–6.4× faster on HIP at batch
256. A tuned batch-256 step cannot be searched on a 12 GiB card, because the search keeps the
incumbent's buffers resident beside each challenger. The untuned contraction default, the
remaining gradient reductions and the search's memory wall are follow-up work (gh-ocannl-1324,
gh-ocannl-1325, gh-ocannl-1326).

With CUDA's attention-block fallback, tuned f32 `gpt2_mini` inference under `approximate` replays
at **2.48 ms against 3.50 ms exact** on an RTX 5070 Ti, reversing 1.1's 28% slowdown, with a
roughly 3× higher allocator high-water mark. Multi-simdgroup lane reductions cut default
fused-attention training step times at head widths 64 and 128 by **16–63% on CUDA** and up to 31%
on Metal; `admitted` serial lanes cut HIP training step times by up to 10% at longer sequences.

## [1.1] -- 2026-10-04

> Fused attention and better transformer scheduling. This release delivers attention rewrites,
> GPU scheduling improvements and broader benchmark evidence. The approximate profile remains
> opt-in, with workload-dependent speed and memory tradeoffs; general approximate acceleration
> remains follow-up work.

### Added

- A controlled cross-framework GPT-2-mini inference report compares tuned exact and approximate
  execution with PyTorch and tinygrad on four devices, including same-machine August anchors
  and explicit exclusions for failed replay provenance and missing arms (gh-ocannl-1181).
- Online-softmax attention rewrites reduce probability-buffer materialization; the separately
  gated fused backward removes recognized attention's quadratic gradient intermediates
  (gh-ocannl-483, gh-ocannl-1002).
- A single-pass block attention fold avoids the quadratic score buffer when no later reader needs
  it, as in inference; eligible Metal f32 folds use matrix units. The `approximate` profile
  enables these numerics-changing rewrites (gh-ocannl-1003).
- Footprint-scoped materialization serves eligible affine sub-image reads from smaller private
  scratch instead of a full tensor buffer; `Context.decide_footprint` exposes the choice alongside
  inline and materialized decisions (gh-ocannl-616).
- `Train.tune_placements` persists placement decisions beside schedules, so later processes can
  replay the selected placement and its schedule instead of repeating arm and flip searches
  (gh-ocannl-786).
- `bf16_arithmetic=auto|true|false` controls bf16 accumulator width; `false` selects f32 residency
  on every backend. HIP's default `auto` now selects wide accumulation, while `approximate`
  explicitly retains the narrow option (gh-ocannl-838, gh-ocannl-1051).
- Metal tensorizes f16 or bf16 operands into f32 destination storage, and supports f32
  accumulation for uniform-bf16 matrix operations under the wide policy (gh-ocannl-923).
- `autotune_progress=true` leaves a flushed record of attempted candidates, compile/timing costs
  and the best result so far, including when a search is interrupted (gh-ocannl-1061).
- `simplify_fp_algebra` selects floating-point simplification families for ablation measurements;
  it preserves integer canonicalization and leaves profile settings unchanged (gh-ocannl-998).
- Transformer benchmarks cover batch-1 inference, batch-256 training, sequence and batch scaling,
  and f32/bf16/f16 storage in exact and approximate regimes, with per-leg reports and explicit
  accuracy and comparison limits (gh-ocannl-720).

### Changed

- Default GPU scheduling maps every loop of a proved parallel chain and fills workgroups across
  neighboring axes; schedule-aware fission preserves a kernel boundary when merging would reduce
  a statement's groups or active threads (gh-ocannl-995, gh-ocannl-1133, gh-ocannl-1126).
- Fused attention backward can compute its per-pair reduction cooperatively on GPU lanes;
  `gpu_lane_preamble_reduction=auto` chooses this on Metal/CUDA and retains the plain plan on HIP
  and unmeasured targets (gh-ocannl-1124).
- `approximate` selects `online_softmax_block=auto`: block 16 on CUDA, Metal and CPU, two-pass
  online attention on HIP and unmeasured targets. Explicit block sizes remain available; the
  profile is a numerical tradeoff whose speed depends on the workload and device (gh-ocannl-1171).
- CPU register-tiled matrix operations keep tails vectorized; GCC and aarch64 narrow-storage
  bridges retain register residency (gh-ocannl-620, gh-ocannl-1071, gh-ocannl-1072, gh-ocannl-1101;
  `lukstafi/ocannl-staging` PR #865).
- Timed schedule and placement caches distinguish concrete devices and observed toolchains;
  unavailable device identity disables persistence, while conservative construction limits remain
  backend-wide (gh-ocannl-594).
- Queued timing reuses depth-one calibration samples and bounds CUDA/HIP calibration probes by
  wall time; Metal retries one transient contention-refused window before dropping a candidate
  (gh-ocannl-1074, gh-ocannl-1096, gh-ocannl-1098, gh-ocannl-1060).
- Placement tuning prices actual inliner instantiations, abandons unpromising flips at equal
  search depth, and replays clean abandonment records without a new candidate search
  (gh-ocannl-637, gh-ocannl-1011, gh-ocannl-1110, gh-ocannl-1136).
- `Schedule.Privatize` requires an accumulator precision; `Schedule.privatize ~accum_prec`
  constructs it from the backend's policy so tiled and ordinary reductions use the same width
  (gh-ocannl-1116).
- `Sketch_families` has a documented interface hiding construction internals; the unused public
  `Autotune.mma_tile_for_precisions` entry point is removed (gh-ocannl-1139).

### Fixed

- CUDA staged f16 under the wide policy, uniform-bf16, and fp8 matrix operations keep f32
  accumulators resident across outer reduction blocks instead of repeatedly storing and narrowing
  partial sums (gh-ocannl-925, gh-ocannl-1063, gh-ocannl-1073).
- HIP wide f16/bf16 matrix-operation boundaries derive element coordinates from the accumulator
  fragment type, fixing conversions when operand and accumulator layouts differ (gh-ocannl-1064).
- Uploading many parameters before linking packs them into shared upload arenas, avoiding Metal
  binding-budget failures during checkpoint restoration and transformer training (gh-ocannl-1125).
- Autotune releases admitted candidates when callbacks fail, as well as undispatched GPU
  baselines and displaced winners, preventing retained backend buffers (gh-ocannl-975).
- bf16 conversion preserves NaNs instead of rounding some NaN payloads into infinity
  (gh-ocannl-1069).
- Command-line configuration resolves overlapping names independently: setting
  `online_softmax_backward` or `online_softmax_block` no longer accidentally sets `online_softmax`
  (gh-ocannl-1163).
- CPU shared-library loading, missing compiled artifacts and signing failures carry fatal typed
  link diagnostics instead of being absorbed as ordinary autotune candidate refusals
  (gh-ocannl-1077, gh-ocannl-1142).
- CPU kernels link libm on ELF platforms so fast-math code reaching libmvec loads successfully
  (gh-ocannl-1045).
- HIP destroys device streams at process exit under a bounded teardown, avoiding exit-time
  hangs from pending stream cleanup (gh-ocannl-1036).

### Measured performance and limitations

The [October 3–4 comparison](benchmarks/report-tagline-gpt2.md) measures tuned `gpt2_mini` f32
inference. Exact execution is **2.02× faster on CUDA, 1.31× on Metal and 1.66× on unified-memory
HIP** than the August commit rebuilt on each box in the same measurement window. These are
August-to-current comparisons, not gains solely over v1.0.2.

Approximate execution is **28% slower than exact on CUDA**, delivers **11% lower latency on
Metal**, and is essentially neutral on unified-memory HIP. Every quoted row passed parity;
discrete-HIP master timings failed the clean-replay requirement and have no performance claim.
The campaign produced no controlled training comparison. CUDA exact inference remains 3.41×
slower than exact-pinned `torch.compile` and 2.18× slower than tinygrad BEAM=2 on the measured
fixture; this release does not claim cross-framework performance parity.

The [broader transformer sweep](benchmarks/report-gh720-transformer.md) retains HIP f16 parity
failures, large-batch scaling regressions and incomplete CPU coverage. CUDA approximate
performance (gh-ocannl-1194), HIP replay calibration (gh-ocannl-1184), HIP f16 correctness
(gh-ocannl-1182), batch scaling (gh-ocannl-1183), remaining benchmark coverage (gh-ocannl-720)
and the floating-point algebra-policy split (gh-ocannl-998) remain follow-up work.

## [1.0.2] -- 2026-09-16

> Release note: theme — robustness pulled forward, and compiler elegance through shared
> structure. The milestone was created in the August 26 renumbering to work the robustness and
> engineering-hygiene backlog while its issues still described the code they were filed against;
> it closed 175 issues. The robustness half: one accumulator-width decision across serial, SIMD
> and shuffle reductions; hardware-bound stores that separate threads by destination cell;
> merge-buffer reads as execution dependencies; schedule-cache directories that refuse a foreign
> regime; replayable tensor forward and backprop code; and the int64 FMA, symbolic-extent, Metal
> compile-path, momentum and routine-logging fixes. The last fix in is arithmetic: emulated half
> narrowing rounds the interval just above half of the smallest subnormal instead of flushing it
> (gh-ocannl-981).
>
> The compiler half is the September 14 rebalance's set of eight deduplication issues, each
> expressing a shared idea once with the differences explicit: configuration precedence is one
> resolver, scalar precisions one enumeration, `Low_level`'s analyses one ordered access
> traversal, the C builtins one table that host stubs and cc kernels both compile, the
> warp-shuffle stages one description its own simulator consumes, affine normalization one
> construction with a private payload, and CUDA/HIP scalar semantics one table behind a
> compilation driver all four backends share.
>
> This release quotes no benchmark numbers; performance is v1.1's theme, on the `approximate`
> profile that landed here with fleet acceptance still open (gh-ocannl-719, gh-ocannl-720).

### Added

- `profile=approximate` bundles the numerics-changing performance settings, with a separate
  benchmark parity envelope and regime/provenance columns; fleet acceptance remains open
  (gh-ocannl-719, gh-ocannl-720).
- `Low_level.Scan_loop` expresses forward/backward scalar recurrences with separate previous
  and next state; fused attention and high-level cumulative operations remain future work
  (gh-ocannl-696, gh-ocannl-483, gh-ocannl-952).
- Register-tile geometry is a schedule and cache value that autotune can compare; callers of
  `Sched.tensorize` now supply a final `()`, with optional `?tile` (gh-ocannl-619).
- Pure IR construction helpers install as `arrayjit.ll_builders`, usable without the tensor
  framework (gh-ocannl-954).

- `fp16_arithmetic` is ternary (`auto|true|false`, default `auto`): `false` gives every f16
  reduction accumulator f32 residency. `Numerics.policy.fp16_arithmetic` is `Fp16_auto` (old
  `false`) | `Fp16_narrow` (old `true`) | `Fp16_wide` (new) (gh-ocannl-680, gh-ocannl-789).
- Merge-buffer reads are execution dependencies: a routine reading `p.merge` depends on the
  `Context.copy` that filled the slab, which refuses to overwrite a slab a compiled consumer still
  awaits (gh-ocannl-766, gh-ocannl-779).
- Dead zero stores before localized serial reductions are elided when the reduction provably
  overwrites every cell (gh-ocannl-821).
- Schedule-cache directories carry a regime stamp: an older one prunes the stale generation, a
  newer or malformed one refuses reads and writes; the library's temp-then-rename publications go
  through `Utils.Atomic_file` (gh-ocannl-835, gh-ocannl-780, gh-ocannl-803).
- Benchmark provenance and supervision: `benchmarks/fixtures/DIGESTS.txt` records which box's
  fixture bytes each published number was measured on (gh-ocannl-759); sweep children run under a
  per-cell wall-clock cap, on by default (gh-ocannl-842, gh-ocannl-760).
- `Context.codegen_capabilities` (`supports_f64`, `accum_prec`, asynchronous staging copies) and
  `Ir.Backend_intf.advertises_mma_format` answer capability questions tests used to guess from
  the backend name (gh-ocannl-822).
- `Autotune.report` carries `candidates_contended` and `default_refused`, the per-candidate facts
  behind the window count `timings_contended` (`lukstafi/ocannl-staging` PR #608), and
  `fiss_mma_candidates`, the MMA candidate count scoped to fission sketches (gh-ocannl-822).
- Metal keeps uniform-f16 MMA candidates under `Fp16_wide`: half fragments feed a float
  `simdgroup_matrix` accumulator, narrowed once at the store boundary (gh-ocannl-837).
- `tools/test-run.sh repeat [--alone] N <dune args>` runs one target N times in a clean build
  directory and reports whether the iterations agree, so "does it repeat?" has a supported answer
  (gh-ocannl-896).
- Benchmarks: `fixtures/DIGESTS.txt` declares the measurement fleet (`# measurement-boxes:`), so a
  box with no record for a fixture is reported rather than invisible (gh-ocannl-850); beam cells
  default to tinygrad `PARALLEL=0`, with `--beam-parallel N` the opt-in (gh-ocannl-843).
- A reader-oriented account of OCANNL's remaining design work ships as
  `docs/blog/2026-09-14-what-remains-for-ocannl.md`, linked from the compilation manifesto, with a
  dated directory of every open issue under its milestone (`lukstafi/ocannl-staging` PR #710).
- The cross-machine sweep writes a machine-readable per-run record, `<stamp>-run.tsv`, beside its
  logs: the run's exit kind, a row per selected unit with its outcome or `no-row`, and the
  backend-to-box map as it stands today (gh-ocannl-977).

### Changed

- `Tensor.remove_fwd_root` / `remove_bprop_root` are replaced by `take_forward_code` /
  `discard_backprop_code`; tensor records carry shared consumption state for handout diagnostics
  (`lukstafi/ocannl-staging` PR #665, gh-ocannl-955).
- Already handed-out tensor forward/backprop code can be requested again for recompilation;
  callers still own input availability, execution order, and gradient zeroing/seeding
  (gh-ocannl-955).
- `test-run.sh` keeps locks and run pointers outside the worktree, exposes read-only path/lock
  queries, and distinguishes Dune CLI refusal (exit 2) from a failed test (gh-ocannl-606,
  gh-ocannl-671, gh-ocannl-944).
- `opam install . --deps-only --with-test --with-dev-setup` installs the pinned formatter and
  language server; formatting is checked on PRs instead of a daily sweep (gh-ocannl-938).

- Autotune's default `Queued` timing measures candidates under queue depth (`Isolated` stays
  selectable), withholds contended or non-finite timings from ranking, and reports
  `{ ms; contended; samples }`; `report.timing` is a `timing_mode` (gh-ocannl-755, gh-ocannl-855, gh-ocannl-888).
- Queued timing on CUDA and HIP calibrates its batch depth to the ~10 ms wall the contention rule
  was set for (queue cap 200 → 2048; cc and Metal unchanged); their schedule-cache entries carry
  the `queued-v2` policy generation, so earlier winners re-time rather than replay (gh-ocannl-892).
- Convolution sketch seeds predict their launch geometry, and over-cap candidates are withheld
  before compile as matmul seeds already were (gh-ocannl-739).
- `mma_capability.mma_f16_wide_acc : bool` is `mma_f16_wide_acc_scopes : mma_emission_scope list`
  (`Mma_per_statement`, `Mma_fragment_scope`): seeding derives the scope a site needs from its
  reduction extents; CUDA advertises only per-statement, HIP and Metal both (gh-ocannl-836).
- RTC options (`Compiler_options.nvrtc`, `.metal`, `.hiprtc`) are pure, pinned state, printed by
  sweeps and appended to CUDA, HIP and Metal compile failures; Metal on macOS 15+ selects
  `mathMode=Safe` with fast float functions (gh-ocannl-784, gh-ocannl-848, gh-ocannl-849).
- Metal's serial-accumulation workaround is a volatile cast on device reads, far cheaper than
  the volatile accumulator; the capability is `volatile_serial_accumulation` and
  `Context.routine.volatility` says which sites took it (gh-ocannl-782, gh-ocannl-820).
- Retired API: `Backend.compile_batch` / `link_batch` (gh-ocannl-767); `Tensor.raw_unop` /
  `raw_binop` / `raw_ternop`, collapsed onto `Tensor.raw_accum` + `Tensor.buffer_of` (gh-ocannl-812);
  `Tensor.diff.zero_grads` is a `comp`, not an `asgns` — read `.asgns` (gh-ocannl-771).
- `Indexing.projections` carries one `components` array, not `product_space` /
  `product_iterators` (gh-ocannl-775).
- `Context.Backends_deprecated.footprint` is `Ir.Low_level.footprint` and
  `Context.Backends_deprecated` is `Context.Backends` (gh-ocannl-810).
- `Assignments`, `Indexing`, `Affine`, `Interval`, `Host_inits`, `Compiler_options` and
  `Cpu_topology` have explicit interfaces that hide their zero-reference helpers
  (`Assignments.fold_leaves`, `Affine.equal_verdict`, ...); the removed surface is under gh-ocannl-806.
- `PrintBox_utils` and `Task` have explicit interfaces: `PrintBox_utils.concise_float`, `nolines`
  and `render_group` are private, and its `sexp_of_box`, `sexp_of_dag` and `sexp_of_table_row_spec`
  converters are removed (gh-ocannl-915).
- `Shape.update_step.neutral_elem` is immutable, fixed at creation, and `Shape.product_space_shape`
  takes `~shape ~logic` rather than an `update_step`; `Tensor.op` runs `op_asn` under
  `Shape.with_construction_window`, which refuses a finalization before the op's constraints exist (gh-ocannl-830).
- `Train.to_routine` returns `Context.t * Context.routine`, like `Context.compile`; fix the type
  error with `let _, routine = ...` or chain the context (gh-ocannl-772).
- `?lowered_transform` / `?lowered_transforms` on `Context.compile`, `compile_outcome` and backend
  `compile` are one `?lowered_transform : optimized -> optimized list` (gh-ocannl-768).
- `Context.device_id` is `Context.ordinal`, `?device_id` parameters are `?ordinal`, no alias
  (gh-ocannl-776).
- The memory-budget planner is the `arrayjit.memory_budget` library: `Context.plan_memory_budget`
  → `Memory_budget.fit`, `memory_budget` → `.t`, `budget_plan` → `.plan`, `footprint` and
  `compare_relief_ratio` → `Memory_budget.*` (gh-ocannl-776).
- `Get_dynamic` gather tables decide their own placement: a table that recomputation cannot
  serve materializes (gh-ocannl-734).
- `batch_norm1d`/`batch_norm2d ?momentum` are `?_momentum` and `mobile_cnn ?width_mult` is
  `?_width_mult`: placeholders with no effect, now labelled as such (gh-ocannl-811).
- Scripts under `tools/`, `scripts/` and `benchmarks/`, dune files, workflow YAML,
  `ocannl_config` files and the docs under `docs/`, `AGENTS.md`, `README.md` are scanned against
  `Utils.known_config_keys`, so a renamed key fails the scans instead of drifting (gh-ocannl-790).
- Bootstrap configuration reads go through the ordinary `resolve_config_value` precedence walk, and
  an explicit command-line or environment `suppress_welcome_message=false` now overrides a config
  file's `true`, matching every other key and the source the startup trace reports (gh-ocannl-604).
- CUDA and HIP render scalar operators from one shared table, and cc, CUDA, HIP and Metal share one
  single/batch compilation driver; the dialect differences — vendor types, bf16 arithmetic and
  ReLU, approximate tanh, fp8 narrowing — are explicit arguments (gh-ocannl-770, gh-ocannl-794).
- Host stubs and cc kernels compile the same C builtin definitions, emitted from one table rather
  than restated by hand; the shared half RNG function returns `HALF_T` on both sides, with the
  OCaml wrapper extracting its uint16 bits, so the OCaml API is unchanged (gh-ocannl-656).
- `Ops` owns the canonical scalar-precision enumeration and arithmetic families that renderer and
  precision-family coverage derive from, instead of each restating the list (gh-ocannl-917).
- `Low_level`'s merge-read, spliced-read, loop-bound, scope-symbol, traced-store, hosted-constant
  and fan-in analyses share one ordered access traversal, with explicit policies for discarded
  operands, branches, dead loops, guards and `Scan_loop` initialization (gh-ocannl-630).
- `Indexing.affine` is the single normalizing construction for affine indices and its record
  payload is `private`: callers that built the record directly use the constructor, while pattern
  matching and the s-expression wire format are unchanged (gh-ocannl-774).
- Neutral initialization before an affine assignment is elided only under a bounded coverage proof:
  shifted iterators, strided holes and sparse blocks keep it, while full-extent injective scatters,
  flattened axes and complete concatenations can omit it (gh-ocannl-774).
- The warp-shuffle renderer and its host-side numeric rivals consume one
  `C_syntax.warp_shuffle_stages ~width` sequence; emitted behaviour and accumulator precision
  policy are unchanged (gh-ocannl-875).
- The einsum grammar is conflict-free: `tensor/parser.mly` generates with no Menhir warnings and
  accepts exactly the language it did before, and `&` — which no rule consumed — now raises a lexer
  error naming it as reserved, not a generic parse error (`lukstafi/ocannl-staging` PR #712).
- `tools/test-run.sh` caps dune at `-j 2`, announcing it, when the box reaches its GPU through the
  WSL2 `/dev/dxg` bridge, `OCANNL_BACKEND` names a GPU backend and the caller named no width of its
  own; `tools/box-jobs.sh` is the single source the sweep's own cap now delegates to (gh-ocannl-983).
- `tools/sweep.sh` runs one concurrent lane per machine, units still serial within a lane, so
  remote units start immediately and the wall clock is the longest lane; `multidev_cc` moves from
  the Mac to minix (gh-ocannl-976).
- A remote CUDA or HIP sweep unit collects the kernel's `/dev/dxg` lines from its own window, and
  any `vmbus_sendpacket failed` burst there makes the unit environment-red beside the known-name
  list, so a lost-message burst gets its serial rerun on the first miss (gh-ocannl-979).
- Windows development verification uses the fleet hosts first: manual CI dispatch now defaults to
  the ordinary Linux/macOS matrix, with `windows_only` plus an `expected_sha` the explicit fallback
  and the twice-weekly schedule keeping its Windows leg (gh-ocannl-971).

### Fixed

- Serial, SIMD and shuffle reductions share one accumulator-width decision, fixing RNG
  reductions at reduced precision whose vectorized result differed from serial execution
  (gh-ocannl-754).
- Hardware-bound stores must separate threads by destination cell, rejecting colliding affine
  indices even when they mention the lane; cross-statement barrier-region analysis remains open
  (gh-ocannl-950, gh-ocannl-959, gh-ocannl-963).
- Metal workgroup barriers fence device as well as threadgroup memory, ordering distributed
  zeroing before lane-0 MMA fallback stores (gh-ocannl-963).
- CPU scalar half `uniform1` uses the same 32-bit random-key conversion as GPU backends,
  restoring matching initialization for the same key (gh-ocannl-951).
- Routine logging formats loop indices and array offsets at the selected index width, including
  64-bit `large_models` offsets (gh-ocannl-953; `lukstafi/ocannl-staging` PR #668).
- Tiny CPU Grid loops repeated inside serial loops avoid per-iteration pool dispatch, removing
  excessive fork/join overhead during transformer autotuning (gh-ocannl-933).
- Nested C-syntax rendering owns separate traversal state and preserves the outer render's
  placements, zero tracking and volatility attribution (gh-ocannl-769).
- Autotune partial reports retain completed fission, MMA and split-reduce timing admissions and
  the running best when a post-admission callback raises (gh-ocannl-962, gh-ocannl-972).

- `multidev_cc` launched kernels on whichever static index the host had raced ahead to, so
  `Train.sequential_loop` skipped and repeated batches on that backend alone; launches now bind
  the index at dispatch (`lukstafi/ocannl-staging` PR #592, found and fixed there).
- `Train.sgd_update ~momentum` works: the momentum buffer was left a virtualization candidate,
  failing at lowering; `test/operations/sgd_variants` pins momentum, nesterov, weight decay and
  `grad_scale` against a host simulation (gh-ocannl-772).
- The mul-add→FMA rewrite is guarded to floating-point precisions; int64 mul-add went through
  double `fma` and lost integers above 2^53 (gh-ocannl-824); the C-family renderer now also refuses
  an integer-precision `FMA` outright instead of mapping it to `fma`/`fmaf` (gh-ocannl-873).
- `Tensor.op` raises `Session_error` when a custom `op_asn` forces projections before the
  neutral element is installed, which silently miscomputed padding and guards
  (`lukstafi/ocannl-staging` PR #506).
- `Set_vec_unop` lowering refuses a launch-bound symbolic extent, a defensive guard behind the
  shape solver's existing rejection of such graphs (gh-ocannl-817).
- Reducing over a bound symbolic axis declared with maximum 1 returned its operand where the empty
  sum is 0: the axis has no iterator for the extent guard to attach to, so an extent of zero still
  ran the body once; `Accum_op` lowering now refuses it and names the remedy (gh-ocannl-878).
- Metal on macOS 26 silently took the macOS 14 legacy compile path (`fastMathEnabled=false`): the
  class-level selector query answered false for properties the options object accepts; the query
  now asks an initialized `MTLCompileOptions` (gh-ocannl-881, gh-ocannl-882).
- `debug_backend=flushing` ignored `location_format=no_location`, on both the log-file and the
  stdout-prefixed destinations (gh-ocannl-876).
- `OCANNL_LOG_LEVEL_CC_BACKEND=1` and `=3` compile again (gh-ocannl-823).
- Emulated half narrowing rounds the round-to-nearest-even interval just above half of the smallest
  half subnormal instead of flushing it: `0x1.8p-25` gives half bits `0x0001`, and the cutoff now
  matches `single_to_fp8`'s analogous subnormal path (gh-ocannl-981).

## [1.0.1] -- 2026-08-26

> Release note: theme — consolidation after 1.0: making a green result mean what it says. This is
> the release previously planned as v1.1, renumbered because version-number depth tracks release
> scope in this project (as in the 0.6.x line): the ladder is now
> `1.0 → 1.0.1 → 1.0.2 → 1.1 → 1.1.1 → 1.2` (see docs/release-history.md). Its 135 closed issues were mostly
> filed by PR review cycles, and their common shape is trust: a failing check that cannot be
> `dune promote`d into a golden, an environment variable that cannot be mistyped silently, an
> inlined computation that cannot lose its guard or its repetition loop, a reduction whose
> accumulator width cannot depend on which schedule won, and benchmark rows that say which pass
> produced them and which fixture bytes they measured. The training-loop mechanics land here too:
> LR schedules, global-norm clipping, gradient accumulation, mmap-backed checkpoint loading with
> its Windows arm measured and then pinned by a cross-platform regression test, and
> `trainable_params` as distinct from "needs initialization".
>
> Consolidation still moved the performance needle, because several soundness fixes were
> performance fixes: precision-neutral accumulator localization took the Metal `gpt2_mini` forward
> step p50 from 367.1 to 93.9 ms (−74.4%, gh-ocannl-693); batch-grid twins took the HIP step 1.72x
> (gh-ocannl-643); finer fission took the tuned CUDA step 1.43x (1.56x at tf32, gh-ocannl-574);
> and on CPU, whole-vector FMA took packed f32 GEBP from 12.6 to 127.2 GFLOP/s at the default
> flags (gh-ocannl-614), with the auto-resolved AVX-512 width then worth 130.5 → 225.7 GFLOP/s on
> a Zen 5 (gh-ocannl-621, gh-ocannl-648).
>
> Honest nulls, recorded as such: the two-pass benchmark protocol stays OCANNL-only — no other
> framework's searching cell clears ~10% on both GPU boxes, and the old 2.5–3.5x rationale is
> superseded by a measured ≤10.3% (gh-ocannl-675); the menu's descent into virtualization-inlined
> scopes measured zero loops reached across the whole suite (gh-ocannl-687); and the gh-573/gh-574
> HIP ratios were re-verified end to end after the first session's arm A routines turned out
> profiled-but-never-executed in three of four cells (gh-ocannl-612).

### Added

- **Training-loop mechanics** (gh-ocannl-465): host-side LR schedules (`Train.Lr_schedule`:
  cosine / linear / constant / WSD with warmup, via `Train.host_scalar`); global-norm gradient
  clipping (`Train.grad_l2_norm`, `Train.clip_by_global_norm`, folded into the update by
  `sgd_update ~grad_scale` — gradient buffers stay untouched, llm.c-style); gradient accumulation
  (`Train.grad_update ~accum_steps`, `Train.zero_params_grads`); and the `Train.Outlier_detector`
  sliding-window z-score monitor. Executed-parity coverage against host oracles.
- **Mapped checkpoint and safetensors loading** (gh-ocannl-467, gh-ocannl-587, gh-ocannl-588):
  payloads load as private, copy-on-write `Unix.map_file` regions instead of element-by-element
  decodes, so pages are read lazily by the OS; the checkpoint format gained an `alignment` field
  (old readers and old files keep working); unaligned payloads are decoded rather than mapped (an
  unaligned mapping is undefined behaviour); and the Windows carve-out was measured, found
  unnecessary, and retired — mapping defaults on for every platform (opt out with
  `checkpoint_load_mmap=false` or `?mmap:false`, for a filesystem that does refuse replacement
  under a live mapping), pinned by a cross-platform
  regression test. **Behavior change**: `Safetensors.to_ndarray` returns each payload's own
  precision instead of forcing F32 — pass `?prec` for a fixed target — and I8/I16/F8_E4M3 payloads
  are refused rather than reinterpreted (`to_float32` keeps its F32-only contract).
- **Frozen parameters are not trained** (gh-ocannl-670, gh-ocannl-673): `Train.trainable_params`
  derives the trained subset from the backprop code (`?params` to override) while `loss.params`
  keeps its union semantics as the state set; params-driven helpers over a loss that trains
  nothing raise at construction instead of compiling empty routines.
- **The pre-driver launch gate covers every hardware launch dimension** (gh-ocannl-679,
  gh-ocannl-643, gh-ocannl-684): per-dimension workgroup caps (`max_workgroup_dims`) and the `.y`
  grid extent join the checks, enumerated from one table rather than hand-copied per bound
  (`Backend_intf.max_grid_z` became `max_grid_yz`); new
  `bin/device_props` prints the queried device properties and derived limits the gates compare
  against.
- **Tuning ergonomics and verification**: `Autotune.tune` takes `?name` like `Context.compile`, so
  a nameable computation is a tunable one (gh-ocannl-669); `tune_ship_arm` lets a measurement ship
  a chosen placement arm so the profiled artifact is the one whose losses are reported
  (gh-ocannl-638); and the gh-573/gh-574 HIP measurement was re-verified end to end with every
  quoted routine executed — gh-573 is worth 1.28x end to end (gh-ocannl-612,
  `benchmarks/report-gh612-hip-verified.md`).
- **Cache identity is complete by construction** (gh-ocannl-572): every configuration key is
  classified against the schedule cache's identity (code-borne / keyed component / search-shaping
  / neutral), enforced by `test/operations/digest_completeness`; the cache key gains a codegen
  component covering the emission gates, each backend's codegen knobs, the whole `hardware_limits`
  record, and a cc toolchain fingerprint.
- **The virtualizer's rejection boundary is pinned row by row** (gh-ocannl-658): one minimal,
  executed IR shape per outcome, stating which phase decides it and under which provenance; and
  hand-built lowered code can be executed, not only analyzed, via `Context.compile ?prelowered`
  (gh-ocannl-562). **Behavior changes**: `Context.routine` became a `private` record — fields
  stay readable, but out-of-tree code can no longer construct or functionally update one — and
  `Context.get_values` / `set_values` on a node the
  optimizer placed `Local` now raise instead of serving an unrelated uploaded copy — host access
  requires materializing the node (gh-ocannl-599).
- **A fault-injection inventory for resource-owning seams** (gh-ocannl-571), with a GPU-free
  harness over finalize/release, pool, merge-pool, transfer and cache seams — it found a real
  `from_host` leak before the harness was done; and the cost model's **memory leg is fittable**
  from STREAM-style bandwidth calibration (gh-ocannl-578).

### Changed

- **Soundness fixes that were performance fixes**: reduction accumulators are localized without a
  widening request — an f32 reduction accumulates in a local scope instead of one global-memory
  read-modify-write per step — taking the Metal `gpt2_mini` forward step p50 from 367.1 to
  93.9 ms (gh-ocannl-693); `sk_batch_grid` twins bind the batch/head product to `blockIdx.z`,
  1.72x on the whole HIP step (gh-ocannl-643); finer fission ships the lm_head GEMM apart from its
  row-max so its output axis can spread, 1.43x on the tuned CUDA step (gh-ocannl-574); and
  accumulation chains materialize a running sum instead of re-summing at every consumer
  (`virtualize_max_inline_fanin`, default 8), removing the transformer residual stream's
  quadratic re-derivation (gh-ocannl-573).
- **Accumulator width is policy, not schedule** (gh-ocannl-639, gh-ocannl-663): every
  serial-rendered form of a reduction holds its accumulator at the backend's declared residency
  and narrows once, pinned by a 27-member executed table of schedule compositions
  (gh-ocannl-664); HIP compiles with `-fno-associative-math -fhonor-infinities` so narrow
  reductions and the `(-INFINITY)` mask sentinel survive fast math (gh-ocannl-735).
- **CPU SIMD: whole-vector FMA and the widths to use it at** (gh-ocannl-614, gh-ocannl-621,
  gh-ocannl-648): packed f32 GEBP 12.6 → 127.2 GFLOP/s at the default flags; `cc_vector_bytes`
  auto-resolves to 64 where the target asserts AVX-512; `Max`/`Min` reductions render
  compare-and-select instead of a libm call per lane; and a cross-target `-march` census keeps
  guarded arms compiling wherever a toolchain for them exists (gh-ocannl-650).
- **CPU register tiling reaches 16-bit GEMMs** (gh-ocannl-575): `try_register_tile` joined the
  storage/compute-precision seam, packing stages can mint tiles at the compute precision, and
  pure-fp16 seeds fire exactly where the probe reports native arithmetic — f32-GEBP-over-narrow
  storage reaches 51.3 GFLOP/s at bf16 against a 0.4–0.7 GFLOP/s scalar rendering.
- **fp8 everywhere it was almost** (gh-ocannl-632, gh-ocannl-647, gh-ocannl-657): Metal stores
  e5m2 as a byte with a codec bit-identical to `builtins.c` over all 2^32 floats; HIP guards the
  vendor's defective float→fp8 narrowing; the codecs' exhaustive verification lives in-tree
  (`@slow-fp8_codec_exhaustive`, plus `tools/fp8_soak.exe` as the CUDA/HIP GPU arm).
- **The flip chain's enablement promotion is weighed against measured profitability**
  (gh-ocannl-579, closing the gh-ocannl-514 arc): the new default `tune_flip_ordering=profitable`
  demotes the enablement prior when the family it promotes lost by more than
  `tune_flip_profit_margin` (default 1.25), using evidence the placement A/B already pays for;
  `=cost` and `=enablement` remain as the two unconditional baselines.
- **A "tensorized" timing can no longer be a scalar-fallback timing** (gh-ocannl-626): the
  `Tile_mma` rendering census is derived once inside `Context.compile` and carried on the routine
  (`Tensorized` / `Scalar_fallback` / `Not_requested`), printed wherever timings are reported and
  read into the benchmark reports.
- **The sketch families are a module, and their trees judge what seeding owns** (gh-ocannl-577,
  gh-ocannl-580, gh-ocannl-613, gh-ocannl-591): family construction moved out of `autotune.ml`;
  statically-decidable builder preconditions are tree verdicts, so a refuted family fathoms at
  the root instead of dying candidate-by-candidate; epilogue fusion is a root-level `Choice`; and
  decision labels are typed data. The enumeration and menu keep up with what the schedule ops
  mint (gh-ocannl-666, gh-ocannl-687, gh-ocannl-685, gh-ocannl-709), and `Autotune.report` states
  its outcome as a five-state variant (gh-ocannl-677).
- **Cross-routine splices are reconciled, and deferred computations have stated semantics**
  (gh-ocannl-610, gh-ocannl-611, gh-ocannl-617, gh-ocannl-618): spliced-in leaf reads get
  declared entries, read-before-write flips are judged by per-cell definite-write coverage, a
  routine that optimizes to nothing is a legal empty result, and recompute-at-read is the
  documented semantics of virtual nodes (`docs/lowering_and_inlining.md`).
- **`Local_scope` has a contract, enforced at both ends of the pipeline** (gh-ocannl-584,
  gh-ocannl-681, gh-ocannl-704): a scope body's only effect is on the locals it owns — two live
  miscompiles fell out — and a scope over a materialized node is rejected by name instead of
  silently collapsing to a `Get`.
- **One environment spelling, and no silent demotion** (gh-ocannl-605, gh-ocannl-628,
  gh-ocannl-652): a configuration key is read from `OCANNL_<KEY>` and nothing else; a known key in
  a spelling nothing reads is a fatal startup error naming the spelling that works (on
  case-sensitive platforms — native Windows's case-insensitive environment reads the lowercase
  spelling as the same variable); a mistyped
  variable warns by name (gh-ocannl-629); and per-directory `env_spelling_gate` rules plus
  `env_var_deps` make dune reruns track exactly the declared variables. On the commandline,
  dashes now go all the way (`--ocannl-log-level=1` is read alongside `--ocannl_log_level=1`),
  while a bare `ocannl_log_level=1` with no leading dash is no longer read at all — a positional
  argument belongs to the host application (gh-ocannl-605). `Utils.env_var_names` became
  `Utils.env_var_name`.
- **Test seams that cannot report a false pass**: a test that decides its own verdict reports it
  through `Verdict`, which exits the process nonzero so a regression cannot be `dune promote`d
  into a golden — with a ratchet against unguarded claim prints and empty-collection-safe
  quantifiers (gh-ocannl-601, gh-ocannl-668, gh-ocannl-729); generated-kernel assertions
  establish artifact provenance through `Test_utils.Generated` (gh-ocannl-655, gh-ocannl-723);
  every test stanza declares `ocannl_config` and the repository scans glob rather than trust hand
  lists, with `codegen_text_inventory` enumerating every file that pins emitted-kernel text
  (gh-ocannl-586, gh-ocannl-592, gh-ocannl-703, gh-ocannl-712); floats from device reductions
  stay out of stdout goldens (gh-ocannl-725); and each `@slow` test gets its own `slow-<name>`
  alias.
- **Benchmark trust** (gh-ocannl-675, gh-ocannl-676, gh-ocannl-634, gh-ocannl-737): a diverged
  cell reports DIVERGED naming the step instead of a runner failure; the tinygrad-BEAM and
  torch.compile cells were measured to not need OCANNL's two-pass protocol (≤10.3%, superseding
  the README's 2.5–3.5x rationale); checksums key on the (row, column) pair; `bench_mlp
  --self-test` smoke-tests the measurement path with no fixtures or Python venv; one `Bench_args`
  argv convention across `bin/`; and a green GPU sweep row records whether tests actually ran
  (`incremental-pass` vs `forced`).
- **Startup chatter is opt-in, so a warning on stderr is legible** (gh-ocannl-593, gh-ocannl-595):
  `log_config_sourcing` now defaults to false and `log_level` to 0 (raise `log_level` to restore
  the previous diagnostics), taking a default run's stderr to three lines; the startup
  streams (empty stdout, readable stderr) are pinned by test.

### Fixed

- **A guarded setter's computation is no longer inlined without its guard** (gh-ocannl-651), and a
  candidate's computation is no longer inlined without its enclosing repetition loop
  (gh-ocannl-674) — both stored the computation with the guard or loop silently dropped,
  replaying wrong values at every read site; both now reject at store time.
- **RoPE attention gradient-flow loss diverged 68% on Metal** (gh-ocannl-731): localized reduction
  accumulators join the `volatile` workaround for Metal's pooled-slot compiler-bug family.
- **Intermittent SIGBUS at startup of every arrayjit executable** (gh-ocannl-688): the `Ir.Ops`
  link-forcing block called the uint4x32 stubs with one-element arrays whose four lanes the stubs
  read blind.
- `uint32`/`uint64` ndarrays convert to and from floats as unsigned — a u32 `0xffffffff` used to
  read back as `-1.` through the signed host conversion.
- Emitted float constants are floating literals that round-trip (forced radix point, `%.17g`
  retry; gh-ocannl-623, gh-ocannl-713), and routine names cannot crash codegen — reserved-word
  and builtin collisions are mangled once per compile entry (gh-ocannl-686).

## [1.0] -- 2026-08-13

> Release note: theme — advanced compiler tiers and schedule-quality follow-through. This release
> marks the compilation side reaching the shape argued for in
> [the compilation manifesto](docs/compilation_manifesto.md): schedule inference is a search in
> constraint space, with legality and cost queries answered over *partial* schedules and every
> refusal carrying its witness (gh-ocannl-514). Inlining joined scheduling as a first-class,
> searchable decision (gh-ocannl-555) once the concrete-index tracer was retired in favor of the
> affine access relations (gh-ocannl-554), so the two decision spaces are now one surface. The
> advanced tiers filed for this milestone all landed: CUDA/HIP graph capture (gh-ocannl-488),
> software-pipelined double-buffered staging (gh-ocannl-487), budget-driven rematerialization
> (gh-ocannl-498), the CUDA tensor-core profile's remaining shapes (gh-ocannl-481), and CPU reduced
> precision at both 16-bit tiers (gh-ocannl-517, gh-ocannl-516).
>
> The end-to-end number the milestone is measured by is `gpt2_mini`. The v0.9 sweep left it 72x off
> torch CUDA; the attribution profile (gh-ocannl-531) put 70.2% of the step in five kernels declined
> by one companion-coverage rule, and fixing that rule at the site's arity (gh-ocannl-569) took the
> tuned step from 107.4 to 52.4 ms on CUDA (47.9 ms at tf32) and from 45.6 to 25.4 ms on HIP —
> ~2.05x and ~1.79x, against a predicted floor of ~48.6 ms. Batched/rank-3 matmul sites are seeded
> (gh-ocannl-528), so tensor cores are reachable on transformer workloads at all.
>
> Several results in this release are honest nulls, recorded as such rather than shipped as wins:
> `ldmatrix` over swizzled staging is emitted, crowned and worth +0.1% (gh-ocannl-481); barrier
> elision is free but not faster on a one-simdgroup Metal threadgroup (gh-ocannl-567); software
> pipelining is a ~8% win on CUDA `cp.async`, a null on HIP, and a 1.4–1.5x *cost* on Metal
> (gh-ocannl-487); site-targeted materialization works and loses to both A/B arms (gh-ocannl-558);
> and branch-and-bound's fathoming is real and cheap while its promised strict dominance is not
> reachable everywhere, with the reasons filed as gh-ocannl-577/578/579 (gh-ocannl-514,
> [report](benchmarks/report-gh514-eval.md)). The advisory contract on the cost model held in every
> measured cell: a candidate the model cannot price is never dropped.

### Added

- **Schedule inference as branch-and-bound** (gh-ocannl-514): `Ir.Schedule_space` replaces
  enumerate-then-filter with a refinement tree over *partial* schedules — legality answers typed
  verdicts with witnesses so subtrees fathom pre-compile, `Cost_model.completion_floor` is an
  admissible lower bound, and the placement walk and staged tile lattice ride the same tree. The
  three-machine evaluation is a research output in its own right
  ([benchmarks/report-gh514-eval.md](benchmarks/report-gh514-eval.md)), its nulls stated as nulls
  and its causes filed (gh-ocannl-577/578/579).
- **Inlining as a first-class, searchable schedule decision** (gh-ocannl-555): `Low_level.optimize`
  splits into analyze and specialize so one analysis replays per candidate;
  `Context.decide_inline` carries per-node preferences (legality and observability untouched);
  `optimized.flip_candidates` exposes the cost-ranked decisions; `Train.tune_placements` gains a
  greedy flip refinement (`tune_inline_flips`).
- **CUDA and HIP graph capture of the fissioned step** (gh-ocannl-488), behind
  `gpu_graph_capture`: launch-bound steps gain what launch overhead cost them and nothing else —
  `mlp_small` 0.105 → 0.055 ms p50 on CUDA, ~2x on HIP, `lenet` unchanged; loss trajectories
  bitwise identical.
- **Software-pipelined double-buffered staging** (gh-ocannl-487): `Schedule.Stage
  ~pipeline_depth`, with CUDA emitting `cp.async` on sm_80+. Verdict per substrate: CUDA ~8%
  where the k-loop dominates, HIP null, Metal a 1.4–1.5x cost; refinements are gh-ocannl-576.
- **Budget-driven rematerialization** (gh-ocannl-498): a deterministic selector trades storage for
  recompute over `Inline` flips until the liveness-arena layout fits config `memory_budget`.
- **Batched and rank-3 matmul sites are seeded** (gh-ocannl-528), so transformers reach tensor
  cores at all: on `gpt2_mini`, 16 tensorized candidates timed where there were 0, crowned
  recombination 1.77x against untuned.
- **The CUDA tensor-core profile's remaining shapes** (gh-ocannl-481): fp8 `mma.sync`, typed
  swizzle marks, `ldmatrix` over swizzled staged tiles, per-family arch markers. The measurement
  is a null on the record: +0.096% pooled over 45 paired timings.
- **Site-targeted materialization** (gh-ocannl-558): `Context.decide_materialized` pre-seeds
  individual nodes; it works and loses 0/3 measured cells to the existing A/B arms — neither
  placement arm dominates globally.
- **Config profiles `reproducible` and `performance`** (gh-ocannl-559), picked through the
  ordinary sources with picker-inherited precedence (explicit keys beat a profile of equal
  immediacy). `reproducible` is deterministic and, wherever reasonable, identical across machines
  (cross-backend reproducibility is out of its scope); `performance` is the fastest
  configuration at unchanged semantics, with one named exception — it enables
  `fp16_arithmetic`, the mantissa-for-throughput trade — while result-changing gates like
  `tf32_matmuls` stay on the orthogonal numerics axis. The reference config now ships with every
  setting commented out.
- **Honest search reporting**: `Autotune.report` gains `best_label`, `best_tensorized` (read off
  the winner's schedule, not its label) and `mma_best_ms`, and the placement A/B states when a
  tensorized winner is discarded (gh-ocannl-546, [report](benchmarks/report-gh546-metal.md));
  the tuner reports the untuned default's measured time as `default_ms`, the honest reference
  point (gh-ocannl-552); and `gpt2_mini_train` joins the benchmark suite with gate-cost precision
  legs that report `NOT APPLICABLE` rather than going silently missing (gh-ocannl-551).

### Changed

- **The concrete-index tracer is retired** (gh-ocannl-554): the affine access relations
  (gh-ocannl-494) answer exactly what the enumerating tracer approximated;
  `virtualize_max_tracing_dim` is gone. One `Low_level` analysis is shared across sibling
  candidate compiles under a canonical digest (gh-ocannl-560); affine access paths encode
  intra-statement order with typed components (gh-ocannl-561); and digesting and cache
  canonicalization share a single canonical-llc emission core (gh-ocannl-563).
- **`cc` restricts its worker pool to one core class on hybrid CPUs** (gh-ocannl-530,
  `cc_pool_core_class`): conv-sketch tuning wins that did not port across CPUs traced to pool
  *heterogeneity* — uniform subsets recover 25–34% of tuned time — and the pool signature enters
  the autotune cache key, because crowns do not transfer across pools.
- **Native fp16 arithmetic on the CPU backends** (gh-ocannl-516, config `fp16_arithmetic`,
  default **false** — opt-in, since it trades mantissa for throughput): where the hardware has
  genuine 16-bit arithmetic, fp16 computes in fp16 at twice f32's lanes —
  1.99x on an M-series compute-bound control. `cc_backend_arch_flags` defaults to `auto`
  (`-march=native` silently *downgrades* Apple clang arm64 targets; `auto` probes the family's
  right spelling).
- **16-bit storage, f32 compute on the CPU backends** (gh-ocannl-517, `narrow_compute_f32`,
  default **true**; setting it false restores the previous per-operator rounding): a
  node's precision is storage-only; `cc` computes narrow floats in f32 — strictly more accurate,
  and the precondition for vectorizing 16-bit nodes at all. Measured verdict recorded: fp16
  storage 1.97x on a bandwidth-bound add, bf16 0.91x (its narrowing costs more than the halved
  traffic saves).
- **Operation results close down; `stretch` requests use-site resolution** (gh-ocannl-544): an
  operation result's open row closes to its arguments' shapes and the use site broadcasts it in;
  use-site resolution remains the rule for leaves, parameters and init expressions, and the new
  identity `stretch` requests it by name (`stretch 1.0` replaces the `0.5 + 0.5` idiom).
- **Four explicit barriers per k-block become one** (gh-ocannl-567): load phases group at the same
  anchor and elision keys on `workgroup_shared` (config `elide_pipelined_barriers` renamed
  `elide_staged_barriers`). Free rather than faster on Metal (+0.2% against a ±3–7% noise floor),
  measured and recorded.
- **Config startup chatter goes to stderr** (gh-ocannl-581), so tools whose stdout is a data
  channel need no suppression incantation.
- **CI on OCaml 5.5; Windows off the per-PR path onto a schedule; GPU backends on a daily
  cross-machine sweep** (`tools/sweep.sh`) — CI's runners have no GPU, so Metal/CUDA/HIP were
  never covered there. The `cc` backend's toolchain probes are memoized machine-wide.
- `cudajit` and `hipjit` are pinned to their releases (0.8.0 / 0.2.0, required by graph capture).

### Fixed

- **Companion coverage is judged at the site's arity** (gh-ocannl-569) — the single largest
  end-to-end win in this release: the gh-ocannl-521 rule capped its inspected chain at two loops,
  declining five FFN-class kernels (70.2% of the CUDA `gpt2_mini` step) into naive scalar forms.
  `aligned_chains ?max_chain` lifts the cap; tuned step 107.4 → 52.4 ms CUDA, 45.6 → 25.4 ms HIP,
  values bitwise-verified.
- **A backend's tensor-core capability is keyed on the accumulator format** (gh-ocannl-545): CUDA
  advertised the bf16 multiplicand *pair* that wmma only supports against an f32 accumulator, so a
  uniformly-bf16 network's "20 timed mma candidates" were all scalar fallback under mma labels.
  The general trap — "timed" is not "tensorized" — is recorded.
- **The autotuner no longer accumulates device memory across candidates** (gh-ocannl-550):
  `Backends.finalize` had no caller anywhere; `Context.release` gives it one and `Autotune.tune`
  uses it — peak 1.9 GB against 11.9 GB unfixed on cold tf32 `gpt2_mini` runs. Also: a failed
  placement arm ranks at infinity instead of destroying the other arm's finished winner; a
  fixable pre-timing mistake is a contained `Preflight` decline rather than a poisoned lineage
  (gh-ocannl-564); and a lineage-wide validation failure propagates instead of reading as
  per-candidate declines.
- **The schedule cache key covers the numerics policy** (gh-ocannl-568): a default-flags run
  sharing a cache directory with a tf32-tuned search used to replay the tf32 winner at 5.9x
  slower than not tuning at all, silently. Pre-existing cache entries are invalidated: one cold
  search per program.
- `simplify_llc` narrows its interval environment from enclosing `If` conditions, so schedule
  guards fold where the guard decides them (gh-ocannl-566); a roofline bound violation is
  reported once per process, not once per compile.

## [0.9] -- 2026-08-03

> Release note: theme — program search and optimization. Since 0.8, the schedule system has
> gained hardware tensor-core paths, native affine legality and cost analyses, symbolic runtime
> extents, convolution sketch families, a liveness-based memory planner, deterministic split
> reductions, and a mixed-precision training recipe. Multi-round search over schedule
> compositions is implemented; cost-model-guided default and beam selection are in (config-gated,
> advisory). End-to-end benchmark validation is complete for this milestone: the cross-machine
> sweep (gh-ocannl-476, re-measured under gh-ocannl-538) was run from a wiped autotune cache on
> Metal, CUDA and HIP, and the checked-in reports under `benchmarks/` are the record. The
> practical theme of the second half of the milestone was making the search *survivable*: a
> candidate the toolchain or the device refuses is now a typed, censused decline rather than a
> fatal, a hung dispatch, or a silent omission.
>
> Reduced-precision status: bf16 and f16 training are correct and measured on every backend, but
> generally slower than f32 (gh-ocannl-535). The sweep located the f16 cost — the loss-scaling
> gate's `grad_checksum`, which lowers to one serial reduction that only split-reduce
> parallelizes; with it scheduled, HIP `mlp_wide` tuned f16-static is the first reduced-precision
> cell in the suite to beat tuned f32. Tensor cores are reached and crowned on CUDA (tf32) and HIP
> (bf16); on Metal a tensorized candidate wins an arm but the placement A/B does not ship it
> (gh-ocannl-546, v1.0). CPU reduced-precision arithmetic (gh-ocannl-516, gh-ocannl-517) is v1.0
> scope.

### Added

- **Native affine program analysis** (gh-ocannl-494): `Ir.Affine` and
  `Low_level.affine_accesses` expose loop boxes and access relations; conflict, coverage,
  fiber-cardinality and read-before-write queries drive shared-memory safety, fission, scratch
  validation, and a `Schedule.op_legality` oracle pruning proven-illegal proposals.
- **Analytic cost model** (gh-ocannl-491): footprint/FLOP extraction, roofline lower bounds,
  per-backend envelopes; `Autotune.model_default` picks untuned defaults with zero timing runs
  (`model_default_schedule`) and `tune` gains a keep-fraction pre-filter — advisory throughout:
  candidates without model coverage are never dropped, and calibration logging pairs scores with
  measured times.
- **Hardware matrix units and packed microkernels** (gh-ocannl-412): CUDA renders `Tile_mma`
  through WMMA (f16/bf16) and inline PTX (fp8); HIP through rocWMMA; CPU schedules compose
  register tiling with cache-blocked packing and pool-parallel panels. Accumulator fragments stay
  resident across the serial reduction (gh-ocannl-480); `Stage ~swizzle` marks XOR-swizzled tiles.
- **Convolution schedule families** (gh-ocannl-493, gh-ocannl-500, gh-ocannl-501): implicit-GEMM
  sketches using `Stage` as virtual im2col, blocked tile flavors, epilogue twins spanning the
  whole kernel-window chain, and `Schedule.Fuse_epilogue` folding elementwise consumers into a
  tile's store-back.
- **Pad-to-tile scheduling** (gh-ocannl-485) and **partition / index-set splitting**
  (gh-ocannl-508): tensorized paths cover arbitrary extents (a 33x65x70 matmul register-tiles
  bitwise-exactly), and partition-then-specialize erases remainder and concatenation guards.
- **Launch-time symbolic extents** (gh-ocannl-490): bounded symbolic axes lower to runtime extent
  parameters, so one compiled routine serves multiple batch or sequence lengths.
- **Liveness-based buffer aliasing** (gh-ocannl-489): the pool planner reuses non-overlapping
  working-buffer slots, with `Zero_out` sinking exposing further training-step reuse.
- **Deterministic split reductions made reachable** (gh-ocannl-537, gh-ocannl-541):
  `Swap`-hoisting composes interchange chains so conv-gradient accumulations — up to 89% of HIP
  lenet's step — reach the gh-ocannl-484 split-reduce family; detected sites are ranked by serial
  work and capped with every eviction censused (`autotune_split_reduce_max_sites`, default raised
  4 → 8).
- **Mixed-precision training recipe** (gh-ocannl-492): `Precision_policy.apply` assigns storage
  precisions by structural class; `Mixed_prec` implements torch-AMP-style master weights via cast
  twins, dynamic loss scaling with `Train.grad_checksum`, and a fused on-device loss-scaling gate
  (`Where`-selection, so skipped steps leave state untouched exactly); forward-only reduced
  precision converts at ingestion. Executed-parity coverage against f32 oracles.
- **Numerics policy with tf32 matmuls** (gh-ocannl-478): `Ir.Numerics` — user-chosen, never
  optimizer-chosen, identical across sibling candidates; opt-in `tf32_matmuls` routes CUDA
  uniform-f32 GEMMs through wmma `precision::tf32`.
- **Packed `uniform` total over shapes** (gh-ocannl-509): no more block-width divisibility
  requirement; it becomes the default parameter init, and packed uniform results can be virtual
  via lane extraction, bitwise-equal to materialized runs on every backend. **Reproducibility
  break**: this changes every default-initialized random stream even at an unchanged seed —
  `uniform1` and `default_uniform1_param_init` are deprecated but kept exactly for reproducing
  pre-0.9 streams.
- **Search survivability**: typed candidate-failure containment with per-backend classifiers and
  damage tracking — a rejection that provably wrote nothing rolls back, one that may have written
  poisons the lineage by name (gh-ocannl-536); HIP scratch-budget pre-validation, since ROCm
  aborts the queue instead of failing cleanly (gh-ocannl-533; set `hip_scratch_validation=false`,
  default true, on a device where the occupancy model is wrong); and a decline census accounting
  for every refusal, including undispatched and cap-evicted candidates (gh-ocannl-532,
  gh-ocannl-541, gh-ocannl-543).
- **Benchmark matrix and sweep**: tuning and precision are independent cell axes (gh-ocannl-539);
  the cross-machine sweep reports are checked in (gh-ocannl-476, gh-ocannl-538) — first
  seeded-timed-and-crowned rocWMMA candidate (HIP `mlp_wide` bf16), CUDA tf32 mma reached, split
  reduction worth 46–82% on the default-placement arm.

### Changed

- **An unparallelized candidate is refused, not dispatched, on GPU backends** (gh-ocannl-532):
  one-work-item kernels measured 6.9 s against a 35.7 ms winner on Metal and ran for hours on
  gfx1151; CPU backends keep the serial form as a legitimate competitor.
- **Attention masks fill with `-infinity`** instead of `-1e9` (gh-ocannl-548), and the fp16
  magnitude guard exempts infinities (gh-ocannl-547) — together unblocking every attention model
  at f16. For padding masks that can cover a whole query row (where `-inf` makes the softmax's
  max-subtraction produce NaN), every mask-taking `Nn_blocks` entry point takes `?mask_fill` to
  select a finite fill.
- `Tnode.t` renames: `memory_mode` → `memory_mode_intent` (intent-only since the context-scoped
  `Placements` migration in 0.8) and `prec` → `storage_prec` (the settled bytes-in-buffers
  precision, as opposed to the compute precisions the numerics policy governs).
- Padding layout and neutral values are committed as tensor-node identity, so padded convolutions
  lower offset-free; incompatible later padding demands fail in shape inference.
- Reserved identifiers are derived from each backend's own syntax rather than C's spellings
  (gh-ocannl-553): MSL spells `Tanh_approx` as `tanh`, and a gelu-derived node named `tanh` used
  to shadow the function.

### Fixed

- **bfloat16 math builtins on every GPU backend** (gh-ocannl-549): no GPU dialect has bfloat math
  overloads, so builtins returned promoted `float` — rejected outright by MSL, and a
  placement-dependent compile error on CUDA/HIP; all three now bridge the result back to bf16.
- **A cast twin inherited its use site's batch axes** (gh-ocannl-540): a master-weights twin read
  as a batched matmul operand materialized per-batch-row copies of the weight — invisible to the
  loss oracle, 64x the memory, and the reason every tensorized candidate declined on HIP
  (0 → 17 timed mma candidates after the fix).
- **A declined baseline no longer ends the search** (gh-ocannl-533), and companion-coverage
  rejections are typed declines rather than `invalid_arg` fatals (gh-ocannl-521) — whose fused
  epilogue twins now compile and reach timing on Metal/CUDA/HIP (route 1 of making GPU mma seeds
  reachable).
- **Non-overlapping pooling keeps the fast gradient gate** (gh-ocannl-527): the exact
  product-space gate for overlapping windows (gh-ocannl-512) cost 1.8–2.6x where windows cannot
  overlap; `?nonoverlapping` restores the input-space gate on the domain where the two agree
  bitwise.
- Model-picked untuned defaults validate their picks at the seam and skip candidates they cannot
  build (gh-ocannl-519, gh-ocannl-522).
- Assorted codegen and lowering: multi-term affine indices parenthesized, integer `Mod` rendered
  as `%` on GPU dialects, fp8 conversion/arithmetic/uniform fixes across all backends,
  `Total_elems` counting `beg_dims`, the slab-pool table synchronized across `multidev` worker
  domains, and atomic self-healing CIFAR downloads.

## [0.8] -- 2026-07-13

> Release note: theme — parallel schedules and autotuning; AMD HIP backend. Scope changes
> vs. the original plan: **tensor cores are pushed out to v0.9**; conversely **autotuning**
> was not on the original roadmap and lands here as multi-round, execution-measured beam search
> over schedule compositions. See [docs/release-history.md](docs/release-history.md).

### Added

- **Schedule IR with automatic GPU schedules**: `Low_level` loops carry an axis type
  (`Serial | Grid | Workgroup | Workgroup_reduce | Unrolled | Vectorized`); `Grid`/`Workgroup`
  loops render as hardware index bindings with launch dimensions, barriers, shared-memory
  declarations and extent guards. Schedule transforms are values (`Split`, `Swap`, `Retype`,
  `Unroll`, `Stage`, `Privatize`, `Tensorize`, …) applied at the `Context.compile
  ?lowered_transform` seam; on cuda/hip/metal, race-free kernels get the default GPU schedule
  automatically (`automatic_gpu_schedule`), clamped and validated against per-backend
  `hardware_limits` so driver launch failures become early named errors.
- **Kernel fission** (`schedule_fission`): routines split into segment kernels at cross-workgroup
  dependency edges, each with its own launch geometry; aligned cross-nest parallelism keeps
  race-free chains fused, and Metal encodes fissioned steps into one command buffer
  (circles_conv sgd step 19.7 → 7.1 ms).
- **Within-kernel CPU parallelism** (gh-ocannl-164): the default CPU schedule retypes the
  outermost parallelizable loop to `Grid`, rendered as contiguous chunks on a process-global
  native pool (`dispatch_apply` on macOS, OpenMP elsewhere); results bitwise identical to serial.
- **Explicit SIMD codegen on the C backends** (`cc_vector_bytes`): vector-extension
  loads/arithmetic/stores with serial remainders, ggml-style vector accumulator chains
  (gh-ocannl-468), and tinyBLAS-style `Tile_mma` register tiling (gh-ocannl-469).
- **Tensor-core / GPU vector rendering**: `Tensorize` recognizes the matmul micro-kernel and emits
  a cooperative `Tile_mma` (Metal `simdgroup_matrix`; CUDA draft wmma with lane-0 fallback);
  `Workgroup_reduce` renders llm.c's two-phase shuffle reduction (gh-ocannl-462); 128-bit packed
  loads/stores on CUDA and Metal (gh-ocannl-463).
- **Autotuning**: `Autotune.tune` is a drop-in for `Context.compile` — beam search over schedule
  compositions timed on the real device, with a digest-guarded structural schedule cache and disk
  persistence, per-segment schedules for fissioned routines, matmul sketch seeding, `?timing_ctx`
  scratch lineages, and `Train.tune_placements` A/B-tuning default vs materialize-all placements.
  Tuned is the fastest OCANNL variant in every benchmark cell.
- **AMD HIP backend** (gh-ocannl-411) via the independent hipjit bindings, mirroring the CUDA
  backend (hiprtc, peer copies, bf16/fp8 types, wave32/wave64-correct shuffles), including on
  Windows.
- **Cross-framework benchmark suite** under `benchmarks/`: OCANNL vs PyTorch (eager,
  `torch.compile`) vs tinygrad (default, BEAM) on shared safetensors fixtures, every cell gated
  on loss-trajectory parity before timings count. The parity gate doubled as a correctness
  oracle: its first run caught two real backward-pass bugs (see Fixed).
- **Fused cross-entropy classifier** (gh-ocannl-464): log-sum-exp cross-entropy from raw logits
  with `stop_gradient` on the row max, accumulating `probs - targets` directly with no
  `[batch, vocab]` intermediate in either pass.
- **GPT-2 with pretrained weights**: `Safetensors` HF checkpoint reader, a GPT-2 module verified
  exact against a NumPy reference, greedy-decoding tutorial, and the dataprep BPE tokenizer
  bridge.
- Embedding backward as a guarded scatter-accumulate (`Set_dynamic`, dropping O(vocab)
  per-position work, deterministic without atomics); packed constants hoisted out of routines
  into per-device constant pools (gh-ocannl-470); on-device epoch-loss accumulation
  (`Train.grad_update ?accum_loss`); interval analysis folding interval-decided guards; a
  recompute-cost guard capping virtualized reductions (`virtualize_max_inline_reduction` —
  gpt2_mini on cc: ~13,000 → 2,361 ms/step); tensor-node ID namespaces (gh-ocannl-372 —
  `Tensor.t.id` was dropped in favor of the tnode's uid, reached through `value`).

### Changed

- **Breaking notation change**: an einsum/labels row with its kind separator omitted reads as the
  context ellipsis, not an empty row — `x` means `...|...->x`, so terse specs broadcast batch and
  input axes by default; the empty-row reading is kept by writing the separator (`| ->x`, `|x`,
  `->x`), and sum-to-scalar becomes `++ "...|... => |->0"`. In multi-operand specs where one slot
  passes batch through, the other slots must now close their batch rows explicitly (e.g. the conv
  kernel slot `; |kh, kw, ..ic.. -> ..oc..`).
- **The default backend is now `cc`**; `sync_cc` renamed to `cc`, `multicore_cc` to `multidev_cc`
  (deprecated aliases kept); `Multidev` exposes multiple worker-domain CPU devices.
- **Breaking**: backends are process-wide singletons — `fresh_backend` became `get_backend`, with
  `Backends.wrapped_context` as a closed disjunction over the singleton context types; the module
  tower cleanup retired `new_stream`.
- Memory placement decisions are context-scoped: `Tnode.memory_mode` is declared intent only,
  streamlined to five constructors (`Materialized`/`Device_only` folded away; gradients'
  `Never_virtual` replaced by an `is_observable` intent); decisions land in per-lineage
  `Placements` tables on `Low_level.optimize_ctx`, forked per compile so sibling compiles are
  hermetic (the autotuning forcing function).
- Index arithmetic is signed (`Ops.index_prec` int32, int64 under `large_models`), with
  per-node element counts checked to fit.
- Generated code and logs go to per-executable subdirectories `build_files/<exe>/` and
  `log_files/<exe>/` (override with `build_files_prefix`; `.` restores the flat legacy layout);
  step timing uses the monotonic clock (Windows' `gettimeofday` ticks at
  ~1 ms); the gated training tests moved back to `runtest` via `Autotune.tune ~rounds:0` with
  materialize-all placements (bigram on Metal 345 → 25-29 s).

### Fixed

- **Two executed-backward gradient bugs found by cross-framework loss parity**: CSE and hoisting
  treated *free* iterator symbols as renameable during alpha-equivalence, deduplicating a nested
  virtual-node recomputation into a stale local; and the scalar simplifier rewrote `(a / b) / c`
  to `(a * c) / b`. Regression test `test/training/virtual_grads_parity.ml`.
- `Nn_blocks.layer_norm` computed with a sum where it needed a mean; the fix exposed shape
  fixes in `compute_row_product` (fan_in silently 1 → wrong xavier/kaiming scales) and GLB
  closing.
- Repeated random values in inferred-shape parameter init: the PRNG counter's shape is pinned to
  the result, instead of broadcasting 50 unique values over 5000 cells.
- `Nn_blocks.conv2d` inline bias is per-channel, not broadcast to the full feature map.
- Forward and backward fragment ordering is topological, not tensor-id order (GPT-2's attention v
  projection silently read zeros); fragment cycles error (gh-ocannl-461).
- Worked around an Apple Metal shader-compiler miscompile of serial accumulation at a
  loop-invariant address (volatile shadow pointer; standalone repro checked in); Metal launches
  are ordered after all previously enqueued work; Metal default-schedule pathology on gpt2_mini
  fixed (81 s → 0.3 s steps — the `gpu_schedule_min_parallel` default is lowered to 64, so
  kernels that used to stay on the serial 1x1 fallback now get the automatic GPU schedule).
- Windows: the CUDA backend restored (NVRTC arch floors for half/bf16 intrinsics), test suite
  green on cc and hip.
- 1-element `Reshape`/`rebatch` data no longer collapses to a scalar (gh-ocannl-460).

## [0.7] -- 2026-07-03

> Release note: **0.6.4 is skipped** as a tagged release (last release before 0.7 was 0.6.3). The
> work originally planned for 0.6.4/0.6.5/0.7.0 (frontend finalization, concatenation,
> position embeddings, transformer toy) and for 0.7.2 (compiler optimizations, pool
> allocator) is **consolidated into 0.7**. See [docs/release-history.md](docs/release-history.md).

### Added

- **Removed the hosted tensor mode** (gh-ocannl-333): dropped the `array` field of `Tnode.t`;
  tensor value access and printing are context-mediated, host-init nodes self-initialize at link
  time. Removed with it: the `automatic_host_transfers` setting and the `use_host_memory` hook.
- **Axis concatenation / block tensors in einsum notation** (`a^b`): concatenation
  (`a; b => a^b`), slicing (`a^b => a`), n-ary block-tensor specs, the `++^` operator, and concat
  projection unification in shape inference.
- Ternary einsum notation (`einsum3`, where-with-spec, a `Mul3` scalar op across backends)
  (gh-ocannl-305); pointwise operations optionally accept einsum/permute specs via
  `?spec`/`?capture_dims`.
- **Universal pool allocator across backends** (gh-ocannl-344): tensors addressed by
  `{ pool_id; offset }` — working tensors bump-packed into per-context-delta pools, constants
  into per-device pools, merge buffers reserved; Metal binds pool slabs plus a slot table,
  staying under its binding limit for large routines.
- Loop-invariant code motion (gh-ocannl-350) and common subexpression elimination after inlining
  (gh-ocannl-351); virtual-node inlining extended to non-scalar constants and ranges
  (gh-ocannl-142).
- Data-parallel training: `shard_along` / `gather` primitives with merge-buffer gradient
  all-reduce, and **zero-copy leading-axis slice views** (`@|` / `Fetch.Slice`) — writing through
  an alias-eligible slice now mutates the parent; ineligible slices fall back to copies; and
  host-side access (`Context.get_values` / `set_values`) of an alias view is rejected with a
  clear error — read or write the parent tensor instead (gh-ocannl-293).
- Tensor saving, loading, and restoring (gh-ocannl-373); `Uint32`/`Uint64` precisions with
  index-embedding precision selected by `large_models` (formerly `big_models`, still accepted as a
  deprecated alias) (gh-ocannl-349, gh-ocannl-177).
- Makemore-progression examples and tutorial: `mlp_names` (Bengio MLP), `mlp_bn_names`
  (+ `batch_norm1d`), `docs/makemore_tutorial.md`; Sasha Rush Tensor Puzzles in extended einsum
  notation (gh-ocannl-308).
- **Paper artifacts**: the workshop article (Markdown, LaTeX, rendered PDF), the standalone
  formal core technical report covering the shape/projection inference proof effort, and
  `docs/shape-constraint-generation.md`, with regression coverage for the formalization's
  counterexamples.

### Changed

- **Breaking**: `Backend.device_to_device` returns `context routine option` instead of scheduling
  a side-effect copy — callers run the transfer routine, and linking a merge-buffer consumer
  against its context verifies the node at link time (gh-ocannl-288).
- Default `%op` parameter initialization is a centered, scaled `uniform1` over `[-0.25, 0.25)`.
- Moved `datasets/` to the separate `dataprep` package; relaxed the required `ocannl_` prefix on
  commandline arguments with config-key validation, and renamed `ocannl_config.example` to
  `ocannl_config.reference` (gh-ocannl-409).
- Extended the identifier blacklist with C keywords and backend-reserved words (gh-ocannl-383);
  renamed kernel parameters to `kparam`/`kparams` (gh-ocannl-356); removed remaining unnecessary
  buffer zeroing (gh-ocannl-382).
- Heavy training integration tests gated behind Dune's `slow` alias.

### Fixed

- Detect rank cycles among row variables during shape inference (gh-ocannl-247).
- Concat lowering and projection fixes: cumulative offsets, unit dims, `d=1` components,
  `invalid_vars` quantifier logic and dimension-0 guessing.
- CUDA `Where` ternaries parenthesized; `Uint32`/`Uint64` to `uint4x32` PRNG-counter conversions
  spread bits rather than collapsing entropy.
- Prohibit `~logic:"@"` with `/` and `**` in `%cd`, and ternary `~logic` mapped to the right
  projection type (gh-ocannl-192); C-syntax tracing `printf` line breaks (gh-ocannl-179).

## [0.6.3] -- 2025-12-19

### Added

- Neutral element tracking during shape inference for proper padding reset
- `use_padding` syntax in einsum notation (replacing global flag)
- Circle counting dataset and MLP training test
- Cross-entropy loss and `one_hot_of_int_list` helper for classification tasks
- `out_channels` parameter to `conv2d` for explicit channel specification
- Projection slot detection by naming convention in `%cd` syntax extension
- Configurable scaling to `kaiming` and `xavier` initialization functions
- New documentation: `tensors_and_contexts.md`, affine indexing for convolutions
- Documentation for `op_fun` and `param_op_fun` types, roots, embedded nodes, and params concepts

### Changed

- Padding is now reset by tracking neutral elements through shape inference
- Changed default random initialization to `uniform1`, which doesn't impose shape constraints
- Refactored `vbs` from Map to list for order-preserving let bindings in syntax extensions
- Infer the shape of inline definitions assigned a slot for `%cd` expressions with `projections` in scope

### Fixed

- Gracefully disable inlining for convolution patterns
- Don't propagate padding across operations, even if the same tensor participates in them
- Padding margin initialization for tensors with multiple operations
- Padding initialization bug for max-pool operations
- `uniform1` periodicity by spreading bits in `*_to_uint4x32` conversions
- `tropical` (max-reduce) backprop to use input-shaped condition tensors
- `tropical` g2 gradient by using correct projection for kernel gradients
- Kernel extent calculation to depend on kernel size parity
- Shape inference for `Total_elems` constraints with `Strided_var` numerators
- `compute_row_product` to return `None` for unresolved variables
- Deferred dim variable guessing to Stage 5 for `Total_elems` propagation
- Padding offset application during lowering for correct buffer indexing
- Intermediate grads from `kaiming`, `xavier` appearing in `zero_grads`
- Random seed initialization missing in transformer test

## [0.6.2] -- 2025-11-27

### Added

- Normal distribution random number generation
- `%%extend_dsls` syntax extension for extending DSL modules
- `interleave` operation in DSL modules
- `Defined_by_cd_logic` shape inference specification for explicit shape logic in forward code
- Menhir-based einsum parser replacing Angstrom for better maintainability
- Name clash detection for inline definitions and variable captures in syntax extensions
- `is_param` flag in shape inference for improved parameter-related error messages
- Teacher forcing support in transformer implementation
- Heuristics for "missing hidden dimensions" error messages with row variables
- `Tree_map` persistent map utility with exposed tree structure in sexp serialization

### Changed

- Migrated shape environment to use `Utils.Tree_map` for ppx_minidebug v3 full-scale debugging
- Replaced explicit non-iteration tracking with improved projection constraints derivation
- Support for offset-only affine expressions in shape inference
- Renamed optional dimension variable parameter from `label` to `name`
- Row IDs replaced with provenance tracking (`Row.id` → `Row.prov`) supporting deduplication
- Tensor labels interface improved: per-operation `op_label` string with `label` list as trailing parameter
- Adapted to ppx_minidebug renaming (`entry_id` → `scope_id`)
- Prefixed block names in `lib/nn_blocks.ml` for better namespace management
- Tests reorganized: more einsum-related tests moved to `test/einsum/`

### Fixed

- Normal distribution test determinism across different machines
- Convolution/affine indexing shape inference offset adjustment by strides
- Parameter gradients not embedded after params moved earlier in processing
- Einsum parser handling of missing convolution and single-character cases
- Shape inference for `Conv_input` additional cases
- Incremental construction of tensors in `Tensor.op`
- Attention masks now have empty output dimensions for proper broadcasting to multihead attentions
- LUB (Least Upper Bound) computation in `dim_ineq`
- Axis labels distinguished from dimension units (labels) in `shape_spec_to_dims_bio`
- Shape inference for dim-1 with labels treated same as dim>1 (only dim-1 without label is different)
- Shape specification requiring LUB incorporation for non-terminal shapes
- Missing CUDA backend cases and NVRTC compatibility
- Premature guessing of dim variables as dim-1 when participating in `Total_elems` constraints
- Generic constraints ignored for unused tensors
- Missing propagation when `set_dim` happened before parsing the spec
- Guard `axis_keys_to_idcs` from un-inferred shapes
- More informative error messages for parameter shape errors
- Crash on repeated variable capture in syntax extensions
- Additional syntax support for binary einsum operators

## [0.6.1] -- 2025-09-12

### Added

- Record-based syntax for inline tensor definitions in `%op` and `%cd` expressions
- `uniform1` variants for non-vectorized random number generation (`Uint4x32_to_prec_uniform1`)
- Support for uint32/uint64 precisions and `big_models` flag for indexing arithmetic
- Created docs landing page with automatic publishing action
- Group Relative Policy Optimization (GRPO) documentation in RL slides
- Counter-based randomness with lightweight (2-round) Threefry variant as default
- Claude GitHub Actions for automated code review and PR assistance
- Heterogeneous precision support for primitive operations
- Both zero-initialized and undefined-initialization buffer creation options
- More output options for `ocannl_read_config` utility
- Added comprehensive RL/REINFORCE tutorial slides with concrete examples
- Added clear explanations of slipshow navigation semantics to CLAUDE.md
- Transformer architecture support with multi-head attention, layer normalization, and positional encodings
- CNN building blocks: conv2d, pooling operations (max/avg), and comprehensive migration guide
- Context API as simplified backend interface replacing stream-based parallelism
- Shape constraint provenance tracking for dramatically improved error messages with origins
- Dimension capture and equality constraints in einsum specifications via `set_dim` and `set_equal`
- New einsum operations: `einmax1` (unary max-reduce) and `tropical` (max-reduce with add)
- `%oc` anti-quotation syntax for improved OCaml integration in ppx extensions
- Tensor initialization operation with configurable strategies
- `offsets` convenience operation for index generation
- Comprehensive migration guide for PyTorch/TensorFlow users
- Shapes and einsum tutorial slides with slipshow presentation format
- Configurable limit on shape constraint provenance tracking
- Origin tracking in shape error messages

### Changed

- Major fix to tensor initialization handling with uniform generation across TDSL, NTDSL, PDSL
- `%op` scope delimiting changed from `~config` to unit parameters for cleaner syntax
- Renamed `zero_initialized` to `zero_initialized_by_code` for clarity
- Split Threefry4x32 into crypto (20-round) and light (2-round) variants
- Changed `Operation.range` semantics to match Python's `range` function
- Improved precision handling in low-level operations with bidirectional inference
- Enhanced record syntax with field shortcuts (`o` → `output_dims`, `i` → `input_dims`, `b` → `batch_dims`)
- More precise and thus more lenient rootness checks in `Tensor.consume_` functions
- Generalized `guess_output_nodes` to `collect_nodes_guess_output` for more reuse
- Converted documentation slides to use slipshow for better updatability and navigation
- Updated CLAUDE.md with record syntax documentation and testing guidelines
- Major reorganization: moved tensor-related modules to dedicated `tensor/` directory
- Renamed einsum operator `*+` to `+*` for better consistency
- Refactored DSL modules into `Operation.DSL_modules` for cleaner API
- Removed stream-based parallelism in favor of simpler Context API
- Improved `%op` and `%cd` syntax extensions with better function application handling
- Enhanced shape inference with proper dimension staging (no closing at stage 2)
- Migrated documentation to `docs/` directory with pandoc rendering support
- Improved `.cd` file generation with clearer rendering of special operations
- Updated ppx_minidebug integration with log pruning for better performance

### Fixed

- Unnecessary dune rules triggering issue
- Precision handling for `Uint4x32_to_prec_uniform1` in scalar computations
- CUDA, Metal, and C backend fixes for various precision and initialization issues
- Zero-dimensional Bigarray indexing
- Test dependency on `OCANNL_BACKEND` environment variable
- Build setup for `ocannl_read_config` utility needed for tests
- Missing package dependencies and assignments in dune configuration
- Critical transformer bugs: mask handling, attention dimension specifications, position encodings
- C backend INFINITY macro usage (was using invalid inf literals)
- Shape inference bugs with dimension closing and constraint generation
- Dropout pseudo-random number splitting
- Layer normalization implementation in `nn_blocks.ml`
- Dimension inference for attention layers with hidden dimensions
- Pooling operations projection inference
- Division simplification for integer precision
- Various syntax extension edge cases and error handling

## [0.6.0] -- 2025-08-19

### Added

- Support for Brain float aka. bfloat16 aka. BF16, and for FP8.
- Support for convolution via affine indexing expressions in: projections, einsum notation, shape inference.
- MNIST and CIFAR10 datasets (borrowed from Raven).
- Names dataset with bigram use-case helper.
- Half-moons synthetic dataset.
- New precision `Uint4x32` that piggybacks on the `Complex.t` type for the `Bigarray` backing.
- New precision `Int64` for integer operations.
- New operation `Threefry4x32`, which is unusually and hopefully uniquely coarse-grained (requiring nontrivial implementation code for each backend that should conform to a common algorithm).
  - This way we avoid introducing multiple operations on bits.
- Support of counter-based randomness via the `Threefry4x32` operation and random seed tracking.
  - The cascade of splits uses the Tnode id, the train step and the tensor cell position.
- Added a new operation `Uint4x32_to_prec_uniform` that converts the 128-bit random values to floating point uniform distributions efficiently.
- Vector operations support with `Set_from_vec` in low-level IR for efficient vectorized assignments.
- Added a field `params` to `Tensor.t` since we need to track parameters to properly initialize computations (see below).
- `Embed_self_id` operation for positional embeddings.
- Bidirectional precision inference (both top-down and bottom-up).
- Enhanced `%cd` syntax with support for `.forward`, `.backprop`, `.zero_grads` and automatic comment generation.
- Inline tensor declarations in `%cd` syntax for standalone expressions.
- `Train.init_params` for streamlined parameter initialization.
- Better configurability with `inline_complex_computations` setting.

### Changed

- Removed the ndarray initialization logic. Some of its functionality is now incorporated into `fetch_op`.
- Refactored `init_op` and the badly named `global_identifier` from `ops.ml` into `dedicated_access` in `low_level.ml` and a bigger `fetch_op` in `assignments.ml` (more meaningful file locations).
  - Also renamed the badly named `Get_global` to `Access`.
- Initialization now needs to be handled via running the corresponding code explicitly. In particular `Tensor.init_params` will run the forward code of tensors from the `params` field.
- Virtual nodes and inlining now also work across routines. This required changing the API to pass the `optimize_ctx` optimization context.
- Made ppx_minidebug logging per-file opt-in at compile time for better control.
- Refactored Tensor API to reduce boilerplate and share parameter signatures.
- Renamed `float_t` to `scalar_t` throughout the codebase for consistency.
- Migrated from heap-local allocation to on-stack allocation by default.
- Improved shape inference with better Total_elems constraint handling and LUB (Least Upper Bound) support.
- Enhanced projections inference with better slot selection heuristics.
- More defensive handling of empty dimensions and zero-dimension scalars.

### Fixed

- Memory leak in builtins.c.
- Context handling for constants initialized on devices.
- Zero-initialization that wasn't being performed on Linux (MacOS zero-initializes by default).
- Surjectivity and bijectivity checking in indexing operations.
- CUDA backend regressions and missing constructs.
- Duplicate Shape_rows constraints elimination.
- Precision inference issues with premature forcing.
- Bus error on large datasets.
- Session-level bugs that appeared only in specific backends.
- Identifier generation to not start with digits.
- Host-device synchronization issues with `devices_not_lagging_host` semantics.
- Shape inference corner cases with Total_elems and row constraints.
- Various issues with convolution and strided iteration support.
- Moved away from using statically loaded builtins.c from routines (kernels), all backends now prepend their builtins textually.
- Emulating _Float16 aka. half on systems with C compilers that don't support it.

## [0.5.3] -- 2025-05-24

### Added

- The Metal framework backend (Apple Silicon).
- Setting `debug_log_to_stream_files` to neatly keep logs from routine execution in their separate files.
- Settings `clean_up_artifacts_on_startup`, `prefer_backend_uniformity`.
- Tools directory and the `minised` tool: regexp replacement file rewrite.
- Directory arrayjit/bin and executable `read_config` for extracting OCANNL configuration into txt files.

### Changed

- Removed `initialize` and `is_initialized` from the backend API; instead, backends should be initialized on functor application. The functors now take `config` as argument.
- More descriptive identifier names in C-syntax code in case of name conflicts.
- Changed the backend config name `cc` to `multicore_cc` for consistency.
- Migrated out of `Stdlib.Format` to `PPrint` for all structured formatting.
- Migrated stdout capture to thread-based (domain-based actually); for Windows compatibility but also much more robust for large logs.

### Fixed

- Avoid conflicts with C math function names like `fma`.
- Satur01_gate had wrong semantics.

## [0.5.2] -- 2025-04-07

### Added

- Lots of new primitive ops:
  - Unary: Satur01 | Exp | Log | Exp2 | Log2 | Sin | Cos | Sqrt | Recip | Recip_sqrt | Neg | Tanh_approx | Not
  - Binary: Satur01_gate | Max | Min | Mod | Cmplt | Cmpeq | Cmpne
  - Ternary: Where | FMA (non-accumulating)
- Ternary tensor operations.
  - A differentiable `where` operation.
- More flexible gradient construction via the `%cd` syntax (better projections inference).
- CC backend piggy-backing on OCaml's C compiler (consistent across OSes).

### Changed

- Updated to printbox 0.12, with upstreamed graphing.
- `-pthread` -> `-lpthread` in `c_library_flags` in `dune` files.
- Removed Numpy support for easier compatibility on native Windows.
- Unary (primitive) ops and relu are now named, not operator syntax.
- Refactored `%cd` parsing of primitive ops.
- `%cd` and `%op` support both curried and uncurried operator application syntax.
- Updated to ppx_minidebug 2.2.0 with support for cross-run diffing.

### Fixed

- Numbers text rendering (consistent across OSes).
- Moved closing row variables to stage 3, because stage 2 may need to process inequalities generating more LUBs.
- Don't unnecessarily prevent bytecode-only build targets.

## [0.5.1] -- 2025-01-01

## Added

- Automatic transfers to host from the context that most recently updated a node.
- Automatic transfers of routine's inputs from host to routine's context if the host array modification was not yet transfered.

## Fixed

- Added `#` as alternative to `~~` for comment lines in `ocannl_config` files, and fixed a bug in their parsing.

## [0.5.0] -- 2024-12-18

### Added

- Interface files for `Backends` and `Low_level`.
- Fixed #245: tracking of used memory. But there's room for improvement.
- Stream-to-stream synchronization functionality, with lazy per-tensor-node synchronization.

### Changed

- Migrated to cudajit 0.6.1.
- Verifying that code is linked with the right contexts, by tracking `embedded_nodes` with assignments.
- Renaming: (virtual) `device` -> `stream`, `physical_device` -> `device`.
- New files: split out `backend_intf.ml`, `backend_impl.ml`, `schedulers.ml` from `backends.ml`; moved `Tnode.task` to `task.ml`; renamed `backend_utils.ml` to `c_syntax.ml`.
- Removed half-static verification of merge buffer nodes inside `device_to_device`.
- Fixed #286: cross-stream-sharing incorporated into `Tnode.memory_mode`.
- Moved the multicore backend from a `device = stream` model to a single device model.
- Got rid of `unsafe_cleanup`.
- Rename `subordinal` to `stream_id`.
- Removed dependency on `core`, broke up dependency on `ppx_jane`.
- Huge refactoring of backend internal interfaces and API (not repeating same code).
- Built per-tensor-node stream-to-stream synchronization into copying functions.
- Re-introduced whole-device blocking synchronization, which now is just a slight optimization as it also cleans up event book-keeping.
- Simplifications: no more explicit compilation postponing; no more hard-coded pointers (all non-local arrays are passed by parameter).
- Fresh backends are now fresh modules to structurally prevent any potential cache leaking.

### Fixed

- Validating merge nodes for the CUDA backend.
- Checking `is_released` on weak array retrieval.

## [0.4.1] -- 2024-09-17

### Added

- Implemented the previously-mocked support for half precision (FP16).
  - We work around the missing Ctypes coverage by not using `Ctypes.bigarray_start`.
  - We check FP16 constants for overflow.
  - We output half precision specific code from the CUDA backend.
- Finally proper support for mixed precision! Lazy precision defaults and delayed precision setting via `Tnode.update_prec`.
- A placeholder `nn_blocks.ml` hinting at an intended design pattern for model components.
- A memory model for the multiple virtual devices per physical device setup, implemented in the CUDA backend. It fixes the CUDA backend behavior in the data parallelism benchmark.
- Slides for the Fun OCaml meetup: [docs/Fun OCaml](docs/slides-basics_backprop_training_codegen.md).
- New syntax: inline tensor declarations with a literal float as initial value.

### Changed

- Removed the `pipes_cc, pipes_gccjit` backends (`Pipes_multicore_backend`) -- I had fixed `Pipes_multicore_backend` by using the `poll` library instead of `Unix.select`, but it turns out to be very very slow.
- Changed the `%cd` block comment syntax `~~` to allow detailed structuring. Rewrote `Train.grad_update` to use the `%cd` syntax.
- Made `Train.sgd_one` slightly more thrifty: `p =- learning_rate *. sgd_delta` --> `p =- learning_rate * sgd_delta ~logic:"."` without the inline tensor expression.

### Fixed

- Log levels related de-confusion:
  - Critical bug: logging of computation traces was not properly converted to ppx_minidebug 2.0.
  - Properly restore `log_level` and inform about its setting.
  - By default do not log from tests.
  - `debug_log_from_routines` should only happen when `log_level > 1`.
- Bugs in `Multicore_backend`: `await` was not checking queue emptiness, `worker`'s `Condition.broadcast` was non-atomically guarded (doesn't need to be), possible deadloop due to the lockfree queue -- now replaced with `saturn_lockfree`.
- Reduced busy-waiting inside `c_compile_and_load`, propagating compilation errors now instead of infinite loop on error.
- Fixed loss of significant digits for small numbers when outputting files.
- Added missing mixed-precision conversions in the `C_syntax` backend builder.
- Restored the functionality of debug logging from the cuda backend.
- Always reinitialize global state at the beginning of `let%expect_test`, to make them more deterministic.

## [0.4.0] -- 2024-09-04

### Added

- A new backend "cc": C based on a configurable C compiler command, defaulting to `cc`.
- Merge buffers representational abstraction (one per virtual device):
  - backends just need to support device-to-device transfers,
  - merging gets implemented in "user space".
- CUDA streaming multiprocessor parallelism via streams <-> virtual devices.
- Support for `cuda-gdb` and `compute-sanitizer` (pass the right arguments to cudajit).
- Inline declarations for (non-differentiable) tensors in the `%cd` syntax.
- A minimal wrapper `Sync_backend` creating CPU backends with a single device only, where all calls are synchronous. (It's a baseline and helps debugging.)
- In progress: proper (condition variables based) scheduler. The legacy scheduler (pipes based) kept for now as baseline and to help debugging.
- Documentation for the syntax extensions.
- `%op` syntax: when under a `~config` parameter, refine the inline declared params' labels with `config.label`.
- `%op` syntax: incorporate the input tensor's (if any) label in the resulting tensor's label.
- Comments in config files using the line prefix `~~`.

### Changed

- Terminology in the API: Renamed almost all uses of "jit" into uses of "compile" and / or "link".
- Split the compile-to-ptx phase from the build-module and build-kernel-launcher phase.
- Migrated the CUDA backend to ppx_minidebug-based execution tracing.
- Fixes for mixed precision computations.
- Further terminology refactoring: Renamed `Low_level.compile` to `Low_level.lower`;
  - and `Low_level.compiled` to `Low_level.optimized`, making it a record.
- Further refactoring of the `Backends` API:
  - split the `device` type into virtual `device` and `physical_device`,
  - removed the direct support for `merge`, instead relying on merge buffers.
- Updated to cudajit 0.4.
- A template for C-syntax backends, refactoring CC and CUDA backends.
- Improvements to handling of tensor node labels, and to the `Tnode.debug_name` function.
- Output files generated by backends, and files generated by logging, in separate subdirectories.
- C-syntax logging: also output the pre-assignment value when logging an assignment.
- Migrated to ppx_minidebug 2.0 with the benefits it brings: no runtime passing, `Utils.settings.log_level` unified with ppx_minidebug's log levels.

### Fixed

- Allow verifying that non-embedded tensor nodes of the tensor(s) associated with a linked code are already in the context passed to `link` (resp. `link_batch`), since they won't get introduced into the context. It is the responsibility of helper functions (such as those in `Train`) to ensure the check.
- Fixed both known and newly discovered shortcomings of the syntax extensions.
- In particular, `%op` syntax: lift `~config` applications out of (tensor) functions.
- Multiple other tiny fixes.

## [0.3.3] -- 2024-04-24

### Added

- GitHub workflow for continuous integration and API docs.
- Randomness plug-ins via global config `randomness_lib`: currently only `stdlib` and `for_tests`.

### Fixed

- A bit of code rot in the Cuda backend mock `cuda_backend.missing.ml`.
- NPY: Compatibility with OCaml 5.2.0.
- Renamed the main package name from `ocannl` to `neural_nets_lib`, to prevent the opam linter from complaining about a confusing name.

## [0.3.2] -- 2024-04-22

### Added

- `let%cd _ =` (and `let%op _ =`?) do not affect root tracking (intended for adding shape constraints).
- More expressive shape constraints: allowing row variables to be sandwiched between leftmost axes `beg_dims` and rightmost axes `dims`.
- Einsum notation support for leftmost axes.

### Changed

- Cleaned up "user-facing" API by moving `IDX` and `CDSL` to `Train`, and `Tensor.O` to more precise `Operation.At`.
- Added interface `Tensor.mli` to reduce "the user learning surface".
- Improved documentation and layout of `Shape.mli`.
- A more reasonable syntax for labels specifications and einsum notation. In particular, whitespace insensitive (except whitespace not allowed inside identifiers).
- Vendored the `npy` package while we wait for a PR.

### Fixed

- Moved `cudajit` to `depopts`.
- Slice shape inference is now complete, by using leftmost axes `beg_dims` in constraints.

## [0.3.1] -- 2024-04-15

### Added

- Tensor parameters saving and restoring, Ndarray saving and restoring.
- An operation `outer_sum`: like `einsum` but simpler, addition everywhere.

### Changed

- Tweaks to make the project usable as a package (external library).
- Sanitizing code inclusion via code roots management: `Tensor.consume_forward_code` and `consume_backprop_code`, (optionally but by default) used from `Train`.

### Fixed

- Shape inference in presence of non-0 fixed indexing inside einsums was broken (because actually not implemented).
- Incompleteness of shape inference for slicing was leading to inferring shapes with no axes: constraint generation was intended to raise a shape error instead. Proper fix coming in 0.3.2 will make slice shape inference complete.

## [0.3.0] -- 2024-03-31

Major rewrite. Abandoning the design choices of 0.1 and 0.2.

### Added

- Optionally, inferring or checking tensor (batch) sizes from data (e.g. file) sizes.
- Static indexing. A "slice" operator to select individual batches.
- Established the backends API with first-class modules.
- The `Train` module as an optimization "frontend".
- Parallel optimization across devices.
- Global settings configurable via config files, environment variables, and commandline flags.
- Integration of backend logging with `ppx_minidebug` (the `debug_log_from_routines` setting).

### Changed

- The Cuda backend is not supported for now. It is (optionally) buildable to reduce code rot.
- Dynamic indexing is not supported anymore (to reduce complexity). It might be reintroduced if needed.
- Factored out the `arrayjit` library / package containing compilation (former Ndarray, Node, Code).
- Renamed `Formula` -> `Tensor`
- No more "form vs. non-form" formulas / tensors.
  - Formula/tensor roots are split into forward roots and backprop roots.
- No more `%nn_rs`, `%nn_dt` syntaxes and `Synthetic` fetch primitive.
- Renamed `%nn_op` to `%op` and `%nn_cd` to `%cd`.
- Migrated `gccjit` into a separate repository.
- Migrated `cudajit` into a separate repository.
- Massive rewrite of shape inference in a declarative style.
- Generalize `zero_out` to `initialize_neutral` to prepare arbitrary accumulation operation.
- Renamed `Node` -> `Lazy_array` -> `Tnode` (tensor node).

## [0.2.1] -- 2023-07-19

### Added

- The Cuda backend.
  - The Cudajit interface based on Nvrtc and the Cuda driver API.
  - A naive `Exec_as_cuda` backend where the dedicated `Task_id` axis parallelizes over blocks, and a new dedicated `Sample_num` axis parallelizes over threads in a block.
  - When outputting debug files, stores the source `.cu` code and the assembly `.ptx` code.
  - Supports thread-only tensors, tensors with thread-local "replicated" working copies, constant tensors, and globally updated tensors.
  - The backend uses atomic adds for shared updates, and within-block synchronization to minimize update races and parameter staleness.
  - Debugging: full trace (for thread 0) by logging assignments with the assigned value and indices for the LHS tensor and the RHS tensors, the expression used to compute the assigned value, of values of subexpressions.
- Cuda FFI for retrieving GPU specs and for getting and setting limits.
- `Zero_out` low-level-code primitive using `memset`.
- `Staged_compilation` low-level-code primitive: a (stateful) callback for use by backends.
- When outputting debug files, also stores the high-level code.
- Saving and restoring tensor content to `.npz` (`.npy` archive) files (untested).
- Low-level code based optimizations:
  - unrolls `ToPowOf` with integer exponent,
  - simplifies local computations that are just expressions,
  - some arithmetic simplifications.

### Changed

- Monomorphic `axis_index`, simplified the axes-related types.
- Splits `'a low_level` into monomorphic `unit_low_level` and `float_low_level`.
- Removes integer bigarray types.
- Refactors `Node` + `NodeUI` into `Ndarray` + `Node`.
- Tensor printouts include whether a tensor contains `NaN` or `infinity`.
- Simplifies the `Task_id` functionality: removes `If_task_id_is` and `Global Task_id`; emoves parallelism from `interpret_code`; removes `task_id_func` vs `unit_func` duplication.

### Fixed

- "Non-diff" code inclusion.
- Ensures unique indices/symbols also for the `task_id` and `sample_num` bindings.
- Removes endlines from `PrintBox_utils` benchmark tables cells.

## [0.2.0] -- 2023-06-03

### Added

- The Gccjit backend operates using "on device" copies of tensors, where the "device memory" is the stack of the C function. This is intended to improve cache locality and reduce cache contention.
  - Three / four synchronization heuristics:
    - "parallel": a slice of the tensor is copied host-to-device at the beginning and device-to-host at the end, without interference because each task has a different slice.
    - "update on host": the tensor is copied host-to-device at the beginning; each write is an update, it reads the old value from host to update it on the host. Thus each write is a synchronization point.
    - "replicated": the tensor is copied host-to-device at the beginning; only task 0 copies device-to-host.
    - "device-only": no copying to/from host.
- On-device-only tensors that are not materialized on the OCaml side.
- A new category of axis dimensions is introduced: `Frozen`. It is analogous to the `Parallel` axis category in that a single task execution / "device call" only processes a 1D slice of the axis.
  - Currently, for tensors processed in parallel, we only support processing of a contiguous tensor slice (copied "to device" using `memcpy`).
- A new syntax `%nn_rs` ("postprocess results" variant of `%nn_dt`) for computations that should happen at the end of task execution / refresh step. It's meant to prepare the data to be copied back to the host.

### Changed

- Got rid of backend-agnostic synchronization. It was not worth the complexity / implementation effort at this point.
  - Keeping the `Rebalance` constructor around, but it is not playing any role.
- Got rid of `debug_virtual_nodes`, was tricky to maintain.
- Dynamic indexing now skips over parallel axes: when there is a `Parallel` axis on the left, it is preserved in the resulting tensor (slice), and the next-right axis is indexed into instead.
  - Removed the "indexing axes from-right" functionality for now (fails as not implemented).
- Dynamic indexing now can produce virtual nodes.

### Fixed

- Dynamic indexing fixes.

## [0.1.2] -- 2023-05-12

### Added

- Thread-local parameter `task_id` for automated iteration over a dimension `Parallel`.
  - This implements multicore SGD.
  - Rebalancing of computations that don't use `Parallel`, and synchronization in the `Gccjit` backend, are left as future work.
  - Already provides significant speedups in the interpreter (6-7x for me), but that's a moot point.
  - Giving up further work this approach for now, because the bottleneck is the memory access with `Gccjit`.
  - Keeping the new representation capability around, maybe it will be a stepping stone to other things.
- Monolithic step update with "macrobatch" (multiple steps within one backend call).

### Changed

- Streamlined the source code, e.g. removed the `OCaml` backend.
- Better syntax for `%nn_dt` and `%nn_op` shape specification, allows identifiers.
- Improved virtual node and scalar constant inlining.
- Better debugging, e.g. an option to "trace" `Gccjit` execution by printing the comments.

## [0.1.1] -- 2023-05-06

### Added

- An _inline constants_ optimization that compile-time computes scalar constant subexpressions and inlines the values.

### Changed

- Improved debuggability.

### Fixed

- A last-minute breaking bug (would be nice to have a pre-release or a pre-publish hook to run tests!).
- The virtual nodes optimization is more robust, correct even with aggressive inlining settings (e.g. escaping variables check).

## [0.1.0] -- 2023-05-04

### Added

- The first changes-tracking release. Earlier development history is still somewhat documented via closed issues.
- Supports single and double precision floats, more precisions in the future.
- Generates a monolithic step update routine executed by `refresh_session ()`, but can generate arbitrary additional routines at arbitrary times to be executed at arbitrary other times within a session.
- An `Interpreter` backend that can for example log all individual tensor modifications.
- A `Gccjit` backend that can sometimes be 400x faster than the `Interpreter` backend (without any debug work/output).
- A _virtual nodes (tensors)_ optimization that inlines computation of a cell in lieu of tensor accesses, can sometimes reduce memory consumption by 1/3.
