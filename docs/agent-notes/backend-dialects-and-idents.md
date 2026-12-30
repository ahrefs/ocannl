# Backend dialects, identifiers and bindings

Where one GPU dialect differs from another, what a generated name may collide with, and how the
backend config functor binds its overrides.

Part of the agent notes; the [index](../agent-notes.md) carries the scope discipline and the other
files.

- Metal scalar `Neg` parenthesizes its operand (gh-ocannl-2143): any nested `Neg` whose inner
  operand is inlined can otherwise emit `--x`, a pre-decrement that mutates the input or a local.
  `integer_constant_range` executes double negation at every unsigned precision, single and int32;
  its uint32, uint64, single and int32 rows fail without the parentheses.
- Metal's AGX compiler can store fp16 bits in a thread-private `bfloat` array
  (gh-ocannl-2473). The unfissioned cast-twin scatter reproduced on mac-studio (M4 Max) and
  macbook-pro (M4 Pro), both on macOS 27.2.1: a result expected at 258 read back as 2^57.
  The smaller write-then-read kernel did not reproduce on mac-studio. Keep the cast-twin
  kernel unfissioned when investigating. Metal's `C_syntax_config.private_array_cell` selects a
  two-byte struct holding the bf16 bits, with no implicit scalar conversions. Stores encode
  after the ordinary narrowing and loads decode before the ordinary widening. Device and
  threadgroup buffers use native `bfloat`. Existing f32 accumulators keep f32 storage.
  `narrow_scatter_residency` pins the unfissioned parity and `bf16_local_scratch` checks the
  emitted declaration and executed accesses against device storage.
- Metal shader compiler miscompiles serial accumulations, and API validation hides it
  (`MTL_SHADER_VALIDATION=1` makes it vanish). Two spellings are affected: the original
  `acc[k] = acc[k] + f(i)` device-memory RMW can leave only the last iteration (fingerprint: loss
  ≈ correct/batch_size), and gh-ocannl-731 showed that codegen's replacement scope-local
  accumulator can instead diverge by a data-independent additive constant.
  `volatile_serial_accumulation` in `arrayjit/lib/c_syntax.ml` (Metal sets it) therefore renders
  device reads inside the accumulating update (`Set_local`, `Set`, and `Set_dynamic` RMWs whose
  static axes are invariant across an enclosing serial loop, gh-ocannl-2474) and their controlling
  `If` guards inside that serial loop through expression-level `volatile` pointer casts;
  accumulator declarations, opening reads, vectorized/packed paths and MMA reads stay plain
  (gh-ocannl-820). The volatility census (`Context.routine.volatility`) reports per routine which
  localized sites and device-memory RMWs received that form. Standalone repros:
  `bench_metal_bug.ml` (RMW form) and `bench_metal_bug_local.ml` (localized form, plus a
  one-factor-at-a-time matrix and the tax measurement) under `benchmarks/runners/ocannl/`; executed
  guards: `scalar_rmw_accumulation.ml`, `reduction_accumulator_residency.ml`, and `rope_test.ml`.
  Suspect this class first for a Metal-only accumulation bug that disappears under shader
  validation.
- A test that reads emitted text and counts node accesses must count BOTH spellings of a device
  read: `ident[idx]`, and the cast form `ident)[idx]` that expression-level `volatile` produces. The
  failure direction is a false pass, so it does not announce itself on the CPU backends that never
  emit the cast: an uncounted read costs a read-modify-write its second subscript, and a statement
  still hammering the device cell every step then reads as one that touches it once. Existing text
  readers normalize — `reduction_accumulator_residency.ml` counts the two patterns
  (`count_node_accesses`); `reduction_forms.ml` retired its textual reader and `strip_volatile_casts`
  in favour of codegen's per-level rendering census (`Context.routine.render`, gh-ocannl-724). Metal
  is off the per-PR path, so a text-reading test can only be wrong on the daily sweep; prefer
  `Context.routine.render` over counting subscripts in emitted text, or check any normalizer
  directly on both spellings so it holds on every backend.
- What that matrix refuted is worth knowing before proposing a narrower predicate (gh-ocannl-782,
  M4 Max / macOS 26): the pooled slot table is NOT the trigger — building the pointers from literal
  offsets straight off a kernel parameter, with no dynamic load anywhere, miscompiles identically —
  and neither is `__restrict`, nor a device memory barrier, nor where the preceding device store
  lands (moving it to an unrelated cell keeps the defect; removing it altogether is what stops it,
  which no kernel can rely on). The two things that do stop it are the `volatile` accumulator and a
  `volatile` READ pointer — in either spelling, the pointer's declaration or the per-read cast the
  backend actually emits (`volatile-source`, `volatile-source-expr`); an accumulating loop that
  dereferences no node pointer at all never miscompiled. A read reached only through the update's
  controlling guard sits on that same safe side: `guard-read-only` — the update reading nothing
  while its `if` reads the node — computes correctly unqualified. So the reproducer-backed
  narrowing axis excludes accumulations whose accumulating expression reads no device memory, which
  are rare and usually constant-folded. The shipped rule is deliberately wider than that axis and
  qualifies a recognized accumulation's controlling guards too (gh-ocannl-820, Codex P1 round 3 on
  staging#553): one 4x16 shape on one toolchain not reproducing is not a shape proven safe, and
  confining the context to the update alone would leave a guard-only accumulation with no
  workaround at all.
  Measured, the tax is 1.06x on a memory-bound per-thread reduction, 2.15x accumulator-bound, 4.1x
  on a single-threaded scalar-loss reduction. The `volatile`-source form costs 1.03x on that last
  shape; gh-ocannl-820 adopted its expression-level equivalent after the matrix stayed green
  row-for-row.
- Metal `Where` must stay a short-circuiting ternary for bounds guards: MSL `select` is a function
  call that evaluates BOTH branches, so any range guard's deliberately out-of-range read (clamped
  windows, inlined-concat component guards) would still be evaluated. Codegen pins:
  `test_where_precision.metal.expected`, `test_metal_guarded_gather_codegen`. For speculable value
  selects, Metal uses `select_blend_policy = Blend_serial_loop` (gh-ocannl-2400): MSL 3.1 rejects
  C++ lambda expressions (`error: lambda expressions are not supported in Metal`), while MSL
  3.1/3.2 accept GNU statement expressions (``C_syntax.Blend_over_locals { decl = "auto"; wrap =
  `Stmt_expr }``, exposed through `Metal_backend.with_select_rendering` /
  `with_select_rendering_policy` for `select_blend_override` and `bench_metal_select`). Under
  `Blend_serial_loop`, Metal blends speculable float selects ONLY inside single-threaded
  serial-loop kernels (`Low_level.is_serial_loop_kernel`: >=1 `Serial` loop and no
  `Grid`/`Workgroup`/`Workgroup_reduce` loops) and keeps parallel GPU kernels short-circuiting with
  `?:`. In AIR (Metal Toolchain 32023.922 on `mac-studio` M4 Max and `macbook-pro` M4 Pro, and
  32023.928 on `mac-studio`), parallel loaded `?:` keeps `1 br i1` per hand-built census leg
  (`branchless_select`, gh-ocannl-1828; whole-function AIR check returns `false` on
  `bs_where_zero`), a load-free arm (`bs_register_gate`) already compiles under plain `?:` to an
  AIR function with `0` conditional branches and a `select` instruction, and `Blend_serial_loop`
  removes the select branch in serial-loop kernels (`bs_serial_loop_select`: `0` non-loop
  conditional branches + `select` in AIR; `bs_pool_inlined`: `0` branches on its select lines).
  Exclusive `mac-studio` (M4 Max)
  measurements (`bench_metal_select`, `BENCH_RETIME_CALLS=8`, exact 4-arm balance; calling an
  effect resolved outside control when `resolved=true` and its `[lo, hi]` does not overlap the
  paired control's `[lo, hi]`) show why the policy splits on serial vs parallel kernels. On
  parallel loaded-arm kernels, `?:` beats eager blending by 15.6–35.1% strictly outside paired
  control on simdgroup-uniform-false and causal-mask inputs (`where_zero/uniform_zero` `1.351
  [1.190, 1.437]` vs ctrl `0.991 [0.870, 1.126]`, `relu_gate/uniform_zero` `1.304 [1.079, 1.509]`
  vs ctrl `1.007 [0.957, 1.072]`, `where_eq/uniform_zero` `1.276 [1.223, 1.392]` vs ctrl `1.002
  [0.965, 1.070]`, `relu_gate/uniform_half` `1.209 [1.133, 1.275]` vs ctrl `0.997 [0.967, 1.101]`,
  `causal_mask` `1.156 [1.116, 1.180]` vs ctrl `1.008 [0.922, 1.038]`; four more `uniform_half`
  and `sparse` rows are resolved at `1.089–1.197x` with `[lo, hi]` overlapping the control's
  upper tail), while `half_div` (`1.002–1.032x`), `dense` (`0.987–1.014x`), `reg_arm`
  (`0.993–1.002x`) and `pool_backward` (`0.933 [0.798, 1.014]`) are unresolved. On single-threaded
  serial accumulation (`serial_relu_accum`, `volatile` loop), blending wins 29.4–47.3% strictly
  outside control at every density, including 0% active (`uniform_zero` `0.706 [0.687, 0.714]`,
  `sparse` `0.611 [0.589, 0.619]`, `half_div` `0.555 [0.546, 0.562]`, `dense` `0.527 [0.510,
  0.546]`, controls `0.997–1.018`). On whole untuned `cifar_conv` `train_step` (batch 64, snapshot
  restored and synced before every step, bitwise-equal loss), `Blend_serial_loop` blends only the
  1 serial-loop bias-grad select (`seg23`) and captures the full whole-step win (`533.30 -> 430.08
  ms`, `0.807 [0.793, 0.814]`, control `1.003 [0.993, 1.006]`), whereas eager `Blend_speculable`
  (10 blended selects) adds no measurable gain over `Blend_serial_loop` (`426.79 ms`, `blend /
  serial_loop = 0.991 [0.983, 1.011]`, unresolved). Whether AGX lowers an AIR `br i1` to a
  hardware branch or a predicated load is unconfirmed (no public AGX disassembler);
  `Blend_serial_loop` captures the serial-loop win while keeping parallel loaded-arm
  short-circuiting intact.
- HIP blends a speculable, load-free value select over `auto` locals in an
  immediately-invoked lambda, `[&]() { auto ocannl_sel_a__ = A; ...; return <the dialect's own
  ?:>; }()` (`Cuda_like_config`, `C_syntax.Over_locals`, gh-ocannl-1695):
  AMDGPU branched around an arm's load on every census leg (`s_cbranch_scc1` over a uniform
  condition, an `s_and_saveexec`/`s_cbranch_execz` region over a divergent one). CUDA keeps `?:`:
  ptxas (13.4, sm_120) predicated the load in every OCANNL-emitted shape (serial, `Grid`,
  bounds-guarded, the realistic pool), though a hand-written nvcc probe with an `if (i < n)` guard
  did branch -- census the emitted kernels, not a probe. NVRTC 13.4 rejects GNU statement
  expressions (`({ ... })`: "expected an expression"), which HIPRTC and cc accept, hence the lambda.
  The blend uses the dialect's own spelling of each gate. On HIP it moved the NaN-condition
  divergence tracked in ahrefs/ocannl#1647:
  `Relu_gate` became exact and the zero-else `Where` took the else-arm. HIP compiles under
  no-NaNs fast math, so a NaN LITERAL bound to a local is the optimizer's to drop: a blended
  masked-attention fill `where mask s NAN` came back finite (`online_softmax*`), so
  `C_syntax.pp_scalar_op` leaves a select with a NaN-literal arm short-circuiting under
  `Blend_over_locals` (`bs_nan_fill`). Metal blends only inside single-threaded serial-loop kernels
  (gh-ocannl-2400 above).
- `Low_level.select_arm_is_load_free` governs HIP's select profitability (gh-ocannl-2427). It
  visits evaluated operands and arm-local definitions, rejects plain, dynamic and merge-buffer
  reads, and admits already-bound scalar locals. The outer condition can load. The causal
  score load in approximate GPT-2 inference stays behind its mask, while a register-only
  gradient gate blends. `branchless_select` pins both and runs the register gate's AMDGPU census
  (and on Metal, its zero-branch AIR census).
- `Satur01_gate` passes its second operand only for `0 < x < 1` (gh-ocannl-1647). cc's
  ternary and branchless blend share an ordered range test over a single copy of the
  condition. The ternary still guards its payload and keeps the result in its arithmetic
  type. The old cc tests passed at zero, and `abs` narrowed wide integers through C's `int`.
  `branchless_select` checks both signed zeros, NaN and the upper endpoint against
  `Ops.interpret_binop`. `integer_promotion_folds` executes the gate on int64 zero and both signs
  of 2^32. `tensor/operation.ml` uses the gate for the backward pass of `sat01`, whose gradient
  at zero is now zero on cc. `sat01_gradient_endpoints` checks the tensor backward pass at both
  endpoints and at 0.5 with a nonzero upstream gradient.
  Metal, CUDA and HIP evaluate the condition once in a typed predicate. CUDA and HIP share
  `ocannl_sat01_open` and `ocannl_sat01_open_half`. The half helper has its own key so selecting
  the generic helper preserves CUDA's architecture floor. The ternary guards the payload and
  determines the result type. `test_cuda_like_config` checks the PTX target after prelude
  selection for f32 and f16. `branchless_select` counts condition reads in the emitted kernels,
  including an inlined integer expression.
- Metal rejects `double` declarations (buffers, locals and vectors). Scalar operators and casts
  at a `double` slot render at `float` (gh-ocannl-3049). Keep `scalar_prec` out of declarations and
  RNG builtin selection. The double RNG helpers return float but consume different bits.
  `fold_llc_types` exercises the scalar table and the storage refusal. So a
  backend-agnostic test must never reach for `double` just to have a second precision:
  `digest_identity_flips` flipped `default_value_prec` to f64 to probe a code-borne cache-key knob,
  and aborted the whole metal `test/operations` run (gh-ocannl-632). Half is the portable choice.

- Metal buffer binding is the pooled slot-table (`__pools` + `__pool_slots`); raw `gpuAddress`
  casts segfault at dispatch and argument encoders don't fit the binding model. Same-queue
  command buffers overlap over untracked resources: back-to-back runs of the SAME routine need
  the FIFO wait, pipelined (no-sync) timing is unreliable, and `get_values`/`set_values` do FULL
  awaits by design.
- What a kernel lists from its node store (parameters, Metal's pool-slot table, local declarations)
  goes in `C_syntax.store_order`: first-touch order in the code (`Low_level.touched_tns_in_order`),
  never a traversal of the uid-keyed `traced_store` hash table and never a sort by spelling — node
  identifiers and static-index names carry minted numbers (`n9999_w`, `i12`), and a string sort of
  those flips at a power of ten. Two fresh builds of one program therefore emit one kernel up to
  those numbers; `Test_utils.Generated.normalize_minted` renames them away, and
  `test/operations/fresh_build_kernel_text` (gh-ocannl-1473) pins it, ids straddling 10^4 included.
- **A `restrict` kernel pointer is a promise no other THREAD hands values through that buffer
  within the kernel, and barriers do not take it back** (gh-ocannl-1598). The device compilers
  read the no-alias qualifier as "this thread's memory alone": on CUDA's pad-masked tensorized
  conv seeds, where lane 0 stores the shared fragment back for its whole workgroup and a companion
  then reads the cells per lane, nvrtc's PTX for `compute_80`..`compute_90` (the tf32 wmma floor
  OCANNL targets) kept each other lane's own zeroing store of the last zeroed row in a register
  across `__syncthreads()` and lane 0's stores, so that row read back as 0; `compute_100`+ PTX and
  the same kernel with `pr` unqualified computed it right. `C_syntax.lane_restrict` therefore
  leaves `Low_level.lane_selected_writes` (nodes written under an `if lane == 0` of a `Workgroup`
  loop, plus a cooperative shared-copy leaf and its fused tail, gh-ocannl-1786) unqualified
  in both parameter styles; every other pointer keeps the qualifier the
  register promotion of gh-ocannl-1348 relies on. Reproducing a codegen-flag-dependent wrong value
  outside OCANNL: an nvrtc + driver harness that compiles the emitted `.cu` with the backend's
  options (`Compiler_options.nvrtc`, the `--gpu-architecture=` from `Cuda_mma.gpu_arch_options`)
  and launches it at `Low_level.launch_dims`; `nvcc -arch=native` compiles for the device's own
  arch and hides this class.
- **CUDA ships floor PTX, and a value can depend on which target nvrtc compiled for**
  (gh-ocannl-1674). `Cuda_mma.with_ptx_target Native` compiles every kernel in its extent at the
  device's own `compute_<cc>` instead of the marker floor (or nvrtc's default arch for an unmarked
  kernel), and returns the `.target` each program's PTX actually carries; the kernel code cache
  keys on the option list, so the two targets never share a kernel.
  `test/operations/ptx_target_parity` compares the two bitwise on the cm8w conv seeds under tf32
  and caught the restrict hazard above with no reference of its own (512 of 8192 cells, with
  `lane_restrict` reverted). To cover another kernel class, compile it under both targets the same
  way. To cover everything, `cuda_ptx_target=native` (gh-ocannl-1705) moves the target outside every
  extent, so a whole suite reruns at it against the same goldens: `tools/cuda-native-ptx-rerun.sh`,
  which the sweep runs after each green CUDA unit. The native target is a `/ptx-target:native`
  component of the CUDA codegen tag, so no floor-crowned schedule replays under it. On rog's sm_120
  every PTX module of `schedule_mma_matmul` targets `sm_120` under it (`sm_75`/`sm_80`/`sm_89` at
  the floor), the sm_89 fp8 `mma.sync` arm included, and the test stays green.
- Query optional `MTLCompileOptions` properties on an initialized object, not through the nominal
  class's `instancesRespondToSelector:`. On macOS 26.6.2 that class-level query returned false for
  the macOS-15 math properties even though the object accepted them, silently selecting the macOS-14
  fallback. `Metal_math_api_runtime.get` owns the runtime query shared by backend and probe; the
  selector-to-branch decision stays injectable in `Compiler_options.metal_math_api` (gh-ocannl-882).

- Emitted float constants go through `C_syntax.c_float_literal`, the single site that turns a
  `Low_level.Constant` into kernel text, and it owes three things at once (gh-ocannl-623): a radix
  point or exponent, so the token is a *floating* literal and not an integer one the cast happens to
  convert (`%.16g (-0.)` was `"-0"`, hence `+0.0`, a live corruption on every C-family backend);
  enough digits to round-trip, since 16 do not recover every double (`0.1 +. 0.2` and `max_float`
  both print as a *different* double at `%.16g`, and hosted constant inits inline arbitrary host
  values through here); and spellings for `INFINITY` / `(-INFINITY)` / `NAN`, which MSL provides and
  the CUDA and HIP preludes `#ifndef`-define. What it deliberately does NOT emit is a precision
  suffix: the literal stays double-typed and `convert_precision`'s cast narrows it, which is one
  rounding of the exact host double — an `f`-suffixed decimal rounds the decimal straight to float
  and disagrees on a value sitting on a float tie. The one place that reasoning has a hole is worth
  knowing, because it is invisible from the C backends: the cast only IS a narrowing where the
  dialect has a `double`, and **MSL does not** — Metal rounds the emitted decimal itself, at parse
  time. Round-tripping is not exactness, so "round the value to f32" and "round a decimal near it
  to f32" can differ, and they differ exactly on an f32 tie (host takes ties-to-even; the dialect
  follows whichever side the decimal fell on), which makes the emitted digit count decide the
  value. Hence `is_f32_tie` -> a `%h` hexadecimal literal, exact by construction so neither reading
  has anything to round; C99, CUDA, HIP and MSL all accept the form, and only ties are spelled that
  way. Guard: `test/operations/float_literal_forms`, bitwise at f64/f32/f16 plus the emitted
  tokens, and its three tie cases fail on Metal without the hex spelling.
- Metal integer-target `Constant`s use `C_syntax_config.constant_literal` to emit integer tokens
  for fractional values or magnitudes beyond 2^24 (gh-ocannl-2084); floating tokens would round to
  f32 before the cast. The hook truncates on the host, then checks `Ops.integer_value_fits`, which
  owns the exact range check including the rounded-outward 64-bit upper endpoints. The shared 2^53
  fold bound stays unchanged. Out-of-range converted values retain their prior rendering
  (gh-ocannl-2085). `integer_promotion_folds` checks folded and bare literals against materialized
  nodes, including positive and negative fractions and 64-bit endpoints.
- Two of those three obligations are not C's: an IR dump wants a floating literal that round-trips
  for the same reasons a kernel does, and the `.ll`/`.cd` printers (`Low_level.to_doc_cstyle`,
  `Low_level.to_doc`) used to render a `Constant` with a bare `%.16g` of their own — so `2.` showed
  as `2`, `-0.` as the integer `-0`, and a constant whose 17th digit mattered was displayed as its
  16-digit neighbour. That is the debug surface you reach for when chasing this exact class of bug,
  which is what made it worth more than tidiness (gh-ocannl-713). The radix-forcing and the
  `%.17g` retry now live in `Utils.decimal_float_literal`, shared by `c_float_literal` and both
  printers; the C-dialect spellings (`INFINITY`, the tie's `%h`) stay in `c_float_literal`, since a
  dump is not C and its specials keep `%.16g`'s `inf`/`nan` words. Guard:
  `test/operations/ll_printer_constants`, the dump-side twin of `float_literal_forms`.
- Reduced-precision *literals* are dialect-specific and do not transpose between backends. `0.0h`
  is a clang extension and valid MSL, but not CUDA C++ — nvrtc rejects it with "user-defined
  literal operator not found" (gh-ocannl-518, the half `Relu_gate`). On CUDA/HIP write the zero as
  `__ushort_as_half((unsigned short)0x0000U)` (bf16: `__ushort_as_bfloat16`), and prefer the
  intrinsic comparisons (`__hgt`/`__hlt`) over operators: mixing a `__half`/`__nv_bfloat16` with a
  literal of another arithmetic type is separately ambiguous under nvrtc/hiprtc, since the type's
  implicit conversion operators make the overload sequences indistinguishable (see the bf16
  comments in `cuda_backend.ml`/`hip_backend.ml`). Same family as the MSL `bfloat` trap below —
  a reduced-precision literal or overload that is fine in one dialect is a hard error, or worse a
  silent truncation, in another. Such bugs only surface with that vendor's hardware attached; the
  executed guards are `test/operations/half_ops.ml`, `test/operations/bf16_ops.ml` (operand
  ambiguity) and `test/operations/bf16_builtins.ml` (builtin return types), plus
  `test/training/mixed_prec_parity.ml`.
- MSL's math library has **no `bfloat` overload of any builtin** — `sqrt`, `exp`, `log`, `pow`,
  `fmax`, `fmin`, `fmod`, `trunc`, `rsqrt`, `tanh`, `fma` all promote to `float` and return
  `float`, and unlike C, MSL then rejects the narrowing assignment back to a `bfloat` destination
  ("assigning to 'bfloat' from incompatible type 'float'"). So the bridge belongs on the whole
  math-builtin family, not per operator: `metal_backend.ml`'s `bf16_from_builtin` casts the result
  back (gh-ocannl-549). What is *not* affected, and needs no bridge: arithmetic operators,
  comparisons, the ternary, `!`, and the `0.0bf` literal suffix — MSL's `bfloat` is a native scalar
  type. `half` has the full overload set, so f16 has no such gap. Verify claims like these by
  compiling one-line kernels through `Metal.Library.on_device` rather than by reasoning about the
  spec; there is no `xcrun metal` without full Xcode.
- The same bf16 emission fails *differently* per GPU dialect, which is why one backend's evidence
  misleads about another's (gh-ocannl-549). A float-returning builtin at bf16 is the single root
  site; where the dialect complains depends on where that float lands. MSL rejects the assignment,
  so every placement fails. CUDA/HIP accept it (`__nv_bfloat16`/`__hip_bfloat16` have an implicit
  converting constructor from float), so the materialized placement — which stores each result in
  its own bf16 node — compiles, and only the placement that *inlines* the builtin into a consuming
  bf16 binop fails, on the operand: nvrtc reports a mixed-operand `__hadd` (its bf16 `Add` arm is
  `func "__hadd"`), hiprtc reports `operator '+' is ambiguous ('__hip_bfloat16' and 'float')` (its
  `Add` falls through to plain `+`). A placement-dependent bf16 compile error is therefore a clue
  about *inlining*, not about a fission-introduced mixed type — nothing introduces a float, the op
  table's own `expf`/`sqrtf`/... arms return one.
- The MSL bf16 trap's older half: an *untyped* literal does not fail loudly. `max(0, v)` makes an
  integer overload unambiguous, so it compiles and silently truncates every sub-unit activation to
  0, whereas `max((bfloat)0.0, v)` is a clean "call to 'max' is ambiguous" error. Fingerprint of
  the silent form: loss pinned at exactly ln(#classes) with NO batch-to-batch variation (a
  frozen-weights bug would still vary per batch; an input-independent forward does not). Found by
  the gh-ocannl-476 sweep; `Relu` at `Bfloat16_prec` had fallen through to a catch-all commented
  `Byte_prec, Void_prec`. When adding a precision, audit every `unop_syntax`/`binop_syntax`
  catch-all arm.
- That audit is mechanized: `test/operations/op_table_compile` compiles every in-domain
  (operator, compute precision) arm of the selected backend through the as-written seam, under
  every numerics policy's compute precision, and holds refusals to the C reference's (gh-ocannl-1731).
  Run it on each backend's box after touching a table. Its first sweep found arms no value test
  reached: MSL integer math (`exp(int)`, `fmax(int, int)`, `clamp(int, 0.0, 1.0)` are ambiguous,
  and `1.0l` is a `long double` literal that crashed the Metal compiler service), nvrtc's
  `fmax(0, uchar)`/`tanh(int)` ambiguity, `__half == 0.0` on CUDA and HIP, and cc's
  `uint4x32_to_<prec>` conversion, which names no builtin. A plain conversion OUT of `uint4x32`
  is now refused on every backend; the rule lives in backend-precision-and-simd.md (gh-ocannl-1785).
  Since gh-ocannl-1768 it also compiles each float precision's explicit-SIMD arms (cc's vector
  arithmetic and SIMD reductions, the GPU dialects' packed lanes) as `Vectorized` loops and the
  select blends, reading each compiled routine's source: a declined vector loop compiles serially,
  so its claim is that the rendering takes all of a precision's arms or none, and some precision's.
- The sweep inlines an integer-valued `a + b` and, at the integer precisions, a real-valued
  `Sqrt(a)` as an arm's first operand. A float-valued subexpression at an integer compute precision
  never reaches an integer table arm: the shared renderer computes it in float (the rule:
  backend-precision-and-simd.md, gh-ocannl-1785). Metal's integer `Max`/`Min`/`Relu` go through
  `Builtins_metal`'s `ocannl_max` / `ocannl_min`, which compare in the operands' common type, for
  the integer-promoted sums. Since gh-ocannl-1883 every backend's do, and each homogeneous arm is
  swept at the integer precisions as each operand of `Mod` (`Under_mod`). Executed quotient cases
  check both operands of `Div`. CUDA and HIP share a header-free integral trait in their extrema
  prelude. Both templates assert the types of their two operands before converting to the common
  type. `cuda_like_builtins_emulation` compiles the shared definitions for mixed integers and
  checks that each floating operand triggers the assertion.
  The rule is in backend-precision-and-simd.md.
- Tensor-node debug names become identifiers verbatim in the emitted kernel, so anything the
  backend also emits as a *name* must be reserved (`ident_blacklist`). Reserve it from the
  backend's own syntax functions, never from the C spellings: `C_syntax.op_syntax_idents` renders
  every (precision, operator) pair over a placeholder and harvests the identifiers, so an override
  cannot drift out of the list. Deriving from `Ops.*_c_syntax` instead described C only and left
  MSL's unsuffixed `tanh`/`exp`/`log`/`sqrt`/`sin`/`cos`/`trunc` free — and those are exactly the
  `Tensor.unop ~op_label` labels, so a GPT-2 gelu declared `device float *__restrict tanh` and the
  call on the next line resolved to the pointer (gh-ocannl-553). A backend's builtins-table keys
  belong in the list too: a node taking one shadows the definition *and* drags it into a kernel
  that never calls it, since `filter_and_prepend_builtins` selects entries by searching the
  rendered kernel for their key. The collision only bites when one kernel holds both the
  declaration and the call, so which backend it fires on depends on fissioning — the guard is
  `test/operations/test_ident_blacklist.ml`, and its section 3 only has teeth under
  `OCANNL_BACKEND=metal` (C spells these with an `f` suffix, so no C compile can exhibit it).
  The GPU dialects reserve the C++ keywords on top of the C ones: CUDA, HIP and MSL are all parsed
  by a C++ front end, so `C_syntax.cpp_keywords` (one shared table, added to all three) covers
  plausible labels like `class`, `new`, `operator`, `bool` and `this` that plain C leaves free.
- On the GPU dialects every node identifier also carries a fixed prefix (`node_ident_prefix`, `t_`,
  stated as the backend fact `Backend_intf.backend_facts.node_ident_prefix`), because their vendor headers declare global types
  and macros outside the reserved namespace, and a blacklist would have to track headers the runtime
  compilers carry built in (gh-ocannl-1338). The measured case: Metal stores a uint4x32 node as
  `uint4`, so a node labelled `uint4` made the next `device uint4* ...` of its kernel fail to parse;
  a node labelled after a macro (`M_PI_F`, `CUDARTAPI`) is expanded, not declared. The prefix
  is on the EMITTED identifier only (`get_ident`); the code name (`get_code_ident`: `Tn.code_name`,
  debug output, routine-log message text) and scope locals (`v<scope>_<name>`) keep the bare name,
  though a log line echoing kernel code (`# local ... := <code>`) shows the prefixed one. A claim
  pinning a node's emitted identifier spells it `Generated.node_ident`, never a literal. On every
  backend a label in the reserved namespace (`__LINE__`, `_Bool`, `__CUDA_ARCH__`) or a predefined
  system macro (`linux`, `unix`) takes the `n<id>_` form instead; cc keeps bare names otherwise, its
  only headers being the C library's, which `ident_blacklist` covers. Guard:
  `test/operations/vendor_node_names.ml`, executed per backend (on base its macro labels fail on
  every backend, `uint4` on Metal).
- Routine names are the *other* identifier class reaching the emitted source, and they do not go
  through the node-name machinery at all — nodes pass through the blacklist and reserved-name
  rules below, with known collisions taking `n<id>_<label>`, but a routine name was emitted
  verbatim, so `Block_comment ("asm", ...)` produced `void asm(` and the compiler's rejection
  surfaced as "this is a bug in OCANNL … file an issue with the generated .c file", naming
  everything except the name that caused it (gh-ocannl-686). `C_syntax.kernel_ident` is the fix and
  the rule: apply it once at each backend's `compile`/`compile_batch` entry, *before* anything
  derives a file name or a symbol, so the emitted header, the `dlsym` / `cuModuleGetFunction` /
  `hipModuleGetFunction` / `new_function_with_name` lookup and the `.c`/`.cu`/`.hip`/`.metal`
  artifact all name the same thing; `compile_proc` refuses a name its caller did not mangle rather
  than emitting one. It is the identity on any legal non-reserved identifier, which is what keeps
  schedule-cache identities and existing goldens from churning. The name a routine is *known* by —
  the routine record, the `.cd`/`.ll` sources, calibration rows — deliberately keeps the caller's
  spelling; only the C-family artifacts carry the mangled one. Guard:
  `test/operations/reserved_routine_names.ml` (executes each colliding routine, not just parses it).
- Node labels also avoid the emitter's `tmma_` register-tile namespace and `v<digits>_`
  scope-local namespace (gh-ocannl-2012), taking the `n<id>_` form on every dialect. Trailing `__`
  is also reserved for emitter temporaries: vector-loop counter names (`vget1__`, `vset1__`, ...),
  and the derived `_mem__` / `_heap__` names. On cc,
  `const float *tmma_b__ = &tmma_b__[0]` compiled but read its own uninitialized pointer:
  the 6x19 tail fixture in `tile_mma_geometry.ml` differed from its serial twin in 111/114 cells.
  `fixed_name_temporaries.ml`'s logged-local leg labels an input after another node's actual
  scope id; before the reservation, that local shadowed the input and compilation failed with
  "subscripted value is not an array". Outside the reserved prefix/suffix families above, ordinary
  `v...` labels retain their names. `wred_` locals only render on GPU dialects, whose node pointers
  carry `t_`; `__rmw_` has no current emitter and is already implementation-reserved. Their
  prefixes need no additional reservation. The vector-loop leg of `fixed_name_temporaries.ml`
  labels an input `vget1__`; without the suffix reservation, clang rejects its buffer read after
  a vector load with "address of vector element requested". Both legs check executed values.
- The remaining classes the emitter or the minter mints are reserved since gh-ocannl-2103, each by
  the grammar or the constant that spells it: loop indices and the names derived from them
  (`Indexing.in_symbol_ident_namespace`: `i<digits>` alone or behind `_`, so a pool-chunked Grid
  loop's `i<n>_chunk` / `_lo` / `_hi` too) and the renderers' `C_syntax.fixed_temporaries`
  (`new_set_v`, `new_set_local_v`, `vec_result`) in `get_code_ident`; the minter's own `n<id>`
  namespace (reserved inside `Tnode.Ident_minter`, also after a namespace's `__`) and, under the `_grad`
  separator, a non-gradient `x_grad` beside a gradient of `x`, in `Low_level.get_ident_within_code`
  itself, so `.ll` dumps cannot show two nodes one name either. Before, each failed to compile:
  "redefinition of parameter" for the node names, "subscripted value is not an array" for the
  rest. Guard: `test/operations/minted_name_labels.ml`, plain and logged, derives each hostile
  label from the real id, symbol or constant and executes it beside an ordinarily labelled twin.
- The rules are pinned to what cc DECLARES, not to a list of spellings (gh-ocannl-2102):
  `test/operations/declared_temporaries.ml` renders register-tiled (f32 full and tail blocks, bf16
  operands), vectorized, scope-local and pool-chunked Grid kernels, and in a second, logged run
  logged `Set`, `Set_from_vec` and scope-local stores (gh-ocannl-2103); it reads every declared
  identifier off their sources with `Generated.declarations`, sets node parameters apart, and asks
  the minter itself (a probe routine with a node labelled after each name) whether each loop index,
  scope local, fixed temporary and non-node parameter (the logged run's `log_file_name`) is
  reserved. A renderer adding a temporary outside the reserved namespaces fails it;
  so did the reservation with its `__` suffix and `v<digits>_` rules removed. The reader is a
  fail-closed allowlist of declaration forms (its boundary heads its section in
  `test/support/generated.ml`); it reads a block literal's parameters and body (macOS renders a
  pool Grid loop's chunk body as `dispatch_apply(..., ^(size_t i<n>_chunk) { ... })`, which the
  reader first swallowed as one expression statement declaring nothing, so the Grid leg read no
  chunk names there while Linux's OpenMP form read them), refuses a GNU statement expression, and
  also expands statement-level calls of the source's own macros,
  since the bf16 row widening declares `tmma_ap_<n>__` and `ocannl_rh__` inside
  `OCANNL_VEC_WIDEN_BFLOAT16_ROWS_X4`. A scope local is spelled only through
  `Low_level.scope_local_name` / `scope_local_prefix` -- emitters, `.ll` printers, refusal
  messages -- and the minter reserves `Low_level.in_scope_local_namespace`, the same grammar.
- A third identifier class is the renderers' own fixed-name temporaries (`vec_result`,
  `new_set_v`, `new_set_local_v`, the register tile's `tmma_*`, the GPU arms' `__mma_*`, the
  vectorized loops' counter-named `vset1__`...). Two statements that declare one, rendered side by
  side in one C scope, redeclare it, and the kernel fails to compile. The rule: the statement that
  declares a fixed name braces itself on EVERY path, or the name is declared once per kernel (a
  parameter, the pool or log prologue). Bracing "only when there are local definitions" is the trap:
  `Set_from_vec` did that until a simplification left two packed draws with none (gh-ocannl-1498).
  The gh-ocannl-1553 audit found no other open site. The register tile sits inside a second scope,
  the `lane0_guarded` `if (lane == 0) { }`, so removing its literal brace alone shows nothing. Guard:
  `test/operations/fixed_name_temporaries.ml`, which builds two of each family as siblings,
  compiles and executes them, with and without routine logging.
- Beyond the C floor (gh-ocannl-707), a routine name meets the vendor headers, and only some of
  their names collide with a kernel DEFINITION: global types, macros, dialect keywords and
  C-linkage functions do; ordinary C++ functions do not, since overloading lets a kernel coexist
  with them (on Metal every `metal::` function compiled as a kernel name). Three layers: the
  implementation's reserved namespace (`__x`, `_X`, where vendors put most intrinsics) is closed by
  rule, `C_syntax.implementation_reserved`; each backend's `vendor_routine_idents` holds the rest,
  Metal's harvested by compiling every identifier token of the toolchain's `include/metal` headers
  as a kernel name (582 failed; kept as the grammar they instantiate), CUDA's and HIP's GENERATED
  by the same experiment (`tools/vendor_idents.exe`, below); and whatever a later SDK adds fails
  through `C_syntax.attribute_routine_name_failure`, which turns a compiler report quoting a
  routine's `void <name>(` line, or an error line quoting the name, into a `Utils.User_error`
  naming the routine. Only an ERROR diagnostic's lines count (`C_syntax.diagnostic_scopes` assigns
  each echoed source line to the header before it): clang's `note: to match this '('` quotes the
  declaration line for an error anywhere in the parameter list, and blaming the name there sent a
  macro-expanded node identifier to the user as a routine-name collision. A Metal compile error is a `Failure` carrying the whole source, where every
  declaration appears, so attribution there reads the compiler's message alone. The attributed
  message quotes the report less its "This is a bug in OCANNL. Please file an issue with …" line,
  which cc's report carries for the unattributed case. cc builds that line with
  `C_syntax.codegen_bug_claim`, and the attribution drops exactly that line; a backend whose
  compile-time report gains the sentence must build it the same way. (CUDA's copy lives in its
  exception classifier, which only sees an nvrtc failure attribution let through.)
- The CUDA and HIP routine-name tables are `arrayjit/lib/vendor_idents_{cuda,hip}.ml`, generated by
  `tools/vendor_idents.exe` on a box with the toolkit (`tools/test-run.sh run exec
  tools/vendor_idents.exe -- cuda`): it compiles candidate names with the backend's own compiler,
  settles each failing batch by the names its report blames (each confirmed ALONE) or by bisection,
  and prints the measurement, the missing and superfluous entries, and the module to paste. HIP's
  candidate harvest follows literal includes inside canonical `hip`, `hsa` and `rocwmma` header
  subtrees (gh-ocannl-1713), so a distro SDK under `/usr/include` does not bring host header trees
  into the candidate set. The harvest parses each canonical header once and resolves quoted
  includes separately for each opening directory. `hip_sdk_header_symlinks` checks both identities
  and the SDK boundary with a temporary header tree. hiprtc checks the ordinary prelude first and
  sends its survivors through the rocWMMA prelude. Each reported name fails alone in a real kernel
  configuration. The gh-ocannl-1713 run on discrete gfx1102 counted 153 file and opening-directory
  pairs, down from 35,418 paths before SDK scoping. That run took 387 seconds versus 661.
  The 495 generated names were byte-identical. Exit 1 says the checked-in table differs
  from the measurement. `--names a,b` spot-checks entries. Regenerate on the newest toolkit the
  fleet runs. The measurements so far only
  grew (CUDA 13.5 added six runtime-API enumerators to 13.4's 1029 names and dropped none), so the
  newest table is also the union. Should a later report list superfluous entries, keep the ones an
  older supported toolkit still rejects -- a superfluous entry only renames a routine, a missing
  one breaks its compile there -- and expect that box's check to keep saying TABLE STALE. `tools/vendor-idents-check.sh <backend>` wraps the
  check in a one-line verdict, and the sweep runs it after every CUDA and HIP unit whose suite ran
  (gh-ocannl-1705), so an SDK upgrade is said the day it lands. Reading the headers had been wrong in both
  directions (gh-ocannl-1338): nvrtc accepts bare kernel definitions named `float4`, `uint4` and
  `char4` because a C++ function can hide a struct tag. The probe emits unqualified type aliases
  on the candidate's own line (gh-ocannl-1713), catching types hidden by those definitions.
  The alias candidates come from the GPU builtin sources and the selected dialect's rendered
  type spellings, intersected with the union of its header tokens and table entries. Each prelude's
  compiler admits the names usable as type aliases. Metal's native vector payloads supply the
  spelling of `float4` to this CUDA check. nvrtc also accepts `CUDART_INF_FP16` (undefined under nvrtc) and rejects
  `rsqrtf`, `norm` and some 900 runtime-API
  macros and enumerators (`CUDARTAPI`, `CUDA_C_16BF`); hiprtc rejects `float4`, `char4`, `FLT_MAX`,
  `HIPRT_INF_FP16` but accepts `rsqrtf`. Metal's runtime compiler carries its headers inside the
  framework, so without the Metal toolchain installed the tool measures only the table's own
  entries (`--include-dir` points it at an `include/metal` tree).
- `test/config/ocannl_config` pins `backend=cc`, so `dune runtest` never exercises GPU codegen —
  a Metal/CUDA-only rendering bug passes a fully green suite. The bf16 bug above was already
  covered by `test/training/mixed_prec_parity.ml` (its "loss trajectory parity within 0.1" check
  would have caught a zeroed forward); it had simply never run on a GPU backend. Run
  `OCANNL_BACKEND=metal dune runtest` (the env var is an explicit dune dependency, so it re-runs)
  before trusting a backend-specific codegen change.
- Parallel-codegen work often lands Metal → cc → CUDA/HIP, but that is a default reflecting
  which machine is booted first and used most (the Mac Studio), not a rule — tasks can start on
  CUDA or HIP for load balancing across machines. The durable part: codegen snapshots for a
  backend whose hardware isn't attached (`.cu.expected` etc.) go stale until that hardware next
  runs the suite — expect re-promotes.
- A routine-log statement's printf conversions have to track the width of `B.loop_index_type`, which
  `large_models` widens to 64 bits. `C_syntax_config.log_index_arg` is the seam: it returns the
  conversion specification and the cast for one loop-index-typed argument, defaulting to
  `%lld` / `(long long)` — the widest pair C's variadic promotions name without `<inttypes.h>`,
  accepted by gcc, clang, the MSVC runtime, nvrtc and hiprtc alike. Metal overrides it, because MSL
  has no `long long` at all: its 64-bit signed scalar is `long` (`%ld`), and `os_log` checks the
  format string against the argument types at shader-compile time, so a merely-wide-enough
  conversion is a compile error there rather than silent UB. A backend spelling the loop index as
  its own type overrides both together. Every array offset in a value-log line goes through the
  same seam, including nested `debug_float` accessors and vector-store offsets (gh-ocannl-953), so
  a wide routine never pairs a 64-bit offset argument with a narrow conversion.
- A routine-log value's conversion follows its precision, and the text around it is escaped. A
  `uint4x32` value (the RNG's Threefry blocks, which every default-initialized parameter's init
  routine stores) is a struct or a `uint4` vector, never a number: `C_syntax.log_value_spec` /
  `log_value_args` print it as four `%u` lanes through the `C_syntax_config.uint4x32_log_lane`
  seam (`.v[i]` for the C-family struct, `[i]` for Metal's `uint4`), guarding each lane, not the
  struct. The float styles had rendered it as `(int)(block * 1000.0)`, which no compiler accepts.
  Separately, every piece of TEXT spliced into a format literal (the `debug` rendering, comments, a
  local's C expression) goes through `log_literal`, which doubles `%`: integer `Mod` renders as
  `(a % b)`, and printf reads `% 4)` as a conversion. `debug_float` interleaves text with its own
  conversions, so it spells those with `log_conversion_marker` and its callers splice the result
  through `log_format_of_debug`, never `doc_to_string`. Scalar integers still go through the float
  style (a `%g` with an integer argument under `full_printf_support`). Narrow floats (`half`,
  `bfloat16`, `fp8`) widen to `float` through `B.convert_precision` inside `log_value_args` before
  guarding (`(g ? d : 0)`) and before `styled_log_arg` (gh-ocannl-2472): on CUDA/HIP their class
  types make `(g ? d : 0)` and `(int)(d * 1000.0)` ambiguous under nvrtc/hiprtc and cannot cross
  variadic `%g`, while on cc and Metal their software storage types otherwise log raw bit integers.
  Guards: `test/operations/routine_log_rng_init` (parameter init with logging at `log_level=2`, on
  cc and Metal) and `test/operations/routine_log_narrow_floats` (`half`/`bfloat16`/`fp8` across
  `Set`, bounds-guarded `Where`, `Set_local`, and `Set_from_vec`, under both `%de-3` and `%g`).
- Metal routine logs arrive on Metal's own dispatch threads, through the `MTLLogState` handler,
  so no OCaml may run there. The backend installs ocaml-metal's native
  `LogState.add_buffered_log_handler`, which copies each message into a C-side buffer, and `await`
  drains it on the host thread with `drain_log_buffer` into `Utils.log_debug_routine_logs`
  (gh-ocannl-1594). `await`'s `sync` has waited for its signalling command buffer to complete by
  then, and that is the later of the two points; no Metal document promises delivery by either. A
  message that arrives late lands in the next `await`. The trap behind it is general: never hand Metal a
  ctypes `Runtime.Block` whose body is OCaml. The old `add_log_handler` did, and its block literal
  lived in ctypes-managed memory that Metal kept pointing at (a global-flagged block's
  `Block_copy` returns the same pointer), so the next log message after a GC reused that memory
  crashed the host (SEGV, bus error, TRAP; 6 of 6 under GC churn). ocaml-metal's other block users
  (`add_completed_handler`, `notify_listener`, the no-copy buffer deallocator) share the shape, and
  OCANNL uses none of them. `test/operations/metal_routine_log_delivery` pins delivery: exactly one
  copy of each store line by the next sync, on cc and Metal.
- A failed Metal command buffer reaches the host only through its status, so an event wait alone
  misses it both ways (gh-ocannl-2083, read off a kernel the watchdog killed, about 3 s in on
  mac-studio). The buffers discarded behind a hang still deliver their event signals, so the wait
  returns over stale cells, once while the failing buffer still read `Scheduled`; from about the
  second hang in a process Metal answers "Ignored (for causing prior/excessive GPU errors)", every
  submission fails, zero fills included, and an ignored signal never fires, so the wait never
  ended. Every commit therefore goes through `commit_tracked` and `sync` ends only on a final status
  for what it covers. That extra wait costs about 70 us per sync on a loop of empty kernels. The
  first failure stays in `runner.failure` for the process, as a `dev_error` does under `Multidev`: a
  best-effort `await` in cleanup would otherwise swallow the only report, and more work can queue
  behind a signal that never fires. A hang did not fail a concurrent process's command buffers in
  one try. No cheap fault exists (wild accesses, even 1 TiB past a buffer or under
  `MTL_SHADER_VALIDATION=1`, and a purgeable-emptied pool all complete with no error), so
  `manual-metal_gpu_hang_failure` stalls the GPU for real (outside `@slow`, gh-ocannl-2895).
  The report is typed, `Metal_failure.Command_buffer_failed`, and only its FIRST raise, from a buffer
  that ran kernels, can classify as the candidate's hang (scheduling-and-autotune.md, *Failure phases
  and lineage containment*, gh-ocannl-2089): every later raise carries the same text but is the
  device's state, so a text match alone would charge the hang to every later candidate.
- The report path also has a deterministic test (gh-ocannl-2139): `metal_reap_failure` submits a
  finite kernel under `Metal_failure.For_testing.with_reap_status`, which substitutes its observed
  status and error in `Metal_runner.reap`. The seam is installed before submission: `Pending`
  keeps post-launch writer-event bookkeeping from reaping a fast kernel, then `Error` exercises the
  explicit wait. The domain-local callback is scoped and restored on exception;
  it changes no real command buffer, and the failure it produces stays latched on the runner.
  This covers the first typed report, the backend's `gpu_hang` classification, and rejection of
  later reads and fresh lineages on every Metal test run, independently of the OS watchdog. It
  does not establish that macOS kills a hung kernel or that the driver reports the injected text;
  those remain the real-stall probe's job. The error substring stays the captured driver token
  until ocaml-metal exposes error codes and domains.
- Bounded Metal waits must raise after every buffer-status reap (gh-ocannl-2209): failed buffers
  stay in flight, so checking only covered completion spins to the deadline over a latched failure.
  `metal_bounded_failure` scripts Pending then Error over finite work and pins the first typed
  report before half a four-second bound, pending-only abandonment, and healthy completion in
  separate processes because both failure and abandonment stay latched. `reap` still owns the
  older-victim grace; the wait does not bypass it.
- Whether macOS kills a kernel that never ends is not the backend's to decide, and it varies
  (gh-ocannl-2082). On mac-studio (M4 Max, macOS 27.2) the watchdog killed the test's kernel about
  3 s in on 2026-11-07. A day later, on both mac-studio and macbook-pro, the same test sat in
  `sync` until its 300 s alarm. On macbook-pro (M4 Pro, 27.2) a raw-Metal probe found such a kernel
  still `Scheduled` after 120 s, with 1 thread or 65536. The IORegistry `recoveryCount` stayed 0,
  so nothing was killed and no status was lost. On 2026-11-18 mac-studio (macOS 27.2.1, 26B131)
  read the same in an exclusive window: the probe's one-thread kernel still `Scheduled` after 120 s,
  `recoveryCount` 0 throughout, and the next process's trivial kernel completed at once
  (gh-ocannl-2139). Another process's trivial kernels completed beside
  it in under 0.1 s, and a second queue in the same process did not. Legitimate 10 s and 30 s
  kernels completed. Exiting the process freed the GPU at once. So an elapsed-time bound cannot
  classify a hang (gh-ocannl-2089), and the test gives the OS a bounded 10 s to kill its kernel.
  It reads whether a kill happened off `recoveryCount` (`ioreg -r -c IOAccelerator -l`), never
  off the backend under test: the report claims are a leg open only where the count rose. The
  probe is `test/metal_probe/metal_hang_probe.ml` (cells `stall`, `spin`, `plain`, `pulse`),
  type-checked on macOS by `dune build @check` against the switch's metal pin (which does not link
  it) and run by no alias: `test/metal_probe/run_cells.sh stall:1:120 plain` builds and links it,
  then runs cells in order, and only a window with the GPU to itself runs a stall cell, on a Mac
  whose login session can be lost (next bullet). It reads
  `recoveryCount` through `test/support/gpu_recovery.ml`, the hand-run stall tests' reader, so they cannot
  disagree on a recovery.
- A kernel that holds an Apple GPU can cost the whole login session. macOS's userspace watchdog kills
  WindowServer 40 s after its last check-in, and did on mac-studio (27.2.1, display off) on
  2026-12-15 while `metal_wait_bound_real_hang` (then on `@slow`) held the GPU for 60 s; its last
  check-in was no more than 26 s into the stall. That is a correlation in time, not a proof: the
  same 60 s stall passed in two earlier sweeps. Both deliberate-stall tests therefore sit on
  hand-run `manual-*` aliases (`manual-metal_gpu_hang_failure`, `manual-metal_wait_bound_real_hang`),
  excluded from `@slow`, `@runtest`, `@train` and every aggregate alias (`env_var_deps` pins that
  each sits on its hand-run alias alone and `slow` does not list them, gh-ocannl-2895), and both
  executables themselves fail closed behind the shared `Gpu_recovery.with_stall_opt_in` guard
  before opening any device: unset, empty or any value other than `OCANNL_TOOL_TEST_ALLOW_METAL_STALL=1`
  dispatches no stall (including in `metal_wait_bound_real_hang`'s `control` mode) and skips the
  device-gated claims through `Verdict` naming the hand-run command (no file in the repository sets
  the variable, and `gpu_recovery_opt_in` pins the guard without a GPU). Each gives the wait a 10 s
  budget, then polls IORegistry `recoveryCount` (up to twenty 100 ms sleeps plus queries) while an
  unreported hung kernel keeps holding the GPU until process exit, and arms
  `Gpu_recovery.arm_watchdog` at 25 s from dispatch so the whole process still ends under 40 s; a
  run-wide watchdog is no substitute. Run them only by hand when the Mac's user is present and has
  agreed (since the login session can be lost):
  `env OCANNL_BACKEND=metal OCANNL_TOOL_TEST_ALLOW_METAL_STALL=1 dune build @test/operations/manual-metal_gpu_hang_failure`
  or `env OCANNL_BACKEND=metal OCANNL_TOOL_TEST_ALLOW_METAL_STALL=1 dune build @test/operations/manual-metal_wait_bound_real_hang`
  (and ask before running `test/metal_probe`'s 120 s cells too). A person owns these real-stall
  claims by hand; `metal_reap_failure`, `wait_bound_declines` and `wait_bound_device_wedged` cover
  the same paths without a hang.

## Backend capability facts

What the scheduler, the autotuner, the schedule cache and codegen ask of a backend is its
`Backend_intf.backend_facts` (gh-ocannl-1723), never its name: where its `Grid` loops execute
(`grid_execution`: `Hardware_grid` | `Host_pool`, read through `binds_hardware_grid` /
`renders_on_host_pool`), workgroup-shared placement, the seeded untuned plan, the queued timing
policy, the contended-window retry, host-load attribution of dispersion, the dialect's
node-identifier prefix, and the extension of the routine source its `build_files/` artifact writer
appends (`source_extension`). The record literals (`cc_facts`, `cuda_facts`, `hip_facts`, `metal_facts`)
live in `device_description.ml` (which `Backend_intf` includes), not in the backend modules, because a backend whose toolkit is absent is
dune's `Lowered_backend_missing` placeholder, which must answer with the real facts (a cc box models
Metal and CUDA scheduling through them). A new backend adds a literal, binds it as its
`backend_facts`, and states every field: no literal is a `{ x with ... }` update. Reach a context's
facts with `Context.backend_facts`; a name's with `Context.backend_facts_of_name`, which parses
through `Backends.get_backend` and raises on a name it does not accept. Tests that model a GPU on a cc
box pass the literal (`Ir.Backend_intf.metal_facts`) rather than a name. Two pins:
`marker_backend_vocabulary` (every accepted name reaches its module's facts; the facts are
consistent, `Backend_intf.facts_inconsistencies`; a non-backend name is refused; the test-side
restatements in `test/config/config_reads.ml`, which links `base` alone, equal their sources --
`deprecated_aliases` the non-canonical entries of `Backends.accepted_names`, `code_extension` each
backend's `source_extension` -- and `Test_utils.Generated.extension_of_backend` looks the name up
exactly, refusing one that is no backend's; and the ratchet: every
string constant in `arrayjit/lib`, `context`, `lib` and `tensor` spelling an accepted backend name sits in a
counted, reasoned exemption) and `backend_facts` (the running backend's facts agree with its live
context and device limits; each fact varied alone moves the decision that reads it).

## Choosing a backend-query seam

The gh-ocannl-822 census sorted every production test that inferred a C-syntax capability by reading
`backend_name` as a string. Use the same three-way question for the next site: a stable backend
capability belongs on the backend's queryable codegen-capability record (like `hardware_limits`); a
rendering or scheduling decision belongs in the routine/report census that records what actually
happened; only a test of the emitted dialect itself should branch on the dialect name. Default an
unclear site to the decision census, which is stronger than predicting a decision from
configuration.

| Bin | Production test | Fact being read and chosen seam |
| --- | --- | --- |
| capability | `accum_width.ml` | Resolved bf16 accumulator width; query `codegen_capabilities.accum_prec`. |
| capability | `float_literal_forms.ml` | Whether f64 storage can reach this dialect; query `codegen_capabilities.supports_f64`. |
| capability | `hardware_warp_shuffle.ml` | CPU family uses `Backend_intf.renders_on_host_pool` of the backend's facts; resolved bf16 accumulator width uses `codegen_capabilities.accum_prec`. |
| capability | `reduction_forms.ml` | Resolved accumulator residency for each storage precision; query `codegen_capabilities.accum_prec`, after checking it against the test's independent exact-backend policy table (the table is an oracle, not a capability access path). |
| capability | `schedule_batched_mma.ml` | Whether the device advertises the uniform-bf16 tile the tensorized execution leg needs; query `Backend_intf.advertises_mma_format`, and report the leg skipped when it answers no. |
| capability | `schedule_conv_gemm.ml` | Which typed MMA formats the device advertises; derive the f32/tf32 legs with `Backend_intf.advertises_mma_format`, never an open-coded `mma_format_tiles` scan (which is easy to write with the accumulator dropped from the key). |
| capability | `schedule_contraction_nest.ml` | Same uniform-bf16 gate as `schedule_batched_mma.ml`, on the multi-axis site's tensorized leg; query `Backend_intf.advertises_mma_format`. Its intrinsic census and shared-memory token are separate checks below. |
| capability | `schedule_mma_matmul.ml` | The tf32-only leg; derive it from the advertised tf32 format via `Backend_intf.advertises_mma_format` rather than the CUDA spelling. Other sites in this file are dialect checks below. |
| capability | `schedule_pad.ml` | Whether the padded extents fit the advertised MMA tile; compare `hardware_limits.mma_tile` with the extents, then check the routine census. |
| capability | `schedule_pipelined_matmul.ml` | Whether asynchronous staging can render; query `codegen_capabilities.asynchronous_staging_copy`. Its declaration and barrier tokens remain dialect checks below. |
| capability | `test_fp8_codec_parity.ml` | Whether f64 storage can reach this dialect; query `codegen_capabilities.supports_f64`. |
| decision outcome | `autotune_fission_sketch.ml` | Whether tensorized candidates reached candidate compilation; read `Autotune.report.mma_candidates`, or its `fiss_mma_candidates` subcounter for the per-segment family, not a backend-specific seed-count floor. |
| decision outcome | `schedule_batched_mma.ml` | Whether each sampled candidate rendered a tensor-core intrinsic; read `Context.routine.mma`. |
| decision outcome | `schedule_contraction_nest.ml` | Whether each sampled tensorized contraction rendered an intrinsic; read `Context.routine.mma`. Its shared-memory token stays a dialect check below. |
| decision outcome | `compiled_workgroup_bytes.ml` | What the device compiler allocated for each kernel; read the routine's `compiled_kernels` field (gh-ocannl-1530, gh-ocannl-2515). |
| dialect identity | `hardware_axes_parity.ml` | The test pins MSL `gid`/`lid`, CUDA/HIP `blockIdx`/`threadIdx`, and C serial-loop spellings. |
| dialect identity | `hardware_workgroup_reduce.ml` | The test pins MSL `threadgroup`/`threadgroup_barrier` versus CUDA/HIP `__shared__`/`__syncthreads`. |
| dialect identity | `schedule_batch_grid.ml` | The test pins the emitted folded batch-axis register, MSL `gid.z` versus CUDA/HIP `blockIdx.z`. |
| dialect identity | `schedule_contraction_nest.ml` | The source assertion pins MSL `threadgroup` versus CUDA/HIP `__shared__`; the intrinsic decision is censused above. |
| dialect identity | `schedule_epilogue_fusion.ml` | The test pins per-dialect fragment store and fused-epilogue ordering in emitted source. |
| dialect identity | `schedule_ldmatrix_matmul.ml` | The test deliberately pins CUDA inline-PTX `ldmatrix` spellings and the non-CUDA decline form, cross-checked with the MMA census. |
| dialect identity | `schedule_mma_matmul.ml` | The remaining sites pin CUDA WMMA/PTX, HIP rocWMMA, MSL simdgroup, and their documented hardware-specific tolerances. |
| dialect identity | `schedule_pipelined_matmul.ml` | The test counts MSL versus CUDA/HIP shared-array and barrier tokens; the asynchronous-copy capability is queried above. |
| dialect identity | `schedule_register_matmul.ml` | The test pins MSL `threadgroup` versus CUDA/HIP `__shared__` declarations. |
| dialect identity | `schedule_smem_matmul.ml` | The test pins MSL shared declarations/barriers versus CUDA/HIP spellings. |
| dialect identity | `schedule_swizzle_matmul.ml` | The test pins the MSL and CUDA/HIP shared declarations and intrinsic names around swizzled tiles. |

- A backend's `C_syntax_config` binds what it inherits at `include Pure_C_config` time, and that has
  bitten three ways: emission code defined ABOVE the backend's `typ_of_prec` override captures
  Pure_C's C spelling (half renders as `HALF_T`); a module-level function whose name matches a config
  field is shadowed by the include (hence the `_setting` suffix of cc's resolvers); and
  overriding one member of a paired default (`compute_prec` without `accum_prec`) silently keeps the
  other's default pairing. Define overrides before the code that reads them, and restate both halves
  of a pair.

- `C_syntax_config` (`arrayjit/lib/c_syntax_intf.ml`) is `procs` plus `include`d parts: `Naming`,
  `Operators`, `Numerics_policy`, `Hardware`, `Simd`, `Kernel_layout`, `Mma` and `Logging`.
  Backends still implement it flat. A new hook goes into the part for its concern. The parts are
  signature-local (`module type Naming := sig ... end`). An exported module type would add
  `Emitter_frontier` origins to `codegen_text_inventory`'s rows, because the frontier walks every
  module type. Since no part has a name outside the signature, a doc comment in one part names a
  member of another as `{!C_syntax_config.member}`. A module whose result is `C_syntax_config` can
  state it directly (as `Cuda_like_config.Make` does with `C_syntax.C_syntax_config`):
  `Emitter_frontier` normalises library-aliased module-type paths (`<Lib>.<Module>.` to
  `<Lib>__<Module>.`), so the module keeps its renderer origins (gh-ocannl-2878).

- **`dispatch_apply` traps at high fork/join rates on macOS, and the defect is the platform's**
  (gh-ocannl-870). The cc backend renders pool-backed `Grid` loops with `dispatch_apply` wherever
  `cc_parallel_grid` probes to `dispatch`, which is every Apple box. Past a few million calls the
  process dies with `SIGTRAP` / `EXC_BREAKPOINT` and
  `BUG IN CLIENT OF LIBMALLOC: memory corruption of free block`, faulting inside
  `_xzm_xzone_malloc_freelist_outlined` under `_dispatch_calloc_typed` under `dispatch_apply` --
  with a generated kernel in the frame below, which is what makes it read as a codegen or buffer
  lifetime bug. It is not: `benchmarks/runners/ocannl/dispatch_apply_stress.c` reproduces the
  identical signature from a plain C loop containing no OCANNL code, 10 of 40 runs at five million
  applies of extent 6 (M4 Max, macOS 26.6.2 build 25G83, 2026-09-05).
- The exposure is the CALL RATE, not any one kernel: a `Grid` loop nested under a serial loop is one
  fork/join per outer iteration, so an autotune candidate whose parallel loop has extent 6 under a
  serial 128 pays 128 of them per launch, and the queued objective launches each candidate
  thousands of times. `test/operations/autotune_split_reduce`'s bias-gradient arm is pinned to
  `Autotune.Isolated` for exactly this reason, and `--ocannl_cc_parallel_grid=none` is the control
  that separates the platform trap from anything of OCANNL's: 5 of 10 runs trapped with `dispatch`
  rendering against 0 of 10 interleaved runs with `none`.
- Two plausible OCANNL-side causes were refuted before the platform was, and re-refuting them costs
  a suite run each. Unloading kernels is not it: with the `Gc.finalise` `Dl.dlclose` in
  `cc_compile.ml`'s `register` step disabled, 5 of 8 runs still trapped. Nor is the trapping
  kernel's indexing: under `--ocannl_output_dlls_in_build_directory=true` the cc backend keeps its
  compiled `.so` under the name the crash report prints (by default it unlinks the file once
  loaded, next bullet), so `objdump -d --disassemble-symbols=_<routine>` on that exact file shows
  what ran -- here a guarded `p[chunk] += 1.0f` over six cells of a six-cell buffer. Reach for that
  disassembly rather than for the `build_files/` source, whose same-named copy is overwritten by the
  next candidate; the kept library is not, since its name carries the pid and the run id.
- A cc compilation leaves nothing in the system temp directory on any path, success and compiler
  rejection included (gh-ocannl-1197, `test/operations/cc_temp_ownership`): its temporary source,
  log and library are removed, and what a setting asks for is kept in `build_files/<exe>/`
  instead. Library output (`output_dlls_in_build_directory`) and debug files
  (`output_debug_files_in_build_directory`) alike keep the library there, as
  `<kernel>_pid<P>_n<nonce>_run<N>.so` (`Utils.kept_library_file`, gh-ocannl-1247, gh-ocannl-1335);
  under debug files the compiler reads a private copy of the source under the same name with `.c`
  (`Utils.owned_artifact_file`), removed once the library loads and kept on any failure as the
  source the report names -- the informational `build_files/<exe>/<kernel>.c` can be rewritten
  mid-compile by a concurrent same-named kernel. The pid, because concurrent processes of one
  executable share that directory -- the OS id (`Utils.os_process_id`), never `Unix.getpid`, which
  on Windows answers a process-local handle -- and the per-process random nonce because an OS id is
  not unique across PID namespaces. The kernel name in such a name, and in the temporary source's,
  is cut within `Utils.library_kernel_name_limit` bytes at a character boundary and suffixed with a
  digest of the whole name, so two long names sharing their opening bytes stay apart
  (`Utils.library_kernel_name`): a routine name has no length limit, a file-name component does,
  and clang names its own temporaries after the source. Tests list kept libraries with
  `Test_utils.Generated.kept_libraries` (`test/operations/cc_kept_library`). The library is unlinked right after `dlopen`: the kernel
  runs from the mapping, which POSIX keeps alive past the unlink. Windows refuses to delete a
  mapped DLL, so a failed removal is retried after the finalizer's `dlclose`, never before it. OCaml
  runs no finalisers at exit and the OpenMP arm never unloads, so on Windows only routines
  collected mid-run (autotune candidates, mostly) get their library removed; the libraries of
  routines alive at exit, and of every OpenMP kernel, stay past exit. So a temporary library's name
  records its owner too, `ocannl_cc_<kernel>_pid<P>_n<nonce>_run_id_<N>_<random>` (the marker
  keeps another program's same-shaped file in the shared directory out of the sweep)
  (`Utils.temp_library_prefix`/
  `parse_temp_library_name`), and `Utils.temp_library_file` (called by `c_compile_and_load` for
  owned temporary libraries, ungated) sweeps the temp directory once per process before its first
  temporary-library allocation -- rather than while `Utils` initializes (gh-ocannl-2710), so
  read-only tools and runs that never allocate a temporary library neither scan nor delete there --
  removing libraries whose owner is gone, with
  the same liveness test that spares the kept libraries, once they are older than
  `Utils.temp_library_sweep_min_age` (gh-ocannl-1268, `test/operations/cc_temp_library_sweep`,
  whose end-to-end leg is gated to Windows). The age guard is what makes an ungated sweep of a
  SHARED directory safe: liveness answers only within this PID namespace, and a container's
  process may even report this process's own id (two PID-1 entrypoints), but a library is at risk
  only between its link and its `dlopen`. Unlinking a
  still-mapped library frees its name, and a loader answers a `dlopen` of a path it has mapped with that mapping without reading the file, which is why every library path
  carries the process-unique run id: drop it and a later `temp_file` landing on the freed name runs
  the earlier kernel. Only a FAILED removal is retried (a path already gone counts as removed),
  because a freed name may already belong to another process. Profilers and crash symbolication
  that read a kernel's `.so` after the process (`perf report`, macOS crash reports) need
  `output_dlls_in_build_directory=true` too.
- Shared source and IR artifacts under `build_files/<exe>/` go through `Utils.routine_artifact_path`
  (and `Utils.routine_artifact_name` for basenames), directly or via `Utils.output_to_build_file`,
  `Utils.open_build_file` and `Test_utils.Generated` (gh-ocannl-1307, gh-ocannl-2549). Each takes
  the routine name, optional suffix (`.part0`, `.tu0`, `-unoptimized`, `-debug`) and extension
  separately so `Utils.routine_artifact_stem` always bounds the routine name before suffixes attach,
  giving the directory room under Windows' MAX_PATH. cc's runtime debug log uses
  `debug-<runner>-<stem>.log`. NVRTC and HIPRTC receive `Utils.routine_artifact_name` as their
  program name so diagnostic and line-table filenames match the saved source. Pass the full routine
  name (and optional `~suffix`) to `Generated` and look inside the source for the full symbol. The
  checkout and directory prefix spend part of the path budget.
- The startup cleanup of `build_files/<exe>/` and `log_files/<exe>/` runs once per process and tree,
  at its first write there (gh-ocannl-2570; `artifacts_tree_gate` in `arrayjit/lib/artifacts.ml`, inside
  `build_files_dir`/`build_file`/`log_files_dir`/`diagn_log_file` and every writer built on them),
  never while `Utils` initializes: a read-only lookup computes its path with
  `Utils.routine_artifact_lookup`/`log_file_lookup` and touches neither tree, with no argv
  allowlist. Its settings are still read at initialization (startup settings `state_config`
  refuses; the eager-config census needs the reads there). It cannot tell a running sibling's
  ownerless artifacts (debug sources, logs) from a finished run's, so it asks a lock
  (gh-ocannl-1335): a process takes a SHARED `Unix.lockf` on `<base>/<exe>.ocannl-lock` the first
  time it names a path to write there (`Utils.build_file`, `Utils.diagn_log_file`; the debug
  runtime only when first asked for, cc's routine log only for a kernel that logs), for its
  lifetime -- one per lock file's absolute path, so a process that changes directory holds each
  directory's -- and a process about to write there first tries it EXCLUSIVELY without waiting. Held means a sibling runs, and the cleanup then removes NOTHING: it
  cannot tell the sibling's ownerless artifacts from a finished run's, and not even a gone-looking
  owner-named one is safe, since the lock reaches across PID namespaces where liveness
  (`Utils.process_alive`) does not; the stale ones go at the next cleanup that finds no sibling.
  Without a sibling, the kept libraries of a RUNNING process (`Utils.parse_kept_library_name`; a
  source copy is never read for an owner, since a routine may be NAMED owner-shaped) still stay, and the root is emptied, never
  removed, since a sibling may hold a path inside it it has yet to write. A lock dies with its
  process, which is why it is not a marker file. Two traps: POSIX drops all of a process's locks on
  a file when ANY descriptor of it closes, so nothing else may open the lock file (it sits beside
  the subdirectory, out of every listing; under the flat layout the cleanup skips it by its
  suffix, and it is created 0666 so every account sharing the directory can lock it -- one that
  cannot open it for writing reads it as held); and two dune rules running ONE executable share its subdirectory and so sweep each
  other, which `cc_kept_library`'s rules serialize with a dune lock. POSIX does not carry record
  locks into a forked child, so the table of held locks is keyed by OS pid too and a child
  re-takes them; that, and holding each directory's lock across `chdir`, are pinned by
  `test/operations/artifacts_lock_lifecycle` (gh-ocannl-1462), which observes every lock from a
  separate process (record locks never conflict within one). A compile that clears an earlier one's
  files (`Batch_compile`, through `Utils.remove_build_files`; ahrefs/ocannl#2639) removes them only
  while it holds this lock exclusively: it converts the shared lock on the descriptor that holds it,
  without waiting, and back. When it cannot, for any reason, it removes nothing, so on a file system
  without locks the stale files stay until the next startup cleanup. The lock protects the processes
  that hold it and no others: a process that writes although it could not take the lock (another
  account's lock file under a strict umask) can lose its files to either cleanup. On Windows, where
  the conversion is expected to be refused even without a sibling (untested), a compile removes them
  without the lock. A long-running holder blocks every
  later cleanup: `force_clean_up_artifacts_on_startup=true` empties a held directory anyway and
  names a holder pid on stderr (`fcntl(F_GETLK)`, `Utils.lock_holder_pid`: one of possibly several
  shared holders; unknown on Windows). It overrides the lock's gate only: the lock file stays
  (unlinking it would let later processes lock different inodes) and so do a running owner's
  owner-named artifacts.
- A debug-artifact writer holds no descriptor past its write: the per-path lock above is the only
  descriptor `build_files/` keeps. `Utils.output_to_build_file` used to open its channel at the
  call and never close it, three descriptors (`-unoptimized.ll`, `.ll`, `.cd`) per lowered routine,
  so a long test died with `Too many open files` -- first reported at `Artifacts_lock.path`'s
  `getcwd`, which is merely the next descriptor asked for -- under macOS's 256 default in a
  non-interactive ssh shell (gh-ocannl-1784). It now truncates at the call and appends per print,
  closing each time; `test/operations/build_file_descriptors` pins it by counting `/dev/fd` across
  compiles, with a leaking negative control. Suspect a leak first by `lsof -p` over a run: a
  growing column of open-for-write artifact files names the writer.

- A failed cc kernel compile blames the generated code only after a trivial kernel compiles under
  the same command, flags and link flags (gh-ocannl-1350, `Cc_compile.toolchain_fault`,
  `test/operations/cc_toolchain_attribution`). When it does not, the failure is a
  `Backend_rejected` at `Schedule_outcome.toolchain_stage` with severity `Configuration`:
  uncontainable, since a toolchain that compiles nothing rejects every candidate alike, and
  rendered as `Utils.User_error`, never with `C_syntax.codegen_bug_claim`, and
  `C_syntax.attribute_routine_name_failure` passes it through untouched (a configuration-wide
  `-Werror` echoes the routine's declaration, which would otherwise read as a name collision). It names the setting
  whose flag fails on its own (`Cc_toolchain.kernel_compiler_flag_settings` pairs each flag with its
  setting), the compiler command when even the bare command fails, and every flag setting when
  only their combination does. Probing rather than matching compiler stderr keeps it independent of
  the compiler's wording; it runs only on a failure, once per process per configuration.

- Every pool-parallel CPU `Grid` launch, top-level or repeated, requires at least
  `cc_grid_min_updates` (default 16,384) estimated scalar updates per native dispatch
  (`C_syntax.grid_update_count`; repeated launches since gh-ocannl-933, top-level ones since
  gh-ocannl-1564, where `narrow_gebp_bench`'s `packmma_par` at n <= 32 lost 10x to serial on rog).
  The estimate multiplies only the Grid and its body extents, includes scalar `Local_scope` work,
  charges a `Tile_mma` its MACs over `Cost_model.tile_mma_macs_per_update` (16: it renders as a
  vector micro-kernel; MACs at par let a 2 x 16x32x32 launch through), and saturates before
  overflow; enclosing serial iterations cannot amortize their own fork/joins. The floor is fixed
  across machines (emitted code must not depend on the pool), is applied after safety checks, and
  does not claim all larger regions are profitable. Default-schedule Grids already carry
  `cpu_schedule_min_parallel` (16,384) parallel iterations, so the floor bites on hand-built and
  tuned schedules and the tuner's `min_parallel:1` presets. It is read per compile: a test that pins
  which Grid loops CAN render on the pool (eligibility, binding legality, fine-grained stress)
  states `cc_grid_min_updates=0` for its compiles (`cpu_parallel`'s `top_six_nofloor`,
  `cpu_scratch_matmul_grid`, `schedule_pack_mma_matmul`); `grid_launch_floor` pins the floor itself.

- **Whether a Grid loop ran on the pool is a field of the routine: `Context.routine.grid`**
  (gh-ocannl-1668). A declined pool-parallel Grid renders a correct serial loop, so neither the
  values nor (without `schedule_log_declines`) anything else said so: `narrow_gebp_bench`'s
  `packmma_par` at n=512 was timed slower than serial `packmma` under its parallel label because
  its per-chunk tiles were over `cc_grid_private_bytes_cap` (staging#1457). `collect_parallel_grid`
  records every outermost Grid loop of two or more iterations as `Grid_pool { private_bytes }` or
  `Grid_serial why` (`Grid_private_over_cap { private_bytes; cap }`, `Grid_below_min_updates`, the
  sharing/privatization rules, an offset range), bracketed by `C_syntax.with_compile_census` inside
  `Context.compile` beside the mma census. `pool = false` means no entry was recorded: no pool
  backend, one chunk, or `debug_log_from_routines`; on a GPU a Grid is a hardware grid. The cap is
  checked once, on the whole per-chunk footprint (every privatized local, the C fragment included),
  so the bytes are deterministic. `grid_summary_string` is the bench line (`narrow_gebp_bench` and
  `schedule_bench` print it beside the mma label; `narrow_gebp_bench` warns when `packmma_par`
  rendered serially). `tile_mma_declines` (cap, both sides) and `grid_launch_floor` (floor) pin it.

- `C_syntax.render_ctx` owns the state of one emission, including volatility observers, zero seeds,
  thread-binding analysis and codegen-minted accumulator scopes (gh-ocannl-769). `create_render_ctx`
  requires an optimized procedure; body-only `compile_main` callers pass that context explicitly.
  The loop strategies are siblings of `pp_ll`; `derive_kparams` preserves alias-candidate restrictions
  independently of emission. Census brackets are domain-local and additive within one domain.
  `arrayjit/test/test_render_context.ml` injects nested compilation and an emission exception;
  its shared-zero-state negative control demonstrates the old lost-rezero failure.

- `Cuda_like_config.Make` owns the CUDA/HIP scalar operator table (gh-ocannl-770); its live
  `Cuda` and `Hip` descriptors retain bf16 arithmetic/ReLU, approximate-tanh and fp8 narrowing
  differences. Vendor conversion overloads, accumulator residency and MMA hooks remain local.
  `C_syntax.Compile_driver` owns naming, binding order and source assembly; Metal retains the
  rendering until link time, while cc/CUDA/HIP compile once per batch. The cached compile is
  `Batch_compile`'s on every backend: the artifact names, the `.part<k>` sources, the keys, the
  census and failure attribution, with each backend's differences in one `conventions` record
  (ahrefs/ocannl#2666, row H4). With debug files on, every compile of a name clears the `.part<k>`
  views an earlier one left, an all-hit compile too, which therefore takes the compile lock
  (ahrefs/ocannl#2639), but only while it holds the directory's lock exclusively (the startup
  cleanup's lock, above); cc's owner-named `.part<k>_pid…` copies and libraries stay.
  `test_backend_compile_driver` and `batch_compile_artifacts` pin every field with a fake compiler.
  A change to one of these is made there, once.
- Conditional vendor headers and builtin selection share `C_syntax.Source_tokens` (gh-ocannl-770).
  Qualified markers match across whitespace/comments, while longer identifiers and quoted literals
  cannot activate a header. Direct CUDA/HIP compiler seams prepare headers idempotently too, so
  the HIP compile-failure probe still exercises the production options and exception constructor.
- Every `hipEventRecord` costs one `Signal 0x... time stamps may be invalid.` on the C runtime's
  stderr wherever ROCr was built with assertions on — the Ubuntu 26.04 `libhsa-runtime64`
  7.1.0+dfsg-0ubuntu9 is (it imports `__assert_fail`, so ROCr's `debug_print` is live), and the
  whole native-Linux fleet shares that build. ROCclr's `hip::EventMarker` sets
  `profilingInfo_.enabled_ = true` for every event marker however the event was created, so
  `hipEventDisableTiming` does NOT avoid it: ROCr then reads back dispatch timestamps the hardware
  never wrote for a barrier packet and reports the zero pair. Nothing in `hip_backend.ml` or
  `Delimited_event` can avoid it and no runtime switch reaches it — `GPU_FORCE_QUEUE_PROFILING=0`
  and `AMD_DIRECT_DISPATCH=0` change nothing, `=1` makes it worse — which is why the answer lives
  at the stream seam instead (`Utils.c_stderr_detached`, gh-ocannl-1031). A 30-line pure-HIP
  program reproduces it in one line per recorded event, with none when no event is recorded; reach
  for that shape before suspecting OCANNL's event discipline. It is an APU symptom: on gfx1151
  (minix) one autotuning test prints 268,172 (Dune kept ~2,000 of them), while the discrete card on tuf, with the identical
  package, writes valid timestamps and prints none. Detaching kept it out of goldens but not off the
  run log, where Dune truncates a long action output from the middle and the test's own SKIPPED
  lines went with it, so since gh-ocannl-1370 the HIP backend, when `get_device` opens a device (before its stream), also forces
  `Utils.c_stderr_noise_collapsed` (`collapse_foreign_stderr_noise`, default true): the C stream
  becomes a cookie stream (`fopencookie`/`funopen`) over the same descriptor that writes the first
  such line, one note, and a count from an exit-time destructor, and writes every other byte
  through at once. The destructor runs from `_dl_fini`, after every `atexit` handler including the
  stream teardown below, which is when ROCclr prints most of them, but before the shared libraries'
  own destructors: a line printed there is written through, uncounted. `fileno(stderr)` reads -1 once it
  is installed, and a cookie stream cannot be wide-oriented, so an already wide-oriented C stderr
  is left alone; an `fclose(stderr)` reports the count at the close (the close callback), so the
  destructor never touches a freed FILE. Only the HIP backend installs it, and only on opening a
  device, so a process that probed HIP and fell back keeps its C stream.
- The two swaps above meet ROCclr's own copy of the C `stderr`: it copies `stderr` into its log
  stream when `libamdhip64` loads, and its exit handler `fclose`s that copy if `stderr` has changed
  since. Linked, the library loaded before `main` and copied glibc's static stream. hipjit 0.3.0.1
  loads it at first use, so it copied the detached stream and then freed it at exit, after the
  noise collapse had replaced it while OCANNL still used it. The result was glibc's `corrupted
  double-linked list` in a later destructor (libnuma's) in about a fifth of hip runs, worse under
  load. hipjit 0.3.0.2 and later (arrayjit pins 0.3.0.3) load the HIP libraries while
  `stdout`/`stderr` are glibc's own streams. Any other library that copies `stderr` at load and is
  loaded after either swap has the same exposure.
- `Warning: Resource leak detected by SharedSignalPool, 77 Signals leaked.` on a hip run exit is
  the per-device HIP stream never being destroyed, not leaked events: the same pure-HIP probe
  reports exactly 77 whatever the iteration count when it skips `hipStreamDestroy`, and a count
  equal to the number of undestroyed events when it skips `hipEventDestroy` instead. OCANNL shows
  the fixed 77, so its `Delimited_event` release discipline holds and the gap was process-exit
  teardown (`Gc.finalise finalize_device` does not run at exit, and would not destroy the stream if
  it did). Since gh-ocannl-1036 `hip_backend.ml` registers, at module initialization (so every
  handler a program registers runs before it), an `at_exit` that destroys each device's stream
  through `Utils.bounded_exit_teardown`: it polls every device's `H.Stream.is_ready` under ONE
  shared bound of `exit_stream_teardown_timeout` seconds and calls `H.Stream.destroy` (which
  synchronizes unboundedly) only once idle, so hung devices cannot hold the process. `at_exit`
  runs on an uncaught exception too, which is why the bound, not an exit-status test, does that
  job. A reappearing 77 means the teardown was skipped: `0` in the config, or a busy stream at exit
  (stderr says `still busy`). An instantiated graph that outlives the process brings it back too
  (`seeded_default` on minix printed it with `gpu_graph_capture` on and not off, gh-ocannl-1370),
  so the same teardown first destroys the `hipGraphExec`s graph-captured routines still cache
  (gh-ocannl-1445, backend-memory.md) **and** any instantiated `hipGraphExec` whose `graph_cache`
  was already garbage-collected while the exec itself survived on the heap (gh-ocannl-3073). That
  gap made 77-signal warnings reappear whenever a routine was dropped before `Context.sync` (e.g.
  `Train.forward_once`): `H.Graph.launch` retains the exec in `stream.args_lifetimes`, so a GC can
  collect `graph_cache` and clear its weak entry from `graph_caches` while promoting the exec to
  the major heap, where it sits unfinalized through process exit because OCaml does not run GC
  finalizers at exit. Each HIP `dev` therefore also tracks instantiated `H.Graph.exec` values
  directly in `dev.graph_execs` (`Backend_impl.Weak_registry.t`): because `hipjit` attaches
  `Gc.finalise exec_destroy` to each exec, OCaml keeps it reachable in the finalizer queue until
  its finalizer runs, so the weak entry cannot clear before `hipGraphExecDestroy` has run, and exit
  teardown destroys every remaining live exec before `H.Stream.destroy` (`H.Graph.exec_destroy` is
  idempotent for execs already destroyed by `destroy_graphs` or eviction). CUDA has the same teardown since gh-ocannl-1048 (cudajit
  0.9.0's idempotent `Stream.destroy`): graphs, then the stream, per device under the one bound,
  and only once every stream is torn down are registered host arrays unregistered. Its driver
  reports nothing when a stream outlives the process, so `test/operations/exit_stream_teardown`
  reads the teardown's own outcomes through the test-only `Utils.exit_teardown_observer` on both
  backends, beside hip's leak-report claims.

- A rank-zero packed uniform draw consumes lane zero of its full random block and stores it at
  flat offset zero, the same prefix as a singleton draw (gh-ocannl-2153). `Set_from_vec`'s indices
  can therefore be empty; its store and routine logging share the element-offset renderer.
  `uniform_rank_zero` executes the compose that closes an unconstrained draw to rank zero and
  compares materialized and virtual draws against `uniform1`'s first lane.
