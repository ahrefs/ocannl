# Precision, narrow formats and CPU SIMD

The storage-vs-compute seam, the software codecs, accumulator widths, and vector codegen quality.

Part of the agent notes; the [index](../agent-notes.md) carries the scope discipline and the other
files.

## Narrow formats and conversion oracles

- `check_half_prec_constants_cutoff` (`Ops.exceeds_fp16_cutoff`, enforced from
  `Low_level.simplify_llc.check_constant` during lowering, hence backend-independently) is a
  HEADROOM policy, not a representability check: its default 2^14 sits far below fp16's 65504 max
  finite, so a constant it rejects may be perfectly representable. Read "too big for FP16" twice
  before believing it names an overflow — the one message covered two opposite defects at once
  (gh-ocannl-547/548), and fixing either alone just moves the failure to the other. Reduction
  identities are out of scope by construction (`Ops.neutral_elem`: `Max` → `-inf`, `Min` → `+inf`),
  exempted via `Float.is_finite`: they are sentinels arithmetic consumes, exactly representable, and
  every backend converts them per IEEE (`__float2half` / `__double2half` / a `(half)` cast). Attention
  masks fill with `Nn_blocks.default_mask_fill` = `-inf` (per-call `?mask_fill` for the one case that
  needs finite: a mask that can cover a whole row, where `-inf - -inf` would give NaN) rather than a
  large finite magic number, so the fill needs no per-precision tuning. The check reads each
  constant at the precision its slot EVALUATES it at (the simplifier's `~eval` discipline,
  gh-ocannl-1788), and refuses only when that and the written node's storage are both narrow
  (gh-ocannl-2112): index bounds — `Stage`'s `Where (idx < extent, load, 0)` edge guard and the other
  `Where`-form fringe guards — compare at `Ops.index_prec ()`, so a half panel past 2^14 cells is not refused.
  Do not test the annotation instead: `mk_binop` annotates a value `Constant` as `single` whatever
  slot it sits in, so an annotation reading would exempt every half-node value constant.
- `Low_level.operand_eval_precisions` owns the direct scalar operand slot rule (gh-ocannl-2130),
  shared by simplification, the constant check/rounding walk, and rendering (debug values included).
  It takes the enclosing evaluation precision, an `Ops.op`, and operand annotations in order;
  backend compute widening stays in `C_syntax`, with `Round_read` exact. A uniform conversion
  evaluates its block at uint4x32, so RNG operands under a half store never meet the fp16 check at
  half; `rng_operand_precision` pins this and the simplifier's handling of a stale packed annotation
  over a `Where` condition.
- The `bf16_ops`/`half_ops` convention of picking inputs that are exactly representable in the
  reduced precision, so printed numbers stay backend-uniform, does NOT extend to transcendental
  results: no choice of inputs makes an `exp` output exactly representable, and backend libm
  implementations disagree in the last mantissa bit (HIP's `exp` gives `2.1215e-1` where cc, metal
  and cuda give `2.1228e-1` — one ulp at 2^-13, found only by running `half_softmax` on real ROCm
  hardware). A reduced-precision golden containing `exp`/`log`/`tanh` output must therefore print
  coarsely enough to sit above an ulp and carry its numeric content in a tolerance comparison against
  a double-precision reference computed in the test, not in the printed digits.

- Metal has no fp8 *type* either, but fp8 works: e5m2 stores as a byte and computes in f32 through
  the `Builtins_metal` software codec, i.e. Metal takes gh-ocannl-517's storage/compute seam for
  that one format (`compute_prec`), the way `cc` takes it for every narrow float. The codec is
  bit-identical to `builtins.c`'s for all 2^32 floats and all 256 codes — verified exhaustively
  off-tree, which is how a hand-written float codec should be checked, not by sampling — and it is
  written in integer/bitcast form on purpose: Metal compiles with fast math by default, under which
  the infinity and NaN branches of a float-arithmetic codec are not reliable. fp8 rounding is portable
  too, but only because ours was changed to theirs — see the next entry.
- fp8 (e5m2) NARROWING is one rounding everywhere, and getting there meant changing ours, not
  theirs (gh-ocannl-646). A float-to-e5m2 conversion decides four things, and the software codec
  (`builtins.c`, `Builtins_cc`, `Builtins_metal` — and, through `Ops.single_to_fp8`, the HOST side
  of every backend) decided all four differently from `__nv_fp8_e5m2` / `__hip_fp8_e5m2`: ties away
  from zero instead of to even, subnormals flushed instead of rounded into (so code `0x01` was
  unreachable by narrowing), the sign of a zero dropped, and finite overflow going to infinity
  instead of saturating to 57344. Since the host side is backend-independent, CUDA and HIP each had
  a host-vs-device split inside one tensor. The codec now does what both vendors do. They disagree
  with each other on exactly two inputs — an already-infinite input (CUDA saturates, HIP keeps it
  infinite) and the sign of a NaN (CUDA drops it) — so those are asserted only up to what all four
  agree on.
  Two reusable lessons from how this was settled. Verify a codec against the HARDWARE, not the
  vendor docs: a kernel sweeping all 2^32 float bit patterns against a candidate runs in seconds on
  either GPU box, and that is what turned "I believe both use RNE" into an exact difference set.
  And when both sides of a parity check run the same code — cc and Metal narrow on the host and on
  the device through this one codec — the check is vacuous by construction, so
  `test_fp8_codec_parity` also pins a GOLDEN of the narrowed values, which is what those two
  backends can actually fail.
- A test that means to exercise a NARROWING conversion has to pin the source precision, or it
  exercises nothing. Two separate mechanisms make the conversion disappear, and both were hit
  writing `test_fp8_codec_parity`. Precision inference flows the destination's precision BACKWARDS
  into the source, so `dst:fp8 =: src` lowers to a byte copy between two fp8 buffers with the
  narrowing having happened on the host when the source was filled — pass `~top_down_prec:false` AND
  `Tnode.update_prec src single`. That pair works only for a SMALL `TDSL.ndarray` source: above
  `limit_constant_fill_size` (default 16 values) the source is data-backed, its array minted at
  `Tensor.default_value_prec` (`default_prec`, single by default), so its precision is already
  `Specified` and `update_prec src double` raises "already set to single". For a large source at any
  precision other than that default, build it with `NTDSL.init ~l ~prec ~o ~f ()`: the data is
  created at `prec`, the node is `Specified` at creation and top-down inference cannot override it,
  with or without `~top_down_prec:false` (checked: a 64-cell `~prec:double` source emits `dst[i] =
  double_to_fp8(src[i])` over a `double *` source). And a virtualized source inlines its cells as
  literals, at which point the conversion is a constant expression the BACKEND COMPILER folds on the
  host, so a device-side defect cannot show — request `Materialize` for the source. Both failure
  modes look identical from the outside: the test passes on every backend, which is what one wants
  to see. The only reliable checks are to read the emitted kernel (`dst[i] = single_to_fp8(src[i])`,
  source declared `float *`) and to run the mutation — with HIP's guard forced off the leg must
  FAIL, and it did not until both mechanisms were closed.
- Narrowing f64 to fp8 must not go through f32 (gh-ocannl-648). Rounding twice moves a double
  that sits just off an f32 tie ONTO that tie, and the second rounding then breaks it by a rule the
  first has already made wrong — so `single_to_fp8((float)x)` disagreed with the GPU fp8 types,
  which convert straight from the double. Not a tie-rule question and not new: under the old
  tie-away rule the same seam disagreed on the mirror inputs (`x-eps` instead of `x+eps`).
  `Ops.double_to_fp8` is the one-step codec, used by the C backends' `Double_prec` arm and by the
  host side — where it matters most, since an OCaml float IS a double, so every host-side fp8 write
  was double-rounding. Verified against `__nv_fp8_e5m2` over 17.2 billion finite doubles (all 2^32
  top-halves crossed with four low-half patterns, ties included) and against the f32 codec over all
  2^32 f32-exact doubles. Metal needs none of it: its `double` is `float`.
- **Narrowing f64 to half or bf16 rounds once too** (gh-ocannl-2075), on the host, cc and HIP as
  CUDA's `__double2half` and `__nv_bfloat16` double constructor always did. cc and HIP used to cast
  to `float` first, and so did the host: the bf16 stub took a `float`, and OCaml's own
  `Bigarray.float16` store narrows through f32 (writing `1 + 2^-11 + 2^-40` reads back 1, not
  `0x1.004p+0`), so a CUDA tensor read differently depending on whether the host or a kernel
  wrote it. The codecs (`double_to_half`, `double_to_bfloat16`; HIP's `ocannl_double_to_half` /
  `ocannl_double_to_bfloat16`) are round-to-ODD into f32 (`double_to_single_round_odd`: truncate,
  then set the last bit if anything was dropped) followed by the existing f32 RNE codecs. That
  composition is exact RNE whenever the intermediate keeps at least two more bits than the target
  and a grid at least four times finer everywhere the target reaches, subnormals included (Boldo
  and Melquiond); f32 does for both, and a double past FLT_MAX lands on FLT_MAX-odd, above both
  overflow midpoints. CUDA's own software `__double2bfloat16` is the same construction, which is
  what makes it the cheap choice over a second hand-written rounding per format. The round-to-odd
  step is ONE template (`Builtins_cc.double_to_single_round_odd_builtin`) rendered in the C and
  CUDA-like dialects, in integer form because HIP's fast math makes a float comparison or NaN test
  unreliable. The host writes through `Ops.round_to_half` (the correctly rounded half as the exact
  double it is, which OCaml's float16 store then keeps unchanged) and `Ops.double_to_bfloat16`.
  Metal has no f64 at all (double storage is refused), so the question does not arise there.
  Evidence: `f64_narrowing_parity` executes a cast of a materialized f64 source over every code
  boundary (each midpoint, its f64 neighbours, the overflow threshold, both signs) on the selected
  backend and the host's two writers, against a midpoint oracle written in the test; at the
  pre-fix tree CUDA already passed its device claims and cc and HIP failed them, which is what
  settled that CUDA is one step. The `half_codec_exhaustive` / `bf16_codec_exhaustive` sweeps add
  17.2e9 doubles each (every top half, crossed with low halves that straddle the f32 rounding bit)
  against the same oracle, ~15 s each on 8 domains. A NaN is held only to NaN-ness across
  backends.
- Integer sources narrow to bf16 in one rounding too (gh-ocannl-2147). cc and HIP route up to
  32-bit integers through exact f64, and 64-bit integers through the shared
  `Builtins_cc.integer_bfloat16_builtins` bit codec: f64 itself loses one-integer offsets from
  bf16 midpoints above 2^53. `integer_bf16_narrowing` assembles those offsets on the device from
  materialized exact inputs, checks both midpoint parities and signs across every affected
  exponent, and keeps half overflow and fp8 saturation as separate rows.
- ROCm's fp8 narrowing is broken for tiny magnitudes and the HIP backend guards it
  UNCONDITIONALLY (gh-ocannl-647). `(__hip_fp8_e5m2)(float)` returns up to 2^-14 where the answer
  is a signed zero, for magnitudes around 4e-25 to 3.3e-24 — an out-of-range shift in
  `hip/amd_detail/amd_hip_fp8.h`'s `cast_to_f8` (`exponent_diff` reaches 85 for f32; both
  `mantissa >>= exponent_diff` and the `midpoint` mask shift a 64-bit value by ≥ 64, and the shift
  is taken mod 64). **The mod-64 is visible in the data**: the defect recurs with PERIOD 64 in the
  input's binary exponent, four adjacent exponents at a time. Exhaustive gfx1151 sweeps, ROCm
  7.14.60850, now reproducible in a minute with `tools/fp8_soak.exe --arm=hip --spelling=raw`:
  67108862 of 2^32 float patterns wrong, confined to f32 exponent fields 46–49 (2^-81..2^-77 —
  the only member of the family an f32 can represent); over 17.2e9 doubles, 503316450 wrong on 60
  exponent fields, which are fifteen groups of four spaced exactly 64 apart, from 2^-81..2^-77 down
  to 2^-977..2^-973. The "478 more from the double path, the f32-subnormal magnitudes ~4.5e-44 to
  1.8e-43" recorded here before gh-ocannl-757 was the SECOND member seen through an f32-exact-double
  sweep, not a separate phenomenon. The one-line invariant: a magnitude 2^m is affected iff
  `m <= -78 && (-78 - m) mod 64 < 4`. It reproduces on the HOST too (the header's
  software path is what any arch without `HIP_FP8_CVT_FAST_PATH` uses, i.e. everything but
  gfx942/950/1200/1201/1250 — the soak asks the compiled kernel for that macro and prints it, so a
  run on one of those five says which side it swept). CUDA is correct there, and so is our software
  codec. So HIP's ONLY
  float-to-fp8 spelling is `ocannl_single_to_fp8_uniform` / `ocannl_double_to_fp8_uniform`, which
  pre-round everything below half the smallest subnormal to a signed zero — exact, since those
  magnitudes round to zero anyway: the same sweeps report 0 disagreements guarded, on both the f32
  and the f64 entry point. Reported
  upstream at https://github.com/ROCm/rocm-systems/issues/10591 (with a verified two-line clamp),
  which is the guard's removal trigger; there is no ROCm-version predicate because no released
  version is known correct. **The removal check is in the repository**: `tools/fp8_soak.exe
  --arm=hip --spelling=raw` prints the disagreement count descriptively, and that count reaching 0
  is what says a ROCm release has fixed it and the two helpers plus the `fp8_from_prec_fn` funnel
  can go. Its two claims are localization, not agreement — every disagreement is one the guard
  closes (|x| < 2^-17), and all of them sit in the residue class above — so the tool passes on
  affected hardware instead of failing by design, and both claims stay true, vacuously, afterwards. The guard covers both narrowing sites — the conversions AND the
  operator bridges, which narrow an f32 result back to fp8 — through one funnel
  (`fp8_from_prec_fn`); guarding only the conversions was the first version, and a review caught
  it. The fp8 destination arm also precedes HIP's generic bf16 source cast (gh-ocannl-2297).
  Widening bf16 to f32 is exact, so it can feed the f32 helper without double rounding.
  The offline `test_cuda_like_config` pins that widening inside the guarded helper call, even
  when a device's raw cast would produce the same values.
  `test_fp8_codec_parity` checks the same broken exponent window from materialized bf16 inputs of
  both signs, comparing the zero sign as well as the magnitude. The guard was opt-in under
  `prefer_backend_uniformity` first, and that flag no
  longer has an fp8 clause (nor a `/fp8-guard` component in HIP's `codegen_tag`): a
  twenty-order-of-magnitude silent error is not a uniformity preference.
- **Both those sweeps are now in the repository** (gh-ocannl-657), because every defect the three
  bullets above name lived in the tails — the negative-NaN sign, the NaN payload, the subnormal
  boundary, the tie-to-even carry, ROCm's four broken exponents — and sampling would have shipped
  all of them. Two programs, split by what they need:
  - `dune build @test/operations/slow-fp8_codec_exhaustive` — no GPU, ~8 s wall (8 domains, ~38 s
    of single-core work). `single_to_fp8` over all 2^32 f32 bit patterns and `double_to_fp8` over
    17.2e9 doubles (every top half crossed with four low halves, the mantissa's midpoint bit among
    them) against a rounding ORACLE; `double_to_fp8` against `single_to_fp8` over all 2^32 f32-exact
    doubles; `fp8_to_single` over all 256 codes. The oracle is not a second codec — it is the
    format's decode table plus "a code owns the interval between the midpoints to its neighbours,
    ties to the even code", which makes correct rounding a LOCAL property and therefore cheap enough
    to evaluate 21 billion times. Saturation is the one asymmetry: code 0x7B has no upper midpoint.
  - `dune exec tools/fp8_soak.exe` (`--arm=cuda|hip`, `--sweep=f32|f64|both`,
    `--spelling=default|raw|guarded|both`, `--arch=device|backend`) — needs the hardware,
    and answers the one question the CPU half cannot: whether the codec still agrees with the vendor
    type a kernel casts to. The host side is the shipped object code (`builtins.c`, reached from
    `fp8_soak_stubs.c` by `extern`, not transcribed); the device side is `(__nv_fp8_e5m2)x` exactly
    as `Cuda_backend.convert_precision` emits it. RTX 5070 Ti Laptop, CUDA 13.3, 2026-08-23: 6.1 s
    for the f32 sweep (2^32 inputs), 29.5 s for the f64 sweep (17.2e9 inputs), zero disagreements on
    every FINITE input of either — which is the claim, together with a non-vacuity one, that the
    sweep drove the vendor conversion onto all 248 signed finite codes. Radeon 8060S (gfx1151),
    ROCm 7.14.60850, 2026-08-23: 7.5 s and 32 s for the same two sweeps, zero disagreements on every
    finite input of either **with the default spelling**, which on HIP is the guarded one — see the
    next bullet.
- **`--arch` decides what the CUDA soak is measuring**, and the default is not the backend's
  setting. `cuda_fp8.hpp` guards its conversions with `#if __CUDA_ARCH__ >= 890`: at or above sm_89
  the cast is the hardware `cvt` instruction, below it the header's own software emulation. The
  repo's arch policy (`Ir.Cuda_mma.gpu_arch_options`) is MARKER-driven — a source with no
  tensor-core markers gets no `--gpu-architecture` at all, so nvrtc's default target applies:
  measured as `__CUDA_ARCH__ = 750` under CUDA 13.3, hence the software path. That is the honest
  answer to "does the codec agree with what the backend emits" (`--arch=backend`), but it is not the
  hardware check gh-ocannl-646's lesson asks for, so the default is `--arch=device`, this GPU's own
  capability. **The two agree bit-for-bit** on all 21.5e9 inputs on compute_120 / CUDA 13.3, NaN and
  infinity classes included — worth knowing, and not something to assume of the next toolkit.
  Which path a run swept is never inferred from the options passed: a `ocannl_report_arch` kernel
  hands back its own `__CUDA_ARCH__`, and that value is printed in the header AND carried in every
  claim's label ("… via the hardware cvt (__CUDA_ARCH__ = 1200)"). That matters below sm_89, where
  `--arch=device` asks honestly for the device's own architecture and still gets the software
  conversion: the run says so rather than reading as a hardware check (Codex P2, round 4). For the
  same reason **the device's capability is not the kernel's compile target on CUDA and must not be
  labelled as one**: under `--arch=backend` a compute-12.0 box compiles for 7.5, so the run header
  derives `target` from the kernel's own `__CUDA_ARCH__` and reports the device's capability
  separately, as `device capability`. HIP is the case where the two coincide — hiprtc given no
  `--offload-arch` compiles for the current default device — and that is stated where it is relied
  on rather than left as an assumption (gh-ocannl-758).
- The soak's NON-finite disagreements are permanent, and it prints them rather than hiding them.
  `±inf` narrows to 0x7B/0xFB under CUDA (saturating) where our codec keeps 0x7C/0xFC: 2 inputs in
  each sweep. A NaN f32 narrows to 0x7F whatever its sign, so 8388607 of the 16777214 NaN patterns
  — exactly the negative ones — disagree with our sign-keeping codec. A NaN f64 is the surprise:
  `(__nv_fp8_e5m2)` of a NaN DOUBLE answers 0x7E/0x7F/0xFE/0xFF, keeping the sign and letting two
  payload bits through, which the float path does not; 4194302 of the 8388606 swept disagree, the
  0x7E/0xFE half. All of them are NaNs on both sides, and the vendor's own two entry points
  disagreeing with each other is why `test_fp8_codec_parity` asserts only NaN-ness there.
- **WHICH SPELLING the soak sweeps is a question only ROCm makes interesting** (gh-ocannl-757).
  CUDA has one narrowing, the bare `(__nv_fp8_e5m2)x` the backend emits. HIP has two, because its
  bare cast is broken (above) and every OCANNL narrowing there goes through a guarded helper. So the
  DEFAULT is what the backend actually emits — guarded on HIP, the cast elsewhere — and that run is
  a pass/fail gate on every box, expecting 0. `--spelling=raw` is the opt-in probe, and it claims
  localization rather than agreement for the reason above. The guarded kernels do not transcribe the
  helpers: they take the source text from `Hip_backend.fp8_guard_source ()`, i.e. from
  `Builtins_hip`, which raises if either helper is renamed — the same discipline as the host side
  reaching `builtins.c` by `extern`. Nothing else in the suite sweeps the guard exhaustively.
- Adding a vendor to the soak is a module of its `ARM` signature, a `vendor` record beside it, and
  one `select` clause in `tools/dune` — not a second program, which is how the CUDA and HIP sweeps
  drifted apart the first time. The HIP arm (`tools/fp8_soak_hip.hipjit.ml`) was written on the CUDA
  box, where the `select` resolves to the stub, and first compiled on a ROCm box a wave later
  (gh-ocannl-757): **every name in it resolved unchanged**, which is the mechanical-mirror
  discipline paying off — what it needed was the things a mirror cannot know, the backend's own
  hiprtc include options (`Hip_backend.hip_include_options`, lifted out of `Impl` exactly as
  `cuda_include_options` was) and a kernel that reports `HIP_FP8_CVT_FAST_PATH` so a run says which
  side of the header's compile-time split it swept.
- **A file behind a dune `select` is compiled only on a box that has the library it selects for**,
  so every edit to one made elsewhere is blind — `@check` on a laptop compiles the `.missing` stub
  and says nothing about the arm. Two fp8-soak arms shipped through a green CI having only ever been
  parsed before this was addressed (gh-ocannl-758). The rule that keeps the exposure small is that
  **an arm holds its vendor kernel source, its compile/load/launch/copy calls, and data extractors,
  and nothing else**: the vendor's name and C type, its narrowing spellings and their labels, the
  probe and header wording, the thresholds that say what a reported macro MEANS, and every claim
  label live in `fp8_soak.ml`, which every box compiles — as the per-vendor `vendor` records beside
  the `ARM` signature. A change to how the soak behaves then never edits an arm, and the `.missing`
  stubs mirror no vendor knowledge at all (`built = false` is what the selection reads; nothing else
  in a stub is reachable, because an unbuilt arm is refused before it is asked anything). The same
  shape applies to any future `select`-gated file.
- **Each arm records where it last really compiled** — `last_compiled`: box, date, and the PR whose
  evidence says so, a PR rather than a sha because the commit a session verifies does not survive
  the rebase before merge — and the run header prints it beside the arm's source path, so an editor
  on another box knows whether they are editing blind and a sweep's output is also the record that
  the file still compiles somewhere.
  Update it when you compile the arm on a box that has its vendor library, which is also the moment
  to run the sweep: `opam exec -- dune build tools/fp8_soak.exe` then
  `./_build/default/tools/fp8_soak.exe --sweep=f32` (add `--spelling=both` on HIP) takes about ten
  seconds on either GPU box and exercises every path an arm has. `dune build @check` alone proves
  the arm compiles but never calls it.
## Storage and compute precision
- A tensor node's precision is its **storage** precision; the precision its arithmetic runs at is a
  separate thing, `C_syntax_config.compute_prec` (gh-ocannl-517). They coincide on the GPU backends
  for the formats those have as types (native `__nv_bfloat16` / MSL `bfloat`/`half`, and the 16-bit
  tensor-core shapes that consume them), and diverge on `cc`, where every narrow-float operator was
  a widen/op/narrow round-trip
  anyway: there the narrow floats compute in f32 (`Ir.Numerics.narrow_compute_f32`, on by default),
  so a load widens once and a store narrows once, and an assignment's intermediates keep f32
  mantissa. The rule when touching `c_syntax.ml`: a **declaration**, a kernel parameter or a buffer
  element type takes the storage precision; a **rendered expression** takes `comp_prec` of it. Two
  exceptions are load-bearing. The RNG lane conversions (`uint4x32_to_<prec>_uniform*`) pick both
  their result type and which random bits they consume from the precision they render at — the
  fp8 generator returns its storage byte, not an f32 value narrowed — so they stay at storage precision, and the
  scope-locals they write are excluded by a whole-proc scan (`rng_scope_local_uids`), because a
  `Declare_local` carries no value to test. And a `Set` whose value contains no operator renders at
  storage precision, so a copy loop stays a copy instead of a round-trip through f32.
- **An operand's precision annotation under a homogeneous operator is never semantics**
  (gh-ocannl-1709): the operator evaluates every operand at its own result precision (the
  destination node's, a local's, a `Where` condition's or a guard's annotation), whatever the
  `scalar_arg` says. `Low_level.optimize` refuses, on the way in, an annotation that is neither
  that precision nor the operand's own (`scalar_precision`, what `mk_binop`/`apply_op` and the
  assignments lowering write, so an f32 sum of bf16 loads annotated bf16 is fine), naming the
  destination, both precisions and the remedy: to compute at another precision, store to a node or
  local of that precision. In hand-built IR, `Ll_builders`' `add`/`mul`/`binop` and `where_` arms
  are `single` and the `cmp` family is index precision: under a non-`single` store use the
  own-precision builders (`binop_own`, `add_own`, `mul_own`, `where_own`, all `apply_op`), which
  every store accepts. `if_` reads its condition at the condition's own precision, so it takes a
  `cmp`-built guard as `if_idx` does; `if_at single` (an explicit guard precision) over
  `lt (embed s) (ic 5)` is refused (the comparison evaluates at the guard's `single`, and the
  `Constant`'s index-precision annotation is neither that nor its own `single`). To compare at
  `single` (a `single` flag local), use `cmp_at single` (gh-ocannl-1741).
  `test/operations/ll_builder_precisions` pins each builder under `single`, `half` and `bfloat16`
  stores. `C_syntax.compile_proc` repeats the check on the way out (gh-ocannl-1739), so a
  as-written routine, which skips `optimize`, meets it there. The optimizer's own rewrites leave
  stale annotations (a widening scope over a load collapsed into its reader leaves the scope's
  precision on the load; constant folding; the elided operands), so `post_virtualization_pipeline`
  ends in `describe_operand_precisions`, which rewrites each
  annotation the gate would refuse to the slot's precision: sound only there, because the entry gate
  already refused every builder's request. `Schedule.apply` re-describes a schedule's result
  (`Privatize`'s widened tile evaluates at `acc_prec`; its trailing simplify collapses scopes too)
  only when the program it started from passes the check, so a prelowered routine's own requests
  still reach the gate. A load's request reaches it too: `simplify_llc` keeps every leaf's
  annotation (gh-ocannl-1788). It used to re-annotate a load at its storage precision, which erased
  such a request before the gate, and in a heterogeneous slot (a `Where` condition, a guard) changed
  the precision the renderer evaluates the load at.
- The builders kept their defaults after a 425-alias cc trial of `binop_own` and `where_own`
  (gh-ocannl-1741). `access_fold`'s structural visit of discarded operands lost an `Arg2` operand.
  `ll_builder_precisions`'s two refusal claims for single annotations on narrow binop loads and
  `Where` arms failed because both forms became accepted. Zero generated-text and value goldens moved.
- **Byte RNG expressions return unsigned bytes before storage** (gh-ocannl-2136): every
  scalar and lane helper, on every backend and through the host stub, returns byte storage's
  unsigned type. Packed vectors may keep `int8x16_t` bit containers. A signed scalar return
  preserves a store's bits yet changes a nested comparison: the all-ones byte compares below
  100 as -1 instead of above it as 255. `byte_uniform_unsigned` executes both direct forms
  against a packed unsigned store, with all-ones and zero words forcing both comparison
  branches, and exhausts all 256 host byte values.
- **Which bits an RNG conversion consumes is fixed per precision, and it is the same on every
  backend** (gh-ocannl-951). The scalar `uint4x32_to_{bfloat16,half}_uniform` take the single draw
  of the key's first 32 bits (`uint32_to_single_uniform`) and narrow it; the `_vec`/`_lane` forms
  consume 16 bits per lane. cc's scalar half was the one exception (the low 16 bits, matching its
  lane form), so a half model seeded through `uniform1` started from different values on cc than on
  the GPUs and no cc-vs-GPU parity test could seed through it.
- **A narrow draw truncates toward zero, never rounds** (gh-ocannl-1434): every half and bf16
  form, on every table, goes through one word helper (`uint32_to_{half,bfloat16}_uniform`; a
  packed lane moves its 16 bits to the top of the word) that clears the f32 draw's mantissa bits
  the narrow type lacks, then converts. The masked value is representable, so the vendor's
  conversion is exact whatever its rounding mode — that, not matching rounding, is what keeps the
  backends bitwise-equal — and the largest draw is the format's greatest value below 1. Rounding to
  nearest returned exactly 1.0 for one half draw in 4096 and one bf16 draw in 512. Do not "fix"
  the small downward bias (under 2^-12 for half) by rounding: `u < 1` is the contract consumers
  (`u < p` masks, `log (1 - u)`) rely on. `cuda_like_builtins_emulation` checks every form of the
  C, CUDA and HIP tables against an independent floor oracle (the host codec's round-to-nearest,
  stepped down) over every 16-bit lane value and a sampled set of words; `narrow_uniform_bound`
  executes the scalar, packed and lane forms on the selected backend from the all-ones key.
- **fp8 draws in [0, 1) like the rest** (gh-ocannl-1486): it used to return the key's raw bits as
  an e5m2 pattern (negatives, magnitudes to 57344, Inf, NaN). `uint32_to_fp8_uniform` is the f32
  draw truncated to e5m2, built in integers and bit casts so no rounding mode or Metal fast math
  reaches it: from 2^-14 up the f32 bits' `(bits >> 21) - 448` (exponent rebiased 127 -> 15, top
  two mantissa bits); below, words under 2^18, the subnormal code `x >> 16`. The largest draw is
  0.875; a packed lane draws from one byte moved to the word's top, so its draws are multiples of
  2^-8 (coarse, but those are the bits a lane has). A raw-bits generator, if anyone needs one,
  belongs under its own name. `test_uniform_odd_sizes` claims the executed fp8 stream in [0, 1)
  and not one repeated value.
- `reduction_forms` prints the f32, bf16 and f16 draws of one fixed key on stdout — exact by
  construction, so they are golden lines — and claims each narrow draw is the f32 draw truncated,
  and that the host stubs over `builtins.c`
  (`Ops.uint4x32_to_*_uniform`) draw the same number, which checks the compiled host and kernel
  consumers even though they now share their C definition table (gh-ocannl-656). The shared
  scalar function returns `HALF_T`; the OCaml stub extracts `HALF_TO_UINT16` bits explicitly.
  Assigning its native `_Float16` result numerically to `uint16_t` would truncate every draw
  in [0, 1) to 0.
- Convert-on-load/store is what makes the `Vectorized` renderings reachable for 16-bit nodes: the
  lane count comes from the **compute** vector, so the narrow side is a half-width vector, and the
  conversion happens at the memory boundary rather than per lane inside the body (per-lane
  conversion would give the traffic win straight back). Bitwise parity with the serial remainder
  loop is by construction — every fallback arm calls the same scalar conversion the serial path
  does — and `test/operations/narrow_storage_compute.ml` asserts it with `=`, not a tolerance.
- **The emulated fp16 converters are dead code on every fleet box, so they are checked directly**
  (gh-ocannl-985). `float_to_half_emulated` / `half_to_float_emulated` sit behind
  `#if !HAS_NATIVE_FLOAT16`, and every compiler the fleet runs defines `__FLT16_MAX__`, so neither
  cc kernels nor the host stubs ever reach them; the shared-builtins probe's `-U__FLT16_MAX__` leg
  is the only per-PR path in, on a curated narrowing corpus — which is what let gh-ocannl-981's
  flushed interval (all of (2^-25, 2^-24), 2 × (2^23 − 1) f32 patterns) through.
  `dune build @test/operations/slow-half_codec_exhaustive` (~1.3 s of sweep, 8 domains) narrows
  all 2^32 f32 patterns against the same kind of midpoint oracle as the fp8 sweep — with infinity
  in the ordering as the code after 0x7BFF, so the overflow threshold is the tie at 65520, not a
  saturation — and bit-for-bit against the native `_Float16` cast where the compiler has one (NaNs
  up to payload), and widens all 65536 codes against the format's exact values. The C it compiles
  is the table's own text: `gen_codec_header` emits the converters' dependency closure from the
  `arrayjit.builtins_cc` table with only `HAS_NATIVE_FLOAT16` forced to 0. Reintroducing the
  gh-ocannl-981 cutoff (`total_shift >= 24`) fails it with exactly 16 777 214 misroundings and as
  many native disagreements. Emulated widening returns a POSITIVE NaN for a negative NaN code, as
  `fp8_to_single` does; the sweep asks only for "a NaN" there, matching the fp8 contract.
- **bf16 narrowing is live on every box, and its rounding add must not see a NaN** (gh-ocannl-1069).
  `single_to_bfloat16` (host stubs, every cc kernel, lane-wise in the vector narrowing bridge) rounded
  with the bit-add `f32 + 0x7FFF + lsb`, which carried 131072 NaNs out of the class (low-half payload
  truncated to ±inf, an all-ones top payload carried into the sign: ±0). Both spellings now quiet and
  truncate a NaN first, `(bits >> 16) | 0x0040` — what clang's `__bf16` cast gives on AArch64, bit
  for bit. `@test/operations/slow-bf16_codec_exhaustive` sweeps all 2^32 inputs with the pre-fix
  arithmetic as negative control (exactly 131072 escapes, identical elsewhere — hence no digest bump:
  `numerics_tag` fingerprints the policy). GPU backends narrow through vendor code only. A sweep's
  "agrees with the native cast up to NaN payload" must require BOTH sides NaN, or NaN-to-inf passes.
- **fp16 is the one narrow format a CPU can compute in natively** (gh-ocannl-516), and whether it
  can is a C-preprocessor fact the OCaml renderer cannot see. `cc` probes the configured compiler
  once per process and reports three states — no `_Float16`, `_Float16` with arithmetic *promoted*
  to float (correct, no lane-count win: x86 without AVX512-FP16), and genuinely native
  (ARMv8.2-FP16, AVX512-FP16) — surfacing the last as `hardware_limits.native_fp16_arithmetic`.
  `Ir.Numerics.fp16_arithmetic = Fp16_narrow` (config `true`; the policy is TERNARY since
  gh-ocannl-680 — see the dedicated bullet below — and the narrow request is not the default,
  because it trades mantissa for throughput, unlike `narrow_compute_f32`) then makes
  `compute_prec` leave `Half_prec` alone, so `vec_ext_typ` mints a `HALF_T` vector and the lane
  count doubles. The middle state is why the probe is not a boolean: seeding and the cost model
  must not expect a lane-count win where only the type exists.
- **A half expression can evaluate wider than its C type** (gh-ocannl-2137), but cc's
  `FLOAT_TO_HALF` at every half operator removes that excess precision even without a local.
  `cc_half_excess_precision` probes the configured compiler under the kernel flags with contraction
  off: `(1 + 2^-11) - 1` classifies its evaluation method, then half inputs
  `a = b = 1 + 2^-10`, `c = -(1 + 2^-9)` distinguish the raw expression's one rounding (2^-20)
  from a kept half local's two (0). Method-gated claims cover native and excess evaluation; the
  executed narrow-compute cc expression must give 0 under either. GCC may omit
  `__FLT16_EVAL_METHOD__`; the executed probe, not that macro's absence, decides the leg.
- The fp16 FMA is where parity nearly breaks: `fmaf` on `_Float16` operands promotes to float and
  rounds **twice**, while `__builtin_elementwise_fma` on an fp16 vector rounds once. The scalar
  rendering and the vector rendering's per-lane fallback therefore both go through one builtin
  macro, `OCANNL_HALF_FMA`, defined by the same `#if` — so both configurations agree by
  construction rather than by inspection. Any new fp16 op admitted to the vector path needs the
  same treatment.
- The dedicated half SIMD FMA case in `reduction_forms` (gh-ocannl-2457) sizes its extent from
  the configured vector width and puts two cancelling products one grid step apart. A small
  contribution in another lane survives when the update precedes the fold and rounds away when a
  fused scalar-tail update follows the fold.
  The 64-term RNG case can spend all its terms seeding chains, and its folded results can agree
  under both rounding orders even where an update runs.
- **Under the default `cc_backend_fp_contract=auto`, an f16 value depends on the kernel's shape on
  a native-fp16 x86 host** (gh-ocannl-1679): there `FLOAT_TO_HALF` is a no-op cast, so gcc's own
  `-ffp-contract=fast` fuses the IR's rounded product into its add (`vfmadd231sh`) wherever it
  stays scalar, and keeps two roundings wherever the vectorizer took the products (gcc 13 packed
  two rows of `reduction_forms`' unrolled RNG nest and fused the third). Only the AVX512-FP16 CI
  runners show it; clang with `OCANNL_CC_BACKEND_FP_CONTRACT=fast` reproduces it on a Mac. A test
  comparing two kernel shapes bitwise pins that key `off` in-process (`reduction_forms`,
  `fp_licence_values`).
- **gcc's x86 tunings decline to contract a loop-carried accumulation** (gh-ocannl-1682): every
  `-mtune` a Zen or a recent Intel core selects sets `avoid-fma-max-bits`, so under gcc's own
  default `-ffp-contract=fast` the serial matmul loop's `acc = acc + a * b` stayed `vmulps`/`vaddps`
  (two roundings), while the register tile's explicit FMA rounds once; clang has no such heuristic
  and fuses both. Packed `rounds:0` seeds therefore matched the serial loop on a Mac and missed it
  by an ulp on rog and minix, and `transformer_names`' samples moved with whichever seed won the
  timing. `Cc_toolchain.fp_contract_flag` now adds `--param=avoid-fma-max-bits=0` (probed: clang
  rejects it under `-Werror`) to every contraction mode but `off`, so contraction follows the
  expression alone, as under clang (the parameter is in the codegen tag, so gcc boxes re-key).
  `schedule_pad` pins packed = serial bitwise on non-dyadic operands for every packing shape. Under
  `cc_backend_fp_contract=off` the tile renders its update unfused, as the serial loop computes it
  (gh-ocannl-1457, the `Tensorize` bullet below), so the two agree there too:
  `runtest-schedule_pad-contract_off` reruns the claim under that pin. Only `on` with a gcc before
  14, or a target without an FMA, still splits them (nothing contracts the serial loop while the
  tile fuses): a bitwise claim there needs `fp_contract=true`.
- **A bitwise claim on cc is held to the compilers and hosts the fleet lacks** (gh-ocannl-1696).
  Only `cc_backend_fp_contract=off` means the same thing to every compiler: gcc before 14 treats
  `-ffp-contract=on` as `off` in C, `auto` and `fast` contract by kernel shape (the two entries
  above), and only the AVX512-FP16 CI runners compute f16 natively -- no fleet box has
  `avx512_fp16`, so a native-fp16 VALUE claim is checked on CI alone. `test/operations/fp_contract_pin_scan`
  lists every test source whose string literals claim bitwise equality or whose recognised Verdict
  argument reaches an Int32/Int64 bit comparator and a `Context.get_values` or `Ll_test.execute`
  read (gh-ocannl-1851); the claim forms reuse the Verdict population model checked against
  `Verdict.Claims` exports. Local helper arguments from fully applied calls propagate to a fixpoint, including recursion; the shared callback table
  carries collection dependencies into tuple parameters (gh-ocannl-2230). Function identities and
  parameter rebinding use `Lexical_scope`; unknown external callers add no evidence.
  Its header owns the closed forms and dependency-summary boundary. Numeric `Float.equal` alone is outside
  that extension. Each subject is either pinned
  in-process before the first compile, by `Unix.putenv "OCANNL_CC_BACKEND_FP_CONTRACT" "off"` or by
  a top-level `Utils.state_config ~key:"cc_backend_fp_contract" ~data:"off"` (gh-ocannl-2354), or
  carrying one marker comment `cc-fp-contract` + colon + `<kind> -- <reason>`, the kinds a closed
  vocabulary the scan's golden prints (`exact-operands`, `no-contraction`, `same-shape`, `gated`,
  `not-cc`, `not-executed`). A new bitwise claim comparing two kernel shapes on inexact operands
  pins; a marker is for a claim contraction cannot reach, and says why. Under `off` a packed tile
  and its fallback round as the serial loop does (gh-ocannl-1457), so a pinned claim between them
  needs nothing more; under `on` with an old gcc it needs the IR licence too, or a runtime gate
  (`schedule_pad`'s, kind `gated`). The census and a
  test's executed values against CI's gcc 13.3 are checked locally with
  `tools/ci-compiler-test.sh --toolchain <dir>` (build-and-test.md, *What CI actually covers*).
- **`-march=native` is the wrong flag on ARM and was silently downgrading every CPU kernel.** Apple
  clang accepts it on arm64 and targets a *lower* baseline than passing nothing: 22
  `__ARM_FEATURE_*` macros against 26 with no flag and 33 with `-mcpu=native`, losing
  `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` among them — so a machine with native 16-bit arithmetic
  probed as one without. `cc_backend_arch_flags` now defaults to `auto`, which asks the target
  which family it is in and probes that family's spelling (`-mcpu=native` on ARM, `-march=native`
  on x86 — where `-mcpu=` is merely an alias for `-mtune=` and would not select the ISA at all).
- The register-tiled `Tile_mma` rendering is on the same seam (gh-ocannl-575): gates, lane count
  and the C-tile registers follow `comp_prec`, operands bridge at the memory boundary
  (`vec_bridge` identity = the old memcpys, so f32 emission is unchanged), and the accumulator
  narrows ONCE per cell after the whole k extent. Since gh-ocannl-639 the serial fallback narrows
  once per nest too (below), so narrow-storage parity vs the fallback no longer needs narrow-exact
  inputs when the reduction scopes coincide. Packing `Stage`s
  take `tile_prec` (exact widenings only) to fold the widening into the pack; seeding resolves the
  same `Numerics.cpu_compute_prec` the emission uses — change either side only through that
  helper, or "timed is not tensorized" returns for narrow sites.
- **A float-valued subexpression at an integer compute precision is computed in float and
  converted once** (gh-ocannl-1785): at the store or scope holding it, or at an operand of `Mod`,
  the one operator whose integer spelling takes integers only. That is C's usual arithmetic
  conversions made explicit in the shared renderer (`C_syntax`'s `integer_op`), so every backend
  computes what cc's `sin()`/`fmin()` always did. The classification is `Ops.unop_integer_valuation`
  and its siblings: a real-valued operator (`Exp` ... `Sqrt`, `Recip`, `Recip_sqrt`,
  `Tanh_approx`) computes at `int_math_prec`, which is `double` where the backend has f64 and
  `single` on Metal. An operator that follows its operands computes there when one of them is
  float-valued. A comparison or `Not` compares there and yields an integer truth. `Where`'s
  condition keeps its own type. `FMA` and `ToPowOf` stay refused at integer precisions, identically
  on every backend. The integer tables therefore never meet a float operand, so CUDA's ambiguous
  `min(uchar, float)` and cc's `%` over a double are gone. Integer `Recip`, refused on cc, integer
  division on CUDA/HIP int32 and float division on Metal, is float division everywhere.
  `Low_level.float_valued` is the one reader over trees: the simplifier keeps an integer scope
  holding a float-valued value (collapsed, it would skip its rounding), keeps a float scope read in
  an integer slot unless it is an exactly widening load (collapsed, its operands would convert
  first), and folds neither a real-valued operator nor a non-integral constant at an integer
  evaluation precision. The rule was chosen over rounding at every integer operator's operand,
  which would have overturned the C-promotion values gh-ocannl-1731 pinned on four backends. The
  executed cases and the virtualized/materialized parity legs live in `op_table_compile`. Integer
  promotion is kept within one setter's expression; across a node, a scope that could wrap is not
  collapsed (gh-ocannl-1884, virtualization-and-inlining.md).
- **`interval_of` bounds what the renderer computes, not what a store keeps** (gh-ocannl-1957).
  A leaf converts to the evaluation precision, so it keeps `Interval.at_prec`. An operator does
  not: at byte and uint16 its result goes through `at_prec` at `Ops.operator_prec`, `int32`, and a
  float-valued operator at any integer precision is `top`. Wrapped to storage width, a comparison
  folded against C: `Cmple(a + b, 255)` to 1, `Cmplt(a - b, 0)` and `Cmplt(Sin(a), 0)` to 0, where
  the kernel with the same literal held in a node compares 300, -155 and -0.76. `try_interval_fold`
  evaluates at the slot's `eval`, not the annotation, since a homogeneous slot renders its operands
  there. A one-hot comparison over an index float-valued at an integer annotation is no gather: no
  precision re-evaluates that index as written for the guards and the dynamic index
  (`match_one_hot_cmpeq`). The reach is IR with an operator under a
  comparison, which `Assignments` never emits: a nested `%cd` expression gets a node, so `(a + b) <=
  255.` reads a kept byte scope and is rightly 1 at 300, since the node holds 44.
  `test/operations/integer_promotion_folds` runs each shape against the same literal in a node.
- **A constant fold makes a leaf, and a leaf has less room than an operator** (gh-ocannl-2018). An
  operator at byte or uint16 computes in `int` and unsigned arithmetic wraps, but a `Constant`
  converts from double straight to its slot's precision, which C leaves undefined out of range: the
  store vanished, leaving the prefill, on cc and Metal, with `Cmplt(Neg 3, 0)` at uint32 also
  wrongly 1. So at an integer `eval` every constant arm of `simplify_llc` fires only where
  `Ops.integer_leaf_holds` does, and otherwise the operator stays and the renderer computes it. No
  wrapped constant could replace it: `Min(Add(200, 100), 250)` is 250 at byte, not 44. That covers
  the `Binop` and `Unop` folds, a fixed index (which converts from an integer, modularly, until it
  folds), and the constants `fp_algebra_step` mints, whose `Sub(0, x)` to `Mul(-1, x)` was the route
  from `%op`: `0. - a` over an unsigned node. An integer `Div` also needs exact divisibility: a
  double quotient can round onto the next integer. An out-of-range literal as written is refused
  (next bullet), and signed overflow stays C's. `integer_promotion_folds` runs each shape as written
  and with its literals in nodes, and pins a structural claim on `simplify_llc`, since what a
  compiler does with an undefined conversion is no oracle.
- **A literal an integer slot cannot hold is refused at lowering, judged at the slot's precision**
  (gh-ocannl-2085). `simplify_llc`'s tail walk raises `Low_level.Unrepresentable_integer_constant
  { tn; scope; prec; value }` for a `Constant` whose rendering precision is a scalar integer one and
  which is not `Ops.integer_constant_converts`: finite, with its truncation toward zero in range (so
  byte `255.75` and unsigned `-0.75` pass; 2^63 and 2^64 do not). It runs on every call, whatever
  `check_half_prec_constants_cutoff` says, and before `hosted_constant_inits_to_link_time`, which
  would otherwise move a constant store to a host fill. The precision is the one `C_syntax`
  renders the constant at, not the destination's: a statement's value at its destination's
  storage, homogeneous operands and `Where` arms at the enclosing slot, a `Where` condition, a
  heterogeneous or `Round_read` operand, an `If` condition and a dynamic index at their own
  annotation. Folding leaves a bare `If` or `Where` condition that would fail this check for
  the closing walk (gh-ocannl-3098). An `If` condition has no destination (`tn = None`) and
  no fp16 cutoff. Integer arithmetic over an out-of-range operand may still fold when its
  result fits, as may a comparison inside a guard. So a float `300.` compared inside
  a byte store passes, and a float-annotated `300.` in a byte `Add` does not. `tn` is the
  statement's destination, through inlined scopes; `scope` is the innermost scope, which at byte
  and uint16 is the inlined literal's own node (a promoted integer scope does not collapse). User
  routes it closes: a literal in `%op`, `where … Nn_blocks.default_mask_fill` at an integer
  precision (it read 0 in the masked cell on cc). `Constant_bits` and fixed indices convert from
  integers, defined in C, so are not judged. The slot-precision threading is the fp16 check's
  (gh-ocannl-2112), shared by the one walk; the integer check runs first, so a byte constant past
  the fp16 cutoff gets the typed refusal. A uint4x32 operand (Threefry, the uniform-lane conversions)
  is evaluated at its own uint4x32 annotation, as `loop_scalar` does, and uint4x32 is no scalar
  integer precision, so it is never judged. `test/operations/integer_constant_range` compiles the
  refused cases without running them (an undefined conversion is no oracle, and on Metal one
  stalled a kernel) and runs the accepted endpoints on every backend. Unary `~-` no longer reaches
  this check (gh-ocannl-2143): it uses the existing `Neg` primitive, so unsigned tensors wrap just
  like `0. - a`, without an out-of-range `-1.` constant. `integer_constant_range` executes zero,
  small values and upper-range values at every unsigned precision. Floating negation and its
  gradient use the same primitive.
- **Host float writes obey the device constant range rule** (gh-ocannl-2144).
  `Ndarray.Unrepresentable_integer_value { prec; value }` refuses a nonfinite or out-of-range
  scalar integer input at point writes, bulk writes, fills and padding initialization. Boundary
  values use `Ops.integer_constant_converts`; an in-range fast path keeps bulk writes allocation
  free. Fractions truncate toward zero, so unsigned `-0.75` and byte `255.75` remain valid.
  A bulk write can have written preceding cells when a later value is refused; surplus values
  that are not written are not checked. Packed uint4x32 and floating formats retain their codecs.
  `ndarray_flat_writer` pins refusals, endpoints and allocation without a device backend.

- **Same-storage integer host relayouts preserve raw bits** (gh-ocannl-2199).
  `Context.to_host`'s padded recompute blits typed contiguous interior runs with `Ndarray.apply2`, keeping
  the fresh buffer's committed fringe. `Parallel.shard_along` and `gather` copy typed logical
  slices; mixed storage precisions refuse. Float-valued reads retain their float contract.
  Hoisted `Schedule.Stage` permits integer panels only without rounding at the source precision:
  `exact_widening` admits only narrow-float widenings, and `hoisted_read_rounding` only f32 to half.
  `integer_host_relayout` pins raw int64/uint64 edge bits through all three paths.

- **An integer table arm is integer-TYPED, in its operands' common type** (gh-ocannl-1883). cc's
  integer `Max`/`Min`/`Relu`/`Satur01` were `fmax`/`fmin` calls, `Trunc` a `truncf` and `Not` a
  `? 1.0 : 0.0`; CUDA's and HIP's `Relu`/`Satur01`/`Trunc`/`Not`, and Metal's `Trunc`, `Satur01`
  and `Satur01_gate`, were float-typed too. The values were integral, but `Mod(Max(a, b), c)` did
  not compile, an int64 `Max` above 2^53 and an int32 `Trunc` above 2^24 rounded, and
  `Not(a) / b` divided in float. Now `Max`/`Min` and the two clamps go through one rule spelled
  three ways, a comparison under C's usual arithmetic conversions typed its common type:
  `Builtins_cc`'s `OCANNL_MAX`/`OCANNL_MIN` (a statement expression over `__auto_type`, so each
  operand is spelled and evaluated once), and the `ocannl_max`/`ocannl_min` templates of
  `Builtins_cuda`, `Builtins_hip` and `Builtins_metal`. Integer `Trunc` is its operand and integer
  `Not` a `== 0` truth. `op_table_compile`'s `Under_mod` family compiles every homogeneous arm on
  both sides of `Mod`, which rejects a float-typed operand at each integer precision. Executed
  cases for `Max`, `Min`, `Relu`, `Satur01`, `Trunc` and `Not` scale a non-exact quotient before
  the integer store to distinguish integer and floating division on either side of `Div`.
  `integer_promotion_folds` executes the integer `Satur01_gate` boundary
  (gh-ocannl-1647).
- **A `Max`/`Min` neutral element is the slot's extreme at an integer precision** (gh-ocannl-2081).
  `Ops.neutral_elem` stays the operator's and answers infinities: shape inference reads it before
  any precision is settled, and a non-finite answer is what clamps a padded window, which is also
  why no padding ever carries one (gh-504). The value a kernel stores is `Ops.neutral_elem_at`
  (`Low_level.neutral_scalar`), at the initialization, the clamp's `Where` and `Split_reduce`'s
  partials: `(unsigned char)(-INFINITY)` is undefined, and clang dropped the whole accumulation over
  it, so the cell kept its contents, `debug_fill_fresh_outputs`' `0xA5` under `test/config` (the
  165 of the report). An upper bound of 2^31-1 or more goes as `Constant_bits`: Metal has no `double`
  to read `2147483647.0` at, 2^63-1 and 2^64-1 have none anywhere, and `Interval` reads the bits as
  `top`, so nothing folds through them. `prefix_scan` needs none of this: its state is float only.
  `integer_minmax_neutral` reads every route off the raw buffer at each integer precision.
- **A plain conversion out of `uint4x32` is refused on every backend** (gh-ocannl-1785), with one
  message, `Ops.no_plain_uint4x32_conversion`, from every `convert_precision`. Metal used to read
  it as the uniform conversion and CUDA/HIP as lane 0's bits. Random bits reach a scalar through
  the uniform operators only, `Uint4x32_to_prec_uniform_lane` naming the lane.
- Scalar arithmetic typing and its scope-collapse requirements are owned by
  [virtualization-and-inlining.md](virtualization-and-inlining.md), the gh-ocannl-1958 entry.
- **Do not recommend `BENCH_PRECISION=bf16` mixed precision on HIP gfx11 yet** (gh-ocannl-2328).
  The untuned `gpt2_mini_train` step costs about 2x f32's on minix (gfx1151, unified memory:
  1.93x untraced; 2.0-2.1x in an exclusive kprof window, 14.9 against 30.2-30.9 ms) and 2.4-2.5x
  on tuf (gfx1102, discrete; shared box). In a kprof join (`gh1133_cells.sh`, `TREATMENTS="keep mixbf16keep"`) the
  extra time is device time, and it comes from two causes:
  - The backward GEMMs: +14.3 of +15.0 ms in-step on minix, +21.8 of +24.7 on tuf. They are 66
    kernels with f32's own grids and blocks, each 4.3-4.7x slower. The weight- and input-gradient
    nests are lowered reduction-outer (`for b, s, i, j: g[i,j] += ...`), so the serial rendering
    localizes nothing. `Schedule.Privatize` keeps the register tile at storage precision to match
    it, so 61 kernels accumulate in `__hip_bfloat16 t_tile__n<id>_acc_grad_*[16]`, every step a
    bridged bf16 op that rounds. That goes against `bf16_arithmetic=auto`'s f32 accumulators on HIP.
    Forward GEMMs, whose reduction loops are innermost, get f32 tiles and run 23% faster than f32.
  - The token embedding: the cast twin `__float2bfloat16(wte[...])` sits between the one-hot and
    the table, so the gather and scatter are not recognized. The forward gather becomes a dense
    1024-term dot (1.07 against 0.017 ms), and the backward scatter fused with the SGD step takes
    2.04 against 0.30 ms.
## Accumulator localization and legality
- **A reduction accumulator's WIDTH is policy and its RESIDENCY is unconditional; its narrowing
  POINTS are schedule** (gh-ocannl-639, gh-ocannl-693). The plain serial fallback of an
  accumulation nest holds the accumulator in a scope LOCAL at `acc_prec` and stores once after the
  nest, implemented not by new emission but by locally rewriting the nest at codegen into the
  `Local_scope` form virtualization gives virtual accumulators
  (`C_syntax.try_localize_serial_reduce`) and rendering that — `scope_prec_of` and the
  `Set_local`/`Get_local` arms already carry the widening. The rewrite is NOT precision-gated: it
  used to bail when `acc_prec` was the identity on the storage precision, which left every f32
  reduction no schedule op reached accumulating in the output node's global memory, one
  read-modify-write per step — and on Metal `volatile_serial_accumulation` pinned it there by construction,
  since its trigger predicate is verbatim the localization opportunity. At identity precision the
  widening half is vacuous and the rewrite is exactly value-neutral, so there is nothing for a gate
  to protect. Codegen is the ONLY localizer of a materialized accumulator (`optimize` rejects such
  a scope, gh-ocannl-681).
- **The rendered forms ONE reduction loop can take**, which is the space a property test over a
  single reduction has to cover (gh-ocannl-664). `pp_ll`'s `For_loop` arm dispatches on the loop's
  axis kind, and every arm that can serialize falls back through `try_localize_serial_reduce`:
  `Serial` -> localized scope, else plain serial loop; `Unrolled` -> localized scope (the repeated
  bodies update the scope local), else repeated bodies each doing a global RMW; `Vectorized` ->
  `try_vectorize_reduce`'s SIMD accumulator grid + epilogue, else (accumulating body) the localized
  scope or plain serial loop — never the pragma'd loop, whose independence assertion a loop-carried
  accumulation does not satisfy; a non-accumulating body gets the pragma'd loop only when
  `Schedule.loop_iterations_independent` proves it, else the plain serial loop (gh-ocannl-2762: a
  read of `x[0]` beside a write of `x[i]` in another statement, which GCC's `ivdep` miscompiles);
  `Workgroup_reduce` -> `try_warp_reduce`'s shuffle tree, else the
  hardware binding, else localized scope / serial; `Workgroup` -> hardware binding, else localized
  scope / serial; `Grid` -> the pool-rendered parallel loop or the hardware binding, whose fallback
  is the plain `serial_loop` and NOT the localizing one — the one arm that can serialize without
  localizing. Deliberately left so: an unbindable, non-parallel-eligible `Grid` level over a
  reduction axis would be a cross-thread race wherever it is reachable at all, and no schedule op in
  the tree produces one, so making the dispatch uniform there would be an untestable change.
  Orthogonally,
  the `Set` arm's `try_register_tile` C-tile and `Tile_mma` hold accumulators too. Every form except
  the two RMW ones (plain serial, unrolled repetition) keeps the accumulator in a register for the
  whole nest, so a property test's invariant is: all forms agree on the value, and only the two RMW
  forms touch the node more than twice.
  The set is now swept MECHANICALLY rather than by review, by `test/operations/reduction_forms.ml`:
  a table of (schedule composition x storage precision) over one hand-built row sum, each member
  naming the form it claims, with two claims apiece. The value claim compares a localizing member
  against the executed serial baseline and a declining one against a host reference that narrows at
  every step — both exact, because the operands are storage-exact multiples of 1/8 whose partial
  sums leave the format's exactness range (the test proves that rather than assuming it, and prints
  on stderr which residency regime the backend is in). The form claim reads the emitted kernel and
  classifies it, which is what keeps the value claim worth anything: agreement between two
  renderings says nothing if they are the same rendering, and a composition that stops reaching its
  form falls back to one that passes. Classification is phrased over the STORED node, not over any
  local's name — the localizing forms differ in where the accumulator lives but agree on doing at
  most one read and one write of the node, and the RMW forms are exactly the ones with a statement
  doing both. Two traps it had to absorb: the closing store is `node[i] =
  single_to_bfloat16(v5_node)` at narrow storage, so the right-hand side is searched for a
  scope-local TOKEN rather than compared to one (a bare-local test reports every narrow kernel as
  unlocalized, which is the reading the whole policy is about); and `partials_<parent>[` contains
  `<parent>[`, so node subscripts are counted as whole identifiers or `Split_reduce`'s partials read
  as the target being touched twice. Adding a form to codegen without a table entry is a golden
  diff, since the member list is printed. Hand-built IR carrying a runtime-extent guard additionally
  needs `Ll_test.optimize ~static_indices`: the virtualization walk asserts every
  `Embed_index (Iterator s)` is in scope, and a launch parameter is in scope only because the caller
  declared it (and its symbol needs `used_as_extent`, or bind-time validation rejects the extent
  covering the whole axis).
- **A `Privatize` tile is an accumulator, so it resides at `accum_prec`** (gh-ocannl-1116). The op
  moves a materialized reduction's accumulator into a routine-local tile, and where the tile's cell
  varies with loops nested inside the reduction (the CPU packing sketch's `k_o k_i i_i j_i` order,
  the GPU blocktiling's materialized-unrolled register tile) codegen cannot localize the tile's own
  accumulation, so the tile's precision IS the reduction's width. It used to be minted at storage
  precision, narrowing every step (cc under `narrow_compute_f32`, CUDA bf16, HIP and Metal under
  the wide policies) while the serial rendering widened — and the autotuner seeds it, so a tuned
  schedule silently changed numerics (gh-ocannl-1051's A/B replay: regtile's 2048³ checksum equalled
  the NARROW serial legs'). `Privatize` now carries `acc_prec`, validated like `Stage.tile_prec`
  through `Schedule.exact_widening`; build it with `Schedule.privatize ~accum_prec` fed from
  `(Context.codegen_capabilities ctx).accum_prec`. `Autotune.sketch_schedule` and
  `privatize_extension` take `~accum_prec` as a REQUIRED argument, so no seeding site can default
  to storage. Like the backend's own residency, `acc_prec` applies only to what codegen widens,
  and since gh-ocannl-1151 the decision has ONE owner: `Low_level.decide_accum_width` (the peel plus
  every decline: routine logging, a dead level, an RNG-bearing update), parameterized by the
  serialized-slot predicate, which codegen calls with `C_syntax.serialized_hardware` at every level
  that can localize, and which `apply_privatize` asks of the program `Schedule.apply` was HANDED
  (`entry`, threaded through `apply_opt_op`), never of the nest earlier ops of the same schedule
  left: `Low_level.serial_accum_widths` walks it top-down as `pp_ll` does and answers per
  accumulating write of the target (`Low_level.accumulating_writes` order) with the level that
  localizes it. The privatized subtree must hold ONE update of the target passing
  `Low_level.accum_base_widens` (two sibling reductions narrow between each other serially; a
  scope-form update is re-keyed to the tile, since codegen types a scope local by its id's node),
  the entry write it descends from must widen — matched by position, as ops never reorder a node's
  accumulating writes, else every entry write must, so an unrelated narrow recurrence of the same
  node does not decide it — and where one execution of `over` covers an entry loop it must be the
  localizing level, as the tile narrows once per execution of `over` (all three from the local
  Codex review). `apply_classified` tracks coverage in `schedule_transforms.ml` with
  `loop_origin`. An entry loop covers itself. The OUTER half of a `Split` covers what its loop
  covered (a `Split_reduce`'s block loop is one). A `Coalesce` inherits coverage from its OUTER
  loop (one execution runs every outer iteration). The INNER half of a `Split` (a
  `Split_reduce`'s in-block loop) and
  each `Partition` segment cover only part of their loop, so a tile over one stays at storage —
  wide, it narrowed once per execution of that part, matching neither the entry program nor the
  schedule without `Privatize` (`test/operations/privatize_recheck`: 260 against 258 and 256, for
  the split, coalesced-then-split and partition legs alike). A loop any other op mints, or one
  minted from a loop with no record, has no record and is judged by the decision alone; a
  `Split_reduce`'s combine loops are the case, and no `Privatize` is admissible over them. Through
  a `Split_reduce` the judgment is reached only by a node accumulated BESIDE the target in the
  split statement (the target's own accumulation moves into the partials node, which the entry
  lacks, so its tile is at storage); that write shares the reduction loop's body with the
  target's, so the serial rendering never localizes it at the reduction loop, and a tile over
  either minted loop stays at storage (without the record: 258 over the block loop, 260 over the
  in-block one, against 256). No tuner path puts a `Privatize` in the same schedule as a
  `Split_reduce` — the split prelude is applied alone, before fission — so each segment's
  `Privatize` sees the split's loops as entry loops. Which hardware levels a backend serializes is
  codegen's fact, so the walk is asked vouching for none and for every one, and the op is refused
  where the answers differ — the pattern `Low_level.seed_first_write` already used. After the
  finalization passes `apply_classified` re-checks each wide tile (`Schedule.privatized_tile_widens`) and
  REFUSES one whose update the decision no longer widens. It used to fall the tile back to storage
  silently, but the only op sequences that tripped it (a hardware-typed loop or a tensor-node write
  put into the scope a materializing `Unroll`/`Partition` minted around the update) are refused at
  their own op since gh-ocannl-1467 (the scope grammar, scheduling-and-autotune.md), so the
  re-check is a backstop no known sequence reaches, and a silent numerics change would hide a new
  one. Every other op keeps the update a widening accumulation: index rewrites map the write and
  its self-read alike, the scope mints emit the grammar the peel re-reads, and no op rewrites a
  contribution to read the tile. Hardware levels inside the tile's lifetime are refused outright,
  at the mint and at every later op of the same `apply`, and an f32/f64 target never reaches any
  of the width logic. Do not reintroduce a schedule-side reconstruction of codegen's input: the
  rebuilt peel nest this replaced disagreed with codegen one shape at a time through eight review
  rounds (staging#880) and still did after them (a `k { i { acc[i] += .. } }` nest widened to 258
  where the serial rendering narrows to 256; a `Stage` from an earlier `apply` was classified away),
  because it leaned on "output loops outside reduction loops", a forward-lowering property only
  (lowering-and-analysis.md). Letting codegen decide at render time was considered and not taken:
  it needs provenance carried through fission, replay and the schedule cache plus a per-node width
  override across every `storage_prec` read, while the one fact codegen holds that the schedule
  lacks (whether the backend binds a `Workgroup_reduce` slot) is static. The storage-tile bug
  escaped gh-664's sweep because `reduction_forms` filed
  `Privatize` out of scope as "a parallelism decision about a different node": an out-of-scope
  verdict is a claim too. Pinned by
  `accum_width`'s Privatize legs (the first unfused scalar seed against the serial rendering, and a
  storage-tile negative control that must diverge; the gate legs over a recurrence, a
  mixed-operator update, sibling updates, non-target, scope-local and staged siblings, a
  partials scatter, two accumulators privatized in turn, the hardware refusal; the two-axis leg
  privatizing around a materialized scope; since gh-ocannl-1151 the inner-output nest, a `Stage`
  applied by an earlier `apply` against the same ops in one, the RNG pin and the re-check) and
  `autotune_privatize`'s saved-form claims.
- **A narrow-storage gradient is sunk before anything decides its width** (gh-ocannl-2362).
  Backprop lowers a gradient over its forward op's product space, so a weight or bias gradient runs
  its batch reduction OUTSIDE its cell's loops and an input gradient its contraction loop between
  two of them: the serial rendering localizes nothing, rounds every step, and the shared decision
  above correctly keeps every `Privatize` tile at storage to match -- 61 bf16 tiles in
  `gpt2_mini_train`'s backward on HIP, 4.5x slower per backward GEMM. The fix is at the source, not
  the tile: `Low_level.sink_narrow_reduction_loops` (in `post_virtualization_pipeline`, after the
  one-hot rewrites, whose scatter match wants the vocabulary loop innermost as lowered) moves a
  narrow-float target's cell loops above its reduction loops, each group in its relative order --
  the order `Sketch_families.reduction_sink` reaches, which leaves narrow sites alone for exactly
  this reason. Each cell keeps its contributions' order, so the program is unchanged; the reduction
  becomes an innermost run the serial rendering localizes at `accum_prec`, the entry `Privatize` is
  judged on widens, and values move only where the backend widens (towards the exact sum). Gated on
  the node's storage precision, not the backend's `accum_prec` (where nothing widens a localized
  accumulator is the RMW exactly, so no backend fact is needed, and the optimizer stays
  backend-independent), and kept narrow-only rather than ungated for f32 (gh-ocannl-2422). Paired
  6-round exclusive `mac-studio` (Apple M4 Max) f32 untuned backward A/Bs (`bin_cells.py --box
  m4-max`, `step_ms.p50`, all 6/6 sign-test `p = 0.0312` except `lenet` cc `ungated/plain`
  `p = 0.688`; Metal parity losses bitwise identical, cc within 3.1e-6 from FMA contraction):
  ungating regressed `cc` on `gpt2_mini_train` (952.3 [925.8-969.3] -> 1163 [1157-1193] ms,
  1.242x [1.193-1.254]; queued 950.9 -> 1171 ms, 1.243x; `gpt2_mini_train` has no affine-window
  write axes, so this is plain-cell sinking alone, and the lower baseline vs gh-ocannl-2362's
  indicative 1649-1723 ms reflects an exclusive window vs a shared-box run) and `cifar_resnet`
  (72.15 [71.07-72.60] -> plain 113.5 [112.1-114.0] ms, 1.571x [1.549-1.600] -> ungated 138.0
  [135.4-139.8] ms, 1.911x [1.866-1.960]; overlapping-window `ungated/plain` 1.222x [1.202-1.227];
  queued 72.22 -> 113.8 -> 139.0 ms), with only tiny `lenet` slightly faster (6.937 [6.839-7.196]
  -> plain 6.500 -> ungated 6.608 [6.453-6.674] ms, 0.944x [0.916-0.976]; `ungated/plain` 1.022x).
  On Metal, ungating won on `gpt2_mini_train` (66.17 [65.71-66.51] -> 46.74 [46.66-47.17] ms,
  0.710x [0.702-0.711]; queued 57.42 -> 38.31 ms, 0.667x) and `cifar_resnet` (382.9 [375.6-398.8]
  -> 244.6 [243.9-256.2] ms, 0.644x [0.637-0.652]; queued 378.4 -> 247.0 ms, 0.661x; 2-arm
  exclusive window to fit the 30-min bound), while `lenet` gained on plain-only (40.93
  [40.91-40.96] -> 33.22 [33.18-33.25] ms, 0.811x [0.810-0.812]) and regressed under the
  overlapping-window sink (42.74 [42.73-42.78] ms, 1.044x [1.044-1.045]; `ungated/plain` 1.287x
  [1.285-1.289]). Because the optimizer is backend-independent and plain-cell sinking (on both
  `gpt2_mini_train` and `cifar_resnet`) as well as overlapping-window sinking (on `cifar_resnet`)
  severely regress untuned CPU backward (trading streaming rank-1 updates for strided dot products
  and guarded affine scans), the narrow-float gate stays and the GPU schedule-time sink
  (`Autotune.reduction_sink`) stays separate. The allowlist is fail-closed (perfect serial chain, the target read only at its own cell,
  pure index guards that move with the loop they mention). Plain cell loops interchange.
  Positive single-term affine axes `a*i + c` (gh-ocannl-2479) also keep `i` as a cell loop.
  This covers the strided unit-tap axis of a 1×k or k×1 convolution and physical padding shifts.
  The write symbol must be distinct from those of every other axis. Full-range physical bounds
  and separation must hold even when a guard protects the original access. Guarded localized
  accumulators — from `C_syntax.try_localize_serial_reduce` (covering every
  `sink_narrow_reduction_loops` path and direct guarded peels) as well as schedule-minted
  `Unroll ~materialize:true` / `Partition` scopes — write back conditionally through one
  `ocannl_acc_touched_<id>` flag whenever their scope body has no unconditional update path
  (gh-ocannl-2500), so a cell no iteration touched keeps its raw bits (pinned on `cc` for E5M2 NaN
  `0x7d` and `+inf` `0x7c`; expected on GPU backends through the shared `C_syntax` emitter) while
  updated cells still keep single-rounding residency. `Schedule.Privatize` applies the same
  contract to widened privatized accumulator tiles (gh-ocannl-2546): whenever updates are not
  statically guaranteed at exact signed-integer guard precision for every in-bounds transferred cell
  (non-invariant inner guards, non-integer guards, strict sub-bound output masks, dead loops), it
  mints a companion `Ops.byte` `Local` `acc_touched` tile reset on init-load and tested on
  store-back (refusing pre-existing guarded `Schedule_minted` `Local_scope` writes typed), leaving
  storage-precision tiles (which copy raw and keep scalar localization), unguarded reductions, and
  padded matmuls (`i < M`, `j < N`, `k < K` with `K >= 1`) overhead-free and fusable
  (`test/operations/privatize_guarded_fp8`).
  A cell with independent supported positive affine pairs, one per axis (gh-ocannl-2423,
  gh-ocannl-2464), is reparametrized per overlapping axis by owner and residue while preserving
  each cell's original contribution order across windows and interleaved reductions (each
  overlapping pair's step replaces its earlier iterator in traversal order; injective pairs stay
  outer cell loops after `Affine.separates` certification). Separate residue tuples own disjoint
  cells, with a code-size budget on the residue-tuple product (64). A signed split mask that
  dominates the whole reduction can bound its transfers on a padded tail. After one residue is
  privatized, an untouched sibling write still identifies its entry width by statement identity.
  If the surviving entry width is ambiguous, the candidate declines. Coupled affine pairs sharing
  an iterator across axes, other affine forms, and any axis whose shorter-scan frame exceeds 64
  residues or residue-tuple products above 64 keep per-step rounding. Allowlisted multi-hit
  `Half_prec`/`Bfloat16_prec` `Set_dynamic` add-scatters (gh-ocannl-2444) are widened after
  `post_virtualization_pipeline` in `Low_level.specialize_proc` by
  `Low_level.widen_narrow_scatters`: because a scatter's destination cell is data-dependent and
  cannot reside in a scalar local, the stage threads the backend's `accum_prec` beside
  the arm-union charge derived by `Backend_intf.charges_select_arm_union` (through
  `Comp_lowering.lower_assignments` / `Assignments.lower` /
  `Low_level.optimize` / `Context.lowered_for_decisions`) and brackets each eligible statement in a
  weakly-memoized `On_device` buffer in `scatter_accum_namespace` (`W = T; scatter(W); T = W`),
  rounding once at the store-back and leaving narrow policies, FP8, provably single-hit scatters,
  partially-initialized routine `Local` targets, routine logging, RNG updates, dead loops, and
  multi-scatter / other-read statements untouched. `narrow_scatter_residency` pins repeated-token
  parity across cast twins (including tied two-consumer twins and `accum_steps:1`), `Split_reduce`
  composition, `Fp16_wide`, `Bf16_narrow`, decision-only target `accum_prec`, and hand-built
  allowlist declines. The affine path is pinned by `narrow_conv_grad_residency` (1-D including a
  split tail, a disjoint window with gaps, FP16, and the shorter-scan-over-64 decline; 2-D
  overlapping, mixed, and all-injective bf16 parity plus overlapping 2-D FP16 parity against the
  once-rounded f32 twin, privatized f32 tiles, a hand-built mixed-frame 2-D order witness, and
  coupled-pair / residue-budget boundary controls). It also checks strided unit-tap convolutions
  with overlapping and disjoint windows, and pins the declines for an in-bounds negative
  coefficient and for a positive single-term axis that needs a guard for bounds.
  The 1-D and 2-D overlapping FP16 fixtures select
  `Fp16_wide` explicitly and start at 2048 to match the BF16 fixtures' spacing of two at 256, so
  the same window contributions expose per-window rounding in both formats. The plain path is pinned by
  `lowered_nest_order`'s narrow legs and `narrow_grad_residency` (a bf16 dense layer's three
  gradients onto nonzero incoming values equal an f32 twin's exact sums narrowed once on the default,
  the privatized preset and the seeded CUDA/HIP default, whose shipped `acc` tiles are f32).
- In the gh-ocannl-2422 LeNet comparison, affine-window sinking changed which gradients shared
  a Metal kernel (gh-ocannl-2507). The conv2 bias went from 16 lanes to one thread. The weight
  gradient moved from 2,400 active lanes in its own launch to 2,400 of the 75,264 lanes in the
  combined launch with the input gradient. The input gradient's 14×14 owner grid scans 5×5
  candidate taps per cell for a 10×10 valid output, so only 2,500 of the 4,900 owner/tap pairs
  reach the channel loop. The Metal schedule-time sink keeps affine-window writes on the preset.
- In the same `cifar_resnet` comparison, all six input gradients that gained a new launch geometry
  were standalone both before and after the affine-window rewrite. Each gained spatial lanes
  alongside batch and channel ownership. The LeNet companion effects depend on the fission
  outcome, so tap size and padding alone give an incomplete profitability test.
- **What forces one of the two RMW forms**, i.e. the declines a property test must be able to
  provoke: `debug_log_from_routines` (the per-step `Set` trace names the source assignment and the
  node's cell each step; a localized scope's steps would log a codegen-minted local instead —
  gh-ocannl-2111 — and the SIMD and tensorized renderings bail under logging, having no per-lane
  trace); an update mentioning an RNG conversion (gh-ocannl-517: the
  conversion picks which random bits it consumes from the precision it renders at); and
  `peel_accum_nest`'s structural refusals — a level holding more than one statement, a guard that is
  not `pure_index_guard`, a cell that is not invariant across the peeled levels, an update outside
  the `accum_update_parts` grammar (only `Add`/`Mul`/`Max`/`Min` and the `FMA` form, with the
  accumulator read a DIRECT operand of the top operator), and, for a scope-form base, updates under
  mixed operators or a write to another node inside the body.
- **A DEAD level (`to_ < from_`) is never peeled**, and that refusal is load-bearing rather than
  tidiness. A dead loop's body performs no accesses at all — the routine-interface walk propagates
  liveness as `live && to_ >= from_`, so a node reached only under one is absent from the parameters
  and need not be allocated — while every form the peel licenses reads and writes the accumulated
  cell OUTSIDE the levels, unconditionally. Peeling one would invent accesses the program does not
  make, possibly naming an identifier the interface never declared; it is the same convention
  `drop_dead_loop_accesses` keeps for the affine metrics and virtualization keeps by dropping dead
  loops outright ("mint phantom parameters for identifiers only dead code renders"). Because
  `optimize` drops them, ordinary lowering cannot deliver a dead loop to codegen — a post-optimize
  transform can, which is why the refusal lives in the shared `peel_accum_nest` (covering the
  schedule mints) plus the rendered level's own bounds in `try_localize_serial_reduce`, which the
  peel never sees. Pinned by `test/operations/peel_dead_level.ml`, live twin included.
  Refusing to peel is only half of it: the level then has to RENDER, and the `Unrolled` arm repeats
  its body `to_ - from_ + 1` times through `Base.List.init`, which RAISES on a negative length
  rather than answering the empty list — so the count is clamped at zero, zero repetitions being
  exactly a dead level's access-free meaning. That abort was reachable before gh-ocannl-693 for a
  dead `Unrolled` level whose body is not a recognized accumulation; refusing to peel the
  accumulating ones widened its reach, which is how it surfaced.
- **Peel-guard legality belongs to `Ir.Affine`, not to `peel_accum_nest`** (gh-ocannl-722). Five
  review rounds of gh-693 re-derived it as an ad hoc predicate before it moved; if you find yourself
  writing a sixth clause, add it to the engine. Two queries state the whole rule:
  `Affine.peel_guard ~loop_bound ~peeled ~guard_syms` answers `Confined_to_peel`,
  `Not_peelable why`, or `Lane_private_if_separated syms`; `Affine.separates ~range ~concurrent
  ~syms ~idcs` then decides the third against the accumulated cell. `peel_accum_nest` asks the first
  at each guard (what a guard mentions is known on the way down) and defers the second to the base,
  where the cell is finally in hand.
  WHY the rule is what it is: `rebuild` keeps a guard around the accumulating update only, so the
  localized form performs its opening load and closing store OUTSIDE it — right when the guard's
  truth is not fixed for the whole nest, wrong when it is. A guard mentioning no peeled symbol is
  fixed for the whole nest, so hoisting turns "this instance performs no access" into a load and a
  store. A guard mentioning an ENCLOSING loop symbol selects among that level's iterations: for
  `Workgroup w -> Serial k -> If (w < 1) (acc[0] += x[k])` every lane would load `acc[0]` and write
  its unchanged local back, so a lane reading before lane 0's store and writing after it silently
  discards the reduction — the same 1/N fingerprint as the Metal RMW miscompile, from a different
  cause. "Varies with a peeled symbol" is NOT the predicate: a MIXED guard like `w + k <= 0` varies
  with the peeled `k` and still selects among lanes.
- **What decides the enclosing case is a SHARED CELL, not a mixed guard** (gh-ocannl-721). Under
  `Workgroup w -> Serial k -> If (w + k < n) (acc[w] += x[w,k])` every lane owns a distinct cell, so
  the invented load/store pair is private to its lane and idempotent and the hoist is race-free —
  which is exactly `Affine.separates` asked of the cell, and why the cell reaches the decision.
  Three traps in using that query. Its `concurrent` set must cover EVERY symbol whose value may
  differ between the two instances, not only the ones being told apart: with `acc[w1 + w2]` and
  `syms = [w1]`, holding `w2` equal "proves" a separation that instances `(0,1)` and `(1,0)` refute.
  Mentioning a symbol is not separating it — the same `acc[w1 + w2]` mentions both and separates
  neither. And **separation is distinctness, not access validity**: the guard being hoisted past may
  be what keeps the cell in bounds, so a consumer must ALSO ask `Affine.within_box` of the cell over
  the enclosing symbols' full ranges, judged without the guard. With a one-element `acc`,
  `Workgroup w (0..3) -> Serial k -> If (w + k < 1) (acc[w] += ...)` separates `w` perfectly while
  lanes 1–3 address cells that do not exist (Codex P1 on staging#443). The confined case needs no such
  check — there the guard mentions only peeled symbols and symbols no loop binds, while the cell is
  invariant across the peeled levels, so the guard cannot bound anything the cell mentions.
  Unknown coordinates of the access's `Affine.view` (a dynamic axis, a vector run, `Concat`)
  contribute no information to either query, so they decline rather than admit; a flattened
  `Sub_axis` run is a known coordinate (gh-ocannl-1162, lowering-and-analysis.md).
- **The gh-490 runtime-extent guard is NOT constant-bounded** — worth knowing, because assuming it
  was cost a review round: `Projection_nests.extent_guard` (`arrayjit/lib/projection_nests.ml`) emits
  `Cmplt (Embed_index (Iterator index), Embed_index (Iterator sym.static_symbol))`, whose bound is a
  STATIC symbol, a kernel parameter bound at launch. (`Schedule`'s Pad guards ARE constant-bounded;
  the two shapes are easy to conflate.) A static symbol cannot select among enclosing loop
  iterations, but the peel cannot tell it from a loop index on its own, so it reads the
  classification off the program: the REQUIRED `~loop_ranges` is `Low_level.loop_ranges` of the
  enclosing code — the same "box environment for Affine queries" the engine's other consumers pass,
  which also supplies the iteration ranges `separates` needs. A guard symbol in it that is not
  peeled is an enclosing level's index; one outside it is bound outside every loop and is harmless.
  Derived from the program, not certified by the caller, and required rather than defaulted, because
  **declining is not neutral for the schedule mints**: a refused mint makes `Unroll
  ~materialize:true` round-trip the accumulator per copy and `Partition` turn its segment seams into
  narrowing points, so on narrow storage the scheduled candidate stops agreeing with the serial
  baseline — the invariant those mints exist to hold ("candidates compete on speed, never
  numerics"). A defaulted certification is exactly the kind a call site forgets; three review rounds
  went into finding that out.
  `peel_dead_level.ml` carries the guard shapes at the peel (including the lane-private ones and the
  two-lanes-collapsing counterexample), `affine_legality.ml` pins both queries directly —
  `separates` against the same brute-force oracle `pair_conflict` is checked with — and
  `reduction_forms.ml` carries the executed consequences: `runtime-guard*` for gh-ocannl-715 (a bf16
  and f16 reduction under a runtime-extent guard, scheduled with a materializing `Unroll` and with a
  `Partition`, bitwise against its serial baseline) and `mixed-guard` / `mixed-guard-workgroup` for
  gh-ocannl-721. Note where the mixed shape is discriminating: the OUTPUT loop must not be peelable
  too, or the whole nest localizes at that level and the enclosing case never arises — in
  `reduction_forms` the cell `out[r]` mentions the output index, which is what stops the outer peel.
  Keeping an outer guard around the whole scope instead of declining would localize more still; it
  needs the peel to report its outer guards separately, which is wider than any of this.
- Metal's `volatile_serial_accumulation` has TWO localization interactions (gh-ocannl-731). The
  pointer shadow keys on an emitted `Set` reading its own node at a cell invariant across an
  enclosing SERIAL loop, and localization lifts that `Set` out of exactly those loops
  (`peel_accum_nest` runs outermost-first, since `pp_ll` recurses top-down), so at a fully localized
  site the shadow predicate is false. But the Metal compiler can also corrupt the replacement
  scope-local accumulator whenever its loop reads any device pointer; therefore `scope_decl_type`
  qualifies every reduction-shaped scope local as `volatile` on Metal — at a measured cost of up to
  4x on the shapes where the accumulator is the critical path, which is the price of correctness
  until the defect is fixed (gh-ocannl-782, and see the dialects note for what the matrix refuted).
  Both decisions are censused: `Context.routine.volatility` reports per routine how many
  accumulators were qualified, how many stayed register-resident, and whether the backend asked for
  the workaround at all, which is how a test states the expectation without re-deriving it from the
  backend's name. Where the
  peel was blocked at an outer level — a sibling statement, a data-dependent guard — the store
  stays inside an invariant-address loop and the POINTER shadow still fires, correctly: the
  per-iteration device-memory RMW genuinely remains. Localization joins virtual scopes,
  `try_vectorize_reduce`'s epilogue and `try_register_tile`'s C-tile. The peel accepts
  Serial/`Unrolled`/`Vectorized` levels (autotune proposes `Unroll` over any Serial loop of extent
  <= 8 and Retype-`Vectorized` over reductions; a `Vectorized` level rides into the scope and
  `try_vectorize_reduce` recognizes the `Set_local` update form, folding its chains into the scope
  local with no storage round-trip — its scalar TAIL also folds into the wide total before the
  single store), sees through the pure-index guard shape `If (i < bound)` (gh-490
  symbolic extents — data-dependent guards are NOT transparent), hoists through a scope-form base
  (a `Set` whose value is already the accumulation `Local_scope`, reusing its id — accepted ONLY
  when every update fits the mint grammar under ONE reduction operator,
  `Low_level.scope_updates_reduce_op`: hoisting is licensed by the reduction shape, and both a
  general recurrence like `local := local - x` and an individually-valid-but-MIXED sequence like
  `local += x; local *= y` must keep their per-iteration narrowing), and also serves
  hardware-annotated loops the backend serializes for lack of a hardware index (cc's
  `Workgroup_reduce`) — standalone via the dispatch fallback, and NESTED via the peel's
  `extra_level` predicate, which is codegen-only (a schedule mint wrapping a hardware-annotated
  loop in a scope would break backends that bind the dimension). A merge-buffer read
  (`Get_merge_buffer`) is NOT self-dependence of its node — it is a separate read-only staging
  buffer — so `p =+ p.merge`-style updates stay recognizable accumulations. `Schedule.Partition` of a recognized nest mints ONE scope spanning its
  segment loops (an index-set specialization is not a partial-reduction boundary), and
  `rewrite_loop` descends into `Local_scope` bodies so minted-scope interiors (partition segments,
  an outer materialized unroll's inner loops) stay addressable by later schedule ops. The walk that
  LOCATES a loop has to reach exactly as far as the one that REWRITES it, or a probe reports absent
  a loop the very next op happily rewrites (`partition_breakpoints` did, gh-ocannl-668): both come
  from one walker, `Schedule.find_loops_env` — `find_loop`/`find_loops` are its unit-environment
  instances and `partition_breakpoints` threads the enclosing loop ranges through it — and the
  reach has TWO dimensions, both of which cost a review round. As deep: `~in_scopes` (default true)
  descends into scopes. As WIDE: `rewrite_loop` rewrites every copy, so a first-match probe speaks
  for a fraction of the op — a materializing `Unroll` leaves one copy of the inner loop per step,
  each with the outer index substituted by a different constant, so copies of ONE source guard flip
  at different points and `partition_breakpoints` must return their union (a first-copy answer
  leaves the siblings' guards mixed after the `Partition` rewrites them all). Same rule for
  legality: `loops_independent` combines the verdicts of every binding, worst-of. The autotuner's
  own enumeration obeys the same law (gh-ocannl-666): `Autotune.collect_loops` descends scope
  bodies and treats binder-sharing mint copies as ONE decision (one proposal per binder, exactly
  as `rewrite_loop` rewrites every copy), so a materialized unroll or partition no longer hides
  the inner loops from the beam's later rounds; `collect_serial_triples` stays statement-level on
  purpose — `Tensorize`'s `Workgroup` lane loop is refused inside a scope by `validate_parallel`
  (which `op_legality` does not decide: races, not scope nesting), and mint interiors reduce into
  one loop-invariant cell, so no viable micro-kernel triple can sit there anyway.
  `apply_split_reduce` is the one caller taking the first statement-level match, and for a contract
  reason: it inserts its combine statement at statement level, which only sequences correctly if
  the reduction runs there too. A MATERIALIZED unroll never reaches codegen as bare copies:
  `Sched.Unroll ~materialize:true` itself rewrites a recognized accumulation nest into the scope
  form — that is where the provenance lives, since a codegen pass looking at adjacent same-cell
  `Set`s cannot tell unrolled copies of one assignment from two user-authored assignments, whose
  separate stores (and separate narrowings) are their semantics (`accum_width`'s 256+1+1 leg pins
  the boundary). The whole nest recognition — Serial/Unrolled levels, pure-index guards,
  raw-update or scope-form base — is ONE function, `Low_level.peel_accum_nest` (over
  `accum_update_parts`), shared by the transform and the emission precisely because three review
  rounds found them drifting one capability at a time (guards, scope-form bases, the logging
  decline); extend nest recognition only there. The
  widening is inert wherever `acc_prec` is the identity (f32/f64; GPU backends per their
  residency table above, e.g. f16 there under `Fp16_narrow`; `narrow_compute_f32=false` except
  f16-under-`Fp16_wide`; native fp16 under `Fp16_narrow`), and it declines twice more: under
  `debug_log_from_routines` (the per-step `Set` form keeps the trace node-addressed: each step
  logs the source assignment and the node's cell, where the localized scope's would log a
  codegen-minted local, gh-ocannl-2111; every tensorized rendering already declines under
  logging), and on updates mentioning an
  RNG conversion (the conversion picks its result type AND which random bits it consumes from the
  precision it renders at, so an f32-precision scope would change the draw, not widen it —
  `narrow_rng_nesting`'s reduced-uniform leg pins this). Two traps for tests in this area: (1) cross-schedule BITWISE parity on
  non-storage-exact sums additionally needs the same narrowing points — a k-blocked schedule
  stores storage-precision partials at every `bk` boundary by construction, so give the packed
  leg a whole-k tile (`tile_mma_narrow`'s gh-639 leg uses `bk = n`); (2) discriminating inputs
  must DRIFT out of storage exactness — a zero-mean operand random-walks small enough that every
  bf16 partial sum stays exact and per-step narrowing is invisible (`accum_width.ml`'s policy-off
  negative control is the canary).
- **A read-modify-write in the generated SOURCE is not necessarily one in the machine code; read
  the PTX or ISA before attributing time to it** (gh-ocannl-1348). Every GPU kernel pointer but a
  lane-selected write's (backend-dialects-and-idents.md, gh-ocannl-1598) is `__restrict__`
  (`Cuda_like_config.restrict_keyword`), so the device compilers may promote a
  loop-invariant cell to a register themselves. On gpt2_mini's untuned training step, NVRTC did
  it for every accumulation the source still updated in device memory: the plain default's
  attention `dP` (fully unrolled, no load of the cell at all), and the bias and layer-norm gamma/beta
  gradients (one `ld.global` before the `b, s` nest, one `st.global` after it), so interchanging
  them changed no CUDA step time. HIP's AMDGPU backend promoted the same dP, dQ/dK, weight and
  bias gradients, but NOT the layer-norm gamma/beta nests, whose preset places an
  `if (blockIdx.x < 1)` guard inside the serial loops: there every 8-step unrolled trip loaded and
  stored the cell. The CUDA backend leaves the `.ptx` beside each kernel in `build_files/` (count
  `st.global` between the loop's label and its backward branch). HIP leaves a `.hsaco`, which
  `llvm-objdump -d --mcpu=<gfx>` disassembles; a backward `s_cbranch` prints its offset as an
  unsigned 16-bit word count. Where HIP compiles a routine's kernels as one module the files
  are `__seg.hip`/`__seg.hsaco`, one `__seg<N>` symbol per kernel.
## Numerics policies and cache identity
- **On GPU the accumulator residency follows the backend's tensor-unit formats, per backend**
  (gh-ocannl-663): `C_syntax_config.accum_prec` — the width a recognized reduction accumulator
  resides at given the storage precision — feeds the try_widen gate AND `scope_prec_of`, whose
  reduction-shaped scopes a codegen census (`C_syntax.accum_scope_ids`, per `scope_id`, verdicts
  from `Low_level.accum_local_update_parts`) resolves at accumulator width, so schedule-minted
  scopes (materialized `Unroll`, `Partition`) and virtual accumulators match the widened serial
  fallback on every backend; the codegen-minted scope registers itself there. The per-backend
  table: CUDA widens bf16→f32 (its mma legs hold f32 per-lane registers whole-k — NVIDIA has no
  bf16 accumulate) and fp8→f32; HIP widens fp8, and bf16 unless `Bf16_narrow` (gh-ocannl-1051;
  before it bf16 stayed narrow alongside gfx11's bf16-accumulate WMMA; matching residency did not
  guarantee matching rounding points); Metal widens fp8 (`compute_prec`), and bf16 unless
  `Bf16_narrow` (gh-ocannl-2029); cc's likewise
  (the CPU accumulator IS a compute intermediate). Since gh-ocannl-680 every backend's `accum_prec`
  additionally widens f16→f32 under `Numerics.Fp16_wide` — see the dedicated bullet below.
  `narrow_compute_f32` (already in the
  schedule-cache key, gh-ocannl-568) reaches a GPU accumulator only where policy-off can restore
  per-step narrowing SCHEDULE-UNIFORMLY: fp8 on CUDA/HIP (nothing tensorizes fp8 destinations).
  CUDA's bf16 residency is structural like Metal's fp8 — the mma accumulate is hardware-f32, so a
  policy-narrowed serial leg would resurrect the schedule dependence. Scope INITS (a `Set_local`
  not reading its own local — the inlined image of a separate source assignment) render at
  `comp_prec` and convert once into the residency, preserving each source assignment's own
  narrowing (the adjacent-accumulations provenance boundary); virtualization's guarded-read
  updates `Where (index-only cond, update, Get_local id)` classify as reductions via
  `Low_level.accum_local_update_op` — a recognizer deliberately separate from both
  `accum_local_update_parts` (whose `(op, contrib)` licenses rebuilding an unguarded update) and
  `scope_updates_reduce_op` (the hoist license). Two traps: `compute_prec`/`accum_prec` bind at `include Pure_C_config` time, so
  overriding one without restating the other silently keeps the default pairing — a startup
  width assert in the `C_syntax` functor catches the narrow direction; and `Workgroup_reduce`'s
  warp-shuffle rendering used to hard-error on every narrow accumulator, which gh-ocannl-682 turned
  into the residency gate described in the next bullet.
- **f16 residency is the ternary `fp16_arithmetic` policy's question** (gh-ocannl-680, refining
  gh-ocannl-516's boolean; config `auto|true|false`, default `auto`, old boolean spellings intact).
  `Numerics.fp16_mode`: `Fp16_auto` is each backend's own resolution, its `fp16_auto_wide`
  constant read through the one predicate `Numerics.fp16_accum_wide ~auto_wide` — CPU computes f16
  in f32 under `narrow_compute_f32`; CUDA and HIP resolve it WIDE since gh-ocannl-2195 (as
  `Fp16_wide`), because their f16-accumulate tensor units narrow at other points than the per-step
  serial loop (the f16 census below), so a narrow default made values depend on the crowned
  schedule; Metal stays narrow (its half tile and serial loop are both per-step, bitwise equal).
  The seeding side reads the same constant from `mma_capability.mma_f16_auto_wide`, so under a
  wide-resolving auto CUDA sm_70-74 admits fragment-only uniform-f16 seeds and withholds
  per-statement seeds, exactly as under `Fp16_wide` (gh-ocannl-2251); sm_75-79 admits both since
  gh-ocannl-2284's m16n8k8 arm. `Fp16_narrow` (`true`) is
  the gh-516 CPU opt-in and, on the GPUs, the
  f16-accumulate arms (what `performance`/`approximate` set). `Fp16_wide` (`false` — note the repurposing: an explicit
  old-style `false` now REQUESTS strict wide) gives f16 accumulators f32 residency on every
  backend, `narrow_compute_f32=false` included: each backend's `accum_prec` widens `Half`, and the
  mma story is per-EMISSION-SCOPE all-or-nothing (gh-ocannl-545, gh-ocannl-836), through the
  `Numerics.fp16_accum_wide` policy predicate and the backend capability's scope list. On CUDA
  sm_80+ the per-statement uniform-f16 statement routes to the f32-accumulate inline-PTX m16n8k16
  arm (the bf16 uniform arm's body parameterized by `m16n8k16_spelling` — the PTX fragment layouts
  are shared by .f16/.bf16; marker `(mma-f16)`, arch floor 80 from `Cuda_mma.arm_floor`), and its
  f16-accumulate wmma combo is gated off. On sm_75-79 it routes to `M16n8k8_f16` instead
  (gh-ocannl-2284; marker `(mma-f16-k8)`, floor 75): m16n8k8's fragments are m16n8k16's first `k`
  half, so the same body renders `depth / 8` halves per instruction, with the same converted `d`.
  `Cuda_mma.f16_wide_arm ~cc` is the one place that choice is made, read by `resolve_arm ~cc` and
  by `capability`'s `mma_f16_wide_acc_scopes`, so the resolver depends on the device's capability
  for this triple alone — it picks among arms, never whether one exists (`cuda_mma_arms`). The
  arm gathers plain operands only (`Cuda_mma.arm_reads_swizzled`): no seed stages uniform f16
  swizzled. NVRTC passes inline `asm` through to PTX unassembled, so an `mma.sync` shape's floor
  is shown by the driver's PTX assembler (`cuModuleLoadDataEx`), not by an NVRTC refusal:
  `cuda_wmma_floor` loads the m16n8k8 witness at sm_75 and has it refused retargeted to sm_70,
  and the m16n8k16 f16 control at sm_80 and refused at sm_75. To execute an older device's arm
  on a newer one, `Cuda_mma.with_resolution_ceiling ~cc` caps only the resolution (acceptance,
  descriptor and nvrtc target keep the device's own capability; no config key or library module
  enters it): `cuda_mma_k8_parity` runs m16n8k8 on sm_120 bitwise against m16n8k16 and the serial
  loop. The persistent-fragment scope is wmma's `__half` x
  `__half` -> `float` fragments behind a converted `d` boundary since gh-ocannl-925 (the
  `wmma-f16-wide` combo, `wc_d_cvt`; see the coordinate-table bullet below); its instruction
  floor is sm_70, independently of the per-statement m16n8k16 arm (gh-ocannl-2251).
  `cuda_wmma_floor` recompiles the freshly rendered converted boundary at compute_75 and checks
  f32 WMMA PTX, with bf16 refused at that target. NVRTC 13.5.37 rejects compute_70; older NVRTC
  is probed there too when accepted. Its `cuda_wmma_floor-missing` alias forces the missing-NVRTC
  arm and checks the same golden while recording environment skips for its claims. No sm_70-79
  execution is implied (the m16n8k8 arm's execution is `cuda_mma_k8_parity`'s, on a later device). Lowering this floor also
  lowers shipping PTX on later devices to compute_75 unless another marker (notably `cp.async`)
  requires 80. Before gh-ocannl-925 the list was `[Mma_per_statement]`, which kept only
  candidates whose emitted accumulator has no enclosing
  reduction loop with extent greater than one. That includes the unstaged rank-2 forms and a staged
  matmul whose padded k-block count is one; a multi-axis matmul's inherited contraction loops, a
  multi-block staged matmul, and a multi-window convolution require `Mma_fragment_scope`. A detected convolution with only extent-one kernel-window loops likewise
  resolves per-statement, though today's affine-fingerprint detector does not recognize a fully
  degenerate 1x1 convolution after lowering erases those loops. Before gh-ocannl-836 the scope-blind
  boolean admitted both scopes: a
  staged discriminator with a 144-element `k` extent, starting at 2048 with +1 per 16-wide tile,
  emitted the inline-PTX arm
  inside the nine-iteration outer loop and returned 2048, while a single wide scope reaches 2057
  and narrows once to 2056. HIP advertises both scopes since gh-ocannl-789 (see the rocWMMA
  d-boundary bullet below). Metal advertises both scopes since gh-ocannl-837: its per-statement and
  persistent-fragment hooks use an f32 accumulator with coordinate-table boundaries (gh-ocannl-1075).
  `Sketch_families.wide_acc_withholds` is keyed on the DESTINATION's storage precision, so
  `(f16,f16,f32-storage)` sites are untouched; `matmul_mma_scope` and `conv_mma_scope` derive the
  scope from the actual outer reduction extents rather than from whether operands happen to be
  staged. Placement enablement applies the same resolver to its unstaged eligibility gate, so a
  device with no applicable wide scope cannot spend its placement budget unlocking an empty
  family. Since gh-ocannl-925 no tensor-core backend trades multi-statement f16 legs under the wide
  policy (CUDA sm_70-74 advertises only the fragment scope). The resolution is per backend — do
  not write code or tests assuming `auto` equals either explicit mode; a test about the narrow
  arms names `Fp16_narrow` (`Test_utils.with_fp16_narrow`), and `accum_width.ml`'s default-policy
  legs name each backend's resolution independently. Pinned by: `accum_width.ml`'s universal f16 legs
  (scalar 2048+1×8 discriminates 2056 wide vs 2048 per-step; matmul parity vs once-narrowed wide
  reference under `Fp16_wide` on every backend — inputs exact in f32 so schedule reassociation
  cannot break bitwise equality), `sketch_family_tree.ml`'s seeding-gate section (mma seeds present
  under default, absent with no wide scope, unstaged-only with the per-statement scope, restored in
  full with both), and
  `hardware_warp_shuffle.ml`'s `Fp16_wide` legs, which execute the path the policy newly makes
  reachable: the f16 warp-shuffle rendering the residency gate refuses under `auto` (next bullet). The reproducible
  profile pins `fp16_arithmetic=auto` (the default, so the profile still changes no math); the
  performance and approximate profiles set `prefer_narrow` (`Fp16_prefer_narrow`, gh-ocannl-2233):
  `true` where the backend admits the narrow side, the backend's own auto where its
  `fp16_narrow_floored` constant floors it. HIP floors it (gfx11's f16-accumulate WMMA misses
  whole-output checksums by 7-82% and runs slower than the wide arm), for its serial residency and
  its arm table alike through `Hip_mma.fp16_accum_wide`; an explicit `true` lifts the floor, so
  HIP's narrow tests keep their reach. The constant rides the descriptor as
  `mma_f16_narrow_floored` for the seeding gates, rendered only when `true` so a non-flooring
  descriptor's cache key did not move. `profile_fp16_floor` pins each profile's resolution per
  backend from the payload text, the explicit escape hatch, and the live resolution under
  `--ocannl_profile`. The CUDA `(mma-f16)` per-statement arm and the scope-boundary
  discriminator were executed on sm_120 by gh-ocannl-836; HIP's two-scope arm was closed by
  gh-ocannl-789, CUDA's by gh-ocannl-925 (sm_120: the staged k=144 leg reads 2056, and 2048 with the
  wmma arm disabled).
- **A wmma fragment's element order is not a contract, so a converted `d` boundary reads it from
  the fragment type itself** (gh-ocannl-925, `Cuda_backend.wmma_d_boundary_lines`; HIP's twin
  `Hip_backend`'s `mma_d_boundary_lines`, gh-ocannl-1064). Copying `x[i]` between an f32 and an f16
  fragment assumes the two types place element `i` at the same coordinate; for `nvcuda::wmma` the
  programming guide calls the mapping unspecified and subject to change, so a copy that validates on
  one GPU proves nothing about the next. rocWMMA says the same: its `fragment` class carries "vector
  elements have no guaranteed order or locality", and the accumulator's register layout is a
  template of `DataT` (`MmaAcc<MmaDim, DataT, ...>` in `rocwmma/internal/io_layout.hpp`). MSL 4.1
  §2.4: "The mapping of matrix elements to threads in the SIMD-group is unspecified", and
  `thread_elements()` is not in the spec at all. Metal's former gh-ocannl-837 cross-type copy
  therefore also rested on an undocumented coincidence (verified only on an M4 Max); its
  gh-ocannl-1075 port uses the same coordinate-table principle, with the Metal details below.
  On CUDA/HIP each lane `load_matrix_sync`s the builtin table `ocannl_wmma_rc16` (entry
  `16*row+col` holds that number) into a fragment of the accumulator's own type, then moves each
  element to or from `d[row][col]` with a scalar conversion. That relies only on `load_matrix_sync`'s
  contract and on the position being fixed per type and lane, which `mma_sync` needs anyway. The
  f32 `d` does not need the trick: it loads the float fragment directly. Pair the value claim with a
  structure claim (no `load_matrix_sync(__mma_fragment_`, no `store_matrix_sync(__mma_dp`, no
  `mma.sync.aligned`), because a per-`k_o` PTX rendering also computes in f32 within each block.
  HIP's port (gh-ocannl-1064) serves both of its wide arms with C casts; `schedule_mma_matmul`'s
  `hip_table_boundary` pins that no 16-bit accumulator fragment is declared and nothing crosses
  `__mma_dp` through rocWMMA's own load/store on those arms. CUDA's bf16 twin went another way
  (next bullet).
- **CUDA's uniform-bf16 fragment scope is the inline-PTX arm's own registers, not wmma**
  (gh-ocannl-1063, `Cuda_backend.mma16_register_scope`). A wmma bf16 -> f32 scope behind this
  boundary would have served only PLAIN staged operands: the autotuner also seeds a `Swizzle_b128`
  twin for exactly this triple (`mma_staged_layouts`), which only `ldmatrix` reads, so that twin
  would have kept the per-`k_o` inline-PTX rendering — narrowing at every block while its plain
  sibling stayed f32, making the crowned twin decide the numerics. Holding `float frag[m/16][n/8][4]`
  in the architected m16n8k16 accumulator layout across the reduction serves both twins with one
  instruction sequence (`Cuda_mma.inline_ptx_d_boundary_lines` converts once per end; no coordinate table, the
  PTX layout is specified). Before it, every staged uniform-bf16 schedule on CUDA narrowed per block
  under EVERY policy although `accum_prec` said f32 — a staged k-split discriminator (256 + 1 per
  later block) read 256, now 264. Before extending a fragment scope, list the staged twins the
  seeding mints for that triple and check each one reaches the new scope. No config key: it is a
  backend-resolution change, and the schedule cache's `codegen` component hashes the whole
  `hardware_limits` record, whose `mma_bf16_wide_acc_scopes` changed on exactly the sm_80+ devices
  whose rendering did, so old winners do not replay.
- **CUDA fp8 staged twins use that same register scope** (gh-ocannl-1073), with
  m16n8k32's identical m16n8 f32 accumulator mapping and direct f32 destination moves.
  The plain and swizzled twins both keep the registers across the outer reduction;
  `schedule_mma_matmul` derives their residency and exact-value checks from `mma_staged_layouts`.
  fp8's `ldmatrix.b16` eligibility remains one-sided: A row-major and B transposed.
  Other shared-swizzled orientations gather bytes through the b128 XOR address map,
  so the row-major staged twin uses `ldmatrix` for A and gathers for B. A gather-only
  statement is tensorized but has no `ldmatrix`; `Cuda_mma.arm_ldmatrix_operands` drives
  load emission, the census and the `mma_operand_loads` capability the cost model reads
  (gh-ocannl-1254), rather than any of them inferring the instruction from the layout.
  `schedule_ldmatrix_matmul` pins both gather-only orientations; `mma_operand_loads` pins the
  capability against the emitted forms.
  Timed (gh-ocannl-1190, sm_120, 16x32x32 tile, 128 k_o blocks): in the resident scope the
  swizzled fp8 twin is 12.2% faster than the plain one (paired ratio 0.8775, every replicate
  under 0.883), unlike the neutral bf16 twin of gh-481. `tune` times both twins, so it needs no
  change. `model_default`'s cost model cannot see the swizzle map, so the twins tie; since
  gh-ocannl-1254 its family search breaks exact ties by operand loads, so the swizzled twin wins
  that tie (training-and-performance.md owns the tie-break). Re-time a layout change with
  the CUDA-only `@benchmarks/runners/ocannl/mma-register-scope-probe` alias, which exports both
  layouts and runs `mma_register_scope_probe_build.sh` plainly and under both
  `--negative-control=a|b` (the swizzled arm with its ldmatrix A, resp. B gather, XOR dropped),
  each of which must fail the dry run: under a K-constant B the A fault summed exactly, so a
  passing dry run alone proves nothing. The B fault has no such blind spot: B is K-row-major, so
  its XOR permutes N within a K row, and dropping it reads another column's bytes.
- **bf16 residency is the ternary `bf16_arithmetic` policy's question** (gh-ocannl-838), the same
  shape as `fp16_arithmetic`: `Numerics.bf16_mode`, `Numerics.bf16_accum_wide`, and a per-format
  capability list `mma_bf16_wide_acc_scopes` read by the same seeding gate
  (`Sketch_families.wide_acc_withholds`, which names the withholding policy in its witness).
  `Bf16_auto` keeps the gh-ocannl-663 table (f32 on CPU and CUDA — on CUDA in every emission scope
  only since gh-ocannl-1063) and resolves as `Bf16_wide` on HIP since gh-ocannl-1051 and on Metal
  since gh-ocannl-2029 (next bullet);
  `Bf16_wide` (`false`) widens every backend's `accum_prec`, swaps HIP's uniform-bf16 rocWMMA arm to
  a `float` accumulator fragment through the gh-ocannl-789 converted `d` boundary (both scopes),
  leaves CUDA's inline-PTX arm alone (f32 in hardware, both scopes since gh-ocannl-1063), and
  swaps Metal's `simdgroup_bfloat8x8` arm to a `simdgroup_float8x8` accumulator behind the
  gh-ocannl-1075 coordinate-table boundary (both scopes, gh-ocannl-923; before it that arm
  declined and the scope list was empty).
  `Bf16_narrow` (`true`) resolves as auto everywhere except HIP and Metal, where it keeps the
  bf16-accumulate arm — and is what the `approximate` payload names, which is how that regime did
  not move when HIP's and Metal's auto went wide; `reproducible` pins `auto`. Why wide: gfx11's bf16-accumulate WMMA is not
  exactly rounded (it rounds toward zero, gh-ocannl-1509) — on gfx1151, `schedule_mma_matmul`'s width-sensitive bf16 leg (32-term sums near
  40, exact in f32) exceeds the half-bf16-ulp narrowing bound by 1.12 under auto and sits inside it
  under `Bf16_wide` (a two-sided claim), and the bf16 k-split discriminator (256 + 1 per later block
  over nine blocks) returns 256 narrow and 264 wide; over a 2048-term staged GEMM
  (`bin/schedule_bench`, bf16) narrow reads 93 where the reference is 536. The flip was measured,
  not assumed (gh-ocannl-1051, drift-controlled A/B, `benchmarks/gh1051_bf16_ab.sh`): the belief
  that f32-accumulate WMMA is free on RDNA3 was WRONG — two of four tensorized cells run ~8% slower
  on gfx1151 and ~6.6% on gfx1102, intrinsic to the f32 arm (a before/after split showed at most ~5
  points on one cell attributable to the gh-ocannl-1064 table boundary), while the serial legs run
  5-21% faster wide. The maintainer took the accuracy. HIP's resolution lives in
  `Ir.Hip_mma.bf16_accum_wide`, the one predicate behind its `accum_prec` and `mma_combo`;
  `Numerics.bf16_accum_wide` still answers only "is the mode `Bf16_wide`", which
  is all the seeding gate needs since HIP advertises both wide scopes. Cache identity follows the
  resolution by derivation (the next bullet); the flip first shipped with a hand-added
  `/bf16-acc-wide` component in HIP's `codegen_tag`, now gone. Pinned by: `schedule_mma_matmul`'s `Bf16_wide` legs and their
  `Bf16_narrow` twins (the only mode that still reaches HIP's narrow arm, so the negative controls
  moved there), `accum_width`'s universal bf16 legs (the default-policy leg pins auto's current
  resolution per backend), `reduction_forms`' independent policy table, `sketch_family_tree`'s
  wide-bf16 seeding claim.
- **A storage-width tensor-unit accumulator does not round like a storage-width serial loop; probe
  the intrinsic before calling a pair width-uniform** (gh-ocannl-2029). Metal's `Bf16_auto` kept
  bf16 residency "mirroring" the `simdgroup_bfloat8x8` arm, on the premise that serial and tiled
  legs then narrow alike — and a tuned mlp_small bf16 crown (`F_sketch[mma-gpu 16x32x0 ...]`)
  moved 23 of 24 losses by 1.3e-4 where the f16 crown was bitwise. Measured on an M4 Max (a
  standalone MSL probe, then `test/operations/mma_bf16_seed_parity`): the bfloat-accumulator
  `simdgroup_multiply_accumulate` sums each 8-deep k block in f32 and rounds to bf16 once per block
  (an intrinsic k-blocked schedule, whether the fragment stays resident or is reloaded each block),
  while the serial `bfloat` loop compiles to a per-step FMA rounded to bf16; f16's tile and serial
  loop on this M4 Max are both per-step half FMAs, bitwise equal, which is why only bf16 split. The
  `simdgroup_float8x8`-over-bfloat arm is an f32 FMA chain in k order whose partials equal the
  serial f32 accumulation bitwise (mixed signs, k up to 256), so Metal's `Bf16_auto` now resolves
  wide through `Metal_mma.bf16_accum_wide` (HIP's gh-ocannl-1051 shape), and every seeded bf16
  `mma-gpu` tile equals the serial rendering bitwise under the default; `Bf16_narrow` keeps the
  narrow pair and is value-changing there by construction. The narrow characterization claims are
  M4 Max evidence for this note, not a contract: re-probe on other Apple GPU families before
  generalizing. A probe that separates the models needs inputs whose PRODUCTS and f32 partials are
  exact (multiples of 1/32 with at most 7 significant bits over k <= 32 here) so per-step,
  per-block and once-narrowed predictions are exact and pairwise distinct; the test derives that
  premise.
- **Metal's wide bf16 accumulation is costly only on simdgroup tiles; `auto` stays wide**
  (gh-ocannl-2150, `benchmarks/gh1051_bf16_ab.sh ... metal`, 16 paired rounds, f32 drift control
  source-proven identical across the arms, `auto`'s GEMM sources proven identical to `false`'s).
  Every row below is the M4 Max (mac-studio, 40-core GPU), macOS 27.2.1; ratios are wide/narrow,
  median (range), control beside. GEMM tiles: `mma_pd1`/`mma_pd2` 1.80 (1.48-2.62) / 1.97
  (1.70-2.70) at n = 1024 (control 1.00 / 0.99), 3.66 (3.43-3.98) / 3.36 (3.17-4.16) at n = 2048
  (control 1.00 / 1.00) -- the cost of the converted destination boundary, not of the float
  accumulator (next bullet). Serial legs: within the control's
  spread at 1024 and for parallel/smem at 2048; regtile 1.135 (1.06-1.31) at 2048 (control 1.02).
  Fastest variant per arm by median (`mma_pd1` narrow, regtile wide), the two schedules paired --
  what a tuner crowning each arm's fastest pays: 1.24 (1.16-1.33) at 2048 (control 1.02,
  0.98-1.07); at 1024 the reading, 1.14 (0.82-1.99), is within the session's drift there (control
  1.02, 0.73-1.38), so no difference is claimed.
  Training: gpt2_mini_train's untuned bf16 step 0.990 (0.940-1.004) (f32 control 0.999) -- its
  untuned plan ships no tile in either arm, so only the serial accumulators move (2 of its 4
  generated sources differ). Tuned training (gh-ocannl-2321, same mac-studio M4 Max, 16 paired
  rounds) was 1.041 (1.008-1.066), with the untuned f32 control at 0.999 (0.989-1.007).
  Each bf16 policy crowned once in its own empty cache. Both shipped a materialize-all
  `F_sketch` and replayed 376 segments, with 26 wide and 34 narrow MMA statements and zero
  scalar fallbacks. That ratio includes the schedules each policy chose in this window.
  With 50 GEMM repeats at n = 1024, the fastest-per-policy ratio was still unresolved at
  1.128 (0.898-1.717), with its f32 control at 1.007 (0.900-1.183).
  Keep `Bf16_auto` wide on Metal. The tuned training cost was 4.1% in this window and the
  n = 2048 tuned GEMM paid about 1.24x. The GEMM's whole-output checksum error was 0.00027 wide,
  0.005-0.0065 on narrow tiles and 0.014-0.034 on narrow serial legs. Wide reduces the error
  18-125x and preserves tile/serial value parity. Narrow stays available as `bf16_arithmetic=true`, which
  the `approximate` profile already pins; no profile payload changed.
- **Metal's wide tile cost is the elementwise destination boundary, not the float accumulator**
  (gh-ocannl-2322, `benchmarks/runners/ocannl/metal_bf16_tile_probe.ml`, one kernel per staging
  over `mm_mma_pd1`'s skeleton, 16 rotated rounds x median of 3 GPU-clock dispatches, ratios paired
  per round). On the M4 Max (mac-studio), macOS 27.2.1, n = 2048, these are the medians (range), and in
  brackets the paired ratio to today's tile. Today's wide tile: 7.55 ms (7.32-8.07), with its source
  duplicated as a drift control at [1.009 (0.98-1.09)]. The same accumulation with no
  boundary takes 1.27 ms. With the boundary through a 64-float threadgroup scratch, it takes 1.32 ms [0.175
  (0.164-0.183)]. The `bfloat8x8` accumulator takes 1.42 ms, and the f32 tile 8.60 ms. The f16 rows
  repeat this: the wide arm with the table boundary takes 7.54 ms, with the scratch boundary 1.31 ms, and the
  `half8x8` accumulator (Metal's `Fp16_auto`) 6.63 ms. That figure does not depend on the timing
  data's subnormal half products: with operands whose products are all normal it was 6.61 ms
  (indicative, non-exclusive run). The probe does not explain it. n = 1024 agrees (scratch 0.215 of today's tile). These are GPU-clock
  probe figures. Both anchors sit about 1.1-1.5 ms below gh-2150's `schedule_bench` host-clock
  readings of the generated kernels (wide 7.55 against ~9 ms, narrow 1.42 against ~2.5 ms), so the
  ratios here are probe-level: today/narrow is 5.3 here against 3.66 there, and scratch/narrow,
  0.93, is not a codegen-level prediction. The boundary is
  `Metal_mma.mma_d_boundary_lines`' `thread_elements()` element loop through
  `ocannl_mma_rc8`, and the probe isolates that boundary as a whole. Unrolling its loop, by
  `#pragma unroll` or with literal indices (no runtime index left in the AIR), still takes
  ~7.9 ms, which rules out runtime indexing as the sole cause. The scratch staging replaces, at
  once, the elementwise accumulator access, the coordinate lookup and the strided device
  addressing, so the probe does not say which of these costs. Elementwise accumulator access is
  the suspect: elementwise adds inside the k loop (`simdgroup_multiply`, then
  `thread_elements() +=`) also run at ~9 ms, though they replace the fused update as well. Float x float fragments are slow in this skeleton whatever
  the input type: f32 tile 8.6 ms, bf16 operands converted to float fragments 11.2 ms, bf16 widened
  into float threadgroup tiles 14.6 ms. Half and bfloat fragments into a float accumulator run at
  ~13 TFLOP/s. Accumulation was checked on exact-premise inputs, against host models the probe shows
  pairwise distinct. Every float-accumulator staging is WIDE (exact, or rounded once at a narrow
  destination) except `hybrid`, which rounds each 8-deep block into a bfloat temporary
  (block-into-f32). On inexact bf16 data, the scratch boundary's output is bitwise equal to the
  table kernel's (the probe compares the two directly); for f16, the probe checks only the
  exact-premise verdict. The narrow models are confirmed: bfloat8x8 block-narrow, half8x8 serial-narrow. So the
  wide arm's tile cost is not inherent: a scratch boundary (per simdgroup) recovers the narrow
  tile's speed at wide values, for bf16 and f16 alike.
- **Literal fragment indices remove the large Metal f32 MMA penalty** (gh-ocannl-2373,
  `metal_bf16_tile_probe --f32-strides`). On mac-studio (M4 Max, macOS 27.2.1), a 2048³
  `mm_mma_pd1` probe took 12.699 ms at stride 32, 11.938–12.647 ms at strides 33/36/40, and
  5.831 ms with direct device loads (zero static threadgroup bytes). Literal fragment indices
  kept stride 32 and the same 8192 threadgroup bytes and reduced the time to 1.711 ms
  (paired ratio 0.134 [0.121–0.143]); half and bfloat inputs with f32 accumulation took about
  1.28 ms. Instruments reported 4352 spill bytes for every timed and warmup dispatch of the
  looped f32 rows, including the direct-device row, and no spill event for the literal f32,
  half or bfloat controls. The f32 literal row removes the two fragment-array allocations in
  AIR, and all rows match a serial f32 reference on exact operands. Production's
  `Metal_mma.k_loop_lines` emits the runtime-indexed fragment loops that the probe mirrors.
  The large gap persists with padding and without threadgroup operand tiles. The stride-36 median
  improvement overlaps the duplicate-baseline ratio range at both measured sizes, so this probe
  leaves production strides in place. Instruments exported no per-shader hardware counter
  samples on this run.
- **Per-simdgroup scratch recovers Metal wide MMA tile speed; `Bf16_auto` stays wide, `Fp16_auto`
  stays narrow on tuned training evidence** (gh-ocannl-2372, `Metal_mma.mma_d_boundary_lines`).
  Replacing `ocannl_mma_rc8`/`thread_elements()` with `simdgroup_load`/`simdgroup_store` through
  a per-simdgroup 64-float slice (`ocannl_mma_dscr[64 * simdgroups]`, 256 B/simdgroup via
  `[[simdgroup_index_in_threadgroup]]` / `[[thread_index_in_simdgroup]]`) preserves bitwise wide
  output (`mma_bf16_seed_parity` 0/1024 mismatches, plus a 2-simdgroup `[32, 2, 1]` converted bf16
  parity + 512 B `staticThreadgroupMemoryLength` check in `schedule_mma_scope_scratch`).
  Measured on the M4 Max (`mac-studio`, 40-core GPU), macOS 27.2.1 (26B131), exclusive Metal
  windows, all ratios paired wide/narrow (median and range), f32 drift controls source-proven
  byte-identical:
  - **bf16 GEMM (`gh1051_bf16_ab.sh --repeats 50`, 16 rounds)**: at `n = 2048`, wide `mma_pd1`
    drops from ~9 ms to `1.695 (1.644-1.867)` ms vs narrow `1.839 (1.808-1.884)` ms, paired
    `0.924 (0.894-1.029)` (f32 control `0.999 [0.997-1.013]`); `mma_pd2` `2.149` vs `1.930` ms,
    paired `1.120 (1.013-1.270)` (control `1.001`). Both arms now crown `mma_pd1`, so the
    fastest-variant cost drops from `1.24x` to `0.924 (0.894-1.029)` with 24x smaller checksum
    error (`0.00027` wide vs `0.0065` narrow). At `n = 1024`, wide `mma_pd1` `0.467` vs narrow
    `0.536` ms, paired `0.920 (0.622-1.231)` (control `1.013`).
  - **bf16 n = 1024 / 2048 in-process mirrored finalists (`bench_bf16_crown.exe`, 16 calls in one
    process via `Bench_retime.retime`)**: resolves gh-ocannl-2321's noisy cross-process `n = 1024`
    reading (`1.128 [0.898-1.717]`). At `n = 1024`, both policies crown `mma_pd1` (`0.298
    [0.294-0.308]` ms wide vs `0.303 [0.278-0.310]` ms narrow, paired `0.984 [0.957-1.069]`, f32
    control `0.998 [0.943-1.033]`; direct `mma_pd1/mma_pd1` confirmation `0.978 [0.938-1.080]`,
    control `0.999 [0.960-1.038]`). At `n = 2048`, wide `mma_pd1` `1.503 (1.482-1.577)` vs narrow
    `1.659 (1.637-1.727)` ms, paired `0.911 (0.872-0.954)` resolved across all 16 pairs (f32
    control `1.000 [0.974-1.009]`).
  - **f16 GEMM (`gh2195_f16_ab.sh --repeats 50`, 12 rounds)**: at `n = 2048`, wide `mma_pd1`
    `1.738 (1.632-1.766)` vs narrow `7.267 (7.212-7.310)` ms, paired `0.238 (0.226-0.243)` (4.2x
    faster; f32 control `0.998 [0.981-1.012]`); `mma_pd2` `2.101` vs `6.857` ms, paired `0.306
    (0.292-0.319)`. Fastest variant per arm (wide `mma_pd1` vs narrow `regtile` `2.013` ms): paired
    `0.864 (0.802-0.899)` (control `0.987 [0.960-1.016]`), with 11x smaller checksum error
    (`0.00018` across all 5 wide variants vs `0.00192` narrow). At `n = 1024`, wide `mma_pd1`
    `0.520` vs narrow `1.187` ms (`0.436 [0.331-0.518]`, control `0.998`); fastest-per-arm wide
    `mma_pd1` vs narrow `regtile` (`0.551` ms) `0.872 (0.720-1.282)` (control `1.018`).
  - **Tuned f16 `gpt2_mini_train` (`gh2195_f16_ab.sh --tuned-training`, 12 mirrored rounds, cold
    searches `4460 s` wide / `4589 s` narrow, 0 contended timings, 0 scalar fallbacks)**: wide
    shipped placement A (`F_saved[204 segs]`, 17 MMA statements) at `88.416 ms` p50 vs narrow
    placement A (`F_saved[203 segs]`, 25 MMA statements) at `87.531 ms` p50, paired wide/narrow
    `1.011 (0.989-1.040)` (wide slower in 8 of 12 rounds) against untuned f32 drift control
    `0.998 (0.992-1.006)` (`66.760` vs `66.872` ms, 5 of 12). Because tuned `gpt2_mini_train` f16
    training does not gain (and Metal's `simdgroup_half8x8` already matches serial `half` FMA
    bitwise), `Metal_mma.fp16_auto_wide` stays `false`; explicit `fp16_arithmetic=false`
    (`Fp16_wide`) provides the fast wide tile on Metal.
- **The f16 tensor-unit narrowing census is measured per backend and family** (gh-ocannl-2151),
  in `test/operations/mma_bf16_seed_parity`. The narrow arm (`Fp16_narrow`) is compared with three
  exact host predictions: rounding per k step, per native intrinsic block, or once at the final
  store. One block and four blocks distinguish the block model from the final-store model.
  The positive operands vary with both indices; `Ll_test.exact_partials` derives that their
  products share a sign and their f32 partials are exact, excluding gfx11's signed-cancellation
  residue. The Dune action pins `fp_contract=true`, so serial twins use explicit FMAs: without
  that pin the original k=16 HIP serial twin differed from its FMA model in 49 cells.
  On gfx1151, HIP rejects all three baseline models. Its measured model rounds per pair of products, with
  even output rows visiting k=0..15 and odd rows k=8..15,0..7 within each native 16-deep block;
  the row is the intrinsic output row (the fixture's row tiles have even height). This ordered
  pair model matches all 2048 cells over both depths, while omitting the odd-row permutation
  misses 244 cells at k=16 and 250 at k=64. These are observations on normal, same-sign data,
  not vendor guarantees about hidden accumulator formats or untested devices. The serial FMA
  rounds per step on the three measured devices. Under `Fp16_narrow` the CUDA/HIP storage-width
  residency alone does not make a tensorized schedule bitwise equal to the serial rendering; that
  is why gh-ocannl-2195 resolved CUDA/HIP `Fp16_auto` wide, where the same fixtures' tile and
  serial loop both equal the once-narrowed model (the test's default-policy legs). Wide fixes the
  width and the single narrowing point, not bitwise equality on general inputs: tensor-unit f32
  accumulation is not an IEEE per-step chain, and `test/operations/f16_accum_ab` bounds the
  difference (one f16 ulp plus the f32 accumulation term) and measures error against f64.
  The test reads the executing device family once from `Context.static_properties` and selects
  expectations from `measured_f16_models`. Missing f16 MMA capability skips the tensor-unit leg;
  an unregistered family with that capability runs and reports model mismatches on stderr, but
  skips the family-model assertion by name. Intrinsic rendering and explicit serial FMA rounding
  remain contracts on every f16-MMA-capable GPU. The ordered-pair host premise runs on every
  16-deep fixture, including cc and CUDA.

| Backend and family | Intrinsic | Probed k | Matching f16 narrowing model |
| --- | --- | --- | --- |
| CUDA RTX 5070 Ti Laptop, sm_120 | WMMA | 16, 64 | Nearest-even once per 16-deep block. |
| HIP Radeon 8060S, gfx1151, unified memory | rocWMMA | 16, 64 | Nearest-even per ordered pair; odd rows exchange the two 8-term halves within each 16-deep block. |
| Metal M4 Max | simdgroup | 8, 32 | Nearest-even per k step, matching the serial FMA. |
| Metal M4 Pro | simdgroup | Unmeasured | Unmeasured. |
| Metal M1 | simdgroup | Unmeasured | Unmeasured. |
| Metal M2 | simdgroup | Unmeasured | Unmeasured. |
| Metal M3 | simdgroup | Unmeasured | Unmeasured. |

- **What a numerics mode RESOLVES to per backend is cache identity by derivation** (gh-ocannl-1117).
  `Schedule_cache.numerics_tag` hashes the configured mode; what the mode means on a backend is a
  second fact, and it moved once with the mode unchanged (HIP's `Bf16_auto`, gh-ocannl-1051).
  `Schedule_cache.codegen_tag` (and so `cache_key`/`placement_key`) takes the compiling context's
  `Context.codegen_capabilities` as a REQUIRED `~capabilities` and hashes
  `Backend_intf.codegen_capabilities_fingerprint`: the record's flags plus its `compute_prec` and
  `accum_prec` — the very functions codegen calls — tabulated over `Ops.all_precs` under the current
  policy. So a resolution change moves the key on exactly the backends it changes, and a backend
  author adds no component by hand; the record pattern names every field, so a new capability field
  fails to compile (warning 9) until it is rendered. No per-backend (mode → resolution) golden:
  every backend's capabilities come from its own `C_syntax_config` through `C_syntax.codegen_capabilities`,
  so derivation reaches all five. The mode-chosen mma ARM is part of the record too
  (gh-ocannl-1153): `codegen_capabilities.mma_arm` answers, per storage triple and emission scope,
  which arm the backend's mma hooks select under the current policy (name, accumulator precision,
  the arch floor the arm itself checks), and the fingerprint tabulates it over every precision
  triple (a backend with no arms, cc and multidev_cc, emits no row, so their keys did not move). It
  exists for CUDA's tf32 gate: the tf32 arm reads f32 storage as tf32 and accumulates at
  the same f32 `accum_prec` reports with the gate shut, so a code change to that gate under an
  unchanged mode moved nothing before. Each backend derives `mma_arm` from the very table its hooks
  dispatch on — CUDA's `Ir.Cuda_mma.resolve_arm`, HIP's and Metal's `mma_accumulator` tables (from
  which their fragment spellings now follow) — so a new arm or a changed gate reaches the key with
  no hand-added component. **CUDA resolves its arms once** (gh-ocannl-1232): `resolve_arm` maps
  (storage triple, policy, emission scope) to one variant (`Inline_ptx` fp8 m16n8k32 / m16n8k16
  bf16|f16, or `Wmma` of five kinds), both hooks `match` on it (an update-only call against a
  `` `Fragment `` destination resolves at `Mma_fragment_scope`, the scope that declared the array),
  and an arm's own conditions decline to the scalar fallback, never to another arm. Floors, markers,
  tiles, accumulators and the `ldmatrix` operand rule are functions of the variant
  (`arm_floor` is the ONLY place the 70/80/89 cutoffs are written); `mma_arm` is its projection,
  `capability` names each entry by the arm it seeds, and `gpu_arch_options` (moved into `Cuda_mma`,
  so `test_cuda_arch_flags` runs everywhere) maps each arm's `(<marker>)` to its floor over
  `all_of_arm`. The one scope-split triple is wide uniform f16 (per statement m16n8k16, fragment
  scope the converted `wmma-f16-wide`) — before, a fall-through. Its marker now floors the nvrtc
  target at compute_80 (it was compute_70 via `nvcuda::wmma`). A new arm is a new constructor:
  every `match` over `arm` fails to compile until it is handled, and `cuda_mma_arms` checks the
  table's shape (no per-statement arm converts its destination, scopes split only there, every arm
  resolves somewhere). `schedule_mma_matmul` and `schedule_ldmatrix_matmul` still read the markers
  they expect in rendered CUDA from `mma_arm` rather than as literals. Pinned by
  `codegen_resolution_identity`: synthetic records (a changed resolution or arm table — an arm
  appearing, another arm, its accumulator, its floor — moves the tag, an extensionally equal
  closure does not; dropping the fingerprint's arm row fails the four arm claims on every backend),
  the live backend over the fp16 × bf16 × narrow-compute × tf32 grid (tag equal iff the TEST's own
  tabulation of the record is equal, both sides populated; on CUDA the tf32 pair is where an
  arm-blind fingerprint fails it), and gh-ocannl-663's width uniformity read off the arm table
  (every uniform-storage arm accumulates at `accum_prec`; skipped where there are no arms).
- **Each tile-MMA backend states its acceptance and its reduction loop once, in its pure module**
  (gh-ocannl-1456): `Cuda_mma.wmma_accepts` and `Hip_mma.accepts` are the one operand predicate
  (layouts, tile divisibility, stride multiples, addressed spaces; CUDA's floor too) every
  statement and fragment-scope site of that backend decides by, a destination being `` `Resident ``
  (update-only) or `` `Addressed ``; and `Cuda_mma.wmma_k_loop_lines`, `Metal_mma.k_loop_lines`
  and `Hip_mma.k_loop_lines` are the loops both hooks render, beside the `operand_fragments` that
  describes them. A new site calls the predicate rather than restating a conjunct; a loop change
  is a change to that function, which `mma_format_arm_tables` counts device-free.
- **Maintainer-approved default-on numerics gate for the untuned GPU split**
  (gh-ocannl-1325, CUDA and HIP since gh-ocannl-1412, Metal since gh-ocannl-2506,
  `gpu_default_split_reduce_min_serial`). It reassociates the long, narrow reductions of a training
  step (bias and layer-norm parameter gradients, the loss sum) into a deterministic tree over
  blocks chosen from the routine alone, and ships ON by default in the exact regime rather than
  in the `approximate` payload: within ~2.4e-6 relative on gpt2_mini_train b256's losses, for
  543 → 391 ms on CUDA; on HIP (minix, b256) within ~2.2e-6 relative as well; on Metal (M4 Max,
  bf16 b8 `gpt2_mini_train`) within `1.9e-4` abs across 6 step losses (bf16 activations), for
  45.58 → 39.83 ms synced / 36.93 → 30.31 ms queued. gh-ocannl-1414 lowered the default threshold to 1024 (the wave coordinator
  approved it on the measurement), which extends it to the batch-8 and long-sequence steps' 1024-row
  reductions: within ~1.1e-6 relative on their losses, for 15.2 → 12.6 ms at b8. The `reproducible` profile pins it at 0. The precedent the decision rests
  on: the default GPU plan's cooperative all-reduces (gh-ocannl-1124) and, under the default
  `autotune_search=true`, the tuner's own split-reduce candidates already reassociate in the
  exact regime.
- **Seeded model MMA admission** (gh-ocannl-1663): `model_default_tensorize` also defaults on
  and `reproducible` pins it off. It lets the analytic model rank legal tensorized matmuls on
  seeded CUDA/HIP, where the matrix instruction can round an f32-accumulating narrow product
  differently from the scalar blocktile. The CUDA/HIP codegen tag hashes the disabled setting
  and keeps existing cache keys at the default. The ranked seed also admits plain staged
  matrix tiles at selected pure narrow products (gh-ocannl-2543). The boundary and the earlier
  blanket-admission regressions are in `docs/agent-notes/scheduling-and-autotune.md`.
- **The `approximate` profile is the one word for the numerics-changing regime** (gh-ocannl-719):
  the `performance` payload plus `tf32_matmuls=true`, `cc_backend_fast_math=true`,
  `cc_backend_fp_contract=fast` and `tune_inline_flips=2`, contract "results differ from the exact
  profiles by the tolerance the benchmark parity envelope names, never in shape or in which
  operations run". A rewrite that changes numerics for throughput (online-softmax attention,
  gh-ocannl-483; Winograd, gh-ocannl-505) gets a key defaulting off, flips it in this payload (pinned
  at its default in `reproducible`), and enters the schedule cache's identity in the same PR: a
  codegen-time gate through the numerics digest (`Schedule_cache.numerics_tag`, classified `Keyed
  "numerics"`), a lowering-time rewrite gate through the code digest (`Code_borne`, since the
  rewritten code carries the decision and a numerics field would split cache entries for routines
  the rewrite never touches). `test_config_consistency` checks the payloads and
  `ocannl_config.reference`'s quote of them; `config_profiles` pins approximate ⊇ performance.
  Every knob the profile flips today is already in the numerics or codegen digest, which is what
  keeps a default-flags run from replaying a winner tuned under the profile. A schedule-time
  gate, which neither digest reaches by construction, is hashed into the codegen tag for its
  nondefault setting and only on the backends it acts on, as `gpu_elide_covered_zeros` is (GPU).
  This keeps pre-existing default keys valid, and `cache_key_agreement` flips it under that scope.
  Benchmark side: `orchestrate.py --profile
  approximate` dispatches the OCANNL cells under `--ocannl_profile=approximate`, the torch cells
  under torch's own defaults (`high` matmul precision, SDPA, `cudnn.benchmark`), gates at
  `PARITY_TOL_APPROX` (looser than every exact envelope), labels every row with its regime, and
  reports whether an approximate row ALSO passed the exact envelope — a rewrite that changes
  nothing measurable is a finding, not a pass. The exact torch CPU eager cell stays the parity
  reference in every regime; the runner reports the profile it resolved (`profile` in the result
  line) and where each approximate-payload key resolved from (`regime_knobs`, via
  `Utils.profile_payload_sources`, so the list is the payload's own), and the sweep refuses a row
  whose claimed regime the runner contradicts — the regime is the resolution of those keys, not
  the profile's name: exact owns only built-in defaults, approximate only the profile, and an
  ambient `OCANNL_TF32_MATMULS=true` or a `reproducible` profile in the environment is a
  REGIME MISMATCH row that names the key and its source.
  Keys OUTSIDE that payload are recorded instead of checked (gh-ocannl-720): the sweep reads its
  ambient `OCANNL_*` environment once, stamps it onto every OCANNL row as `ambient_ocannl_env` and
  prints it in the report header as a JSON object, so a `narrow_compute_f32` or `cc_vector_bytes`
  in the operator's shell — or any key added after the gate was written — is visible in the
  artifact rather than silently part of the measurement; it is a fact about the sweep, so the
  report states it even when every cell failed, and rows that disagree on it are refused rather
  than rendered as two unattributable header lines. Inherited is not applied: a commandline-picked
  profile's payload outranks the environment, so each row also names, under
  `ambient_ocannl_shadowed`, the inherited variables its own command line outranks
  (gh-ocannl-1273), and `--cell-flag KEY=VALUE` is the way to set a payload key per cell — the
  regime gate accepts it as a declared override, never as a leak. That stamp is a prediction from
  the argv and the reference's quoted payload; the runner reports the observation,
  `ambient_ocannl_resolved` (`Utils.inherited_env_key_sources`: every inherited variable
  `classify_env_var` calls a key, with where `profile_key_source` resolved it), and
  `shadowing_check` fails a row whose stamp it contradicts (gh-ocannl-1337). A new way for a
  source to outrank the environment needs `shadowed_ambient` and `predicted_source` taught it, or
  every affected cell goes red — which is the point.
- **A sum's accumulator starts at `+0.0`, not IEEE's additive identity `-0.0`** (gh-ocannl-1457,
  a recorded decision; the maintainer may still overrule it). Two zeros sum to `-0` only when both
  are `-0`, so a `+0` start makes every all-zero sum `+0` on every schedule: zero-fringe padding
  (`Schedule`'s staged `guarded_get` reads `Constant 0.`), Tensorize pad masks and tensor-core
  K-padding add `(+0) * x` terms, `Split_reduce` partials start at `+0`, and vector chains fold into
  the zeroed target. A `-0` start would give `-0` only on schedules adding no `+0` term, so a padded
  seed and the serial loop would disagree in the sign, and no padding value fixes that
  (`(-0) * x = +0` for `x < 0`). It would close a gap only against a serial fold from the first
  element (numpy's reduce), at ~12 correctness sites (`Ops.neutral_elem`; the `Fetch Constant 0.0`
  to `Zero_out` lowering, whose float pattern matches `-0.` by IEEE equality and would silently
  memset `+0`; `prefix_scan`'s neutral; `Split_reduce`; `online_softmax`'s accumulators;
  `Fold_mma`'s score init) and ~20 recognizers keyed on a bit-zero or `Zero_out` start
  (`zero_initializer_target`/`zero_fill_target`, so GPU `elide_covered_zeros`, the localized and
  Privatize seeds, the sketch zero geometry, `online_softmax`'s fused backward), with every
  schedule digest re-keyed. HIP's default `-ffast-math` keeps no signed zeros anyway.
  `test/operations/sum_signed_zero` pins it on every backend (HIP without fast math), with the
  control that the same products `=+`-accumulated into a `-0` target stay `-0`.
- **The floating-point licences are three keys, applied once on the raw lowering** (gh-ocannl-998):
  `fp_contract` (a float `a * b + c` into one `FMA`), `fp_reassociate` (constant reassociation,
  subtraction re-parenthesizing, the multiplication/division interchanges, integer-power
  unrolling) and `fp_finite_math` (the zero identities, which infinities, NaNs and the sign of
  zero contradict), read as `Low_level.Fp_licence.of_config`. The arms live in one first-match
  step function, `Low_level.fp_algebra_step`; the `Rewrites` tier member `Fp_algebra` applies it
  bottom-up per assignment, after `Online_softmax` (contraction would hide `o := o + w * v` from
  the hoist). `simplify_llc` -- after virtualization and again after scheduling -- applies no
  licence: it keeps only IEEE identities (`x * 1`, `x - (+0)`, `x + (-0)`), constant folding and,
  for integer precisions, the unlicensed reassociation the index canonicalizer needs (integer
  folds: gh-ocannl-2018, above). Two things it still changes. Constant folds compute in double and round once at the target, where a kernel
  rounds each operand first: equal for operands representable at the target, not otherwise
  (`(2^24 + 1) - 2^24` is 1 folded, 0 in f32). And a fixed embedded index folds to a `Constant`
  only into a scalar precision: into a `uint4x32` slot it stays an index (gh-ocannl-1468), because
  the conversion is picked by the source precision -- `int32_to_uint4x32` spreads an index over
  four words, `double_to_uint4x32` copies a double's bits -- so the fold would re-key a counter's
  random bits (`uint4x32_fixed_index_parity` pins a counter's two placements bitwise, cc and
  Metal). Simplify enters the operands of the RNG binops like any others, folding only the RNG
  binop itself never (gh-ocannl-1498), so an inlined producer beneath a threefry gets exactly its
  materialized setter's rewrites. In a `uint4x32` slot every operand the renderer reads at the
  slot is simplified AT the slot, whatever its annotation says (`mk_binop` annotates an
  `Embed_index` at the index precision): a threefry's operands, and the child a transparent
  rewrite hands the wrapper's place to (`Identity`, `Arg1`/`Arg2`, a decided `Where`, the unit and
  signed-zero identities, a `Where`'s branches); keyed on the annotation, a fixed counter behind
  any of them folds and draws other bits, in a materialized setter too (`simplify_rng_operands`
  fails that way). A scope of another precision in that slot is not collapsed, since its own
  conversion is part of the value. The lane conversion's operands keep their own precisions; and
  arithmetic at `uint4x32` has no rendering, so its folds are out of scope. So OCANNL never
  contracts an inlined producer with its consumer, and a placement flip cannot change a result at
  uniform f32 with compiler contraction off. `fp_licence_values` (gh-ocannl-2459) states each
  backend's contraction-off pin before creating the context and executes the same witness on cc,
  CUDA, HIP and Metal (`a = b = 1 + 2^-12`, `c = -(1 + 2^-11)`: 0 for either placement,
  `2^-24` fused). The test checks the selected backend's compiler contraction capability before
  executing the witnesses. Backend compilers keep their licences (`cc_backend_fp_contract`,
  NVRTC's `--use_fast_math` implies `--fmad=true`), so production-wide neutrality would need backend
  enforcement too. The trade:
  folds that existed only after inlining (a consumer contracting its producer's product, a scalar
  constant node folding into a quotient, algebra a materializing unroll exposes) are gone. The keys
  are `Code_borne` (the rewritten code carries them; no transform consults them), and the cache
  regime was bumped for the identical digests whose scheduled kernels changed. A raw-tier pow
  unroll must not take a base exact simplification folds to a constant (an `Identity`-wrapped
  constant, a fixed embedded index): the folded product would be computed in double, not at the
  target's multiplication rounding. All three are off by default (no family showed a measured
  speed benefit), on under `approximate` -- `runtest-online_softmax_fp_licences` reruns the
  online-softmax claims with them on -- and pinned off by `reproducible`. The
  development selector `simplify_fp_algebra` (six arm families) is retired with no alias;
  `benchmarks/gh998_cells.py` ablates the three keys, and a result line records each under
  `fp_licences` with its source.
- **A virtualized uniform keeps its own precision's scope wherever its reader's differs**
  (gh-ocannl-1769). The lane-extract form sizes its lane index for the DRAW's precision (8 lanes per
  block at f16), while a conversion renders at the precision of the store holding it, so
  `simplify_llc`'s scope collapse (`rng_collapsible`, keyed on the store precision it threads as
  `~render`) keeps an RNG-carrying scope of another precision. Collapsed, an f16 draw in an f32
  master's initializer read lanes 4..7 of a 4-lane f32 block: undefined behavior that x86/gcc read
  as zeros and `1.4e27` (an infinite loss from step 0) and arm64/clang as other, finite garbage, so
  byte-identical C diverged by platform. It takes a draw narrower than its reader, which
  `Precision_policy` no longer produces for an initializer: it leaves initializer nodes unassigned
  (gh-ocannl-2055), and inference keeps one at least as precise as its parameter
  (gh-ocannl-1967: `Tensor.mark_init_cone` links each float node to the parameter through
  `Tn.follow_prec`, which promotes and never narrows; the linked node answers bottom-up readers
  with its pre-link precision, `Tn.bottom_up_prec`, because the parameter may be inferred from a
  consumer reading that very node -- a plain `update_infer_prec` there is a lazy cycle,
  `CamlinternalLazy.Undefined` at the first force; `init_prec_follows_param` pins both, plus bitwise
  parity of policy-set and hand-set half parameters and policy-assigned double draws that are not
  f32-representable).
  `test_uniform_virtual_lane`'s `draw into` rows, which narrow the draw with
  `Tn.update_prec`,
  pin the parity; diagnosis recipe: run on cc under `debug_check_lane_bounds=true` (gh-ocannl-1867),
  which wraps every lane extract's lane operand in `OCANNL_CHECKED_LANE` and aborts past the block
  of the RENDERED precision, naming the lane, the lane count and the precision on stderr -- or break
  on the kernel under gdb and read its argument buffers. The check is cc's only (a GPU kernel has no
  abort; the backend fact `renders_lane_bounds_check`), and a GPU compile under the key says so once
  per process on stderr instead (`Backends.warn_unchecked_lane_bounds`, gh-ocannl-1990, pinned by
  `lane_bounds_notice`) -- read that line before taking a quiet GPU run as checked. It costs nothing
  off (the kernel text is unchanged) and is in cc's codegen tag when on, in no GPU tag;
  `lane_bounds_check` pins the abort on a hand-built kernel (reading the lane from a materialized
  index buffer so the static rule cannot judge it), and
  `runtest-test_uniform_virtual_lane-lane_checked` reruns the rows under it. Its static twin
  (`Low_level.validate_lane_bounds`, called at `Raise_backend.compile` before rendering,
  gh-ocannl-2412) runs on every backend with no key and refuses any `Mod (_, K)` lane operand with
  fixed integer `K > Ops.vec_unop_lanes` of the rendered precision (pre- or post-simplification,
  naming the node, `K`, the precision and its lane count); `lane_bounds_static` pins it across
  `Ops.scalar_precs`, scopes, projections, fissioned segments and backend `compute_prec`. Buffer
  stores and the lane check share `Low_level.rendered_store_prec` (gh-ocannl-2437). For a local with
  an RNG write, the renderer's scope census pins the declaration, reads and writes to storage
  precision.
  A narrow `Where` condition can widen independently of the enclosing store (gh-ocannl-3078).
  Its `~render` is `None` through homogeneous children, so even a matching draw keeps its local.
  Lowering is backend-independent, so this holds even on a target that computes narrow.
  `lane_bounds_static` compares bare and thresholded packed draws with materialized draws and
  checks the diagnostic on hand-built IR missing the scope. The same rule protects `uniform1`
  and `uniform_at1`. They have no lane index to check, but selecting the single generator
  skips truncation and can change a comparison. For example, a single draw of 0.5625 fails
  `<= 0.5`, while its fp8 draw truncates to 0.5 and passes.
  `scope_collapse_rounding` fixes a packed draw's `Where` condition at single while varying the
  store between single and half. When cc computes half in single, disabling `rng_collapsible`
  drops the scope and loses the subtraction residual. Removing the shared RNG storage pin lets
  the inlined draw keep that residual. On Metal, CUDA and HIP, the subtraction already computes
  in half, and the test checks the lane bits and the scope decision.
  The older float rows are also protected by gh-ocannl-1788's exact-collapse rule. The integer scope
  exactness check (gh-ocannl-1884) independently retains the uint16 draw across widths. The
  isolated controls for these rows and for the render-time RNG check are in
  `test/operations/verdict_ratchet_controls.md`.
- **A free bottom-up node follows its consumers** (gh-ocannl-2028; `docs/precision_inference.md`,
  *Free nodes follow their consumers*). A node nothing in whose bottom-up dependencies states a
  precision (`Tn.stated_prec` is `None`: `Prec_cell`'s `stated` lazy, built by `Tensor.op` over the
  operands' nodes) gets `Tn.follow_prec_if_free` from every consumer, decided when it settles: the
  same promote-only `follow` the init cone uses, so `x_double + (uniform () - 0.5)` draws at double
  and `x_half + noise` keeps single. Every bottom-up operand with a consumer now carries a link (a
  constrained one resolves it to its own value), so its cell holds the consumer's cell: anything
  such a lazy captures must be nodes, never `Tensor.t` -- capturing the operand tensors in `stated`
  kept dropped consumers' children alive (`reclaimed_consumer_zeroing`'s `deep`, `session_growth`'s
  scoped seed), and a cell's settling forces its `stated` so a settled node drops its operand nodes
  (an unforced one kept dead virtual ancestors listed in `moons_demo_variant`'s node headers). `free_op_prec_follows_consumer` pins the matrix and the executed values.
- **A cast rounds at its own precision, whatever its placement** (gh-ocannl-1866). A narrow scope
  over a read it does not widen exactly (`Low_level.narrowing_read`) is what a virtual `Operation.cast`
  twin lowers to. `simplify_llc` keeps it even in a slot of its own precision, and `C_syntax` pins it
  at storage precision like the rng scopes, so the read narrows once and widens exactly where a
  materialized twin's store does. Two halves, because `compute_prec` is what skips the rounding
  twice over: a slot annotated f16 can render at f32, so `Ops.equal_prec scope_prec eval` does not
  make a collapse exact (the default recipe's `Twin_auto` weights read `w[...]` unrounded in every
  f16 consumer before this, forward and backward), and a kept scope used to declare its local at
  `compute_prec`. The simplifier cannot ask which applies: numerics are never in the lowered code
  (gh-ocannl-568), so the scope stays on every backend and the renderer decides what it costs.
  The value renders at that storage precision too, as a materialized copy's does
  (`Low_level.rendered_store_prec`), and not at `compute_prec` first (gh-ocannl-1956): through f32, an f64
  source just off an f32 tie rounded twice, so `1.125 + 2^-40` read 1 virtual and 1.25 materialized
  in fp8, the double rounding gh-ocannl-648 removed from `double_to_fp8`. Only an f64 source can
  show it, and only where `compute_prec` widens a cast's precision, which among the backends with
  an f64 is cc: CUDA and HIP compute at storage precision and agreed before the fix. The placements
  agreeing is not the backends agreeing; since gh-ocannl-2075 every f64 narrowing rounds once on
  every backend with an f64, so `f64_master` claims the value at half, bf16 and fp8 alike.
  The rule is the read, not `Operation.cast`: `Precision_policy` stores a model's batch slice f16
  over f32 data, a virtual node of the same shape, so it rounds too. That is why a recipe run moves
  even with materialized twins, and why such a comparison needs the slice materialized as well:
  before the fix, materializing `batch_x` beside the twins reproduced the fixed code's losses
  bit for bit, while Metal's never moved. Limits: only a read (the next bullet is the policy for
  everything else). An accumulator opened by a narrowing init keeps its
  residency (the census needs every `Set_local` to be the read), but the init itself renders at
  storage precision and widens exactly into it (`set_local_value_prec`, gh-ocannl-2076): before,
  it rendered at `compute_prec`, so on cc a virtual `s =: src; s =+ ...` started from the unrounded
  f32 (or f32-rounded f64) source where a materialized one started from its store's rounding;
  `narrow_accum_init` pins both sources, both slots and all three placements. `mixed_prec_twin_rounding` pins all three placements
  at each narrow precision with exact claims, and `Context.placements` reads what the compile
  resolved; `scope_collapse_rounding`'s cast shapes compare bitwise against a materialized node.
- **A cast rounds in the expression, and on a tile in the pack** (gh-ocannl-1975). A kept scope hid
  its read from `serial_kernel_of` (a scope body is another path to `Affine.same_statement`), from
  `Tensorize`, `gets` and the vectorizer, so `simplify_llc` turns a single-assignment scope over a
  plain load, or over another rounding, into `Round_read (read, t)` (gh-ocannl-2871; formerly
  `Unop (Ops.Round_prec, (read, t))`): the read at exactly `t` in one step, then into the slot.
  Its operand is a closed mutually recursive `Low_level.read` variant (`Read_get`,
  `Read_get_dynamic`, `Read_merge_buffer`, `Read_local`, `Read_local_scope`, `Read_constant`,
  `Read_constant_bits`, `Read_round`), so arithmetic cannot be placed under a rounding at compile
  time (`Ops.Round_prec` is removed from `Ops.unop`; `map_scalar_children` takes a typed `~read`
  callback). It is a required conversion, not a numeric decision: lowered code stays free
  of `compute_prec` (gh-ocannl-568). What stays a scope, pinned by the census: dynamic, merge-buffer
  and local reads, multi-statement bodies, accumulators, and any `uint4x32` slot. A `Round_read`
  goes away in exactly two places. At the root of a store of `t`, whose conversion is that rounding,
  and never because a slot's ANNOTATION says `t`, which was gh-ocannl-1866's bug. And in `Stage`,
  since seeding is not shipping: a `Tile_mma`'s operands are a node and indices with nowhere for an
  expression, `Tensorize` refuses anything but a bare `Get` (keep that: admitting a wrapper makes the
  tile read the unrounded value and diverge from its fallback), and a per-element rounding in the
  register tile would cost a narrow and a widen per column in the k-loop and cannot exist on a GPU.
  So a staged read takes its rounding into the load nest, inside the edge guards, and the tile holds
  the rounded value, at `t` or an exact widening of it. Frozen f32 masters under half twins can
  also round in the host pack (gh-ocannl-2079), before widening into the panel, even when source
  and panel are both f32. `Schedule.hoisted_read_rounding` is the shared admission rule: only
  NaN-free f32-to-half is verified; f64 and bf16/fp8 retain their in-kernel packs because the
  conversions have backend-specific boundaries. Metal's f32-to-half-to-f32 round trip canonicalizes
  NaN payloads differently from the host: a pure conversion/copy exposes that mismatch, while
  multiplication hides it. NaN-bearing masters stay in-kernel; their cache identity differs from
  NaN-free ones only where a half-rounded read needs that admission bit. Digesting an unrounded
  constant or a Stage-minted panel does not force its host-init buffer for this classification.
  `Host_inits.single_nan_free` memoizes the classification per registered buffer, invalidated on
  replacement without retaining its weak key. The link-time lazy re-checks eligibility so a
  replacement after Stage admission cannot bypass the NaN guard. The whole-triple still reads in
  place and is refuted;
  hoisted-grid refuses only a rounded operand it cannot hoist. `operand_prec` is what the
  capability checks judge, `m_a` being
  the master. In lanes `vec_expr` narrows and widens through `vec_bridge`'s own storage bridges into
  a stack array of `t`, so a lane rounds as the serial remainder does; a source computing at another
  width declines, keeping an f64 master one step and serial, and `lane_expr` declines the operator.
  On tuned `mlp_wide` (mac-studio, cc, f16, smoke fixture) arm A's matmul candidates go from 10 to
  56, its winner from a non-tensorized split to a tile. `tile_mma_narrow` drives A, B and both
  through the pack, the seeds and a search against values worked out in the test;
  `cpu_vectorized` compares lanes bitwise with a materialized twin at rounding boundaries.
- **Placement decides a narrow value only where a rendered precision is wider than storage, and that
  is accepted policy** (gh-ocannl-1965; the contract is `docs/precision_inference.md`, *Storage,
  compute and placement*). A virtual narrow node with arithmetic in its body and a virtual
  accumulation have no store, so they stay at `compute_prec` or `accum_prec` of their storage
  precision; only a store and a `narrowing_read` round. A narrow `Constant` is not in that list:
  `simplify_llc`'s closing walk rounds every constant at a narrow-float slot evaluation precision to
  it (`Ops.round_to_prec`, gh-ocannl-2046), after folding, so it reads the same in either placement
  on every backend. That walk checks the literal before it rounds (a literal past fp16's range
  rounds to an infinity, which `exceeds_fp16_cutoff` passes on purpose) and the rounded value after
  (a schedule's re-simplify sees only that one, so a literal rounding onto the cutoff is refused at
  once rather than there), and skips an integer `ToPowOf` exponent,
  which `C_syntax.integer_power_doc` renders as repeated multiplication (rounded, fp8 `x ** 9` would
  become `x ** 8`); `narrow_constant_rounding` executes all three. Do not "fix" a virtual-vs-materialized
  difference there: it is the gh-ocannl-517 trade, a rounding mode at node boundaries was declined
  (reasons and the measured scale: the issue's reconciled-plan comment), and a value test comparing
  placements on a narrow model has to predict from `compute_prec`/`accum_prec`, as
  `narrow_placement_contract` does for every backend and policy. That test also shows the traps
  in the handles: `narrow_compute_f32=false` restores per-operator arithmetic, not a neutral mode
  (accumulators have their own keys; Metal computes fp8 in f32 regardless); a same-precision
  `Operation.cast` is an identity, so it rounds nothing.
  The contract does not explain a difference at f32, or one between schedules of one placement: a
  k-blocked schedule's stored partials are the schedule's (`numerics.mli`).
  **A selection is a read** (gh-ocannl-2811): a narrow node's store whose value only selects --
  a `where` tree whose leaves are reads and literals -- and can select a value that narrows into
  it (a read, or an integer literal it does not hold, judged from the int64) rounds whichever value it selects. Rounding
  commutes with selection, so `Low_level.round_selected_reads` writes the store's rounding as a
  `Round_read` on each read and integer leaf, in the producer's own code at the start of
  `optimize_proc`, before placement: every placement, every reader (whichever arms its replay
  elides) and every later write of the node then observes the stored value. A leaf of the node's
  own precision is rounded too, since it may read virtual arithmetic. Each leaf converts once, so a
  materialized store of an f64 or integer leaf (an int32 load into bf16, say) no longer rounds
  through the compute precision first, and an integer literal keeps its int64 conversion, the
  backend's exact codec. Do not move the decision to the inliner: a reader-side decision made two
  readers of one cell disagree, and an intermediate write stayed unrounded for a later write's
  condition. A `where` with an arm computing anything (`max`, `relu` included) is arithmetic,
  whatever condition reaches the arm (the tree is read as written), and an accumulation is too: both stay under the contract above, and rounding them is
  ahrefs/ocannl#2849's question. Pinned by `narrow_placement_contract`'s selection forms and
  `rounded_read_placement`'s leg 8.
- **HIP's wide-f16/bf16 d boundary reads coordinates from the accumulator type, not from a
  second fragment type** (gh-ocannl-789, rewired by gh-ocannl-1064; `arrayjit/lib/hip_backend.ml`'s
  `mma_d_boundary_lines`). Under `Fp16_wide`/`Bf16_wide` the uniform arm pairs a `float` accumulator
  fragment with the unchanged 16-bit STORAGE destination; neither `load_matrix_sync` nor
  `store_matrix_sync` is type-correct across that mismatch. gh-ocannl-789 staged through a
  destination-typed accumulator fragment and copied `x[i]` across, on the belief that rocWMMA
  derives the accumulator layout from shape and wave size only — wrong per the headers (see the
  coordinate-table bullet above), though right in practice on gfx1151/gfx1102, where both fragments
  dump identical per-`(lane, index)` values. The boundary now loads `ocannl_wmma_rc16` into a
  `float` accumulator fragment and converts each element at its named cell with a C cast (same
  rounding as the old cast), one table load per boundary; no LDS traffic. The combination table and fragment-type spelling are now shared
  by `mma_syntax` and `mma_fragment_syntax` (they were duplicated verbatim, and the two hooks are
  required to accept together), so an arm added to one reaches both.
- **Metal's `simdgroup_matrix` surface also permits a wide-f16 accumulator despite the uniform
  storage-format table** (gh-ocannl-837, `arrayjit/lib/metal_mma.ml`'s
  `mma_d_boundary_lines`). A standalone `MTLDevice.makeLibrary(source:)` probe on an Apple M4 Max
  (40-core GPU, Metal 4, macOS 26.6.2 build 25G83, Swift 6.3.3) compiled and ran half A/B fragments
  with a `simdgroup_float8x8` accumulator. Since gh-ocannl-2372 (replacing gh-ocannl-1075's
  `ocannl_mma_rc8` coordinate-table `thread_elements()` loop, which cost ~6x on Apple M4 Max by
  forcing accumulator fragments out of registers), the converted boundary stages each 8x8 tile
  through a per-simdgroup 64-float slice of `threadgroup float ocannl_mma_dscr[64 * simdgroups]`
  addressed by MSL's `[[simdgroup_index_in_threadgroup]]` and `[[thread_index_in_simdgroup]]`:
  load widens `d` into the slice, `simdgroup_barrier(mem_flags::mem_threadgroup)`,
  `simdgroup_load`, barrier; store reverses the order. No `thread_elements()` touches the
  accumulator and no half/bfloat staging fragment remains. `mma_kernel_prologue` declares the
  uninitialized scratch and per-simdgroup pointer once per kernel, costing `256 * ceil(workgroup_threads / 32)`
  static threadgroup bytes (256 B for a 1-simdgroup kernel); `link_proc` checks the compiled
  kernel's actual allocation. Both scopes
  keep the old `(float)`, `(half)` and `(bfloat)` casts, preserving conversion rounding bitwise.
  `schedule_mma_matmul`'s `metal_scratch_boundary` pins the scratch-staged `simdgroup_load`/
  `simdgroup_store` and forbids `thread_elements()`, `ocannl_mma_rc8` and cross-type copies in both
  wide arms/scopes; `schedule_mma_scope_scratch` pins the 256 B/simdgroup scaling and executes a
  2-simdgroup (`block = [32, 2, 1]`) converted bf16 `Tile_mma` parity check (`staticThreadgroupMemoryLength = 512`).
  The k=144 probe/test makes the
  first 16-wide block contribute 2048 and
  each of the remaining eight contribute 1: residency across the reduction returns 2056, whereas
  narrowing at each block boundary returns 2048. The default policy still uses
  `simdgroup_half8x8`; only `Fp16_wide` selects the mixed accumulator. As on HIP, one shared
  combination resolver (`mma_fragment_types`, keyed on the (a, b, d) STORAGE triple) and boundary
  helper feed both `mma_syntax` and `mma_fragment_syntax`, so their accepted shapes cannot drift;
  every arm must also be advertised in `mma_format_tiles`, or autotune never seeds it.
  gh-ocannl-923 added the mixed-STORAGE triples `(f16, f16, f32)` and `(bf16, bf16, f32)`: the
  float accumulator is the destination's own type, so they load/store `d` directly (no
  coordinate table), are policy-independent, and serve both scopes; and the wide uniform-bf16 arm
  (`Bf16_wide`), `bfloat` operands into a float accumulator with the same converted boundary
  (`d_elem` picks the cast). Executed on M4 Max: bf16 k-split 264 wide vs 256 default; the
  width-sensitive bf16 leg's worst excess over the half-ulp bound -0.0234 wide vs 0.0937 default.
  **A value claim cannot tell Metal's f32-destination tensor unit from its scalar fallback**: the
  fallback for a half-operand, float-destination `Tile_mma` renders `fma((float)a, (float)b, acc)`
  in f32, which is exact wherever the intrinsic is (the f16→f32 k-split returns 2056 on both).
  Discriminate the fallback with the census/structure claim, and give the value claim a NARROW
  accumulator as its negative control (an f16 destination under `Fp16_narrow` returns 2048 in both
  scopes); a half-accumulator mutant of the mixed arm fails the value claims (2048), a declining
  mutant only the structure ones.
- **A test that names the numerics policy runs under every non-default fp16/bf16 mode, daily**
  (gh-ocannl-1104). Membership of `@policy-invariance` is derived by `env_var_deps`
  (`Test_scan.Policy_invariance_scan`, whose header states the reading's boundary): a program whose
  own modules name `Ir.Numerics`, or a `Test_utils` value reaching it (`with_policy` and its
  `with_fp16_*`/`with_bf16_*` wrappers, derived from `test_utils.ml`), and the family stanza in
  `test/operations/dune` is held to that set in both directions. The sweep's `cc-policy-*` and
  `metal-policy-*` units run the alias with one of `OCANNL_FP16_ARITHMETIC=false|true|prefer_narrow`
  or `OCANNL_BF16_ARITHMETIC=false|true` exported (build-and-test.md#the-cross-machine-sweep). The
  ambient record makes every rule rerun under the exported mode, and nothing but these units ever
  exports one, so a leg whose claim is the DEFAULT mode's behaviour pins it --
  `Test_utils.with_fp16_auto`, `with_bf16_auto`, or `with_policy` -- around the compile, or it
  tests another policy under the default's name the day someone runs it so. The first matrix run
  found three such legs: `tile_mma_narrow`'s half-hoisted and tuned legs (half computing in half
  under a narrow mode declines the f32 register tile), `schedule_mma_scope_scratch`'s seeding
  prediction (no uniform-f16 seed under `false`), and `schedule_contraction_nest`'s bf16 structural
  leg (no uniform-bf16 seed under bf16 `false`). A test whose claims are tied to one policy carries
  `; ocannl-policy-invariance: exempt -- <reason>` inside its stanza and leaves the alias, as
  `cc_march_census` does because its bf16 text golden changes with the exported mode. The
  opt-out is whole-stanza, so prefer pinning the legs that need the default. A member under an
  `(enabled_if …)` (`cuda_wmma_floor`) is listed in a second `policy-invariance` alias stanza
  behind the same condition: dune refuses an alias dependency with no rule, so listing it in the
  main stanza breaks the family on every other backend. `reduction_forms` follows the ambient
  policy (gh-ocannl-2403). The serial f16 reference rounds each update when residency is narrow.
  A native half SIMD grid groups terms into chains and lanes, folds them at half precision and
  adds the partial to the seed. Its host reference models those roundings separately, including
  one fold per inner split and fused updates in the RNG grid. An RNG pin still records storage
  residency when it admits SIMD, because the lanes already have that width.
## Warp reductions and hardware ownership
- **The warp-shuffle rendering stages at the residency, and gates on it** (gh-ocannl-682).
  `C_syntax.try_warp_reduce` holds `wred_v_*`, the `__shared__ wred_partials_*` slots and every
  `ocannl_shfl_xor` stage at `accum_prec` of the storage precision, and renders the contribution
  there; the one place the residency meets storage is `fold_total`'s read-modify-write of the
  narrow cell, which carries the single widen/narrow pair (a buffer element type is never
  `accum_prec`'d, so nothing else moves). A bf16 `Workgroup_reduce` on CUDA therefore shuffles
  `float` and computes exactly what its serial rendering does, and no backend needs a narrow
  `ocannl_shfl_xor` overload — the two float/double ones remain the whole ask. The gate is on the
  RESIDENCY, not on storage: f16 under `Fp16_narrow` (and under `Fp16_auto` on Metal), and bf16 on HIP and Metal
  under `Bf16_narrow` (under `auto` their bf16 residency is f32 since gh-ocannl-1051 and
  gh-ocannl-2029, so they shuffle `float` as CUDA does) still raise (`accumulator residency` in the message) rather than gaining an untested narrow-shuffle
  path, since a plain hardware binding would race the accumulator; under `Fp16_wide` the f16
  residency is f32 (gh-ocannl-680), so f16 shuffles float exactly as bf16 on CUDA does. **RNG-bearing contributions are refused too**, but
  only where the residency is actually wider than storage — and the reason is worth holding onto,
  because the first cut of gh-ocannl-682 got it wrong (Codex P1 on staging#461). It rendered
  such a contribution at storage precision and widened it once, reasoning that this preserved
  gh-ocannl-517's draw. It does preserve the draw — but not the *reduction*: the serial rendering of
  an RNG-bearing update is one `try_localize_serial_reduce` explicitly DECLINES to localize, so it
  accumulates in the narrow cell and narrows on every iteration, while the shuffle would have
  accumulated the whole tree wide and narrowed once. That is a change in accumulation WIDTH, not
  association — precisely the property gh-ocannl-682 exists to preserve. The lesson generalizes past
  RNG: **the shuffle may widen only where the serial path widens** — which gh-ocannl-754 then made
  structural (next bullet): the shuffle, the SIMD grid and the localizing serial form all consume
  ONE width decision, and the RNG pin (`Low_level.accum_skip`'s `Skip_accum_pinned`) is one of that
  decision's declines rather than a predicate each rendering remembers to consult. Tests:
  `hardware_warp_shuffle.ml`'s bf16 legs — 32 lanes of `1 + (k mod 11)/128` separate the three
  candidate renderings as 33.25 / 33 / 32.75 (once-narrowed f32 tree, tree staged at bf16,
  per-step read-modify-write), and 128 lanes give 133 / 132 / 129 while also pinning the shared
  slots' element type; its `Fp16_wide` twin legs — the f16 analogue `1 + (k mod 11)/1024`, giving
  32.15625 / 32.125 / 32.09375 and 128.625 / 128.5 / 128.125 — execute the same rendering under
  the wide policy on every backend; since gh-ocannl-2029 the default-policy bf16 legs run the
  two-phase float staging on Metal too (its bf16 residency went wide). The 11-cycle is load-bearing at both widths: at
  f16 a 7-cycle leaves the four-warp staging indistinguishable from the once-narrowed value, and
  deriving the actual XOR-tree association exposed the same collision in the old bf16 fixture.
  When transplanting a discrimination like this, derive it rather than assuming the constants or
  association carry over. Plus the default-policy f16 leg and the bf16 RNG leg for the two
  refusals, and
  `reduction_forms.ml`'s `retype-workgroup-reduce` member, whose availability now asks
  `expected_residency` instead of naming f32.
- **One accumulator-width decision per reduction level, consumed by every rendering**
  (gh-ocannl-754). Before it, the warp-shuffle tree and the SIMD grid recognized an accumulation
  through a single-statement recognizer of their own while the localizing serial form went through
  `Low_level.peel_accum_nest` plus the RNG carve-out, and the two analyses agreed by maintenance:
  gh-ocannl-639 (`Unrolled`) and gh-ocannl-682 (RNG bodies under the shuffle) were the same genre —
  two renderings of one body accumulating at different WIDTHS, so a retype changed the value in its
  low mantissa bits, invisibly at f32 storage. Now `pp_ll`'s `For_loop` arm asks once —
  `decide_accum_width` (type `C_syntax.accum_width`), a wrapper over `Low_level.decide_accum_width`
  since gh-ocannl-1151 made that the decision's one owner, shared with `Schedule.Privatize`: the
  peel over the level's body, then the declines the serial form applies to the base it reaches
  (debug logging, dead level, an RNG-bearing update, in that order) — and every rendering consumes
  the answer.
  `try_localize_serial_reduce` renders it and records it; `try_warp_reduce` and
  `try_vectorize_reduce` take the base only through `statement_accumulation` (a raw update at
  exactly this level, no level or guard between) and, where the decision PINNED it, hold the
  accumulator wide only if the residency is the storage width (`residency_is_storage`: f32 storage
  and every non-widening backend render RNG-bearing reductions exactly as before) — otherwise the
  shuffle refuses loudly and the grid bails to the serial fallback, which keeps the per-step
  narrowing. The census gained `Peel_ceded verdict` for a reduction the shared decision accepted
  and the grid or tree took, so `Context.routine.peel` attributes each rendering's width to that call;
  `reduction_forms` claims it as `Ceded` (retype-vectorized on cc,
  retype-workgroup-reduce on the GPUs) and the pinned members as `Pinned_to_storage`. Two
  consequences to know: (1) an UNGUARDED accumulation nest the shuffle cannot render — inner
  levels, or a schedule-minted scope, under a `Workgroup_reduce` level whose lane index the backend
  binds — is refused loudly instead of falling through to the hardware binding, under which every
  lane read-modify-wrote the shared cell (a silent race before); a GUARDED one takes the binding
  only where the guard PINS the lane to a literal, which is exactly what the explicitly staged
  tree's `if (i == 0)` write is (`hardware_workgroup_reduce.ml`; the binding-legality bullet
  below). (2) A schedule mint
  (`Unroll ~materialize`) DOES scope an RNG-bearing nest, and the rng census then pins that scope to
  storage precision, so its local narrows on every update: a localized FORM at storage width —
  `rng-unroll-mat` pins it, and it is why width is a property of the decision, never of the form.
  The corpus is `reduction_forms`' `rng*`, `sibling-*` and `data-guard-*` members — parity with
  each body's own serial rendering at bf16/f16, with the "RNG-scaled operands discriminate
  accumulator width" control beside the baselines, whose draw is read back from a one-cell kernel
  because no host model of it exists — plus `hardware_warp_shuffle`'s nested-nest leg. Before the
  decision was shared, `rng-vectorized` at bf16 on cc rendered the SIMD grid: the loop-invariant
  draw splatted at compute precision (a different generator from the storage-precision one) and the
  chains accumulated wide — the third sighting, found by the corpus rather than by review. Building
  its f16 legs on Apple Silicon also exposed `Builtins_cc.uint4x32_to_half_uniform` declaring a
  `uint16_t` return where `FLOAT_TO_HALF` yields a `_Float16` under native fp16: the value went
  through an integer (every draw became 0) and the half FMA builtin refused the operand; it returns
  `HALF_T` now. And running those legs on the Linux CI leg exposed a trap one level down: the OCaml
  executable carries a HOST copy of the builtins (`arrayjit/lib/builtins.c`, the `ir` library's
  foreign stubs) under the same names, and on ELF the dynamic linker resolves a kernel's `-fPIC`
  PLT calls against the executable first — so the kernel's `uint4x32_to_half_uniform` bound to the
  host copy, which returns its `uint16_t` in an integer register while the kernel read a
  `_Float16` from `xmm0`: the draw came back as `-0.0`, while every C-side call of the very same
  `.so` was correct. Kernels now link with `-Wl,-Bsymbolic` on ELF (`Cc_backend.kernel_link_flags`),
  binding a kernel's references to its own definitions as macOS's two-level namespace always did;
  the diagnosis recipe is `LD_DEBUG=bindings` on a driver that preloads the executable's stubs.
- **A hardware binding is legal when every store under it owns its cell — the separation query,
  not "mentions the lane"** (gh-ocannl-959, generalizing gh-ocannl-950's race criterion).
  gh-ocannl-754's arm refuses an UNGUARDED nest the shuffle cannot render; everything else the peel
  declined (`Accum_not_a_nest`: a sibling statement, a data-dependent guard, an inner nest, a
  pinned update) falls through to the hardware binding — the correct rendering of the explicitly
  staged tree and a silent race for a store every lane performs to one cell. The rule that tells
  them apart is `Low_level.unseparated_thread_write ~active ~thread ~deferred ~storage`, walked
  over the WHOLE kernel: thread identity is one coordinate per active slot of the launch (a
  `(kind, slot)` some register-bound loop of extent above one occupies), and a store to storage
  the threads share (`Device` by the placements, `Shared`; never a per-thread local array)
  needs a bound loop of every active slot enclosing it and a cell that `Affine.separates`
  the enclosing thread symbols over every loop symbol in scope. The environment is narrowed by
  each enclosing `If` through gh-566's `ienv_narrow_from_cond`, so `If (i < 16)` shrinks the
  radix argument's range and `If (i == 0)` pins `i` to a width-one range the engine already reads
  as one thread. Three consequences that took 13 review rounds to settle by hand and the engine
  settles by construction: mentioning an axis is not separating it (`acc[i + j]` under a bound
  `j` and a bound `i` collides at `(0, 1)`/`(1, 0)`; so does `acc[i + k]` under a bound `i` and a
  SERIAL `k`, which is why every loop symbol is concurrent); a pin is one thread along its axis
  ALONE — a Grid of blocks, a second workgroup dimension, are coordinates the cell must still
  separate, and a pin to a loop index or a memory read narrows nothing; and reads play no part — a
  plain lane-invariant store is a write-write race whatever the bytes, so `s[0] = Arg2 (s[0], 3)`
  is refused like `s[0] += x[i]`. What the rule does NOT judge, deliberately: whether OTHER
  statements' threads touch a pinned cell across a barrier (the tensorized pipeline zeroes its
  output on every lane and stores the tile back from lane 0 across the intrinsic's barrier; a
  companion nest then reads it) — that is dependence analysis over barrier regions, the obligation
  of whoever mints the pin (`Stage`, `Tensorize`) or the binding (the annotator), as it was for
  every unpinned store before; a pairwise check tried in review refused exactly those pipelines. A
  `Grid` axis is not a thread of workgroup-shared storage (one block, one copy). The renderer asks
  it twice, through `refuse_unseparated_thread_write`: `C_syntax.compile_proc` with the kernel's
  thread axes — every axis `bound_register` binds plus cc's pool-parallel outermost Grid loops
  (`current_parallel_grid`: chunks are threads too, and `parallel_grid_safe` judged only local
  arrays; a per-loop binding, so a thread axis but not a launch slot) — deferring the
  `Workgroup_reduce` lanes the shuffle may own (they still COVER their slot), and
  `try_warp_reduce`'s decline arm with the one lane it is about to bind un-deferred. Both raise the
  typed `Schedule_outcome.Cause_at (Backend_codegen, Illegal_schedule {check =
  "hardware_binding_race"})`, one candidate's decline under the autotuner and `Invalid_argument`
  at the `Context.compile` boundary. `validate_parallel` stays structural (its one backend input
  is the shuffle width that decides which barriers and shuffles the renderer inserts, gh-ocannl-1238/1334); the check lives at the binding because a `Workgroup` loop on cc iterates,
  so the reduction-axis-to-`Workgroup` form `reduction_forms` runs cpu-only is legal there and
  refused where a register binds it. A `Tile_mma` is judged through its `fallback`'s stores with
  its own cooperating `lane` excused (gh-ocannl-960), a `Set_dynamic` by its static slots, a
  `Set_from_vec` by its aligned run blocks (base a multiple of the length, else the component is
  opaque), a `Zero_out` as a store of every cell. `hardware_warp_shuffle` pins the corpus on the
  GPUs and the serial values on cc: the refusals (sibling, data guard, pin under a Grid — on cc
  too, where `Context.Cc_backend.pool_parallel_grid` says the grid binds — projection store,
  `acc[i + j]`, plain-`Workgroup` reduction, lane-invariant scatter and vector store, the tile) and
  the renderings (pin alone, same pin twice, outer pin narrowing the reduce level, `If (i < 16)`
  narrowing, extent one, per-thread scratch, the staged form, dead level, false guard,
  `acc[2 i + j]`, lane-indexed scatter, aligned vector runs).
## Register-tile benchmark controls
- **A "packmma" timing is not evidence that anything tensorized.** A `Tile_mma` whose register-tile
  preconditions fail renders the scalar fallback and the run still reports under whatever the
  variant was named — the column extent below the compute vector width is the easiest way in (at
  f32/16-byte vectors the crossover is n = 4; at f16 it is n = 8; on a wider machine the crossover
  follows the DEGRADED width, i.e. the 32-byte floor, not the configured one), but a narrow
  `vector_bytes`,
  mixed operand compute precisions, transposed-B storage, and `debug_log_from_routines` all decline
  too. Check the compiled routine's `Context.routine.mma.tensorization` (gh-ocannl-626 — the
  census travels with the routine; do not bracket `mma_census_enabled` by hand) rather than
  trusting the label; `bin/narrow_gebp_bench` and `bin/schedule_bench` print it on every timing
  line and warn when any statement declined, and `schedule_log_declines=true` gives the per-rule
  reason. This is the same
  "timed is not tensorized" hazard the seeding note above raises, seen from the bench side.
- `bin/narrow_gebp_bench` takes its blocking factors as arguments (`[bm] [bk]` positionally, or
  `--bm=`/`--bk=`), defaulting to 64/256. The packed variants need `n mod bm = 0` and `n mod bk = 0`
  — an n meeting neither still runs the unblocked naive variant, so an arbitrary extent (the sort a
  register-tiling review actually asks about) can be measured against something.
- **Two register-tile geometries are timed from ONE build**, in either bench, with
  `--tile=rm,rn,lanes` or `--rn=N` (`bin/bench_tile.ml`; `--rn=` derives `Register_tile.rm_cap` rows
  and the widest width the machine's file renders at the COMPUTE precision). Before that flag a
  before/after meant editing `Register_tile.default` and rebuilding, which compares two models
  rather than two geometries, and cannot be re-run from a PR body. The requested geometry prints on
  the header line, and one the renderer declines reaches the census bracket as
  `Mma_scalar_fallback` plus a warning naming it — it is never approximated, so the "read the
  bracket, not the variant name" rule above answers the flag too. **Three ways a timing can be
  recorded under a geometry that did not produce it, and the three guards**: the backend has no
  register-tiled rendering at all (a 0-byte `simd_vector`, every GPU backend) or the run's variants
  do not carry `?tile` (`schedule_bench`'s shared branch) — both refused before the header prints;
  the geometry reached the renderer and was declined — the census bracket plus the fallback warning;
  and every tile-bearing variant was SKIPPED (an unschedulable `n`, a degenerate extent) — a
  `NOT MEASURED` verdict and exit 1, read off the merged census's statement count rather than
  enumerated from the skip gates, so a variant added later is covered without listing it. Measured on an M4 Max (NEON,
  `vector_bytes` 16), f16 `--ocannl_fp16_arithmetic=true` n = 512: the tail-bearing `--rn=6`
  (width 48 over 512, a 4-column tail) runs 1.15–1.29 ms against 1.40–1.53 ms for the tail-free
  `--rn=4`, i.e. ~20% — the gh-ocannl-620 reuse-only ranking is right here by well more than the
  bench's timing noise, and `--rn=6` is what `Register_tile.default` picks.
- **A tile's multiply-accumulate is fused unless the backend's compile pins contraction off**
  (gh-ocannl-998, gh-ocannl-1457). `Tensorize` leaves its fallback in the form the contraction
  licence left it, and the renderer decides: `C_syntax`'s `Tile_mma` case fuses every
  accumulation into `d` (`Low_level.fuse_tile_fallback`) unless
  `C_syntax_config.compiler_contraction_off ()` -- a plain `acc + a * b` is contracted or not at the
  compiler's discretion, so only a fused fallback and the register tile's `vec_acc_fma` twin can
  promise equality there. Under a contraction-off compile the fallback renders plain and the
  register tile renders it unfused (`vec_acc_muladd`, f32/f64 only; a narrow compute precision
  declines to the fallback), both the serial loop's two roundings, which the compiler may not fuse
  either. An explicit `FMA` (the IR licence, or a user's `fma`) stays fused, matching a serial loop
  that carries it. Before gh-ocannl-1457 `Tensorize` wrote every floating fallback as an `FMA`, so
  under the reproducible profile (which pins `cc_backend_fp_contract=off` and `cc_vector_bytes=0`, so
  the tile declines to its fallback) a packed seed differed from the serial loop by an ulp on
  non-dyadic data. `tile_fallback_unfused` pins the fallback against a host emulation of the
  two-rounding f32 chain, `runtest-schedule_pad-contract_off` the register tile; restoring the
  unconditional fusion fails both (0x1.8p-11 and 0x1p-10). The same test's GPU leg (gh-ocannl-1834)
  pins the fallback by value on CUDA and HIP under `cuda_fast_math=false` / `hip_fast_math=false`:
  a hand-applied `Tensorize` of an f32 matmul (the CPU seeder offers no f32 tensorized seed there,
  and wmma with tf32 off and rocWMMA both decline f32, so the census reads `Scalar_fallback`),
  equal to the chain bitwise; the unconditional fusion fails it by 0x1.8p-11 on both
  (rog-nv-linux's CUDA, minix-amd-linux's unified-memory HIP). It also states
  `fp_contract=false`: the IR licence's explicit `FMA` would fail the two-rounding oracle under
  any compile pin. `tile_mma_declines` pins the register-tiled census with the contraction
  licence off.
- **The contraction pin is a per-backend fact read off the compile's own option or header builder**
  (gh-ocannl-1457, gh-ocannl-2406): `compiler_contraction_off` is cc's `Cc_backend.contraction_off`
  (`Compiler_options.clang_contraction_off` over the fast-math and contraction flags in compile
  order: `-ffp-contract=off` after `-ffast-math` still pins), CUDA's
  `Compiler_options.nvrtc_contraction_off` (`--fmad=false`, `cuda_fast_math=false`), HIP's
  `clang_contraction_off` over `hip_math_options` (`hip_fast_math=false`), and Metal's
  `Compiler_options.metal_includes_contraction_off` over `Compiler_options.metal_includes`
  (`metal_fp_contract=off`). `MTLCompileOptions` has no contraction property; a pragma in the
  source does it (gh-ocannl-1836). Measured on mac-studio (M4 Max, macOS 27.2.1 Build 26B131,
  Metal front end 32023.922) and macbook-pro (M4 Pro, macOS 27.2.1 Build 26B131, Xcode `metal` CLI
  absent; runtime `newLibraryWithSource`) at MSL 3.1 and 3.2, under the backend's
  Safe-plus-fast-functions, the legacy `fastMathEnabled=false`, Relaxed and Fast, with
  `a = b = 1 + 2^-12`, `c = -(1 + 2^-11)` read from a buffer: the one statement `(a * b) + c`
  returns `2^-24` (fused) bare and under `#pragma METAL fp math_mode(safe)`, and `0` (the serial
  two roundings, cc's value under `off`) under each of `#pragma METAL fp contract(off)`,
  `#pragma clang fp contract(off)` and `#pragma STDC FP_CONTRACT OFF`, at file scope or at the top
  of the kernel body, with no diagnostic. The MSL specification (4.1, section 1.6.3, "Math
  Intrinsics Compiler Options") documents `#pragma METAL fp contract([off | on | fast])` and
  `#pragma STDC FP_CONTRACT OFF`. It ties them to no language version, but documents them beside
  the options of the Xcode 16 / macOS 15 SDKs. The backend's macOS 14 `Legacy` path is unmeasured,
  so `metal_fp_contract=off` emits `#pragma STDC FP_CONTRACT OFF`, the C standard's spelling.
  `tools/metal_contract_probe.swift` reruns the probe in one command, and its exit status is the
  verdict. Split over two statements (`p = a * b; p + c`) it is `0` bare under Safe and legacy --
  Safe contracts within an expression, like `-ffp-contract=on` -- but `2^-24` under Relaxed and
  Fast, which each pragma brings to `0` too. An explicit `fma(a, b, c)` stays fused under the
  pragma. The AIR agrees (`xcrun -sdk macosx metal -S -emit-llvm -fmetal-math-mode=safe`): the bare
  expression lowers to `llvm.fmuladd.f32`, each pragma to a plain `fmul` then `fadd`, and under
  Fast or Relaxed the pragma drops the `contract` fast-math flag. The command line's
  `-ffp-contract=off` gives the same AIR but is no switch for a backend compiling source at run
  time. `metal_fp_contract` (`auto | off`, default `auto`, pinned `off` in `reproducible` and
  stated `auto` in `approximate`, gh-ocannl-2406) gates the pragma because the pin changes every
  Metal kernel's arithmetic and costs (mac-studio M4 Max: 1.02x on a naive 1024^3 f32 matmul,
  0.774 ms bare against 0.792 ms pinned, and 1.69x on an ALU-bound eight-chain `x * m + c` loop,
  1.550 against 2.612 ms, GPU-clock medians of 21 interleaved repeats). Executed through OCANNL on
  both mac-studio (M4 Max) and macbook-pro (M4 Pro): `test/operations/metal_fp_contract` verifies
  the capability flip, header pragma, `(a * b) + c` moving from `0x1p-24` (`auto`) to `0x0p+0`
  (`off`) without kernel-cache aliasing, explicit `fma` staying `0x1p-24`, and a 37-term
  multiply-add chain moving from `max |auto - unfused| = 0x1.8p-11` to `0x0p+0` bitwise;
  `test/operations/tile_fallback_unfused`'s GPU leg now includes Metal (`0x0p+0` on both Macs).
  Only an explicit pin counts, never a toolchain default. Cache identity: cc's tag carries the
  flags, CUDA's `/nvrtc-math:` and HIP's `/hiprtc-math:` the precise switches, and each adds
  `mma-fallback-unfused` under the pin, so a crown timed with the fused tile does not replay;
  Metal's tag carries `Compiler_options.metal_regime_tag` -- `None` on the default modern unpinned
  regime, `metal-math:<legacy>` on macOS 14, and `metal-fp-contract:off/mma-fallback-unfused`
  under `metal_fp_contract=off`. The compile-options tests pin the predicate against each builder.
## SIMD operations and rounding
- **gfx11's WMMA returns the exact sum only when the products share a sign** (gh-ocannl-1420; the
  bf16 builtins, gh-ocannl-1509). The
  raw `__builtin_amdgcn_wmma_{f32,f16}_16x16x16_f16_w32` returns `-2^-24` for `1*1 + 1*(-1)`, on
  gfx1151 and gfx1102 alike, at `-O0` and `-O3`, with no rocWMMA and no OCANNL involved, and so do
  `__builtin_amdgcn_wmma_{f32,bf16}_16x16x16_bf16_w32` (likewise, gh-ocannl-1658). Signed
  small-integer operands miss in most f32 cells by a few `2^-24` at the products' scale, and the
  f16 arm, whose rounding absorbs residues that small elsewhere, misses in exactly its exact-zero
  cells (subnormal multiples of `2^-24`, either sign), in fragment scopes and per-statement tiles
  alike. Operands of one sign (all nonnegative, or all nonpositive) are exact on both widths, f32
  sums up to 53760 included. So a HIP tensorized leg that claims bitwise equality with a serial
  twin needs same-sign operands (`fragment_scope_move_legality` cycles over `[0, modulus)`), and
  signed data needs a stated bound. `tools/hip_wmma_sign_probe.hip` is the standalone reproducer:
  its exit status says whether the same-sign rule still holds on a new target or toolkit, for all
  four builtins (f16 and bf16 inputs, each at both accumulator widths), and it reports the
  mixed-sign cases without judging them. `tools/hip-wmma-probe.sh` builds and runs it at `-O3` and
  `-O0` and ends on a one-line verdict (holds / rounding news / SAME-SIGN RULE BROKE /
  unavailable); `tools/sweep.sh` runs it after every HIP unit whose suite ran (minix's gfx1151 and
  tuf's gfx1102) and says the verdict on the summary, never in the unit's outcome
  (gh-ocannl-1658; it is the first of the sweep's per-backend diagnostic legs, gh-ocannl-1705). Run it by hand after a ROCm upgrade, and extend it to gfx12's
  builtins when a gfx12 box exists.
- **Where a gfx11 WMMA sum is inexact, only the f16 accumulator rounds to nearest even**
  (gh-ocannl-1509 on gfx1151, gh-ocannl-1658 on gfx1102, every row alike; the probe's rounding
  cases, two nonzero products per cell so the sum is the one rounding, report each arm's mode
  beside the recorded one). This identifies the final rounding mode, not every intermediate
  narrowing point: the f16 ordered-pair census above rejects one nearest-even rounding per
  16-term intrinsic block. The bf16 accumulator
  rounds TOWARD ZERO (515 -> 512, 518 -> 516; a mixed-sign f32 residue `1 - 2^-24` comes back
  `1 - 2^-8`), which is why the narrow bf16 arm drifts below its reference (the `Bf16_wide` bullet
  above). Both f32 accumulators behave as an adder with one guard bit and no sticky bit:
  `2^25 + 3` comes back `2^25` where nearest even says `2^25 + 4`. So even on same-sign data a
  HIP tensorized result over INEXACT sums is not the serial twin's correctly rounded value at
  either width: a bitwise claim there needs exact data, as the next bullet says.
- **A HIP bitwise claim rests on two conditions, and a HIP tolerance needs a reason that is
  neither** (gh-ocannl-1432; gh-ocannl-1457, backend enforcement of the licence, builds on this
  rule). The rule, as the sweep applied it:
  - *One sign.* Every product a HIP-tensorized reduction sums shares a sign (half and bf16 operands:
    HIP tensorizes nothing else; f32 and fp8 decline to the scalar fallback). Derive it host-side
    with exactness in one claim, never in prose alone: `Ll_test.exact_partials ~sig_bits` over the
    cells' products (`Ll_test.matmul_products` from the operands' init functions) accepts a cell
    whose nonzero products share a sign and whose magnitudes sum to at most `2^sig_bits` of their
    finest power-of-two grain, so every partial sum of every association is exact (gh-ocannl-1693;
    prose rationales had the magnitudes wrong twice, gh-ocannl-1658). It is sufficient, not
    necessary: a discrimination claim (the data DO leave a width) exhibits the inexact partial sum
    instead. A bench without the per-cell products derives the same two conditions from the operand
    range and keys the sign condition on the census: `schedule_bench` withholds its exact verdict
    from a computation that rendered a tensor unit on HIP while its operands are signed. A
    reduction no gfx11 WMMA runs (f32 or f64 operands) passes `~any_sign:true`, which keeps the
    magnitude bound alone, since that bound is all an IEEE adder needs; `Ll_test.reduction_cells`
    builds the cells of a contraction of any shape from the init functions. Every bitwise claim's
    premise follows the same rule (gh-ocannl-1729): `exact_partials_ratchet`, in
    `@test/operations/scans`, holds a test-source sentence (a comment's or a string literal's)
    holding `partial sum(s)` and `exact`/`exactly`, and no negation word, to a top-level item that
    references `Ll_test.exact_partials` (the item it sits in, or the one a leading comment
    precedes). The sites written before the rule are exact per-file counts there, which the next
    edit of such a file converts. It is a lint over that phrase list: its reader's header,
    `test/support/exact_partials_scan.ml`, states the boundary, and other wordings of the premise
    ("dyadic inputs: any schedule computes the same bits") are its gap, not a pass.
  - *The contraction licence for two kernel shapes over inexact arithmetic.* HIP's clang
    `-ffast-math` contracts `acc + a * b` per kernel, so two kernel shapes (a seed and the default
    schedule, a fission against no fission) round differently whenever a product or partial sum is
    not exact. A bitwise claim between them sets `OCANNL_FP_CONTRACT=true` (both shapes then carry
    an explicit FMA), and on cc also `cc_backend_fp_contract=off`, so gcc cannot contract by its own
    choice (`seeded_default`, `seeded_refine_blocks`, `zero_elision`). Data whose every product and
    partial sum is exact (dyadic, within the precision) needs neither licence: any association and
    any contraction return the exact value. Most tensorized legs take this route.
  - *A tolerance on a HIP tensorized leg names a reason that is not the sign.* Same-sign exact data
    gives bitwise; a residue of a few ulps under a tolerance is the signature of signed data. Never
    loosen a check for one backend: gate that backend on a filed defect and keep it exact
    (gh-ocannl-1420 was handled that way until its root cause was found).
  - *A claim gated on several GPU backends gets a leg on each before merge.* In wave-20261018o three
    master reds came from HIP-only behaviour (half_ops' `-0.0`, two-kernel-shape contraction) under
    CUDA-only legs.
  - The bf16 builtins obey the same rule (the probe covers all four builtins since gh-ocannl-1509):
    with nonnegative operands every bf16 leg of the ledger below is bitwise on gfx1151 and gfx1102,
    both accumulator widths. The bf16-accumulate arm reads the k-split discriminator's tie, 257, as
    256, which nearest-even and toward-zero both give, so that leg cannot tell the modes apart;
    the probe's rounding cases can, and say toward zero.
  - *A bound on an INEXACT HIP tensorized sum is derived from the measured modes, never from
    nearest rounding* (gh-ocannl-1658). Per inexact addition: under one f32 ulp at an f32
    accumulator (no sticky bit: the bits below the guard are cut, under half an ulp, and the guard
    then rounds, up to half more; `2^25 + 3` -> `2^25` errs by 3/4 ulp), one full bf16 ulp at the
    bf16 accumulator (toward zero), and half an f16 ulp at the f16 one (nearest even). The
    gh-ocannl-1658 audit found no HIP bound that needed it: every HIP tensorized claim is bitwise on
    exact same-sign data, and each tolerance in the ledger below bounds a rounding the WMMA unit
    does not perform (the Bf16_wide bound: the `d` boundary's nearest-even narrowing of exact f32
    partials, whose exactness `schedule_mma_matmul` claims host-side from the init functions;
    `qkv_zero_init`: the serial reference's f16 products) or holds under any rounding (the
    Bf16_narrow k-split envelope; the negative controls, which a toward-zero accumulator only
    carries further past their bounds). A new bound over inexact data starts from these modes, and
    from the probe's verdict on the box it runs on.
- **The gh-ocannl-1432 sweep's ledger**, so the next audit of HIP tensorized claims starts from it.
  Each bitwise leg below states its premise as an `exact_partials` claim (gh-ocannl-1693).
  Made bitwise with nonnegative data: `schedule_mma_matmul`'s bf16 legs (`bf32`, `bfu*`; the old
  1e-5/5e-2 HIP tolerances were measured on a signed `mbb`), its staged f16->f32 leg (`approx` on
  HIP), the Bf16_wide bound (its f32-ulp HIP slack is gone, and a bitwise claim against the
  once-narrowed reference joins it), and the half legs' `mbh`; `scan_companion_coverage` leg 4's `z`
  (1e-5); `schedule_batched_mma`'s bf16 legs (5%). Already one-signed, made bitwise:
  `schedule_contraction_nest`'s `out_proj` bf16 leg (5%; its sums never leave bf16's exact range).
  Newly run on HIP, bitwise: `schedule_mma_matmul`'s f16->f32 direct full-product leg and its
  f16->f32 k-split legs. Tolerances that stay, each for a reason other than the sign:
  `qkv_zero_init`'s f16-operand leg (`2^-8` relative: the serial reference may round each product to
  f16, which the tensor unit does not); `schedule_strided_1x1`'s f16 legs (1e-3 absolute on integer
  sums of at least 16, where f16's spacing is `2^-6`, so it admits only exact matches); the
  Bf16_narrow k-split envelope (how a bf16-accumulate unit rounds a tie is the subject, not the
  sign); `scan_companion_coverage`'s softmax outputs (an f32 `exp` chain over two kernel shapes
  without the licence); and the f32 legs at `approx_tol`, which are Metal's reassociating f32 tile
  (HIP declines f32). Not tensorized on HIP and so out of the sign rule, though their inputs are
  signed: `schedule_ldmatrix_matmul` (HIP declines swizzled operands) and `tile_mma_narrow` (no
  `Tensorize` on a GPU). The negative control (the signed operands restored under the bitwise
  claims, on gfx1102) fails every claim with an f32 or bf16 result: the five bf16 legs, the staged
  and the direct f16->f32 legs, leg 4's `z` (5.00000191 for 5 in 5 of 9 seeds) and
  `schedule_batched_mma`'s four. The f16-accumulator claims (`mm_h`, the staged uniform-f16 leg)
  pass even signed, because f16's rounding absorbs the residue outside exact-zero cells, which those
  data lack; one sign keeps them from depending on that. A signed `out_proj` input passes its
  bitwise claims for the same reason at bf16, and fails the derived one-sign premise instead.
- **Negative zero is what breaks a "bitwise equal to the scalar twin" claim** (gh-ocannl-615). Two
  spellings normalized it, both fixed but both easy to reintroduce: a scalar-to-vector splat written
  `((vtyp){0} + x)` returns `+0.0` for `x = -0.0` (IEEE `(+0.0) + (-0.0) = +0.0`), so use
  `Vector_spelling.vec_splat` — an initializer of `lanes` copies of `x`; and a float constant
  printed with `%.16g` alone comes out as the C *integer* literal `-0`, i.e. `+0.0` once cast, so
  print through `C_syntax.c_float_literal`. Neither shows up in ordinary parity tests: `Float.equal`
  reports `-0. = +0.`, and a divergence in the sign of a zero product only survives into a result
  whose accumulator is itself a signed zero. `test/operations/vec_signed_zero` is the regression, and
  its splat legs need an accumulator preloaded with `-0.0` (a zeroed one absorbs the sign) — which is
  why they are an explicit `=+` into an initialized tensor rather than a `schedule_mma_matmul` leg.
  The literal is the CROSS-BACKEND half — confirmed to have corrupted CUDA host data too, not just
  cc — so its leg deliberately runs on every backend while the splat legs are CPU-gated; a
  `Vec_extensions`-only test would have missed it. **A splat must be arithmetic-free, not merely
  value-preserving**: `vec_splat`'s first fix, `x - (vtyp){0}`, is the identity on both zeros but
  still quiets a signaling NaN (`0x7f800001 -> 0x7fc00001` under gcc `-fsignaling-nans`; that it
  usually survives is only the optimizer folding the subtraction away, which nothing requires — the
  same "the compiler will probably do the right thing" dependency `vec_fma_builtin` refuses for
  `a * b + c`). It renders an initializer of `lanes` copies of a bound scalar temp instead, which is
  why the callers bind the operand first. sNaN cannot be tested end to end — host values cross as
  OCaml doubles and the narrowing quiets it — so the structural pins keep both arithmetic spellings
  out by name.
- **gcc rounded fp16 FMAs twice, and that is visible, not theoretical** (gh-ocannl-621).
  `OCANNL_HALF_FMA` had two arms: clang's `__builtin_elementwise_fma`, which rounds once at fp16,
  and everyone else's `FLOAT_TO_HALF(fmaf(...))`, which rounds at float and again at fp16 — so on a
  target with genuine fp16 arithmetic, gcc disagreed with clang and with every GPU backend's
  single-rounding `__hfma` / `fma(half, …)`. It now takes `__builtin_fmaf16` where the ISA has the
  instruction (`__AVX512FP16__` or `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` — exactly what
  `cc_backend`'s fp16 probe calls `Native`), which is also 3-5x fewer instructions, because the
  promoting arm widens and narrows every lane inside the loop. The divergence is not a corner case:
  a single-rounded fp16 FMA and one promoted through float differ on about one triple in ten
  thousand (42039 of 4.1e8 searched), and on one in ~29000 even when all three operands are
  *normal* (3393 of 9.9e7). The tempting dismissal is wrong — `float`'s 24 bits are the `2p + 2`
  that makes double rounding innocuous for a single multiply or add, but an FMA's exact `a*b + c`
  can need far more than 24 bits and the guarantee does not extend to it. A search over well-scaled
  inputs near 1.0 finds zero divergences and reads as a false all-clear. Guard it on the ISA macro,
  never on `__has_builtin`, which always answers yes for `__builtin_fmaf16`: without the
  instruction gcc emits a call to `fmaf16()`, which a glibc need not export at all (verified here
  as a link error).
- **A vector accumulator update must reach the compiler as ONE vector operation** (gh-ocannl-614,
  gh-ocannl-621, fixed). gcc -O3 register-allocated the per-lane `fmaf` loop catastrophically: on
  the packed GEBP shape it unrolled the k-loop and spilled the whole C-tile — 18 insns / 8 vector
  FMAs / 0 stack refs per k step at `-O2` becoming 200 / 4 vector + 48 scalar / 8 at `-O3`, a ~9x
  throughput loss at every storage precision (`bin/narrow_gebp_bench` packmma: 112 → 12.6 GFLOP/s
  at f32, 94 → 10.4 at f16; the earlier claim that f32/bf16 were spared predates the extent-adapted
  tile width). The cause is the lane subscripting itself, not the unrolling: straight-line lane
  stores, a lane-indexed scratch array, a `(vtyp){...}` constructor of per-lane `fmaf` calls, and
  `#pragma GCC unroll 1` all spill the same way, while every form that arrives as one vector op
  costs the `-O2` count at `-O3`. `vec_fma_builtin` therefore adds middle arms to
  `vec_acc_fma` — target whole-vector FMA builtins mirroring clang's `__builtin_elementwise_fma`,
  with the per-lane loop still last. Not `dst = a * b + dst`, which allocates just as well but is
  only maybe-contracted: under `cc_backend_fp_contract=off` gcc emits a mul and an add, and
  `schedule_mma_matmul`'s full-mantissa leg (the only bitwise leg whose products are inexact, hence
  the only one that can see this) then fails.
- **The per-lane arm fails in TWO ways, and the second one is silent.** Besides spilling it can
  SCALARIZE: SLP declines to reassemble the lane loop, so one lanes-wide FMA becomes `lanes` scalar
  ones — a lane-count arithmetic loss with no stack traffic to give it away, which is why the
  census below counts vector and scalar FMAs separately rather than "FMAs". gh-ocannl-621 swept
  every reachable width this way (static census of the innermost FMA-carrying loop of the emitted
  micro-kernel, `-O2` vs `-O3`, insns / vector FMAs / scalar FMAs / stack refs), and the verdict is
  not uniform:
  - **gcc/aarch64 is the worst-affected target and it is every Linux ARM box's default** (Apple
    clang takes the `__builtin_elementwise_fma` arm and never sees any of this). f32 × 4 lanes:
    294 / 8 / 48 / 58 at `-O3` against the builtin's 26 / 16 / 0. f64 × 2 lanes scalarizes
    completely at *both* levels — 0 vector FMAs, 32 scalar.
  - x86 f64 × 2 lanes (16-byte vectors) scalarizes the same way at both levels; f64 × 8 (AVX-512)
    goes 28 / 16 / 0 → 417 / 8 / 96 at `-O3`.
  - f32 × 16 (AVX-512) is the one width where the per-lane arm is *fine*: 31 insns against the
    builtin's 28, no spill, no scalarization. Its row is robustness, not a measured win.
  - At fp16 the vector arm is not where the cost was; see the `OCANNL_HALF_FMA` note below. Once
    that macro rounds once, SLP reassembles the per-lane fp16 loop into exactly what the explicit
    builtin emits, so the fp16 rows are robustness rather than a measured win — but their guards
    have to be the *same* target question as the macro's, or the vector body would round once
    against a scalar peel rounding twice.
  - `vec_acc_combine`'s `Max`/`Min` loop USED to keep the per-lane form, on the reasoning that no
    builtin matches `fmaxf`'s NaN semantics. Both halves of that were wrong and gh-ocannl-649 fixed
    it — the per-lane spelling was not a slow vector loop but a libm CALL per lane, and a faithful
    whole-vector form exists (a mask blend everywhere, gcc's NEON `fmax`/`fmin` = `FMAXNM` on
    aarch64); see the gh-ocannl-649 bullet below for what to expect now. The diagnostic advice here
    is also superseded: `cc_backend_optimization_level=2` does not confirm this class, because the
    calls are there at `-O2` too.
- **`-U__FMA__` does NOT disable the builtin arm of a generated kernel** — `<immintrin.h>`, which
  the prelude includes under `__AVX2__`, re-defines `__FMA__` through `#pragma GCC target("fma")`
  in `fmaintrin.h`, and the definition survives the matching `pop_options`. An A/B run that way
  measures the same arm twice and reads as "the spill is gone"; it cost gh-ocannl-621 a false
  negative before the preprocessed output was compared. Force the per-lane arm by deleting the
  `#elif` lines from the emitted `.c` instead, and keep a positive control: building
  `bin/narrow_gebp_bench` at 97e7d286 (gh-614's parent) still reproduces 12.57 GFLOP/s against
  HEAD's ~128, and its kernel censuses 199 / 52 / 6 at `-O3`.
- **The GPU packed path (`Packed_struct`) has its own precision gate** (gh-ocannl-1295):
  `packed_prec_ok`, not `vector_prec_ok`, which only the `Vec_extensions` renderings
  consult. A packed loop moves whole 128-bit packs and computes each lane as a scalar, so it admits
  half, bf16, f32 and f64 wherever `vec_typ_of_prec` has a full-width pack type, always at full
  width (`packed_lanes`). It also requires that precision to be every store target's STORAGE
  precision, as `lane_expr` requires of every load. Two traps sat behind the old SIMD gate. Metal
  computes fp8 at f32 and stores it as a byte, and the old compute-precision check let
  `fp8_out[i] = f32_in[i] * c` store `float4_t` packs into the byte buffer (confirmed on M4 Max:
  wrong values). And the narrow pack types were not 16-byte aligned; they are now `__align__(16)`
  on CUDA/HIP and `alignas(16)` on Metal, which MSL accepts. A `reinterpret_cast` to a 2-byte-aligned
  struct compiles as a 2-byte-aligned access. `test/operations/gpu_packed_prec` pins both, the
  alignment as a relationship over every cast in the emitted source.
- **A packed lane renders as `pp_scalar` renders the same node** (gh-ocannl-1295): `lane_expr`
  goes through `pp_scalar`'s own operator arms (`pp_scalar_op`), with pack lanes as the operands
  that mention the loop. Every operator goes through the backend's syntax hooks, so lanes get
  Metal's widened half math. A constant integer exponent takes `integer_power_doc`, as the serial
  remainder does. Projections render their selected operand. No contraction happens here; an `FMA`
  is one the lowering made under `fp_contract`. Two cases decline before reaching the shared arms.
  Heterogeneous operators (`Where`'s condition, the uniform-lane extraction) keep operands at their
  own precision. And an operand evaluated only conditionally (a `Where` arm, a `Gated_second` gated
  operand) may not mention the loop: the pack load happens before the lane loop and would make a
  guarded read unconditional. A lane renderer without the integer-power arm moved no value on M4
  Max (Metal `pow` of a negative base at exponent 3 matched `ocannl_powi_f32`), so
  `gpu_packed_prec` pins that arm by its text. Packed vs `Serial`-twin parity is bitwise there
  because every leg's arithmetic is a single operation per lane. A parity leg over `a * b + c`
  would need `fp_contract` on, because HIP's `-ffast-math` contracts per kernel.
## Assembly census and compiler differences
- **CUDA select branchlessness is scoped to the shipping floor PTX target** (gh-ocannl-1822).
  On rog's sm_120 with ptxas 13.4, `branchless_select`'s floor-target census passes, while native
  sm_120 PTX branches on `bs_where_zero`, `bs_relu_gate`, `bs_where_eq` and `bs_where_masked`.
  Their bitwise value claims pass at both targets. The test labels its assembly claims
  `CUDA: floor PTX target only` and records the native-target skips as environment-scoped, with
  the reason on stderr; all applicable value claims still run natively. This scope also covers
  the pool kernel's assembly claim. Keep CUDA's short-circuiting renderer and
  `cuda_facts.select_blend_policy = No_blend`: enabling blending would change both emission and the
  inline fan-in guard's arm-load accounting, which this performance census does not justify.
  A floor-policy pass is not evidence that native PTX stays branchless, nor a timing claim.
- **A device-wide CUDA blend policy trades gains for a sparse equality regression** (gh-ocannl-2281).
  On rog's sm_120 (CUDA toolkit 13.5), `bench_cuda_select` measured both renderings of the same
  scheduled kernels at sm_75 and sm_120 PTX. With six paired rounds and byte-identical controls,
  blending cut the max-pool backward time by 34% and 22%, respectively, and sped up both masks
  for `where_zero` and `relu_gate`. Sparse `where_eq` slowed by 3.8% and 4.1%, beyond the
  control ranges at both targets. CUDA therefore keeps `select_blend_policy = No_blend` at both
  targets. The issue records the per-cell timings.
- **Widths that no local hardware can execute still get checked, three ways.** gh-ocannl-621's
  AVX-512, AVX512-FP16 and aarch64 rows were written on a machine with none of them (QEMU's TCG
  implements neither AVX-512 nor AVX512-FP16 — `query-cpu-model-expansion` on `-cpu max` reports
  every `avx512*` flag false — and no qemu-user was installable without root). What is checkable
  without the hardware: (1) the arm compiles under the target its guard names, and renders exactly
  one fused instruction at `-ffp-contract=off`, with the operand order readable off the asm;
  (2) the builtin is the same call gcc's own `<immintrin.h>` inlines for `_mm512_fmadd_ps` and
  friends, so its semantics are the ISA's; (3) the register-allocation census above, which is a
  compile-time property and needs no hardware at all. A cross toolchain for (1) and (3) on ARM is
  two commands without root: `apt-get download gcc-aarch64-linux-gnu …` then `dpkg-deb -x` into a
  prefix. What that leaves unverified is a wrong *signature*, which is why the new rows carry a
  second guard the shipped AVX/AVX2 rows do not — `__has_builtin`, which on gcc tracks enabled
  target features exactly, so a compiler that spells the builtin differently falls through to the
  per-lane arm instead of failing the kernel compile. (`__has_builtin` is useless for
  `__builtin_fmaf16`: it always answers yes, and without the ISA feature gcc emits a call to
  `fmaf16()`, a symbol glibc does not necessarily export — verified here as a link error. That one
  is guarded on the feature macro.)
- **That three-way check is now a test, not a shell loop** (gh-ocannl-650):
  `test/operations/cc_march_census` compiles the emitted kernel under seven `-march` targets at two
  optimization levels and three vector widths, and censuses the loop carrying each accumulator
  update. The generated `.c` includes only libc headers, so the whole matrix needs a
  toolchain and nothing else. It runs as thirteen actions (gh-ocannl-1502): `emission`, for the
  claims about what was emitted, and one per (emit child, column family) -- `w16_native_host` to
  `w64_wide_foreign`: a (vector width, fp16 setting) child under the host compiler's columns or
  under clang's and the aarch64 cross's -- each with its own golden and
  `runtest-cc_march_census-<piece>` alias, and its per-row table in
  `cc_march_census_kernels/<piece>/rows.txt`; rerun the piece a failing claim names. The ARM columns need a cross gcc, pointed at by `AARCH64_CROSS_GCC`
  and reported through `Verdict.skipped` when absent, so the golden does not depend on the box
  having one. A NAMED `AARCH64_CROSS_GCC` that does not compile fails instead of skipping: CI's
  ubuntu leg names the gcc 13 cross `tools/ci-aarch64-cross.sh` stages from Ubuntu 24.04's archive
  (gh-ocannl-1120; `MAJOR` 14 or 15 stages the others for a local rerun). gcc 13 and 14 failed
  five claims gcc 15 passed until gh-ocannl-1158: aarch64 gcc before 15 lowers
  `__builtin_convertvector` at 4 lanes one lane at a time (hence the X4 bridges' NEON-builtin
  arms), and gcc 13's pre-RA scheduler hoists loads and interleaves stores until NEON's 32
  registers spill (hence `OCANNL_TILE_FENCE`; `-fno-schedule-insns` is the quick test for that
  cause). Two shapes are load-bearing and were each arrived at from their failure. The census
  ordinarily picks the SMALLEST-span loop carrying the construct, identified through the `.loc`
  line numbers `-g` leaves in the assembly rather than guessed from the instruction mix — an outer
  loop dilutes every ratio, and a surviving serial tail is a smaller loop mentioning the same array,
  which is why the fixture's extent is a multiple of `chains * lanes` at every width. fp8 uses the
  immediate outer carrier because its codec contributes an intentional nested loop. The census
  counts vector ops,
  scalar FP ops and libm calls SEPARATELY, never consulting them to select: scoring only what the
  good outcome produces made a fully scalarized loop read as "no FMA loop found", a pass arrived at
  from the failure (gh-ocannl-621). Answering "no loop" is therefore a failure — which is what
  caught `Asm_census` not knowing that gcc spells the aarch64 conditional branch `bne`, not `b.ne`:
  72 rows of silent absence across both ARM columns, reported at once.
- **The census reaches the narrow-storage arms and the GEBP grid too** (gh-ocannl-752). gh-650's
  fixture censused only loops whose storage precision equalled their compute precision, so
  `vec_bridge`'s widening and narrowing arms, `Ops.c_convert_precision`'s bf16/fp8/fp16 codecs and
  `try_register_tile`'s RMxRN grid were in no generated source at all — the compile matrix proved
  nothing about the paths real kernels take. Three additions, each with a trap worth keeping.
  (1) **fp16's compute precision is a per-process POLICY**, not a fact about the format
  (`Numerics.fp16_mode`), so one emission cannot carry both the native-fp16 builtin rows and the
  (fp16, f32) bridge pair: the driver emits under two `fp16_arithmetic` settings and each child
  asks `Numerics.cpu_compute_prec` which side it is on rather than being told a second time through
  the environment. (2) **A `Tile_mma` anchor must name something only the tiled rendering emits**
  (the A-splat binding `tmma_as_0__`, and its B-row load), which is what makes a silently DECLINED
  tiling — the
  gh-ocannl-479 failure mode — report "no loop carried the anchor" instead of censusing the scalar
  fallback under the tile's name. Its rows are also legitimately scalar in part (`rm` A splats per
  k step, measured at exactly 4 on every x86 column with FMA), so they carry a vector-majority
  inequality of their own rather than joining the scalarization claim. (3) **A coverage claim is
  needed where every other claim is an inequality**: a loop that stopped being narrow-storage — a
  flipped numerics default, a lost `vec_bridge` arm — is still a `Vectorized` fold over an array
  called `maxs_bf16` and passes all of them, so the fixture would report coverage it no longer has.
  What closes that is reading the EMITTED SOURCE: every `OCANNL_VEC_WIDEN_*`/`OCANNL_VEC_NARROW_*`
  key `Builtins_cc` defines must reach some kernel (derived from the table, so a bridge added for a
  fourth format fails until the fixture grows), and every loop whose storage and compute precisions
  differ must carry both directions of its `c_convert_precision` pair in its own kernel — the
  source-level attestation fp8 needs because `vec_bridge` has no vector arm for it and converts per lane.
  The emission is its own negative control: the native-fp16 kernel carries the `BFLOAT16` bridge
  pair and neither `HALF` one, the wide-fp16 kernel exactly the reverse. fp8 additionally joins the
  accumulator libm claims: `Asm_census.Smallest_outer_anchor_carrier` selects the smallest loop
  containing its nested per-lane codec, rather than letting that codec answer for the combine
  (gh-ocannl-845); a synthetic libm-bearing combine is the negative control.
- **The census covers every register-tile geometry the tuner can time** (gh-ocannl-948). Beside
  its default-geometry tile, `cc_march_census` emits one kernel per (site, geometry): the
  `Register_tile.default` (requested as `None`) and every `Register_tile.alternatives` seed at
  `n = 512` (gh-614's site) and `n = 99` (a 3-lane partial-vector tail at every f32 width), each
  pass anchored on its B-row load. Three traps it hit. (1) An FMA COUNT cannot tell an unrolled loop
  from a split vector: clang at `-march=x86-64-v4` prefers 256-bit vectors, legalizes a 64-byte
  tile as `ymm` halves and spills, with exactly the FMA count of an unroll by two;
  `Asm_census.counts.vector_fma_bytes` (the summed register widths) is what separates them. gcc
  keeps the tile in `zmm`. (2) The vector-majority inequality is unsound on a one-column tail pass:
  its `rm` A broadcasts are scalar-classified on x86 (`vbroadcastss`), against as few as `rm` FMAs.
  (3) The register demand a geometry can meet is a property of the target's register COUNT, not
  its width: a 16-byte file is 32 registers on NEON and 16 on SSE, where NEON's 4x6 (29 resident)
  spills (gcc: 32 stack references per k step). Each width child therefore pins the register file
  it fits geometries to (`census_registers`), and its 16-byte rows still crowd the x86 columns. Two gcc emission defects were pinned as classes rather than fixed, with a
  claim that fails when one stops reproducing; both are fixed and the list is gone, so the resident
  claim is strict again. The partial-vector tail (`vtyp x = {0}; __builtin_memcpy(&x, p,
  width*elt)`) went through a stack slot every k step; its fix (gh-ocannl-1071) is the lane-by-lane
  crossing below. Keep the store side in view in such a fix: a vector whose address a `memcpy`
  takes stays in memory for the whole loop, so the width-counted STORE after the k-loop kept the
  partial accumulators on the stack too. The narrow-storage widening bridges went through
  general-purpose registers and the stack (fp16 on gcc 15; bf16 at `sapphirerapids` on gcc 13 only).
  Two different gcc lowerings: `__builtin_convertvector` from a `_Float16` vector has no packed
  pattern without AVX512-FP16, so gcc widens each lane through `movq`/`shrq`/`vpinsrw` and a scalar
  `vcvtph2ps`; and gcc 13 zero-extends an 8-byte `unsigned short` vector as a split (two
  `vpmovzxwd`, a `vpunpcklqdq`) whose temporaries spill a 31-register tile. No portable spelling won
  everywhere (a lane initializer beat `convertvector` at 4 lanes and lost at 16 on `sapphirerapids`,
  whose 256-bit preference assembles a `zmm` from `ymm` halves), so the fix (gh-ocannl-1072) is one
  x86 builtin per width, `OCANNL_VEC_WIDEN_{HALF,BFLOAT16}_X{4,8,16}` (`vcvtph2ps`, `vpmovzxwd`),
  named by `C_syntax.vec_widen_macro` and falling back to the portable macro under
  `__has_builtin` -- clang has no `__builtin_ia32_pmovzxwd*` (its intrinsics use `convertvector`,
  which clang lowers well). Check CI's gcc 13 side with the recipe in the next entry.
  The store side had the same fp16 gap (gh-ocannl-1101): `convertvector` from f32 to `_Float16`
  went lane by lane on gcc 13.4 and 15.2 at `x86-64-v3`/`v4` -- one `vcvtps2ph` per lane, 99 in
  the w32 fp16 tile kernel where 12 C-tile registers need 12 -- outside the k-loop, so no loop row
  saw it. `OCANNL_VEC_NARROW_HALF_X4`, `_X8` and `_X16` (`C_syntax.vec_narrow_macro`) are one
  `vcvtps2ph` each. The census reads the probe's conversion COUNT: `vcvtps2ph` is a packed mnemonic even
  when it converts one lane, and from a register gcc isolates the lanes with packed shuffles, so
  `scalar_fp_ops` sees the per-lane form only when the lanes come from scalar loads. bf16 narrowing needed no twin: its integer arithmetic lowers
  whole-vector at each register width on both gccs.
  A golden run only executes the bridge arms its host selects: the `_X<lanes>` arm follows the
  auto-probed `cc_vector_bytes`, and the fallback arms (no `__builtin_convertvector`) are
  preprocessed away on gcc and clang alike. `test/operations/bridge_arm_coverage` (gh-ocannl-1145)
  re-runs `narrow_storage_compute` and `tile_mma_geometry` at each of the widths 16, 32 and 64 the
  target holds (`Cc_backend.auto_vector_bytes`), natively and with `-DOCANNL_FORCE_PORTABLE_BRIDGES`
  in the compiler command (every fallback arm), and reads which arm each kernel compiled into from
  `-dM -E` under `Cc_backend.kernel_compiler_flags`. An arm the target cannot select, or a width
  it does not hold, is an `Environment` skip; X16 executes only on an AVX-512 box (minix).
  The geometry rows were all f32 until gh-ocannl-1102 added bf16 and fp16 storage twins of the
  `n = 99` rows (`rt/n99/bf16/...`, `rt/n99/f16w/...`, f32 compute; fp16 from the wide child). They
  found the gh-1071 class again inside the narrow bridge MACROS: a zeroed temporary plus a
  `LANES * 2`-byte `memcpy` built the tail's B vector in a stack slot every k step (`vmovdqa
  %xmm7, 96(%rsp)`, `movl`/`movw` into it, `vpmovzxwd 96(%rsp)`) on every x86 FMA column and both
  aarch64 targets, and the partial store round-tripped too (`vmovdqa %xmm5, (%rsp)`, `movzwl
  4(%rsp)`). A macro cannot spell a lane initializer for a count it receives as an argument, so the
  fix is in `vec_bridge`: the partial column's storage bits are staged in a whole `ocannl_vec<N>u16`
  (lane initializer in, per-lane extracts out, each staging vector in its own block) and the
  bridge converts that at the full lane count. The lanes are `unsigned short` read and written
  through a `may_alias` pointer even for fp16: staged as `_Float16`, gcc at `sapphirerapids` moved
  an extracted lane through a 2-byte stack slot (`vmovw %xmm1, -2(%rsp)`). The fp16 bridge is
  then handed a `HALF_T` vector bit-cast from the staging one as a whole (a GNU C vector cast), not
  a `HALF_T *` into the `unsigned short` vector: the macro's per-lane fallback arm would otherwise
  access `_Float16`s through the wrong type. Those typedefs are declared in the tile's block ahead
  of its operand pointers, so a node LABELED like one would be shadowed and the pointer's
  initializer would not parse; `C_syntax.get_ident` therefore reserves the whole `ocannl_` prefix
  (`Low_level.get_ident_within_code ~reserved_prefixes`), sending such a label to the `n<id>_`
  form -- a per-lane-count family no exact-name blacklist can list. The store is outside
  every loop, so `Asm_census.attributed_in` reads it by DWARF line attribution: the instructions
  under every `.loc` line that moves the partial column -- its C-tile elements, and each line of
  the staging blocks, found by the locals `C_syntax.partial_staging_idents` names -- which the
  census holds to zero stack WRITES where the pass fits. Writes, not references: the bf16
  narrowing's rounding constants are hoisted loop invariants that gcc reloads at the bridge call
  when the enclosing pass runs out of registers (1 to 3 reads on the fixed rows), while every
  round trip starts with a store (5 to 16 per row before the fix). The same PR made `is_stack_ref` ask for a MEMORY
  operand on x86: gcc omits the frame pointer at `-O2` and allocates `%ebp` as a register, and
  `movzwl (%r14), %ebp` in a bf16 k-loop had read as a 12-reference spill.
- **aarch64 gcc spills the bf16 tile's A column at `-O3` only: the pre-RA scheduler, not the
  widening.** Neither CI nor rog then had an aarch64 cross gcc, so the census's aarch64 columns went
  uncompiled until minix got one; the first run found the 4x6 bf16 tile at 16 bytes spilling two
  accumulators (4 stack references per k step) on both aarch64 targets. The B bridge was already one
  `shll` per vector. The cause is `-fschedule-insns`, which aarch64 gcc 15 enables at `-O3` but not
  `-O2` (adding it alone to `-O2` reproduces). It hoists the four rows' scalar A widenings
  (`ldrh`/`fmov`/`shl`) above the FMAs, and 24 + 6 + 4 live vectors exceed 32. Respelling that
  scalar did not help (GPR shift, `ld1r`+`shll` splat, a memcpy'd `uint32_t`), and packing the
  column into one vector for every target cost x86 a shuffle per row, plus stack references at
  w32/w64. The fix keys it on the ISA: at 4 lanes of f32 the emission calls
  `OCANNL_VEC_WIDEN_BFLOAT16_ROWS_X4` and `OCANNL_VEC_WIDENED_ROW_X4` (`C_syntax.vec_widen_rows_macros`).
  On aarch64 they widen four rows with one `shll`, read back by NEON's by-lane `fmla ..., v.s[r]`:
  45 instructions and no stack on gcc -O2/-O3, 49 -> 43 on clang. Elsewhere they preprocess to the
  per-row text exactly, so x86 codegen is unchanged. `tile_bf16_row_groups` executes every bf16 code
  through the tile against its serial twin; on an arm64 host (the Mac) that runs the packed arm. To
  bisect a flag like this, first cut the tile into a standalone `.c` and count stack references in
  its innermost `fmla` loop: the loop's label moves with the flags, so the census's own `.L` names
  do not carry over.
- **clang 21 aarch64 fp16 register tiles pack the A column** (gh-ocannl-1934).
  Eight resident 4x6 rows in the wide-fp16 census had four real k-loop vector stack
  references: two accumulator spill/reload pairs, not stack-passed pointer arguments
  or frame records. Four independently widened A scalars plus 24 accumulators and six
  B vectors exceed NEON's 32 registers. Empty fences still spill; one packed `fcvtl`
  supplies four FMA lane operands instead. `OCANNL_VEC_WIDEN_HALF_ROWS_X4` selects that
  form only for clang on aarch64 with native half and convertvector support; gcc and
  x86 retain their per-row form (fp16 widens with one `fcvt`, which aarch64 gcc schedules
  without the spill). Keep the reader and resident claim unchanged.
  `tile_bf16_row_groups` covers both formats: all 65536 codes and a padded last
  group against serial execution and an independent exact-value/NaN oracle. On an
  arm64 clang host it executes the new fp16 packed arm.
- **A census reading is a fact about the emission AND about the compiler, and CI runs two of them**
  (gh-ocannl-752). The extended fixture passed on a gcc 15.2 box and was red on BOTH CI legs, in two
  unrelated ways, neither reachable from a gcc-only host. (a) **Line attribution.** A row is found
  by matching the DWARF `.loc` lines inside a loop against the source lines its anchor matches, and
  clang attributes an inlined function's instructions to the CALLEE's lines while gcc attributes
  them to the call site. The bf16 tile's anchor was `tmma_as_0__ = bfloat16_to_single(...)` — a line
  whose only content is a call to a function defined in the same kernel — so on macos-latest no
  `.loc` for it appeared anywhere in the k-loop and every bf16 tile row reported "no loop", failing
  three claims at once. clang folding a bare load into its use does the same to a plain
  `tmma_as_0__ = tmma_a__[...]` under some `-march`es. The fix is a LIST of anchors per row
  including a macro use or a `__builtin_memcpy`, whose instructions no inliner can move; a
  disjointness claim keeps the extra patterns from making two loops answer for each other. Reproduce
  without a Mac: `apt-get download clang-21 libclang-cpp21 libllvm21 libclang-common-21-dev` plus
  the arm64 cross libc, `dpkg-deb -x` into a prefix, and point `AARCH64_CROSS_GCC` at a wrapper
  running `clang --target=aarch64-linux-gnu --sysroot=...` — the two aarch64 columns then exercise
  clang's attribution on arm64. (b) **Whether a whole-vector builtin is lowered whole-vector.** On
  `-march=sapphirerapids`, where `_Float16` is a native arithmetic type, gcc 13.4 (ubuntu-latest)
  lowers the `__builtin_convertvector` that `OCANNL_VEC_WIDEN_HALF` is made of one lane at a time —
  `vcvtsh2ss` per lane, 4/8/16 of them at the three widths — while gcc 15.2 emits one `vcvtph2psx`,
  from identical emission and with the arithmetic packed either way. 18 rows failed "no accumulator
  loop is scalarized" on a claim that was really about the compiler's version. So the claim is now
  two: `vector_ops = 0` (wholly scalar — the gh-621 class, stable across both compilers) over every
  row, and `scalar_fp_ops = 0` over the rows whose bridge THIS toolchain lowers packed, asked by
  compiling that one conversion and censusing it rather than by testing a version. The probe
  compiles the macro the emission calls, from the builtins table (`C_syntax.builtin_definitions`),
  not a copy of its body: since gh-ocannl-1072 the x86 bridge is `vcvtph2ps`, packed on gcc 13 too. Reproduce with
  `apt-get download gcc-13-x86-64-linux-gnu cpp-13-x86-64-linux-gnu libgcc-13-dev` and
  `OCANNL_CC_BACKEND_COMPILER_COMMAND=<prefix>/usr/bin/gcc-13` on the census exe. Neither compiler
  substitutes for the other here. A row first asks for its exact tensor-derived source lines, then
  falls back to the smallest brace-delimited range containing them only when no loop carries an exact
  line. That keeps GCC's established narrow selection while clang's different attribution no longer
  makes x86 `dot` rows disappear; the modeled set is stated as GCC/GAS and Clang assembly on x86-64
  and aarch64, with an ELF/clang attribution probe alongside the existing dialect probes
  (gh-ocannl-844). The ORDER between the two readings needs a fixture of its own -- the clang probe
  pins the case where the exact anchor answers nothing, so the readings never disagree in it --
  which is `anchor_precedence_probe`: a construct whose brace range also names a staging loop GCC
  nested beside the accumulator, shorter than it and therefore what `Innermost` reports as soon as
  the widening fires unconditionally. (c) **How the
  assembler SPELLS a packed instruction.** Apple's arm64 assembler carries a NEON instruction's
  arrangement on the MNEMONIC (`fmla.4s v0, v1, v2`) where GAS carries it on the registers (`fmla
  v0.4s, v1.4s, v2.4s`), so `Asm_census`'s operand rules saw three plain `v` names and classified 34
  of the bf16 tile k-loop's 49 instructions as neither vector nor scalar. Unlike the three earlier
  Mach-O details — dot-less `LBB` labels, the checksummed `.file`, the `;` loop-header annotation —
  this one does not make rows go missing: the loop is found, its span and instruction total are
  right, and only the vector/scalar SPLIT reads zero. So it surfaced as ONE claim failing `0 > 0` on
  `mma/bf16`, the only tile row with no `ldr q0` or `fcvtl v2.4s, v0.4h` for the operand rules to
  catch by accident — `mma/f32` and `mma/f16w` PASSED the same claim on 3 and 10 accidental counts
  out of 28 and 78 real ones. Fixed by reading an arrangement suffix on the mnemonic too (`b.ne` is
  a dot that is not an arrangement, so the suffix is matched against the arrangement list rather
  than merely detected), and the dialect probes now claim the COUNTS of one loop in both spellings,
  not just that it is found — the earlier probe already carried `fmax.4s` and asserted only
  found-ness, which is why the blindness shipped. Reproduce without a Mac: the clang prefix above
  plus `-mllvm -aarch64-neon-syntax=apple`, which reproduces CI's row byte for byte (`insns=49
  vector=0 scalar_fp=0`). The lesson generalizes past this census: a fixture for a foreign dialect
  owes a claim about what was MEASURED, not only about what was found. Every profile also reports a
  residual count for instructions matched by no vector, scalar-FP, libm, or stack classifier; it is
  descriptive because loop control belongs there, but an unknown mnemonic can no longer vanish into
  passing-looking zeroes (gh-ocannl-844).
- **clang is an x86 census column of its own; its first red rows were OCANNL's, one later one
  clang's** (gh-ocannl-1103). `cc_march_census` runs `clang/x86-64-v3`, `clang/x86-64-v4` and
  `clang/sapphirerapids` beside the host compiler's columns (`X86_CLANG` picks the clang). Three
  readings were `Asm_census` misreading clang: `N(%rbp)` counts as stack only in a function that ran
  `movq %rsp, %rbp` (clang keeps a tile's B pointer in `%rbp`); a scalar move from memory is a load
  (clang's `vmovsd` of four fp16 lanes is gcc's `vmovq`); and clang's `label: # @label` defeated the
  bridge probes' own label match, so every fp16 bridge read as per-lane. The fourth was emission:
  under clang's 256-bit preference (`x86-64-v4`, Intel AVX-512 tunings) a 64-byte GNU C vector in the
  function BODY is split into `ymm` halves unless the function carries `min_vector_width(512)`, which
  `C_syntax.compile_proc` now emits as `OCANNL_WIDE_VECTOR_KERNEL` on a kernel whose renderings
  declared a vector wider than 32 bytes (keyed on the rendering, not on `cc_vector_bytes`, so kernels
  that vectorize nothing keep one text on every host). It reaches OpenMP-outlined bodies too.
  clang 18 also scalarized fp16-storage `Max`/`Min` at `x86-64-v3`/`v4`: it folds a floating
  NaN self-comparison back through `vcvtph2ps` onto the half lanes and tests each lane alone.
  `vec_minmax_blend` now tests the widened f32 magnitude bits with integer operations
  (gh-ocannl-1157), so those rows stay under the census's strict scalarization claim. The executed
  `narrow_storage_compute` twins pin NaN preservation and finite/infinite/zero extrema for both
  combines. Reproduce CI's clang without root: `apt-get download clang-18 libclang-cpp18 libllvm18
  libclang-common-18-dev`, `dpkg-deb -x` each into one prefix, and point `X86_CLANG` at a wrapper
  exporting `LD_LIBRARY_PATH` for `usr/lib/x86_64-linux-gnu` and `usr/lib/llvm-18/lib` under it.
## Min-max and FMA lowering diagnostics
- **`Max`/`Min` SIMD reductions were a libm call per lane, on every x86 target** (gh-ocannl-649,
  fixed). The `Vectorized` accumulation loop rendered them as a fixed-trip per-lane loop calling the
  scalar `fmaxf`/`fminf`, on the reasoning that the packed-max builtins have the wrong NaN semantics
  and SLP would reassemble the lanes. SLP never gets the chance: gcc will not contract `fmax` into
  `maxsd`/`maxss` without `-ffinite-math-only`, so each lane compiled to a library call, at every
  `-march` from `x86-64` to `x86-64-v4` and both optimization levels — and at `-O3` the loop was
  fully scalarized besides (x86-64-v3, 64-byte width, f32: 259 instructions, 0 vector ops, 190
  scalar, 64 libm calls, 126 stack refs, against the FMA loop's 20/16/0/0/0 in the same kernel).
  The lesson generalizes past this operator: an opaque CALL cannot be vectorized at any grid size or
  register budget, so the register-pressure reasoning that the comment used to justify per-lane
  spelling was answering the wrong question. Check for calls before reasoning about allocation.
  The replacement is `fmax`'s own definition as a mask blend on GNU C vector comparisons (`a >= b`
  or `b` is NaN selects `a`), which agrees with glibc bitwise over every ordered pair of
  `{±0, ±1, ±inf, ±NaN, ±denormal}` at f32 and f64 except the two cases C leaves unspecified — which
  of `±0` a tie returns, which payload a both-NaN pair returns — and both of those a `Vectorized`
  retype reassociates away regardless. On aarch64 a builtin arm precedes it: gcc's internal NEON
  `fmax`/`fmin` render as one `FMAXNM`, which is IEEE `maxNum` and so exactly `fmax` (the
  NaN-propagating `FMAX` is a different builtin, `__builtin_aarch64_fmax_nan*`). That arm is what
  closes fp16, where gcc scalarizes a 16-bit vector COMPARISON whatever type it is spelled in
  — `_Float16` and `__fp16` alike, at `-O2` and `-O3` — widening every lane to float: 343
  instructions and 172 scalar ops become 9 and 0.
- **On a target with no FMA instruction the FMA is a libm call per element, on BOTH the vector and
  the scalar path** (gh-ocannl-753, documented rather than fixed). Three facts compose into it, none
  of them local to the SIMD emission. The simplifier rewrites every `a*b + c` into `Ternop (FMA, …)`
  (`Low_level`, no config gate); `Ops.ternop_c_syntax` spells that `fmaf(` / `fma(` for every C
  backend; and `vec_fma_builtin`'s x86 rows are guarded on `defined(__FMA__)`, so on a
  compiler WITHOUT `__builtin_elementwise_fma` (gcc) an FMA-less target matches no row and
  `vec_acc_fma` falls through to its per-lane `#else` loop. Under clang the chain never gets that
  far — `OCANNL_HAS_ELEMENTWISE_FMA` is 1, the first arm wins, and LLVM scalarizes the builtin into
  the same `fmaf` calls; same destination, different emitted path, and the distinction matters to
  anyone reading a kernel. Where the target has the instruction the compiler NORMALLY contracts the
  calls into it and none survives — normally, not always: that is the compiler's lowering decision
  and it is not guaranteed at every `-O` the backend can be set to (gcc is reported to keep the
  calls at `-O0` even on an FMA-capable target). Where the target does not have it, each
  stays a CALL — unless the arithmetic is relaxed, `cc_backend_fast_math` being the one setting that
  measurably expands them (under clang) — and by the gh-ocannl-649 lesson one bullet up, an
  opaque call cannot be vectorized, so the loop around it can degrade badly — gh-ocannl-753's census
  has it fully scalarized at `-O3` (64-byte width, f32, `-march=x86-64`: 324 instructions, 0 vector
  ops, 256 scalar, 64 libm calls, 128 stack refs). That census is GCC's, and the amplifier is not
  universal: clang measured here keeps the surrounding loop packed at both `-O2` and `-O3` (26
  packed ops, 0 scalar) while still emitting the per-lane calls. Three traps in reasoning about it, each of which cost this
  note a review round. **Do not name a feature macro as the condition. The condition is whether the
  compiler can lower `fmaf` to SOME fused instruction the target has** — two successive proxies were
  written here and both were wrong, each failing on a real part and each failing the same way, by
  prescribing instructions a CPU cannot execute. `x86-64-v3` was wrong because AMD Piledriver and
  Steamroller (`bdver2`/`bdver3`) carry FMA3 with AVX and no AVX2: already fast, and
  `-march=x86-64-v3` would hand them AVX2 they fault on. `__FMA__` was then wrong because Bulldozer
  (`bdver1`) has FMA4 ONLY — `__FMA4__` and `__XOP__` defined, `__FMA__` absent — and still compiles
  the loop to four-operand `vfmaddps`/`vfmaddss` with zero calls, so it has no cliff either, while
  the `-mfma` remedy that macro suggests selects FMA3 specifically, and **do not talk yourself into
  it being safe behind `-march=bdver1`** — that combination's outcome is COMPILER-DEPENDENT and is
  not settled: defining `__FMA__` is exactly what makes the emitted kernel take the
  `#elif defined(__FMA__)` arm and call `__builtin_ia32_vfmaddps`, for which clang was measured here
  to keep four-operand `vfmaddps` but gcc is reported to emit three-operand `vfmadd132ps`, which a
  Bulldozer cannot execute. (An earlier revision of this note called it safe on the strength of a
  clang probe of a *generic* `__builtin_elementwise_fma` loop — a different code path than the one
  the table emits.) On such a part the architecture flag alone already supplies FMA4, so `-mfma`
  buys nothing there anyway; over an architecture lacking FMA4 it emits FMA3 (`vfmadd132ps` /
  `vfmadd231ps`) outright. A
  consequence worth keeping DISTINCT hides in that last case, and it is COMPILER-CONDITIONAL:
  `vec_fma_builtin`'s x86 rows are keyed on `defined(__FMA__)`, so on a compiler WITHOUT
  `__builtin_elementwise_fma` — gcc — an FMA4-only target matches no builtin row and lands on the
  per-lane `#else`: no libm calls, but precisely the arm gh-ocannl-614/621 measured as gcc's
  spill-or-scalarize hazard. Under clang none of that applies, since `OCANNL_HAS_ELEMENTWISE_FMA` is
  1 and the first arm wins before any `__FMA__` guard is consulted. Escaping the libm cliff and
  taking the good arm are two different questions, and it is gcc + bdver1 specifically that answers
  them differently. (The bdver family is not uniform on the AVX2 half either: Excavator, `bdver4`,
  has AVX2 and FMA3 both — it is bdver1 through bdver3 that cannot execute AVX2.) Ask the
  compiler-and-target pair directly rather than a macro, and **do not hand-build the flags to ask
  it**: `compiler_flags` composes `-O` (`cc_backend_optimization_level`), `arch_flags`, the resolved
  `simd_flags`, `-ffast-math`, `-ffp-contract=` and `-fopenmp`, so a probe omitting any of them
  answers about a different compilation — an explicit `cc_backend_simd_flags=-mfma` makes a bare
  `-march=x86-64` probe report calls the real kernels do not have, and `cc_backend_fast_math` can
  erase calls the probe still shows (measured, f32 × 4 lanes at `-march=x86-64 -O3`: 4 calls, and 0
  once either `-mfma` or `-ffast-math` joins the line). Compile your own small `fmaf` loop under that
  flag set with `-S`, then `grep -E 'call.*fmaf?\b' kernel.s` — name the file LITERALLY: a bare
  `grep` waits on stdin and its empty output means nothing, while WITH the operand a no-match is a
  real negative (exit status 1) — that assembly is clear of the libm cliff, though NOT thereby on the
  good arm: a gcc/FMA4-only kernel takes the per-lane `#else` with no calls to find and keeps the
  spill-or-scalarize hazard, per the paragraph above. A placeholder
  like `<name>.s` is worse, since the shell reads `<` and `>` as redirection and would truncate the
  very file you are inspecting. Match both NAMES and both dialects.
  Double-precision kernels call `fma`, not `fmaf` (`Ops.ternop_c_syntax` emits `fma(` for
  `Double_prec`), so the symbols are `callq _fma` / `callq _fmaf` on clang+Mach-O (measured here)
  and `call fma@PLT` / `call fmaf@PLT` on gcc+ELF (review-reported, no GNU gcc here) — the
  double-precision one has no `f`; an `fmaf`-only pattern finds
  none of a double kernel's calls — measured 0 of 5,
  against 5 of 5 for `fmaf?\b`, on the same `-march=x86-64` object whose calls are `callq _fma`.
  That is the same dialect trap that cost `Asm_census` 72 rows of silent absence in gh-ocannl-650,
  one bullet up. gcc is also reported to keep the calls at `-O0` even on an FMA-capable target,
  where clang measurably does not — which cuts one way only: at the `-O` the build actually uses,
  finding the calls IS the answer about those kernels; what a low-`-O` result cannot support is
  extrapolation to a different level.
  (`-march=<t> -E -dM` prints which macros a target defines: an input to the question, not the
  answer to it.) **Every claim here carries its source class, and that is the discipline this bullet
  cost the most to learn.** Measured = executed on arm64 macOS with Apple clang cross-targeting
  x86_64. Code = read off the expression named, never off its comment — after
  `c_syntax.ml`'s "promises to equal bit for bit" was restated here as a whole-result guarantee the
  renderer does not make (see the rationale below), the rule is that **a comment is a claim by a
  past author, not a specification: cite the code or a transcript, never the comment**. Everything
  gcc-sourced — calls kept at `-O0`, `-ffast-math` not expanding them, the `@PLT` spellings, the
  three-operand `vfmadd132ps`, the fully scalarized `-O3` loop — is from review on gh-ocannl-753 or
  that issue's census, unreproducible here for want of a GNU gcc, and is flagged at each use. To skip the flag reconstruction entirely and read the backend's own logged compile
  command, see the bullet below — it works, at `OCANNL_LOG_LEVEL_CC_BACKEND=9` with a text backend.
  **It is a property
  of the TARGET, not of which arm of the `#if` chain is taken**:
  `OCANNL_HAS_ELEMENTWISE_FMA` carries no target guard, so clang always takes the first arm, and
  LLVM then scalarizes `llvm.fma` into the same `fmaf` calls — "clang, so the elementwise builtin,
  so fine" is wrong. And **it is not reached only by exotic hardware**, nor by anything as tidy as a
  date cutoff — Intel's low-power line (Silvermont, Goldmont, Tremont) and AMD Jaguar (`btver2`)
  define neither `__FMA__` nor `__FMA4__` and reach it under a successful `-march=native`, long
  after Haswell and Bulldozer. On the configuration side: `cc_backend_arch_flags=none`
  (the `reproducible` profile's pin — which also sets `cc_vector_bytes=0`, so only the serial calls
  remain there), an explicitly pinned FMA-less `-march`, or a toolchain that rejects the probed
  `-march=native` (`arch_flags` then falls back to no flag at all) each select such a target on a
  modern host. No x86 hardware is needed to check any of this from an Apple Silicon box: Apple clang
  cross-targets x86_64, so `clang -arch x86_64 -march=<target> -O2 -S` over a four-line
  `__builtin_elementwise_fma` loop counts `callq _fmaf` directly — 4 per iteration at 4 lanes and 8
  at 8 lanes under `x86-64` and `x86-64-v2`, zero under `x86-64-v3`, `bdver2` and `x86-64 -mfma`
  (`vfmadd*`) and under `bdver1` (`vfmaddps`/`vfmaddss`, the FMA4 forms), with the plain scalar
  `fmaf` loop going the same way. **Scope every claim here to the compiler that
  produced it.** All of the above is clang. The one claim that does not survive the change of
  compiler is `cc_backend_fast_math`: clang expands the calls to `mulps`/`addps` under `-ffast-math`
  (verified at `-march=x86-64`), recovering the vectorization at two roundings, but gcc was reported
  in review to keep the `fmaf` call there at `-O3 -ffast-math` — unverified here, this fleet's Macs
  have no GNU gcc, and gcc is the common default since `cc_backend_compiler_command` follows
  `ocamlc -config`. So fast-math is not a portable workaround — and neither is "raise the target",
  which only helps where the CPU HAS an FMA that a conservative target was hiding; on a genuinely
  FMA-less part there is nothing to raise to and changing the arithmetic is the only lever left.
  `cc_backend_fp_contract` is not a lever either way: the calls are fused by construction, and
  `-ffp-contract=fast` leaves every one of them.
  For FLOATING-POINT precisions the cliff is a cost of CORRECTNESS and the fix is not obvious — but
  **state the promise as per-UPDATE rounding, not as path-level bit equality**, or the rationale
  claims something the renderer does not deliver. A vectorized reduction reassociates by
  construction — read it off the emission, not off a comment: `vec_acc_grid_fold` folds the register
  grid into one accumulator and `vec_acc_lane_fold` then chains that vector's lanes into a scalar, so
  lanes accumulate independently and combine at the end, a different summation order from the serial
  fallback's. (Consistent with `cc_vector_bytes=0` being what the `reproducible` profile pins to keep
  the serial order, and with the width-ladder bullet below calling a newly-vectorized loop a numerics
  change.) What IS guaranteed is that every update is the same single-rounded operation in
  the vector body, its scalar peel and the serial fallback, so those differ by summation order
  alone; `dst = a * b + dst` on a machine without the instruction rounds each update twice, which is
  a second and independent numerics change stacked on the reassociation. (`c_syntax.ml`'s own
  comment says the paths "promise to equal bit for bit" — read that as the per-update promise, and
  do not repeat it as whole-result parity, which the reassociation defeats.) The
  2026-08-27 wave decision was to document that here and at `cc_backend_arch_flags` in
  `ocannl_config.reference`, and to leave the config-gated double-rounding arm to the
  approximate-numerics work (gh-ocannl-719) — where it would have to be taken by the peel and the
  serial fallback too, or the promise breaks worse than the cliff costs. If a fix does land,
  `test/operations/cc_march_census` is where it shows: its "no FMA accumulator loop calls libm where
  the ISA has a fused multiply-add" claim excludes the FMA-less rows by design, so widening that
  claim is the test-side move. **That census does not currently see FMA4 at all**, which matters
  before citing it as cover for anything written above: `has_fma` is
  `has "__FMA__" || has "__ARM_FEATURE_FMA"` with no `__FMA4__`, so `isa_has` drops the FMA row on
  an FMA4-only target, and `toolchains ()` has no `bdver` row to raise the question anyway. It can
  therefore stay green no matter what the FMA4 path does — adding `__FMA4__` to the predicate and a
  `bdver1` column is unfiled work, and until it exists the FMA4 claims in this note rest on the
  hand probes recorded here rather than on the suite.
- **Reading the backend's own compile command: use `OCANNL_LOG_LEVEL_CC_BACKEND=3` or higher and a
  text backend** (gh-ocannl-753, gh-ocannl-823). `cc_compile.ml` logs its exact invocation as
  `[%log3 "command", _command]`, which is the direct answer to "what flags did my kernel actually
  compile with". Three things stand between you and it, all established by running them. The gate is
  a PREPROCESSING one (`[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_CC_BACKEND"]`,
  declared as a `preprocessor_deps` `env_var` in `arrayjit/lib/dune`), so a runtime `log_level`
  alone leaves the call stripped — the same runtime-vs-preprocessing confusion recorded at the top
  of that dune file from gh-ocannl-628. The tracked scopes can be stripped independently of locals
  they reference, so those locals use leading-underscore names: this keeps warning 27 clean at
  every compile-time level without changing their evaluation or real uses. The CI guard builds
  `@check` at `=3`, the minimum level that retains the command log. The default `debug_backend=db`
  writes
  `log_files/<exe>/debug.db` + `debug_meta.db` (that directory follows `build_files_prefix` like
  every artifact — `log_files/<prefix>/` when set, flat `log_files/` at `.`), ppx_minidebug's binary
  database, which needs its
  rendering client; `debug_backend=text` gives readable output instead. With
  `OCANNL_LOG_LEVEL_CC_BACKEND=3`, `log_level=3`, `debug_backend=text` the command appears verbatim
  under a `command` node:
  `cc '<...>.c' -O3 -mcpu=native -o '<...>.so' -bundle -undefined dynamic_lookup > '<...>' 2>&1`.
  **Where that lands is decided by `log_main_domain_to_stdout`, and both answers are live in this
  repo.** It defaults to FALSE, and `Utils.get_local_debug_runtime` then resolves `log_file_stem`
  (default `debug`) into a filename — so the ordinary answer is the EXTENSIONLESS file
  `log_files/<exe>/debug` — or `log_files/<prefix>/debug`, or a flat `log_files/debug`, as
  `build_files_prefix` dictates — and watching stdout finds nothing. But `test/config/ocannl_config`
  sets
  `log_main_domain_to_stdout=true`, so a run under `dune runtest` prints it inline instead and
  writes no file at all — which is what a golden diff then trips over, a perturbation of the test's
  stdout rather than a signal about the compile. That difference is worth stating because searching
  the wrong one of the two produces a confident wrong conclusion: globbing `log_files/**/*.log`
  under the test config found nothing (there was no file, and it would have had no `.log` suffix
  either way), and an earlier revision of this note concluded from that emptiness that the whole
  route was broken and deleted it. One more caution: the logged command carries `-o <...>.so`, so
  rerunning it with `-S` added but `-o` unchanged writes assembly over the shared library, possibly
  one a running process still has mapped — repoint `-o` at a fresh `.s`. And the `.c` it names
  survives the run only under `output_debug_files_in_build_directory`: otherwise the compile removes
  its temporary source as soon as the compiler exits (gh-ocannl-1197).
## Integer FMA boundaries
- **The mul-add → `Ternop (FMA, …)` rewrite is guarded to floating point, and that guard is
  load-bearing rather than a rounding preference** (gh-ocannl-824). Downstream,
  `Ops.ternop_c_syntax` renders `Byte`, `Uint16`, `Int32`, `Uint32`, `Int64`, `Uint64` and `Fp8`
  precisions through the DOUBLE-precision `fma(`, and `vec_acc_fma`'s per-lane arm sends
  anything that is neither `Double` nor `Half` to `fmaf` — single precision. So an integer mul-add
  reaching either loses bits past 2^53 and changes wraparound semantics, and there `a*b + c` is the
  RESTORATION of correctness, not a second rounding: the bit-parity rationale one bullet up is a
  floating-point argument only, and must not be read as covering the integer path. Reachability is
  established, not hypothetical — through hand-built low-level IR rather than ordinary
  `Assignments` lowering: an `int64` `Set` of `(x * 1 + 1) - x` put through `Low_level.simplify_llc`
  produced one integer `Ternop (FMA, …)`, and executing it with `x` at 2^53 returned 0 instead of
  the exact 1, the double `fma` having rounded 2^53 + 1 back down to 2^53. The `Low_level` arm now
  carries `Ops.is_float` like its neighbouring reassociations, and
  `test/operations/simplify_fma_precision.ml` pins both directions — integer unfused, single
  precision still fused — plus that executed witness. What the guard does NOT cover is the codegen
  boundary: a hand-built integer-precision `Ternop (FMA, …)` is still renderable through the double
  `fma(`, which gh-ocannl-873 tracks rejecting loudly before rendering.
## SIMD widths and narrow-storage performance

- **"No such hardware" is a claim about a machine, not about the project — so name the machine.**
  The rows above were written from an Arrow Lake-HX box, where AVX-512 is fused off across the
  whole hybrid part, and the note recorded that as if it held everywhere; the machine that actually
  benchmarks CPU work here is Zen 5, which has AVX-512 F/VL/BW/DQ/BF16 and ran both AVX-512 rows
  correctly on the first attempt. Agents work in worktrees on several boxes, and this file
  deliberately carries no machine facts, so an unqualified "cannot be run here" reads as a
  project-wide limit and suppresses exactly the check it should have prompted. Check with
  `gcc -march=native -E -dM -x c /dev/null | grep AVX512` and say which host answered. What DOES
  hold fleet-wide: no AMD part implements AVX512-FP16, so those rows stay compile-checked until an
  Intel Sapphire-Rapids-or-newer P-core part joins the fleet — ARM reaches native fp16 through the
  NEON rows instead.
- **The auto SIMD width is 64 bytes on an AVX-512 target** (gh-ocannl-621 follow-up), probed the
  way `simd_flags`' first stage probes AVX2 — asserting what the configured target already has,
  never requesting more — and gated on that AVX2 stage having fired, so `cc_backend_simd_flags=none`
  still answers 16. Worth 1.7x on the packed f32 GEBP of `bin/narrow_gebp_bench` at n = 512 on
  Zen 5 (225.7 vs 130.5 GFLOP/s; f16 189.6 vs 108.1, bf16 140.6 vs 95.1), checksums identical.
- **An ARM box's 16-byte vectors hide failures that depend on the width: before pushing, rerun at
  `OCANNL_CC_VECTOR_BYTES=32`.** Without AVX2 the auto width is 16 bytes
  (`Cc_backend.vector_bytes_setting`), so a NEON dev box and CI's `macos-latest` leg render cc
  kernels at the width a fixture written there tends to assume, while the ubuntu leg and x86 boxes
  render at 32 (AVX2) or 64 (AVX-512). A claim that silently depends on the width agrees with the
  device by coincidence on ARM and meets the disagreement first in CI. staging#1094 is
  the worked case: on cc, `schedule_strided_1x1` adds a seed population minted under a pinned
  16-byte width, and codegen renders those seeds at the configured one. Its census claim (every
  tensorized seed renders tensorized) passed on ARM and failed four claims on the ubuntu leg, where
  a 16-byte geometry was not then a width the 32-byte file rendered; the same four failed on ARM at
  `OCANNL_CC_VECTOR_BYTES=32`. (Since gh-ocannl-1317 it is, and the claim covers that population.)
  So a change to a cc mma or register-tile census claim, a `Register_tile` geometry claim or a SIMD
  rendering test gets one more targeted run of the affected aliases at 32. Pinning a
  `hardware_limits` record in the test does not make it width-independent, as staging#1094 shows:
  codegen still reads the configured width. The rerun at 32 is a real one because the ambient
  record in every test's `ocannl_config` carries `OCANNL_CC_VECTOR_BYTES` (gh-ocannl-1149); no
  stanza declares the variable (gh-ocannl-1425 retired gh-ocannl-1320's declaration rule).
- **A single width per machine would make a wider machine emit LESS vector code, and "the widest
  that fits" is still not enough.** Every explicit-SIMD rendering declines below one full vector,
  so at 64 bytes an f32 loop of extent 8..15 — and a `Tile_mma` column extent in that range — falls
  to the serial or scalar path that the same code vectorizes at 32. And at extent 40, 16 lanes
  cover 32 columns and peel 8 while 8 lanes divide it evenly: the wide machine running the narrow
  one's kernel plus a scalar tail. So the width is RANKED over a ladder
  (`Backend_intf.simd_lane_ladder`, halving to a floor of `min vector_bytes 32`): the loop
  renderings minimize trips (`extent / lanes` vector steps plus `extent mod lanes` scalar
  iterations — one instruction per body op either way, so no fitted constant is needed), and the
  register tiling folds the ladder into the reuse ranking it runs over `rn`. The
  register-pressure cap stays keyed on the MACHINE's register file: stepping down does not
  shrink it, which is why n = 40 still comes out ahead on the wider machine (118.0 GFLOP/s at
  a 4x5 tile of 8-lane vectors against the 32-byte machine's 103.3 at 4x1). The floor is not
  cosmetic — degrading below the machine's pre-widening width would newly vectorize loops that
  render serially today, and a vector accumulation reassociates, so that is a numerics change
  rather than a scheduling one. Autotune's seeding pre-filter calls the same function, or it would
  withhold candidates the renderer would in fact tile. The ladder is what the MODEL ranks; a
  register-tile geometry a schedule REQUESTS may name any narrower file's width too
  (`Register_tile.renderable_lanes`, gh-ocannl-1317): a seed or a tuned schedule minted at 16 bytes
  keeps its tile on a 32- or 64-byte machine instead of declining to the scalar fallback, under
  the same register budget, since a narrower vector is the low part of the same register. The
  converse declines: a wider width than the file's is no width it renders.
- **The register tile's column cap is fitted to the register COUNT, by the resident floor**
  (gh-ocannl-1285). `Register_tile.live_registers` (`rm*rn + rm + rn`) is the model's pressure
  proxy and over-counts: no allocation holds every A splat and every B row of a k step at once.
  `resident_floor` (`rm*rn + min rm rn + 1`) is the physical count across all evaluation orders,
  the one the census's resident claim holds, and `rn_cap` takes the widest 4-row tile it fits into
  `hardware_limits.simd_vector.registers` (cc: `Cc_backend.vector_file_setting`, probed under
  the kernel flags and divided where `cc_vector_bytes` is wider than a native register; the
  renderer reads the same file through `C_syntax_config.vector_file`). `C_syntax.try_register_tile`
  emits row-major B-first (`rm*rn + rn + 1` live in source order), which matches `resident_floor`
  only when `rn <= rm`: in paired exclusive timing (gh-ocannl-2645), 5x5 on 32-register NEON
  (M4 Max, clang, 0 spills) tied 4x6 within noise (1.027x serial tail-free, p = 0.146), while 2x6
  on 16-register AVX2 (Core Ultra 9 275HX, gcc 15, floor 15 vs 19 B-first) forced 6 repeated
  memory-operand B reloads per k-step and lost to 4x3 in 12/12 pairs (1.550x serial tail-free,
  1.683x at n = 512, p = 0.000488), so `Register_tile.check` keeps `live_registers <= budget`
  until column-major (`rn > rm`) emission exists. So 4x6's "34" on a
  32-register file is not a spill: at tail-free AVX-512 sites (f32 n = 96/192/384) 4x6 beat 4x5
  and 4x4 in 75/100 serial pairs on Zen 5, 67/100 on NEON. Width and count are one value,
  `Ir.Vector_file.t` (gh-ocannl-1399), in the limits record, the config module and every
  `Register_tile` entry point that reads both: as two fields, a record or config module that set
  the width inherited a count of 0 from its base, and `rn_cap 0 = 0` silently seeded and rendered
  no register tile. Keep it that way: a new reader of both takes the file, not two ints.
- **The register tile's edges are register tiles, never scalar code** (gh-ocannl-620). Until then
  `try_register_tile` peeled the columns `rn * lanes` did not cover, and the rows `rm` did not, to
  scalar `fmaf` loops: a scalar column cost about a vector slot per k step, so a 48-wide fp16 tile
  at n = 512 ran 3.6x slower than a 32-wide one, and the width became a divisibility question with
  a fitted peel weight (gh-575). Now `Register_tile.coverage` decomposes the site — the full
  passes, a column tail of whole vectors plus one PARTIAL vector, a row band of `m mod rm` rows —
  and the emitter renders each piece as the same C-tile pass at a smaller grid (four pass bodies at
  most). A partial vector is zeroed and crosses the memory boundary at exactly its width
  (`vec_bridge ~width`: a lane initializer and per-lane stores, and for bf16 and fp16 the same
  around a whole vector of storage bits the narrow bridge macros convert at full width,
  gh-ocannl-1102), so nothing past the extent is read or written, and every element's k-chain is the
  same fused serial chain: parity with the scalar fallback stays bitwise, narrow storage included
  (`tile_mma_geometry`'s 6x19 legs at f32, bf16 and half pin the header, the zeroed register, the
  width-3 fill and store and the absence of `tmma_acc__`). Measured on the M4 Max GEBP at n = 512: pure-f16
  121.5 -> 148.9 GFLOP/s (the model now takes rn = 6 with a four-vector tail over the peel-free
  rn = 4), f16 n = 1024 203 -> 235; f32 stayed within run-to-run noise, which spans 79..104 GFLOP/s
  across identical 10-repeat runs — never read one such number as a regression.
- Computing fp16 in fp16 on a *promoted* target is a ~18x loss against f32-compute-over-fp16
  (measured, same bench) — the reason `fp16_arithmetic` is ignored off-native and pure-f16 seeds
  gate on `hardware_limits.native_fp16_arithmetic`. The decisive pure-f16-vs-f32-GEBP measurement
  on genuinely native hardware (NEON) has NOT run yet; see the gh-575 proposal doc's pending note.
- The traffic win is real but it favors **fp16, not bf16**, the reverse of gh-ocannl-517's
  expectation. On an M-series at n = 2^22, a bandwidth-bound elementwise add measures 131 GB/s at
  f32, 1.97x that at half storage, and **0.91x** at bf16 (`bin/narrow_storage_bench.exe`); a
  compute-bound control stays below 1x for both, as it must (its half legs store `inf` for ~72% of
  elements -- the polynomial passes 65504 -- which the bench's oracle accepts only where the double
  reference overflows too). bf16's round-to-nearest-even narrowing
  is four vector ops against fp16's single NEON instruction, and at stream speed that costs more
  than halving the bytes saves. The route to competitive bf16 is a hardware convert (`BFCVT` on
  ARMv8.6-A, AVX512-BF16 on x86) — but only if it can be shown to agree with `single_to_bfloat16`
  bitwise, NaN payloads included, or the vectorized rendering stops matching its serial twin.
- Benchmark trap: `Context.get_values` walks the whole buffer into an OCaml `float array`, an O(n)
  host-side cost that does **not** depend on storage precision. Timing it inside the measured region
  (as `bin/cpu_vectorization_bench.ml` did until gh-ocannl-517) makes every kernel look equally slow
  — an order of magnitude below the machine's stream bandwidth — and exactly masks any traffic
  difference. Keep readbacks outside the timed region; the `cc` scheduler is synchronous, so no
  separate await is needed.
## Fast math and device finiteness
- **HIP's `-ffast-math` keeps `-fno-signed-zeros`, so the sign of an exact zero is HIP's call**
  (gh-ocannl-998 follow-up). With OCANNL's own zero identities a licence (`fp_finite_math`, off), an
  elided gradient accumulation opens as `__hadd(0, x * g)`, which clang folds to `x * g`: `-0` for
  `x < 0, g = +0` where IEEE gives `+0`. NVRTC's `--use_fast_math` carries no signed-zero switch,
  and Metal did not fold it. A backend-uniform golden whose subject is not the sign prints zeros
  normalized (`half_ops`); enforcing the backends' own licences is a separate question.

- **CUDA's fast math is a key, off under the `reproducible` profile** (gh-ocannl-1710): `cuda_fast_math`
  (default `true`) picks `Compiler_options.nvrtc_math_options` -- `--use_fast_math`, or no umbrella
  and `--ftz=false --prec-div=true --prec-sqrt=true --fmad=false` spelled out -- and, through the
  Cuda dialect's `tanh_approx ()`, whether f32 `Tanh_approx` is `__tanhf` or `tanhf`. The one reader
  is `Cuda_like_config.cuda_fast_math`. Dropping the umbrella drops its library-function
  substitution too (`sinf`→`__sinf`, `expf`→`__expf`, `logf`, `exp2f`, `log2f`, `powf`), which no
  component switch controls: `--use_fast_math --ftz=false` would keep subnormals but not precise
  `sin`. `--fmad=false` is the CUDA counterpart of the payload's `cc_backend_fp_contract=off`: under
  `--fmad=true` nvrtc emits PTX `mul`/`add` with no rounding modifier, which the target's JIT may
  fuse. The precise regime is the one keyed (`/nvrtc-math:<switches>` in CUDA's `codegen_tag`,
  derived from the same builder), so every fast-math key stayed valid. The reproducible payload's
  rationale is its cross-MACHINE principle, not backend agreement (its header scopes that out);
  it is the profile's one pin that changes a backend's default math. Pinned by
  `test_cuda_compile_options` (both vectors exactly; the umbrella iff fast), `config_profiles`
  (`reproducible` states it off, `approximate` at its default), `cache_key_agreement` (CUDA scope), and on CUDA by
  `bf16_subnormal_storage` and `unary_math_special_values` with their `-reproducible` rules: the
  default run must flush f32 arithmetic bitwise, the reproducible one must not, and its f32 and
  bfloat16 functions meet the stated ulps with subnormals kept.
  Since gh-ocannl-1779 the key also picks CUDA's half unary functions: `hexp`, `hsin`, `hrcp`,
  `htanh_approx`, ... are hardware approximations under ANY nvrtc switches, so with the key off
  they render as `__float2half(<f32 fn>(__half2float(x)))` (dialect `precise_half_functions`) --
  the precise f32 result narrowed once, not a correctly rounded half function, and independent of
  the architecture (only the intrinsics vary by sm), so no sm_89-vs-sm_120 measurement gates it.
  Pinned by `test_cuda_like_config` (every half row under both values) and on CUDA by
  `half_unary_math-reproducible` (the relationship claim Metal's half functions already met).
- **HIP's math policies restore exact division and honor NaN** (gh-ocannl-1779, gh-ocannl-1909):
  `hip_fast_math=true` keeps the umbrella, reduction-order guard and infinity override, then adds
  `-fno-reciprocal-math -fno-approx-func -ffp-contract=on -fhonor-nans`.
  Per untuned `gpt2_mini_train` step, over the old vector (12 paired rounds, identical control):
  f32 on gfx1102 discrete memory 1.057x [1.046, 1.062] (control [0.997, 1.008]); f32 on gfx1151
  unified memory 1.057x [0.957, 1.086] (control [0.913, 1.090]: processes there fall in a fast or
  a slow mode, so compare within a mode, where the vector is ~5-6% slower); bf16 mixed precision
  on gfx1151 unified 0.987x [0.939, 1.023], no cost (gh-ocannl-2298). Removing `-fno-approx-func`
  fails three f32 and half quotient claims even with `-fhip-fp32-correctly-rounded-divide-sqrt`
  passed to HIPRTC. Explicit division passed `division_special_values` and
  `unary_math_special_values` with the narrow vector. On gfx1151 unified memory it cost 1.056x
  [1.039, 1.160] over narrow per untuned f32 step. Restoring the production flag at the same
  rendering cost 0.995x [0.900, 1.091] (identical control [0.908, 1.098]). The same-mode pairs
  were 1.055x and 1.000x respectively. The same HIP vector serves the default and `approximate`
  because approximate functions showed no measurable gain with exact division. The arm patch,
  compiler options and full paired data are in the [gh-ocannl-2327 split](https://github.com/ahrefs/ocannl/issues/2327#issuecomment-6988970613).
  The accepted cost buys exact normalization quotients, NaN selection and f64 pow within 2
  ulps. The gfx1102 matrix is staging#2090's body; the gfx1151 cells, per-mode table and
  provenance are [gh-ocannl-1909's gh-ocannl-2298 comment](https://github.com/ahrefs/ocannl/issues/1909#issuecomment-6962918268).
  `hip_fast_math=false` (`reproducible`) retains its explicit IEEE vector with contraction off.
  Both regimes now carry `/hiprtc-math:<switches>` in HIP's `codegen_tag`, derived from the compile
  builder: the new default component invalidates every old approximate-division crown.
  `cache_key_agreement` pins that relationship; `test_hip_compile_options` pins both vectors.
  `division_special_values` and `unary_math_special_values` require the exact contracts under
  both policies. `branchless_select` checks all five HIP NaN-condition cases.
- **Diagnostic HIP compiler-option A/Bs use `hip_extra_compile_options` without editing source**
  (gh-ocannl-2344): whitespace-separated flags (ASCII whitespace only, no shell quoting) are
  appended at the end of `Compiler_options.hiprtc`, after `hip_math_options`, target workarounds
  and debug/line-info flags, so clang's left-to-right option processing lets appended flags
  override earlier switches (e.g. `bin_cells.py --arm approx='--ocannl_hip_extra_compile_options="-freciprocal-math -fapprox-func"'`).
  `Cuda_like_config.Hip.compiler_contraction_off` inspects `hip_math_options @ extra_options`, so
  contraction overrides move `Tile_mma` fallback fusion and `/mma-fallback-unfused` together;
  non-empty parsed options append `/hiprtc-extra:<rendered>` at the end of HIP's `codegen_tag`
  (omitted when empty, keeping default keys valid) and enter the kernel code cache key via
  `hiprtc_options`. Pinned by `arrayjit/test/test_hip_compile_options`, `cache_key_agreement` and
  `test/operations/hip_extra_compile_options`.
- **HIP fmod must classify either NaN operand by bits** (gh-ocannl-1909): ROCm returned
  the dividend for a NaN divisor under fast math plus `-fhonor-nans`, at f32, half, bfloat16
  and f64 on gfx1151. `Builtins_hip.ocannl_fmodf` and `ocannl_fmod` now select NaN for
  a NaN divisor too; `unary_math_special_values` already crosses NaN with every operand.
- **HIP exact schedule claims follow the compiler regime** (gh-ocannl-1835):
  `coalesce_numerics` opens its bitwise leg on HIP only when
  `Ll_test.backend_contraction_off ()` holds; `-no_hip_fast_math` names that run, while the default
  regime names its skips. CUDA/Metal keep their existing coverage independently of that capability.
- **Strided 1x1 parity uses zero tolerance for CUDA, HIP, and Metal default-preset segmentations
  and for HIP whole-routine seeds that run** (`schedule_strided_1x1`, gh-ocannl-1835, gh-ocannl-2273).
  The leg uses the selected math regime. On the RTX 5070 Ti Laptop GPU and M4 Max, two runs per
  profile (default and reproducible) found 0 ULP difference over all 4096 cells of the only
  segmentation, and across every per-segment seed against that segmentation (four on CUDA, six on
  Metal, no declines). Both devices seeded the block exclusively through fission. HIP's exact
  leg quantifies whole seeds and segmentation baselines together because it can seed either flavor.
- **CUDA and HIP compile with fast-math umbrellas by default; Metal pins safe arithmetic while
  retaining fast math functions**: CUDA passes `--use_fast_math` (unless `cuda_fast_math` is off,
  above), HIP `-ffast-math` (unless `hip_fast_math` is off, above), and Metal selects
  `MathMode.Safe` plus `MathFloatingPointFunctions.Fast` (measured below). `cc` is the exception
  (opt-in `cc_backend_fast_math`). HIP additionally
  passes `-fno-associative-math` **after** the umbrella flag: fast math had let hiprtc reorder
  ordinary scalar bf16/f16 recurrences differently across loop, unrolled and scope-local spellings,
  defeating `accum_prec`'s promised per-update storage rounding (gh-ocannl-735). This must be a
  compiler option, not a kernel-body pragma, because bf16 operators parsed in the HIP headers retain
  their floating-point flags after inlining. Schedule forms that license reassociation still spell
  it explicitly; the override only prevents the compiler inventing another one. HIP passes
  `-fhonor-infinities` after both: this codebase emits `(-INFINITY)` as a VALUE (the `Max` neutral
  element, `Nn_blocks.default_mask_fill`), and under bare `-ffast-math` that only survived by
  accident of which optimization hiprtc happened to pick — adding `-fno-associative-math` changed
  the pick and `half_softmax`'s causally masked rows started reading `exp(0)`/`exp(1)` where the
  mask demands exact zeros (gh-ocannl-735, found on the ROCm validation run).
  Since gh-ocannl-1909 HIP also honors NaNs; a range compare remains the portable test across
  backends and compiler policies. A device-side non-finiteness test uses a RANGE COMPARE of a
  runtime value (`-3e38 < x && x < 3e38`); on
  policies that do not honor NaN, `x <> x` and `x - x = 0` fold to a constant, silently disabling
  an overflow gate (the shape `Mixed_prec.gated_scaled_update` needs). It is the same reason
  `Builtins_metal`'s fp8 codec is
  written in integer/bitcast form rather than float arithmetic.
- **HIP's f64 division is a builtin expansion, because no hiprtc lever reaches f64 alone**
  (gh-ocannl-1782). Under `-ffast-math`, hiprtc rendered f64 `x / y` as a Newton-refined reciprocal
  estimate: NaN for every `x / 0`, `x / inf` and `inf / y`, measured on gfx1151.
  `-fapprox-func` makes the estimate and `-freciprocal-math` the `x * (1 / y)` rounding; dropping
  both makes every precision exact, at the cost of every f32 division. The approximation follows
  the kernel's `"approx-func-fp-math"` function attribute, so an instruction-level pragma cannot
  undo it, and hiprtc ignores `#pragma float_control` anyway ("not supported on this target").
  ROCm's `__ocml_div_rte_f64` is declared in `math_fwd.h` but absent from the device library.
  `Builtins_hip.ocannl_div_f64` writes out LLVM's own `LowerFDIV64` in `__builtin_amdgcn_div_scale`
  / `rcp` / `__builtin_fma` / `div_fmas` / `div_fixup`, and `Cuda_like_config`'s `div_f64` routes
  f64 `Div` and `Recip` through it. Before gh-ocannl-1909 HIP's f32, half and bfloat16 division
  stayed the estimate,
  as CUDA's f32 does under `--use_fast_math`. That is a recorded boundary of the fast policy:
  1-ulp quotients (`3 / 3 = 1 - 2^-24`), subnormal divisors overflowing, and f32 divisors from
  2^126 flushing their reciprocal (`inf / FLT_MAX` NaN). Both current policies lift it: the measured
  default removes reciprocal math and approximate
  functions (gh-ocannl-1909), while `hip_fast_math=false` drops the umbrella (gh-ocannl-1779). The
  helper is correct under either policy. Pinned by
  `division_special_values`, whose exact HIP f32 claims fail under the old compiler vector.
  Measured on gfx1102 discrete memory at the default and under `reproducible` (gh-ocannl-1910).
- **gfx1102 compiles without `real-true16`, and HIPRTC never gets `-amdgpu-waitcnt-*`**
  (`Compiler_options.hip_target_options`, gh-ocannl-1182/1222). In true16 mode, 16-bit values live
  in VGPR halves, and a pending D16 high-half load raced a low-half update of the same register,
  corrupting masked half softmax and its gradient on TUF. The first workaround,
  `-mllvm -amdgpu-waitcnt-forcezero`, fixed those but put a wait inside the
  `s_getpc_b64`/`s_add_u32` pair that addresses a global. Every `__constant__` load then landed 4
  bytes early, breaking Threefry, fp8 and bf16 kernels on gfx1102 alone. An LLVM debug flag can
  break correct kernels: check a hiprtc option against the disassembly and the whole suite, not
  just the replay it was meant to fix.
- **A cc kernel links its own libm, because fast math can reach libmvec** (gh-ocannl-1045): under
  `__FAST_MATH__` glibc declares `expf`/`logf`/... SIMD-callable and gcc vectorizes the calls into
  `_ZGV*` entry points of `libmvec.so.1`, which nothing in the OCaml process loads — a dlopen
  `undefined symbol: _ZGVdN8v_expf`. `-lm` on ELF (`Cc_backend.kernel_link_flags`) is the fix.
  `-fno-finite-math-only` hides it only because gcc then stops defining the macro;
  `test/operations/fast_math_libmvec` forces `-D__FAST_MATH__` and checks libmvec gets mapped.
- **First suspect for a `reduction_forms` red on a GPU backend: that backend's fast math
  reassociated the recurrence.** HIP is the only one guarded by a flag (above). The other two:
  - **CUDA is a measured boundary, not a flag** (gh-ocannl-784). nvrtc has no `-fno-associative-math`
    — every clang-shaped spelling is rejected as an unrecognized option — so there is nothing to
    pass. What was measured instead, on the project's CUDA box (nvrtc 13.3, driver 610.62, GeForce
    RTX 5070 Ti, sm_120), is that there is nothing to guard against: a 128-term float reduction
    compiled through nvrtc and **executed** returned the bit-exact strictly-sequential value under
    `--use_fast_math`, and also under `--use_fast_math` plus `--extra-device-vectorization`, plus
    `--dopt=on --ptxas-options=-O3`, and plus `--fmad=false` — in all three of the spellings that
    broke hiprtc (a counted loop, a runtime-bound loop, 128 repeated statements), plus an
    `(a+b)-a` cancellation probe. The detector is not blind: the same reduction built by host gcc at
    `-O3 -ffast-math` does reassociate, and `-fno-associative-math` restores it. nvrtc 13.3's parser
    *does* know `--fassociative-math` — a bare opt-in flag, with no negative spelling and no entry in
    NVIDIA's nvrtc option reference — which is why `Compiler_options.nvrtc`'s test claims MEMBERSHIP
    (that vector never contains it) where HIP's claims ordering. The probe is
    `tools/nvrtc_reassoc_probe.c` (standalone C, build line in its header) — re-run it after a
    toolkit upgrade before suspecting anything else, and read its EXIT STATUS: 0 only if every
    variant the verdict rests on compiled and returned the sequential value. The failing nvrtc
    compile's own effective vector is appended to its log by the backend, and a red GPU sweep unit
    carries an `rtc-context` block (`tools/sweep.sh`'s `rtc_context_cmd`) with the box's toolkit and
    driver versions, the include-slot discovery input, and the builder's option POLICY from the
    GPU-free test — whose include and arch slots are test sentinels, not that box's values. A hip
    unit's block has a `tile matrix units:` line too: what the unit's device probe read back.
  - **Metal is guarded by `MathMode.Safe`, with fast math functions retained** (gh-ocannl-848).
    Measured on M4 Max, macOS 26.6.2 / Metal 4, MSL 3.1: Default, Fast and Relaxed all changed the
    cancellation probe [(a+b)-a] from strict 0 to [b] = 1; Safe preserved 0. All modes kept three
    128-term reduction spellings bit-exactly sequential and a runtime `-INFINITY` mask at zero.
    The exact production setter sequence (Safe followed by Fast functions) measured 0.991x default
    for 262144 threads x 128 fixed-count terms and 1.006x for one thread x 1048576 runtime-bound
    terms (GPU-clock medians, 21 rotated interleaved repeats). The legacy
    `fastMathEnabled` property (set to false) also selects Precise functions, so the production state instead pins
    the two modern properties separately on macOS 15+. macOS 14 lacks those selectors; the backend
    detects the Objective-C methods before constructing the pure state and there falls back to
    setting `fastMathEnabled` to false as the safe, compatible choice. `Compiler_options.metal` owns
    both ordered property sequences; `test_metal_compile_options` pins both API/debug variants
    GPU-free and
    `benchmarks/runners/ocannl/metal_reassoc_probe.ml` is the rerunnable measurement. The fast
    functions themselves have domain gaps (`sin`/`cos`/`tanh` returning 0 or NaN), which the
    renderer routes around: see "Metal's fast f32 `sin`/`cos`/`tanh`" below (gh-ocannl-1435).
- **`__FAST_MATH__` audit**: negating one component of a fast-math umbrella can *unset the macro*
  while leaving the remaining optimizations on — clang defines `__FAST_MATH__` only when the whole
  bundle is in force, so HIP's `-fno-associative-math` (and `-fhonor-infinities`) turn it off. No
  OCANNL-emitted code reads it, and today's ROCm narrow operators do not branch on it either, so
  nothing depends on this. It is a **vendor-header upgrade hazard**: a future `hip_fp16.h`/
  `hip_bf16.h` that selects a faster operator body under `#ifdef __FAST_MATH__` would silently take
  the slow branch on HIP alone, and the symptom would be a performance or precision difference
  between backends with no OCANNL-side change to point at. When bumping ROCm (or any RTC vendor
  headers), grep the SDK include tree for `__FAST_MATH__` and check whether any header OCANNL
  includes newly conditions on it.
## FFI bounds and crash diagnosis

- **An `external` typed `int array` carries no length, so a stub reading fixed fields must check
  `Wosize_val` first** (gh-ocannl-688). `builtins.c`'s uint4x32 helpers take an OCaml array and read
  lanes 0..3 out of it; nothing in the OCaml type says the caller passed four. An under-length array
  is then an out-of-bounds read that is *usually invisible* — it picks up adjacent heap words and the
  wrong random number is discarded — which is why such a mismatch can sit in the tree indefinitely.
  `ocaml_array_to_uint4x32` now raises `Invalid_argument` on any arity but 4; `arrayjit_copy_with_padding`
  is the older instance of the same check. When adding a stub that reads a fixed number of fields off
  an OCaml block, validate the arity at the boundary — the type system is not doing it for you.
- **Fingerprint: SIGBUS / `KERN_PROTECTION_FAILURE` inside `caml_c_call` under a `camlFoo$entry`
  frame is an FFI over-read at module-initialization time, not a JIT or W^X problem.** The macOS
  crash report names the faulting address; if it equals the top of a 2 MB `rw-` `VM_ALLOCATE` region
  followed by a `---` one (OCaml 5 commits domain 0's minor heap at the low end of a 256 MB
  PROT_NONE reservation), the stub read past a block that happened to be the topmost allocation in
  the minor heap. Allocation-layout dependence is what makes it present as flakiness correlated with
  nothing meaningful — load, launcher, concurrency — so do not chase the correlation. To reproduce
  deterministically, put the short block at the top of a fresh minor heap: `Gc.minor (); let a =
  Array.make 1 0 in <call>`. That turns a 3-in-5 flake into 5-in-5 (`test/operations/uint4x32_stub_bounds.ml`).
## Shared precision witnesses and builtins
- `Ops.all_precs` owns canonical precision witnesses (gh-ocannl-917); its exhaustive sentinel
  makes a new constructor require an enumeration decision beside the list. `Ops.prec_family`
  separates scalar integers, scalar floats, packed `uint4x32` RNG state, and value-less void;
  bf16/fp8 remain floats despite integer host storage. Whole-family tests derive from
  `Ops.scalar_precs` / `Ops.integer_precs` / `Ops.float_precs`, while C-family renderer sweeps
  use `Ops.storage_precs`, which includes packed state and excludes void.

- `C_syntax.warp_shuffle_stages` owns the ordered XOR masks for both phases of
  `try_warp_reduce` and `hardware_warp_shuffle`'s storage-staged rival (gh-ocannl-875).
  The simulator snapshots all lanes per stage, so it does not independently assume descending
  association. Emitted single/multi-warp calls are checked against those masks; the old f16 mod7
  and bf16 128-lane collisions remain executable witnesses beside the discriminating mod11 cases.

- Shared host/kernel C builtins live in `builtins_cc.ml` (gh-ocannl-656). The stdlib-only
  table has its own dependency-free library, `arrayjit.builtins_cc`. Tests link it directly,
  and the `arrayjit/lib/gen_builtins` generator links it without `context`
  (ir's stubs need the header first) and emits the header included by `builtins.c`; the `OCANNL_` SIMD namespace and platform includes remain cc-only.
  The CUDA and HIP tables are stdlib-only libraries beside it (`arrayjit.builtins_cuda`,
  `arrayjit.builtins_hip`, gh-ocannl-1353), not modules of the optional backend libraries, so
  `dune build @check` compiles them on every PR although no CI job installs cudajit or hipjit.
  The definitions the two share live once in `arrayjit.builtins_cuda_like` (gh-ocannl-2666), in
  groups that are functions of the vendor prefix (`"__nv_"`, `"__hip_"`) where the text names a narrow
  float type. Each vendor's table concatenates the groups with its own entries between them, and that
  order is the order of its kernels' preludes: moving an entry changes emitted text.
  `cuda_like_builtins_emulation` links them to compile, under host shims for the intrinsics, every
  function each table shares by name with the C table (the uniform draws, scalar, `_vec` and
  `_lane`, and the `<prec>_to_uint4x32` counters) plus HIP's fp8 cast guards, assembled by
  `C_syntax.builtin_definitions` as a kernel prelude is, and compares them bitwise with the C ones.
  A new shared helper needs a probe shape there or a named exclusion (threefry: its CUDA-like round
  takes a C++ reference), and a dependency list missing an entry fails that compile.
  The Metal table is one too (`arrayjit.builtins_metal`, gh-ocannl-1580), and
  `metal_builtins_emulation` does the same for it with the host compiler in C++ mode (`-x c++`):
  MSL is C++, so shims for `as_type`, `uint4`/`int4`/`float4`, `half`/`bfloat` (converting through
  the C table's codecs) and `rotate` are all it needs, and each copy sits in a C++ namespace beside
  the C table compiled as C in the same library. It also reaches what the CUDA-like test cannot:
  the threefry functions, `ocannl_powi_f32` and the e5m2 codec. Every Metal function is either
  shared with the C table (probed, or excluded: the f32-fallback double forms) or named Metal-only
  with a reason. Its first run found Metal's `byte_to_uint4x32` taking `int8_t`, sign-extending
  every byte from 0x80 up into a different counter than every other backend's. The emulation
  never runs a device, so `uint4x32_counter_conversion` (gh-ocannl-1673, gh-ocannl-1704) executes
  every `<prec>_to_uint4x32` source on the selected backend, a materialized `uint4x32` cast of a
  host-initialized source, against the host's `Ops.<prec>_to_uint4x32` (cells decoded by
  `Test_utils.uint4x32_words`): every bit pattern of the 8- and 16-bit sources (non-NaN for
  `half`), a structured sample of the wider ones (single bits, their complements, low masks,
  splitmix64). It is backend-uniform, so the Metal leg is an `OCANNL_BACKEND=metal` run (the
  sweep's, or by hand). Its first run found `half` converted by VALUE on both cc and Metal (1.5
  became counter 1): the C table takes the narrow floats as storage bits, which a `_Float16` node
  is not (cc's conversion now wraps it in `HALF_TO_UINT16`), and Metal's parameter was `uint16_t`
  (now `half` through `as_type`, as `bfloat16` and CUDA/HIP do). A Metal rotation planted at 15
  fails its `uint32` leg in 1117 of 1119 cells.
  Under mingw without a C++ front end the comparison is an `Environment` skip; elsewhere a missing one fails.
  The shared half RNG function returns `HALF_T`, while its OCaml wrapper explicitly extracts bits
  with `HALF_TO_UINT16`. `test_shared_builtins` executes separately compiled default and emulated
  half variants against the shipped stubs, with inlining disabled to exercise the C ABI.
- Integer RNG parity must observe the result before storage (gh-ocannl-2203): signed -1 and
  unsigned 255 have identical byte encodings. Both builtin emulation tests use
  `test/support/integer_rng_probe.ml` to check scalar, vector-element and lane signedness and
  widened values against input-bit extraction, including the C table. The byte vector ABI has
  signed `int8x16_t` elements; scalar and lane byte returns are unsigned. The expected helper set
  is derived from the oracle formats, and removing lane forms fails the coverage control. Each signed-byte table
  mutation passes byte parity but fails the result checks. Generic C arithmetic promotions and
  parameter guards are outside this result contract.
- What a builtin's parameter type is and what its call site passes are compared by the
  parameter guards (`C_syntax.Param_guards`, gh-ocannl-1768), a test seam `op_table_compile` runs
  its whole cc, Metal, CUDA and HIP sweep under: each function a kernel's prelude defines is shadowed by a
  macro whose guard fails the compile when the operand's type narrows into the parameter's (C++'s
  narrowing rule; in C a `_Static_assert` over `__typeof__`). Their first run found the store
  conversions into bf16 and fp8 passing `int` (a comparison) and `double` (a `0.0` or `1.0 /`
  literal) to `float` parameters; the C and Metal conversions now cast to `float` first, which is
  value-neutral. Since gh-ocannl-1864, the C++ guard is a type-alias braced initialization
  at the call site: it needs no host/device helper function and keeps the constant-expression
  exemption (`0.5` into float, `16` into unsigned int), while a typed double/int local fails.
  This also keeps `ocannl_shfl_xor(v, 16)` valid. A type-only assertion additionally rejects
  class operands to integer parameters: CUDA's `__half::operator unsigned short()` otherwise
  makes the reverted half-by-value defect pass even list initialization. A host class with that
  conversion operator pins this; C++ host legs declare half as a class regardless of whether the
  C codec has native `_Float16` support. Metal uses a separate, plain call-site alias: its floats
  and vectors are native types, and MSL rejects both C++ inheritance and unqualified reference
  specializations. The native Metal negative control still rejects half-to-integer narrowing.
  The host C++ preflight does not define `__METAL_VERSION__`, so it checks only the CUDA/HIP
  guard branch; the native Metal leg is the coverage of the MSL branch.
  The C guard deliberately stays type-based:
  no constant exemption is promised there. `cuda_like_builtins_emulation` compiles its
  conversion-helper arms and `op_table_compile`'s shared scalar/packed-lane arms in C++ under each
  backend's declared guards before device runs (`test/support/op_table_cases.ml` owns both arm
  lists). The CUDA/HIP conversion renderers live beside their shared scalar tables in
  `Cuda_like_config`, so the host leg compiles the actual conversion spellings too. Literal/local
  pairs and the reverted half-by-value conversion are compile controls. The full-arm host leg's
  additional shims model intrinsic types, not device numerical values or vendor overload sets;
  the native compiler legs remain necessary. This preflight found HIP fp8 comparison/logical
  results passing `bool` to its float narrowing helper, and integer-to-fp8 calls relying on implicit
  conversion to float; both now state the same conversion explicitly (double sources retain their
  double helper). As in the Metal emulation, only mingw without a C++ front end skips these host
  compile claims as an Environment leg.
  Its sibling seam `C_syntax.Result_type_probes` (gh-ocannl-2117) checks the other side of a call,
  what an expression's type IS: `pp_scalar` wraps each node `Low_level.typed_at` calls typed in a
  GNU C statement expression or a C++ template deducing its argument's type, so the probe never
  converts what it checks. A backend's dialect is its config's `result_type_probes`; a C++ dialect
  must declare it, or its probes render in GNU C's spelling.

- Known integral `ToPowOf` constants render through `ocannl_powi_f32` or `ocannl_powi_f64`
  independently of the optional power simplifier (gh-ocannl-1185): CUDA fast-math `powf` loses
  negative bases even at exponent 2. `C_syntax` preserves all finite
  integral host floats as two unsigned words and a shift, with one base evaluation. The shared
  `Builtins_cc.integer_power_builtins` uses rounded squaring/multiplication followed by a reciprocal
  for negative exponents, computes narrow storage in f32, and defines exponent zero as 1 even for
  NaN. Bitwise classification and final sign restoration are required under HIP fast math:
  the arithmetic-only helper lost half `(-0)^3`'s sign and produced NaN for double `0^-1`.
  This is an integer multiplication policy, not a correctly rounded floating-pow promise;
  fractional and dynamic exponents retain the vendor operation (on CUDA/HIP through the run-time
  power helper below). Constant integer powers also stay
  in the IR until codegen: host f64 folding would change the f32 multiplication rounding, so a
  non-dyadic constant/materialized cubic comparison pins this boundary. Guard: `integer_power_domain`.
  Without a GPU, `runtime_power_fast_math_emulation` compiles the CUDA-like helpers
  (`Builtins_cuda_like.power_builtins`, what CUDA and HIP prepend) on the host beside the C ones
  and compares them bitwise over that test's domain (`test/support/integer_power_cases.ml`), with
  the operands `C_syntax.integer_power_operands` encodes. The two share one template, so the
  comparison guards the dialect's bit casts, not the shared algorithm; `integer_power_domain` does
  that.
  Recheck the base after recursive simplification too: an `Identity` wrapper can expose a constant
  after the constant-pair guard. Execution and `debug_float` share `integer_power_doc`, so runtime
  traces show the actual helper, exponent encoding and conversions rather than a vendor `pow` label.
  Negative exponents also remain for the helper when power simplification is licensed: the old
  linear unroller reciprocates the base first, changing overflow/underflow behavior relative to
  reciprocating the positive power. Positive unrolling is bounded to exponents 0 through 8.

- Fractional and dynamic half powers on CUDA, HIP and Metal widen both operands, call f32 `pow`
  and round back to half once (gh-ocannl-1198), as bf16 already did and as cc's codegen does:
  neither CUDA nor HIP has a half pow, and the old `hexp2(hlog2(b), e)` spelling passed two
  arguments to a unary intrinsic, so NVRTC/HIPRTC refused every such kernel. Metal does have a half
  `pow` overload, but it renders `(half)pow((float)(b), (float)(e))` instead: the overload's result
  is the compiler's choice under whichever math policy `Compiler_options.metal` selected (macOS 14
  takes the legacy `fastMathEnabled=false`), while the widened form is f32 `pow` narrowed under
  both. On M4 Max under the modern policy the overload's results already matched f32 `pow`
  narrowed bitwise (573 random fractional and run-time exponents over bases in [0.01, 100]), so
  the widening moved no value there. The domain is f32 `pow`'s as the run-time power helper below
  shapes it on CUDA/HIP: NaN for a negative base under a fractional exponent. `half_float_power` executes constant-fractional and buffer-read
  exponents within one ulp at half precision of an f64 reference, pins the result bitwise to the
  same backend's f32 `pow` narrowed on the host on every backend, and pins the widened spelling
  on CUDA/HIP and Metal. That is an observation of results, not of the
  overload's internals, and says nothing about older Apple GPUs; the test enforces the relationship
  on every backend, so a toolchain or GPU where it fails goes red there. Its `Vectorized`-loop case
  pins the packed route, which half pow takes on every GPU backend since gh-ocannl-1295: the loop
  must render `half8_t` packs, and every `pow(` in the kernel must be the widened form. A per-lane
  `pow(` that skips `binop_syntax` fails it (checked on M4 Max), and the values alone would not
  catch that: the half overload matches f32 `pow` narrowed bitwise there.

- Metal half `Exp`, `Log`, `Exp2`, `Log2`, `Sin`, `Cos` and `Sqrt` render as
  `(half)op((float)(x))` (gh-ocannl-1288), the same contract as half pow: **a half result is the f32
  builtin narrowed once, under whichever math policy is in force** (`unop_syntax`'s
  `widened_math`). Packed half lanes (gh-ocannl-1295) inherit it by rendering through
  `unop_syntax`. `benchmarks/runners/ocannl/metal_half_math_probe.ml` runs each overload and its
  widened form over all 65536 half inputs, under the legacy `fastMathEnabled=false` (forced; newer
  runtimes still accept it, so one macOS 15+ host covers both policies, though not macOS 14's
  compiler), the modern split and the default. On M4 Max / macOS 26 every finite in-range result
  of both forms was within 0.5 half ulp of f64. The overloads matched the widened form bitwise
  except for `sin(-0)` (the overload returns +0) under both policies, and, under the modern policy,
  `sin`/`cos` of ±inf and NaN, where the overload gives NaN and the fast f32 functions give 0.
  `half_unary_math` pins the relationship executed (with those inputs; the overloads fail it) and
  the spelling, Metal-gated: CUDA and HIP keep the native `hexp`/`hsin`/... intrinsics, which
  promise no such relationship.
  `Recip_sqrt` (`rsqrt`) and `Tanh_approx` (`tanh`) keep their half overloads. `rsqrt` matched its
  widened form bitwise under both policies; the half `tanh` overload stays within 0.502 half ulps
  and is IEEE on the special values (`unary_math_special_values` checks it).

- **Metal's fast f32 `sin`/`cos`/`tanh` are wrong outside a domain, so OCANNL does not emit them
  bare** (gh-ocannl-1435). Measured on M4 Max / macOS 26 with
  `benchmarks/runners/ocannl/metal_f32_math_probe.ml` under the production policy: fast `sin`/`cos`
  return 0 for ±inf, NaN and every |x| from 2^21 pi (first input 0x1.921fb8p+22, found by an
  exhaustive scan of 2^18..2^24); below that they are within 3.4 ulps of f64, as `precise::` is
  (92 of 1048576 sampled results differ from `precise::` bitwise). Fast `tanh` returns 0 for x
  from about 43.7 and NaN from about 44.4 up (+inf included), +0 for -0, flushes |x| < 2^-26 to 0, and is 2050 ulps off
  around 2^-12 and 26 around 2^-5 -- the narrowed half form's 1024 half ulps came from here. So
  `sin`/`cos` at every float precision render through `Builtins_metal`'s `ocannl_sin`/`ocannl_cos`
  (`fabs(x) < 0x1p22f ? sin(x) : precise::sin(x)`: NaN fails the compare), and f32/bf16 `tanh` as
  `precise::tanh` (within 2 ulps everywhere, and bitwise the legacy policy's `tanh`, whose functions
  are the precise ones). Cost: 1.4x (guard) and 4x (`precise::tanh`) on 1024 back-to-back
  calls per thread, none measurable on a 16M-element load-call-store stream. A cheaper `tanh` patch
  (pass x through below 2^-12) fixed only the flush, so it was not taken. Metal flushes bf16
  subnormals in the narrowing back to `bfloat` (next entry), not in these functions.
  `unary_math_special_values` pins the values at f32, half and bf16 (its Metal claims; the other backends' are gh-ocannl-1336's, below).

- **Metal's float ALU flushes f32-range subnormals; its storage does not** (gh-ocannl-1516).
  bf16 shares f32's exponent range, so a bf16 subnormal is an f32 subnormal. Measured on M4 Max /
  macOS 26 under the production policy, every leg that only moves bits keeps one bitwise: the host
  transfer (a memcpy on Shared pools), a `bfloat` copy kernel, and the `(float)` widening load. Every
  leg through the float ALU gives the zero of the input's sign: the `(bfloat)` narrowing store, f32
  `+`, and `bfloat` `+` (computed in float). The "2^-130 reads back 0" of gh-ocannl-1435 was the
  narrowing store after the function. The MSL specification allows flushing FP32 denormal operands
  and results to zero even with fast math off, and `MTLCompileOptions` has no control for it. So
  this is a stated boundary, not a fix. A bit-level narrowing helper was rejected: it would rescue
  only an f32 subnormal copied straight from storage into a bf16 tensor, since the arithmetic
  before nearly every store has already flushed it, and it would cost bit operations on every bf16
  store. Half is unaffected: its subnormals (from 2^-24) are normal f32 values. The cc backends
  keep every leg IEEE unless `cc_backend_fast_math` is on (`-ffast-math` may link a
  flush-to-zero startup file). The fast-math GPU backends flush less than their flags suggest
  (gh-ocannl-1680). CUDA's `--use_fast_math` implies `--ftz=true`, but that reaches only f32
  instructions: on RTX 5070 Ti (sm_120) the f32 `+` is `add.ftz.f32` and flushes, while the
  widening load (`mov.b32 {0,h}`), the narrowing store (`cvt.rn.bf16.f32`) and `bfloat` `+`
  (`__hadd`, native `fma.rn.bf16`) keep subnormals -- so on CUDA a bf16 subnormal dies in f32
  compute, not in bf16 compute or storage. HIP's `-ffast-math` leaves AMDGPU's f32 denormal mode
  on (flushing would take `-fgpu-flush-denormals-to-zero`), so every HIP leg is IEEE, measured on
  gfx1151 (unified) and gfx1102 (discrete). A binop computes at its result's precision, so an
  f32-annotated `+` stored to a `bfloat` node is a `bfloat` `+`; f32 compute on bf16 data needs an
  f32 destination. `bf16_subnormal_storage` pins all four tables, each per-backend claim failing
  if its backend starts or stops flushing a leg. `division_special_values` skips its
  subnormal-quotient claims on Metal for this flush; its f32 and half special-operand claims (±0,
  ±inf, NaN) hold there, measured on M4 Max (gh-ocannl-1910).

- **Metal's `exp`/`log`/`exp2`/`log2` render bare: IEEE on the special values, with two recorded
  departures** (gh-ocannl-1515; same probe, `metal_f32_math_probe.exe exp log exp2 log2`, M4 Max).
  Under both policies, plain and `precise::` alike: ±0, ±inf, NaN and negative inputs to the logs
  give the IEEE results, and `exp2`/`log2` are bitwise their `precise::` forms (`log` within 3.9
  ulps, `precise::` 2.4). The fast `exp` is up to 59.5 ulps off at large |x| (≈ 0.7 |x|; 28 at
  31.9; `precise::exp` 1.4, at 1.4x on the ALU-bound arm, `precise::log` 1.75x) -- the shape of
  CUDA's `__expf` contract (`2 + 1.173 |x|`), so it is the fast-math trade, not a domain bug: a
  softmax's `exp(x - max)` is accurate where it contributes. And all four flush f32 subnormals:
  `log`/`log2` read a subnormal input as zero of its sign (`log(±2^-140) = -inf`, so a negative
  subnormal gives -inf, not NaN), `exp`/`exp2` return +0 for a subnormal result -- under
  `precise::` and the legacy `fastMathEnabled=false` too, so no spelling avoids it (`sin`/`cos`/
  precise `tanh` keep subnormals), and CUDA's `--use_fast_math` implies `--ftz=true` alike: it
  moves a cross-entropy's `log(p) = -inf` threshold from 2^-149 to 2^-126, no more. Half results
  stay subnormal-capable (the f32 intermediate is normal). No helper was taken; the test bounds
  `exp` by `2 + |x|` ulps and accepts a result at the flushed input or flushed f32 result.

- **CUDA's and HIP's fast-math unary functions, audited** (gh-ocannl-1336; `unary_math_special_values`,
  measured on RTX 5070 Ti and HIP gfx1102 discrete, with the fixed HIP rendering verified under
  the default and reproducible profiles on gfx1151 unified). **HIP** stays IEEE within the stated
  ulps, subnormals kept: `-ffast-math` leaves ROCm's library functions precise. The exception was f32
  `sinf`/`cosf` of ±inf, which returned 0.974869 and 0.222781 instead of NaN, hiding an upstream
  overflow (bf16 widens into them). So f32 and bf16 `sin`/`cos` render through `Builtins_hip`'s
  `ocannl_sinf`/`ocannl_cosf`, which classify the input by its bits and select the NaN bits in an
  integer select: under `-fno-honor-nans`, a float compare or float select of NaN may fold away.
  **CUDA** keeps every special value IEEE, so nothing there was fixed. Its f32 (and widened bf16)
  functions are the fast intrinsics, accepted under their documented contracts (its half `h*`
  functions meet the stated ulps). A training op reaching one of the accepted domains would be the
  reason to add a helper; precise f32 under `--use_fast_math` exists only through double
  (`(float)sin((double)x)`), since the flag rewrites `sinf` itself:
  - `__sinf`/`__cosf`: 2^-21.41 absolute on [-pi, pi], so `sin(2^-26)` is 0. Past pi the error is
    within `2^-23 |x|`, about the rounding the input angle already carries. From 2^22 the result
    is any value in [-1, 1].
  - `__logf`/`__log2f`: 2^-21.41 and 2^-22 absolute on [0.5, 2], so next to one they are up to
    86% off relatively. The sign stays right over every f32 within 2^-13 of 1, which
    `Nn_blocks.box_muller`'s `sqrt (-2 log u)` needs; a dense band claim pins that sign on every
    backend.
  - `__tanhf`: 2^-10.987 relative. `__expf`: `2 + 1.173 |x|` ulps, exact at the overflow edge.
  - FTZ: f32 subnormals flush, as on Metal.

- **Native Windows (MSVCRT mingw-w64) `sin`/`cos`/`sinf`/`cosf` lose argument reduction from ~2^22
  onward, so both cc kernels and host folding use `Builtins_cc`'s Payne–Hanek reducer there**
  (gh-ocannl-2614; measured on `elite-nv-win` with `x86_64-w64-mingw32-gcc`: `sin(2^22)` is off by
  11 f64 ulps, `cos(0x1.e5p+23)` by 1.5e6 f64 ulps, f32 `sin(-2^100)` by 2.66e7 f32 ulps, and f32
  `cos(0x1.2c4p+90)` by 2.23e11 f32 ulps, consistent with x87-style ~66-bit `pi` reduction, while
  `|x| <= pi/4` stays within 1 f64 ulp). `Builtins_cc` defines `static inline` `ocannl_cc_trig_reduced`,
  `ocannl_cc_sin`, `ocannl_cc_cos`, `ocannl_cc_sinf`, and `ocannl_cc_cosf` guarded by
  `#if (defined(__MINGW32__) && !defined(_UCRT)) || defined(ARRAYJIT_FORCE_TRIG_REDUCTION)` (direct
  libm calls elsewhere); `Cc_backend.CC_syntax_config.unop_syntax` routes `Sin`/`Cos` through them
  only under `Sys.win32` (keeping non-Windows codegen byte-identical), and `Ops.interpret_unop`
  reaches the same `ocannl_cc_sin`/`ocannl_cc_cos` via `builtins.c` so host constant folding agrees across
  backends. Test-side f64 `sin`/`cos` oracles must use `Trig_reference` (`test/support/trig_reference.ml`),
  never host `Float.sin`/`Float.cos`; `trig_reference_values` and `cc_trig_reduction` (compiling
  `Builtins_cc.source` with `-DARRAYJIT_FORCE_TRIG_REDUCTION`) pin both implementations across all f64
  exponents `0..1023`. On non-MSVCRT toolchains, unforced cc kernels and `Ops.interpret_unop` delegate
  to host libm by design (Linux glibc 2.43's `cos(0x1.6ac5b262ca1ffp+849)` is 7.96 f64 ulps from the
  true value), so `cc_trig_reduction` holds executed cc and host folding to agreement with
  `Ops.interpret_unop` everywhere, logs host-libm deviation from `Trig_reference` on stderr, gates
  its 2-ulp-against-`Trig_reference` executed/folded and direct `Ops.interpret_unop` claims
  (pinned inputs and `0..1023` sweep) on MSVCRT mingw-w64 (gh-ocannl-2620, gh-ocannl-2617), pins
  `Ops.interpret_unop` special values everywhere and `Float.sin`/`Float.cos` bit-identity off
  Windows, and asserts via `Test_utils.Generated.main_logic` that folded kernels emit no runtime
  `sin`/`cos`/`ocannl_cc_*` call while the executed kernel does.

- **`sqrt`, `rsqrt`, `pow` and `fmod` on the special values, audited** (gh-ocannl-1684; the same
  test, extended: the unary pair joins the op table, the binary pair runs over a grid of ±0, ±inf,
  NaN and dyadic operands with exact results, against C's `pow`/`fmod`). **HIP** (measured on gfx1102
  discrete; the fixed rendering also passes on gfx1151 unified): `-ffast-math` lowers f32 `sqrtf` and `1.0f / sqrtf` to the hardware
  root, which reads a subnormal input as the zero of its sign (`sqrt(2^-140) = +0`, `rsqrt = +inf`)
  although AMDGPU's f32 denormals stay on everywhere else; and ROCm's `fmodf` returns the signed
  zero of `x` for `fmod(±0, ±0)` and `fmod(±inf, ±inf)`, where C gives NaN (`-fno-honor-nans`). Both
  are fixed by `Builtins_hip` wrappers selected through the dialect's `sqrt_f32`/`fmod_f32`:
  `ocannl_sqrtf` scales a bit-classified subnormal by 2^32 and the root by 2^-16 (exact), and
  `ocannl_fmodf` selects the NaN bits for an infinite dividend or zero modulus in an integer
  select, like `ocannl_sinf`; bf16 widens into both and half `fmod` into the second. HIP `pow` was
  already C's on the whole grid, `pow(1, NaN) = pow(-1, ±inf) = 1` included. **CUDA** (RTX 5070 Ti):
  `sqrt`/`rsqrt`/`fmod` are C's (subnormals flushed, as `--ftz=true` implies), but `__powf` read
  `pow(±1, ±inf)`, `pow(1, NaN)` and `pow(-inf, 0.5)` as NaN, so the shared `ocannl_pow_f32`/`_f64`
  helper answers `|x| = 1` and a non-integral power of `-0`/`-inf` itself (the next entry);
  `__powf`'s magnitude is claimed against `2 + 2 |y log2 |x||` ulps (5 measured). **Metal**: `sqrt`/
  `rsqrt` flush subnormal inputs like its other f32 functions (the test's flush allowance), and the
  fast `fmod` is `x - y * trunc(x / y)`-shaped -- NaN for a finite `x` over an infinite `y`, `+0`
  for an exact remainder of a negative `x` -- so `Mod` renders `precise::fmod` (half widened);
  Metal `pow` was C's. **Every backend's `fmod` had gaps short of the special values**: cc's float
  `Mod` rendered C's `%`, a compile error (now `fmodf`/`fmod`); half `Mod` on CUDA/HIP was an
  ambiguous `fmod(__half, __half)` call (now widened); and the host fold (`Ops.interpret_binop`)
  used `Base`'s float `%`, which raises on a negative modulus and returns a nonnegative remainder
  (now `Float.rem`, the truncating remainder every backend computes).

- **The same four at f64** (gh-ocannl-1730; the test's f64 section, skipped on Metal, which has no
  f64): cc and CUDA are C's, subnormals kept (`--use_fast_math` touches only f32). **HIP**
  (gfx1102) departed three ways under `-ffast-math`. `fmod` shares the f32 defect, fixed by
  `ocannl_fmod` (the dialect's `fmod_f64`). `1.0 / sqrt(x)` becomes a Newton-refined reciprocal-root
  estimate, NaN at ±0 and +inf; the dialect's `recip_sqrt_f64` renders ROCm's `rsqrt` instead,
  which is C's there. The same estimate makes **every f64 division** NaN for `x / 0`, `x / inf` and
  overflowing quotients (hipcc probe; later fixed by the gh-ocannl-1782 division wrapper). And `pow`
  (`__ocml_pow_f64`)
  loses the low part of its extended-precision `y log x` to `-ffp-contract=fast`: about 205 ulps
  where `|y log2 |x||` is 500-1000, exact again under `-ffp-contract=on` (and not restored by
  `-fno-approx-func` or `-fno-unsafe-math-optimizations`). The old default recorded that loss;
  gh-ocannl-1909 selects contraction on and now requires 2 ulps under both HIP policies. A hipcc
  probe with the backend's own flags
  (`-O3 -ffast-math -fno-associative-math -fhonor-infinities --offload-arch=gfx1102`) reproduced
  each hiprtc departure it was compared against, bit for bit: a fast way to bisect a flag.

- A float power whose exponent is only known at run time renders on CUDA and HIP through
  `ocannl_pow_f32`/`ocannl_pow_f64` (`Builtins_cuda_like.power_builtins`, gh-ocannl-1240), half
  and bf16 widened into the f32 one. CUDA's `--use_fast_math` lowers `powf` to
  `exp2(y * log2(x))`, NaN for every negative base, integral exponents included. The helper takes
  an integral exponent on `|x|` and restores the sign from its parity; any other exponent keeps
  the vendor call, so a negative base under a fractional exponent stays NaN, and a zero exponent
  gives 1 for every base. Both operands are classified by their bits: the base's sign bit (so
  `-0` is negative), and the exponent's magnitude, because `--use_fast_math` implies `--ftz=true`
  and a subnormal exponent would otherwise compare equal to 0 and to its own `truncf`. Metal's
  own `pow` flushes such an exponent and answers 1 (M4 Max), which the test records as a skip. Like the integer-power helper, a domain fix: the magnitude is
  the vendor's. Metal keeps its own `pow`, which under its fast math functions already returned
  these powers on M4 Max. `runtime_integer_power` executes it on the devices, and
  `runtime_power_fast_math_emulation` compiles the helper on the host under a macro emulating
  the fast-math lowering, with the bare emulated `powf` as its negative control.
