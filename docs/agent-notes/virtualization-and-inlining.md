# Virtualization and inlining

Which candidates inline, where each rejection is decided, the policy caps, and how to test a
value-rewriting pass on hand-built IR.

Part of the agent notes; the [index](../agent-notes.md) carries the scope discipline and the other
files.

## Testing value-rewriting passes

- Value-rewriting passes need executed parity tests, not just structural pins (see AGENTS.md).
  To exercise a virtualized affine-LHS producer end-to-end, hand-build an `Assignments.comp`
  (einsum result-side scatter specs don't parse; gradients accumulate → stay materialized): pass
  `~name` to `Context.compile` (or wrap in `Asgns.Block_comment` for labeled debug dumps), set
  `embedded_nodes`, force the output materialized, seed inputs with `Context.set_values`, then
  compile→run→`get_values`. When the shape under test is NOT reachable through `Assignments` at
  all (the optimizer never emits it), build the `Low_level.optimized` directly — `LL.optimize` over
  a hand-written `LL.t`, or `analyze_proc`+`specialize_proc` — and enter the compile at its second
  stage: `Context.lowering_as_written ~name`, then `Context.compile_lowered` and `Context.link`
  (gh-ocannl-562). The record stands where a compile's own lowering would, so the analysis layer
  and the kernels see one IR; give `compile_lowered` `~lowered_transform:(fun o -> [ o ])` to keep
  the default schedule annotator off hand-built code. A rewritten lowering of a real program keeps
  that program's prior-context demand with `~program` (gh-ocannl-2598), which `Ll_test.link`,
  `run` and `execute` take too: `Ll_test.link ~ctx ~program ~name o`, plus `~default_schedule:true`
  where the rewritten code is to be scheduled as the program's own compile would schedule it.
  Doc-check `as_written_transform`: `let compile ctx ~name o = let open Ocannl.Nn_blocks.DSL_modules in Context.link (Context.compile_lowered ~lowered_transform:(fun o -> [ o ]) ctx (Context.lowering_as_written ~name o))`.
  See `test/operations/prelowered_seam.ml`, and mind the scope-purity contract below.
- Do not re-derive that harness: `test/support/ll_test.ml` (library `ll_test`, links `ocannl`) holds
  the LL builders, ONE exhaustive `Low_level.t`/`scalar_t` traversal with the counters derived from
  it, and `optimize`/`run`/`execute` — add `ll_test` to the test's `(libraries ...)`. A new IR
  constructor is handled there once instead of in every copy. `test_utils` stays separate on purpose:
  it depends on `arrayjit.ir` alone, for tests that link no more than that.
- Such a hand-built case gets its differential arm for free: pre-decide the placement in the
  `optimize_ctx` you hand `LL.optimize` (`Low_level.decide_materialized`, which is what
  `Context.decide_materialized` records for the `Assignments` pipeline; `Ll_test.optimize
  ~materialized` wraps it) and re-specialize the SAME `LL.t`. The inlined and materialized readings
  of one program must agree cell for cell, which is what pins a virtualization guard;
  `Context.decide_materialized` on the context itself cannot do this, because an as-written lowering
  replaces the lineage state with the record's own `optimize_ctx`.
  Three traps: (a) `known_non_virtual` does NOT mean "has a context buffer" — a node written and read
  within one routine and never observed is placed `Local`, routine-scoped scratch whose values never
  reach a context buffer. Host access to a node this lineage placed `Local` raises in BOTH
  directions (gh-ocannl-599; `test/operations/local_host_access.ml`), so the mistake fails loudly
  rather than reporting the uploaded copy back as a computed value. To read a stored result
  pass `~requests:[ (tn, Materialize); (tn, Observe) ]` so the aliasing planner cannot hand its
  bytes to another node. (b) Producer/consumer indices that run past a node's dims are
  invisible while the node is virtual (the access is inlined away) and become real out-of-bounds
  traffic the moment the case executes or the materialized arm runs — size hand-built arrays for the
  materialized reading, and seed outputs with a sentinel so "wrote the wrong cells" fails the value
  check instead of reading whatever the buffer held. (c) The oracle has to discriminate, not merely
  exist: a producer must write a value that varies with EVERY symbol of its iteration and stays off
  the init value (`1 + i`, `1 + 10*outer + inner` — the `tick`/`tag` helpers in
  `test/operations/virtual_diagonal.ml`), because a constant producer just replays an identical
  assignment under a too-wide range guard, a value omitting a symbol is constant along that axis
  under a wrong substitution, and a value colliding with the zero-init hides a dropped first
  iteration.

## Local scope contracts and collapse

- A `Local_scope` body's ONLY effect is on the locals it owns — its own scope id plus ids
  `Declare_local`d lexically within it (gh-ocannl-584). Not a tensor node, not a sibling's or
  enclosing scope's local, no `Workgroup_barrier`, no `Staged_compilation`. The reason is that a body
  does not execute where it is written, in three different ways: `C_syntax.pp_scalar` returns it as
  a local definition that `pp_local_defs` emits ahead of the enclosing statement in its own order;
  `simplify_llc` collapses a single-assignment scope into the expression, moving its
  reads the other way; and `hoist_cross_statement_cse` lifts a body shared by sibling statements to a
  top-level `Declare_local` + body, running ONCE ahead of the first user. Purity makes all three
  placements unobservable from outside the body, which is exactly what `Affine.path_before` assumes
  when it refuses to order sibling `Arg` positions; the two would otherwise disagree. Purity hides
  a hoisted body's VALUE, not its ADDRESSES (gh-ocannl-2077): a scope in a `Where` arm that ran
  ahead of the statement read whatever its addresses were where the condition failed, outside the
  `?:` that short-circuits the arm's own expression. The inliner's guarded replay produces such
  arms (a producer reading a virtual reduction, replayed past its writes): a SIGBUS on cc at
  `-O0`/`-O1` (clang sinks the loop at `-O2`), volatile reads past the buffer on Metal, values
  correct throughout. So `pp_local_defs` renders a short-circuiting select's arm definitions under
  its condition (gh-ocannl-2145): each `local_def` carries the conditions of its occurrence, a
  `Get_local` at operand position is a use carrying its own, and a definition runs under the
  disjunction of the conditions of its occurrences, its uses and (to a fixpoint) the definitions
  reading it (`normalize_guards` absorbs a path another is a prefix of and merges two differing in
  the last polarity; a common prefix instead would drop the replay guard two differently-nested
  CSE'd uses share). A scope both arms need, or one the scalar CSE reads outside the arm (it keeps
  the first alpha-equal copy and turns later ones into `Get_local`), runs unconditionally, as the
  program needs it there anyway. A `Where` under a short-circuiting gated operator (`&&`, `||`, a
  gate) keeps its block behind that operator's own test (the second operand at 1 and at 0 giving
  different results), so its condition is never tested where the operator skipped it. The unconditional definitions render as before, then the
  conditional ones' zero-initialized declarations, then the conditional bodies in ONE dependency
  order across all their conditions (a body under `(A && B) || (A && C)` can read one under `A`),
  consecutive bodies under the same conditions sharing one `if`. A condition reading a scope local
  (a test of a computed value, never an index guard) guards nothing: its arms stay under the
  conditions around it, the nested conditions that can be tested anywhere (no memory, no
  local, no division: index guards) included, the others dropped, since they may rely on the test
  that no longer precedes them. Letting such tests guard made the
  definitions' order depend on their tests' reads, which CSE sharing turns into cycles, and cutting
  those dropped index guards (Codex review, rounds 2-6). Under a permitted blend
  (`speculable_select`, whose conditions never mention an index) both arms run by
  contract, so nothing is guarded and no branch is added; a gate's operand keeps its hoisted
  definitions too (a value test, never a range guard). Both licences rest on lowering's invariant
  that a read able to leave its node sits under an index guard of its own, which
  `Low_level.validate_guarded_reads` checks at both pipeline ends (gh-ocannl-2258): a `Get` whose
  index the loop ranges PROVABLY place outside the node's buffer (indices are buffer coordinates,
  margins included) must sit under an `If` or a `Where` arm testing an index (reading no scope
  local), or, inline only, under any select or gate whose condition mentions an index (it never
  blends; a gate only with routine logging off). A gate guards no definition and a value condition
  guards nothing; a definition is as protected as its least protected occurrence (CSE's
  `Get_local` uses included, a read inside a body counting wherever that body runs). The exit gate
  reads the collapsed tree; the entry gate judges a single assignment no local reads as its value,
  so the two agree on what the collapse inlines. Protection is structural (a wrong-polarity guard
  passes), and unknown coordinates, `Get_dynamic` and merge buffers get no verdict.
  `where_arm_scopes` pins the refused shapes (never launched) beside running twins, at both
  gates. The dropped guard (gh-ocannl-2311) is a backstop rule, not a live hazard. Under a
  condition reading a local, `Scope_order.arms` and `gate` keep on a definition only the guards
  evaluable anywhere, so a Div-, Mod- or memory-bearing index guard stops protecting its arm's
  definitions. Lowering never makes such a guard a read's only protection: every range guard it
  builds is an affine `Embed_index` comparison placed at the read it protects (`Assignments`'
  `clamp_conds`, the gh-490 extent `If`, PADTO masks, staging tiles, scan payloads), so it is
  evaluable anywhere and kept, and none decomposes a merged index (`Indexing.Sub_axis`). A
  strided transposed convolution is an affine scatter, not a mod-strided gather. The gh-343
  gather's `in_range` reads the index tensor, but it protects only its inline `Get_dynamic`; the
  scalar CSE wraps only `Local_scope`s, so no definition sits under it. A user condition can reach
  the shape (`%op` has no modulo, but `/.` divides, and `%cd`'s `%` is `Ops.Mod`), yet it protects
  no read that leaves its node: user reads are in range by shape inference, and lowering's escaping
  reads carry their own clamp (`value_select_division_guard`). The construct that would need the
  renderer fix: a lowering-built guard containing a division, modulo or memory read whose arm
  holds a definition reading off its node with no affine guard of its own. Both gates refuse it by
  name (`where_arm_scopes`' `was_value_test_dropped`). `hoist_cross_statement_cse` lifts a shared
  group only when some member sits outside every `Where` arm, since its lifted body runs
  unconditionally. `Access_fold` keeps `gated` through a `Where` arm's scope bodies (its `arm`
  flag; a gate's still clears it), which the prologue's gated-node decline and the cost floor read.
  This retired the inliner's own protection (gh-ocannl-2077's `guard_hoisted`, which carried the
  guard into such a body as `Where (guard, value, self)` or `If guard`, and the scope-body `If`
  acceptance at store time it needed); the replay's guard is again the only one. Refusing the
  read site instead (materializing the producer) was the first fix of gh-ocannl-2077, and it cost
  real inlining (`fused_classifier`'s guarded gradients, `virtual_chain_fanin`'s cycle).
  `where_arm_scopes` pins the renderer on hand-built IR, every backend, each protection with a row
  of its own; `Ll_test.interpret ~strict:true` is the oracle that sees this class in generated
  programs, and `virtual_rejection_boundary`'s `row_guarded_scope_read` pins both sides of where
  the guard goes in. Purity governs
  a body's EFFECTS, not its inputs — the hoist separately needs the body's reads untouched across
  the statements it is lifted over, and its hazard check must cover scope locals (`Get_local` /
  `Set_local`) as well as tensor nodes, or a shared body is lifted above a `Set_local` of a local it
  reads and later users read a stale value (a real miscompile, pinned by `prelowered_seam` phase 5).
  Bodies reading a local declared OUTSIDE them are ordinary pipeline output — CSE and the hoist
  itself create them — so "a body may only read locals it owns" is not available as a rule.
  `hoist_cross_statement_cse` is the ONLY pass that can move an effect out of a `Local_scope`
  (`simplify_llc`'s collapse cannot match an impure body; CSE's dedup leaves the surviving
  occurrence impure), so it guards its own precondition with `scope_purity_violation` and declines
  to hoist an impure body, instead of every public door into `specialize_proc` needing a gate. That
  is what keeps the raw analysis probes usable: an impure body reaching the pass would otherwise be
  laundered to a top-level `Declare_local` + body, and `Context.lowering_as_written` would compile a
  silently changed routine. Rejected, never rewritten — pinned by `prelowered_seam` phase 6.
  The contract governs a body's EFFECTS only; it deliberately says nothing about the ORDER of its
  reads of other locals. A rule for that was written and reverted (gh-ocannl-584 review rounds 4-5):
  deciding "is this local emitted before me?" means replicating codegen's emission algorithm
  (`pp_local_defs` sorts by `scope_id`, per-statement def blocks, `Set_dynamic` concatenating two
  operands' defs), and every divergence is a FALSE REJECTION of valid IR — three surfaced in one
  review round, one of them rejecting CSE output inside a scope body, which the pipeline really
  produces. The guarantee lives in `pp_local_defs` instead, which HAS the emission order in hand and
  so cannot diverge from it (gh-ocannl-1895): definitions run by ascending `scope_id`, except that
  one follows the siblings its body reads (`Low_level.local_reads`), so a kernel whose ids already
  respect the reads keeps its text. Left-to-right CSE does not make this exception unreachable
  (gh-ocannl-2052): `local_scope_sibling_reads`'s reversed row walks the literal first, then a
  collapsed relay retaining an older reader scope; CSE makes that older body read the fresh
  literal's higher id. Reversed computed and nested rows reach the same dependency. In the
  original operand order CSE instead keeps separate copies of the literal/computed value: it shares
  an outer copy into a later body, but forgets copies found inside a body on exit. Left-to-right
  walks change which operand orders share; the original rows pin three bindings (five nested),
  counting both accumulation-loop bodies and the outer operand, rather than an empty sibling-read
  set. The hoist has the same obligation one level up: its stale `Get_local` remap has to reach
  scope bodies, or a body reads a local nothing declares. A local read
  by its own single assignment is a different failure (`simplify_llc` collapses it out from under
  its declaration); that one is refused earlier, as `158`. `local_scope_sibling_reads` pins all of
  this but the last.
  What a gate CAN decide without the emission order is whether a binder exists at all
  (gh-ocannl-1973): `Low_level.validate_local_binders`, at `C_syntax.compile_proc` beside the purity
  gate, refuses a `Get_local` or `Set_local` whose whole `scope_id` no `Local_scope`,
  `Declare_local` or `Scan_loop` carried pair in the routine binds, naming the local, the access
  and the scope body it sits in — the hoist hole above, which used to surface as the backend
  compiler's undeclared identifier. It follows the rendering on both sides (a projection's
  discarded operand neither reads nor binds). For a `Declare_local` or scan state it also refuses
  a binder the access cannot see or that renders after it (gh-ocannl-2050, gh-ocannl-2100; the
  ancestry rule is in lowering-and-analysis.md). A `Local_scope` binder is held to CONTAINMENT
  only (gh-ocannl-2258), on the collapsed tree's `Emitted` run (a single-assignment scope collapses
  into an expression and stops enclosing anything, so the operand-order run keeps existence only):
  the scope bodies enclosing it must enclose the access, since the renderer
  declares a definition inside the C block of each body holding it, wherever `pp_local_defs`
  orders it. That is not gh-ocannl-584's reverted ordering rule, which had to re-derive the
  emission order: no placement the renderer chooses moves a definition out of its body, only IR
  passes do (CSE never makes such a read: it forgets a body's definitions on exit; the hoist
  rebinds through `Declare_local`). Order and blocks within one body stay unchecked.
  `local_binder_gate` pins the refusals beside the same routines bound and executed.
  `Low_level.validate_scope_bodies` enforces it at BOTH ends of the pipeline: `optimize_proc` on the
  way in (ahead of the analysis cache, so a digest hit cannot skip it — and before the hoist can
  launder a body write into a top-level statement that no later gate would recognize) and
  `C_syntax.compile_proc` on the way out (catching what a schedule transform constructs), the latter
  ahead of `validate_parallel_classified` and NOT transported as an `Illegal_schedule` — no schedule
  choice can rescue malformed IR. Its statement match is exhaustive with no catch-all, so a new
  `Low_level.t` constructor breaks the build until someone classifies it as body-legal or not. The
  pipeline complies by construction: `inline_computation` drops the inlined computation's `Set`s and
  `Zero_out`s. The raw analysis entry points `analyze_proc`/`specialize_proc` deliberately do NOT
  validate — they are the probes that must stay conservative on IR they may not trust
  (`test/operations/affine_extraction.ml`); everything past them does.
- **A scope's collapse is exact, or it does not happen** (gh-ocannl-1788). A `Local_scope` rounds
  its value to its own precision (codegen declares its local at the backend's `compute_prec` of it),
  so `simplify_llc` collapses a float scope into a float slot only when the slot evaluates at the
  scope's precision, or when the value is a load whose storage the scope's precision widens exactly
  (`Ops.widens_exactly`). The slot's precision is `loop_scalar`'s `~eval`, threaded as
  `walk_operand_precisions` threads it: a homogeneous operand keeps its parent's, a heterogeneous
  one takes its own annotation (the annotation alone cannot tell, since a scope operand is annotated
  at its own precision). The collapse used to be unconditional, so a virtualized bf16 cast read in
  an f32 sum lost its rounding wherever the local is declared bf16: Metal, CUDA and HIP by default,
  cc under `narrow_compute_f32=false`. cc's default declares it f32, which is why nothing on the
  default CPU path noticed. A wide scope over arithmetic collapsed into a narrow slot computed the
  arithmetic narrow. `test/operations/scope_collapse_rounding` executes each shape against the
  uncollapsed as-written form under both policies; `top_down_prec`'s goldens show it end to end
  (a half sum read in a bfloat16 product was computed at bfloat16 on Metal). A kept scope is what
  the schedule's recognizers then see; the renderer can still drop it, next entry.
- **Agreeing precisions are not a typed value** (gh-ocannl-1958, gh-ocannl-2045). A scope of the
  slot's own precision still converts where its value renders as another C type.
  `Low_level.typed_at` owns that list, and both collapses ask it: nonfinite C literals have type
  `float` even at double, and the Threefry operators return packed integers. On cc, `Tanh_approx`
  uses `tanh` at double and `tanhf` at single compute precision (gh-ocannl-3120).
  `Recip`, `Recip_sqrt`, `Not` and the gates render in their arithmetic precision's numeric
  type on every dialect; cc's literal spelling and gate blend share `Ops.c_float_literal`.
  Floating `Not` is numeric too: Metal converts its boolean result, CUDA/HIP f32 uses float
  literals. At narrow storage width the operator's text rounds its result, while under wide
  compute the local and expression agree on f32, so these scopes can collapse under either
  policy. A truth remains C `int` (CUDA and HIP `bool`; Metal casts one at a float precision to
  that type, since an MSL `bool` makes `fmax` ambiguous, gh-ocannl-2729) but converts exactly:
  `simplify_llc` keeps one only under a `Div`, where two would divide integers. The one-hot
  gather needs its `Cmpeq` in the product, and the select census needs its test in the select.
  `scope_collapse_rounding`'s `same_precision_scopes` compares kept, collapsed and materialized
  forms bitwise, including a quotient of numeric `Not` expressions; `branchless_select` checks
  that composed f32 gates round each arithmetic step at f32. The claim itself is checked by each
  backend's compiler (gh-ocannl-2117): under the test seam `C_syntax.Result_type_probes`,
  `op_table_compile`'s sweep wraps every scalar node at a float precision that `typed_at` calls
  typed in a compile-time assertion that its type is `typ_of_prec` of that precision, so a new
  operator arm whose literal, overload or `!` gives another type fails the sweep naming it. Their
  first run found the fp8 uniform lane returning a signed byte on cc and Metal. Not probed:
  integer compute (an integer scope never collapses), the explicit-SIMD lanes, and excess
  precision inside a correctly typed expression.
- **A kept scope collapses at render time where compute precision makes it exact** (gh-ocannl-1887).
  Rendered, a kept scope is `T_R v = conv(V->R)(e@V); ... conv(R->S)(v)`, with `R` the local's
  precision (`scope_prec_of`), `V` the value's and `S` the slot's. `C_syntax.collapse_exact_scopes`
  takes it out when all three agree: the same text, less a C local. It runs in
  `compile_proc` past the exit gates and ahead of the render context, so `scalar_mentions`,
  `store_precs`, `has_accumulation`, `decide_accum_width` and `blend_for` all read the
  collapsed tree, while `Low_level.optimized` and the `.ll` output keep the scope: numerics stay out
  of lowered code (gh-ocannl-568), so a kernel and its `.ll` can differ here. The walk follows only
  slots it is sure of, so an unfollowed position just keeps its scope. Agreement is not enough in
  five places. Rendered at a precision is not typed at it: `Low_level.typed_at`, previous entry. A
  scope at a `Set`'s root is judged at `store_precs` of its VALUE, because collapsing
  changes that answer (`x16 = Scope f32 { read f64 }` rounds twice kept). An update can render at
  `acc_prec`, which on a GPU is wider than `comp_prec` and would read a cast unrounded, so it needs
  the two equal; and a collapse must not MAKE an update, since `out = Scope { out + x }` narrows
  every iteration and would localize and narrow once, on cc's default too. CSE runs first, so a scope with a `Get_local` reader stays, which `collapsible`
  never had to ask. A draw stays: `mentions_rng_conversion` stops at a scope.
  **Its reach is narrow.** What it recovers on cc's default is gh-ocannl-1788's arithmetic scopes.
  A cast over a plain load never reaches it: `simplify_llc` has made that a `Round_read` already
  (gh-ocannl-1975, backend-precision-and-simd.md), and what still does, a scope over another read,
  collapses only at the root of a store of its own precision, into the copy a materialized twin is.
  It does nothing for gh-ocannl-1884's integer scopes, where `compute_prec` is the identity.
  `Vectorized` comes from retypes, so the default schedule gains only `has_accumulation`'s pragma
  arm. Exact means bitwise under the compile's contraction licence,
  like every same-precision collapse; a test comparing the two forms pins it off or uses products
  exact in f32, which contraction cannot move. Since a plain as-written scope now collapses too, a
  kept oracle needs its assignment outside the single-assignment shape, as
  `scope_collapse_rounding`'s `kept_scope` does, and proof from the emitted kernel that its local
  survived.
- **An integer scope collapses only where its value provably stays the same** (gh-ocannl-1884),
  the materialized run being the oracle. A collapse drops two things: the conversion to the scope's
  precision, which C's integer promotion makes visible (a byte `a + b` holds 44, and collapsed the
  expression gives 300), and the evaluation at it, since the body renders at the slot's precision
  instead (a byte `a / b` in a float slot gives 3.5, a byte comparison of float loads compares in
  float, two uint32 ids above 2^24 compare equal in single). So `integer_scope_exact` asks for a
  load the scope widens exactly (`Ops.widens_exactly`, one conversion either way); or the same
  unpromoted type with no truth inside, because a truth is C `int` at any precision and
  `Cmplt(Neg(c1), Neg(c2))` at uint32 compares signed collapsed; or machine values that agree at
  both precisions. The last is a private evaluator rather than `interval_of`, whose double bound
  misses a leaf's conversion (an index of 256 reads 0 at byte). Every leaf must convert unchanged
  and every operator's result must fit what the precision computes in (`int` for byte and uint16),
  so a final interval alone is not enough: `Min(i, 5)` at int32 read at byte has result 5 and computes `i` wrapped.
  Its operators are a list, because a range says nothing of a domain (`FMA` has an interval and no
  integer spelling). It reads precisions and loop extents only: a decision on a bounds candidate
  would settle it, and a collapse is not worth refusing a later upload. Simplification is top-down,
  so it reads an inner integer scope as a value. The gh-343 gather depends on this rule's one
  relaxation: `classes = ids` is a uint32 comparison (`term` defaults to `top_down_prec`, so both
  scopes take `ids`' precision) in a single product, where the rewrite recognizes it only after both
  scopes collapse (`test_bounds_folded_gather`, and the tune-cache tests go red when they do not). A
  comparison at a float precision therefore also holds with one side exact there and the other an
  integer read: the exact side lies strictly inside `float_exact_int_limit`, and an integer past the
  limit rounds monotonically to at least the limit, so no decision flips. When the vocabulary
  reaches a narrow product's `float_exact_int_limit` (256 for bfloat16, 2048 for half),
  `simplify_llc` still keeps the uint32 selector in its `Local_scope` rather than conflating
  adjacent IDs, and `rewrite_one_hot_reductions` unwraps that scope directly (checking range
  exactness and lossless index conversion) and looks through `Round_read` / float-cast wrappers on
  the table read, keeping `Round_read` on the gathered `Read_get_dynamic` (gh-ocannl-2374,
  `one_hot_cast_twin`). A setter's own nested
  arithmetic has no node and no oracle, and stays C-promoted (`op_table_compile`'s
  `Min(a + b, c) = 250`). `test/operations/integer_scope_collapse` runs every shape materialized,
  uncollapsed, inlined and through a schedule, with a worked value and a kept-or-collapsed claim.
- The scope-TARGET contract, companion of the body contract above (gh-ocannl-681): a `Local_scope`
  over X denotes THE INLINED COMPUTATION OF X, so `LL.optimize` accepts one only while X is virtual,
  and REJECTS it over a materialized X (`scope_target_rejection` in `ll_virtualize.ml`, raised from
  `cleanup_virtual_llc`) instead of the silent normalization to a plain `Get` it used to do. The
  trap that makes this bite: a node with NO SETTER is decided non-virtual, so a hand-built scope
  over a freshly created node is a scope over a materialized node — request virtual placement
  with `Ll_test.inlined tn`. Two shapes were green-by-collapse before the rejection: `accum_width.ml`'s
  gh-639 legs ran kernels literally spelling `acc[0] = acc[0]` (the identity copy reproduced the
  expected value), and `affine_extraction.ml`'s sibling-operand probe lost scope B's write while its
  own comment claimed the scopes survived `specialize_proc`.
  Exactly one exemption, and it is a retraction of the optimizer's OWN decision rather than of the
  caller's program: `virtual_llc` mints a scope at a `Get` of a still-virtual node, a later refusal
  can commit that node `Never_virtual`, and rewriting back to a `Get` is then sound because the
  surviving setter writes the value the body recomputed. `input_scope_ids`, taken before
  virtualization, is what tells the two apart — a scope in that set may not be rewritten away.
  The retraction is REACHABLE, and structurally so rather than by accident (gh-ocannl-704):
  `virtual_llc` walks statements in SOURCE ORDER while a node's placement is one mutable cell shared
  by the whole walk, so a refusal decided at a statement reached AFTER a read that already minted
  flips the node under an existing scope, and nothing revisits that scope in between. Both rejection
  families do it — store time (`check_and_store_virtual`, e.g. `Non_virtual 142` on a guarded LATER
  setter of an already-read node) and consumption time (`inline_computation`, `Non_virtual 13` at a
  second read the producer's index map cannot serve). Deleting the exemption therefore makes
  `LL.optimize` refuse IR it built itself; `test/operations/scope_over_materialized.ml` pins one
  witness of each family, each with executed parity against the same program's materialized reading.
  Both witnesses are hand-built, which is the exemption's honest standing: it is load-bearing for IR
  `optimize` accepts, not a mechanism user programs are known to hit — instrumented builds (the
  gh-ocannl-681 PR's, and a repeat over the targeted virtualization tests) recorded hits only on
  out-of-contract INPUT scopes.
  The SAME shape is legal and means the opposite AFTER `optimize`: `Schedule`'s materializing
  `Unroll` / `Partition` mints and `C_syntax.try_localize_serial_reduce` localize a materialized
  accumulator this way and codegen renders it. That asymmetry is the point — **materialized-accumulator
  localization belongs to codegen's accumulator peel (gh-ocannl-693) and to nothing else**; a second
  route through the virtualizer would restore the gh-639 "whichever schedule happened to run"
  problem. The peel is unconditional as of gh-ocannl-693 — every recognized serial reduction nest is
  localized, not only those whose storage precision the numerics policy wants widened — so ordinary
  lowering now produces this shape at f32 routinely; `test/operations/reduction_accumulator_residency.ml`
  pins it. Hand-built IR in that form still reaches a backend past the optimizer via
  `Ll_test.optimize_scoped` (optimize a scope-free raw twin for the traced store and placements,
  then swap in the scoped `llc`) and `Context.lowering_as_written`. Pinned by
  `test/operations/scope_over_materialized.ml`.
  Since gh-ocannl-687 the node also RECORDS which side it came from — `Local_scope`'s `mint` field,
  `Inlined_computation` vs `Schedule_minted` — but that flag is deliberately not what decides this
  rejection, and claiming the schedule's provenance does not buy a program past the optimizer
  (pinned in the same test). The mint says which pass BUILT a scope, a durable fact consumers such
  as `Autotune.collect_loops` need; the rejection is about which side of a PARTICULAR `optimize`
  call a program was handed to, which only `input_scope_ids` can answer. Conflating them would let
  hand-built IR label its way back into the silent collapse. When building this shape by hand, spell
  the honest mint anyway — the canonical digest distinguishes the two, so an inlined scope wearing
  the schedule's label would key a different cache entry.

## Zero initialization and forwarding

- A node-level "what happened at first touch" flag (`zero_initialized_by_code` and friends) cannot
  soundly drive a PER-OCCURRENCE codegen decision, because nothing clears it across the traversal: a
  guard keyed on it alone collapses `Zero_out; Set; Zero_out` to one zero and drops a `Zero_out`
  inside a `For_loop` on every iteration. The shape that works is per-traversal state — a `seen` set
  cleared at the single reset point (`compile_proc`) plus a positional `~in_loop` threaded through
  the recursion, defaulting to `true` for mutually-recursive callers that don't carry it. When a
  codegen decision consults a `traced_array`-style boolean, ask whether it is node-level or
  occurrence-level; they coincide only at first touch on the linear path.
- The codegen localizer and `Schedule.Privatize` forward a preceding whole-node `Zero_out` (or
  its unconditional covering `Expand_zero` nest) directly into the accumulator via the shared
  `Low_level.zero_seed_candidate` proof (gh-ocannl-1175): `Low_level.affine_accesses` must find exactly one same-cell RMW pair and
  `Affine.covers_box` proves its closing stores cover the whole node (gh-ocannl-821). The zero store
  is dropped only after `try_localize_serial_reduce` actually accepts, every loop that repeats a
  cell is inside that accepted scope (inside `over` for `Privatize`), no enclosing loop is statically dead, and the covering write
  is unconditional. Those clauses are distinct from geometric coverage: an enclosing reduction
  loop can repeat an otherwise covering output nest, a dead loop executes no closing store, and a
  symbolic-extent guard can make only a prefix execute. A localizer/SIMD decline, partial or
  conditional coverage, an opaque effect, or an accumulation with no preceding zero retains the
  original opening value.
- **The same proof drops a GPU routine's zeros when the zero and its accumulation are kernels apart**
  (gh-ocannl-1257, `Low_level.elide_covered_zeros`, gate `gpu_elide_covered_zeros`). The
  accumulation then opens from zero itself: a constant opening, the localized scope form, or the
  opening read guarded by the first iteration of the repeating loops. The scope form must sit where
  code generation would have localized (`peel_accum_nest`, asked with and without the hardware
  levels): guarding the read of an update the localizer would have taken narrows a bf16 cell on
  every step instead of once, which is a different value wherever accumulators widen. A guard is
  placed only where its loops iterate no more times than the node has cells. Guarding the bias and
  layer-norm gradients' whole-batch reductions saved a negligible zero, yet cost the b256
  gpt2_mini_train step 1.2% on CUDA (staging#1113). It runs in `Backends.compile`
  on the final kernel list, after the transform that produced it. So schedule transforms, sketch
  site detection and the schedule cache never see the rewritten accumulations. A pre-fission rewrite
  would hide every gradient contraction from the sketches, and would change the unit lists that
  recorded segmentations replay onto. as-written compiles are exempt. The forms are
  value-identical, because the opening is `Constant 0.`, which is what `Zero_out` stores. The sign
  of a zero is kept only where the backend compiler honours signed zeros: never fold `0 + x` to
  `x` in OCANNL's own passes, but a compiler under a no-signed-zeros licence (HIP's
  `-ffast-math`) may fold the literal, as it may any other addition of a zero. Trap for its tests: a fresh buffer is usually zero,
  so a dropped seed passes a routine's first run. Run the routine twice and compare the second run
  too. In `zero_elision.ml`, an unseeded guard failed only there.

## Candidate capture and index guards

- **A virtualization candidate under an `If` is rejected, and the guard's position decides which
  arm rejects it** (gh-ocannl-651). `check_and_store_virtual`'s walk sees only the subtree it is
  handed, so a guard INTERIOR to that subtree hits its own `If` arm while a guard ENCLOSING it is
  invisible there — `virtual_llc` threads a `~guarded` flag down its walk and reports it, and both
  paths land on `Non_virtual 142`. Guards are NOT confined to the backend-compile-time launch-extent
  pass: `Assignments.to_low_level` emits interval guards for clamped-window pooling (gh-ocannl-504)
  and extent guards for symbolic extents (gh-ocannl-490), both before virtualization. When adding a
  pass that captures a subtree for later replay, ask what context the subtree was captured FROM —
  a walk of the subtree alone cannot see it.
- **The same question for loops: a candidate is captured at the outermost `For_loop` whose index
  occurs in its assignment indices** (`track_symbol` / `reverse_node_map`), so a reduction loop
  BELOW that point is part of the stored computation (the ordinary `x[t] += a[s]`, priced by
  `virtualize_max_inline_reduction`) while a repetition loop ABOVE it is not,
  and is rejected as `Non_virtual 147` (gh-ocannl-674); width-1 loops stay exempt,
  since replaying one iteration once is exact. The setter-side extent omits loop symbols in the
  write indices, but affine inversion can retain such loops: reading `x[2i+u; 2j+v]` at plain
  indices binds `u` and `v` while searching `i` and `j` under range guards (gh-ocannl-2371).
  Before capture, price the inliner's retained loop nest for a later read of a single injective
  affine scatter with at most one preceding whole-node clear. A later overwrite can change a
  captured reader's value if its inline replay becomes a buffer read, so it stays outside this
  check. Use the usual cap, footprint, fan-in and observable-reader placement machinery.
  Skip this new replay check throughout a routine with an observable writer already committed
  `Virtual`: the check precedes transitive load analysis and the writer has no buffer fallback.
  `virtual_affine` pins the guarded replay, cheap binding, stable readback and materialized parity.
  A symbol-free index map instead captures at the
  outermost enclosing loop when its statements are only that node's assignment nests
  (gh-ocannl-2149), so all reduction/repetition binders ride along, including those of an extent-1
  init-then-accumulate node. `virtual_extent_one` pins the original DSL case against extent 2 and
  materialization; `reduction_symbol_free` in `virtual_rejection_boundary` pins the
  iterator-dependent sum. A shared loop stays refused: a sibling buffer or statement-local setter
  can observe an intermediate sum, which replaying the entire loop would replace by the final sum
  (`symbol_free_intermediate_observer`, `symbol_free_local_observer`).
  Each registration carries `fixed_index_capture`, so this body restriction applies only to the
  new fallback. Indexed captures keep their prior rule, including raw specialization probes with
  nested scope writes (`prelowered_seam` phase 6); `write_index_mentions` omits those scalar bodies.
  The visit and reduction caps still apply before legality.
- **A committed-virtual node has no fallback, so nothing commits one ahead of the walk**
  (gh-ocannl-1690, gh-ocannl-1735): a `Non_virtual` against a node already `Virtual` cannot decline
  to materialization — `Tn.Placements.update` raises "already virtual", at store time and at
  consumption time alike. `decide_placements` therefore only PREFERS a constant scalar virtual: it
  records it in `specialize_proc`'s `tentative_constexpr`, which the caps and the fan-in guard
  treat as decided (the exemption is the point of the rule) while the coverage rule still applies,
  and `specialize_proc` commits the survivors `40:scalar-constexpr` right after `virtual_llc`,
  ahead of the walked-placements snapshot and cleanup. A new early commitment needs the same
  split. Pinned by the `constexpr_*` rows of `test/operations/virtual_rejection_boundary.ml` (a
  guarded setter refused as 142, a flattened read served since gh-ocannl-1898 — a one-cell node
  leaves no consumption-time refusal to pin — and the cap exemption), with executed parity.
- **A virtual store refusal names its legality reason and virtual decision** (gh-ocannl-2048).
  `check_and_store_virtual` checks the placement before recording `Never_virtual`: there is no
  buffer to fall back to from `Virtual`, so it raises `virtual_unstorable_rejection` with the
  original `Non_virtual` code and the virtual decision's provenance instead of the placement
  collision. The decision may be declared intent or an earlier routine's commitment. This is a
  store-time refusal, so it advises materialization rather than the read-site remedy of filling
  cells; `declared_uninlinable_rejection` retains that advice for consumption-time refusals. An outer
  repetition index embedded below an output-index capture refuses
  as `10:escaping-index-symbol` (`virtual_store_refusal` in
  `virtual_rejection_boundary.ml`). The oracle recognizes the diagnostic's `rejection <code>:`
  phrase, not a bare code (the raw collision contains that too). The boundary pins the escaping
  symbol diagnostic, and the oracle still exercises `51:affine-not-injective`; restoring the raw
  placement update makes the oracle fail with unrecognized refusals.
- **A fixed-index producer position is guarded only over a proved fallback** (gh-ocannl-1735,
  gh-ocannl-1795). On an extent-1 coordinate a producer `Fixed_idx 0` read at a symbolic index is
  the same cell (`same_unit_cell`, no guard). On a wider one `instantiate_computations` guards
  `k == index`, and where the guard is false the replay's shared local carries on, which is the
  materialized value only if that local is defined: `fixed_guardable` requires a `Zero_out` of the
  node or `union_covers` — the components' writes TOGETHER cover the node, the guarded component
  included (`Affine.union_covers_box`: each write a box over its live loops, a diagonal or strided
  write proving nothing). The proof is about the node, not the read: a union covering only the
  cells read still refuses as 13 (`fixed_component_read_covered_only`), since the read's range is
  unknown where the template is instantiated. Declared-virtual and inherited nodes skip the
  coverage rule, so for them the proof is all there is. A component fixed at a cell other than a
  fixed read's is omitted at that read site before any guard is built (`Omitted`; all omitted is
  still 13). A host-constant literal (`Tn.known_host_constant`) takes neither the union nor the
  omission: its per-cell `Constant_fill` components would replay as a guard per cell, so a
  multi-cell literal read off its own cell stays a buffer read. For intent-constant nodes
  (`Effectively_constant`, such as small `term_init`/`number`), this also keeps permitted seeds
  visible to readers before the fetch-owning routine is compiled (`recompute_on_read`,
  `test_one_hot_embedding_lookup` pin what that keeps). Persistent ndarray literals
  instead refuse host writes even before compilation (gh-ocannl-2021). Rows: `fixed_component_*` and `declared_virtual_union` in
  `virtual_rejection_boundary.ml`.
- **A range guard's bounds are emitted exactly or not at all** (gh-ocannl-2800, gh-ocannl-2867).
  `def_loop_ranges` stores inclusive `(from_, to_)` bounds directly (never computing a width
  `to_ - from_ + 1` that can wrap before the end check), so containment compares `from_ <= lo && hi
  <= to_` with no arithmetic and the unit-solve guard computes its exclusive end via checked
  `to_ + 1`, shifted by the read's offset; a sum the host integer cannot hold would be emitted
  wrapped and reject the write the guard selects, so `instantiate_computations` refuses it as
  `166:guard-bound-overflow` (a `User_error` on a declared virtual node, like `157`). An
  overflowing affine substitution inside `subst_step` declines as `13:call-site-index-mismatch`
  instead of crashing or wrapping. `checked_range_folds` pins the end, shifted, inclusive-bound and
  index-construction forms.
- **Every guard on a node that skipped the coverage rule needs that proof** (gh-ocannl-1897).
  Equality guards (a repeated symbol `x[i; i]`, an unsolved affine `x[2s]` with its loop kept) and
  range guards (a unit solve, a binding that needs one) fall back on the same shared
  local. For a node `decide_placements` decides, the coverage rule is the proof: a node read where
  its writes do not reach owns a buffer instead. A node already `Virtual` at routine entry —
  declared, or committed by an earlier routine of the lineage, a recompiled step's own nodes
  included — skipped it, so `inline_computation` passes `~coverage_exempt` and
  `instantiate_computations` refuses any guard on such a node without `fallback_defined` as
  `157:guard-fallback-unproven` (the fixed-index guard folds into the same check there). It cannot
  materialize instead — `Virtual -> Never_virtual` is the "already virtual" collision, and an
  inherited node's setters are gone — so the refusal is a `User_error`
  (`declared_uninlinable_rejection`, `inherited_uninlinable_rejection`). The flag is the caller's,
  never `known_virtual` read inside: `instantiate_at_synthetic_read` marks the node it prices
  virtual in its private copy. The proof is the node's, so a guard sound only for the cells read (a
  block whose reads avoid its hole) refuses too. A write that reads the node builds on the invented
  init where the materialized program builds on the entry value (gh-ocannl-1954), so on such a node
  only the plain prefix proves: the components, oldest first, ahead of the first one reading it. Its
  covering the node defines every cell before any accumulation replays, which is what admits an
  update of an inherited virtual and a non-zero neutral's fill ahead of its reduction, recompiles
  included; a whole-union rule refused those. A component that reads the node ends the prefix even
  where it stores first (`dva_mixed_components`, refused though sound). With no guard no init is
  prepended, so an opening read refuses as `158:accumulation-without-init`, where it was an
  undeclared local and a backend compile failure. Mind the fold's order there: `List.rev_filter_map`
  runs a component newest first, though the replay it returns is oldest first, so a decision about
  the replay's order waits until after it. Rows: `dvg_*`, `dva_*` and `inh_*` in
  `virtual_rejection_boundary.ml`; the real `@^^` reduction in `lineage_recompile_step.ml`.
- **The inliner solves index positions pairwise, so a mismatched pair is first put in one
  coordinate layout** (gh-ocannl-1795, gh-ocannl-1898). Solved raw, a `Sub_axis` on one side only
  bound a producer symbol to the run placeholder, which miscomputed in guards, affine reads and
  transposed operand reads (`flattened_read_*` rows). `instantiate_computations` now re-expresses
  such a pair through `Affine.common_layout`: both views coarsened to the grouping either side
  needs, each coordinate written back at the node's rank as a `Sub_axis` run and its composed
  row-major index (same flat cells, now position for position the same coordinates). A flattened
  read of a per-axis producer `x[i; k]` meets `K·i + k` (unit-solved under a range guard, the `i`
  loop kept; a non-unit `3s` is an equality guard over the kept loop); a per-axis read of a
  flattened producer binds the flat symbol to `K·h + e`. The frame is NEVER refined below a side's
  own grouping — splitting `[Sub_axis; 2u + v]` into `[u; v]` would assert a decomposition the
  read does not have, the gh-ocannl-1896 hole — so a multi-term match on normalized coordinates
  still meets the containment rule below (`normalized-wide`/`-contained` in `virtual_affine.ml`).
  Only mismatched pairs are normalized (agreeing layouts have identical frames), on copies:
  `def_args`, which the replay's setters are asserted against, is untouched. Composing also folds
  away what a per-axis reading checks — `x[1; k]` becomes `2 + k`, so its `Fixed_idx` never meets
  `fixed_guardable`. Its guards are answered as any guard is: the coverage rule
  (`flattened_read_past_partial`, `flattened_read_written_cells`), or the gh-ocannl-1897 check on a
  coverage-exempt node (`dvu_flat_*`). A binding without a guard is the
  next bullet's question. Still 13: no common frame (a map of another rank, a `Concat`
  component). Rows: `flattened_read_*`,
  `flattened_producer_*`, `partial_frame`, `trailing_sub_axis_read` in
  `virtual_rejection_boundary.ml`. Range guards bound a solved symbol by its
  loop's `[from_, from_ + width)`, not `[0, width)` (`block_components_offset_*`), and a
  structural affine match (`s + 1` read at `t + 1`) gets one too in a multi-component replay, as a
  pass-1 binding does (`block_components_structural_*`).
- **A binding replays the iteration it names, whether or not the producer's loop has it**
  (gh-ocannl-1953). `needs_range_guard` decides. A multi-component replay always guards. With one
  component the coverage rule is the proof the read stays in the loop (a symbol pinned by its
  position has no other iteration to write the cell), but it proves nothing in two cases: a
  `Zero_out` satisfies it at cells no iteration writes, where the unguarded replay computed the
  producer's expression over the zeros, and a coverage-exempt node skipped it, where the guard then
  asks the fallback proof (157). Both guard unless `call_range` shows the read within the loop's
  `[from_, from_ + width)`, where the guard could never be false: a whole-node zeroed write, the
  usual reduction, stays guard-free, and so does a read inside a partial one.
  `instantiate_at_synthetic_read` passes no range, so it builds the guard, and its pipeline folds
  it against the reader's static ranges where the write sweeps the coordinate (`zeroed-synthetic`).
  Measured reach when this landed: no existing read in those families or the training and autotune
  integrations gained a guard when inlined. Rows: `zeroed-*` in `virtual_affine.ml`, `dvu_{partial,zeroed}_*`,
  `flattened_producer_zero_partial`, `flattened_read_zero_structural` in
  `virtual_rejection_boundary.ml`.
- **A multi-term structural match binds pairwise only within the producer's bounds**
  (gh-ocannl-1896): `x[2s + t]` read at `x[2u + v]` replays the producer at `(u, v)`, which —
  the write map being injective (store-time `51`) — is the iteration writing the read cell exactly
  when it lies in the producer's loops. A `v` ranging wider than `t` reads cells written at
  `(u + 1, v - 2)`, so the pairwise binding miscomputed silently with one component, and a range
  guard on it would suppress cells the component writes. The match therefore requires every
  call-site symbol's range (`~call_range`: the read site's `enclosing` loops, a pricing read's
  `a_loops`, a footprint's fresh loops; `None` for statics, which declines) to lie within its
  producer loop's `[from_, from_ + width)`, with one component or several; otherwise unit solving
  keeps a producer loop under a guard. Rows: `structural-wide*` / `structural-contained-offset` in
  `virtual_affine.ml`, `block_components_two_terms{,_contained}` in
  `virtual_rejection_boundary.ml`.
- **`virtual_inliner_oracle` holds the whole inliner to one semantics over small programs**
  (gh-ocannl-1964), the way `affine_legality` holds the coverage query: the holes above were found by
  reasoning, not by a row. It enumerates a stated grammar (shapes up to `[2; 3]`, layout pairs,
  position forms, partial and offset loops, `Zero_out`, one or two components, reads past the
  writes, undecided, declared and inherited nodes), runs each program through both arms of the real
  `optimize`, and compares `Ll_test.interpret`'s evaluation of each with a replay of the descriptor
  in integer arithmetic. Materializing is always right and a wrong value never is, so it pins no
  placement: a census table on stdout moves when the boundary moves, floor claims keep it
  non-vacuous, and a compiled sample holds the interpreter to a backend. Add a form to `coord_forms`
  or a step shape to `enumerate`, not a row, when a new inliner path appears; a stderr `FINDING` names
  a program, and `--only` on the built executable prints its code. The default run thins the large
  shapes to fit a test's budget; `--widen` is the full cross,
  on its own alias `@test/operations/slow-virtual_inliner_oracle-widen`, which the daily sweep's
  `cc-oracle-widen` unit builds and `tools/test-run.sh affected` names to a change reaching the
  inliner — run it before pushing such a change. That alias aggregates four locked
  `slow-virtual_inliner_oracle-widen-0` through `-3` shards (gh-ocannl-2186), selected by descriptor
  ordinal with its base-four digits XOR-folded, each retaining compiled anchors and reporting a
  total elapsed time against a 900-second bound on stderr. Plain ordinal modulo four aligned with
  the repeating grammar and left shard 0 without inlined accumulate/reduce cases; folding the
  higher digits preserves balanced four-ordinal blocks while breaking that alignment.
  `runtest-virtual_inliner_oracle-shards` cheaply enumerates the full grammar and checks the
  disjoint union against its pinned widened census; each shard also checks that it walked that
  full census. The audit owns the size, so no backend silently loses programs. Its first run found
  `Affine.common_layout` writing coordinates back in reverse (`Array.for_all` in Base runs from the
  last element, so a side effect in its predicate runs backwards): both sides reversed alike, which
  the pairwise solving could not see, while `same_unit_cell` read a wide coordinate at a unit axis
  (`row_trailing_sub_axis_write`).
  The `src=reduce` family (gh-ocannl-2146) makes the complex value's source a virtual
  two-term reduction of a materialized `[4; 4; 2]` input, discriminating along all three axes;
  replay computes it independently and the materialized twin computes both producers. It crosses
  core writes with every read, with and without zero, in all three standings. Every accepted
  nested program must keep `src` virtual and leave no read of it, and each standing must retain
  at least 100 programs with scopes in `Where` arms. Eight compiled anchors come
  specifically from those programs. The `src=reduce-init` family (gh-ocannl-2202) repeats that
  bounded cross with a materialized `[4; 4]` initializer read before the reduction. Its
  `101 + 5 * (4*i + j)` seed distinguishes both indices and stays clear of zero; independent replay
  starts its sum from that cell, and materialized twins compute the initializer read too. Each
  source family owns its guarded-scope floors and eight compiled anchors; ordinary families
  share the other 16. The extension adds 120,258 default programs (40,086 per standing) and
  324,486 widened programs, for 9,658,108 total. Its test-builder negative control replaces the
  initializer read with zero: the default run reports 107,196 findings, fails both semantic and
  compiled-anchor claims, and reaches all 71 verdict/census rows. The permanent self-control
  compares that dropped-read descriptor against the read-initialized replay. The original
  `src=reduce` census and correctness-run durations are recorded in staging#1924.
  The `src=reduce-chain-1/2` families (gh-ocannl-2249) add one/two virtual initializer
  links on the same bounded cross. The seed remains materialized; link `d` reads its predecessor
  at `(j,i)` and adds `211*d + 13*i + j`. Replay evaluates this descriptor arithmetic directly,
  never the IR. The two link outputs have index strides `(18,21)` and `(34,19)`, respectively:
  all 16 cells are nonzero, distinct and exact in f32. Twins materialize every link. All three
  consumer standings apply, but links themselves remain declared virtual, like `src`; inherited
  link placement is deliberately not another grammar dimension. Accepted programs must keep every
  link virtual with no surviving read. Each depth has its own inlining/guard/scope floors and
  eight guarded compiled anchors, raising the compiled sample to 48 without shrinking the 16
  ordinary anchors. Two dropped-link self-controls pin replay discrimination. Each depth adds
  120,258 default and 324,486 widened programs: totals 823,764 and 10,307,080, respectively,
  with 2,576,770 programs per widened shard.
  For each chain depth, Tier B requires a guarded anchor whose consumer reaches a write that
  reads unequal source coordinates (gh-ocannl-2259). The descriptor decides which write reaches
  the consumer, including overwrites within its loop. Guarded buckets prefer those witnesses.
  If the stride misses them, the last pick gives way to a witness from an unsampled bucket.
  The built oracle's `--plant-transpose` control makes only virtual links read `(i,j)` in place
  of `(j,i)`. It reports 60,308 Tier A findings and fails compiled parity, naming mismatched
  anchors on stderr. The original sample passed compiled parity under the same fault.
  `@test/operations/slow-virtual_inliner_oracle-plant-transpose` runs the compiled control on cc
  through `@slow` (gh-ocannl-2307). One descriptor per depth reads a partial write and the
  zeroed suffix under a guard. Its clean virtual and materialized arms must match replay,
  and its planted arm must match the replay with identity indexing at each initializer
  link. The two replays differ only at the witness's off-diagonal cell. The control compiles
  six routines. Tier B's normal sample is 48 anchors.
  The original `src=reduce` negative control is the strict probe of before gh-ocannl-2145,
  which ran every discarded arm's scopes (codegen hoisted them then), over the inliner without `guard_hoisted`: the table
  reports 2,869 strict address faults, all in `src=reduce`, across axes/axes, axes/flat,
  axes/trail, flat/axes, flat/flat and flat/trail layout pairs in every standing (staging PR for
  gh-ocannl-2145). One reproducible descriptor in every standing is `2x2 src=reduce
  P0=store:axes[t;s]{s:1..1,t:1..1}:src R0=flat[_;u+1]{u:0..2} Z;P0;R0`: the discarded arm's scope
  reads offset -6 of the 32-cell input. Codegen now renders those scopes under the guard, which
  `where_arm_scopes` pins on hand-built IR; `--only` selects descriptors for inspection without
  changing the grammar.

## Placement provenance and decisions

- **Where a virtualization candidate is refused is readable off its placement PROVENANCE, and four
  phases write into the same table** (gh-ocannl-658, pinned row by row in
  `test/operations/virtual_rejection_boundary.ml`): `decide_placements` applies the heuristic caps
  (`Visit_cap` / uncovered read, `Inline_reduction_cap`, `Inline_fanin_cap`) BEFORE any legality
  question, so a shape capped there may be perfectly inlineable; `check_and_store_virtual` rejects
  at store time and `inline_computation` at consumption time — each with its own closed type,
  `Tnode.capture_rejection` and `Tnode.instantiation_rejection`, so a code reported by the wrong
  stage does not compile (gh-ocannl-2665; the consumption-time backstop behind
  `148:scan-recurrence` is therefore a code of its own, `149:scan-at-inline`) — which is why two setters with
  different index maps as separate statements store fine as components and only fail once a read
  site cannot be served; and `cleanup_virtual_llc` commits a surviving read as `Surviving_read`,
  which is the absence of a rejection rather than one.
  Two properties of the store-time set are worth knowing before you chase one, and BOTH are read
  off pipeline order rather than off the arm. First, some of those arms cannot fire: nothing emits
  `Staged_compilation` (`Non_virtual 8`) today, and the passes minting barriers
  (`Non_virtual 141`), cooperative tiles (`Non_virtual 143`) and dynamic scatters
  (`Non_virtual 144` — `rewrite_one_hot_reductions`) all run after `virtual_llc`. Do not group arms
  by what they match on to predict this — `Scan_loop` (`Non_virtual 148`) and `If`
  (`Non_virtual 142`) are refused by constructor exactly as those are, and both fire on ordinary
  code.
  Second, **`Non_virtual 19` is live, and a note or comment telling you otherwise is stale.**
  `Assignments.lower` runs the algebraic rewrite tier — `Rewrites.apply`, gh-ocannl-483 — BEFORE
  `Low_level.optimize`, and its member `online_softmax` declares its cached probability cell as a
  `Declare_local` (`Online_softmax.hoist`, the consumer-side read hoist), so with that key on the
  arm fires for real; `row_hoisted_local` in the boundary test pins it on a plain hoisted local,
  since what the arm refuses is any `Declare_local` in the captured nest and not that rewrite's
  shape. Two qualifications: `online_softmax` is enabled by the `approximate` profile only —
  `performance` deliberately leaves the algebraic-rewrite gates alone as a numerics axis, and
  `reproducible` pins them off — and the rewrite's OTHER `Declare_local`, inside `emit_normalizer`'s
  scan body, never reaches 19, because an enclosing `Scan_loop` is refused as 148 first. (The
  running max/sum are `Scan_loop.carried` values, not locals.) Claims that
  `hoist_cross_statement_cse` is the only producer of `Declare_local` predate that tier.
  Both 142 and 148 arrive by two routes, and the pair is the general shape: the offending
  construct ENCLOSES the candidate's nest, so it is outside the captured subtree and only the
  caller can report it (`~guarded` / `~in_scan`, decided before the walk starts), or it sits
  INSIDE and the walk's own arm finds it. Same verdict either way — for 148 that one verdict also
  covers a scan the candidate merely reads from or sits beside (gh-ocannl-696).
  Pipeline order is what falsified 19's "cannot fire", and nothing tied the claim's copies
  together. So before moving a pass across `virtual_llc`, or adding one ahead of
  `Low_level.optimize`, list what cites the codes it affects, the checklist that change lacked
  (gh-ocannl-1015): `git grep -nE '19:declare-local|(Non_virtual|provenance) \W*19\b|Declare_local'`,
  say. Cite a code as `Non_virtual N` or by its tag, and any provenance by its tag or as
  `provenance N` — the spellings `provenance_tag_inventory` reads, and refuses when nothing has
  the tag they name: `Non_virtual N` a rejection code, `provenance N` any library tag
  (gh-ocannl-1081). `Non_virtual 52` is enforced earlier still (`trace_node_facts`
  raises `invalid_arg` on a `Concat` write index, so the virtualizer's arm never sees one). The
  tags themselves, and how they compose, are the TAG entry below.
- **A placement provenance is a TAG, and which kind it is tells you whether code reads it**
  (gh-ocannl-609): `Tnode.provenance` splits two ways. A decision nothing interrogates is a
  `Site "<code>:<kebab-reason>"` explaining itself — some sixty of those, minted across nine modules
  from the C renderer's storage queries to the scheduler's tile placements. A tag some other code
  reads back is a `provenance` CONSTRUCTOR: `Visit_cap`, `Inline_reduction_cap`,
  `Inline_fanin_cap`, `Read_before_write`, `Scope_local`, `Surviving_read`, and `Rejected`, which
  carries the virtualizer's rejection code. The split is a layering
  decision, not a style one — the type lives in `tnode.ml` (that is where `Placements` is), so a
  constructor per site would make the bottom module enumerate the vocabulary of every module above
  it, which is why the field was an unstructured `int` for years in the first place. The rule for a
  new tag: `Site` unless something matches on it.
  - The code is the integer the provenance used to be, so older issues and comments citing
    `Non_virtual 13` or "provenance 39" still resolve. Codes are NOT unique: `176`/`178` each name
    two different schedule sites, told apart by their reasons — collisions that predate
    `provenance_tag_inventory`, which pins them and refuses a new one (gh-ocannl-1081). A new tag
    takes a number its golden does not list; a test's own tag is spelled `N:test-<reason>`, the
    one spelling allowed to reuse a library number, and may be cited while a test applies `Site`
    to it.
  - `Rejected` keeps the s-expression of a `Site` with the same tag, because the recompute-price
    memo keys on it (`Ll_pricing.recompute_price_key`).
  - They compose STRUCTURALLY: `Placements.seal` records
    `Refined (Inline_reduction_cap, Site "1000:routine-settlement")`, rendered
    `39:inline-reduction-cap -> 1000:routine-settlement`. `Tnode.leading_provenance` walks back to the first tag (what `Ll_test.rejection_code`
    returns); `provenance_to_string` is the only place the ` -> ` separator is spelled.
  - The two readers are `Low_level.is_cap_provenance` and `cap_provenance_setting`, both exhaustive
    matches with no wildcard: a fourth cap does not compile until its policy and its config key are
    stated. `cap_provenance_setting` is what lets the `Local` host-access refusal offer "raise the
    cap" instead of only "materialize the node" — the distinction the integer could not express —
    and the advice is HEDGED, because `decide_placements` records only the first cap that fires
    (each arm is guarded on the placement still being undecided) and the legality rejections run
    afterwards, so raising the named setting can merely expose the next obstacle.
- **A dynamic-gather table (`Get_dynamic`) materializes at the read, and a table declared `Virtual`
  is refused** (gh-ocannl-734, `test/operations/gather_table_placement.ml`): the gathered row is
  only known at runtime, so no computation can be replayed at the read site — `virtual_llc`'s
  `Get_dynamic` arm therefore commits an undecided table `Never_virtual 17` right there, exactly as
  the sibling lane-extract gather does for its packed-uniform counter (`Never_virtual 146`), and a
  table that is already `Virtual` gets a `User_error` naming the node, both readings and
  `~requests:[ (tn, Materialize) ]`. Both `Get_dynamic` arms (`virtual_llc`'s and `cleanup_virtual_llc`'s) carry
  that check, so neither can answer a hand-built gather with a bare provenance collision. Only
  hand-built IR reaches this: `Assignments` lowering emits no `Get_dynamic`, and the pipeline's own
  comes from `rewrite_one_hot_reductions`, downstream of both arms.
- **A virtual node read under a `Round_read` inlines as a scope** (gh-ocannl-2809, gh-ocannl-2871,
  `test/operations/rounded_read_placement.ml`): the inliner leaves the computation as a
  `Read_local_scope` whose local holds the value at the node's own precision, and a setter's rounded
  self-read becomes a `Read_local`. A rounding's operand has the closed type `Low_level.read` (a
  tensor's or merge buffer's load, a local's read or the scope computing one, a literal, another
  rounding -- never arithmetic, whose precision its annotation would also set), enforced by the
  OCaml typechecker without a runtime validator check. So `simplify_llc` keeps a `Read_local_scope`
  when collapsing it would leave a non-`read` (a rounding to the scope's own precision lets
  `collapsible` through), and `substitute_unrounded_local` refuses the two-assignment collapse when
  the second assignment rounds the local: the substituted first value would be rounded from its own
  precision, not the scope's it was stored at (an f64 load), or not be a `read` at all. Similarly,
  `rewrite_one_hot_reductions` keeps `Read_local_scope` (replacing only its body with `Set_local`)
  when a guarded gather produces a `Where` rather than a `read`. A virtual NARROW node's scope
  computes under
  the backend's narrow-compute policy (gh-ocannl-517: cc renders bf16 arithmetic at f32 and does not
  round it to bf16) under a rounding as anywhere else; `Prefix_scan`'s narrow unfolded payload
  (gh-ocannl-2730), which rounds any source read now, matches the composed program, not a
  materialized source.
- **`virtual_llc` owns every placement decision for a tensor read it leaves behind**
  (gh-ocannl-805, `test/operations/virtual_decision_coverage.ml`). The always-on
  `validate_virtualization_decision_coverage` seam runs immediately after the pass and before
  cleanup: every `Get` / `Get_dynamic` in a statement cleanup will keep, including tensor-buffer
  reads nested in a kept inlined `Local_scope` body, must have an effective placement state (a
  lineage decision or declared intent). The intermediate IR still contains a virtual candidate's
  setter and its self-read, but cleanup drops that statement whole without visiting its RHS, so the
  seam mirrors cleanup's keep/drop decision and excludes it. `Never_virtual` counts -- it is the
  virtualizer's materialization verdict even though cleanup/backend finalization later resolves it
  to `Local` / `On_device`; a scope's `Get_local` and a `Get_merge_buffer` do not, because neither
  reads a tensor context buffer. This is deliberately a second exhaustive walk rather than an
  assertion copied into each read arm: forgetting a future arm fails at the pass boundary, before
  cleanup can make the result depend on whether it walks the undecided node's setter (`Virtual
  151/152`) or reader (`Never_virtual 17`) first.

## Recompute cost and footprint-scoped placement

- **A flip alternative's `fa_recompute_cost` is the cost model's count, not the traced proxy**
  (gh-ocannl-637 Part 2, gh-ocannl-1011): `Low_level.specialize_proc` prices each candidate through
  `Low_level.recompute_pricer`, a seam `Cost_model` registers at initialization (it sits above
  `Low_level`, so a hook is the only way the virtualizer can reach it — a program linking no cost
  model prices everything with the proxy). What links it below the tuner is `C_syntax`'s and
  `Schedule`'s use of `Cost_model.fork_join_updates`, so that function cannot leave
  `cost_model.ml` on its own: `recompute_pricer_linkage` goes red. The price is `Cost_model.analyze` over CODE the inliner
  produced, never a rewrite of it: `Low_level.instantiate_at_synthetic_read` runs
  `inline_computation`'s own core (`instantiate_computations`) at a synthetic read — a fresh symbol
  per axis ranging over the axis, a fixed or static position mirrored — then the SAME
  `post_virtualization_pipeline` `specialize_proc` runs (cleanup through the cross-statement CSE),
  on a placement copy in which the node is virtual. `specialize_proc` hands the pricer a WORLD per
  node: a virtual node's stored computations under the placements as the walk left them (snapshot
  before cleanup — cleanup's commitments are the default reading's, and a flip re-makes them), or,
  for a cap-materialized node (never stored — the cap fires before the walk), `walked_computations`:
  the walk itself (`virtual_llc`) re-run over the node's RAW setter statements in a scratch copy of
  the lineage with the node undecided. The re-run decides everything the flip changes about the
  node's own computation — capture point, refusals, the raw storage of a packed-uniform producer, a
  footprint read its setter no longer hosts retracting — so imitating any of those rules is the
  wrong fix (an imitation of the capture rules missed both the raw storage and the retraction). No nested
  expansion: a stored template already carries the producers inlined when it was stored. The
  scalar price memo (gh-ocannl-1113) belongs to that analysis, bounded to 128 resolved worlds:
  `recompute_price_key` captures canonical computations, referenced nodes' effective placements
  and bounds/host facts, and the mutable static-domain snapshot. Validation and refusal still run
  in each specialization; the memo retains no private placement table. Both exact counts and
  inexact `None` results are reusable, and replacing the registered pricer clears the memo. Three
  traps: (a) pricing must not draw on `Indexing.get_symbol` or `get_scope` — generated code prints
  those counters, so a pricer that drew from them would renumber every later routine's goldens;
  `virtual_llc` and `inline_computation` take `?fresh_symbol`/`?fresh_scope`, and pricing passes the
  negative `pricing_symbol`/`pricing_scope`; (b) exactness is per leg (`rc_flops_approx` /
  `rc_bytes_approx`) and the seam gates on the op count only — a read under a guard's arm makes bytes
  a bound while ops stay exact (a diagonal producer's consistency guard). Pure range guards use
  eager 0/1 multiplication of signed-index comparisons (gh-ocannl-1094) when the scoped simplifier
  proves every affine multiplication and partial sum total over the active loop/static domain.
  Their guard overhead is exact too (affine write positions, multi-setter components); unknown or
  potentially overflowing domains retain `And` and a bound. Negative indices are allowed by the
  proof; it does not assume nonnegative substituted coordinates. `Where` still gates the operand
  read, whose solved index can be negative or out of range on unmatched iterations.
  `Schedule.partition_breakpoints` uses `Low_level.is_pure_index_conjunction` to descend these
  products too; numeric or floating products stay opaque. The shared classifier identifies the
  Boolean representation, while the arithmetic-totality proof remains private to simplification.
  Ordinary short-circuit conjunctions and conditional arm arithmetic remain bounds. Exactly one
  matching
  arm alone cannot prove uniform `&&` overhead: the upper comparison may execute a different
  number of times at different read indices; (c) a flip the store refuses (a scalar reduction's
  operand read escapes the setter it would be captured at, `9:`) is refused by the re-run walk and
  carries the proxy — and, since gh-ocannl-1093, the refusal itself as `fa_refused`, which
  `Autotune.rank_flip_candidates` and `Memory_budget.fit` exclude (the proxy of a scalar reduction
  is its whole extent, so it used to rank first and take budget slots). The walk tags who refused:
  its own store verdict refuses the `Footprint` flip too, a read site the inliner cannot serve
  (`13:`) only the `Inline` one. Stored worlds validate every live read too (gh-ocannl-1152):
  a footprint may retract inside a virtual consumer's storage pass before instantiating that
  read, leaving a cap-materialized node with a retained template and an unservable inline flip
  (`footprint_materialization.ml`, stored-refusal row). Validation writes no placements, so a
  stored world shares the walk's snapshot: `instantiate_computations` returns a packed-uniform
  counter instead of committing it, and only the keepers of the body (`inline_computation`, and the
  pricer's `instantiate_at_synthetic_read` on its private copy) pin it with
  `pin_lane_extract_counter`. The ordering is otherwise as before: `specialize_proc` multiplies the one-read
  count by the instantiations (read multiplicity, or `per_cell` for a footprint reading) and falls
  back to the proxy (reduction extent × multiplicity × transitive fan-in, `fa_modeled = false`) when
  the op count is only a bound. A test that stages a "decoy" or a budget cut on cost ORDER must build
  the order from modeled costs, not from fan-in counts; and a test that wants the visit cap needs a
  read off the reader's write position (a copy-position read is rmw-exempt, so two identity readers
  do not trip it). The relationship pinned is PRICE = EMITTED READ, per shape and through the seam,
  in `test/operations/cost_model_template.ml`.
- **The three caps have a cheaper landing spot than `Never_virtual`: footprint-scoped
  materialization** (gh-ocannl-616, `virtualize_footprint_materialization`, default on). When a cap
  would materialize a node whole but every read of it is an affine sub-image read — a diagonal
  `a[i, i]`, a slice, a cell read under loops its index does not mention — and the readers'
  iteration boxes together hold fewer cells than the node (`footprint_eligibility_query`, the
  profitability rule: both forms pay the same per-instantiation cost, so only the instantiation
  counts compare), `decide_placements` leaves the node undecided and records it in the
  specialization-local `footprint_scoped` table instead; `virtual_llc` then serves each read from a
  fresh scratch node in the `footprint` namespace (`Low_level.footprint_namespace`, how a test tells
  them apart) shaped like the READER's box, filled by a prologue that is the ordinary
  `inline_computation` instantiation at the read's indices under fresh loops. WHERE the prologue
  runs is the semantics: right after the top-level statement of a local producer's last write —
  the position its materialized buffer would have been complete at, so the scratch snapshots
  exactly what that buffer would have held even when a later statement rewrites a template input
  (review round 1 found the reader-side placement diverging from the cap's reading there) — and
  ahead of the reader's statement for an inherited template, the recompute-at-read reading
  inlining gives it, which is why an inherited template reading the reader's own target declines
  (`template_leaves`), why a reader placed before the producer's last write is ineligible, and why nothing but the producer may be written between its first and last write statements (a shared loop rewriting an input after the producer, a tensor OR A LOCAL rewritten between two
  accumulating components — local effects come from the routine's `Affine.statement_effect` rows,
  a local write inside the producer's own statement included, and a dead loop is no writer for it
  or for the prologue's position: the prologue replays every component after the last write;
  rounds 2-5). A read under a SCALAR gate (a `Where` arm, a gated operand) is not an `If` guard:
  `a_gated`, not `a_guarded`, marks it, and such a node is ineligible (round 7: the gate may be
  what keeps an instance in range, and the prologue is unconditional).
  A reader statement that writes a local is ineligible too (an inherited prologue, ahead of the
  statement, would see the local as it was; round 10). An explicit preference exempts its node from
  the caps even where the form cannot serve the reads; the node then inlines. Flip pricing is per
  read CELL in both readings (`per_cell`: the sites' fiber cardinalities, 1 per injective site),
  and an inherited footprint-scoped node offers its `` `Inline`` flip only. A
  consumption-time rejection after a scratch was minted is harmless: cleanup's scope-target
  retraction turns the stranded prologue into an n-cell gather of the buffer
  (`case_rejection_after_footprint`).
  Four more things that are easy to get wrong: (a) the decision is per ROUTINE, not a placement — a
  consumer routine footprint-scopes a node an earlier routine left `Virtual` on the template's own
  reduction extent (`template_facts`, read-only over the persistent `traced_store`, registering no
  unmentioned operands), the gh-573 corner, and the node stays
  `Virtual 152` in the lineage; (b) a read may be footprinted only in a MATERIALIZED
  consumer's setter, in a single-writer top-level statement, unguarded, outside a scan and outside
  a storage pass — anywhere else the read would land in a stored template (replayed by a later
  routine where the scratch does not exist), so the decision RETRACTS at that read: to the cap's
  own materialization for a local producer (recorded in `footprint_retracted`, so the decision
  surface stops offering the `` `Footprint`` flip), to plain inlining for an inherited node or an
  explicit `Context.decide_footprint` preference (exclusive with `decide_inline` per node —
  `prefer_inline` / `prefer_footprint` withdraw each other, so a search trying a node's sibling
  flips does not accumulate them); (c) the scratch's traced entry and its
  `Never_virtual 153` placement are minted in the virtualizer, ahead of `reconcile_traced_store`,
  which would otherwise read the scratch's write-then-read as a fresh node's read-before-write and
  demand it from a prior context. The scratch's `Minted_scratch` kind carries the constraint
  (gh-ocannl-1481) because every autotune candidate
  compiles the base lowering's code over its own compile's fresh `optimize_ctx`
  (`Context.rebase_lowering`), whose lowering minted a different scratch, so a
  table entry left the base's scratch with no placement there and the materialization query of the
  time asserted. `Placements.seal_node`, which replaced it, would call such a node `Virtual`.
  Any node a lowering mints for its own code carries its default placement in its kind
  (`Online_softmax` does); (d) `flip_candidates` is ONE record per node (gh-ocannl-1017):
  `fc_default` (the reading the policy chose) and `fc_alternatives` (the mutually exclusive
  readings a search may take — `` `Materialize``/`` `Inline`` for a footprint-scoped node, only
  `` `Inline`` for an inherited one, `` `Inline``/`` `Footprint`` for a cap-materialized node with
  a strictly smaller footprint), built in `specialize_proc` where both facts are known. The flat
  list it replaced cost nine review rounds across five consumers re-deriving the grouping, the last
  one an inference of the default from which records exist (an inherited footprint-scoped node and
  a cap-materialized one both offer a lone `` `Inline``). Consumers decide a candidate whole — keep
  the default or take one alternative — top-N cuts count candidates, and certainty bounds read
  `fc_default`, never the alternatives' shapes; `Autotune.placement_floor_withheld` is the one
  place a candidate's standing gates the floor.
  The profitability comparison is strict, so a node's SIZE decides where a cap lands: read over
  exactly its whole domain (a tie), it is materialized whole. Given spare cells, it is
  footprint-scoped. See the fan-in boundary for footprints with a cap fallback below. A fixture
  that needs the consumer to see through a would-be visit-capped producer lifts
  `virtualize_max_visits` explicitly (gh-ocannl-2276; `test/operations/virtual_chain_fanin.ml`'s
  phase-12 landing legs pin both sizes).
  Structural probe for "inlined": `count_get` of the node, never `count_scopes` — the simplifier
  collapses a single-assignment scope into its expression. Pinned row by row, with executed parity
  against the materialized and (where the cap alone stands in the way) the inlined reading, by
  `test/operations/footprint_materialization.ml`; end to end through the default GPU schedule (the
  scratch crosses the prologue/reader statement boundary, so fission lifts it `On_device`, the
  two-launch form the issue ships first) by `test/operations/footprint_diagonal_einsum.ml`.

## Stored templates and capture walks

- **A stored template carries only the operands that evaluate** (gh-ocannl-625,
  `Ll_interval.For_low_level.elide_unevaluated_operands`, applied by
  `Ll_capture.For_low_level.check_and_store_virtual` after its legality walk, so acceptance is
  unchanged): the arm of a `Where` whose condition is decided, and the operand behind an
  `And` / `Or` / `Relu_gate` decided shut, become `Ll_precision.elided_operand` (`ll_precision.ml`:
  `Constant 0.` annotated at the constant's own `single`, descriptive in every slot, gh-ocannl-1739;
  `virtual_llc`'s decided-`Where` arm and `live_view` write the same form). Every reader of
  `optimize_ctx.computations` — the merge-taint (`computation_reads_merge`) and spliced-read
  (`record_spliced_reads`) scans at a later routine's entry, the fan-in guard, footprint
  eligibility, flip pricing — then sees only reads that execute, so such a read neither taints nor
  registers provenance. The issue proposed storing the
  `simplify_llc` residual instead, which would carry interval decisions taken under the
  producer's loop extents and bounds candidates, and those need not hold at the replay site; the
  consumer's own simplify runs where the template replays, threefry operands included
  (gh-ocannl-1498). Elision changes no evaluated expression, so it is
  exact wherever the template replays; the consumer's simplify still folds the decided `Where` in
  every ordinary position. Decisions must hold wherever the template replays: the loops of the write
  index's symbols do not extend the interval environment (the inliner substitutes the read site's
  index, which need not lie in the producer's extent; a kept reduction loop keeps its extent, so it
  decides), no bounds candidate is consulted (the decision would settle it at store time,
  refusing a later writer, for a template that may never be consumed), and a test is decided only
  if it comes out the same at every precision it may be evaluated at — its slot's precision as the
  renderer reads it (a homogeneous operator's result precision, a `Where` condition's own
  annotation) through `compute_prec`/`accum_prec` unknown at store time, so `[ prec; Ops.single ]`
  for narrow floats (`half`, `bfloat16`, `fp8`) and `double` (Metal renders `double`-annotated
  scalar `Where` conditions as `float`) and `[ prec ]` for `single` (gh-ocannl-2958; shared with
  nested `Where` guards inside `interval_of`, and `Mul3` checks its left-associated intermediate
  product; review round 1: `2049 = 2048` is false in single and true in half). The float `0 * x` the issue
  also named is not dead under exact IEEE (`0 * inf` is NaN); under `fp_finite_math`, `Fp_algebra`
  folds it on the raw lowering, ahead of storage. This store-time pass remains load-bearing
  alongside `virtual_llc`'s `walk_scalar_operands` for raw-captured `Set_from_vec` templates and
  for shut gates over `Arg1`/`Arg2` projections whose discarded side mentions an RNG conversion.
  Pinned, with executed parity against the
  materialized reading, by `test/operations/stored_template_elision.ml`.
- **The walk itself skips the dead arm of a decided `Where` and shut gates** (gh-ocannl-1469,
  the consumer's half of the entry above): `virtual_llc`'s scalar walk (`walk_scalar_operands`)
  asks `Ll_interval.For_low_level.where_condition_decided` (the same every-precision test) at each operand's slot
  evaluation precision and walks only the live arm of a decided `Where`, the dead one becoming
  `elided_operand` (`Constant 0.`) when `preserves_elision_types` permits it — so a routine's own
  constant-condition `Where` around an
  inherited merge-tainted read is no longer refused for code that never runs (`Arg1`/`Arg2`
  already collapsed this way, review round 9 of gh-610/611). Its environment is the static
  indices plus the enclosing loops, minus the `~opaque` ones: the phase-1 capture of a `For_loop`
  candidate makes the candidate's write-index symbols opaque, since that walk IS the stored
  template; any other loop's symbol in stored code gets the store refused (`Non_virtual 9`/`10`),
  so its extent decides soundly. A guard (`If`) narrows nothing here. For `And`/`Or`/`Relu_gate`,
  `walk_scalar_operands` likewise skips a decided-shut second operand (turning it into
  `elided_operand`) when `preserves_elision_types` permits it (`stored_template_elision.ml`, the
  consumer shut-gate cases; `where_elision_types.ml`, integer/half parity and one-pass nested
  gates); `preserves_elision_types` checks `float_valued` only on integer slots,
  `mentions_rng_conversion` unconditionally, and C-type promotion (`typed_at_slot` / `c_int_typed` /
  `renders_no_wider`) so erasing a dead arm or shut gate operand preserves the width of an
  expression over C-`int` truths or `float`-typed nonfinite literals. `fold_llc`'s `Where` folds
  apply the same rule,
  preserve typing and RNG properties across child simplification (`preserve_where_arm`), and keep
  the replaced `Where`'s annotation for heterogeneous consumers. A runtime-dependent gate or an
  erasure that would change integer float-promotion, C-type promotion, or RNG store-width pinning
  is still walked.
  The capture walk's opacity can still meet such a read in an arm only the candidate's own
  write-index loop decides (gh-ocannl-1514): there the walk does not inline it but records a hit
  against the code's OWNER (the setter whose right-hand side holds it, else the candidate), and a
  store whose own node has a hit is refused as `154:capture-reads-merge` — the candidate
  materializes, and the emit walk, holding the loop's extent, skips the arm or raises the
  merge-splice error if it is live. A sibling setter's hit refuses nothing (consumption drops
  sibling setters), and a node already committed virtual keeps the merge-splice message. Recording
  instead of raising is the point: an aborted walk would strand `spliced_reads` and placement
  side effects that nothing rolls back (`stored_template_elision.ml`, the capture cases).
  gh-ocannl-1551 generalized the hit (`capture_hit`) to the two other inherited reads that refuse a
  routine where they execute: routine-local scratch (`155:capture-reads-local`) and a template that
  cannot be instantiated at the read's indices (`156:capture-read-uninlinable`, reported through
  `inline_computation ?on_inherited_unservable`, which commits nothing).
- **Routine-local scratch an earlier routine placed is judged on the code that executes**
  (gh-ocannl-1620). `Local` is only ever an earlier routine's finalization decision, so a `Local`
  node at `decide_placements` is inherited, with or without a template in the table. It has no
  incoming contents: every read the routine EVALUATES must be strictly covered by the routine's own
  earlier writes. The raw facts cannot say that — `trace_node_facts` and the raw coverage verdicts
  see both `Where` arms, take guards as taken, and exempt copy-position reads — so
  `Ll_interval.For_low_level.live_view` (the raw code with dead loops dropped and every arm the emit walk decides
  dead made `Constant 0.`; analysis only, never stored) feeds `an_live_reads` and a strict
  `an_live_coverage` (a guarded write counts only where its guards dominate the read, as for spliced
  reads). A condition that reads a buffer is never decided there: the emit walk decides it after
  inlining, which the interval analysis cannot see through. Rules: no live read decides nothing (a
  read-only node in a dead arm is no input, its placement untouched); a covered read executes on the
  routine's scratch; any other read is refused with `inherited_local_read_rejection`, in
  `decide_placements`, ahead of the `Local -> On_device` read-before-write promotion (an
  inconsistent transition). **No stored template may hold such a read**, covered or not: it would
  replay wherever the template does, in later routines too. The capture walk's `155` hit stands for
  covered reads, and outside a capture the emit walk records the setter owning the read
  (`local_dependents`), refusing its per-statement store with the same `155`; a packed-uniform
  producer's RAW capture, which no walk reads, is scanned for such a read (`raw_local_read`). **One
  exception** (gh-ocannl-1645, `carried_local_read`): an owner already committed virtual has no
  materialization fallback, and recompiling a training step in the lineage that ran it is the
  ordinary case — the first compile stores the virtual `w.grad`'s template while `y.grad` is
  undecided, and only its finalization places `y.grad` `Local`. Such an owner's read is admitted
  (recorded as no hit) when this routine reads the node live and strictly covers it; an undecided
  owner still materializes (the cheaper outcome, pushing no refusal onto later routines). The
  uncovered case never reaches it (`decide_placements` refuses it first), so the coverage half only
  adds the read-in-a-dead-arm (`Unread`) exclusion. **Replay is judged on the emitted code**
  (gh-ocannl-1646): a stored template's scratch reads are covered at replay or refused at replay,
  never silently uninitialized. `refuse_uncovered_local_reads`, run by `specialize_proc` on the
  final code just ahead of `reconcile_traced_store`, applies `live_local`'s judgment (over
  `live_view`, strict guard-dominating coverage, per node) to every live read of a `Local` node,
  however it got there: an inherited splice (whose operand the raw code need not mention, so it
  would otherwise only reach the reconcile bookkeeping and read uninitialized scratch), a footprint
  prologue, or the replay of a template this routine just stored. That is what lets the exception
  admit a dependency the lineage did not carry (a declared-virtual consumer's first template, a
  re-store whose inherited template did not read the node): a later routine replaying it covers the
  read or is refused. Gating on `spliced_reads` instead would miss the in-routine replays. Pinned by
  the `carried, ...`, `replayed, ...` and `new dependency` cases and `lc5` of
  `stored_template_elision.ml` (base: the uncovered replays compiled; mutant with the check off:
  they and the later uncovered replays compile again), and by `lineage_recompile_step.ml` (three
  SGD steps in one lineage, bitwise against a `decide_materialized` lineage). The rules above are
  pinned, executed against the materialized reading, by the `local, ...` cases of `stored_template_elision.ml`
  (lineages with and without a stored template; partial, guarded, read-before-write and
  uninitialized-accumulation controls). Boundary: the rules apply to `Local` nodes only — a fresh
  node read only in a dead arm still gets the raw `37:read-only-input` placement (over-materializes,
  values correct).
- **A store replaces the components it supersedes** (gh-ocannl-1653). A template replays as one
  scope local written by each component in turn, oldest first, and `check_and_store_virtual` used to
  prepend unconditionally, so a recompile in the lineage that ran a step added a whole copy of each
  re-stored node's components (measured on `lineage_recompile_step`: 29 → 42 → 55 … stored
  components, the recompiled routine 53 → 124 → 218 … 2950 statements over eleven compiles; a
  single-setter node also gained the range guards of a multi-component one). `supersede` now runs at
  store time, so the recompiled routine's own reads already replay the reduced list: a component
  whose first statement is `Zero_out self` replaces the whole template (older components wrote only
  the local it resets), and a PLAIN component (no read of `self`, no statement-level local) drops
  its newest alpha-equivalent twin (CSE's comparator, `alpha_comparators`) when every component in
  between is plain too: a masked assignment with the same mask and value overwrites its twin, and an
  intervening accumulation must not end up replaying ahead of the local's first write. An
  accumulation is never dropped (two identical ones both contribute). Boundary: a re-trace whose
  template TEXT differs still prepends. A test counting components or reads of a template after a
  same-code re-store must expect the count to stay, not grow (`stored_template_elision`'s carried
  cases read the template's head instead). Guards: `lineage_template_supersession` (counts, sizes,
  executed parity against materialized lineages, and the controls each mutant fails),
  `lineage_recompile_step` (flat totals and routine sizes over eleven compiles).
- **What a capture walk does to code its template drops** (gh-ocannl-1551). Phase 1 of a shared
  loop walks every setter of the body, though the stored template keeps only the candidate's. Two
  divergences from the emit walk were real (`capture_pass_side_effects.ml`): (1) a statement of
  another node stored on its own inside the walk (only under width-1 enclosing loops, else `147`)
  was stored once per phase-1 walk and again by the emit walk — duplicated components, so an
  accumulation replayed twice; such stores are now provisional, restored away when the walk ends
  (a later setter of the same walk still inlines them, so they cannot be skipped); (2) a sibling
  setter's right-hand side was walked with the CANDIDATE's write-index loops opaque, entering arms
  the emitted code never evaluates — committing an unservable local producer `Never_virtual` and
  marking an inherited template's operands spliced; a setter the walk will not store, not the
  candidate's, now decides `Where` with every loop's extent, as the emit walk does. **Nested-loop
  candidates are deferred out of outer Phase 1 in program order** (gh-ocannl-2551, retiring
  gh-ocannl-1620's stated boundary): `loop_candidates` filters `reverse_node_map` by `body_writers`
  (descending into `Local_scope` bodies to match `trace_node_facts`, so sibling loops reusing a
  symbol never claim each other's candidates in either phase). When outer Phase 1
  (`in_storage_pass = true`) enters a nested live `For_loop`, it adds those candidates to
  `deferred_nested` (cleared with `provisional` when each candidate's Phase 1 ends). Because
  deferral starts at the nested loop rather than across the whole outer body, an earlier bare write
  before the nested loop still feeds intervening captures provisionally, while setters inside/after
  the nested loop skip bare `store_statement` (preventing spurious
  `9:sibling-escaping-read-index` / `147` rejections and declared-virtual crashes) and later outer
  reads — both direct in `loop_scalar` and transitive in `close_replay_scalar` via the shared
  `is_deferred_read` predicate — retain `Get` for `close_replay` once Phase 2 captures the nested
  loop normally. Captures also reject `Get_local`/`Set_local` in the candidate's own retained
  statements (checked via `computation_free_locals`, so a discarded sibling setter in a shared loop
  cannot falsely reject a valid virtual candidate) that reference block-scoped `Declare_local`s
  declared in an enclosing `For_loop`/`If`/`Scan_loop` (`enclosing_locals`, `19:declare-local`).
  Routine-level `Declare_local`s referenced directly or transitively (through retained `Get`s) by
  an observable output are checked at the end of `virtual_llc` by `materialize_observable_readers`
  via `replay_local_deps` (which specializes retained `Get (dep, idcs)` through
  `instantiate_computations` and dead-arm/dead-gate elision over the read site's loop ranges, and
  carries each read site's in-scope lexical binders, including unconditional sibling `Local_scope`
  binders, into retained dependencies so self-contained or dead-arm replays stay virtual): undecided
  observable outputs with remaining free locals are committed `On_device`
  (`Observed_reader_reads_local`), and committed-virtual observable outputs are then checked against
  those planned persistent placements (so a declared-virtual reader whose retained dependency is
  itself observable and planned to materialize is not falsely refused) and refused in the producing
  routine via `virtual_unstorable_rejection` (`19:declare-local`) if any free local still remains so
  `Context.observability` cannot classify them recomputable (gh-ocannl-777). Unobservable templates
  stay eligible for
  same-routine inlining (`flip_twins`) and for a later routine declaring the same `scope_id`
  (`footprint_materialization`'s `inherited-local`); `check_inherited_free_locals` checks each
  closed replay body (after fixed-index component omission, supersession, `close_replay`
  dead-operand elision, and skipping `Local_scope` bodies that retract to buffer reads via
  `scope_retracts_to_buffer`) and refuses any later routine read where a free `Get_local`/`Set_local`
  is not in scope at the read site — tracking `Declare_local`s in `Seq` order (`visible_locals`,
  gh-ocannl-2100), enclosing `Local_scope`/`Scan_loop` carried binders (not `Scan_loop` initializer
  scopes, whose blocks close before the loop in `C_syntax.pp_ll`), and unconditional live
  non-retracted sibling `Local_scope` binders in the same statement (`scalar_sibling_scope_binders`,
  gh-ocannl-2258, propagated both at outer RHS sites and inside `close_replay`'s `Set_local` arm;
  one-arm `Where` / gated binders do not bind siblings outside the conditional; footprint prologues
  whose missing binder lives only at the original read site report `` `Unsupported `` so
  `footprint_get` falls back to inlining at that read site) — via
  `inherited_uninlinable_rejection ~code:"19:declare-local"`. Pinned by `capture_pass_side_effects.ml`'s
  `nested loop under a width-1 capture`, later-reader, declared-virtual, overwrite-timing,
  bare-provisional, enclosing-local, provisional-before-nested-overwrite, transitive-chain,
  two-routine top-level-local, and reused-inner-symbol cases, and `virtual_shared_loop_replay.ml`'s
  `dead-arm-mid-write-read` control for `165:capture-mid-write-read`. Shared loops are hand-built
  IR (`Ll_test`); `Assignments` lowering gives each assignment its own nest.

## Reduction and fan-in caps

- Big-reduction producers are forced `Never_virtual` by `virtualize_max_inline_reduction`
  (default 16) — remember it when a structural expectation assumes inlining.
- Wide-fanin producers are forced `Never_virtual 41` by `virtualize_max_inline_fanin` (default 8,
  gh-573): a node whose fully-inlined computation would load more than that many distinct
  materialized nodes — accumulated through chains of virtual producers, per write-overlap group of
  setters (`traced_array.setter_groups`) — materializes,
  resetting the fan-in downstream. This is the guard that breaks residual-stream-style running sums
  (per-cell multiplicity passes the visit cap because copy-position reads are rmw-exempt, yet each
  consumer re-sums the whole prefix); a structural expectation assuming a deep all-virtual chain
  must disable it (`(Low_level.virtualize_settings ()).max_inline_fanin <- -1`). Like the other caps it
  is a flippable policy prior, not legality (`test/operations/virtual_chain_fanin.ml`). **The cap's
  bite depends on how many distinct transitive materialized inputs a chain accumulates — which varies
  with depth AND with graph shape at constant depth — so a cap conclusion holds for the graph it was
  measured on and not for a size class.** On gpt2_mini specifically (4 layers, gfx1151,
  `report-gh612-hip.md`), caps 16, 32 and −1 all emit a **135-kernel** arm A, yet only cap 32 is
  actually placement-identical: at cap 16 one node's worth of placement difference appears (the final
  layer norm gains a materialized `n792`) *behind an unchanged kernel count*. Node counts proxy guard
  firings; nothing logs provenance-41 decisions, so they are not firing counts. **Equal fission width can absorb a changed
  materialization decision, so a kernel count cannot establish that a cap did nothing — compare the
  emitted PARAMETER-SIGNATURE multisets and the materialized-node sets** (`benchmarks/gh612_cells.sh
  diff`, which needs only a snapshot). Three distinct levels, and conflating them is easy: a kernel's
  pointer parameters are exactly the materialized nodes it touches, so signature multisets track
  PLACEMENT and are insensitive to the crowned tile; kernel BODIES also move with the tile, so a body
  diff is not evidence of a placement change; and the count of newly materialized NODES is the proxy
  for guard firings, not the count of changed signatures — one materialization changes several
  consumers' parameter lists (on gpt2_mini, cap 8's 16/17 exclusive signatures come from 4 nodes:
  0/1/4/9/23 for caps 32/16/8/4/2). **A zero placement difference does NOT prove the guard was silent,
  so no fan-in bound follows from it**: `decide_placements` assigns provenance 41 only to a node not
  already placed, and `virtual_llc` afterwards rejects inlining for its own legality reasons, so with
  the cap disabled a different mechanism can materialize the same node and yield an identical source.
  The observable statement is all there is, and only at the caps actually swept (2, 4, 8, 16, 32, −1):
  placement differed from cap −1 at 2, 4, 8 and 16, and matched at 32. Nothing is established for
  caps between or above those. Cap 4 beat the default 8 by a
  non-overlapping 5.7% in a block order-balanced in BOTH the searches and the pass-2 replays (5.5%
  was the same six artifacts replayed in an unbalanced order; three replay sets of them spanned
  5.5-6.5%, so an identical schedule varies ~1pp run to run -- all three non-overlapping), and balancing that order matters: a fixed order
  confounds the cap with session position, which was worth ~1.4pp of an apparent 7.1%.
- **The fan-in guard charges a value select as the backend renders it** (gh-ocannl-1775). Where
  `Backend_intf.charges_select_arm_union` holds (cc's eager policy), a `Where` that `speculable_select` admits is
  a blend evaluating both arms, so a setter is charged the UNION of the arms' loads (distinct nodes,
  never the sum of sizes); elsewhere (CUDA, Metal) one arm -- the one whose loads are the most
  AFTER transitive expansion (gh-ocannl-1874), every tied one kept (gh-ocannl-2098, below): an arm
  loading one virtual node can replay more than an arm loading three materialized ones, so a choice
  on direct loads under-counts. HIP's load-free blend adds no arm loads, so its guard also
  uses this wider-arm calculation (gh-ocannl-2427). Hence
  `setter_reads` keeps each setter's `read_charge` -- unconditional loads plus every select's arms
  and its `speculable` admission, unresolved -- and `decide_placements` resolves it
  (`resolve_charge`) with its transitive `expand` under the backend's flag; the cached analysis
  stays backend-independent. The flag reaches it only through `Comp_lowering.lower_assignments
  ~facts` -- the compile and `Context.lowered_for_decisions` alike; `Low_level.optimize`, and so
  `Ll_test`, default to the short-circuiting reading, so a hand-built test of a select decision says
  which reading it asks for. Admission is judged before inlining at the arms' annotations, while the
  renderer judges it after virtualization at the compute precision (and HIP keeps `?:` over a NaN
  literal): the guard can charge the union where the select ends up branching, never the reverse --
  the materializing direction. Across components the charge is per write-overlap group
  (gh-ocannl-2228; `setter_groups` owns the rule): disjoint components each sit under an index-only
  `Where` no backend blends, and components whose writes may share a cell are charged together.
  Pins: `virtual_chain_fanin`
  phases 1c, 1d (the arm chosen after expansion) and 2b/2c (two-sided on the running backend),
  `access_fold`, `backend_facts`, and `op_table_compile` against the emitted kernels.
- **To time a whole program under the other select rendering, override the fact, not the
  renderer** (gh-ocannl-2326). `Backend_intf.with_select_blend ~facts ~blend` states
  the eager or short-circuit policy for one backend's record on the calling domain, and both readers take it
  through `effective_facts`: `Comp_lowering.lower_assignments` (so the guard charges the union exactly
  where the renderer blends) and the cc/CUDA/HIP renderers. `Cuda_backend.with_select_rendering`
  wraps it for `bench_cuda_select`. An as-written segment keeps the placements it was lowered
  with, so over one segment the arms differ in rendering only. Not in the schedule cache's
  identity: time under it with the cache bypassed. Pin: `select_blend_override`.
- **A node passes downstream its ALTERNATIVES, and a consumer is charged the maximum over them
  joined with its own loads** (gh-ocannl-2047, gh-ocannl-2098, gh-ocannl-2128). An alternative is a
  load set one read of one cell can run: one per write-overlap group of setters (a read replays
  every setter of its group, in sequence), one per short-circuiting select arm, and for a node with
  both local setters and inherited components the union of one group of each. Choosing before the consumer's loads are joined under-counts: `p := where m
  (x+y) z` read by `c := p + x + y + w` costs `{m,x,y,w}` = 4 through the wider arm, but the cells
  with `m = 0` run `{m,z,x,y,w}` = 5; a narrower setter is the same. `resolve_alternatives` keeps
  every MAXIMAL set (the antichain under inclusion; exact, since `A ⊆ B` gives `A ∪ X ⊆ B ∪ X`) in
  its beam over loads and selects, and the guard's memo holds each node's list. The node's OWN
  charge stays per-read: the widest alternative (a concat of nine single-source components costs 1,
  not 9). Two conservative rules sit on top. First, the union of the tied widest sets stays one more
  alternative -- a floor, so no downstream charge is below the one-set reading's and commuting tied
  setters or respelling a select (`where (not m) (y+z) (x+y)`) cannot move one; it over-counts a
  consumer of mutually exclusive ties. Second, every list is capped at
  `Low_level.max_fanin_alternatives` (8): past it the antichain, ordered by cardinality then
  `Set.compare_direct` (node creation order), keeps its first 7 and unions the rest into one, a
  superset of real paths, so a capped charge can only be higher (k successive incomparable selects
  otherwise hold 2^k sets; with equal widths the merged tail can swallow the whole list). The own
  charge is taken before the memo is capped. Cycles keep their shared union charge above. With
  `log_level > 1` the guard prints `fan-in alternatives: <node> keeps <n> (own charge <w>[,
  capped][, multi-site <dep> x<k>|iterated])` to stderr for each node keeping more than one or
  reading an inlined dependency at several sites, so "does test X hit a fan-in tie, a narrower
  alternative or a multi-site read?" is a grep. Pins: `virtual_chain_fanin` phase 8 (tied setters in
  both orders), 9 (local x inherited ties), 10 (tied arms in both spellings, cross-routine,
  successive selects) and 11 (narrower arms and setters, the fresh-input control that is charged the
  max not the union, a virtual copy, a materialized producer, cross-routine, and the cap's merged
  tail in both setter orders), each executed against a reference and a materialized reading;
  `access_fold` pins the antichain and the cap against an enumerated oracle.
- **A read at k distinct sites runs k alternatives** (gh-ocannl-2196). The per-cell maximum sees one
  evaluation of the producer per load, but `c[j] := a[j] + a[j+dim]` over a concat evaluates two
  cells, so two setters' computations. `read_charge.sites` keeps each contributor's distinct
  `Read_site`s per level (a `Get`'s index array; a gather's indices, axis and spliced value), and
  `resolve_alternatives` expands a k-site load k times, pruning after each: the widest union of k
  alternatives with repetition, the max over k-multisets. It is tighter than the union (three slices
  read at two sites cost the widest pair) and saturates at it (k is capped at
  `max_fanin_alternatives`). The level is the read's sink: the same index twice is one cell, two
  arms of one select never pair, a read beside a `Local_scope` body's read does, and an arm
  re-reading a site an enclosing level already read runs nothing new (gh-ocannl-2228; a re-read in
  a sibling select or a sibling arm is still charged). A site whose index mentions a
  loop one evaluation iterates -- inside a `Local_scope` body, or an enclosing loop absent from the
  written indices (a reduction; `setter_facts` passes them as `~iterated`, a stored computation's
  are the loops absent from its `self` write) -- is `Read_site.Iterated` and charged every
  alternative. A materialized dependency still counts once. Note that a stored computation usually
  carries its dependencies inlined, so the inherited path rarely meets a multi-site `Get`; the
  collector is one either way. Pins: `virtual_chain_fanin` phase 12 (two-site concat in both setter
  orders, same-index and cap-equality controls, the three-slice tightness control, the two-site
  select in both spellings and readings, a reduction over both slices, cross-routine), 13 (a cell's
  sequenced setters: an init before a reduction, an update chain, disjoint slice groups, the
  bridged-group over-charge, cross-routine components) and 14 (an arm re-reading the statement's
  cell in both readings and spellings, nested, and the other-cell control), each executed against a
  reference and a materialized reading; `access_fold` pins the collector's site keys and the
  resolver, enclosing-site reuse included.
- **The fan-in traversal must not enter a node already materialized** (gh-ocannl-1777). A whole
  step's setter-reads graph is cyclic through its parameters (a parameter reads its gradient, which
  reads activations that read the parameter), and the cycle guard memoizes whatever it computed under
  a placeholder, so entering
  them made `inline_fanin` (the proxy price's multiplier) depend on where the `traced_store`
  iteration started: on uid hashes, hence on how many nodes the session minted before. Any
  decision read off a Tnode-keyed table's iteration order has the same trap; equal-cost flip
  candidates are ordered by first access in the raw code, never by uid, and consumers sort stably.
  `test/operations/flip_order_minting.ml` is the shift-the-uids pattern for checking a decision.
- **A cycle of covered reads through nodes still headed for inlining is charged as one**
  (gh-ocannl-1962). Not entering materialized nodes removes the cycles through parameters, not every
  cycle: a node with several setters can read, in one of them, a node that reads the cells another
  of its setters wrote (`a` over its first half, `b` from it, `a`'s second half from `b`), with every
  read covered and neither node materialized. The pass condenses the setter-reads graph as it finds
  it (edges into a `known_non_virtual` node dropped) and walks the components dependencies first. A
  component of one node takes the per-setter maximum above. A cycle's members share one set, the
  union of what all their charges load from outside it, across setters and across select arms and
  under any select blend policy: "one setter per read" and "one arm per evaluation"
  hold per cell, and a chain through a cycle evaluates several. So it is a conservative estimate,
  which can join mutually exclusive setters. The set is finished before any member lands, and each
  member lands on its own eligibility, so an exempt member stays and the others land; that can
  materialize more members than breaking the cycle needs, and each stays an `Inline` flip
  candidate. Cutting at an entry node instead, with the loads in the `Set`'s uid order, let creation
  order pick the node left under the cap. No traversal order reaches a decision now; the roots stay
  in program order only because placements land in it. Pins: `virtual_chain_fanin` phase 7, parts 2b
  and 2c of `flip_order_minting` (2c enters from outside the cycle: a cycle the code touches first
  is entered at the same node in every creation order, so it cannot show the dependence). The audit of every hash iteration in
  `low_level`, `schedule`, `autotune` and their neighbours is the gh-ocannl-1877 issue comment; the
  other live site was `parallel_grid_safe`, which privatized a pool chunk's locals in the
  order of a uid-keyed table: the chunk's declarations and which of two equal-sized tiles kept the
  stack followed the uids (now first-access order; `heap_local_arrays`' two-tile leg).
- **A footprint with a cap to retract to ends fan-in expansion** (gh-ocannl-2325). Both Tarjan
  and the bottom-up fold consult this specialization's `footprint_scoped` table, the one
  `virtual_llc` uses. With a cap in the entry, the producer counts as one load, whether a
  materialized reader loads scratch or a virtual reader forces retraction to the cap's whole
  buffer. The producer still has its own charge computed as a root. An entry without a cap
  (an inherited template selected for footprint here, or an explicit footprint preference)
  can fall back to inlining, so its template's loads still expand. Earlier routines store
  templates in the lineage, and any footprint decision for those templates is made again here.
  An undecided observable consumer materializes (`159:footprint-observed-reader`) when its virtual
  reading could retract a dependency to a buffer whose storage can be local or aliased. That guard
  is a readback verdict, not a heuristic cap (gh-ocannl-2364): it lands ahead of the cap, whose
  provenance would offer an `Inline` flip the verdict refuses; the load-set walk also runs with the
  fan-in cap disabled when a cap-backed footprint and an eligible observable consumer both exist;
  and the guard overrides an explicit `Inline` preference. It overrides the one-hot selector
  exemption by the same argument, so `rewrite_one_hot_reductions` cannot fire on such a reader.
  `virtual_chain_fanin` phase 12 pins the scratch and whole-buffer charges, the inherited
  fallback, and host readback at the default cap, over it, with it disabled, under `Inline` and
  for an observable one-hot selector (a permutation matrix over the footprint), with execution
  against a materialized reference in each case.

## Replay scratch, ordering checks and host reads

- **An observable candidate materializes if its replay needs routine scratch** (gh-ocannl-2415).
  At the end of `virtual_llc`, `materialize_observable_readers` uses the same placement-aware
  replay walk as `Context.observability`. Retracted scopes contribute only their buffer target.
  Scopes already captured for a reader this rule materializes keep their lexical computations,
  because an earlier capture can require a value the reader's last write overwrote.
  `Placements.seal_node` answers `Local` for the `Never_virtual` buffers that will settle there in
  finalization. The verdict applies to open placements, including a specialization that prices
  an `Inline` flip, and commits the reader `On_device` so fission preserves the lexical-scope
  verdict. The early footprint verdict lets the usual
  footprint prologue survive. Phase 12 also pins exact-size concat and late-refused producer
  readback against materialized runs. The training-benchmark evidence is recorded in
  [staging#2271](https://github.com/lukstafi/ocannl-staging/pull/2271).
- **The shift-the-uids check reads what a compile ships, not only the decision surface**
  (gh-ocannl-1877): `flip_order_minting` part 1 compares, across builds minted at different uid
  offsets, the emitted source up to minted identifiers (`Generated.normalize_minted`) and every
  program node's placement with its provenance, for the untuned compile and for the compile from a
  mid-range `Bytes` budget's plan. A dependence planted downstream of the surface (kernel
  parameters in table order) fails the source claims alone; one planted in `decide_placements`
  fails the placement claims too.
- **Scope-minting operand walks follow program order, left to right** (gh-ocannl-2052).
  `virtual_llc` mints scopes and footprint prologues, `instantiate_computations` freshens nested
  loops, and `eliminate_common_subexpressions` keeps the first alpha-equal scope. Spell sibling
  calls with sequential `let` bindings: OCaml leaves constructor-argument evaluation unspecified.
  `If` conditions precede their bodies; `Where` conditions precede the live arms. Pins:
  `test/operations/operand_walk_order.ml` (relative ids, freshened loops, def-before-use and
  executed values) and
  `local_scope_sibling_reads` (retained older ids through collapsed relays). Other effectful walks
  retain the order spelled by gh-ocannl-1974: `Schedule.rewrite_loop` and
  `Schedule.init_last_first`, cleanup's placement/retraction walk, and `C_syntax.vec_expr`'s
  second-operand-first binary load emission. This change does not give
  sibling scope bodies an execution-order contract (`Affine.path_before` still refuses it).
- **Compiled programs are checked under a uid shift and under reversed creation order**
  (gh-ocannl-1974): `test/operations/build_order_programs.ml` builds a padded two-conv step and a
  two-block transformer step with their layers and data created first-to-last or last-to-first
  (applied in one order, so it is one program), each after 0 or 3 unrelated nodes, and compares the
  normalized source, every placement, each segment's schedule digest and the loss. Parameters get
  values by label: the default init's stream is keyed by session id, which the reversal changes.
  What was order-dependent and is not any more: the padding resets and margin restores of a
  multi-target assignment (`Assignments`, first occurrence instead of a uid sort) and the schedule
  digest's companion sections (by the code walk's node numbers; the hand-built leg of the same
  test fails on the uid-ordered rendering) and the layout planners' input order
  (`Backends.partition_layout_groups`, gh-ocannl-2051: `Low_level.layout_order`, first access in
  the routine's raw `source`, which every schedule copy inherits, so the scorer and every allocator
  delta derive one order; the same test pins each step node's pool rank and offset, the scored and
  linked footprints, a 4-byte/64-byte bump pair whose pool size shows the order, and a
  `buffer_aliasing` arena leg). What still follows creation order, stated at each site:
  `compare_program_order`'s fallback and `C_syntax.store_order`'s tail (entries the code never
  names, schedule-minted layout entries among them), and the parameters' layout under
  `Train.init_params`, whose routine `Tensor.init_params` spells in creation order -- the planners
  follow that code faithfully.
- **A candidate whose captured computation contains a `Scan_loop` is refused, and the refusal has
  two doors** (gh-ocannl-696, `test/operations/scan_loop.ml` legs 5 and 5b): `virtual_llc` threads
  `~in_scan` beside `~guarded`, so a per-statement store inside the scan hits `Non_virtual 148` in
  `check_and_store_virtual`, and a capture whose nest contains a scan anywhere — a sibling, or one
  feeding the value through a scope local — hits the same code from the validity walk's
  `Scan_loop` arm. The inline filter's own `Scan_loop` arm is a backstop raising 148, never a drop:
  dropping a value-producing scan returned the pre-scan value (Codex P1, staging#660 round 5). Reads inside the body inline as usual; the state
  node of a carried pair must be declared virtual (use `Minted_virtual`, as in `scan_loop.ml`; the validator names it
  otherwise) and cleanup commits it `Virtual 16` like a scope local's node. The contract itself —
  one node DECLARED virtual per pair, never accessed as a tensor buffer, ids pairwise distinct,
  rebound by no `Declare_local`/`Local_scope` inside the scan and referenced nowhere outside it, inits free of carried state and of
  the scan index, `next` written exactly once at the body's top level and read only by later
  statements (it is declared without a value), no write of `prev`, no `Staged_compilation` inside,
  and a NON-EMPTY range (a dead scan is refused rather than given a meaning: review rounds 4–8 on
  staging#660 found a fresh walker each round that needed its own "dead scan is a no-op"
  convention, so the class was closed by making the shape unreachable) — is
  `Low_level.validate_scan_loops`, run at both gates like scope purity. Codegen's three per-local
  censuses (rng precision, accumulator residency, controlled accumulators) walk the implicit
  `prev = init` / `prev = next` assignments as the `Set_local`s they render as
  (`C_syntax.scan_implicit_set_locals`), and the carried ids are pinned to their node's STORAGE
  precision in `scope_prec_of` (`carried_state_scope_ids`, rng-carve-out precedence): a half state
  rounds every step — `scan_loop.ml` leg 6b holds 2048 through six +1 steps where a single state
  reaches 2054. Build scans through `Ll_test.carry`/`scan`/`prev`/`next`/`set_next`.
- **A host read of a virtual node recompiles, and its classifier reads the same code the inliner
  replays** (gh-ocannl-777). `Context.observability` walks the lineage's stored computations without
  compiling, through `Low_level.replay_facts ~self`: it keeps exactly the statements
  `instantiate_computations`' `loop_proc` keeps (dead loops and a shared-loop body's sibling setters
  dropped) and visits every operand -- never `read_charge_of_proc`, the cost collector, which
  skips merge reads and, resolved, charges one `Where` arm. A new statement or scalar constructor, or a change to
  what instantiation keeps, must update `replay_facts` too: its match arms are exhaustive for that
  reason. A shared-loop capture can retain an ordinary read of a later candidate (gh-ocannl-2493,
  gh-ocannl-2510). `virtual_llc` serves these retained reads at the substituted indices at every
  instantiation — both same-routine reads and inherited splices, including when a later routine
  updates the dependency — while leaving reads still in `outer_process_for` (not-yet-stored
  siblings during phase-1 capture, or an enclosing setter target) intact. During phase 2 of a
  shared loop, each candidate keeps its pre-loop computations until its final setter in the loop
  body runs, so a read before a later sibling write never replays an uninitialized input; a read
  between two writes of the same candidate in one loop materializes an undecided local node
  (`163:shared-loop-mid-write-read`) or refuses a committed-virtual or inherited node (deferred as
  `165:capture-mid-write-read` during speculative phase-1 capture). Cycle detection tracks active
  `Set` component indices per node, so disjoint cell replays (such as `a[1,i] -> b[i] -> a[0,i]`)
  succeed while genuine re-entry materializes an undecided local node (`162:cyclic-virtual-replay`)
  or refuses a committed-virtual or inherited node (deferred as `164:capture-cyclic-replay` during
  speculative phase-1 capture so dead `Where` arms do not fail). When
  `materialize_observable_readers` commits a reader `On_device` (`Observed_reader_reads_local`) at
  the end of `virtual_llc`, scopes minted for it after its final live write retract to `Get` both in
  emitted statements (via `cleanup_virtual_llc`) and inside `optim_ctx.computations` (in
  `virtual_llc`) so same-routine readers and later replays of downstream virtual nodes agree with
  the stored buffer, while scopes captured before a later write of that node stay lexical
  (preserving gh-ocannl-2415's pre-overwrite captures). A retained read
  observes the dependency's visible components at consumption; by contrast, split loops capture a
  `Local_scope` of the earlier write (matching producer-time while virtual, retracting to
  replay-time if materialized). The read site's bounds can eliminate a `Where` arm after
  substitution. Scopes that retract to a materialized buffer shield their bodies. Cleanup refuses a
  surviving virtual buffer read with its provenance. `buffer_aliasing` checks the virtual dependency
  chain and the materialized shield against one materialized run; `virtual_shared_loop_replay` pins
  the `Local`-fed extent-20 seam fixture, observable-scope retraction inside
  `optim_ctx.computations` for a downstream virtual reader (gh-ocannl-2562), the shared-versus-split
  comparison against producer-time
  and replay-time references, phase-2 read visibility before later sibling writes, mid-write reads,
  multi-hop retained chains, cyclic and disjoint-cell retained reads, dead-arm cycle (`164`) and
  mid-write (`165`) capture controls, and cross-routine dependency updates.
  A materialized node with a buffer ends the walk (it shields a `Local` dependency behind
  it). Lineage placement takes precedence over an uploaded buffer for a `Virtual` node
  (gh-ocannl-2475), including at a dependency the walk reaches. Host readback follows its stored
  computation or reads an immutable literal's registered values. Stored-only helpers refuse the
  node. `Context.mem` reports the allocation, and `Context.copy` transfers the buffer when present
  even across backends. `ll_test_execute_stored` uses a distinct sentinel to pin these paths.
  Answers rank
  `Unobservable_local` > `Unobservable_aliased` (a buffer the `buffer_aliasing`
  planner shares, which `to_host` and linking refuse) > `Unobservable_merge` > `Launch_bound` >
  `Needs_context`.
  `Launch_bound` exists because `check_and_store_virtual` walks with `env_dom = static_indices`, so a
  template can keep a launch symbol a bindings-free recompute cannot supply; it is conservative (the
  inliner could bind a write-index occurrence). `Needs_context` for a virtual node's LEAF is
  unreachable through ordinary linking -- `verify_prior_context` requires every leaf at the link
  that stores the template, and descendants inherit buffers -- so tests pin it on a materialized
  root. `Context.to_host` compiles `proxy =: tn` (plain Assignments, identity projections, `proxy` in
  namespace `observe` with `tn`'s unpadded dims and padding), runs it, transfers, releases the child
  and retires its private ledger records (`rollback_execution` plus the routine name) -- a release
  failing before it frees is queued and retried by the next recompute, since no caller holds the
  child; a padded
  read's fringe is refilled host-side with the padding value. Printers ask the query first and show
  `observability_tag`; a failure after a readable answer propagates (no catch-all). A printer names
  every node it shows up front (`to_dag` renders twice: a recording pass, then the real one) and
  reads the readable ones through `Context.to_host_all`, whose `Recomputable` nodes share ONE
  throwaway routine, one sequenced copy per node (gh-ocannl-1737). `print_tree`'s `depth` shapes
  only the layout (levels below it are drawn as an indented tree, values included), so no depth
  narrows the read. Count routines with
  `Context.backend_compiles` against a unit measured by a single-node read, never an assumed 1: a
  Metal routine also counts its link-time library compile. Guards: `observability_query`,
  `recompute_on_read` (bitwise parity against a materialized run, ledger and pool counts, an
  injected transfer failure), `for_print_test`, `print_tree_one_recompute`.
