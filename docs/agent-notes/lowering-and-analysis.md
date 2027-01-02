# Lowering: analysis, digests and caches

What the analysis pass establishes about a routine, how the two digests over lowered code stay
honest, and the lowering-time seams: traced store, affine paths, index precision, slice aliases.

Part of the agent notes; the [index](../agent-notes.md) carries the scope discipline and the other
files.

## Operand evaluation and literals

- **Which operands of an op actually evaluate is `Ops.binop_conditionality` /
  `Ops.ternop_conditionality`, and nowhere else** (gh-ocannl-582). Both matches are exhaustive, so
  adding an op forces the decision; the consumers are `Low_level.affine_accesses` (a discarded
  projection operand makes no access), `Cost_model.analyze` (upper), `Cost_model.floor_flops` plus
  its `floor_uncertainty` pre-pass (floor), and `C_syntax.pp_scalar` / `debug_float` (a projection
  emits its selected operand alone). Before the classifier existed the same case analysis was
  restated in each, and one phase-3 review re-aligned them three times running — `Where`, then
  `And`/`Or` and the projections, then `Relu_gate`/`Satur01_gate`. The *renderers* do not consult
  it; they are checked against it by `C_syntax.operand_conditionality_violations`, run once per
  `C_syntax` functor application (i.e. per compile, on whatever hardware the backend has — the GPU
  syntax configs are sealed inside their `Impl` and unreachable from tests), which renders every
  (precision, operator) pair over placeholders and looks for the only C-family constructs that skip
  an operand: `?:`, `&&`, `||`. This is what forbids spelling `Where` as MSL's `select` or `Max` as
  `(a > b ? a : b)`. The same sweep checks that each binary renderer emits its evaluated first
  operand once. The render census charges an extra copy of its reads only when scope emission
  reuses the rendered operand, such as the two tests in a hoisted gate guard.
  The operator sweep (shared with `op_syntax_idents`) is `Ops`' derived
  enumeration — the four operator types carry `[@@deriving enumerate]` — so a new operator cannot
  escape either check by being left off a hand-maintained list. `Ops.prec` cannot be derived that
  way (its constructors carry the phantom-typed `precision` witness), so `C_syntax.all_precs` keeps
  a hand list next to an exhaustive match that turns a new precision into a build error.
- **One per-instance exception evaluates MORE than the classifier requires: cc's branchless value
  selects** (gh-ocannl-1622). A `?:` whose arm holds a load from a buffer argument compiles to a
  compare and a conditional branch (C forbids evaluating the unselected arm, and the compiler
  cannot prove the load dereferenceable), so a backward pass inlining the ReLU and max-pool gates
  ran at a speed that followed activation sparsity (gh-ocannl-1557). `pp_scalar_op` renders a
  `Where` / `Relu_gate` / `Satur01_gate` that `Low_level.speculable_select` admits through the
  backend's `select_blend_syntax` instead — on cc a GNU statement expression,
  `({ __auto_type ocannl_sel_a__ = a; __auto_type ocannl_sel_b__ = b; (truth) ? ocannl_sel_a__ :
  ocannl_sel_b__; })`, whose arms are values before the select, so the compiler if-converts;
  `None` everywhere else. The truth expression is the short-circuiting spelling's own test and the
  `__auto_type` locals keep each arm's C TYPE, so values are identical, NaN conditions, signed zeros
  and promotions included: a typed helper (`float ocannl_select_f32(...)`, the first version) rounds
  a gate's double-typed `x > 0.0 ? g : 0.0` to float and changes what an inlined `(gate + h) - k`
  computes. The safety walk judges each operand at the precision `pp_scalar_op` RENDERS it at (a
  homogeneous operator's own), never its annotation: an int32 comparison's f32-annotated division
  is C integer division. Never blend a select the predicate refuses: `Where` is
  also how lowering guards a read that may be out of range (gh-504 clamps, virtualization's range
  and unit-solve conditions, `Schedule`'s masks — all over `Embed_index`), and gh-343's gather guard
  is a VALUE condition over a `Get_dynamic` arm whose row runs out of range; the predicate refuses
  exactly those two shapes, and walks a nested select or gate WHOLE: evaluated eagerly, an inner
  condition can hold where the outer one did not, so an integer division under it is reachable. The operand-evaluation checker gains the converse leg: a blend must
  render all three operands with no `?`/`&&`/`||`. Consequences for the classifier's consumers: the
  floors stay floors, `a_gated` over-approximates (conservative), and `Cost_model`'s upper walk
  already charges BOTH arms (`sc_split`'s sum, since gh-ocannl-637), flagged approximate because it
  reads no backend (CUDA and Metal short-circuit) (gh-ocannl-1695 pins it in `cost_model_extraction`). The inline fan-in guard's
  collector (`Ll_tracing.eval_reads_traversal`'s `branches` hook) charges the backend's rendering:
  the union of an admitted select's arms where `Backend_intf.charges_select_arm_union` holds, the wider
  arm elsewhere (gh-ocannl-1775; virtualization-and-inlining.md). Two traps for a test of it
  (`test/operations/branchless_select`): clang if-converts `c ? a[i] : b[i]` on base by selecting
  the ADDRESS, so a branch claim needs a constant arm (`where cond g 0`, the backward shape); and a
  routine-local array is dereferenceable, so the realistic leg materializes the gated gradient.
  Values in locals are not enough for gcc at x86 (gh-ocannl-1660): it keeps `ucomiss; jp; je` for a
  `?:` whose test is a float EQUALITY (two flags defeat its if-conversion, the max-pool gate) and
  sinks an arm's conversion to the result type into a branch (the ReLU gate's float arm against a
  double `0.0`). So the blend's last step is the `OCANNL_SELECT` builtin, which under gcc selects
  the bit patterns under a mask (it becomes setcc + cmov, or vectorizes) and elsewhere stays `?:`.
  Read a census of a select line by its `.loc` columns before blaming a neighbouring construct: the
  index guards sharing that line had folded away, and every branch sat at the select's own column.
  A red branch claim prints those columns itself: `Asm_census.explain_branch_claim` lists each
  attributed branch with the instruction before it (what set its flags) and its source line, on
  stderr only when the claim fails, so a loop control DWARF put on the line (gcc 13's `cmpl $1,
  %r14d; jg`) is named by the run rather than by a Compiler Explorer recompile.
- The upper cost walk charges every operand that is *rendered*, which is more than can *execute*
  (gh-ocannl-637, gh-ocannl-2145): a `Local_scope` anywhere in a statement's expression renders as
  statements hoisted OUT of it — `C_syntax.pp_scalar` returns definitions separately and the
  statement emits them before its expression — so a scope body under a gated `&&`/`||`/gate
  operand executes unconditionally, while the operand's own inline operations sit inside the `?:`
  and execute only when selected. A short-circuiting `Where`'s arm definitions are the exception:
  `pp_local_defs` renders them under the select's condition (`if (c) {..} else {..}`), so an arm
  executes whole or not at all. `Cost_model.analyze`'s scalar walk (`sc_split`) therefore returns
  (inline, hoisted) components: under a gate, charging the hoisted body is exact and only nonzero
  inline work flags `flops_approx`; under a `Where`, any arm work, hoisted or inline, flags it. The
  floor (`floor_flops`) mirrors it — a gate's hoisted bodies are certain, a `Where` takes the
  cheaper arm whole — and the byte-side certainty pre-pass (`access_uncertainty`) stops its
  gated-read marking at a gate's scope bodies but descends into a `Where` arm's (dead-loop and
  open-producer markings always descend). Only an operand no renderer emits at all (a
  projection's discarded one) is dropped from both, hoisted definitions included. Between
  gh-ocannl-637 and gh-ocannl-2145 a `Where` arm's hoisted reduction counted as exact, which on a
  `bench_mlp` `mlp_wide` f32 Metal tuning run moved the calibration fitter's compute-leg exclusions
  (`fit_flops_approx`) 107 -> 83; those kernels are approximate again, because only one arm runs.
  Pinned in `test/operations/cost_model_extraction`, `cost_model_template` and `cost_model_floor`
  (the scope-arm cases, floor below upper).
- **A materialized constant literal's initialization is data, not code** (gh-ocannl-633): at or
  below `limit_constant_fill_size` a `Tensor.ndarray` literal carries an in-kernel `Constant_fill`
  fetch — its inlining recipe — AND registers its values in `Host_inits`. When a lineage's
  placement materializes the node, `Ll_analysis.For_low_level.hosted_constant_inits_to_link_time`
  (called after `simplify_llc` in `Ll_pricing.post_virtualization_pipeline`) deletes the in-kernel
  init writes and flips the traced facts to read-only input, so the node self-initializes at link time exactly like an
  above-threshold (`Reshape`-backed) literal. Consequences: schedule legality does not depend on
  operand literal size (the straight-line init writes used to fail `validate_parallel`'s coverage
  rule beside hardware-annotated loops); a fresh context can link a routine reading a constant
  whose fetch an earlier routine consumed (`verify_prior_context` exempts `Host_inits` members);
  and `Stage ~hoisted:true` reaches small constants (`Schedule.hoistable_constant`). Eligibility
  is `Tn.known_host_constant` — the persistent literal kind, not the `Effectively_constant` intent, so
  a literal with an explicit `Materialize` request still converts — and any literal-constant write
  form is droppable under that contract: unrolled fixed-index `Set`s (`Constant_fill`), loop-borne
  `Set`s (broadcast `Constant`), and whole-node `Zero_out` (`Constant 0.`). The `Broadcast` init-data form (gh-ocannl-641) fills
  the final inferred shape at link time, so `limit_constant_fill_size=0` also reaches scalar
  literals, including padded ones, without a `Reshape` element-count constraint. Bail-outs
  that KEEP the in-kernel init: padded constants (their init includes padding-region loops),
  `Local`-placed constants (scratch is fresh per launch, uploads cannot reach it), any
  non-constant write form, and constants the routine never READS — a write-only literal root (the
  `Train.forward_once`-then-print pattern) is an explicit "compute this constant into the
  context"; converting it would empty the routine and push observation onto print-proxy fallbacks.
  Test: `test/operations/hosted_constant_fill`.
- **A literal that is written is not a literal** (gh-ocannl-2104): every consumer of the
  host-constant contract (`Tn.known_host_constant`) reads the registered `Host_inits` values, not
  the buffer — a hoisted `Stage` packs them at link time (`Schedule.hoistable_constant`), the
  conversion above re-initializes from them — so a routine write to a literal left a hoisted reader
  on the old values beside a materialized one on the new (executed: `x *. 2` gave `2 (i + 1)`
  against `2 (i + 101)` above the fill limit, where no fetch made the literal fetch-defined). The
  policy is to refuse the write, not to exclude written nodes from hoisting: `Context.compile`
  refuses a comp whose non-`Fetch` writes (`Context.overwritten`) reach a host-constant node,
  directly or through a slice view, at any size and in any lineage (`check_no_literal_write`, run
  before gh-ocannl-1876's fetch rule so a small literal is named as a literal too). It is the
  routine-side twin of gh-ocannl-2021's host-write refusal. An explicit `Fetch` into an
  ndarray-backed literal is also a write because its defining values arrive as data. A preloaded
  accumulator is built data-backed (`Operation.init ~mutable_:true`). Tests:
  `test/operations/routine_write_literal` and `test/operations/literal_write_kinds`.
  `schedule_cpu_pack_matmul` runs one linked packed contraction before and after a host upload to
  a mutable init-backed operand and compares both runs with a host oracle.

## Digests, caches and the traced store

- **A placement has a stage, and the type says which** (ahrefs/ocannl#1000 Slice 6).
  `Low_level.optimized` is open: lowering returns it, schedule transforms take it, and a reader asks
  what a node *would* be with `Placements.seal_node`. `Low_level.sealed_routine` is what a compile
  decided: validation, layout, codegen and linking take it and ask `Placements.decided_exn`. Asking
  never decides, in either stage. A check that needs a sealed value of a candidate makes its own
  (`Low_level.seal`) and publishes nothing; to go back to a transform, `Low_level.reopen`, which
  inherits every decision, so a `Local` is no longer promotable there.
  - `decided_exn` raising means the node is in no segment's `traced_store`: a transform that mints a
    node adds its record, and a hand-built test record that names an extra node adds one too
    (`Low_level.default_traced_array`), or seals through `Ll_builders.sealed`.
  - A new fact about a node that changes the kernel of the same code belongs in
    `Schedule_cache.placement_class`, with a claim in `test/operations/sealed_placement_digest.ml`
    and a `cache_regime_version` bump; one about a stored node the code never names goes in
    `Schedule_cache.unnumbered_storage`. The key is taken before any schedule and must not guess
    what one will do: a fact that a cut or another op can change goes in
    `Schedule_cache.final_identity`, which the entry records and every replay checks
    (`autotune_final_identity`).
- Both digests over lowered code — the analysis cache's key (`Low_level.analysis_digest`) and the
  schedule cache's canonical identity (`Schedule_cache.canonicalize`) — share ONE walk,
  `Low_level.Canonical_render.emit` (gh-ocannl-563). Render a newly added `Low_level.t` /
  `scalar_t` construct there and nowhere else (the matches are exhaustive, so the build breaks);
  a new digest-relevant *fact* is a `Canonical_render.policy` field if it is an identity choice, or
  a consumer's own preamble/companion section if only one of them consults it. The walk owns what
  the two agree on: loop-binder tokens `b<n>` (in scope for the loop body only — a reference after
  the exit reaches `emit_free_sym`, gh-ocannl-1403), first-occurrence local-scope alpha, comment
  skipping, `mark_incomplete` on opaque statements. Golden + seam test:
  `test/operations/canonical_render.ml`.
- Why a bespoke renderer rather than `to_doc` / `sexp_of_t`: (1) the digests must be
  ALPHA-INVARIANT — `Indexing.symbol` and `scope_id` are global counters, so sibling lowerings of
  one routine share no symbol numbers and any structural print misses 100% of the time; (2)
  `to_doc`'s node names are NOT CONTEXT-FREE — `get_ident_within_code` pre-passes the whole code
  array to find labels claimed by more than one uid and only disambiguates those, so a node prints
  as bare `x` when alone, which COLLIDES two different routines rendered separately (a wrong hit,
  and for the analysis cache a correctness failure) and makes a fragment's digest shift when a
  sibling fragment changes (per-segment schedule matching needs the opposite); it is also layout-
  and config-dependent (`PPrint` width, `ll_ident_style`/`output_prec_in_ll_files`, and
  `get_ident_within_code`, which the emitter uses, mutates via `Tn.update_code_name`). (3) `Low_level.t` derives no `compare`/`hash`
  (`Staged_compilation` holds a closure), and the schedule cache's key is an on-disk identity,
  digested into a FILENAME (`Schedule_cache.cache_key`/`cache_file`) — so a string digest, not a
  structural key.
- The `Low_level` analysis cache (gh-ocannl-560) makes sibling candidate compiles share one
  `analyze_proc` result keyed by that digest of the raw lowered code. Its identity policy is the
  OPPOSITE of `Schedule_cache.canonicalize`'s: tensor nodes and static symbols enter by identity
  (`Tn.uid`; symbol ident + the mutable `static_range`/`used_as_extent` facts) because a hit
  reuses the stored code verbatim, while `canonicalize` alpha-renames everything so schedules
  replay across sessions. Anything the analysis consults beyond the code must enter the key —
  `inline_complex_computations` does, since the rmw exemption changes what the coverage /
  multiplicity queries count. Two traps: (1) caches
  that retain lowered code keep tensor nodes (and, via pool finalizers, buffers) alive — register
  a clearer via `Tnode.register_before_accessibility_snapshot`, or `print_accessible_headers` goldens grow
  phantom "accessible" nodes (this is how the cache was caught); (2) on a hit, still re-run
  `pin_device_written_bounds` — its raising writer-after-settled-reader guard must fire regardless
  of caching.
- **The traced store is the routine's node registry, and it is RECONCILED with the FINAL
  optimized code** (gh-ocannl-610): kernel parameters (`C_syntax.compile_proc`), context
  allocation (`Backends.allocate_delta`) and the routine interface
  (`Low_level.input_and_output_nodes`) all enumerate `optimized.traced_store`, which
  `analyze_proc` builds from the RAW code — cross-routine inlining (a splice of a computation an
  earlier routine committed `Virtual`) makes the two diverge in both directions.
  `specialize_proc`'s `reconcile_traced_store` walks the final llc in program order and: gives
  spliced-in nodes fresh `read_only` entries (codegen otherwise emits an undeclared identifier);
  flips an already-traced node to `read_before_write` when a spliced read lands before the
  routine's own first write, and re-judges reads AFTER a write with the same per-cell machinery
  the raw pipeline uses (`reads_covered_query` over the final code's affine accesses, built
  lazily) — syntactic priority is not coverage: a write of some cells or under an `If` covers
  nothing it did not touch; prunes read-only entries the final code never touches (phantom
  inputs of deferral-only routines) while KEEPING entries that record a raw write even when
  unaccessed — out-of-contract probes (gh-ocannl-584 scope writes, `affine_extraction.ml`) check
  raw decision-level facts, so the prune must stay no wider than the phantom-input genre; keeps
  the committed-virtual nodes the raw code mentions (`compute_flip_candidates` reads an inherited
  footprint-scoped node's entry); and
  drops a raw-declared merge node whose read was deferred away (linking would otherwise demand a
  transfer never consumed). Merge splices are rejected at CONSUMPTION time, not post-hoc:
  `virtual_llc` snapshots which inherited computations read a merge buffer at entry (before the
  walk stores this routine's own), and `inline_computation` raises on consuming one — the final
  code cannot distinguish a legitimate same-routine inlining of the declared merge read from a
  cross-routine splice whose consumer declares the SAME source, which would silently rebind the
  read to the consumer's transfer; `reconcile_traced_store` keeps a mismatch check as backstop.
  Absence means something (gh-ocannl-3011): `virtual_llc` adds no entry when it meets a node
  (the footprint scratch, which it mints, apart), so a virtual node only a replayed template
  mentions has none, while a raw access without one is a broken invariant and raises. Hence the
  pricing re-walk (`walked_computations`), which walks raw code, takes the raw analysis' store and
  not the reconciled one.
  The bookkeeping refuses nothing about inherited `Local` scratch: a spliced read of one that the
  routine never mentions would land as a fresh `read_only` entry over uninitialized scratch, so
  `refuse_uncovered_local_reads` judges those reads on the final code first (gh-ocannl-1646,
  owned by virtualization-and-inlining.md).
  For two uncovered scratch nodes, the diagnostic chooses the first access in the final live
  code (gh-ocannl-1877). The replay cases in `stored_template_elision` exercise this gate with one
  uncovered scratch node at a time, so they leave the choice between multiple refusals unpinned.
  The walk observes the raw analysis' conventions or it re-diverges (review rounds 3-6):
  dead-loop bodies register (renderers emit them, so their identifiers need parameters) but
  neither supply coverage (`written_seen`) nor demand it, and the coverage query filters through
  `drop_dead_loop_accesses` like the raw side; `Binop` dispatches through
  `Ops.binop_conditionality` in both the reconcile walk and the merge-taint scan — a projection's
  discarded operand is never rendered, so its reads are not parameters and its merge read must
  not taint; the taint scan is `~self`-filtered like `inline_computation`'s own setter filter, or
  a shared-loop sibling's merge read rejects valid sharing. The STRICT coverage verdicts —
  guarded writes filtered (never definite), rmw exemption not counted as coverage (a
  same-position read is a genuine RMW), `zeroed_out` counted as written — apply PER NODE, to
  exactly the nodes read inside INLINED bodies (`virtual_llc` records them at each
  `inline_computation` splice and returns the set): splicing is what moves reads to positions the
  raw analysis never judged. Raw-positioned reads keep the raw GUARDS-TAKEN contract, which
  deliberately classifies patterns initialized by an earlier routine of the program —
  routine-wide guard strictness broke real flows across the suite, and a has-local-assignment
  provenance test for "inherited" missed consumption through an update of an inherited virtual
  (rounds 6-7). The rmw part is split more finely (gh-ocannl-618):
  `reads_covered_query` returns a three-way verdict, and exemption-dependent coverage
  (`` `Covered_rmw_exempt ``) is UNCOVERED everywhere a node's standing is decided — a
  copy-position read after a partial write, or an accumulation with no preceding definite
  initialization, consumes entry values raw or spliced alike (`splice_semantics.ml` phase 1).
  `decide_placements` makes such a node read-before-write `On_device` before virtualization, so it
  is never virtual and offers no `Inline` flip (gh-ocannl-793): in code lowered from `%cd` the
  verdict means `=:` reading its own lhs or a non-clearing accumulation (`=+`, ...) — persistent
  state — because the clearing `=:+` family lowers to a plain store when injective and behind a
  neutral fill otherwise, which is also why the partial-write scatters of `affine_lowering.ml`
  AC6 stay virtualizable. (Visit counting is a separate question: a statement's read at its own
  write position is not a visit, `read_multiplicity_query`.) `from_prior_context` (both `Backends.compile` and `from_prior_context_batch`)
  reconciles in BOTH directions: the raw-assignments set is filtered by the reconciled traced
  store (raw over-approximates the residual schedule — a deferral-only routine must link on a
  fresh context) and, for routines carrying an assignments program, unioned with the reconciled
  interface's inputs the raw asgns never MENTION (raw also UNDER-approximates: a consumer whose
  asgns read only the virtual node would otherwise zero-fill its spliced leaves silently). Both
  bounds on the union are load-bearing: mentioned nodes keep `context_candidates`' curated exclusions
  (init comps' random-seed/threefry nodes are mentioned yet deliberately not demanded — the
  unbounded union broke `Train.init_params` across the suite), and hand-built as-written
  routines (empty comp) are exempt entirely — their inputs arrive via `Context.set_values` after
  linking, the ll_test seed-then-run pattern. Reconcile-FLIPPED read-before-write nodes
  (`optimized.spliced_rbw`) override the mention filter — a consumer that overwrites a spliced
  leaf mentions it only as a write, yet the splice needs its entry value; the raw
  `read_before_write` flag cannot serve as the key, since `decide_placements` also sets it on
  every pure input (uncovered reads), and demanding those broke ndarray-literal flows. The merge SOURCE never gets an ordinary traced
  entry (the merge buffer is the parameter; a source entry would double the transfer buffer's
  allocation).
  A multi-routine test chains `Ll_test.optimize_chain`, which returns the context the next routine
  must take: placements are values, so a lowering's decisions reach nobody who does not take them.
  Once a routine is linked or run, the next one starts from `Ll_test.linked_state` of the returned
  context, not from the state its lowering left.
  Post-finalization lineage tests go on from the record `Ll_test.link_finalized` returns: the real
  backend's compile settles retained `Never_virtual` entries, the link commits them, and
  `Ll_test.known_local` on that record proves the follow-on guard saw `Local` rather than the
  broader `known_not_materialized` class (gh-ocannl-631).
  Corollary (gh-ocannl-611): a routine whose every statement virtualizes away is LEGAL —
  cleanup's top-level elision degenerates to `Noop`, with an EMPTY interface — its stored
  computations persist in the lineage for later consumers, so "compile a deferral-only routine"
  is a supported incremental-compilation move. Deferred computations DO observe inputs mutated
  between deferral and consumption — recompute-at-read is the decided semantics (gh-ocannl-617,
  option 1): a virtual node is a named computation, not a snapshot, and at the arrayjit level
  the recompute-vs-materialize semantics is deliberately not fixed — the memory-mode intent and
  the choice of routine boundaries are the user's knobs (see "Recompute-at-read" in
  docs/lowering_and_inlining.md; `splice_semantics.ml` phase 2 pins both readings of one
  program text). The acceptance pins are `test/operations/virtual_chain_fanin.ml` phases 3–5.
- **Qualify the tuner's calls into `Search_state_parts` when the callee reads settings.**
  `digest_completeness` follows qualified paths and supported includes, and skips name resolution
  through `open`. Keep the top-level alias `Search_state_parts = Autotune_search_state`.
  In `autotune_search_state.ml` and `autotune_transform.ml`, use qualified paths or
  implementation-only includes for settings readers and keep IR aliases at top level.
  The scan tags the bare `enumerate_seeds` definition and checks `candidate_transform`'s
  reach of the segment preset keys separately. Other paths share the sketch and preset
  reads, so the full key set can stay unchanged when either call drops out.
- **A knob read after lowering cannot reach a digest over lowered code** — it must be carried by a
  cache-key component or the cache replays across regimes (gh-ocannl-568: 5.9x). So every config
  key is registered in `Utils.config_key_registry` into a group whose constructor is its class --
  code-borne / `Keyed <component>` / search-shaping / placement-shaping / untimed-model /
  execution-neutral -- with the reason (gh-ocannl-572; `test/operations/test_config_consistency`
  checks documentation in `ocannl_config.reference` and registration — a key read only from a test
  is out of scope — and requires `~arg_name:"the_key"` as a string literal at the call site, failing
  non-literal uses outside the named lookup functions): a key cannot be registered unclassified, a `Keyed` group
  names a `Utils.key_component` that `Schedule_cache.cache_key_components` renders by an exhaustive
  match, and a search-shaping key cannot be registered without its default (gh-ocannl-2845).
  `test/operations/digest_completeness` holds what the types do not: every configured component
  is claimed by some key, and no key read in a codegen-stage module is classified code-borne. When adding a config key, classify
  it; when adding a backend knob consulted at codegen, put it in the backend's
  `hardware_limits.codegen_tag` — `cache_key` takes the whole limits record precisely so a new
  component reaches every call site. What a numerics mode resolves to needs no such component: the
  key derives it from the backend's `codegen_capabilities` (gh-ocannl-1117; the precision note owns
  it). Shape is not substance: `cache_key_agreement` (gh-ocannl-596) flips every `Keyed` key and
  requires its OWN component to move (`Schedule_cache.cache_key_components`), and requires no
  other key to be read while the key is computed (a trace of `Utils.accessed_global_args`, plain and
  behind the routine-log gate). Adding a `Keyed` key means a row in its `keyed_flips` table --
  candidates, the regime its gate needs, and the backend predicate whose tag hashes it -- or in
  `unflippable` with the reason; keys resolved at startup flip through their resolver
  (`Utils.restore_settings`, the memoized `Numerics` policy), the settings-borne set derived from
  `config.ml` and `utils.ml`. Its stage 2 recompiles a probe under every key a compile reads whose class promises an
  unchanged kernel (execution-neutral, placement-shaping, untimed-model), and fails a changed
  kernel under an unchanged key, and cross-checks `emitted_flips`/`emitted_exemptions`/
  `codegen_not_traced` statically against `Test_scan.Codegen_stage_modules.modules` (shared with
  `digest_completeness`, gh-ocannl-2440) -- `digest_completeness` fails until a library module that
  reads a key is on exactly one of that list and `other_readers` beside it (gh-ocannl-3181), and the
  choice is yours: put a module that renders, compiles or dispatches lowered code (a new backend) or
  builds the cache identity in `modules` of `test/support/codegen_stage_modules.ml`, and a search
  module, which only chooses schedules, in `other_readers`. A module in `modules` is read so that a
  `Code_borne` misclassification or a missing oracle row is caught, and a new codegen-stage read,
  including a GPU-only one, owes `emitted_flips` (or `emitted_exemptions`/`codegen_not_traced`) a
  row and fails on `cc` before merge. Every compile of the probe runs under `Ir.Kernel_code_cache.with_cold_caches`
  (gh-ocannl-2478), so the traced compile and each flip miss the kernel cache and reach
  post-compile and split settings; this is pinned by `kernels_compiled > 0 && kernels_reused = 0`
  and, on `cc`, by every per-compile oracle-class key of cc's modules
  (`Codegen_stage_modules.cc_modules`) outside `codegen_not_traced`
  being traced. `schedule_cache_key_continuity` (gh-ocannl-2522) pins the continuity half
  `cache_key_agreement` does not check: in clean child processes (`OCANNL_*` stripped,
  `no_config_file=true`), it holds its `keyed_defaults` table equal to
  `Utils.config_key_classification`'s `Keyed` class, compares six synthetic backend fact profiles
  (`cc`, `cc-pool`, `metal`, `cuda`, `hip`, `hip-gfx1102`, calling production
  `Cc_backend.codegen_tag`, `Cuda_like_config.Cuda.codegen_tag`,
  `Cuda_like_config.Hip.codegen_tag` and `Compiler_options.metal_regime_tag`) against an independent
  baseline, checks explicit-default invariance (individually, behind parent gates, and per
  startup/lazy key) and off-default discrimination on both synthetic and live-backend keys, and runs
  built-in negative controls -- so a newly added `Keyed` gate that hashes its built-in default (as
  staging#2405's first version did on CUDA/HIP, or a backend-specific knob inside
  `Cc_backend.codegen_tag`, `Cuda.codegen_tag`, or `Hip.codegen_tag`) fails on `cc` before merge. `digest_identity_flips` calibrates one representative per class against a real
  compile; when picking a code-borne representative note that many optimizer keys
  (`virtualize_max_visits` and its neighbors) are read ONCE into `Low_level.virtualize_settings ()`
  on first use, so stating them at runtime (`Utils.state_config`) after first use does not move them. Caches with an
  identity of their own still state their own extra inputs (the analysis cache's
  `inline_complex_computations`, the cc probe cache's compiler/arch/simd settings).
- The device description (`device_description.ml`, its types in `device_description_types.ml`,
  re-exported by `Backend_intf`) is classified per FIELD the same way (gh-ocannl-1253):
  `Backend_intf.limits_key` destructures the whole `hardware_limits` record with no `; _`,
  copying each `Key` field (read by schedule construction, codegen or timing) into
  `Limits_key.t`, and the codegen key component hashes that projection. The `Untimed` fields (read
  only by the untimed choosers) and the `Reporting` ones are records of their own that
  `hardware_limits` carries sealed (`untimed`, `reporting`; gh-ocannl-2665): `limits.issue_rate`
  does not compile, and `untimed_limits limits.untimed` raises an alert the root `dune` makes an
  error, waived where a chooser reads (`(untimed_limits [@alert "-untimed_limits"])`; tests go
  through `Limits_fixtures`). So a new field is a compile error until it is classified; one in a
  sealed record gets `[@sexp.option]`, so a printed record still says only what its device states.
  Within the tuner, the modules that use these readers carry the corresponding alerts too
  (gh-ocannl-3235). See [the seeded plan](scheduling-and-autotune.md#contraction-detection-and-strided-axes)
  for the two permitted routes. `test/operations/limits_field_classes` exercises the field
  partition, toggles and byte identity of the projection.

## Affine paths and pair queries

- `Affine.access.a_path` components are TYPED (`Affine.path_comp`, gh-ocannl-561): `Stmt` indices
  interleaved with `Cond`/`Body` (`If`) and `Rhs`/`Write` (`Set` family), constructor order =
  execution order, so lexicographic comparison is program order within a statement too. Every
  access path ends in `Cond`/`Rhs`/`Write` and nothing extends past `Write`. Consumers must not
  compare bare paths for "same statement" — use `Affine.same_statement` (agreement above the
  final component; the path-level twin of `a_stmt_write` subordination) — and must take top-level
  statement identity via `Affine.stmt_head`, never `List.hd` (a single-statement routine's paths
  start with a marker, not a `Stmt`, and `stmt_head` says `None` for them -- the routine's one
  statement, which an ordering consumer must place explicitly; gh-ocannl-1451). History: with bare positions an `If` condition's read
  aliased its guarded body's write (gh-554 round 3), and `read_covered_before` needed a
  prefix-exclusion hack for enclosing writes vs their inlined `Local_scope` bodies — both
  unrepresentable now. Each `Local_scope` occurrence additionally extends the path with an `Arg`
  evaluation position (per-statement counter), and `path_before` deliberately does NOT order
  across sibling `Arg`s: two scope bodies inlined into one statement must neither interleave
  their interior components (a `Seq`-bodied sibling's `Stmt` sorts before a bare-bodied one's
  `Rhs` — a later operand's write would pose as prior to an earlier operand's read; Codex P1 on
  staging#297) nor claim cross-operand evaluation order at all (it would silently depend on codegen's
  scope emission order).
- **"Between two points, what else runs?" is a query over `Low_level.affine_relations`, never a
  fresh walk** (gh-ocannl-1016). The one walk yields the accesses (reads carry `a_gated`, the
  `Access_fold` scalar-gate convention: a `Where` arm or gated operand, cleared inside a
  `Local_scope` body, which is hoisted) and, beside them, `Affine.statement_effect` rows for what no
  tensor-node access carries: local writes and declarations (scan inits and rotations included),
  scope bodies (`Scope_body`, at the `Arg` base their rows extend), barriers, staged code, a
  `Tile_mma` as a construct, merge-buffer reads. Consumers classify `e_kind` with an exhaustive
  match, so a new kind forces every decision; statement-level questions filter
  `Affine.in_scope_body`, and "inside that setter's statement" is `Affine.within_statement`. Before
  the view, the footprint eligibility query, `template_leaves`, `computation_reads_merge` and
  `Online_softmax.has_opaque` each re-walked the raw code, and the effect each walk forgot was the
  next soundness bug (gh-616 rounds 2-10, gh-1001). gh-ocannl-1050 retired the last two walks:
  `Local_write`/`Local_read` rows name their local (`Affine.local`), so `hoist_shared_locals`' hazard
  check is `scope_body_inputs` against `statement_changes` — whose local writes stay
  STATEMENT-level, load-bearingly: the hoisted body's own copy in its first user writes the locals
  its over-approximate input set names — and `Online_softmax`'s census, which enters scope bodies,
  no longer treats `Scope_body` as opaque. gh-ocannl-2872 extends the same payload to
  `Local_declare` (`Local_declare of 'tn local`) and emits binder rows for `Local_scope` (at the
  `Arg` base, so statement-level queries ignore it) and for `Scan_loop`'s carried `prev`/`next`,
  retiring `Schedule.locals_bound_in`. The fan-in guard's `reads_of_proc` deliberately
  stays a walk: it is a COST count that charges the wider `Where` arm, not the union, mirroring
  `trace_node_facts`' per-arm sinks — arm identity a boolean gate cannot carry.
- **`Ir.Affine` owns the peel-guard rule** (gh-ocannl-722), which is the pattern to follow when a
  legality question starts growing clauses somewhere else: `Affine.separates` is `pair_conflict`
  applied to one access taken twice (the instance-vs-instance form — two instances of the same
  statement, iterating `concurrent` symbols independently, can share a cell only if they agree on
  every symbol of `syms`), and `Affine.peel_guard` is the symbol-set classification that decides
  when to ask it, with `Affine.within_box` — the interval companion of `covers_box` — answering the
  access-validity half that separation does not. `Low_level.peel_accum_nest` is the consumer; `Low_level.loop_ranges` is the box
  environment both take (do not add a second walker for it — round 7 of gh-693 did, and gh-722
  removed the duplicate). Soundness direction, as everywhere in the engine: a proven "separated" is
  proven, and anything it cannot interpret declines.
- **A pair query ranges each side by its own bounds** (gh-ocannl-1282): `Affine.pair_conflict`
  takes `~left_range ~right_range`, ranging a side's `Left_v`/`Right_v` variables by that side and a
  `Shared` one by the hull of the sides sharing it. Loop symbols are not unique: sibling loops (two
  nests, or two inner loops of one nest) may rebind one symbol with different bounds, and lending
  one side's bounds to the other once let `aligned_chains` accept a cross-thread dependence. A side's
  range comes from an `Affine.Loop_ranges.t` — `Low_level.loop_ranges` of the side's code, ONE hulled
  range per symbol, an abstract map so no lookup can keep a first binding and drop the siblings'
  (gh-ocannl-1305: the per-binding list it replaced invited `List.Assoc.find`, the within-nest hole
  of gh-1282); `aligned_chains_shared_symbol.ml` pins the query, `loop_ranges_hull.ml` the hull. An
  access or effect's own `a_loops`/`e_loops` is an `Affine.Loop_chain.t` (gh-ocannl-1628): one
  outermost-first enclosing chain whose constructor refuses duplicate binders with a typed
  `Duplicate_binder` refusal, so `Loop_chain.find` is unambiguous without reversing.
- **Pair equalities compose across axes** (gh-ocannl-2277): `Affine.pair_conflict` unions exact
  unit differences with zero offset and the existing mixed-radix equalities. Each edge holds
  for every collision. The equality classes keep `Left_v`, `Right_v` and `Shared` distinct even
  for one symbol identifier, so an edge through a shared launch index can connect two iterations
  only if both equal that index. `affine_legality` pins the cross-thread offset near miss.
- **`Sub_axis` has ONE meaning, and "unknown" is never written into a map** (gh-ocannl-1162): the
  axis adds zero to the row-major offset while keeping its stride, so a `Sub_axis` run makes the
  component after it a flattened index over the run (lowering's flat stores, `Row`'s strided
  projection). The query callers used to spell "this component is unknown" (a dynamic axis, a
  vector store's run) by writing `Sub_axis` into the map, and the engine read every `Sub_axis` as
  "no information" — unsound for the real flattened index (`[Sub_axis; 40]` over `[8; 32]` is
  `[1; 8]`, yet per axis `40 = e` is infeasible: `Disjoint`), while folding a run into its
  neighbour would be unsound for the placeholder. So the address queries (`pair_conflict`,
  `separates`, `within_box`, `covers_box`, `read_covered_before`, `vec_runs_disjoint`) take
  `Affine.view ~dims ?dyn_axis ?vec map` — `Known`/`Unknown` coordinates, pairs re-coarsened to a
  common frame — and `coord` is private, so no caller can build a placeholder. A vector run is FLAT
  (it moves along the minor coordinate: the innermost non-unit axis plus the unit axes after it,
  which is why "mask the last component" missed the trailing unit `Sub_axis` of `Row`'s flat RNG
  store) and may spill into an outer coordinate unless proved not to. `test/operations/
  affine_coordinate_view.ml` checks every proven verdict against enumerated renderer addresses.
  `Sched.Coalesce` (gh-ocannl-1165) is the first SCHEDULE producer of the composed form, and it
  reached two per-axis consumers that had read every component against its own axis's dim:
  `Stage`'s load edge guard and `Privatize`'s transfer guards and output-mask bound compared the
  flattened column `f` with the head axis's 32 instead of 256 (zeroed loads, dropped
  store-backs — a wrong VALUE, caught only by executed parity), and both rebuilt a `Sub_axis` as
  `Fixed_idx 0` (the same rendered address, but an ordinary in-bounds coordinate to the view).
  Per-axis bounds come from `Affine.axis_extents`, the view's group sizes. An access a transform
  derives from an original one (`Stage`'s load, `Privatize`'s transfers, `Split_reduce`'s combine
  cell, which a tuner composition reaches) is the original with loops renamed,
  `Indexing.rename_symbols`, which keeps a `Sub_axis` by construction — never a rebuild from the
  components' `Indexing.terms_of_index` decompositions. Those used to read a `Sub_axis` as the empty sum at
  offset 0, i.e. as `Fixed_idx 0`; it is now the `Flattened` case of the decomposition's own variant
  (gh-ocannl-1293), so each caller's match states what a flattened run means to it: no symbol of
  its own, the access renamed (`Stage`, `Privatize`, `Split_reduce`), or a refusal naming the
  flattening (`add_symbol`, hence `Tensorize`), or the run read as one coordinate of its extent
  (`Fuse_epilogue`'s tail relocation and cover check at a plain write site, gh-ocannl-1306, which
  names the flattening where it refuses a run).
  No scan guards the rename itself: a fresh tile's coordinates are legitimately built from those
  same decompositions (its tile parts), and only the node being addressed tells the two apart. A
  new transform that re-addresses an existing node renames.
- **Packed-store coverage uses the flat run's coordinate frame** (gh-ocannl-2049).
  In the ResNet downsample initializer, a `[3; 1; 1; 2]` uniform is stored at
  `[Sub_axis; 0; 0; 4*c]` in a four-lane body and two-lane tail. These stores advance
  across the size-two minor axis. `Affine.read_covered_before`, behind `reads_covered_query`,
  uses `vec_run_frame` to compare a spilling run in flat space; the progression and box-union
  proof combines body and tail. `vector_write_coverage` pins coverage and virtual placement,
  and executes the centered/scaled initializer against a materialized twin with distinct,
  nonzero values. `affine_coordinate_view` checks omitted, short and misplaced tails, and
  strides larger than the vector length, against enumerated addresses.
- **A dynamic access is viewed, not refused** (gh-ocannl-1174): `Affine.access` carries the
  dynamic axis itself (`a_dyn_axis`), so `may_touch_same_cell`, `read_covered_before` and
  `Cost_model.access_cells` read a gather or scatter through `view ~dyn_axis` — refuse one
  wholesale only where the view cannot answer. The unknown coordinate is the view's GROUP (the axis
  flattened over any `Sub_axis` run before it), so take its extent from the view, never from
  `dims.(dyn_axis)`. In containment the two sides differ: a read's unknown coordinate is universal
  over its extent (the gather is covered only when every row is), a write's declines (a scatter's
  row is no definite cell). Production reach is narrow: `analyze_proc` runs on raw code, where the
  pipeline has minted no `Get_dynamic` yet (the one-hot rewrite and the lane-extract form come
  later, and the raw one-hot reduction already reads every row as plain `Get`s), so the decision
  that changes in production is `reconcile_traced_store`'s re-judgement of spliced reads over the
  final code. `test/operations/dynamic_axis_coverage.ml` executes the flip on hand-built IR that
  carries a gather into `optimize`, and that re-judgement in its leg 12 (gh-ocannl-1245). The
  strict re-check sees only reads spliced from an INHERITED computation (`record_spliced_reads`
  fires for nodes in the lineage table at routine entry): a uniform deferred and consumed in ONE
  routine splices its lane-extract gather locally and keeps the raw verdicts, so a test of the
  re-check defers the producer in one routine and writes the counter, then reads, in the next. The same placeholder must not
  reach the read-modify-write exemption (gh-ocannl-1244): a read records its statement's write map
  (`a_stmt_write`) only when the two dynamic coordinates agree — both static, or the same axis
  with an equal runtime value (`Ll_queries.stmt_write_for_read`) — so a gather inside a fixed-row
  `Set`, or a static read inside a scatter, is never exempt. No placement outcome shows that verdict
  today (a gathered table is committed non-virtual at the read, and `decide_placements`
  promotes exemption-dependent writers anyway), so its tests assert `reads_covered_query` itself.
  The structural facts pass reads a gather the same way (gh-ocannl-1327): `trace_node_facts`
  records the table as read (`read_by_other`, the setter's fan-in sink) and as touched first, with
  no exemption. A walker over a `Get_dynamic` that only recurses into `dyn_value` drops the table
  silently: here a later constant `Set` became the table's first touch, and the table was then
  committed a scalar constexpr and refused at its own gather (legs 13-14 of that test).

## Peel decisions and codegen census

- **The peel's DECISION is carried, not re-derived from the emitted kernel** (gh-ocannl-733). Two
  nests differing only in whether the accumulated cell mentions the enclosing index peel a different
  number of levels under a different guard verdict and emit the SAME localized kernel — one scope,
  one closing store — so classifying emitted code cannot say which path ran, and a test named after
  one of them stays green over the other. `Low_level.peel_accum_nest_reported` returns, beside each
  peel's result, how many levels it peeled, which verdict each peeled guard earned (`Guard_confined` /
  `Guard_lane_private`) and the refusal where there was one (`Refused_cell_varies` vs
  `Refused_cell_shared` vs `Refused_not_a_nest` vs `Refused_dead_level` vs `Refused_guard_fixed`);
  `C_syntax` accumulates that per routine and `Context.routine.peel` carries the summary, exactly as
  `routine.mma` carries the `Tile_mma` census. Read that field — do NOT bracket
  `peel_census_enabled` yourself (`C_syntax.with_peel_census` nests additively, and
  `Context.compile` calls it). Three things a reader of the census must know: its `levels` counts
  the rendered level too (the peel is asked of that level's BODY, so it reports one fewer); only
  sites carrying a CELL self-recurrence are censused (`Low_level.has_accumulating_cell`, NOT the
  conservative `has_accumulation`, which counts every `Local_scope` and so recorded an ordinary
  virtualized computation as a declined reduction site), with collection suspended while a localized
  rendering re-renders the peeled levels inside the scope it just minted; and a routine whose form
  is localized but whose census localized NOTHING had its scope minted upstream — by a `Schedule`
  mint (`Unroll ~materialize`, `Partition`, `Pad`) or by virtualization — which is a different fact
  about the kernel than "codegen localized it". A further site kind, `Peel_ceded verdict`, says
  the shared width decision accepted the reduction and the SIMD grid or shuffle tree held the
  accumulator at the resolved width (gh-ocannl-754; the decision itself is in the backend-precision
  note). The `reduction_forms` member table declares which of the six (`Peeled` /
  `Minted_upstream` / `No_localization` / `Never_a_site` / `Ceded` /
  `Pinned_to_storage` — `Never_a_site` being BOTH virtualization members, whose accumulator lives in
  the inlined scope rather than in a cell, so there is no memory recurrence and no site at all; the
  last two being gh-ocannl-754's ceded and storage-pinned decisions) each member claims, and
  `test/operations/peel_census.ml` pins the instrument itself, including that a REFUSING report
  never claims an admitted lane-private guard: separation is settled at the base, so a refusal that
  never reached one leaves that guard `Guard_lane_private_unresolved`.
- **Float subtractive self-accumulations inside reduction loops canonicalize to `Add` of `Neg`**
  (gh-ocannl-2542): `Low_level.canonicalize_sub_accumulations` runs in `optimize_proc` right after
  the entry validation gates and before `cached_analyze_proc`, rewriting float `Set` updates
  `tn[idcs] := tn[idcs] - b` under a live enclosing `For_loop` whose index is absent from `idcs`
  (and `b` free of `tn`) to `tn[idcs] := tn[idcs] + (-b)`. `Operation.sub` backward (`g2 =- g`, e.g.
  LayerNorm `mean.grad` and `cross_entropy_loss` `log.grad`) otherwise missed `accum_update_parts`,
  falling back to per-step guarded RMWs in `elide_covered_zeros`, narrowing bf16 `mean.grad` on
  every iteration, and leaving 10 of 11 remaining Metal volatile RMW reads in `gpt2_mini_train` bf16
  (the 11th, `scatter_acc_grad_cast`, is a dynamic `Set_dynamic` scatter and genuinely keeps its
  Metal volatile RMW read). Because `Add` and `Neg` are homogeneous operators, a localized widened
  accumulator (`Bf16_wide`) evaluates the full update expression — accumulator and contribution
  alike — at `accum_prec`, matching additive reductions. Integer precisions, pointwise `Sub`,
  right-hand `b - acc`, pre-existing `Local_scope` `Set_local`s (`accum_width.ml`'s
  `aw_recurrence`), and `Set_dynamic` scatters stay untouched. Pinned by
  `test/operations/sub_reduction_localization.ml`.
- **Which codegen arm rendered each loop level and memory store is carried beside the peel census**
  (gh-ocannl-724): `C_syntax.with_render_census` (bracketed in `Context.compile` into
  `Context.routine.render`) records every `For_loop`'s `C_syntax.loop_rendering` arm (in pre-order,
  with `in_peel_scope` distinguishing levels re-rendered inside `Render_localized_peel`, enforced
  statically by a private `rendered_loop` witness on every branch of `For_loop`) and every memory
  store's `C_syntax.store_rendering` keyed by `tn_uid`. That captures multi-arm kernels such as
  `split-then-vectorize-inner` (`Render_localized_peel` enclosing a local-targeted
  `Render_simd_reduce`), lets `reduction_forms` check codegen's report directly instead of parsing
  emitted source text, and pins `C_syntax.loop_rendering` exhaustively beside `Schedule.optop` and
  `Low_level.axis_type`.

## Loop nests, blocks and guards

- `Ir.Ops.index_prec ()` is SIGNED (int32; int64 under `large_models`): negative index
  intermediates are well-defined; emit guards in natural signed form. Guard shapes are
  canonicalized to ONE shape per role: upper bounds are strict `Cmplt` (`idx < bound`, the natural
  operator), lower bounds are direct `Cmple` (`0 <= idx`). Construct new guards in exactly these
  shapes — recognizers match structurally (`schedule_transforms.ml`'s Tensorize mask parser and
  breakpoints-from-guards affine view, `c_syntax.ml`'s launch-guard strip), so an off-canon
  encoding silently stops contributing breakpoints or gets rejected. When adding a comparison
  operator to a guard, give every such recognizer an arm for it. Per-node element counts must fit
  int32 unless `large_models`; launch params are bind-validated.

- **An ordinary assignment never puts two DISTINCT tensor nodes under one `For_loop`** — each gets its
  own `Low_level.loop_over_dims` (`Assignments.to_low_level`), and a `Block` concat produces several
  loops that all write the SAME node. The exception is its mirror, `Rev_sides` (the `++^` gradient,
  which scatters one RHS into the component gradients): its sibling segment loops each write a
  different member of `lhses`, so an ENCLOSING product level's iterator — which indexes all of
  them — owns several tnodes, and `track_symbol` records them all. Shared-loop behaviour
  (`reverse_node_map : Symbol.t -> Tnode.t list`, gh-ocannl-134) is therefore reachable from the
  DSL after all; `test/operations/concat_loop_symbols.ml` pins that a batched concat gradient still
  produces it. The sibling segment loops themselves no longer share a binder: lowering mints one
  loop symbol per SEGMENT (gh-ocannl-765), because a shared binder is misread by every flat
  symbol-keyed scanner — `def_loop_ranges` keeps the last segment's width, `affine_accesses`
  collects two ranges for one symbol, and the canonical render calls the second binder shadowed,
  which declines the routine for both digest caches. The rule is general: every generator of
  SIBLING loops mints a symbol per loop. `loop_over_padding_region`'s margin strips broke it
  (gh-ocannl-1384), which kept every padded conv's step out of the schedule cache;
  `test/operations/padded_conv_cache` pins the walk and the tuned replay, and `Autotune.tune` now
  warns on stderr whenever an incomplete canonical form declines the cache. Since gh-ocannl-1402
  `Ll_gates.For_low_level.validate_loop_binders` refuses it loudly at `optimize`'s entry (one binder per symbol
  per routine, no free symbol; `test/operations/loop_binder_lint`), so hand-built IR mints a symbol
  per loop too. The lint is entry-only on purpose: past `optimize`, schedule rewrites emit sibling
  nests sharing symbols by design (the staging transfer nests in `schedule_transforms.ml`), so post-optimize
  consumers such as `Schedule.aligned_chains` must still tolerate a shared binder (range them by
  `Low_level.loop_ranges`, which hulls it) —
  `aligned_chains_shared_symbol` builds that shape by renaming the optimized code.
  `test/operations/test_block_tensor.ml`'s gradient fixtures are the regression coverage to keep in mind when changing concat lowering or
  the virtualizer's symbol ownership, alongside the hand-built
  `test/operations/virtual_shared_loop.ml` (`ll_test`), which is still the way to reach shapes the
  DSL does not emit.
- **The product-space loop nest is walked in ONE place**, `Projection_nests.with_product_loops`
  (gh-ocannl-764): it emits a loop per segment of each `Indexing.components` entry, applies the
  gh-490 extent guards, and calls back once per block (per choice of concat segments) with that
  block's substitution (`block_subst`), the fresh symbols' loop widths (the gh-504 clamp bounds)
  and an `is_allowed` selector over the block buffers. `loop_accum` and `loop_accum_rev` are then
  only their own role assignments. `Set_vec_unop` reuses `block_subst` but keeps its own nest, and
  its four divergences are commented at the seam rather than left to drift: the nest is split for
  the tail peel, `Concat` is rejected rather than resolved, `Empty_block` is unreachable there, and
  neither the extent guard nor the clamp is wired in. A bound gh-490 extent is explicitly rejected
  before the nest (gh-ocannl-817): packed uniform's round-up `Total_elems` constraint already keeps
  the shape out of derived projections, and the lowering refusal keeps a future path from turning
  that current solver limitation into an unguarded wrong-write. Projection metadata retains a
  maximum-one symbolic axis without an iterator, so runtime zero cannot escape the refusal through
  `Fixed_idx 0`. An unbound extent retains the standing maximum-shape semantics; padded-window
  clamping remains unreachable by construction.
- **`block_subst` resolves a `Concat` index by its own symbols** (gh-ocannl-2087): the active
  segment plus that segment's offset within THIS index's list, so two slots may order and subset
  one component's segments differently. A segment the index does not list raises `Empty_block`
  (the block writes nothing, or the operand sits out) only when every symbol of the index belongs
  to one `projections.components` entry; otherwise the old "could not be resolved" error stays, so a
  misclassified projection never becomes a silent no-op write. A repeated symbol is refused there
  too. A partial write's unwritten segment relies on `Affine.is_surjective`'s per-block producer
  check to keep the neutral init; a reordered or subset LHS `Concat` makes `coordinate` give up, so
  a redundant init can run -- time, never values.
- **A block's operand count is checked against the op's arity both ways** (gh-ocannl-2088,
  `loop_accum`): the operands that sit out a block (`Empty_block`) are not there to combine. MORE
  than the op takes (a concatenation's `Unop Identity` with two operands that can fill one segment)
  is "Ambiguous indices in concatenation"; FEWER (`x +* "a; b => a^b" y`, `a^c; a^b^c => a^b^c`) is
  its own refusal naming the block, the missing operand and the two rewrites. Never treat the
  shortfall as `Empty_block`: the block's cells would keep the result's initialization, silently.
- **Output loops outside reduction loops is a FORWARD-lowering property only** (gh-ocannl-1151).
  A forward contraction's product space lists the result's axes first, so its lowered nest opens
  every loop the written cell mentions before any loop it does not: matmul, a transposed output, a
  contraction axis in the middle of its operand, a two-axis reduction and a batched matmul all
  lower that way, raw (`opt.source`) and optimized (`opt.llc`). Backprop does not: a gradient is
  lowered over its FORWARD op's product space, so a weight gradient `dw[o,i] += dy[b,o] * x[b,i]`
  iterates its batch reduction OUTERMOST, the shape `Autotune.detect_matmul_canonical`'s interchange
  exists for (gh-ocannl-1183). That holds of the raw lowering always and of the OPTIMIZED routine
  for f32/f64/integer targets; a narrow-float target's plain-cell nest is sunk by the optimizer
  (`Low_level.sink_narrow_reduction_loops`, gh-ocannl-2362, backend-precision-and-simd.md), output
  loops first. Never rely on the order for an arbitrary accumulation; `Privatize`'s
  tile width relied on it through a rebuilt peel input until gh-ocannl-1151 replaced that with the
  shared decision (backend-precision-and-simd.md). `test/operations/lowered_nest_order` pins both
  halves, roles read off each nest's accumulating write, with an interchanged negative control, and
  the narrow half: bf16 weight and input gradients raw reduction-outer, optimized output-first.
  A bf16 input gradient over independent affine window axes (1-D or 2-D) gains cell loops owning
  every visit before all reductions (gh-ocannl-2423, gh-ocannl-2464). A unit kernel axis can fold
  to a positive single-term affine index that keeps its iterator as a cell loop after the bounds
  and separation checks (gh-ocannl-2479). An f32 gradient (plain or overlapping-window) keeps
  the lowered order (gh-ocannl-2422; backend-precision-and-simd.md).
- **A gh-490 extent guard is per-ITERATOR, so an axis with no product iterator gets none**, and
  `Accum_op` reaches that shape from ordinary `%op` code: a maximum-one symbolic axis has an empty
  product space, both sides indexed at `Fixed_idx 0`. Reducing over one bound to zero returned the
  operand where the empty sum is the accumulation's neutral element -- a wrong value in an
  IN-extent output cell, not merely a write past the logical shape (`test/operations/
  accum_max_one_extent.ml` executes both, against a maximum-two twin that guards correctly).
  `with_product_loops` now refuses a bound extent whose iterator is absent, for both the `Block` and
  `Rev_sides` roles (gh-ocannl-878). An enclosing `0 < extent` guard is NOT the local repair it
  looks like: with no iterator the assignment is surjective and injective, so
  `can_skip_accumulation` drops the neutral-element init, and skipping the write would leave the
  target holding whatever preceded it rather than zero -- soundness would have to couple the guard
  to the accumulation-elision decision, for a symbol that can only take the values 0 and 1.
- **Past a bound extent, the accumulation body and every initialization pass are guarded; every
  `Fetch` iterates the materialized maximum.** `neutral_init` builds the init as its own guarded
  loop nest over the written side's dims (each axis indexed by an `Iterator` with a bound extent
  gets the body's `iterator < extent` guard), NOT as a `Fetch`, so it no longer lowers to a
  whole-node `Zero_out` for those targets; a target with no bound-extent axis keeps the `Fetch` path
  unchanged. Both initializing writers share it: `loop_accum`'s `needs_init` pass and each target
  of `loop_accum_rev` (the `Rev_sides` scatter). The scatter builds each target's view from
  `project_rhs.(i)`/`rhs_dims.(i)` directly, NOT from `target_projections`: the selector can still
  drop a target (one mentioning another segment of its component), which would then silently fall
  back to the full fill. The `Fetch` also filled a padded
  target's margins and the guarded nest does not: both writers' own `padding_resets` cover every
  node they write (`loop_accum`'s `lhs`, `loop_accum_rev`'s targets).
  `docs/shape_inference.md` ("Symbolic extents: cells past a bound extent", gh-ocannl-928) makes
  what the init leaves past the extent unspecified and the `Fetch` coverage a promise: keep `Fetch`
  unguarded, because `zero_grads` clearing the whole buffer is what keeps gradient accumulation
  across different extents exact (`test/operations/symbolic_extent_backward.ml`, gh-ocannl-929).
  `test/operations/symbolic_extent_contract.ml` pins both sides: a sentinel past the extent
  survives the initializing record and every target of an initializing `Rev_sides` (hand-flipped:
  the front end emits the scatter only as a non-initializing backprop), and an explicit `Fetch`
  ahead of the non-initializing record still overwrites it.

## Shape readers, slice aliases and precision promotion

- A lowering-time reader of `Indexing.variable_ref` must force a dims lazy (or otherwise finish
  inference) FIRST: forcing dims is what runs `Shape.finish_inference` and fills row-var-bound refs
  (`..d..` captures such as layer norm's `/. dim d`). "Inference is already forced by now" is not an
  invariant at the top of `to_low_level` — in a deep model the first statement lowered can be exactly
  that `Fetch Embed_dim`, which then raises "no solved dimension" (gh-ocannl-490; fast tests miss it
  because their row vars solve eagerly at stage 1 during graph construction).
- A `Fetch.Slice` (`@|`) alias is not a view of any shape-compatible parent. The materializing copy
  loop it replaces goes through scalar precision CONVERSION, so a slice legitimately has a different
  precision from its parent (`primitive_ops` slices a float `x_flat` into a uint4x32 `x`), and shared
  storage cannot convert — `Assignments.slice_alias_eligible` requires `Ops.equal_prec` alongside the
  leading-axis rank drop and an unpadded, materializable parent. After the frontend gate,
  `Assignments.resolve_slices` proposes the alias and its parent's device storage together.
  A parent already virtual in the lineage forces a copy. The linked context carries the answer
  (`Context.slice_alias`) to later routines. A sibling using the slice without its defining fetch
  needs its own alias or evidence of a copy. A materialization preference alone is insufficient.
  Raw `to_low_level` and display lowering only use aliases in the supplied placement.
  Host access of an alias view raises:
  read and write the parent, since `from_host` would otherwise allocate a detached buffer and break
  write-through. The alias never enters `ctx_buffers`, so finalization and pool resolution never see it.
  For the same reason every write through a view goes through `set` and `resolve_alias`, a zero
  `Fetch` included: a `Zero_out` of the bufferless view would drop silently (gh-ocannl-1475,
  executed in `test/operations/test_slice_alias.ml`). `Low_level.validate_no_slice_aliases` holds
  that invariant at three gates (gh-ocannl-1485): per assignment in `to_low_level` (naming the
  assignment), at `optimize_proc` entry, and in `C_syntax.compile_proc` (schedule output, a
  as-written routine). A new access path that forgets `resolve_alias` fails there, loudly; a
  merge-buffer read of a view is refused outright, since there is no buffer to transfer.
- `Ops.promote_prec` is ordered `Uint4x32_prec` first, then the floats widest-first, then the
  integers: the RNG state precision dominates EVERYTHING (a join of uint4x32 with double is
  uint4x32, which is what keeps a threefry chain from being widened by a float consumer), and
  below it any float dominates any integer — fp8 over int64 included — so a precision-inference
  join through a float operand destroys integrality. Integer id chains (class
  ids, gather indices) must be pinned rather than inferred; `Tn.update_infer_prec` under a
  `not (Lazy.is_val prec)` guard is the threefry/one-hot precedent, and the gather guard's precision
  flavors (unsigned/signed/float) branch on the ids' storage precision, not on `index_prec`.
- `Indexing.Concat` axis indices exist only ABOVE lowering: the loop nest iterates a concatenation's
  segments one at a time, so what reaches an access index is the segment's own iterator. Post-lowering
  code (`schedule.ml`, `c_syntax.ml`) therefore never sees one, and a `| Concat _ -> false` arm there
  is unreachable rather than a decision — which is why `Indexing.axis_index_mentions_symbol` (the one
  shared "does this index depend on this symbol" predicate, with the set-of-symbols twin
  `axis_index_mentions_any`) counts a concatenation's iterators as mentioned: the constructor's own
  reading, safe to share downstream because nothing downstream can present one. Above lowering a
  `Concat` that DOES arrive is refused loudly, never approximated — `Indexing.reflect_projection` and
  `Assignments.apply_padding_offset` both raise, because neither a single affine stride nor a
  single-index shift can express a partition into disjoint sub-ranges (gh-ocannl-773).

## IR constructors and ordered traversal

- **Adding a `Low_level.t` constructor: let the compiler enumerate the exhaustive sites, and audit
  the catch-alls with warning 4** (gh-ocannl-696). Most walkers list every constructor, so the
  build fails at each (82 sites for `Scan_loop`); the ones it cannot flag are the `| _ ->` matches.
  The analyses built on `Access_fold` (next bullet) do not appear among them: descent is owned by
  `Access_fold.fold`'s match, immediate statement effects (both writes and non-writes) by
  `Low_level.classify_statement`'s (with `Low_level.direct_write` projected from it), and
  structural child reconstruction by `Low_level.map_stmt_children`/`map_scalar_children`, all
  exhaustive (gh-ocannl-1451, gh-ocannl-1628, gh-ocannl-2536).
  `OCAMLPARAM="_,w=+4" dune build @arrayjit/lib/check` reports every fragile match with the type it
  is over — filter for `Low_level.t` (136 sites at the time) and read them in place: nearly all are
  shape recognizers whose fall-through is the right answer for a new statement kind, and the few
  descend-only walkers (`hoist_cross_statement_cse`, `proc_contains_set_from_vec`,
  `stmt_reads_cell`, the stored-computation scanners) need an explicit arm. Test-side walkers
  (`Ll_test.walk_t`, `bench_harness`, a few tests) surface only under the full `dune build @check`.

- `Low_level.Access_fold` is the ordered analysis traversal for Low_level IR (gh-ocannl-630).
  Its mandatory policy distinguishes structural discarded/dead-code visits from rendered operands,
  scope descent, gated subtrees, statement guard context and synthetic scan assignments. Scan inits
  precede the body and rotations follow it; after-statement hooks see RHS reads before writes; the
  context carries the enclosing binders (innermost first, a scan's with no axis, its inits outside
  it). A `Where`'s arms reach the `branches` hook as continuations, so a per-arm algebra lives in a
  hook, not in a second recursion (gh-ocannl-1451). Merge taint, spliced reads, traced-store
  reconciliation, hosted-init classification, loop bounds, the statement-local symbol census,
  `trace_node_facts`, `check_and_store_virtual`'s legality walk and `iter_buffer_accesses` use it
  (the last three sharing `Access_fold.structural`; gh-ocannl-1628). Two shared walks sit on it
  (gh-ocannl-1451): `read_charge` (`read_charge_of_proc` for a statement) is the one fan-in read
  collector (sharing `Low_level.direct_read` with `iter_buffer_accesses`, so gather-table
  accounting stays one exhaustive `scalar_t` match), keeping a select's arms as alternatives (scope
  bodies charge the statement); `trace_node_facts` records it per setter in `setter_groups`, the
  guard replays it for inherited computations alike, and resolves the charges through
  `resolve_alternatives_from` (each arm a path, or under `~blends` the union of a select
  `speculable_select` admits). The tests' per-node reading, `Read_charges.evaluation_reads`
  (`resolve_charge` of a `read_charge`), lives in `test/support`; and
  `write_demand`/`fold_statement_positions` is the one statement-position walk (loops, scans,
  guards, sequences; no expressions, no `Tile_mma` fallback), which the sketch demand walks,
  `accumulating_writes`, `serial_accum_widths` and `seed_first_write`'s binders use. A new analysis
  asks one of them before writing its own recursion; one that is sensitive to writes or non-write
  effects matches exhaustively on `Low_level.classify_statement` with no wildcard, as
  `check_and_store_virtual`, `iter_buffer_accesses`, `trace_node_facts`, `select_arm_is_load_free`,
  `sink_zero_outs` and `elide_covered_zeros` do (gh-ocannl-2536: adding a new `Low_level.t`
  constructor breaks `classify_statement`, and adding a new effect class breaks every client).
  Structural IR rewriters share `Low_level.map_stmt_children` / `map_scalar_children` (and the
  exported recursive `Low_level.map_indices` / `map_scalar_indices`, used by `Schedule.map_code`
  and `Serial_workgroup.serialize_workgroup_barriers`' walkers, gh-ocannl-2536), keeping
  reconstruction decoupled from `Access_fold`'s analysis policies; affine path construction and cleanup's
  placement-dependent survival checks retain their own semantics; do not infer execution order
  among hoisted sibling scope definitions from scalar source order: an analysis that needs it walks
  the `Emitted` mode (next bullet).

- `Access_fold`'s `local_scopes = Emitted e` walks scope definitions in the order
  `C_syntax.pp_local_defs` emits them (gh-ocannl-2213). The order lives in one place,
  `Low_level.Scope_order.plan` (dedup, occurrence and read guards, propagation through
  `local_reads`, the unconditional/conditional partition, ascending ids with read dependencies
  first, consecutive equal-condition groups); the renderer renders it and `Scope_order.emission`
  hands it to the fold. It is NOT a function of the IR alone: whether an arm's definitions are
  conditional depends on whether the backend blends the select (`blend_for`: the dialect's blend
  syntax at that precision, `speculable_select`, GPU NaN literals; an integer precision always
  short-circuits) and on the precision each scalar renders at, which is also part of a gate
  condition. So `e` comes from the backend's `Scope_order.oracle` (`C_syntax.scope_order_oracle`;
  tests reach a compiled routine's through `C_syntax.scope_order_oracles`). Two derivations meet:
  the renderer's entries, collected by `pp_scalar` as it renders and partitioned by their rendered
  tests (`plan ~same`), and `Scope_order.entries`, which follows the same descent over the IR and
  keys conditions by IR (`Select`/`Gate`: the condition, the precisions it and its operand render
  at, how `integer_op` renders it; float constants by bits). `pp_local_defs` asserts on every
  statement with definitions that the two plans agree literal by literal and that the oracle's root
  precisions are the rendered ones, so an IR key that merges or splits what the text does not is a
  loud compile failure, never a regrouping (three such keys were caught in review, each a rendering
  parameter the key lacked; rendering stays keyed by what it spells). Under `Emitted`, each top-level scope of a rendering unit is shown once, at its
  definition position (with `placement`, `gated` for a conditional one), then the operands with
  those scopes as leaves; it refuses `discarded_operands = Visit` and `fold_scalar`.
  `where_arm_scopes` checks the walk against kernel text on every row, with an operand-order
  negative control (`was_emission_order`); both read the text through `test/support/scope_emission.ml`.
  `where_scope_generator` (gh-ocannl-2250) does the same over an enumerated grammar of `Where`,
  gate and projection skeletons with scopes in arms, beside them, shared by CSE and read across
  bodies (the bound is in its header), and adds two relationships the plan cannot satisfy by
  construction: the text reads no local ahead of its definition, and the compiled values equal a
  descriptor replay and `interpret ~strict:true`. Two grammar rules are the IR's contracts, not
  findings, which the generator broke first: a gate guards no definition (an out-of-range read sits
  under a select of its own, `speculable_select`'s invariant), and nothing outside a scope body reads
  a local defined in it (the CSE resets its table per body). To interpret CSE'd IR, interpret its
  self-contained twin (each read of a shared local spelled as a copy of its scope): the lazy
  interpreter does not hoist definitions. `--only <descriptor> [--brief]` dumps a program,
  `--plant-swap` shows the order check failing, `--widen` is `slow-where_scope_generator-widen`.

## Index algebra ownership

- `Indexing` owns the index algebra the optimizer and the rewrite tier share (row D4 of
  ahrefs/ocannl#2666): the symbols an index mentions (`symbols_of_index`, `mentions_nonstatic`,
  `statics_set`), its affine decomposition (`terms_of_index`, `affine_terms`), renaming and
  substitution (`rename_symbols`, `subst_affine`, `subst_symbol`) and the integer range of an affine
  form (`affine_range`, polymorphic in the symbol type). The range is checked by default and typed
  (`Bounded`/`Unbounded`/`Overflow`, overflow outranking an unknown range): a wrapped fold returns an
  inverted or misordered interval that reads as proof, so every caller declines on `Overflow`
  (gh-ocannl-2800). Overflow-checked arithmetic has one kit, `Indexing.Checked` (`Int` and
  `Int64`, optional inclusive bounds that also bound the operands); `Affine.ap_of_form` refuses a
  progression whose span is not representable, and a difference between two progressions is checked
  where taken. The mixed-radix injectivity criterion is one checked predicate,
  `Indexing.mixed_radix_injective`. A pass
  that needs one of these calls it and states only its own policy for a `Sub_axis` or a `Concat`
  in a match arm before the call (the inliner's `subst_step` drops a term bound to a `Sub_axis`).
  The concrete-value twin of `Low_level.axis_index_total` is `Low_level.eval_axis_index` beside it,
  with `eval_index_condition` over guards; `index_totality_and_bounds` pins their parity on
  overflow and negated-offset bounds, within the cutoff stated once in `eval_axis_index`'s
  interface.
- `Indexing.affine` is the construction boundary for affine indices (gh-ocannl-774): its private
  payload preserves pattern matching while forcing coalescing and `Fixed_idx`/`Iterator`
  normalization; sexp decoding normalizes too. `Affine.is_surjective` proves dense row-major
  address coverage from component extents, sharing the arithmetic-progression image proof with
  access coverage. Repeated symbols remain correlated; complete concat components are cumulative
  coordinates. A bounded segment-choice proof also requires a viable RHS for every target block,
  the operand at the segment's position when there is one per segment: a subset of those lowering
  lets take part, so a yes is sound, and permuted operands keep the initialization an operand
  sharing the target's storage reads. A target of no operands is never covered: a hand-built
  `Block` of none lost its initialization (gh-ocannl-3193);
  `Rev_sides` target queries carry the actual read map and retain inactive iterator identities.
  A selector target must select only its own segment before coverage can elide initialization;
  deleting other segments would misclassify unavailable source iterators as static. A width-1
  segment's target indexes that axis at `Fixed_idx 0` and never mentions its symbol, so
  `loop_accum_rev` attributes it by rewriting a dimension-1 `Fixed_idx 0` axis of its view to
  `Iterator selected` (the same index, the symbol ranging over `[0]`); otherwise it was never proven
  injective and got read-add-write plus an init (`test/operations/rev_sides_width1_store.ml`).
  Each target's queries see only that target's writes, so a storage named by two targets (a
  hand-built `lhses = [| Node t; Node t |]`, or two slice-alias views of one parent: compare after
  `resolve_alias`) is never attributed: two plain stores would drop one contribution; the front end
  emits that shape for `(w, w) ++^ ...` (`test/operations/self_concat.ml`). Static/runtime extents,
  mixed slice/whole concat coordinates and proof-arithmetic overflow decline.
  `test/operations/affine_surjectivity.ml` checks finite images and executed scatters against
  explicit neutral initialization.
- **Skipping the read of the target is not storing the operand** (gh-ocannl-3245). An initializing
  accumulation that writes no cell twice stores `neutral accum e` (`Projection_nests.accumulate`'s
  `sole_from_neutral`, from both `loop_accum` and `loop_accum_rev`), and the bare `e` only where
  `Ops.neutral_is_identity` says they are equal: always for `Add`, `Mul` and
  `Relu_gate`; for `Max` and `Min` unless the operand can lie outside an integer slot, whose range
  their neutral element clamps to (a byte `=:@- a + b` at 200 and 100 is 255, and the bare store
  wraps to 44); for `Satur01_gate` not at an integer precision, whose slot cannot hold its 0.5; for
  `Or` and `And` when the operand's operator yields a truth value (`tropical`'s `=:|| eq (t1, t1)`);
  never for `Sub`, `Div` and `ToPowOf`, whose identity is on the right. `x =:- w` used to store `+w`
  at an axis of size 1 and `-(w1 + w2)` at size 2. `test/operations/accum_neutral_store.ml` runs
  every initializing `%cd` operator both ways, and the reverse scatter.
- **Plain `=:` takes no snapshot** (gh-ocannl-3246). `Assignments.check_self_assignment` uses
  `Affine.may_read_other_iteration` on the lowered accesses. Two `@|` views of one parent may
  select the same row. This check sees only direct operands, before inlining.
- **The clear is dropped only where no operand can see it** (gh-ocannl-3244): `needs_neutral_init`,
  the one decision of `loop_accum` and `loop_accum_rev`, keeps it when an operand's storage is the
  target's after `resolve_alias`, however well the projection is covered. `x =:+ x * y` used to give
  `x * y` on a static axis and zeros on a symbolic one, whose coverage is not proven. Two views of
  one parent count as one storage, as only the run knows whether they overlap. The store without a
  read stays right there: an injective target's cell still holds the neutral element when its one
  contribution arrives. The order of reads and assignments within a reduction is unspecified, so a
  test of such a statement needs values that are the same in any order
  (`test/operations/accum_self_read.ml`). An inlined operand that an earlier statement computed from
  the target is not seen here: placement is not settled at lowering, and it is recomputed where it
  is read, after a clear if there is one.

## Margins and reader reachability

- **`Rev_sides` resets the margins of the targets it writes, never of the node it reads**
  (gh-ocannl-1474). A padded target is ordinary: a gradient shares its value's shape, so a
  concatenation operand a padded convolution also reads has a padded gradient. The scatter's
  `padding_resets` used to cover its `lhs` -- the side it reads, which `collect_written` says it does
  not write -- and its targets' margins were set only by an elided init on the initializing path;
  the non-initializing backprop `=+` leaned on `zero_grads`' whole-buffer `Fetch`. Now every padded
  target (deduplicated by node) is reset on both paths, matching `loop_accum`'s rule that every
  writer carries the fill, and `neutral_init` has no margin flag.
  `test/operations/rev_sides_padded_target.ml` runs the front-end scatter over sentinel-seeded
  physical buffers on both paths, and a training step against the convolutions' definitions.
- **A covered window WRITE is followed by a margin restore** (gh-ocannl-1496). `clamp_conds` leaves
  an escaping access unguarded when the margins it lands in hold the accumulation's neutral
  element: exact for a read, but a padded window's transpose (a padded conv's input gradient)
  thereby stores the padding positions' contributions INTO the gradient's margins, after the
  writer's leading reset. A user program saw them: a `%cd` assignment reading a gradient through the
  same padded window (a custom optimizer smoothing gradients) passes shape inference, reads the
  margins unguarded, and got the contributions added at both edges. The write stays unguarded (no
  per-element test in the hot loop); `set ~margin_writes` records the node and `margin_restores`
  re-emits its margin reset after the loop nest, with fresh loop symbols, in both `loop_accum` and
  `loop_accum_rev`. Forward result-side padded windows (`=> o=+k`) would be the other writer, but
  shape inference refuses them (gh-ocannl-1550). Executed:
  `test/operations/padded_window_margin_writes.ml`.
- **A reachability audit of a lowering shape counts user `%cd` readers, not only the library's
  ops** (gh-ocannl-1496). The gh-ocannl-1474 audit enumerated forward operations and concluded that
  nothing reads a gradient through a window; the previous bullet records the user `%cd` reader it
  missed. Before calling a shape unreachable, ask what a `%cd` program (an optimizer, a
  regularizer) may legally read or write on the same nodes, gradients included.

## The algebraic-rewrite tier

- **The algebraic-rewrite tier over raw lowered code is `Rewrites`, applied by `Assignments.lower`
  between `to_low_level` and `Low_level.optimize`** (gh-ocannl-483; members `Online_softmax`, then
  `Fp_algebra`, gh-ocannl-998 -- recognizers first, the normalizing algebra last):
  ahead of the analyses, so the traced store and the placements see the rewritten routine, and a
  member may REMOVE a node's definition (the online normalizer replaces a max- and a sum-reduction
  with one `Scan_loop`), which a post-analysis pass such as `rewrite_one_hot_reductions` may not.
  A member must decline when it would lose an observed definition ([tier policy](../design/gh-ocannl-483.md#observed-nodes));
  in `Online_softmax`, observed score-chain and backward auxiliary cleanup producers stay in place
  with their dependencies so the enclosing fold or fusion still applies (gh-ocannl-2545), while
  observed row state and backward gradient intermediates still decline.
  `test/operations/online_softmax_block.ml` reads each protected target back, pins both the
  retained-cleanup and declined cases, and pins the distinction between observation intent and the
  visit cap's decision in a placement fork.
  A member is a static list entry with its own `Code_borne` gate key -- not a `Numerics.t` field:
  the rewritten code carries the decision, while a numerics field enters every cache fingerprint
  and would split entries for routines the rewrite never touched. The tier runs the enabled
  members to a fixpoint under a round cap, so a member must be idempotent and consume a pattern
  instance per application. What a member keeps about a node is keyed by that node (`Tn.Weak_table`,
  gh-ocannl-1859), a memo by the source node it was minted for and a marker by the minted node, so a
  session's rewrite state goes with the graphs it drops and code holding a node keeps its marker
  through a memo reset; `retained` is the census, and it plateaus with the analysis cache's window
  rather than draining until that cache is cleared. A member mints through `Rewrite_kit`:
  `Minted.Make` gives it a namespace, ids and a memo already registered with the tier's reset, and
  `Gate.make` takes the configuration read as a thunk, its key literal spelled in the member, where
  the config scans look for it. Two traps from writing the first member: (a) relate nests through the axes of the nodes they
  share (a role signature per node), never through loop symbols -- every nest mints its own, and
  the reduced iterator is not reliably innermost; (b) do not force a chain virtual to make the
  `[seq, seq]` buffers disappear -- a lineage decision binds every later routine, and the composed
  backward reads the scores with value-width multiplicity, so a forced-virtual score chain is
  replayed `d_v`-fold there; leave the score matrix to `virtualize_max_inline_reduction` and pin
  both readings (`test/operations/online_softmax.ml` leg 3); (c) emit no comparison against
  `-inf` -- `cc_backend_fast_math` (in the same `approximate` profile) is a finite-math licence
  under which the C compiler folds such a comparison, which turned masked-prefix rows into NaN,
  and a comparison against the lowest finite value misclassifies that value itself; the
  recurrence instead floors the running max at `Online_softmax_core.lowest_finite` where it is
  subtracted, so `-inf` never meets itself -- and no formulation survives finite-math-only
  anyway (a probe showed clang mis-evaluating `exp(-inf - floor)` at a peeled first iteration),
  so `cc_backend_fast_math` now takes `-ffinite-math-only` back, and the test is rerun under the
  flag (`runtest-online_softmax_fast_math`) with every claim asserted; (d) do not rely on an
  exact identity such as `l + (m - m)` to inject a NaN -- the `fp_reassociate` licence (then
  ungated inside `simplify_llc`, now the `Fp_algebra` member) reassociates it into `(l + m) - m`,
  which cancels catastrophically (the generated C was the evidence; gh-ocannl-998).
- **`Online_softmax`'s third shape fuses the attention backward** (gh-ocannl-1002, gate
  `online_softmax_backward`; `Online_softmax_backward.find_backward`): it anchors on the normalizer
  found in the SAME pass (a backward lowered alone declines), so it cannot be a later fixpoint
  round. It and the block fold below live in files of their own, each a `find_` returning a match
  record and an emission from that record, over the vocabulary in `Online_softmax_core`; the three
  are private modules of `ir`, because minting the backward's `dp` marker is a license that only
  `Online_softmax.dprob_local`, behind its gate, may hand out. Traps: (a) the visit
  cap exempts a read in a `Set` at its own write position but counts one in a `Set_local`, so the
  scan plus the fused nests reading one node materialize it -- the dQ, dK and dV nests read `e`,
  `n` and the scores' reduction, one counted visit each; (b) a symbol bound by two sibling loops makes the routine
  uncacheable (`analysis_digest`), so mint one per loop; (c) Base's `Float.max_value` is infinity
  (`max_finite_value` is not): the forward's f64 floor was `-inf` until the f64 test here ran.
- **`Online_softmax`'s fourth shape is the single-pass block fold** (gh-ocannl-1003, key
  `online_softmax_block`; `Online_softmax_fold.find_fold`): one scan per row over key blocks, the block's scores and
  the row's output numerator in minted tiles the body updates in place. Traps: (a) it cannot sit
  where the two-pass scan does -- the lowering computes `V` after the softmax chain -- so it goes at
  the value pass, and the elementwise definitions between the max and the value pass that read the
  row state (shifted scores, exponentials, probabilities) ran after the max against its FINAL `m`:
  they move behind the fold when anything later reads them (the training step's backward), or go;
  (b) a definition chain the member stops reading is not dead to the optimizer when the recompute
  cap keeps one of its nodes -- the score reduction stays a stored `[seq, seq]` buffer (found at
  head width 32) unless the member removes the chain; (c) `unfold`'s positions include constant
  fills lowered at the top of the routine, so "every input is final from its composed read on"
  must use each input's own first read, not the earliest position the unfold visited (a first
  draft declined every attention); (d) keep the tiles per row and write them whole ahead of the
  scan, inside the row loop: that is what cc's pool-parallel `Grid` can privatize (its first-access
  rule wants a standalone covering write), and it keeps the row loop on the GPU annotator's
  single-child chain.
- **`Winograd` is the tier's conv member** (gh-ocannl-505, key `winograd_conv`): a 3x3 stride-1
  f32 conv nest becomes a stored kernel transform and one tile nest, which takes each 2x2 output
  tile from the input transform through the contraction to the inverse transform, plus direct-form
  remainder strips for odd extents. Nothing transformed outlives its tile (gh-ocannl-1548). The tile
  nest has two loop orders, because the annotators parallelize only loops that index every
  materialized write plainly, and `d` is written at `2 t + r`: hosts take `Tile_scratch`
  (`[16, channels]` arrays, private to a pool chunk of the batch loop), devices take `Registers`
  (`oc` outside the tile loops, the input transform recomputed per output channel in scalars).
  Traps: (a) the tier
  cannot call `Autotune.detect_conv` -- `autotune` is a library above `ir` -- so the member has its
  own strict predicate, and `test/operations/winograd_conv` pins the two to agree on eligible sites;
  (b) the predicate must prove separability (each output and window symbol only at its designated
  axes), since an extra input axis reading the window symbol leaves the tile transform an unbound
  index; (c) memoize minted buffers by the whole matched site (nodes, index maps, loop domains),
  never by the nodes alone, or two statements over the same nodes share a mis-shaped buffer; (d)
  the contraction is one statement among several in its nest, so `detect_matmul` does not see it:
  neither the search nor the CUDA/HIP untuned seeding has a sketch for it; (e) on bounded small-integer inputs
  the two forms agree BITWISE (every coefficient is dyadic and every partial sum representable),
  so the parity leg needs no tolerance to argue about; bound the fixture's magnitudes in the test;
  (f) the scratch is zeroed ahead of the input transform although every cell is then written: the
  sixteen per-position writes cover it only together, and `Parallel_grid` privatizes a local only
  behind a single covering write, so without the zeroing cc runs the nest serially; (g) without a
  batch loop of two or more iterations the host nest is serial.
  **The data gradient stays direct, by measurement**: a rewrite of its scatter as the
  flipped-kernel gather (guarded zero-extended reads, original-scatter remainder boxes) was
  implemented and measured in lukstafi/ocannl-staging#1639 and reverted -- untuned `cifar_resnet`
  under `approximate`: cc step 1.20x slower, Metal step 0.93x but compile 1.59x, peak memory +57%
  on both (ahrefs/ocannl#1548, comments 6590711673 and 6591387951). A retry was conditional on the
  one-tile forward form beating the direct one on both cc and Metal, and it does not. Untuned
  `cifar_resnet`, batch 64, `approximate`, 8 paired rounds, measured at
  `4a6f11272efdc06a81b06adc2b8025e81f4aec80` against its base
  `92ab9e79d0639231a4cfd0e3d67a3be78afe6796`: on rog-nv-linux (cc, AVX2) the step is 0.75x the
  stored form's and level with direct (0.995x, inside an identical pair's spread); on mac-studio
  (Metal, Apple M4 Max) it is level with the stored form (1.001x) and 1.04x direct; peak memory is
  direct's plus 0.5 MB on both, where storing `V` and `M` added 132 MB. staging#1639's diff holds the recognizer,
  the remainder-box geometry and the error-bound test.
- **`Prefix_scan` is the tier's triangular-mask member** (gh-ocannl-1758, key `prefix_scan`): a
  reduction whose operand is a 0/1 (or `where`-selected, or log-) mask along one axis times a
  payload that ignores the output position becomes one `Scan_loop` per row; the cumsum's backward
  is the same shape with the roles exchanged (a `Backward` scan). Traps: (a) the selector is
  stored, not inline -- puzzle 7's mask is a chain of range, broadcast, comparison and `not` nests
  -- so the member proves the triangle by evaluating the chain symbolically, as an affine form in
  the reduced and output symbols or a function of their difference, and then checks that function
  over the whole difference range: O(n), and exact only while every intermediate integer is
  representable in every precision the chain passes through (an f16 range declines past 2048);
  (b) a `%op` literal `0.` is a node lowered as `Zero_out`, not a nest, so a recognizer that reads
  constants through definitions must take that statement too (the `where`-selected sum and the
  tropical log-mask hid behind it); (c) carried-state nodes are memoized by the matched site
  (target, ordinal of the scans into it, precision), never by the target alone, and in a
  namespace of their own -- `Online_softmax`'s `rewrite` namespace numbers its nodes from its own
  counter, so a second module minting there would collide identifiers; (d) it must run before
  `Fp_algebra`, whose contraction turns `y + v * mask` into an FMA it does not read
  (`runtest-prefix_scan_fp_licences`); (e) over one cell the triangle is a constant, which the
  member reads as a payload factor, so a singleton extent is left alone. The mask's definitions
  are not removed: the virtualizer drops the unread chain, and `test/operations/prefix_scan` pins
  that no `[n, n]` node is written after the rewrite. Do not delete unfolded `P` definitions inside
  `Prefix_scan.rewrite` itself: it has no `optimize_ctx`, so local deletion breaks split
  forward/backward deferral (`Train.forward_once` + `Train.update_once`) and inherited computations
  reading `P` (gh-ocannl-2959). (f) The cummax backward (gh-ocannl-1858) is a
  multi-nest pattern -- `einmax1`'s gate `C = (Y = P)`, its product `A = 0 + where(C, g, 0)`, the
  `where`'s reduction into the target -- recognized at the target's nest by node identity and an
  index substitution into the forward's coordinates, never by labels; it is O(n) because the
  prefix extremum is monotone, so the gated outputs are a run of equal extrema, and its tie rule
  (duplication) is kept by gating on the first selecting output. The gradient operand must be a
  plain read from a node stored at `A`'s precision. `gg_wide_grad` annotates the read at f16 to
  reach the storage check and keeps the f16 product materialized so the composed form rounds its
  f32 input before the reduction. `gg_computed_grad` multiplies an f16 source with an f16 operand
  annotation and materializes the product to expose the rounding that a scan would skip. The
  tropical `@^+` gate stays composed because it has no `where` filter. An output at `-inf` gates
  rejected positions. (g) An unpadded mask with no writer in the routine is read from its
  `Host_inits` data only under `Tn.known_host_constant`. Both `ndarray` literals and default
  `Operation.init` values qualify (gh-ocannl-2283). An opt-out (`~mutable_:true`) allows later
  writes, so the registered data cannot prove the mask. A padded init still carries the constant
  declaration and builds its host buffer with the inferred margins. Prefix scan, link-time init
  elision, and hoisted packing require an unpadded source.
  (h) The exclusive step's guard matters only to hand-built IR: user-level lowering never relies on
  the mask alone to keep a payload in range (gh-ocannl-2312). Shape inference sizes every read over
  its whole iteration domain without looking at the mask's values: an unwindowed `1*i+1` is refused,
  a padded window's read is in its buffer or under `clamp_conds`' index guard (shape-inference.md),
  which never blends, and `^` slices and valid windows shrink the range. So a stored mask cc blends
  licenses no read (probed on cc; Metal's short-circuiting `?:` gave value parity only).

## Local scopes and routine logging

- The local-binder exit gate checks lexical visibility for `Declare_local` and scan-carried
  locals (gh-ocannl-2050), with whole scope-id identity. A binder serves an access when three
  ancestry lists of the binder are suffixes of the access's: the gate's own block ids (pushed by
  every statement that renders braces; scalar definitions share their containing statement's
  block, so sibling definitions can read each other's locals), `Access_fold`'s loop binders
  (compared by symbol), and its guard list, compared by PHYSICAL tail, since one `If` conses its
  cond onto the shared tail and two guards testing the same scalar must still differ. Equal depth is
  not ancestry: a scan's inits and a guard's cond sit outside the body their own loops or guards
  resemble. A declaration inside a loop or guard therefore cannot serve a read or write after it
  or in a sibling block. It must also come first in the walk (gh-ocannl-2100): C declares a
  `Declare_local` where it stands, so an access ahead of it in the same block is an undeclared
  identifier. `C_syntax.compile_proc` runs the gate twice: on the caller's tree in operand order,
  where hoisted definitions render ahead of their statement wherever the walk meets them, so a
  declaration inside a `Local_scope` body that does not enclose the access is not ordered; and,
  after `collapse_exact_scopes`, on the tree that renders, under the backend's `Emitted` order
  (gh-ocannl-2213), where precedence is plain walk order across hoisted definitions too and a
  conditional definition's body is the block of its group's `if`. The second run is on the
  collapsed tree because a single-assignment scope renders as an expression where it stands, and
  ordering its pre-collapse definition refused code that compiles. `Local_scope` binders
  themselves are held to containment only, on that second run (gh-ocannl-2258: every scope body
  enclosing the definition encloses the access; gh-ocannl-2743: so does the block of the statement
  rendering it, so a sibling statement cannot read it, while an `If`'s body can read its
  condition's), never to order, because
  `C_syntax.pp_local_defs` orders them. A binder's diagnostic names every enclosing body,
  innermost first ("in a guard body inside a loop body"), reconstructed from the gate's own stack
  of loop, scan and guard statements filtered to the ones whose body `Access_fold`'s context says
  encloses it. This is still no definite-initialization check. `local_binder_gate` pins refusals
  and executed in-scope accesses;
  `local_scope_sibling_reads` protects the hoisted-definition ordering boundary.

- Routine logging traces every `Local_scope` definition a statement renders, wherever the scope
  is nested: a `Set_local`'s value (gh-ocannl-2065), a `Set`, `Set_dynamic` or `Set_from_vec`
  value, a dynamic index, an `If` condition (gh-ocannl-2111). `C_syntax` gates scope logging on
  `Utils.debug_log_from_routines ()` alone, with no per-call-site switch, so a new
  `pp_scalar` call site logs its scopes too. Renderings that drop or refuse local definitions
  (`debug_float`'s display re-render, the vector paths' uniform operands) discard the logged
  text, and the SIMD/warp paths decline under logging. Such
  definitions need zero initialization in logged runs because the trace reads the old local
  before the assignment. `routine_log_nested_scopes` executes one nested definition under each
  arm and claims its trace on every backend; `micrograd_demo_logging` pins the nested gradient
  assignments in its per-backend log goldens.
- The serial-reduction localization still declines under routine logging, re-justified by
  gh-ocannl-2111: it no longer silences the trace, but it would move each step's line from the
  node's cell (`tn[off]{=old} = new`, under the source assignment's `debug` text) to a
  codegen-minted scope local, naming the cell only at the closing store. The decline is
  `Low_level.decide_accum_width`'s `Skip_debug_logging`, shared with `Schedule.Privatize` and the
  unroll mint, so logged candidates all stay per-step.

- `Scope_order` condition equality normalizes heterogeneous operand annotations through the
  backend oracle's `comp_prec`, in both `derived_plan` and the renderer's consistency comparison
  (gh-ocannl-2241). Projections compare only the kept operand at the enclosing evaluation precision,
  selected by `Ops.binop_conditionality`, matching `Access_fold`'s discarded-operand policy.
  `Round_read` retains its exact target; float constants retain their sign bits, and gate operand
  precision and `unconverted` remain part of the key. `where_arm_scopes` compiles mixed spellings
  beside identical-spelling twins and compares fresh main logic; changing a kept operand or a
  rendered precision must still change both text and keys. These hand-built cases are premises
  for the broader Where/scope generator (gh-ocannl-2250), not a claim that structural equality
  recognizes every possible pair of identical rendered expressions.
