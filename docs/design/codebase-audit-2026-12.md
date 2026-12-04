# Codebase audit, December 2026

A read-only audit of the OCANNL library sources, written to plan a refactoring arc in the quiet
window after milestone v1.2.1. It is a planning document, not a design record in the sense of
[README.md](README.md): no code cites it, and it describes the tree at `c240f2fd8` (2026-12-03)
only. Nothing was changed, built or filed to produce it; section 9 says how it was produced and
what "verified" means here.

Finding IDs carry a module prefix (LL `low_level`, SCH `schedule`, AT autotune and sketch
families, CS `c_syntax`, ROW and SHP the shape solver, BE backends, CTX the lifting tier, RW
assignments and the rewrite tier, CM cost model and caches, FND foundation modules, TNS `tensor/`,
LIB `lib/`, TS `test/support`, TL `tools/`). A `-D` infix marks a suspected defect, which is not a
refactoring finding. Every finding has a class:

- **(a)** mechanical and behaviour-preserving: safe now, with the existing goldens and scans as the
  oracle. Sizes: S under about 200 changed lines, M up to about 800, L more.
- **(b)** waits for, or lands with, a decision: ahrefs/ocannl#1000 (the pipeline cannot loop),
  #1463 (legality judged in several places), #852 (the re-layering move), or "own" when the
  decision is a smaller one that is none of those three.
- **(c)** not worth doing.

## 1. Summary

The sources are in better shape than their size suggests, and no part needs a rewrite. The six
large modules are each a sequence of subsystems laid end to end in dependency order, with almost
no recursion or mutable state crossing between subsystems, so every one of them can be cut by
moves alone. What is wrong is packaging, not logic:

1. **Size hides in closures, not in files.** The largest definitions are single functions whose
   phases are sequential but share state through captured `ref`s: `Autotune.tune_in_stream_scope`
   (4,528 lines, AT-3..AT-6), `Ppx_cd.translate` (1,513, TNS-4..6), `Low_level.virtual_llc` (1,334,
   LL-5), `Assignments.to_low_level` (1,237, RW-1), `Train.tune_placements` (1,185, LIB-2),
   `Sketch_families.matmul_flavor_tree` (1,152, AT-9), `Schedule.apply_stage` (1,064) and
   `apply_privatize` (962, SCH-3), `serialize_workgroup_barriers` (975, LL-13). Each decomposes the
   same way: lift what captures nothing, then pass an explicit environment record.
2. **Facts are stated more than once.** About 3,000 lines are interface text written in both the
   `.ml` and the `.mli` or in two interfaces (CS-1, AT-23, AT-24, LL-4, RW-13); `hip_backend.ml` is
   53% line-identical to `cuda_backend.ml` after renaming (BE-1..BE-5) and the two builtin tables
   share 582 lines (BE-6); the read-only IR fold `Low_level.Access_fold` has no user in
   `schedule.ml` or `c_syntax.ml`, which hand-write 22 and 13 walks (SCH-6, CS-13), beside about 60
   in `low_level.ml` itself (LL-18); index substitution and affine-range arithmetic have no owner
   (LL-22, RW-6, RW-7).
3. **Passes hide inside other passes.** Printing writes state (LL-26, RW-3), a stage re-runs
   earlier stages (ROW-10), transforms simplify, partition or place as a side effect (SCH-17..21),
   one function serves two modes behind a flag (SHP-2, AT-6, CTX-10). The mechanical ones are class
   (a); the rest are the concrete inventory #1000 needs.
4. **Comments are mostly sound but carry provenance.** Roughly a tenth to a quarter of issue
   references narrate history or review rounds; most of the rest are tags on correct present-tense
   sentences. The mechanical defect is displaced doc comments: about 70 blocks are attached to the
   wrong definition after later insertions.
5. **Reading turned up suspected defects** that matter more than any refactoring: 45 are listed,
   among them a confirmed one-token bug in a public operator (TNS-D1) and a fold in the shape solver
   that discards its accumulator (ROW-D1, confirmed by reading). None was reproduced.

Counts: 13 sections, 358 classified findings (276 class (a), 68 class (b), 14 class (c)) and 45
suspected defects; section 5 has every one. The dozen largest class (a) items remove
about 6,000 lines by the readers' estimates; the arc's main effect is structural, not a line count.

The proposed order (section 6) is: fix and confirm defects; delete dead surface; give shared
helpers one owner; state interfaces once; make hidden writes explicit; hoist and decompose in
place; and only then split files, one module family per PR, because every split has to re-point
path-keyed scans and goldens (section 3.8). CUDA/HIP sharing comes last because its oracle needs
the GPU boxes.

## 2. How the size signals hold up

The audit was commissioned on size signals alone. Read against the code:

| signal | finding |
|---|---|
| `low_level.ml` grew from 2,043 to 18,357 lines | About twenty subsystems in one file, already in a layered order: a move-only split needs four small pre-moves and one parameter deletion (LL-1..LL-3). Only seven definitions exceed 400 lines. |
| largest definitions `virtual_llc` 1,354, `apply_stage` 1,096, `apply_privatize` 1,005, `serialize_workgroup_barriers` 974 | The scan read column-0 definitions only. Nested in functors or modules and larger: `tune_in_stream_scope` 4,528 (with a 2,380-line local closure over 84 refs), `Ppx_cd.translate` 1,513, `Assignments.to_low_level` 1,237, `Train.tune_placements` 1,185, `matmul_flavor_tree` 1,152; and one `let rec` chain of 30 members spanning 3,455 lines in `c_syntax.ml` (CS-7). |
| `schedule.ml` 11,111 lines | Half right: the first half holds two 1,000-line closures; the second half (5539-11111) has no definition over 300 lines and is one module by accretion (SCH-1). |
| `autotune.ml` 13,582 lines | The 7,300 lines before the functor are about 175 small definitions in dependency order. The functor `Make` is where the size is, and about 35% of it never reaches its driver argument (AT-2). |
| `c_syntax.ml` 11,733 lines | The functor never branches on backend identity and exports 11 values. 972 lines are duplicated with the `.mli`; 85 of about 149 functor definitions ahead of the printer do not use the functor argument (CS-1, CS-4). |
| 23 of 98 modules have no `.mli` | Most are module-type files, generated identifier tables, builtin text and `select` stubs. Three matter: `tnode.ml`, `ndarray.ml` (FND-15, FND-16) and the test library `verdict.ml` (TS-11). `nn_blocks.ml` and `operation.ml` are without one by recorded decision. |
| about 6,270 issue references in library sources | Mostly provenance tags on sentences that are true now. In `low_level.mli`, `schedule.mli` and `c_syntax.mli`, of 410 references none points at an open issue, 16 are pointers a reader needs, 43 narrate history or use an issue number as a name, 351 are tags. A blanket tag-removal pass is not worth its diff; narration and review-round citations are (section 3.7). |
| 194 config keys | 203. None is unread and none is read only by tests. 19 are named by nothing outside the library (15 of them ppx_minidebug pass-throughs); one registered setting, `enable_device_only`, is write-only (LL-36). |
| `test/` 390k lines, `test/support` 57k | Helper duplication is not the problem: one Dune reader, one scope model, one corpus walker, no hand-written OCaml lexer; sharing the rest removes about 1%. The size is about 35 independent scan models. |
| `tools/` 75k lines, 95 shell scripts | 22 files are sourced libraries and every harness uses one framework; a clone detector finds under 200 duplicated lines. The real problem: about 10,500 lines of Perl and Python embedded in heredocs that nothing syntax-checks, and `affected-tests.sh` is 5,386 lines of Perl restating readers the OCaml side owns (TL-1, TL-2). |
| `shape.ml` more than half comment | An artefact of a `(*` inside a string literal at `shape.ml:3190`. String-aware: 13.4% (`row.ml` 17.0%). |

Modules that are large for essential reasons and should be left as they are: `cost_model.ml` (one
model in three deliberate layers, no superseded estimator), `affine.ml`, `interval.ml`,
`schedule_cache.ml`, `cuda_mma.ml`, `kernel_code_cache.ml`, `schedule_space.ml`, the predicate
layer of `sketch_families.ml`, the rule and refusal bodies of `context.ml`, the configuration
registry in `utils.ml`, `operation.ml`, and the ordered case analyses of the shape solver. Each
section ends with a "Leave alone" list.

One more signal the size scan could not give: the interfaces are test-facing. By hand-checked
census, exports with no user in another library module are 58 of 248 in `low_level.mli`, 37 of 96
in `schedule.mli`, 114 of 163 in `c_syntax.mli` and 205 of 234 in `autotune.mli` (138 of those
test-only). `dead_export_scan` covers only modules without an `.mli`, so none of this is enforced;
#1833 is the open issue for it.

## 3. Cross-cutting findings

These recur across sections; each names the findings that carry it.

### 3.1 One decomposition pattern for the oversized definitions

Every definition over about 600 lines is a closure whose phases run in sequence and communicate
through captured refs. None is tied by recursion. The same three steps apply: (1) lift the local
functions that capture nothing; (2) introduce a record for the read-only environment and one for
the mutable state, so the remaining phases become top-level functions; (3) only then move code
between files. Carriers: AT-3..AT-6, AT-8, AT-9, LL-5, LL-8, LL-11, LL-13, RW-1, SCH-3, SCH-26..29,
CS-7..CS-9, TNS-4..7, TNS-14, LIB-2, ROW-2, ROW-5..9, SHP-1, SHP-3, BE-18. Two closures in
`test/support` (3,161 and 3,533 lines, TS-15) are the exception: a split there needs a state
record for no reader gain, class (c).

Traps the sections record: emitted names are numbered by the call order of `Indexing.get_symbol ()`
and `fresh_tile_id ()` (SCH-3, SCH-8); `provenance_tag_inventory` refuses a rejection code minted
in two functions (LL-8); each hoisted solver function needs its own `let%debug` to keep the trace
shape that `tools/row-trace-compact.py` keys on (ROW-9).

### 3.2 Read-only IR walks have no shared fold

`Low_level.Access_fold` exists and is exported, and `map_stmt_children` / `map_scalar_children` own
structural rewriting, but read-only analyses are hand-written: about 123 read-only matches in
`low_level.ml` of which about 60 are candidates (LL-18), 22 in `schedule.ml` (SCH-6), 13 in
`c_syntax.ml` (CS-13), four in `cost_model.ml` and one in `kernel_outline.ml` (CM-19), and a second
fold-with-hooks in `test/support/ll_test.ml` (TS-9). #2572 covers rewriters only. One `iter`/`fold`
twin of `map_stmt_children` serves them; the existing child maps first need a fixed left-to-right
evaluation order and an export (LL-19). Precision-aware walks (21 sites, LL-21) need the fold's
context extended and wait for #1000. Exhaustive hand matches that exist so a new constructor
forces a decision stay.

### 3.3 Index algebra has no owner

Substituting symbols into an `axis_index` has five implementations plus four inside
`serialize_workgroup_barriers`; the integer range of an affine form is folded seven times; term
decomposition has three spellings (LL-22, RW-6, RW-7). The three helper copies #2573 names are no
longer copies: `Schedule`'s `index_total` differs from `Low_level.index_comparisons_total` on five
points, three of which change results, so that merge now needs a decision per point (SCH-4), and
more verbatim copies of the same kind exist (SCH-5). `Indexing` is the natural owner.

### 3.4 Interfaces and docs stated twice

- `c_syntax.ml:1043-1611` and `c_syntax.mli:532-1100` are the same 569 lines (empty diff); 972
  pre-functor lines recur in the `.mli` (CS-1).
- `autotune.mli` restates 65 of the 67 items of `sketch_families.mli` by hand, about 670 lines,
  with docs that have diverged (AT-23); about 510 lines of types and the `Driver` signature are in
  both `autotune.ml` and `autotune.mli` (AT-24).
- 222 lines of type declarations and docs are in both `low_level.ml` and `low_level.mli`, and the
  `.ml` copy of `traced_array`'s docs is the stale one (LL-4).
- About 110 doc lines are verbatim in `affine.ml` and `affine.mli` (RW-13); `entry` field docs in
  `schedule_cache` (CM-11); `.ml` section docs that restate `schedule.mli` (SCH-16).

The mechanisms are already used in the tree: an interface-only module without an `.mli`
(`backend_intf.ml`), `include module type of`, and one doc per item in the `.mli`.

### 3.5 Code inside a functor that does not use its argument

`C_syntax (B)`: 84-85 of about 149 definitions ahead of the printer (about 1,280 lines) never reach
`B` (CS-4). `Autotune.Make (D)`: 104 of 6,226 lines carry a `D.` token and about 35% never reach
it transitively (AT-2). `Raise_backend`: about 330 lines of planners reach the device only through
three facts (CTX-8). The agent note already states the rule ("put a definition inside `Make` only
when it calls `D`"). A related packaging problem: `C_syntax_config.procs` is the compile unit, not
dialect, so the functor is re-applied per compile and `procs = [||]` is fabricated 19 times to ask
dialect-only questions (CS-10, an own decision).

### 3.6 Hidden passes and flags that do two jobs

The maintainer's stated preference is explicit stages. The audit found these, by class:

- Class (a), mechanical: `Low_level.to_doc` is the only writer of the `debug` text routine logs
  print, and runs only when `.ll` files are requested (LL-26); `instantiate_computations` commits a
  placement though documented as the pure half (LL-7); `validate_parallel_classified` turns any
  `Invalid_argument` beneath it into a schedule decline (LL-27); `Assignments.to_low_level` runs
  `mark_aliases`, so `Tensor.to_doc ~with_low_level` mutates alias marks while printing (RW-3);
  `rng_scope_ids` fills three sibling tables as a side effect (CS-14); `~defer` selects between two
  report orderings at six sites (AT-6); `Context.run ?timing` skips two checks (CTX-10);
  `fission_segmented ?replay` (SCH-22); `Config_key_scan.structure_of` applies a config-specific
  rewrite that 41 unrelated scan call sites inherit (TS-2).
- Class (b), #1000: the capture and emit walks of `virtual_llc` (LL-6); `cleanup_virtual_llc`
  committing and rewriting in one order-dependent walk (LL-12); folding and constant closing as one
  `simplify_llc` call (LL-10); `simplify_llc` inside `apply_fuse_epilogue`, a Partition inside
  Tensorize's contraction, placement inside `Fuse_epilogue ~shared`, `apply_typed`'s five-step
  finalization, `packetize_scatter` behind a flag (SCH-17..21); IR rewrites inside the printer
  (CS-21); the rewrite tier predicting later phases' decisions (RW-11); the recompute pricer
  installed by a module initializer, so candidate order depends on what the executable links
  (CM-10); a raising transform used to stop a compile after lowering (AT-20).
- Class (b), own decisions in the solver: `solve_inequalities ~stage:Stage7` re-runs itself at
  three earlier stages (ROW-10); `get_inequalities ?projection_sizing` serves registration and
  projection derivation, with registration effects running in both modes (SHP-2).
- Class (b), #852: `Backend.compile`'s `?prelowered`, `?reuse`, `?retain` and `~probe` are all
  skipped-stage flags (CTX-2).

### 3.7 Comments

Per module, the share of issue references that are load-bearing ranges from about 25% (tensor.ml,
where the rest is tag repetition) to about 85% (c_syntax.ml pre-functor), and narration proper is
10-25% almost everywhere. Three things are worth doing, in this order of value:

1. Re-attach displaced doc comments and fix stale names (about 70 displaced blocks and about 40
   names of symbols that no longer exist): LL-34, SCH-39, CS-24, AT-30, BE-32, CTX-16, FND-25,
   SHP-10, TNS-17, TNS-19. Cheap, checkable by grep and by odoc.
2. Rewrite history sentences and delete review-round citations ("Codex P2 on PR #N", "review round
   6"): about 30 markers in `low_level.ml`, 52 in the tuner files, 20 in the backends, 9 in
   `schedule_cache.ml`, 267 lines in `test/support`. Failure stories move to the agent notes, which
   already own several of them (AT-31, ROW-20). LL-28, AT-30, BE-33, CTX-17, CM-11, FND-24, ROW-20,
   SCH-41, TS-13, TL-12, LIB-6.
3. Move interface essays that are rationale or measurement, not specification, to the agent notes
   with a pointer (the `Stage` constructor carries a 177-line comment while its nine fields carry
   none, SCH-41; `time_routine`'s 116-line doc, AT-31).

Stripping bare `(gh-ocannl-N)` tags from correct sentences is class (c) as a dedicated pass: about
a thousand touched lines per large file for no change in meaning. They go where a doc is merged
anyway.

### 3.8 The true cost of a move-only split: path-keyed scans and goldens

Every split has to re-point checks that key on a source path or on "the function that contains
this". The sections list them with line numbers; the recurring ones are:

- `test/operations/provenance_tag_inventory.expected` and `provenance_tag_inventory.ml` (phases
  keyed by path and enclosing function): `low_level`, `schedule`, `c_syntax`, `assignments`.
- `schedule_refusal_scan`'s (file, bound, alternative) triples in `test/operations/dune`: each new
  file of a transform needs a triple or silently leaves the scan (SCH-1, SCH-2, AT-10).
- `render_decline_inventory.ml` (`renderer_file = "c_syntax.ml"`, `oracle_file = "schedule.ml"`).
- `limits_field_classes.ml` (a name-based call graph over `autotune.ml`'s top-level bindings).
- `mutation_serial_scan`: its corpus is hard-coded to `tensor/{row,shape,tensor}.ml`, so
  module-level state that moves out of those files loses the check silently (ROW-1, TNS-2).
- `codegen_stage_modules.ml`, `digest_completeness`, `cache_key_agreement.ml`, `env_var_deps`
  (per-file `OCANNL_LOG_LEVEL_*` gates), `ll_test_ratchet.ml`, `label_dispatch_scan.ml`,
  `cache_dir_scan.ml`, `dead_export_scan` (censuses any new module without an `.mli`).
- The generator `gen_config_keys/generate_eager_config_keys.exe` reads `utils.ml` alone; moving an
  eagerly-read key group out of `utils.ml` without extending it changes what `state_config`
  refuses (FND-1, FND-3).
- `arrayjit/vendor_stubs/*/typecheck/dune` copies gated backend modules for `@check` (BE-19..20).
- The explicit `modules` lists in `arrayjit/lib/dune` and `tensor/dune`.

Consequences for the plan: hoist and decompose inside a file first (no scan changes); split files
one family per PR with the scans re-pointed in the same commit; keep each original module as a
facade (`include`) so that no `Low_level.x`, `Sched.x` or `Autotune.x` call site in about 240 test
files changes.

### 3.9 Dead surface

Verified-dead items are small and many; the sections list each with its grep. The ones with
consequences beyond their own lines:

- `enable_device_only` (LL-36 = FND-23 = LIB-8): never read, yet registered, documented, classified
  `Code_borne` (so it enters the schedule cache's identity while changing no code) and exposed as
  `Train.CDSL.enable_all_debugs ?hosted_only`, which therefore does nothing.
- `Tensor.print ?force` is ignored by the printers while 15 call sites and the recipe in AGENTS.md
  pass it (TNS-16).
- `Autotune.Driver.sync` is the one driver member never called (AT-26); `Backend.get_debug_info`
  has seven definitions and no caller (CTX-15); `Slab_alloc.alloc_pool`'s `?mode` and `~alignment`
  are ignored by all five implementations and two tests pin only the ignoring (BE-26).
- `Compile_driver.drive` / `compile` / `compile_batch` have no production caller; all four backends
  re-derive the artifact name its comment says it owns (BE-4, CS-22).
- `Low_level.Staged_compilation` has no producer in the library and about 150 handling sites
  (LL-37, an own decision).
- About 215 lines of procedural matchers in `sketch_families.ml` run only under
  `legality_crosscheck`, which one test sets (AT-34, FND-22; #1463).
- `no_device_backend_missing.ml` is named only by a dune module list (CTX-15, BE-34).

### 3.10 User-facing failures have no single shape

A malformed configuration value surfaces as `Invalid_config_value`, `Invalid_argument`, a bare
`Failure "Int.of_string"`, `User_error`, a silent fallback to the default (CS-D1), or a silently
disabled check (FND-D3), depending on the key (FND-17, AT-D2, BE-29, CTX-21, TNS-20). Refusals a
schedule can reach are untyped `invalid_arg` at 13 sites in `try_warp_reduce`, four in
`serialize_workgroup_barriers` and ten under `validate_parallel` (CS-20, LL-31, LL-27). One
decision ("every user setting mistake raises X") turns five own-decision findings into mechanical
ones.

### 3.11 Numeric bounds that are not hardware limits

AGENTS.md rules out limits that do not correspond to hardware. Found: `unfold ~depth:8` at three
sites and two sibling depth caps in the rewrite tier (RW-D1); `max_closing_attempts = 32`,
`depth > 4` and `depth > 16` in the solver (ROW-18, ROW-D9); `max_unroll_copies = 4096` (SCH-36);
nine unnamed numeric gates in `packetize_scatter` (SCH-37); a 100 MB header cap in
`Persistence.read_header` (LIB-D1); `Register_tile.check`'s budget, which declines tiles whose
resident floor fits the register file (CM-D1). Each needs a decision, because removing or deriving
it changes which programs are accepted or which candidates are searched.

## 4. Per-module findings

One section per module family, in the priority order of the commission. Each section opens with a
verdict, then gives the seams a move-only split can follow, the oversized definitions and their
cuts, duplication, hidden passes, interface hygiene, comments, dead code, suspected defects, what
to leave alone, and the corrections its editor made to the readers' reports after checking them
against the source. Line numbers are at `c240f2fd8`; paths without a directory are under
`arrayjit/lib/`.

### arrayjit/lib/low_level.ml and low_level.mli

`low_level.ml` (18,357 lines; about 27% comment) is the IR type, its traversal toolkit and every
backend-independent pass over it: analysis, virtualization (inlining), interval analysis,
simplification, CSE, placement decision, well-formedness gates, the optimizer spine, the `.ll`
printers and one render-tier lowering. The size signal is half right. Per function the file is
mostly sound: only seven definitions exceed 400 lines, and the large exhaustive matches
(`Access_fold`, `Canonical_render`, `simplify_llc.loop_scalar`, `interval_of_uncached`) are large
because the IR is. Per file it is not: it is about twenty subsystems laid end to end in definition
order, and an editor's name-reference check (below) finds the order already layered, so a move-only
split behind a `Low_level` facade needs only four small pre-moves (LL-2) and one parameter deletion
(LL-3). Two definitions are not essential in size: `virtual_llc` (1,334 lines, closures standing in
for a record) and `serialize_workgroup_barriers` (975 lines, five forward-only steps, in the wrong
tier). The most valuable change is the layered split (LL-1). Leave alone: `Access_fold`,
`Canonical_render`, `affine_relations`, the `simplify_llc` arms and the `Non_virtual "NN:slug"`
raise shape, which `provenance_tag_inventory` reads. The interface (2,599 lines) is a real seal: 190
of its 248 exports have library users; its doc comments run 2.2 lines per signature line.

#### Seams

Rows are in a dependency order that a split can follow (each row needs only rows above it, after
LL-2 and LL-3). Module names are placeholders; `low_level.ml` becomes the facade (`include`s plus
the spine) and keeps `low_level.mli`, so no `Low_level.x` call site changes.

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| core IR and traversal helpers | 1-736, 1012-1650, 1751-1811 | types, `Scope_id`, `Access_fold`, `classify_statement`, `map_*_children`, `fold_statement_positions`, scalar typing and `walk_scalar_operands`, `virtualize_settings`, `optimize_ctx`/`traced_array`/`optimized`, symbol-mention predicates | Tnode, Indexing, Ops, Affine | `ll_ir.ml` (no .mli) | LL-1 (a) |
| canonical render | 737-1011 | `Canonical_render` (already a module) | core | own file | LL-1 (a) |
| lowering loop builders | 15259-15275, 17085-17221 | `loop_over_dims`, `unroll_dims`, `loop_over_padding_region` | core | with core; the two Assignments-only builders could go to assignments.ml | LL-1 (a) |
| printers | 16643-17076 | `to_doc`, `to_doc_cstyle`, `get_ident_within_code`, `function_header_doc` | core; `open Indexing.Doc_helpers` at column 0 (16645) leaks to EOF | `ll_print.ml` | LL-1 (a) |
| interval analysis | 6729-7422 | `substitute_float`, `ienv*`, `interval_of`, `index_comparisons_total`, `where_condition_decided`, `live_view`, `elide_unevaluated_operands` | core only (verified) | `ll_interval.ml` | LL-3 (a) |
| tracing and analysis | 1651-1750, 1812-2801, 3312-3669, 3767-3812, 4939-5008, 9160-9338, 10465-10617 | structural facts, `trace_node_facts`, fan-in read charge, rejection builders, `alpha_comparators`, affine extraction, `iter_buffer_accesses`, barrier/if/accumulation predicates | core | `ll_analysis.ml` | LL-1 (a) |
| inlining | 2802-3311, 3670-3766, 3813-4938, 5009-6728 | `check_and_store_virtual`, `instantiate_computations`, `inline_computation`, `replay_*`, `virtual_llc`, coverage validator, `cleanup_virtual_llc` | core, analysis; interval only through two injected callbacks (LL-3) | `ll_inline.ml` | LL-1 (a) |
| simplification | 7423-8470 | `Fp_licence`, `fp_algebra_step`, precision helpers (7590-7720), `integer_scope_exact`, `simplify_llc` | core, interval, analysis | `ll_simplify.ml` | LL-1 (a) |
| `Scope_order` | 8755-9159 | `local_reads`, `Scope_order` | core | own file | LL-1 (a) |
| validation gates | 9339-10113, 14533-14805, 16104-16556 | scope purity, unbound-local, guarded-read, operand-precision, lane-bounds, scan, loop-binder, slice-alias checkers | core, interval, analysis, simplify (`rendered_store_prec`), Scope_order | `ll_gates.ml` | LL-1 (a) |
| CSE and hoist | 8471-8754, 10318-10464 | `eliminate_common_subexpressions`, `hoist_cross_statement_cse` | analysis, interval, gates (`scope_purity_violation_scalar`, 10407) | `ll_cse.ml` | LL-1 (a) |
| hardware-axis analyses | 10114-10317 | `launch_dims`, `hardware_axes`, `hardware_depth`, `grid_fold` | core | own file | LL-1 (a) |
| accumulation recognizers and peel | 10956-11294, 11434-11788 | `accum_update_parts`, `peel_accum_nest`, `decide_accum_width` | core, interval, analysis | `ll_accum.ml` | LL-1 (a) |
| thread separation, collectives, `validate_parallel` | 11295-11433, 11789-12293 | `unseparated_thread_write`, `workgroup_reduce_sites`, `inserted_collectives`, `validate_parallel(_classified)` | hw-axes, accum, interval | `ll_parallel.ml` | LL-1 (a); rules LL-23 (b) |
| one-hot rewrite | 10618-10624, 10656-10917, 12747-12942 | matchers and guarded gather/scatter builders; then `try_rewrite_*`, `rewrite_one_hot_reductions` (halves 1,830 lines apart) | interval, analysis, simplify | `ll_one_hot.ml`; rewrites tier is a design call | LL-1 (a); move (b) #1000 |
| zero elision | 12294-12746 | `zero_initializer_target`, `seed_first_write`, `elide_covered_zeros`; stray `fused_accumulation` 12358-12388 | analysis, simplify, accum | own file (no later in-file user) | LL-1 (a) |
| placement decision | 12943-14281 | bounds pinning, affine placement queries, pricing symbols, `decide_placements`, `analyze_proc` | inlining (`instantiate_computations`), simplify, Scope_order | `ll_placement.ml` | LL-1 (a) |
| narrow-reduction transforms | 14806-15258, 15276-15504, 16557-16616 | `sink_narrow_reduction_loops`, `widen_narrow_scatters`, `canonicalize_sub_accumulations` | loop builders, gates, accum, placement | `ll_narrow.ml` | LL-1 (a) |
| spine | 14282-14532, 15505-16103, 16617-16642, 17077-17084 | `reconcile_traced_store`, `post_virtualization_pipeline`, flip pricing (15521-15759), `specialize_proc`, analysis cache, `optimize_proc`, `optimize` | all above | facade `low_level.ml` | LL-1 (a) |
| fragment recognizers | 17222-17366 | `fragment_transfer`, `fragment_region`, `mma_operand_layout` | core | own file; must sit below Cost_model (cost_model.ml:2235, 2251) | LL-1 (a) |
| serial workgroup lowering | 17367-18357 | `serialize_workgroup_barriers` | core, loop builders, analysis, hw-axes, accum, parallel, fragments | between Schedule and C_syntax (one caller, c_syntax.ml:11012) | LL-13 (a) |

Glue. OCaml forces definition before use, so file order is topological; the only obstacles to
cutting it into the rows above are the edges a regrouping reverses. An editor's script
(`llwork/groups2.py`: every column-0 name, referenced outside comments) finds exactly these, each
fixed by a move (LL-2): CSE -> `scope_purity_violation_scalar`; gates and accum ->
`scalar_reads_scope`/`code_reads_scope` (10625-10654) and `code_touches_tn` (10938); narrow ->
`loop_over_dims` (15259); `optimize` -> `to_doc`. The inliner's would-be edge to the interval
group is already inverted into the `~elide_stored`/`~decide_where` parameters, which every call
fills with the same two functions (verified 15599-15600, 15803-15804, 15852); LL-3 removes them.
`let rec ... and` chains are all inside one row. Shared mutable state: `get_scope` (59),
`virtualize_settings` (1231, written by lib/train.ml:26,33), `optimize_integer_pow` (4939),
`fresh_footprint_id` (4991), the scatter memo and its `Tn` init hook (15283-15291), and
`recompute_pricer` (15690), filled in by cost_model.ml:2484. Validation gates must sit below the
optimizer (spine calls them at 16623-16638). Codes minted under one `let exception Non_virtual`
(3067, 3820) must stay nested: `provenance_tag_inventory` refuses a code minted in two functions
(test/support/provenance_tag_scan.ml:70-75), and `13` and `140` are raised from would-be pieces of
`instantiate_computations`.

A split must also touch: the `arrayjit/lib/dune:122` module list; the per-file
`OCANNL_LOG_LEVEL_LOW_LEVEL` ppx_minidebug header (6-11) in every file with `%diagn`/`%track`
bindings (3064, 4678, 15761, 17078), and `env_var_deps.expected:40`;
`provenance_tag_inventory.ml:57-58` (phases keyed by path and function) plus 24 golden lines and
`provenance_tag_scan_cases.ml` (7); `ll_test_ratchet.ml:54` (reads the file by path);
`ll_test_scan_cases.ml`, `label_dispatch_scan.ml:148`, `virtual_rejection_boundary.ml`;
`dead_export_scan`, which censuses every top-level value of a module without an .mli; prose in
`tools/affected-tests.sh`, `tools/merge-build-check.sh:252` and `.github/ship-pr-merge-build:49,80`.

- **LL-1** (a, L) Move-only split into the rows above behind the `Low_level` facade; the oracle is
  `dune build @check` plus the path-keyed scans listed, re-pointed (no golden but those changes).
  Best done after LL-17/LL-18 so duplicate walks are not carried into new files.
- **LL-2** (a, S) The four pre-moves that make the rows acyclic: scope purity (9340-9485) ahead of
  CSE; `scalar_reads_scope`/`code_reads_scope` (10625-10654) and `scalar_touches_tn` (or its
  replacement, LL-17) into analysis; loop builders and printers ahead of the interval group.
  Strays go next to their only users: `is_cap_provenance` (13-43) to placement, `unroll_pow`
  (4941) to simplification, `fused_accumulation` (12358) to the Tile_mma code.
- **LL-3** (a, M) Move the interval group (6729-7422) above the inliner and delete the injected
  `~elide_stored`/`~decide_where` of `virtual_llc` and `check_and_store_virtual` (3065, 5014);
  the apologies at 2650 and 5010 go with them. Inner `~decide_where` stays where a caller passes
  an opaque-filtered variant (5394).

#### Oversized definitions

| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| `virtual_llc` | 5013 | 1,334 | About 45 closures over 15 mutable cells and 12 parameters (reader-verified). Step 0: eight closures capture nothing and lift as they stand (`setter_read` 5134, `seq_declared_locals` 5242, `count_live_setters` 5321, `statement_writers` 5727, `fixed_capture_body` 5742, `body_writers` 5756, `retract_*` 6296, `record_spliced_reads` 5042). Step 1: one `walk_env` record for five cell groups (capture ledger 5099-5217, provisional stores 5248-5278, phase-2 visibility 5312-5365, statement position and footprint prologues 5307-5311 + 5575-5738, inputs); `close_replay`, `footprint_prologue`, `loop_proc` become top-level. Step 2: a `pos` record for the nine labels `loop_proc` re-passes at 16 calls | LL-5; LL-6 | (a) L; (b) #1000 |
| `serialize_workgroup_barriers` | 17384 | 975 | Five forward-only steps: fragment bracketing 17392-17435, slot allocation 17470-17494, hardware-loop elimination 17514-17612, per-thread replication 17625-17993, barrier fission 17994-18341. Only `fragment_scope_tiles` (1 -> 4 -> 5) and `cell_reduce_loops` (3 -> 4) cross steps (reader-verified) | LL-13 | (a) M |
| `instantiate_computations` | 3814 | 864 | Lane-extract path 3832-3948 (holds the one placement write); template-wide facts 3956-4063 (pure, a record); `loop_proc` 4071-4635 = index algebra 4074-4135, layout 4140-4189, binding solver 4190-4359 (returns `{env; bound_pos; range_guards}`), guard derivation 4361-4458, replay rewriter 4459-4634; assembly 4636-4676 | LL-7; LL-8 | (a) S; (a) M |
| `simplify_llc` | 7880 | 591 | Two passes: folding walk 7936-8333 and constant closing 8335-8468 (`check_fp16`, `check_constant`, `round_proc`), which reads nothing the first defines (verified); composed at 8469-8470. `loop_scalar` (8021, 313 lines) is one exhaustive match: essential | LL-9; LL-10 | (a) S; (b) #1000 |
| `decide_placements` | 13533 | 520 | Three passes over six shared closures (13542-13612): per-node caps 13613-13705, inherited-footprint landing 13706-13741, transitive fan-in guard 13742-14051. Inside: a generic Tarjan SCC 13869-13904 and a 42-line stderr block 13970-14011 | LL-11 | (a) M |
| `sink_narrow_reduction_loops` | 14849 | 410 | `affine_window` 14951-15225 captures only `rebuild` and its arguments: lift it, then name checked arithmetic 14983-14993, frame classification 15013-15055, residue enumeration 15073-15097, per-phase reparametrization 15105-15222 (four levels deep). Keep the proof comment 14927-14950 | LL-14 | (a) S |
| `unguarded_read_violation` | 9793 | 316 | Closed predicates 9839-9866 and 9909-9918 and the `read_locals` collection 9867-9902 lift out; the walk 9941-10054 and fixpoint are essential | LL-15 | (a) S |
| `specialize_proc` | 15761 | 250 | Stage sequence 15761-15839 is right; `flip_candidates` 15840-15979 is a 140-line closure with its own memo: extract | LL-16 | (a) S |
| `unbound_local_violation` | 9518 | 227 | Collect (ten refs, 9531-9661) then judge (9662-9743); positions are a 5-tuple destructured positionally at 9666-9678 | LL-15 | (a) S |
| `scan_loop_violation` | 16142 | 223 | ~95 lines of contract checks around five hand-written traversals | LL-18 | (a) S |
| `validate_parallel` | 12083 | 202 | Five independent rules in sequence (12087-12099, 12100, 12102-12127, 12138-12165, 12172-12283) | LL-23 | (b) #1463 |
| `cleanup_virtual_llc` | 6539 | 189 | Small arms; one walk commits placements (6569-6695) and rewrites | LL-12 | (b) #1000 |

#### Duplication and restated facts

- **LL-17** (a, S) `scalar_touches_tn`/`code_touches_tn` (10922-10954) is `scalar_mentions
  ~merge:false`/`proc_mentions ~merge:false` (3770-3799) arm for arm (verified), and
  `touched_tns_in_order` (10961-11018) lists the keys of `first_access_positions` (13405-13411) in
  `iter_buffer_accesses` order (reader-verified). Kernel parameter order flows from it
  (c_syntax.ml:10754, 11422). Est. 85 lines.
- **LL-18** (a, M) Read-only walkers have no shared fold. Named sites: 17 predicates in 1-5012
  (1654-1806, 3324-3452, 3701-3785, 5001) and seven partial "walk a template to the setters of
  self" recursions that disagree on entering `Scan_loop` and skipping dead loops (3834, 3957, 3973,
  4024, 4040, 4127, 4958); nine walkers in 5013-9517 (`input_scope_ids` 6499,
  `externally_referenced_locals` 7889, `contains_barrier_aux` 9233, ...); seven statement-position
  walks that are `fold_statement_positions` (700) by hand (10145, 10170, 10290, 11869, 12114,
  12224, 13351) and five whole-tree folds (12951, 10247, 12298, 9869, 10628); in the tail
  `scan_loop_violation`'s five (16147-16234, 16335), `has_staged_compilation` 16108,
  `slice_alias_violation` 16502, `get_ident_within_code` 16685, `touches_other` 15362,
  `writes_node` 15521 (= `direct_write` 629). About 60 sites, ~1,000 lines of skeleton; readers'
  estimates sum to ~650 removable with an `iter`/`fold` twin of `map_stmt_children`. Not #2572,
  which is rewriters only. Keep exhaustive hand matches where a new constructor must force a
  decision (`scope_purity_violation_gen`, the `unguarded_read_violation` walk,
  `lane_bounds_violation`).
- **LL-19** (a, S) #2572 prerequisites, verified: `map_stmt_children`/`map_scalar_children` build
  children inside constructor arguments (645, 655-659, 684-686), so an effectful callback sees them
  in unspecified order, while `instantiate_computations.loop_scalar` needs left to right and says
  so (4619); and neither is in the .mli (only `map_indices`, mli:446). See the census below.
- **LL-20** (a, S) Three walkers elide never-evaluated operands around `walk_scalar_operands
  ~decided`: `replay_free_locals.elide_scalar/elide_proc` (4776-4798), `live_view` (7328-7379),
  `elide_unevaluated_operands` (7381-7422). One walker with `~extend` and `~decided`. Est. 50.
- **LL-21** (b, #1000) 21 precision-aware walks re-derive "which operand is live at which slot
  precision" (e.g. 2900-2929 and 2950-2993 repeat `walk_scalar_operands` 1148-1185 arm for arm);
  `Access_fold.context` has no slot precision or decided select. Extending it is the analysis
  traversal contract.
- **LL-22** (a, S) Axis-index algebra outside `Indexing`: symbols of an index at 1734, 2004, 3316,
  3692; canonical `(terms, offset)` at 1851, 3855, 4116 (and lowered_nests.ml:228, schedule.ml:764);
  substitution 4074-4114 and in `serialize_workgroup_barriers` 17518, 17753, 18058, 18093 (=
  `Schedule.rename_index`/`subst_axis_index`, schedule.ml:164, 173); "mentions a non-static
  symbol" with three `Concat` verdicts (3887, 4384, 15633). `statics_set_of` (12996) is hand-built
  at 2327, 3068, 3821, 5582, 6719, 15630, 16383 because its owner comes later. Est. 120 lines.
- **LL-23** (b, #1463) The thread-coverage rule exists twice
  (`validate_parallel.check_covered_write` 12180-12203, `unseparated_thread_write.judge`
  11373-11384) and "active slots" twice (12173-12177, c_syntax.ml:10708-10712);
  `validate_parallel` is five rules behind a `?fork_join` model switch.
- **LL-24** (a, S) Small restatements, about 150 lines in all: the strict coverage query
  `reads_covered_query ~write_eligible:(...)` spelled four times (14151, 14229, 14387, 15463;
  `?write_eligible` never takes another value), `routine_local` three times (13553, 14195,
  15341); cap thresholds re-derived at 13735-13740 from 13665-13682; accumulation recognizers
  `accum_update_parts` 11026 / `accum_local_update_parts` 11099 / `accumulation_contribution` 12752
  and "same cell" spelled five ways; the `Noop | Comment _` filter over `flat_lines` at 15 sites;
  `tn_prec` defined seven times; five 6-field `Access_fold` policy literals (5185 = 5758); CSE
  `seen` save/restore six times (8537-8569); the `Set`/`Set_from_vec` arms of `virtual_llc`
  (6016-6032 = 6066-6077) and its store gate spelled five times; launch-guard strip three times
  (17438, 11875, c_syntax.ml:9654); `never_blends` (9909) is `speculable_select`'s
  `mentions_index` (1921) with two arms swapped.
- **LL-35** (a, S) `fused_accumulation` has two names: `Schedule.fused_accumulation`
  (schedule.ml:500) re-exports it and sketch_families.ml calls the alias. One owner.
- **LL-25** (a, M) `to_doc_cstyle` (16766-16923) and `to_doc` (16925-17076) share most arms
  verbatim (e.g. `Tile_mma` 16809-16823 = 16967-16981); they differ in operator spelling and
  precision threading. One printer over an operator-syntax record. Est. 110 lines. Retiring
  `to_doc_cstyle` instead (no library caller) is an own decision: is the C-style dump a supported
  debugging surface (docs/lowering_and_inlining.md:642)?
- **LL-4** (a, M) 222 non-trivial lines of low_level.ml occur verbatim in the .mli (type
  declarations and their docs), and the copies drifted: `traced_array` has 5 doc comments in the
  .ml (1316-1371) and 13 in the .mli (1543-1618). Strip the .ml copies, or let the core module own
  the types once (with LL-1). The pass allowlists are stated three times (ml header, mli, agent
  note) for the three narrow-float passes (14806-14848 / mli:2296-2330 / agent note).

#### Hidden passes and flags that do two jobs

- **LL-26** (a, S) `to_doc` is the only writer of the `debug` field that routine logs print
  (16995, 17008, 17024 write; c_syntax.ml:7521 reads `"# " ^ log_literal debug`), and `optimize`
  calls it only when an `.ll` callback exists (17081-17083), which `Utils.output_to_build_file`
  returns only under `output_debug_files_in_build_directory` (utils.ml:3583). Verified. Split into
  a pure printer and an explicit annotation stage in `optimize`. See LL-D2.
- **LL-7** (a, S) `instantiate_computations` pins the lane-extract counter `Never_virtual` (3932);
  its doc admits it (3803). Four of five callers defend with a throwaway table (4827 copy per
  retained read, 13499 empty table, 15589, 15655); only `inline_computation` wants the write.
  Return the node to pin and apply it in `inline_computation`. The minter of
  `146:lane-extract-counter` moves in the `provenance_tag_inventory` golden.
- **LL-27** (a, S) `validate_parallel_classified` (12285-12292) turns any `Invalid_argument` from
  beneath `validate_parallel` into `Illegal_schedule`, including Base `_exn` failures such as
  `List.zip_exn` at 12030 (inside `inserted_collectives`, called at 12138). Give it the
  `*_violation : ... -> string option` shape of its siblings.
- **LL-6** (b, #1000) `virtual_llc` runs the capture walk and the emit walk as one `loop_proc`
  under `~in_storage_pass` (true only at 5952 and 5883), mirrored by two refs (`capture` 5099,
  `capturing` 5248) that always agree (reader-verified; one `{candidate; owner; hits} option` is
  (a), with LL-5); it also ends with `materialize_observable_readers` (6280) and a rewrite of
  every stored computation (6291-6334) that the caller (15802) could invoke.
- **LL-12** (b, #1000) `cleanup_virtual_llc` commits placements (6569-6695) and rewrites in one
  walk whose result depends on walk order (6629-6630); `validate_virtualization_decision_coverage`
  (6373-6410) mirrors it to make the order irrelevant. Commit-then-rewrite.
- **LL-10** (b, #1000) The three callers of `simplify_llc` (15518, schedule.ml:4834, 6380) get
  folding and constant closing as one call; as stages, the fp16 and integer refusals get a stage
  of their own.
- **LL-29** (a, S) `peel_accum_nest ?report` is a callback serving as a second return value
  (`peel` already returns the pair, 11665; `decide_accum_width` routes it through a ref,
  11689-11702).

#### Interface hygiene

Export census (interface reader's hand-corrected census, `mli_core.txt` section 1; the editor
re-grepped every "nobody" row and two of its corrections): 248 exports (154 top-level vals).
Users in other library modules: 190. Only bin/benchmarks (some also tests): 4
(`Access_fold.structural`, `direct_write`, `Fp_licence.all`, `Fp_licence.fields`). Only tests
and tools: 42, of which 7 say they are test seams. Nobody outside low_level.ml: 12.

- **LL-30** (a, S) The "nobody" list. Delete (no user anywhere): `statement_effects` (3643; the
  `affine_extraction.ml:320` mention is a comment), `code_hum_margin` (16643). Unexport (in-file
  users only): `accum_decision_widens` (11720), `inserts_barrier` (11986), `validate_loop_binders`
  (16476), `fragment_target_ld` (17276), `function_header_doc` (16647; also listed by the
  `codegen_text_inventory` golden), `Access_fold.in_order` (359), `Scope_order.same_cond`,
  `equal_lit`, `order`, `statement_entries` (8847-9139). (`Scope_id.comparator` is used through
  `Set.M`/`(module LL.Scope_id)`, autotune.ml:5532: not dead.)
- Of the 42 test-only exports, 20 are stage or contract entry points tests drive (`analyze_proc`,
  `specialize_proc`, `*_violation`, `validate_parallel`, `first_access_positions`, ...) and 22
  are internals that leaked. **LL-39** (b, own: the test-seam signature #1833 asks for) The
  largest leak is the read-charge family (mli:468-569, 11 exports, ~100 interface lines:
  `Read_site`, `read_charge`, `select_charge`, `resolve_*`, `evaluation_reads*`): it is exported
  only because `traced_array.setter_groups` (mli:1603) is a concrete field, which no library
  module outside low_level.ml reads (one test-support reader, lowering_fingerprint.ml:72). Others:
  `statement_class`/`classify_statement` (no outside client yet), `accum_update_widens`,
  `zero_fill_target`, `seed_first_write`, `scatter_accum_namespace`, `optimize_integer_pow`.
  **LL-33** (a, S): docs/agent-notes/lowering-and-analysis.md:682-684 still calls
  `evaluation_reads` the library's collector (the library uses `read_charge` +
  `resolve_alternatives_from`); fix the note, and move `evaluation_reads*` to test/support.
- About 45-80 exports are "render facts" (accumulation shapes, rendering precision, `Scope_order`,
  collectives, fragment regions): owned here so Schedule and Cost_model, below C_syntax, can read
  what C_syntax emits. That is the right direction (#2573 is three facts that missed it); the
  accum, parallel, Scope_order and fragment rows of the seams table are that tier, and the split
  gives it module boundaries without a design decision.
- **LL-31** (a, S) User-reachable raises with the wrong shape: `"Low_evel.optimize_proc: ..."`
  (2478, typo, names a function 14,000 lines away; no golden pins it); `failwith
  "inline_computation: call_args too short, maybe stale optimization context?"` (4143) fires
  before the layout gate that refuses the same case as `13`; four capability refusals in
  `serialize_workgroup_barriers` (17647, 17764, 18106, 18303) are bare `invalid_arg` where the
  documented shape is `Schedule_outcome.Cause_at (Backend_codegen, Unsupported ...)`;
  `fragment_transfer` returns a positional 6-tuple (17233, mli:2496). Changes failure class only.
- **LL-32** (b, #852) `type footprint` (1621) has no Low_level user (built in backends.ml:404-444,
  read in memory_budget.ml; `fp_constants`, `fp_nodes` never read); `optimize_ctx` and the 14
  mutable fields of `traced_array` are concrete because schedule.ml writes four of them for nodes
  it mints (1943, 4216, 10428-10430).
- The .mli contract of `validate_parallel` (mli:1466-1481) contradicts the code twice: it says
  "more than 3 slots per kind" (code caps `Workgroup` only, 12095) and that `fork_join` keeps the
  coverage rules under `Grid` (code: `gpu_coverage_rule = not fork_join` gates every coverage
  check, 12223). Verified. Fixed with LL-27.

#### Comments

Issue references: 551 lines in the .ml (588 occurrences), 209 lines in the .mli (219, 128
distinct issues, none open). The four .ml readers classified samples of 64, 75, 52 and all 77 and
disagree only on how to count a bare tag on a sentence that already states the invariant.
Reconciled into three buckets: pointers a reader needs, about 5-40% by range; narration that
needs rewriting, about 10-22%; the rest are tag-only provenance deletable without rewording.
In the .mli the interface reader classified all 219: 6 load-bearing, 7 issue-number-as-name
(sentence must be rewritten), 11 history, 195 tags (57 of them leading labels); the editor's own
sample of 40 gave 6 / 3 / 31, consistent. Removable by the brief's definition: about 60-95% of
the .ml, 90% of the .mli.

- Load-bearing: 6629 "gh-ocannl-1974: last operand first, spelled -- the scalar walk commits
  placements and retracts scopes, so the order can decide a retraction and which error is
  raised."; mli:1579 "Sharing a loop symbol with another tensor does not, by itself, make a node
  complex (see #134)."
- Removable: 1611 "gh-610 review round 6: the nodes whose [read_before_write] was set by the
  FINAL-code ..."; mli:1793 "gh-555, one record per node since gh-ocannl-1017: ...". About 30
  "review round" / "Codex review" markers file-wide (e.g. 4291, 5034, 11533, 14297-14443).
- **LL-28** (a, M, comment-only) Delete tag-only references, rewrite the narrative ones
  ("retired tracer" x6, "gh-133 Stage A/B" x10, "review round" x30), and move design-record
  essays out of bodies (the 47-line opening of the fan-in guard 13742-13788; the A/B narration at
  14827-14833, which backend-precision-and-simd.md owns). State the missing `barrier_split`
  invariant at 17380. In the .mli: keep the specification and move the rationale of the four
  essays over 30 lines (`peel_accum_nest` mli:956-1005, `Access_fold` 295-334, whose sentences
  belong on the undocumented `policy` fields 360-367, `simplify_llc` 2235-2268, repeated at
  2282-2285, `Scan_loop` 114-146, whose "placement contract" describes other modules).
- **LL-34** (a, S) Displaced or stale, all verified by the readers and spot-checked: doc blocks
  attached to the wrong definition at 2650-2657, 3400-3422 (odoc gives `affine_relations`' doc to
  `stmt_write_for_read`), 3801-3812, 5218-5238, 5292-5306, 10656, 11179-11200, 11219, 13023,
  14088; dead names `[check_and_store]` (5918), `[scalar_reads_merge_buffer]` (11256),
  `[C_syntax.decide_accum_width]` (11041, 11049, 11826); 16573 names a test file as a module.
  In the .mli (interface reader, spot-checked): odoc references to private functions that resolve
  to nothing (mli:82 `{!input_scope_ids}`, 721, 1694 `{!decide_placements}`, 245, 2459); "clients
  match exhaustively on {!statement_class}" (410-412) has no client outside the .ml; the prose
  names 27 private functions of this and other modules, which a split or rename will not update.

#### Dead or near-dead code

- **LL-36** (a, S) `virtualize_settings.enable_device_only` is write-only (verified: read from
  config at 1241, assigned at lib/train.ml:26,33, never tested), yet documented
  (`ocannl_config.reference`), registered (utils.ml:153) and classified digest-borne (utils.ml:340),
  so `Train.CDSL.enable_all_debugs ?hosted_only` does nothing. Delete key, field and argument;
  re-promote `test_config_consistency` and `digest_completeness` goldens.
- **LL-37** (b, own: is `Staged_compilation` a supported extension point, and who produces it?)
  No construction in arrayjit/lib, tensor, lib or bin (verified; only the consumers c_syntax.ml:7659
  and 16877, 17027 and refusal strings); 23 test files mention it. It costs ~150 handling sites in
  four modules, the `Opaque_effect` class and `[@equal.ignore]` on `t`.
- **LL-38** (a, S) Parameters with one value, verified by grep: `cleanup_virtual_llc ~balanced`
  (threaded through 14 sites, passed `false` at 6727, never read); `decide_placements ~max_visits`
  (one call, 15793, always `virtualize_settings.max_visits`, while the function reads four sibling
  settings directly); `?write_eligible` (LL-24); `inline_computation ?fresh_symbol` default (its
  caller passes it); the first tuple component of `sink_narrow_reduction_loops`' `chain` (always
  `[]`, 14887); `optimize_integer_pow : bool ref` (4939) has one writer,
  test/operations/integer_power_domain.ml.

#### Suspected defects (not refactoring)

- **LL-D1** `serialize_workgroup_barriers` shadows `scalar_mentions_symbol` (18028-18041) with a
  version that skips `Local_scope` bodies and `Get_merge_buffer` indices (file-level one: 1753),
  and uses it to decide that a sync-bearing `If` is loop-invariant and may be hoisted (18132). A
  guard whose condition mentions the loop index only inside a scope body would be hoisted.
  Confirm with a cc test building such a guard under a workgroup loop
  (`@test/operations/runtest-cc_workgroup_shared_staging` neighbourhood).
- **LL-D2** With `debug_log_from_routines` on and `.ll` debug files off, the routine log's source
  line is `debug = ""` from lowering (assignments.ml:778, 1597), since only `to_doc` fills it
  (LL-26). Confirm by running one logging test with `output_debug_files_in_build_directory=false`.
- **LL-D3** `validate_lane_bounds` (backends.ml:1471) raises `Invalid_argument` for a user's fixed
  lane modulus above the lane count at the rendered precision, if that is user-reachable (reader
  suspicion only); then it should be a `User_error`.

#### Leave alone

- `Access_fold`, `Canonical_render`, `alpha_comparators`: exhaustive by design. `affine_relations`
  (3434-3638): own path semantics, asserted equal to `Access_fold` (affine_extraction.ml:508-518).
- `simplify_llc.loop_scalar` and `collapsible` (8021-8333), `fp_algebra_step`'s pattern table
  (first match is the contract), `interval_of_uncached` and `integer_scope_exact`: two abstract
  interpreters on purpose (7732-7739).
- `Scope_order` and its twin descent in `C_syntax.pp_scalar`: asserted equal per compile
  (`same_plan`, c_syntax.ml:5299-5310).
- `Non_virtual "NN:slug"` / `Site "<code>:<reason>"` strings and the `let exception` nesting.
- `walk_operand_precisions ~mode` (14540): one owner of the slot rule, two named entry points.
- `rewrite_stmt`'s `classify_statement`-then-rematch (17777-17953): the no-wildcard discipline.
- `max_fanin_alternatives = 8` (2149): a beam width with a stated overflow direction, not a limit.
- `reconcile_traced_store`, `footprint_eligibility_query`, `peel_accum_nest`, the fan-in
  charging in `decide_placements` (13905-14051), the `barrier_split` monoid: dense because the
  rule is.

#### Census for #2572

Editor's script (`llwork/census.py`): 179 traversal-shaped matches, 93 over `t` (71 exhaustive,
the number #2572 quotes) and 86 over `scalar_t`; 27 use a wildcard. By kind: rewriters 33 besides
the two owner maps (about 22 pure structural ones named by readers, listed in the #2572 comment
draft); read-only predicates and folds 123, about 25 of them owners or hand-written on purpose
(LL-18 covers the rest); precision-aware walks 21 (LL-21). Within ~10% of the readers' counts.

#### Editor's corrections

- `statement_effects` has no user at all: reader 1's test user (affine_extraction.ml:320) is a
  comment. `never_blends` equals `mentions_index` up to arm order, not character for character.
- `virtual_llc` ends at 6346 (the outline's 1,354 includes the next definition's doc comment).
- The readers' traversal counts (39 sites; "~25 + 15"; "~330 lines") were per range and on
  different bases; replaced by one whole-file census. Their comment ratios (5% to 61%
  load-bearing) differ by the treatment of bare tags; reconciled into three buckets.
- Reader 4's `specialize_proc` user in context.ml is a comment; the export census counts it as
  test-only.
- Export census: the editor's run of the raw TSV gave 188 / 5 / 40 / 15; kept the interface
  reader's hand-corrected 190 / 4 / 42 / 12 (it credits `Scope_id.comparator`/`comparator_witness`
  through functor arguments and structurally-used types, and moves the read-charge types to
  test-only).
- The `decide_placements` redesign and moving the one-hot rewrite into the rewrites tier stay with
  #1000; the move-only parts are (a).

### arrayjit/lib/schedule.ml and schedule.mli

`schedule.ml` (11,111 lines) is the schedule IR: an op vocabulary, a small rewrite core, seven
transforms that never call one another, the application driver, the backend-free legality oracle,
the default annotator (parallel chains), launch geometry, lane plans and presets, fission and the
pre-driver hardware gate; `schedule.mli` (1,572) documents it at a 4:1 doc-to-signature ratio.
The size signal is half right. The second half (5539-11111) is a top-to-bottom DAG of sections
with no definition over 300 lines and no recursive knot across sections, so it is one module by
accretion, not by design: a move-only split is clean. The first half really is too large:
`apply_stage` (1,064 lines) and `apply_privatize` (962) are single closures whose phases are
visible but not separated, and Stage and Tensorize's contraction mint a tile before they can
still refuse. The most valuable change is a plan/execute split of Stage and Privatize (SCH-3); it
also gives #1463 a side-effect-free legality entry. Leave alone the "apply is the predicate"
legality design: every probe runs the transform itself on a hermetic copy and reads its typed
refusal, so applicability is never transcribed into a second predicate.

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| Schedule_core | 1-143, 145-476, 1308-1363, 1447-1496, 1590-1662, 2770-2841 | `optop`, minting constructors, `max_unroll_copies`; `map_code`, `for_loop`, `find_loops_env`, `refuse` (282), `rewrite_loop*`, `refresh_scopes`, `fresh_tile_id`, `index_terms`, `remap_reads`, `written_nodes`; the `application` record | Indexing, Low_level, Tn, Register_tile, Schedule_outcome, Affine | `schedule_core.ml` | SCH-2 (a) |
| simple loop ops | 839-1276 | `coalesce_body`, `apply_op` (Split, Swap, Retype, Unroll, Pad, Coalesce, Partition, Expand_zero) | core, `Low_level.peel_accum_nest` | one file | SCH-2 (a) |
| Tensorize | 478-837 + 4294-4770 | `pad_role`/`pad_mask`, `tensorize_llc`, `contract_tensorized_accumulator`, `apply_tensorize` (halves 3,450 lines apart) | core, Affine.Loop_ranges | one file | SCH-2 (a) |
| Stage | 1278-1306, 1365-1445, 1498-1588, 1664-2727 | `collect_source_accesses`, hoist predicates, `pack_constant_tile`, `apply_stage` | core, Host_inits, Ndarray, Tn.Placements | one file | SCH-2, SCH-3 |
| Privatize | 2729-2768, 2843-3804 | refusal keys, `apply_privatize` | core, application record, Low_level accumulation helpers, Interval | one file | SCH-2, SCH-3 |
| Split_reduce | 3806-4292 | `apply_split_reduce` | core | one file | SCH-2 (a) |
| Fuse_epilogue | 4772-5545 | `settled_on_device`, `apply_fuse_epilogue`, `fuse_epilogue_result/witness` | core, `Low_level.simplify_llc`/`affine_relations`, Affine | one file; shape-coupled to Tensorize (5057-5125 recognise what 4403-4518 builds) | SCH-2 (a) |
| Fold_mma | 5547-5970 | `find_fold_site`, `retile`, `apply_fold_mma` | core, `tensorize_llc`, Online_softmax | one file | SCH-2 (a) |
| application driver | 5972-6401 | dispatch, scope grammar, `apply_opt_op`, `probe_opt_op`, `elide_staged_barriers`, `transform_fault`, `apply_typed`/`apply`/`apply_classified` | every transform | `Schedule` facade | SCH-2 (a) |
| legality oracle | 6403-6449, 6608-7291 | `op_verdict`, `loops_independent`, `stage_legality`, pipeline and fragment-scope violations, `scope_verdict`, `access_legality`, `op_legality`, `schedule_legality` | driver, `find_loops`, `tensorize_llc`, Affine; no Backend_intf | `schedule_legality.ml` | SCH-1 (a) |
| `partition_breakpoints` | 6451-6606 | a Partition helper sitting inside the oracle section | `find_loops_env` | beside `partition` (99-110) | SCH-1 (a) |
| Parallel_chains | 7293-8091 | `scan_accesses`, `split_nests`, `nest_hazards`, `analyze_parallel_chains`, `aligned_chains` | only `accesses_by_node` (6424); no optop, no transform | `parallel_chains.ml`, below the transforms | SCH-1 (a) |
| launch geometry + hardware gate | 8093-8236, 10891-11111 | `launch_geometry*`, `checked_mul`, `kernel_workgroup_bytes`, `check_hardware_limits*` | Backend_intf, Schedule_outcome | `hardware_gate.ml` | SCH-1 (a) |
| lane plans + presets | 8237-9178, `zero_expansion` 10112-10185 | `lane_plan`, lane config, `default_gpu*`, `default_cpu`, `channel_vectors` | chains, gate, Fold_mma, driver | `schedule_presets.ml` | SCH-1 (a) |
| fission | 9180-10733 less `zero_expansion` | `summarize_stmt`, `group_units`, `segmentation`, `packetize_scatter` (10316), `fission_segmented` | driver, chains, presets, gate | `schedule_fission.ml` | SCH-1 (a) |
| default-pipeline wiring | 10735-10889 | config lazies, `default_schedule_fingerprint`, `maybe_default_schedules` | presets, fission | `Schedule` facade | SCH-1 (a) |

Glue (verified). No `let rec ... and` crosses a group (the only two-function knot is
`loops_in`/`scalar_loops` 7471-7489). The one module-level mutable cell is `fresh_tile_id`'s
counter (1312-1316), used by all eight tile mints (1930, 2140, 3628, 3644, 3930, 4428, 5773,
10418); it must live in exactly one module. The DLS keys `transform_fault` (6305, read at 7278)
and `gate_capabilities_seam` (11014) are test seams. `Indexing.get_symbol ()` and `fresh_tile_id
()` call order numbers emitted names (`init_last_first` 79-86, `rewrite_loop` 305, 370; probes
discard symbols through `dry_run` 9726): a move preserves it, any decomposition must. Shared
prelude: `( let* )` 5571, `non_trivial` 5599, `accesses_by_node` 6424, `checked_mul` 8198.

A split must also touch (each verified): `arrayjit/lib/dune:131`; `test/operations/dune:16009-16024`
(`schedule_refusal_scan` gets `(schedule.ml, apply_typed, refuse)` and scans what is bound before
`apply_typed`: each new file needs a dep and a triple or silently leaves the scan) and its
hand-listed comment at :122-127; `render_decline_inventory.ml:70-71` (`oracle_file =
"schedule.ml"`, `oracle_entry = "op_legality"`); `provenance_tag_inventory.expected:98-119,203`;
`docs/agent-notes/build-and-test.md:8238`, the process-lifetime keys of `schedule.ml`, parsed by
`test/support/config_key_scan.ml:1453`. A facade (`include`) keeps `Sched.x` in ~100 test files.

- **SCH-1** (a, L) Move 6403-11111 (legality, chains, gate, presets, fission) into five modules
  behind the facade; chains and the gate sit below the transforms, and only 8142 onward names
  `Backend_intf`, so the transform and legality modules need nothing from #852.
- **SCH-2** (a, L) Move 1-6401 into `schedule_core.ml` plus one file per transform. Do the Stage
  and Privatize files after SCH-3: moving a 1,000-line closure hides the problem.
- **SCH-3** (a, M-L) Stage and Privatize as a refusing `*_plan` returning a record, then a minting
  rewrite (`stage_hoisted`, `stage_in_kernel`, `privatize_rewrite`); move Stage's late refusals
  (SCH-D3) into the plan. Trap: a refusal moved above its mint stops consuming a tile id, which
  shifts later ids in the same process; check emitted names in the codegen goldens.

#### Oversized definitions

| definition | start | lines | essential or decomposable (the cuts) | ID | class |
|---|---|---|---|---|---|
| `apply_stage` | 1664 | 1,064 | Shared prefix 1667-1843 (fields, access selection, precision, decomposition); `~hoisted` selects between two disjoint bodies: hoisted 1844-1996, in-kernel 1998-2727 (scope precheck 2000-2067, tile dims 2071-2138, mint 2139-2148, copy planning 2157-2279, load and lane plan 2290-2358, slot coverage 2395-2426, workgroup folding 2437-2535, pipelining 2579-2698, splice 2699-2727). Needs a ~12-field plan record | SCH-3 | (a) M-L |
| `apply_privatize` | 2843 | 962 | Pre-pass 2854-2958, then one 845-line `rewrite_loop` callback: scan 2967-3039, guard classification 3080-3175, decomposition 3177-3221, width 3238-3320, guarded scope 3327-3362, overflow proof 3369-3434, touched-flag proof 3443-3626, mint 3627-3654, transfer 3663-3746, rekey 3747-3803. Everything before 3627 only reads | SCH-3 | (a) M |
| `apply_fuse_epilogue` | 4820 | 717 | Pure helpers `subst_tail` 5004, `covers_bijectively` 5020-5055, `check_enclosing_dependence` 5187-5246 and the tail parser 4940-4991 lift out; site 1/1b `fuse_at_fragment` 5247-5386 nests six matches deep | SCH-27 | (a) M |
| `contract_tensorized_accumulator` | 4303 | 456 | Cohesive around `contract_around` (4421-4578), except the embedded Partition 4632-4728 | SCH-18 | (c) / (b) #1000 |
| `apply_split_reduce` | 3848 | 445 | Static arm 4065-4184 and dynamic arm 4185-4280 in one callback, results leaving through refs (3961-3962) | SCH-26 | (a) S-M |
| `apply_op` | 941 | 336 | Nine arms of 10-80 lines; `assert false` on six constructors (945-946) | SCH-28 | (a) S |
| `tensorize_llc` | 513 | 325 | One recognizer callback; masks returned through a ref (516, 800). Readable | - | (c) |
| `packetize_scatter` | 10316 | 241 | Recognizer 10325-10412 + builder 10413-10546 in one closure; nine numeric gates | SCH-29 | (a) S-M |
| `apply_fold_mma` | 5752 | 222 | Two micro-kernel builders 5817-5855 / 5902-5940 are one three-deep nest | SCH-14 | (a) S |
| `analyze_parallel_chains` | 7712 | 222 | One closure over five per-group arrays (7739-7757); `nest_hazards` already pulled out | SCH-24 | (b) #1463 |
| `fission_segmented` | 10557 | 164 | `?replay` selects derive (10627-10638) or realize (10639-10658) | SCH-22 | (a) M |
| `default_gpu_presets` | 8775 | 146 | Three plans: two-loop 8798-8875, lanes 8881-8896, lane geometry 8905-8919; runs `analyze_parallel_chains` up to four times (8812, 8814, 8882, 8631) | SCH-30 | (a) S |

#### Duplication and restated facts

- **SCH-4** (b own, #2573) The three copies #2573 names are no longer copies of one rule.
  `static_bounds` 2911-2922 == `Low_level.ienv_of_static_indices` 6838-6855 (verified verbatim);
  `definitely_updates_local`/`is_guarded_accum_scope` 3328-3352 == `C_syntax.guarded_accum_scope`
  c_syntax.ml:7130-7159 (verified; bool vs option result). `index_total` 3386-3415 vs
  `Low_level.index_comparisons_total` 7044-7076 differs on five points (verified): bare
  `Iterator` is `true` without a range check (3390); `Affine [(1,_)]` offset 0 is `true` (3393);
  coefficient 1 skips the product check (3399); `Sub_axis` is `true` (3388; unreachable, the
  caller skips it at 3424); a negated-offset check is added (3418). Points 1, 2 and 5 change
  results, so the merge needs a decision per point. Comment drafted for #2573. Est. -60.
- **SCH-5** (a, S) Same kind, verbatim, not named by #2573: `touches` 3880-3905 == exported
  `Low_level.code_touches_tn` low_level.ml:10922-10953 arm for arm (verified; schedule.ml already
  calls it at 1398); `loop_iv` 2857-2859 == `Low_level.interval_of_loop_range` 6823 (verified,
  unexported). `eval_index` + checked-int64 kit + const evaluators 3449-3585 mirror
  `index_comparisons_total` (own comment 3493-3497) and belong beside it once SCH-4 is decided.
  Est. -35 now, -140 with SCH-4.
- **SCH-6** (a, M) 22 hand-written read-only walks over `t`/`scalar_t` with the same scalar tail;
  `Low_level.Access_fold` (low_level.ml:302, exported mli:335) is used 0 times in schedule.ml
  (verified). Sites: 397, 1381, 1608, 2854-2910, 2971-3037, 3088-3123, 3880 (SCH-5), 3975-4020,
  4340-4363, 4880-4911, 6142-6171, 6327-6342, 6550-6589, 6626-6670, 6907-6912, 7035-7057,
  7368-7432, 7471-7489, 9258-9316, 9549-9605, 9690-9699, 10901-10907. Four answer "which nodes
  does this code read or write" with different opacity rules (`written_nodes` 1608,
  `accesses_outside` 6620, `summarize_stmt` 9252, `code_footprint` 9545). `find_loops_env` (229)
  stays: its reach must equal `rewrite_loop`'s (210-228). Analysis-side sibling of #2572; the
  low_level section reports the same family. Est. -150 to -250.
- **SCH-7** (a, S; #2572) For #2572's list: `refresh_scopes.code` 441, `coalesce_body` 900,
  `remap_reads` 1453, `redirect` 4217, `retile` 5714; partial: `rekey` 3764 (skips `Scan_loop`,
  `Set_dynamic`, `If` conditions), `mark` 3789, Pad's `mask` 1117, `drop` 8069, 6266-6296.
- **SCH-8** (a, S) Tile mint boilerplate (`Tn.create`, `Placements.update`, `get_node`) at the eight
  mint sites; one local helper exists (4426). One `mint_tile`, keeping call order. Est. -45.
- **SCH-9** (a, S) `Cmplt (Embed_index idx, Constant n)` spelled at 967, 1110, 2297, 2335, 2520,
  2669, 3717, 3729, 4035, 4488; `lane0` twice with one body (4403-4415, 5057-5069). Est. -40.
- **SCH-10** (a, S) The pad-mask shape is built at 4485-4489 and recognised five times (754-799,
  3154-3160, 3593-3602, 5118-5125, 5419) with no owner; one `view`/`make` pair pins it.
- **SCH-23** (b #1463) `op_legality` hides applications: `scope_verdict` applies every op once
  (7097), `access_legality` applies Stage (6796), Split_reduce (7239) and Coalesce (7176) again
  and re-runs Tensorize's recognizer (7209), `schedule_legality` applies a third time to advance
  (7282), and callers apply the chain again. Shape: `judge ~before ~after op`, caller owns the one
  application. Not mechanical: each probe consumes tile ids and symbols visible in goldens.
- **SCH-24** (b #1463) The default annotator is a fourth legality site #1463 does not name: its own
  access collector (`scan_accesses` 7350, file-local `access` record) beside
  `Low_level.affine_accesses`, and its own race driver `nest_hazards` 7617 (7675-7681) running
  `Affine.pair_conflict` over write x access pairs as `loops_independent` 6681 (6735-6749) does;
  `crosscheck_scratch_containment` (7934) re-collects the second kind over the same code.
- **SCH-11** (a, S) Hermetic copy `{ opt with traced_store = Hashtbl.copy ..; optimize_ctx =
  copy_optimize_ctx .. }` 7 times here (6217, 6792, 7093, 7235, 7259, 8762, 9154), 5 in
  autotune.ml, 3 in sketch_families.ml, plus test copies. One `Low_level.hermetic_copy`. Est. -35.
- **SCH-12** (a, S) Accumulator-scope mint copy-adapted: Unroll 1044-1086 vs Partition 1201-1235
  (same `peel_accum_nest`, same `Set { llsc = Local_scope }` assembly). Est. -30.
- **SCH-13** (a, S) Preset facts restated: two-loop mapping 8848-8869 == 10162-10185 (numbers again
  at 8820, 8385, read back at 9640-9679); preamble 8779-8795 == 10117-10134; lane modes parsed at
  8467/8518, rendered at 8549-8554 and 10822-10838 (fingerprint text stays byte-identical).
- **SCH-14** (a, S) Small twins: `optop_label` 6023-6037 == `optop_name` 74 (verified, ppx
  derived); drop-`Noop`/`Comment` filter six times (5599, 6915, 7491, 9363, 9686, 9889); `is_nest`
  7446 == 8943 (verified); `mentions_sym` defined twice with different types (5604, 7457, the
  second shadowing the first); Fold_mma micro-kernels; four `Resource_exceeded` raises
  11032-11106; `slot_maxima` 8409 re-does `slot_max` 8214. Est. -90.
- **SCH-15** (a, S-M) Chains are `Low_level.t list`s re-matched to `(symbol, extent)` at 7731 ==
  7941, 7750, 8043, 8089, 8454, 8620, 9532 (dead arms 7607, 8804, 8821, 8851); use a record.
- **SCH-16** (a, S) .ml section docs restate the .mli: 2729-2758, 3806-3838, 4776-4816 (verified
  against mli:459), 6403-6417, 7293-7326, 8093-8102, 9180-9234. The .mli owns the contract, the
  .ml keeps the implementation argument. Comment-only, ~150 lines.

#### Hidden passes and flags that do two jobs

- **SCH-17** (b #1000) `apply_fuse_epilogue` first runs `simplify_llc` on the whole routine (4834).
- **SCH-18** (b #1000) Tensorize's contraction performs a Partition (`full_block_split` + `at_block`
  4632-4665, 4708-4728, re-implementing the segment copy of 1185-1195) and infers "GPU pipeline"
  from a non-empty `opt.workgroup_shared` (4329).
- **SCH-19** (b #1000) `Fuse_epilogue ~shared` also re-places `target` into workgroup-shared memory
  (5519-5536, `Site "486:epilogue-workgroup-shared"`): a placement decision inside an op.
- **SCH-20** (b #1000) `apply_typed` (6358-6390) folds the ops, then finalizes in five steps:
  `elide_staged_barriers`, `simplify_llc`, CSE + hoist when the schedule holds a materializing
  `Unroll` or a `Partition` (6383-6385), `describe_operand_precisions` under a flag computed from
  the entry (6370), `confirm_privatized_tiles`. Split into `apply_ops` + `finalize`.
- **SCH-21** (b #1000) `fission_segmented ~scatter_packets:true` first rewrites the routine with
  `packetize_scatter` (10562), a schedule-time code rewrite that is not an `optop` and has no key of
  its own; the flag is threaded through about 30 autotune.ml call sites (reader-verified).
- **SCH-22** (a, M) `fission_segmented ?replay` derives a segmentation or realizes a recorded one
  (10590, 10627-10658, coalescing skipped on replay 10677): two entry points over shared phases.

#### Interface hygiene

- Export census (interface reader's hand-checked census; editor re-ran the script, same numbers):
  96 exports; 59 used by other library modules; 3 only by bin/ and benchmarks (+tests: `apply`,
  `mapping_probe` type and value); 29 only by tests (e.g. `optop_constructors`, `tile_namespace`,
  `add_symbol`, `with_transform_fault`, `pipeline_violation*`, `fragment_scope_violation*`,
  `channel_vectors`, `check_hardware_limits`); 5 by nobody: `Tn` (alias module),
  `hoist_known_constant`, `gpu_lane_preamble_reduction`, `gpu_lane_all_reduce_simdgroups`,
  `maybe_default_schedule`.
- **SCH-31** (a, S) Unexport the four unused values; `Schedule.fused_accumulation` (500) is a bare
  alias of the Low_level one with one user (sketch_families.ml:527); `apply_classified =
  apply_typed` (6399) is one function under two names.
- **SCH-32** (a, S) Name the refusal keys `"privatize_guarded_scope"` (3357) and
  `"privatize_transfer_index_overflow"` (3430), literals a test matches
  (privatize_guarded_fp8.ml:340), as `privatize_index_vectors_check` (2760) already is.
- **SCH-33** (a, S) Name `` [ `Normal | `Zeros | `Solo ] `` (9339, 9452, 10275, 10561, mli) and
  derive `segment_kind` (10272) from it. **SCH-34** (a, S) Rename `Schedule.apply_op` (941),
  shadowed by `Low_level.apply_op` under `let open Low_level` (5844, 5929, 6009-6021).
- **SCH-25** (a, S) `stage_legality` and `apply_tensorize` take the whole `optop` and `assert
  false` (6787, 4770) although the caller destructured it; `scope_verdict` compares rendered
  messages as a multiset (7115-7127) because `fragment_scope_violation` derives no `equal`.
- **SCH-35** (a, S) Privatize's tile is tagged `Site "176:tensorize-acc-tile"` (3636), sharing 176
  with `176:stage-packed-tile` (1939); renaming re-promotes provenance_tag_inventory.
- **SCH-36** (b own; #2138) `max_unroll_copies = 4096` (92) is not a hardware limit; its comment
  (88-91) argues it bounds memory and time, which AGENTS.md does not accept as a reason. Keep,
  remove, or replace by #2138's per-schedule budget.
- **SCH-37** (b own) `packetize_scatter`'s nine numeric gates (10320-10355): `packet_size = 16`
  (16 positions in a uint32 word: arbitrary); peel `to_ < 4096` (arbitrary); `channels >= 32`,
  `rows >= 32` (warp-sized floors, unstated); `channels <= 1024` (plausibly CUDA's
  threads-per-block cap, hard-coded instead of read from `hardware_limits`); `positions >=
  packet_size` (derived); `rows <= 4096`, `tokens` in 128..4096, `rows * tokens <= 4_194_304`
  (scratch bounds, arbitrary). The code states none; the agent note (scheduling-and-autotune.md:12)
  says "caps bound scratch". Naming them is (a) S; deriving or lifting changes behaviour.
- **SCH-38** (b own) Config lifetimes mix module-level lazies (9729, 10737-10738, 10793, 10796)
  with per-call reads of eight keys (`cpu_schedule_channel_vectors` twice, 9176, 10855) under no
  stated rule. Which keys are process-lifetime?

#### Comments

schedule.ml: 272 lines carry an issue reference (verified); readers classified 83, about 65%
load-bearing. schedule.mli: 115 lines, 121 references, none to an open issue; doc:signature
1,156:288 lines (4.0). The interface reader classified all 121: 4 load-bearing, 8 used as a name,
7 history, 102 tags on a complete present-tense statement (removable if a tag is not counted as
"where a constraint is justified"). Ten essays hold 616 doc lines (53%): `Stage` 131-307 (177, a
per-field contract the fields lack), `Privatize` 309-407 (99, one paragraph, half a width proof),
`default_gpu` 1042-1097 (algorithm narration), `default_cpu` 1100-1127 (execution model); the
specification essays (`op_legality` 880-925, `Split_reduce` 509-553) stay.
- Load-bearing: mli:95 "classifies them rather than rejecting them (gh-ocannl-730)"; mli:993
  "the lanes recompute each pair's scalar preamble once per lane (gh-ocannl-1124)".
- Removable: mli:778 "(gh-ocannl-487, widened to every staged anchor by gh-ocannl-567)"; mli:1207
  "(Codex P2 on PR #279)".
- **SCH-39** (a, S) Stale or displaced (verified): 4441 cites `[staged_region]`, which exists
  nowhere; 10859 cites `Cost_model.bounded_work` (it is `fork_join_updates`); 4772-4774 belongs to
  `settled_on_device` (4817) and the Fuse_epilogue doc between them attaches to it; 839-846 sits
  above `coalesce_body` but describes `apply_op`'s mints (1044, 1201);
  docs/design/schedule-ir-optops.md:153 says CSE re-runs after `Stage`, 6383-6385 test `Partition`.
  In the .mli: `maybe_default_schedule`'s doc (1216-1222) says backend compile calls it and applies
  `default_cpu`; compile calls `maybe_default_schedules` and the singular applies `cpu_preset`
  (schedule.ml:10862-10869, verified); 645-652 says Autotune classifies by the refusal text (only
  `privatize_census.ml` does); 314-315 predates `restrict_keyword`.
- **SCH-41** (a, M) Interface doc pass: move the `Stage` essay into field docs, the Privatize width
  proof and the `default_gpu`/`default_cpu` narration into docs/agent-notes or docs/design with a
  pointer, strip the tag-only references. Reader's estimate: schedule.mli loses 300-400 lines.

#### Dead or near-dead code

- **SCH-40** (a, S) verified: `has_write` (2968) and `updates` (2969) are set only together with
  `write_sites` (3002-3004); `add ~depth:_` (7353) ignores the depth five call sites pass; the
  local `( let* )` at 9017 repeats 5571; `dry_run` (9726) aliases `Indexing.discarding_symbols`;
  `collect_units ?fold` (9360) and `group_units`'s three optionals (9836) have one caller each,
  which passes them all (reader-verified). `default_gpu`'s four optionals are test injection
  points: keep.

#### Suspected defects (not refactoring)

- **SCH-D1** Fuse_epilogue's sole-consumer check (4934-4937) uses `mentions_tn`, which recurses
  into `If { body; _ }` without its condition (4899, verified). A later statement reading `target`
  only in a guard passes, violating the documented precondition (4802); under `~shared`, `target`
  is then re-placed into workgroup-shared memory (5533-5535). Confirm with an `Ll_test` routine
  whose post-tail `If` condition reads `target`.
- **SCH-D2** `apply_typed` passes `~static_indices` to `start_application` (6363);
  `schedule_legality` (7269), `probe_opt_op` (6203) and `scope_verdict` (7097) do not, and
  Privatize bounds static symbols from it (2911-2921; absent = top, 3385). A Privatize needing a
  static range can read "apply failed" in `schedule_legality` yet apply. Latent: library callers
  pass Swap-only chains (autotune.ml:2839, 2862; sketch_families.ml:1403). Verified code.
- **SCH-D3** Stage mints at 2139-2148 and can still refuse at 2421 and 2637-2663 (2655, 2660 are
  ordinary refusals), against "before any tile is minted" (2016); the contraction mints at
  4438/4445, refuses at 4472 and 4482. A refused op applied without a hermetic copy leaves a tile
  in the caller's placements and traced store and consumes a tile id. Impact suspected.

#### Leave alone

- "Apply is the predicate" (probes at 6796, 7097, 7176, 7209, 7239, 8766, 9160); `init_last_first`
  and the last-to-first `Seq` order in `rewrite_loop*` (294-383), which number emitted names.
- Privatize's guard classification (3057-3175) and Fuse_epilogue's proofs (5013-5246).
- `agreement_ok` (7626), the crosscheck twin of the affine query; `launch_geometry_excess`'s row
  table (8153-8185), the one owner of the caps for gate and seeder.
- `Bail`/`Unfissionable`/`Opaque_stmt` control flow; `optop` as one type; refusal wording.

#### Editor's corrections

- #1463: reader 1 called plan/execute "the piece of #1463"; reader 2 showed there is no duplicated
  `legal` predicate. Merged into SCH-23/24 (hidden applications, fourth site) plus SCH-3 as the
  side-effect-free entry; mint-before-refuse moved to SCH-D3.
- #2573: five divergence points confirmed, two neutral at the only call site. Mint sites are eight,
  not six. Walkers are 22: `find_loops_env` dropped (reader 1 also listed it as leave-alone).
- Added a path-keyed dependency neither reader found: build-and-test.md:8238, parsed by
  config_key_scan.ml:1453. `fragment_scope_violation` is test-only (c_syntax.ml hits are comments).
- mli references: my 34-item sample read tags as load-bearing (29/34); I kept the interface
  reader's exhaustive four-way classification instead, which reports tags separately. Census
  numbers agree (96 = 59/3/29/5).

### arrayjit/lib/autotune.ml, sketch_families.ml and their interfaces

`autotune.ml` (13,582 lines) is the schedule search: about 7,200 lines of driver-free layers in
dependency order, then the functor `Make (D : Driver)` (7327-13552) and its one production
instantiation. `sketch_families.ml` (6,332) holds site detection, six schedule builders and the
family trees; `autotune.mli` (4,934) and `sketch_families.mli` (743) are the interfaces. The
top-level part is large for essential reasons and well factored (no definition over 160 lines in
3701-7326, no cross-group `let rec`); it has a co-location problem only. The size signal misled in
the other direction for `Make`: a column-0 scan cannot see that one nested definition,
`tune_in_stream_scope` (8975-13502, 4,528 lines, verified), is larger than any definition it lists,
with a 3,066-line match arm (10437) and a 2,380-line local closure `search ()` (11071-13450) over
84 refs and 10 tables (verified). `Make` barely uses its argument: 104 of its 6,226 lines carry a
`D.` token, about 70% sit in bindings that never name `D`, and about 35% (roughly 2,200 lines) do
not reach it even through another closure (editor's script over binding segments, +-5 points with
granularity). The most valuable change is staging `tune_in_stream_scope` (AT-3 to AT-6) after
hoisting the driver-free bodies out of `Make` (AT-2); the cheapest large win is `autotune.mli`
including `Sketch_families`' signature instead of restating it (AT-23, about 670 lines). Leave
alone the policy-constant layer (878-1472), the `Seam` hooks, the action menu and the predicate
layer of `sketch_families.ml`.

#### Seams

Lines are `autotune.ml` unless the row says `sf:` (`sketch_families.ml`).

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| Report types, decline accounting | 17-56, 314-750 | `outcome`, the 84-field `report`, `no_search_report`, round/finals records, crown line | timing types, `SC`, `Outcome` | `autotune_types.ml` (AT-24) | (a) M |
| Timing instrument | 83-312, 878-2496, `Seam` 1474-1639 | diagnostic streams, window policy, queued-depth fits, timing-call records, observers, calibration, test seams | `Backend_intf.backend_facts`, `Host_load`, `Outcome`; no `LL`/`Sched`/`SC`/`CM` (verified by grep) | `autotune_timing.ml`, included back | AT-1 (a) L |
| Search-policy scraps | 752-876 | finals selection, round expansion, three setting readers | `Utils` | stay beside `tune` | (c) |
| Dispatchability | 2497-2555 | `dispatchable`, `optop_family` | `LL`, `SC` | `Schedule_cache`/`Low_level` (AT-15) | (a) S |
| Privatized flavor, split-reduce sites | 2557-3037 | `privatize_extension`, `sr_site`, `split_reduce_sites` | `LL`, `Sched`, `collect_gets` | sibling of `sketch_families` (AT-7) | (a) M |
| Cost-model readings, ranking tail | 3039-3859 | 24 `model_*` readers, 14 `ranking_*` accessors, `segments_legs`, `segments_ranking` | `CM`, `Backend_intf.untimed_limits` | `autotune_ranking.ml`, last step of AT-7 | (a) M, scan re-point |
| Candidate specs, labels, explain types | 3861-4111, 4319-4420, 4540-4692, 7027-7068 | `spec`, `form`, `seeded_plan`, label renderers | `SC`, `Sched`, Sketch_families | AT-7 | (a) M |
| Calibration telemetry | 4113-4317 | TSV rows, bound audit, warn-once set | `envelope`, `CM.Calibration` | AT-7 (cleanest cut) | (a) S |
| Seeding enumeration, replay | 4422-4538, 4694-4893 | `search_seeding`, `seeded_replay` | specs, labels | AT-7 | (a) S |
| Action menu | 4895-5238 | `menu`, `share_cap`, three loop walkers | only `LL`, `SC`, `Sched`, `Idx` | AT-7 (first step) | (a) S |
| Placement surface, flip policy, model-default types | 5240-5795 | `family_profit`, `rank_flip_candidates`, `model_family_search` | type `report`, Sketch_families | AT-7 | (a) M |
| Seeded untuned default | 5797-7025 | gate, candidate judgment, decisions, plan, anchors | ranking tail, labels, replay | AT-7, with the ranking readers; AT-7 order: menu, telemetry, specs and labels, replay, this | (a) L |
| Search seams, utilities | 7070-7221 | six `Seam.t` hooks, `call_budget`, `with_timing_state_restored` | `Seam` | stay, outside `Make` | (c) |
| `Driver` | 7223-7325 | 5 types, 44 vals | `Ir.*` | #852 owns it; AT-24 states it once | (b) #852 |
| `Make`, functor level | 7327-8974 | 30 definitions, 1,648 lines, about 1,000 of them driver-free: `model_selection` (519; `ctx` used only at 8491, 8527), `model_explain` (217; one driver call, 8705), the transform construction in `compile_candidate_gated` (about 180 of 261), the `form`-only helpers 7490-7524, 7856-7867, 8596-8602 | `D` on 49 lines | those bodies to top level; `Make` keeps the wrappers that lower and call `D.compile_outcome` | AT-2 (a) M |
| `tune_in_stream_scope` | 8975-13502 | one definition | see Oversized | staged functions | AT-3..AT-6 |
| Entry points, `Context_driver` | 13507-13582 | `tune`, `tune_deferred`, `include Make (Context_driver)` | `Context` | stay; moves with #852 | (b) #852 |
| sf: site detection, interchange, sink | 227-680, 847-884, 974-1493 | site types, detectors, `reduction_sink` | `LL`, `Idx`, `Ir.Affine` | part behind a facade (AT-10) | (a) M |
| sf: gates and predicates | 78-225, 691-819, 886-972, 2655-2992 | capability gates, pad/mask, packing shape | site types, `Sspace` | third module: builders and trees both need it | (a) S |
| sf: geometry | 1495-2292 | companion, zero and launch geometry | sites, predicates | AT-10 | (a) M |
| sf: builders | 2294-2653, 2994-3684 | six `*_sketch_schedule`, `sketch_schedule` | all above | AT-10 | (a) M |
| sf: `Family_decision` | 3686-3878 | decision datum, `level`, `to_label` | `Sspace` | own file, trivially | (a) S |
| sf: family trees | 3880-5692 | `matmul_flavor_tree`, `conv_family_tree` | all above | cut per pipeline first (AT-9) | (a) L |
| sf: seeding, lifts, traffic floors | 5694-6332 | `family_seeding`, three `lift_*`, floors | trees, decisions | AT-10; lifts to `Schedule_space` (AT-19) | (a) S |
| `schedule_space.ml` | 1-173 | tree type and `search` | - | leave | (c) |

Glue. Every dependency is backward in file order and nothing is tied by `let rec ... and`; the
one `type ... and` knot is `seeded_start`/`seeded_plan` (3988-4000). Top-level mutable state is
encapsulated (DLS keys 115-132, `Seam` 1479-1490, the warn-once set 4149-4157; sf: one DLS key
3669, one lazy 3910). Inside `Make` the glue is `type compiled` (7475-7484), functor-local only
through `cctx : D.ctx; routine : D.routine`; helpers reading only `.form` leave once they take the
form. Driver-free types, exceptions and process-wide state stay outside `Make`
(docs/agent-notes/scheduling-and-autotune.md:3947-3951).

A split must also touch: `(modules autotune sketch_families)` and the `seeded-plan` marker
(arrayjit/lib/dune:361-365); `test/operations/limits_field_classes.ml:24-33,1459-1506` (a
name-based call graph over autotune.ml's top-level bindings, and "only autotune.ml references the
accessor": it constrains the ranking readers' move and every hoist out of `tune` that introduces a
top-level name); `env_var_deps.ml:2788-2791` (`search_home`, `search_functor = "Make"`);
`test/support/cache_dir_scan.ml:386,410`; `refusal_control_manifest.ml:671-679`;
`kernel_exec_scan.ml:170-201` (`Autotune.Make.<fn>` by name); `digest_completeness.ml:63`;
`resource_fault_inventory_scan.ml:13`, which parses autotune.mli itself for `Autotune.Seam`,
`on_candidate_measured` and `with_uncontended_test_windows` (it must follow an `include` if AT-1
moves them); `tools/test-affected-tests.sh:2710`; `schedule_refusal_scan` reads sketch_families.ml
(test/operations/dune:16005-16021); `dead_export_scan` censuses any new module without an .mli.
236 test files reach everything as `Autotune.x`, so each new unit is `include`d back.

#### Oversized definitions

| definition | start | lines | essential or decomposable (the cuts) | ID | class |
|---|---|---|---|---|---|
| `tune_in_stream_scope` | 8975 | 4,528 | decomposable: sequential phases glued by refs; plan below | AT-3..AT-6 | (a) L |
| its arm `None, None, None` / `search ()` | 10437 / 11071 | 3,066 / 2,380 | same; base indentation 10-12 columns, deepest 42 | AT-5 | (a) L |
| sf: `matmul_flavor_tree` | 3970 | 1,152 | over a ~12-field context record: prelude 3983-4099; GPU scalar blocktile 4101-4225; CPU blocktile 4226-4263; GPU tensor-core 4276-4597; CPU register-tile 4598-5071 (whole-triple 4678-4737, packed 4747-5065); batch twins 5085-5098 | AT-9 | (a) L |
| `calibrate_and_time_from` | 1835 | 642 | four stages over 9 refs: probe state 1838-1917; depth decision 1921-2279; time window + retry 2319-2371; host-load attribution 2378-2434 (lifts today, no record); record assembly 2435-2473. First derive `calibration_launches` from `probes_ended` instead of threading `calibration_dispatches` through about 30 returns | AT-8 | (a) M |
| `model_selection` | 8074 | 519 | `select` 8236-8389, `transforms` 8390-8464, placement pre-search 8483-8583 (the only driver part: 8491, 8527) | AT-2 | (a) M |
| sf: `conv_family_tree` | 5225 | 464 | `cpu_leg` 5293-5452, `gpu_leg` 5454-5661, root 5664-5687 | AT-9 | (a) M |
| `try_spec` core | 11236 | 352 | bound gate 11240-11251; compile 11285-11323; window arms: hopeless 11353-11381, refused 11391-11429, admitted 11430-11537; failures 11538-11586 | AT-5 | (a) M |
| `compile_candidate_gated` | 7572 | 261 | transform construction 7604-7784 (no `D`) vs compile and decode 7792-7832 | AT-2 | (a) M |
| `segments_legs` | 3565 | 238 | argument resolution 3572-3623; occupancy 3664-3709 lifts as `kernel_occupancy`; census 3721-3758 | AT-11 | (a) S |
| `model_explain` | 8695 | 217 | `explain` 8707-8765 is a pure legs-to-record copy; one driver call (8705) | AT-2 | (a) S |
| `sweeper` | 12129 | 194 | results 12170-12209; `beats` 12217-12241; join 12256-12282; bare replacement 12283-12313 | AT-5 | (a) S |
| `split_reduce_sites` | 2851 | 182 | `single` 2895-2912 and `pair` 2918-2956 are Option-bind pyramids | AT-15 | (a) S |
| sf: `detect_conv_procedural` / `_affine` | 974 / 1126 | 152 / 144 | one classifier written twice | AT-9 | (a) S |
| `report` type, `no_search_report`, `menu`, `time_routine`, sf: `Family_decision`, the six builders | 376, 546, 5107, 7348, sf:3702 | 94-178 each | essential: flat public record, one literal, shallow enumerators, one protocol | - | (c) |

Staged decomposition of `tune_in_stream_scope` (one plan from the two readers; every step is
behaviour-preserving and its own commit; 1 and 8 are move-only, 3-6 introduce the records):

1. No record needed: the `form`-only helpers (`flat_schedule`, `is_fissioned`, `spec_of_form`,
   `saved_is_tensorized` 9901-9920; `is_device_memory` 9972-9977; `has_shared` 10050-10052;
   `outcome_verdict` 9203-9207) and the line formatting at 9175-9187, 9232-9242, 10070-10077 become
   top-level functions of `form`, `compile_record`, `report`, `link_floor`.
2. AT-3: build the search report in one function; removes three mirror counters.
3. AT-4 (a, M), steps 3-5. Record `search_settings`: 8983-9062, 13 knobs, no `D`.
4. Record for call instrumentation and the report sink, 9063-9375 (budget clock, compile-cost
   projection, progress lines, `costed`; `sealed`, `emit_report`, `finish`, `raise_pre_search`):
   glued by ten refs, it moves as one value.
5. Record `base`, what 9444-9856 computes (`limits`, `capabilities`, `base_opt`, `canon`,
   `base_digest`, `key`, `use_cache`, `reuse`, the seeded plan, `search_shape`, `search_ctx`).
   The prologue stages then become functor-level functions: base compile 9500-9624, timing
   snapshot 9635-9678, cache identity 9684-9856, lineage refusal and floor probe 9961-10100, cache
   replay 10101-10380, abandonment replay 10384-10397; the body keeps the five-arm dispatch
   10398-10436. About 55 prologue bindings are read after 10450, hence this order.
6. AT-5 (a, L), steps 6-8. Records `search_env` (3-5 plus `ctx`, `comp`, `bindings`,
   `static_indices`, timing and beam settings) and `search_state` (62 refs and 9 tables declared
   in 10437-11070, 22 refs and one table inside `search ()`); every reader changes `!x` to a field.
7. AT-21: remove the side channels (`last_attempt`, `in_playoff`, the `sweeper` flag pair) and
   rename the three shadowing `try_spec` layers (11236, 11597, 11655) before lifting.
8. Lift the phases in order as `env -> state -> ...`: baseline 10457-10650; attempt machinery
   11085-11669; seed enumeration 11670-11937 and the cache store 13126-13193 (driver-free: they
   can leave `Make`); finals 11939-12104; sweepers 12105-12529; single-phase dispatch 12530-12640
   (shape unchanged, #1138 owns it); recombination and playoff 12641-12889; rounds 12890-13054;
   beam finals 13055-13125; ship 13336-13449.
9. AT-6: the search returns `(report, ship)`; `tune` and `tune_deferred` order the two.

Oracle: the 49 `test/operations/autotune_*` tests, `padded_conv_cache`, `flip_abandonment`,
`placement_store`, `link_delta_parity`, `tune_footprint_default`, the wrapped-driver tests
(`autotune_nothing_timed`, `hip_scratch_tune_survives`, `metal_hang_declines`,
`wait_bound_declines`), `@test/operations/scans`, `@train` members using `Train.tune_placements`.

#### Duplication and restated facts

- **AT-3** (a, S) The 84-field `report` record (376-506, count verified) is written out in full
  four times: `no_search_report` 546-637 <-> `hit_report` 10184-10316 <-> `partial_report`
  10921-11008 <-> `completed_report` 13240-13334. The last two differ only in `outcome`, the winner
  source and three counters read two ways with equal values (11725, 11726, 11866; editor's diff).
  `hit_report` repeats 57 fields of `no_search_report` verbatim and can be `{ (census ()) with
  ... }`, as 10408 and 10420 already are. Est. 150 lines removed.
- **AT-11** (a, M) The 10-13 ranking readings are spelled one argument or field at a time at nine
  sites under two vocabularies: `segments_legs` 3565-3568, `segments_ranking` 3813-3821 <->
  `seed_gate.Ranked` 5822-5833 (`cache_rate`, `scalar_rate`, `matrix_rate`, ...), `seed_gate_tag`
  5844-5856, `seeded_default_gate` 5915-5933, `seeded_ranker` 6451-6465,
  `seeded_segment_judgment` 6519-6568, `selection_tag` 6840-6852. One `ranking_rates` record with
  a from-limits constructor and a tag renderer; keep the absent-vs-explicit-none distinction
  (3570-3571, 6464) and the tag text (5863-5876), which is search-shape identity. Est. 120-150
  lines. Overlap: the cost-model section owns "`Cost_model.ranking_seconds` is test-only while
  production assembles the score in `Autotune.segments_legs`"; this record is the Autotune half.
- **AT-12** (a, S) The hermetic copy `{ o with traced_store = Hashtbl.copy ...; optimize_ctx =
  copy_optimize_ctx ... }` is written 13 times (verified): autotune.ml:2631, 2785, 3053 <->
  sketch_families.ml:1410, 3588, 3651 <-> schedule.ml:6217, 6792, 7093, 7235, 7259, 8762, 9154;
  two variants at autotune.ml:4871, 6422. One `Low_level.hermetic_copy`. Est. 45 lines. See AT-D4.
- **AT-13** (a, S) `choose_seeded_candidate` (6138-6220) is two functions behind `score : _ option`
  and `eager_validate`; `~validate` is `true` at all three calls (6241, 6514, 6576, verified) and
  `seeded_ranker ~accum_prec` is discarded (6454). Split into first-viable and best-ranked; drop
  both parameters and the branches they guard (6151, 6158, 6169).
- **AT-14** (b, own: should a test-only export pin the production rule?) `seeded_params_judged`
  (6221-6241) nearly copies `seeded_segment_judgment`'s `Min_reduction` arm (6496-6518) and has no
  production caller (verified); four test files pin it. Unifying changes its unrated case (6229).
- **AT-15** (a, S) Small restated helpers at top level, about 200 lines together: three observer
  chains 1730-1753 <-> 1764-1789 <-> 1814-1828; `cache_bandwidth_override` 3277-3290 is
  `parse_rate` 3295-3307 inline; `axis_type_is_hardware` 2518-2520 <-> `LL.hardware_kind_of_axis`;
  `selection_tag`'s `rate`/`set` 6808-6811 <-> 5857-5862; the calibration row 4267-4283 <->
  4301-4317; the empty seeded plan 6749-6755 <-> 6757-6763 <-> 6912-6918; the seeded-fission call
  x4 (4735, 4755, 4800, 6667); "apply on a scratch copy, `None` on `Cause_at`" x8; the GPU block
  menu 6311 <-> 11854; `?census` naming a hook (4467) and a bool (6587); `optop_family` 2540-2555
  beside `Sched.optop_label` (schedule.ml:6023).
- **AT-16** (a, S) Inside `Make`: `release_quietly` 8022-8025 <-> 9298-9302 (identical, verified)
  and `report_or_release` 8028-8034 <-> 9307-9313; the untuned-default policy 8036-8057 <->
  9388-9431 <-> 11037-11069; four copies of the prelude match in `compile_candidate_gated`
  7666-7691; `model_explain` re-derives `model_selection`'s incumbent and searched program
  (8228-8254 <-> 8782-8806). Est. 90 lines.
- **AT-17** (a, S) Inside the search: run-failure settlement 11538-11586 <-> 12027-12049 <->
  10545-10558; window-reached family counters 11397-11413 <-> 11442-11477; `admit` 10847-10852
  <-> `round_admit` 13022-13027. Est. 65 lines.
- **AT-9** (a, L) Blocks the matmul and conv trees both spell (sf): register-tile twin level
  4638-4673 <-> 5351-5371; depth-twin judgment 4542-4591 <-> 5588-5629; workgroup-memory floor
  4328-4383 <-> 5517-5543; the full `sketch_params` literal 4026-4049 <-> 5267-5290; the CPU
  register-tile precision gate 166-183 <-> 5297-5314 (near-identical). The two conv detectors
  share 124 of about 147 lines in order (986-1124 <-> 1141-1268, editor's diff); extract
  `classify_conv` as `classify_matmul` (380) already is. Est. 300 lines; leaf order is pinned by
  the `sketch_family_tree` and `conv_family_tree` goldens.
- **AT-18** (a, S) Facts restated across modules (sf): the `Sched.Stage { 9 fields }` literal x9
  (2397 ... 3418) with no smart constructor beside `split`/`tensorize`; pipeline depth `1..2`
  (4548, 5594) <-> schedule.ml:1672-1679; the `cc_parallel_grid`/`cc_parallel_chunks` parse
  3910-3930 <-> cc_backend.ml:506, 830; `model_default_tensorize` default at autotune.ml:6976 <->
  schedule_cache.ml:703.
- **AT-19** (a, M) Three identical tree walks `lift_*` (sf 6041-6093) become one
  `Schedule_space.lift_where`; two find their exclusions by witness-string prefix (6069, 6087)
  though 6048-6049 says prose must not be identity. A typed policy tag on `Excluded` fixes both.

#### Hidden passes and flags that do two jobs

- **AT-20** (b, #852 for the `Driver` surface, #1000 for the phase boundary) The base compile
  (9559-9603) calls `D.compile_outcome` with a transform that always raises, to obtain a lowering
  and fill the reuse cell; the outcome is decoded through five refs (9543-9558, 9618-9624,
  9730-9738). `compile_candidate_gated`'s gate (7578-7602) unwinds the same way. Wanted: a
  lower-only driver member.
- **AT-6** (a, M) `~defer` (8975) is read at six sites (9356, 10137, 10318, 13420, 13445, 13497);
  13497-13502 re-spells `finish` (9355-9362) and 13445 makes the report's `outcome` depend on it.
  The two orders are a real contract; the flag is not needed to express them. Settle
  `deferred_compiles` (13550) in the same change: its one reader is a test, and
  lib/train.ml:837-842 recounts the same compile.
- **AT-21** (a, M) Side channels in the search: `last_attempt` (11089) carries why `try_spec`
  returned `None` (read 12186, 12203, 12514); `in_playoff` (10753) restates the progress phase
  (12843); `sweeper ?seeded_cut ~finals` carries one bit in two parameters (12359, 12426, 12571);
  `fs_composite` is assigned at six sites and saved and restored at 12675-12716. A verdict
  variant for `try_spec` and one phase variant replace them.
- **AT-22** (b, own: does the reporting census belong in the ranking function?) `segments_legs
  ?count_transactions ?price_direct_loads` each have one `true` caller (8712, 6465).

#### Interface hygiene

- **AT-23** (a, M) `autotune.ml:8` includes `Sketch_families`, and `autotune.mli` restates its
  interface by hand: 65 of the 67 items (56 of the 58 top-level ones: 45 of 47 vals, all 10 types,
  `Family_decision`; all but `matmul_mma_scope` and `collect_gets`), about 670 lines at 162-1084.
  Only `coalesce_layout` (162) and `pad_role` (815) carry a type equation. No source spells
  `Sketch_families.x` in code (verified). `include module type of struct include Sketch_families
  end`, one doc per item.
- **AT-24** (a, M) Types are stated twice by necessity: about 413 type code lines plus `Driver`
  (autotune.ml:7225-7325 <-> autotune.mli:4153-4282), with diverging prose (`mc_excluded`'s doc
  sits on `mc_placement_rank_ms` at autotune.ml:5648-5651; the .mli has it right). A types-only
  `autotune_types.ml` without .mli states them once; `dead_export_scan` then censuses it.
  `Make`'s result is already stated once (autotune.mli:4285-4921, 4933); keep that shape.
- Export census (reader-verified script; the "nobody" class re-verified by `git grep -w`): of 234
  vals outside `Driver`, 29 are used by lib/ (train.ml, calibrate.ml), 54 only by bin/ and
  benchmarks/, 138 only by tests and tools, 13 by nobody. Of the 84 `report` fields, 24 have a
  reader in lib/, 39 only in tests.
- **AT-25** (a, S) autotune.mli has six headings for 210 top-level vals; group it by audience
  (search API, report, policy seams for tests, driver). 74 of the 138 test-only vals do not say so.
- **AT-26** (a, S, belongs to #1833) Exports nobody outside uses (verified): `Driver.sync`
  (autotune.ml:7293, mli 4248; the only one of 44 members never called as `D.`), and the vals
  `coalesce_reduction_pair`, `ranking_{mma_rate, device_gather_rate, transaction_rate,
  workgroup_capacity, staged_copy_rate}`, `family_profit_of_report`, `site_reduction_extent`,
  `seeded_params_judged`, `lineage_identity`, `matmul_precedence_witness`, `coalesced_seeding`,
  `Family_decision.compare`.
- **AT-27** (a, S) Test fixtures in the library (test-only, verified): `sample_min` 966,
  `queued_batch_depth` 1249, `refine_queued_batch_depth{,_between}` 1388-1397 with two helpers,
  `calibrate_and_time` 2485, `extend_with_privatize` 2652. Move to test/support.
- **AT-28** (a, M) Stringly-typed fields with a closed value set: `compile_record.compile_stage`
  and `compile_verdict` (1806-1808; 12 literals in `tune`), `round_moves.round_expansion_rule`
  (327; `type round_expansion` exists at 768), progress phases (11076 ... 13093). Tests compare
  the strings, so a variant with a name function is test-visible.
- **AT-29** (c: public shape read from about 60 test files) Nesting `report`; `sketch_params` as
  a sum type instead of 21 flags; the `~is_gpu ~is_cpu` pair; `?min_reduction` beside `?seed_gate`.
- User-reachable untyped raises are listed under AT-D2.

#### Comments

Lines with an issue reference: `autotune.ml` 740, `autotune.mli` 521, `sketch_families.ml` 312.
Readers' samples put the .ml files at roughly half load-bearing (23% in 3701-7326, 55-62%
elsewhere); in the .mli 3 of 100 are load-bearing and 89 are tags on correct present-tense text.

- Load-bearing: autotune.ml:1492 "gh-ocannl-1352: one search at a time, process-wide. The compile
  path a search drives was never made safe for two domains at once"; autotune.ml:5813 "CUDA and
  HIP only: the backends where the contraction sketches were measured (gh-ocannl-1183)."
- Removable: autotune.ml:9296 "A helper rather than the ad-hoc guard this started as, because "is
  this call wrapped?" produced its own review finding once already."; autotune.ml:4976 "(PR #424
  review round 2, correcting a first attempt that dropped such loops wholesale)".
- **AT-30** (a, M, comment-only) Delete narration and review-round citations (38 lines in
  autotune.ml, 14 in sketch_families.ml, about 27 sites in autotune.mli). Re-home displaced
  comments (autotune.ml 823-838, 3410-3412, 3549-3551, 4459-4463, 5494-5517, 5935-5939, 6482-6485,
  9008-9012, 9144-9147, 9246-9255, 9941-9944, 10027-10044, 11077-11084; sf 1707-1758, 2119-2127,
  3893-3903, 5106-5117). Fix stale names (verified): `Tune_crown` autotune.ml:663, `seed_specs`
  11080, `cache_replay_compile` autotune.mli:3753 (the stage is `cache_replay_relink`), `[backend]`
  autotune.mli:2980, `{!launch_geometry_refutation}` sketch_families.mli:415, `conv_seed_judgment`
  in the agent note :3870, the sf header 6-9 and 3793-3794. Name `Driver` members, not
  `Context.*`, in comments inside `Make`. History inside runtime strings (sf 4575, 5616, 2003)
  re-promotes goldens if edited.
- **AT-31** (a, S) Six measurement paragraphs are owned three times (autotune.mli:1363-1380,
  2028-2037, 2592-2603, 3481-3491, 3509-3520, 3913-3919; the agent note; autotune.ml), and
  `time_routine`'s 116-line doc (4554-4669) narrates the calibration the note specifies. The note
  owns them; the interface points. Bare `(gh-ocannl-N)` tags on complete sentences are (c) as a
  dedicated pass (about 1,000 lines touched); they go when AT-23/AT-24 merge the docs.

#### Dead or near-dead code

- **AT-32** (a, S) Verified dead: report fields `seeded_single_fallbacks` (447),
  `split_reduce_backdrop_fallbacks` (456) and `round_entry_moves.entry_ms` (320), written and
  never read; `?on_leaf` of `pinned_sketch_transform` (7995), never passed;
  `Schedule_space.placement` (schedule_space.ml:5); `let hermetic = sr_hermetic` (2853).
  Reader-verified, and stated by the code's own comment at 9742-9744: the baseline-release hook
  before the search (9292, 9365, 9408, 9754, 10024; `release_baseline ()` at 10118, 10181, 10406,
  10414, 10417, 10432) releases nothing, since both base-transform branches raise (9576-9602).
- **AT-33** (b, own: #1138 and #1698 decide) The staffed-singles strategy is default-off
  (utils.ml:851), set only by four tests and benchmarks/gh1525_reuse_ab.sh, and carries the
  `finals:true` sweeper path, `sketch_sweeper` 12357-12385, the dispatch arm 12607-12639 and seven
  report fields: roughly 350-450 lines (reader-verified).
- **AT-34** (b, #1463) The procedural matchers and site-equality checks (sf 516-532, 649-658,
  974-1124, 1270-1299, about 215 lines) run only under `legality_crosscheck`. The one test that
  sets it (test/operations/cpu_fork_join_chains.ml:33) names no sketch detector (suspected dead).
- **AT-35** (c: parked with stated reasons) `seeded_hopeless_cut` (7144, one test sets it),
  `auto-legacy` (5897), `Schedule_space.Unknown` (never constructed by the library, verified), the
  unreachable pad-gate arms (sf 2588, 4135-4140), the constant `batch_decision.target_ms`.

#### Suspected defects (not refactoring)

- **AT-D1** (verified) The hopeless-window log line at autotune.ml:11373-11375 contains two runs
  of about 28 spaces inside the message, left by a re-wrapped line continuation. No golden pins it.
- **AT-D2** (verified sites) A malformed config value has four outcomes: `tune_flip_ordering`
  accepts any string as `Profitable` (5399-5406); `model_default_placements` raises a bare
  `Failure "Int.of_string"` (8484); `autotune_timing` raises `Invalid_argument` (241, pinned by
  autotune_timing_modes.ml:1727-1730); neighbours raise `Utils.User_error` or
  `Invalid_config_value`. Confirm by setting each key to a typo.
- **AT-D3** (verified sites) Catch-alls that hide a user error: `append_calibration_row` (4189-4192,
  `with _ ->`, reported only under `autotune_log`); `try Ir.Tnode.num_elems tn with _ -> 0`
  (2883); `mma_peak_leg` turns any exception into `Mma_peak_unavailable` (3138, 3228). Confirm
  with an unwritable `autotune_calibration_file`.
- **AT-D4** (suspected) Probes copy the traced store shallowly (`Hashtbl.copy`, the 15 sites of
  AT-12) while candidate compiles use the record-level `LL.copy_traced_store` (autotune.ml:7609,
  lowering_reuse.ml:25), whose comment (low_level.ml:14167-14169) says record copies are what stop
  writes leaking between siblings. Confirm: does any schedule operation mutate an existing record?

#### Leave alone

- The policy-constant layer 878-1472: about 60 small pure functions that device-free tests pin.
- `Seam` and the test seams (1474-1639, 7070-7144): one value per domain, outside `Make` by rule.
- `outcome` (28-55), the action menu 4895-5238, the flip policy 5288-5619: dense, each line a
  stated decision; exhaustive matches without wildcards on purpose.
- `time_routine` 7348-7473; the exactly-once report and release contract 9218-9375; `Make (D :
  Driver) : sig ... end` plus `include module type of Make (Context_driver)` in the .mli.
- The three-layer `try_spec` decoration (rename, do not merge) and the 18 `release_candidate`
  sites: each is a distinct exit of a candidate's lifetime.
- sf: the predicate layer 2655-2803 and 886-972; the six builders as separate functions;
  `Family_decision`; the `refuse` / `(* invariant: *)` discipline and its scan.
- Search constants (`max_queue_depth`, `sr_out_max`, `max_actions_per_unit`,
  `max_grid_fold_extent`): policy with stated derivations, not limits on user programs.

#### Editor's corrections

- Extent: `tune_in_stream_scope` ends at 13502 (4,528 lines); one reader's 13506 / 4,532 included
  the next definition's comment. The "84 refs" are the whole arm's (62 before `search ()`, 22 in).
- Driver use: the readers gave 61% of 7327-8974, "29 lines" for the prologue and 27/39/35% for
  the tail on three different bases; the single figure above is from one script over all of `Make`.
- `Driver` has 44 vals and 5 types (reports said 45 and 49). The three counts of the restated
  interface (45 of 47, 56 of 58, 65 of 67) are one fact counted without the module, at top level,
  and with `Family_decision`'s nested items.
- `legality_crosscheck`: "no test sets it" was wrong (cpu_fork_join_chains.ml:33); kept as
  suspected. Staffed singles are also set by a benchmark script. `~defer` is not confined to
  `finish` as one reader said: six read sites.
- Dropped: `tune`'s `invalid_arg` for a foreign `timing_ctx` (9456) as a missing report (it is a
  documented precondition, autotune.mli:4727); "identical" for sf 166-183 <-> 5297-5314.
- Added scans the reports missed: `resource_fault_inventory_scan`, `kernel_exec_scan`,
  `digest_completeness`, `env_var_deps`' `search_functor`.

### arrayjit/lib/c_syntax.ml and c_syntax.mli

`c_syntax.ml` (11,733 lines) is the C-family code generator shared by cc, CUDA, HIP and Metal: a
config-free pre-functor layer (1-3686: censuses, dialect vocabulary, the 64-member
`module type C_syntax_config`, identifier hygiene, compile probes, diagnostics, `Pure_C_config`),
the renderer `module C_syntax (B : C_syntax_config)` (3687-11495) and `module Compile_driver`
(11502-11733). The size signal is partly misleading. Verified: the functor never branches on
backend identity (no backend name, `backend_name` or `*_facts` in 3687-11733; it asks capability
members), it exports 11 values and one abstract type (c_syntax.mli:1402-1460), and every typed
decline is inventoried by `render_decline_inventory`. What is not essential is the packaging:
972 lines are stated twice (.ml and .mli), 85 of the ~149 functor definitions ahead of the
printer never reach `B`, and one 30-member `let rec` (7164-10618) holds 3,455 lines of which 13
members and the 615-line `Tile_mma` arm need no recursion. The most valuable change is the
interface-only `c_syntax_intf.ml` (CS-1, about 900 lines gone); the second is cutting the `pp_ll`
knot (CS-7). Leave alone the `For_loop` strategy dispatch with its `rendered_loop` witness
(7232-7327, 6995-7010), the scalar-operator layer already outside the knot (`pp_scalar_op
~operand`, 4110-4321) and the refusal ladders (`try_warp_reduce` 9901-10023, the register tile's
`no_test` rules 8052-8209), whose restructuring belongs to #1463.

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| census types + 5 censuses | 136-887 | mma/peel/render/volatility/grid census: types, 17 DLS cells, summaries, `with_*` brackets | Low_level types, Ops, Tnode | `render_census.ml` (types to intf) | CS-2 (a) M |
| dialect vocabulary + config signature | 889-1611 | `mma_*`, `async_copy_syntax`, `select_blend`, guard/probe dialects; `C_syntax_config` (64 vals) | PPrint, Ops, Low_level, Backend_intf | `c_syntax_intf.ml` (no .mli) | CS-1 (a) M |
| `codegen_capabilities` | 1613-1713 | config -> `Backend_intf` record; three acceptance closures | signature | stays beside signature | - |
| identifier hygiene, literals, conditionality contract | 1715-2104, 2537-3115 | `op_syntax_idents`, derivation templates, keyword/reserved tables (~430 lines of data), `c_float_literal`, `operand_conditionality_violations` | Ops, PPrint, vocabulary | `c_idents.ml` | CS-3 (a) M |
| probes, diagnostics, token scan, cc macro names | 2106-2535, 2594-2617, 3117-3311, 3494-3633 | `Param_guards`, `Result_type_probes`, `codegen_bug_claim*`, `missing_include`, `Source_tokens`, `vec_widen_macro` | dialect tags, Schedule_outcome | own files; macro names to `Builtins_cc` | CS-3 (a) M |
| default dialect | 3313-3492 | `Pure_C_config` (one default per member) | all of the above | stays | - |
| B-free functor layer | 3713-3746, 4572-4727, 5164-5246, 5993-6166, 6751-6835, 6982-7160 | `render_ctx` + satellite types, offsets, storage/addressing, census capture, printer prerequisites (84-85 defs, ~1,280 lines) | top-level census cells, Low_level, Affine | above the functor, same file | CS-4 (a) M |
| scope-local precision census | 4323-4566 | `rng_scope_ids`, `accum_scope_ids`, three side tables | `B.procs`, Low_level predicates | one pure pass (in Low_level) | CS-14 (a) M |
| GNU-C vector spelling | 5373-5991 | `vec_bridge`, `vec_acc_*`, `vec_fma_builtin` (13 of 18 B-free) | `typ_of_prec`, `convert_precision`, `binop_syntax` | own module, those 3 as args | CS-5 (a) M |
| prelude assembly | 5052-5162 | `filter_and_prepend_builtins`, `prepend_builtins_to_text` | 2 members, probes | same file, above functor | CS-4 (a) M |
| pool-parallel Grid analysis | 6168-6667 | `iter_local_accesses`, `parallel_grid_safe`, `collect_parallel_grid` | 3 members, top-level knobs | own module; where it lives is #1463 | CS-6 (a) M; CS-20 (b) |
| statement printer knot | 7164-10618 | `pp_ll` + 29 `and` members | everything above | core of 5 members + callbacks | CS-7 (a) L |
| render context + kernel params | 10619-10877 | `create_render_ctx`, `store_order`, `derive_kparams` (no ctx) | ctx type, Grid analysis | stays | CS-18 (a) M |
| procedure assembly | 10879-11494 | `compile_proc_units`, `compile_proc` | all; Low_level validators | named steps | CS-9 (a) M |
| `Compile_driver` | 11497-11733 | `render_batch`, `binding_race`, test-only `drive`/`compile`/`compile_batch` | config functor; non-exported functor members | stays (BE-4) | - |

Glue: the pre-functor groups share no `let rec` or mutable state across groups and none depends
on the functor, so their moves are cycle-free. Inside the functor the glue is (i) the `let rec`
chain 7164-10618 (CS-7); (ii) `render_ctx` threaded as `(f ctx) args` (133 sites, a residue of
the globals it replaced); (iii) functor-level state computed from `B.procs` at application
(`accum_scope_ids`, copied into the context at 10672 and mutated at 10213), which is why
`Compile_driver` re-applies `C_syntax` per compile (11552, 11569, 11683; see CS-10). Hoisting
inside c_syntax.ml touches no scan; a new FILE must also re-key, verified:
test/operations/render_decline_inventory.ml:67 (`renderer_file = "c_syntax.ml"`: every
`Cause_at (Backend_codegen, _)` must stay in that file or the constant becomes a list),
test/support/codegen_stage_modules.ml:17 (every new config-reading module registers there),
provenance_tag_inventory.expected:31-49 and :196, config_scan_lexing.ml:654,
digest_completeness.expected:6, codegen_text_inventory.expected (20 `C_syntax` declaring paths),
the `ir` module list (arrayjit/lib/dune:140) and the per-file `OCANNL_LOG_LEVEL_C_SYNTAX` gate
(dune:72). A new module without an `.mli` puts its document-returning values on the emitter
frontier (`Emitter_frontier` reads compiled interfaces).

#### Oversized definitions

| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| `module type C_syntax_config` | 1043 | 570 | flat, ~85% doc; groups into `include`d sub-signatures (naming 1051-1114, operators 1145-1189, precision policy 1191-1251, hardware/workgroup, SIMD 1361-1412, MMA 1447-1572, logging 1116-1143 + 1590-1610), flat for implementers | CS-1 | (a) S with the intf move |
| `let rec pp_ll ... and debug_float` | 7164 | 3,455 | 30 members; recursive SCC is 16 members (3,292 lines); 13 members (8803-8964, 162 lines) call no SCC member; back edges into `pp_ll` are three calls: `body_doc` 8563, `try_localize_serial_reduce` 10264, `pp_scalar_unprobed` 10338. Cut: hoist the 13 as plain `let`s; give the nine loop strategies (8575-10287) a `~render:{stmt; scalar}` record and Tile_mma a fallback callback (precedents `render_mma_fragment_scope ~render` 6848, `pp_scalar_op ~operand` 4315); ~1,550 lines leave; the knot keeps `pp_ll`, `body_doc`, `pp_scalar(_unprobed)`, `debug_float` | CS-7 | (a) L |
| `pp_ll` | 7164 | 1,397 | exhaustive match whose arms are not small: Tile_mma 615, Set 155, Set_from_vec 111, Set_local 104, For_loop 96, Set_dynamic 91, Seq 64, Scan_loop 66, If 46; name each large arm (`pp_set` ...); without Tile_mma it is ~780 lines | CS-8 | (a) M |
| `Tile_mma` arm | 7899 | 615 | setup 7905-7940; `operand` 7944-7968; `lane0_guarded` 7969-7983; describe 7984-8009; `try_register_tile` 8049-8419; intrinsic dispatch 8430-8513 (nesting 9 deep at 8468-8513); reaches the chain only at 8012 | CS-7 | (a) M |
| `try_register_tile` (closure) | 8049 | 371 | decision 8052-8215 (nine `no_test` rules, arithmetic form 8127-8169, geometry 8170-8215) returning a plan; emission 8216-8418; no chain member, no direct `ctx.` read | CS-8; CS-20 | (a) M; sharing the decision (b) #1463 |
| `compile_proc_units` | 10883 | 609 | thirteen ordered steps: (1) exit gates + `collapse_exact_scopes` 10917-10976; (2) rotor check 10982-11006; (3) workgroup serialization + launch guards 11007-11028; (4) ctx + params 11029-11041; (5) logging prologue 11042-11099 / epilogue 11460-11464; (6) pooled-pointer prologue 11105-11134; (7) main render with outlining 11140-11173; (8) `declared` set 11193-11210; (9) poison + grid wrap 11211-11239; (10) heap set + scratch-frame plan 11247-11283; (11) local declarations 11284-11372 (shared tiles 11289-11347); (12) headers and call args 11380-11446; (13) unit assembly 11466-11490. Shared state `body : document ref` (9 appends) and `outlined_locals` mutated inside `separate_map` (11350) become return values | CS-9 | (a) M |
| `try_warp_reduce` | 9822 | 366 | refusal ladder 9901-10023 (essential) then emission 10024-10132, which shares ~40 lines with `try_lane_all_reduce` | CS-17; CS-20 | (a) S; (b) #1463 |
| `try_vectorize` | 9088 | 256 | two functions: `Vec_extensions` body 9151-9179, `Packed_struct` body 9180-9301 | CS-8 | (a) S |
| `try_vectorize_reduce` | 9344 | 307 | `render_body` closes over ~12 locals | - | (c) needs a record for no reader gain |
| `render_ctx` | 4585 | 144 | 53 fields; 16 `ref`s never reassigned after `create_render_ctx` | CS-18 | (a) M |
| `parallel_grid_safe` / `collect_parallel_grid` | 6345 / 6526 | 181 / 149 | shared-rule closures 6400-6467 lift out; the 7-tuple occurrence destructured nine times (6581-6665) becomes a record | CS-6 | (a) S |
| `vec_bridge` | 5497 | 166 | three bridges: identity 5529-5556, staged 16-bit 5557-5653, per-lane 5654-5660 | CS-5 | (a) S |
| `Param_guards`, keyword tables, `Pure_C_config`, `pp_scalar_unprobed`, `debug_float`, `render_mma_fragment_scope` | - | 286, 64-220, 175, 145, 168, 130 | small-arm matches, data, or one decision ladder | - | (c) essential |

#### Duplication and restated facts

- **CS-1** (a, M) The .ml/.mli double statement. Verified: `diff` of c_syntax.ml:1043-1611 against
  c_syntax.mli:532-1100 is empty (569 lines), and 972 lines of c_syntax.ml:1-3686 recur verbatim
  in the .mli (difflib matching blocks: the signature, census types at .ml 440/641/746/772, the
  inline sigs of `Param_guards` 2131 etc.). Move the vocabulary and census types and the module
  type to an interface-only `c_syntax_intf.ml` (precedent `backend_intf.ml`, no `.mli`). Est. 900
  lines removed. Group the signature into `include`d sub-signatures in the same move.
- **CS-2** (a, M) Five census brackets with one skeleton (save, enable, clear, additive restore,
  re-raise; verified 308-338 against 597-619): `with_census` 308, `with_peel_census` 490,
  `with_render_census` 597, `with_volatility_census` 712, `with_grid_census` 861; 17 DLS cells
  spelled out (159-808); Context.compile nests all five (context.ml:1370-1374) and `render_ctx`
  copies 15 census fields (4586-4607). One record of cells, one bracket, one summary. Est. 120.
  The .mli's census block (52-467, 416 lines) mentions no renderer signature (verified).
- **CS-13** (a, M) Nine hand-rolled exhaustive IR walks repeat the scalar and statement descent:
  3951, 3964, 4405, 4503-4561, 4948-4969, 4994-5033, 6179-6234, 7100, 7130 (plus 8917, 8951,
  10229, 10995 in the knot). `Low_level.Access_fold` (low_level.ml:302) has zero code uses in
  c_syntax.ml (verified: its 4 mentions are comments); `Low_level.iter_buffer_accesses`
  (low_level.ml:10512, 18 lines) is the Access_fold form of `iter_local_accesses` (56 lines).
  Migrate one walker per commit, each with the golden that pins its policy (descends
  `Tile_mma.fallback`? read before write? a scan's implicit `Set_local`s?). Fold-side sibling of
  #2572, which covers rewriters only (`collapse_exact_scopes`' `stmt` 4833-4862 belongs there).
  Est. 150-180.
- **CS-15** (a, S) Launch-guard strip `If (i < extent)` written four times and required to agree
  (10008 raises on drift), verified: c_syntax.ml:9654-9666 <-> 9833-9845 <->
  low_level.ml:11875-11886 <-> 17437-17452 (`strip_vacuous_wg_guard`, naming the other three);
  `nonempty_stmts` (8805) restates low_level's `stmts_of`/`nonempty`. One exported `Low_level`
  function. Est. 35. Oracle: hardware_warp_shuffle, hardware_workgroup_reduce, `@metal-codegen`.
- **CS-16** (a, S) Routine-log assembly copied into four statement arms: Set 7503-7551,
  Set_dynamic 7605-7647, Set_from_vec 7723-7759, Set_local 7831-7874; `if
  B.log_involves_file_management then string "fflush(log_file);"` at 7535, 7635, 7749, 7860
  (verified); the per-instantiation constant `Option.map B.kernel_log_param ~f:(fun (_, name) ->
  ...)` recomputed at 7372, 7519, 7620, 7655, 7725, 7838, 8568, 11067 (verified); the index trace
  line twice (7366-7376, 8561-8574). One `log_stmt`/`flush_log`/`logged_block`. Est. 80. Oracle:
  `@routine-logging`, micrograd_demo_logging. Sequence with #1805, which edits the same arms.
- **CS-17** (a, S) Smaller copies, est. 110 together: warp/lane collective emission 9730-9740 <->
  10024-10033, 9756-9766 <-> 10067-10076, `slot_max` 9675-9680 <-> 9958-9963; hardware-axis lookup
  at 8675, 8827, 9674, 9885, 9950 (with the same `invalid_arg` at 8681 and 9955); SIMD scaffolding
  9143-9148 <-> 9432-9437, 8236 <-> 9141 <-> 9420; `touched_flags` epilogue 7822, 9556, 9795; the
  brace-block document 28 times; four hand-written save/restore brackets 7025-7095 beside
  `Exn.protect` at 4911, 6907, 7015, 7196; `serial_workgroup_staging` derived three times
  (3754, 9977, 10908, verified).
- **CS-19** (a, S) Per-kernel analyses recomputed in one render: `Low_level.touched_tns_in_order`
  at 10754 (via `store_order`, called at 10787 and 11196), 11422, 11659; `lane_selected_writes`
  10777, 11120; `inserted_collectives` over the whole kernel per `Workgroup_reduce` loop (9710,
  10002) after `validate_parallel` (10949). Compute once in `create_render_ctx`; the drift checks
  at 9996-10023 and 10057-10066 stay.

#### Hidden passes and flags that do two jobs

- **CS-14** (a, M) `rng_scope_ids` (4403-4457) fills `carried_state_scope_ids`,
  `narrowing_cast_verdicts` and `get_local_read_ids` as a side effect of its own initialization
  (comments at 4372, 4377, 4386), and `accum_scope_ids` (4485-4566) walks `B.procs` again. One
  explicit backend-free `scope_census : Low_level.t array -> {rng; carried; narrowing;
  get_local_reads; accum}`. Est. 45 lines and the initialization-order coupling.
- **CS-21** (b, #1000) IR rewrites inside the printer: `try_localize_serial_reduce` (10188-10285)
  builds `Local_scope` + `Set_local`, mints a scope, mutates `ctx.accum_scope_ids` (10213) and
  re-enters `pp_ll` (10264); its 54-line comment (10133-10186) argues codegen is the only place
  the backend's numerics are known. `compile_proc_units` runs `collapse_exact_scopes` (10958),
  `serialize_workgroup_barriers` (11012, defined low_level.ml:17384; this is its only production
  caller, verified) and `guard_annotated_extents` (11022) before rendering, and the Seq arm's
  zero-seed forwarding (7185-7225) renders the next statement first to decide whether a
  `Zero_out` is emitted. On the c_syntax side the passes are already isolated calls; making them a
  post-schedule stage between Schedule and C_syntax is #1000's decision, not a move.

#### Interface hygiene

- **CS-10** (b, own: should the renderer take the compile unit separately from the dialect?)
  `val procs : Low_level.t array` (1044) is the only per-compile member; the functor reads it at
  3785, 4456, 4562. `procs = [||]` is fabricated 19 times (verified: 7 in arrayjit/lib, at
  cc_backend.ml:2099, cuda_backend.ml:1145, 1160, hip_backend.ml:1332, 1341,
  metal_backend.ml:1962, 2102; 12 in tests) to ask dialect-only questions, and every compile
  re-applies the functor, re-running the two dialect self-checks (3694-3704, 4327-4336) and the
  operator-render sweep of `ident_blacklist` (3748). No existing gate owns this; #852 is the
  nearest. Trap: cc reads mutable settings at `include` time (cc_backend.ml:1797-1804).
- **CS-11** (a, S) Config members, verified: 64 vals; overrides cc 17, `Cuda_like_config.Make`
  34, CUDA +8, HIP +6, Metal 49 (each excluding the `procs` pass-through); 25 of the 63 dialect
  members serve one backend family (reader-verified); 5 are never read by the functor, only by
  `codegen_capabilities` (`mma_operand_fragments`, `mma_kernel_workgroup_bytes`,
  `workgroup_allocation_alignment`, `workgroup_start_alignment`, `workgroup_reporting_granule`:
  deliberate one-owner placement, keep). Remove `kernel_prep_line` (`""` in Pure_C 3328 and the
  only override cuda_like_config.ml:481; cc and Metal inherit; its one use 11043 is guarded by
  non-emptiness; no test config sets it). Derive `float_log_style`/`styled_log_arg` (never
  overridden) from `full_printf_support`; make `restrict_keyword` a `string` (no implementer
  yields `None`); ask `B.restrict_keyword` at the hard-coded `"*__restrict__ "` (11378) and
  `" *restrict "` (11438), text-identical for their single implementers.
- **CS-12** (a, S) The logging triple `kernel_log_param` / `log_involves_file_management` /
  `pp_log_statement` admits impossible states, papered over at 3476, 11048-11050 ("Should ideally
  not be reached"), cuda_like_config.ml:999 and an `assert` at metal_backend.ml:1936; newline
  escaping is reimplemented three times (c_syntax.ml:3478-3484, cuda_like_config.ml:987-994,
  metal_backend.ml:1940-1946). One variant (`Log_file of param | Log_id of param | Log_os`).
- **CS-22** (a, S) Export census of c_syntax.mli (interface reader's hand-checked census, kept
  over my raw script run): 163 non-hook exports = 49 used by other library modules, 9 by
  bin/benchmarks, 96 only by tests/tools, 9 by nobody; plus 64 `C_syntax_config` hooks, 62
  overridden by some backend (`float_log_style`, `styled_log_arg` never). Nobody, verified by
  grep: `type t` (no `C_syntax.t`), `accum_width` and `statement_accum` (no exported value
  mentions them; mli:213-238, 26 lines), `fixed_temporaries` (comment mention only),
  `Param_guards.active`/`note_emitted` and `Result_type_probes.active` (only the functor in the
  same file calls them), `C_syntax.vec_acc_muladd` (sits in codegen_text_inventory.expected:27,
  which re-promotes), `Compile_driver.drive`. Drop all nine and the thin aliases `all_precs`
  (1886) and `tile_mma_macs_per_update` (131). Of the 96 test-only, 25 are internals that leaked
  (`Source_tokens`, `Over_locals`, `operand_conditionality_violations`, the functor's
  `compile_main`/`create_render_ctx`/`compile_proc`); the backends use the two functors only
  through `routine_name_probe` and `render_batch`. #1833 (census .mli vals) is the tooling side.
- **CS-23** (a, S) Probe by catch-all: `packed_prec_ok` calls `B.vec_typ_of_prec` under
  `| exception _ -> false` (5443-5445) where `routine_name_probe` narrows to `Invalid_argument |
  Utils.User_error` (3890-3891); same split between `op_syntax_idents` (`with _ -> ()`, 1913,
  1926) and `operand_conditionality_violations` (1967). Narrow all four.
- Test-only and deliberate (leave): emitter constants read by tests ("pin the relationship"), the
  10 raw census cells (used by the nesting tests test_render_context.ml:136-356,
  peel_census.ml:470-523, reduction_accumulator_residency.ml:1119-1145), `create_render_ctx`,
  `compile_main`, `compile_proc`, `zero_out_seen`, `peel_census_enabled`.
- Test-only `Compile_driver.drive`/`compile`/`compile_batch` (11681-11732): owned by BE-4.
- Untyped raises a user reaches: c_syntax.ml:127 `invalid_arg` on a malformed `cc_grid_min_updates`
  (see CS-D1). The schedule-reachable untyped `invalid_arg`s are listed in CS-20.

#### Render-time legality (#1463)

- **CS-20** (b, #1463) Render-time legality sites, verified against the code and the inventory
  (docs/agent-notes/scheduling-and-autotune.md:1579-1636):
  - Typed declines: 4 raise sites in c_syntax.ml, 5 inventory entries. Oracle-paired 2:
    `Read_outside_rotor` 6819, `Rotor_not_serial` 10990 (both through
    `Schedule.pipeline_violation_cause`). Render-only 3: `hardware_binding_race` 6055 (from
    `refuse_unseparated_thread_write`, called at 9890 and 11035), `warp_shuffle_nested_accumulation`
    9863, `Low_level.validate_parallel_classified` 10949.
  - Untyped and schedule-reachable: `try_warp_reduce`'s `fail` (= `invalid_arg`, 9851) at 13
    preconditions (9921, 9933, 9934, 9937, 9946, 9953, 9965, 9971, 9975, 9976, 9978, 9985, 10015)
    beside its one typed sibling; 10402 (`Get_dynamic` of a swizzled/pipelined node); 11264
    (scratch frame overflow). Fatal under `strict_failure_classification`.
  - `Compile_driver.binding_race` (11546-11563) answers a legality question by running
    `compile_proc_units` whole and matching `String.equal check "hardware_binding_race"`.
  - `grid_serial_reason` (748-770): seven typed soft declines from `parallel_grid_safe` /
    `collect_parallel_grid` (6168-6667), cc only, censused not raised; #1463 does not name it.
  - Register-tile preconditions 8059-8209 restated over `hardware_limits` in
    sketch_families.ml:139-205 (`tensorized_capability_refutation`, "mirror it here" at 176-179;
    c_syntax.ml:8098-8104 says so from the other side), with two encodings of "vector-capable".
  - Silent declines: `declinef` (6161, 15 lines) mostly in Tile_mma; 43 `raise
    Vectorization_declined`; `try_lane_all_reduce`'s gate 9685-9721.
  - The one-owner pattern to extend: `codegen_capabilities` (1613-1713) publishes
    `mma_accepts` and the two workgroup-bytes predicates that the renderer re-reads.

#### Comments

c_syntax.ml: 438 lines carry an issue reference (464 occurrences); about 1,250 of 3,686
pre-functor lines and 29% of 3687-7700 are comment. The three readers' samples (40, 75, 46
references) gave 85%, 84% and 55-60% load-bearing; estimate about 75% overall, with removable
ones concentrated in review-round citations (17 lines name Codex/PR reviews) and "used to /
before gh-N / since gh-N" sentences (17 lines). c_syntax.mli: 67 lines / 70
references, all classified by the interface reader: 6 load-bearing pointers, 6 NAMEs (the
number names a thing: "the gh-476 sweep" mli:58; rewrite, do not delete), 4 history (`#317`
mli:491, gh-ocannl-782 :807), 54 TAGs on complete present-tense contract sentences (closed
issues, all also in agent notes). Whether TAGs are removable is the maintainer's reading; my
every-second sample of 30 (TAGs as load-bearing) gave 28/2, consistent with it.
- Load-bearing: 1282 "Pool-backed [Grid] rendering (docs/design/gh-ocannl-164.md)"; 10055
  "gh-ocannl-1452: ... a disagreement means the two have drifted apart."
- Removable: 1318-1319 "it was [volatile_scalar_rmw] while ... (gh-ocannl-782 renamed it)" (also
  mli:807-808); 5700-5701 "contrary to what this comment claimed until gh-ocannl-649 review
  round 1".
- **CS-24** (a, S) Stale or displaced, verified: 3349-3350 says barriers/shared placements are
  compile-time errors on plain C (the signature at 1260-1263 says `None` selects serial
  barrier-fission); 3313 cites `{!C_syntax_config.full_printf_support}`, not a member; ten
  "Set by [compile_proc]" field comments (4609-4721) for fields `create_render_ctx` sets;
  `[Sched.Unroll ~materialize:true]` (7170, 10216) for `Schedule.Unroll`; `task-9658aac9`
  (10459, 10551) points only into archive/; 8914-8915 describes the exception defined at 7162;
  nine orphaned comments 3706-6781 (reader 2) and the trailing-header pattern through 8666-10186
  that CS-7's hoist turns into attached `(** *)` docs. Measurement narrative duplicated in
  backend-precision-and-simd.md (5667-5869, 1315-1351, 2594-2610, about 150 lines) becomes a
  pointer.

#### Dead or near-dead code

- **CS-25** (a, S) Verified: `vec_bridge`'s `~fresh:_` (5497) ignored though five callers pass
  it; `escaped_scope` in `parallel_grid_safe` set at 6382, never read; `let rec
  filter_and_prepend_builtins ... and prepend_builtins_to_text` (5067/5073) not recursive; alias
  `mentions_rng_conversion` (4338).
- **CS-18** (a, M) `render_ctx` refs never reassigned after construction, verified by grepping
  `<field>) :=`: `current_hardware_axes`, `current_workgroup_shared`, `current_kernel_llc`,
  `current_simdgroup_fragments`, `current_swizzled`, `current_pipelined` (never),
  `current_parallel_grid` and six more (only inside `create_render_ctx`, 10695-10735); make them
  plain fields, splitting kernel facts / traversal state / census sinks; `current_loop_ranges`
  (set again at 11032) becomes an argument. Lands with CS-4's ctx move.

#### Suspected defects (not refactoring)

- **CS-D1** `cc_grid_private_bytes_cap` falls back silently to its default on a malformed or
  non-positive value (`| _ -> ...` and `| exception _ -> ...`, 101-104), while its sibling
  `cc_grid_min_updates` raises an untyped `Invalid_argument` (118-127). Confirm by running a cc
  Grid test with `OCANNL_CC_GRID_PRIVATE_BYTES_CAP=abc` and observing no diagnostic.
- **CS-D2** `op_syntax_idents` swallows every exception while rendering the operator tables
  (`with _ -> ()`, 1913, 1926): a renderer bug in one arm silently drops that arm's identifiers
  from the reserved set. Confirm by injecting a raising arm in a test dialect and checking
  `ident_blacklist`.

#### Leave alone

- `For_loop` dispatch 7232-7327 and every `try_*` returning `rendered_loop option`: the order is
  the semantics, and the witness type forces each arm to census itself.
- `pp_scalar_op`/`integer_op` (4110-4321) and `render_mma_fragment_scope ~render` (6848): already
  cut out of the knot by a callback; the pattern CS-7 copies.
- `check_scope_order` (5299-5317), the drift re-asks at 9996-10066, and the literal
  `"hardware_binding_race"` (6059, 11551) that `render_decline_inventory` keys on.
- The capability-named members the functor branches on (about 61 `if/match B.` sites): the
  documented seam (backend-dialects-and-idents.md "Choosing a backend-query seam"); moving the
  guarded dialect text into backends adds ~150 lines and removes no branch.
- Keyword and reserved-identifier tables (2628-3062), `implementation_reserved` as a rule, and the
  contract docs on `compute_prec`/`accum_prec`/`select_blend_syntax`/`mma_syntax` (keep one copy).

#### Editor's corrections

- Reader 1's "10 raw census-cell exports with no user outside c_syntax.ml" is wrong: tests use
  them through the aliases `Cs`/`CS` (test_render_context.ml:136, peel_census.ml:470,
  reduction_accumulator_residency.ml:1119); likewise the five `*_derivation` values "with neither
  lib nor test user" are read by test/operations/kernel_code_cache.ml:190. Both moved to test-only.
- The knot has 30 members (reader 3), not 29 (reader 2's count omitted `pp_ll` or an `and`). The
  recursive core is reached by three calls into `pp_ll` (8563, 10264, 10338), not the two back
  edges reader 2 named; `try_localize_serial_reduce` stays in the knot or takes the callback too.
- Export census: my raw script count (42+9 lib, 17 nobody incl. 9 signature-required types) is
  replaced by the interface reader's hand-corrected 49/9/96/9, whose nobody list equals mine.
- Reader 3's "nineteen steps" in `compile_proc_units` is its own table's thirteen. Reader 2's
  85/149 B-free definitions, re-computed transitively by script: 84-85 of 147-149, ~1,280 lines.
- c_syntax.ml has 4 `Cause_at` raise sites (the fifth entry raises in low_level.ml); the renderer
  re-reads `codegen_capabilities` at 9695/10058, not 6009/6372 (reader 1).

### tensor/row.ml and tensor/shape.ml

`tensor/row.ml` (8,736 lines; `row.mli` 603) is the shape solver: types, substitution, `unify_*`,
inequality solving, the closing policy with its staged driver, then projection inference.
`tensor/shape.ml` (6,486 lines; `shape.mli` 755) is the inference session: capture references,
spec elaboration, per-operation constraint generation, checkpoints, projection derivation, schemes.
Both are large mostly for essential reasons: ordered case analyses whose arm and emission order
are the specification, and sealed records whose boilerplate is the invariant. The comment-share
signal for shape.ml was an artefact (13.4%, not 56%; see Comments). Most valuable: move projection
inference out of row.ml (ROW-1), build the constraints of `get_inequalities` through local
constructors (SHP-1, about -450 lines), return the results of row-constraint substitution instead
of passing them through two transient globals (ROW-4). Leave alone the solver's top-level matches
and the `globals` capture triples. Reading also produced eleven suspected defects (ROW-D1..D10,
SHP-D1): the most consequential content here, none executed, none part of a move-only arc.

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| row: ids, dim/row types, printing, constraint and environment types, errors | 12-98, 148-185, 351-847 | `dim`, `row`, `constraint_`, `environment`, `Shape_error`, origins | Ir.Indexing, Utils | stays: it is `Row` | (c) |
| row: basis/window/concat arithmetic, pure | 65-72, 262-349, 857-881, 2442-2467, 2504-2537 (~240) | `window_bases`, `window_pair_equation`, `cancel_common_dims`, `flatten_concat`, `reduce_solved_basis` | the types, `Shape_error` | one contiguous block in row.ml (its own file needs the types out first) | ROW-15 (a) S |
| row: row-constraint sub-solver | 949-1051, 1053-1477, 1534-1687, 1711-1729, 1782-1893, 2060-2418 (~1,150) | `row_conjunction`, `reduce_row_constraint`, `subst_row_constraint*`, `apply_row(s)_constraint` | types, pure substitution, the flag at 1778 | stays; contiguous once ROW-4 lands | (c) as a file |
| row: solution visiting, marks, zero permissions, rank graph, trial log, capture | 1731-1776, 1895-2010, 2469-2486, 2601-2943, 3516-3886 | the visits, 13 captured refs, `capture_globals` | all above | stays (state); 3516-3886 moves above `unify_dim` | ROW-15 (a) S |
| row: `unify_dim`, `unify_row` | 2945-3514, 3889-4243 | the core | all above | stays; decompose (ROW-5, ROW-6) | - |
| row: session and scheme support | 4639-4891 | `retire_closed_variables`, `solver_census`, `globals_differences`, renaming, `marks` | the refs | beside `capture_globals`; today between `solve_dim_ineq` and `solve_row_ineq` | ROW-15 (a) S |
| row: inequality solving | 4245-4637, 4893-5512 | `solve_dim_ineq`, `equal_modulo_proj`, `solve_row_ineq` | env writers, rank graph, `unify_dim` (trial, 4558) | stays | (c) |
| row: closing policy | 5514-6601 (~1,090) | guess gates, packed-draw helpers, `eliminate_row(s)_constraint`, `close_row_terminal`, `process_shape_row` | `unify_*`, `apply_row_constraint`, marks | stays | (c) |
| row: staged driver | 6603-7615 | `solve_inequalities`, `solve_closing_stages`, `row_to_bases` | all above, `trial_*` refs | stays; decompose (ROW-9) | - |
| row: projection inference | 7617-8736 (1,120) | `proj`, `proj_env`, `get_proj_equations`, `get_proj_index`, `solve_proj_equations`, accessors | reads a solved `environment`; `subst_dim`, `subst_row`, `find_row`, `collect_factors`, `rows_to_row_or_vars`, `take_from_end`, `solved_dim_of_sym`, `effective_kernel_span`; no solver function, stage or global (verified by grep on the range) | `tensor/row_proj.ml` | ROW-1 (a) M |
| shape: `Shape_record`, capture references, `logic` and update-step types | 20-868, 1219-1504 | sealed records, `open_refs`, `row_numbered_refs`, `bind_ref`, `capture_constraints` | Row, Ir.Indexing | stays (`open_refs`, `row_numbered_refs` are in `globals`, 2798-2799) | (c) |
| shape: spec elaboration | 873-1150, 1576-1804 | `axes_spec_to_dims_bio`, `einsum_slot_spec_to_dims_bio`, `einsum_n_constraints` | parser, Row constructors and marks, the types above | stays unless those types become a unit | (c) |
| shape: spec-only refusals | 1417-1445, 1506-1573, 4730-5001 (~450) | `refuse_invalid_einsum_spec`, `refuse_unsized_kernels`, `refuse_meaningless_concats`, `check_capture_labels` | the parsed spec; `logic`/`update_step` only for `einsum_of_logic` and error shapes | own module with entry points taking the parsed spec | SHP-4 (a) M |
| shape: `get_inequalities` | 1806-2615 | constraint generation | elaboration, `unused_shapes` (in `globals`) | stays; shrink (SHP-1) | - |
| shape: session, taint, checkpoint, setters, pspace, registration, closure | 2616-3891, 4468-5139 | 12 refs, `globals`, `Checkpoint`, `set_*`, `propagate_*`, `finish_inference*` | all above | stays | (c) |
| shape: projection derivation | 3893-4466 | `fresh_proj_ids`, `solve_with_sizing`, `derive_projections` | `get_inequalities`, Row projection API; reads no Shape global | stays; decompose (SHP-3) | - |
| shape: stats and timing; error rendering; display | 4594-4685; 5188-5390; 5559-5656 | `registration_counts`, `timed`; `error_to_string_hum`; `to_string_hum`, `parse_n5_layout` | Row counters, Mtime; Row | three small units, or leave | SHP-5 (a) S |
| shape: `Scheme` | 5671-6486 | `to_string` (pure printer); `trace`, `instantiate_core` (session operations over 11 refs) | `Checkpoint`, `bind_ref`, `capture_globals` | stays; `to_string` may join error rendering | (c) |

- Recursion: row.ml has two `let rec ... and` pairs, `apply_rows_constraint`/`apply_row_constraint`
  (2064-2418) and `eliminate_rows_constraint`/`eliminate_row_constraint` (5825-6309); the rest is
  linear. shape.ml has none; its glue is 28 mutable bindings, 7 in the `globals` record (2792).
- State pins (verified): each non-exempt module-level binding must be captured by its own file's
  top-level `capture_globals` (`test/support/mutation_serial_scan.ml:1104-1136`). The rule runs
  over a corpus hard-coded at `test/operations/mutation_serial_scan.ml:17`, the three files
  `tensor/{row,shape,tensor}.ml`; `~serial_owner` is the suffix `row.ml` (:33), the only file where
  a bare `note_mutation` counts. A file outside the list is not scanned: state that moves out loses
  the check silently. Re-pointing costs that list, `test/operations/dune:12230-12235`, the fixture
  tree `mutation_serial_scan_fixture/tensor/` and two goldens (71 of 116 lines in the live one).
- Every split edits the `modules` list at `tensor/dune:58`; a traced module needs a gate like
  `tensor/dune:43-46` with `row.ml:7-10`, listed in `test/operations/env_var_deps.expected`.
- ROW-1's true cost: `environment` is abstract (`row.mli:244`) and of the helpers the range uses
  only `subst_row` is exported. Cheapest: `row_proj.ml` after `Row`; row.mli gains about 8 values,
  `fresh_row_proj` and `populate_dim_proj_in_solved` stay, about 50 `Row.<fn>` call sites are
  renamed (shape.ml 19, tests 30), no scan change. A `Row` facade over a core file instead moves
  `capture_globals` out of `row.ml` and pays the re-pointing above. `sexp_of_error_trace` is
  re-bound at 7685 for `Projection_mismatch` and again at shape.ml:5188.
- shape.ml traps: the printer registration `let () =` (5363) must stay in a referenced module; its
  atom `lib/shape.ml.Shape_error` (5369) is pinned by `test/operations/scheme_error_rendering.ml`.
  `propagate_shapes` (5005-5009) calls the refusals, so SHP-4 cannot name `logic` in its interface.

#### Oversized definitions

| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| `unify_dim` | row 2945 | 571 | the ordered 30-arm match is essential; three arm bodies are self-contained: variable solution 3216-3285, Concat/Concat 3300-3408, Concat/Dim 3409-3499; closures `window_pair`, `settle_open` stay local | ROW-5 | (a) M |
| `unify_row` | row 3889 | 356 | one 268-line arm: flank matching 3984-4056 returns `beg_handled : bool`; the closure `result` 4060-4210 is two jobs selected by it; a variant plus `record_row_solution` 4063-4094, eager alignment 4114-4157 and the balanced-flank trial 4158-4206 removes `assert false` at 4155, 4178 | ROW-6 | (a) M |
| `row_conjunction` | row 1053 | 425 | three independent blocks: same-divisor 1067-1176, differing-divisor 1198-1339, Total/Exact 1355-1476; the cancel arm is written for both argument orders (1177-1187, 1188-1197) | ROW-7 | (a) M |
| `apply_row_constraint` | row 2193 | 227 | store phase 2206-2264 (a 5-tuple with two bools) and discharge phase 2265-2418; the wait fallback is written six times | ROW-8 | (a) S |
| `solve_dim_ineq`, `solve_row_ineq` | row 4245, 4927 | 394, 590 | top-level arms essential; the Var/Var blocks 4300-4489 and 5015-5157 are four copy-adapted arms each; `join_dim` 5298-5415 hoists if it returns `(dim, hold)` | ROW-11, ROW-12 | (a) S, (b) |
| `eliminate_row_constraint` | row 5940 | 370 | the 17-arm match is essential; the GLB preamble 5963-6024 and the composite-parts arm 6189-6249 are functions | ROW-13 | (a) S |
| `solve_inequalities` | row 6890 | 637 | pre-pass 6906-6959; `check_held_sizes` 7015-7169, `process_constraint` 7171-7276 and `close_packed_glb_remainders` 7401-7508 capture only what they could take as arguments; about 270 lines remain; each hoisted function needs its own `let%debug` to keep the trace shape (`tools/row-trace-compact.py` keys on `debug solve_row_ineq begin`) | ROW-9, ROW-10 | (a) M, (b) |
| `solve_proj_equations` | row 8223 | 473 | a closure over 12 refs, but sequential: classify 8259-8389 (after which `proj_classes` and `v_env` are final), targets and index assignment 8399-8657, verify 8659-8693 | ROW-2 | (a) M |
| `get_proj_equations`, `get_proj_index` | row 7777, 7969 | 187, 154 | leaf arms written twice; three pasted scaling blocks | ROW-3 | (a) S |
| `process_shape_row`, `concat_bounded_waiting`, `eliminate_rows_constraint` | row 6447, 6788, 5825 | 155, 102, 115 | essential | - | (c) |
| `get_inequalities` | shape 1837 | 779 | one exhaustive match with self-contained arms; 478 lines are record-literal punctuation; about 330 after SHP-1 | SHP-1 | (a) M |
| `derive_projections` | shape 4134 | 336 | linear: local solve 4144-4161, equations 4162-4193, product inventory 4194-4262 and 4294-4308, concat union-find 4263-4354 (pure), padding commits 4367-4432, assembly | SHP-3 | (a) M |
| `product_space_shape` | shape 3166 | 225 | the contracted-axis inventory 3246-3338 is pure over the parsed spec | SHP-3 | (a) S |
| `Scheme.to_string`, `.trace`, `.instantiate_core`, `set_equal`, `refuse_meaningless_concats`, `error_to_string_hum`, `Shape_record` | shape | 156-253 each | case tables, message text, seal boilerplate | - | (c) |

#### Duplication and restated facts

- **ROW-4** (a, M) `subst_row_constraint_unprotected` (1782) reports "reapply" by setting
  `reapply_rows_constr` (1794, 1811, 1839), and `s_dim_one_in_row_entry` (1904) hands the re-emitted
  `Rows_constr` to `unify_dim` through `ineqs_from_reapply_rows_constr` (1895; drained 3237-3275,
  saved and restored per entry 2787-2796). Returning `(constr, reapply)` and `(row_entry,
  constraint_ list)`, as `s_dim_one_in_entry` (1731) does, deletes both refs, the try-wrapper
  1881-1885, the assert 1905 and `reset_transient`. Est. 45 lines. Changes behaviour at 6227
  (ROW-D2): settle D2 first.
- **SHP-1** (a, M) `get_inequalities`: 34 `Row_ineq` literals of one form (2012-2280); five terminal
  arms repeat one `Rows_constr` over `[batch; output; input]` (1871-2005); six `Row_eq` literals in
  the Permute arm (2390-2479) and six in `einsum_n_constraints` (1702-1796) are the local `row_eq`
  of `product_space_shape` (3209-3225); 9 capture-reference origins of one shape (1288-1297 <->
  3782-3790). Est. 450 + 80 lines; constraint order and origin strings unchanged.
- **ROW-11** (a, S) empty `Bounds_dim` spelled out at 4305, 4317, 4365, 4496, 6626, 7228, 1552 and
  empty `Bounds_row` at 5020, 5031, 5067, 5235, 6651, 2226. Two constructors; est. 90 lines.
- **ROW-12** (b, own: ROW-D8) the Var/Var blocks, 4300-4489 <-> 5015-5157, collapse to one arm each
  (190 -> 60, 145 -> 50) once the twin drift and the mark erasure are decided.
- **ROW-13** (a, S) small copies: closing a variable to the empty row (1722, 2084, 2162, 2376,
  3950; the literal occurs 11 times); the output-kind predicate (1656, 2126, 2171, 2182); the basis
  dispatch of `unify_dim` (3066-3079 <-> 3106-3118 <-> 3151-3158) and its 17 raises of
  `Dim_mismatch [dim1; dim2]`; "hidden dimension(s) N", N = 1..5 (5595, 6028, 6255, 6345, 6445);
  the mirrored comparison in `join_dim` (5341-5351 <-> 5352-5362); `in_param_bound_component`
  5680-5694 <-> `parameter_bounds` 6914-6928; the fold of ROW-D1 (two sites). Est. 150 lines.
- **ROW-14** (b, own: which basis a guessed 0 carries) the closure-guess rule, four copies that
  disagree: `get_bcast_dim ~d:0` at 5601-5603, 6204-6206; `get_default_dim ~d:0` at 6381-6385,
  6458-6462.
- **ROW-3** (a, S) projections: `union_find ~equal:Proj_id.equal ... |> fst` spelled out 16 times
  beside `repr_of` (8390) and `proj_repr` (8696); `to_proj` leaf arms 7783-7796 <-> 7836-7849;
  scaling block 7988-7995 <-> 8012-8019 <-> 8021-8028; index coincidence 8620-8626 <-> 8670-8676.
- **SHP-7** (a, M) the einsum spec is parsed and arity-checked at 2352, 2547, 2571, 2597, 3171 and
  4744; one parsed value computed in `propagate_shapes` and passed down. Est. 50 lines.
- **SHP-6** (a, S) "operand shapes of a logic" matched five times (2684, 3886, 3981, 4055, 4100);
  the `Concat_label` filter four times (925, 1563, 3280, 4847); "what a closure empties" twice, 11
  shared statements (3847-3863 <-> 5076-5089). Est. 70 lines.
- (c) the Permute arm (2347-2480) is `einsum_n_constraints` with one operand in a different,
  load-bearing order; the dim/row parallel code has diverged on purpose (1966-1976).

#### Hidden passes and flags that do two jobs

- **ROW-10** (b, own: is "close fixed-index minima" a stage callers list?) at `Stage7`, when a
  fixed-index minimum or a bounded concat side exists, `solve_inequalities` calls itself at
  `Stage6a` on the new equations, at `Stage6a` on everything and at `Stage6b` (6956-6958) before
  its own loop. Callers already list `[Stage6a; Stage6b; Stage7]` (shape.ml:4158, 5057); tests
  calling `~stage:Stage7` alone get the re-run; docs/shape_inference.md:408-419 has no row for it.
- **SHP-2** (b, own: explicit stages for registration effects) `get_inequalities ?projection_sizing`
  serves registration (4715) and projection derivation (4146): `for_projections` threads through
  six definitions (1281, 1388, 1468, 1494, 1668, 1837) and switches arms off (1899, 1927, 1985,
  2325), while registration effects (`unmark_unused`, `add_var_used_in_*`, `Row.claim_symbol_role`
  2294) are interleaved with generation and also run in projection mode.
- ROW-4 above is a hidden return channel. `settling.checkpoint` (2833) is a record field only
  because `capture_globals` is defined below `unify_dim`; ROW-15 removes it. The composite-parts
  arm runs `unify_dim`/`unify_row` in place (6216-6233, justified at 6214-6215): see ROW-D3.

#### Interface hygiene

- **ROW-16** (a, S) row.mli exports with no user anywhere (verified): `dims_basis_assoc`,
  `proj_var_set`, `proj_map`, `proj_var_set_empty`, `proj_map_empty`; used inside row.ml only:
  `merge_provenance`, `rename_dim`, `get_proj_index`. Never-varied arguments (verified):
  `solve_closing_stages ?discardable_vars`, `solve_proj_equations ~inferred_padding` (`[]` at all
  4 sites), `?minimum`/`?own` of 5773, 5780, 5789. Stale row.mli text: 365 "Removed duplicate
  helper functions", 341-342 "The bool flag", 193-195. Test references belong under one heading.
- **SHP-8** (a, S) shape.mli exports without outside users (verified): `taint_session` (called at
  2751, 5120), `Checkpoint.is_closure`, `spec_text`. `include Einsum_parser` (18) is an `open`.
  `dead_export_scan` covers only modules without an .mli, so nothing catches either list.
- **SHP-10** (a, S) shape.mli:3-79 is a second copy of the einsum grammar, stale against
  tensor/lexer.mll and docs/syntax_extensions.md:481-489; replace by a pointer. shape.mli:360-362
  documents `Einsum (ls1, ls2, ls3)`, a shape the constructor no longer has; 621 is an orphan doc.
- **ROW-18** (b, own: the no-arbitrary-limits rule) underived bounds: `max_closing_attempts = 32`
  (7530; 7537-7539 prove the search finite without it; at the bound a store a later run would
  accept is refused with the first run's error); `depth > 4` (5827), which defers by re-emission,
  the form docs/shape_inference.md:380-389 warns against; `depth > 16` (ROW-D9).
- **ROW-19** (b, own: drop it or `[@equal.ignore]` it) `Dim_ineq.from_ : Sexp.t` (706) is a debug
  payload the fixpoint test compares (743), built per emission; either change can move pass counts.
- **ROW-21** (c, golden churn) 19 messages carry internal function names, eight of them
  `projection_of_solved_dims:`, which names no function; 6345 raises with an empty trace.
- Raises a program can reach that are not `Shape_error`: ROW-D5; `failwith` at shape.ml:1052, 1059,
  1067 through a hand-built `einsum_spec`; `proj_to_iterator_exn` (8726) raises `Invalid_argument`
  that shape.ml:4231 catches as control flow (return the symbol from `get_product_proj`, ROW-3).
- `equal_dim` (90-97) ignores `proj_id` at the top constructor only, while `compare_dim` and
  `hash_dim` see it: state the rule there (ROW-16). row.mli is wide, not leaky.

#### Comments

Issue references: row.ml 219 on 203 lines, row.mli 31, shape.ml 115 on 113 lines, shape.mli 42.
Load-bearing share: row.ml 1-4244 about 80%, 4245-8736 about 63% of a sample of 46, shape.ml about
90%. Comment share by a string-aware count: row.ml 17.0%, shape.ml 13.4% (853 pure and 19 mixed
lines of 6,486). The 56% figure came from the string literal at shape.ml:3190, `"product-space
intermediates (*_pspace) require ..."`: with 297 `(*` against 296 `*)`, a string-unaware scanner
reads 3190-6486 as one comment.

- Load-bearing: row.ml:8238-8242 "the bindings must stay acyclic, since every reader of [v_env]
  follows them without a visited set"; shape.ml:1489-1493 "the separation is the list a constraint
  is in, not an origin tag a solve could trim (gh-ocannl-2043)".
- Removable: row.ml:836 "before, each was sorted by its names, so the cap kept the alphabetically
  first"; shape.ml:1030 "Before this, a zero dilation ran ... or died in the dimension solver".
- **ROW-20** (a, M) rewrite about 33 history sentences in row.ml (clusters at 2836-2942,
  3289-3479, 4254-4280, 5426-5460, 8662-8665); an estimated 120-160 lines of failure stories move
  to docs/agent-notes/shape-inference.md. Unresolvable pointers: "(PR #64)" 3338, "Test 5" 3342.
- SHP-10 also covers `force_to_dims` (909, 5583; no such symbol); "performed at least twice"
  (724-728, shape.mli:398-402, docs/shape_inference.md:780-781; `finish_inference_body` never calls
  `propagate_shapes`); the doc at 4514-4539, attached to `carried_row_of` but describing
  `publish_ref_solutions`; history at 1003-1005, 1030, 3903, 3951-3952, 4806, 4811, 5470.
- Styles to copy: row.ml `environment` 642-660, `globals` 3816-3822, 7532-7547; shape.ml 585-591.

#### Dead or near-dead code

- **ROW-17** (a, S; verified by match order) `unify_row` 4005-4015: `equal_row_var v v2` is false
  there, since 3920-3922 takes every pair of open rows over one variable and the swap at 3976
  re-enters from the top; 4033-4034 repeats the test that raised at 3977-3981. The PR owes the
  draw-variation pins of docs/agent-notes/shape-inference.md:415-426.
- ROW-16 also deletes (verified): commented-out binding 446; `_r_dims` 5619; identical arms at
  2055-2058; `dim_conjunction` (1024) always `Some ([], _)`; `s_row_one_in_row_constr` (1951) is the
  identity; arm 6301-6305 before `| _ -> keep_constr ()`; arm 8306 repeating 8263; of `source`
  (798) only `Res` is matched (1515); commented-out code at 6168, 7289-7292, 7662-7663.
- SHP-8 also deletes (verified): `with_error_trace` (870, never assigned; changes
  `mutation_serial_scan.expected:45`); `instantiate_core ~instance` (always `true`, 6459, 6482);
  `axes_spec_to_dims_bio ~dim_var_env:_` (931); `?default` of `axis_map_to_dims_*` (876, 912); the
  `'='` arm 5531-5539 (a `Label` is an identifier or `_`).
- **SHP-9** (a, M; reader-verified) `padding_elem : float option option`: `Some None` is never
  written (3956, 4096, 4414 with 4429 marked unreachable); it collapses to `float option`.
- Suspected unreachable (reading only): `apply_row_constraint` arm 2268-2281, since 2200 rewrote a
  solved `Strided_var` under the same condition (1806-1807); the four arity raises in
  `get_inequalities` behind the preflight at 4757-4761; the `get_projections` fallback 5427-5431.

#### Suspected defects (not refactoring)

All by reading only; each needs the stated test before anyone acts.

- **ROW-D1** `keep_constr` (5944-5952) and its copy (6113-6121) fold over the list
  `apply_row_constraint` returned with `~init:([], env)`; the `Rows_constr` arm appends, the other
  arm returns `([ ineq ], env)` and so discards the accumulator. The reading holds: what survives
  is the last non-`Rows_constr` element and what follows it. One-element lists, the common case,
  are unaffected. Lost: all but the last `Dim_eq` of 2352-2357 (a closed row whose total leaves
  several variables at 1; masked when stage 7 also guesses 1) and of 2416 (a closed row against an
  `Exact` of several axes), and anything before the last extra of a `row_conjunction`. Confirm:
  `solve_inequalities ~stage:Stage3` on a `Rows_constr` over the closed row `[Var a; Var b]` with
  `Exact [2; 3]`; by reading `b` is solved and `a` is not.
- **ROW-D2** 6227 is the only one of four `subst_row_constraint` call sites (2200, 2251, 6227,
  7243) not followed by `reapply_rows_constr := false`. The reading holds, and the flag is raised
  on the very path the arm exists for: once `apply_equations part_eqs` makes the counter concrete,
  1806-1811 sets it. The recursion at 6229 clears it only if it reaches `apply_row_constraint`
  (6107, any `keep_constr`); arms that answer directly (6076, 6082, 6122) leave it set, and the
  next dimension solution visiting a row entry fails the assert at 1905: an `Assert_failure`, not
  a wrong shape. Confirm: stage 6a or later, a `Strided_var` total whose variable is an `Affine`
  with an unsolved part, `denom = coeff`, no GLB, then a `Dim_eq` on a variable a row mentions.
- **ROW-D3** `close_row_terminal` (6322) returns only constraints; 6352 binds `ineqs, _env` (the
  TODO at 6325 asks), while the sibling call in `process_shape_row` (6592-6597) keeps the
  environment. The reading holds. Dropped: marks and updated stored constraints from `keep_constr`
  (recomputed on the next visit), and the equations the composite-parts arm applies in place and
  does not return (6216-6233); at stage 6 the `Terminal_row` is not re-emitted (6360-6361), and
  the module-level effects of those unifications outlive their environment. Confirm: at `Stage6a`,
  a terminal row storing a packed-draw total over a composite counter with open parts and no GLB.
- **ROW-D4** `get_dim ?proj_id` (156-158) wraps its literal in `Proj_id.Proj_id`; `Proj_id.fresh`
  counts from 1 (39-43); 25 sites pass tags 42-64 (50 and 56 twice). `populate_dim_proj_in_solved`
  fills only `None` (7636) and `to_proj` reads any present id as a projection (7784, 7837). The
  shared namespace is verified; reachability is not. `fresh_row_proj` overwrites every id on a
  step's shapes (shape.ml:3935-3937), so a tag reaches `to_proj` only if minted in the local solve
  of `derive_projections` (shape.ml:4152-4158); `d = 0` tags never matter (7783) and two `d = 1`
  axes in one class iterate one value. A harmful merge needs a tag with `d > 1` (55, 56, 58 at
  6083, 6094, 6413) twice in one derivation, or a tag meeting the genuine id of that number, which
  only the first 64 fresh ids of a process can be. Confirm: a test that no id below 65 minted by
  `get_dim` reaches `get_proj_equations`.
- **ROW-D5** 2414-2416: `List.map2_exn exact_dims (beg_dims @ dims)` for a closed row with no
  length check, reached from 2071 when `rows_to_row_or_vars` finds no variable (1650-1665); the
  multi-variable path checks (2074-2081). The reading holds: unequal lengths raise
  `Invalid_argument`. Confirm: `wrap ~l ~b:[2] ~o:[3]` on a three-axis array (shape.ml:1906).
- **ROW-D6** `assert (not stored)` at 2370: in the store arm 2244-2263 a conjunction unequal to the
  stored constraint gives `stored = updated = true`, 2266 does not fire, and an `Exact` no longer
  than the row's flanks reaches the assert. The reading holds; it needs two `Exact`-yielding
  constraints on one variable: `{ dims = [a]; ..v.. }`, stored `Exact [Var x]`, new `Exact [3; 5]`.
- **ROW-D7** (editor's, found checking D5/D6) for an open row, 2368-2384 is the only code equating
  flank axes with the exact dims they consume, and it does not run in a passing state: 2220-2243
  store the reduced constraint with `stored` and not `updated`, and 2266 returns. The reduction
  (1612-1621) drops the flank positions without equations, as does the late path (6307-6308). By
  reading, `Exact [2; 5]` against `{ dims = [Dim 7]; ..b.. }` stores `Exact [2]` on `b` and never
  compares 7 with 5. Confirm: `wrap ~l ~o:[7]` on a 2x5 array with the batch row open should raise
  a `Shape_error`. Whether a later layer refuses it was not traced.
- **ROW-D8** twin drift: with both variables bound, `solve_row_ineq` gives the result
  `is_in_param = iip1 || iip2` (5140), `solve_dim_ineq` `iip1` (4470); with only the operand bound
  both give the result the operand's flag (4415, 5106), so in the dim solver the flag depends on
  whether the result already had an entry. Every `solve_dim_ineq` rebuild also writes
  `has_uniq_constr_unless = None` (4356, 4416, 4428, 4471, 4483, 4531, 4610), erasing the mark of
  `mark_total_elems_vars` (1540-1551) that `can_guess_dim_to_one` (5517) reads. Confirm: `Dim_ineq
  { res = a; opnd = p }`, `p` a parameter axis, with `a` fresh and with `a` already bounded.
- **ROW-D9** `depth > 16` (2066, 2195) returns `([], env)`: the constraint is neither applied nor
  retained, where `depth > 4` (5827) re-emits it. By reading it cannot fire short of about ten
  nested composite recursions (6229, unguarded); entry depth is 0 or at most 6. Remove (ROW-18).
- **ROW-D10** (reader-suspected, not re-derived) 7958 `else assert false` under a `TODO: check if
  this is correct` (7923) fires in `get_proj_equations` when `coeff` is not a multiple of
  `known_product * denom`; both minting sites have `denom = 1` (shape.ml:1255, 2524).
- **SHP-D1** `_` in a spec becomes `Label "_"` (lexer.mll:36, 59; parser.mly:106-107) and both
  elaborators treat every label alike, `Hashtbl.find_or_add dim_var_env name` (1112-1113,
  5540-5541); nothing else in tensor/ matches `"_"`. The reading holds: two `_` axes of one spec
  share a variable, where shape.mli:56-57 and docs/syntax_extensions.md:518 say it "is not a
  variable". Confirm: `x ++ "__ => 0"` on a 2x3 tensor; by reading it is refused.

#### Leave alone

- The ordered top-level matches of `unify_dim`, `solve_row_ineq`, `eliminate_row_constraint`,
  `close_row_terminal`, `process_shape_row`, and the emission order of every constraint list
  (3944-3947): variable ids, pass counts and error text in goldens depend on it.
- `capture_globals`/`restore_globals`/`globals_differences`, the `[@@mutation_serial.*]`
  attributes, the six mark writers; `Shape_record`, `Delayed_ref`, `Update_step_record`; the test
  oracles beside the fast paths; `solve_closing_stages` and the documented trial sites.
- The packed-draw helpers 5636-5769, `check_held_sizes`, the exhaustive terminal arms of
  `get_inequalities` (1864-2011), the `let _x : t = x in` log anchors, the long refusal messages.

#### Editor's corrections

- The scan corpus is hard-coded in `test/operations/mutation_serial_scan.ml:17` (reports: `:19`,
  or test/support); test/support holds the rule, not the list.
- Downgraded: the row sub-solver as a module from (a) L to (c); the Var/Var arm collapse from (a) M
  to (b) (ROW-D8), where a report called one twin "the copy that was not updated"; the single
  closure-guess owner from (a) S to (b); ROW-4 is marked as changing behaviour at 6227.
- ROW-D1: effect narrowed to lists of two or more. ROW-D4: narrowed by `fresh_row_proj`. ROW-D9:
  "never fires" became "not by reading" (6229 is unguarded). ROW-D7 is new.
- `taint_session` is live inside shape.ml; only its export is unused. Projection call sites were
  recounted (shape.ml 19, tests 30); `union_find` spellings are 16 by line grep.
- Merged: the reapply flag (two reports, three views) into ROW-4 and ROW-D2; the dead-export lists
  of all three reports into ROW-16; the depth bounds into ROW-18 and ROW-D9.

### The four backends: cc, CUDA, HIP, Metal

The four backend files (cc 2,354 lines, CUDA 2,615, HIP 2,329, Metal 2,678) are each a linear,
acyclic run of small definitions; 23-30% of each is comment. Within a file the size is mostly
essential and, for cc and Metal, a misleading signal: `c_compile_and_load` (343 lines) is the only
oversized function. The debt is between the files. `hip_backend.ml` is a hand-maintained copy of
`cuda_backend.ml`'s runtime half: after renaming API names, 842 of its 1,596 code lines (53%) are
line-identical to the same-named CUDA definition, and 582 lines of the CUDA and HIP builtins are
one text after `__nv_` -> `__hip_` (both re-measured). The most valuable change shares the CUDA/HIP
runtime piecewise over a driver signature (BE-1..BE-5) and the cached batch compile across all
four (BE-4). Leave alone the per-backend scratch models, module lifetime, failure classification,
`cuda_mma.ml`'s arm tables, `kernel_code_cache.ml` and the Metal runner.

Paths are under `arrayjit/lib/`; `cc N`, `cuda N`, `hip N`, `metal N` mean `<x>_backend.ml:N`.
Oracle tags: [cc] any host; [Metal] the Mac; [CUDA] rog; [HIP] minix or tuf; [stub] `dune build
@check` anywhere, which type-checks copies of the gated backends against interface-only stand-ins
(`arrayjit/vendor_stubs/`, docs/agent-notes/build-and-test.md:5192): signatures, never behaviour.
The Mac builds only cc and Metal, so the tags give the ordering: cc and [stub] first, boxes last.

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| cc toolchain | cc 17-722 | flags, probe cache, `compiler_command`, arch/fma/simd/grid/fp16/vector resolvers | `Utils`, `Compiler_options`; internal forward ref `compiler_command_ref` (85, 284) | `Cc_toolchain` | (a) BE-19 |
| cc pool; identity | cc 724-845; 847-1188 | link flags, pool decision; `target_fingerprint`, `timing_identity`, split settings, `codegen_tag_with` | toolchain, `Utils.Cpu_topology` | `Cc_pool`, `Cc_identity` | (a) BE-19 |
| cc compile and load | cc 1190-1776 | `library`, `procedure`, toolchain diagnosis, load refusals, `c_compile_and_load` | toolchain, pool, `Translation_units` (1019) | `Cc_compile` | (a) BE-19 |
| cc syntax config | cc 1778-2095 | `CC_syntax_config` | resolvers above | own file | (a) BE-19 |
| cc cache and link | cc 2097-2354 | `compile_source`, kernel cache, `compile_kernels`, `link_compiled` | all | stays `Cc_backend` | - |
| Metal runner; slab | metal 21-23, 32-84, 91-281; 283-387 | runner types, commit tracking, `reap`, `sync`, `sync_until`; `Slab` | `Metal`, `Metal_failure` | `Metal_runner` (same library) | (a) BE-20 |
| Metal syntax config | metal 941-1956 | the config functor; MMA text 1269-1553 | `metal_max_pools` (30), `contraction_off` (665), one device read (1404); no `Me.` reference | MMA text to `metal_mma.ml`; own decision: whole functor into `ir` beside `Cuda_like_config`, so host tests render Metal text without a device | (a) BE-13, (b) BE-21 |
| Metal device, compile, link | metal 391-883, 1958-2636 | rest of `Impl` | all above | stays | - |
| GPU toolkit discovery | cuda 157-191, 2604-2615; hip 151-264 | include options, SDK and rocWMMA dirs, `host_capabilities` | `Sys`, `Utils`; no driver call | `ir` | (a) BE-16 |
| GPU slab | cuda 72-151; hip 67-149 | `Slab` | forward ref `on_invalidate_merge_slab` (set at cuda 1843, hip 772) | shared functor | (a) BE-2 |
| GPU transfers | cuda 520-580; hip 893-947 | `from_host`, `to_host`, `device_to_device` | slab; CUDA `Host_register` (463-518) | shared | (a) BE-5 |
| GPU syntax config, MMA hooks | cuda 640-1139; hip 976-1326 | config over `Cuda_like_config.Make`, wmma/rocWMMA text | `Cuda_mma`, `Hip_mma` | text builders to the `*_mma` modules | (a) BE-14 |
| GPU compile path | cuda 284-379, 1177-1424; hip 413-561, 1358-1530 | options, artifacts, `program`, kernel cache, `compile_kernels` | `Compile`, `Kernel_code_cache` | shared driver | (a) BE-4 |
| GPU link and launch | cuda 1426-1773; hip 1532-1830 | `module_of`, back-off, post-link checks, `link_proc`, `link_batch` | compile types, slab | marshalling shared, rest stays | (a) BE-5 |
| GPU graph capture | cuda 1775-2112; hip 704-821, 1832-2019 | `graph_cache`, `destroy_graphs`, at-exit, `sequence_segments` | link group, `devices` | shared functor | (a) BE-3 |
| GPU introspection | cuda 2118-2475; hip 2021-2276 | debug info, `timing_identity`, `hardware_limits` | counters, device attributes | constants to `Cuda_limits` | (a) BE-16 |
| per-backend residue | cuda 463-518, 2477-2593; hip 8-15, 576-699, 1566-1643, 2278-2322 | `Host_register`, `classify_failure`, timing probe, scratch model | driver exceptions, `Foreign` | stay | (c) BE-23 |

Glue: graph capture is tied to launch by a domain-local key (`capture_depot` cuda 1541, `capturing`
hip 1669) and `launch_with_memory_backoff`; it moves with the key or takes it as a hook. Metal's
`runner.fused` (metal 57) is set by `sequence_segments` (2625) and read by `link_proc`'s task. cc's
`include Backend_impl.No_device_buffer_and_copying ()` (cc 12) is generative and stays; tests reach
27 exports as `Context.Cc_backend.x`, so a split re-exports. A split also touches: module lists in
`arrayjit/lib/dune` (157, 187, 225, 339-348); `arrayjit/vendor_stubs/*/typecheck/dune` (a new
module of a gated library is copied there by `copy_files#`; `vendor_stub_arms_scan` checks the
library list); `test/support/codegen_stage_modules.ml:15-24`; `cache_key_agreement.ml:1169` (keys
on `"cc_backend.ml"`) and `marker_backend_vocabulary.ml:301-311` under `test/operations/`.

#### Oversized definitions

| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| cc `c_compile_and_load` | cc 1435 | 343 | 7 sequential steps: name and ownership 1451-1481; run compiler 1491-1564; classify failure 1565-1616; wait for artifact 1630-1649; codesign 1654-1675; dlopen with signing retry 1682-1740; census and finalizer 1741-1776 | BE-18 | (a) M |
| cc `CC_syntax_config` | cc 1778 | 319 | 143 lines are the triple-spelled narrow-precision bridge | BE-9 | (a) S |
| cc `codegen_tag_with` | cc 1026 | 103 | one list literal; its 11 optional arguments go with BE-17 | BE-17 | (a) M |
| metal `C_syntax_config` | metal 941 | 1016 | interface instance of about 90 members; MMA block 1269-1553 moves, `vendor_routine_idents` 1099-1227 is data | BE-13 | (a) M |
| cuda `sequence_segments` (hip 1844, 176) | cuda 1926 | 187 | `drop_exec_and_run_plain` 1955-1969, `launch_graph` 1979-1993, `current_key` 1994-2005, `capture` 2006-2046, task body 2055-2110 (8 deep) | BE-3 | (a) M |
| cuda `compile_kernels` (hip 1410, 111; cc 2185, 79) | cuda 1281 | 134 | `clear_artifacts` 1311-1329, `compile_group` 1338-1354, `concurrent` 1363-1382, dispatch 1383-1414 | BE-4 | (a) M |
| cuda `mma_syntax`, `mma_fragment_syntax` | cuda 836, 1026 | 174, 113 | three renderings in one closure (inline PTX 872-912, wmma update 940-959, self-contained 964-1008); 1103-1124 repeats 972-990 | BE-14 | (a) S |
| cuda `link_proc` (metal 2430, 137) | cuda 1602 | 136 | scratch partition 1616-1626, marshalling 1638-1660, launch 1673-1718, log window 1719-1730 | BE-5 | (a) M |
| cuda `hardware_limits` | cuda 2256 | 220 | one record literal: 88 code lines, 132 of calibration record | BE-16 | (a) S |
| cuda_like_config `Make` | cuda_like_config.ml:404 | 604 | exhaustive `(op, prec)` matches, essential except the eight `Relu_gate` arms | BE-10 | (a) S |
| cuda_mma `inline_ptx_statement_lines`; kernel_code_cache `canonical_kernel`, `resolve`; metal `hardware_limits`, `binop_syntax`, `unop_syntax`; host_pinning `decide_transfer_locked` | 494; 327, 201; 667, 1647, 1737; 276 | 267; 138, 94; 135, 90, 94; 84 | essential (register layouts, one lexer, record literal, exhaustive matches, state machine) | - | (c) |

#### Duplication and restated facts

Shape of the CUDA/HIP sharing. One `Cuda_like_backend.Make(Driver)` is the wrong shape: 382
HIP-only and 277 CUDA-only code lines plus 566 lines in partially similar definitions (re-measured)
would become 15-20 optional hooks. The right shape is a `Driver` signature in `ir` and five small
functors or helpers (BE-1..BE-5), each testable on cc with a fake driver, as
`test/operations/kernel_code_cache.ml` fakes a compiler. Staying per backend, as hooks or local
code: module lifetime (CUDA caches per program and context, cuda 1428-1438; HIP re-loads per link,
hip 1813-1819); compile options, targets and concurrency (cuda 293-305, 1363-1382; hip 413-445);
per-thread memory and scratch (cuda 1466-1600, 1616-1714; hip 1566-1643); host page-locking (cuda
463-518); HIP's timing probe (hip 576-699); tensor-core arms; failure classification; constants.

- **BE-1** (a, S) [stub; cc with a fake driver] `Cuda_like_driver.S` in `ir`: the common subset of
  cudajit and hipjit (113 of hipjit's 140 signature item names exist in cudajit by my count over
  the stand-in `.mli`s; the reader counted 88 of 116) plus adapters for `memcpy_peer`, the attribute
  enum and `error_status_name` (by-name status matches: cuda 106, 468, 1461, hip 104, 1661).
- **BE-2** (a, M) [cc, Metal, CUDA, HIP] The pool table with its merge-slab transaction (find old,
  invalidate or remove, free, fault hit, allocate with typed out-of-memory, commit or set) exists
  four times: backend_impl.ml:138-212 <-> cuda 72-151 <-> hip 67-149 <-> metal 296-387. Step 1:
  the CUDA and HIP `Slab` are identical modulo API names (verified by diff): one functor over BE-1,
  60 code lines. Step 2: all four share only `alloc_pool`'s replace transaction (30 more). Keep as
  parameters: `Make_slab`'s mutex, the `(ptr, size)` payload, the invalidation hook, `resolve_pool`.
- **BE-3** (a, M) [CUDA, HIP] `Graph_capture.Make(D)(Hooks)` for `graph_cache`, `destroy_graphs`,
  at-exit teardown and `sequence_segments`: cuda 1780-1911, 1926-2112 <-> hip 709-821, 1844-2019
  (127 of 149 `sequence_segments` code lines identical). Hooks: enter/leave capture, after-launch,
  refused-launch, reservation description. Est. 210 code lines removed.
- **BE-4** (a, M) [cc, Metal, CUDA, HIP] The cached batch compile is written four times: cc
  2185-2263 <-> cuda 1281-1414 <-> hip 1410-1520 <-> metal 2122-2152, 2217-2280. Its cache-less
  ancestor `Compile_driver.drive`/`compile`/`compile_batch` (c_syntax.ml:11681-11732) has no
  production caller (verified; only arrayjit/test/test_backend_compile_driver.ml:109, 123, 144),
  yet cc 2196, cuda 1293, hip 1421 cite it as the naming rule's owner. Replace `drive` by one
  helper beside `render_batch` owning artifact name, full-source artifact, the `enabled` test,
  `.part<k>` grouping, keys, the `Kernel_code_cache.resolve` call and attribution. Est. net 150
  lines removed, plus `drive` (55) and its test. The copies have drifted: behaviour-preserving
  ONLY with these kept as parameters: the empty-prefix name `"batch"` (metal 2138; BE-D1); the
  cache-off path under the compile lock (cuda 1386, hip 1491, metal 2259) or not (cc 2235;
  plausibly deliberate, cc compiles private copies); stale-artifact clearing (cuda 1311-1329 = hip
  1441-1459; parts only, metal 2217-2226; none on cc, BE-D2); `~always_lock` and the
  `output_dlls_in_build_directory` conjunct (cc 2208); options keyed after conditional includes
  (cuda 1397) or before (hip 1504; docs/agent-notes/backend-memory.md:864); `?concurrent` (CUDA).
- **BE-5** (a, M) [CUDA, HIP] Kernel-argument marshalling (cuda 1638-1660 <-> hip 1719-1741),
  launch geometry and log window (cuda 1719-1730 <-> hip 1769-1780), the back-off loop (cuda
  1473-1509 <-> hip 1671-1693), transfers (cuda 525-580 <-> hip 898-947). Est. 110 code lines.
- **BE-6** (a, M) [cc: `cuda_like_builtins_emulation`, `test_shared_builtins`; CUDA, HIP text
  goldens] builtins_cuda.ml (657) <-> builtins_hip.ml (758): of 76 common keys 66 are
  byte-identical, 10 differ only in the vendor prefix. One table as a function of the prefix plus
  per-vendor deltas, with the CUDA/HIP-only generators of builtins_cc.ml:144-281. Est. 550 lines
  removed. Preserve entry order; coordinate with #2618.
- **BE-7** (a, S) [cc, Metal; stub] Repeated wrappers, est. 80 lines: `codegen_capabilities` (cc
  2097, metal 1960, cuda 1143, hip 1330), `routine_name_probe` (metal 2100, cuda 1158, hip 1339),
  `kernel_cache_capacity_bytes` (cc 2160, cuda 1220, hip 1391, metal 2192), `non_negative_int` (cc
  971 = cuda 1254), `write_source_artifact` (cc 2179, cuda 307, hip 451, metal 1991).
- **BE-8** (a, S) [cc, Metal; stub] The compiler-rejection report is built four times with the
  literal stage `"compiler"` (cc 1612, metal 2055, hip 2310, cuda 2585); cuda 2587-2591 hand-writes
  the sentence `C_syntax.codegen_bug_claim` owns. One constant, one builder, same bytes.
- **BE-9** (a, S) [cc] cc's `ternop_syntax`, `binop_syntax`, `unop_syntax` spell one document three
  times for Bfloat16/Half/Fp8 (cc 1868-1935, 1958-2005, 2068-2094); one `bridge` helper, 85 lines.
- **BE-10** (a, S) [cc] cuda_like_config.ml: eight `Relu_gate` arms of one shape (642-710, 776-797)
  fold like `sat01_gate` (584), 70 lines; the two `convert_precision` (95-141, 276-350) share 30.
- **BE-11** (a, S) [Metal] Three `Relu_gate` arms (metal 1687-1709), one `User_error` at five sites
  (1244, 1255, 1569, 1702, 1776), `ptr_decl` twice (1438, 1463). About 40 lines.
- **BE-12** (a, S) [stub; CUDA, HIP] `gpu_graph_capture && not debug_log_from_routines` is read four
  times and must agree (cuda 1930, hip 1848, cuda_like_config.ml:149, 357); one reader.
- **BE-13** (a, M) [Metal] Metal's MMA text (metal 1269-1553, about 285 lines) moves beside
  `k_loop_lines` (metal_mma.ml:143); move-only except metal 1404, which becomes `~mma_available`.
- **BE-14** (a, S) [stub; cc once moved; CUDA, HIP goldens] Pure string builders in the gated
  files: cuda 736-757, 966-992, 1103-1124 to `Cuda_mma`; hip 1034-1044, 1099-1143 to `Hip_mma`;
  hoist the re-bound `ptr_decl`/`barrier` (hip 1203, 1236, 1297; cuda 887, 932). Bytes unchanged.
- **BE-15** (c) One `Wmma_like` renderer for cuda_mma.ml:213-276 and hip_mma.ml:154-187: five
  spelling parameters over golden-pinned text; revisit after BE-14.
- **BE-16** (a, S) [cc for the pure parts; stub; CUDA, HIP] CUDA's `hardware_limits` constants to a
  pure `Cuda_limits`, as `Hip_limits`; HIP's scratch arithmetic (hip 1585-1600) to `Hip_limits`;
  one device summary for hip_limits.ml:10-13, hip 397-404, 413-420. `warp_size` waits for #2567.
- **BE-17** (a, M) [cc] cc threads injected probe answers through twelve `X_with ?probed_x` / `X ()`
  pairs ending in `codegen_tag_with`'s 11 optional arguments (cc 279-845, 1026; 42 `probed_`
  occurrences) for one test, `schedule_cache_key_continuity`. A `probes` record with a default.
- **BE-22** (a, S) [cc] backend_impl.ml `make_context`/`make_child` repeat 9 initialisers (284-323);
  lowered_backend_missing.ml spells one `failwith` 33 times; cpu_topology.ml repeats its `.mli`.

#### Hidden passes and flags that do two jobs

- **BE-24** (a, S) [stub; CUDA] `Cuda_mma.record_ptx_compile` (cuda_mma.ml:1064-1067) splits the
  whole PTX into lines, and `new_program` (cuda 1183) materialises it, before testing `!active`.
- **BE-25** (c) `output_debug_files_in_build_directory` doubles as `~always_lock` (cuda 1405, hip
  1512, metal 2277) and `with_runtime_debug ()` disables the kernel cache: documented; see BE-4.

#### Interface hygiene

- **BE-26** (a, S) [cc, Metal; stub] `Slab_alloc.alloc_pool`'s `?mode` and `~alignment`
  (backend_intf.ml:1848) are ignored by all five implementations (verified: backend_impl.ml:156,
  cuda 85, hip 83, metal 306, lowered_backend_missing.ml:35). Remove both, the callers' arguments
  (backends.ml:686, 1144, 1695; metal 853, 879), `Impl.storage_mode_of_pool` (metal 384, 399) and
  the two tests pinning only the ignoring (arrayjit/test/test_metal_{alloc,storage_mode}.real.ml).
- **BE-27** (a, S) [cc] cuda_like_config.ml has no `.mli`; the functor argument signature (404-447)
  is the de facto dialect contract. An `.mli` naming `DIALECT` separates it from the extras.
- **BE-28** (a, S) [cc; stub] Exports without any user (verified): `Cuda_mma.arm_reloads_operands`,
  `m16n8k16_spelling`, `configured_ptx_target`, `arm_accumulator`; `Hip_limits.all_rdna_wave32`;
  `Cc_backend.signing_retry_pause`, `val split_settings`. cc's 17 test-only exports stay.
- **BE-29** (b, own: should every bad setting and ordinal raise `Utils.User_error`?) A bad config
  value surfaces as `Failure "Int.of_string"` (cc 18, 646, 704, 830, 1632), `Invalid_argument` (cc
  410, 514, 580, 708, 790; cuda_mma.ml:1057) or `User_error` (cc 975, 2166; metal 2198); a bad
  ordinal as `invalid_arg "Exec_as_cuda..."` (cuda 395, hip 847; no such module; pinned at
  arrayjit/test/test_backend_selection.ml:32); a node missing from the context as `User_error` (cc
  2315), `Failure` (metal 2501) or `Option.value_exn` (cuda 1644).
- **BE-30** (b, #1463) Further legality sites: render-time `invalid_arg` for an unsupported pair
  (cuda_like_config.ml:640, 774, 816, 887, 897, 916); `reject_link` (metal 2378, cuda 1552).
- **BE-31** (b, #852) backend_intf.ml:2288 `align_timing_queue` names `Hip_timing_phase.probe_event`

#### Comments

Issue references: cuda 126, hip 102, metal 119, cc 92, cuda_like_config 56, cuda_mma 47 (about 830
over both ranges); the readers' samples (105 classified) put load-bearing at 55-65%. Load-bearing,
cuda 2297: "Unmeasured (gh-ocannl-1313): CUDA documents a 512 KiB local-memory ceiling per thread".
Removable, cc 726: "it once shelled out to [uname] per kernel compile."
- **BE-32** (a, S) Displaced: metal 617-622 describes `hardware_limits` (667); cc 286-294 describes
  `simd_flags_with` (423); cc 847-867 describes `codegen_tag_with` (1026) and `target_fingerprint`
  (873). Stale (verified): metal 619 `compile_proc`; metal 850-852, backend_intf.ml:1849-1851 on
  storage modes; hip 1145 "DRAFT"; cuda 2499 `recover_after_launch_failure`; cuda_like_config
  554-561 (HIP-only wording); docs/agent-notes/backend-memory.md:837, :865 (two renamed symbols).
- **BE-33** (a, M) Narration ("used to", "no longer", "ported"; Codex rounds on 11 cc, 5 cuda, 4 hip
  lines) goes; calibration logs inside the `hardware_limits` literals move to the agent notes.

#### Dead or near-dead code

- **BE-34** (a, S) [cc; stub; boxes for the gated files] Verified by grep at c240f2fd8:
  `no_device_backend_missing.ml` and `.mli` (named only at `arrayjit/lib/dune:345`);
  `_cuda_properties` (cuda 433-445); `_suspended` (cuda 27, hip 33); the `set_builtins_in` field,
  `set_builtins_for_device` (body `assert !initialized`) and its uses (cuda 42, 382, 403, 1436; hip
  48, 702, 855, 1793, 1817); `initialized_devices` (cuda 154, 420-423; hip 266, 865-868: `default
  ()` runs once per ordinal, so the membership test is always false); `Dialect.extra_blacklist`
  (cuda_like_config.ml:411, 460: `[]` at 2 library and 8 test sites); aliases at hip 198, 1023-1029.
- **BE-35** (a, S) [Metal] Suspected: the `METAL_HEADERS` builtin (builtins_metal.ml:4-5; its key is
  spelled nowhere else, no render was run); the log-and-reraise wrapper at metal 2472, 2555-2558.

#### Suspected defects (not refactoring)

- **BE-D1** A batch whose kernel names share no prefix names its artifacts `""` on cc, CUDA, HIP
  (cc 2197, cuda 1294, hip 1422); Metal says `"batch"` (metal 2138). Confirm on cc with debug files.
- **BE-D2** cc never removes `<name>.part<k>.c` files left by an earlier compile of the same name;
  the GPU backends do. Confirm: compile one name twice with different miss sets, list the files.
- **BE-D3** cc 705-710 rejects `cc_vector_registers > 256` under a comment saying the bound is 64.

#### Leave alone

- Kernel header and parameter rendering: owned by `C_syntax`; the backends state tokens.
- The Metal runner's failure tracking (metal 103-281): each branch a pinned driver behaviour.
- `host_pinning.ml`, `kernel_code_cache.ml`, `compiler_options.ml`, `hip_limits.ml`, cc's probe
  cache (cc 33-247), `backend_impl.ml` as one file: pure or carefully locked, tested device-free.
- `cuda_mma.ml`'s arm variant, `arm_floor`, `resolve_arm`, inline-PTX renderer: one owner per
  cutoff, pinned by `cuda_mma_cutoffs`, `cuda_mma_arms`, `mma_format_arm_tables`.
- By-name status matching in `classify_failure` (cuda 2538-2568); `metal_max_pools = 16` and the
  `Int.min 8 (recommended_domain_count ())` defaults (cc 1004, cuda 1272): not arbitrary limits.

#### Editor's corrections

- `Cuda_backend.with_select_rendering` is not dead: bench_cuda_select.real.ml:182, 596 (under
  benchmarks/runners/ocannl/, which the reader did not grep) call it. Dropped from the dead list.
- "The code only compiles on the boxes" is too strong: `@check` type-checks both gated backends
  anywhere through `arrayjit/vendor_stubs/`, a tree neither reader listed as touched by a split.
- The slab is not four instantiations of one functor (BE-2); cc's unlocked cache-off compile is a
  parameter to keep, not drift (BE-4); builtins need one prefix rename, not three type parameters.
- Counts: `extra_blacklist` has 8 test sites, not 9; the out-of-memory name match 4 sites; the cc
  bridge 143 lines; `integer_bfloat16_builtins ~dialect:`Cuda_like`` is HIP-only.

### The lifting tier: backend_intf.ml, backends.ml, context.ml (the #852 cluster)

The tier is backend_intf.ml (2,551 lines), backends.ml (2,552), context.ml (3,412; .mli 1,200),
schedulers.ml, memory_budget.ml and five small modules; #852 plans to move it into neural_nets_lib.
Most of the size is essential: ownership, unwind and release ordering are stated as invariants and
fault-injected. The file names mislead: two thirds of backend_intf.ml is a device-description
vocabulary no backend type touches, backends.ml reads a comp in two short spans of one function,
and context.ml is a lineage ledger enforcing tensor-level rules. The cluster is still closed from
below, but #852's touch-list undercounts the rename surface tenfold. The most valuable change is a
design proposal for #852 (CTX-2): compile as explicit stages, so that the comp-consuming `Backend`
signature is gone and backends.ml need not move; the most valuable decision-free one is CTX-1.
Leave alone context.ml's rules and refusal texts: move them, do not merge or reword.

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| I1 device description | backend_intf.ml 138-1839 | mma formats and capability, timing_identity, residency, `hardware_limits` (414-826), `codegen_capabilities` + fingerprint, `backend_facts` + four literals + select-blend DLS override, `Limits_key`/`limits_key`/`untimed_limits`/`reporting_limits`, `parse_static_properties`, SIMD lane choice | Ops, Numerics, Vector_file, Register_tile only (verified on comment-stripped code) | `device_description.ml` + .mli; backend_intf.ml keeps `include` | CTX-1 (a) M |
| I2 buffer and lifecycle state, codegen-link contract, device signatures | 10-136, 1845-2403 | buffer_loc, upload arenas, release hooks, `Constant_key`, `device` and `context` records, merge slab; Slab_alloc, kparam_source, routine, Device_config_common .. With_buffer_retrieval_and_syncing | Tnode, Host_inits, Alloc_census, Low_level, Task, Indexing, I1 | stays | (c) |
| I3 comp-consuming tail | 2404-2551 | link_delta / link_floor types, `module type Backend` | Assignments (2459 only), Lowering_reuse (2456) | up per #852; stays under CTX-2 | (b) #852 |
| B1 layout, liveness, footprint | backends.ml 15-475; in-functor 1276-1360, 1553-1672, 1727-1798 | plan_pool_segments, plan_arena_offsets, alias spans, zero sinking and elision, score_footprint; floor_nodes, plan_group, plan_delta, floor_layout | Low_level, Schedule, I1; in-functor code reaches the device only by `device_facts ()`, `hardware_limits ()`, `find_constant` (verified) | one planner module outside the functor | CTX-8 (a) M |
| B2 transfers | 477-906 | check_merge_buffer, `Add_buffer_retrieval_and_syncing` (applied once, 1253) | I2, Task; `Assignments` only as a private two-constructor tag (561-564) | with Raise_backend | (b) #852 |
| B3 lowering head | 908-948 | lower_assignments, Prior_context_lacks, verify_prior_context | Assignments.lower, get_name_exn | the comp tier | (b) #852 |
| B4 Add_device, wedge guard, init deadline | 988-1248, 2362-2372 | scheduler + no-device backend -> Lowered_backend; two Lowered_backend wrappers | Backend_impl, Task; no Assignments | below the cut, beside schedulers.ml | CTX-3 (b) #852 |
| B5 Raise_backend | 1250-2175 | floor nodes, compile, delta plan / allocate / probe, link | all above | CTX-2, CTX-8 | (b) #852 |
| B6 finalize, registry | 2187-2552 | context release; singletons, names, wrapped_context dispatch | I2, B4, B5 | with Raise_backend | (c) |
| C1 ledger types, handle, constructors | context.ml 19-622 | Buffer_key, frontier, `execution_ledger` (99-263, one `and` group), write tokens, `t`, check_live, derive, routine, cuda/hip/metal/cpu/auto | I2, Backends.query, two Asgns types | `Context_ledger` | CTX-6 (b) #852 |
| C2 compile-time lineage rules | 657-711, 924-1324 | fetch / persist / literal / duplicate-fragment / gradient-reset checks, lineage_frontier, lacks_node_error | C1, Asgns heavily; never the backend | `Context_rules` | CTX-6 |
| C3 compile, link, relink | 624-655, 713-922, 1326-1443 | link_payload, census, retained, finish_link, compile_outcome, relink_outcome | C1, C2, Backends.unwrap | context.ml | CTX-6, CTX-2 |
| C4 run and its checks | 1445-1880 | failure_classifier, poison, rollback, check_lineage_runnable, accumulation and persist checks, run | C1, C2 | `Context_run` | CTX-6 |
| C5 observability, release | 2058-2567 | observability, walk_virtual, retire_*, release, adopt_ancestor | C1, Backends.finalize | `Context_observe`, `Context_release` | CTX-6 |
| C6 host transfers, copy, accessors, decisions | 1882-1946, 2569-3412 | to_host, from_host, copy, get/set values, limits / facts / memory, link_delta / link_floor, lowered_for_decisions, decide_* | C3-C5 | context.ml | CTX-6 |

No `let rec .. and` chain crosses a group; backends.ml and context.ml are in dependency order.
Shared state: `select_blend_override` (backend_intf.ml:1378, DLS), `next_constant_root` (1951),
`shared_write_tokens` (context.ml:265). 57 code lines of context.ml name `Asgns`, 51 before line
1300. schedulers.ml names `Cc_backend` seven times (39-369): cc schedulers, not generic ones.
CTX-1 also touches arrayjit/lib/dune:136, limits_field_classes.ml:1412-1453 and its golden,
refusal_control_manifest.ml:665-670, refusal_control_scan_cases.expected:438-443 and
dead_export_scan.ml:56-58; the `include` keeps every `Backend_intf.x` valid. The move and CTX-6
(move-only, L) re-promote the same path pins: marker_backend_vocabulary.ml,
provenance_tag_inventory.expected, label_dispatch_scan.ml:139-146, env_var_deps.expected,
ll_test_scan*.ml, ll_test_ratchet.ml, cache_key_agreement.ml, codegen_stage_modules.ml.

#### What this changes for #852

Closed from below: verified. Outside assignments.ml, `ir` code names `Assignments` only at
backend_intf.ml:2459 and lowering_reuse.ml:8; autotune.ml names the comp tier only at 13560-13582.

- **CTX-4** (b, #852) The touch-list is stale ("~15 test files plus one ppx golden"). Measured:
  `Ir.Assignments` 830 references in 289 files (test/operations 363 in 222 .ml files, test/ppx 291
  in 3), 167 files by a one-line `module X = Ir.Assignments` alias; `arrayjit.context` on 614 dune
  lines (508 in test/operations/dune); `Ir.Backend_intf.Backend` in 24 files; `Context.Cc_backend`
  44 times in 28 files. test_vectorized_codegen.ml no longer builds comps (arrayjit/test/dune:290).
- **CTX-5** (b, #852) `Autotune.<member>` occurs 5,297 times in 235 test files, but only the 17
  items of `Make`'s result (autotune.mli:4285-4921: `tune`, `time_routine`, ..) leave arrayjit with
  `Context_driver`: 592 references in 158 files. Either those are renamed, or arrayjit's module is
  renamed and the upper tier re-exports it as `Autotune` (no caller changes; scans re-point).
- **CTX-2** (b, #852; a design proposal, not a mechanical change) `Raise_backend.compile`
  (backends.ml:1383-1551) reads its comp in two spans: the lowering head (1386-1415) and the
  prior-context demand (1507-1542). Everything between, and all of link / link_delta / link_floor,
  works on `Low_level.optimized`. Stages: `lower` (comp tier: `lower_assignments`, 908-926, which
  `Context.lowered_for_decisions` already calls at context.ml:3346, plus the comp's demand as node
  sets); `compile_lowered` (lowering, bindings, demand, the transform, an explicit as-written flag
  -> code: the comp-free `Backend` member); `link` (exists). `Context.compile` stays as the
  composition, so the 53 test/operations files passing `~prelowered` do not change. Then
  `module type Backend` names neither `Assignments` nor `Lowering_reuse`: backend_intf.ml needs no
  split, backends.ml can stay whole in arrayjit beside the selects and schedulers, and the move is
  assignments.ml, context.ml, memory_budget.ml, `lower` plus the composition (under 100 lines of
  backends.ml) and autotune.ml:13560-13582; #1755's reference driver wraps comp-free lifted
  backends. What needs design: (i) the demand filter forces placements after codegen
  (`context_nodes`, assignments.ml:240-261), so it splits into a comp-only candidate set and a
  filter still run at 1507; (ii) `Autotune.Driver` trades its `reuse` members for a lowering the
  search holds, and `Lowering_reuse`'s audit seam needs a home; (iii) the per-kernel compile
  census is read at the link (context.ml:1366-1368).

Order of work:
1. Before, no decision: CTX-1 (its file stays in arrayjit under every layout); then CTX-8 to
   CTX-11, CTX-13 to CTX-16, CTX-20. backends.ml and context.ml move whole, so edits merged before
   the quiet window cost the move nothing; none may be open during it.
2. Before, by decision, in place as #1754 was: CTX-2, then the layout (backends.ml up with the
   `Backend` signature, as #852 now reads, or both down); CTX-5. **CTX-3** (b, #852): if CTX-2 is
   declined, B4 is comp-free and goes below the cut.
3. With the move: CTX-4's scripted renames and the path pins; CTX-6 if wanted; CTX-19.
4. After: CTX-7 with #1742's ledger design; #1755. CTX-12, CTX-17, CTX-18 on either side.

#### Oversized definitions

| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| `type hardware_limits` | backend_intf.ml:414 | 413 | essential flat record of 40 fields; about 370 lines are field docs | CTX-17 | (a) comments |
| `Raise_backend` | backends.ml:1250 | 926 | planners 1276-1360, 1553-1672, 1727-1798 (about 330 lines) leave the functor; residue compile, allocate_*, trial_allocate, with_delta, link | CTX-8 | (a) M |
| `Raise_backend.compile`; `module type Backend` | 1383; backend_intf.ml:2446 | 169; 107 | eight sequential steps, 1386-1415 and 1507-1542 the only comp readers; 45 lines of the signature document three optional modes of `compile` | CTX-2 | (b) #852 |
| `execution_ledger` | context.ml:99 | 165 | 24 fields, nine sub-ledgers | CTX-7 | (b) own |
| `finish_link`, `copy`; `allocate_delta`, `finalize` | 713, 3014; backends.ml:1799, 2192 | 201, 178; 138, 135 | dependency edges 734-769, frontier 771-824, ledger 826-852, inputs 854-887; three merge-buffer closures 3049-3122 close over src, dst, tn only; logging tail 1878-1899; per-pool body 2220-2255 nests eight levels | CTX-12 | (a) S |
| `compile_outcome` | 1326 | 102 | essential nesting of seven census brackets; only the 7-tuple changes | CTX-11 | (a) S |
| `check_lineage_runnable`, `Multidev`, `Memory_budget.fit` | 1517; schedulers.ml:55; 85 | 114, 258, 258 | essential | - | (c) |

#### Duplication and restated facts

- **CTX-9** (a, S) backends.ml helpers. `Resource_fault_injection.hit ~artifact:(Pool ..)` at 11
  sites (539 .. 2247) <-> one `hit_pool`; unwind-with-wedge 598-618 <-> 1925-1935 <-> 1950-1958
  <-> 2071-2084; `init_from_host` 706-748 <-> `init_from_device` 834-891; first-failure folds
  962-979 and context.ml:2421-2434 <-> `attempt_each` (backend_impl.ml:220-226). Est. 130 lines.
- **CTX-13** (a, S) `link_delta` / `link_floor` fields restated to add `equal`:
  backend_intf.ml:2404-2439 <-> context.ml:3256-3287 <-> context.mli:920-973. **CTX-11** (a, S)
  the `census` 7-tuple (context.ml:634-641), destructured by position at 721, becomes a record.
- **CTX-7** (b, own: before #1742 or shaped by it) Five functions enumerate the sub-ledgers by
  hand: `create_ledger` 324-350, `rollback_execution` 1478-1501, `retire_written` 2377-2394,
  `retire_routine_unit` 2438-2477, `ledger_census` 2024-2047. A regrouping, not five folds.
- **CTX-24** (a, S; with the utils.ml section's registered-flag finding) `buffer_aliasing`'s
  default is restated at backends.ml:55 <-> memory_budget.ml:97 <-> schedule_cache.ml:676.
- **CTX-23** (c: 10 lines each) `parent` walks context.ml:399-411 <-> 520-529 <-> 2523-2535.

#### Hidden passes and flags that do two jobs

- CTX-2's four skipped-stage flags, each verified. `?prelowered` (backend_intf.ml:2455;
  backends.ml:1387-1414) skips lowering, and with it the covering-zero elision (1306, 1445, 1990)
  and the lineage fork; `link_delta` and `link_floor` restate it as a bool (2513, 2531).
- `?reuse` (2456; backends.ml:1398-1402) replaces lowering by a private copy of a cell's snapshot
  and excludes `?prelowered` by `invalid_arg` (1403-1404); its client is autotune.ml:9556, 9838.
- `?retain` with `relink_outcome` and `rt_relinked` (context.ml:646-655, 1408-1435):
  `compile_outcome` always links (1391); the retained closure re-separates the link stage, once.
- `~probe` (backend_intf.ml:2514, 2533; backends.ml:2022, 2031): plan versus plan and trial
  allocation; Context already exposes two functions each (3273-3302). The least valuable split.
- **CTX-10** (a, S) `Context.run ?timing` (context.ml:1838-1845) skips `check_accumulation_resets`
  and `check_persisted_writes`; its one caller is autotune.ml:7362. Shape: `run` = checks, then a
  dispatch-and-record half the driver calls. Touches `Autotune.Driver.run` (autotune.ml:7292).

#### Interface hygiene

- backend_intf.ml has no .mli: `select_blend_override` (1378) is public DLS state until CTX-1.
- **CTX-14** (a, S) `Backends.wrapped_context`'s constructors (backends.mli:213-218) are used only
  in backends.ml (verified); make it abstract. **CTX-20** (a, S) `Context.Builtins_cc`
  (context.ml:9) re-exports a public library (`arrayjit.builtins_cc`); 7 sources can link it.
- **CTX-18** (a, S) context.mli serves three audiences: of 79 vals about 20 are the user API, 34
  are `Autotune.Driver`'s members (verified by name), 21 are test-only. Reorder by audience; bullet
  the refusals of `compile` (220-303) and `run` (393-463). **CTX-19** (b, #852): a driver submodule.
- **CTX-21** (b, own: are these exception types contract?) Untyped raises a user reaches:
  context.ml:608, 1460, 1620, 3067, 3098 (`Failure`; sibling checks raise `User_error`);
  backends.ml:2419 (`invalid_arg` on an `OCANNL_BACKEND` typo). Tests match `Failure`.
- **CTX-22** (c) context.mli's test-only exports and `points_1d` / `points_2d` (no caller,
  verified; user API) stay; `Context.t.initialized_nodes` is suspected near-dead. #1833's census.

#### Comments

Issue-reference lines: backend_intf.ml 163, context.ml 143, context.mli 108, backends.ml 86; about
80% load-bearing by the reader's samples; 57 lines match a history-wording grep. Load-bearing:
context.ml:2436 "Retirement is not rollback"; backends.ml:950 "Free one pool and drop its census
entry". Removable: backends.ml:535 "multi-streaming was removed"; 1451 "(PR #140 round 6)".

- **CTX-17** (a, M, comments only; after CTX-1) Rewrite the history sentences; rename the retired
  stream vocabulary (backend_intf.ml:1922, `Device_stream` in three backends); move measurements
  from `hardware_limits` field docs (440-447, 783-804) and schedulers.ml:20-34 to the literals.
- **CTX-16** (a, S) Stale (verified): backends.ml:1798 `{!Backend_utils..}` and context.ml:2763
  `[transfer]` name nothing; alloc_census.mli:12 `[allocate]` is `upload_slot`, and 23-25 is wrong
  (hip_backend.ml:572, metal_backend.ml:2029); doc comments stranded at backend_intf.ml:1810-1839.

#### Dead or near-dead code

- **CTX-15** (a, S) verified dead: `No_device_backend_missing` (47 lines; only arrayjit/lib/dune:345
  names it); `get_debug_info` (backend_intf.ml:2332 and six implementations, no call; #1833's
  class). `Resource_fault_injection.is_async_sync_point` is exported but used only at its own :137.

#### Suspected defects (not refactoring)

- **CTX-D1** `Backends.score_footprint` (backends.ml:402-445) promises not to mutate the routine
  (411-412) but calls `plan_alias_spans`, which adds to the caller's `alias_candidates` (213) and
  forces placements (185); under `buffer_aliasing` a lowering scored and then compiled loses
  `restrict`. Confirm by comparing `alias_candidates` around a call; bench_gpt.ml:44 is exposed.
- **CTX-D2** `Multidev.await`, `schedule_task`, `all_work` assert the main domain
  (schedulers.ml:124, 153, 176): `Context.run` on `multidev_cc` from a spawned domain dies with
  `Assert_failure`, and context.mli states no restriction. Confirm with a two-domain test.

#### Leave alone

- context.ml's rules and refusal texts (C2, C4, C6): each is a distinct golden-pinned contract.
- `hardware_limits` flat and re-destructured without `; _` (1551-1712): the classification.
- The registry (backends.ml:2386-2552), `finalize`'s ordering, `Context.add_release_hook`'s lock.

#### Editor's corrections

- `Autotune.<member>`: the reader's 3,748 in 187 files is neither the total (5,050 in 189
  test/operations .ml files) nor the surface at stake (592). `Ir.Assignments` in test/operations
  is 363 references, not 335; the 222 files and 614 dune lines hold.
- I1's readers: "none touches a device/context/buffer type" misses c_syntax.ml (opens
  `Backend_intf`, matches `kparam_source`, 11078-11092) and autotune.ml (`link_floor`, 7287).
  Neither blocks CTX-1, whose touch-list is five files, not one. CTX-7 was (a) in the report.
- Reader-verified only: the unwind and upload-skeleton pairs of CTX-9, CTX-12's `allocate_delta`
  cut, context.mli's 21 test-only vals, the 80% load-bearing estimate.

### arrayjit/lib/assignments.ml, affine.ml and the rewrite tier

Nine files, 8,104 lines (assignments 2,011, online_softmax 1,928, affine 1,912, prefix_scan 1,035,
winograd 535, interval 303, lowered_nests 251, rewrites 69, fp_algebra 60). The size signal is
misleading for three of the four large files: affine.ml is one query engine over one coordinate
view, about a third comment; online_softmax.ml is four pattern recognisers whose length is the
patterns'; interval.ml is a single-owner lattice. The exception is `Assignments.to_low_level`
(551-1787, 1,237 lines): one closure of about 15 functions whose only captures are `static_indices`
and a local exception. Decomposing it (RW-1) is the most valuable change, and it draws #852's cut:
478 of those lines build loop nests from `Indexing.projections` with no Assignments type in any
signature. Second: the tier's shared recogniser skeleton (`Lowered_nests`) is half adopted (RW-8,
RW-9). Leave alone `Affine.pair_conflict`, `read_covered_before` and the three lowering walkers.

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| IR types | assignments.ml 15-93 | `init_data`, `buffer`, `fetch_op`, `accum_rhs`, `t` | Tnode, Ndarray, Ops, Indexing | moves up whole; `init_data` (15-22) has no user in the file (tensor/shape.ml:647, tensor.ml:1122) and belongs to tensor/ | (b) #852 |
| comp algebra, leaf queries | 95-519 | `comp`, `sequence`, `fold_leaves`, `collect_*`, `forward_recomputed` | IR types, Tn | moves up; `can_skip_accumulation` (232-234) is a lowering helper (users 1173, 1357) | (b) #852; #818 |
| lowering, loop-nest half | 553-708, 780-1101 (478 lines) | extent guards 553-580; padding and clamp index arithmetic 581-708; margin resets 780-819; product loops 820-1101 | `Indexing.projections`, Tn, Low_level, `static_indices`; no `t`, `buffer`, `accum_rhs` | stays in arrayjit as the projection-to-nest builder; `resolve_alias` and `set` (714-720, 754-779) are equally free of Assignments types | RW-1 (a); home RW-2 (b) #852 |
| lowering, comp half | 521-550, 723-753, 1102-1787 | `describe_leaf`, `get` (takes `buffer`), `loop_accum`, `neutral_init`, `loop_accum_rev`, `lower_code`, `mark_aliases` | the loop-nest half, `Affine.is_surjective`/`is_injective` | moves up | RW-1 (a); (b) #852 |
| printing, naming, `lower` | 1789-2011 | `to_doc`, `derived_name`, `get_name_exn`; `lower` = cd doc + `to_low_level` + `Rewrites.apply` + `Low_level.optimize` | Rewrites, Low_level | moves up; `lower`'s last two calls are the loop-nest-level entry a standalone driver needs by name | RW-2 (b) #852 |
| view, pair solver, covering | affine.ml 54-720, 1820-1887 | `coord`, `view`, `Loop_ranges`, `Loop_chain`, `pair_conflict`, `peel_guard`, `covers_box` | Indexing | stay | (c) |
| counting | affine.ml 722-967 | `fiber_cardinality`, `image_cardinality_lb/ub` | view | stay (separable, low value) | (c) |
| projection predicates | affine.ml 969-1213 | `ap_of_form`, `is_surjective`, `is_injective` | view | only library consumer is assignments.ml:234, 1208, 1363; `ap_of_form` is shared with containment, so the group cannot leave alone | RW-2 (b) #852 |
| access records, containment, crosscheck | affine.ml 1215-1818, 1889-1912 | `access`, `statement_effect`, `read_covered_before`, `crosscheck` | view | stay | (c) |
| interval.ml | 1-303 | float value lattice with `integral`/`exact` flags | - | stay; no seam | (c) |
| tier and nest view | rewrites.ml 1-69; lowered_nests.ml 11-251 | static `tier`, fixpoint `apply`; nests 11-70, census 109-174, scalar motion 72-107 and 176-251 | `LL.affine_relations` | stay; Lowered_nests grows by the member kit | RW-9 (a) |
| online_softmax core | 9-580, 600-631, 1352-1394 | gates, minting tables, role signatures 120-199, normalizer and hoist 201-580 | Lowered_nests, `Tn.Weak_table` | stays as online_softmax.ml, keeps the .mli and every mutable table | RW-10 (a) |
| fused backward; block fold | 582-1318; 1320-1861 | `find_backward`; `find_fold` | core only (fold also `find_value_pass`) | two new files; the driver (1863-1928) stays | RW-10 (a) |
| prefix_scan | 17-76, 78-353, 355-598, 600-883, 885-1035 | minting, index-only domain, matching, gradient gate, emission | Lowered_nests, Host_inits | one file; only the minting moves to the kit | (c) |
| winograd | 1-535 | gate, minting, own `loop`/`nest_of` (91-100), `find_site`, `rewrite_site` | LL, Idx only | rebase on Lowered_nests | RW-8 (a) |

Glue. In `to_low_level`, `loop_accum`, `neutral_init`, `loop_accum_rev`, `loop` and `lower_code`
form one `let rec ... and` chain (1102, 1246, 1281, 1476, 1489) for a single back edge:
`neutral_init` calls `loop (Fetch ...)` at 1260. Naming the constant-fill lowering (1689-1708)
removes the chain. The only mutable state is per-call refs (`margin_writes`, `reached`).
A split must also touch: `arrayjit/lib/dune:103-150` (explicit module list; a new module with its
own `OCANNL_LOG_LEVEL_*` gate needs a `preprocessor_deps` entry and a line beside
`test/operations/env_var_deps.expected:30`); `test/operations/provenance_tag_inventory.expected`
lines 21-23, 92-96, 123, 194-206 (keyed on file path and enclosing definition: `mark_aliases`,
`one`, `provenance`); `test/operations/ll_test_ratchet.ml:56` (parses `type t` out of
assignments.ml by path); `test/operations/label_dispatch_scan.ml:139` (a canary on
online_softmax.ml's path). The online_softmax split creates no cycle provided `minted`,
`reassociable`, `tile_roles`, `fresh_id` and the three override refs stay in the core.

#### Oversized definitions

| definition | start | lines | essential or decomposable (the cuts, with line ranges) | ID | class |
|---|---|---|---|---|---|
| `Assignments.to_low_level` | assignments.ml:551 | 1,237 | decomposable: guards 553-580, index arithmetic 581-708, accessors 709-779, margin resets 780-819, product loops 820-1101, `loop_accum` 1102-1229, `neutral_init` 1230-1280, `loop_accum_rev` 1281-1475, leaf dispatch 1476-1767, alias pre-pass 1768-1787 | RW-1 | (a) M |
| `lower_code`, `Set_vec_unop` arm | 1506 | 177 | own function: validation 1519-1549, peel-axis choice 1600-1647, split nest 1648-1682; keep the comment at 1554-1570 | RW-1 | (a) |
| `loop_accum_rev` | 1281 | 195 | `target_projections` (1285-1352) is a separate question and lifts out | RW-1 | (a) |
| `block_subst` | 841 | 109 | the `Concat` arm (892-938, 7 levels deep) is a function of four values; optional | RW-1 | (a) |
| `Online_softmax.find_backward` | online_softmax.ml:778 | 541 | recognition 783-1008, contract 1009-1159, emission 1160-1318; emission closes over about 25 matched values, so a cut needs a `backward_match` record like `normalizer` (212-233); reader-verified ranges | RW-10 | (a) M, modest |
| `Online_softmax.find_fold` | 1423 | 439 | recognition 1424-1481, contract 1482-1616, emission 1617-1803, cleanup 1805-1861; same remark | RW-10 | (a) M, modest |
| `Online_softmax.find_normalizer` | 265 | 154 | `complete` (309-413) is a function of one candidate chain; optional | RW-10 | (a) S |
| `Assignments.to_doc` | assignments.ml:1822 | 133 | one match; five arms differ in two helpers | RW-4 | (a) S |
| `Prefix_scan.find_gate`, `eval` | prefix_scan.ml:662, 216 | 225, 121 | one `let*` chain of about 40 side conditions; an exhaustive match with small arms | - | (c) essential |
| `Winograd.find_site`, `rewrite_site` | winograd.ml:166, 341 | 142, 183 | linear predicate list; five numbered emission steps; bitwise-pinned | - | (c) |
| `Affine.read_covered_before`, `is_surjective` | affine.ml:1573, 1022 | 245, 153 | pieces share six refs per write; checked against enumeration by `affine_coordinate_view` | - | (c) |

#### Duplication and restated facts

- **RW-6** (a, S) The integer range of an affine form over symbol ranges has no exported owner
  (verified, all seven read). Owner, private: `Affine.interval` affine.ml:122-129. Rewritten at
  affine.ml:393-400 (`infeasible`), 991-994 (`ap_of_form`), 1099-1103 (`is_surjective`,
  overflow-checked, over widths), 1533-1536 (`vec_runs_disjoint`), assignments.ml:622-635
  (`index_interval`, over a sizes map), low_level.ml:4214-4221 (`within_loop`). Est. 35 lines.
  This is the integer side; the `Interval.t` side (`Low_level.interval_of_index`) is #2573.
- **RW-7** (a, M) Substituting symbols into an `axis_index` has five implementations (verified):
  lowered_nests.ml:235-248 (`subst_idx`, general, option-typed); low_level.ml:4074-4105
  (`subst_step`, the inliner; drops a term mapped to `Sub_axis`, `failwith` on `Concat`);
  low_level.ml:17752-17765 (symbol to `to_ - k`); low_level.ml:18096-18107 (symbol to constant);
  winograd.ml:308-312 plus its `Affine` arm at 489-497. A sixth, rename-only, is `block_subst`
  assignments.ml:871-891. Term decomposition has three spellings: lowered_nests.ml:228-232
  (option), schedule.ml:1328-1333 (`terms_of_index`, typed), affine.ml:219-225 (inside `view`).
  One `Indexing.subst_affine` and the typed decomposition moved to Indexing serve all but
  `block_subst`'s `Concat` arm (lowering policy). `subst_step`'s `Sub_axis` arm must be kept as is.
- **RW-8** (a, S) Winograd bypasses Lowered_nests with a verbatim twin (verified by reading both):
  winograd.ml:91-100 (`loop`, `nest_of` returning a tuple) <-> lowered_nests.ml:17, 20-27;
  winograd.ml:124 (`let*`) <-> lowered_nests.ml:9; winograd.ml:337-339 (`nest_around`) <->
  lowered_nests.ml:46-48 (`wrap`). Its `mentions` (158-159, a count through affine indices) and
  `subst_idx` (308-312, iterators only) reuse Lowered_nests' names with other meanings: rename
  before the `open`. Est. 25 lines. `Sketch_families.serial_nest_with_guards` (307-322) is not a
  twin (other library, passes guards).
- **RW-9** (a, M) What each tier member copies: the gate trio (online_softmax.ml:9-15, 600-606;
  prefix_scan.ml:9-15; winograd.ml:9-15); the minted-node memo with an identical `fresh_id`
  (online_softmax.ml:65-69, prefix_scan.ml:29-33, winograd.ml:41-45), reset and snapshot hook, and
  the `Tn.create ~namespace ... ~id:(fresh_id ())` body five times (online_softmax.ml:94-100,
  624-630, 1387-1393; prefix_scan.ml:67-74; winograd.ml:73-80); `carried` (online_softmax.ml:
  438-444, 1644-1650) against bare `{ prev = get_scope st; next = get_scope st; ... }` literals at
  prefix_scan.ml:892, 935, 936, where the minting order is left to field evaluation order; generic
  census queries living in a member (online_softmax.ml:633-673, prefix_scan.ml:392-433, 637-660);
  `Prefix_scan.accumulation` (380-390), which is `Lowered_nests.reduction` (58-67) plus `Min`;
  three string encodings of a memo key (online_softmax.ml:92, 1385; prefix_scan.ml:65;
  winograd.ml:271-302). A `Minted.Make (struct let namespace = ... end)` owning counter, memo,
  reset and `retained` makes "one namespace per module" structural. Est. 130 lines.
- **RW-4** (a, S) Inside assignments.ml: `get`/`set` rank normalisation 733-745 <-> 758-770; three
  shared tails of the accumulation walkers (1163-1170 <-> 1401-1410, 1181-1183 <-> 1419-1421,
  1218-1225 <-> 1433-1446); seven `Fetch` arms of one fill shape (1701-1750); `to_doc`'s logic
  suffix six times (1867-1937). `try apply_op ... with Invalid_argument _` (1136-1159) stands for
  the arity comparison computed at 1135. Est. 80 lines.
- **RW-12** (a, S) Inside affine.ml: `no_spill` 155-164 <-> 816-825; block enumeration 1119-1123
  <-> 1177-1181. In prefix_scan.ml: `exact_bound` (120-127) restates `Ops.float_exact_int_limit`,
  `neutral` (373-377) restates `Ops.neutral_elem`. Est. 35 lines.
- **RW-5** (a, S) `limit_constant_fill_size`'s default `"16"` is stated at assignments.ml:1755,
  tensor/tensor.ml:1646 and ocannl_config.reference:2382, read through `Int.of_string` (a bare
  `Failure` on a malformed value; online_softmax.ml:1363 likewise). The refusal at 1763 and the doc
  at 34 name `Tnode.set_values`, which does not exist (`Context.set_values`). Fixing changes an
  error text; no golden holds it.
- **RW-2** (b, #852) The block-selection rule has two owners: `Assignments.block_selector`
  (960-975, with the `selects` refinement) and `is_surjective`'s `selector`/`available`
  (affine.ml:1131-1150, without it; the weaker copy only declines more). Decide with where the
  projection predicates live. Same decision: the 478-line loop-nest half, `lower`'s tail,
  `Lowering_reuse.owner` holding an `Assignments.t` as an identity key (lowering_reuse.ml:6-11).
- **RW-16** (c) `Assignments.get_ident_within_code` (1789-1820) <-> `Low_level.` twin
  (low_level.ml:16657): 20 shared lines that #852 puts in two libraries.
- Not duplicates: `Interval.t` (float lattice) vs integer boxes; the mixed-radix walks at
  affine.ml:442-446, 714-719, 1004-1008, 895-902 (four predicates over one walk).

#### Hidden passes and flags that do two jobs

- **RW-3** (a, S) `to_low_level` runs `mark_aliases` (1772-1786) first, which calls
  `Tn.update_memory_mode sliced On_device` and `Tn.set_alias_of`. `Tensor.to_doc
  ~with_low_level:true` calls `to_low_level` to print (tensor/tensor.ml:3050, 3059), so printing
  commits alias marks and a memory-mode intent (verified). Export the two stages and have `lower`
  call both; 55 call sites in 17 test files use the composed form, so keep it as a wrapper.
  Whether the printer should stop marking is a behaviour change, outside the arc.
- **RW-11** (b, #1000) The tier encodes decisions of later phases, all in online_softmax.ml unless
  noted: `find_fold` asks `Tn.most_local_materialized_mode tile = Local` before any placement
  exists (1635-1640); `pair ~stop` picks unfold depth per nest so the later visit cap does not
  materialise a node (1209-1215); the hoist shape exists to lower a read multiplicity the
  virtualizer counts (505-512); tile soundness rests on `Non_virtual 147/148` cited by number
  (1368-1373); `intent_root` approximates "observed" from declared intent (17-26);
  `Rewrites.target` is one member's knob typed as device economics (rewrites.mli:20); Fp_algebra
  runs last because contraction hides the other patterns (rewrites.mli:42-46). None is a defect.

#### Interface hygiene

- **RW-14** (a, S) Exports nobody reads (verified by grep over arrayjit, tensor, lib, bin, test,
  docs): `Affine.coords_to_string` (only affine.ml:528), `Affine.Loop_ranges.is_empty`,
  `Assignments.iter_leaves` (only 1773, 1805), `Lowered_nests.opaque_effect`. `nest_of` gains its
  user with RW-8. Test-only by design: the `set_enabled` overrides, `dprob_local`, `state_owner`.
- `get_name_exn` (1988-1998) raises `Invalid_argument` with a user-addressed remedy beside 21
  `Utils.User_error` sites; documented at assignments.mli:263-267. (c).
- **RW-18** (a, S; belongs to #2572) fp_algebra.ml:10-60 is a structural rewriter outside the two
  files #2572 counts; it needs a precision-carrying child mapper (`map_scalar_children`'s callback
  is `scalar_t -> scalar_t`, low_level.ml:671).

#### Comments

177 issue references in the range; 100 classified (reader-verified): 72 load-bearing, 28
removable, the removable ones mostly one pointer repeated. **RW-13** (a, S, comment-only): about
110 doc lines are verbatim in both affine.ml and affine.mli, 31 in interval; six of the seven
`gh-ocannl-293 293a` tags; the stale `comp` doc at assignments.ml:137-141; the constructor docs of
`fetch_op` (28-43) that exist only in the .ml.
Load-bearing: assignments.ml:1026 "gh-ocannl-878: [extent_guard] above is per-iterator, so a bound
extent whose axis has NO product iterator gets no guard at all"; affine.ml:326 "two sibling loops
may bind one symbol with different bounds".
Removable: affine.ml:626 "before it the rule was re-derived as an ad hoc predicate over five
review rounds of gh-ocannl-693"; affine.ml:739 "(Codex P2 on PR #181)".

#### Dead or near-dead code

- Verified: RW-14's exports; `get_ident_within_code ?no_dots` (1789) is never passed (one caller,
  1823); `to_doc`'s header arm `Some n, None` (1949) has no caller shape; task.ml:3-9 carries a
  ppx_minidebug preamble whose two log statements are commented out.
- Suspected: `Fetch.dims` repeats `Tn.dims_without_padding array`; `resolve_alias`'s recursion
  ("currently impossible" chains, 711).

#### Suspected defects (not refactoring)

- **RW-D1** Depth caps that are arbitrary in the sense of AGENTS.md's limits rule: `unfold
  ~depth:8` at online_softmax.ml:834, 1221, 1437; `Prefix_scan.max_depth = 8` (153); `operand`'s
  `go 4` (prefix_scan.ml:475). Each recursion already terminates: it follows a single writer at a
  position strictly below the current one (lowered_nests.ml:186, 217; prefix_scan.ml:245, 265,
  448). The literal is undocumented (lowered_nests.mli:78-88) and bounds chain length, so a ninth
  elementwise definition declines the rewrite silently. Confirm with a nine-step mask chain.
  `chain ... 16` (online_softmax.ml:926) follows readers forward and does need a bound.
- **RW-D2** lowered_nests.ml:195 calls `Array.zip_exn n.idcs idcs` before the length test at 200,
  so a rank mismatch raises instead of declining; prefix_scan.ml:252 tests first. Reachable only
  if one node is accessed at both `[||]` and `[| Fixed_idx 0 |]` (assignments.ml:735-737 admits
  both). Confirm by a rank-0 node read under `online_softmax`; low confidence.

#### Leave alone

- `pair_conflict`, `read_covered_before`, `covers_box`, the private `coord` constructor,
  `Loop_ranges`/`Loop_chain` as abstract types; `peel_guard`'s 46-line comment (its one home).
- `Set_vec_unop`'s own nest (1648-1682) and two accumulation walkers (roles swapped, 1369-1370).
- `block_subst`'s spelled-out `failwith` arms (886-888): widening the map is a build error there.
- The static `Rewrites.tier` and its fixpoint; `max_rounds = 8` is a contract check, not a limit.
- The double slice-alias check (per leaf 1482-1487, per routine in `optimize_proc`).
- `Affine.crosscheck`: a permanent soak (enabled by test `cpu_fork_join_chains.ml:33`).

#### Editor's corrections

- `to_low_level` is 551-1787, 1,237 lines. The four loop-nest ranges sum to 478 lines, not "about
  520"; 520 needs `resolve_alias` and `set` as well. Only `get` takes an Assignments type.
- The affine-range fold is seven sites counting its private owner (the report said six and seven).
- `to_low_level` has 55 test call sites in 17 files, not three tests; this sizes RW-3.
- `unfold ~depth:8` is three calls; the fourth "site" is prefix_scan's own evaluator.
- The cost reader's "dead conjunct" at lowered_nests.ml:200 is restated as RW-D2. #818's count of
  18 arms (9 library, 9 tests) is confirmed; it gets a comment, not an issue.

### arrayjit/lib/cost_model.ml and the schedule cache

cost_model.ml (2,826 lines; .mli 1,080) holds ONE cost model in three deliberate layers, with no
superseded estimator: the upper-bound extraction (`analyze` 692, priced by `roofline_seconds` 912),
its exact dual (`completion_floor` 848), and the ranking score built on both (`ranking_legs_of`
1958). Each has one definition and production callers; nothing in the file is a retired generation
(verified against the full list of column-0 definitions). The size is the core (about 2,150 lines)
plus three passengers that share no code with it, plus API restatement: the score takes 23 optional
arguments, spelled five times. The most valuable change is a `rates` record, a `counts` record and
one assembler (CM-1, CM-2). Leave the extraction and floor walks alone: they are a dual, not a
copy. schedule_cache.ml (1,357) is well structured; change its comments and two field types only.

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| extraction + chain census | cost_model.ml 9-706, 909-920 | `access_cells`, `access_uncertainty`, `footprints`, `carrier_chains` (336-543), `op_census`, `analyze`, `roofline_seconds` | Low_level, Affine, Ops | stays, the core; the chain census is glued by `op_census`'s `chains_of` closure | (c) |
| floor | 708-907 | `access_cells_floor`, `floor_flops`, `completion_floor` | extraction | stays adjacent to its dual | (c) |
| ranking score | 922-2145 | reuse 940-1117, launch fill 1119-1263, operand census 1265-1615, memory transactions 1617-1923, legs 1925-2145 | extraction, `Low_level.{launch_dims, hardware_axes, Access_fold}` | stays as a unit; interface changes under CM-1, CM-2 | (a) interface only |
| Tile-MMA operand loads | 2147-2422 | `operand_place`, `tile_mma_scopes`, `operand_load_count`, `device_operand_gathers`, `accepted_tile_mma_flops` | Low_level, Backend_intf (the file's only use of it: 2160-2390); nothing from the core | own module | CM-3 (a) S |
| recompute price | 2424-2484 | `cost_of_self`, `recompute_cost`, `modeled_recompute_flops`, the initializer `Low_level.recompute_pricer := ...` (2484) | `analyze` | stays until CM-10 is decided | CM-10 (b) #1000 |
| fork/join work | 2486-2540 | `tile_mma_macs_per_update`, `fork_join_updates` | Low_level, Tnode only | leaf module beside Register_tile | CM-3 (a) S |
| Calibration | 2542-2826 | TSV `row`, `to_line`/`of_line`, `fit`, `report` | `Ndarray.concise_float` only | `calibration.ml`, alias kept in Cost_model | CM-3 (a) S |
| canonical identity, saved schedules | schedule_cache.ml 6-596, 725-744 | `canonical_of`, `canonicalize`, `to_saved`/`of_saved`, `minted_*` | `LL.Canonical_render`, Schedule, `Winograd.minted_role` | stay; glued by the canonical record's fields | (c) |
| key assembly, payloads, versions | 598-962, 1295-1357 | `numerics_tag`, `codegen_tag`, `key_components`, `entry`, three `(*=` version histories | Numerics, Backend_intf, Utils | stay | (c) |
| directory protocol | 964-1293 | regime stamp, record lock, `store_sexp`/`lookup_sexp`, cache-I/O recorder | Utils.Atomic_file, Unix; no schedule knowledge | generic, but no second cache shares it; split only if one appears | (c) |
| calibrate sweeps / pure fitters | lib/calibrate.ml 14-171, 249-339, 410-493 / 173-236, 341-389, 495-700 | `working_set`, `issue_sweep`, `launch_sweep` / `fit_capacity`, `fit_issue_rate`, `fit_fill` | Train, Context, Autotune / `Ir.Cost_model` types only | sweeps stay in lib/; the fitters' home is a layering call beside `Calibration.fit` | CM-18 (b) #852 |

schedule_outcome.ml (308), compile_cost.ml (118), kernel_outline.ml (147) and register_tile.ml
(216) are each one seam.
Glue and move costs. `C_syntax` and `Schedule` depend on the whole cost model for one 55-line
function: the only code uses are c_syntax.ml:131, 134 and schedule.ml:8974 (verified). That
dependency is also what links cost_model.ml, and so the pricer initializer at 2484, into every
backend-using executable (low_level.ml:15684-15690 describes the fallback when it is absent):
move the fork/join group only together with a decision on CM-10. A split must also touch
`arrayjit/lib/dune:103-150` (explicit module list); the `[@label_read]` markers at
cost_model.ml:2588, 2694 travel with Calibration (`test/support/label_dispatch_scan.ml:85`);
schedule_cache.ml is read by path at `test/operations/dune:3732-3734`,
`test/operations/cache_version_history.ml:222` and `test/support/codegen_stage_modules.ml:25`.

#### Oversized definitions

| definition | start | lines | essential or decomposable (the cuts, with line ranges) | ID | class |
|---|---|---|---|---|---|
| `operand_census` | cost_model.ml:1314 | 235 | partly: `staging_guards` 1364-1372 and `admitted` 1380-1396 are pure and hoist; `go`/`reads` (1403-1532) thread eight labelled accumulators through 14 call sites, a `walk_state` record makes each `go st c`; `?shared ?barriers` only select which lists are filled | CM-8 | (a) S |
| `memory_transactions` | 1706 | 197 | cleanly: the per-access closure 1730-1896 uses that access plus four per-kernel values; cuts at flat strides 1740-1759, lane run fold 1766-1797, lane activity 1798-1822, residue step 1827-1843, `address` 1848-1863, counting 1864-1894 | CM-8 | (a) S |
| `ranking_legs_of` | 1958 | 136 | five `with_*` closures of one shape (2007-2054) and the 23-argument head; about 60 lines after CM-2, CM-4 | CM-4 | (a) S |
| `op_census`, `floor_flops`, `access_uncertainty`, `carrier_chains` | 552, 746, 145, 427 | 140, 100, 135, 125 | exhaustive matches with small arms; post-conditions over shared refs | - | (c) essential |
| `tile_mma_scopes`, `Calibration.of_line` | 2232, 2598 | 113, 90 | mirrors the renderer's decision order; three column-count arms that read user files | - | (c) |
| `to_saved`, `of_saved`, `canonical_of` | schedule_cache.ml:452, 517, 121 | 65, 94, 140 | parallel 15-arm exhaustive matches over the optop set; one closure feeding `Canonical_render.emit` | - | (c) essential |
| `codegen_tag` | schedule_cache.ml:622 | 91 | 20 lines of code under 70 of comment | CM-11 | (a) S |
| `working_set`, `issue_sweep`, `launch_sweep` | lib/calibrate.ml:82, 249, 410 | 91, 92, 85 | shared scaffolding: `cyc` 89-91, 254-256, 420-422; warm-up and best-of loop 153-161, 321-329, 476-484 | CM-17 | (a) S |

#### Duplication and restated facts

- **CM-1** (a, M) The score is assembled twice with different wiring. The arithmetic is shared
  (`ranking_legs_of`, called by production at autotune.ml:3760); the gathering of its inputs is
  not. `Cost_model.ranking_seconds` (2109-2145) and `ranking_seconds_of` (2094-2107) have no
  library caller (verified: `git grep -w` finds doc comments in autotune.ml, autotune.mli,
  backend_intf.ml, lib/calibrate.mli, and calls in six test files: cost_model_reuse,
  cost_model_floor, cost_model_selection, model_load_tiebreak, sketch_family_tree,
  conv_family_tree). Production gathers in `Autotune.segments_legs` (autotune.ml:3565-3800), which
  alone sets `fm_tail` (3602), passes `direct_loads` and `occupancy`, takes `mma_flops` from the
  backend capabilities (3652-3655) and defines "staged" (3729-3733). The max of the two legs is
  also written twice (cost_model.ml:2104-2107, autotune.ml:3803-3806). Overlap: the autotune
  section reports the same from its side as a `ranking_rates` record spelled at nine sites; this
  is the cost-model half of one change. Target: `kernel_legs : rates -> counts -> legs` in
  Cost_model, called by Autotune and by the tests.
- **CM-2** (a, M) 23 optional arguments restated: cost_model.ml:1958-1963, 2094-2103, 2109-2113,
  2142-2145; cost_model.mli:559-585, 608-634, 650-673; autotune.ml:3565-3569, 3813-3821. The
  device half already exists as `Backend_intf.untimed_limits`. Est. 160 .mli and 130 .ml lines.
- **CM-4** (a, S) Four identical "divide each context by its fill" functions over three records
  that differ in field names: `filled_staged_bytes` 1562-1569, `filled_shared_loads` 1599-1606,
  `filled_barriers` 1608-1615, `filled_transactions` 1903-1910; records at 1297, 1300, 1303. One
  record, one `filled`, one `add_term` for the five closures. Est. 85 .ml and 40 .mli lines.
- **CM-5** (a, S) `~operand_accepts ~operand_fragments ~operand_loads` are always three fields of
  one `Backend_intf.codegen_capabilities` (types spelled at cost_model.mli:752-768, 777-809,
  816-848; call sites autotune.ml:3652-3655, 5701-5703; calibrate.ml:311-312;
  model_load_tiebreak.ml:208-216). Take the record. Est. 80 lines.
- **CM-6** (a, S) Facts stated in both dual walks: ternary-op weights 661 <-> 810; free unary ops
  684 <-> 836; `2 * m * n * k` 625 <-> 782 <-> 2399. Node-space classification three times
  (`global_in` 947-950, `private_in` 954-956, `operand_place` 2160-2166) and the fourth predicate,
  "staged", owned by autotune.ml:3729-3733 and restated in cost_model_register_tile.ml:250-253.
  An insertion-ordered tally written six times (289-297, 1142-1159, 1224-1239, 1327-1342,
  1720-1729, 2713-2721). Est. 70 lines. Do not merge the walks themselves.
- **CM-7** (a, S) The admission vocabulary has two owners: `Autotune.batch_admission_name`
  (autotune.ml:275-279) and the literals in `Calibration.is_admitted` and `of_line`
  (cost_model.ml:2570, 2604-2611), under a comment claiming single ownership (2543-2545). Move the
  variant into Calibration. `of_line` also parses by `invalid_arg` inside `try ... with _ -> None`
  (2601-2631), which swallows `Out_of_memory` and `Sys.Break`.
- **CM-13** (a, S) `Schedule_cache.key_components : string list` (903) and
  `Utils.config_key_class.Keyed of string` name components by the same strings, linked only by
  the `digest_completeness` scan; one variant in Utils makes a misspelling a compile error.
  `codegen_tag` is recomputed at store and at check (autotune.ml:9755, 9770-9772, 13167-13169;
  train.ml:1189-1216); a `regime` value computed once would own it.
- **CM-19** (a, S; belongs to #2572) Hand-written folds over `Low_level.t`: `has_tile_mma`
  1317-1323, `loop_axes` 961-978, `find_regions` 2250-2264, kernel_outline.ml:13-71; one
  rewriter, `without_tile_mma` 1665-1674. A fold sibling of `map_stmt_children` absorbs them.

#### Hidden passes and flags that do two jobs

- **CM-10** (b, #1000) `Low_level.recompute_pricer` is installed by cost_model.ml's module
  initializer (2484), so the flip-candidate order depends on what the executable links. The
  explicit shape passes the pricer into `Low_level.optimize`.
- `operand_census ?shared ?barriers` (1314) selects which of five result lists are filled;
  Autotune re-gates every list after the call (autotune.ml:3753-3767). Part of CM-8.

#### Interface hygiene

- **CM-9** (a, S) Exports nobody reads (verified): `requested_bytes`, `transaction_sector_bytes`,
  `operand_place`. Test-only (verified): `ranking_seconds`, `ranking_seconds_of`,
  `arithmetic_intensity`, the field `fp_rmw_bytes` (an extra `access_cells` pass per write,
  313-318), `recompute_cost`, `instantiation_cost`, `statement_operand_loads`, and the five
  single-list census wrappers (1549-1558), each of which re-runs the whole traversal.
- **CM-12** (a, S) `entry.codegen` and `entry.objective` are `string option` "so that entries
  written before this field existed stay readable" (schedule_cache.ml:769-778), but `lookup`
  admits only the current `entry_version` (1298) and the library writes `Some` only
  (autotune.ml:13168-13169). The `~default:true` arms at autotune.ml:9771-9772 are reached only
  by entries planted through `test/support/cache_plant.ml:22-29`, whose default is `None`.
  Making the fields `string` keeps the sexp text and needs the planter to supply both tags.
- **CM-16** (a, M) CUDA's `ldmatrix` forms are hard-coded as `~lane_bytes:16` / `~lane_bytes:8`
  (cost_model.ml:2209-2210) in a module whose header says backend-free, while the backend hook
  returns `bool * bool`; have the hook return the load form. `transaction_tile_bytes = 8192`
  (1655) is the one machine constant that is neither exported nor configurable.
- **CM-15** (b, #1463) `Schedule_outcome.cause`'s `stage : string` is matched by string equality
  in `uncontainable` (schedule_outcome.ml:72-77) while backends write literals; a closed variant
  belongs with the decline vocabulary. **CM-14** (b, own: should menu changes invalidate per
  backend family?) `entry_version` (881) is global, and 24 of its 30 listed values are search-menu
  changes scoped to one family; `queued_objective_version` (916) already scopes one policy.

#### Comments

387 issue-reference lines in the range (cost_model.ml 78, .mli 66; schedule_cache.ml 106, .mli
52). Sample of 43 (reader-verified): 13 load-bearing, 30 removable. **CM-11** (a, S,
comment-only): nine review-round narrations in schedule_cache.ml (175, 317, 628, 633, 652, 658,
661, 674, 683; count verified); `entry` field docs duplicated between schedule_cache.ml:762-835
and .mli 335-413; each `Keyed "codegen"` reason written in `codegen_tag` (633-709) and in
utils.ml:379-507; stale statements at schedule_cache.mli:415-417, .ml 811-812, .ml 283 and 297,
cost_model.ml:5 and .mli 1-4 ("the extraction half"), schedule.ml:10859 (`Cost_model.bounded_work`
does not exist; verified). cost_model.mli phrases each term "exactly as before" seven times
where one invariant (mli 260-266) covers them.
Load-bearing: cost_model.ml:2489 "Charging MACs at par let a 2 x (16 x 32 x 32) launch pass the
floor and lose 10x (gh-ocannl-1564)"; schedule_cache.ml:1053 "Only a [Write] open sweeps".
Removable: schedule_cache.ml:683 "(Codex P1, P2 and P1 on staging#1113)"; cost_model.ml:2498
"Moved here from [C_syntax] (gh-ocannl-1458)".

#### Dead or near-dead code

- Verified: CM-9's list; `ranking_seconds_of` has no caller but `ranking_seconds`.
- Near-dead: `entry.finals = None` is built only by `test/support/cache_plant.ml:41`,
  `benchmarks/runners/ocannl/bench_splice.ml:422` and one test; `Stage.pipeline_depth : int
  option` (schedule_cache.ml:48-50) keeps a pre-pipelining encoding (suspected; (c)).

#### Suspected defects (not refactoring)

- **CM-D1** `Register_tile.check` (register_tile.ml:146) declines `live_registers t > budget`,
  where `budget` (37-38) is the over-counting `live_registers` of the widest 4-row default: 34 on
  a 32-register file, 19 on 16. A 5x5 tile on 32 registers is declined (live 35) though its
  `resident_floor` is 31; so is 2x6 on 16 (live 20, floor 15). Verified by arithmetic from the
  code. This is a derived bound, not an arbitrary literal: the hardware enters through `rn_cap`,
  and on both files the budget is never looser than the resident floor. But it is not a hardware
  limit either (register_tile.mli: "not wrong, only likely to spill"); the physical test the
  module itself defines is `resident_floor t <= registers`. Changing it changes the candidate set.
- **CM-D2** `to_saved` raises untyped `Invalid_argument` for an unresolvable symbol or node
  (schedule_cache.ml:392-394, 400-402) where `of_saved` raises the typed `Cause_at (Transform,
  Illegal_schedule _)`; a symbol bound by two loops is left out of `base_syms` (235-240). Under
  strict classification that is `Fatal` (schedule_outcome.ml:227-238). Confirm whether every
  caller in autotune.ml checks `complete` first. Suspected.
- **CM-D3** `fit_fill` returns the last element of its 16..2048 grid (calibrate.ml:576-577) with no
  signal that the device saturated past the grid. Suspected, minor.

#### Leave alone

- `op_census` (552-690) and `floor_flops` (746-842): a dual in which every approximation flips
  direction arm by arm (contract at 708-722); a direction flag would be one function, two jobs.
- `access_cells` (48-119) and `context_fill` (1191-1213): each branch is its own argument.
- The four `(*=` version histories and the asymmetric "hash only the non-default regime" gates in
  `codegen_tag` (684-709): enforced by `cache_version_history` and `schedule_cache_key_continuity`.
- `with_regime_lock`'s unlocked-read retry (1096-1118) and the Read/Write open split (1057-1075).
- `Calibration.of_line`'s 11- and 12-column arms: they read user files no version gate sweeps.
- register_tile.ml's integer `cost` (78-80), `rm_cap = 4` and the tie-break chain (82-119);
  schedule_outcome.ml and compile_cost.ml whole; `kernel_outline.outline_factor = 16`.

#### Editor's corrections

- "No site constructs `None`" for `entry.codegen`/`objective` missed the punned optional argument
  in `test/support/cache_plant.ml:22-29`; the arms are test-reachable (CM-12 resized).
- "grep `lockf`: schedule_cache.ml only" is wrong: utils.ml:2451, 2802 hold a separate artifacts
  lock. The conclusion (no second cache shares the directory protocol) stands.
- `ranking_seconds` is called from six test files, not seven. The two assemblers share
  `ranking_legs_of`; what is duplicated is the gathering of counts, not the arithmetic.
- The four `unfold`-depth sites are RW-D1's; the register-tile finding moved from (b) to CM-D1
  because any change alters the candidate set.

### Foundation: utils.ml, tnode.ml, ops.ml, ndarray.ml and the configuration keys

`utils.ml` (3,995 + 728-line .mli), `tnode.ml` (1,689), `ops.ml` (1,532), `ndarray.ml` (1,493),
four small modules and `ocannl_config.reference`. The size signal misleads for `utils.ml`: 1-2322
is one coherent configuration system, half of it data and prose (registry, classification table,
profile payloads). Every key has a library reader, none is read only by tests, and 19 are named by
nothing outside the library. The most valuable change is a move-only split of `utils.ml` along its
initialisation order, re-exported through `Utils`; its real cost is the generator and seven
path-keyed scans. Second, `ndarray.ml` writes one payload serializer three times. `tnode.ml` lacks
an .mli but has one outside library write of a mutable field, so `type t = private` is nearly free.
Leave alone the matches in `ops.ml`, `Prec_cell`, `Placements`, `indexing.ml`, the registry.

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| settings record | utils 1-51 | `settings` (8 mutable fields) | Base | stays (generator needs one top-level `settings`) | - |
| key registry + classification | utils 53-863, 1648-1857 | `known_config_keys`, `config_key_classification`, value kinds, `config_key_defaults`, profile payloads | Base only | `config_keys.ml` (effect-free) | FND-1 (a) M |
| spelling, sources, profiles, getters | utils 865-2322 | env refusal `let ()` 1114, config file 1471-1556, profiles, `get_global_*`, `Invalid_config_value` | registry; tables `accessed_global_args` 53, `stated_config_args` 1587, `read_defaults` 2069 | `config.ml` | FND-1 (a) M |
| config token lexer | utils 1175-1307 | `parse_config_token` + 4 types | registry | test/support (callers: config_token_parse, config_usage_scan) | FND-2 (a) S |
| artifacts | utils 2324-2876 | names, dirs, `Artifacts_lock`, `--print-routine-artifact`, cleanup `let ()` 2713 | getters, 3 C stubs | `artifacts.ml` | FND-3 (a) M, after #2570 |
| debug runtime, `restore_settings` | utils 2878-3127 | `get_local_debug_runtime`, settings restore | getters, `diagn_log_file` | stays | - |
| process plumbing; helpers; capture; host fingerprint | utils 3129-3437; 3439-3564 + 3887; 3679-3885; 3891-3995 | stderr detach, deadlines, `poll_within`; union-find, list/sexp helpers; stdout capture; `capability_file` | getters; Base; debug runtime; Unix | small modules; helpers into `datatypes.ml` (already `include`d, 3649) | FND-4 (a) S |
| tnode bounds; naming; ops valuations | tnode 349-367 + 940-1037, 540-624 + 1293-1360; ops 1417-1490 | halves split by unrelated groups; valuations sit after the FFI block | - | make adjacent | FND-5 (a) S |
| ndarray printing | ndarray 922-1164 | `render_array`, `to_doc*`, `concise_float` | PrintBox, PPrint, Str | `ndarray_print.ml` | FND-6 (a) S |

Glue: three shared tables (above) and `let ()` effects in a fixed order (1114 -> 1471/1556 -> 2049
-> 2713 -> `restore_settings` 3095 -> 3104); `test/operations/startup_streams` is the oracle.
What else a split touches (verified):
- `eager_config_keys.ml` is generated from `utils.ml` alone (`arrayjit/lib/dune:9-18`; census of
  "direct calls in this file", `generate_eager_config_keys.ml:1-11`). Its 35 keys (cleanup keys,
  `detach_c_stderr`, `device_init_deadline`, 15 minidebug keys) are refused by `state_config`
  (utils.ml:1610); moving their groups without extending the generator makes them statable.
- Path-keyed readers: test_config_consistency, config_usage_scan, env_var_deps (+ .expected:51,
  59), config_var_spellings, startup_streams, test/support/generated.ml, fp_contract_pin_scan_cases.
  New siblings need an .mli or `private_modules`. No call site moves (~570 `~arg_name` sites).
- #2570 (open) defers the 2713 cleanup out of module init and deletes `is_read_only_artifact_lookup`
  (2540, 2848, 2853). Land it first: FND-3 then moves no effect and loses the 2714 constraint
  ("before get_local_debug_runtime"). #2570 drops three cleanup keys from the eager set (decide if
  they may be stated) and must still clean before the debug runtime opens its log file (3033).

#### Oversized definitions

| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| `config_key_classification` | utils:328 | 429 | Essential table; reason strings print into digest_completeness.expected | - | (c) |
| startup cleanup `let ()` | utils:2713 | 165 | `remove_dir_if_exists` 2736-2769, `remove_root` 2789-2831, `remove_scoped_dir` 2837-2843, temp-library sweep 2863-2876; two thirds comments | FND-7 | (a) S, with #2570 |
| `get_local_debug_runtime` | utils:2878 | 162 | 21 key reads, then a 5-arm dispatch 3009-3038 -> config record + `make_runtime`; the default `Db arm uses 7 of the 21 | FND-8 | (a) S |
| `capture_stdout_logs_window` | utils:3704 | 124 | teardown repeated on exception path 3761-3790 and normal path 3794-3825 (they differ on re-raise) | FND-8 | (a) S |
| `create_with_reshape` | tnode:1518 | 88 | `init_buffer` 1536-1573 separable; rest is the repeated record literal | FND-11 | (a) S |
| `unop_c_syntax` | ops:1056 | 104 | exhaustive (op, prec) table; ~45 lines one libm-suffix pattern | FND-10 | (a) S |
| `render_array` | ndarray:988 | 130 | five hand-unrolled axes 1032-1049; goldens depend on its output | - | (c) churn vs risk |

#### Duplication and restated facts

- **FND-9** (a, S) ndarray.ml serializer three times: `write_payload_to_channel` 1198-1280 <->
  `payloads_equal` 1425-1489 <-> `read_payload_from_channel` 1294-1355 (verified), each with a
  12-arm scalar branch the general loop already covers (reader-verified). One `payload_bytes` plus
  inverse, `payloads_equal` = `Bytes.equal`; also `retrieve_1d/2d_points` 478-532 and the twice-run
  `has_nan/has_inf/has_neg_inf` folds (957, 992). ~195 lines.
- **FND-10** (a, S) ops.ml: `precision_to_string` 207, `Ndarray.precision_string` 101,
  `hum_typ_of_prec` 554 restate `prec_string`; `equal_prec` 239 and `compare_prec` 356 restate
  constructor order (`prec_rank`); libm `name ^ "f"` choice in 7 arms (1087-1121), 1057, 1176;
  six-integer or-pattern verbatim 18 times beside `is_integer` 102. ~100 lines; oracle: codegen.
- **FND-11** (a, S) tnode.ml 22-field record literal four times (1442, 1491, 1579, 1611) plus two
  padded-dims and namespace copies -> one private `make` (~70 lines); `print_`/`log_accessible_
  headers` 1657 <-> 1675; memory-mode predicates 693-735 <-> `Placements` twins 1272-1286.
- **FND-12** (a, S) utils.ml pairs: duration parse 3239 <-> 3336; env walk 1061 <-> 2294; boolean
  parse 761 <-> 795; hand-written `equal_*` 1379, 2005; four int-or-none reads 2945-3006;
  numerics.ml bf16 parse inlined (190-197) beside `fp16_mode_of_string` 54.
- **FND-13** (a, S, after FND-3) Bounded stem with digest tail twice: utils:2502-2510 <->
  atomic_file:32-47; `external os_process_id` twice (utils:2392, atomic_file:104).
- **FND-14** (a, S) A default has three owners: read-site literal, the reference's `#key=`, and
  `config_key_defaults` (utils:824); no test compares the reference (no drift today, reader script).

#### Interface hygiene

- **FND-15** (a, S) tnode.mli with `type t = private {...}`. Outside writes of the 10 mutable fields
  (git grep `.<field> *<-` and line-final `<-`, verified): library one, `c_syntax.ml:10802`
  (`backend_info`; add `add_backend_info`); tests two (lineage_recompile_step.ml:57,
  autotune_timing_state_restore.ml:55) clearing `observable`, "never cleared" per tnode.ml:448.
  Also hides 22 test-only/unused names; five `before_accessibility_snapshot := f :: !...` -> one
  `register_*`.
- **FND-16** (a, M) ndarray.mli: 36 `Ndarray.*` exemptions in dead_export_scan.ml:61-102 ("Ndarray
  has no .mli to hide them in"); 36 of 111 names have a library user. ops.mli would hide little (c).
- **FND-17** (b, own: should every user setting mistake raise `Invalid_config_value` or exit 1?)
  Bad values: `Invalid_config_value` (utils:2132) for 35 keys; `invalid_arg` naming the key (765,
  2321, 2889-2964); a `Failure` naming nothing (2947-3006, 3077, 3079; tnode:655;
  low_level:1233-1239; schedulers:257). File errors `failwith` (1501, 1507), unknown profile
  `invalid_arg` (1912), bad env spelling `exit 1` (1114); tnode mixes `User_error`/`invalid_arg`
  (745/760 vs 767; 1552 vs 1566).
- **FND-18** (a, S) Make wildcard classifiers exhaustive, per ops.ml:680-683's own policy:
  `is_binop_nice_infix` 868, `is_homogeneous_prec_unop` 1421, `_binop` 1433, `neutral_elem_at`
  755; over precisions 145, 152, 321. The extending-ocannl touch-list omits six files that match.
- **FND-19** (a, S) 18 test writes `settings.log_level <-` bypass `set_log_level` (3049), which also
  sets `Debug_runtime.log_level` (reader-verified).

#### Configuration keys

Census (re-derived, verified): `known_config_keys` (utils.ml:57-278) has 203 literals, no
duplicates (194 is stale); each has a `~arg_name:"<key>"` site in arrayjit/, tensor/ or lib/, so
none is unread or test-only. 19 (all Execution_neutral) have no mention in any spelling under test/,
arrayjit/test/, tools/, bin/, benchmarks/, .github/ but digest_completeness.expected (a 20th,
`virtualize_footprint_materialization`, is driven through its settings field).

| key | library reader | class |
|---|---|---|
| never_capture_stdout; multidev_num_devices; log_buffer_aliasing; log_memory_budget | utils.ml:3127; schedulers.ml:257; backends.ml:56; memory_budget.ml:54 | FND-20 (b) own |
| snapshot_every_sec, elapsed_times, hyperlink_prefix, logs_print_scope_ids, logs_verbose_scope_ids, prev_run_prefix | utils.ml:2882, 2892, 2930, 2931, 2932, 2942 | FND-21 (c) |
| toc_entry_minimal_depth/_size/_span, debug_highlights, diff_ignore_pattern_pcre, diff_max_distance_factor, debug_scope_id_pairs, debug_log_truncate_children, debug_log_prune_upto | utils.ml:2946, 2950, 2954, 2974, 2983, 2986, 2989, 3001, 3005 | FND-21 (c) |
| legality_crosscheck (one test enables it) | affine.ml:1897 | FND-22 (b) #1463 |

- **FND-20** (b, own: cover, keep as tooling, or retire) Four keys gate paths no test enables.
- **FND-21** (c) 15 ppx_minidebug pass-throughs: developer tooling, compiled out unless
  `OCANNL_LOG_LEVEL_<MODULE>` is set; the default `debug_backend=db` arm (3032-3038) ignores 12.
- **FND-22** (b, #1463) Only `cpu_fork_join_chains.ml:33` sets it. Kept for it: ~215 lines of
  sketch_families.ml matchers (662, 1289), c_syntax.ml:6399-6463, part of schedule.ml:7624-8082.
- **FND-23** (b, own: delete the key or give the field a reader) `enable_device_only` is
  write-only (verified): field low_level.ml:1221, filled at 1241, written by lib/train.ml:26,33 and
  7 test files, read by nothing; yet registered (utils.ml:153), `Code_borne` (340: in the cache
  identity, changing no code), documented (reference:2012), in digest_completeness.expected:13.

#### Comments

Issue-reference lines: utils 168 (+11 "Codex"/"PR #"), numerics 40, ops 39, tnode 29, ndarray 12,
atomic_file 1 (+10 "Codex P2, round N"). Load-bearing: utils ~30%, tnode/ndarray/indexing ~90%, ops
~80%, numerics ~50%. Kept: tnode.ml:1398 `docs/design/signed-index-precision.md: index arithmetic
is signed int32`; ops.ml:724 `[Add]'s is [+0.], deliberately not IEEE's ... [-0.]`. Removable:
utils.ml:888 `A lowercase [ocannl_<key>] used to be read as well`; 1104 `(Codex P2 on PR #389)`.
- **FND-24** (a, S) Strip review history: utils.ml:865-1152, the golden-printed reason strings at
  398-409 and 540-551 (re-promote digest_completeness), atomic_file's Codex tags, numerics 126-168.
- **FND-25** (a, S) Stale (verified): `with_device_init_deadline`'s doc (3355) attaches to
  `poll_spin_seconds` (3380); tnode.ml:1240, 1250 cite removed tnode-level functions (663-666);
  ndarray.ml:947 `Utlis.settings.with_log_level`; ops.ml:1157 error names `vec_unop_c_syntax`;
  commented-out `Shl`/`Shr` arms at ten sites (594-1029).

#### Dead or near-dead code

- **FND-26** (a, S) verified: `hum_typ_of_prec` 554, `c_rawptr_to_string` 1287,
  `rawptr_to_string_hum` 1290, `c_ptr_to_string` 1293, `ptr_to_string_hum` 1296 are reached only
  from the dead `Ndarray.c_ptr_to_string`/`ptr_to_string_hum` (751-759); also `is_binop_infix` 866,
  `is_assign_op` 997, `precision_to_string` 207. ~45 lines; dead_export_scan exemptions shrink.
- **FND-27** (a, S) verified: datatypes.ml `rebalance` re-matches `t` six times (122-134).
- **FND-28** (a, S) suspected: ops.ml:1492-1532 force-link calls may be unneeded; needs a build.

#### Suspected defects (not refactoring)

- **FND-D1** utils.ml:3748, 3778, 3809 (verified): `eprintf` formats spell `\\n`, a literal
  backslash-n, on the stdout-capture reader-domain error path. Confirm by raising in that domain.
- **FND-D2** utils.ml:2384-2389 (verified): `try assert (Sys.is_directory dir) with ... -> mkdir`;
  under `-noassert` the test is skipped and no mkdir happens. Latent (no build uses `-noassert`).
- **FND-D3** utils.ml:3080-3082 (verified): `check_half_prec_constants_cutoff` goes through
  `Float.of_string_opt`, so a typo (`16384,0`) becomes `None`, which `Ops.exceeds_fp16_cutoff`
  (ops.ml:171-173) reads as "no cutoff": the fp16 constant check is silently off. The reference
  (176-185) documents no off switch; every other numeric key fails closed.

#### Leave alone

- Registry/classification/reference/scan triangle (utils.ml:53-863): large because exhaustive.
- ops.ml per-op/per-precision matches, `apply_prec`'s impossible arms; `Tnode.Prec_cell`,
  `Tnode.Placements` (185 qualified uses), snapshot destructuring 826-938 (compile-time checklist).
- ndarray `flat_reader`/`flat_writer` specialisation (no boxing); indexing.ml; atomic_file logic;
  `most_local_materialized_mode` re-reading its key per call (tnode.ml:653; a test relies on it).

#### Editor's corrections

- `enable_device_only` was listed as "tested through a programmatic switch"; its field has no
  reader (FND-23). ~570 `~arg_name` sites, not ~670; the or-pattern is verbatim 18 times, not 32.
- Moving an eager-read group changes what `state_config` refuses (stronger than reported); part of
  schedule.ml's procedural legality code is live, not crosscheck-only.

### tensor/ (except the solver) and lib/

`tensor.ml` (3,091), `operation.ml` (1,249), the ppx files (5,113) and lib/ without `calibrate.ml`
(4,895, of which `train.ml` 2,218). The size signal is misleading for `tensor.ml` and
`operation.ml`: the first is a session state machine (31 module-level mutables, each classified by
a scan-enforced `[@@mutation_serial.*]` attribute) plus construction, with printing only 361 lines;
the second is uniform 6-8 line operators plus a functor whose rebindings OCaml's optional-argument
rule forces. The signal is right for two definitions: `Ppx_cd.translate` (1,513 lines) and
`Train.tune_placements` (1,185). The two most valuable changes are the recognize-then-generate
collapse of `Ppx_cd.translate`, whose oracle is byte-exact expansion (`tools/ppx-output-diff.sh
BASE HEAD` exits 0, `test/ppx/*_expected.ml` unchanged), and the move-only cut of placement tuning
out of `train.ml` (60% of the file, verified to read nothing else in `Train`). Leave alone the
statement order inside `Tensor.op` (980-1511, refusals before the first mutation) and the
Persistence / Checkpoint / Safetensors layering. One suspected defect is confirmed as written:
`Operation.At.( .@[]<- )` writes the gradient (TNS-D1).

#### Seams

| group | lines | what it holds | depends on | proposed home | class |
|---|---|---|---|---|---|
| tensor.ml types, `Weak_root`, roots, owner cells | 1-412 | `t`, `diff`, `handout`, `session_state`, `Owner_cells` | Tn, Asgns, Shape, Row | stays | - |
| tensor.ml checkpoint state | 414-625 | `open_nodes`, `handouts`, `take_checkpoint`, `last_closure`, `record_checkpoint`, discard table | above, `Shape.set_on_closure` (532) | stays | - |
| tensor.ml errors and Tn hooks | 810-893 | `Session_error` + printer (819-829), `discarded_message` (831), `check_not_discarded` (838), hook install (879-885) | `discarded_by` (584) | 819-836 hoisted above 414 | TNS-1 (a) |
| tensor.ml construction core | 895-1851 | `op` (980), `binop`/`unop`/`ternop`, terms, `param` | all above | stays | - |
| tensor.ml rewind API | 2036-2176 | `restore_checkpoint`, `rewind*`, `checkpoint`, `with_checkpoint`, `with_rewind` | from 627-2035 only `Session_error`, `discarded_message` (verified by grep) | directly after 625 | TNS-1 (a) |
| tensor.ml `Scheme` | 2180-2646 | trace/instantiate, id-neutral windows, `For_ppx` | `checkpoint`, `rewind`, `with_rewind`, `term`; WRITES `session_state.next_id` (2216, 2225) and `made_by_traced_body` (2342, 2344) | stays | TNS-3 (c) |
| tensor.ml printing | 2731-3091 | `to_dag`, `to_printbox`, `to_doc`, `print`, `print_tree` | types, `check_not_discarded`, `Context` (2761, 2767); writes no state; nothing in 1-2730 calls it | `tensor_print.ml` behind a facade | TNS-2 (b) own |
| operation.ml `At` | 15-37 | value/gradient accessors | `Context` (8 uses) | stays (see below) | - |
| ppx_cd `translate` helper closures | 574-1058 | `assignment_op`..`ternary_op`, `shape_infer`, four `process_*` builders, `process_raw_accum` | capture `punned`, `loc`, `bad_pun_hints`, `loop` | top level of ppx_cd.ml | TNS-4 (a) |
| ppx_op late-binding guard; scheme machinery | 34-187; 323-657 | `guard_late`; attrs, operand evidence, `wrap_schemed` | Ppx_shared, Einsum_parser | `ppx_op_late.ml`, `ppx_op_scheme.ml` | TNS-8 (a) |
| train.ml recipes, compile seam, init/run-once | 17-612, 1956-2218 | `grad_update`, `sgd_*`, `Lr_schedule`, `Outlier_detector`, `to_routine`, `init_params`, `run_once`, `printf` | Tensor, Context, Autotune (4 names) | stays | - |
| train.ml placement tuning | 614-1954 | `placement_arm`, `placement_problem`, digests, `shipped`, `must_propagate`, `release_quietly`, `release_on_raise` (729-746), `settle_decided`, `tune_placements` | Autotune (64 names), Context, `Ir.Schedule_cache`; from tensor/ only `Tensor.iter_embedded` (633) | `lib/placement_tuning.ml` + `.mli`, `Train` re-exports | LIB-1 (a) |
| parallel.ml `data_parallel` | 123-384 | drives the raw backend (`Backends.backend_module`, 141), the only lib/ module that bypasses `Context` | Backends | port to `Context` | LIB-5 (b) #852 |
| nn_blocks, persistence, checkpoint, safetensors | whole | topic sections; format + I/O + API | - | stay | - |

Glue. In tensor.ml the rewind API sits 1,400 lines below the state it restores only because it
needs `Session_error` and `discarded_message`; `check_not_discarded` reads `discarded_by` (584) and
cannot rise above it. In train.ml no `let rec ... and` crosses groups. Inside 614-1954 no name
defined elsewhere in train.ml occurs outside a comment (grep of every top-level name), and the
rest of `Train` uses one name defined inside, `release_on_raise` (2084, 2089, 2155, 2188, 2197).

What a split must also touch:
- tensor.ml facade (TNS-2). `Tensor.print` must stay in `Tensor`, so the core file is renamed and
  `tensor.ml` becomes `include`s. That re-keys `test/operations/mutation_serial_scan.ml:17`
  (hard-coded three-path corpus; rule deps at `test/operations/dune:12234-12235`; 41 golden lines),
  `test/support/open_node_scan.ml:74` (`owner_file = "tensor/tensor.ml"`; 7 golden lines),
  `provenance_tag_inventory.expected` (6 lines), `env_var_deps.expected:48`, the module list at
  `tensor/dune:61` and the per-file `OCANNL_LOG_LEVEL_TENSOR` gate (`tensor/dune:43-46`).
  `debug_name_scan` walks `tensor/` by prefix and needs nothing. Module-initialisation effects at
  507, 532, 829 and 879-885 must stay linked and ordered. #852 keeps `tensor/` above `context/`,
  so neither the printers nor `At` have to leave tensor/ for it.
- `Scheme` as a file (TNS-3) would put its four writes to core state outside
  `mutation_serial_scan`, which tracks only a file's own top-level bindings.
- train.ml (LIB-1): `lib/dune` module list; 19 `lib/train.ml:<placement fn> ?arg` lines of
  `optional_arg_inventory.expected`; `test/operations/debug_name_scan.ml:147`, whose
  `"lib/train.ml"` self-test reads `[@message_only]` (all three sites, 1723, 1830, 1839, move);
  train.mli:502-834 moves too. No call site changes (228 `Train.tune_placements`).
- ppx files: `tensor/dune:67` module list only; no golden or scan names a ppx source path.

#### Oversized definitions

| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| `Ppx_cd.translate` | ppx_cd.ml:574 | 1,513 | Decomposable: helper closures 574-1058; one `match` (1059) with arms for literals 1071-1127, inline records 1128-1193, einsum 1287-1437, accessors 1438-1567, comments 1568-1625, assignment forms 1626-1893 (31 patterns, 18 bodies), structure 1894-2067 | TNS-4, -5, -6 | (a) M each |
| `Ppx_op.translate` | ppx_op.ml:767 | 872 | Half essential (about 45 short arms). Cut: toplevel-function arm 1246-1464 (four local helpers, two branches) as a function taking `~translate`; an `env` record for the 11 re-specialised recursive calls | TNS-7 | (a) M |
| `Tensor.op` | tensor.ml:980 | 532 | Sequencing is essential. Three cuts that move no mutation across a refusal: operand ordering 1004-1070, value-node creation 1126-1153, backprop fragment assembly 1376-1499. The gradient half closes over about 14 names; further cuts need a record. Shares lines with open #1979 | TNS-14 | (a) M |
| `Train.tune_placements` | train.ml:771 | 1,185 | Half essential (one closure over about 15 mutable cells). Pure pieces: arm-summary renderer 977-1041, dropped-tensorized note 1453-1473, placement store 1094-1239. Arms 1374-1448, flip chain 1506-1888 (nesting 9 deep at 1755-1770) and replay 1890-1954 as stages need a call-state record | LIB-2; LIB-3 | (a) S; (b) #1000 |
| `Tensor.to_dag` / `to_doc` | tensor.ml:2780 / 2922 | 117 / 151 | `to_dag`: see hidden passes. `to_doc`: four independent sub-documents (2984-3065) plus index selection | TNS-15 | (a) M |
| `Parallel.data_parallel` | parallel.ml:136 | 250 | Linear script, nesting <= 3; a split needs a 12-field record for no reader gain | LIB-5 | (b) #852 |
| `Persistence.save` | persistence.ml:329 | 120 | collect 334-362, merge-existing 364-395, offsets 397-410, write 415-447; `read_kept_entries` extracts cleanly | LIB-10 | (a) S |
| train.mli `tune_placements` doc | train.mli:585 | 202 | Paragraphs headed by issue number in landing order (677, 698, 710, 726, 735, 743, 759, 781) | LIB-6 | (a) M |

#### Duplication and restated facts

- **TNS-4** (a, M) Four copy-adapted assignment builders under the file's own
  `TODO: collapse these` (ppx_cd.ml:653): `process_assign_ternop` 654-736 <-> `_binop` 737-812 <->
  `_unop` 813-883 <-> `process_vec_unop` 884-937; the target shape is `process_raw_accum`
  (985-1007). Keep the trace-string difference (699, 776 `expr2string_or_empty`; 848
  `string_expr`). Lifting 574-1058 to top level lands with it. Est. 190 lines removed.
- **TNS-5** (a, M) Assignment surface forms 1626-1893: one recognizer returning `{accu_op; lhs;
  op; rhses; annot}` plus one dispatch (the clause-order hazard of the TODO at 1645). Est. 150.
- **TNS-6** (a, M) Einsum-operator arms ppx_cd.ml:1287-1437 <-> ppx_op.ml:867-925 + 974-1025 (the
  same eight shapes); numeric-literal arms ppx_cd.ml:1080-1127 <-> ppx_op.ml:825-866. Shared
  recognizers in `Ppx_shared`, one arm per ppx. Est. 230 lines. Reader-verified.
- **TNS-9** (a, S) The operator set has four hand-kept owners and no test relates them. The fact is
  `Make_DSL.O` (operation.ml:1148-1233); the copies are `Ppx_shared.operators`
  (ppx_shared.ml:1000-1021, under `TODO: Auto-generate this list`), `Ppx_op.is_op_primitive`
  (ppx_op.ml:661-697, 31 names) and `Ppx_op.tensor_operand_ops` (ppx_op.ml:361-392). Verified
  drift: `tensor_operand_ops` lists `@^`, `@-`, `exp2`, `mul3`, none bound by `O`; `O` binds `<=`,
  `>`, `>=`, absent from `operators`. `Ppx_shared.assignment_ops` (587) restates
  `Ir.Ops.assign_op_cd_syntax`, and the `%cd` error texts (ppx_cd.ml:589-594, 603-604, 623-625,
  633) restate table keys (603 omits `not`, 633 omits `mul3`). Change: one test asserting the ppx
  sets are stated subsets of `O`'s names; error lists built from `Hashtbl.keys`.
- **TNS-10** (b, own) Resolving the drift: does `Operation.exp2` (205, in no DSL) join `Make_DSL`,
  and do the four extra names leave `tensor_operand_ops`? It changes what `%op` accepts.
- **TNS-12** (a, S) operation.ml pairs, about 90 lines: `threefry4x32_crypto` 471-495 <-> `_light`
  497-521; `uint4x32_to_prec_uniform` 339-369 <-> `...uniform1` 371-405; `uniform` 886-892 <->
  `uniform1` 915-921. `%cd` binding names feed generated labels: oracle is the codegen goldens.
- **TNS-18** (a, S) tensor.ml: `number` 1610-1626 <-> `bits` 1628-1639; rewind-on-exception
  2160-2164 <-> 2174-2176 <-> 2467-2469 (both verified); `last_closure` patching 608-617 <->
  2025-2029; gradient-node minting 1337-1346 <-> 1721-1730 (keep `Tn.create` flowing into
  `note_open_node`, which `open_node_scan` follows). Est. 60 lines.
- **LIB-2** (a, S) In `tune_placements`: five inline release-then-reraise snippets (1263-1268,
  1273-1278, 1334-1336, 1917-1919, 1932-1937, verified) beside `release_quietly` (734), which
  prints unconditionally where the copies use `logf` (needs `?log`); the store 6-tuple built at
  1119 is destructured at 1140, 1168, 1205; the comment at 1240 is repeated at 1242. Est. 50 lines.
- **LIB-9** (a, S) Text state codec train.ml:552-605 (`Outlier_detector`) <-> mixed_prec.ml:124-182
  (`Loss_scaler`), same `fail`/`fields`/`field`/`int_field` (verified); scalar accumulator
  train.ml:57-58 <-> 260-264 <-> 456-458 <-> mixed_prec.ml:219-223; `grad_checksum` (258-281) <->
  `grad_l2_norm` (454-479) skeleton. Est. 50 lines.
- **LIB-10** (a, S) Node key `namespace ^ ":" ^ id` at persistence.ml:238 <-> 540 <->
  checkpoint.ml:66 (verified); sexp reader preambles persistence.ml:74-86 <-> 156-168; `load`
  473-521 <-> `restore` 526-574 frame; `Safetensors.dtype_size` (34-39) <-> `prec_of_dtype`
  (163-175), re-checked at 203-209 "if the two tables drift". Est. 80 lines.
- **LIB-11** (a, S) nn_blocks.ml, the file users read first: `cross_attention` (420-433) is
  `multi_head_attention` (339-367) minus mask and RoPE, 9 of 12 body lines equal (verified);
  `max_pool2d_copy` (588-609) differs from `max_pool2d` (552-577) by line 602; `?(epsilon = 1e-5)`
  is defaulted six times (369-464). Oracle: `nn_blocks_definitions` scheme goldens.

#### Hidden passes and flags that do two jobs

- **TNS-15** (a, M) `to_dag` runs twice through a mutable closure (tensor.ml:2886-2895, verified):
  it renders with a recording `retrieve`, clears `visited`, swaps `retrieve`, renders again.
  Explicit stages: plan (elision, embedded flags), read (`Context.to_host_all`), render. Fold the
  four payload arms 2839-2883. Oracle: print goldens, `print_tree_one_recompute`.
- **LIB-4** (a, S) `tune ?eager` (train.ml:900, 936) makes the search wrapper also compile; passed
  once (1906). The replay path should call `compile_deferred` itself.
- **LIB-3** (b, #1000) `ship` recursing over fallbacks (1292-1362) and `cold ()` (1365-1889) fuse
  arm search, flip chain and store replay: the shape #1000 redesigns; do not pre-empt.
- **TNS-13** (a, S; feasibility not checked) `Tensor.op` picks among `?ternary_op ?compose_op
  ?transpose_op ?shape_logic` by `List.length orig_ts` (1177-1189, `assert false` at 1188) and
  rewrites the placeholder `Uint4x32_to_prec (lazy (assert false))` of operation.ml:360 (1172-1176).

#### Interface hygiene

- **TNS-11** (a, S) operation.ml has no `.mli` and should not get one (a fifth copy of the operator
  list). Wrap in `open struct ... end` the names with no outside user: `grad` (9), `mul` (79),
  `is_prohibit_grad` (113), `log_2` (203), `transpose_op_of_spec` (54) and the four bootstrap
  modules `NDO_before_*`/`NTDSL_before_div`. Five `dead_export_scan` exemptions go.
- **TNS-17** (a, S) tensor.mli: `{!op}` at :19 names a value the interface does not export;
  `[Node.pp_print]` at :822 names nothing that exists (verified). `consumption` (36) and `handout`
  (23) are concrete with no outside matcher (reader-verified) and can be abstract.
- **TNS-20** (b, own) Which exception does a user-reachable construction error raise? Today: bare
  `Option.value_exn` at tensor.ml:917-919, 926 (`[%cd t.grad =+ ...]` on a non-differentiable
  `t`); `invalid_arg` at 676, 731 beside `Session_error` for the sibling cycles (1051-1057);
  operation.ml:1067 `invalid_arg` four lines below `Utils.User_error` (1063).
- **LIB-13** (b, own) `shipped.ship_arm : string` ("A" | "B" | "flip" | a label) beside the
  `placement_arm` variant; `Nn_blocks.reduce_specified_axes` rewrites einsum text with `Str`
  (nn_blocks.ml:211-217) for want of a spec API in `Shape`.
- (c) train.mli argument order (`to_routine ctx ?opts bindings comp` vs `tune_placements ?opts ctx
  loss comp bindings`): 231 and 228 call sites.

#### Comments

Issue-reference lines (recounted): tensor.ml 104, tensor.mli 47, operation.ml 22, ppx_op.ml 20,
ppx_shared.ml 10, ppx_cd.ml 6; train.ml 95, train.mli 63, nn_blocks.ml 21. Reader-classified
samples: tensor.ml about 25% load-bearing (the removable ones are mostly a repeated bare tag:
gh-ocannl-1301 13 times, -1796 9, -1724 7); lib/ about 60%, the placement block about 50%.
- Load-bearing: train.ml:70 "A terminal is recognized by the gh-ocannl-1724 contract";
  tensor.ml:1017 "this still degenerates to the id order, see gh-461". Removable: train.ml:782
  "... misdirected the CUDA benchmark debugging on PR #140"; operation.ml:304 "(formerly spelled
  [0.5 + 0.5])".
- **TNS-19** (a, S) tensor.ml:1213-1239 (27 lines over 20 of code) states a rule that
  tensor.mli:200-213 and docs/agent-notes/graph-and-autodiff.md:152-170 also state; 1229-1231 says
  a rejected construction means `unsafe_reinitialize`, while the message at 1254-1255 says
  `Tensor.rewind_to_last_closure` (verified). Drop repeated tags and history clauses (245, 1409,
  1624, 1883; ppx_op.ml:47, 1264; operation.ml:11).
- **LIB-6** (a, M) Re-key train.mli:585-786 by topic (what ships; the three callbacks;
  containment; call budget; flips; store; forcing). Body comments restate it: train.ml:854-893 <->
  train.mli:647-664, 1078-1093 <-> 759-779, 1518-1550 <-> 698-724. Five "review round" tags (651,
  1508, 1676, 1772, 1783). Stale, verified: train.mli:58-59 (`every_non_literal_on_host` exists
  nowhere), :420, :439 (`ctx.ctx_buffers` is not a `Context.t` field); nn_blocks.ml:263 "Current
  default" (every block defaults `No_pos_embed`); nn_blocks.ml:68-73 doc comment sits on
  `set_uint32_id`, not `class_ids_of_int_list`.

#### Dead or near-dead code

- **TNS-16** (a, S) Printer arguments. `?force` is ignored: `ignore force` at tensor.ml:2899
  (`to_printbox`), 2924 (`to_doc`, where it is a required label), 3085 (`print_tree`); `print`
  (3073) only forwards it to `to_doc`. Verified. Passing it: 10 code sites (lib/train.ml:2215,
  2218; hello_world_op.ml:78-79; rewind_to_last_closure.ml:152; test_extend_dsls.ml:48, 56;
  test/einsum/gnn_broadcast.ml:36, 44, 49) and two recipes, AGENTS.md:137 and
  docs/slides-shapes_and_einsum.md:441; train.mli:847, 861 say `printf` "assumes [~force:true]".
  Removal turns the AGENTS.md recipe into `Tensor.print ~here:[%here] ~with_code:false
  ~with_grad:false`. Also dead: `?with_backend_info` (ignored at 3089, no caller); `?single_node`,
  `?embedded_only` (never passed: 2794's `None` branch and 2823's test are dead);
  `max_sublabel_length` (892, no reader); exports `header`, `log_debug_info`, `to_doc`.
- **TNS-5** ppx_cd.ml:1845-1848 repeats 1685-1688 byte for byte in the same `match` (verified by
  `diff`): unreachable. Fallbacks `unary_op` (596-605) and `vec_unary_op` (606-615) are unreachable
  (callers are behind `Hashtbl.mem` or pass `"id"`, verified); the latter names
  `Shape.Uint4x32_to_prec_uniform`, which does not exist (shape.mli:288).
- **TNS-7** ppx_op.ml `~num_configs`: created `ref 0` at 1644, forwarded at 11 sites, never
  dereferenced; `translate_block_tensor ~opt_label:_` (302). Verified.
- **TNS-21** (a, S) `Operation.init ?fetch_op` (operation.ml:1016) can only raise: 1018 always
  passes `~init_data`, and `Tensor.term` rejects both (tensor.ml:1584). Verified.
- **LIB-8** (a, S) `Train.CDSL.enable_all_debugs ?hosted_only` and `disable_all_debugs
  ?restore_defaults` (train.ml:23-33) only assign `virtualize_settings.enable_device_only`, which
  no library code reads (low_level.ml: field 1221, config read 1241, record init 1255; verified).
  No caller passes either; `optional_arg_inventory.expected:138, 140` record both as
  "implemented". Lands with the settings-side removal of the field.
- **LIB-7** (a, S) Verified: `Train.CDSL.half/single/double` (train.ml:18-20) have no user; aliases
  `Ops`, `Nd`, `Task` (train.ml:2, 4, 7) are unused; `module Lazy = Utils.Lazy` is rebound mid-file
  (1956); parallel.ml:11-13 sets up debug logging the file never uses.
- **LIB-12** (b, own) `Nn_blocks.position_embedding` (261-270): the blocks match only `RoPE` (342,
  349-351); the additive constructors matter only to `Demo_models.transformer`
  (demo_models.ml:35-72). Do the blocks take `?rope` and the type move to the demo? Does
  `max_pool2d_copy`, whose doc says it "is no longer needed" and which only tests call, stay?

#### Suspected defects (not refactoring)

- **TNS-D1** operation.ml:34 is `let ( .@[]<- ) (ctx, t) indx v = Context.set_value ctx (grad t)
  [| indx |] v`, the same body as `( .@%[]<- )` at :36. Its doc (32-33) says "Set the value" and
  the sibling `( .@{}<- )` at :23 writes `t.Tensor.value`. No caller or test: `git grep` for `.@[`
  with `<-` over lib, bin, test, docs, benchmarks finds only the definition. Confirm with a test
  that writes through `.@[0] <-` and reads back through `.@[0]`.
- **TNS-D2** operation.ml:882 `embed_dim` labels its tensor `"!@self_id"`, the label of
  `embed_self_id` (875). Fixing it changes debug names.
- **TNS-D3** `Scheme.applications` (tensor.ml:2189) and `Scheme.warned` (2378) are not reset by
  `unsafe_reinitialize` (2706-2729, verified), so default labels `application #N` and once-only
  refusal warnings depend on process history. Both are annotated as diagnostics; intent unknown.
- **TNS-D4** ppx_extend_dsls.ml:35 `assert false` on a non-`Pparam_val` parameter: `let f (type a)
  x = ...` inside `%%extend_dsls` crashes the ppx instead of producing an error node.
- **LIB-D1** persistence.ml:226 refuses a header over 100,000,000 bytes, an arbitrary limit (the
  real bound is the file size, as in safetensors.ml:53).
- **LIB-D2** persistence.ml:367-390: the appending `ic` is not closed if `read_header` or the
  `failwith` at 386 raises; :338 `try ... with _ -> None` reports any failure as "not present".
- **LIB-D3** nn_blocks.ml:342 `assert (d_k % 2 = 0)` raises `Assert_failure` for a user error;
  `dense_one_hot_of_int_list` (118-131) lets a class id >= `num_classes` reach Bigarray's index
  error; train.ml:1371 reads `tune_inline_flips` with bare `Int.of_string`.
- **LIB-D4** (suspected) nn_blocks.ml:310-311 computes `positions *. freqs` twice "to avoid a
  framework issue" with no issue number; confirm by sharing the angle under `rope_test`.

#### Leave alone

- `Tensor.op` and `param` (1789-1851) statement order: refusals, taint boundary, mutations, roots.
- `Weak_root`, owner cells (136-412), the `mutation_serial` annotations: each answers a named
  GC-timing hazard and is pinned by a test.
- `consume_forward_code` / `consume_backprop_code` (1912-1993): the conflict rule differs on
  purpose. `setup_array`, `guard_late`, `substitute_identifiers_in_einsum_spec`: exhaustive.
- operation.ml: `Make_DSL`'s 56 rebindings and 65 `O` wrappers (1031-1233, required
  eta-expansion); the bootstrap modules (gradients of ops are written with ops).
- Persistence's hand-written sexp (41-195): it is the on-disk format (unknown fields ignored).
- `sgd_one`'s single `%cd` payload (train.ml:294-325): inline declarations hoist above the match.
- `Train.run_once` running `init_params` behind `?skip_init`: documented wrapper, 600+ call sites.
- `tune_placements`' `Report_callback_failed` wrapper and `must_propagate` guards: each
  distinguishes a case the docstring promises. No `.mli` for `Nn_blocks`: gh-ocannl-1010.

#### Editor's corrections

- `?force` call sites: the raw report said 15 (9 true, 6 false); the tree has 10 code sites and 2
  recipes, and 3 of the 10 are in test/einsum/gnn_broadcast.ml, which no stanza builds (all 45
  stanzas of test/einsum/dune list `(modules ...)`) and whose calls would not type-check.
- `is_op_primitive` lists 31 names, not 30. The hoist for TNS-1 is 819-836, not 819-843.
- operation.ml: `compose_op_of_spec` and `pin_counter_spec` have test users
  (virtual_extent_one.ml:18, uint4x32_fixed_index_parity.ml:48); 9 names can be hidden, not 11.
- `debug_name_scan` is prefix-keyed for tensor/; only its lib/train.ml self-test is path-pinned.
- Splitting printing was said to prepare #852; #852 leaves `tensor/` above `context/`. The `Scheme`
  file split was classed (a); it is (c) for the scan reason above.
- The placement block uses 64 distinct `Autotune.` names (report: 67); `adopt_minted` (2063) is not
  used by it and stays in `Train`.

### test/support: scans and test helpers

`test/support/` is 82 files and 56,979 lines: the readers behind the repository scans (about 46k)
and the test helper libraries (about 11k); the scan drivers in `test/operations/` are a further
~54k (reader's count). The size signal is misleading: helper duplication is NOT the problem. No
OCaml lexer is hand-written (every reader parses with ppxlib; no `Str`/`Re` use, verified), there
is one Dune reader (`Dune_stanza_scan`, about 40 files name it), one scope model (`Lexical_scope`,
17 users) and one corpus walker; sharing every remaining micro-helper removes 1,000-1,300 lines,
about 1% of the family. The size is ~35 independent semantic models, each a closed list of forms.
Most valuable change: the move-only split of `verdict_scan.ml` (TS-1). Most valuable decision: can
the 1,107 hand-kept rows of `refusal_control_manifest.ml` be derived (TS-4). Leave the two walker
closures and the shared readers alone.

#### What it is
| file | lines | what it enforces or does |
|---|---|---|
| verdict_scan.ml | 11,011 | six readers of Verdict claim rules (claim shape, gates, skip lists, folded gates, probe guards, leg gates); driver `verdict_ratchet` (9,202) |
| dune_stanza_scan.ml | 2,977 | the one Dune reader: test-running sites, `ocannl_config` deps, `; ocannl-backend:` markers, backend vocabulary (:1682) |
| codegen_text_scan.ml | 2,797 | inventory of goldens and sources that pin emitted text |
| verdict_provenance.ml | 2,748 | a Boolean reaching a claim cannot be vacuously true (env-based abstract interpreter) |
| refusal_control_manifest.ml | 2,188 | scanner source -> refusal marker rows (:19-1261) -> control golden |
| ll_test.ml | 2,118 | harness for hand-built `Low_level.t`: executors, reference interpreter, structural probes |
| config_key_scan.ml | 2,093 | config keys read per source; also hosts the parse helpers every scan opens as `Read` |
| agent_notes_scan.ml | 2,066 | seven structure rules over docs/agent-notes; the shared Markdown line reader |
| optional_arg_scan.ml | 1,652 | an accepted-but-unimplemented optional argument in lib/ is spelled `?_x` |
| asm_census.ml | 1,627 | disassembly census helpers, in `test_utils` |
| kernel_exec_scan.ml | 1,619 | tests that compile or execute kernel text they built |
| slot_kind.ml | 1,387 | which backends a dune argv can reach (answers tools/batch-backends.sh) |
| generated.ml | 1,379 | freshness-checked reader of `build_files/` (:1-345) plus C-text analysis (:348-1379) |
| verdict.ml | 1,344 | the claim library, installed as `arrayjit.verdict`, no `.mli` |

What `dead_export_scan` (1,019 lines) covers today (verified; the library sections lean on it):
only `.ml` files directly in `arrayjit/lib/`, `tensor/`, `lib/` with no sibling `.mli`
(dead_export_scan.ml:56-67), 25 modules: 20 of 73 in arrayjit/lib (backend_impl, backend_intf,
builtins_*, the `*_backend_impl` arms, cuda_like_config, datatypes, ndarray, ops, schedulers,
tnode, vendor_idents_*), 2 of 12 in tensor (einsum_types, operation), 3 of 11 in lib. It reports
top-level values and type names with ZERO references in any `.ml`/`.mli` of the repository
(`sexp_of_*` and `_x` excluded), so a value only a test uses reads live. Exemptions: 126 exact
values (Operation 52, Ndarray 36, Nn_blocks 14, Tnode 12, Ops 7, others 5) and 6 types. Not
covered: every module that HAS an `.mli` (#1833 asks for it), test-only users, record fields,
constructors, optional arguments, module types, functor members.

#### Duplication and restated facts
- **TS-2** (a, S) A neutral `Ocaml_source` module. 15 files define "parse this source", and
  `Config_key_scan.structure_of` (config_key_scan.ml:138) also applies `inline_instantiation`
  (:97), a config-specific rewrite 41 `Read.structure_of` call sites inherit (a hidden pass).
  `peel` has 9 identical copies (among them verdict_scan.ml:416, :708, :964, :2058, :7484 <->
  debug_name_scan.ml:311, verdict_callee.ml:419). Est. 150 lines; oracle `@scans`.
- **TS-3** (a, M) Driver boilerplate in test/operations that belongs here: recursive temp-tree
  removal (about 15 copies; `Refusal_control_manifest.with_tree`, :1690, is the shared one) and 15
  `*_or_refusal` functions of one shape (dead_export_scan.ml:234-294). Est. 450 lines (reader).
- **TS-4** (b, own decision) `raw_entries` (refusal_control_manifest.ml:19-1261) restates what
  `Refusal_control_scan.diagnostics` extracts; a test holds the two equal (:1-3), 61 control
  goldens list the markers again (2,237 lines), refusal_manifest_sync.ml (649) rewrites the rows.
  331 commits touch the file, 112 since 2026-11-01. Question: is the reviewed copy in the control
  goldens enough, so rows are computed and only the judgment tables (:1271, :1521) stay?
- **TS-5** (b, own decision; #1426) Three interpreters follow a value through lets, parameters and
  call sites: `Verdict_provenance.walk`, `gate_census`, `leg_gate_census`. One model is #1426.
- **TS-6** (a, S, suspected) Three printf-directive readers (verdict_scan.ml:101, :1620,
  refusal_control_scan.ml:40); private Markdown fence readers (doc_examples_scan.ml:81,
  config_key_scan.ml:1463) beside the shared one. Forms differ: unify where case goldens agree.
- **TS-7** (a, S) "Calls that compile or run a routine" is two overlapping tables:
  tensorized_census_scan.ml:100-126 <-> kernel_exec_scan.ml:168-200. One table, a role per entry.
- **TS-8** (a, S; #911) "A test source" is spelled three ways (ll_test_scan.ml:571,
  provenance_tag_scan.ml:152, test/operations/gc_witness_scan.ml:39). Belongs to #911.
- **TS-9** (a, M) `Ll_test.walk` (ll_test.ml:1165-1291) is a second fold-with-hooks beside
  `Low_level.Access_fold` (low_level.mli:335); the ~25 probes below derive from it, so re-basing
  is contained (check the `Tile_mma` descent, :1206-1211). **TS-10** (a, S; #2572): `substitute`
  (:1312) and `single_trip_loops` (:2079) are exhaustive rewriters; add them to #2572.
- **TS-11** (a, M) verdict.ml is installed without an `.mli` and exports six mutable refs nobody
  outside spells (:30-62, :1277; verified). `Verdict_callee` reads verdict.ml's text for `Claims`.
- **TS-12** (a, M) generated.ml -> `Generated` + `Generated_c` (:348-1379), move-only (the scans
  match `Test_utils.Generated` by name); asm_census (4 tests use it) into its own library.
- **TS-13** (a, M) Comments: 675 issue references; 267 lines narrate review rounds, in
  dune_stanza_scan.ml (81), agent_notes_scan.ml (58), config_key_scan.ml (51); verdict_scan.ml 0.
- **TS-14** (b, own decision) Scans a cheaper mechanism might replace: `ocamlformat_ignore_scan`
  holds 12 lines of `.ocamlformat-ignore` equal to `test/ppx/*_expected.ml`, which one glob line
  states if ocamlformat honours it (untried); `optional_arg_scan` finds 0 `unimplemented` of 233.

#### Oversized definitions
| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| `gate_census` | verdict_scan.ml:2394 | 3,161 | one closure: ~30 tables (:2397-2534), a walker object :2578-5389 recursive through `self`; a split needs a state record | TS-15 | (c) |
| `leg_gate_census` | verdict_scan.ml:7480 | 3,533 | same shape; walker :7972-10909, `inspect_gate` :8677-9720 alone 1,040 lines | TS-15 | (c) |
| the file | verdict_scan.ml | 11,011 | as FILES: claim-shape readers 1-1215; collection model 1216-2393; `gate_census` 2394-5555; skip-list and folded-gate readers 5556-7073; leg gates 7074-11011 | TS-1 | (a) L |

TS-1 is move-only: later groups use only the collection model (reader-verified by word greps). It
touches test/support/dune:137, test_scan.ml:59, six path mentions in build-and-test.md and 211
`Scan.` references, unless `Verdict_scan` stays as a facade. Oracle: verdict_ratchet.expected.

#### Dead or transitional code
- No module of `test_scan` is dead (reader-verified). Two migrations are complete and their scans
  guard regrowth only (`exempt_skip_lists = []`, verdict_ratchet.ml:5819, :5859). Keep them.

#### Suspected defects (not refactoring)
- **TS-D1** `pattern_names` at codegen_text_scan.ml:987 and optional_arg_scan.ml:129 collects
  `Ppat_var` only (lexical_scope.ml:34 also takes `Ppat_alias`): `(a, b) as p` binds no `p` there.

#### Leave alone
- `Dune_stanza_scan`, `Lexical_scope`, `Source_inventory`: shared plumbing, already single. The
  backend vocabulary (dune_stanza_scan.ml:1682) and `Verdict.Claims` membership: pinned copies.
- `Ll_test.interpret` (ll_test.ml:1022-1146): an independent interpreter is the oracle's point.
- mutation_serial, open_node, sweep_owner, debug_name scans: types cannot force what they force.

#### Editor's corrections
- Dropped "inline stdlib lists at verdict_scan.ml:2886 should name verdict_callee.ml:133" (that
  list also holds `Stdio`) and the third compile-entry table (premise_scan.ml:255, another set).
- `structure_of` has 41 call sites, not 25; `Scan.` references number 211, not ~130. generated.ml's
  `statement_lines`, `part_bodies`, `tokenize` are live internal helpers, not unused exports. TS-D1
  is weaker than reported: both files handle `Ppat_alias` elsewhere (codegen_text_scan.ml:1724).

### tools/: shell harnesses

`tools/` is 140 files and 77,368 lines; its 95 `.sh` files hold 71,128: 60 scripts (35.0k) and 35
`test-*.sh` harnesses (36.2k). "95 shell scripts means copy-pasted helpers" does not hold: 22
files in tools/ and scripts/ are sourced libraries never executed (verified by mode and source
sites), every harness goes through `scripts/harness-support.sh` (five via
`test-test-run-common.sh`), and a normalised line-window clone detector finds 48 cross-file lines
at 8-line windows, 197 at 5-line windows (re-run). The structural problem is another one: about
10.3k of the 35.0k non-test lines are Perl and Python inside heredocs and single-quoted strings
(recount: 10.5k), nothing syntax-checks them (no `perl -c` or `py_compile` in test/, tools/,
scripts/, .github/; `bash -n` reads a heredoc as data), and the largest, `affected-tests.sh`,
restates readers the OCaml side owns. Most valuable mechanical change: TL-2. Most valuable
decision: TL-1. Leave `test-run.sh` in shell and Perl.

#### What it is
| file | lines | what it does |
|---|---|---|
| test-run.sh | 7,073 | dune batches under a lock, caps and a supervisor; run records; 17 verbs; 2,347 comment lines, 765 of quoted Perl |
| affected-tests.sh | 6,317 | the aliases and harness legs a diff reaches; 5,386 lines of Perl in five heredocs |
| test-affected-tests.sh | 3,743 | its harness: 68 gated legs in one file, real dune over generated projects |
| test-test-run-options.sh | 3,723 | one of six test-run members (-digest 2,992, -devices 1,848, -lifecycle 1,699, -last 1,577, -bisect 1,150) |
| test-merge-build-check.sh | 3,703 | harness of the merge gate, one file |
| sweep.sh | 3,663 | daily box x backend suite over ssh; tested from test/operations/sweep_*.sh through dune |
| test-test-harnesses.sh | 1,859 | harness of the dispatcher |
| merge-build-check.sh | 1,844 | the local merge gate; 505 lines of quoted Perl |
| test-test-run-common.sh | 1,643 | sourced: staged fixtures shared by the six test-run members |
| test-mutation-run.sh | 1,625 | harness of mutation-run.sh (752, itself one Perl heredoc from :69) |
| test-machine-verify.sh | 1,462 | harness of machine-verify.sh and the POSIX-sh text it ships |
| ci-shard.sh | 1,350 | CI shard targets and weights; about half Python |
| sweep-streaks.sh | 1,250 | skip/bypass streaks across sweeps; the body is one `exec perl -e` (:132) |
| test-harnesses.sh | 1,001 | dispatcher of the shell-harness tier (manifest :260-306) |
| scripts/harness-support.sh | 727 | the one harness framework: legs, report/skip/finish, scratch, text mutants |

#### Duplication and restated facts
- **TL-1** (b, own decision) Port `affected`'s reach computation to an OCaml executable. Today the
  heredocs `dune-source.pl` :693-908, `harness.pl` :946-3327, `convert.pl` :3403-3618, `tests.pl`
  :3621-3636, `main.pl` :3735-6300 are 5,386 of the file's 6,317 lines (verified from the
  delimiters). They hold a Dune source lexer, the `; ocannl-backend:` marker grammar (:3246), a
  shell tokenizer and parser (:1285, :2023), a Python reader (:2627), a reader of dune's printed
  answers (:3753) and a lexical OCaml definition reader (`def_chunks` :5256). The first three
  restate `Dune_stanza_scan` (`read_raw` :114, `parse_marker` :1828) and `Shell_lexer` /
  `Shell_context` (test/operations/shell_scripts_parse.ml:666-2947); `runtest-reader_parity_dune`
  and `_sh` (test/operations/dune:14105-14175) diff the two sides on four fixtures of 81 lines,
  so equality is pinned only there. Gain: about 1,900 Perl lines give way to existing readers,
  the parity aliases retire, the definition reader becomes ppxlib, reach gets types. Costs:
  (1) `--harnesses`, `--harness-census`, `--reader-dump` need no dune today (:12-17) and would
  need a built executable (precedent: batch-backends.sh:157); (2) a compile error in `test_scan`
  disables `affected`, where the Perl still answers; (3) the two dozen text-seam controls of
  test-affected-tests.sh (`control`, :355) do not carry over; (4) `prepush` and
  merge-build-check.sh parse its stderr (test-run.sh:5000, merge-build-check.sh:623);
  (5) `Shell_lexer` sits in a test executable. Open work lands in the code a port replaces:
  #1431, #2564 (reach scoping, atom error), #1585, #2517 (definition reader); #1586 does not.
- **TL-2** (a, M) Move each `<<'TAG'` program to a file beside its script, byte for byte, and add
  a scans arm that compiles them: mutation-run.sh (682 of 752 lines), replay-rules.sh (524 of
  602), sweep-streaks.sh (762), action-durations.sh (376), ci-shard.sh (about 560), then the
  quoted Perl of test-run.sh (:1927-2513, :3543-3915) and merge-build-check.sh (:1039-1298).
  Harness controls mutate subject text, so staging (`stage_sourced`) learns the files. Cf. #1863.
- **TL-3** (a, S; after TL-2) The dune-trace csexp reader exists twice in Python under the same
  function names: action-durations.sh:205-283 <-> ci-shard.sh:878-951. Share it the way
  tools/ci-timing.py is shared. Est. 130 lines. #1299 edits the same reader.
- **TL-4** (a, M; after TL-2) Five Dune s-expression readers, two languages, three policies for
  `#|`/`#;`: dune-golden-families.sh:5-50, affected-tests.sh:693-908 and :3753-3774,
  ci-shard.sh:599-640, replay-rules.sh:137-199. One per language removes about 150 lines.
- **TL-5** (a, S) The backend vocabulary is restated unpinned in batch-backends.sh:70 and :73,
  box-jobs.sh:69, machine-verify.sh:293, affected-tests.sh:846; extend
  test/operations/marker_backend_vocabulary.ml:35, which pins the OCaml copy.
- **TL-6** (b, own decision) The legs calling `harness_real_dune` are listed in
  test-harnesses.sh:309-314, tools/harness-skips-ci-shell-dune.txt and the derived
  test/operations/harness_real_dune_legs.expected; test-real-dune-registrations.sh (896 lines)
  compares them. Generate the first two from the third, or select by a `#real-dune` group?
- **TL-7** (a, S) Fakes of `dune` under test-run.sh each restate its argv protocol: `own_trace` is
  three identical copies (test-mutation-run.sh:71, test-test-run-common.sh:725, :1354). One
  prelude in harness-support.sh, plus `harness_has`/`harness_lacks` for NEW legs. Est. 100 lines.
- **TL-8** (a, S) The locale-guard regex audit of tools/*.sh (scripts/test-harness-support.sh:10-24)
  is a natural arm of `shell_scripts_parse`, which has a real lexer.
- **TL-9** (c) Four process supervisors (test-run.sh:2124, sweep-supervisor.sh:90, owed-run.sh:143,
  scripts/setup-ocaml-env.sh:208): each has duties the others lack; goldens cannot vouch for races.

#### Oversized definitions
| definition | start | lines | essential or decomposable | ID | class |
|---|---|---|---|---|---|
| `case $sub` verb dispatch | test-run.sh:5032 | 2,042 | file-level cuts: `repeat` arm :5282-5940 to a sourced sibling like bisect-steps.sh; `prepush` :4815-5030; mutants take `$SRC`, so staged file lists widen | TL-10 | (a) M |
| `main.pl`, `harness.pl` | affected-tests.sh:3735, :946 | 2,564, 2,380 | see TL-1 | TL-1 | (b) own |
| single-file harnesses | test-affected-tests.sh, test-merge-build-check.sh | 3,743, 3,703 | split into members as test-run's six are; with #2587 and #1447; not before TL-1 for the first | TL-11 | (a) M |
| headers | seven scripts | ~1,800 | overlap docs/agent-notes/build-and-test.md; about 30% of sampled issue references narrate (test-run.sh:2082, :923) | TL-12 | (a) M |

#### Dead or transitional code
- **TL-13** (a, S; #966) The pre-606 in-tree lock (verified; #966's trigger date has passed).
  Also test-run.sh:4751-4755, `probe_locks`' second operand (:5272, :6669), legs in four harnesses.
- **TL-14** (a, S) tools/remote-verify.sh is a forwarding shim with no caller (verified); it goes
  with leg 7 of test-machine-verify.sh (:757-773), build-and-test.md:5269, :5278 and rows of
  harness_census.expected:201 and shell_scripts_parse.expected:772.
- **TL-15** (b, own decision; suspected) Readers kept for stored data nobody checked:
  owed-run.sh:22, :408 (v1 lines), sweep-streaks.sh:26-28 (`.txt` reports), sweep.sh:815-827
  (history migration), merge-build-check.sh:620 (count-only protocol). `last` symlinks: #607.
- No Python or OCaml tool in tools/ is dead (reader-verified by grep of each stem).

#### Leave alone
- `test-run.sh` as shell plus Perl (TL-16, (c) for a port): it must give a verdict when the tree
  does not build, and it already asks OCaml where OCaml answers better (batch-backends.sh:157).
- The 22 sourced libraries; `die`/`usage` redefined per script (each prints its own prefix).
- machine-verify-far.sh, sweep-supervisor.sh, device-probe.sh: text shipped over ssh to a box.
- Text-mutant negative controls: they are why harnesses outweigh subjects (14.7k for test-run.sh's
  7.1k) and why a 1,700-check shell tier can be trusted.

#### Editor's corrections
- TL-1 was (a) L in the raw report; it is a design choice with named costs, so (b). TL-6 likewise.
- `under` (affected-tests.sh:4555) is a one-line predicate, not a 319-line function.
- The legacy-lock code is transitional, not dead, and #966 already owns it. Parity is over four
  small fixtures. ci-shard.sh's Python is about 560 lines by recount, not 696; 10.3k holds.

## 5. Classification of every finding

The tables below are generated from the sections: one row per finding ID, in section order. A few
findings were reported from two sides and appear under two or three IDs; they are one change each:
`enable_device_only` (LL-36, FND-23, LIB-8); the test-only `Compile_driver` path (BE-4, CS-22);
the ranking-score assembly (CM-1, CM-2, AT-11); the hermetic copy (SCH-11, AT-12); the
`fused_accumulation` alias (LL-35, SCH-31); the launch-guard strip (CS-15, LL-24); the read-only
fold (LL-18, SCH-6, CS-13, CM-19, TS-9); the index algebra (LL-22, RW-6, RW-7);
`no_device_backend_missing.ml` (CTX-15, BE-34); `legality_crosscheck` (AT-34, FND-22). Where two
sections classed the same change differently (`enable_device_only` is (a) in two and "own
decision" in one), section 6 takes the cautious reading and says so.

Counts over all sections: (a) 276 findings (S 174, M 92, L 10, other 0);
(b) 68; (c) 14; suspected defects 45.

### 5.1 Class (a): mechanical and behaviour-preserving

| ID | size | change | existing issue | oracle |
|---|---|---|---|---|
| LL-1 | L | Split low_level.ml move-only into layered modules behind a Low_level facade keeping low_level.mli | - | @check; provenance_tag_inventory, ll_test_ratchet, label_dispatch_scan, env_var_deps, dead_export_scan |
| LL-2 | S | Pre-move scope purity, reads/touches helpers, loop builders, printers and strays so the split is acyclic | - | @check |
| LL-3 | M | Move interval analysis above the inliner; delete the injected ~elide_stored/~decide_where parameters | - | stored_template_elision, capture_pass_side_effects, virtual_*, lineage_* |
| LL-4 | M | State type-declaration docs and pass allowlists once (in the mli), not in both .ml and .mli | - | @check, tools/fmt-check.sh |
| LL-5 | L | Lift virtual_llc's closures to top level over a walk_env record and a pos record | - | virtual_inliner_oracle, virtual_shared_loop*, capture_pass_side_effects, footprint_materialization, cost_model_template |
| LL-7 | S | Return the lane-extract counter commitment from instantiate_computations instead of writing it | - | test_uniform_virtual_lane, virtual_rejection_boundary, cost_model_template, provenance_tag_inventory |
| LL-8 | M | Stage instantiate_computations: facts record, binding solver, guard derivation, replay rewriter | - | virtual_rejection_boundary, virtual_affine, virtual_diagonal, provenance_tag_inventory |
| LL-9 | S | Lift simplify_llc's constant-closing walk to a top-level close_constants; rename the second at_slot | - | narrow_constant_rounding, integer_constant_range, profile_fp16_floor |
| LL-11 | M | Split decide_placements into three stages; extract Tarjan SCC and the stderr block; drop ~max_visits | - | virtual_chain_fanin, footprint_materialization, virtual_rejection_boundary, inline_decision_replay |
| LL-13 | M | Decompose serialize_workgroup_barriers into five steps; move it between Schedule and C_syntax | #2572 (exports) | cc_workgroup_shared_staging and cc legs |
| LL-14 | S | Lift sink_narrow_reduction_loops' affine_window to top level and name its parts | - | narrow_conv_grad_residency, lowered_nest_order, accum_width |
| LL-15 | S | Lift unguarded_read_violation's closed predicates; collect/judge split in unbound_local_violation | - | where_arm_scopes, privatize_guarded_fp8, local_scope_sibling_reads |
| LL-16 | S | Extract specialize_proc's flip_candidates closure as a function | - | virtual_decision_coverage, autotune_lowering_reuse |
| LL-17 | S | Replace code_touches_tn and touched_tns_in_order by scalar_mentions and first_access_positions | - | codegen_text_inventory text routes, accum_width, build_order_programs, access_fold |
| LL-18 | M | Add a read-only fold twin of map_stmt_children; port ~60 hand-written read-only walkers onto it | - | @check, test/operations validators and censuses |
| LL-19 | S | Evaluate children left to right in map_*_children and export them (#2572 prerequisites) | #2572 | @check, virtual_* |
| LL-20 | S | Fold the three never-evaluated-operand eliding walkers into one | - | stored_template_elision, simplify_if_narrowing, virtual_* |
| LL-22 | S | Let Indexing own index symbols, canonical terms and substitution; define statics_set_of in the core | - | virtual_affine, virtual_diagonal, test/einsum |
| LL-24 | S | Name restated small predicates once (strict coverage query, routine_local, cap thresholds, tn_prec) | - | read_before_write_flip, footprint_materialization, accum_width |
| LL-25 | M | Parameterize one .ll printer by operator syntax instead of to_doc plus to_doc_cstyle | - | .ll goldens, codegen_text_inventory, test_cross_cse |
| LL-26 | S | Make to_doc pure and fill Set.debug in an explicit annotation stage of optimize | - | .ll goldens, routine-logging goldens |
| LL-27 | S | Give validate_parallel a violation-value form so its classified wrapper stops catching all Invalid_argument | - | validate_parallel tests |
| LL-28 | M | Strip tag-only and narrative issue references; move design essays out of bodies and mli docs | - | @check, fmt-check |
| LL-29 | S | Return peel_accum_nest's report as a value instead of a ?report callback | - | peel_census |
| LL-30 | S | Delete statement_effects and code_hum_margin; unexport the ten in-file-only exports | - | @check, scans |
| LL-31 | S | Type user-reachable failures (Low_evel message, call_args failwith, serialize refusals, 6-tuple) | - | cc_workgroup_shared_staging, virtual_rejection_boundary |
| LL-33 | S | Move evaluation_reads* to test/support and correct the agent note's collector description | - | access_fold, virtual_chain_fanin |
| LL-34 | S | Reattach displaced doc comments; fix stale names and odoc references to private functions | - | @check |
| LL-35 | S | Drop the Schedule.fused_accumulation alias; call Low_level.fused_accumulation | - | @check |
| LL-36 | S | Delete the write-only enable_device_only key, field and ?hosted_only argument | - | test_config_consistency, digest_completeness |
| LL-38 | S | Remove single-valued parameters (~balanced, ~max_visits, ?write_eligible, chain, optimize_integer_pow) | - | integer_power_domain, virtual_* |
| SCH-1 | L | Move legality, parallel chains, hardware gate, presets and fission out of schedule.ml behind a Schedule facade | - | @check, @test/operations/scans, full dune runtest (cross-cutting), provenance_tag_inventory |
| SCH-2 | L | Move the rewrite core and each transform into its own module behind the Schedule facade | - | @check, schedule_refusal_scan, provenance_tag_inventory, full dune runtest |
| SCH-3 | M | Split Stage and Privatize into a refusing plan and a minting rewrite; move Stage's late refusals into the plan | - | stage_*, privatize_*, schedule_refusal_classification, privatize_census, @metal-codegen, codegen_text_inventory routes |
| SCH-5 | S | Replace Split_reduce's touches with Low_level.code_touches_tn and loop_iv with interval_of_loop_range | #2573 | split_reduce_*, privatize_* tests |
| SCH-6 | M | Port schedule.ml's 22 read-only IR walkers onto Low_level.Access_fold | - | fission_*, gpu_*, cpu_*, schedule_* tests in test/operations |
| SCH-7 | S | List schedule.ml's exhaustive and partial rewriters for the map_stmt_children migration | #2572 | schedule_* tests |
| SCH-8 | S | Mint schedule tiles through one mint_tile helper at all eight sites, keeping call order | - | provenance_tag_inventory, stage_*/privatize_*/split_reduce_* tests, codegen goldens |
| SCH-9 | S | Build range and lane-0 guards through shared helpers instead of ten spelled-out copies | - | schedule_* and tensorize tests, codegen goldens |
| SCH-10 | S | Give the pad-mask guard shape one view/make owner used by its builder and five recognisers | - | padded tensorize, epilogue fusion, privatize pad tests |
| SCH-11 | S | Add Low_level.hermetic_copy and use it for the traced-store + optimize-ctx copies | - | autotune_*, schedule_legality users, test/support |
| SCH-12 | S | Share the accumulator-scope mint between Unroll-materialize and Partition | - | unroll/partition tests, reduction_forms |
| SCH-13 | S | Give the two-loop preset mapping, the block-size preamble and lane-mode spellings one owner each | - | config_class_fingerprint, backend_facts, gpu_small_leading_axis, fission goldens |
| SCH-14 | S | Remove small twins (optop_label, Noop filters, is_nest, mentions_sym, Fold_mma micro-kernels, limit raises) | - | reduction_forms, fold_mma tests, launch_dim_gate, workgroup_memory_accounting |
| SCH-15 | S | Represent parallel-chain elements as a record instead of re-matched Low_level.t loops | - | gpu_*, fission_*, aligned chain tests |
| SCH-16 | S | Cut .ml section docs that restate schedule.mli contracts down to the implementation argument | - | - |
| SCH-22 | M | Split fission_segmented into derive and replay entry points over shared phases | - | fission_*, schedule_cache replay tests |
| SCH-25 | S | Pass destructured fields to stage_legality/apply_tensorize and compare fragment-scope violations by value | - | fragment_scope_move_legality, stage legality tests |
| SCH-26 | S | Split apply_split_reduce into static and dynamic functions returning their statements | - | split_reduce_pair, split_reduce_block_hoist, seeded_split_reduce, narrow_reduction_split |
| SCH-27 | M | Lift Fuse_epilogue's pure helpers and tail parser out of apply_fuse_epilogue | - | schedule_epilogue_fusion, epilogue_fusion_scope_purity |
| SCH-28 | S | Give each apply_op arm its own function | - | schedule_ops, schedule_coalesce, partition/unroll tests |
| SCH-29 | S | Split packetize_scatter into a site recognizer and a nest builder | - | scatter/embedding fission tests |
| SCH-30 | S | Split default_gpu_presets into its three plans and run the chain analysis once per kernel where possible | - | gpu_small_leading_axis, gpu_lane_*, fission goldens |
| SCH-31 | S | Unexport four unused values and the fused_accumulation alias; keep one name for apply_typed | - | @check |
| SCH-32 | S | Name the privatize_guarded_scope and transfer-overflow refusal keys as constants | - | privatize_guarded_fp8 |
| SCH-33 | S | Name the Normal/Zeros/Solo segment kind and derive segment_kind from it | - | fission tests |
| SCH-34 | S | Rename Schedule.apply_op so Low_level.apply_op no longer shadows it | - | @check |
| SCH-35 | S | Give Privatize's accumulator tile its own provenance tag instead of 176 | - | provenance_tag_inventory (re-promote) |
| SCH-39 | S | Fix stale and displaced comments, including maybe_default_schedule's doc, and drop history-only references | - | - |
| SCH-40 | S | Drop has_write/updates, add ~depth, the second let*, dry_run and always-passed optionals | - | fission and Privatize tests |
| SCH-41 | M | Turn the Stage essay into field docs, move proofs and narration to notes, strip tag-only references | - | @check, odoc build, @test/operations/scans |
| AT-1 | L | Move the device-free timing instrument (windows, depth fits, calibration, seams) into autotune_timing.ml | - | autotune_timing_modes, autotune_dispersion_attribution, autotune_hopeless_window, timing_trace_decision; scans |
| AT-2 | M | Hoist driver-free bodies (model_selection, model_explain, candidate transform, form helpers) out of Make | - | cost_model_selection, model_default_fallback, model_seeded_anchor, placement_search_parity, autotune_smoke; scans |
| AT-3 | S | Build the search report in one function and express hit_report as an update of census () | - | autotune_* tests, tune_ship_substituted, autotune_report_drops, padded_conv_cache |
| AT-4 | M | Stage tune_in_stream_scope's prologue over settings, instrumentation and base records | - | autotune_smoke, autotune_nothing_timed, autotune_lowering_reuse, padded_conv_cache, flip_abandonment, placement_store |
| AT-5 | L | Lift the search phases of tune_in_stream_scope over search_env and search_state records | - | 49 autotune_* tests, wrapped-driver tests, @train members using Train.tune_placements |
| AT-6 | M | Return (report, ship) from the search and let tune and tune_deferred order them instead of ~defer | - | autotune_replay_fallback, tune_ship_substituted, tune_strict_replay, deferred_hit_compiles |
| AT-7 | L | Move the driver-free top-level groups (menu, telemetry, specs, replay, seeded default) into included modules | - | autotune_labels, seeded_default, autotune_calibration_refusals; scans |
| AT-8 | M | Stage calibrate_and_time_from: derived launch count, result record, lifted attribution, probe-state record | - | autotune_timing_modes, autotune_dispersion_attribution, autotune_hopeless_window, timing_trace_decision |
| AT-9 | L | Cut the matmul and conv family trees per pipeline, share their duplicated blocks, extract classify_conv | - | sketch_family_tree, conv_family_tree, cpu_seed_validity, conv_detection_boundary, schedule_conv_gemm |
| AT-10 | M | Split sketch_families.ml into detection, geometry, builders and trees behind an including facade | - | @check, schedule_refusal_scan, sketch_family_tree |
| AT-11 | M | Introduce one ranking_rates record for the readings spelled at nine sites under two vocabularies | - | seeded_default, model_seeded_anchor, autotune_staffed_singles, schedule-cache identity tests; CUDA/HIP legs |
| AT-12 | S | Add Low_level.hermetic_copy and use it at the 13 two-field probe-copy sites | - | schedule and autotune tests |
| AT-13 | S | Split choose_seeded_candidate into its two modes and drop ~validate and seeded_ranker ~accum_prec | - | seeded_default, seeded_params_capabilities, seeded_narrow_storage, autotune_seeded_singles |
| AT-15 | S | Give small restated top-level helpers one owner (observers, parse_rate, hardware axis, tag and plan helpers) | - | autotune_labels, timing_trace_decision, autotune_calibration_refusals |
| AT-16 | S | Remove duplicates inside Make (release helpers, untuned-default policy, prelude match, selection frame) | - | model_default_fallback, autotune_nothing_timed, model_seeded_anchor, cost_model_selection |
| AT-17 | S | Share run-failure settlement and window counters inside the search | - | autotune_arm_containment, hip_scratch_tune_survives, metal_hang_declines, wait_bound_declines |
| AT-18 | S | Give cross-module restated facts one owner (Sched.stage constructor, depth bound, cc_parallel_grid parse) | - | schedule_*_matmul goldens, sketch_family_tree |
| AT-19 | M | Tag Schedule_space.Excluded with a typed policy and replace three lift walks with lift_where | - | sketch_family_tree, conv_family_tree |
| AT-21 | M | Replace search side channels (last_attempt, in_playoff, sweeper flag pair, fs_composite) by typed verdicts | - | autotune_staffed_singles, autotune_staffed_fine, autotune_fission_sketch, autotune_composite_playoff |
| AT-23 | M | Include Sketch_families' signature in autotune.mli instead of restating 65 of its 67 items | - | @check, tools/fmt-check.sh, resource_fault_inventory_scan |
| AT-24 | M | State Autotune's concrete types and the Driver signature once in a types-only module | - | @check, @test/operations/scans (dead_export_scan) |
| AT-25 | S | Section autotune.mli by audience and mark the test-only vals | - | tools/fmt-check.sh |
| AT-26 | S | Drop Driver.sync and the 13 exports that no code outside the module uses | #1833 | @check |
| AT-27 | S | Move test-only wrappers (sample_min, queued_batch_depth, calibrate_and_time, ...) to test/support | - | autotune_timing_modes, privatize tests |
| AT-28 | M | Replace stringly-typed stage, verdict, phase and round-expansion fields by variants with name functions | - | autotune_lowering_reuse, autotune_budget_overrun, autotune_round_expansion |
| AT-30 | M | Delete narration and review-round citations, re-home displaced comments, fix stale names | - | tools/fmt-check.sh; goldens only if runtime strings are edited |
| AT-31 | S | Move triple-owned measurement paragraphs and the calibration narrative out of autotune.mli | - | tools/fmt-check.sh, @test/operations/scans |
| AT-32 | S | Remove verified-dead surface (three report fields, ?on_leaf, pre-search release hook, Sspace.placement) | - | autotune_nothing_timed, autotune_arm_containment, tune_footprint_default, link_delta_parity |
| CS-1 | M | State the config signature and vocabulary/census types once, in an interface-only c_syntax_intf.ml | - | @check; @test/operations/scans (codegen_text_inventory re-promote) |
| CS-2 | M | Fold the five census brackets and 17 DLS cells into one census module with one bracket | - | reduction_forms, tile_mma_declines, grid_launch_floor, peel_census, test_render_context |
| CS-3 | M | Move identifier hygiene, probes, diagnostics, Source_tokens and cc macro names out of c_syntax.ml | - | @check; scans; codegen_stage_modules; reserved_routine_names; op_table_compile |
| CS-4 | M | Hoist the ~85 B-free functor definitions (render_ctx types first) above the functor in the same file | - | @check; codegen_text_inventory routes |
| CS-5 | M | Move the GNU-C vector-extension spelling (5373-5991) to its own module taking typ/convert/binop | - | test_vectorized_codegen; cc_march_census; bridge_arm_coverage |
| CS-6 | M | Move the pool-parallel Grid analysis to its own module; occurrence 7-tuple becomes a record | - | cc_parallel_grid*, cpu_fork_join_chains, grid_launch_floor |
| CS-7 | L | Cut the pp_ll knot: hoist 13 non-recursive members, loop strategies and Tile_mma via render callbacks | - | codegen_text_inventory routes; schedule_register_matmul; tile_mma_declines |
| CS-8 | M | Name pp_ll's large arms; split try_register_tile into decision and emission; lift try_vectorize's packed body | - | codegen_text_inventory routes; test_vectorized_codegen |
| CS-9 | M | Split compile_proc_units into its thirteen named steps returning values instead of appending to refs | - | codegen_text_inventory routes; @routine-logging |
| CS-11 | S | Remove kernel_prep_line, derive float_log_style/styled_log_arg, make restrict_keyword a string and use it | - | codegen_text_inventory; CUDA/HIP text goldens |
| CS-12 | S | Replace the logging triple with one variant and one newline-escaping helper | - | @routine-logging; micrograd_demo_logging |
| CS-13 | M | Migrate nine hand-rolled IR walks onto Low_level.Access_fold, one walker per commit | - | scalar_rmw_accumulation; reduction_accumulator_residency; accum_width; Grid census tests |
| CS-14 | M | Replace rng_scope_ids' side-effect tables and accum_scope_ids with one explicit scope census | - | scalar_rmw_accumulation; reduction_forms; codegen_text_inventory |
| CS-15 | S | Export one Low_level launch-guard strip and use it at the four sites | - | hardware_warp_shuffle; hardware_workgroup_reduce; @metal-codegen |
| CS-16 | S | Share routine-log assembly across the four store arms; hoist the log-param and fflush constants | #1805 | @routine-logging; micrograd_demo_logging |
| CS-17 | S | Share warp/lane emission, hardware-axis lookup, SIMD scaffolding and save/restore brackets | - | hardware_warp_shuffle; test_vectorized_codegen |
| CS-18 | M | Make the 16 never-reassigned render_ctx refs plain fields; split facts, traversal state, census sinks | - | @check; test_render_context; codegen_text_inventory |
| CS-19 | S | Compute touched_tns_in_order, lane_selected_writes and inserted_collectives once per kernel | - | codegen_text_inventory routes |
| CS-22 | S | Drop c_syntax.mli exports nobody uses (vec_acc_muladd, drive, fixed_temporaries, ...) and two thin aliases | #1833 | codegen_text_inventory re-promote; dead_export_scan |
| CS-23 | S | Narrow the catch-all exception handlers of packed_prec_ok and op_syntax_idents | - | codegen_text_inventory routes |
| CS-24 | S | Fix stale and orphaned comments; move measurement narrative to backend-precision-and-simd.md | - | @test/operations/scans |
| CS-25 | S | Remove vec_bridge's ignored ~fresh, write-only escaped_scope, non-recursive let rec, one alias | - | @check |
| ROW-1 | M | Move projection inference (row.ml 7617-8736) into tensor/row_proj.ml, move-only | - | test/operations proj_window_verify, proj_var_cycle, affine_dim_index_kernel, clamped_window_pool; test/einsum |
| ROW-2 | M | Split solve_proj_equations into classify / assign / verify phases over one result record | - | same as ROW-1 |
| ROW-3 | S | Use repr_of for 16 union_find spellings; share scaling block and to_proj leaves; drop proj_to_iterator_exn | - | same as ROW-1 |
| ROW-4 | M | Return the reapply signal and emitted constraints from row-constraint substitution; delete two refs | - | shape_substitution_chains, scheme_payoff, test/einsum; mutation_serial_scan.expected loses 2 lines |
| ROW-5 | M | Extract unify_dim's variable-solution, Concat/Concat and Concat/Dim arm bodies and one basis dispatch | - | test/einsum, test_concat_dim_solver, shape_error_sites, shape_program_sweep |
| ROW-6 | M | Replace unify_row's beg_handled bool and result closure by a variant and three functions | - | test_row_self_reference, test_trial_rollback, test_row_bound_emissions, test/einsum |
| ROW-7 | M | Split row_conjunction into three functions and fold the mirrored cancel arm | - | test/einsum Total_elems and uniform tests, shape_program_sweep |
| ROW-8 | S | Split apply_row_constraint into store and discharge phases with one wait fallback | - | test/einsum, shape_program_sweep |
| ROW-9 | M | Hoist check_held_sizes, process_constraint, close_packed_glb_remainders out of solve_inequalities | - | test/einsum (46 files), row_/shape_/scheme_ tests of test/operations |
| ROW-11 | S | Add empty_dim_bounds / empty_row_bounds constructors for 13 spelled-out entry literals | - | test/einsum, shape_program_sweep |
| ROW-13 | S | Fold small copies: empty-row closing, hidden-dimension message, join_dim mirror, GLB preamble | - | test_param_shape_error.expected, test/einsum |
| ROW-15 | S | Reorder row.ml: gather basis arithmetic, move marks/capture above unify_dim, drop settling.checkpoint | - | dune build @check, test/einsum |
| ROW-16 | S | Delete dead row.mli exports, never-varied arguments, dead arms and stale interface text | - | dune build @check, optional_arg_inventory |
| ROW-17 | S | Delete unreachable unify_row arms 4005-4015 and 4033-4034, with the draw-variation pins reported | - | dropout_mask_varies, row_glb_reach_executed, shape_program_sweep |
| ROW-20 | M | Rewrite about 33 history sentences in row.ml comments; move failure stories to the agent note | - | tools/fmt-check.sh scans |
| SHP-1 | M | Build get_inequalities and einsum_n_constraints constraints through four local constructors | - | test/einsum, shape and scheme tests of test/operations (origins print in error goldens) |
| SHP-3 | M | Extract product inventory and concat union-find from derive_projections, and the pspace axis inventory | - | test/einsum padded-window and concat tests, proj_* tests |
| SHP-4 | M | Move the spec-only refusals (about 450 lines) to their own module over the parsed spec | - | shape_error_sites, refusal_control_scan_cases, test/einsum |
| SHP-5 | S | Move stats/timing, error rendering and display helpers out of shape.ml | - | scheme_error_rendering; mutation_serial_scan.expected loses 3 lines |
| SHP-6 | S | One owner each for operand-shapes-of-logic, the Concat_label filter and the session-close statements | - | mutation_serial_scan, rewind and closure tests |
| SHP-7 | M | Parse and arity-check an einsum step once in propagate_shapes and pass the parsed value down | - | test/einsum, shape_error_sites |
| SHP-8 | S | Delete dead flags, arguments, the '=' arm and unused exports in shape.ml / shape.mli | - | dune build @check; mutation_serial_scan.expected:45 changes |
| SHP-9 | M | Collapse padding_elem from float option option to float option | - | test_padding_reset, closed_shape_write_guard, shape_private_compile_control |
| SHP-10 | S | Replace the shape.mli grammar copy by a pointer; fix stale, misplaced and history comments | - | tools/fmt-check.sh (invalid odoc) |
| BE-1 | S | Add a Cuda_like_driver signature in ir with status-name, peer-copy and attribute adapters | - | @check via arrayjit/vendor_stubs anywhere; new fake-driver test on cc; CUDA box + HIP box for the adapters |
| BE-2 | M | Share the CUDA/HIP Slab as one functor and the alloc_pool replace transaction across four backends | - | test_slab_free_on_grow, resource-fault-injection tests, test_metal_alloc; cc + Metal + CUDA box + HIP box |
| BE-3 | M | Extract graph capture and sequence_segments into Graph_capture.Make over the driver with hooks | - | @lifecycle, cuda_launch_reservation; fake-driver test on cc; CUDA box + HIP box |
| BE-4 | M | Replace Compile_driver.drive by one cached batch-compile helper for four backends, drift kept as parameters | - | kernel_code_cache, kernel_cache_key_wrapping, gpu_kernel_cache, deferred_hit_compiles, cc_kernel_outline, compile_failure_declines; cc + Metal + CUDA box + HIP box |
| BE-5 | M | Share CUDA/HIP kernel-argument marshalling, launch back-off loop and transfers over the driver | - | @routine-logging, @lifecycle, cuda_launch_reservation; CUDA box + HIP box |
| BE-6 | M | Build the CUDA and HIP builtins from one table parameterised by the vendor prefix | - | cuda_like_builtins_emulation, test_shared_builtins on cc; .cu/.hip text goldens on CUDA box + HIP box |
| BE-7 | S | Give the repeated backend wrappers (capabilities, name probe, cache-size parse, source artifact) one owner | - | backend_facts, reserved_routine_names, kernel_code_cache; cc + Metal; @check (stub) for CUDA/HIP |
| BE-8 | S | Name the compiler stage once and build the compiler-rejection report in one place | - | compile_failure_declines, cc_toolchain_attribution, cc_temp_ownership; cc + Metal; @check (stub) |
| BE-9 | S | Fold cc's triple-spelled narrow-precision bridging into one bridge helper | - | cc rows of codegen_text_inventory, accum_width, cc_half_excess_precision; cc only |
| BE-10 | S | Fold the eight Relu_gate arms and the shared convert_precision arms in cuda_like_config | - | test_cuda_like_config, op_table_compile, cuda_like_builtins_emulation; cc only |
| BE-11 | S | Fold Metal's repeated Relu_gate arms, double-precision refusal and ptr_decl | - | @metal-codegen goldens; Metal |
| BE-12 | S | Read the effective graph-capture predicate and the shared launch constants from one place | - | cache_key_agreement, digest_completeness on cc; @check (stub); CUDA box + HIP box |
| BE-13 | M | Move Metal's MMA text emission into metal_mma.ml with mma_available passed in | - | @metal-codegen, mma_format_arm_tables; Metal |
| BE-14 | S | Move the pure wmma/rocWMMA line builders from the gated backends into Cuda_mma and Hip_mma | - | cuda_mma_arms, mma_format_arm_tables on cc; @check (stub); CUDA/HIP text goldens on the boxes |
| BE-16 | S | Extract Cuda_limits, move HIP scratch arithmetic to Hip_limits, compute one HIP device summary | - | hip_ranking_rates on cc; @check (stub); CUDA box + HIP box (device_props) |
| BE-17 | M | Replace cc's X_with ?probed_x pairs and 11-argument codegen_tag_with by one probes record | - | schedule_cache_key_continuity; cc only |
| BE-18 | M | Decompose c_compile_and_load into its seven sequential steps | - | cc_load_refusal_classes, cc_toolchain_attribution, cc_temp_ownership, cc_kernel_outline, compile_failure_declines; cc only |
| BE-19 | M | Split cc_backend.ml move-only into toolchain, pool, identity and compile-load modules behind Cc_backend | - | @check; @test/operations/scans (cache_key_agreement, marker_backend_vocabulary, digest_completeness); cc only |
| BE-20 | M | Split the Metal runner and slab out of metal_backend.ml move-only | - | metal_gpu_hang_failure, metal_reap_failure, test_metal_alloc; vendor_stub_arms_scan; Metal |
| BE-22 | S | Remove small in-file repeats in backend_impl, lowered_backend_missing and cpu_topology | - | @check; cc only |
| BE-24 | S | Test the active PTX-target extent before building the per-compile record | - | test_cuda_arch_flags on cc; @check (stub); CUDA box |
| BE-26 | S | Drop the ignored ?mode and ~alignment of Slab_alloc.alloc_pool and Metal's storage_mode_of_pool | - | test_slab_free_on_grow; @check (stub); cc + Metal |
| BE-27 | S | Add cuda_like_config.mli naming the DIALECT contract | - | test_cuda_like_config; @check (stub); cc only |
| BE-28 | S | Remove backend exports that have no user | - | @check (stub); dead_export_scan; cc only |
| BE-32 | S | Re-seat displaced comments and fix comments naming symbols that no longer exist | - | comment-only; tools/fmt-check.sh; line-number goldens may need a benign re-promote |
| BE-33 | M | Remove history narration from backend comments and move calibration logs to the agent notes | - | comment-only; tools/fmt-check.sh; line-number goldens may need a benign re-promote |
| BE-34 | S | Delete verified dead backend code (set_builtins_in, initialized_devices, extra_blacklist, a dead stub module) | - | @check (stub); test_cuda_like_config, backend_facts on cc; CUDA box + HIP box |
| BE-35 | S | Remove the unreferenced METAL_HEADERS builtin and the no-op launch try/with once a render confirms | - | @metal-codegen goldens; Metal |
| CTX-1 | M | Move the device description (backend_intf.ml 138-1839) into its own module with an .mli | - | @check; @test/operations/scans; runtest-limits_field_classes, -backend_facts, -schedule_cache_key_continuity, -dead_export_scan |
| CTX-8 | M | Hoist the pure layout and floor planners (about 330 lines) out of the Raise_backend functor | - | link_delta_parity, memory_budget_planner; provenance_tag_inventory re-promoted if functions leave backends.ml |
| CTX-9 | S | Deduplicate backends.ml helpers: hit_pool, one unwinding combinator, upload skeleton, attempt_each | - | the 25 test/operations resource-fault tests, release_hooks_concurrent_retry |
| CTX-10 | S | Replace Context.run ?timing with explicit check and dispatch stages | - | test_execution_deps, autotune_arm_containment |
| CTX-11 | S | Make the compile census a record instead of a 7-tuple | - | @check; tests reading routine.mma/peel/render/grid |
| CTX-12 | S | Extract the separable steps of finish_link, copy, finalize and allocate_delta | - | test_execution_deps, release_hooks_concurrent_retry, link_delta_parity |
| CTX-13 | S | Derive equal for link_delta and link_floor at their definition instead of restating the fields | - | link_delta_parity |
| CTX-14 | S | Make Backends.wrapped_context abstract | - | @check |
| CTX-15 | S | Delete No_device_backend_missing and Backend.get_debug_info; un-export is_async_sync_point | #1833 | @check; @test/operations/scans |
| CTX-16 | S | Fix doc comments naming symbols that do not exist and re-attach the stranded SIMD lane docs | - | tools/fmt-check.sh (odoc) |
| CTX-17 | M | Rewrite history comments as invariants, retire the stream vocabulary, move measurements to the literals | - | tools/fmt-check.sh (odoc); no golden changes expected |
| CTX-18 | S | Order context.mli by audience and bullet the refusals of compile and run | - | @check; tools/fmt-check.sh |
| CTX-20 | S | Link arrayjit.builtins_cc directly where Context.Builtins_cc is used and drop the re-export | - | cc_march_census, cuda_like_builtins_emulation, metal_builtins_emulation |
| CTX-24 | S | Give buffer_aliasing and sibling config defaults one owner (with the utils.ml registered-flag finding) | - | test_config_consistency, digest_completeness |
| RW-1 | M | Split Assignments.to_low_level into named top-level stages and cut its one rec back edge (1260) | - | affine_lowering, rev_sides_*, self_concat, padded_window_margin_writes, symbolic_extent_*, set_vec_extent_guard, .ll/.cd goldens; full runtest |
| RW-3 | S | Export mark_aliases as an explicit stage that lower calls; keep to_low_level as the composed wrapper | - | the 55 to_low_level test call sites (17 files), provenance_tag_inventory |
| RW-4 | S | Share get/set rank normalisation, accumulation-walker tails, a Fetch fill helper and to_doc's logic suffix | - | .ll/.cd text goldens, affine_lowering, rev_sides_*, padded_window_margin_writes, self_concat |
| RW-5 | S | Give limit_constant_fill_size one default and typed parsing; name Context.set_values in the refusal | - | test_config_consistency (no golden holds the error text) |
| RW-6 | S | Export Affine's integer interval fold and derive its six restatements from it | - | affine_legality, affine_coordinate_view, affine_surjectivity, padded_window_margin_writes, vector_write_coverage |
| RW-7 | M | Move one subst_affine and the typed terms_of_index into Indexing; derive the five substitutions | - | affine_* tests, winograd_conv, the inliner's goldens |
| RW-8 | S | Rebase Winograd on Lowered_nests (drop its nest_of/loop/wrap twins, rename mentions and subst_idx) | - | winograd_conv (bitwise leg), session_growth |
| RW-9 | M | Give the rewrite tier a member kit: Minted.Make, a gate helper, one carried, shared census queries | - | online_softmax*, prefix_scan, prefix_scan_fp_licences, winograd_conv, session_growth, label_dispatch_scan |
| RW-10 | M | Move find_backward and find_fold out of online_softmax.ml into two files over match records | - | online_softmax, online_softmax_block(_mma), online_softmax_fast_math, label_dispatch_scan, provenance_tag_inventory |
| RW-12 | S | Deduplicate no_spill and block enumeration in affine.ml; derive exact_bound and neutral from Ops | - | affine_* tests, prefix_scan, prefix_scan_fp_licences |
| RW-13 | S | Keep contracts in the .mli only and fix the stale comp and fetch_op docs (comment-only) | - | tools/fmt-check.sh (odoc), @test/operations/scans |
| RW-14 | S | Drop exports nobody reads: coords_to_string, Loop_ranges.is_empty, iter_leaves, opaque_effect | - | dune build @check |
| RW-18 | S | Move fp_algebra's structural rewriter onto a precision-carrying child mapper | #2572 | fp_licences, fp_licence_values, simplify_fma_precision |
| CM-1 | M | Assemble the ranking score once (kernel_legs) for Autotune and tests; delete ranking_seconds_of | - | cost_model_{reuse,fill,staged_copy,transactions,register_tile,selection}, model_load_tiebreak, sketch/conv_family_tree |
| CM-2 | M | Replace the 23 restated optional arguments with a rates record and a counts record | - | same as CM-1; scores bitwise |
| CM-3 | S | Move Calibration, Tile-MMA operand loads and fork_join_updates out of cost_model.ml | - | autotune_calibration_refusals, model_load_tiebreak, mma_format_arm_tables, label_dispatch_scan |
| CM-4 | S | Merge the three context records and four filled_* functions; one add_term for the five with_* closures | - | cost_model_{staged_copy,transactions,register_tile,fill} |
| CM-5 | S | Take Backend_intf.codegen_capabilities instead of three operand hook arguments | - | model_load_tiebreak, mma_format_arm_tables |
| CM-6 | S | Hoist per-op weights, node-space predicates (add staged_in) and one ordered-tally helper | - | cost_model_floor, cost_model_* tests, register_tile, staged_copy |
| CM-7 | S | Own the calibration admission variant in Calibration; stop of_line catching every exception | - | autotune_calibration_refusals, bench_line_readers |
| CM-8 | S | Decompose operand_census over a walk_state record and memory_transactions over a per-access function | - | cost_model_staged_copy, cost_model_register_tile, cost_model_transactions |
| CM-9 | S | Drop requested_bytes, transaction_sector_bytes, operand_place exports; mark the test-only ones | - | dune build @check |
| CM-11 | S | Drop review-round narration, .ml/.mli doc copies and stale statements (comment-only) | - | @test/operations/scans, tools/fmt-check.sh |
| CM-12 | S | Make entry.codegen and entry.objective plain strings; drop the ~default:true arms | - | cache_version_history, schedule_cache_* tests, autotune replay tests |
| CM-13 | S | Share a key_component variant between Utils.config_key_class and Schedule_cache; compute codegen_tag once | - | @test/operations/scans (digest_completeness, cache_key_agreement, schedule_cache_key_continuity) |
| CM-16 | M | Have the mma_operand_loads hook return the load form instead of hard-coded ldmatrix lane bytes | - | mma_format_arm_tables, model_load_tiebreak (GPU hardware) |
| CM-17 | S | Share the three sweeps' cycle, contraction and warm-up/best-of scaffolding | - | the calibrate tools' smoke tests (thin) |
| CM-19 | S | Replace the hand-written Low_level.t folds with a fold sibling of map_stmt_children | #2572 | cost_model_* tests |
| FND-1 | M | Split utils.ml 53-2322 into effect-free Config_keys and Config modules re-exported by Utils | - | startup_streams, test_config_consistency, digest_completeness, config_class_fingerprint, env_var_deps, config_var_spellings |
| FND-2 | S | Move parse_config_token and its four types out of Utils into test/support | - | config_token_parse, config_usage_scan |
| FND-3 | M | Move artifact naming, lock and startup cleanup (utils 2324-2876) into artifacts.ml after #2570 | #2570 | startup_streams, routine_artifact tests, eager_config_keys output unchanged |
| FND-4 | S | Move generic helpers into datatypes.ml and process plumbing, stdout capture, host fingerprint into own modules | - | dune build @check, scans, startup_streams |
| FND-5 | S | Make tnode bounds and naming halves adjacent; move ops valuations beside the operator tables | - | dune build @check |
| FND-6 | S | Move ndarray printing (922-1164) into ndarray_print.ml re-exported by Ndarray | - | test/operations tensor-printing goldens |
| FND-7 | S | Split the 165-line startup cleanup let () into named top-level functions | #2570 | startup_streams, artifact cleanup tests |
| FND-8 | S | Split get_local_debug_runtime into a config record + make_runtime; share capture_stdout_logs_window teardown | - | flushing_location_format, routine-logging aliases |
| FND-9 | S | Write one payload_bytes serializer and inverse; drop scalar branches; merge retrieve_1d/2d_points | - | arrayjit/test/test_ndarray_binary_io, test_tensor_persistence |
| FND-10 | S | Derive precision names from prec_string, equal/compare_prec from prec_rank, libm suffix from one helper | - | codegen_text_inventory families, test/operations |
| FND-11 | S | Build Tnode records through one private make; merge accessible-header printers and predicate twins | - | tnode_bounds_*, precision_*, checkpoint_rewind |
| FND-12 | S | Merge duplicated duration, env-walk, bool and int-or-none parses; derive equalities | - | test_config_consistency, config tests |
| FND-13 | S | Share the bounded digest-tail stem helper and os_process_id between artifacts and Atomic_file | - | atomic_file tests, kernel-name goldens |
| FND-14 | S | Check each key's #key=<default> in ocannl_config.reference against the read-site default | - | test_config_consistency |
| FND-15 | S | Add tnode.mli with type t = private, add_backend_info and a hook registration function | - | dead_export_scan, dune build @check |
| FND-16 | M | Add ndarray.mli hiding the 36 exempted exports | - | dead_export_scan |
| FND-18 | S | Make ops.ml wildcard op and precision classifiers exhaustive; complete the touch-list | - | dune build @check |
| FND-19 | S | Route test log_level changes through Utils.set_log_level | - | affected tests |
| FND-24 | S | Strip review-history narration from foundation comments and classification reason strings | - | digest_completeness (re-promote) |
| FND-25 | S | Fix displaced deadline doc, stale tnode refs, Utlis typo, wrong error name, dead Shl/Shr text | - | dune build @check |
| FND-26 | S | Delete the dead pointer-printing family, is_binop_infix, is_assign_op, precision_to_string | - | dead_export_scan |
| FND-27 | S | Destructure once in Tree_map.rebalance instead of six assert-false re-matches | - | tensor/row tests |
| FND-28 | S | Delete the force-link dummy-call block if a static link proves it unnecessary (suspected) | - | dune build, link tests |
| TNS-1 | S | Hoist Session_error and discarded_message above 414; move the rewind API (2036-2176) after 625 | - | dune build @check; @test/operations/scans (mutation_serial_scan, open_node_scan) |
| TNS-4 | M | Collapse the four process_assign_* builders into one like process_raw_accum; lift helpers to top level | - | tools/ppx-output-diff.sh BASE HEAD exits 0; test/ppx/*_expected.ml unchanged |
| TNS-5 | M | Recognize %cd assignment forms once into a record, dispatch once; drop unreachable arms and fallbacks | - | tools/ppx-output-diff.sh BASE HEAD exits 0; test/ppx/*_expected.ml unchanged |
| TNS-6 | M | Share einsum-operator and numeric-literal recognizers between ppx_cd and ppx_op in Ppx_shared | - | tools/ppx-output-diff.sh BASE HEAD exits 0; test/ppx/*_expected.ml unchanged |
| TNS-7 | M | Cut Ppx_op.translate's toplevel-function arm into a function; drop dead ~num_configs, ~opt_label:_ | - | tools/ppx-output-diff.sh BASE HEAD exits 0; test/ppx/*_expected.ml unchanged |
| TNS-8 | M | Move ppx_op's late-binding guard and scheme machinery to ppx_op_late.ml and ppx_op_scheme.ml | - | tools/ppx-output-diff.sh BASE HEAD exits 0; test/ppx/*_expected.ml unchanged |
| TNS-9 | S | Pin the ppx operator sets as stated subsets of Make_DSL.O; build %cd error lists from the tables | #2171 (part) | new pin test; @test/operations/scans; test/ppx goldens |
| TNS-11 | S | Hide operation.ml's nine outside-unused names in open struct; drop their dead_export_scan exemptions | - | dune build @check; dead_export_scan |
| TNS-12 | S | Share the threefry4x32 crypto/light, uint4x32_to_prec_uniform(1) and uniform(1) pairs | - | codegen text goldens (codegen_text_inventory routes) |
| TNS-13 | S | Replace Tensor.op's arity dispatch and Uint4x32_to_prec placeholder rewrite with explicit arguments | - | dune runtest (cc); test/operations |
| TNS-14 | M | Cut operand ordering, value-node creation, backprop assembly out of Tensor.op; no mutation moves | - | test/operations; open_node_scan; mutation_serial_scan |
| TNS-15 | M | Make to_dag plan, read and render as explicit stages, not a double run; split to_doc's parts | - | print goldens; print_tree_one_recompute |
| TNS-16 | S | Remove the ignored ?force and ?with_backend_info, never-passed printer args, max_sublabel_length | - | dune build @check; print goldens; optional_arg_inventory; doc scans |
| TNS-17 | S | Fix tensor.mli's dangling {!op} and [Node.pp_print]; make consumption and handout abstract | - | dune build @check; odoc via tools/fmt-check.sh |
| TNS-18 | S | Share number/bits, rewind-on-exception, last_closure patching and gradient-node minting copies | - | test/operations; open_node_scan; rewind tests |
| TNS-19 | S | Cut tensor.ml:1213-1239 to a pointer, fix its unsafe_reinitialize/rewind mismatch, drop history tags | - | - |
| TNS-21 | S | Remove Operation.init's ?fetch_op, which can only raise | - | dune build @check; optional_arg_inventory |
| LIB-1 | M | Move placement tuning (train.ml:614-1954) to lib/placement_tuning.ml + .mli; Train re-exports | - | dune build @check; placement_store, tune_ship_arm, materialize_after_compile, autotune_device_memory; scans |
| LIB-2 | S | Lift tune_placements' pure pieces to top level; one helper for the five release-reraise copies | - | placement_store, tune_ship_arm, autotune_device_memory |
| LIB-4 | S | Drop tune ?eager; the replay path calls compile_deferred itself | - | tune_ship_arm, placement_store |
| LIB-6 | M | Re-key the tune_placements docstring by topic; fix stale train.mli/nn_blocks comments | - | odoc via tools/fmt-check.sh; doc scans |
| LIB-7 | S | Delete unused CDSL.half/single/double, aliases Ops/Nd/Task, mid-file Lazy rebind, parallel.ml:11-13 | - | dune build @check; dead_export_scan |
| LIB-8 | S | Remove ?hosted_only/?restore_defaults of the debug toggles with the unread enable_device_only | - | dune build @check; optional_arg_inventory |
| LIB-9 | S | Share the text state codec, scalar accumulator and grad_checksum/grad_l2_norm skeleton | - | test/training/resume_checkpoint; grad-clipping and mixed_prec tests |
| LIB-10 | S | One node key, one sexp preamble, one load/restore frame; derive dtype_size from prec_of_dtype | - | test_tensor_persistence; safetensors tests; resume_checkpoint |
| LIB-11 | S | Share cross_attention's core with multi_head_attention; max_pool2d_copy via max_pool2d | - | nn_blocks_definitions, transformer_test, demo_models_smoke, test_max_pool2d |
| TS-1 | L | Split verdict_scan.ml into five reader modules behind a Verdict_scan facade (move-only) | - | verdict_ratchet.expected, verdict_scan_cases, @test/operations/scans |
| TS-2 | S | Add a neutral Ocaml_source module (parse, peel, longident helpers); make inline_instantiation explicit | - | @test/operations/scans |
| TS-3 | M | Move temp-tree removal and the *_or_refusal shape of scan drivers into test/support | - | @test/operations/scans |
| TS-6 | S | Share one printf-directive reader and the Markdown fence reader where case goldens agree | - | verdict_scan_cases, refusal_control_scan_cases |
| TS-7 | S | Keep one table of compile/run entry points with a role per entry | - | codegen_text_inventory, tensorized_census_ratchet |
| TS-8 | S | Name one test-source selector on Source_inventory | #911 | @test/operations/scans |
| TS-9 | M | Derive Ll_test.walk and its probes from Low_level.Access_fold | - | tests linking ll_test (@test/operations/runtest) |
| TS-10 | S | Move Ll_test.substitute and single_trip_loops onto Low_level.map_stmt_children | #2572 | tests linking ll_test |
| TS-11 | M | Give the installed Verdict library an interface that hides its mutable state | - | @check, verdict_ratchet |
| TS-12 | M | Split Generated_c out of Generated and give Asm_census its own library (move-only) | - | codegen_text_inventory, @check |
| TS-13 | M | Remove review-round narration from scan comments; keep the closed-form statements | - | - |
| TL-2 | M | Extract embedded Perl/Python programs to files and compile them in the scans tier | - | each script's harness |
| TL-3 | S | Share one dune-trace csexp reader module between action-durations and ci-shard | - | test-action-durations.sh, test-ci-shard.sh |
| TL-4 | M | Keep one Dune s-expression reader per embedded language | - | reader_parity_dune, test-ci-shard.sh, test-test-run-digest.sh, test-promote.sh |
| TL-5 | S | Pin the shell copies of the backend vocabulary to Backends.all_of_backend | - | runtest-marker_backend_vocabulary |
| TL-7 | S | Own the fake-dune argv protocol and has/lacks assertions in harness-support.sh | - | tools/test-harnesses.sh tier |
| TL-8 | S | Move the locale-guard audit of tools/*.sh into shell_scripts_parse | - | shell_scripts_parse.expected |
| TL-10 | M | Move test-run.sh's repeat and prepush arms into sourced siblings | - | the six test-test-run-*.sh members |
| TL-11 | M | Split the two single-file harnesses into members | - | PASS/SKIP line sets before and after |
| TL-12 | M | Trim script headers to contract and usage; drop history narration | - | the -h legs |
| TL-13 | S | Delete the pre-606 legacy-lock handling | #966 | test-test-run members, CI Windows smoke |
| TL-14 | S | Delete the deprecated remote-verify.sh shim and its harness leg | - | test-machine-verify.sh; re-promote harness_census, shell_scripts_parse |

### 5.2 Class (b): waits for, or lands with, a decision

| ID | gate | change | existing issue |
|---|---|---|---|
| LL-6 | #1000 | Separate virtual_llc's capture walk from its emit walk; hand its tail stages to the caller | - |
| LL-10 | #1000 | Make simplify_llc's callers invoke folding and constant closing as two stages | - |
| LL-12 | #1000 | Split cleanup_virtual_llc into commit-placements then rewrite | - |
| LL-21 | #1000 | Give Access_fold's context slot precision and decided selects so precision-aware walks share it | - |
| SCH-17 | #1000 | Make the whole-routine simplify inside apply_fuse_epilogue an explicit pipeline step | - |
| SCH-18 | #1000 | Stop Tensorize's contraction from performing a Partition and inferring GPU pipelining from workgroup_shared | - |
| SCH-19 | #1000 | Move Fuse_epilogue ~shared's workgroup-shared placement out of the op into the placement phase | - |
| SCH-20 | #1000 | Split apply_typed into apply_ops and an explicit finalize stage | - |
| SCH-21 | #1000 | Make packetize_scatter a named prelude phase instead of a fission_segmented flag | - |
| CS-21 | #1000 | Decide whether serial localization and pre-render passes become an explicit post-schedule stage | #1000 |
| RW-11 | #1000 | Decide how the rewrite tier stops encoding later-phase decisions (placement, visit caps, read multiplicity) | #1000 |
| CM-10 | #1000 | Pass the recompute pricer to Low_level.optimize instead of installing it from a module initializer | #1000 |
| LIB-3 | #1000 | Split ship/cold's arm search, flip chain and store replay into stages per #1000's pipeline | - |
| LL-23 | #1463 | Split validate_parallel's five rules; one owner for the coverage and active-slot rules | #1463 |
| SCH-23 | #1463 | Make op legality judge before/after code from one caller-owned application | - |
| SCH-24 | #1463 | Decide whether the default annotator's access collector and race driver merge with the oracle's | - |
| AT-34 | #1463 | Retire or exercise the procedural site matchers kept for legality_crosscheck | - |
| CS-20 | #1463 | Record the render-time legality sites (13 untyped warp-reduce refusals, binding_race, Grid reasons) in #1463 | #1463 |
| BE-30 | #1463 | Count render-time (op, precision) refusals and post-link reject_link among the legality sites | #1463 |
| CM-15 | #1463 | Replace Schedule_outcome.cause's stage string with a closed variant beside the decline vocabulary | #1463 |
| FND-22 | #1463 | Decide the fate of legality_crosscheck and the procedural analyses kept only for it | #1463 |
| LL-32 | #852 | Move type footprint to its consumers; make optimize_ctx and traced_array private | #852 |
| AT-20 | #852 | Add a lower-only driver entry so the base compile and the candidate gate stop unwinding by exception | #852 |
| BE-31 | #852 | Stop naming Hip_timing_phase.probe_event in the backend-neutral device signature | #852 |
| CTX-2 | #852 | Split Backend.compile into lower, compile_lowered and link so that Backend names no Assignments | #852 |
| CTX-3 | #852 | Place Add_device and the wedge / init-deadline wrappers below the cut (only if CTX-2 is declined) | #852 |
| CTX-4 | #852 | Replace #852's touch-list with the measured rename surface and script the renames | #852 |
| CTX-5 | #852 | Decide the module name under which the instantiated autotuner (tune, time_routine, ..) is reached | #852 |
| CTX-6 | #852 | Split context.ml along its six seams as modules private to the wrapped library (move-only, L) | #852 |
| CTX-19 | #852 | Give the 34 Autotune.Driver functions of context.mli their own submodule | #852 |
| RW-2 | #852 | Decide which side of the #852 cut owns the loop-nest builders, projection predicates and block-selection rule | #852 |
| CM-18 | #852 | Decide whether calibrate's pure fitters live beside Calibration.fit | #852 |
| LIB-5 | #852 | Port Parallel.data_parallel from the raw backend to Context | - |
| LL-37 | own | Retire Staged_compilation or name its producer | - |
| LL-39 | own | Make setter_groups private; drop the read-charge family from the interface behind a test seam | #1833 |
| SCH-4 | own | Merge Privatize's three proof-helper copies into Low_level after deciding the five index_total divergences | #2573 |
| SCH-36 | own | Decide whether max_unroll_copies stays, goes, or becomes a per-schedule budget | #2138 |
| SCH-37 | own | Name, derive or lift packetize_scatter's nine numeric gates | - |
| SCH-38 | own | State which schedule config keys are process-lifetime and read the rest uniformly | - |
| AT-14 | own | Define the test-only seeded_params through the production seeded_segment_judgment | - |
| AT-22 | own | Separate the reporting census from the ranking score in segments_legs | - |
| AT-33 | own | Decide the default-off staffed-singles strategy (350-450 lines) with its open issues | #1138 |
| CS-10 | own | Decide whether the renderer takes the compile unit (procs) separately from the dialect | - |
| ROW-10 | own | Make the Stage7 fixed-index-minimum pre-pass a stage callers list, not a self re-run at 6a/6a/6b | - |
| ROW-12 | own | Collapse the four Var/Var arms of solve_dim_ineq and solve_row_ineq after ROW-D8 is decided | - |
| ROW-14 | own | Give the closure-guess rule one owner after deciding which basis a guessed 0 carries | - |
| ROW-18 | own | Remove or derive max_closing_attempts = 32, depth > 4 and depth > 16 | - |
| ROW-19 | own | Stop the debug payload Dim_ineq.from_ from deciding the solver fixpoint | - |
| SHP-2 | own | Separate registration side effects from constraint generation; make ?projection_sizing an explicit mode | - |
| BE-21 | own | Decide whether Metal's C_syntax_config joins ir so host tests render Metal text without a device | - |
| BE-29 | own | Decide one exception type for bad settings, bad device ordinals and nodes missing at link | - |
| CTX-7 | own | Group execution_ledger's 24 fields into sub-ledgers with their own rollback, retire and census | #1742 |
| CTX-21 | own | Decide whether user-reachable Failure and Invalid_argument raises become Utils.User_error | - |
| CM-14 | own | Decide whether search-menu changes invalidate the cache per backend family rather than globally | - |
| FND-17 | own | Give every user configuration mistake one failure shape (Invalid_config_value or exit 1) | - |
| FND-20 | own | Cover, keep as tooling, or retire the four untested non-minidebug keys (never_capture_stdout, ...) | - |
| FND-23 | own | Delete the write-only enable_device_only key and field, or give the field a reader | - |
| TNS-2 | own | Decide whether printing (2731-3091) becomes tensor_print.ml behind a facade, re-keying path scans | - |
| TNS-10 | own | Decide whether exp2 joins Make_DSL and whether @^, @-, exp2, mul3 leave tensor_operand_ops | #2171 (part) |
| TNS-20 | own | Decide which exception user-reachable construction errors raise (value_exn, invalid_arg, Session_error) | - |
| LIB-12 | own | Decide on ?rope for blocks (position_embedding to Demo_models) and whether max_pool2d_copy stays | - |
| LIB-13 | own | Decide on a typed shipped.ship_arm and an einsum spec API to replace Str rewriting in nn_blocks | - |
| TS-4 | own | Decide whether refusal marker rows are computed from the extraction instead of hand-kept | - |
| TS-5 | own | Re-express the gate readers over one scope-aware value model | #1426 |
| TS-14 | own | Decide whether a glob line replaces ocamlformat_ignore_scan and whether optional_arg_scan shrinks | - |
| TL-1 | own | Decide whether affected's reach computation moves to an OCaml executable over the scan readers | - |
| TL-6 | own | Decide whether the real-dune leg registries are generated from the derived table | - |
| TL-15 | own | Decide which legacy record readers can go after checking the stored data | - |

### 5.3 Class (c): not worth doing

| ID | change |
|---|---|
| AT-29 | Do not regroup report, turn sketch_params into a sum, or replace the is_gpu/is_cpu pair |
| AT-35 | Keep parked experiments and designed-but-unused verdicts (seeded_hopeless_cut, auto-legacy, Unknown) |
| ROW-21 | Rename internal-function prefixes in Shape_error messages (not worth the golden churn alone) |
| BE-15 | Do not merge the wmma and rocWMMA renderers yet: five spelling parameters over golden-pinned text |
| BE-23 | Leave Host_register, classify_failure, the HIP timing probe and scratch model in the gated files |
| BE-25 | Keep the debug settings that steer compilation; BE-4 turns them into explicit parameters |
| CTX-22 | Keep context.mli's test-only exports and points_1d/points_2d; leave any removal to the interface census |
| CTX-23 | Leave the three parent walks and other sub-15-line repeats as they are |
| RW-16 | Leave the two get_ident_within_code copies; #852 puts them in different libraries |
| FND-21 | Keep the 15 ppx_minidebug pass-through keys (developer tooling, cheap) |
| TNS-3 | Keep Scheme in tensor.ml: as a file its writes to core state escape mutation_serial_scan |
| TS-15 | Do not split the gate_census and leg_gate_census closures or the pinned restated lists |
| TL-9 | Do not unify the four process supervisors or the 60 lines of same-body helpers |
| TL-16 | Do not port test-run.sh out of shell and Perl |

### 5.4 Suspected defects found in passing (not refactoring)

| ID | change | files |
|---|---|---|
| LL-D1 | Does serialize's shadow scalar_mentions_symbol hoist an If whose guard reads the index in a scope body? | low_level.ml |
| LL-D2 | Are routine-log source lines empty unless .ll debug files are requested? | low_level.ml |
| LL-D3 | Is validate_lane_bounds user-reachable, and so owed a User_error? | low_level.ml, backends.ml |
| SCH-D1 | Does Fuse_epilogue's sole-consumer check miss reads of target in later If conditions? | schedule.ml |
| SCH-D2 | Does schedule_legality misjudge a Privatize that needs static_indices? | schedule.ml |
| SCH-D3 | Does a refused Stage or Tensorize contraction leave a minted tile in the caller's placements? | schedule.ml |
| AT-D1 | Fix the space runs in the hopeless-window log line (11373-11375) | autotune.ml |
| AT-D2 | Make malformed tuner config values fail uniformly (flip ordering, model_default_placements, autotune_timing) | autotune.ml, utils.ml |
| AT-D3 | Narrow catch-all handlers that hide user errors (append_calibration_row, num_elems, mma_peak_leg) | autotune.ml |
| AT-D4 | Confirm whether shallow traced_store copies in schedule probes can leak writes between siblings | autotune.ml, sketch_families.ml, schedule.ml, low_level.ml |
| CS-D1 | Does a malformed cc_grid_private_bytes_cap fall back silently while cc_grid_min_updates raises? | c_syntax.ml |
| CS-D2 | Can op_syntax_idents' catch-all silently drop reserved identifiers when a syntax arm raises? | c_syntax.ml |
| ROW-D1 | Does keep_constr's fold drop all but the last constraint apply_row_constraint returns? | tensor/row.ml:5944-5952, 6113-6121 |
| ROW-D2 | Can the composite-parts arm leave reapply_rows_constr set and trip the assert at 1905? | tensor/row.ml:6227 |
| ROW-D3 | Does close_row_terminal lose equations by discarding eliminate_row_constraint's environment? | tensor/row.ml:6352 |
| ROW-D4 | Can a ~proj_id:42..64 site tag collide with a fresh projection id or with itself? | tensor/row.ml:156-158, 25 tag sites |
| ROW-D5 | Does a closed row against an Exact of another length raise Invalid_argument, not Shape_error? | tensor/row.ml:2414-2416 |
| ROW-D6 | Can assert (not stored) fail after the store phase updates a stored Exact? | tensor/row.ml:2370 |
| ROW-D7 | Are an open row's flank axes ever equated with the Exact dims they consume? | tensor/row.ml:1612-1621, 2220-2266, 2368-2384 |
| ROW-D8 | Which is_in_param rule is intended for Var/Var bounds; should a bound erase the Total_elems mark? | tensor/row.ml:4470, 5140, 4356 and siblings |
| ROW-D9 | depth > 16 drops the constraint if it ever fires; by reading it cannot | tensor/row.ml:2066, 2195 |
| ROW-D10 | Can a Strided_var total reach get_proj_equations with coeff not divisible by the known product? | tensor/row.ml:7958 |
| SHP-D1 | Is the placeholder _ an ordinary shared label, against its documentation? | tensor/shape.ml:1112-1113, 5540-5541; parser.mly:106-107 |
| BE-D1 | Confirm: a batch with no common name prefix writes artifacts with an empty name on cc, CUDA and HIP | cc_backend.ml; cuda_backend.ml; hip_backend.ml |
| BE-D2 | Confirm: cc leaves stale <name>.part<k>.c artifacts from earlier compiles of the same name | cc_backend.ml |
| BE-D3 | Confirm which bound cc_vector_registers means: the guard says 256, its comment says 64 | cc_backend.ml |
| CTX-D1 | Confirm whether Backends.score_footprint registers alias candidates on the lowering it scores | backends.ml |
| CTX-D2 | Confirm whether a multidev_cc context used from a spawned domain should fail with Assert_failure | schedulers.ml, context.mli |
| RW-D1 | Do the unfold depth caps (8, 8, 4) silently decline rewrites of longer chains? | online_softmax.ml, prefix_scan.ml, lowered_nests.mli |
| RW-D2 | Can Lowered_nests.unfold raise on a rank mismatch (zip_exn before the length test)? | lowered_nests.ml |
| CM-D1 | Does Register_tile.check decline tiles whose resident floor fits the register file? | register_tile.ml |
| CM-D2 | Can Schedule_cache.to_saved raise an untyped Invalid_argument a caller does not classify? | schedule_cache.ml, autotune.ml |
| CM-D3 | Should fit_fill signal when its best candidate is the grid's last element? | lib/calibrate.ml |
| FND-D1 | Do the stdout-capture eprintf formats print a literal backslash-n instead of a newline? | utils.ml |
| FND-D2 | Does ensure_artifacts_dir skip mkdir under -noassert (assert as control flow)? | utils.ml |
| FND-D3 | Does an unparsable check_half_prec_constants_cutoff silently disable the fp16 constant check? | utils.ml, ops.ml |
| TNS-D1 | Does At.( .@[]<- ) write the gradient instead of the value? (operation.ml:34) | tensor/operation.ml |
| TNS-D2 | Does embed_dim reuse embed_self_id's "!@self_id" label by mistake? (operation.ml:882) | tensor/operation.ml |
| TNS-D3 | Should unsafe_reinitialize reset Scheme.applications and Scheme.warned? | tensor/tensor.ml |
| TNS-D4 | Does %%extend_dsls crash on a non-Pparam_val parameter instead of an error node? (:35) | tensor/ppx_extend_dsls.ml |
| LIB-D1 | Should read_header bound the header by the file size, not 100,000,000 bytes? (persistence.ml:226) | lib/persistence.ml |
| LIB-D2 | Does Persistence.save leak its appending channel on failure and hide to_host errors? (338, 367-390) | lib/persistence.ml |
| LIB-D3 | Do user errors reach Assert_failure, Bigarray index errors and bare Int.of_string in lib/? | lib/nn_blocks.ml, lib/train.ml |
| LIB-D4 | Is rope's double computation of positions *. freqs still needed? (nn_blocks.ml:310-311) | lib/nn_blocks.ml |
| TS-D1 | Confirm whether pattern_names without Ppat_alias misses bindings of the form (a, b) as p | codegen_text_scan.ml, optional_arg_scan.ml |

## 6. Proposed order of PRs for class (a)

Assumptions: one writer, in the quiet window, on a rebased branch per PR; every commit compiles
(`dune build @check`); each PR runs `tools/test-run.sh prepush` and, where the table says so, a
named alias family. A PR is one reviewable move: either a deletion, or one owner for one fact, or
one definition decomposed, or one file split. Sizes are the sections' (S, M, L).

Ordering rules, with their reasons:

1. **Defects before refactoring**, where a refactoring would otherwise change behaviour by
   accident (ROW-4 changes behaviour at `row.ml:6227` unless ROW-D2 is settled first; ROW-12 needs
   ROW-D8; AT-12/SCH-11 needs AT-D4).
2. **Delete before moving**: dead surface is not carried into new files.
3. **Owners before decomposition**: the shared fold, the index algebra and the small restated
   helpers shrink the bodies that phase E then cuts.
4. **In-file work before file splits**: hoists and decompositions touch no path-keyed scan
   (section 3.8); splits do, and a pure move reviews best with `git diff --color-moved` when the
   content is already final.
5. **Hardware last**: anything whose oracle needs the CUDA or HIP box is batched (phase H), after
   the cc and Metal work that the main checkout can verify. `dune build @check` type-checks the
   gated backends everywhere through `arrayjit/vendor_stubs/`, but only for signatures.
6. **The #852 cluster moves whole**: only CTX-1 and small in-place clean-ups land before the move;
   splits of `context.ml` share the move's window (section 7).

### Phase A: before the arc (bug fixes and confirmations, not refactoring)

| # | PR | findings | notes |
|---|---|---|---|
| A1 | Fix `At.( .@[]<- )` to write the value, with a test | TNS-D1 | confirmed by reading; one token |
| A2 | Fix three one-line text defects | AT-D1, FND-D1, LL-31 (the `Low_evel` message) | no golden pins them |
| A3 | Write the confirming tests for the solver suspicions and fix what they show | ROW-D1, ROW-D2, ROW-D5, ROW-D6, ROW-D7 | each entry names its input; D1's reading is confirmed, the rest are by reading only |
| A4 | Decide and record: `is_in_param` rule and mark erasure; shallow versus record copies in probes | ROW-D8, AT-D4 | unblocks ROW-12, AT-12/SCH-11 |

The other suspected defects (section 5.4) are independent of the arc and can be filed as they are.

### Phase B: delete dead surface (deletion-only; oracle `@check`, `@test/operations/scans`)

| # | PR | findings | size | notes |
|---|---|---|---|---|
| B1 | `low_level`, `schedule`, `c_syntax`: delete exports, parameters and aliases nobody uses | LL-30, LL-35, LL-38, SCH-31, SCH-40, CS-11, CS-22, CS-25 | M | re-promotes `codegen_text_inventory` (two entries) |
| B2 | Tuner, cost model, rewrite tier: the same | AT-13, AT-26, AT-32, CM-9, CM-12, RW-14 | M | CM-12 needs `test/support/cache_plant.ml` to supply both tags |
| B3 | Lifting tier and backends: the same | CTX-15, CTX-14, BE-26, BE-28, BE-34 | M | gated files: `@check` here, then one CUDA and one HIP box run |
| B4 | Foundation, `tensor/`, `lib/`: the same | FND-26, FND-27, TNS-11, TNS-21, LIB-4, LIB-7, ROW-16, SHP-8 | M | shrinks `dead_export_scan` exemptions |
| B5 | Remove the ignored `Tensor.print ?force` and sibling printer arguments | TNS-16 | S | touches 15 call sites and the AGENTS.md recipe |
| B6 | Delete the write-only `enable_device_only` key, field and `?hosted_only` | LL-36, FND-23, LIB-8 | S | one finding under three IDs; re-promotes `test_config_consistency`, `digest_completeness`; ask first whether the key was meant to be wired |
| B7 | Unreachable solver arms | ROW-17 | S | owes the draw-variation pins of docs/agent-notes/shape-inference.md |
| B8 | Move test-only fixtures out of the library | AT-27, FND-2, LL-33 | S | to `test/support` |

### Phase C: comments that are wrong (comment-only; oracle `tools/fmt-check.sh` for odoc)

| # | PR | findings | size |
|---|---|---|---|
| C1 | `arrayjit/lib`: re-attach displaced doc comments, fix stale symbol names and odoc references | LL-34, SCH-39, CS-24, BE-32, CTX-16, FND-25, and the stale-name part of AT-30 | M |
| C2 | `tensor/` and `lib/`: the same, plus the stale second copy of the einsum grammar in `shape.mli` | SHP-10, TNS-17, TNS-19, the stale part of LIB-6 | S |

The narrative passes (LL-28, AT-30, BE-33, CTX-17, CM-11, FND-24, ROW-20, SCH-41, TS-13, TL-12)
are best done per module immediately before that module's split in phase G, so that moved text is
already clean; they are independent of everything else and can also be left out.

### Phase D: one owner per shared fact (oracle: full `dune runtest` on cc for D1-D4, since they touch the IR core)

| # | PR | findings | size | notes |
|---|---|---|---|---|
| D1 | Child maps evaluate left to right and are exported; add the read-only fold twin | LL-19, first step of LL-18 | S | prerequisite of #2572 and of D2 |
| D2 | Port read-only walkers onto the fold, one file per PR, one walker per commit | LL-18, LL-17, LL-20; SCH-6, SCH-5; CS-13; CM-19; TS-9 | M each | five PRs; each walker keeps the golden that pins its policy |
| D3 | #2572's rewriters, with the sites this audit adds | SCH-7, RW-18, TS-10 | M | existing issue; comment drafted |
| D4 | `Indexing` owns index symbols, canonical terms, substitution and the integer range of an affine form | LL-22, RW-6, RW-7 | M | keep `subst_step`'s `Sub_axis` arm as is |
| D5 | The two verbatim #2573 copies move to `Low_level`; `index_total` waits | part of SCH-4 | S | SCH-4's five divergence points need a decision |
| D6 | `Low_level.hermetic_copy` | SCH-11, AT-12 | S | after A4 |
| D7 | One launch-guard strip; per-kernel analyses computed once | CS-15, CS-19, part of LL-24 | S | oracle `@metal-codegen`, hardware reduce tests |
| D8 | Small restatements, one PR per module | LL-24; SCH-8..10, SCH-12..15; CS-16, CS-17; AT-15..18; CM-4..7, CM-13; RW-4, RW-5, RW-12; FND-9..14; TNS-12, TNS-13, TNS-18; LIB-9..11; CTX-9, CTX-11, CTX-13, CTX-24; ROW-3, ROW-11, ROW-13; SHP-6 | S each | about ten PRs; fingerprint and tag text must stay byte-identical where the sections say so |
| D9 | Ranking score: one `rates` record, one `counts` record, one assembler | CM-1, CM-2, AT-11 | M | the cost-model and tuner halves of one change |
| D10 | Operator set of the ppx pinned to `Make_DSL.O` | TNS-9 | S | #2171 already pins part |

### Phase E: interfaces stated once (oracle `@check`, `dead_export_scan`, `codegen_text_inventory`)

| # | PR | findings | size | notes |
|---|---|---|---|---|
| E1 | `c_syntax_intf.ml` holds the config signature, vocabulary and census types | CS-1 | M | about 900 lines removed |
| E2 | `autotune.mli` includes `Sketch_families`' signature | AT-23 | M | about 670 lines removed; `resource_fault_inventory_scan` parses `autotune.mli` |
| E3 | `autotune_types.ml` states the report and policy types and `Driver` once | AT-24, AT-25 | M | |
| E4 | `low_level`: type docs stated in the `.mli` only | LL-4 | M | or with G1, when the core module owns the types |
| E5 | `tnode.mli` with a private record; `ndarray.mli`; `cuda_like_config.mli`; `verdict.mli` | FND-15, FND-16, BE-27, TS-11 | S-M each | four PRs |
| E6 | Doc de-duplication in `affine`, `interval`, `schedule_cache`, `schedule` | RW-13, CM-11, SCH-16 | S | comment-only |

### Phase F: explicit stages where the change is mechanical

| # | PR | findings | size | notes |
|---|---|---|---|---|
| F1 | `Low_level.to_doc` is pure; `optimize` annotates `debug` in a named stage | LL-26 | S | settles LL-D2 either way |
| F2 | `instantiate_computations` returns the node to pin; `inline_computation` applies it | LL-7 | S | one provenance-tag minter moves in its golden |
| F3 | `validate_parallel` returns violations; the classified wrapper stops catching every `Invalid_argument`; `.mli` contract corrected | LL-27, LL-29 | S | |
| F4 | `Assignments.to_low_level` exposes alias marking as a stage; the composed form stays | RW-3 | S | 55 test call sites keep the wrapper |
| F5 | `C_syntax`: one explicit scope census | CS-14 | M | |
| F6 | Tuner: `tune` and `tune_deferred` order one search result; side channels become verdicts | AT-6, AT-21 | M | |
| F7 | `Context.run` without the `?timing` skip | CTX-10 | S | touches `Autotune.Driver.run` |
| F8 | `fission_segmented`: derive and replay entry points | SCH-22 | M | |
| F9 | Row-constraint substitution returns its reapply signal | ROW-4 | M | after A3 (ROW-D2) |

### Phase G: hoist, decompose, then split, one module family at a time

Within a family the order is fixed: hoists (move-only inside the file), then one oversized
definition per PR, then the file split with its scans. Families are independent of each other
except where noted; the suggested family order puts the modules with the least churn first.

| # | PR | findings | size | notes |
|---|---|---|---|---|
| G1 | `c_syntax.ml`: hoist the functor-independent definitions above the functor | CS-4, CS-18 | M | no scan changes |
| G2 | `c_syntax.ml`: cut the `pp_ll` knot; name the large arms | CS-7, CS-8 | L | two PRs; oracle: every codegen text golden (`runtest-codegen_text_inventory` lists them) on cc and Metal, then the boxes |
| G3 | `c_syntax.ml`: `compile_proc_units` as thirteen named steps; one census bracket; logging variant | CS-9, CS-2, CS-12 | M | three PRs |
| G4 | `c_syntax.ml`: move identifier hygiene, probes, vector spelling, Grid analysis to their own files | CS-3, CS-5, CS-6 | M | re-points `codegen_stage_modules`, `codegen_text_inventory`, the `ir` module list |
| G5 | `low_level.ml`: pre-moves; interval analysis above the inliner | LL-2, LL-3 | S, M | removes two injected callbacks |
| G6 | `low_level.ml`: decompose `virtual_llc`, `instantiate_computations`, `decide_placements`, `simplify_llc`'s second walk, and the smaller lifts | LL-5, LL-8, LL-11, LL-9, LL-14, LL-15, LL-16, LL-25 | L, M, M, S... | one definition per PR; `provenance_tag_inventory` pins where rejection codes are minted |
| G7 | `serialize_workgroup_barriers` as five steps in a render-tier module | LL-13 | M | one caller (`c_syntax.ml:11012`); settle LL-D1 in the same PR or before |
| G8 | `low_level.ml`: the layered split behind the `Low_level` facade | LL-1 | L | several move-only PRs in table order; scans of section 3.8 |
| G9 | `schedule.ml`: Stage and Privatize refuse in a plan before they mint | SCH-3 | M-L | check emitted tile ids in codegen goldens; gives #1463 a side-effect-free entry |
| G10 | `schedule.ml`: per-transform lifts | SCH-25..30, SCH-32..35 | S each | |
| G11 | `schedule.ml`: split behind the `Schedule` facade, second half first | SCH-1, SCH-2 | L | `schedule_refusal_scan` triples, `render_decline_inventory` |
| G12 | Tuner: hoist driver-free bodies out of `Make`; build the report in one function | AT-2, AT-3 | M, S | |
| G13 | Tuner: stage `tune_in_stream_scope` (settings, instrumentation and base records; then the search over `search_env` / `search_state`) | AT-4, AT-5 | M, L | at least four PRs, in the order of the section's nine steps |
| G14 | Tuner: `calibrate_and_time_from` in four stages; family trees per pipeline; typed exclusion tags | AT-8, AT-9, AT-19, AT-28 | M, L, M, M | leaf order pinned by `sketch_family_tree`, `conv_family_tree` |
| G15 | Tuner: move the timing instrument and the driver-free groups into included modules; split `sketch_families.ml` | AT-1, AT-7, AT-10 | L, L, M | `limits_field_classes` constrains the ranking readers' move |
| G16 | `cost_model.ml`: passengers out; census walk state | CM-3, CM-8, CM-16, CM-17 | S-M | move fork/join work only with a decision on CM-10 |
| G17 | `assignments.ml`: `to_low_level` as named stages | RW-1 | M | draws #852's cut |
| G18 | Rewrite tier: Winograd on `Lowered_nests`; the member kit; `online_softmax.ml` in three files | RW-8, RW-9, RW-10 | S, M, M | |
| G19 | Solver: named arm bodies and hoists, one definition per PR | ROW-5, ROW-6, ROW-7, ROW-8, ROW-9, ROW-2, ROW-15, SHP-1, SHP-3, SHP-7, SHP-9 | M each | oracle: the ~130 direct `Row.solve_inequalities` tests, shape goldens; keep emission order |
| G20 | Solver: projection inference in `row_proj.ml`; spec-only refusals and pure helpers out of `shape.ml` | ROW-1, SHP-4, SHP-5 | M, M, S | no scan change for ROW-1 if `capture_globals` stays in `row.ml` |
| G21 | `ppx_cd` / `ppx_op`: one recognizer per surface form, shared with `%op` | TNS-4, TNS-5, TNS-6, TNS-7, TNS-8 | M each | oracle is byte-exact: `tools/ppx-output-diff.sh BASE HEAD` empty, `test/ppx/*_expected.ml` unchanged |
| G22 | `tensor.ml`: checkpoint and rewind contiguous; `Tensor.op` cuts; `to_dag` as plan, read, render | TNS-1, TNS-14, TNS-15 | S, M, M | |
| G23 | `lib/train.ml`: placement tuning to its own module, `Train` re-exports | LIB-1, LIB-2 | M, S | final home is #852's |
| G24 | Foundation: `utils.ml` along its initialisation order; ndarray printing | FND-1, FND-4, FND-5, FND-6, FND-8, then FND-3, FND-7, FND-13 after #2570 | M | extend the eager-key generator in the same PR |
| G25 | Lifting tier: device description out of `backend_intf.ml`; planners out of `Raise_backend` | CTX-1, CTX-8, CTX-12, CTX-18, CTX-20 | M | safe before #852 under every layout |
| G26 | cc and Metal backends: `c_compile_and_load` in seven steps; probes record; bridges; splits | BE-17, BE-18, BE-9..11, BE-13, BE-19, BE-20, BE-22 | S-M each | cc and Metal oracles only |

### Phase H: CUDA/HIP sharing (oracle needs rog and minix or tuf)

| # | PR | findings | size | notes |
|---|---|---|---|---|
| H1 | Device-free pieces out of the gated files; shared wrappers and one rejection report | BE-7, BE-8, BE-12, BE-14, BE-16, BE-24 | S each | largely testable on cc once moved |
| H2 | One builtin table parameterised by the vendor prefix | BE-6 | M | about 550 lines; preserve entry order; coordinate with #2618 |
| H3 | `Cuda_like_driver.S`, then the shared slab, graph capture, marshalling and transfers | BE-1, BE-2, BE-3, BE-5 | S, M, M, M | piecewise functors, each testable on cc with a fake driver; not one `Cuda_like_backend.Make` |
| H4 | One cached batch-compile helper for the four backends; `Compile_driver.drive` retired | BE-4 | M | behaviour-preserving only with the listed drift kept as parameters (BE-D1, BE-D2) |

### Phase T: test support and tools (independent track, any time)

| # | PR | findings | size |
|---|---|---|---|
| T1 | `Ocaml_source` helper module; driver scratch-tree plumbing | TS-2, TS-3, TS-6, TS-7, TS-8 | S-M |
| T2 | `verdict_scan.ml` as five modules behind a facade; `Generated_c`, `Asm_census` split out | TS-1, TS-12 | L, M |
| T3 | Embedded Perl and Python programs live in files and are compiled by the scans | TL-2, then TL-3, TL-4 | M |
| T4 | Legacy lock (#966), `remote-verify.sh`, vocabulary pins, fake-dune prelude, locale audit | TL-13, TL-14, TL-5, TL-7, TL-8 | S each |
| T5 | `test-run.sh` arms as sourced siblings; the two single-file harnesses split into members | TL-10, TL-11 | M |

### If only ten PRs are done

In this order: A1; A3; B6; D1; E1; E2; F1 with F4 (printing stops writing state); G5 (interval
analysis below the inliner); G9 (Stage and Privatize plan before they mint); G12. They are small or
medium, independent of every pending design decision, and each removes a way for the next change
to go wrong.

## 7. What waits for a decision

### 7.1 Lands with #852 (the re-layering move)

The audit changes the plan for #852 in three ways (section "The lifting tier", and the drafted
comment in section 8):

- The cluster is still closed from below (outside `assignments.ml`, `ir` code names `Assignments`
  at `backend_intf.ml:2459` and `lowering_reuse.ml:8` only), but the issue's touch-list is about
  ten times too small: `Ir.Assignments` has 830 references in 289 files, `arrayjit.context` is on
  614 dune lines, and the 17 instantiated `Autotune.Make` members that leave arrayjit with
  `Context_driver` have 592 references in 158 test files (CTX-4, CTX-5).
- A design proposal (CTX-2): make compile explicit stages (`lower`, `compile_lowered`, `link`).
  `Raise_backend.compile` reads its comp in two short spans; with the stages, `module type Backend`
  names neither `Assignments` nor `Lowering_reuse`, `backends.ml` can stay whole in arrayjit, and
  the move shrinks to `assignments.ml`, `context.ml`, `memory_budget.ml` and under 100 lines of
  glue. It also removes the raising-transform trick the tuner uses to stop after lowering (AT-20).
- `Assignments.to_low_level` is where the cut falls inside one function: 478 of its 1,237 lines
  build loop nests from projections with no Assignments type in any signature and stay in arrayjit
  (RW-1 is the class (a) preparation, RW-2 the decision).

Also gated on #852: CTX-3, CTX-6, CTX-19, RW-2, CM-18, LL-32, LIB-5, BE-31, and the final home of
LIB-1. Before the move, land CTX-1 and the small in-place items; none may be open during it.

### 7.2 Feeds #1000 (the pipeline cannot loop)

#1000 is a design question; the audit's contribution is the inventory of places where one phase
already does another's work or predicts it, listed in section 3.6: LL-6, LL-10, LL-12, LL-21,
SCH-17..21, CS-21, RW-11, CM-10, LIB-3, and the placement of the one-hot rewrite (LL-1's table).
The class (a) decompositions in phase G put the stage boundaries in place without deciding
anything: after LL-9, LL-11, SCH-3, RW-1 and AT-5 each of those functions is a sequence of named
stages, which is the form a looping or revisable pipeline has to start from.

### 7.3 Feeds #1463 (legality in several places)

- Applicability is not duplicated: each transform's typed `refuse` owns it and every probe runs
  the transform on a hermetic copy. The problems are hidden applications (`op_legality` applies
  ops up to three times, SCH-23) and sites the issue does not name: the default annotator's own
  access collector and race driver (SCH-24), `grid_serial_reason` and the register-tile
  preconditions mirrored in `sketch_families.ml` (CS-20), render-time `invalid_arg` in
  `cuda_like_config.ml` (BE-30), and the coverage rule written twice (LL-23).
- Thirteen schedule-reachable refusals in `try_warp_reduce` are untyped (CS-20).
- `legality_crosscheck` and the procedural twins it keeps (AT-34, FND-22), and
  `Schedule_outcome.cause`'s stringly `stage` (CM-15), belong to the same decision.
- SCH-3 (class (a)) gives the oracle a side-effect-free entry: a plan that refuses before any
  tile is minted. Comments for #1463 are drafted in section 8 (schedule side and render side).

### 7.4 Own decisions (none of the three)

| question | findings |
|---|---|
| One failure shape for a user's configuration mistake | FND-17, AT-D2, BE-29, CTX-21, TNS-20, CS-D1 |
| Which numeric bounds stay (section 3.11) | ROW-18, SCH-36, SCH-37, RW-D1, CM-D1 |
| Explicit solver stages: the Stage 7 re-run; registration effects in `get_inequalities` | ROW-10, SHP-2 |
| Solver rules with two disagreeing copies | ROW-12, ROW-14, ROW-19 |
| `index_total` versus `index_comparisons_total`, point by point | SCH-4 (#2573) |
| The compile unit separate from the dialect in `C_syntax` | CS-10 |
| Is `Staged_compilation` a supported extension point | LL-37 |
| A test-seam signature for the interfaces (what #1833 asks for) | LL-39, AT-14, AT-22 |
| Default-off or unexercised paths: staffed singles, four untested keys | AT-33 (#1138, #1698), FND-20 |
| Cache versioning per backend family | CM-14 |
| Should Metal's syntax config live in `ir` for host tests | BE-21 |
| The execution ledger's grouping (with #1742) | CTX-7 |
| Printing as its own module in `tensor/`; `exp2`; block API questions | TNS-2, TNS-10, LIB-12, LIB-13 |
| Process-lifetime config keys in `schedule.ml` | SCH-38 |
| Test infrastructure: computed refusal rows, one value model for gate readers, porting `affected` to OCaml, generated leg registries, legacy readers | TS-4, TS-5 (#1426), TL-1, TL-6, TL-15, TS-14 |

## 8. Draft issues (not filed)

Nothing below has been filed. The drafts are grouped by section and were written against the
checked sections, each after a search of the open issues on `ahrefs/ocannl`. Existing issues get a
drafted comment instead of a new issue: #2572 (census, two prerequisites, added sites), #2573 (the
copies have diverged), #1463 (schedule side and render side), #852 (measured touch-list and the
staging proposal), #818 (re-counted arms). Other existing issues that findings belong to and that
need no new text: #1833 (census of `.mli` exports: the "nobody" and test-only lists of the
`low_level`, `schedule`, `c_syntax` and autotune sections are its baseline), #911, #1426, #966,
#2570, #2171, #1138 and #1698, #2138, #1742.

Filing all of these at once would recreate the backlog the arc is meant to shrink. The drafts I
would file first, because a PR of section 6 needs them as its record, are:

1. `At.( .@[]<- )` writes the gradient instead of the value (TNS-D1): a bug report.
2. The solver questions ROW-D1, ROW-D2, ROW-D5, ROW-D6, ROW-D7 (five short issues, or one
   umbrella): they gate the solver refactoring.
3. Read-only walkers over `Low_level.t` share one fold (LL-18, with the comment on #2572).
4. `Indexing` owns the integer range of an affine index and symbol substitution into it.
5. C_syntax's config signature and types are stated once (CS-1), and `autotune.mli` states each
   signature and each type once (AT-23, AT-24).
6. No `low_level.ml` function writes state its caller did not ask for (LL-26, LL-7, LL-27).
7. The interval analysis sits below the virtualizer (LL-3), and `low_level.ml` is a set of layered
   modules behind the `Low_level` facade (LL-1).
8. Schedule's Stage and Privatize refuse in a plan before they mint anything (SCH-3), and
   `schedule.ml` is split into modules behind a `Schedule` facade.
9. `Autotune.Make` contains only the code that calls the driver (AT-2), and `tune_in_stream_scope`
   is a sequence of staged functions over explicit records (AT-3..AT-5).
10. The `pp_ll` recursion holds only `pp_ll`, `body_doc`, `pp_scalar` and `debug_float` (CS-7).
11. `Assignments.to_low_level` is a sequence of named stages, and alias marking is a stage callers
    invoke (RW-1, RW-3).
12. CUDA and HIP share their driver runtime through small functors, and their builtins come from
    one table (BE-1..BE-6).
13. The comments for #852, #1463, #2573, #2572 and #818.

The remaining drafts are a backlog to draw from when their PR comes up. Suggested milestones are
on each draft: v1.3 for compiler architecture, v1.3.1 for follow-ups, `process` for tests and
tools.

### Drafts: low_level

#### COMMENT for #2572 (not a new issue): census and two prerequisites
- Findings: LL-19 (sites also in LL-18, LL-21)
- Class: (a) S for the prerequisites
- Suggested milestone: v1.3 (compiler architecture)

Audit census of `arrayjit/lib/low_level.ml` at c240f2fd8 (script: a match counts as a traversal
when its arms include `Seq`, `For_loop` and `Set`/`If`, or `Binop`, `Unop` and a leaf): 179
traversal-shaped matches, 93 over `t` (71 exhaustive -- the number above) and 86 over `scalar_t`;
27 end in a wildcard. By kind:
- rewriters: 33 besides `map_stmt_children`/`map_scalar_children`. Pure structural rewriters this
  issue can migrate whole: `instantiate_computations.loop_scalar` 4591, `replay_free_locals`
  `elide_proc` 4787, `retract_proc`/`retract_scalar` 6296-6331, `substitute_float`/`_proc`
  6729-6780, `simplify_llc.round_proc` 8395, CSE outer `loop_proc` 8576,
  `replace_local_scope_in_scalar` 8669, `guard_annotated_extents.walk` 10290,
  `hoist_cross_statement_cse.loop_proc` 10450, `fuse_tile_fallback.go` 12379,
  `seed_first_write.map_reads` 12524, `rewrite_one_hot_reductions` 12885/12921,
  `hosted_constant_inits_to_link_time` 14508, `widen_narrow_scatters.replace_site` 15384,
  `canonicalize_sub_accumulations` 16587, `serialize_workgroup_barriers` step 1 17401. Three of
  them end in a wildcard (10461, 12386, 12542) and so never descend some bodies today.
- read-only predicates and folds: 123 (out of scope here; proposed separately as a fold twin).
- precision-aware walks: 21 (need slot precision; not a plain map).

Two prerequisites this issue does not state:
1. Evaluation order. The helpers build children inside constructor arguments (low_level.ml:645,
   655-659, 684-686), so an effectful `~stmt`/`~scalar` callback sees them in OCaml's unspecified
   order. Rewriters that mint symbols or scopes need left to right:
   `instantiate_computations.loop_scalar` spells it out with `let`s (4619, "freshen nested scopes
   left to right"). Bind each child with `let` in the helpers before migrating any effectful
   rewriter, or the migration changes minted ids and with them codegen goldens.
2. Export. Neither helper is in low_level.mli (only `map_indices`, mli:446); the schedule.ml half
   and a moved `serialize_workgroup_barriers` need them.

Done when (for the prerequisites): helpers sequence children; both exported; `dune build @check`
and the `virtual_*`, `cc_workgroup_shared_staging` and `codegen_text_inventory` routes unchanged.

#### low_level.ml is a set of layered modules behind the Low_level facade
- Findings: LL-1, LL-2
- Class: (a) L
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`arrayjit/lib/low_level.ml` is 18,357 lines holding about twenty subsystems end to end: IR core,
canonical render, analysis, inlining (2802-6728), interval analysis (6729-7422), simplification,
CSE, `Scope_order`, validation gates (9339-10113, 14533-14805, 16104-16556), hardware-axis
analyses, accumulation recognizers, `validate_parallel`, the one-hot rewrite (two halves 1,830
lines apart), zero elision, placement decision, narrow-float passes, the optimizer spine,
printers, fragment recognizers and `serialize_workgroup_barriers`. Every edit is cross-cutting to
`tools/test-run.sh affected`.

##### Proposed change
Move-only. Pre-moves (one commit): scope purity (9340-9485) ahead of CSE (10407 uses it);
`scalar_reads_scope`/`code_reads_scope` (10625-10654) and `scalar_touches_tn`/`code_touches_tn`
(10918-10954) into analysis; loop builders (15259-15275, 17085-17221) and printers (16643-17076)
ahead of the interval group; strays to their users (`is_cap_provenance` 13-43, `unroll_pow` 4941,
`fused_accumulation` 12358). Then cut the rows of the audit's seams table into files in that
order; `low_level.ml` keeps the spine and `include`s the rest, `low_level.mli` is unchanged.

##### Done when
- No `Low_level.x` call site changes; `dune build @check` passes at every commit.
- Path-keyed checks re-pointed and green: `provenance_tag_inventory.ml:57-58` (phases name
  `check_and_store_virtual` and `instantiate_computations` by file) and its golden,
  `provenance_tag_scan_cases.ml`, `ll_test_ratchet.ml:54`, `ll_test_scan_cases.ml`,
  `label_dispatch_scan.ml:148`, `virtual_rejection_boundary.ml`, `env_var_deps.expected:40`.
- `dead_export_scan` passes for the new mli-less modules (exemptions or .mli files).
- No other golden changes.

##### Notes
- Every file with `%diagn`/`%track` bindings (3064, 4678, 15761, 17078) needs the ppx_minidebug
  header (lines 6-11); `OCANNL_LOG_LEVEL_LOW_LEVEL` becomes several files.
- Raises of one `let exception Non_virtual` must stay nested in their function:
  `provenance_tag_inventory` refuses a code minted in two functions.
- Module-level state moves with its group: `virtualize_settings` (1231), the scatter memo and its
  `Tn` hook (15283-15291), `recompute_pricer` (15690, set by cost_model.ml:2484).
- Fragment recognizers (17222-17366) must stay below Cost_model (cost_model.ml:2235, 2251).

#### The interval analysis sits below the virtualizer, which calls it directly
- Findings: LL-3, LL-20
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`virtual_llc` (low_level.ml:5014-5015) and `check_and_store_virtual` (3065) take `~elide_stored`
and `~decide_where` only because `elide_unevaluated_operands` (7381) and `where_condition_decided`
(7316) are defined after them (comments at 2650, 5010). Every call passes the same two values
(15599-15600, 15803-15804, 15852); no test passes another. Three walkers elide never-evaluated
operands around `walk_scalar_operands ~decided`: `elide_scalar`/`elide_proc` (4776-4798),
`live_view` (7328-7379), `elide_unevaluated_operands` (7381-7422).

##### Proposed change
Move 6729-7422 (it uses nothing defined after 1150) to just after `walk_scalar_operands` (1148),
delete the two parameters and call the functions; keep the inner `~decide_where` where a caller
passes an opaque-filtered variant (5394). Fold the three eliding walkers into one taking
`~extend` and `~decided`.

##### Done when
- Neither parameter exists; the two "defined below" comments are gone.
- `stored_template_elision`, `capture_pass_side_effects`, `virtual_*`, `lineage_*`,
  `simplify_if_narrowing` unchanged.

#### Read-only walkers over Low_level.t share one fold
- Findings: LL-18, LL-17
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
#2572 moves rewriters onto `map_stmt_children`/`map_scalar_children`; read-only walks have no
counterpart (`Access_fold` is policy-laden, `fold_statement_positions` skips expressions).
low_level.ml holds about 60 hand-written read-only walkers, ~1,000 lines of skeleton:
`scan_loop_violation`'s five traversals (16147-16234, 16335), seven statement-position walks
that are `fold_statement_positions` by hand (10145, 10170, 10290, 11869, 12114, 12224, 13351),
seven partial template-setter walks that disagree on scans and dead loops (3834, 3957, 3973,
4024, 4040, 4127, 4958), `input_scope_ids` 6499, `has_staged_compilation` 16108, and more.
Two are verified duplicates: `scalar_touches_tn`/`code_touches_tn` (10922-10954) =
`scalar_mentions ~merge:false`/`proc_mentions` (3770-3799), and `touched_tns_in_order`
(10961-11018) = the key order of `first_access_positions` (13405).

##### Proposed change
Delete the two duplicates. Add `fold_stmt_children`/`fold_scalar_children` (or `iter_`) beside
the maps (641-686), exhaustive on both types and evaluating left to right; port walks whose arms
are pure descent; port statement-position walks onto `fold_statement_positions`.

##### Done when
- The listed walks use the shared folds; `dune build @check` proves exhaustiveness in one place.
- `codegen_text_inventory` text routes (kernel parameter order comes from
  `touched_tns_in_order`), `accum_width`, `build_order_programs`, `access_fold`, the validator
  negative tests: unchanged.

##### Notes
Keep exhaustive hand matches where a new constructor must force a decision:
`scope_purity_violation_gen`, the `unguarded_read_violation` walk, `lane_bounds_violation`.
Precision-aware walks (21) need slot precision and stay out (#1000).

#### serialize_workgroup_barriers is five staged functions in a render-tier module
- Findings: LL-13, part of LL-31; LL-D1 to confirm first
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`Low_level.serialize_workgroup_barriers` (low_level.ml:17384, 975 lines, ~35 local closures) has
one caller (c_syntax.ml:11012), takes three callbacks from that caller's tier, and runs five
forward-only steps: fragment bracketing 17392-17435, slot allocation 17470-17494, hardware-loop
elimination 17514-17612, per-thread replication 17625-17993, barrier fission 17994-18341. Only
`fragment_scope_tiles` and `cell_reduce_loops` cross steps. It re-implements
`Schedule.rename_index`/`subst_axis_index` (schedule.ml:164, 173) at 17518, 17753, 18058, 18093
because it sits below them, and copies the launch-guard strip (17438 = 11875 =
c_syntax.ml:9654). Four capability refusals are bare `invalid_arg` (17647, 17764, 18106, 18303).

##### Proposed change
Top-level step functions over a `slots` record and a replication-result record; move them to a
module between Schedule and C_syntax; use the Schedule index helpers; one exported
`strip_launch_guard`; type the refusals as `Schedule_outcome.Cause_at (Backend_codegen,
Unsupported ...)`; state the `barrier_split` invariant (head / wrapped phases / tail) once.

##### Done when
- `@test/operations/runtest-cc_workgroup_shared_staging` and the cc legs listed in
  docs/agent-notes/scheduling-and-autotune.md unchanged.

##### Notes
- Needs `map_stmt_children`, `map_scalar_children`, `direct_read`, `hardware_depth`,
  `slot_max_extent`, `warp_reduce_cell_statement` exported.
- The local `scalar_mentions_symbol` (18028-18041) skips `Local_scope` bodies and merge-buffer
  indices, yet decides whether a sync-bearing `If` is hoisted (18132). Confirm with a cc test
  whose guard reads the loop index inside a scope body before replacing it with the file-level
  one (1753); the replacement is strictly more conservative.

#### No low_level.ml function writes state its caller did not ask for
- Findings: LL-26, LL-7, LL-27; LL-D2 to confirm
- Class: (a) S
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
- `to_doc` writes the `debug` field of `Set`/`Set_dynamic`/`Set_from_vec` (low_level.ml:16995,
  17008, 17024), the only writer of the text routine logs print (c_syntax.ml:7521); `optimize`
  calls it only when an `.ll` callback exists (17081-17083), i.e. under
  `output_debug_files_in_build_directory` (utils.ml:3583).
- `instantiate_computations` commits its lane-extract counter `Never_virtual` (3932); four of five
  callers pass a copied or empty table to escape it (4827, 13499, 15589, 15655).
- `validate_parallel_classified` (12285-12292) re-raises ANY `Invalid_argument` from beneath
  `validate_parallel` as `Illegal_schedule`, including Base `_exn` failures (`List.zip_exn`
  12030), so an internal bug reads as a declinable schedule.

##### Proposed change
A pure `to_doc` plus an explicit `annotate_debug_text` stage in `optimize` under the same
condition; `instantiate_computations` returns the node to pin and `inline_computation` applies it;
a `parallel_violation : ... -> string option` beside its siblings, with `validate_parallel` its
raising wrapper. Fix the mli contract of `validate_parallel` (mli:1466-1481: the slot cap is
`Workgroup` only, 12095; `fork_join` exempts all coverage checks, 12223).

##### Done when
- `.ll` goldens, routine-logging goldens, `test_uniform_virtual_lane`,
  `virtual_rejection_boundary`, `cost_model_template`, validate_parallel tests unchanged;
  `provenance_tag_inventory` golden re-promoted for the moved minter of `146:lane-extract-counter`.

##### Notes
Confirm first whether, with `debug_log_from_routines=true` and debug files off, log source lines
are empty today (lowering creates `debug = ""`, assignments.ml:778, 1597). Whether logging should
always annotate is a separate decision.

### Drafts: schedule

#### Schedule's Stage and Privatize refuse in a plan before they mint anything
- Findings: SCH-3, SCH-D3
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem

`Schedule.apply_stage` (arrayjit/lib/schedule.ml:1664, 1,064 lines) and `apply_privatize` (2843,
962 lines) each run field checks, access selection, index-vector decomposition, legality, tile
minting and nest construction in one closure. Privatize already only reads before its mint
(3627); Stage mints its tile at 2139-2148 and can still refuse at 2421 (slot coverage) and
2637-2663 (pipeline rotor), although the scope precheck states "before any tile is minted"
(2016). Tensorize's contraction does the same: mint at 4438/4445, refusals at 4472 and 4482. A
refused op applied without a hermetic copy leaves the tile in the caller's placements and traced
store and consumes a tile id. `~hoisted` selects between two disjoint bodies of `apply_stage`
(1844-1996 vs 1998-2727).

##### Proposed change

- `stage_plan` and `privatize_plan` return a record (staged index vector, loop stack, scope,
  decomposition, tile axes, extent, precision, anchor) or refuse; nothing in them mints.
- `stage_hoisted plan`, `stage_in_kernel plan` and `privatize_rewrite plan` mint and build.
- Move Stage's slot-coverage and rotor checks, and the contraction's rank and `add_symbol` checks,
  above their mints.

##### Done when

- No `Tn.create`, `Placements.update` or `get_node` in schedule.ml precedes a `refuse` on the same
  path (checked by reading; list the mint sites in the PR).
- `stage_*`, `privatize_*`, `schedule_refusal_classification`, `privatize_census`,
  `@metal-codegen` and the codegen_text_inventory routes pass; the PR states which refusal a
  doubly-illegal candidate now reports.

##### Notes

`Indexing.get_symbol ()` and `fresh_tile_id ()` call order numbers emitted names
(schedule.ml:79, 305, 370). A refusal moved above its mint stops consuming a tile id, which shifts
later tile ids in the same process: check every golden that prints tile names. Gives #1463 a
side-effect-free legality entry.

#### schedule.ml's read-only IR walks use Low_level.Access_fold
- Findings: SCH-6
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem

`Low_level.Access_fold` (low_level.ml:302, exported at low_level.mli:335) is the shared ordered
analysis fold, used by autotune, cost_model and schedule_cache; schedule.ml uses it zero times.
It hand-writes 22 read-only walks over `Low_level.t`/`scalar_t` with the same scalar recursion:
397, 1381, 1608, 2854-2910, 2971-3037, 3088-3123, 3880-3905, 3975-4020, 4340-4363, 4880-4911,
6142-6171, 6327-6342, 6550-6589, 6626-6670, 6907-6912, 7035-7057, 7368-7432, 7471-7489,
9258-9316, 9549-9605, 9690-9699, 10901-10907. Four of them answer "which nodes does this code read
or write" with different opacity rules (`written_nodes` 1608, `accesses_outside` 6620,
`summarize_stmt` 9252, `code_footprint` 9545).

##### Proposed change

Port each walk to `Access_fold.fold` with hooks, stating its descent policy explicitly (enter
`Tile_mma` fallbacks or not, scope bodies or not, dead loops). Leave `find_loops_env` (229): its
reach must equal `rewrite_loop`'s (210-228). Companion of #2572, which covers the rewriters; the
low_level.ml walkers of the same family can land in the same PR.

##### Done when

- The listed sites are `Access_fold` clients or are listed in the PR with the reason they are not.
- `fission_*`, `gpu_*`, `cpu_*`, `schedule_*` and the op-legality tests in test/operations pass
  unchanged; no golden is re-promoted.

##### Notes

The walks differ on exactly the policy points above; a port that picks the fold's default policy
changes behaviour silently. `Fuse_epilogue`'s `mentions_tn` (4889-4911) skips `If` conditions,
which may be a defect (separate question issue): port it only after that is answered.

#### schedule.ml is split into modules behind a `Schedule` facade
- Findings: SCH-1, SCH-2
- Class: (a) L
- Suggested milestone: v1.3 (compiler architecture)

##### Problem

arrayjit/lib/schedule.ml is 11,111 lines and one module by accretion. Lines 6403-11111 are a
top-to-bottom DAG of sections; the parallel-chain analysis (7293-8091) uses nothing from the
transforms but `accesses_by_node` (6424), and launch geometry plus the hardware gate (8093-8236,
10891-11111) use nothing from schedule.ml at all. Tensorize's two halves sit 3,450 lines apart
(478-837, 4294-4770).

##### Proposed change

Move-only, `Schedule` re-exporting by `include`: `schedule_core` (1-476, 1308-1363, 1447-1496,
1590-1662, application record 2770-2841, holding the one `fresh_tile_id` counter);
one module per transform (loop ops, Tensorize, Stage, Privatize, Split_reduce, Fuse_epilogue,
Fold_mma); `parallel_chains`; `hardware_gate`; `schedule_legality` (6403-7291, with
`partition_breakpoints` moved beside `partition`); `schedule_presets` (8237-9178 plus
`zero_expansion` 10112-10185); `schedule_fission`. The driver (5972-6401) and wiring
(10735-10889) stay in `Schedule`. Do Stage and Privatize after their plan/execute split.

##### Done when

- `dune build @check`, `@test/operations/scans` and a full `dune runtest` pass; only
  provenance_tag_inventory.expected is re-promoted (file names in site lines).
- `Sched.x` spellings in tests are unchanged.

##### Notes

Re-point: `arrayjit/lib/dune:131`; `schedule_refusal_scan`'s deps and `(file, apply_typed,
refuse)` triples (test/operations/dune:16009-16024; a moved transform otherwise leaves the scan
silently) and the hand-listed comment at :122-127; `render_decline_inventory.ml:70-71`
(`oracle_file = "schedule.ml"`); the `schedule.ml` process-lifetime bullet in
docs/agent-notes/build-and-test.md:8238, parsed by test/support/config_key_scan.ml:1453.
Keep symbol and tile-id minting order unchanged.

#### Comment on #2573 (the copies have diverged; the merge needs a decision per point)
- Findings: SCH-4, SCH-5
- Class: (b) own
- Suggested milestone: v1.3.1

Checked at c240f2fd8. `static_bounds` (schedule.ml:2911-2922) is still the body of
`Low_level.ienv_of_static_indices` (low_level.ml:6838-6855), and `is_guarded_accum_scope` /
`definitely_updates_local` (3328-3352) still match `C_syntax.guarded_accum_scope`
(c_syntax.ml:7130-7159) except for returning `bool` instead of `(id, flag) option`. These two are
mechanical.

`index_total` (3386-3415) is no longer a copy of `Low_level.index_comparisons_total`
(low_level.ml:7044-7076). It differs on five points:
1. bare `Iterator s` is `true` without a range check (3390); Low_level checks `safe_at` of its
   interval;
2. `Affine { symbols = [(1, _)]; offset = 0 }` is `true` (3393);
3. coefficient 1 skips the product check (3399) - equivalent in effect;
4. `Sub_axis` is `true` (3388) where Low_level says `false` - unreachable, the caller skips
   `Sub_axis` (3424);
5. a negated-offset check is added (3418).
Points 1, 2 and 5 change results. Merging needs a decision: does the "rendered with no
arithmetic" argument (comments at 3389-3394) hold for `index_comparisons_total`'s callers too,
and is the negated-offset check missing there?

Same kind, worth taking in the same PR: `touches` in `apply_split_reduce` (3880-3905) is the
exported `Low_level.code_touches_tn` (low_level.ml:10922-10953) arm for arm, already called at
schedule.ml:1398; `loop_iv` (2857-2859) is `Low_level.interval_of_loop_range` (6823);
`eval_index` with its checked-int64 kit and constant evaluators (3449-3585, comment 3493-3497
"mirroring [Low_level.index_comparisons_total]") is the concrete-value twin of `index_total` and
belongs beside it. Oracle: `privatize_guarded_fp8`, `privatize_census`, `split_reduce_*`,
`@policy-invariance`.

#### Comment on #1463 (applicability has one owner; two more sites and one probe divergence)
- Findings: SCH-23, SCH-24, SCH-3, SCH-D2
- Class: (b) #1463
- Suggested milestone: v1.3 (compiler architecture)

Checked at c240f2fd8. There is no `legal` predicate duplicated by `apply`: each transform owns its
applicability through `refuse` (schedule.ml:282), and every "can this op apply?" probe runs the
transform on a hermetic copy (`stage_legality` 6796, `scope_verdict` 7097, `access_legality`
7176/7209/7239, `fold_mma_schedule` 8766, `channel_vectors` 9160). Additions for the note:
- A fourth site: the default annotator (`analyze_parallel_chains` 7712, `nest_hazards` 7617) has
  its own access collector (`scan_accesses` 7350) beside `Low_level.affine_accesses`, and its own
  race driver running `Affine.pair_conflict` over write x access pairs as `loops_independent`
  (6681) does; `crosscheck_scratch_containment` (7934) re-collects the second kind.
- `op_legality` hides applications: `scope_verdict` applies every op once, `access_legality`
  applies Stage, Split_reduce and Coalesce again, `schedule_legality` applies again to advance
  (7282), and its callers apply the chain again (autotune.ml:2862-2868,
  sketch_families.ml:1403-1419). Each probe consumes tile ids and symbols, so the probe count is
  visible in emitted names.
- Divergence: `apply_typed` passes `~static_indices` to `start_application` (6363);
  `schedule_legality` (7269), `probe_opt_op` (6203) and `scope_verdict` (7097) do not, and
  Privatize bounds static symbols from it (2911-2921). A Privatize whose proof needs a static
  range can be judged illegal yet apply. Latent: library callers pass Swap-only chains.
- Side-effect-free entry: Stage and the Tensorize contraction mint before their last refusal
  (2139 vs 2421, 2637-2663; 4438 vs 4472, 4482). The plan/execute split drafted separately makes
  the plan the side-effect-free judgment a backend-parameterised `op_legality` could call.

#### Does Fuse_epilogue's sole-consumer check miss a later read of the target in an If condition?
- Findings: SCH-D1
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem

`apply_fuse_epilogue` refuses when a statement after the tail mentions `target`
(schedule.ml:4934-4937), as its doc requires ("no later statement mentions [target]", 4802). The
check uses the local `mentions_tn`, whose `For_loop { body; _ } | If { body; _ }` arm (4899)
recurses into the body but not the condition, unlike `Low_level.code_touches_tn`. A later `If`
whose condition alone reads `target` is not seen. With `~shared:true`, `target` is then re-placed
into workgroup-shared memory (5533-5535).

##### Proposed change

Confirm first: build an `Ll_test` routine (reduction into `target`, elementwise tail, then an `If`
whose condition reads `target`) and apply `Fuse_epilogue` with `shared` false and true. If it
fuses, count the condition (use `code_touches_tn` plus the merge-buffer read `mentions_tn` adds).

##### Done when

- The case is pinned in test/operations with a `Verdict` claim, refusing or documented as sound.
- `schedule_epilogue_fusion` and `epilogue_fusion_scope_purity` pass.

### Drafts: autotune and sketch families

#### Autotune: the search report is built by one function

- Findings: AT-3
- Class: (a) S
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
The 84-field `Autotune.report` record is written out in full four times in
arrayjit/lib/autotune.ml: `no_search_report` (546-637), `hit_report` (10184-10316),
`partial_report` (10921-11008) and `completed_report` (13240-13334). The last two differ only in
`outcome`, the winner source (`!best_so_far` vs `!best` after the finals) and three counters read
two ways with equal values (`!n_sketch_candidates` vs `List.length sketch_params`, set equal at
11725, 11726, 11866). `hit_report` repeats 57 fields of `no_search_report` verbatim.

##### Proposed change
- One `report_of_state ~winner outcome` used by `partial_report` and `completed_report`; delete
  the mirror refs `n_sketch_candidates`, `n_epilogue_sketch_candidates`,
  `n_split_reduce_candidates` (10796-10799).
- `hit_report` as `{ (census ()) with ... }`, the form 10408 and 10420 already use, or one line
  saying the full literal is deliberate (it makes a new field a compile error there).

##### Done when
- A new `report` field is added at two sites (`no_search_report` and the builder), not four.
- The `test/operations/autotune_*` goldens, `tune_ship_substituted`, `autotune_report_drops` and
  `padded_conv_cache` are unchanged.

#### Autotune: tune_in_stream_scope is a sequence of staged functions over explicit records

- Findings: AT-4, AT-5, AT-17, AT-21
- Class: (a) L
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`Autotune.Make.tune_in_stream_scope` (arrayjit/lib/autotune.ml:8975-13502) is one 4,528-line
definition. Its last match arm (10437) is 3,066 lines and the local closure `search ()`
(11071-13450) 2,380 lines over 84 refs and 10 tables. The phases are sequential and share nothing
but the refs; about 55 prologue bindings are read after line 10450; `try_spec` is shadowed three
times (11236, 11597, 11655) and reports through side channels (`last_attempt` 11089, `in_playoff`
10753).

##### Proposed change
One commit per step, each behaviour-preserving:
1. Move the `form`-only helpers (9901-9920, 9972-9977, 10050-10052, 9203-9207) and the line
   formatting (9175-9187, 9232-9242, 10070-10077) to top level.
2. Records for the prologue: `search_settings` (8983-9062), call instrumentation plus report sink
   (9063-9375), `base` (what 9444-9856 computes). The prologue stages become functor-level
   functions: base compile, timing snapshot, cache identity, lineage refusal and floor probe,
   cache replay, abandonment replay.
3. Records `search_env` and `search_state` (the cells of 10437-11070 and those inside `search ()`).
4. `try_spec` returns a verdict variant; one phase variant replaces `progress_phase` strings and
   `in_playoff`; `sweeper ?seeded_cut ~finals` becomes one parameter; the three layers get names.
5. Lift the phases in order: baseline 10457-10650, attempt machinery 11085-11669, seed enumeration
   11670-11937, finals 11939-12104, sweepers 12105-12529, recombination and playoff 12641-12889,
   rounds 12890-13054, beam finals 13055-13125, cache store 13126-13193, ship 13336-13449. Share
   run-failure settlement (11538-11586, 12027-12049, 10545-10558) while lifting.

##### Done when
- No definition in `Make` exceeds about 400 lines; `tune_in_stream_scope` is a short sequence.
- Unchanged: the 49 `test/operations/autotune_*` tests, `padded_conv_cache`, `flip_abandonment`,
  `placement_store`, `link_delta_parity`, `tune_footprint_default`, the wrapped-driver tests
  (`autotune_nothing_timed`, `hip_scratch_tune_survives`, `metal_hang_declines`,
  `wait_bound_declines`); `dune build @test/operations/scans`; the `@train` members that use
  `Train.tune_placements`, recorded by `tools/owed-run.sh`.

##### Notes
`test/operations/limits_field_classes` builds a name-based call graph over autotune.ml's top-level
bindings, so a hoisted name that collides with another can add an edge: run the scans per commit.
The single-phase dispatch (12530-12640) keeps its shape; #1138 and #1698 own the staffed strategy.

#### Autotune: tune and tune_deferred are two orderings of one search result

- Findings: AT-6
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`tune_in_stream_scope ~defer` (autotune.ml:8975) makes one function both "search, compile, report"
and "search, report, hand back the compile". The flag is read at 9356, 10137, 10318, 13420, 13445
and 13497; 13497-13502 re-spells `finish` (9355-9362) and 13445 makes the report's `outcome`
depend on whether `ship` already ran. `deferred_compiles` (13550) has one reader, a test, while
lib/train.ml:837-842 recounts the same compile through `Context.backend_compiles`.

##### Proposed change
The search returns `(report, ship)`. `tune` compiles then reports (releasing on a failed report);
`tune_deferred` reports then hands back the memoised compile. Either `Train` reads
`deferred_compiles` or the counter goes.

##### Done when
- No `defer` parameter remains; `autotune_replay_fallback`, `tune_ship_substituted`,
  `tune_strict_replay`, `deferred_hit_compiles` and `autotune_concurrent_refusal` are unchanged.

##### Notes
Lands after the staging issue above; before it, the flag's six sites are spread over 4,500 lines.

#### Autotune.Make contains only the code that calls the driver

- Findings: AT-2, AT-16
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
docs/agent-notes/scheduling-and-autotune.md ("The context-driver boundary") says a definition goes
inside `Make` only when it calls `D`. In autotune.ml:7327-8974, 49 lines mention `D.` and about
1,000 of 1,648 lines do not depend on it: `model_selection` (8074-8592; `ctx`/`comp` used only at
8491 and 8527), `model_explain` (8695-8911; one driver call at 8705), the transform construction
in `compile_candidate_gated` (7604-7784), and the `form`-only helpers (7490-7524, 7856-7867,
8596-8602). The functor also holds duplicates: `release_quietly` 8022 and 9298 (identical),
`report_or_release` 8028 and 9307, the untuned-default policy at 8036-8057, 9388-9431 and
11037-11069, four copies of the prelude match at 7666-7691, and `model_explain` re-deriving
`model_selection`'s incumbent and searched program (8782-8806 vs 8228-8254).

##### Proposed change
Move the driver-free bodies to top level; `Make` keeps the wrappers that obtain a lowering and
call `D.compile_outcome`. Pass the placement pre-search its two driver calls as closures. Share
one `selection_frame` between selection and explanation; delete the inner `release_quietly`; let
`compile_advisory` return an outcome so 9388-9431 can call it.

##### Done when
- The agent note's boundary check still passes and `Make`'s functor-level part is under about 700
  lines.
- Unchanged: `cost_model_selection`, `model_default_fallback`, `model_default_placements`,
  `model_seeded_anchor`, `model_load_tiebreak`, `placement_search_parity`, `autotune_smoke`,
  `autotune_fission_sketch`, `autotune_lowering_reuse`; `dune build @test/operations/scans`.

##### Notes
`limits_field_classes` roots its reach at `model_default`, `model_explain` and `tune` by name
(limits_field_classes.ml:1484-1505); `test/support/kernel_exec_scan.ml:170-201` lists
`Autotune.Make.<fn>` names.

#### Autotune: the driver-free layers of autotune.ml live in included modules

- Findings: AT-1, AT-7
- Class: (a) L
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
autotune.ml:1-7221 is about ten self-contained layers in dependency order with no cross-group
`let rec`. Lines 878-2496 (window policy, queued-depth fits, timing-call records, the calibration)
with the timing types (83-108, 234-312), the diagnostic streams (110-232) and `Seam` (1474-1639)
reference no IR module at all. The action menu (4895-5238) depends only on `LL`, `SC`, `Sched`,
`Idx`.

##### Proposed change
Move-only, following the `include Sketch_families` precedent (autotune.ml:8, same dune library),
one commit each: (1) `autotune_timing.ml`; (2) the action menu; (3) calibration telemetry
4113-4317; (4) candidate spec types and labels; (5) replay 4694-4893; (6) split-reduce sites and
the privatized flavor 2557-3037; (7) the seeded untuned default 5797-7025 together with the
ranking readers 3039-3859. `Autotune.x` paths stay valid through `include`.

##### Done when
- autotune.ml is under about 7,000 lines; no test file changes.
- `dune build @check` and `dune build @test/operations/scans` pass; `autotune_timing_modes`,
  `autotune_dispersion_attribution`, `autotune_hopeless_window`, `timing_trace_decision`,
  `autotune_labels`, `seeded_default` are unchanged.

##### Notes
Step 7 has a cost: `test/operations/limits_field_classes.ml:1459-1506` asserts that only
autotune.ml references `Backend_intf.untimed_limits` and walks autotune.ml's top-level bindings;
re-point it in the same commit. Also to follow the definitions: `test/support/cache_dir_scan.ml:386,
410`, `refusal_control_manifest.ml:671-679`, `env_var_deps.ml:2788`, the `seeded-plan` marker and
`(modules ...)` in arrayjit/lib/dune:361-365, and `resource_fault_inventory_scan`, which parses
autotune.mli for `Autotune.Seam`, `on_candidate_measured` and `with_uncontended_test_windows`.

#### Autotune: calibrate_and_time_from is four staged functions

- Findings: AT-8
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem
`calibrate_and_time_from` (autotune.ml:1835, 642 lines, nesting to 25 columns) calibrates a depth,
times a window, attributes host load and assembles the trace record in one closure over nine refs.
A launch counter is threaded by hand through about 30 tuple returns (1921-2278) although it equals
`List.length singles` plus the sum of `runs * depth` over `probes_ended`.

##### Proposed change
1. Derive `calibration_launches` at the record site; drop `calibration_dispatches`.
2. Replace the nested result tuple (1921-1925) by a small record.
3. Lift host-load attribution (2378-2434) to a top-level function.
4. Put the probe state in one mutable record so `probe_batch`, `confirm_interpolated`,
   `confirm_or_scale`, `validate_depth` become top-level.
5. Let the caller fill the five pass-through arguments (`started`, `tagged`, `timing_phase`,
   `phase`, `on_call`).

##### Done when
- `autotune_timing_modes` (which counts a call's launches exactly),
  `autotune_dispersion_attribution`, `autotune_hopeless_window` and `timing_trace_decision` are
  unchanged; no threshold or exit moved.

#### Autotune: the ranking readings travel as one record

- Findings: AT-11, AT-22
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
The 10-13 cost-model readings the untimed ranking prices are spelled one labelled argument or
field at a time at nine sites in autotune.ml under two vocabularies: `segments_legs` 3565,
`segments_ranking` 3813-3821, `seed_gate.Ranked` 5822-5833 (`cache_rate`, `scalar_rate`,
`matrix_rate`, ...), `seed_gate_tag` 5844-5856, `seeded_default_gate` 5915-5933, `seeded_ranker`
6451-6465, `seeded_segment_judgment` 6519-6568 (mapping written by hand), `selection_tag`
6840-6852.

##### Proposed change
One record with the `segments_legs` names, a from-limits constructor and a tag renderer; `Ranked`
carries it; `segments_legs` takes `?rates`. Hoist `selection_tag` out of `seeded_plan`.

##### Done when
- The nine sites name the record; about 120-150 lines are gone.
- Unchanged: `seeded_default`, `model_seeded_anchor`, `autotune_staffed_singles`, the
  schedule-cache identity tests, and the CUDA/HIP legs the `seeded-plan` dune marker routes.

##### Notes
Preserve the absent-vs-explicit-none convention (3570-3571, 6464) and the exact tag text
(5863-5876): it is the staffed start's search-shape identity. Coordinate with the cost-model
finding that `Cost_model.ranking_seconds` is test-only while production assembles the score in
`segments_legs`; whether `?count_transactions` (one `true` caller, 8712) stays in the ranking
function is decided there.

#### autotune.mli states each signature and each type once

- Findings: AT-23, AT-24, AT-25
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
autotune.ml:8 includes `Sketch_families`, and autotune.mli re-declares 65 of that interface's 67
items by hand (lines 162-1084, about 670 lines); only `coalesce_layout` and `pad_role` carry a
type equation, and about 40 items have two independently worded doc comments. Separately, about
413 lines of concrete types and the `Driver` signature (autotune.ml:7225-7325,
autotune.mli:4153-4282) are stated in both files with diverging prose (`mc_excluded`'s doc sits on
the wrong field at autotune.ml:5648-5651). The interface has six headings for 210 top-level vals,
of which 138 are used only by tests and 74 of those do not say so.

##### Proposed change
1. `include module type of struct include Sketch_families end` in autotune.mli; one doc per item,
   in sketch_families.mli.
2. A types-only `arrayjit/lib/autotune_types.ml` without .mli, included by both files; the .mli
   docs move with the types and the .ml copies go.
3. Section the remainder by audience: search API, report, policy seams for tests, driver.

##### Done when
- `dune build @check` and `tools/fmt-check.sh` pass; autotune.mli is under about 2,800 lines.
- `dune build @test/operations/scans` passes.

##### Notes
`dead_export_scan` censuses modules without an .mli: the new module needs exemptions with reasons
for types named nowhere else. `resource_fault_inventory_scan` resolves cited `Autotune.*` names by
parsing autotune.mli. Step 2 also serves #852 (the only `Context` mention stays `Context_driver`).

#### Sketch family trees are per-pipeline functions that share their common blocks

- Findings: AT-9, AT-10
- Class: (a) L
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`Sketch_families.matmul_flavor_tree` is one 1,152-line closure (sketch_families.ml:3970-5121) and
`conv_family_tree` 464 lines (5225-5688). The two trees spell the same blocks: register-tile twin
level (4638-4673, 5351-5371), depth-twin judgment (4542-4591, 5588-5629), workgroup-memory floor
(4328-4383, 5517-5543), the full `sketch_params` literal (4026-4049, 5267-5290), the CPU
register-tile precision gate (166-183, 5297-5314). The two conv detectors (974-1124, 1126-1268)
share 124 of about 147 lines in order.

##### Proposed change
Move-only cut over one context record (site, limits, capabilities, fused, coalesced, the lazily
forced coverage and companion verdicts, `leaf`, `base_params`): GPU scalar blocktile 4101-4225,
CPU blocktile 4226-4263, GPU tensor-core 4276-4597, CPU whole-triple 4678-4737, CPU packed
4747-5065; conv `cpu_leg` 5293-5452 and `gpu_leg` 5454-5661. Then share the blocks above and
extract `classify_conv`, as `classify_matmul` (380) already is. Afterwards the file can be split
behind a facade (detection, geometry, builders, trees) if wanted.

##### Done when
- No definition in sketch_families.ml exceeds about 350 lines; about 300 lines are gone.
- `runtest-sketch_family_tree`, `-conv_family_tree`, `-cpu_seed_validity`,
  `-conv_detection_boundary`, `-schedule_conv_gemm` are unchanged (leaf order is the invariant).

##### Notes
The depth-twin witness strings differ by a few words; sharing either parameterizes the text or
re-promotes two goldens. `schedule_refusal_scan` reads sketch_families.ml by path
(test/operations/dune:16005-16021).

#### Exclusion policies on the family tree are typed, not witness-string prefixes

- Findings: AT-19
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem
`lift_pad_waste` (sketch_families.ml:6069) and `lift_cpu_companions` (6087) recognize the
exclusions they lift by `String.is_prefix` on the witness prose (`pad_waste_witness_prefix` 752,
`cpu_companion_witness_prefix` 1994). The third lift, `lift_geometry_lattice`, matches the
decision, and its comment (6048-6049) states why prose must not be identity. The three walks
(6041-6093) are otherwise identical.

##### Proposed change
Give `Schedule_space.Excluded` a typed policy tag, replace the three walks by one
`Schedule_space.lift_where`, and drop the two prefix constants.

##### Done when
- No `String.is_prefix` on a witness remains in sketch_families.ml.
- `sketch_family_tree` and `conv_family_tree` goldens are unchanged; their `Excluded (w, _)`
  patterns are updated.

#### One owner for small facts restated around the tuner, and verified-dead surface removed

- Findings: AT-12, AT-13, AT-15, AT-18, AT-27, AT-32
- Class: (a) S
- Suggested milestone: nitpick

##### Problem
Small second copies and dead surface in arrayjit/lib, each under about 100 changed lines:
- The probe copy `{ o with traced_store = Hashtbl.copy ...; optimize_ctx = copy_optimize_ctx ... }`
  at 13 sites (autotune.ml:2631, 2785, 3053; sketch_families.ml:1410, 3588, 3651; schedule.ml:6217,
  6792, 7093, 7235, 7259, 8762, 9154).
- `choose_seeded_candidate` (autotune.ml:6138) is two functions behind `score : _ option`;
  `~validate` is always `true` (6241, 6514, 6576); `seeded_ranker ~accum_prec` is discarded (6454).
- Three copy-adapted observer chains (1730-1828); `cache_bandwidth_override` (3277) duplicating
  `parse_rate` (3295); `axis_type_is_hardware` (2518) restating `LL.hardware_kind_of_axis`;
  `selection_tag`'s helpers (6808) duplicating 5857-5862; the calibration row built twice
  (4267, 4301); `?census` meaning a hook (4467) and a bool (6587).
- The `Sched.Stage` nine-field literal x9 in sketch_families.ml with no smart constructor; pipeline
  depth `1..2` at sketch_families.ml:4548, 5594 restating schedule.ml:1672-1679; the
  `cc_parallel_grid` parse at 3910-3930 restating cc_backend.ml:506, 830.
- Test-only wrappers in the library: `sample_min`, `queued_batch_depth`,
  `refine_queued_batch_depth{,_between}`, `calibrate_and_time`, `extend_with_privatize`.
- Dead: report fields `seeded_single_fallbacks`, `split_reduce_backdrop_fallbacks` and
  `round_entry_moves.entry_ms` (written, never read); `?on_leaf` of `pinned_sketch_transform`
  (never passed); the pre-search baseline-release hook (9292, 9754 and six `release_baseline ()`
  calls before 10437), which the comment at 9742-9744 says releases nothing;
  `Schedule_space.placement`.

##### Proposed change
`Low_level.hermetic_copy`; split the chooser and drop the dead parameters; an `Observer` helper
beside `Seam`; `Sched.stage`; export the depth bound; move the wrappers to test/support; delete
the dead surface. `Driver.sync` and the 13 unused exports go under #1833.

##### Done when
- `dune build @check` and the scans pass; `test/operations` autotune, seeded and schedule goldens
  are unchanged.

##### Notes
Whether the test-only `seeded_params` should be defined through the production
`seeded_segment_judgment` is a separate decision (AT-14): it changes the unrated case at 6229.

#### Autotune: compile stages, verdicts and search phases are variants, not strings

- Findings: AT-28
- Class: (a) M
- Suggested milestone: nitpick

##### Problem
`compile_record.compile_stage` and `compile_verdict` (autotune.ml:1806-1808) are strings fed from
12 literals in `tune` (`progress_stage "..."` at 9389, 9557, 10062, 10119, 10336, 10468, ...);
`round_moves.round_expansion_rule` (327) is a string although `type round_expansion` (768) exists;
progress phases are strings (11076 ... 13093). The interface's own list of stage names is stale
(autotune.mli:3753 names `cache_replay_compile`; the code emits `cache_replay_relink`).

##### Proposed change
One variant per field with a name function that owns the printed spelling; tests and
benchmarks/runners/ocannl/bench_harness.ml compare or print through it.

##### Done when
- No stage, verdict or phase literal remains outside the name functions; the progress-line goldens
  and `autotune_lowering_reuse`, `autotune_budget_overrun`, `autotune_round_expansion` are
  unchanged.

#### Tuner comments state invariants: narration removed, displaced comments re-homed

- Findings: AT-30, AT-31
- Class: (a) M
- Suggested milestone: nitpick

##### Problem
autotune.ml carries 38 lines citing review rounds or PRs, sketch_families.ml 14, autotune.mli
about 27 narration sentences. Seventeen comments sit above the wrong definition (autotune.ml
823-838, 3410-3412, 3549-3551, 4459-4463, 5494-5517, 5935-5939, 6482-6485, 9008-9012, 9144-9147,
9246-9255, 9941-9944, 10027-10044, 11077-11084; sketch_families.ml 1707-1758, 2119-2127,
3893-3903, 5106-5117). Stale names: `Tune_crown` (autotune.ml:663), `seed_specs` (11080),
`cache_replay_compile` (autotune.mli:3753), `[backend]` (autotune.mli:2980),
`{!launch_geometry_refutation}` (sketch_families.mli:415, not exported), `conv_seed_judgment`
(docs/agent-notes/scheduling-and-autotune.md:3870). Six measurement paragraphs are stated in
autotune.mli (1363-1380, 2028-2037, 2592-2603, 3481-3491, 3509-3520, 3913-3919), the agent note
and autotune.ml.

##### Proposed change
Comment-only: delete narration and review citations; move each displaced comment to its
definition; fix the stale names; the agent note owns measurements and the calibration narrative
(`time_routine`'s doc, autotune.mli:4554-4669), the interface points to it; comments inside `Make`
name `Driver` members, not `Context.*`.

##### Done when
- `tools/fmt-check.sh` passes; no golden changes.

##### Notes
History inside runtime strings (sketch_families.ml:4575, 5616, 2003) reaches refutation logs and
goldens; leave those or re-promote deliberately.

#### Does the hopeless-window log line mean to contain runs of spaces?

- Findings: AT-D1
- Class: defect to confirm
- Suggested milestone: nitpick

##### Problem
The `logf` format at autotune.ml:11373-11375 reads "over \ the <28 spaces> %.4f ms ... (digest
<28 spaces> %s)": a re-wrapped line continuation left the indentation inside the string. No golden
pins the line (`git grep 'NOT RANKED, hopeless'` finds only the source).

##### Done when
- The message is one sentence with single spaces.

#### Should malformed tuner config values fail the same way?

- Findings: AT-D2
- Class: defect to confirm
- Suggested milestone: v1.3.1

##### Problem
`tune_flip_ordering` accepts any string as `Profitable` (autotune.ml:5399-5406), so a typo is
undetectable; `model_default_placements` raises a bare `Failure "Int.of_string"` (8484);
`autotune_timing` raises `Invalid_argument` (241, pinned by
test/operations/autotune_timing_modes.ml:1727-1730); neighbouring keys raise `Utils.User_error`
(3272, 3287, 3304) or `Utils.Invalid_config_value` through `Utils.registered_*`. Neither
`model_default_placements` nor `autotune_timing` has a `Utils.config_key_defaults` row.

##### Done when
- Each key set to a typo raises one documented exception naming the key; the two keys have
  defaults rows; `test_config_consistency` and the scans pass.

#### Do catch-all handlers in the tuner hide user errors?

- Findings: AT-D3
- Class: defect to confirm
- Suggested milestone: nitpick

##### Problem
`append_calibration_row` (autotune.ml:4189-4192) catches every exception and reports only through
`logf`, so an unwritable `autotune_calibration_file` is silent unless `autotune_log` is on.
`try Ir.Tnode.num_elems tn with _ -> 0` (2883) would also swallow process-fatal exceptions, against
the file's own rule at 704-709. `mma_peak_leg` (3138, 3228) turns any exception, including a
malformed `model_peak_flops`, into "unavailable".

##### Done when
- Each handler names the exception it expects, and an unwritable calibration file is reported once
  unconditionally.

#### Can a schedule probe on a shallow traced-store copy leak a write to its siblings?

- Findings: AT-D4
- Class: defect to confirm
- Suggested milestone: v1.3.1

##### Problem
Probes that try-apply schedules copy the traced store with `Hashtbl.copy` (15 sites in
autotune.ml, sketch_families.ml, schedule.ml), which shares the mutable `traced_array` records.
Candidate compiles use `Low_level.copy_traced_store` (autotune.ml:7609, lowering_reuse.ml:25,
backends.ml:1300), whose comment (low_level.ml:14167-14169) says record-level copies are what stop
writes leaking between siblings.

##### Done when
- Either a statement beside `Low_level.hermetic_copy` of why schedule operations never mutate an
  existing record, or the probes use the record-level copy and the goldens are unchanged.

### Drafts: c_syntax

#### C_syntax's config signature and types are stated once, and c_syntax.ml's pre-functor groups are their own modules
- Findings: CS-1, CS-2, CS-3, CS-5, CS-6, CS-22
- Class: (a) L
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`module type C_syntax_config` is written twice, byte-identical (c_syntax.ml:1043-1611 and
c_syntax.mli:532-1100, 569 lines); in all, 972 lines of c_syntax.ml:1-3686 recur verbatim in the
.mli (census and vocabulary types, inline sigs of `Param_guards` and others). Five census brackets
share one skeleton (c_syntax.ml:308, 490, 597, 712, 861) and Context.compile nests all five
(context.ml:1370-1374). Identifier hygiene (1715-2104, 2537-3115), compile probes (2106-2492),
diagnostics (3117-3311), `Source_tokens` (3494-3623), the GNU-C vector spelling (5373-5991) and
the pool-parallel Grid analysis (6168-6667) share the file only because the functor reads them.

##### Proposed change
- Add `arrayjit/lib/c_syntax_intf.ml` (no `.mli`, like `backend_intf.ml`) with the vocabulary
  types, census types and `C_syntax_config`, grouped into `include`d sub-signatures that stay flat
  for implementers.
- One census module: a record of domain-local cells, one additive bracket, one summary.
- Move the groups above into their own modules (cc macro names into `Builtins_cc`); the vector
  spelling takes `typ_of_prec`/`convert_precision`/`binop_syntax` as arguments.
- Drop the exports nobody uses: `vec_acc_muladd`, `Compile_driver.drive`, `fixed_temporaries`,
  `Param_guards.active`/`note_emitted`, `Result_type_probes.active`, `type t`,
  `accum_width`, `statement_accum`; inline `all_precs` and `tile_mma_macs_per_update`.

##### Done when
- c_syntax.ml + c_syntax.mli shrink by about 900 lines with no emitted-text change.
- `dune build @check`, `@test/operations/scans` and the cc suite pass;
  codegen_text_inventory.expected is re-promoted for the declaring paths only.

##### Notes
`render_decline_inventory.ml:67` pins typed declines to `c_syntax.ml` (move no `Cause_at`); new
config-reading modules register in test/support/codegen_stage_modules.ml; a new module without an
`.mli` widens the emitter frontier; re-key provenance_tag_inventory.expected (31-49, 196),
config_scan_lexing.ml:654, digest_completeness.expected:6 and the `ir` module list.

#### The pp_ll recursion holds only pp_ll, body_doc, pp_scalar and debug_float
- Findings: CS-7, CS-8, CS-16, CS-17, CS-25
- Class: (a) L
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`let rec pp_ll ... and debug_float` (c_syntax.ml:7164-10618) is 30 members and 3,455 lines. Its
recursive component is 16 members; 13 members (8803-8964) call none of them, and the 615-line
`Tile_mma` arm (7899-8513, with the 371-line `try_register_tile` closure) reaches the chain at one
call (8012). Routine-log assembly is copied into four store arms (7503-7551, 7605-7647, 7723-7759,
7831-7874); warp/lane emission is copied between 9730-9766 and 10024-10076.

##### Proposed change
- Hoist the 13 helpers as plain `let`s, their trailing comments becoming attached docs.
- Give the loop strategies (8575-10287) a `~render:{stmt; scalar}` record and `Tile_mma` a fallback
  callback, as `render_mma_fragment_scope ~render` (6848) does; define them before the knot.
- Name `pp_ll`'s large arms; split `try_register_tile` into decision (8052-8215) and emission
  (8216-8418); lift `try_vectorize`'s `Packed_struct` body (9180-9301).
- One `log_stmt`/`flush_log`/`logged_block`; share collective emission; drop `vec_bridge`'s ignored
  `~fresh`, the write-only `escaped_scope` (6361) and the non-recursive `let rec` at 5067.

##### Done when
- Every route in `@test/operations/runtest-codegen_text_inventory` is byte-identical, including
  `@routine-logging`, micrograd_demo_logging, schedule_register_matmul, tile_mma_declines.
- GPU text goldens re-run on CUDA/HIP/Metal hardware unchanged.

##### Notes
Sequence with #1805, which edits the same logging arms.

#### compile_proc_units is a sequence of named steps over an immutable kernel context
- Findings: CS-4, CS-9, CS-18, CS-19
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`compile_proc_units` (c_syntax.ml:10883-11490, 609 lines) runs thirteen ordered steps over a
`body : document ref` appended nine times and an `outlined_locals` ref mutated inside a
`separate_map` (11350). `render_ctx` (4585, 53 fields) has 16 `ref` fields nothing reassigns after
`create_render_ctx` (10623-10742). Per-kernel analyses are recomputed during one render
(`touched_tns_in_order` at 10754/11422/11659, `lane_selected_writes` 10777/11120,
`inserted_collectives` per `Workgroup_reduce` loop 9710/10002). About 85 functor definitions
before the printer (render_ctx types, offsets, storage/addressing, census capture) never use `B`.

##### Proposed change
Hoist the B-free layer above the functor in the same file; make the never-reassigned refs plain
fields and compute the per-kernel facts in `create_render_ctx`; split `compile_proc_units` along
its steps (exit gates 10917-10976, rotor check 10982-11006, launch preparation 11007-11028,
logging 11042-11099/11460-11464, pooled prologue 11105-11134, scratch plan 11247-11283, local
declarations 11284-11372, headers 11380-11446, assembly 11466-11490), keeping the order comments.

##### Done when
- All codegen text goldens unchanged; test_render_context, test_cross_cse and
  test_local_scope_init pass.

#### C_syntax's IR walks use Low_level.Access_fold, and the scope census is one explicit pass
- Findings: CS-13, CS-14, CS-15
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
Nine walkers in c_syntax.ml (3951, 3964, 4405, 4503-4561, 4948-4969, 4994-5033, 6179-6234, 7100,
7130) repeat the exhaustive scalar/statement descent; `Low_level.Access_fold` (low_level.ml:302)
has no code use in the file, and `iter_buffer_accesses` (low_level.ml:10512) is the 18-line form
of `iter_local_accesses` (56 lines). `rng_scope_ids` (4403) fills three side tables while
initializing, and `accum_scope_ids` (4485) walks `B.procs` again. The launch-guard strip is
written four times (c_syntax.ml:9654, 9833; low_level.ml:11875, 17437).

##### Proposed change
`Low_level.scope_census : t array -> {rng; carried; narrowing; get_local_reads; accum}`; migrate
the walkers one per commit; one exported launch-guard strip.

##### Done when
- scalar_rmw_accumulation, reduction_accumulator_residency, accum_width, reduction_forms,
  cpu_fork_join_chains, the Grid-census tests, hardware_warp_shuffle and `@metal-codegen` pass
  unchanged. Complements #2572 (rewriters).

##### Notes
Each walker has its own policy (descends `Tile_mma.fallback`? read before write? a scan's
implicit `Set_local`s?); name it in the commit and keep the golden that pins it.

#### The renderer takes the compilation unit apart from the dialect
- Findings: CS-10, CS-11, CS-12
- Class: (b) own (CS-11, CS-12 are (a) S and can land first)
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`val procs` (c_syntax.ml:1044) is the one per-compile member of the 64-member dialect signature;
the functor reads it at 3785, 4456, 4562. `procs = [||]` is fabricated 19 times (7 in
arrayjit/lib) to ask dialect questions, and every compile re-applies the functor and its dialect
self-checks (3694, 4327) and operator sweep (3748). `kernel_prep_line` is `""` everywhere
(3328, cuda_like_config.ml:481); the logging triple admits impossible states (11048-11050,
cuda_like_config.ml:999, metal_backend.ml:1936).

##### Proposed change
Decide: `Dialect (D)` applied once per backend (contract checks, `ident_blacklist`,
`kernel_ident`, `routine_name_probe`, scalar operators) and the unit (procs, scope census) a value.
Independently: delete `kernel_prep_line`; derive `float_log_style`/`styled_log_arg` from
`full_printf_support`; one logging variant; `restrict_keyword : string`, used at 11378 and 11438.

##### Done when
- The decision is recorded (`design-joint`, docs/design/decisions.md); no `procs = [||]` remains.
- `@routine-logging`, codegen_text_inventory and GPU text goldens unchanged.

##### Notes
cc reads mutable settings at `include` time on purpose (cc_backend.ml:1797-1804): instantiate-once
needs those as thunks.

#### Is a malformed cc_grid_private_bytes_cap silently ignored while cc_grid_min_updates raises?
- Findings: CS-D1
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
`per_chunk_private_bytes_cap` (c_syntax.ml:94-104) returns the default for a non-positive or
unparsable `cc_grid_private_bytes_cap`; `grid_min_updates` (118-127) raises `Invalid_argument`
for an unparsable `cc_grid_min_updates`.

##### Proposed change
Confirm with `OCANNL_CC_GRID_PRIVATE_BYTES_CAP=abc` on a cc Grid test; if silent, raise
`Utils.User_error` naming key and value for both keys.

##### Done when
- Both keys refuse a malformed value with `Utils.User_error`; grid_launch_floor and
  cpu_fork_join_chains unchanged.

#### Comment for #1463: render-time legality sites in c_syntax.ml (inventory at c240f2fd8)

Render-side census, verified against the code and the agent-note inventory
(scheduling-and-autotune.md "Render-time typed declines"):
- Typed declines: 4 `Cause_at` raise sites in c_syntax.ml, 5 inventory entries. Paired with the
  oracle: `Read_outside_rotor` (6819), `Rotor_not_serial` (10990). Render-only:
  `hardware_binding_race` (6055, via `refuse_unseparated_thread_write`, asked at 9890 and 11035),
  `warp_shuffle_nested_accumulation` (9863), `Low_level.validate_parallel_classified` (10949).
- Untyped and schedule-reachable, fatal under `strict_failure_classification`: `try_warp_reduce`'s
  `fail` (= `invalid_arg`, 9851) guards 13 preconditions (9921, 9933, 9934, 9937, 9946, 9953,
  9965, 9971, 9975, 9976, 9978, 9985, 10015) beside its one typed sibling (9863); also 10402
  (`Get_dynamic` of a swizzled/pipelined node) and 11264 (scratch frame overflow).
- `Compile_driver.binding_race` (11546-11563) answers a legality question by rendering the whole
  routine and matching `String.equal check "hardware_binding_race"`.
- A fourth legality place this issue does not name: `grid_serial_reason` (748-770), seven typed
  soft declines from `parallel_grid_safe`/`collect_parallel_grid` (6168-6667), cc only, censused.
- A cross-file mirror: the register tile's static preconditions (8059-8209) are restated over
  `hardware_limits` in sketch_families.ml:139-205 (`tensorized_capability_refutation`, "mirror it
  here" at 176-179), with two encodings of "vector-capable" (`B.vector_prec_ok` vs an inline match).
- Silent declines: `declinef` (6161; 15 lines), 43 `raise Vectorization_declined`,
  `try_lane_all_reduce`'s gate (9685-9721).
- Existing one-owner shape: `codegen_capabilities` (1613-1713) publishes `mma_accepts` and the two
  workgroup-bytes predicates that the renderer re-reads (9695, 10058). The mechanical half (split
  `try_register_tile` into decision and emission) is tracked separately; sharing the decision with
  seeding, and typing the 13 refusals, are this issue's to decide.

### Drafts: row and shape

#### Projection inference lives in its own module, and `solve_proj_equations` runs as three named phases
- Findings: ROW-1, ROW-2, ROW-3
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`tensor/row.ml:7617-8736` (1,120 lines: `proj`, `proj_env`, `get_proj_equations`,
`get_proj_index`, `dim_to_proj`, `get_dim_index`, `solve_proj_equations`, accessors) references no
solver function, stage or module-level solver state; it reads a solved `environment` and the
unsubstituted constraint list. `proj`'s constructors `Var` and `Concat` (7670, 7680) shadow `dim`'s
for the rest of the file. `solve_proj_equations` (8223, 473 lines) is one closure over 12 refs
although it is sequential: classify equations (8259-8389, after which `proj_classes` and `v_env`
are final), decide concat targets and assign indices (8399-8657), verify deferred equations
(8659-8693). `union_find ~equal:Proj_id.equal ... |> fst` is spelled out 16 times beside `repr_of`
(8390) and `proj_repr` (8696); the scaling block of `get_proj_index` is pasted three times
(7988-8028); the leaf arms of `to_proj` are written twice (7783-7796, 7836-7849).

##### Proposed change
1. Move-only: `tensor/row_proj.ml` after `Row`. `fresh_row_proj` and `populate_dim_proj_in_solved`
   stay in `Row` (they map the environment). row.mli exports the helpers the range needs
   (`subst_dim`, `find_row`, `collect_factors`, `rows_to_row_or_vars`, `take_from_end`,
   `solved_dim_of_sym`, `effective_kernel_span`, `dim_hashtbl`); call sites become `Row_proj.<fn>`.
2. Split `solve_proj_equations` at the two phase boundaries with one record for phase 1's output.
3. Use `repr_of`/`proj_repr` everywhere; one scaling helper; one leaf conversion; return the
   iterator symbol from `get_product_proj` so `proj_to_iterator_exn` and the `try` at
   `tensor/shape.ml:4231` go; drop the always-`[]` `~inferred_padding` and the arm at 8306.

##### Done when
- `tensor/row.ml` ends before projection inference; `tensor/dune:58` lists the new module.
- test/operations `proj_window_verify`, `proj_var_cycle`, `affine_dim_index_kernel`,
  `clamped_window_pool` and test/einsum pass with unchanged goldens.
- `mutation_serial_scan.expected` is unchanged (the new module holds no module-level state).

##### Notes
`environment` is abstract in row.mli:244; do not turn `Row` into a facade over a core file, which
would move `capture_globals` out of `row.ml` and force re-pointing
`test/operations/mutation_serial_scan.ml:17`. `sexp_of_error_trace` is re-bound at row.ml:7685 for
`Projection_mismatch`; `tensor/shape.ml:5188` must see that binding.

#### Row-constraint substitution returns its reapply signal and the constraints it emits
- Findings: ROW-4
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`subst_row_constraint_unprotected` (tensor/row.ml:1782) signals "reapply this constraint" through
the module-level `reapply_rows_constr` (1778; set at 1794, 1811, 1839), and
`s_dim_one_in_row_entry` (1904) hands the re-emitted `Rows_constr` to `unify_dim` through
`ineqs_from_reapply_rows_constr` (1895). The protocol needs a try-wrapper that only clears the flag
(1881-1885), an assert (1905), a save/clear/restore per visited entry (2787-2796), clears by callers
that ignore the value (2201, 2252, 7244) and the exported `Row.reset_transient`.

##### Proposed change
`subst_row_constraint*` returns `row_constraint * bool`; `s_dim_one_in_row_entry` returns
`row_entry * constraint_ list`, like `s_dim_one_in_entry` (1731). Delete both refs, the wrapper, the
assert and `reset_transient`.

##### Done when
- No module-level state remains in the substitution path; `mutation_serial_scan.expected` loses the
  two exempt entries.
- The emission order in `unify_dim` 3236-3285 is unchanged: test/operations
  `shape_substitution_chains` (cross-check on), `scheme_payoff`, test/einsum pass unchanged.

##### Notes
Not behaviour-preserving at row.ml:6227, the one call site that does not clear the flag (see the
issue on ROW-D2). Land that issue's test first and state in the PR what it shows before and after.

#### The solver's oversized definitions are a dispatch plus named arm bodies
- Findings: ROW-5, ROW-6, ROW-7, ROW-8, ROW-9, ROW-11, ROW-13, ROW-15, ROW-17
- Class: (a) L (a series of S and M commits)
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
Seven definitions in tensor/row.ml hold self-contained functions inline:
- `unify_dim` (2945, 571 lines): variable solution 3216-3285, Concat/Concat 3300-3408, Concat/Dim
  3409-3499; one basis dispatch written three times (3066-3079, 3106-3118, 3151-3158).
- `unify_row` (3889): `beg_handled : bool` selects between two jobs inside the closure `result`
  (4060-4210), which needs `assert false` at 4155 and 4178.
- `row_conjunction` (1053, 425 lines): three independent blocks (1067-1176, 1198-1339, 1355-1476).
- `apply_row_constraint` (2193): a store phase and a discharge phase joined by a 5-tuple with two
  bools; the wait fallback is written six times (2359-2413).
- `solve_inequalities` (6890, 637 lines): `check_held_sizes` (7015-7169), `process_constraint`
  (7171-7276) and `close_packed_glb_remainders` (7401-7508) capture nothing they could not take as
  arguments.
- `eliminate_row_constraint` (5940): GLB preamble 5963-6024; composite-parts arm 6189-6249.
- 13 empty `Bounds_dim`/`Bounds_row` literals (4305, 4317, 4365, 4496, 6626, 7228, 1552; 5020, 5031,
  5067, 5235, 6651, 2226).
`settling.checkpoint` (2833) exists only because `capture_globals` is defined below `unify_dim`.
`unify_row` 4005-4015 and 4033-4034 are unreachable by match order (3920-3922, 3977-3981).

##### Proposed change
Move-and-name only: extract the bodies as `and` functions or top-level functions; a variant
`Binds of row | Surplus of ...` replaces `beg_handled`; `empty_dim_bounds`/`empty_row_bounds`;
move 3516-3886 above `unify_dim` and call `capture_globals`/`restore_globals` directly; gather the
pure basis and window arithmetic (65-72, 262-349, 857-881, 2442-2467, 2504-2537) in one place.

##### Done when
- No top-level match changes its arm order and no emitted constraint list changes its order
  (row.ml:3944-3947): test/einsum and the row_/shape_/scheme_ tests of test/operations pass with
  unchanged goldens.
- The PR that deletes the two unreachable `unify_row` arms reports
  `@test/operations/runtest-dropout_mask_varies`, `runtest-row_glb_reach_executed` and
  `runtest-shape_program_sweep`.

##### Notes
Each hoisted traced function needs its own `let%debug`/`let%track` to keep the ppx_minidebug trace
shape; `tools/row-trace-compact.py` keys on `debug solve_row_ineq begin`. Do not collapse the
Var/Var arms of `solve_dim_ineq`/`solve_row_ineq` here (ROW-12 waits for the ROW-D8 issue), and do
not share the `keep_constr` fold before the ROW-D1 issue is settled.

#### The Stage 7 fixed-index-minimum closing is a stage that callers list
- Findings: ROW-10
- Class: (b) own decision
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
At `Stage7`, when a fixed-index minimum or a bounded concatenation side exists,
`Row.solve_inequalities` calls itself at `Stage6a` on the new equations, at `Stage6a` on the whole
list and at `Stage6b` (tensor/row.ml:6956-6958), then runs its own loop. Callers already pass an
explicit list to `solve_closing_stages` (tensor/shape.ml:4158, 5057). Tests that call
`~stage:Stage7` alone get the re-run implicitly. The stage table at docs/shape_inference.md:408-419
has no row for it.

##### Proposed change
Decide between (1) a named stage or driver function for "close fixed-index minima" that the closing
callers list before `Stage7`, with a row in the stage table, and (2) keeping it inside `Stage7` and
documenting the re-run in the table.

##### Done when
- The stage type or the stage table states the pass; no `solve_inequalities ~stage` call re-enters
  an earlier stage without its caller saying so.
- `test_row_self_reference`, `row_beg_dims_regression`, `shape_program_sweep` pass; changed goldens,
  if any, are explained by the changed call sequence.

#### The solver carries no underived numeric bounds
- Findings: ROW-18, ROW-D9
- Class: (b) own decision
- Suggested milestone: v1.3.1

##### Problem
Three bounds in tensor/row.ml are not derived from anything: `max_closing_attempts = 32` (7530; the
comment at 7537-7539 proves the search finite without it, and at the bound a store a later run would
accept is refused with the first run's error); `depth > 4` in `eliminate_rows_constraint` (5827),
which defers by re-emitting the constraint, the form docs/shape_inference.md:380-389 warns against;
`depth > 16` in `apply_rows_constraint`/`apply_row_constraint` (2066, 2195), which returns
`([], env)` and so drops the constraint without applying or retaining it.

##### Proposed change
For each: remove it, or replace it by the structural measure that bounds the recursion (rows left;
variables left to close), or state the reason it must stay.

##### Done when
- No literal bound remains without a derivation in the comment beside it.
- `contraction_pointwise_closing`, `test_row_self_reference` and test/einsum pass.

#### The closure guess of an empty axis has one owner and one basis
- Findings: ROW-14
- Class: (b) own decision
- Suggested milestone: v1.3.1

##### Problem
"`refuse_concat_component_guess env v`; 0 if `closure_guesses_empty env v`, else 1" is written four
times in tensor/row.ml, and the copies disagree on the basis of a guessed 0: `get_bcast_dim` at
5601-5603 and 6204-6206, `get_default_dim ~d:0` at 6381-6385 and 6458-6462.

##### Proposed change
Decide which basis a guessed 0 carries, then one `guess_dim env v` used by the four sites.

##### Done when
- One definition; the draw-variation pins and test/einsum pass, changed goldens explained.

#### `get_inequalities` builds its constraints through local constructors
- Findings: SHP-1
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`get_inequalities` (tensor/shape.ml:1837, 779 lines) is one exhaustive match with self-contained
arms; 478 of its lines are punctuation and field lines of record literals. Its 34 `Row_ineq`
literals (2012-2280) are each determined by (operation name, result shape and kind, operand shape
and kind); five terminal arms repeat one `Rows_constr` over `[batch; output; input]` (1871-2005);
the Permute arm (2390-2479) and `einsum_n_constraints` (1702-1796) each spell six `Row_eq` literals
that `product_space_shape` builds with a local `row_eq` (3209-3225); 9 capture-reference origins
share one shape (1288-1297 ... 3782-3790).

##### Proposed change
Local `ineq`, `whole_shape_constr`, a shared `spec_row_eq` and one origin constructor. Expected
about -450 lines, plus about -80 for the origins.

##### Done when
- Constraint order and every origin string are unchanged: test/einsum and the shape and scheme
  tests of test/operations pass with unchanged goldens (origins are printed by
  `error_to_string_hum`).

##### Notes
Do not merge the Permute arm into `einsum_n_constraints`: its constraint order differs and order is
load-bearing (docs/agent-notes/shape-inference.md, `?lhs_constraints_first`).

#### An einsum step is parsed once, and constraint generation has no registration side effects
- Findings: SHP-2, SHP-7
- Class: (b) own decision (SHP-7 alone is (a) M)
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`get_inequalities ?projection_sizing` serves registration (tensor/shape.ml:4715) and the per-step
re-elaboration of `derive_projections` (4146). The mode `for_projections` threads through six
definitions (1281, 1388, 1468, 1494, 1668, 1837) and switches arms off (1899, 1927, 1985, 2325),
while registration effects (`unmark_unused`, `add_var_used_in_*`, `Row.claim_symbol_role` at 2294)
are interleaved with generation and also run in projection mode. The einsum spec is parsed and
arity-checked at 2352, 2547, 2571, 2597, 3171 and 4744.

##### Proposed change
(a) now: one parsed-step value computed in `propagate_shapes` and passed down; the four arity
raises inside `get_inequalities` go. To decide: a marks stage called only at registration, and
generation as a function of the parsed step and an explicit mode type.

##### Done when
- One parse and one arity check per registered einsum step.
- If the split is taken: `derive_projections` performs no mark writes; the draw-variation pins
  (docs/agent-notes/shape-inference.md:415) are reported, since marks feed the solver's guessing.

#### shape.ml: pure helpers and spec-only refusals sit outside the session module
- Findings: SHP-3, SHP-4, SHP-5, SHP-6
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem
`derive_projections` (tensor/shape.ml:4134, 336 lines) holds a pure product-projection inventory
(4194-4262, 4294-4308) and a pure concat union-find (4263-4354); `product_space_shape` holds a pure
contracted-axis inventory (3246-3338). The spec-only refusals (1417-1445, 1506-1573, 4730-5001,
about 450 lines) are pure functions of the parsed spec. Stats and timing (4594-4685), error
rendering (5188-5390) and display (5559-5656) read no session state. "Operand shapes of a logic" is
matched five times (2684, 3886, 3981, 4055, 4100); "what a closure empties" is written twice with
11 shared statements (3847-3863, 5076-5089).

##### Proposed change
Extract the three inventories as functions; move the refusals to a module whose entry points take
the parsed spec and an error-shape callback (they are called from `propagate_shapes`, 5005-5009, so
the module cannot name `logic`); optionally move the three stateless groups; one owner for the
operand list and for the session-close statements (a `boundary`-annotated helper).

##### Done when
- `tensor/dune:58` lists any new module; test/einsum, `shape_error_sites`,
  `scheme_error_rendering`, `refusal_control_scan_cases` pass with unchanged goldens.
- `mutation_serial_scan.expected` changes only by the three exempt stats bindings if they move.

##### Notes
The printer registration `let () =` (5363) must stay in, or be called from, a module the library
references. `fresh_proj_ids` and `projected_operands` skip `Defined_by_cd_logic` operands and
`iter_shapes` does not: keep that distinction explicit in the shared operand list.

#### row and shape interfaces carry no dead surface, stale docs or history comments
- Findings: ROW-16, ROW-20, SHP-8, SHP-9, SHP-10
- Class: (a) M
- Suggested milestone: nitpick

##### Problem
- row.mli exports with no user: `dims_basis_assoc`, `proj_var_set`, `proj_map`,
  `proj_var_set_empty`, `proj_map_empty`; used only inside row.ml: `merge_provenance`,
  `rename_dim`, `get_proj_index`. Never-varied arguments: `solve_closing_stages ?discardable_vars`,
  `solve_proj_equations ~inferred_padding`, `?minimum`/`?own` (5773, 5780, 5789).
- row.ml dead code: 446, `_r_dims` 5619, identical arms 2055-2058, `dim_conjunction` (always
  `Some`), `s_row_one_in_row_constr` (identity), arm 6301-6305, arm 8306, commented-out code at
  6168, 7289-7292, 7662-7663.
- shape.ml: `with_error_trace` (870, never assigned); `instantiate_core ~instance` (always `true`);
  `axes_spec_to_dims_bio ~dim_var_env:_`; `?default` of `axis_map_to_dims_*`; the `'='` arm
  5531-5539; exports `taint_session`, `Checkpoint.is_closure`, `spec_text`; `padding_elem`'s
  `Some None` state, never written.
- Stale text: row.mli:365, 341-342, 193-195; shape.mli:3-79 (a second, outdated copy of the einsum
  grammar), 360-362, 621; `force_to_dims` (shape.ml:909, 5583); "performed at least twice"
  (shape.ml:724-728, shape.mli:398-402, docs/shape_inference.md:780-781); the doc at 4514-4539 on
  the wrong definition.
- About 33 history sentences in row.ml and 10 in shape.ml (lists in the audit section).

##### Proposed change
Delete, unexport, re-attach and rewrite as listed; state `equal_dim`'s rule (row.ml:90) and the
"annotated means logged" convention of ppx_minidebug at the top of row.ml; move failure stories to
docs/agent-notes/shape-inference.md.

##### Done when
- `dune build @check` and `tools/fmt-check.sh` pass; `mutation_serial_scan.expected:45` is
  re-promoted; `test_padding_reset`, `closed_shape_write_guard`, `shape_private_compile_control`
  are updated for `padding_elem : float option`.

#### Does `keep_constr` drop all but the last constraint `apply_row_constraint` returns?
- Findings: ROW-D1
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
tensor/row.ml:5944-5952 and 6113-6121 fold over the list `apply_row_constraint` returned with
`~init:([], env)`; the `Rows_constr` arm appends to the accumulator, the other arm returns
`([ ineq ], env)`. By reading, only the last non-`Rows_constr` element and what follows it survive.
`apply_row_constraint` returns several constraints at 2352-2357 (one `Dim_eq` per variable) and
2416 (one per axis of an `Exact`), and with `row_conjunction` extras.

##### Proposed change
Add a hand-built-constraint test: `Row.solve_inequalities ~stage:Stage3` on a `Rows_constr` over
the closed row `[Var a; Var b]` with `Exact [2; 3]`, asserting both variables solved. If it fails,
the arm becomes `(ineqs @ [ ineq ], env)` at both sites.

##### Done when
- The test exists under test/operations and states which reading holds.

#### Can the composite-parts arm leave `reapply_rows_constr` set?
- Findings: ROW-D2
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
tensor/row.ml:6227 calls `subst_row_constraint` without the `reapply_rows_constr := false` that
follows its other three call sites (2201, 2252, 7244). After `apply_equations part_eqs` makes the
counter concrete, the substitution sets the flag (1806-1811). The recursion at 6229 clears it only
on paths through `apply_row_constraint`; `s_dim_one_in_row_entry` asserts it clear (1905).

##### Proposed change
A test at stage 6a or later: a `Strided_var` total whose variable is an `Affine` with an unsolved
part, `denom = coeff`, a row variable without GLB, followed by a `Dim_eq` on a variable a row entry
mentions. Expected by reading: `Assert_failure` at row.ml:1905.

##### Done when
- The test shows whether the assert is reachable; if so, the flag is cleared at 6227 or removed by
  returning it from the substitution (ROW-4).

#### Does `close_row_terminal` lose equations by discarding the environment?
- Findings: ROW-D3
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
tensor/row.ml:6352 binds `let ineqs, _env` on the result of `eliminate_row_constraint` (the TODO at
6325 asks whether to return it); `process_shape_row` (6592-6597) keeps it. The composite-parts arm
applies equations in place with `unify_dim`/`unify_row` and returns only their residue (6216-6233),
and at stage 6 the `Terminal_row` is not re-emitted (6360-6361). The module-level effects of those
unifications persist without their environment.

##### Proposed change
A test at `Stage6a`: a `Terminal_row` whose variable stores a packed-draw total over a composite
counter with open parts and no GLB; check whether the parts are solved after the pass. If not,
`close_row_terminal` returns `constraint_ list * environment`.

##### Done when
- The test states which reading holds.

#### Can a `~proj_id:42..64` site tag collide with a projection id?
- Findings: ROW-D4
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
`Row.get_dim ?proj_id` (tensor/row.ml:156-158) wraps its literal in `Proj_id.Proj_id`, the
namespace `Proj_id.fresh` counts through from 1 (39-43). 25 sites pass tags 42-64 as provenance
(50 and 56 twice). `populate_dim_proj_in_solved` fills only `None` (7636) and `to_proj` reads any
present id as a projection (7784, 7837). Shapes are re-identified by `fresh_row_proj`
(tensor/shape.ml:3935-3937), so a tag reaches `to_proj` only if minted in the local solve of
`derive_projections` (shape.ml:4152-4158). Tags with `d > 1` are minted at 6083, 6094, 6413.

##### Proposed change
A test (or a debug check) that no `Proj_id` below 65 minted by `get_dim` reaches
`get_proj_equations`. Independently of the outcome, give site tags their own field or type.

##### Done when
- The test states whether a tag can reach projection inference.

#### Does a closed row against an `Exact` of another length raise `Invalid_argument`?
- Findings: ROW-D5
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
tensor/row.ml:2414-2416 runs `List.map2_exn exact_dims (beg_dims @ dims)` with no length check; it
is reached from `apply_rows_constraint` (2071) when `rows_to_row_or_vars` finds no row variable
(1650-1665). The multi-variable path checks (2074-2081).

##### Proposed change
A test: `wrap ~l ~b:[2] ~o:[3]` over a three-axis array (`Exact` minted at tensor/shape.ml:1906).
Expected: a `Shape_error`; by reading: `Invalid_argument`. Fix: a length check raising
`Shape_error`.

##### Done when
- The test exists and the refusal is a `Shape_error`.

#### Can `assert (not stored)` fail in `apply_row_constraint`?
- Findings: ROW-D6
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
tensor/row.ml:2370: when the store phase updates a stored constraint (2255-2263), `stored` and
`updated` are both true, the first discharge arm (2266) does not fire, and a conjunction that is an
`Exact` no longer than the row's flanks reaches the assert. Line 2256 compares against the
unsubstituted `bounds.constr`.

##### Proposed change
A hand-built test: row `{ dims = [a]; ..v.. }`, stored `Exact [Var x]` on `v`, then `Exact [3; 5]`.

##### Done when
- The test states whether the assert is reachable.

#### Are an open row's flank axes ever equated with the `Exact` dims they consume?
- Findings: ROW-D7
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
For an open row, tensor/row.ml:2368-2384 is the only code that equates flank axes with the dims of
an `Exact` constraint. With the row variable unsolved, 2220-2243 store the reduced constraint with
`stored = true, updated = false`, and 2266 returns before that arm. `reduce_row_constraint`
(1612-1621) drops the flank positions without emitting equations, and so does the late path
(6307-6308). By reading, `Exact [2; 5]` against `{ dims = [Dim 7]; ..b.. }` stores `Exact [2]` on
`b` and never compares 7 with 5.

##### Proposed change
A test: `wrap ~l ~o:[7]` over a 2x5 array with the batch row open; expected a `Shape_error`. Also
the hand-built `Rows_constr` at `Stage1`. If inference accepts, emit the flank equations where the
constraint is reduced.

##### Done when
- The test states whether inference accepts the mismatch, and where it is refused if not.

#### Which `is_in_param` rule do Var/Var bounds intend, and may a bound erase the `Total_elems` mark?
- Findings: ROW-D8, ROW-12
- Class: suspected defect; ROW-12 is (b) own decision, gated on this
- Suggested milestone: v1.3.1

##### Problem
With both variables bound, `solve_row_ineq` gives the result `is_in_param = iip1 || iip2`
(tensor/row.ml:5140) and `solve_dim_ineq` gives `iip1` (4470); with only the operand bound both
give the result the operand's flag (4415, 5106). In the dim solver the flag therefore depends on
whether the result already had an entry. Every `solve_dim_ineq` rebuild writes
`has_uniq_constr_unless = None` (4356, 4416, 4428, 4471, 4483, 4531, 4610), erasing the mark set by
`mark_total_elems_vars` (1540-1551) and read by `can_guess_dim_to_one` (5517).

##### Proposed change
A hand-built test of `Dim_ineq { res = a; opnd = p }` with `p` a parameter axis, once with `a`
fresh and once with `a` already bounded. State the intended rule for both. Then the four Var/Var
arms of each solver collapse to one (190 -> about 60 and 145 -> about 50 lines).

##### Done when
- The rule is stated beside both blocks and pinned by the test.

#### `depth > 16` drops its constraint if it ever fires
- Findings: ROW-D9
- Class: suspected defect (by reading unreachable)
- Suggested milestone: v1.3.1

##### Problem
tensor/row.ml:2066 and 2195 return `([], env)` when `depth > 16`: the constraint is neither applied
nor retained. By reading the guard cannot fire short of about ten nested recursions through 6229.

##### Proposed change
Remove it with the issue on underived bounds; no test.

##### Done when
- The guard and, if unused afterwards, the `~depth` parameter of both functions are gone.

#### Can a `Strided_var` total reach `get_proj_equations` with an indivisible `coeff`?
- Findings: ROW-D10
- Class: suspected defect (reader-suspected, not re-derived by the editor)
- Suggested milestone: v1.3.1

##### Problem
tensor/row.ml:7958 is `else assert false` under `(* TODO: check if this is correct *)` (7923); it
fires when `coeff % (known_product * denom) <> 0`. Both minting sites have `denom = 1`
(tensor/shape.ml:1255, 2524), so it needs a non-empty `divided_by` whose product does not divide
`coeff`. The neighbouring asserts (7920, 7927) hold only for an environment closed through Stage 7.

##### Proposed change
A test with such a total; replace the assert by a `Shape_error` or state why it cannot occur.

##### Done when
- The TODO is resolved either way.

#### Is the placeholder `_` an ordinary shared label?
- Findings: SHP-D1
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
`_` in a spec becomes `Label "_"` (tensor/lexer.mll:36, 59; tensor/parser.mly:106-107) and both
elaborators treat every label alike, `Hashtbl.find_or_add dim_var_env name`
(tensor/shape.ml:1112-1113, 5540-5541). By reading, two `_` axes of one spec share a dimension
variable. tensor/shape.mli:56-57 and docs/syntax_extensions.md:518 say `_` "is not a variable".

##### Proposed change
A test: `x ++ "__ => 0"` on a 2x3 tensor. Then either mint a fresh variable per `_` or correct both
documents.

##### Done when
- The test pins the behaviour and the two documents agree with it.

### Drafts: the four backends

#### CUDA and HIP share their driver runtime through small functors over one `Cuda_like_driver` signature
- Findings: BE-1, BE-2 (step 1), BE-3, BE-5, BE-12
- Class: (a) L in total; five PRs of S or M each
- Suggested milestone: v1.3.1

##### Problem
`arrayjit/lib/hip_backend.ml` is a hand-maintained copy of the runtime half of `cuda_backend.ml`.
After renaming API names (`H.` -> `Cu.`, `hiprtc` -> `nvrtc`, ...), 842 of its 1,596 code lines
(53%) are line-identical to the same-named CUDA definition; 243 lines sit in definitions that are
fully identical and 405 in definitions at least 80% token-similar. The largest pairs: `Slab`
(cuda 72-151, hip 67-149), graph capture and `sequence_segments` (cuda 1780-1911, 1926-2112; hip
709-821, 1844-2019), kernel-argument marshalling and the launch back-off (cuda 1473-1509,
1638-1660; hip 1671-1693, 1719-1741), transfers (cuda 525-580; hip 898-947). The effective
graph-capture predicate is read four times (cuda 1930, hip 1848, cuda_like_config.ml:149, 357).

##### Proposed change
1. `Ir.Cuda_like_driver.S`: the common subset of cudajit and hipjit, plus `error_status_name :
   exn -> (string * string) option`, a peer-copy adapter and the attribute enum spelling.
2. `Cuda_like_slab.Make(D)`; 3. `Graph_capture.Make(D)(Hooks)` with hooks for enter/leave capture,
   after-launch, refused-launch and the reservation description; 4. launch-argument marshalling,
   the back-off loop and transfers; 5. one reader for the graph-capture predicate and the constants
   both files restate (`launch_memory_backoff_seconds`, `max_cached_graphs`).
Not one `Make(Driver)` for the whole backend: module lifetime, compile options and concurrency,
scratch models, host page-locking, the HIP timing probe, tensor-core arms and failure
classification differ for measured reasons and stay local (382 HIP-only, 277 CUDA-only lines).

##### Done when
- Each functor has a fake-driver test in the cc suite (as `test/operations/kernel_code_cache.ml`
  fakes a compiler).
- `dune build @check` is green on a host without either toolkit (the `arrayjit/vendor_stubs/`
  stand-ins type-check both backends).
- `@lifecycle`, `@routine-logging`, `gpu_kernel_cache`, `cuda_launch_reservation` and the
  resource-fault-injection tests are unchanged on a CUDA box and a HIP box, per PR.

##### Notes
New modules of a gated library must be added to the `typecheck/dune` of
`arrayjit/vendor_stubs/{cudajit,hipjit}/`; modules placed in `ir` need no stand-in. Graph capture
is tied to launch by a domain-local key (`capture_depot` cuda 1541, `capturing` hip 1669): it
moves with the functor or becomes a hook.

#### One cached batch-compile helper serves cc, CUDA, HIP and Metal, and `Compile_driver.drive` is gone
- Findings: BE-4, BE-7, BE-8
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
The cached batch compile is written four times: cc_backend.ml:2185-2263, cuda_backend.ml:1281-1414,
hip_backend.ml:1410-1520, metal_backend.ml:2122-2152 with 2217-2280. Each derives the artifact name,
writes the full source, tests whether the kernel code cache applies, compiles groups as `<name>` or
`<name>.part<k>`, builds keys, calls `Kernel_code_cache.resolve` and attributes failures. Their
cache-less ancestor `Compile_driver.drive`/`compile`/`compile_batch` (c_syntax.ml:11681-11732) has
no production caller; only arrayjit/test/test_backend_compile_driver.ml uses it. Around it,
`codegen_capabilities` (4 copies), `routine_name_probe` (3), `kernel_cache_capacity_bytes` (4),
`write_source_artifact` (4) and the compiler-rejection report with the literal stage `"compiler"`
(4) repeat per backend.

##### Proposed change
Replace `drive` by one helper beside `Compile_driver.render_batch`, taking `options_of_source`, the
vendor `compile_program`, the artifact extensions and optional `concurrent` and `diagnose` records.
Keep today's differences as explicit parameters, not as one unified behaviour: the empty-prefix
name (`"batch"` on Metal only), whether the cache-off path takes the compile lock (not on cc),
what stale artifacts are cleared (none on cc, parts only on Metal), `always_lock`, cc's
`output_dlls_in_build_directory` conjunct, and options keyed before (HIP) or after (CUDA)
conditional includes.

##### Done when
- `kernel_code_cache`, `kernel_cache_key_wrapping`, `gpu_kernel_cache`, `deferred_hit_compiles`,
  `cc_kernel_outline`, `compile_failure_declines` are unchanged on cc and Metal, then on a CUDA box
  and a HIP box.
- `test_backend_compile_driver` is deleted or re-pointed at the new helper.
- No backend spells the stage name `"compiler"`; message bytes are unchanged.

##### Notes
Order: cc and Metal first (both run on the Mac), CUDA and HIP as the last PRs. Making the three
drifted behaviours uniform is a separate, behaviour-changing decision (see the two questions on
artifact names and stale part files).

#### CUDA and HIP builtins come from one table parameterised by the vendor prefix
- Findings: BE-6
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem
`builtins_cuda.ml` (657 lines) and `builtins_hip.ml` (758) share 76 keys; 66 entries are
byte-identical and the other 10 differ only in `__nv_` versus `__hip_`. A whole-file diff after that
rename leaves 75 CUDA-only and 176 HIP-only lines, so 582 lines exist twice. Three generators used
only by these two tables (`cuda_like_extrema_builtins`, `cuda_like_sat01_builtins`,
`cuda_like_power_builtins`, builtins_cc.ml:144-281) live in the C table's file.

##### Proposed change
A `Builtins_cuda_like` table as a function of the vendor prefix, holding the shared entries and the
three generators; `Builtins_cuda.builtins` and `Builtins_hip.builtins` become that table plus their
deltas (CUDA: `ocannl_cp_async4/8`, `ocannl_cp_async_wait_all`; HIP: the fast-math wrappers, the
guarded fp8/half/bf16 narrowing, `htanh_approx`; `ocannl_shfl_xor` differs in both).

##### Done when
- `test/operations/cuda_like_builtins_emulation` and `arrayjit/test/test_shared_builtins` are
  unchanged on any host.
- The emitted preludes are byte-identical: the CUDA and HIP text routes of
  `codegen_text_inventory` pass on their boxes without a re-promote.

##### Notes
Entry order is observable in emitted preludes; keep it. Each builtins table is its own dune library
(`arrayjit/lib/dune` 262-288), so the shared table needs a stanza or a place in `builtins_cc`.
Coordinate with #2618, which scans the same tables.

#### GPU codegen text and limits that need no device live in device-free modules
- Findings: BE-10, BE-13, BE-14, BE-16, BE-24, BE-27
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem
Pure code still sits where only a box with the toolkit runs it: the wmma and rocWMMA line builders
(cuda_backend.ml:736-757, 966-992, 1103-1124; hip_backend.ml:1034-1044, 1099-1143), CUDA's
`hardware_limits` constants (cuda_backend.ml:2256-2475; HIP's are in `Hip_limits`), HIP's scratch
arithmetic (hip_backend.ml:1585-1600). Metal keeps 285 lines of MMA text in the backend
(metal_backend.ml:1269-1553) while `k_loop_lines` is in metal_mma.ml. In `cuda_like_config.ml`,
eight `Relu_gate` arms repeat one shape (642-710, 776-797) and the file has no `.mli`.
`Hip_limits.all_rdna_wave32` is re-derived at hip_backend.ml:397-404, and device attributes are
queried on every compile (413-420).

##### Proposed change
Move the builders to `Cuda_mma`, `Hip_mma` and `Metal_mma` (Metal's one device read, line 1404,
becomes a `~mma_available` argument); add `Cuda_limits`; move the scratch arithmetic to
`Hip_limits` and compute one HIP device summary; fold the `Relu_gate` arms; add
`cuda_like_config.mli` naming the dialect contract; test `!active` before building the record in
`Cuda_mma.record_ptx_compile`.

##### Done when
- Emitted text is unchanged: `cuda_mma_arms`, `mma_format_arm_tables`, `test_cuda_like_config`,
  `op_table_compile`, `hip_ranking_rates` on cc; `@metal-codegen` on the Mac; the CUDA and HIP text
  routes on their boxes.
- The moved builders have cc-run pins.

##### Notes
Whether Metal's whole `C_syntax_config` joins `ir` (it has no `Me.` reference) is a separate
decision (BE-21). Leave `warp_size` and `wave = 32` alone until #2567 is decided.

#### `Slab_alloc.alloc_pool` takes only what backends use, and verified dead backend code is gone
- Findings: BE-26, BE-28, BE-34, BE-35
- Class: (a) S
- Suggested milestone: nitpick

##### Problem
`alloc_pool`'s `?mode` and `~alignment` (backend_intf.ml:1848) are ignored by all five
implementations (backend_impl.ml:156, cuda_backend.ml:85, hip_backend.ml:83, metal_backend.ml:306,
lowered_backend_missing.ml:35); `Metal_backend.Impl.storage_mode_of_pool` exists only so two tests
can check that the argument stays ignored. Dead at c240f2fd8, each verified by grep:
`no_device_backend_missing.ml(.mli)`; `_cuda_properties`; `_suspended` (both GPU files); the
`set_builtins_in` field with `set_builtins_for_device`; `initialized_devices` (its membership test
is always false); `Dialect.extra_blacklist` (`[]` at 2 library and 8 test sites). Exports without
users: `Cuda_mma.{arm_reloads_operands, m16n8k16_spelling, configured_ptx_target, arm_accumulator}`,
`Cc_backend.signing_retry_pause`, `val split_settings`.

##### Proposed change
Remove the two parameters and their arguments (backends.ml:686, 1144, 1695), the export and the two
Metal tests; delete the dead definitions and the unused exports.

##### Done when
- `dune build @check` is green on a host without the GPU toolkits.
- `test_slab_free_on_grow`, `test_cuda_like_config`, `backend_facts` are unchanged.
- The `METAL_HEADERS` builtin (builtins_metal.ml:4-5) is removed only after a Metal render confirms
  nothing selects it.

##### Notes
`Cuda_backend.with_select_rendering` is NOT dead: bench_cuda_select.real.ml under
benchmarks/runners/ocannl/ calls it. The edits to the two gated files still need a run on a CUDA
box and a HIP box.

#### `cc_backend.ml` and `metal_backend.ml` are split along their seams
- Findings: BE-9, BE-11, BE-17, BE-18, BE-19, BE-20, BE-22
- Class: (a) L in total
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`cc_backend.ml` (2,354 lines) is six acyclic groups in one file: toolchain probes (17-722), pool
policy (724-845), identity (847-1188), compile and load (1190-1776), syntax config (1778-2095),
cache and link (2097-2354). `c_compile_and_load` (1435, 343 lines) is seven sequential steps.
Injected probe answers are threaded through twelve `X_with ?probed_x` pairs ending in
`codegen_tag_with`'s 11 optional arguments, for one test. The narrow-precision bridge is spelled
three times in each of `ternop_syntax`, `binop_syntax`, `unop_syntax` (1868-1935, 1958-2005,
2068-2094). `metal_backend.ml` holds its runner and slab (21-387) ahead of `Impl`.

##### Proposed change
Move-only: `Cc_toolchain`, `Cc_pool`, `Cc_identity`, `Cc_compile`, with `Cc_backend` re-exporting
its current interface; `Metal_runner` for the runner and slab. Then: a `probes` record with a
default, `c_compile_and_load` as seven functions over a small record, one `bridge` helper.

##### Done when
- `cc_backend.mli` is unchanged, so the tests that reach `Context.Cc_backend.x` are untouched.
- `schedule_cache_key_continuity`, `cc_load_refusal_classes`, `cc_toolchain_attribution`,
  `cc_temp_ownership`, `cc_kernel_outline`, `accum_width`, `cc_half_excess_precision` and the cc
  rows of `codegen_text_inventory` are unchanged.
- `@test/operations/scans` is green.

##### Notes
Path-keyed checks to re-point: `test/support/codegen_stage_modules.ml:15-24`,
`test/operations/cache_key_agreement.ml:1169` (keys on `"cc_backend.ml"`),
`test/operations/marker_backend_vocabulary.ml:301-311`. `include
Backend_impl.No_device_buffer_and_copying ()` (cc 12) is generative and stays in `Cc_backend`. A
new module of the Metal library is added to `arrayjit/vendor_stubs/metal/typecheck/dune`.

#### Decide one exception type for bad settings, bad device ordinals and nodes missing at link
- Findings: BE-29
- Class: (b) own decision
- Suggested milestone: v1.3.1

##### Problem
A bad configuration value reaches the user as `Failure "Int.of_string"` (cc_backend.ml:18, 646,
704, 830, 1632), as `Invalid_argument` (cc_backend.ml:410, 514, 580, 708, 790;
compiler_options.ml:253; cuda_mma.ml:1057) or as `Utils.User_error` (cc_backend.ml:975, 2166;
metal_backend.ml:2198). A device ordinal past the last device raises `invalid_arg
"Exec_as_cuda.get_device N: not enough devices"` (cuda_backend.ml:395, hip_backend.ml:847), naming
a module that no longer exists. A node missing from the context at link is `User_error` on cc
(2315), `Failure` on Metal (2501) and `Option.value_exn` on CUDA (1644).

##### Proposed change
Decide whether all three are `Utils.User_error`; if so, route the setting parses through one
`Utils` helper and reword the ordinal message.

##### Done when
- One documented exception per case; arrayjit/test/test_backend_selection.ml:32 is re-promoted.

#### Does a batch with no common name prefix write artifacts with an empty name on cc, CUDA and HIP?
- Findings: BE-D1
- Class: suspected defect
- Suggested milestone: nitpick

##### Problem
The artifact name of a batch is the common prefix of its kernel names with underscores stripped
(cc_backend.ml:2197-2201, cuda_backend.ml:1294-1298, hip_backend.ml:1422-1426). Metal alone falls
back to `"batch"` when that prefix is empty (metal_backend.ml:2138). On the other three the name
would be `""`, so two such batches would share `build_files/<exe>/.c` (or `.cu`, `.hip`).

##### Done when
- A cc test compiles a batch of two routines with disjoint names under
  `output_debug_files_in_build_directory=true` and shows which file is written; if confirmed, the
  fallback becomes one rule in the shared helper.

#### Does cc leave stale `<name>.part<k>.c` artifacts from earlier compiles of the same name?
- Findings: BE-D2
- Class: suspected defect
- Suggested milestone: nitpick

##### Problem
CUDA, HIP and Metal clear the part artifacts an earlier compile of the same routine name left
(cuda_backend.ml:1311-1329, hip_backend.ml:1441-1459, metal_backend.ml:2217-2226). cc writes
`<name>.part<k>.c` (cc_backend.ml:2214-2216, 2123-2147) and never removes them, so the debug
directory can show parts that belong to no current compile.

##### Done when
- A cc test compiles one name twice in a process with different miss sets and lists the directory;
  if confirmed, cc clears parts the way Metal does.

#### Which bound does `cc_vector_registers` mean: 256 or 64?
- Findings: BE-D3
- Class: suspected defect
- Suggested milestone: nitpick

##### Problem
cc_backend.ml:705-710 rejects `cc_vector_registers > 256` with the message "expected -1 (auto) or a
count from 0 to 256", under a comment that says "No vector register file has more than 64
registers; a count past that is a typo". Code and comment disagree, and the project rule is that a
limit corresponds to a hardware limit.

##### Done when
- The guard, its message and its comment state the same bound, or the guard is removed.

### Drafts: the lifting tier

#### Comment for #852: measured touch-list, the Autotune name, a staging step that shrinks the move
- Findings: CTX-2, CTX-3, CTX-4, CTX-5, CTX-6, CTX-19
- Class: (b) #852
- Suggested milestone: v1.3 (compiler architecture)

**Audit update (codebase audit 2026-12, master c240f2fd8): the cut still holds, the touch-list
does not, and staging `Backend.compile` first would shrink the move.**

**1. Closed from below: re-verified.** On comment-stripped sources the only code references to
`Assignments` from `ir` modules other than assignments.ml are backend_intf.ml:2459
(`Backend.compile`'s `Assignments.comp`) and lowering_reuse.ml:8 (`owner.asgns`, with
lowering_reuse.mli:37). autotune.ml names `Context`, `Ir.Assignments` and `Ir.Lowering_reuse` only
at 13560-13582 (`Context_driver` and the `include`). `Autotune.Driver` is 5 types and 44 values.

**2. Touch-list, measured with `git grep`, replacing "~15 test files plus one ppx golden".**
- `Ir.Assignments`: 830 references in 289 files. test/operations 363 in 222 .ml files (plus 2
  goldens), test/ppx 291 in 3 goldens, tensor 44 in 7, lib 27 in 7, test/training 22 in 16,
  benchmarks 16 in 9, bin 10 in 6. 167 files reach it through a one-line
  `module X = Ir.Assignments` alias, so the rename is scriptable and mostly one line per file.
- `arrayjit.context`: 614 dune lines (test/operations/dune 508, test/einsum 30, test/training 19,
  arrayjit/vendor_stubs 19, bin 10, benchmarks 9, arrayjit/test 6). `arrayjit.autotune`: 200.
- `Ir.Backend_intf.Backend` (the module type): 24 files (test/operations 12, test/einsum 7,
  test/training 3, test/support 1, lib/parallel.ml:142).
- Re-exports that exist only because the library is wrapped around context.ml: `Context.Cc_backend`
  44 references in 28 files (retires with the cc_backend library split), `Context.Builtins_cc` in
  7 sources (`arrayjit.builtins_cc` is already a public library; can go now).
- Scan sources and goldens that pin the moving paths: marker_backend_vocabulary.ml,
  provenance_tag_inventory.expected, label_dispatch_scan.ml:139-146, env_var_deps.expected,
  ll_test_scan.ml, ll_test_ratchet.ml, ll_test_scan_cases.ml, cache_key_agreement.ml,
  test/support/codegen_stage_modules.ml, digest_completeness.expected,
  codegen_text_inventory.expected, local_host_access.ml; 24 lines of test/operations/dune name
  `arrayjit/lib`.
- Stale in "Mechanical tail": arrayjit/test/test_vectorized_codegen.ml no longer builds comps (it
  links arrayjit.ir and arrayjit.ll_builders, arrayjit/test/dune:290-295). The arrayjit tests that
  link `arrayjit.context` are five (arrayjit/test/dune:251, 420, 447, 457, 479).

**3. The Autotune name.** `Autotune.<member>` occurs 5,297 times in 235 test files, but only the 17
items of `Make`'s result signature (autotune.mli:4285-4921: `tune`, `tune_deferred`,
`time_routine`, `model_default`, `seeded_default`, `untuned_compile`, ...) leave arrayjit with
`Context_driver`. Those have 592 references in 158 files (test/operations 433 in 114, benchmarks 68
in 23, lib 42 in 4, bin 23 in 3, test/support 17 in 7, test/training 8 in 6, tools 1). Either those
call sites are renamed to wherever the instantiation lands, or arrayjit's module is renamed and the
upper tier defines `Autotune` as its include plus the instantiation, which changes no caller. The
cross-file `include` question for the scans (comment of 2026-11-02) applies either way.

**4. Proposal: stage `Backend.compile` in place first, as #1754 did for the driver.**
`Raise_backend.compile` (backends.ml:1383-1551) consults its comp in two spans: the lowering head
(1386-1415: `lower_assignments`, the `?reuse` cell, `get_name_exn`) and the prior-context demand
(1507-1542: `Assignments.context_nodes ~plc`, `comp.embedded_nodes`, `collect_mentioned`, the
`Noop` test). Everything between, and all of `link`, `link_delta`, `link_floor`, works on
`Low_level.optimized`. Four optional arguments exist to skip a stage the signature fuses:
- `?prelowered` skips lowering, and with it the covering-zero elision and the lineage fork;
- `?reuse` replaces lowering by a private copy of a snapshot and excludes `?prelowered` by
  `invalid_arg` (backends.ml:1403-1404);
- `Context.compile_outcome ?retain` with `relink_outcome` re-separates the link, once, through a
  closure (context.ml:1408-1435);
- `~probe` on `link_delta` / `link_floor` selects plan versus plan and trial allocation.

Staged shape: `lower` (comp tier: today's `Backends.lower_assignments`, which
`Context.lowered_for_decisions` already calls, returning the lowering and the comp's prior-context
demand as node sets); `compile_lowered` (lowering, bindings, demand, `?lowered_transform`,
`?floor_domain` and an explicit as-written flag for the zero elision, giving code); `link`.
`Context.compile` stays as their composition, so the 53 test/operations files that pass
`~prelowered` do not change.

What it buys: `module type Backend` names neither `Assignments` nor `Lowering_reuse`, so the
"backend_intf split" item disappears; `Raise_backend` and the registry are comp-free, so
backends.ml can stay whole in arrayjit beside the selects and schedulers (extending the 2026-10-29
"keep backend selection in arrayjit" revision); and the move is assignments.ml, context.ml,
memory_budget.ml, `lower` with the composition (under 100 lines of today's backends.ml) and
autotune.ml:13560-13582. #1755's reference driver then sits on the real lifted backends instead of
re-implementing transfers and allocation, and #2598 gets the demand as an explicit argument.

What it costs (a design change, not a mechanical one):
- the demand filter forces placements after codegen (`is_in_context_force` inside `context_nodes`,
  assignments.ml:240-261), so `context_nodes` splits into a comp-only candidate set and a filter
  that still runs where backends.ml:1507 runs today;
- `Autotune.Driver` changes: `type reuse`, `reuse_create`, `reuse_reseed` and `?reuse` leave, a
  lowering held by the search enters; `Lowering_reuse`'s audit and disable seams
  (autotune_lowering_reuse.ml, autotune_lowering_reuse_drift.ml) and the `Compile_cost.time_lower`
  attribution of the copy need a home;
- the per-kernel compile census is read at the link (context.ml:1366-1368), so an unlinked-code
  stage must say which bracket owns it.

If the proposal is declined, the smaller refinement stands: `Add_device` (backends.ml:988-1157) and
the wedge-guard and init-deadline wrappers (1186-1248, 2362-2372) name no `Assignments` and belong
below the cut beside schedulers.ml, so that arrayjit exposes five complete `Lowered_backend`s.

**5. Suggested order.**
1. Before, no decision needed: split the device description out of backend_intf.ml (separate
   issue; that file stays in arrayjit under every layout) and land the small clean-ups of
   backends.ml and context.ml. Those two files move whole, so anything merged before the quiet
   window costs the move nothing; nothing may be open during it.
2. Before, in place: the staging of item 4 (or the decision against it), then the layout choice
   and the Autotune name of item 3.
3. With the move: the scripted renames and path pins of item 2; optionally the move-only split of
   context.ml along its seams (ledger types 19-622; compile-time lineage rules 657-711 and
   924-1324; compile and link; run 1445-1880; observability and release 2058-2567; host transfers),
   which re-promotes the same pins; a driver submodule in context.mli (34 of its 79 vals are
   `Autotune.Driver` members under the same names).
4. After: the execution-ledger regrouping, decided together with #1742; #1755. For #1755: 51 of
   the 57 code lines of context.ml that name `Asgns` sit before line 1300, so run, release, host
   transfers and copy are the nearly comp-free part a reference driver can borrow.

#### backend_intf.ml holds backend plumbing only: the device description is its own module
- Findings: CTX-1
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
Lines 138-1839 of arrayjit/lib/backend_intf.ml (1,700 of 2,551) define what the compiler asks
about a device: `mma_capability`, `hardware_limits` (414-826), `codegen_capabilities` and its
fingerprint, `backend_facts` with the four literals and the select-blend override, `Limits_key`,
`limits_key`, `untimed_limits`, `reporting_limits`, `parse_static_properties`, the SIMD lane choice.
On comment-stripped code this range references only Ops, Numerics, Vector_file and Register_tile,
and nothing defined in lines 10-137. Its readers are schedule.ml, sketch_families.ml,
cost_model.ml, schedule_cache.ml, the `*_mma.ml` files, c_syntax.ml and autotune.ml. Because the
range shares a file with the buffer and lifecycle state and the module types, those modules depend
on Task, Lowering_reuse and Assignments through `Backend_intf`. The file has no .mli, so the DLS key
`select_blend_override` (1378) is public and exempted at test/operations/dead_export_scan.ml:58.

##### Proposed change
Move 138-1839 to `arrayjit/lib/device_description.ml` (move-only) with an .mli that hides
`select_blend_override`; backend_intf.ml keeps `include Device_description`, so no reference
changes. Re-attach the two doc comments stranded at 1810-1839 to `simd_reduce_lanes_for` (1793)
and `simd_lanes_for` (1775).

##### Done when
- `dune build @check` and `dune build @test/operations/scans` pass.
- runtest-limits_field_classes, runtest-backend_facts and runtest-schedule_cache_key_continuity
  pass with only the path text below re-promoted.
- The `Backend_intf.select_blend_override` exemption is gone from dead_export_scan.ml.

##### Notes
Path-keyed readers to re-point: limits_field_classes.ml:1412-1453 (basename and three claim
strings) with limits_field_classes.expected lines 11, 15, 16, 44, 48, 49;
test/support/refusal_control_manifest.ml:665-670; refusal_control_scan_cases.expected:438-443;
arrayjit/lib/dune:136 (modules list). c_syntax.ml still needs `Backend_intf` for `kparam_source`,
and autotune.ml for `link_floor`. Independent of #852: the range stays in arrayjit under every
layout discussed there.

#### Raise_backend holds only effectful code: planners outside the functor, helpers stated once
- Findings: CTX-8, CTX-9, CTX-12
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
`Raise_backend` (arrayjit/lib/backends.ml:1250-2175) is 926 lines. About 330 of them are pure
planning that reaches the device only through `device_facts ()`, `Device.hardware_limits ()`,
`context.ctx_buffers` and `find_constant`: `fixed_store_cliques`, `floor_nodes`,
`check_floor_nodes` (1276-1360), `group_layout`, `plan_group`, `plan_delta` (1553-1672),
`floor_layout` (1727-1798). The file's own "shared layout head" (223-445) already holds such code
outside the functor. Cleanup patterns are spelled out per site:
`Resource_fault_injection.hit ~artifact:(Pool {..})` at 11 sites (539 .. 2247); an
unwind-with-wedge block at 598-618, 1925-1935, 1950-1958, 2071-2084; `init_from_host` (706-748)
and `init_from_device` (834-891) share one skeleton; `free_pools_continuing` (962-979) and
`Context.release_minted` (context.ml:2421-2434) re-implement `Backend_impl.attempt_each`
(backend_impl.ml:220-226). `floor_nodes` (1297-1303) spells `Lowering_reuse.private_copy` inline.

##### Proposed change
Hoist the planners to top-level functions taking facts, limits and the buffer and constant lookups
as arguments. Add `hit_pool` and one `unwinding ~cleanup` combinator next to
`raise_wedged_cleanup`; call `attempt_each` from the two folds. Optionally extract `finalize`'s
per-pool body (2220-2255) and `allocate_delta`'s logging tail (1878-1899).

##### Done when
- `Raise_backend` contains compile, the allocation and probe functions, and link.
- link_delta_parity, memory_budget_planner, release_hooks_concurrent_retry and the resource-fault
  tests (25 test/operations files using `Resource_fault_injection`) pass with unchanged goldens.

##### Notes
Keep the hoisted functions in backends.ml, or re-promote provenance_tag_inventory.expected (it pins
placement-site tags by file and function, lines 25-29). Land before or after #852's quiet window,
not during it.

#### Context states its small contracts once: no timing flag on run, a census record
- Findings: CTX-10, CTX-11, CTX-13, CTX-14, CTX-20
- Class: (a) S
- Suggested milestone: v1.3 (compiler architecture)

##### Problem
- `Context.run ?timing` (arrayjit/lib/context.ml:1838-1845) skips `check_accumulation_resets` and
  `check_persisted_writes` when set; one caller sets it (autotune.ml:7362).
- The compile census is a 7-tuple (context.ml:634-641) built at 1357 and 1396 and destructured by
  position at 721.
- `link_delta` and `link_floor` are defined at backend_intf.ml:2404-2439 and their field lists are
  restated at context.ml:3256-3262, 3279-3287 and context.mli:920-926, 965-973 only to add `equal`.
- `Backends.wrapped_context` exposes five constructors (backends.mli:213-218) that nothing outside
  backends.ml uses.
- `Context.Builtins_cc` (context.ml:9) re-exports a module that is its own public library
  (`arrayjit.builtins_cc`); 7 sources use the re-export.

##### Proposed change
Split `run` into its checks and a dispatch-and-record function; `run` composes them and
`Autotune.Driver` takes the second (autotune.ml:7292, autotune.mli:4247). Make the census a record.
Derive `equal` at the definition in backend_intf.ml. Make `wrapped_context` abstract. Link
`arrayjit.builtins_cc` in the seven users and drop the re-export.

##### Done when
- No `?timing` argument on `Context.run`; test_execution_deps and autotune_arm_containment pass.
- link_delta_parity passes (`Context.equal_link_delta`, `Context.equal_link_floor` still exist).
- `dune build @check` passes; cc_march_census, cuda_like_builtins_emulation and
  metal_builtins_emulation pass.

##### Notes
`Context.Cc_backend` must stay until #852's cc_backend library split (44 references in 28 files).

#### The lifting tier carries no dead surface and no doc comment naming a missing symbol
- Findings: CTX-15, CTX-16
- Class: (a) S
- Suggested milestone: nitpick

##### Problem
- `No_device_backend_missing` (arrayjit/lib/no_device_backend_missing.ml, 42 lines, plus a 5-line
  .mli) is named only by arrayjit/lib/dune:345.
- `get_debug_info : device -> Sexp.t` (backend_intf.ml:2332) has six implementations
  (schedulers.ml:308, 376; cuda_backend.ml:2595; hip_backend.ml:2324; metal_backend.ml:815;
  lowered_backend_missing.ml:105) and no caller.
- `Resource_fault_injection.is_async_sync_point` is exported and used only at its own line 137.
- backends.ml:1798 cites `{!Backend_utils.plan_pool_segments}` (no such module); context.ml:2763
  describes a `[transfer]` binding that does not exist.
- alloc_census.mli:12 names an `[allocate]` that is `upload_slot` (backends.ml:643); lines 23-25
  say hip and metal leave the module counter at zero, but hip_backend.ml:572 and
  metal_backend.ml:2029 call `count_module_loaded`; alloc_census.ml:40-41 says the shared seam
  re-records the merge slab, which its .mli (17-20) correctly denies.

##### Proposed change
Delete the dead module and the dead signature member with its implementations; drop the export;
correct the five comments.

##### Done when
- `dune build @check`, `dune build @test/operations/scans` and `tools/fmt-check.sh` pass.
- `git grep -w get_debug_info` and `git grep -i no_device_backend_missing -- arrayjit` are empty.

##### Notes
`get_debug_info` is the kind of member #1833's interface census would report; it can go now.

#### Lifting-tier comments state invariants, and context.mli is ordered by audience
- Findings: CTX-17, CTX-18
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem
backend_intf.ml, backends.ml, context.ml and context.mli cite issues on 163, 86, 143 and 108
lines. Most are pointers a reader needs, but 57 lines narrate history ("review round 3", "(PR #140
round 6)" at backends.ml:1451, "multi-streaming was removed" at backends.ml:535 and 575, "(Codex P2
on PR #256)" at context.ml:3018). The retired multi-stream design survives as vocabulary: `runner`
is documented "Interface to a stream driver" (backend_intf.ml:1922), three backends name their
device types `Device_stream`. `hardware_limits` field docs carry measurements (backend_intf.ml
440-447, 783-804) and schedulers.ml:20-34 a calibration run with a machine-local path (28).
context.mli puts three audiences in one flat namespace: of 79 vals about 20 are the user API, 34
are `Autotune.Driver` members under the same names, 21 are test-only diagnostics; `compile`
(220-303) and `run` (393-463) list their refusals as "Also refuses ..." in merge order.

##### Proposed change
Wording and order only. Rewrite history sentences as present-tense invariants or delete them;
rename the stream vocabulary; move measurements to the literal that sets each value, leaving the
contract in the field doc (backend_intf.ml:627-628 is the model). Reorder context.mli into
sections by audience (running computations; placement decisions; for the autotuner; link-cost
probes; diagnostics and test seams) and bullet the refusals of `compile` and `run`.

##### Done when
- `tools/fmt-check.sh` passes; no golden changes (refusal texts are untouched).
- The wording grep `used to|no longer|review round|retired|since gh-|Codex|PR #` over the four
  files finds only sentences that state a present constraint.

##### Notes
Do the backend_intf.ml part after the device-description split, not concurrently. A driver
submodule for context.mli is #852's, not this issue's. Overlaps the interface-docs issue drafted
for autotune.mli; file as one if preferred.

#### Does Backends.score_footprint leave alias candidates on the lowering it scores?
- Findings: CTX-D1
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
`Backends.score_footprint` (arrayjit/lib/backends.ml:402-445) says scoring "must not mutate the
routine's own traced store" (411-412) and copies the store, but it calls `plan_alias_spans`, which
under `buffer_aliasing=true` adds every eligible node to the caller's
`lowered.optimize_ctx.alias_candidates` (213), and `alias_eligible` forces placements on the same
context (185, site "45:export-span"). Registered candidates make codegen drop `restrict` on their
kernel parameters (comment at 164-167). `Memory_budget` scores hermetic forks
(memory_budget.ml:63), so it is unaffected; benchmarks/runners/ocannl/bench_gpt.ml:44 scores a
lowering directly.

##### Proposed change
Confirm with a test: under `buffer_aliasing=true`, score a lowering and compare
`alias_candidates` (and the placements of eligible nodes) before and after. If they differ, score
a `Lowering_reuse.private_copy`, or state the effect in the doc comment.

##### Done when
- The test exists and passes, or the comment at 411-412 states what scoring does mutate.

#### Should a multidev_cc context used from a spawned domain fail with Assert_failure?
- Findings: CTX-D2
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem
`Multidev.await`, `schedule_task` and `all_work` begin with `assert (Domain.is_main_domain ())`
(arrayjit/lib/schedulers.ml:124, 153, 176; device creation at 276 too). `Context.run` or
`Context.sync` on a `multidev_cc` context from a domain the user spawned therefore dies with
`Assert_failure`. context.mli states no main-domain restriction, and the rest of the tier documents
releases arriving from other domains (backend_intf.ml:77, context.ml:103).

##### Proposed change
Confirm with a two-domain test on `multidev_cc`. Then either state the restriction in context.mli
and raise `Utils.User_error` naming it, or lift it.

##### Done when
- The restriction is documented and reported as a `User_error`, or a test shows the calls work
  from a spawned domain.

### Drafts: assignments, rewrite tier, cost model and caches

#### Assignments.to_low_level is a sequence of named stages, and alias marking is a stage callers invoke
- Findings: RW-1, RW-3, RW-4
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem

`Assignments.to_low_level` (arrayjit/lib/assignments.ml:551-1787) is one 1,237-line closure. Its
local helpers capture only `static_indices` and a local `exception Empty_block`. `loop_accum`,
`neutral_init`, `loop_accum_rev`, `loop` and `lower_code` form one `let rec ... and` chain for a
single back edge: `neutral_init` calls `loop (Fetch ...)` at 1260. The function first runs
`mark_aliases` (1772-1787), which calls `Tn.update_memory_mode sliced On_device` and
`Tn.set_alias_of`. So `Tensor.to_doc ~with_low_level:true` (tensor/tensor.ml:3050, 3059) commits
alias marks and a memory-mode intent just by printing. Smaller copies inside the file: `get`/`set`
rank normalisation (733-745 and 758-770), three shared tails of the two accumulation walkers, seven
`Fetch` arms with one fill shape (1701-1750), and `to_doc`'s `~logic` suffix six times (1867-1937).
At 1136-1159 a `try apply_op ... with Invalid_argument _` stands in for the arity comparison
already computed at 1135.

##### Proposed change

- Lift these to top level: extent guards (553-580), padding/clamp index arithmetic (581-708),
  accessors (709-779), margin resets (780-819), product loops (820-1101), `loop_accum`,
  `neutral_init`, `loop_accum_rev`, the `Set_vec_unop` lowering (1506-1682) and the `Fetch`
  lowering (1689-1766). Cut the back edge by naming the constant-fill lowering.
- Export `mark_aliases` and the unmarked lowering as two stages, and have `lower` call both. Keep
  `to_low_level` as the composed wrapper for its 55 test call sites. Do not change what the printer
  does in this issue.
- Fold the RW-4 copies into helpers and replace the `try` with the arity test.

##### Done when

- No local definition in `to_low_level` exceeds about 200 lines and the `let rec` chain is gone.
- The lowering goldens are unchanged: runtest-affine_lowering, rev_sides_*, self_concat,
  padded_window_margin_writes, symbolic_extent_*, set_vec_extent_guard, and the `.ll`/`.cd` text
  goldens listed by runtest-codegen_text_inventory. A full `dune runtest` is green (cross-cutting).

##### Notes

`test/operations/provenance_tag_inventory.expected` is keyed on file path and enclosing definition
(`mark_aliases` and others): re-promote it. `test/operations/ll_test_ratchet.ml:56` parses `type t`
out of assignments.ml by path. The loop-nest stages carry no `Assignments.t` in any signature,
which makes them the candidate below-the-cut half for #852 (RW-2). Where they live is #852's
decision, not this issue's.

#### Rewrite-tier members share one kit: Lowered_nests owns nests, minting and census queries
- Findings: RW-8, RW-9
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem

`Lowered_nests` is the rewrite tier's shared recogniser skeleton, but each member still copies
what a new member would have to copy again:
- Winograd keeps a verbatim twin of `loop`/`nest_of` (winograd.ml:91-100 vs
  lowered_nests.ml:17-27) and of `wrap` (winograd.ml:337-339). It also has `mentions` and
  `subst_idx` (308-312) under Lowered_nests' names with other meanings.
- The same `fresh_id` counter appears three times (online_softmax.ml:65-69, prefix_scan.ml:29-33,
  winograd.ml:41-45). So do the minted-node memo, reset and snapshot hook, and the
  `Tn.create ~namespace ... ~id:(fresh_id ())` body (five sites).
- Each member has its own gate trio (online_softmax.ml:9-15, prefix_scan.ml:9-15,
  winograd.ml:9-15).
- `carried` (online_softmax.ml:438-444) fixes the minting order. prefix_scan.ml:892, 935, 936 build
  `{ prev = get_scope st; next = get_scope st; ... }` literals and leave that order to field
  evaluation order.
- Generic census queries live in members (online_softmax.ml:633-673, prefix_scan.ml:392-433).
- `Prefix_scan.accumulation` (380-390) is `Lowered_nests.reduction` (58-67) plus `Min`.

##### Proposed change

A `Minted.Make (struct let namespace = ... end)` owning counter, memo, reset and `retained`, which
makes one namespace per module structural. Add a gate helper, one `carried`, and the census
queries plus `unify` in Lowered_nests. Put `Min` in `reduction`'s commutative set and delete
`accumulation`. Rebase Winograd on `Lowered_nests.nest` after renaming its two clashing helpers.
About 130 lines removed.

##### Done when

- No tier member defines `fresh_id`, `nest_of` or its own memo table.
- runtest-online_softmax, online_softmax_block, online_softmax_block_mma,
  online_softmax_fast_math, prefix_scan, prefix_scan_fp_licences, winograd_conv (bitwise leg) and
  session_growth are unchanged.

##### Notes

`test/support/label_dispatch_scan.ml` pins minted names and holds a canary on online_softmax.ml's
path (test/operations/label_dispatch_scan.ml:139). Minted ids must keep their order; check that
`carried`'s field order matches prefix_scan's current evaluation order before switching.

#### Indexing owns the integer range of an affine index and symbol substitution into it
- Findings: RW-6, RW-7
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem

The integer range of an affine form over symbol ranges is owned privately by `Affine.interval`
(arrayjit/lib/affine.ml:122-129) and rewritten at affine.ml:393-400, 991-994, 1099-1103
(over widths), 1533-1536, assignments.ml:622-635 (over a sizes map) and low_level.ml:4214-4221.
Substituting symbols into an `axis_index` has five implementations: lowered_nests.ml:235-248,
low_level.ml:4074 (`subst_step`, the inliner), low_level.ml:17752 and 18096, and winograd.ml:308-312.
Term decomposition is spelled three times: lowered_nests.ml:228-232 (option),
schedule.ml:1328-1333 (`terms_of_index`, typed), and inside `Affine.view`.

##### Proposed change

Export the interval fold from `Affine` and derive the six restatements from it (about 35 lines).
Move `index_terms`/`terms_of_index` and one `subst_affine` into `Indexing`, and derive the other
substitutions from it. `block_subst`'s `Concat` arm (assignments.ml:871-891) is lowering policy
and stays. `subst_step`'s `Sub_axis` handling must be preserved as is.

##### Done when

- One definition of the range fold and one of affine substitution, with the existing callers
  expressed through them.
- runtest-affine_legality, affine_coordinate_view, affine_surjectivity,
  padded_window_margin_writes, vector_write_coverage, winograd_conv and the inliner's goldens are
  unchanged.

##### Notes

This is the integer side. The `Interval.t` side (`Low_level.interval_of_index`) is #2573: land
after it or coordinate. The interval part alone is size S and can land first.

#### Cost_model's ranking score has one assembler over a rates record and a counts record
- Findings: CM-1, CM-2, CM-4, CM-5
- Class: (a) M
- Suggested milestone: v1.3 (compiler architecture)

##### Problem

The ranking arithmetic is shared (`Cost_model.ranking_legs_of`, cost_model.ml:1958, called at
autotune.ml:3760), but its inputs are gathered twice with different wiring. Production does it in
`Autotune.segments_legs` (autotune.ml:3565-3800): only that path sets `fm_tail` (3602), passes
direct loads and occupancy, and takes `mma_flops` from the backend capabilities (3652-3655).
`Cost_model.ranking_seconds` (2109-2145) and `ranking_seconds_of` (2094-2107) have no library
caller, so six test files pin a wiring that nothing ships. The max of the two legs is written at
cost_model.ml:2104-2107 and autotune.ml:3803-3806. The score's 23 optional arguments are restated
in cost_model.ml (1958, 2094, 2109), cost_model.mli (559-585, 608-634, 650-673) and autotune.ml
(3565, 3813). Four identical `filled_*` functions over three same-shape records
(cost_model.ml:1562, 1599, 1608, 1903) and five same-shape `with_*` closures (2007-2054) repeat
one step. The three hook arguments `~operand_accepts ~operand_fragments ~operand_loads` are always
three fields of `Backend_intf.codegen_capabilities`.

##### Proposed change

`Cost_model.rates` (peaks, the nine rates, capacity, fill model, lane width, residency), built
once from `Backend_intf.untimed_limits` plus overrides. `Cost_model.kernel_counts` (summary,
reuse, launch contexts, transactions, operand census, accepted MMA flops, device gathers,
occupancy). One `kernel_legs : rates -> kernel_counts -> legs`, called by Autotune and by the
tests. Delete `ranking_seconds_of`. One context record with one `filled`, one `add_term`, and
`~capabilities` in place of the three hooks.

##### Done when

- The score's arguments are spelled once in the .mli, and tests call the production assembler.
- runtest-cost_model_{reuse,fill,staged_copy,transactions,register_tile,selection},
  model_load_tiebreak, sketch_family_tree and conv_family_tree are unchanged. Scores must stay
  bitwise equal. A test whose numbers move was pinning the test-only wiring: say so in the PR.

#### cost_model.ml holds the cost model: Calibration and the Tile-MMA operand loads move out
- Findings: CM-3, CM-7
- Class: (a) S
- Suggested milestone: v1.3.1

##### Problem

Three sections of arrayjit/lib/cost_model.ml read nothing from the extraction or the score:
- The Tile-MMA operand-load count (2147-2422), the file's only `Backend_intf` dependence.
- `fork_join_updates` (2486-2540), the only reason `C_syntax` and `Schedule` depend on Cost_model
  (c_syntax.ml:131, 134; schedule.ml:8974).
- `Calibration` (2542-2826).

`Calibration` claims to be the schema's single owner (2543-2545), but the admission vocabulary is
also spelled by `Autotune.batch_admission_name` (autotune.ml:275-279) and matched as literals in
`is_admitted` (2570) and `of_line` (2604-2611). `of_line` parses with `invalid_arg` inside a
catch-all handler, which also swallows `Out_of_memory` and `Sys.Break`.

##### Proposed change

Move Calibration to `calibration.ml`, keeping `module Calibration = Calibration` in Cost_model, and
move the operand-load count to its own module. Move the admission variant and its
`to_string`/`of_string` into Calibration, make `row.admission` that type, and narrow the handler.

##### Done when

- cost_model.ml no longer depends on Backend_intf.
- runtest-autotune_calibration_refusals, bench_line_readers, model_load_tiebreak and
  mma_format_arm_tables are unchanged. `@test/operations/scans` is green.

##### Notes

`Low_level.recompute_pricer` is installed by Cost_model's module initializer (cost_model.ml:2484).
It reaches every backend-using executable through the `C_syntax` dependency on
`fork_join_updates`. Moving `fork_join_updates` out would unlink the pricer, and hand-built-IR
tests would silently fall back to the traced proxy, so leave it until CM-10 (#1000) decides.
Update `arrayjit/lib/dune:103-150`. The `[@label_read]` markers at 2588 and 2694 travel with
Calibration (test/support/label_dispatch_scan.ml:85).

#### Schedule_cache states each fact once and carries no compatibility its version gate excludes
- Findings: CM-11, CM-12, CM-13
- Class: (a) S
- Suggested milestone: nitpick

##### Problem

- arrayjit/lib/schedule_cache.ml narrates review rounds at nine sites (175, 317, 628, 633, 652, 658,
  661, 674, 683, e.g. "(Codex P1, P2 and P1 on staging#1113)").
- The `entry` field docs are duplicated between the .ml and the .mli, and the two copies have
  started to drift.
- Each `Keyed "codegen"` reason is written both in `codegen_tag` (633-709) and in
  `Utils.config_key_classification` (utils.ml:379-507).
- `entry.codegen` and `entry.objective` are `string option` "so that entries written before this
  field existed stay readable" (769-778). But `lookup` admits only the current `entry_version`
  (1298), and the library writes `Some` only (autotune.ml:13168-13169). The `~default:true` arms
  at autotune.ml:9771-9772 are reached only by test/support/cache_plant.ml:22-29.
- `key_components` (903) and `Utils.config_key_class.Keyed of string` (utils.ml:297) name
  components by the same strings, linked only by the `digest_completeness` scan.

##### Proposed change

Delete the narration. Keep field contracts in the .mli and the classification's reasons in Utils.
Fix the stale statements (schedule_cache.mli:415-417, .ml 811-812, 283, 297; cost_model.ml:5;
schedule.ml:10859 `Cost_model.bounded_work`). Make the two fields `string`: the sexp text is
unchanged, and the planter supplies both tags. Declare a `key_component` variant in Utils and use it
in both places.

##### Done when

- `@test/operations/scans` (digest_completeness, cache_key_agreement,
  schedule_cache_key_continuity) and cache_version_history are unchanged.
- The schedule_cache_* and autotune replay tests are unchanged, and `entry_version` is not bumped.

#### Comment for #818: re-counted scaffolding arms and the callers a leaf type must serve
- Findings: (#818 cross-reference from RW, comp algebra seam)
- Class: (b) own (timing: v1.3.1, as the issue's milestone)
- Suggested milestone: v1.3.1

Re-count at c240f2fd8: 18 unreachable `| Noop | Seq _ | Block_comment _` arms in `fold_leaves` /
`iter_leaves` callbacks.
- Library, 9: assignments.ml:260, 306, 322, 337, 419, 517, 1784, 1810; context.ml:682.
- Tests, 9 in 8 files: accum_max_one_extent.ml:32, broadcast_constant_init.ml:15,
  rev_sides_padded_target.ml:52, rev_sides_width1_store.ml:49, self_concat.ml:39,
  set_vec_extent_guard.ml:33 and :40, symbolic_extent_backward.ml:40,
  symbolic_extent_contract.ml:50.
- The arm at assignments.ml:1487 is in `loop` over a whole `t` and is legitimate.
- `describe_leaf` (assignments.ml:547-549) has three arms of the same kind; it is called only on
  leaves.

A leaf type does not help five callbacks that end in `| _ ->`, where a new leaf kind would stay
invisible: assignments.ml:230 and 370, cd_source_order.ml:32, checkpoint_rewind.ml:240 and 504.
Two callers hand the leaf back to a `t`-taking query: tensor/tensor.ml:679-680
(`collect_mentioned leaf`) and build_order_programs.ml:358 (`collect_written leaf`). The change
needs an injection or leaf-typed versions of those queries. The hand recursions over `t` that remain
are legitimate (`guess_materialized`'s `Seq` subtraction, `lower_code`, `doc_of_code`,
`derived_name`).

#### Do the rewrite tier's unfold depth caps silently decline longer elementwise chains?
- Findings: RW-D1
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem

`unfold ~depth:8` is passed at online_softmax.ml:834, 1221 and 1437, with
`Prefix_scan.max_depth = 8` (prefix_scan.ml:153) and `go 4` at prefix_scan.ml:475. Each recursion
already terminates, because it follows a single writer at a position strictly below the current one
(lowered_nests.ml:186). The literal is undocumented in lowered_nests.mli:78-88. A ninth elementwise
definition in a chain would make the rewrite decline without a message, which looks like the
arbitrary kind of limit AGENTS.md rules out. `chain ... 16` (online_softmax.ml:926) follows readers
forward and does need a bound.

##### Done when

- A test with a nine-step mask chain shows whether online_softmax still fires. Then either the caps
  are removed (or bound by size, with a stated reason), or the reason is documented at the
  definition.

#### Can Lowered_nests.unfold raise on a rank mismatch instead of declining?
- Findings: RW-D2
- Class: suspected defect (low confidence)
- Suggested milestone: v1.3.1

##### Problem

lowered_nests.ml:195 calls `Array.zip_exn n.idcs idcs` before the length test at 200, so a rank
mismatch raises instead of returning `None`. prefix_scan.ml:251-253 does the length test first. This
is reachable only if one node is accessed both at `[||]` and at `[| Fixed_idx 0 |]`, a pair that
assignments.ml:735-737 admits.

##### Done when

- A rank-0 node read under `online_softmax` either declines cleanly or is shown unreachable. The
  fix is to test the length before `zip_exn`.

#### Does Register_tile.check decline tiles whose resident floor fits the register file?
- Findings: CM-D1
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem

`Register_tile.check` (arrayjit/lib/register_tile.ml:146) declines when
`live_registers t > budget`. `budget` (37-38) is the over-counting `live_registers` of the widest
4-row default: 34 on a 32-register file, 19 on 16. So a 5x5 tile on 32 registers is declined
(live 35) even though its `resident_floor` (line 8) is 31, and 2x6 on 16 is declined (live 20,
floor 15). The module's own physical test is `resident_floor t <= registers`.

##### Done when

- A decision on whether `check` should compare `resident_floor` with the register count. If it
  should, then cost_model_register_tile and the CPU tile-search goldens are re-read, since the
  candidate set changes.

#### Can Schedule_cache.to_saved raise an untyped Invalid_argument that a caller does not classify?
- Findings: CM-D2
- Class: suspected defect
- Suggested milestone: v1.3.1

##### Problem

`to_saved` raises `Invalid_argument` for an unresolvable symbol or node
(arrayjit/lib/schedule_cache.ml:392-394, 400-402). Where `of_saved` refuses, it raises the typed
`Cause_at (Transform, Illegal_schedule _)`. A symbol bound by two loops is left out of `base_syms`
(235-240), and under strict classification an untyped exception is `Fatal`
(schedule_outcome.ml:227-238). The callers are autotune.ml:7639-7685.

##### Done when

- Either every caller is shown to check completeness first, or `to_saved` raises the typed cause.
  A schedule over a doubly-bound symbol is the test.

#### Should Calibrate.fit_fill signal when its best candidate is the last of its grid?
- Findings: CM-D3
- Class: suspected defect (minor)
- Suggested milestone: v1.3.1

##### Problem

`fit_fill` (lib/calibrate.ml:582) searches `default_fill_candidates`, 16..2048 (576-577). When the
best point is the grid's last element, it reports it like any other fit, so a device that
saturates above 2048 threads gets a fill model capped at the grid edge without a warning.

##### Done when

- A best-at-edge fit is reported as such (a variant or an advisory line), and the calibrate tools'
  output is re-promoted where it changes.

### Drafts: foundation modules

#### utils.ml is split along its initialisation order into Config_keys, Config and Artifacts, re-exported by Utils
- Findings: FND-1, FND-2, FND-3, FND-4, FND-7, FND-8, FND-12, FND-13
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem
`arrayjit/lib/utils.ml` is 3,995 lines. Lines 53-863 and 1648-1857 are effect-free key data
(registry, classification, defaults, profile payloads); 865-2322 is config reading with four
module-init effects; 2324-2876 is artifact naming, locking and the startup cleanup `let ()` (2713,
165 lines); the rest is plumbing, generic helpers (3439-3564), stdout capture (3679-3885) and a
host fingerprint (3891-3995). `parse_config_token` (1175-1307) has only test callers. Small
duplicates: duration parse 3239/3336, env walk 1061/2294, bool parse 761/795, digest-tail stem
utils:2502 vs atomic_file:32, `os_process_id` declared twice (utils:2392, atomic_file:104).

##### Proposed change
- `config_keys.ml` (pure data) and `config.ml` (865-2322), `artifacts.ml` (2324-2876), helpers
  into `datatypes.ml`, small modules for plumbing, capture and host fingerprint; `utils.ml`
  `include`s them so no `Utils.x` call site changes.
- Move `parse_config_token` and its types to test/support.
- Split the cleanup `let ()` and `get_local_debug_runtime` into named functions; merge the
  duplicates above; let `Atomic_file` use the artifacts stem helper.

##### Done when
- `_build/default/arrayjit/lib/eager_config_keys.ml` is byte-identical before and after.
- startup_streams, test_config_consistency, digest_completeness, config_class_fingerprint,
  env_var_deps, config_var_spellings, config_usage_scan and `@test/operations/scans` pass.
- Every new module has an .mli or is in `private_modules`; `dune build @check` is clean.

##### Notes
- The generator (`arrayjit/lib/dune:9-18`) reads `utils.ml` alone and counts only direct eager
  calls in that file; give it every file that holds an eager read, or keys such as
  `clean_up_*_on_startup`, `detach_c_stderr` and the minidebug keys become statable in process.
- Seven scans/goldens key on the path `arrayjit/lib/utils.ml` (test_config_consistency,
  config_usage_scan, env_var_deps + .expected, config_var_spellings, startup_streams,
  test/support/generated.ml, fp_contract_pin_scan_cases.mli).
- Land #2570 first: it removes the cleanup's module-init effect and the
  `is_read_only_artifact_lookup` allowlist, so the artifacts move becomes effect-free.
- Keep the effect order 1114 -> 1471/1556 -> 2049 -> 2713 -> 3095 -> 3104.

#### Tnode and Ndarray have interfaces, and ndarray.ml has one payload serializer
- Findings: FND-9, FND-10, FND-11, FND-15, FND-16, FND-18, FND-26, FND-27
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem
`tnode.ml`, `ndarray.ml` and `ops.ml` have no .mli. Only `c_syntax.ml:10802` writes a Tnode
mutable field from library code outside tnode.ml; two tests clear `observable`
(lineage_recompile_step.ml:57, autotune_timing_state_restore.ml:55) against its "never cleared"
contract (tnode.ml:448). dead_export_scan exempts 36 `Ndarray.*` names "Ndarray has no .mli to hide
them in" (dead_export_scan.ml:61-102). ndarray.ml serializes payloads three times (1198-1280,
1294-1355, 1425-1489), each with a redundant scalar branch. tnode.ml writes its 22-field record
literal four times (1442, 1491, 1579, 1611). ops.ml keeps a dead pointer-printing family (554,
1287-1297; ndarray 751-759) and wildcard classifiers (868, 1421, 1433, 755, 145, 152, 321).

##### Proposed change
- tnode.mli with `type t = private {...}`, `add_backend_info`, a registration function for the
  five `before_accessibility_snapshot := f :: !...` sites; one private record constructor.
- ndarray.mli hiding the exempted names; one `payload_bytes` + inverse, `payloads_equal` as
  `Bytes.equal`.
- ops.ml: delete the dead family, `is_binop_infix`, `is_assign_op`, `precision_to_string`;
  `prec_rank` for `equal_prec`/`compare_prec`; one libm-suffix helper; exhaustive classifiers.

##### Done when
- `@test/operations/runtest-dead_export_scan` passes with the exemption list shrunk.
- arrayjit/test/test_ndarray_binary_io, test_tensor_persistence, codegen_text_inventory routes
  and `dune build @check` pass with goldens unchanged.
- The two tests no longer write `observable` directly.

#### Configuration keys: one failure shape, pinned reference defaults, no write-only or unexercised keys
- Findings: FND-14, FND-17, FND-20, FND-23
- Class: (b) own
- Suggested milestone: v1.3.1

##### Problem
- A bad value fails three ways: `Invalid_config_value` (utils.ml:2132) for the 35
  `config_key_defaults` keys; `invalid_arg` naming the key (765, 2321, 2889-2964); a bare
  `Int.of_string` `Failure` naming nothing (2947-3006, 3077, 3079; tnode.ml:655;
  low_level.ml:1233-1239; schedulers.ml:257). File errors `failwith` (1501, 1507), an unknown
  profile `invalid_arg` (1912), a bad env spelling `exit 1` (1114).
- `enable_device_only` is write-only: `Low_level.virtualize_settings.enable_device_only`
  (low_level.ml:1221, 1241) is written by lib/train.ml:26,33 and tests and read by nothing, yet the
  key is registered (utils.ml:153), classified `Code_borne` (340) and documented
  (ocannl_config.reference:2012).
- never_capture_stdout, multidev_num_devices, log_buffer_aliasing and log_memory_budget are set by
  no test, tool, benchmark or CI file.
- No test compares `#key=<default>` in ocannl_config.reference with the read-site default.

##### Proposed change
Decide: does every setting mistake raise `Invalid_config_value` (via `int_setting`/`float_setting`
helpers) or exit 1? Delete `enable_device_only` or give it a reader. Cover or retire the four
keys. Extend test_config_consistency to compare reference defaults.

##### Done when
- One documented failure shape; startup_streams and config goldens re-promoted for message text.
- digest_completeness.expected updated for any removed key.

#### Does an unparsable check_half_prec_constants_cutoff silently disable the fp16 constant check?
- Findings: FND-D3
- Class: (a) S
- Suggested milestone: v1.3.1

##### Problem
`restore_settings` parses the key with `Float.of_string_opt` (utils.ml:3080-3082), so a typo such
as `16384,0` yields `None`, which `Ops.exceeds_fp16_cutoff` (ops.ml:171-173) treats as "no
cutoff". The reference (ocannl_config.reference:182-185) documents no off switch; every other
numeric key fails on a bad value.

##### Proposed change
Confirm with `OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=abc` on a test holding a large fp16
constant. If confirmed, raise `Invalid_config_value` on unparsable text; if an off switch is
wanted, give it an explicit spelling and document it.

##### Done when
- A bad value names the key in its error; a test pins it.

#### Do two utils.ml error-path idioms misbehave (literal backslash-n, assert as control flow)?
- Findings: FND-D1, FND-D2
- Class: (a) S
- Suggested milestone: nitpick

##### Problem
- utils.ml:3748, 3778, 3809: the `eprintf` formats contain `\\n`, a literal backslash-n, on the
  stdout-capture reader-domain error path, so the message prints on one line with `\n` text.
- utils.ml:2384-2389 `ensure_artifacts_dir`: `try assert (Sys.is_directory dir) with Sys_error _ |
  Assert_failure _ -> mkdir ...`. Under `-noassert` the test is not evaluated and the directory is
  never created.

##### Proposed change
Use `\n`; replace the asserts with `if not (Sys.file_exists d && Sys.is_directory d)`.

##### Done when
- Forcing an exception in the reader domain prints separate lines.
- startup_streams and artifact tests pass unchanged.

### Drafts: tensor/ and lib/

#### `Ppx_cd.translate` recognizes each surface form once and shares its recognizers with `%op`
- Findings: TNS-4, TNS-5, TNS-6, TNS-7
- Class: (a) L (three M steps, each landable alone)
- Suggested milestone: v1.3.1

##### Problem

`Ppx_cd.translate` (tensor/ppx_cd.ml:574-2067) is 1,513 lines. Under the file's own
`TODO: collapse these` (:653), four builders are copy-adapted: `process_assign_ternop` (654-736),
`_binop` (737-812), `_unop` (813-883) and `process_vec_unop` (884-937), while `process_raw_accum`
(985-1007) already has the general shape. The assignment forms at 1626-1893 are 31 patterns over
18 bodies, ordered by `when` guards (the TODO at 1645 names the clause-order hazard); the arm at
1845-1848 repeats 1685-1688 byte for byte and is unreachable, as are the `unary_op` /
`vec_unary_op` fallbacks (596-615; the latter names `Shape.Uint4x32_to_prec_uniform`, which does
not exist). Einsum-operator arms (ppx_cd.ml:1287-1437 <-> ppx_op.ml:867-925 and 974-1025) and
numeric-literal arms (ppx_cd.ml:1080-1127 <-> ppx_op.ml:825-866) recognize the same shapes twice.
In `Ppx_op.translate`, `~num_configs` (created `ref 0` at ppx_op.ml:1644, forwarded at 11 sites) is
never dereferenced and `translate_block_tensor ~opt_label:_` (302) is ignored.

##### Proposed change

1. One assignment builder over `[(slot, rhs)]` shaped like `process_raw_accum`; lift the helper
   closures 574-1058 to top level (they capture `punned`, `loc`, `bad_pun_hints`, `loop`: pass
   them). Keep the per-arity trace strings (699, 776 `expr2string_or_empty`; 848 `string_expr`).
2. One recognizer for 1626-1893 returning `{accu_op; lhs; op; rhses; annot}` and one dispatch;
   delete 1845-1848 and the two fallbacks.
3. Einsum-operator and numeric-literal recognizers in `Ppx_shared`, one arm per family per ppx.
4. Drop `~num_configs` and `~opt_label:_` from ppx_op.ml.

##### Done when

- `tools/ppx-output-diff.sh BASE HEAD` exits 0 for every step.
- `test/ppx/*_expected.ml` and the test/ppx error-case goldens are unchanged.
- ppx_cd.ml and ppx_op.ml are about 550 lines shorter together; the TODO at 653 is gone.

#### Placement tuning lives in `lib/placement_tuning.ml`, and `Train` re-exports it
- Findings: LIB-1, LIB-2, LIB-4, LIB-6
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem

lib/train.ml is 2,218 lines; 614-1954 (60%) is placement A/B, flip chain, decision store and
shipping fallbacks. That block reads no other name defined in train.ml, and from tensor/ only
`Tensor.iter_embedded`; the rest of `Train` uses one name from inside it, `release_on_raise`
(741-746). `tune_placements` (771-1954) carries five inline release-then-reraise copies
(1263-1268, 1273-1278, 1334-1336, 1917-1919, 1932-1937) beside `release_quietly` (734-737), a store
6-tuple built at 1119 and destructured three times, and `tune ?eager` (900, 936), passed once
(1906), which makes the search wrapper also compile. Its docstring (train.mli:585-786) is ordered
by landing, not by topic, and the body comments at 854-893, 1078-1093, 1518-1550 restate it.

##### Proposed change

- Move 614-1954 and train.mli:502-834 to `lib/placement_tuning.ml`/`.mli`; `Train` keeps
  `let tune_placements = ...` and `type shipped = Placement_tuning.shipped = {...}`.
- Lift the arm-summary renderer (977-1041), the dropped-tensorized note (1453-1473) and the store
  (1094-1239, as a record with open/persist/lookup) to top level; one release helper (with `?log`)
  for the five copies; the replay path calls `compile_deferred` itself instead of `~eager`.
- Re-key the docstring by topic (what ships; the three callbacks; containment; call budget; flips;
  store; forcing); body comments keep the invariant and a pointer.

##### Done when

- No call site changes (228 `Train.tune_placements`).
- placement_store, tune_ship_arm, materialize_after_compile, autotune_device_memory unchanged.
- `@test/operations/scans` passes with `optional_arg_inventory.expected` re-promoted (19
  `lib/train.ml:<fn> ?arg` lines change path only) and `lib/dune` listing the module.

##### Notes

`test/operations/debug_name_scan.ml:147` self-tests against `"lib/train.ml"` `[@message_only]`
sites, all three of which (1723, 1830, 1839) move: re-point it. Out of scope: staging arms, flips
and replay (#1000) and moving the module below lib/ (#852).

#### Tensor printing takes only arguments it reads, and `to_dag` runs as explicit stages
- Findings: TNS-16, TNS-17, TNS-15
- Class: (a) M
- Suggested milestone: v1.3.1

##### Problem

`?force` is ignored by every printer: `ignore force` at tensor/tensor.ml:2899 (`to_printbox`),
2924 (`to_doc`, where it is a required label) and 3085 (`print_tree`); `print` (3073) only forwards
it to `to_doc`. Yet it is passed at 10 code sites (lib/train.ml:2215, 2218; hello_world_op.ml;
rewind_to_last_closure.ml:152; test_extend_dsls.ml:48, 56; test/einsum/gnn_broadcast.ml:36, 44,
49), recommended by AGENTS.md's printing recipe and docs/slides-shapes_and_einsum.md:441, and
train.mli:847, 861 say `printf` "assumes [~force:true]". Also dead: `?with_backend_info` (ignored at
3089, no caller), `?single_node` and `?embedded_only` (never passed), `max_sublabel_length` (892,
no reader). `to_dag` renders twice through a mutable `retrieve` (2886-2895): a recording run,
`visited` cleared, `retrieve` swapped, a second run. tensor.mli:19 `{!op}` names an unexported
value and :822 `[Node.pp_print]` names nothing.

##### Proposed change

- Delete the dead arguments and `max_sublabel_length`; drop `~force` at the call sites and in the
  AGENTS.md recipe (`Tensor.print ~here:[%here] ~with_code:false ~with_grad:false`), the slides
  and train.mli.
- Split `to_dag` into plan (elision, embedded flags), read (`Context.to_host_all` over the plan's
  nodes) and render; fold the four payload arms (2839-2883).
- Fix the two tensor.mli references.

##### Done when

- Print goldens and `print_tree_one_recompute` unchanged; `optional_arg_inventory` re-promoted.
- `dune build @check` and `tools/fmt-check.sh` (odoc) pass.

##### Notes

test/einsum/gnn_broadcast.ml is built by no stanza (all test/einsum stanzas list `(modules ...)`);
edit it anyway so the recipe has no stale copy.

#### The operator set `%op` recognizes has one owner, `Make_DSL.O`, and a test relates the copies
- Findings: TNS-9 (gate for the drift itself: TNS-10)
- Class: (a) S
- Suggested milestone: process (tooling/tests)

##### Problem

`Make_DSL.O` (tensor/operation.ml:1148-1233) is restated by `Ppx_shared.operators`
(ppx_shared.ml:1000-1021, under `TODO: Auto-generate this list`), `Ppx_op.is_op_primitive`
(ppx_op.ml:661-697) and `Ppx_op.tensor_operand_ops` (ppx_op.ml:361-392), and no test relates the
four. They have drifted: `tensor_operand_ops` lists `@^`, `@-`, `exp2` and `mul3`, none bound by
`O`; `O` binds `<=`, `>`, `>=` (1183-1187), absent from `operators`. The `%cd` error texts
(ppx_cd.ml:589-594, 603-604, 623-625, 633) restate the table keys by hand (603 omits `not`, 633
omits `mul3`).

##### Proposed change

- One pin (registered in `scans`) deriving `O`'s names and asserting each ppx set is its stated
  subset, both directions, with negative controls for an omitted binding and a listed-but-unbound
  name.
- Build the `%cd` error lists from `Hashtbl.keys` of the tables.
- Whether the four extra names leave `tensor_operand_ops` and whether `Operation.exp2` joins
  `Make_DSL` changes what `%op` accepts: a maintainer decision (TNS-10), recorded as an explicit
  exception list in the pin until taken.

##### Done when

- The pin passes on master with the exceptions listed, and fails on each negative control.
- test/ppx goldens unchanged except the error texts, re-promoted.

##### Notes

Absorbs #2171's items pinning `Einsum_parser.named_spec_functions` and `is_op_primitive` against
`O`; tick them there when this lands.

#### tensor.ml keeps its checkpoint and rewind code in one region, with shared copies
- Findings: TNS-1, TNS-18, TNS-19
- Class: (a) S
- Suggested milestone: nitpick

##### Problem

The rewind API (tensor/tensor.ml:2036-2176, `install_validity_check` to `with_rewind`) sits 1,400
lines below the checkpoint state it restores (414-625) only because it needs `Session_error` and
`discarded_message` (819-836). Copy-adapted pairs: `number` (1610-1626) <-> `bits` (1628-1639);
rewind-on-exception 2160-2164 <-> 2174-2176 <-> 2467-2469; `last_closure` patching 608-617 <->
2025-2029; gradient-node minting 1337-1346 <-> 1721-1730. The comment at 1213-1239 restates
tensor.mli:200-213 and docs/agent-notes/graph-and-autodiff.md:152-170, and its advice
(`unsafe_reinitialize`, 1229-1231) contradicts the message it explains (1254-1255,
`Tensor.rewind_to_last_closure`).

##### Proposed change

- Hoist 819-836 above 414 and move 2036-2176 directly after 625 (`check_not_discarded` stays: it
  reads `discarded_by`, 584).
- One helper each for the four copies; keep `Tn.create` flowing into `note_open_node`.
- Reduce 1213-1239 to the invariant and a pointer, matching 1254-1255.

##### Done when

- `mutation_serial_scan`, `open_node_scan`, `provenance_tag_inventory` goldens unchanged.
- test/operations rewind and checkpoint tests unchanged.

##### Notes

Module-initialisation effects at 507, 532, 829 and 879-885 must keep their order.

#### operation.ml hides its internal names and shares its copy-adapted generators
- Findings: TNS-11, TNS-12, TNS-21
- Class: (a) S
- Suggested milestone: nitpick

##### Problem

tensor/operation.ml has no `.mli` (correctly: it would be a fifth copy of the operator list), so
nine names with no outside user are exported and exempted in `dead_export_scan`: `grad` (9), `mul`
(79), `is_prohibit_grad` (113), `log_2` (203), `transpose_op_of_spec` (54) and the bootstrap
modules `NDO_before_*` / `NTDSL_before_div`. Pairs differ by a constant: `threefry4x32_crypto`
(471-495) <-> `_light` (497-521), `uint4x32_to_prec_uniform` (339-369) <-> `...uniform1` (371-405),
`uniform` (886-892) <-> `uniform1` (915-921). `Operation.init ?fetch_op` (1016) can only raise:
1018 always passes `~init_data`, and `Tensor.term` rejects both (tensor.ml:1584).

##### Proposed change

Wrap the nine names in `open struct ... end` and drop their exemptions; one parameterised body per
pair, keeping the `%cd` binding names (they feed generated labels); delete `?fetch_op`.

##### Done when

- `dead_export_scan` passes with five fewer exemptions; `optional_arg_inventory` re-promoted.
- The codegen text goldens (`runtest-codegen_text_inventory` routes) are unchanged.

#### lib/ shares its state codecs, node keys and attention core
- Findings: LIB-7, LIB-8, LIB-9, LIB-10, LIB-11
- Class: (a) S
- Suggested milestone: nitpick

##### Problem

- Same text codec in `Train.Outlier_detector` (lib/train.ml:552-605) and `Mixed_prec.Loss_scaler`
  (lib/mixed_prec.ml:124-182); `grad_checksum` (258-281) and `grad_l2_norm` (454-479) share a
  skeleton.
- Node key `namespace ^ ":" ^ id` at persistence.ml:238, 540 and checkpoint.ml:66; sexp preambles
  persistence.ml:74-86 <-> 156-168; `load` (473-521) <-> `restore` (526-574) frame;
  `Safetensors.dtype_size` (34-39) restates `prec_of_dtype` (163-175), re-checked at 203-209.
- `cross_attention` (nn_blocks.ml:420-433) is `multi_head_attention` (338-367) without mask and
  RoPE; `max_pool2d_copy` (588-609) differs from `max_pool2d` (552-577) by one line.
- Dead: `Train.CDSL.half/single/double` (train.ml:18-20), aliases `Ops`, `Nd`, `Task` (2, 4, 7),
  parallel.ml:11-13; `enable_all_debugs ?hosted_only` / `disable_all_debugs ?restore_defaults`
  (23-33) only assign `enable_device_only`, which no library code reads (low_level.ml:1221, 1241).

##### Proposed change

One `State_codec`, one accumulator/reduction skeleton, one `node_key`, one sexp-field reader and a
`with_reader` frame, dtype sizes derived from `prec_of_dtype`, a shared attention core; delete the
dead names and the two optional arguments with the `enable_device_only` field and key.

##### Done when

- test_tensor_persistence, safetensors tests, test/training/resume_checkpoint (bit-for-bit),
  nn_blocks_definitions, transformer_test, test_max_pool2d unchanged.
- `optional_arg_inventory` re-promoted; `test_config_consistency` passes without the key.

#### `At.( .@[]<- )` writes the gradient instead of the value
- Findings: TNS-D1
- Class: bug
- Suggested milestone: v1.3.1

##### Problem

tensor/operation.ml:34 is `let ( .@[]<- ) (ctx, t) indx v = Context.set_value ctx (grad t)
[| indx |] v`, the body of the gradient setter `( .@%[]<- )` at :36. Its doc (32-33) says "Set the
value", and the multi-index sibling `( .@{}<- )` (:23) and the getter `( .@[] )` (:28) use
`t.Tensor.value`. No caller or test exercises it.

##### Proposed change

Replace `(grad t)` by `t.Tensor.value` at :34, and add a test that writes through
`At.((ctx, t).@[0] <- v)` and reads `v` back through `.@[0]`, with a second leg showing the
gradient untouched.

##### Done when

- The new test passes on cc; it fails against the old line.

#### Should `embed_dim` carry its own label instead of `"!@self_id"`?
- Findings: TNS-D2
- Class: bug (to confirm)
- Suggested milestone: nitpick

tensor/operation.ml:882 labels `embed_dim`'s tensor `"!@self_id"`, the label of `embed_self_id`
(875). Confirm whether a distinct label was intended; fixing it changes debug names in goldens.

#### Should `unsafe_reinitialize` reset `Scheme.applications` and `Scheme.warned`?
- Findings: TNS-D3
- Class: bug (to confirm)
- Suggested milestone: nitpick

`Scheme.applications` (tensor/tensor.ml:2189) and `Scheme.warned` (2378) survive
`unsafe_reinitialize` (2706-2729), so default `application #N` labels and once-only refusal
warnings depend on process history. Both are `mutation_serial.exempt` diagnostics. Confirm the
intent; if a reset is wanted, add it with a test that reinitializes and checks the label restarts.

#### Does `%%extend_dsls` crash on a parameter that is not `Pparam_val`?
- Findings: TNS-D4
- Class: bug (to confirm)
- Suggested milestone: nitpick

tensor/ppx_extend_dsls.ml:35 is `| _ -> assert false` over function parameters, so `let f (type a)
x = ...` inside `%%extend_dsls` should abort the ppx rather than emit an error node. Confirm with a
test/ppx case; the fix is a located `Location.error_extensionf`.

#### Should `Persistence.read_header` bound the header by the file size?
- Findings: LIB-D1
- Class: bug (to confirm)
- Suggested milestone: nitpick

lib/persistence.ml:226 refuses a header over 100,000,000 bytes, a limit no hardware imposes;
`Safetensors.read` bounds by `file_len - 8` (safetensors.ml:53). Confirm and switch to the file
size; test_tensor_persistence stays unchanged.

#### Does `Persistence.save` leak its appending channel and misreport failures?
- Findings: LIB-D2
- Class: bug (to confirm)
- Suggested milestone: nitpick

In lib/persistence.ml:365-390 the `ic` opened for appending is closed only on success (390), not
when `read_header`, `validate_header` or the `failwith` at 386 raises. At 338 `try Some
(Context.to_host ctx tn) with _ -> None` reports any failure as "not present in the given
context". Confirm with a truncated-file test; the fix is `In_channel.with_file` and a narrowed
handler.

#### Do user errors in nn_blocks and train reach `Assert_failure` and index errors?
- Findings: LIB-D3
- Class: bug (to confirm)
- Suggested milestone: nitpick

lib/nn_blocks.ml:342 `assert (d_k % 2 = 0)` under `RoPE` raises `Assert_failure` for an odd
`d_k`; `dense_one_hot_of_int_list` (118-131) lets a class id >= `num_classes` reach Bigarray's
index error; lib/train.ml:1371 parses `tune_inline_flips` with bare `Int.of_string`. Confirm each
reaches the user unnamed; fix with `invalid_arg` / a named config error.

#### Is `rope`'s double computation of `positions *. freqs` still needed?
- Findings: LIB-D4
- Class: bug (to confirm)
- Suggested milestone: nitpick

lib/nn_blocks.ml:310-311 computes the angle twice "to avoid a framework issue where a shared
intermediate tensor loses its computation table entry", with no issue cited. Share the angle and
run test/operations/rope_test; if it passes, drop the workaround, else file the framework issue.

### Drafts: test/support and tools/

#### test/support/verdict_scan.ml is five modules, one per reader, behind a `Verdict_scan` facade
- Findings: TS-1
- Class: (a) L
- Suggested milestone: process (tooling/tests)

##### Problem

`test/support/verdict_scan.ml` is 11,011 lines holding readers that share almost nothing: the
claim-shape readers (1-1215), the stdlib collection model (1216-2393), `gate_census` (2394-5555, one
3,161-line definition), the skip-list and folded-gate readers (5556-7073) and `leg_gate_census`
(7074-11011, one 3,533-line definition at :7480). Later groups use only the collection model
(`applied_fully`, `calls_back`, `collection_functions`, `strip_constraints`, ...); `leg_gate_census`
uses only `leg_claims`. Any edit of one reader reaches all of them in review, in `affected` and in
merge conflicts.

##### Proposed change

Move-only split into `Verdict_scan` (claim shape), `Verdict_collections`, `Verdict_gate`,
`Verdict_skip_list` (with the folded-gate reader) and `Verdict_leg_gate`, each keeping its header.
`Verdict_scan` stays as a facade that includes the parts, so the 211 `Scan.<member>` references in
test/operations/verdict_ratchet.ml (186), verdict_scan_cases.ml (21) and
test/support/verdict_provenance.ml (4) do not change.

##### Done when

- `test/support/dune` (`test_scan` modules, :137) and `test_scan.ml` (:59) list the new modules.
- `verdict_ratchet.expected`, `verdict_scan_cases.expected` and `@test/operations/scans` are
  unchanged.
- The six mentions of `test/support/verdict_scan.ml` in docs/agent-notes/build-and-test.md name the
  module that now holds the header they cite.

##### Notes

Out of scope: restructuring the two walker objects (`gate_census` :2578-5389, `leg_gate_census`
:7972-10909). They are closures over about 30 tables each and belong to #1426. Check that the type
re-export `type ownership = Verdict_callee.ownership = ...` (:401) is taken from `Verdict_callee`
by the later modules.

#### Scan readers share one `Ocaml_source` module; scan drivers share scratch-tree plumbing
- Findings: TS-2, TS-3
- Class: (a) M
- Suggested milestone: process (tooling/tests)

##### Problem

Fifteen files under test/support define their own "parse this source" over
`Ppxlib.Parse.implementation`. The one most scans use, `Config_key_scan.structure_of`
(config_key_scan.ml:138), also applies `inline_instantiation` (:97), a functor-inlining rewrite
specific to config reads; 41 `Read.structure_of` call sites inherit it without saying so. Only some
wrappers set the lexbuf file name, so parse errors of the others carry no file. `peel` (strip
`Pexp_constraint`/`Pexp_coerce`) exists in nine identical copies (verdict_scan.ml:416, :708, :964,
:2058, :7484; debug_name_scan.ml:311; verdict_callee.ml:419; tensorized_census_scan.ml:243;
mutation_serial_scan.ml:300), and the longident and `line` helpers are repeated likewise. In
test/operations, recursive scratch-tree removal is written about fifteen times
(`Refusal_control_manifest.with_tree`, refusal_control_manifest.ml:1690, is the shared one) and 15
`*_or_refusal` functions repeat one Scanned/Unparsed/Raised shape (dead_export_scan.ml:234-294).

##### Proposed change

Add `test/support/ocaml_source.ml` with `parse ?file`, `peel`, `last`/`components`/`head` and
`line`; define `Config_key_scan.structure_of` as `inline_instantiation (Ocaml_source.parse ...)` and
let each caller keep the flavour it has today, named. Adopt `with_tree` and one `Scan_attempt`
combinator in the drivers.

##### Done when

- One definition each of `peel` and of the plain parse; every caller of `Read.structure_of` either
  keeps the inlining by name or switches to the plain parse with no golden change.
- `@test/operations/scans` goldens unchanged. About 600 lines removed.

##### Notes

`pattern_names` is NOT part of this: its copies differ (see the TS-D1 draft). The three
printf-directive readers and the private Markdown fence readers (TS-6) differ in accepted forms and
need their case goldens compared first.

#### Refusal-control manifest: are the marker rows computed, with only judgments hand-written?
- Findings: TS-4
- Class: (b) own decision
- Suggested milestone: process (tooling/tests)

##### Problem

`Refusal_control_manifest.raw_entries` (test/support/refusal_control_manifest.ml:19-1261) is 1,107
`[scanner-refusal:<digest>] words` rows that `Refusal_control_scan.diagnostics` already extracts
from each scanner's source. The catalogue test holds the rows equal to the extraction (:1-3), the 61
control goldens list the markers again (2,237 lines), and `refusal_manifest_sync.ml` (649 lines)
with tools/refusal-manifest-sync.sh exists to rewrite the rows after a rewording. 331 commits touch
the file, 112 of them since 2026-11-01; it is the central per-site list that
docs/agent-notes/build-and-test.md:953 names as a churn and conflict magnet.

##### Proposed change

Decide whether the reviewed copy in each control golden is enough acknowledgment of a new
diagnostic. If yes: compute the rows at run time, keep `raw_direct_evidence` (:1271) and
`raw_catalogue_only` (:1521), which record which control answers for a refusal and are not
derivable, and reduce the sync engine to the key and label half.

##### Done when

- A decision is recorded (label `design-joint`, row in docs/design/decisions.md).
- If adopted: adding or rewording a diagnostic touches the scanner and one control golden; about
  1,250 lines leave the manifest; `refusal_control_scan_cases` still fails for a diagnostic with no
  assigned control.

##### Notes

The manifest header states the current intent: "A new diagnostic is absent here by default". The
decision is whether that explicit step is worth its cost, not whether the rows are correct.

#### Ll_test's structural probes derive from Low_level.Access_fold
- Findings: TS-9 (TS-10 goes to #2572)
- Class: (a) M
- Suggested milestone: process (tooling/tests)

##### Problem

`test/support/ll_test.ml:1165-1291` (`hooks`, `walk_t`, `walk_s`, `walk`, `walk_scalar`) is an
exhaustive fold-with-hooks over `Low_level.t`. Its comment says every new IR constructor is handled
"HERE, once", but the library now has `Low_level.Access_fold` (arrayjit/lib/low_level.mli:335) with
the same roles: statement and scalar hooks, an exit hook, and a `local_scopes = Visit | Skip` policy
that is `h_in_scopes`. A new constructor is therefore handled in two folds. About 25 counters and
loop queries below (:1390-1556) derive from `walk`.

##### Proposed change

Re-base `walk`/`walk_scalar` on `Access_fold.fold` under its structural policy, keeping the
`?on_set ... ?on_exit` signature so no test changes.

##### Done when

- `walk_t`/`walk_s` no longer match on `LL.t` constructors.
- Every test linking `ll_test` passes with goldens unchanged (`dune build @test/operations/runtest`
  on cc; the probes feed Verdict claims, so a changed count fails a claim).

##### Notes

Compare the `Tile_mma` descent first: `walk_t` descends only through `fallback` (:1206-1211) so that
operands are not counted twice. `substitute` (:1312) and `single_trip_loops` (:2079) are structural
rewriters and belong on `Low_level.map_stmt_children`: add both sites to #2572.

#### Verdict has an interface; Generated_c and Asm_census are separate units
- Findings: TS-11, TS-12
- Class: (a) M
- Suggested milestone: process (tooling/tests)

##### Problem

`test/support/verdict.ml` is installed as `arrayjit.verdict` with no `.mli`; it exports six mutable
refs (`failed_names` :30, `exited_in_case` :38, `record_evaluated` :49, `announcing_skip` :53,
`boolean_rows` :62, `settling` :1277) that no file outside spells. `generated.ml` is two modules:
the freshness-checked artifact reader (:1-345) and about 1,030 lines of C-text analysis (:348-1379)
whose helpers (`statement_lines`, `part_bodies`, `tokenize`, `is_minted_ident`) are internal but
exported. `asm_census.ml` (1,627 lines) is compiled into `test_utils`
(test/support/dune:79), which every test links, though four tests use it.

##### Proposed change

Add `verdict.mli` with the surface `Claims` (:1226) already states. Move generated.ml:348-1379 to
`Generated_c`, re-exported from `Test_utils`. Give `Asm_census` its own library, as
test/support/dune:194-196 argues for `gc_witness`.

##### Done when

- `dune build @check` and `-p arrayjit` / `-p neural_nets_lib` builds pass.
- `verdict_ratchet`, `codegen_text_inventory` and `@test/operations/scans` goldens unchanged.

##### Notes

`Verdict_callee.claims_members` reads verdict.ml's TEXT to pin `Claims` membership, so `Claims`
stays defined in the `.ml`. `Codegen_text_scan` recognises `Test_utils.Generated` by name:
`init`, `arm`, `read` and `assert_emits` must stay in `Generated`.

#### Do `Codegen_text_scan.pattern_names` and `Optional_arg_scan.pattern_names` miss `as` bindings?
- Findings: TS-D1
- Class: suspected defect
- Suggested milestone: process (tooling/tests)

##### Problem

`pattern_names` at test/support/codegen_text_scan.ml:987 and test/support/optional_arg_scan.ml:129
collects `Ppat_var` only. The other collectors (lexical_scope.ml:34, dead_export_scan.ml:98) also
collect `Ppat_alias`. So in `let (values, src) as pair = run () in`, `pair` is not among the names
the taint at codegen_text_scan.ml:1065 and :1772 binds. Both files handle `Ppat_alias` explicitly at
other sites (codegen_text_scan.ml:1724; optional_arg_scan.ml:468, :1329), so the gap may be covered.

##### Done when

- One case row per scan with the bound value reached only through an `as` alias either shows the
  scan sees it (close this) or fails (fix the collector, which then makes it shareable).

#### Does `affected`'s reach computation move from embedded Perl to an OCaml executable?
- Findings: TL-1
- Class: (b) own decision
- Suggested milestone: process (tooling/tests)

##### Problem

`tools/affected-tests.sh` is 6,317 lines of which 5,386 are Perl in five heredocs
(`dune-source.pl` :693, `harness.pl` :946, `convert.pl` :3403, `tests.pl` :3621, `main.pl` :3735).
Nothing parses that Perl until it runs. It carries its own Dune source lexer, `; ocannl-backend:`
marker grammar (:3246), shell tokenizer and parser (:1285-2400), Python reader (:2627) and lexical
OCaml definition reader (`def_chunks` :5256). Three of these exist in OCaml and are scan-tested:
`Test_scan.Dune_stanza_scan` (`read_raw` :114, `parse_marker` :1828) and
`Shell_lexer`/`Shell_context` (test/operations/shell_scripts_parse.ml:666-2947). The two sides are
held equal by `runtest-reader_parity_dune` and `runtest-reader_parity_sh`
(test/operations/dune:14105-14175) on four fixtures of 81 lines, not by having one owner.

##### Proposed change

A `tools/` executable over `test_scan` computes reach (stanza ownership, marker reading, harness
reach, definition ranking through ppxlib); the script keeps argument parsing, `git diff` staging
and the calls to dune. Stdout, exit codes 0/2/3 and the stderr trailers stay as they are.

##### Done when

- A decision is recorded with the order relative to #1431, #2564, #1585 and #2517, which all change
  code a port replaces (#1586 is independent of the language).
- If adopted: the parity aliases and fixtures retire, `harness_census.expected` and the black-box
  expectations of tools/test-affected-tests.sh are unchanged.

##### Notes

Costs to weigh: `--harnesses`, `--harness-census` and `--reader-dump` need no dune today
(affected-tests.sh:12-17) and would need a built executable (precedent:
tools/batch-backends.sh:157); a compile error in `test_scan` would disable `affected`, where the
Perl still answers, so the executable should depend on the reader modules only; the two dozen
text-seam controls (`control`, tools/test-affected-tests.sh:355) cannot carry over and become unit
tests; `prepush` and merge-build-check.sh parse its stderr (tools/test-run.sh:5000,
tools/merge-build-check.sh:623); `Shell_lexer` lives in a test executable and must move to a
library.

#### Embedded Perl and Python in tools/ live in files, are compiled by the scans, share readers
- Findings: TL-2, TL-3, TL-4
- Class: (a) M
- Suggested milestone: process (tooling/tests)

##### Problem

About 10.3k of the 35.0k lines of non-test `tools/*.sh` are Perl or Python in heredocs and
single-quoted strings: mutation-run.sh (682 of 752 lines), replay-rules.sh (524 of 602),
sweep-streaks.sh (762), action-durations.sh (376), ci-shard.sh (about 560), test-run.sh (765),
merge-build-check.sh (505), affected-tests.sh (5,386). `shell_scripts_parse` runs `bash -n`, which
reads a heredoc as data; nothing runs `perl -c` or `py_compile`. Because the programs are not
files, readers are copied: the dune-trace csexp reader is at tools/action-durations.sh:205-283 and
tools/ci-shard.sh:878-951, and five Dune s-expression readers (tools/dune-golden-families.sh:5,
tools/affected-tests.sh:693 and :3753, tools/ci-shard.sh:599, tools/replay-rules.sh:137) disagree
on `#|`/`#;` and on string escapes.

##### Proposed change

1. Move each `<<'TAG'` program (no shell interpolation) to a `.pl`/`.py` file beside its script,
   byte for byte. 2. Add a scans arm compiling every such file. 3. Share the csexp reader as one
   Python module, as tools/ci-timing.py serves ci-durations.sh and ci-times.sh, and keep one Dune
   reader per language.

##### Done when

- Each script's harness passes with the same PASS/SKIP lines; no behaviour changes.
- A syntax error planted in an extracted file fails the scans tier.

##### Notes

Harness negative controls copy and mutate the subject's text, so each harness's staging step must
copy the new files (`stage_sourced`, tools/test-test-run-common.sh:219) and `affected-reads`
declarations must name them. If the `affected` port is adopted, skip affected-tests.sh here.
Adjacent: #1863 (Python scanners on `@scans`), #1299 (edits the csexp reader), #2603.

#### The shell copies of the backend vocabulary are pinned and tools/remote-verify.sh is gone
- Findings: TL-5, TL-14 (TL-13 is #966)
- Class: (a) S
- Suggested milestone: process (tooling/tests)

##### Problem

The backend names are restated in tools/batch-backends.sh:70 and :73, tools/box-jobs.sh:69,
tools/machine-verify.sh:293 and tools/affected-tests.sh:846 with no check against
`Backends.all_of_backend`; only the OCaml copy (test/support/dune_stanza_scan.ml:1682) is pinned,
by test/operations/marker_backend_vocabulary.ml:35. `tools/remote-verify.sh` is an 8-line
forwarding shim with no caller in the repository; its only users are leg 7 of
tools/test-machine-verify.sh (:757-773) and two sentences at
docs/agent-notes/build-and-test.md:5269 and :5278.

##### Proposed change

Extend `marker_backend_vocabulary` to read `BATCH_ALL_BACKENDS` and the `case` lists. Delete the
shim, its leg and the two sentences.

##### Done when

- Adding a backend to `Backends.all_of_backend` alone fails `runtest-marker_backend_vocabulary`
  naming each shell site.
- `harness_census.expected` (:201) and `shell_scripts_parse.expected` (:772) are re-promoted without
  the shim; tools/test-machine-verify.sh passes.

##### Notes

#966 (delete the pre-606 legacy-lock handling) is due and can land beside this. Sites its list does
not name: tools/test-run.sh:4751-4755, the second `probe_locks` operand at :5272 and :6669, and
legs in tools/test-test-run-options.sh:585-633 and tools/test-affected-tests.sh:1466-1505.

#### test-run.sh's repeat and prepush arms are sourced siblings; two harnesses split into members
- Findings: TL-10, TL-11
- Class: (a) M
- Suggested milestone: process (tooling/tests)

##### Problem

`tools/test-run.sh` (7,073 lines) holds 87 functions in 2,085 lines; the rest is top-level code in
one `case $sub` (:5032-7073), whose `repeat` arm alone is :5282-5940, preceded by the `prepush`
rewrite (:4815-5030). `bisect` already lives in a sourced sibling (tools/bisect-steps.sh).
tools/test-affected-tests.sh (3,743 lines, 68 gated legs) and tools/test-merge-build-check.sh
(3,703) are single files, so an edit of either reaches all of it and neither parallelises under
`--jobs`; the six test-run members with one sourced fixture file are the pattern.

##### Proposed change

Move the `repeat` and `prepush` arms to sourced files, move-only. Split the two harnesses into
members over a sourced common file, as tools/test-test-run-common.sh does.

##### Done when

- The set of PASS/SKIP lines of each harness is the same before and after.
- `tools/test-harnesses.sh`'s manifest (:260-306) lists the members; `affected --harnesses` reaches
  only the member a subject edit touches.

##### Notes

Text mutants take `$SRC` = test-run.sh, so the staged file list of each member widens with every
file split out. Do not split tools/test-affected-tests.sh before the `affected` port is decided.
Related: #2587 (tier headroom under the merge-build bound), #1447 (legs onto `harness_leg_run`).

#### Are the real-dune leg registries generated from the table the scan already derives?
- Findings: TL-6
- Class: (b) own decision
- Suggested milestone: process (tooling/tests)

##### Problem

The set of harness legs that call `harness_real_dune` is written in `real_dune_legs`
(tools/test-harnesses.sh:309-314) and in tools/harness-skips-ci-shell-dune.txt (32 lines), derived
a third time by `Real_dune_legs` (test/operations/shell_scripts_parse.ml:4866) into
test/operations/harness_real_dune_legs.expected, and tools/test-real-dune-registrations.sh (896
lines) asserts the three agree.

##### Proposed change

Either generate the selector function and the skip list from the derived table, or have the legs
declare a `#real-dune` group that `--only '#real-dune'` selects, leaving no registry.

##### Done when

- A decision is recorded. If adopted: leg 2 of tools/test-real-dune-registrations.sh (the runtime
  hidden-dune check) still passes and CI's real-dune job runs the same legs.

#### Scan and tool comments state the contract, not the review history
- Findings: TS-13, TL-12
- Class: (a) M
- Suggested milestone: nitpick

##### Problem

test/support has 675 issue references and 267 lines that narrate review rounds, concentrated in
dune_stanza_scan.ml (81), agent_notes_scan.ml (58) and config_key_scan.ml (51); verdict_scan.ml has
none. Examples: agent_notes_scan.ml:268 "(Codex P2, round 6)", config_dep_resolution.ml:85
"(Codex P2, rounds 9 to 11 of PR #343)". In tools/, the headers of seven scripts total about 1,800
lines (test-run.sh 1-516, affected-tests.sh 1-516) and overlap docs/agent-notes/build-and-test.md;
tools/test-run.sh:2082 opens 13 lines of history with "This used to be three parties".

##### Proposed change

Delete sentences that tell how the code got here; keep the "Recognised forms (closed)" headers
(kernel_exec_scan.ml:85, premise_scan.ml:1) and pointers to design records
(dune_stanza_scan.ml:1672-1681). Trim script headers to usage and contract, pointing at the note.

##### Done when

- `/usr/bin/grep -c -i -E 'round [0-9]+|Codex (P[0-9]|review)'` over test/support/*.ml is near zero.
- `@test/operations/scans` passes; `-h` of tools/merge-build-check.sh (:231) and tools/owed-run.sh
  (:854) print the header, so their harness legs pin what must stay.

## 9. Method and limits

How the audit was done, so that its claims can be weighed.

- **Tree.** `lukstafi/ocannl-staging` master at `c240f2fd8` (2026-12-03). All line numbers refer
  to that commit. Nothing was built, run or modified; no issue was filed.
- **Readers.** 29 readers each read one file or one line range in full: `low_level.ml` in four
  ranges, `autotune.ml` in four, `c_syntax.ml` in three, `schedule.ml` and `row.ml` in two each,
  `shape.ml`, `sketch_families.ml`, the CUDA/HIP pair, the Metal/cc pair, the lifting tier, the cost
  model and caches, the foundation modules, the assignments and rewrite tier, the rest of
  `tensor/`, `lib/`, and two interface readers. `test/support` and `tools/` were read at lower
  depth: every header, the dune files, outlines and targeted greps, and the largest files in part.
  Each reader was told to judge from the code and to report "large for essential reasons" where
  that is the finding.
- **Editors.** Eleven section editors then re-checked the readers' reports against the source
  before condensing them: every claim of dead code, every suspected defect, every duplicate pair a
  size estimate rests on, and a sample of other line references. Each section ends with an
  "Editor's corrections" list of what changed. Claims are marked `verified` (re-checked by the
  editor or by the coordinator), `reader-verified` (the reader says how; not redone) or
  `suspected`.
- **What "verified" does not mean.** Verification is by reading and by grep. A "dead" value was
  searched for by name over `arrayjit/`, `tensor/`, `lib/`, `bin/`, `test/`, `tools/`, `docs/` and
  usually `benchmarks/`; a use through a first-class module, a functor argument or generated code
  can escape a name search. Every suspected defect is by reading only: none was reproduced, and
  each entry names the input that would confirm it.
- **Counts.** Issue-reference counts are lines matching `gh-ocannl-N`, `gh-N` or `#NNN`. The
  load-bearing versus removable ratios come from samples of 30 to 100 references per range and
  are estimates. Line-saving estimates are the readers' and are rough.
- **Not covered.** `bin/`, `benchmarks/`, `docs/` (other than as cross-references), the test
  bodies under `test/` outside `test/support`, the CI workflows, and the C text inside the
  `builtins_*` modules beyond its duplication between CUDA and HIP. The embedded Perl and Python in
  `tools/` was measured, not reviewed.
- **One deviation from pure reading.** The `tools/` reader ran four shell harnesses with
  `--list-legs` to count their gates; that runs their setup in a scratch directory and no leg body.
- **Scans.** The document itself was not run through `@test/operations/scans`. `config_usage_scan`
  reads inline code spans in Markdown under `docs/`, so committing this file may need a look there.
- **Interfaces.** `low_level.mli`, `schedule.mli` and `c_syntax.mli` were covered twice: by a
  dedicated interface reader and, at moderate depth, by the editors of their sections.
