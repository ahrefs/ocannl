# One backend-parameterised schedule legality judgment

Issues: [ahrefs/ocannl#1463](https://github.com/ahrefs/ocannl/issues/1463),
[ahrefs/ocannl#2665](https://github.com/ahrefs/ocannl/issues/2665) (`render_decline_inventory` and
`schedule_refusal_scan` rows),
[ahrefs/ocannl#2666](https://github.com/ahrefs/ocannl/issues/2666) (row Y3).
Waiting issues addressed below: #963, #2642, #2646, #2656, #2661, #2662.

**Date**: 2026-12-18
**Base checked**: `d5237a4c6cea32214cb625399069604b0fedb822`
**Status**: **Slices 1, 2, and 3 implemented** (Slice 1–2: typed `Low_level.parallel_violation`,
shared outer-local rule, #2662 `?static_indices` parity, `Backend_intf.legality_facts` + `?facts` on
`Schedule.op_legality`/`schedule_legality`, persisted `Low_level.optimized.privatized_tiles`,
shared `Schedule.resolve_bindings`/`decide_warp_reduce`, opaque `Schedule.Validated` + Stage A/B
compilation gates, and retirement of `Compile_driver.binding_race`; Slice 3: `Result.t`-returning
schedule transforms in `schedule.ml`, sketch builders in `sketch_families.ml`, `Schedule.apply_classified`,
`Sketch_families.sketch_schedule`, and `Result.t`-returning refusal fault seams, with
`schedule_refusal_scan` retained); `decide_register_tile` capability publication, scratch-frame
overflow typing, §4 probe consolidation, and scan retirement remain for follow-up slices.

## 1. Problem and current inventory

Legality of a scheduled routine is currently split across four places at `86da7228b`:

1. **`Schedule.op_legality` and `Schedule.schedule_legality`** (`arrayjit/lib/schedule.ml`):
   backend-free per-op and chain probes checking `scope_verdict` (scope grammar, `pipeline_violation`,
   `fragment_scope_violations`), `access_legality` (`loops_independent`, `stage_legality`,
   `tensorize_llc`, `Coalesce`, `Split_reduce`), and op preconditions via `apply_opt_op`. `Schedule.apply`
   does not consult `op_legality`.
2. **`Low_level.parallel_violation` / `validate_parallel_classified`** (`arrayjit/lib/low_level.ml`):
   whole-kernel hardware-annotation well-formedness parameterised by `~warp_size`, `~reassociable`,
   and `~fork_join`, called by `Autotune.validate_segments_for_model` and by Step 1
   (`validate_and_collapse`) of `C_syntax.compile_proc_units`.
3. **Render-time checks in `C_syntax`** (`arrayjit/lib/c_syntax.ml`):
   - Five `Backend_codegen` typed declines tracked by `render_decline_inventory`:
     - Paired with `Schedule.pipeline_violation`: `Read_outside_rotor`, `Rotor_not_serial`.
     - Render-only: `Low_level.validate_parallel`, `hardware_binding_race`
       (`refuse_unseparated_thread_write`, asked in `prepare_render` and in `try_warp_reduce`'s
       decline arm, and queried externally by `Compile_driver.binding_race` by rendering the entire
       routine and matching `"hardware_binding_race"`), and `warp_shuffle_nested_accumulation`
       (`try_warp_reduce`).
   - Schedule-reachable untyped `invalid_arg`s (fatal under `strict_failure_classification`):
     `try_warp_reduce`'s 13 `fail` preconditions (`c_syntax.ml:8182-8242`), `Get_dynamic` of a
     swizzled/pipelined node, and scratch-frame overflow.
   - Seven cc-only soft declines (`grid_serial_reason` in `parallel_grid_safe` /
     `collect_parallel_grid`), plus silent fallbacks (`declinef`, `Vectorization_declined`,
     `try_lane_all_reduce` serial fallback).
   - Capability cross-file mirror: `C_syntax.decide_register_tile` and `emit_register_tile` are
     already split (`c_syntax.ml:6418, 6543`), while `Sketch_families.tensorized_capability_refutation`
     still mirrors the static preconditions over `hardware_limits`.
4. **Default annotator** (`Schedule.analyze_parallel_chains`, `nest_hazards`, `scan_accesses`,
   `crosscheck_scratch_containment`): a generative analysis that duplicates `Low_level.affine_relations`
   access collection rather than acting as a refusal gate.

Because `op_legality` takes no backend facts, `Schedule.apply` consults no oracle, and
`validate_parallel` previously had no outer-local rule, a user schedule `[Retype { axis = i; ty = Workgroup }]`
over `Declare_local s; s = 100; for i { y[i] = s; s = i + 1 }` compiled on GPU backends and
silently dropped the loop-carried scalar state (gh-ocannl-2822).

## 2. Architecture: one judgment with two entry points

We adopt **one backend-parameterised legality judgment** split by scope — **per-move** versus
**finished kernel** — while keeping render-time checks inside `C_syntax` as assertions/backstops
for as-written IR or callers bypassing schedule application.

A single move in a multi-op schedule can legitimately pass through an intermediate state that
violates a kernel-global invariant (for example, retyping one companion nest before its sibling
leaves the second nest temporarily uncovered, or retyping a `Workgroup_reduce` loop before a later
`Split`/`Retype` establishes slot 0 and matching extents). Refusing kernel-global invariants after
every move would prune valid schedules.

### 2.1 Classification of every check

| Check | Target home | Category | Notes |
| --- | --- | --- | --- |
| Op preconditions (`Stage`, `Privatize`, `Split_reduce`, `Fold_mma`, `Tensorize`, `Coalesce`, ...) | Transform `*_plan` / `apply_*` | Per-move | Side-effect-free planners already landed (G9 #2708, t2852 #2796). |
| Scope grammar, `pipeline_violation`, `fragment_scope_violations` | Per-move (`op_legality`) + Finished-kernel (`pipeline_violation`) | Both | `Read_outside_rotor` and `Rotor_not_serial` stay checked on the finished kernel too. |
| Affine iteration independence (`loops_independent`, `loop_verdict`) | Per-move (`op_legality`) | Per-move | Uses shared `Low_level` outer-local effect predicate. |
| `Outer_local_write_in_hardware_loop` | Per-move (for bound axes) + Finished-kernel (`parallel_violation`) | Both | Slice 1 lands the finished-kernel rule under `not fork_join`; Slice 2 upgrades `op_legality`'s `Op_unknown` to `Op_illegal` when `facts` binds the axis. |
| Single-loop store separation (`unseparated_thread_write` on the op's own loop) | Per-move (`op_legality ~facts`) | Per-move | Checks only the loop being bound, never sibling-nest coverage. |
| `Low_level.parallel_violation` (all 11 typed rules: nonzero start, workgroup slot cap, scope hardware loop, barrier extents/guards, inserted collective uniformity, coverage, `Zero_out`, `Tile_mma` lane/base, outer-local write) | Finished-kernel (`Validated.check`) | Finished-kernel | Already called by `Autotune.validate_segments_for_model` and `C_syntax.compile_proc_units`. |
| Whole-kernel `hardware_binding_race` (`unseparated_thread_write`, including non-collective `Workgroup_reduce` lanes) | Finished-kernel (`Validated.check`) | Finished-kernel | Replaces `Compile_driver.binding_race`'s full-render hack. |
| `privatize_tile_lifetime` | Per-move + Finished-kernel | Both | Persist `Privatize` tile provenance on `Low_level.optimized` (alongside `pipelined` and `simdgroup_fragments`) so multi-`apply` schedules and bare `op_legality` see earlier tiles (#1463 comment 6326434444). |
| `try_warp_reduce` loop-local preconditions (whole warps `extent % warp = 0`, power-of-two `num_warps <= warp`, accumulator residency `f32`/`f64`, RNG storage pin when widened, live extent, `warp_size > 1`, `debug_log_from_routines` off) | Per-move (on `Retype Workgroup_reduce`) + Finished-kernel | Unsupported / Illegal | Audit each of the 13 `fail` arms before typing (see §2.2). |
| `try_warp_reduce` launch-geometry preconditions (slot 0 `c_syntax.ml:8218`, `extent = workgroup_x_extent` `8220`, sole workgroup axis past one warp `8234-8242`, `has_workgroup_staging` `8233`, `warp_shuffle_nested_accumulation` `8128`) | Finished-kernel (`Validated.check`) | Finished-kernel | A later `Split`/`Retype` of a sibling changes slot 0, `.x` extent, and sibling workgroup axes, so these must not refuse mid-chain. |
| `Get_dynamic` of swizzled/pipelined node | Finished-kernel (`Validated.check`) | Illegal / Unsupported | Structural check over the lowered IR; type instead of bare `invalid_arg`. |
| `grid_serial_reason` (7 cc-only soft declines in `parallel_grid_safe` / `collect_parallel_grid`) | Stays in `C_syntax` (soft fallback) | Profitable serial fallback | Semantics-preserving choice to iterate serially on CPU; never `Illegal_schedule`. |
| `declinef`, `Vectorization_declined`, `try_lane_all_reduce` serial fallback | Stays in `C_syntax` (silent fallback) | Semantics-preserving fallback | Renders valid code with identical values. |
| `max_workgroup_memory_bytes`, `max_thread_scratch`, scratch-frame overflow | `Schedule.check_hardware_limits_classified` | Resource limit (`Resource_exceeded`) | Convert scratch-frame overflow from bare `invalid_arg` to typed `Resource_exceeded`. |
| `C_syntax.decide_register_tile` vs `Sketch_families.tensorized_capability_refutation` | `Backend_intf.codegen_capabilities` | Capability predicate | Start from the already-landed `decide_register_tile` / `emit_register_tile` split (`c_syntax.ml:6418, 6543`); publish the static predicate on `codegen_capabilities` like `mma_accepts`. |
| `scan_accesses`, `nest_hazards`, `analyze_parallel_chains`, `crosscheck_scratch_containment` | Stays in `Schedule` default annotator | Generative analysis | Future cleanup may unify its access collector with `Low_level.affine_relations`; not a refusal site. |

### 2.2 Audit of `try_warp_reduce`'s 13 untyped `fail` preconditions

Before converting `c_syntax.ml:8117`'s `fail` (`invalid_arg`) calls into typed declines, each
precondition is classified into its exact category:

- **Finished-kernel `Illegal_schedule` / `Unsupported` (depend on launch geometry or backend capability):**
  slot 0 (`8218`), `extent = workgroup_x_extent` (`8220`), sole workgroup axis past one warp (`8234-8242`),
  `not serial_workgroup_lowering` (`8233`), backend binds workgroup slot 0 (`8227`), `Skip_debug_logging` (`8201`).
- **Loop-local `Unsupported` / `Illegal_schedule` (depend only on the loop and backend facts):**
  `extent % warp = 0` (`8213`), `Int.is_pow2 num_warps` (`8230`), `num_warps <= warp` (`8232`),
  `f32`/`f64` accumulator residency (`8182`), `Skip_accum_pinned` when residency widens storage (`8203`),
  `Skip_dead_level` (`8202`).
- **Internal compiler invariant (stays `invalid_arg`, never declined):**
  `inserted_collectives` drift check (`8260-8265`) and `assert (warp > 1 && Int.is_pow2 warp)` (`8165`).

## 3. Where the backend facts record lives

Checked directly from `arrayjit/lib/dune` and module imports:

```
Low_level  ──►  Backend_intf  ──►  Schedule  ──►  C_syntax  ──►  Autotune / Sketch_families
```

`Schedule` already imports `Backend_intf` (`hardware_limits`, `backend_facts`,
`codegen_capabilities`), and `C_syntax.codegen_capabilities (module Config)` already constructs
`Backend_intf.codegen_capabilities` from `C_syntax_config`. Putting the legality descriptor in
`Backend_intf` introduces **zero dependency cycles** and no new library.

We separate **stable backend facts** from **per-program resolved bindings**:

- **Stable capabilities (`Backend_intf.legality_facts`, derived once per backend):**
  - `binds_grid : bool` (`Option.is_some (hardware_index ~kind:\`Grid ~slot:0)`, matches `binds_hardware_grid`)
  - `binds_workgroup : bool` (`Option.is_some (hardware_index ~kind:\`Workgroup ~slot:0)`)
  - `fork_join_default : bool` (`not binds_grid`)
  - `warp_size : int` (0 on CPU; **32 on CUDA, Metal, and HIP** — `builtins_hip.ml:25` passes an
    explicit width of `32` to `__shfl_xor` even on wave64 CDNA devices, matching
    `hardware_limits.simdgroup_width`)
  - `has_workgroup_staging : bool` (`Option.is_some shared_decl_prefix && Option.is_some barrier_syntax`)
  - `accum_prec : Ops.prec -> Ops.prec` (already on `codegen_capabilities`)
- **Per-program resolved bindings (derived once from `(facts, opt)` inside `Validated.check`):**
  - `serial_workgroup_staging : bool` (`not facts.has_workgroup_staging` when `workgroup_shared` or
    `Workgroup_barrier` is present; sets effective `fork_join = facts.fork_join_default && not serial_workgroup_staging`)
  - `active_slots`, `bound_axes`, `deferred_lanes` (`Workgroup_reduce` symbols when `warp_size > 0`),
    and `thread_storage` classification.

`Low_level` stays below `Backend_intf` and continues taking plain scalar arguments (`~warp_size`,
`~reassociable`, `~fork_join`) projected from `legality_facts` by `Schedule` and `C_syntax`.

## 4. Cost to the search

Today `op_legality` + `schedule_legality` + callers can apply a single op up to 3–4 times
(`scope_verdict`, `access_legality` for `Stage`/`Split_reduce`/`Coalesce`, `schedule_legality` to
advance `opt`, then the caller in `autotune.ml` / `sketch_families.ml`), performing redundant
`hermetic_copy` calls and minting discarded tile/symbol UIDs.

Four measures keep the unified judgment cheaper than today's split checkers:

1. **Reuse read-only planners for applicability (deferred from Slice 2):** G9 (#2708) and t2852
   (#2796) already split `Stage`, `Privatize`, `Split_reduce`, `Fold_mma`, and `Tensorize` into
   side-effect-free planners (`stage_plan`, `privatize_plan`, `split_reduce_plan`, `fold_mma_plan`,
   `tensorize_llc`) that refuse before minting any tile, touching placements/traced store, or
   consuming UIDs. Switching `access_legality` and `split_reduce_hoist` to call those plans directly
   is deferred to a follow-up slice so Slice 2 preserves byte-identical emitted tile UIDs (§8).
2. **One caller-owned hermetic application per step:** `schedule_legality` advances one copy and
   returns the applied state to callers (eliminating the caller's duplicate `apply_classified`),
   while preserving `scope_verdict`'s fast path when `not (pipelined || fragmented || scoped)`.
3. **Single-pass `affine_relations` for outer-local checks (Slice 1):** `check_parallel` checks a
   cheap `has_set_local` predicate first and extracts `snd (affine_relations llc)` at most **once**
   per kernel (zero times on kernels without `Set_local`, i.e. nearly all matmul/conv/elementwise
   candidates).
4. **No full rendering to answer a legality query:** moving `hardware_binding_race` into
   `Validated.check` retires `Compile_driver.binding_race`, which currently renders the whole
   kernel into `PPrint` documents solely to catch one exception.

## 5. Barrier rule vs uniformity rule

Today `Low_level` has two separate rules for collective synchronization:

- **Explicit IR barriers (`Workgroup_barrier` and `Tile_mma`):** `check_parallel` enforces a strict
  no-`If` rule (`Barrier_under_guard`) plus kernel-wide `Barrier_workgroup_extent_mismatch`.
- **Inserted collectives (`workgroup_reduce_sites` / `inserted_collectives`):** uses
  `uniform_scalar ~lane` to distinguish workgroup uniformity (`Workgroup_uniform`: no enclosing
  `Workgroup` loop; guards depend only on constants and non-`Workgroup` index symbols) from warp
  uniformity (`Warp_uniform`: slot >= 1 workgroup symbols are uniform within a warp).

**Decision:**

- Share **one** `control_uniformity` analysis (`Workgroup_uniform` | `Warp_uniform`) between
  `workgroup_reduce_sites` and `serialize_workgroup_barriers`'s `scalar_is_wg_uniform`.
- **Keep the stricter explicit-barrier policy (`Barrier_under_guard`, `Barrier_workgroup_extent_mismatch`)
  in Slice 1.** Concrete code blocker: in `Low_level.serialize_workgroup_barriers`, `finish_stmts`
  (`low_level.ml:17628-17640`) already handles a top-level workgroup-uniform `If` around a sync
  (used for a narrower `Grid` nest), whereas `split_plain` (`low_level.ml:17515-17519`, inside a
  `For_loop`) raises `invalid_arg "unexpected conditional sync in split_plain"` on any guarded sync.
  Relaxing `Barrier_under_guard` to `Workgroup_uniform` must wait until `split_plain` supports
  uniform conditional syncs and proves uniform participation across enclosing loops, guards,
  launch-extent masking, duplicated loop occurrences, and `Tile_mma` brackets.

## 6. Evidence types and scan boundaries (#2665)

Per the mid-wave decision (`ahrefs/ocannl#1463#issuecomment-7801683296`), this design note claims
only guarantees that OCaml's type system actually enforces. Slice 1 claims the retirement of
neither `render_decline_inventory` nor `schedule_refusal_scan`.

### 6.1 `render_decline_inventory` and opaque `Schedule.Validated.t`

Row G3 (#2818) already introduced `[@@unboxed]` phase wrappers inside `C_syntax.compile_proc_units`
(`validated_llc`, `rotor_checked_llc`, `launch_plan`). The cross-module evidence type generalizes
that pattern while staying **opaque** outside its producer (`Schedule`) and consumer (`C_syntax`):

```ocaml
module Validated : sig
  type t

  val check :
    facts:Backend_intf.legality_facts ->
    Low_level.optimized ->
    (t, legality_violation) Result.t

  val facts : t -> Backend_intf.legality_facts
end
```

- **No mutable handle escapes:** `Low_level.optimized` carries a mutable `optimize_ctx.placements`
  table (`Tn.Placements.t`, mutated in place by passes such as `Schedule.with_fission_state`) and
  lazy `Tnode.t` dimensions (`Tn.dims`). By default `Low_level.hermetic_copy` forks `optimize_ctx`
  via `copy_optimize_ctx` (copying the placement table while sharing the persistent `traced_store`
  in O(1) and the underlying `Tnode.t` values including `Tn.dims`); only an explicitly supplied
  `~optimize_ctx` bypasses that fork and shares placements (`arrayjit/lib/low_level.mli`
  `hermetic_copy`; `docs/agent-notes/scheduling-and-autotune.md#cache-regimes-and-placement-replay`). Even without
  `hermetic_copy`, the validated `opt` itself holds its mutable `optimize_ctx.placements` and
  shared `Tn.dims`. (Lowered IR index vectors — `Set.idcs`, `Set_dynamic.idcs`,
  `Set_from_vec.idcs`, `Tile_mma` operand indices, `Local_scope.orig_indices`, `Get`/`Get_dynamic`/
  `Get_merge_buffer`, and `Read_*` — are now immutable abstract `Indexing.Index_vec.t` values and
  store `debug` fields are immutable as of `ahrefs/ocannl#2923` stage a, so index vectors are no
  longer a post-validation mutation hazard.) Exposing `Validated.proc` or
  `Validated.llc : t -> Low_level.t` would still let a caller mutate the validated `opt`'s
  placements or shared node dimensions through an alias after validation while retaining a stale
  `Validated.t`.
- Therefore `Validated.t` exposes **no** accessor returning a mutable `Low_level.t` or
  `Tn.Placements.t`. To guarantee zero shared mutable state between validation and emission, Slice
  2 must either:
  1. freeze/deep-copy the remaining mutable handles read by validation and emission
     (`Tn.Placements.t`, `Tn.dims`) into an internal immutable representation owned exclusively by
     `Validated.t`, consumed directly by `C_syntax`, or
  2. run `Validated.check` immediately inside the emission boundary with no escaped `Validated.t`
     handle that outlives emission.
- **Slice 2 compilation boundary (current):** `Schedule.Validated.check` exposes the standalone
  opaque attestation `(t, legality_violation) Result.t` over `(facts, opt)` (Stage A
  `Schedule.check_entry` + `Low_level.guard_annotated_extents` + Stage B `Schedule.check_resolved`
  with an empty `parallel_grid` set). Inside `C_syntax.compile_proc_units`, Stage A runs at
  `validate_and_collapse` and Stage B runs at `prepare_render` (receiving `cc`'s
  `collect_parallel_grid` set and `lp_proc`), both translated through one exhaustive
  `raise_legality_violation` transport into `Cause_at (Backend_codegen, ...)`. Downstream
  render-time checks (`check_rotors`, `pp_pipelined_rotation`, `try_warp_reduce`) stay as
  internal-invariant `invalid_arg` assertions guarding against compiler drift.
- **Future scan retirement target (not yet met in Slice 2):** `render_decline_inventory` is retired
  only once (1) validation and emission share zero mutable state across `Validated.t` (no aliased
  `Tn.Placements.t`, `Tn.dims`, or `traced_store`), (2) emission reads only that isolated evidence
  (including `cc`'s pool-parallel `Grid` decision), and (3) `C_syntax` constructs **zero**
  `Cause_at (Backend_codegen, Illegal_schedule | Unsupported)` declines (leaving only external
  compiler failures as `Backend_rejected` in the post-render compile stage). Until those three
  conditions hold, `render_decline_inventory` remains active.

### 6.2 `schedule_refusal_scan` and `Result.t`-returning transforms

In **Slice 3 (implemented)**, transform functions in `arrayjit/lib/schedule.ml` and sketch builders
in `arrayjit/lib/sketch_families.ml` replace `raise (refuse ...)` with
`('a, Schedule.refusal) Result.t` (where `type refusal = Schedule_outcome.cause`) threaded via
locally scoped `Result_syntax` `let*`, and `Schedule.apply_classified` /
`Sketch_families.sketch_schedule` return `Result.t` directly rather than catching exceptions for
candidate declines. `Schedule.apply` preserves its public `Invalid_argument` contract via
`Schedule_outcome.raise_cause`. In the **callback follow-up slice (implemented)**,
`Schedule.fission_segmented`, `Schedule.fission_replay`, `Autotune.tuner_fission`,
`Autotune.tuner_fission_replay`, `Autotune.sketch_segmentation`, `Autotune.sketch_replay`, and
their fallible callbacks (`~preset`, `~schedule`, `~sketch`) also return `Result.t`, with
`with_fission_state` restoring registered placement promotions on `Error` as well as on raised
exceptions (including asynchronous interrupts). `Schedule.or_raise_transform` now stays strictly at
outer `?lowered_transform` / non-search library entry points (`fission_scheduled`,
`maybe_default_schedules`, `compile_candidate_gated`'s `staged` handoff, `seeded_default_transform`,
`pinned_sketch_transform`, `model_explain_of`), `bin/`, `benchmarks/`, and tests.

`Result.t` types the declines a candidate makes on purpose and forces callers to handle them
exhaustively. However, OCaml has no checked-exception or effect system: a transform returning
`(Low_level.optimized, refusal) Result.t` still compiles if any branch raises on a
candidate-dependent precondition — and shadowing a few unqualified names leaves qualified and
formatted paths (`Stdlib.invalid_arg`, `Base.invalid_argf`, `failwithf`, `failwiths`, qualified
exception constructors — all explicitly covered by `schedule_refusal_scan.ml:17-20,118-123`)
reachable.

- **Scan retirement condition:** `schedule_refusal_scan` **remains active until a mechanism types
  the raise surface** (covering qualified and formatted raises, not merely unqualified shadows).
  Slice 3 keeps the scan active and unloosened, with both `refuse` bindings retained as its typed
  alternatives.

### 6.3 Longer-term path to retiring both checks (Option B, tracked by `ahrefs/ocannl#2923` / row Y3)

Retiring both scans structurally without defensive copies at the `Validated.t` boundary requires
two compiler-wide investments:

1. **Immutable `Low_level.t` and `Tnode.t` facts across the compiler:**
   - **Stage a (implemented, `ahrefs/ocannl#2923`):** replaced mutable lowered IR index arrays
     (`Set`, `Set_dynamic`, `Set_from_vec`, `Tile_mma`, `Local_scope.orig_indices`, `Get`,
     `Get_dynamic`, `Get_merge_buffer`, `Read_*`) with the abstract read-only `Indexing.Index_vec.t`
     (OCaml >= 5.3.0 compatible; `Stdlib.Iarray` requires 5.4) and removed `mutable` from the three
     store `debug` fields. `Indexing.projections` (`project_lhs`, `project_rhs`) stay arrays and are
     never shared by reference with lowered IR.
   - **Remaining:** freeze placement tables at phase boundaries (depends on `ahrefs/ocannl#1000`
     Slices 3/6 `Placements.sealed`, tracked in stage b of `#2923`); `Tn.dims` remains a lazy shape
     field owned by `tnode.ml` (`docs/design/gh-ocannl-1000.md` §6 keeps lazy shape fields out of
     Y1).
2. **Typed raise surface for transform modules (deferred to `#2923` stage b):** compile transform
   modules inside a restricted prelude / `-no-open` library boundary (or effect-typed transform
   monad / AST-enforced boundary) where all unqualified, qualified, and formatted raise paths are
   unreachable except through an explicit internal-invariant escape hatch.

Until both remaining pieces land and `C_syntax` emits zero `Illegal_schedule | Unsupported`
declines, both `render_decline_inventory` and `schedule_refusal_scan` stay active.

## 7. Failure taxonomy and waiting issues

To unblock the six waiting issues consistently, compiler failures follow one three-way taxonomy:

1. **Candidate schedule decline** (search/candidate-level refusal): typed `Result.t` or
   `Schedule_outcome.Cause_at` (`Illegal_schedule`, `Unsupported`, `Resource_exceeded`). Never
   `Assert_failure` or bare `Invalid_argument`.
2. **User API / configuration / lowering error** (invalid user input outside candidate search):
   `Utils.User_error` naming the offending input, key, or constraint. Never `Assert_failure` or raw
   `Bigarray` / `Int.of_string` exceptions.
3. **Internal compiler invariant violation** (bug in a pass, broken pre-validated IR, `List.zip_exn`
   inside an analysis): `Invalid_argument` or `Assert_failure`, propagating unclassified as `Fatal`
   under `strict_failure_classification` (F3's guarantee).

| Waiting issue | How this design serves it |
| --- | --- |
| **#963** (cross-statement conflicts on a pinned device cell across barrier regions; item 2 already landed in `staging#684`) | Slots directly into finished-kernel `Validated.check` as a new typed `legality_violation` constructor, gated on `not fork_join` and using the resolved active slots (`Tile_mma` barrier-strength). Running at finished-kernel level avoids refusing intermediate states of multi-op schedules. |
| **#2662** (`schedule_legality` / `scope_verdict` omit `~static_indices`, misjudging `Privatize`) | **Fixed in Slice 1 (this PR):** `~static_indices` becomes a required argument of internal `Schedule.start_application` and an optional `?static_indices` on `Schedule.op_legality`, `scope_verdict`, and `Schedule.schedule_legality`, forwarded by callers with ranges in scope. |
| **#2646** (`Schedule_cache.to_saved` raises untyped `Invalid_argument` on unresolvable/doubly-bound symbols) | Served by category 1 (`Result.t` / typed `Cause_at (Transform, Illegal_schedule _)` matching `of_saved`), so doubly-bound symbols decline cleanly instead of aborting strict search. |
| **#2642** (`multidev_cc` `assert (Domain.is_main_domain ())` from spawned domains) | Not a schedule legality check; served by category 2: either lift the restriction or document it in `context.mli` and raise `Utils.User_error`. |
| **#2656** (`nn_blocks.ml` `RoPE` odd `d_k` `Assert_failure`, `dense_one_hot_of_int_list` index error, `train.ml` `Int.of_string`) | Not a schedule legality check; served by category 2 (`Utils.User_error` naming the invalid argument or config key). |
| **#2661** (`validate_lane_bounds` `Invalid_argument` if user-reachable) | Not a schedule legality check; served by category 2 (`Utils.User_error` if user-reachable, else category 3 internal invariant). |

## 8. Implementation sequence

1. **Slice 1 (this PR):**
   - Land this note (`docs/design/gh-ocannl-1463.md`).
   - Give `Low_level.parallel_violation` a typed 11-constructor variant and single exhaustive
     `parallel_violation_message` renderer.
   - Extract one shared `lane_all_reduce_local` recognizer (`reassociable id.tn && accum_local_update_parts`)
     and one shared outer-local effect-row predicate (shared with `Schedule.loop_verdict`).
   - Enforce `Outer_local_write_in_hardware_loop` in `Low_level.check_parallel` when `not fork_join`
     over active (`slot_max_extent > 1`), live hardware loops in a single `has_set_local`-gated
     `affine_relations` pass.
   - Fix #2662 (`~static_indices` required on `start_application`, threaded into `op_legality` /
     `scope_verdict` / `schedule_legality` and callers).
2. **Slice 2 (implemented):**
   - Add `Backend_intf.legality_facts` (derived once per dialect via `C_syntax.legality_facts`,
     exposed as `legality_facts : legality_facts option` on `codegen_capabilities`) and optional
     `?facts` on `Schedule.op_legality` / `Schedule.schedule_legality` enforcing move-local
     outer-local writes (`Low_level.outer_local_write_in_hardware_loop`, gated strictly on the
     moved loop's own live extent > 1) and move-local store separation (`unseparated_thread_write`
     with `active:[]` and non-moved symbols deferred; no IR application for `Retype`). Existing
     search call sites in `autotune.ml` and `sketch_families.ml` propose only `Swap`/`Coalesce`/
     `Split_reduce`/serial `Split`/`Vectorized`/`Tensorize` and leave `?facts` omitted until a
     search site proposes a hardware-binding move.
   - Persist `Privatize` `(target, tile)` provenance on `Low_level.optimized.privatized_tiles`
     (preserved through `serialize_workgroup_barriers` and filtered by tile membership in
     `segment_optimized`) so bare `op_legality`, second `apply_classified`, and finished-kernel
     validation all enforce `privatize_tile_lifetime`.
   - Share one `Schedule.resolve_bindings` and one `Schedule.decide_warp_reduce` between
     `Schedule` and `C_syntax`; add opaque `Schedule.Validated` (`check`, `facts`; no mutable
     accessors), Stage A (`Schedule.check_entry`) and Stage B (`Schedule.check_resolved`) wired
     into `C_syntax.compile_proc_units` via one exhaustive `raise_legality_violation` transport;
     demote downstream `check_rotors`, `pp_pipelined_rotation`, and `try_warp_reduce` checks to
     `invalid_arg` internal-invariant backstops; delete `refuse_unseparated_thread_write` and
     `Compile_driver.binding_race`; reimplement `Ll_test.cuda_like_binding_race` via
     `Schedule.Validated.check`.
   - Keep `render_decline_inventory` active (Option A): `Tn.Placements.t`, `Set.idcs`,
     `Set_from_vec.idcs`, `Get` index arrays, `Tn.dims`, and `traced_store` remain shared mutable
     handles across validation and emission, and `cc` `collect_parallel_grid` decides pool-parallel
     `Grid` bindings at render time.
3. **Slice 3 (implemented):**
   - Migrate `schedule.ml` transforms, `apply_classified`, `sketch_families.ml` builders, and
     `sketch_schedule` to return `('a, Schedule.refusal) Result.t` (`type refusal =
     Schedule_outcome.cause`), threaded with locally scoped `Result_syntax` `let*`, preserving every
     `check`/`feature` key, detail string, competing-refusal evaluation order, and minting boundary;
     retire private `exception Split_reduce_inner_cell` in favor of a private structured error
     consumed directly by `split_reduce_hoist` and `apply_opt_op_unchecked`; convert
     `Schedule.with_transform_fault`, `Sketch_families.with_sketch_builder_fault`, and
     `Autotune.on_privatize_proposal` to return `(unit, refusal) Result.t`; add
     `Schedule.or_raise_transform` for exception-transporting compilation/fission/replay callbacks;
     keep `schedule_refusal_scan` active until a mechanism types the raise surface (§6.2–§6.3).
   - **Callback slice (implemented):** migrate `Schedule.fission_segmented`, `fission_replay`,
     `reduction_zero_fold`, `misfit_segmentation`, `Autotune.tuner_fission`,
     `tuner_fission_replay`, `sketch_segmentation`, `sketch_replay`, `seeded_replay_fission`,
     `saved_fission_replay`, `candidate_transform`, and `model_default`'s selection/application
     to `Result.t`, with `with_fission_state` rolling back registered promotions on `Error` as well
     as on exceptions; keep `or_raise_transform` strictly at outer `?lowered_transform` /
     non-search / test / CLI boundaries.
4. **Follow-up slices (deferred from Slices 2–3):**
   - Extract and publish the static capability subset of `C_syntax.decide_register_tile` on
     `Backend_intf.codegen_capabilities`, type scratch-frame overflow as `Resource_exceeded`, and
     consolidate §4 `split_reduce_plan` / `stage_plan` probes (verified separately against emitted
     tile-UID naming stability).
   - **Slice 4 (if needed when guarded staged tiles arise):** unify `workgroup_reduce_sites` and
     `serialize_workgroup_barriers` uniformity predicates, extend `split_plain` for uniform
     conditional syncs, and relax `Barrier_under_guard`.
