# One backend-parameterised schedule legality judgment

Issues: [ahrefs/ocannl#1463](https://github.com/ahrefs/ocannl/issues/1463),
[ahrefs/ocannl#2665](https://github.com/ahrefs/ocannl/issues/2665) (`render_decline_inventory` and
`schedule_refusal_scan` rows),
[ahrefs/ocannl#2666](https://github.com/ahrefs/ocannl/issues/2666) (row Y3).
Waiting issues addressed below: #963, #2642, #2646, #2656, #2661, #2662.

**Date**: 2026-12-22
**Base checked**: `3830f009b7ea3312a5a32014de190d3a9e1f336c`
**Status**: **Slices 1–3, callback slice (`#2930`), and `#2923` stages a–b implemented** (Slice 1–2:
typed `Low_level.parallel_violation`, shared outer-local rule, #2662 `?static_indices` parity,
`Backend_intf.legality_facts` + `?facts` on `Schedule.op_legality`/`schedule_legality`, persisted
`Low_level.optimized.privatized_tiles`, shared `Schedule.resolve_bindings`/`decide_warp_reduce`,
opaque `Schedule.Validated` + Stage A/B compilation gates, and retirement of
`Compile_driver.binding_race`; Slice 3 + callback slice `#2930`: `Result.t`-returning schedule
transforms in `schedule.ml`, sketch builders in `sketch_families.ml`, `Schedule.apply_classified`,
`Sketch_families.sketch_schedule`, fission/replay callbacks with interrupt-safe `Error` rollback,
and `Result.t`-returning refusal fault seams; `#2923` stage a `#2972`: read-only
`Indexing.Index_vec.t` and immutable store `debug` fields; `#2923` stage b: empirical prelude
evaluation and `#1000` placement-discharge record settling that both `render_decline_inventory` and
`schedule_refusal_scan` remain active under explicit retirement/reopen conditions);
`decide_register_tile` capability publication, scratch-frame overflow typing, §4 probe
consolidation, and `#1000` Slice 6 placement sealing remain for follow-up slices.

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

- **No mutable handle escapes:** `Low_level.optimized` still carries a mutable
  `optimize_ctx.placements` table (`Tn.Placements.t`, mutated in place by passes such as
  `Schedule.with_fission_state`) and references `Tnode.t` nodes whose lazy shape/precision fields
  (`Tn.dims`, `Tn.storage_prec`, etc.) and remaining mutable fields are inventoried in
  [gh-ocannl-1000.md](gh-ocannl-1000.md) §6. By contrast, lowered IR index vectors (`Set.idcs`,
  `Set_dynamic.idcs`, `Set_from_vec.idcs`, `Tile_mma` operand indices, `Local_scope.orig_indices`,
  `Get`/`Get_dynamic`/`Get_merge_buffer`, and `Read_*`) and store `debug` fields are immutable as
  of `ahrefs/ocannl#2923` stage a (`lukstafi/ocannl-staging#2972`, merge `48ec43954`),
  `Low_level.traced_store` / `traced_array` are immutable persistent structures as of
  `ahrefs/ocannl#1000` Slice 2 (`lukstafi/ocannl-staging#2967`), and `optimize_ctx.computations`
  plus `alias_candidates` are persistent as of `#1000` Slice 3 (`lukstafi/ocannl-staging#2973`,
  merge `c854533a3`). By default `Low_level.hermetic_copy` forks `optimize_ctx` via
  `copy_optimize_ctx` (copying the remaining mutable tables while sharing persistent
  `traced_store`, `computations`, and `alias_candidates` in O(1) and sharing the underlying
  `Tnode.t` values); only an explicitly supplied `~optimize_ctx` bypasses that fork and shares
  placements (`arrayjit/lib/low_level.mli` `hermetic_copy`;
  `docs/agent-notes/scheduling-and-autotune.md#cache-regimes-and-placement-replay`). Even without
  `hermetic_copy`, `Schedule.Validated.t` currently stores only `{ facts :
  Backend_intf.legality_facts }` — not a snapshot of `opt`. Inside validation,
  `Schedule.check_entry` copies `opt.optimize_ctx.placements` via `Tn.Placements.copy` solely to
  keep `Low_level.parallel_violation`'s forcing queries side-effect-free, while
  `Schedule.check_resolved` reads the live table via `thread_storage_peek`, and
  `Low_level.serialize_workgroup_barriers` still mutates `placements` for minted
  `serial_wg_namespace` replicas. Exposing any mutable IR or placement accessor on `Validated.t`
  would let a caller invalidate an attestation post-check.
- Therefore `Validated.t` exposes **no** accessor returning a mutable `Low_level.t` or
  `Tn.Placements.t`. To guarantee zero shared mutable state between validation and emission, a
  future retirement path must either:
  1. freeze/deep-copy every remaining mutable handle read by both validation and emission
     (`Tn.Placements.t` — discharged by `#1000` Slice 6 — plus the lazy `Tnode.t` handles below)
     into an internal immutable representation owned exclusively by `Validated.t`, consumed
     directly by `C_syntax`, or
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
- **Retirement conditions status (checked at `3830f009b`, after `#2923` stage a and `#1000`
  Slice 3):** `render_decline_inventory` scans every `arrayjit/lib/**.ml` and retires only once
  all three conditions hold simultaneously. Placement-table freezing is **not** built separately
  under `#2923` (per tier-2 recommendation `ahrefs/ocannl#2923#issuecomment-7899809872`); it is
  owned by `ahrefs/ocannl#1000` ([gh-ocannl-1000.md](gh-ocannl-1000.md) §§2.1–2.2, 8), whose
  immutable `Tnode.Placements.open_` / `sealed` types, `seal`, `seal_node`, `decided`, and
  `decided_exn` landed in Slice 3 (`lukstafi/ocannl-staging#2973`, merge `c854533a3`), whose
  `open_` threading and `hermetic_copy` removal land in Slices 4–5, and whose **Slice 6** seals
  candidates at `Backends.compile_lowered` (before `plan_alias_spans`, validation, and rendering,
  plus private seals in `Autotune.validate_segments_for_model` and `Schedule_cache.canonicalize`),
  deletes forcing readers/peeks, and gives `Low_level.serialize_workgroup_barriers` replicas
  `Minted Minted_local` ([gh-ocannl-1000.md](gh-ocannl-1000.md) §2.2).

| Retirement condition | At `3830f009b` | After `#1000` Slice 6 as designed |
| --- | --- | --- |
| (1) Validation and emission share zero mutable state affecting the judgment across `Validated.t` | **Unmet (partially discharged).** Lowered IR index vectors (`Indexing.Index_vec.t`) and store `debug` fields are immutable (`#2923` stage a, `#2972`); `traced_store` / `traced_array` are immutable (`#1000` Slice 2, `#2967`); `optimize_ctx.computations` and `alias_candidates` are persistent (`#1000` Slice 3, `#2973`). Still shared and mutable: `optimize_ctx.placements` (`Tn.Placements.t`), `Tn.backend_info` (written by `C_syntax` via `Tn.add_backend_info`, retired in `#1000` Slice 7 per [gh-ocannl-1000.md](gh-ocannl-1000.md) §6), and `Tn.dims : int array Utils.Lazy.t` (read by both `Low_level.unseparated_thread_write` and `C_syntax`, returning a mutable `int array` even once forced, matching `Schedule.Validated`'s caveat in `arrayjit/lib/schedule.mli`). By contrast, `Tn.storage_prec : Ops.prec Utils.Lazy.t` (forced by `Schedule.decide_warp_reduce` and `C_syntax`) is backed by `Prec_cell`, which rejects post-forcing mutations (`arrayjit/lib/tnode.mli`), so once forced during validation it is not a post-validation mutation hazard. All 10 mutable `Tnode.t` fields and the 4 out-of-scope lazy fields (`dims`, `padding`, `storage_prec`, `delayed_prec_unsafe`) are accounted for in [gh-ocannl-1000.md](gh-ocannl-1000.md) §6. | Placement-table half **discharged** (`Tn.Placements.t` → `Tnode.Placements.sealed` at `Backends.compile_lowered`; forcing readers/peeks deleted; `serialize_workgroup_barriers` replicas `Minted Minted_local`). Overall condition remains **unmet**: `Tn.dims` (and the other lazy `Tnode.t` fields) have no owning slice in `#1000` ([gh-ocannl-1000.md](gh-ocannl-1000.md) §6), so `#1000` alone cannot eliminate the post-validation mutable-`dims` hazard without either freezing/copying `Tn.dims` or validating inside the emission boundary. |
| (2) Emission reads only that isolated evidence, including `cc`'s pool-parallel `Grid` decision | **Unmet.** `Schedule.Validated.t` stores only `{ facts }`; standalone `Validated.check` passes an empty `parallel_grid` set, while `C_syntax.compile_proc_units` does not consume `Validated.t` and instead runs `Schedule.check_entry` in `validate_and_collapse` and `Schedule.check_resolved` in `prepare_render` with `collect_parallel_grid`'s host-pool `Grid` decision. | Unchanged by `#1000` Slice 6 (**unmet**). |
| (3) Zero `Cause_at (Backend_codegen, Illegal_schedule \| Unsupported)` constructions across the scanned corpus (`arrayjit/lib/**.ml`) | **Unmet.** 10 sites remain across `arrayjit/lib/`: 9 arms in `C_syntax.raise_legality_violation` (3 oracle-paired: `Rotor_not_serial`, `Read_outside_rotor`, `Privatize_tile_split`; 6 render-only: `Low_level.validate_parallel`, `dynamic_access_of_swizzled_or_pipelined_tile`, `hardware_binding_race`, `warp_shuffle_nested_accumulation`, `warp_shuffle_launch_geometry`, `warp_shuffle_unsupported`) plus `Low_level.validate_parallel_classified` (called by `Autotune.validate_segments_for_model`). | Unchanged by `#1000` Slice 6 (**unmet**). |

  **Verdict (`render_decline_inventory`):** **stays active.** Reopen retirement only after `#1000`
  Slice 6 has landed, mutable `Tn.dims` arrays are isolated (frozen/copied) or validated inside
  emission (whereas `Tn.storage_prec` is already immutable once forced via `Prec_cell`), `cc`'s
  `collect_parallel_grid` decision feeds into the evidence consumed by `C_syntax`, and all 10
  `Backend_codegen` `Illegal_schedule | Unsupported` constructions across `arrayjit/lib/**.ml` are
  retired (leaving only post-render external compiler failures as `Backend_rejected`).

### 6.2 `schedule_refusal_scan` and `Result.t`-returning transforms

In **Slice 3 (implemented)**, transform functions in `arrayjit/lib/schedule.ml` and sketch builders
in `arrayjit/lib/sketch_families.ml` replace `raise (refuse ...)` with
`('a, Schedule.refusal) Result.t` (where `type refusal = Schedule_outcome.cause`) threaded via
locally scoped `Result_syntax` `let*`, and `Schedule.apply_classified` /
`Sketch_families.sketch_schedule` return `Result.t` directly rather than catching exceptions for
candidate declines. `Schedule.apply` preserves its public `Invalid_argument` contract via
`Schedule_outcome.raise_cause`. In the **callback follow-up slice (implemented,
`lukstafi/ocannl-staging#2930`, merge `7cc191769`)**, `Schedule.fission_segmented`,
`Schedule.fission_replay`, `Autotune.tuner_fission`, `Autotune.tuner_fission_replay`,
`Autotune.sketch_segmentation`, `Autotune.sketch_replay`, and their fallible callbacks (`~preset`,
`~schedule`, `~sketch`) also return `Result.t`, with `with_fission_state` restoring registered
placement promotions on `Error` as well as on raised exceptions (including asynchronous
interrupts). Since `#3027` a refusal also crosses the compile entries that return an outcome as a
value, so `Schedule.or_raise_transform` stays strictly in raising wrappers: the library's
(`fission_scheduled`, `maybe_default_schedules`, `Schedule_cache.tn_of_ref`,
`pinned_sketch_transform`, `model_explain_of`), `lib/`, `bin/`, `benchmarks/`, and tests.

`Result.t` types the declines a candidate makes on purpose and forces callers to handle them
exhaustively. However, OCaml has no checked-exception or typed-effect system: a transform
returning `(Low_level.optimized, refusal) Result.t` still compiles if any branch raises on a
candidate-dependent precondition — and shadowing a few unqualified names leaves qualified and
formatted paths (`Stdlib.invalid_arg`, `Base.Printf.invalid_argf`, `Base.Printf.failwithf`,
`Base.Error.raise_s`, compilation-unit paths such as `Base__Printf.failwithf` and
`Stdlib__Printexc.raise_with_backtrace`, `Invalid_argument`/`Failure` constructors, and
cross-module laundered raises such as `Schedule_outcome.raise_cause`) reachable. In
`test/operations/schedule_refusal_scan.ml`, `untyped_idents` (`invalid_arg`, `invalid_argf`,
`failwith`, `failwithf`, `failwiths`, however qualified) and `untyped_constructors`
(`Invalid_argument`, `Failure`, however qualified) — exercised by `control_cases` — cover the
`invalid_arg`/`failwith` family and those two exception constructors strictly before the bound
(`apply_classified` in `schedule.ml`, `sketch_schedule` in `sketch_families.ml`), not arbitrary
qualified exception constructors or `raise_s`.

- **Scan verdict (settled by §6.3 below):** `schedule_refusal_scan` **stays active** with both
  `refuse` bindings retained as its typed alternatives, under the explicit reopen conditions in
  §6.3.

### 6.3 Evaluation of a raise-free transform prelude and `#2923` closure (row Y3)

Stage a of `ahrefs/ocannl#2923` (`lukstafi/ocannl-staging#2972`, merge `48ec43954`) froze lowered
IR index vectors (`Indexing.Index_vec.t`, OCaml >= 5.3.0 compatible; `Stdlib.Iarray` requires
5.4) and removed `mutable` from the three store `debug` fields, while placement-table freezing
belongs to `#1000` Slices 3/6 (§6.1). Stage b evaluates whether any OCaml compiler mechanism can
retire `schedule_refusal_scan` on the post-`#2930` / post-`#2972` / post-`#2973` surface.

#### Evaluation yardstick and prototype setup

The scan does **not** aim for total exception freedom: per §7 (category 3), `schedule.ml`'s doc
on `refuse`, and `schedule_refusal_scan.ml`'s header, internal-invariant failures (`_exn` helpers
such as `List.zip_exn` and `Option.value_exn`, `Array.get` / `Indexing.Index_vec.get` bounds
checks, `assert false`, `Match_failure`, `1 / 0`, and exceptions from lower modules) are
**intentionally fatal** during ordinary candidate search under `strict_failure_classification` so
a search catches transform bugs rather than counting them as declines (with `Schedule_outcome.classify_raw`'s
narrow `Cache_replay` exception containing an unwrapped `Assert_failure` or `Stack_overflow` to
evict a stale cache entry). Blanket exception conversion is unsuitable for the same reason:
`Schedule_outcome.protect` distinguishes classified causes from raw exceptions, and
`Schedule.with_fission_state` rolls back placements on both `Error` and exceptions. Note also
that `Schedule_outcome.protect` turns a containable raised `Schedule_outcome.Cause_at (Transform,
...)` into `Classified`, so a direct `raise (Cause_at ...)` before the bound bypasses `Result.t`
typing without aborting search, whereas an unmarked `invalid_arg` is fatal.

Each option is therefore scored on two questions: (1) does it turn unmarked direct raises
(unqualified, module-qualified, compilation-unit-qualified, formatted, explicit `Invalid_argument`
/ `Failure` constructors, and laundered `Schedule_outcome.raise_cause`) into a build error, and
(2) does it provide a per-site escape hatch (`invariant : string -> 'a`) for the legitimate
internal-invariant raises §7 requires (7 real marked sites before `apply_classified` in
`schedule.ml` and 3 before `sketch_schedule` in `sketch_families.ml`)?

**Prototypes run (OCaml 5.5.1, Dune 3.24.2, base `3830f009b7ea3312a5a32014de190d3a9e1f336c`):**

1. **Focused transform probe (`Schedule.coalesce_body`):** extracted `arrayjit/lib/schedule.ml`'s
   151-line `coalesce_body` (inside the scanned region; uses `Result_syntax`, `refuse`,
   `Indexing.Index_vec.get`, `Tn.dims`, `dims.(a)`, `Printf.sprintf`, `Stdlib.Format.asprintf`,
   and mutually recursive `code`/`scalar`/`read` traversals), paired with an escape-hatch positive
   control (rewriting `fold_mma_rewrite`'s marked invariant to `invariant : string -> 'a`). First
   compiled an ordinary-environment baseline to separate unavailable API spellings in OCANNL's
   dependencies (`Stdlib.Printf.failwithf` and `Base.Error.failwiths` both fail `Unbound value` on
   baseline) from compiler-enforced rejections.
2. **Whole-module cost probe (`schedule.pp.ml`):** re-ran Dune's exact `ocamlopt.opt` invocation
   for preprocessed `arrayjit/lib/schedule.pp.ml` (13,893 lines via `-dsource`, containing 284
   total `Stdlib.*` references — 93 handwritten in `arrayjit/lib/schedule.ml` and 191
   PPX-generated — plus 83 `Ppx_string_runtime` and 20 `Variantslib` references) under
   `-nopervasives -open Transform_prelude` and `-nostdlib`.

#### Comparison matrix

| Mechanism | Unqualified (`invalid_arg`, `failwith`, `raise`) | Module-qualified (`Stdlib.invalid_arg`, `Base.failwith`) | Compilation-unit (`Stdlib__Printexc`, `Base__Printf`, `Base__Error`, `Base__Exn`) | Formatted (`Base.Printf.failwithf`, `invalid_argf`, `Base.Error.raise_s`, `Stdlib.Printf.ksprintf failwith`) | Laundered (`Schedule_outcome.raise_cause`) | Escape hatch (`invariant`) | Category 3 (`_exn`, `Array.get`, `Index_vec.get`, `assert`, `Match_failure`, `1 / 0`) | Cost to `schedule.ml` / `sketch_families.ml` | Defensible claim |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1. `-nopervasives -open Transform_prelude`** | Blocked **only** if `open Base` is removed; with `schedule.ml`'s `open Base`, **reachable** (`schedule.pp.ml` compiles `rc=0`) | Reachable without shadowing; blocked if prelude shadows `Stdlib`/`Base` | **Reachable** even when `Stdlib` and `Base` are shadowed (`Stdlib__Printexc`, `Base__Printf`, `Base__Error`, `Base__Exn` all compile `rc=0`) | Reachable without shadowing; `Base__Printf.failwithf` / `Base__Error.raise_s` stay reachable even with shadowing | **Reachable** (`rc=0`) | Yes | Intentionally reachable (§7 category 3) under every option | Low without shadowing (but blocks nothing with `open Base`); shadowing `Stdlib`/`Base` immediately breaks `schedule.pp.ml` on PPX-generated `Stdlib.List` (`Error: Unbound module Stdlib.List`) | At most an unqualified-name convention when `open Base` is forbidden; cannot replace the scan |
| **2. `-nostdlib -nopervasives -open Curated_prelude` (`Stdlib` & `Base` on `-H` only)** | **Blocked** (`Unbound value`) | **Blocked** (`Unbound value` / `Unbound module Base`) | **Blocked** (`Unbound module Stdlib__*` / `Base__*`) | **Blocked** (`Unbound module Base` / `Stdlib.Printf`) | **Reachable** (`rc=0`) unless all imported `Ir` modules are also wrapped | Yes (`coalesce_body` + `invariant` compile `rc=0`) | Intentionally reachable (§7 category 3): `Array.get` (needed by `dims.(a)`; omitting it breaks `coalesce_body` with `Unbound value Array.get`), `Index_vec.get`, `assert`, `Match_failure`, `1 / 0`; also `Predef` `Invalid_argument`/`Failure` and `external "%raise"` stay reachable | **Prohibitive.** `schedule.pp.ml` fails immediately (`Unbound module Stdlib` / `Unbound module Base` at `open Base`); format strings require re-exporting `CamlinternalFormatBasics`; PPXs emit `Stdlib.List.t`, `Stdlib.Option.*`, `Ppx_string_runtime`, `Variantslib` (requiring either dropping PPXs from transform modules or maintaining an additional curated PPX-dependency facade); Dune flags are per-library, forcing splits of **both** `arrayjit.ir` (`schedule` sits between `schedule_space` and `schedule_cache`/`assignments`/`c_syntax`) and `arrayjit.autotune_core` (`sketch_families` sits alongside `autotune`), plus a curated facade over `Base`, `Stdlib`, and lower `Ir` | Load-path exclusion of direct `Stdlib`/`Base` raises (with explicit `invariant`), still leaving `external "%raise"` and unwrapped `Ir` helpers reachable |
| **3. Effect- or monad-typed transform surface** | **Reachable** (silently compiles, escapes `run` at runtime) | **Reachable** | **Reachable** | **Reachable** | **Reachable** | Yes | Intentionally reachable (§7 category 3); `a.(5)` and `List.zip_exn` escape `Transform_m.run` | Low (`Result_syntax` already supplies monadic sequencing in `schedule.ml` and `sketch_families.ml`); OCaml 5 effects are strictly weaker (`Effect.perform (Refuse ...)` is untyped: unhandled callers compile with zero warnings and abort with `Fatal error: exception Effect.Unhandled`) | Types deliberate declines and sequencing only (`Result.t` already does this); zero enforcement of the raise surface |
| **4. `schedule_refusal_scan` as it stands** | **Caught** (`invalid_arg`, `failwith`, `Invalid_argument`, `Failure` before bound) | **Caught** (`Stdlib.invalid_arg`, `Base.failwith`, `Stdlib.Invalid_argument`) | Partially caught: `Base__Printf.failwithf` and `Stdlib__Printf.ksprintf failwith` caught by final identifier; `Stdlib__Printexc`, `Base__Error.raise_s`, `Base__Exn` **not** caught | `failwithf`, `invalid_argf`, `failwiths`, `ksprintf failwith` **caught**; `raise_s` **not** caught | **Not** caught (nor `raise (Cause_at ...)`, nor bindings at/after bound) | Yes (one-site `(* invariant:` within 4 lines) | Intentionally reachable (§7 category 3; `_exn`, `Array.get`, `Index_vec.get`, `assert`, `Match_failure`, `1 / 0` ignored by design) | **Negligible** (~180 LoC in `@test/operations/scans`, 7 marked sites in `schedule.ml`, 3 in `sketch_families.ml`, zero library splits or PPX impact) | Every unmarked `invalid_arg`/`failwith` family call or `Invalid_argument`/`Failure` construction strictly before `apply_classified` / `sketch_schedule` fails `@scans` |

#### Findings by mechanism

1. **`-nopervasives -open Transform_prelude`:** Because OCaml's standard library directory and
   `Base` remain on the `-I` load path, `-nopervasives` alone changes only the initially opened
   module. Keeping `schedule.ml`'s `open Base` reintroduces every unqualified raising binding
   (`schedule.pp.ml` compiles with `rc=0` and every baseline raise compiles). Removing `open Base`
   blocks unqualified `invalid_arg`/`failwith`/`raise` while leaving `Stdlib.*`, `Base.*`,
   `Stdlib__*`, `Base__*`, formatted raises, and `Schedule_outcome.raise_cause` reachable. Even
   shadowing `module Stdlib` and `module Base` inside `Transform_prelude` still leaves
   compilation-unit names (`Stdlib__Printexc.raise_with_backtrace`, `Base__Printf.failwithf`,
   `Base__Error.raise_s`, `Base__Exn.raise_without_backtrace`) and `Schedule_outcome.raise_cause`
   reachable, while breaking `schedule.pp.ml` on PPX-emitted `Stdlib.List` (`Error: Unbound module
   Stdlib.List`).
2. **`-nostdlib` with a curated prelude:** Pairing `-nostdlib -nopervasives -open Curated_prelude`
   with OCaml 5.2+ `-H` hidden transitive includes (the mechanism Dune already uses under
   `dune-project`'s `(implicit_transitive_deps false)`) genuinely blocks every unexported
   `Stdlib.*` reference and every `Base.*`, `Stdlib__*`, and `Base__*` unit — including
   `Stdlib.invalid_arg`, `Stdlib.raise`, `Base.Printf.failwithf`, `Base.Error.raise_s`,
   `Base__Exn`, and `Stdlib__Printexc` — while `coalesce_body` and its `invariant` escape hatch
   compile cleanly (`rc=0`) and unify with `Ir` types (`Low_level.t`, `Indexing.Index_vec.t`,
   `Tnode.t`). Because `coalesce_body` itself calls `Stdlib.Format.asprintf`, the prototype kept
   the function verbatim by exposing a restricted `Format`-only `Stdlib` stub (`module Stdlib =
   struct module Format = Format end`, containing only `asprintf` and no raising functions);
   omitting that stub requires rewriting `Stdlib.Format.asprintf` calls to `Format.asprintf`.
   Three concrete facts make `-nostdlib` prohibitive for OCANNL:
   - *Compiler-internal and array-indexing requirements:* OCaml's format-string typechecker requires
     `CamlinternalFormatBasics` to be visible (without re-exporting it from `Curated_prelude`,
     every `Printf.sprintf` / `Format.asprintf` in `coalesce_body` fails with `Error: Unbound
     module CamlinternalFormatBasics`), and OCaml's `dims.(a)` syntax desugars to `Array.get`
     (omitting `Array.get` breaks `coalesce_body` with `Error: Unbound value Array.get`, while
     exposing it keeps the category-3 bounds raise, alongside `Indexing.Index_vec.get`).
   - *Remaining holes:* `Predef` exception constructors (`Invalid_argument`, `Failure`), compiler
     primitive `external "%raise"`, and any raising function exported by imported `Ir` modules
     (notably `Schedule_outcome.raise_cause`, which compiled `rc=0`) remain reachable unless every
     imported `Ir` module is also wrapped behind a curated facade.
   - *Structural and PPX cost:* `schedule.pp.ml` fails immediately under `-nostdlib` (`Unbound
     module Stdlib` / `Unbound module Base`). Preprocessed `schedule.pp.ml` contains **284 total
     `Stdlib.*` references**: **93 handwritten** in `arrayjit/lib/schedule.ml` (76
     `Stdlib.Format.asprintf`, 13 `Stdlib.Domain.DLS.*`, 2 `Stdlib.Printexc.*`, and 2
     `Stdlib.Bigarray.Genarray.*`, all requiring either call-site rewrites or curated
     re-exports) and **191 PPX-generated** (138 `Stdlib.List.t`, 20 `Stdlib.Option.Some`, 19
     `Stdlib.Option.None`, 5 `Stdlib.(==)`, 5 `Stdlib.(&&)`, and 4 `Stdlib.(=)`), alongside 83
     `Ppx_string_runtime` and 20 `Variantslib` references. A `-nostdlib` library must therefore
     either drop `[@@deriving ...]` and `[%string ...]` from transform modules or maintain an
     additional curated PPX-dependency facade re-exporting those generated-code references without
     exposing `Stdlib.invalid_arg`, tracked across PPX upgrades. Because Dune sets compiler flags
     per library, isolating transforms also requires splitting **both** `arrayjit.ir` (`schedule`
     sits between `schedule_space` and `schedule_cache`/`assignments`/`c_syntax` in
     `arrayjit/lib/dune`) and `arrayjit.autotune_core` (`sketch_families` sits alongside
     `autotune`), and maintaining a curated facade over `Base`, `Stdlib`, and lower `Ir`.
3. **Effect- or monad-typed transform surface:** OCaml 5 algebraic effects (`Stdlib.Effect`) are
   untyped: an effectful `Refuse` does not appear in function types, an unhandled caller compiles
   with zero warnings, and an unhandled `Refuse` aborts at runtime as `Fatal error: exception
   Effect.Unhandled` — strictly weaker than `Result.t`. An abstract monad (`type 'a t` over
   `Result.t` with `let*`, `refuse`, `invariant`) short-circuits normal declines cleanly (which
   `Result_syntax` in `schedule.ml` and `sketch_families.ml` already provides), but cannot forbid
   raises either before constructing `'a t` or inside a `let*` continuation: `Stdlib.invalid_arg`,
   `Base.Printf.failwithf`, `a.(5)`, and `List.zip_exn` all compile silently with zero warnings
   and escape `Transform_m.run` at runtime.
4. **The scan as it stands (`test/operations/schedule_refusal_scan.ml`):** Enforces the exact
   pragmatic rule at near-zero cost: every unmarked `invalid_arg`, `invalid_argf`, `failwith`,
   `failwithf`, `failwiths` (unqualified, module-qualified, or compilation-unit-qualified,
   including `Printf.ksprintf failwith`) and every `Invalid_argument`/`Failure` construction
   strictly before `apply_classified` (`schedule.ml`) or `sketch_schedule` (`sketch_families.ml`)
   fails `@test/operations/scans` unless paired with its own `(* invariant:` marker within 4
   lines, while keeping category-3 `_exn`/bounds/`assert` raises fatal by design. Its known
   syntactic gaps (`raise_s`, `Schedule_outcome.raise_cause`, and post-bound `Result.t` search
   paths such as `fission_segmented` / `fission_replay`) are cheap, local follow-ups to the scan
   rather than reasons to split two libraries.

#### Verdict and reopen conditions (`ahrefs/ocannl#2923` settled)

- **Decision:** Keep **`schedule_refusal_scan`** active (and keep **`render_decline_inventory`**
  active per §6.1). No OCaml 5.5 mechanism matches or improves on `schedule_refusal_scan`'s
  coverage of qualified and formatted direct raises at an acceptable cost to `schedule.ml`,
  `sketch_families.ml`, `arrayjit.ir`, and `arrayjit.autotune_core`. This settles both halves of
  `ahrefs/ocannl#2923` (stage a `#2972`, `#1000` Slices 3/6 placement ownership, and stage b
  evaluation).
- **When to reopen `schedule_refusal_scan` retirement:** (1) OCaml gains checked exceptions or a
  typed effect system that statically distinguishes deliberate `Refuse` declines from unmarked
  direct raises while admitting an explicit per-site invariant escape hatch, **or** (2) a future
  refactoring (such as G11/SCH-2 splitting `schedule.ml` and AT-10 splitting `sketch_families.ml`)
  already isolates pure transform passes into leaf libraries with a minimal PPX/dependency surface
  (or a first-order transform DSL) where a `-nostdlib` + `-H` curated prelude becomes incremental
  rather than a cross-library rewrite.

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
   - Keep `render_decline_inventory` active (Option A): at Slice 2, `Tn.Placements.t`, index
     arrays, `Tn.dims`, and `traced_store` remained shared mutable handles across validation and
     emission, and `cc` `collect_parallel_grid` decided pool-parallel `Grid` bindings at render
     time (subsequently, `traced_store` became immutable in `#1000` Slice 2 `#2967`, index vectors
     and store `debug` fields became immutable in `#2923` stage a `#2972`, and
     `optimize_ctx.computations` and `alias_candidates` became persistent in `#1000` Slice 3
     `#2973`, while `placements`, `inline_preferences`, and `footprint_preferences` remain mutable;
     see §6.1 for the current status table).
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
     keep `schedule_refusal_scan` active (§6.2–§6.3).
   - **Callback slice (implemented, `lukstafi/ocannl-staging#2930`):** migrate
     `Schedule.fission_segmented`, `fission_replay`, `reduction_zero_fold`, `misfit_segmentation`,
     `Autotune.tuner_fission`, `tuner_fission_replay`, `sketch_segmentation`, `sketch_replay`,
     `seeded_replay_fission`, `saved_fission_replay`, `candidate_transform`, and `model_default`'s
     selection/application to `Result.t`, with `with_fission_state` rolling back registered
     promotions on `Error` as well as on exceptions; keep `or_raise_transform` strictly at outer
     `?lowered_transform` / non-search / test / CLI boundaries.
4. **`#2923` Option B resolution (implemented, row Y3):**
   - **Stage a (`lukstafi/ocannl-staging#2972`, merge `48ec43954`):** made lowered IR index vectors
     abstract read-only `Indexing.Index_vec.t` and store `debug` fields immutable.
   - **Stage b (this PR):** evaluated all four raise-control mechanisms empirically on OCaml 5.5.1
     and reconciled `render_decline_inventory`'s three §6.1 retirement conditions against `#2972`
     and `#1000` Slices 2–3 (`#2967`, `#2973`), recording that `#1000` Slice 6 discharges the
     placement-table half of Condition (1) while both scans remain active under explicit
     retirement/reopen criteria (§6.1–§6.3).
5. **Follow-up slices (deferred from Slices 2–3, independent of scan retirement):**
   - Extract and publish the static capability subset of `C_syntax.decide_register_tile` on
     `Backend_intf.codegen_capabilities`, type scratch-frame overflow as `Resource_exceeded`, and
     consolidate §4 `split_reduce_plan` / `stage_plan` probes (verified separately against emitted
     tile-UID naming stability).
   - **Slice 4 (if needed when guarded staged tiles arise):** unify `workgroup_reduce_sites` and
     `serialize_workgroup_barriers` uniformity predicates, extend `split_plain` for uniform
     conditional syncs, and relax `Barrier_under_guard`.
