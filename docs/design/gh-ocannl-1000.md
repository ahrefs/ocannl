# Placement as an open type per compile and a sealed type per lineage

Issues: [ahrefs/ocannl#1000](https://github.com/ahrefs/ocannl/issues/1000),
[ahrefs/ocannl#2665](https://github.com/ahrefs/ocannl/issues/2665) (algorithmic invariants in types),
[ahrefs/ocannl#2666](https://github.com/ahrefs/ocannl/issues/2666) (rows **Y1** and **Y5**).
Related issues: `#998`, `#514`, `#2921`; audit findings **RW-3**, **LL-6**, **LL-7**, **LL-10**,
**LL-11**, **SCH-17**, **SCH-19**, **SCH-20**, **SCH-21**, **CS-21**, **AT-12**, **AT-20**
([codebase-audit-2026-12.md](codebase-audit-2026-12.md)).

Binding maintainer decisions:
[2026-12-04 design comment](https://github.com/ahrefs/ocannl/issues/1000#issuecomment-7406941452)
(no reader decides; no mutable placement values; the memory-mode hint leaves the node),
[2026-12-18 update](https://github.com/ahrefs/ocannl/issues/1000#issuecomment-7840919354)
(observation is an explicit input of the compile that computes a node; `alias_of` moves to
per-compile proposals), and mid-wave scope decision
[#1000 comment 7847849318](https://github.com/ahrefs/ocannl/issues/1000#issuecomment-7847849318)
(single post-gate slice-storage resolution and single-predicate `Context.copy` source authorization).

**Date**: 2026-12-18
**Base checked**: `bacf1ed94d32670690830f650cc8d754c0dd1149` (all line numbers below refer to this
base and will shift as concurrent tasks edit `low_level.ml` and `tnode.ml`)
**Status**: **Design note preceding Slice 1.**
*Exception to [README.md](README.md):* this record lands ahead of its first implementation PR
because concurrent wave tasks hold `low_level.ml` and `tnode.ml`, and the placement types,
call-site contract, and slicing order must be settled before ~1,017 call sites migrate; Slice 1
onward will cite this record from `tnode.mli` and `low_level.mli`.
*Code-driven refinements to the 2026-12-04 / 2026-12-18 comments:*
1. `slice_of` remains an **immutable construction-time field** on `Tnode.t` for pre-compile guards
   (`Operation.slice` sets it once at `@|` construction, `tensor/operation.ml:814`; `Context.from_host`,
   `Context.observability`, and `Assignments.construction_storage` read it before any compile exists,
   §6), while the per-compile **alias-vs-copy proposal** (`alias_of`) moves to `Placements.open_` /
   `sealed` and is resolved once inside `Context.admit` **after `frontend_gate` and before
   `check_no_fetch_overwrite`** (and identically after `frontend_gate` in decision-only lowering) so
   admission, wrapper request resolution, lowering, and linking all agree (§2.2, §3.2).
2. `Parameter` promotion uses a **pre-closure `Kind_cell`** sealed exclusively at shape closure
   rather than pure creation-time `Tnode.create`, because `Tensor.param` (`tensor/tensor.ml:2017–2058`)
   parameterizes an already-created open initializer (§2.1, §6).

## 1. Problem and inventory at `bacf1ed94`

OCANNL's compilation pipeline cannot loop — a fact discovered in a later phase (such as a scalar
constant folding to a literal, or a hoist removing read multiplicity) cannot feed an earlier rewrite
— because placement decisions are committed in place as a monotone mutable `Hashtbl` on
`Low_level.optimize_ctx`, readers settle undecided entries on the spot, and analysis/schedule
digests precede those settlements. Treating rows **Y1** (two-phase typed placements) and **Y5**
(persistent analysis records and `optimize_ctx`) as one design removes both halves of that rigidity:
persistent placements alone still let analysis queries mutate the traced store, while immutable
analysis alone still lets codegen settle placements.

### 1.1 Forcing readers and policy-duplicating peeks

Outside `arrayjit/lib/tnode.ml`, the forcing family (`is_virtual_force`, `is_materialized_force`,
`is_in_context_force`) has **21 executable calls** (24 textual references across `.ml`/`.mli`,
including 3 comment mentions at `backends.ml:350`, `assignments.ml:277`, and `assignments.mli:163`).
`default_to_most_local` has **0 external calls** (called only from `tnode.ml:895, 906`; comments at
`low_level.ml:15769` and `test/support/ll_test.ml:645`):

| File | Calls | Sites (at `bacf1ed94`) |
| --- | ---: | --- |
| `arrayjit/lib/c_syntax.ml` | 12 | `3863` (`959:thread-storage-class`), `3872` (`431:is-local-virtual-query`), `3873` (`432:is-local-materialized-query`), `4143` (`337:zero-out-loop-redundant`), `5158` (`433:rmw-volatile-pointer`), `5221` (`820:volatile-accumulation-read`), `8772` (`487:async-copy-source`), `9734` (`334:kernel-param-virtual-query`), `9736` (`46:kernel-param-in-context`), `9738` (`335:kernel-param-global`), `10179` (`333:local-decl-virtual-query`), `10180` (`336:local-decl-materialized-query`) |
| `arrayjit/lib/low_level.ml` | 5 | `10511` (`50:routine-interface` in `input_and_output_nodes`), `12227` & `12278` (`160:parallel-validation` in `validate_parallel_classified`), `17447` & `17448` (`678:serial-wg-lowering` in `serialize_workgroup_barriers`) |
| `arrayjit/lib/backends.ml` | 4 | `185` (`45:export-span` in `alias_eligible`), `359` (`43:layout-group` in `partition_layout_groups`), `1006` (`42:prior-context-check` in `verify_prior_context`), `1564` (`34:context-nodes` in `compile_lowered`) |

In addition, the pure peeks `Placements.is_materialized_peek` and `Placements.is_local_peek`
(`tnode.ml:909–924`) duplicate `default_to_most_local`'s exact policy (`is_observable tn ||
most_local_materialized_mode tn = On_device`) at **22 executable `.ml` calls outside `tnode.ml`**
(plus comments at `sketch_families.ml:1671`, `cost_model.mli:286`, `schedule.mli:1602`, and 17 test
calls): `schedule.ml` **16** (`6814, 7515, 7521, 7711, 7788, 7859, 7924, 8006, 8131, 8215, 9380,
9568, 9936, 10241, 10383, 11116`), `low_level.ml` **2** (`5655, 14491`), `sketch_families.ml` **2**
(`1462, 1657`), `cost_model.ml` **1** (`973`), `autotune.ml` **1** (`2275`). Because `seal` is to be
the sole home of the default policy, these peeks must also retire (§2.2).

### 1.2 Fission override, rollback, and phase-order evidence

- **Sanctioned promotion and rollback (as audited; retired by Slice 4):** `Placements.promote_local_to_device` has one production
  call at `schedule.ml:10147` (`record_and_promote`, reached from `promote_crossing` at `10164` and
  `promote_statement_crossing_locals` at `10244`), plus 1 test (`test/operations/virtual_chain_fanin.ml:2902`).
  Its undo machinery (`raw_entry` at `schedule.ml:10145`, `low_level.ml:15844`, 4 test sites;
  `unsafe_restore` at `schedule.ml:10632`, `low_level.ml:15604, 15659`, 3 test sites) exists solely
  because `Placements.t` is mutated in place.
- **Ten mutable `Tnode.t` fields** (`tnode.ml:304–313`, all snapshotted and restored by
  `open_snapshot` at `tnode.ml:578–693`): `bounds`, `memory_mode_intent`, `observable`,
  `context_owned`, `host_constant`, `zero_valid`, `alias_of`, `slice_of`, `backend_info`,
  `code_name`.
- **Phase-order evidence from g6c**
  ([#1000 comment 7803313463](https://github.com/ahrefs/ocannl/issues/1000#issuecomment-7803313463),
  `staging#2800`): in `Low_level.decide_placements` (`low_level.ml:13571–13585, 13775–13803`),
  stage 2 (`land_inherited_footprints`) calls `template_facts` (`13292–13312`) → `is_complex_comp`
  (`2495–2498`) → `is_accessing_comp` (`2480–2493`) → `get_node` (`2446–2465`, calling
  `Hashtbl.find_or_add` to register unmentioned operands of inherited templates, and mutating
  `traced.is_accessing <- true` on `Get_merge_buffer` at `2487–2490`). That hidden mutation is the
  sole reason stage 2 snapshots `Hashtbl.data env.traced_store` (`13781`) and cannot precede stage 1
  without feeding unmentioned operands into stage 1's read-only/read-before-write pass. Genuine
  dependencies between `decide_per_node_caps`, `land_inherited_footprints`, and
  `guard_transitive_fanin` remain after removing that incidental write.
- **Slice-parent evidence:** `test/operations/scalar_slice_refusal.ml:226–239` pins ineligible
  virtual-parent slices at lowering; open issue
  [ahrefs/ocannl#2921](https://github.com/ahrefs/ocannl/issues/2921) (not yet landed at
  `bacf1ed94`) records that `Assignments.guess_materialized` unconditionally includes
  `Fetch (Slice { sliced; _ })` parents, causing `Train.to_routine` (`lib/train.ml:2182`) to crash
  when the parent was marked `Train.set_virtual`.
- **Y5 copy surface:** `copy_optimize_ctx` (14 non-test across 6 files / 39 test across 5 files),
  `copy_traced_store` (6 non-test across 4 files / 1 test), `hermetic_copy` (36 non-test across 5
  files: `autotune.ml` 24, `schedule.ml` 7, `sketch_families.ml` 3, `low_level.ml` 1 def,
  `bin/companion_flavor_bench.ml` 1; plus 79 test across 56 files).

### 1.3 Migration and read-back surface

Reproducible counting convention: tracked `.ml` files excluding comments, strings, and declarations
(matching qualified `Train.*` and `Context.*` expressions and the two node setters outside
`tnode.ml`):

| Identifier | Calls | Files | Notes |
| --- | ---: | ---: | --- |
| `Train.set_materialized` | 849 | 278 | Plus 9 unqualified internal calls in `lib/train.ml` (= 858) |
| `Train.set_virtual` | 22 | 17 | Includes `mixed_prec.ml:29`, `twin_tile_bench.ml:37` |
| `set_observable` | 65 | 24 | 7 non-test (`tensor.ml` 3, `train.ml` 3, `mixed_prec.ml` 1) + 58 test; plus 2 test `unsafe_clear_observable` |
| `update_memory_mode` | 81 | 46 | 16 non-test (2 are `Train` defs, 14 compiler/frontend) + 65 test |
| **Combined (qualified `Train.*` + node setters)** | **1,017** | **327** | **1,026** incl. `lib/train.ml` unqualified; **963** in 302 files under `test/` + **6** in 4 files under `arrayjit/test/` = **969** test calls; **57** non-test calls across 21 files |
| `every_non_literal_materialized` | 39 | 21 | 4 non-test (1 def + 3 benchmarks) + 35 test |
| `Context.get_values` + `Context.to_host` | 1,346 | 413 | `get_values` 1,314/408 + `to_host` 32/16 (plus `get_value` 11, `to_host_all` 5) |
| `Train.printf` / `Tensor.print` | 225 / 11 | 25 / 5 | Non-throwing via `Context.observability_tag` |
| `Context.decide_materialized` | 30 | 16 | Plus `decide_inline` 6/5 and `decide_footprint` 3/2 |

In addition, an uncounted set of test read-backs currently read unmarked `Computed` nodes that
settled `Virtual` via `gh-ocannl-777` `Recomputable` (`context.ml:2386–2391, 2961–2994`). Because
those sites have no marking call to grep for, their exact count is discovered per shard by running
with the `strict_observation_requests` switch enabled (§3.3, §8).

## 2. Types, module placement, and stage contracts

### 2.1 Where each type lives

Checked directly from `arrayjit/lib/dune` and module imports:

```
Tnode ──► Low_level ──► Backend_intf ──► Schedule / Schedule_cache ──► C_syntax ──► Backends ──► Context
                    └──► Assignments ──────────────────────────────────────────────┘
```

(`Tnode` through `C_syntax` live in `arrayjit.ir`; `Backends` lives in
`arrayjit.backends` and `Context` in `neural_nets_lib.context`; `Tensor`/`Operation` in `ocannl_tensor`; `Train`/`Mixed_prec`/`Parallel` in
`ocannl`.)

Putting `minted_role`, `kind`, `Kind_cell`, `request`, `decision`, and `Placements` (`sealed` and
`open_`) in `arrayjit/lib/tnode.{mli,ml}` introduces **zero dependency cycles** and reuses `Tnode`'s
existing `uid`-based comparator (`tnode.ml:317`). `provenance` and its typed reasons stay beside
decisions in `Tnode`. Names below are proposed API subject to implementation review:

```ocaml
type minted_role =
  | Minted_virtual          (* online_softmax.ml:95, prefix_scan.ml:70 *)
  | Minted_local            (* schedule.ml tiles:2477,3607,3618,4378,6000; serial_wg replicas *)
  | Minted_scratch          (* low_level.ml:6593 footprint, online_softmax.ml:626, winograd.ml:74 *)
  | Minted_device           (* low_level.ml:15325 scatter_accum, schedule.ml:4122,10495, context.ml:2825 *)
  | Minted_packed_constant  (* schedule.ml:2379 hoisted packed tile *)
[@@deriving sexp_of, equal]

type kind =
  | Computed
  | Literal_constant of { persistent : bool }
  | Host_data of { mutable_ : bool }
  | Parameter
  | Minted of { role : minted_role; by : provenance }
[@@deriving sexp_of, equal]

(* Pre-closure promotion cell for [Tensor.param] (tensor/tensor.ml:2017–2058), mirroring
   [Prec_cell]: fixed at [Tnode.create] for every non-parameter role, promotable to [Parameter]
   only on an open frontend initializer, snapshotted by [open_snapshot], and sealed exclusively at
   shape closure -- never on a compiler read. *)
module Kind_cell : sig
  type t [@@deriving sexp_of]
end

val kind : t -> kind
val declared_mode : t -> (memory_mode * provenance) option
val promote_to_parameter : t -> unit
val seal_kind : t -> unit

(* Replaces [Low_level.reading] ([`Materialize | `Inline | `Footprint]), [partition_readings],
   [Context.lowered_for_decisions]'s three list arguments, and [optimize_ctx]'s preference sets. *)
type request =
  | Observe         (* host-readable: never Local, never buffer-aliased; leaves Virtual open *)
  | Materialize     (* physical On_device storage: never Virtual, never Local *)
  | Inline          (* soft virtualization preference: falls back on refusal *)
  | Footprint       (* footprint-scoped read preference *)
  | Require_virtual (* hard virtualization promise: refuses if uninlinable *)
[@@deriving sexp_of, compare, equal]

type decision = Virtual | Local | On_device [@@deriving sexp_of, compare, equal]

module Placements : sig
  type sealed  (* immutable per-lineage: settled decisions, observed set, alias_of map *)
  type open_   (* immutable per-compile: inherited sealed, requests, revisable proposals, aliases *)
  type refusal [@@deriving sexp_of]

  val empty_sealed : sealed
  val start : sealed -> open_
  val start_with : sealed -> ?requests:(node * request) list -> unit -> (open_, refusal) Result.t
  val apply_requests :
    open_ -> ?requests:(node * request) list -> unit -> (open_, refusal) Result.t
  module For_internal : sig
    val apply_seed_proposals :
      open_ -> (node * [ `Never_virtual | `Local ] * provenance) list -> (open_, refusal) Result.t
  end
  val peek : open_ -> node -> decision option
  val alias_of_open : open_ -> node -> (node * Indexing.static_symbol) option
  val propose : open_ -> node -> decision -> provenance -> (open_, refusal) Result.t
  val propose_never_virtual : open_ -> node -> provenance -> (open_, refusal) Result.t
  val propose_alias :
    open_ -> node -> parent:node -> batch_idx:Indexing.static_symbol -> (open_, refusal) Result.t

  (* Pure total functions applying the single default policy (tnode.ml:460–468, 863–874). *)
  val seal : open_ -> nodes:Set.M(Tnode).t -> (sealed, refusal) Result.t
  val seal_node : open_ -> node -> decision

  val decided : sealed -> node -> (decision * provenance) option
  val decided_exn : sealed -> node -> decision
  val is_observed : sealed -> node -> bool
  val authorize_observed : sealed -> node -> sealed
  val alias_of : sealed -> node -> (node * Indexing.static_symbol) option
end
```

Key invariants of `Placements`:

- **Inherited decisions are final; current-compile proposals are revisable.** `open_` holds
  `inherited : sealed` separately from the current compile's `proposals` and `aliases`. `propose`
  against an incompatible inherited decision returns `Error (Already_sealed ...)`; `propose` against
  an earlier proposal of the *same* compile revises it purely and returns `Ok open_'`. Identical
  proposals are idempotent.
- **Refusal constraints stay distinct from `decision`.** Today's unresolved `Never_virtual` state
  lives inside `open_`'s internal proposal state (`propose_never_virtual`), never in `decision` or
  `sealed`.
- **One default policy, in `seal` / `seal_node` alone.** `seal` resolves every node in `nodes` not
  yet decided in `open_` or `inherited` using `tnode.ml:460–468, 863–874`:
  - `Parameter`, `Host_data _`, `Minted { role = Minted_device; _ }` → `On_device`.
  - `Minted { role = Minted_local; _ }` → `Local`; `Minted { role = Minted_virtual; _ }` → `Virtual`.
  - `Literal_constant`, `Minted { role = Minted_packed_constant; _ }`: `On_device` if `Never_virtual` /
    `Materialize`, else `Virtual` (host-init serves observation).
  - `Minted { role = Minted_scratch; _ }` or `Never_virtual` proposal: `On_device` if `Observe` or `Materialize`,
    else `most_local_materialized_mode tn` (`Local` if `<= stack_threshold_in_bytes`, else
    `On_device`), preserving composed `Refined` provenance.
  - Undecided: `On_device` if `Observe` (no tracked computation to recompute from), else `Virtual`.
- **Single-node projection replaces the pure peeks.** `seal_node open_ tn` calls the exact same
  internal resolver as `seal`, retiring `is_materialized_peek` and `is_local_peek` so no second copy
  of the default policy exists anywhere in the compiler.

### 2.2 Stage ownership and the `open_` / `sealed` boundary

| Stage / consumer | Placement type | Notes |
| --- | --- | --- |
| `Context.admit` (`context.ml:1365–1381`): `frontend_gate` → `Placements.start` → `Assignments.resolve_slices` → `check_no_fetch_overwrite` (and same gate-first order in decision-only lowering `Context.lowered_for_decisions`) | `sealed` → `open_` | `frontend_gate` runs **strictly first**, before anything forces dimensions or precision (`rewind_to_last_closure.ml:251–268, 393–435`; [graph-and-autodiff.md](../agent-notes/graph-and-autodiff.md)). Then `Placements.start` and `Assignments.resolve_slices` run **once**, evaluating each `Fetch (Slice { batch_idx; sliced })` against shapes, precision, padding, `kind`, inherited `sealed` (including an inherited `Virtual` or `Local`), and this compile's `Inline` / `Require_virtual` requests: eligible slices call `propose_alias` + `propose sliced On_device`; ineligible or virtual/inline-parent slices stay copy-fallback. Next, `check_no_fetch_overwrite` passes `alias_of_open` as `~view_aliases` into `Assignments.forward_fetched` (`assignments.ml:257–268`), so a data-backed slice whose parent gets `Inline`/`Require_virtual` (or inherited `Virtual`) is caught as a copy-fallback overwrite at admission (`require_grad_leaves.ml:259–310`), while writable aliases are exempted consistently with lowering. Finally, backing-storage resolution (§3.2) runs on the same `open_`, which `Context.admit` returns into lowering. |
| `Assignments.to_low_level`, `Assignments.lower` | `open_` → `open_` | Consumes `alias_of_open` from `Context.admit`'s `open_` (replacing global `mark_aliases`, fixing RW-3 and superseding `#2921`) and threads `open_` into lowering. |
| `Ir.Rewrites` (`Online_softmax`, `Winograd`, `Prefix_scan`, `Fp_algebra`) | `open_` → `open_` | Minted nodes carry their `Minted _` role at `Tnode.create`. |
| `Low_level.specialize_proc` (`decide_placements`, `virtual_llc`, `cleanup_virtual_llc`, `widen_narrow_scatters`, `reconcile_traced_store`, `compute_flip_candidates`) | `open_` → `open_` | Separate placement proposals from rewriting in `cleanup_virtual_llc`. `analyze_proc` stays placement-free. |
| `Schedule` transforms, `apply_fuse_epilogue`, `maybe_default_schedules`, fission (`promote_crossing`, `promote_statement_crossing_locals`), `packetize_scatter`, `maybe_sink_zeros`, `maybe_elide_zeros` | `open_` → `open_` | Fission promotions are ordinary `propose ... On_device` calls before `seal`; backtracking drops `open_'` and keeps the prior `open_`, retiring `promote_local_to_device`, `raw_entry`, `unsafe_restore`, and `with_fission_state`'s rollback ref. A cut requiring promotion of an *inherited* `Local` declines. |
| `Autotune.validate_segments_for_model` (`autotune.ml:4336–4341`), `Schedule_cache.canonicalize` (`schedule_cache.ml:311–326`), model probes | `open_` → private `sealed` | `seal` is a **pure total function** applied to any candidate without publishing a lineage. |
| `Backends.compile_lowered` (`backends.ml:1448–1580`) | `open_` → `sealed` | Folds segment-added nodes into the union node set and seals the final candidate before `plan_alias_spans`, validation, rendering, and allocation. `plan_alias_spans` returns its spans/candidates purely instead of mutating `alias_candidates`. |
| `Low_level.input_and_output_nodes`, `validate_parallel_classified`, `C_syntax.compile_proc`, `Backends.partition_layout_groups`, `allocate_delta`, `verify_prior_context`, `from_prior_context`, `Context.observability`, `to_host`, `from_host` | `sealed` only | All 21 forcing calls become total pattern matches on `Placements.decided_exn` (a missing entry for a required routine member is an internal invariant failure; an absent node outside the routine's domain returns `None` from `decided`). |
| `Context.link` | publishes `sealed` | **Publication onto the child lineage happens once per compile, here.** Rejected schedules, diagnostic lowerings, and discarded search arms never publish. Repeated `Context.link` of one `code` and `lowering_as_written` keep working unchanged. |

**Late scratch exception (`serialize_workgroup_barriers`):** `C_syntax.compile_proc_units` runs
`validate_parallel` (`c_syntax.ml:9914, 9984`) and then `Low_level.serialize_workgroup_barriers`
(`low_level.ml:17435–17486`), which mints per-workgroup-thread replica nodes (`serial_wg_namespace`).
Those replicas are created with `Minted { role = Minted_local; _ }` — renderer-private, intrinsically `Local`
temporaries with no lineage entry — so `serialize_workgroup_barriers` reads `sealed` for existing
nodes (retiring its two forcing calls at `low_level.ml:17447–17448`) and never mutates `sealed`. Any
pass that needs ordinary device allocation or changes an existing decision must run before `seal`.

## 3. Request spelling, frontend routes, and call-site migration

### 3.1 One request channel and orthogonal semantics

- **`Observe` and `Materialize` are orthogonal constraints** matching today's `observable` and
  `memory_mode_intent` bits one-to-one:
  - `Observe`: readable by host — never `Local`, never buffer-aliased (`alias_eligible` reads
    `Placements.is_observed sealed tn`), authorizes `Context.to_host` / `get_values`, leaves `Virtual`
    open (so a fused forward+backprop+update routine can still inline parameter gradients per
    `tensor.ml:2059–2068` and `observable_grads.ml`, and `materialize_observable_readers` at
    `low_level.ml:5783–5800` materializes only observable nodes whose replay reads a `Local`).
  - `Materialize`: physical `On_device` storage (never `Virtual`, never `Local`) — preserving
    narrow-storage rounding and snapshot values, without disabling `buffer_aliasing` or authorizing
    unobserved host read-back on its own.
  - Producing-run stored observation (not a replay) is simply `[ tn, Observe; tn, Materialize ]`, as
    `lib/train.ml:170–174` and `test/operations/capture_per_call.ml:27–29` already write.
- **Single channel:** `Assignments.comp` carries `placement_requests : (Tnode.t * Tnode.request) list`
  (attached via `Assignments.with_requests` and unioned by `Assignments.sequence`; duplicates are
  idempotent; conflicting hard requests such as `Materialize` + `Require_virtual` raise
  `Utils.User_error` naming the node). The optional `?requests:(Tnode.t * Tnode.request) list` on
  `Context.lower`, `Context.compile`, `Context.lowered_for_decisions`, `Train.to_routine`,
  `Train.run_once`, `Train.forward_once`, and `Train.update_once` is defined identically as applying
  `Assignments.with_requests requests comp` before the single merge in `Context.lower`.
- **Retiring parallel vocabularies:** `Tnode.request` replaces `Low_level.reading`,
  `Low_level.partition_readings`, `Context.lowered_for_decisions`'s `?materialized ?inline ?footprint`,
  `optimize_ctx`'s `inline_preferences`/`footprint_preferences`, and `Context.decide_reading(s)`
  (existing `Context.decide_materialized`/`decide_inline`/`decide_footprint` remain as thin adapters
  during migration for placement-search callers until `Autotune.tune` threads `?requests`).
- **Why not child contexts (`Context.observe ctx tns`) as primary API?** Child contexts cannot be
  constructed before a `Context.t` exists (Open point 2), add a lifecycle ancestor to `Context`'s
  release chain (`lifecycle_depth` +1, requiring `adopt_ancestor` in wrappers), and conflate
  settled lineage state with per-compile inputs.

### 3.2 Frontend and wrapper request routes

| Producer / wrapper | Current marking | New route & requests |
| --- | --- | --- |
| `Tensor.op` (`tensor.ml:1688–1689`, `Require_grad` terminal leaf) | `Tn.set_observable g; Tn.set_observable t.value` | Attach `(g, Observe)` to `backprop` comp and `(t.value, Observe)` to `forward` comp. |
| `Tensor.param` (`tensor.ml:2068`) | `Tn.set_observable diff.grad` | Attach `(diff.grad, Observe)` to `diff.backprop` comp, and accumulate `diff.backprop.placement_requests` unconditionally inside `Tensor.assemble_backprop`'s `bprop` (`tensor.ml:1450–1455`, mirroring how `embedded_nodes` is retained at `1453` when `inert` drops `force_param_diff`'s `Noop` fragment per `gh-ocannl-1797`). Tests opting out strip/override on the comp, retiring `unsafe_clear_observable`. |
| `Train.forward` (`train.ml:44`) | `set_materialized t.value` | Attach `[ t.value, Materialize; t.value, Observe ]` to returned comp (unread roots already fail `read_by_other` in `alias_eligible` at `backends.ml:192`, so zero aliasing regression; view roots redirect via backing-storage resolution below). |
| `Train.grad_update` (`train.ml:170–181`) | `set_materialized loss.value; set_observable loss.value`; `set_materialized p.grad` when `setup_for_parallel \|\| accum_steps` | Attach `[ loss.value, Materialize; loss.value, Observe ]` (plus `(p.grad, Materialize)` for trained leaves when parallel/accum; their `Observe` rides on `backprop`) to returned comp. |
| `Train.run_once` / `forward_once` / `update_once` (`train.ml:2259`) | `set_materialized t.value` | Merge `[ t.value, Materialize; t.value, Observe ]` with `?requests` and `comp.placement_requests` before budget planning (`train.ml:2161–2186`); view roots redirect via backing-storage resolution below. |
| `Train.to_routine` (`train.ml:2182`) & `Train.init_params` (`train.ml:2223`) | `Set.iter (guess_materialized ...) set_materialized` | `Assignments.guess_materialized` (`assignments.ml:314–315`) stops emitting slice parents (`sliced`) unconditionally and returns only written-not-read outputs (`array`); merge `[ tn, Materialize; tn, Observe ]` for those outputs into `comp.placement_requests` before budget planning, and let post-gate `resolve_slices` + backing-storage resolution below be the sole decider of parent storage (supersedes `#2921`'s interim known-virtual skip). |
| `Train.reduce_param_grads` (`train.ml:259`) | `set_observable acc.value` | Attach `[ acc.value, Materialize; acc.value, Observe ]` to returned comp. |
| `Train.loss_accumulator` (`50`), `Train.host_scalar` (`446–447`) | `set_materialized`, `set_observable` | Created as `Host_data { mutable_ = true }`: intrinsically `On_device` and host-readable by `kind`; no request needed. |
| `Mixed_prec.make_twin` (`mixed_prec.ml:29–30`) | `set_virtual` / `set_materialized` | Attach `Require_virtual` / `Materialize` to `twin.forward` comp. |
| `Mixed_prec.scaled_grad_update` (`mixed_prec.ml:168–175`) | `set_materialized p.grad` for all `trainable_params` | Attach `(p.grad, Materialize)` for every `Train.trainable_params loss` to the returned comp (even when parallelism and `accum_steps` are off, preserving reduced-precision storage rounding for overflow detection). |
| `Mixed_prec.gated_scaled_update` (`mixed_prec.ml:190–218`) | `set_materialized p.grad` (`195`) for all `trainable_params`; `set_observable wflag.value` (`203`) | Attach `(p.grad, Materialize)` for every `Train.trainable_params loss` and `(wflag.value, Observe)` to `gated_scaled_update`'s returned comp (`Mixed_prec.scaled_step` at `182–188` only runs already-compiled routines and attaches no requests). |

**Backing-storage resolution for slice views:** An eligible `@|` slice view owns no device buffer
and rejects direct host access (`test_slice_alias.ml:120–149, 223–230`). After `frontend_gate` and
`Assignments.resolve_slices` decide alias-vs-copy once in `open_` (consulting inherited `sealed`
aliases and decisions — covering later writers such as `test_slice_alias.ml:138–149` and parents
sealed `Virtual` in an earlier raw `Context.compile` — alongside current-compile `Fetch.Slice`
proposals and `Inline`/`Require_virtual` requests):

- `Assignments.guess_materialized` emits only written-not-read outputs (`array` for `Fetch.Slice`),
  never `sliced` unconditionally, so parent backing storage has a single source of truth.
- If a wrapper-attached or guessed request (`Train.forward`, `Train.forward_once`, `Train.to_routine`)
  targets a node `tn` that resolves as an **aliased view** (`alias_of_open open_ tn = Some _`), walk
  `alias_of_open` to its ultimate non-view backing parent `p`: redirect `Materialize` and `Observe`
  onto `p` (`resolve_slices` already proposed `On_device` on `p`; never place a buffer on `tn` or
  authorize direct host access to `tn`, which `Slice_view` still refuses).
- If `tn` is a **copy-fallback slice** (for any reason: ineligible shape/precision/padding,
  `Literal_constant`, inherited `Virtual`/`Local`, or current-compile `Inline`/`Require_virtual` on
  its parent), `Materialize` stays on `tn`'s own copy buffer and **no** `Materialize` request is
  emitted for the parent (while construction-time `slice_of` continues to refuse unmediated host
  access to `tn`, and `check_no_fetch_overwrite` refuses conflicting writes to `tn`,
  `require_grad_leaves.ml:259–310`).

### 3.3 Concrete before/after migration shapes (all "after" blocks are proposed API)

1. **Distinct storage input vs host-observed output** (`test/operations/embedded_read_only.ml:55–74`):

```ocaml
(* Before *)
Train.set_materialized x.value;
Train.set_materialized y.value;
let comp = Tensor.consume_forward_code y in
let ctx, routine =
  Context.compile ~name:"embedded_input" (Context.auto ()) comp Train.IDX.empty

(* After (proposed) *)
let comp = Tensor.consume_forward_code y in
let ctx, routine =
  Context.compile ~name:"embedded_input"
    ~requests:[ (x.value, Materialize); (y.value, Observe); (y.value, Materialize) ]
    (Context.auto ()) comp Train.IDX.empty
```

2. **Root read-back through `Train.forward_once`** (`test/einsum/concat_axis_consumers.ml:44–46`):

```ocaml
(* Before *)
Train.set_materialized t.Tensor.value;
Context.get_values (Train.forward_once ?bindings ?launch_values (Context.cpu ()) t) t.Tensor.value

(* After (proposed) -- forward_once already attaches [t.value, Materialize; t.value, Observe] *)
Context.get_values (Train.forward_once ?bindings ?launch_values (Context.cpu ()) t) t.Tensor.value
```

3. **Pre-context marking of multiple intermediates** (`test/operations/op_neg_initializer.ml:13–21`, Open point 2):

```ocaml
(* Before *)
Train.set_materialized source.Tensor.value;
...
List.iter [ positive; negative; tdsl; ntdsl ] ~f:(fun t -> Train.set_materialized t.Tensor.value);
let ctx = Train.forward_once (Context.cpu ()) result

(* After (proposed) -- request list constructed before any Context.t exists *)
let requests =
  List.concat_map [ source; positive; negative; tdsl; ntdsl ] ~f:(fun t ->
      [ (t.Tensor.value, Materialize); (t.Tensor.value, Observe) ])
in
let ctx = Train.forward_once ~requests (Context.cpu ()) result
```

4. **Conditional hard virtualization** (`test/operations/cpu_vectorized.ml:136`): returns
   `(t, (t.Tensor.value, if materialize then Materialize else Require_virtual))` (or attaches it to
   `t.forward`) instead of calling `Train.set_materialized`/`set_virtual`.
5. **Virtual-friendly gradient observation** (`test/operations/observable_grads.ml`): `Tensor.param`
   attaches `(diff.grad, Observe)` (without `Materialize`) to `backprop`, so both fused routines and
   raw `Context.compile` split routines keep the gradient `Virtual` (legs 1, 2, and 4 of
   `observable_grads.expected`), whereas `Train.to_routine` split routines materialize it via
   guessed outputs (leg 3).
6. **Combined stored observation** (`test/operations/capture_per_call.ml:27–29`): `let observe y =
   [ (y.Tensor.value, Materialize); (y.Tensor.value, Observe) ]`, passed to `Train.forward_once
   ~requests`.

### 3.4 Read-back authorization, `Context.copy`, and `Context.observability` precedence

- **Intrinsic and host-uploaded readability:** Nodes with `kind = Parameter | Host_data _ |
  Literal_constant`, and nodes explicitly uploaded via `Context.from_host` / `Context.set_values`,
  remain host-readable without a separate `Observe` request.
- **Single-predicate authorization gate on `Context.copy` (`context.mli:727–759`, `context.ml:3287–3350`):**
  - Every ordinary copy (`Context.copy ~into_merge_buffer:No ~src ~dst tn` — across all routes:
    same-backend fresh allocation via `init_from_device`, in-place overwrite via `device_to_device`,
    same-buffer adoption, cross-backend round-trip, and cross-backend staging through a detached
    `Virtual` buffer via `read_device_buffer_to_host` at `context.ml:3337–3349`) is gated up front by
    **one predicate**, `copy_source_authorized src tn`.
  - `copy_source_authorized src tn` holds iff `tn` is intrinsic by `kind` (`Parameter | Host_data _
    | Literal_constant`), was explicitly uploaded from the host in `src` (preserving host-seeded
    detached `Virtual` buffers as in `test/operations/ll_test_execute_stored.ml:152–167`), or is in
    `src`'s `sealed.observed` (via `Observe` or a prior authorized copy).
  - If `copy_source_authorized src tn` is **false**, `Context.copy` raises `Utils.User_error`
    (naming `tn` and the producing-compile `Observe` fix) **before touching `dst`'s buffer or
    staging bytes to the host**. This single upfront check closes both unauthorized in-place
    overwrite of an already-readable `dst` (`context.ml:3287–3300`) and detached-buffer laundering
    (`backends.ml:860–899`, `context.ml:3337–3349`).
  - If `copy_source_authorized src tn` is **true**, the transfer runs (preserving detached-buffer
    copy semantics) and records `tn` in `dst`'s returned `sealed.observed` via
    `Placements.authorize_observed` without adding a lifecycle ancestor (`lifecycle_depth` stays
    unchanged). Destination readability therefore never depends on whether the copy took the
    same-backend or cross-backend path (`test/operations/context_copy.ml:33–47`).
  - A merge-buffer fill (`~into_merge_buffer:Copy`) remains a transient stream transfer that never
    grants host read-back on `dst` (and `lib/parallel.ml:250` already dispatches
    `Backend.device_to_device ~into_merge_buffer:Copy` directly).
- **`Context.observability` precedence (`context.mli:822–870`):**
  1. **Structural and availability refusals run first, in their existing priority order:**
     `Slice_view`, `Unobservable_local` > `Unobservable_aliased` > `Unobservable_merge` >
     `Launch_bound` > `Needs_context`, and `Not_computed`. This preserves every discriminating
     unobserved diagnostic control (`test/operations/observability_query.ml:53–125, 180–204` and
     `test/operations/buffer_aliasing.ml:170–187`) without forcing tests to add `Observe` (which
     would disable `buffer_aliasing` or trigger `materialize_observable_readers`).
  2. **Authorization check applies only to otherwise readable `Computed` results:** When step 1
     would otherwise return `Stored` or `Recomputable` (not `Host_init`, intrinsic `Parameter` /
     `Host_data _` / `Literal_constant`, host-uploaded, or `Context.copy`-authorized), check
     `Placements.is_observed sealed tn`. If absent, `Context.observability` returns `Not_observed`:
     - `Context.to_host` / `Context.get_values` / `Context.to_host_all` refuse with
       `Utils.User_error`, naming the node, the producing-compile requirement, and the one-line fix
       (`~requests:[ tn, Observe ]`, or `[ tn, Observe; tn, Materialize ]` for the producing run's
       stored value).
     - `Tensor.print` / `Train.printf` / `Train.printf_tree` stay non-throwing and render
       `<not-observed>` via `Context.observability_tag`.
     - Existing `gh-ocannl-777` recomputation (`context.ml:2820–2999`) continues to serve `Observe`d
       nodes that stayed `Virtual` with observable leaves (`observable_grads.ml`), and **never**
       silently satisfies a missing `Observe` request.
  3. **What `Observe` does and does not promise on a `Virtual` node:** `Observe` authorizes host
     read-back and excludes `Local` placement and `buffer_aliasing`; it does **not** guarantee that
     a `Virtual` node can replay launch-bound (`Launch_bound`) or merge-buffer-dependent
     (`Unobservable_merge`) inputs (`buffer_aliasing.ml:271, 350–359`). Callers needing a host
     snapshot of such a node pair `[ tn, Observe; tn, Materialize ]`.
- **Diagnostic and autotuner read exception:** Diagnostic tools that enumerate whatever outputs a
  shipped routine produced (`bench_gpt_diag` `BENCH_SNAPSHOT`, `bench_conv_diag` `BENCH_PROBE`,
  `Bench_seed_parity.parity`) read through `Context.read_for_diagnostics`, which shares
  `Context.snapshot_for_autotune`'s `raw_observability` implementation. Because scheduling can
  promote frontend `Local` intermediates across fission boundaries or mint compiler-private
  `Minted_device` scratch (such as packetized embedding-scatter masks) after lowering, pre-lowering
  requests cannot name those buffers without changing the placement being inspected. Both internal
  entries preserve all liveness, poison, alias, local, and structural checks without consulting
  `strict_observation_requests` or filtering node roles, decide no placement, and grant no
  host-read authorization. User-facing reads (`Context.to_host`, `Context.get_values`), tests, and
  ordinary benchmark runners keep the strict rule.
- **Per-shard rollout:** Slice 9 adds `Not_observed` behind a switch (`strict_observation_requests`,
  default `false`). Each test-migration shard (Slices 10a–10e) is defined as green with the switch
  **on**, uncovering and fixing unmarked `Recomputable` read-backs incrementally before Slice 11
  makes strict refusal unconditional and deletes the switch.

### 3.5 Test-only current-compile scratch proposals

The five public `Tnode.request` constructors intentionally exclude routine-local scratch modes, yet
two existing test classes rely on `update_memory_mode` to pin scratch placement on frontend
intermediates before specialization and tuning:

- `test/operations/zero_out_local_decl.ml:16–25` marks a frontend intermediate `Never_virtual` so
  `seal` selects `Local` (`Materialize` would force `On_device`; omitting the mark permits
  `Virtual`), and its hand-built IR leg (`41–45`) marks scratch `Local`.
- `test/operations/hip_scratch_tune_survives.ml:215–242` marks a frontend intermediate `Local`
  before `Autotune.tune` so fission candidates can promote it to `On_device` (an inherited `sealed`
  `Local` would forbid precisely that promotion).

To migrate these (and differential-arm tests per
[virtualization-and-inlining.md](../agent-notes/virtualization-and-inlining.md)) without exposing
scratch modes in the public `request` API:

- `Assignments.comp` carries an internal `seed_proposals : (Tnode.t * [ `Never_virtual | `Local ] *
  Tnode.provenance) list` field (unioned by `Assignments.sequence`), exposed only through
  `Assignments.For_tests.with_seed_proposals` and shared wrappers in `test/support/test_utils.ml`
  and `test/support/ll_test.ml` (e.g., `Test_utils.with_scratch_proposals` for frontend comps and
  `Ll_test.optimize ~locals ~never_virtual` for hand-built IR).
- `Assignments.resolve_comp` forwards `comp.seed_proposals` into
  `Tnode.Placements.For_internal.apply_seed_proposals` (not the public `Placements.start_with` or
  `apply_requests`), which seeds them once via `propose_never_virtual` / `propose ... Local` into
  `open_`'s **current-compile revisable proposals** — never into `inherited : sealed` — and
  refuses non-empty reseeding of an open placement that already carries seeds. Consequently,
  `zero_out_local_decl.ml` seals `sparse` to `Local`, while fission candidates inside
  `hip_scratch_tune_survives.ml` can promote `mid` from `Local` to `On_device` on their candidate
  `open_` and discard rejected candidates cleanly.
- `Schedule_cache.canonicalize_source` includes any non-empty `seed_proposals` in the
  placement-problem identity so seeded test arms never collide with unseeded compiles.

## 4. Digests keyed at the seal

Reconciling both caches with [docs/compilation_manifesto.md](../compilation_manifesto.md) (§2,
lines 64–93) requires distinguishing **three** identities so cache lookup is never circular:

1. **Placement-independent raw analysis memo (`Low_level.cached_analyze_proc`, `low_level.ml:16109`):**
   A seal-dependent lookup cannot supply the analysis needed to compute that very seal.
   `analysis_digest` (`low_level.ml:16022–16063`) therefore stays keyed by raw analysis inputs
   (`Tn.uid`, `static_indices`, `inline_complex_computations`, `Canonical_render.emit`, store debug
   annotations) so sibling placement arms and flip refinements keep sharing one `analyze_proc`.
   Per-compile `alias_of` redirects already alter `llc` (rewriting `view` accesses to `parent`), so
   aliased vs copied lowerings naturally digest apart. When a future inner rewrite-placement loop
   caches post-seal specialization results (or in `recompute_price_key` at `low_level.ml:15704–15746`),
   that key combines the raw inputs with the sealed routine projection (`decision`, `is_observed`,
   `kind`).
2. **Schedule cache canonical identity (`Schedule_cache.canonicalize`, `schedule_cache.ml:107–110, 311–326`):**
   Today `placement_class` renders raw `memory_mode` (`;u`, `;Never_virtual`, `;Effectively_constant`),
   so two physically different placements (`Local` vs `On_device` behind `;Never_virtual`) can
   collide when `stack_threshold_in_bytes` or `observable` changes, while identical physical
   `On_device` layouts (`;Never_virtual` vs `;On_device`) spuriously miss. Under Y1, `placement_class`
   reads a **sealed** placement and renders the concrete 3-way `decision` (`Virtual` | `Local` |
   `On_device`) plus code-affecting view/aliasing facts (`observed` where `buffer_aliasing` drops
   `restrict`), excluding unrelated lineage nodes and diagnostic provenance. Pre-schedule lookup
   calls pure `Placements.seal` on the candidate without publishing a lineage, and replay verifies
   the final post-fission sealed outcome (catching any fission `Local -> On_device` promotions).
   Structural per-segment matching (`~with_placements:false`) stays available.
   *As landed (Slice 6):* the class is the decision and three marks. `committed`, on a `Local` an
   earlier routine of the lineage fixed, separates it from one this compile may still promote: a
   fission can cut between the accesses of the latter only. On `On_device`, `unsettled` is a
   node only the default put there that the routine writes and another statement reads: a shared
   `Fuse_epilogue` can still move it to workgroup memory, and leaves a declared one alone, so one
   schedule gives two kernels. `aliasable` is `Low_level.alias_eligible`, the allocator's own
   predicate, on a private seal (or a node the lineage already registered). Observability is not
   rendered itself: it changes a kernel only through that predicate. What a fission's promotion does
   to the answer is not in the key, since it depends on the cut the winner makes: the entry records
   `Schedule_cache.final_identity`, the code, decisions and aliasing of the kernels its schedule
   gave. The identity is only read, off the segments the backend sealed, after zero elision and
   with their alias candidates registered, and recorded for the renderer; the tuner decides none of
   it again. A replay reads its own compiled code the same way and refuses the entry where they
   differ, before the link. Programs that share a key and not their kernels
   replace each other's entry; in a strict pin directory the second is refused by name.
   Store entries the code never names, which the renderer declares and the hardware gate
   counts, follow the code as a sorted list of dims, precision, decision, zero-fill and aliasing;
   they take no canonical number, so the structural identity and saved references do not see them.
3. **Placement-problem input identity (`Schedule_cache.canonicalize_source`, `schedule_cache.ml:328–346`):**
   `lineage_tag` switches from reading mutable `Tn.Placements.get` and `Hash_set` preferences to
   rendering incoming `sealed` lineage decisions + effective `requests` (`Observe`, `Materialize`,
   `Inline`, `Footprint`, `Require_virtual`) + any test-only `seed_proposals` (§3.5) + `kind`.
   *As landed (Slice 6):* the tag keeps the mode, whether a heuristic cap imposed it and the two
   preferences, and adds what an undecided node would be sealed as; requests and `kind` follow with
   their slices.

**Cache invalidation:**

- *In-process:* `analysis_cache` (8-entry LRU, `low_level.ml:16098`) holds no on-disk state; its
  in-memory entries are replaced with the new immutable analysis type.
- *On-disk:* bump `cache_regime_version` (`schedule_cache.ml:921–938`) once when `placement_class`
  and `lineage_tag` switch to sealed decisions (Slice 6). Per `gh-ocannl-835`, this cleanly discards
  superseded schedule, placement, and abandonment cache generations in one step without migration
  arms; payload versions (`placement_entry_version`, currently `5`) bump only if their serialized
  sexp schema changes.

## 5. Row Y5: persistent analysis records, `optimize_ctx`, and lookup cost

### 5.1 Immutable `traced_store` and `optimize_ctx`

- **Private mutable builder in `analyze_proc`:** `trace_node_facts` keeps a module-private mutable
  builder (`traced_array_mut` in a local `Hashtbl`) for the single linear pass over the raw IR, then
  freezes it into immutable `traced_array` records in a persistent `traced_store` map.
- **Read-only template queries (Slice 1):** `template_facts`, `is_complex_comp`,
  `is_accessing_comp`, `is_constexpr_comp`, and `is_one_hot_selector_assignment` stop calling
  `Hashtbl.find_or_add` (`get_node`) and stop mutating `is_accessing` on `Get_merge_buffer`.
  No post-stage-2 re-insertion of unmentioned template operands is needed or wanted: stage 3
  (`guard_transitive_fanin`) already obtains inherited reads through `read_charge_of_proc` over
  `optim_ctx.computations` and relies on absent nodes hitting its external-leaf branch, while
  `reconcile_traced_store` owns fresh-read registration (`read_only <- true`) for spliced operands
  (pre-inserting a flagless record in stage 2 skipped `fresh_read` and omitted spliced operands from
  `input_and_output_nodes`, and left phantom `known_virtual` keys unpruned). `trace_node_facts`
  registers raw input `Local_scope` targets explicitly to preserve `scope_target_rejection`
  (`gh-ocannl-681`) while keeping standalone `Get_local` lexical temporaries and `Get_merge_buffer`
  sources out of the tensor registry. This dissolves g6c's `Hashtbl.data` snapshot while preserving
  stage-3 fan-in and numerical results.
- **Separate price memo from semantic analysis:** `an_price_cache` and `an_price_pricer`
  (`low_level.ml:14091–14092, 15749–15764`) move out of the immutable `analysis` record into a
  caller-owned or cache-entry-side memo so `analysis` itself is purely persistent.
- **Persistent `optimize_ctx`:** `computations` becomes a persistent map (`Map.M(Tnode).t`),
  `alias_candidates` becomes `Set.M(Tnode).t`, `placements` becomes `Placements.open_` (during
  compile) / `Placements.sealed` (on `Context.t`), and `inline_preferences` / `footprint_preferences`
  disappear into `open_.requests`. Candidate updates in `decide_placements`, `reconcile_traced_store`,
  `fold_segment_stores` (`backends.ml:323`), and `packetize_scatter` (`schedule.ml:10620`) return
  updated maps.
- **Retire all defensive copies:** `copy_traced_store` (Slice 2), `Placements.copy` / `raw_entry` /
  `unsafe_restore` (Slice 4), and `copy_optimize_ctx` / `hermetic_copy` (Slice 5) delete cleanly;
  row D6's shared-record invariant (`probe_record_isolation`) becomes a compile-time property of
  immutable records.

### 5.2 Open point 4: lookup-cost measurement owed by Slice 1

Replacing `Hashtbl.t` with a persistent map trades $O(1)$ hash lookups inside `virtual_llc` and
`decide_placements` for $O(\log N)$ tree lookups while eliminating $O(N)$ `Hashtbl.copy` /
`copy_traced_store` / `copy_optimize_ctx` calls across 36 library `hermetic_copy` sites (24 in
`autotune.ml`, 7 in `schedule.ml`, 3 in `sketch_families.ml`). Because the net effect on large
graphs is unmeasured, **Slice 1 owes a direct A/B measurement before Slice 2 commits to a map
representation:**

- **What to measure:** wall-clock time and OCaml allocated words (`Gc.quick_stat`) around
  `decide_placements`, `virtual_llc`, and `specialize_proc`, plus end-to-end `Compile_cost.with_census`
  (`lower_ms` + `transform_ms`), reporting cold and warm runs, node counts, lookup counts, and
  `analysis_cache_stats ()` hit counts.
- **Workloads:** (1) large-graph single-step lowering/specialization on `gpt2_mini_train`
  (`benchmarks/runners/ocannl/bench_gpt.ml`), (2) repeated fresh compiles (`bin/compilation_speed.ml`),
  (3) inherited-footprint specialization (`test/operations/footprint_materialization.ml`), and (4)
  search-heavy `hermetic_copy` candidate generation (`Autotune.tune` on `gpt2_mini_train` /
  `cifar_resnet` or `bin/companion_flavor_bench.ml`).
- **Where taken:** a dedicated single-owner CPU (`OCANNL_BACKEND=cc`) measurement window following
  `benchmarks/README.md` (e.g., `minix-amd-linux` or `mac-studio` M4 Max) so host compiler time is
  isolated from GPU launch noise.
- **Decision gate:** if `Map.M(Tnode).t` stays within 5% of baseline `lower_ms` + `transform_ms` on
  `gpt2_mini_train` (or improves search time overall), use `Map.M(Tnode).t`; if inner-loop lookup
  overhead exceeds 5%, switch the internal backing map to `Int.Map.t` keyed by `tn.uid` (avoiding
  comparator indirection) or use a walk-local transient `Hashtbl` inside `virtual_llc` while keeping
  the module boundary persistent.
- **Slice 2 representation decision (2026-12-21, `mac-studio` Apple M4 Max, `OCANNL_BACKEND=cc`):**
  **Use `Map.M(Tnode).t`.** Measured in a dedicated single-owner CPU window on `mac-studio` (Apple
  M4 Max, `OCANNL_BACKEND=cc`, `benchmarks/check-box.sh` READY, fixture `gpt2_mini_train`
  `content-v1` sha256 `2c2458fd4f8fcb8073929bf8b6bedf74c7e5d1dbb77839b632ea216207ade50d`) comparing
  three compile-time-specialized implementations sharing `trace_node_facts`' mutable `Hashtbl`
  builder — baseline `Hashtbl` (with deep `copy_traced_store` and `Hashtbl.copy` in
  `hermetic_copy`), persistent `Map.M(Tnode).t`, and persistent `Map.M(Int).t` keyed by `tn.uid`
  (both with copy-on-write functional record updates and $O(1)$ specialize/hermetic copies modeling
  Slice 2) — in Latin-square interleaved replicates with a drift control and a separate lookup-census
  build. `Map.M(Tnode).t` clears §5.2's 5% gate on both criteria, improving `gpt2_mini_train`
  `lower_ms + transform_ms` (~3–5% faster cold and warm) and `gpt2_mini_train` candidate search
  (`search_gpt2_seeds`, ~7–9% faster cold and warm), while keeping direct `Tnode.t` keys consistent
  with `computations : Map.M(Tnode).t` and avoiding a `uid` projection layer. Neither `Int.Map.t`
  nor a walk-local `Hashtbl` inside `virtual_llc` is needed. Inner-loop lookup overhead in
  `decide_placements` and top-level `virtual_llc` is negligible compared to the ~5.65M allocated
  words/compile saved by eliminating 272× `copy_traced_store` copies on `gpt2_mini_train` and the
  `Hashtbl.copy` / `filteri` table copies eliminated during search (the accompanying wall-time drop
  in nested `walked_computations` is consistent with reduced allocation and GC pressure, though GC
  pause time was not separately instrumented). Complete cold and warm per-phase tables
  (`decide_placements`, top-level and nested `virtual_llc`, `specialize_proc`, and
  `Compile_cost.with_census` `lower+transform` wall time and allocated words, plus node, lookup, and
  `analysis_cache_stats ()` counts) for all three arms across all four workloads are recorded in
  `lukstafi/ocannl-staging#2927` and `ahrefs/ocannl#1000`.

## 6. Disposition of all 10 mutable `Tnode.t` fields (Open point 3)

Lazily inferred `dims`, `padding`, `storage_prec`, and `delayed_prec_unsafe : Prec_cell.t` are
out of scope per the 2026-12-04 decision. Accounting for all 10 mutable fields at `tnode.ml:304–313`
(net change: **8 mutable fields deleted, 1 pre-closure `Kind_cell` added, 2 mutable fields retained**):

| # | Field (`tnode.ml:304–313`) | Writers at `bacf1ed94` | Disposition | Rationale & migration notes |
| ---: | --- | --- | --- | --- |
| 1 | `memory_mode_intent` | 16 non-test + 65 test `update_memory_mode` | **Deleted** | Split into `kind` / `Kind_cell`, per-compile `request`, and `Placements.open_`/`sealed`. |
| 2 | `observable` | 7 non-test + 58 test `set_observable`; 2 test `unsafe_clear_observable` | **Deleted** | Becomes `Observe` in `request`, recorded in `Placements.sealed`. `unsafe_clear_observable` retires. |
| 3 | `alias_of` | `assignments.ml:600` + 5 test `set_alias_of` | **Deleted → `Placements`** | Per-compile proposal in `open_`, finalized in `sealed`. Fixes RW-3 (`Tensor.to_doc ~with_low_level` mutating global state) and `#2921`. |
| 4 | `slice_of` | `tensor/operation.ml:814` (construction-time only) | **Immutable field on `Tnode.t`** | Drop `mutable` at `tnode.ml:311`; pass `slice_of` to `Tnode.create` from `Tensor.unop` (`Batch_slice batch_idx`, `operation.ml:826`). Preserves pre-lowering guards at `context.ml:1053, 2374, 3015, 3127` and `assignments.ml:499` without duplicating `Computed` inside `kind`. |
| 5 | `context_owned` | `tensor.ml:2055` + `context_handle_refusals.ml:329` | **Deleted → `Kind_cell` / `kind`** | Only `Parameter` needs working storage even when read-only. Mutable host data keeps its existing pool eligibility. |
| 6 | `host_constant` | `Tensor.ndarray`, `Operation.init`, `Tensor.param` and raw fixtures | **Deleted → kind** | `Host_data { mutable_ = false }` and `Literal_constant { persistent = true }` retain host constancy across stronger requests. Fetched ndarray literals use the latter. For `number` and `bits` the payload is false, so only the effective `Effectively_constant` declaration gives constancy. Promotion to `Parameter` ends both forms. See the [Slice 7 coordinator decision](https://github.com/ahrefs/ocannl/issues/1000#issuecomment-8034957097). |
| 7 | `zero_valid` | `tensor.ml:1238`, `ppx_cd.ml:171`, + 6 test sites | **Immutable `bool` field on `Tnode.t`** | Passed at `Tnode.create` (including from `ppx_cd.ml:171` for `{ x; zero_valid = true }`), independent of placement and written-state evidence. Update the `Context.run` refusal text (`context.ml:1714`) and `context.mli:492–500` to direct users to `{ x; zero_valid = true }` in `%cd`, `Tensor.zero_valid_term ~zero_valid:true`, or `Tnode.create ~zero_valid:true` instead of `Ir.Tnode.mark_zero_valid`. |
| 8 | `backend_info` | `c_syntax.ml:9743` (`derive_kparams`) | **Deleted** | Pure codegen diagnostic (`Virt`/`Ctx`/`Global`/`Local`) whose mutation on global nodes breaks sibling-compile purity. Derive from `Placements.sealed` (or per-routine diagnostics) at print time. |
| 9 | `bounds` | `propose_bounds`, `pin_bounds_top`, `settle_bounds`, `propose_bounds_from_host` | **Retained in Y1** | Carries an active cross-context host-upload soundness contract ([interval-analysis-scalar-t.md](interval-analysis-scalar-t.md)); moving it to per-lineage state is a separate semantic decision outside Y1. |
| 10 | `code_name` | `low_level.ml:16702` (`Ident_minter.finish ~register:true`) | **Retained in Y1** | Emitter-owned display cache already isolated behind opaque `Debug_name.t` (`gh-ocannl-2846`; dumps pass `~register:false` since `gh-ocannl-2854`). Removing `~register:true` would churn `.expected` goldens for zero soundness gain. |

`open_snapshot` (`tnode.ml:578–693`) shrinks accordingly to `Prec_cell.snapshot`, the plain `kind` value,
`bounds`, and `code_name`, dropping each migrated field only in the slice where its replacement owns
its lifetime.

## 7. Failure taxonomy and compile-time guarantees (`#2665`)

Consistent with [gh-ocannl-1463.md](gh-ocannl-1463.md) §7, placement failures follow one three-way
taxonomy:

1. **Candidate / transform refusal (`Result.t` / `Placements.refusal`):** incompatible proposal
   against an inherited sealed decision, fission cut requiring promotion of an inherited `Local`, or
   inlining refusal during candidate search. Never mutates the parent `open_` or `sealed` value.
2. **User API error (`Utils.User_error`):** conflicting hard requests (`Materialize` +
   `Require_virtual`), uninlinable `Require_virtual` node (`declared_uninlinable_rejection`),
   read-back of an unobserved `Computed` node (`Not_observed`), ordinary `Context.copy` from an
   unauthorized source (`copy_source_authorized = false`), host access to a `Local` node or an `@|`
   slice view (`slice_of`), or late cross-routine read of an inherited `Local`. Always names the
   node and the fix.
3. **Internal compiler invariant violation (`Invalid_argument` / `Assert_failure`):** a required
   routine member missing from `sealed` inside `C_syntax` / `Backends` (`decided_exn`), or mutating
   a `Kind_cell` after shape closure.

**What OCaml's type system enforces statically (and what it does not):**

- *Type-enforced:* no `open_` value can reach `C_syntax`, `Backends` allocation/linking,
  `validate_parallel_classified`, or `input_and_output_nodes`; no `sealed` value can be modified by
  `Low_level` or `Schedule`; no forcing reader (`*_force`) or `default_to_most_local` exists;
  `traced_array` fields and `optimize_ctx` collections cannot be mutated through a shared handle.
- *Still runtime / scan-checked:* `Tnode.bounds` settlement, `provenance_tag_inventory` tag
  uniqueness, and `Context.run` / `to_host` lineage checks.

## 8. Implementation sequence (slicing plan)

Each numbered slice is one single-goal PR that compiles (`dune build @check`), preserves numerical
and placement goldens (except intentional cache-version bumps and provenance-tag cleanup noted
explicitly), and lands behind compatibility adapters until Slice 11 removes legacy setters.
Compiler architecture (Slices 1–6) lands *before* the sharded test migration (Slices 10a–10e) so the
type, seal, and digest contracts are validated before churning ~300 test files.

1. **Slice 1 (landed): read-only inherited-template analysis + Open point 4 measurement.**
   - *Goal:* Make `template_facts`, `is_complex_comp`, `is_accessing_comp`, `is_constexpr_comp`,
     and `is_one_hot_selector_assignment` strictly read-only on `traced_store` (removing stage 2's
     `Hashtbl.data` snapshot and keeping stage-3 fan-in and `reconcile_traced_store` as the sole
     owners of inherited reads and fresh-input registration); run the Open point 4 lookup-cost
     measurement (§5.2), which selected **`Map.M(Tnode).t`** for Slice 2.
   - *Files:* `arrayjit/lib/low_level.ml`, `test/operations/footprint_materialization.ml`
     (+ `.expected`), `test/operations/analysis_cache.ml` (+ `.expected`).
   - *Pinned by:* extended `footprint_materialization` (inherited template with unmentioned operand:
     store unchanged, stage-3 fan-in and executed output preserved), `analysis_cache`,
     `virtual_chain_fanin`, and `@test/operations/scans`.
2. **Slice 2 (Y5a): freeze `traced_store` and delete `copy_traced_store`.**
   - *Goal:* Freeze `trace_node_facts`' private builder into immutable `traced_array` records and
     Slice 1's chosen persistent map; separate `an_price_cache` from `analysis`; migrate
     `traced_store` consumers (`low_level.ml`, `schedule.ml`, `backends.ml`, `autotune.ml`,
     `context.ml`); delete `copy_traced_store`.
3. **Slice 3 (Y1a + Y5b): `Placements.open_` / `sealed` types and persistent `optimize_ctx` behind adapters.**
   - *Goal:* Introduce abstract `Placements.sealed`, `Placements.open_`, `seal`, and `seal_node` in
     `tnode.{mli,ml}` alongside persistent `optimize_ctx` (`computations`, `alias_candidates`), with
     compatibility adapters reading existing `memory_mode_intent` and `observable`. Pin policy
     equivalence and sibling isolation.
4. **Slice 4 (Y1b, landed): thread `open_` through specialization, cleanup, scheduling, and fission.**
   - *Goal:* Thread `open_` through `Low_level.specialize_proc` / `cleanup_virtual_llc` and
     `Schedule` transforms / fission; replace `promote_local_to_device`, `raw_entry`,
     `unsafe_restore`, and `with_fission_state`'s rollback ref with pure `open_` returns.
   - *As landed:* `optimize_ctx.placements` is the persistent `open_`. `Placements.update` keeps the
     strict lattice, `propose` revises a proposal of this compile and refuses an inherited
     decision, and `Backends.link` `commit`s the proposals for the child lineage. Until Slice 6
     seals the candidate, `Backends.compile_lowered` joins the segments' placements (they must agree on every
     node they hold: `Placements.join_segments` merges nothing) and settles
     every traced node (`Placements.settle`, which also records a placement the node only declares,
     so the link makes it final) before alias planning and codegen, so the forcing readers run on
     private `Placements.table`s and record nothing a caller needs back.
5. **Slice 5 (Y5c): delete `copy_optimize_ctx` and `hermetic_copy`.**
   - *Goal:* Remove all remaining `copy_optimize_ctx` (14 non-test / 39 test) and `hermetic_copy`
     (36 non-test / 79 test) calls once `traced_store` and `optimize_ctx` are persistent; update
     `probe_record_isolation` to pin the immutable-record boundary.
   - *As landed:* the two preference sets became `Tnode.t_set` fields, and `prefer_inline` /
     `prefer_footprint` return the updated context; they join `open_.requests` with Slice 9's
     request type, as §5.1 has it. No adapter kept a copy: the forcing readers' `Placements.table`s
     (Slice 4) are built where a reader runs and never held in an `optimize_ctx`.
     `Context.copy_lowering` went too, as a lowering's state and traced records are persistent (the
     `Tnode.t` values it references stay shared, with mutable metadata).
     `Context.same_lineage_state` still compares the preference sets physically, so a compile or decision that records nothing shares
     its parent's lineage state, where the copy used to make it foreign; it compares
     `alias_candidates` too, which that copy had covered for.
6. **Slice 6 (Y1c): seal at backend/tuner/cache boundaries, delete forcing readers & peeks, switch digests.**
   - *Goal:* Seal candidates in `Backends.compile_lowered`, `Autotune.validate_segments_for_model`,
     and `Schedule_cache.canonicalize`; replace all 21 forcing calls (`c_syntax.ml` 12, `low_level.ml`
     5, `backends.ml` 4) with `sealed` reads and all 22 library pure-peek calls with `seal_node`;
     delete `is_virtual_force`, `is_materialized_force`, `is_in_context_force`,
     `default_to_most_local`, `is_materialized_peek`, and `is_local_peek`; switch
     `Schedule_cache.canonicalize` / `canonicalize_source` to sealed decisions and bump
     `cache_regime_version`; update `provenance_tag_inventory.expected` and extend
     `shape_private_compile_control`.
   - *Also:* have the `lowered_transform` return only what each segment added to the routine's
     placement, so that the agreement `Placements.join_segments` checks (Slice 4) holds by type.
   - *As landed:* the stage is a parameter of the routine's type: `Low_level.optimized` holds an
     `open_` and `Low_level.sealed_routine` a `sealed`, both instances of `optimized_over`.
     `Backends.compile_lowered` seals once over the union of the segments' stores. A node the
     program names and no segment holds stays open, where the forcing filter behind the context's
     buffers used to decide it. The tuner's checks and `Schedule.Validated.check` seal privately
     (`Low_level.seal`).
     - `seal` is total and decides its `nodes` and the compile's proposals. A `Never_virtual`
       constraint on a node outside the routine stays undecided in the sealed value, and the next
       compile's `start` reinstates it: deciding it would fix a node no kernel was made with.
     - A reader asks `decided_exn`, except where a node outside the routine has an answer:
       `in_context` is false for a slice alias whatever its mode, and the kernel's own replicas of
       workgroup-shared tiles (`Serial_workgroup`) are known to the renderer as `Local`s and placed
       in no lineage.
     - A digest resolves each node as its walk emits it (`seal_node`), so a node no store describes
       cannot be missed; §4 lists its marks.
     - The *Also* item followed in gh-ocannl-3043. `Low_level.Scheduled` carries one placement
       and lineage for the routine. Each kernel holds a projection of the shared store and has
       no placement field of its own to disagree with another kernel.
7. **Slice 7 (Y1d): `Tnode.kind`, shape-closure `Kind_cell`, and immutable `slice_of` / `zero_valid`.**
   - *Goal:* Add `Tnode.kind`, `Kind_cell` (sealed exclusively at shape closure), and immutable
     `slice_of` and `zero_valid` on `Tnode.t`; delete mutable `context_owned`, `host_constant`,
     `zero_valid`, `slice_of`, and `backend_info`; migrate the 14 compiler/frontend
     `update_memory_mode` sites (`tensor.ml`, `low_level.ml`, `online_softmax.ml`, `prefix_scan.ml`,
     `winograd.ml`, `schedule.ml`, `context.ml`), the 4 raw-node test writers
     (`context_handle_refusals.ml:329`, `child_map_boundaries.ml:307`,
     `integer_host_relayout.ml:55`, `ll_test_execute_stored.ml:205`), and the `zero_valid` user
     remedy (`context.ml:1714`, `context.mli:492–500`).
8. **Slice 8 (Y1e): move `alias_of` to `Placements.open_` / `sealed`, resolved after `frontend_gate` in `Context.admit`.**
   - *Goal:* Replace global `Tnode.set_alias_of` (`assignments.ml:599–600`) with
     `Assignments.resolve_slices` calling `Placements.propose_alias` on `open_` inside
     `Context.admit` **after `frontend_gate` and before `check_no_fetch_overwrite`**
     (`context.ml:1365–1381`, `assignments.ml:257–268`; identical gate-first order in
     `Context.lowered_for_decisions`), threading that same `open_` through lowering and linking;
     delete `alias_of` from `Tnode.t`; resolve RW-3 (lowering-time alias isolation).
   - *As landed:* The resolved program carries its optimization context. Re-admission checks
     that same resolution. A sealed virtual parent refuses the device proposal, so the slice
     copies from the inherited computation. Later routines need a defining fetch, a confirmed
     view or a copy established in their own lineage. `Context.slice_alias` queries that lineage.
     Raw lowering and display only consult supplied placements. The source cache and online
     softmax recognize alias parents as requiring storage before specialization. Eligibility
     and `guess_materialized` retain their declaration-based policy until Slice 9.
9. **Slice 9 (Y1f): unified `Tnode.request` API, `strict_observation_requests` switch, and non-test migration.**
   - *Goal:* Replace `Low_level.reading`, `partition_readings`, `lowered_for_decisions`'s three lists,
     and `decide_reading(s)` with `Tnode.request`; add `Assignments.comp.placement_requests`
     (`with_requests`), `Assignments.For_tests.with_seed_proposals` (§3.5), and backing-storage
     view-request resolution (§3.2); **remove unconditional slice-parent emission from
     `Assignments.guess_materialized` (`assignments.ml:314–315`)** so post-gate `resolve_slices` +
     backing-storage resolution is the sole decider of slice-parent storage (this supersedes
     `#2921`'s interim skip of a known-virtual parent landed by `t2921` in `wave-20261218-ocannl`);
     propagate `diff.backprop.placement_requests` through `Tensor.assemble_backprop`
     (`tensor.ml:1450–1455`) without re-introducing `Noop` leaves; add `?requests` forwarders,
     single-predicate `Context.copy` source authorization (`copy_source_authorized` +
     `authorize_observed`, §3.4), and `Not_observed` (in §3.4's precedence order) behind
     `strict_observation_requests` (default `false`); migrate `Tensor.op`, `Tensor.param`, `Train`,
     `Mixed_prec` (`make_twin`, `scaled_grad_update`, `gated_scaled_update`), `Calibrate`,
     `Parallel`, `bin/`, and `benchmarks/` (~57 sites in 21 files).
10. **Slices 10a–10e: sharded test-suite migration (each PR green with the proposed `strict_observation_requests` switch enabled).**
    - **10a:** `test/support` (including `Test_utils.with_scratch_proposals` / `Ll_test` scratch-proposal
      helpers, §3.5), `arrayjit/test`, `test/einsum`, `test/training`, `test/gpt2` (44 marked files,
      155 marked sites, plus unmarked `Recomputable` read-backs in those directories).
    - **10b:** `test/operations/[a-f]*.ml` (94 marked files, 254 marked sites).
    - **10c:** `test/operations/[g-o]*.ml` (58 marked files, 183 marked sites, including
      `hip_scratch_tune_survives.ml` via `with_scratch_proposals`).
    - **10d:** `test/operations/[p-s]*.ml` (68 marked files, 174 marked sites).
    - **10e:** `test/operations/[t-z]*.ml` (42 marked files, 203 marked sites, including
      `zero_out_local_decl.ml` via `with_scratch_proposals` and `Ll_test`).
11. **Slice 11: enable strict `Not_observed` unconditionally and delete legacy intent surface.**
    - Landed. Ordinary computed reads and ordinary copies require producer observation or
      authorization in the source context. Explicit uploads and authorized ordinary copies
      extend the destination context's grant set. Kinds determine defaults, and nodes carry
      no mutable placement or observation. `Train.materialize_non_literals` returns requests.
12. **Follow-up (outside Y1/Y5): inner rewrite-placement loop (`#1000` / `#998`).**
    - Deferred until Y1+Y5 land, with a dedicated termination argument (finite lattice + pattern
      consumption) and profitability measurement.

### 8.1 Verification and negative-control matrix for future slices

| Property | Target slice | Test & negative control |
| --- | --- | --- |
| Pure template queries | Slice 1 | Extend `test/operations/footprint_materialization.ml:275–310` with an inherited template referencing an unmentioned operand; compare store keys/records before and after (base inserts the operand) and assert stage-3 fan-in and executed parity. |
| Immutable analysis | Slice 2 | Extend `test/operations/analysis_cache.ml` with opposite placement arms in both orders; assert unchanged source facts, shared raw analysis, and distinct sealed identities. |
| Reader purity | Slices 3, 6 | Compile-control in `test/operations/shape_private_compile_control` rejecting `open_` in `C_syntax` / `Backends` / `validate_parallel_classified` / `input_and_output_nodes` and `sealed` in `Schedule` (base resolves via forcing readers). |
| Lineage isolation | Slices 3–6 | Extend `test/operations/sibling_placements.ml` and `compile_stages.ml` with divergent requests, failed candidates, and repeated `Context.link` calls. |
| View isolation, post-gate slicing & `#2921` supersession | Slices 8–9 | Extend `test/operations/scalar_slice_refusal.ml:226–239`, `test_slice_alias.ml:138–149, 223–230`, `slice_alias_scalar_access.ml`, `require_grad_leaves.ml:259–310`, and `rewind_to_last_closure.ml:251–268, 393–435`, plus a purity test asserting `Tensor.to_doc ~with_low_level` mutates neither `alias_of` nor parent intent (base writes both at `assignments.ml:599–600`): pin (a) `frontend_gate` running before `resolve_slices` in `Context.admit` and decision-only lowering (discarded slice nodes and tainted sessions report the rewind/taint without forcing dims/precision); (b) admission refusal when a data-backed slice's parent receives `Inline`/`Require_virtual`; (c) backing-storage redirection on slice-root `Train.forward` and later-writer `Train.to_routine`; (d) a two-compile control alongside `scalar_slice_refusal.ml` where a parent sealed `Virtual` in an earlier raw `Context.compile` is sliced in a subsequent `Train.to_routine` compile and falls back to copy without requesting parent `Materialize` (Slice 9). |
| Observation, `Context.copy`, precedence & mixed-prec | Slices 9–11 | Extend `test/operations/observability_query.ml:53–125, 180–204`, `recompute_on_read.ml`, `observable_grads.ml`, `buffer_aliasing.ml:170–187, 271, 350–359`, `context_copy.ml:33–47`, and `ll_test_execute_stored.ml:152–167`, plus run `@test/training/runtest-mixed_prec_parity` (`test/training/dune:674–684`, legs D split and E2 fused): (a) fused and raw-split parameter gradients stay `Virtual` under `Observe` alone (`tensor.ml:2059–2064`); (b) `[ Observe; Materialize ]` preserves the producing run's value after a leaf mutates; (c) ordinary `Context.copy` (same-backend fresh/overwrite and cross-backend) propagates authorization from authorized sources while merge-buffer fills grant none; (d) unauthorized overwrite control: copying a `Materialize`-only source into an already-readable `dst` raises `Utils.User_error` before touching `dst`'s buffer (leaving `dst` intact); (e) detached-buffer staging control: host-seeded `Virtual` buffers copy cleanly same-backend and cross-backend (`ll_test_execute_stored.ml:152–167`), while an unauthorized source is refused before populating or cross-backend-staging a detached buffer; (f) structural refusals (`Unobservable_local`, `Unobservable_aliased`, `Unobservable_merge`, `Launch_bound`) precede `Not_observed`; (g) unrequested `Computed` read-back raises `Utils.User_error` naming the node and fix; (h) mixed-precision reduced-precision gradient storage rounding survives in both `scaled_grad_update` and `gated_scaled_update`. |
| Scratch proposals & fission / cache identity | Slices 4, 6, 9–10 | Extend `test/operations/fission_replay_segmentation.ml`, `schedule_cache_key_continuity.ml`, `schedule_cache_regime.ml`, `placement_store.ml`, `zero_out_local_decl.ml:16–25`, and `hip_scratch_tune_survives.ml:215–242`: rejected promotion leaves original `open_` intact; current-compile `Local`/`Never_virtual` test seeds stay revisable for fission promotion while preserving `Local` sealing and distinct cache keys; equivalent seals replay; differing storage classes miss; superseded cache regimes are ignored. |
