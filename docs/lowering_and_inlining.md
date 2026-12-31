# Compilation to Cross-Backend Low-Level Representation, and Backend-Independent Optimizations

Computation in OCANNL is imperative. At the high level, we store tensor node assignments as
`Assignments.t`, which provides high-level operations like `Accum_op` (with `Ternop`/`Binop`/`Unop`/
`Block`/`Rev_sides` right-hand sides), `Set_vec_unop`, and `Fetch`. This is translated ("lowered")
to a low-level representation `Low_level.t`, a C-like mini-language operating on scalars, and then
run through a sequence of backend-independent optimization passes before backend code generation.

This document describes the lowering and the optimization pipeline at a conceptual, algorithmic
level. It deliberately avoids source line numbers (which drift); everything is referenced by
function, phase, constructor, and exception-code name, so the description stays valid as the file
evolves.

## Low-Level Representation

The `Low_level.t` type represents a C-like imperative language with for loops and scalar operations:

```ocaml
type t =
  | Noop
  | Comment of string
  | Staged_compilation of (unit -> PPrint.document)
  | Seq of t * t
  | For_loop of { index : Indexing.symbol; from_ : int; to_ : int; body : t; axis : axis_type }
  | Zero_out of Tn.t
  | Set of { tn : Tn.t; idcs : Indexing.axis_index array; llsc : scalar_t; mutable debug : string }
  | Set_from_vec of { tn : Tn.t; idcs : Indexing.axis_index array; length : int;
                      vec_unop : Ops.vec_unop; arg : scalar_arg; mutable debug : string }
  | Set_local of scope_id * scalar_t
  | Declare_local of { id : scope_id; needs_init : bool }

and scalar_t =
  | Local_scope of { id : scope_id; body : t; orig_indices : Indexing.axis_index array }
  | Get_local of scope_id
  | Get of Tn.t * Indexing.axis_index array
  | Get_dynamic of { tn : Tn.t; idcs : Indexing.axis_index array;
                     dyn_axis : int; dyn_value : scalar_arg }
  | Get_merge_buffer of Tn.t * Indexing.axis_index array
  | Ternop of Ops.ternop * scalar_arg * scalar_arg * scalar_arg
  | Binop of Ops.binop * scalar_arg * scalar_arg
  | Unop of Ops.unop * scalar_arg
  | Constant of float
  | Constant_bits of int64
  | Embed_index of Indexing.axis_index

and scalar_arg = scalar_t * Ops.prec
```

`t` represents code/statements while `scalar_t` represents scalar expressions. (A historical
`trace_it` flag on `For_loop` — "don't unroll this loop in the retired concrete-index tracer" — was
retired with the tracer, gh-554/gh-555; schedule-minted loops are opaque to virtualization by
pipeline order, since transforms run after `optimize`.)

Notable constructors:

- **`Set` / `Set_from_vec`**: scalar and vectorized stores. `Set_from_vec` applies a `vec_unop`
  (e.g. a `threefry`-style fill) producing `length` consecutive lanes from a single scalar `arg`;
  it cannot be inlined as a scalar computation (see the virtualization phase).
- **`Set_local` / `Get_local` / `Local_scope`**: the machinery of inlining. A `Local_scope` packages
  a virtual tensor's computation `body` together with the `orig_indices` at which it is accessed; its
  result is read back via `Get_local`. `Set_local` writes the scope's accumulator.
- **`Declare_local { id; needs_init }`**: declares a local accumulator hoisted out of individual
  statements. Fresh lowering from `Assignments.to_low_level` never emits it. Within the
  optimization pipeline it is produced **only** by `hoist_cross_statement_cse` (the last phase),
  but the algebraic rewrite tier that runs BEFORE the pipeline (`Rewrites.apply` in
  `Assignments.lower`, gh-ocannl-483) also emits it: `Online_softmax.hoist` declares its cached
  probability cell this way, and `emit_normalizer` its per-row scratch inside the scan body. (The
  online-softmax running max/sum are `Scan_loop.carried` values, not `Declare_local`s.)
  `needs_init` records whether the hoisted local needs a zero initializer before its first use.
- **`Get_dynamic`**: a guarded dynamic gather (reads `tn`'s row at a runtime-computed `dyn_value`
  along `dyn_axis`). It is produced **only** by `rewrite_one_hot_reductions` (gh-343), after
  virtualization; earlier passes handle it defensively.
- **`Constant_bits`**: a direct 64-bit pattern, primarily for `uint4x32` values where a `float`
  literal would be lossy.
- **`Get_merge_buffer`**: reads from the single per-routine "merge buffer" used for cross-stream
  reductions (see below).

### Scope identifiers

Local scopes are identified by a `scope_id` record `{ tn : Tn.t; scope_id : int }`. The `get_scope`
helper allocates a globally fresh integer id for each `Local_scope`/`Declare_local`, tied to the
tensor node `tn` whose computation the scope inlines. This keeps distinct inlinings of the same
tensor node distinguishable during substitution and CSE.

### Index Types

The `Indexing.axis_index` type is central to understanding how array accesses work:

```ocaml
type axis_index =
  | Fixed_idx of int           (* A constant index *)
  | Iterator of symbol         (* A simple loop variable: symbol *)
  | Affine of { symbols : (int * symbol) list; offset : int }
      (* An affine expression: Σ(coeff_i * symbol_i) + offset *)
  | Sub_axis                   (* Adds 0 to the row-major offset, keeping its stride: the next
                                  component is a flattened index over the run *)
  | Concat of symbol list
      (** This axis is formed by concatenating multiple axes, each represented by an iterator
          symbol. [Concat] indices are eliminated during lowering. *)
```

`Affine` indices are crucial for convolutions: `symbols = [(stride, i1); (dilation, i2)]` with
`offset = -padding`.

`Concat` indices arise in tensor concatenation and block-tensor construction. They are only intended
for assignments of the `Block` or `Rev_sides` variety (variants of `Assignments.accum_rhs`), and are
eliminated during lowering — so they must never reach virtualization (see `Non_virtual 52`).

## Translation from Assignments

The translation `Assignments.to_low_level` converts high-level operations to low-level code:

1. **Projections to Loops**: `projections.components` elements become nested for loops with fresh
   loop index symbols; the segments within one component become loops sequenced after each other.
2. **Index Translation**: Tensor indices are derived from `projections.project_lhs` and
   `projections.project_rhs` with symbol substitution.
3. **Operations**: High-level operations like `Accum_op` become loops over scalar operations.
   `Set_vec_unop` lowers to `Set_from_vec`.
4. **Initialization**: If `initialize_neutral` is true, we initialize with the neutral element,
   unless the projection is surjective+injective and no operand reads the target's storage (slice
   views of one parent share it).

### Symbol Freshening During Lowering

An important detail: the iterator symbols in `projections.components` may be shared across different
operations, so lowering creates **fresh symbols** for each loop (one per segment). The substitution map tracks how product iterators
map to fresh loop iterators, including handling `Affine` indices by substituting each symbol in the
affine combination.

### Converting Concatenation to Sequencing

When the component being processed has more than one `(dimension, iterator)` segment, we generate one (nested) loop for each as usual, and put the
loops in sequence (preserving the list order). We remember which of the components was picked for the
given loop in the recursive call. When we get down to the base case, we select the specific buffer
out of `Block`, so that the projection of this buffer (i.e. the `project_rhs` at the same position
as the buffer) has only symbols that were picked when descending this path of the nested loop
recursive calls. With the RHS projection and the RHS buffer thus selected, we lower the assignment as
if it were a unary assignment with identity as the unary operation. We emit `Noop` if either the LHS
is invalid, or no RHS can be selected. If multiple RHS buffers are valid, we raise a user error about
block tensor operation ambiguity.

## Backend-Independent Optimizations

`optimize_proc` runs the full pipeline. After tracing builds analysis state, the code is transformed
by a chain of passes:

```
trace_node_facts     (structural facts pass: builds traced_store + reverse_node_map)
  ↓
decide_placements    (placement decisions from the facts + affine access metrics)
  ↓
virtual_llc          (identify + validate inlinable computations)
  ↓
cleanup_virtual_llc  (remove virtualized writes, finalize memory modes)
  ↓
simplify_llc         (constant folding, algebraic simplification, FMA, ...)
  ↓
rewrite_one_hot_reductions          (one-hot select-and-reduce → guarded Get_dynamic gather)
  ↓
eliminate_common_subexpressions     (within-statement scalar CSE)
  ↓
hoist_cross_statement_cse           (cross-statement CSE; introduces Declare_local)
```

The pipeline is split at the analysis/decision boundary (gh-555 step 1): `analyze_proc` computes
everything decision-independent (the structural facts, the lazily-materialized affine metrics, the
written-bounds pinning) once per routine, and `specialize_proc` is the decision-dependent tail
(`decide_placements` onward), cheap to replay per candidate over one shared analysis — each call
record-copies the traced store so sibling candidates stay hermetic. `optimize` is a thin wrapper
that additionally invokes optional pretty-printing callbacks (`unoptim_ll_source` before
optimization, `ll_source` after) so that backends and debug tooling can capture the `.ll` source at
both stages.

The `optimize_ctx` record carries a `computations` table (a map from tensor node to its stored
inlinable computations) **across** compilation calls, so that a tensor virtualized while compiling
one routine can be inlined into a later routine that reads it. `optimize_proc` threads the incoming
`optimize_ctx` through `virtual_llc` and returns it unchanged in the `optimized` result.

### Inlining as a schedule decision (gh-555)

In Halide's vocabulary virtualization is the inline / compute_root axis, and OCANNL treats it as a
searchable, per-compilation-lineage decision vector rather than a fixed pre-pass:

- The **Materialize** half of the vector is a pre-seeded `On_device` decision in the lineage's
  placements (`Context.decide_materialized`).
- The **Inline** half is `optimize_ctx.inline_preferences` (`Context.decide_inline`): nodes exempt
  from the heuristic caps (`virtualize_max_visits`, `virtualize_max_inline_reduction`,
  `virtualize_max_inline_fanin`) — the caps
  are priors of the *default* decision policy, not legality. Legality (`check_and_store_virtual`,
  `inline_computation`, including the injectivity conditions that preserve reduction order — the
  determinism contract) and the observability pessimizations (read-only, read-before-write) apply
  regardless of the vector.
- Each specialization reports its **decision surface** as `optimized.flip_candidates`: one record
  per node the default policy decided, carrying the reading it chose (`fc_default`) and the
  mutually exclusive readings a search can flip it to (`fc_alternatives`), each with the
  recompute-cost bound of its recompute reading (per-instantiation cost × per-cell read
  multiplicity — the affine metrics double as the cost model's inputs).
- The search is hierarchical: `Train.tune_placements` decides inlining coarsely first (the
  placement A/B), then — with a `tune_inline_flips` budget — refines greedily per node from the
  default-policy arm, tiling/scheduling within each candidate via the nested `Autotune.tune`. The
  current heuristics with a zero budget reproduce the previous behavior exactly.

### 1. Tracing Phase (`trace_node_facts` + `decide_placements`)

A single structural, non-enumerating program-order traversal (`trace_node_facts`; gh-554 retired
the concrete-index interpreter that used to unroll loops here) builds a `traced_store` mapping each
tensor node to a `traced_array`:

```ocaml
type traced_array = {
  tn : Tn.t;
  mutable has_assignment : bool;            (* Is there a Set/Set_from_vec of the node? *)
  mutable zero_initialized_by_code : bool;
  mutable zeroed_out : bool;
  mutable read_before_write : bool;
  mutable read_only : bool;
  mutable is_scalar_constexpr : bool;
  mutable is_accessing : bool;              (* Does computation access non-constant arrays? *)
  mutable is_complex : bool;                (* Does computation involve non-trivial ops? *)
}
```

Additionally, a `reverse_node_map : (Symbol, Tnode) Hashtbl.t` tracks which tensor node's
computation "owns" each loop symbol. This is used to associate for-loops with the tensor
computations they belong to. (A single for-loop can be shared by several tensors' computations; see
#134 and the cleanup phase.)

A single `merge_node_id` ref records the merge buffer's source node: every `Get_merge_buffer` in a
routine must reference the **same** merge node, and tracing asserts this single-merge-node
constraint.

Key analyses performed:

- **Structural facts** (`trace_node_facts`): setter/reader structure, scalar-constexpr and one-hot
  classifications, reduction extents, loop-symbol ownership, the merge node.
- **Affine access metrics** (gh-554; lazily computed from `affine_accesses`): per-cell read
  multiplicity as a cardinality bound (`read_multiplicity_query`, replacing the retired sampled
  visit counts), and read-before-write as a containment query (`reads_covered_query` over
  `Affine.read_covered_before`). Both are exact where the retired concrete-index interpreter
  sampled truncated loop ranges.
- **Placement decisions** (`decide_placements`): resolves virtual/materialized placements from the
  facts and metrics — the visit cap (`virtualize_max_visits`), the recompute-cost cap
  (`virtualize_max_inline_reduction`), the transitive inline-fanin cap
  (`virtualize_max_inline_fanin`, gh-573; see below), read-only and recurrence pessimizations.

  The fanin cap is the one guard that sees *chains* of virtual producers. A running sum such as a
  transformer's residual stream passes the per-node caps (its consumers' copy-position reads are
  read-modify-write-exempt, and it has no reduction loops), yet inlining it replays the whole
  prefix of the chain at every consumer — quadratic-in-depth recomputation. `decide_placements`
  therefore walks the per-setter read-dependency graph bottom-up, accumulating for each
  virtualization candidate the set of distinct materialized nodes its fully-inlined computation
  would load (per-setter maximum, not union: a read of one cell executes one setter's computation,
  so Block/concat component setters do not stack). A candidate whose set outgrows the cap is
  materialized (`Never_virtual` provenance **41**), which resets the fan-in of everything
  downstream: the chain materializes a running sum once per roughly `virtualize_max_inline_fanin`
  contributors instead of being re-summed at every consumer.

### 2. Virtualization Phase (`virtual_llc` + `check_and_store_virtual`)

This phase determines which tensor computations can be inlined ("virtualized").

#### `virtual_llc`: Identifying Computation Boundaries

The `virtual_llc` function traverses the code and identifies the code blocks that define each tensor
node's computation. It tracks a `process_for` set of tensor nodes whose computations are currently
being traversed. When encountering a `For_loop`, it consults `reverse_node_map` to see if this loop
"belongs to" a tensor that hasn't been processed yet, marking that as the top-level computation for
the tensor. For each identified computation block it calls `check_and_store_virtual` to decide
inlinability, storing the result in the `optimize_ctx.computations` table.

#### `check_and_store_virtual`: Validating Inlinability

This function validates that the computation can be safely inlined, via these checks:

1. **Index Consistency** (`check_idcs`): All accesses to the tensor being virtualized must use the
   **same** index pattern (`Non_virtual 4` otherwise).

2. **Symbol coverage / groundability**: Every non-static symbol used in the LHS index map must be
   *groundable* by `inline_computation` at each call site. A symbol that appears in a bare `Iterator`
   position is bound directly from the call args; a symbol that occurs only inside `Affine` positions
   must be pinned by the map being affine-injective. If neither holds (`syms` not covered by the bare
   iterator symbols and the map is not injective), virtualization fails with `Non_virtual 5`.

3. **Affine index handling (gh-133 Stage A / Stage B)**: Earlier OCANNL rejected any `Affine` index
   with more than one non-static symbol. That restriction is **gone**. `check_idcs` now accepts:
   - *Stage A*: repeated/diagonal symbols (`[i; i]`, partially diagonal `[i; j; i]`) and covered
     single-symbol affine positions;
   - *Stage B*: genuinely multi-symbol affine positions (`stride·oh + kh`, `K·i + k`, triangular
     `(s1, s1+s2)`), **but only when the whole LHS index map is proven affine-injective** over the
     producer loop widths (`Indexing.affine_injective`). Injectivity is the soundness condition:
     dropping the producer loops during inlining is only safe if no two producer-index tuples collide
     on the same LHS position (otherwise fold contributions would be lost). A multi-symbol affine
     position in a non-injective map fails with `Non_virtual 51`.

   `Concat` indices must have been lowered away by this point, so encountering one here fails with
   `Non_virtual 52`. The arm is a backstop: on a write index `trace_node_facts` has already raised
   `invalid_arg`, so the virtualizer does not see one there.

4. **No Escaping Variables**: Dynamic symbols used in nested computations must be bound within the
   computation's scope (or be static indices). Escaping symbols are rejected with `Non_virtual 7`
   (in sibling `Set`/`Set_from_vec` indices), `Non_virtual 9` (in sibling `Get`/`Get_merge_buffer`
   indices), or `Non_virtual 10` (in `Embed_index`).

5. **No vector stores / staged code / hoisted locals**: a `Staged_compilation` node fails with
   `Non_virtual 8`; a `Declare_local` fails with `Non_virtual 19` — reachable whenever
   `online_softmax` is on, see below.

6. **Has Setter**: the computation must actually write to the tensor (`Non_virtual 12`); and the
   tensor must not be already non-virtual (`Non_virtual 11`).

If all checks pass, the computation (with its defining indices) is stored in the `computations` table
for later inlining. Over-acceptance here is safe: `inline_computation` re-validates per call site and
falls back to materialization via `Non_virtual 13` if a particular site cannot be grounded.

#### Non_virtual Exit Tags

When validation fails, the tensor is committed `Never_virtual` with a `Rejected` provenance that
records *why*, so a refusal is self-describing wherever it is printed. What a provenance is, and how
provenances compose, is under Memory Mode Management below. Each code is a constructor of the stage
that reports it: `Tnode.capture_rejection` for `check_and_store_virtual`,
`Tnode.instantiation_rejection` for `inline_computation`, so neither can report the other's reason
(gh-ocannl-2665). Whether a code can fire is decided by pipeline order. The codes, as printed (cited
as `Non_virtual N` too):

- `4:lhs-idcs-differ` — Inconsistent index patterns between accesses (including a self-gather
  `Get_dynamic` of the candidate).
- `5:index-not-groundable` — Symbol coverage/groundability failure (a non-static symbol is neither
  bound from a bare iterator position nor pinned by an injective affine map).
- **6** — Retired (was: non-traced loop encountered; the `trace_it` flag is gone).
- `7:sibling-escaping-write-index` — Escaping variable in a sibling `Set`/`Set_from_vec` index.
- `8:staged-compilation` — `Staged_compilation` node encountered.
- `9:sibling-escaping-read-index` — Escaping variable in a sibling `Get`/`Get_merge_buffer` index
  or static coordinate of a sibling `Get_dynamic`.
- `10:escaping-index-symbol` — Escaping variable in `Embed_index`.
- `11:already-non-virtual` — Tensor already marked non-virtual.
- `12:no-setter` — No setter found.
- `13:call-site-index-mismatch` — Index mismatch at a particular inlining site (per-site fallback to
  materialization). A producer `Fixed_idx 0` on an axis of extent 1 is not a mismatch against a
  symbolic call index: both address the axis's only cell (gh-ocannl-1690). A producer `Fixed_idx k`
  on a wider coordinate read at a symbolic index is not one either when the replay's fallback is
  proved defined — a `Zero_out` of the node, or another component covering it — and is served by an
  equality guard `k == index` (gh-ocannl-1735). Two different fixed cells, a `Sub_axis` position, or
  a fixed position without that proof still mismatch; on a node already virtual when the routine
  started, the missing proof is `157` instead.
- `14:empty-inlined-body` — Empty computation list at inline time.
- `19:declare-local` — `Declare_local` encountered during virtualization (see the note below: no
  longer defensive).
- `51:affine-not-injective` — Multi-symbol affine position in a non-injective LHS map (gh-133
  soundness guard).
- `52:concat-index` — `Concat` index reached virtualization (should have been eliminated during
  lowering).
- `140:vector-setter-unsupported` — A `Set_from_vec` (vector op) cannot be inlined as a scalar
  computation.
- `141:workgroup-barrier`, `143:tile-mma`, `144:dynamic-write` — opaque effects no
  pre-virtualization pass emits (defensive).
- `142:guarded-computation` — A guard encloses the captured subtree, or sits interior to it.
- `145:lane-extract-layout`, `146:lane-extract-counter` — the vector-store lane-extract path.
- `147:enclosing-repetition-loop` — An enclosing loop the captured subtree does not mention in its
  index map.
- `148:scan-recurrence` — A `Scan_loop` encloses, or is contained in, the captured computation.
- `149:scan-at-inline` — A `Scan_loop` met while inlining a stored computation: the
  consumption-time backstop behind 148, unreachable while storage refuses a scan first.
- `154:capture-reads-merge` — The walk capturing the candidate met a merge-tainted inherited read
  in the candidate's own code, in an arm its write-index loops would decide but the template
  cannot (gh-ocannl-1514): the candidate materializes, and the emit walk decides the arm.
- `155:capture-reads-local`, `156:capture-read-uninlinable` — The same refusal for the two other
  inherited reads that refuse a routine where they execute (gh-ocannl-1551): a node an earlier
  routine placed as routine-local (`Local`) scratch, and a stored computation that cannot be
  instantiated at the read's indices.
- `157:guard-fallback-unproven` — A guard on a node already virtual when the routine started
  (declared, or committed by an earlier routine of the lineage) has no proved fallback: such a node
  skipped the coverage rule, so it needs a `Zero_out`, or the components ahead of the first one
  reading the node covering it (gh-ocannl-1897, gh-ocannl-1954). It cannot materialize instead, so
  the refusal is a `User_error`.
- `158:accumulation-without-init` — The same node's first replayed write reads the cell's previous
  value with no guard in the replay and no `Zero_out`: only a buffer holds that value
  (gh-ocannl-1954).

`Non_virtual 19` was a defensive arm and is one no longer. The reasoning that made it defensive
still holds *within* the pipeline: `hoist_cross_statement_cse` is the only phase here that produces
`Declare_local` and it runs last, whereas computations are stored during `virtual_llc` (well before
hoisting). What changed is what runs before the pipeline — `Assignments.lower` applies the
algebraic rewrite tier (`Rewrites.apply`, gh-ocannl-483) to the raw lowered code, and
`Online_softmax.hoist` declares its cached probability cell as a `Declare_local` beside the
statement that consumes it, so with `online_softmax` on (the `approximate` profile; `performance`
leaves the algebraic-rewrite gates at their defaults) a candidate whose captured nest contains one
is genuinely refused here. The same pass's other `Declare_local`, inside `emit_normalizer`'s scan
body, does not reach this arm — an enclosing `Scan_loop` is refused as `Non_virtual 148` first.
What the arm refuses is the constructor rather than that pass's shape, so any hoisted local in a
captured nest does it; `row_hoisted_local` in `test/operations/virtual_rejection_boundary.ml` pins
it on one. The arm additionally guards the not-currently-exercised case of a hoisted program being
fed back through virtualization.

### 3. Inlining Phase (`inline_computation`)

When a `Get` references a virtual tensor, `inline_computation` produces the inlined code as a
`Local_scope`. It works in two conceptual passes over the call site's index arguments:

1. **Bind bare iterators**: each LHS index that is a bare non-static `Iterator` is mapped to the
   corresponding call-site index expression (`call_args.(i)`).
2. **Ground affine occurrences**: any remaining affine occurrence is grounded via `subst`, which
   rewrites symbols through the binding environment.

If an LHS index neither matches a bound iterator nor equals the call-site index, and is not guarded
(a symbol-carrying position, or a `Fixed_idx` one with a proved fallback, gh-ocannl-1735), the site
cannot be inlined and falls back with `Non_virtual 13`. A `Set_from_vec` to the virtual tensor cannot be
inlined as a scalar and raises `Non_virtual 140` (forcing the tensor `Never_virtual 140`).

#### Substitution with Affine Indices

The `subst` helper handles symbol substitution for all index forms, including `Affine`:

- a bound `Iterator` is replaced directly;
- a `Fixed_idx` substitution folds into the affine `offset`;
- a nested `Affine` substitution multiplies through the coefficients and merges symbol lists.

#### Loop Freshening

When inlining through a `For_loop`, fresh symbols are created to avoid capture: the loop index is
rebound to a fresh `Iterator` in the environment, and the body is rewritten under that binding.

#### Guards and initialization

Repeated/diagonal LHS positions and partially-covered affine maps produce *equality guards*: the
inlined accumulation is wrapped in `Where (cond, acc, Get_local id)` so a contribution is applied
only when the guard holds. When guards are present and the scope is not already zero-initialized, the
scope is marked `needs_init` and a `Set_local (id, Constant 0.)` initializer is prepended.

### 4. Cleanup Phase (`cleanup_virtual_llc`)

After inlining, this phase removes the now-redundant materialized writes of virtualized tensors,
validates symbol scoping, and finalizes memory modes. Its policy for nodes whose virtuality was not
positively decided is the subject of the #296 audit (see "Audit notes").

- **Shared loops (`For_loop`)**: a loop may compute several tensors. Cleanup recurses into the body —
  the per-statement arms below drop the setters of still-virtual tensors and keep those of
  non-virtual tensors — and elides the whole loop only when its cleaned body becomes empty. (This is
  the #134 shared-loop behavior; cleanup does **not** drop a loop merely because its index has a
  virtual owner.)
- **Undecided writes default to `Virtual`**: for `Zero_out`, `Set`, and `Set_from_vec`, if the target
  is still not `known_non_virtual`, cleanup commits it to `Virtual` (provenance **151** for
  `Zero_out`, **152** for `Set`/`Set_from_vec`) and drops the statement. The rationale (audit
  outcome): a node not forced `Never_virtual` by tracing/virtualization has no materialized reader
  left after inlining — its only uses were inlined into `Local_scope` bodies — so the materialized
  write is dead. For `Set_from_vec` specifically, a vector op that genuinely could not be
  scalar-inlined was already forced `Never_virtual 140` during inlining, so reaching the default-Virtual
  arm means the node stayed virtual-eligible.
- **Surviving reads finalize to `Never_virtual`**: a `Get` (or `Get_dynamic`) surviving into cleaned
  code reads a materialized array; cleanup commits its target to `Never_virtual 17`. This is the
  commitment point, not a redundant re-assertion — a node read here but only written under a
  virtualized setter is decided right now (see "Audit notes" for why this is an `update`, not an
  `assert`).
- **Local scopes**: `Set_local`/`Get_local` confirm their scope's tensor `Virtual` (provenance 16); a
  `Local_scope` whose tensor turned out non-virtual collapses back to a plain `Get`, otherwise its
  body is cleaned and the tensor confirmed `Virtual 18`.
- **Scope validation**: every `Iterator` symbol appearing in a surviving index is asserted to be in
  scope (bound by an enclosing for-loop or a static index).

### 5. Simplification Phase (`simplify_llc`)

A traditional optimizing compiler pass over scalar expressions:

- **Constant Folding**: `Constant 2.0 + Constant 3.0` → `Constant 5.0`.
- **Algebraic Simplification**: `x + 0` → `x`, `x * 1` → `x`, etc.
- **Local Scope Elimination**: `Local_scope { body = Set_local (id, v) }` → `v`.
- **Sequential Local Scopes**: two consecutive `Set_local` to the same scope get substituted.
- **Integer Power Unrolling**: `x ** 3` → `x * x * x` for small integer powers.
- **FMA Detection**: `a + b * c` → `FMA(b, c, a)`.

Substitutions are performed by the `substitute_float` (scalar) and `substitute_proc` (statement)
helpers: given a `~var` scalar expression and its `~value`, they replace every occurrence of `var`
throughout a scalar/statement, which is how local-scope results get folded into their single use.

### 6. One-Hot Reduction Rewrite (`rewrite_one_hot_reductions`)

A targeted rewrite (gh-343) that recognizes a reduction over a loop variable `k` whose body is a
one-hot selector — either `Where (Cmpeq (Embed_index k, index_expr), table_get, 0.)` (in either
operand order) or the equivalent multiply form `Cmpeq(...) * table_get` — and replaces the whole
reduction with a single guarded `Get_dynamic` gather that reads the table row at `index_expr`
directly. `match_one_hot_contribution` performs the structural match (accepting the range index both
as a plain `Iterator k` and as the unit affine `1·k + 0` that shape inference / reflection can
produce). The resulting `Get_dynamic` carries a range guard so fractional/out-of-range ids stay safe.
This construct never escapes `Low_level`/backend codegen.

### 7. Common Subexpression Elimination

Two CSE passes run after the one-hot rewrite (#351 and follow-ups):

- **`eliminate_common_subexpressions`** — *within-statement* scalar CSE. It detects repeated scalar
  subexpressions inside a single statement and shares them through a local scope, so a value is
  computed once and reused.
- **`hoist_cross_statement_cse`** — *cross-statement* CSE. It finds a computation shared across
  sibling statements and hoists it to a common ancestor scope, inserting a `Declare_local` (plus its
  body) before the first user and replacing each occurrence with a read of that local. A hoisted
  local is marked `needs_init` when it is read before being set in some path
  (`reads_scope_before_set`), so a zero initializer is emitted. Within this pipeline it is the
  **only** producer of `Declare_local` — but not in the program `optimize` receives: the algebraic
  rewrite tier ahead of the pipeline emits them too (see the `Declare_local` bullet above, and
  `Non_virtual 19` below).

Both passes compare scalar expressions up to alpha-equivalence via `cse_equal_scalar`: two
expressions that differ only in their local-scope ids (or dynamic-gather scope ids) are treated as
equal, which is what makes inlined/hoisted computations matchable across sites. (`cse_equal_scalar`
is the soundness-critical comparator; an overly-loose comparison would merge distinct computations.)

## Optimization Settings

The optimization behavior is controlled by `virtualize_settings`:

- `max_visits`: maximum per-cell read multiplicity (bounded via the affine access relations) before
  a tensor is materialized (default: **1**).
- `max_inline_reduction`: recompute-cost cap — a node whose setters have enclosing reduction loops
  with a trip-count product exceeding this value is materialized (default: **16**; negative
  disables).
- `max_inline_fanin`: transitive fan-in cap (gh-573) — a node whose fully-inlined computation would
  read more than this many distinct materialized nodes, accumulated through chains of virtual
  producers, is materialized (default: **8**; negative disables).
- `inline_scalar_constexprs`: whether to inline scalar constant expressions regardless of access
  counts (default: **true**).
- `inline_simple_computations`: whether to inline computations built from single getters, index
  embeddings, and scalar constant expressions (default: **true**).
- `inline_complex_computations`: whether to inline complex computations (default: **true**). This was
  formerly `false` "pending CSE"; with the CSE passes in place, complex inlining is on by default and
  the resulting duplication is recovered by `eliminate_common_subexpressions` /
  `hoist_cross_statement_cse`.

## Memory Mode Management

The optimization process works closely with OCANNL's memory mode system:

- **Virtual**: computations are inlined, no storage allocated; the node remains observable because
  its defining computation is tracked in the optimization context, so later routines -- and host
  reads, which `Context.to_host` serves by compiling a throwaway copy routine (gh-ocannl-777) --
  recompute the value. Observability is inductive: it requires the nodes the computation reads to
  be observable themselves, so a **Virtual** node that (transitively) depends on a **Local** node
  inherits its unobservability, unless a materialized node between them shields it.
  `Context.observability` answers the question without compiling.
- **Never_virtual**: an unresolved request that the tensor must be stored (the provenance tag
  indicates why); resolves to **Local** or **On_device** depending on `stack_threshold_in_bytes`.
- **Local**: routine-scoped scratch, stored to whatever degree the optimizer decides on (e.g. a
  stack array in the generated function); not materialized (no context buffer), not persisted
  across routine calls, and unobservable (the sole source of unobservability) — its computation is
  not tracked. Only ever assigned by the compiler — it reserves freedom for placement
  optimizations of within-routine temporaries.
- **On_device**: materialized — stored on the devices that compute with it and persisted across
  calls; CPU access is on-demand via context-mediated device-to-host transfers (no host copy on
  the node, after gh-ocannl-333).

The optimizer uses provenance tracking (the `Tnode.provenance` in memory mode updates) to explain
memory mode decisions and to debug conflicts between them. Since gh-ocannl-609 the type has two kinds
of tag, and the split is a layering decision: a decision that only ever gets *recorded* is a
`Site "<code>:<reason>"` carrying its own explanation (the code is the integer the provenance used to
be, kept so older references still resolve) — some sixty of those are minted across nine modules, and
a `provenance` constructor apiece would make `Tnode`, which sits at the bottom of the dependency
graph, enumerate the vocabulary of every module above it — while a tag some other code *reads back*
is a `provenance` constructor (`Visit_cap`, `Inline_reduction_cap`, `Inline_fanin_cap`,
`Read_before_write`, `Scope_local`, `Surviving_read`, and `Rejected` with the virtualizer's
rejection code), so the reading is an exhaustive match rather than a comparison that can silently
stop matching. `Low_level.is_cap_provenance` and `cap_provenance_setting` are the two such readers.

Tags COMPOSE when a decision refines an earlier one: resolving a `Never_virtual` request into a
concrete placement records `Refined (Inline_reduction_cap, Site "1000:routine-settlement")`,
rendered `39:inline-reduction-cap -> 1000:routine-settlement` — the policy that forced
materialization, then the seal that settled where it lives. `Tnode.leading_provenance` walks back to the
first. The cleanup-phase provenances (`151:cleanup-dropped-zero-out` / `152:cleanup-dropped-set` for
default-to-Virtual, `Surviving_read` for finalize-to-Never_virtual, `Scope_local` /
`18:inlined-scope` for local scopes) are the most commonly observed in practice.

### Recompute-at-read: the semantics of Virtual (gh-617)

A virtual node is a **named computation, not a snapshot**: its stored (index-parametric)
computation is evaluated at each consumption site, with whatever its materialized inputs hold at
that moment. Within a single routine's lowering the distinction rarely surfaces — high-level code
is effectively single-assignment per step — but cross-routine sharing (a later routine consuming a
computation an earlier routine committed **Virtual**) and hand-built incremental flows
(`Context.decide_inline`, the as-written seam) make it observable: when something writes one of
the computation's leaves between the deferring routine and the consuming read, the consumer
observes the *new* value, whereas the materialized reading of the same program text snapshots the
leaf as of the deferring routine's execution point.

If a stored template retains a read of a separately stored virtual dependency, that read
evaluates the dependency's stored components visible at consumption in program order. A later
assignment to the dependency — whether later in the deferring routine (after the shared loop) or
in a subsequent routine of the same lineage — can therefore affect the replayed value, whereas a
read placed inside a shared loop before a candidate's last in-loop setter replays only the
candidate's pre-loop components. An already-inlined dependency is replayed through its captured
scope.

This is deliberate: **at the arrayjit level, the recompute-vs-materialize semantics of a deferred
computation is not fixed** — a placement decision selects which reading executes, and both are
legal. Users control the choice with two knobs:

- **Producer requests**. Passing `~requests:[ (tn, Materialize) ]` to the producing compile
  pins the snapshot reading. Add `(tn, Observe)` for host readback. With only `Observe`, a
  virtual node can be recomputed on demand from the current inputs.
- **Routine boundaries**: routine execution is manual, so the schedule decides what a deferred
  read observes — keep leaf writes out of the window between the deferring routine and the
  consuming read (or place them there on purpose, for incremental-update flows that *want* the
  fresh values).

A framework layer that wants placement to be a pure performance choice must maintain the
no-intervening-writes discipline itself; `test/operations/splice_semantics.ml` pins both readings
of one program text. Two adjacent guardrails do exist: a deferred computation that reads the
**merge buffer** is rejected at reconcile time (`User_error` — merge-buffer contents are transient
to the routine receiving the transfer, so deferral would change *which transfer* is observed), and
footprint-scoped materialization (gh-616) is the eventual mechanism for a strict mode that
materializes a deferred node before an intervening write (gh-617 option 2, not implemented).

Writes are not the only thing placement decides. At a narrow float precision a store is also a
rounding, so where a backend computes wider than a node stores, placement can change the value with
no write in sight: [Storage, compute and placement](precision_inference.md#storage-compute-and-placement)
states what is promised.

## Loop-Generation Utilities

A few helpers generate loop nests for backends and for the optimizer itself. They are conceptual
building blocks, also documented in `low_level.mli`:

- **`loop_over_dims dims ~body`**: builds a nested for-loop over `dims`, calling `body` with the index
  array at the innermost point. Dimensions that are not "iterated" (size-1 / non-iterable) contribute
  a `Fixed_idx 0` instead of a loop. With empty `dims`, `body` is called once with an empty index
  array.
- **`unroll_dims dims ~body`**: fully unrolls the iteration — it enumerates every fixed-index tuple
  and its row-major `offset` (rightmost dimension fastest) and concatenates the resulting statements.
  The empty-`dims` case calls `body [||] ~offset:0` exactly once.
- **`loop_over_padding_region ~dims ~padding ~body`**: iterates **only** the padding margins of a
  tensor, never the data interior. For each padded dimension it generates a left strip
  (`[0, left)`), a recursing middle (`[left, dim-right)`), and a right strip (`[dim-right, dim)`);
  unpadded dimensions iterate their full range while recursing. `body` is invoked only when at least
  one dimension contributed a padding index, so the all-data interior is skipped.

## Input/Output Partitioning

`input_and_output_nodes` inspects an `optimized` result and partitions its tensor nodes into the set
that the routine reads as inputs and the set it writes as outputs (plus the optional merge node). It
drives buffer allocation and the host/device transfer decisions a backend must make around a routine.

## Code Generation Integration

The optimized `Low_level.t` can be:

1. **Printed** using `to_doc` (OCANNL `%cd` syntax) or `to_doc_cstyle` (C-style operator spellings).
2. **Backend Compilation**: each backend pattern-matches on `Low_level.t` to generate device-specific
   code.
3. **Staged Compilation**: `Staged_compilation` nodes allow backends to embed generated code during
   optimization — important for backends that need to emit complex patterns the simple `Low_level.t`
   grammar cannot represent directly.

### Choosing a Dump View

Reach for `Low_level.to_doc` (the `%cd` syntax also written to `build_files/<exe>/*.ll`, or flat
`build_files/` with `build_files_prefix=.`) when inspecting loop structure, virtualization, CSE, and
indexing without C-syntax noise — add `output_prec_in_ll_files=true` to annotate each node with
`<prec>` or `<unsettled>`. Reach for `Low_level.to_doc_cstyle` (a supported debugging surface pinned
by `test/operations/ll_printer_styles.ml`) when you want to read per-statement, precision-dispatched
C operator spellings (`Ops.unop_c_syntax`, `binop_c_syntax`, `ternop_c_syntax`, `vec_unop_c_syntax`
— for example `expf` vs `exp` or `fmaxf` vs `OCANNL_MAX`) directly on a lowered `Low_level.t` before
scheduling and backend rendering; like `to_doc`, it is pure and leaves unsettled precisions unforced
(showing those statements at `single` with `/* precision unsettled */`), and it does not emit
implicit type casts. Enable `output_debug_files_in_build_directory=true` and read the rendered
`build_files/<exe>/` kernels (`.c`, `.cu`, `.metal`, `.hip`) when you need post-schedule code,
implicit precision casts (via each backend's `convert_precision` hook, defaulting to
`Ops.c_convert_precision`), backend dialect overrides, buffer addressing, or (with `log_level >= 2`)
debug symbols.

From a test or the toplevel:

```ocaml
let lowering = Context.lower ctx comp bindings in
let doc = Ir.Low_level.to_doc_cstyle () (Context.lowered lowering).Ir.Low_level.llc in
PPrint.ToChannel.pretty 0.9 100 Stdio.stdout doc
```

This optimization pipeline enables OCANNL to achieve high performance by eliminating intermediate
tensor allocations and generating specialized code for each computation pattern.

## Current Limitations and Future Work

- **Affine virtualization (#133)**: multi-symbol affine inlining is now supported, but **only** for
  index maps proven affine-injective. Non-injective multi-symbol affine maps (`Non_virtual 51`) and
  `Concat`-based axes (`Non_virtual 52`) remain non-virtualizable and fall back to materialization.
- **Shared for-loops (#134)**: cleanup keeps shared loops alive and drops only the virtual setters
  within them; further sharing of loop structure across more computation shapes is ongoing.

## Audit notes (#296)

The cleanup phase's `FIXME(#296)` markers were reviewed and replaced by explanatory comments; the
behavior is **retained**, not changed:

- The default-to-`Virtual` policy for undecided `Zero_out`/`Set`/`Set_from_vec` targets (provenance
  151/152) is accepted: such a node has no surviving materialized reader after inlining, so dropping
  its write is correct. (The deeper question of whether a not-yet-decided node could ever have its
  *needed* computation discarded was explicitly out of scope for this audit.)
- The `Get` arm's `TODO(#296)` was resolved by retaining the `Never_virtual` update at site 17.
  A `Get` can reach cleanup before its target's mode is finalized,
  because cleanup is itself the phase that commits surviving reads. Converting to an assert is not
  guaranteed safe, so the conservative `update` is retained.
- The `Declare_local` arm (`Non_virtual 19`) and the `Get_dynamic` arms in pre-rewrite passes are
  **retained**. The audit reached that verdict because both constructors were produced by the
  *last* pipeline phases (`hoist_cross_statement_cse` / `rewrite_one_hot_reductions`), so earlier
  passes could not encounter them on the fresh-lowering path and the arms were purely guards
  against re-entry of an already-optimized program. **That premise now holds only for
  `Get_dynamic`** — `rewrite_one_hot_reductions` is still a pipeline phase after `virtual_llc`.
  For `Declare_local` it lapsed with gh-ocannl-483, which added a rewrite tier AHEAD of the
  pipeline whose `online_softmax` member emits one, so `Non_virtual 19` is reachable on the
  ordinary path with that key on; it is pinned by `row_hoisted_local` in
  `test/operations/virtual_rejection_boundary.ml`. The verdict is unchanged, for a stronger reason
  than the audit had.
